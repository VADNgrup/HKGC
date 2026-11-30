"""Blind paired LLM judging and cost summary for MiniRAG, CRA-v2, and NDAKG-LOPA QnA outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
load_dotenv(SRC_ROOT / ".env", override=False)

METHODS = ("minirag", "cra_v2", "ndakg_lopa")


def read_answers(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No answer rows in {path}")
    required = {"Question", "GoldAnswer", "RAG"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path} needs columns {sorted(required)}")
    return rows


def normalize(value: str) -> str:
    return " ".join((value or "").split())


def exact_mcnemar_p(discordant_left: int, discordant_right: int) -> float:
    total = discordant_left + discordant_right
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(discordant_left, discordant_right) + 1))
    return min(1.0, 2.0 * tail / (2**total))


def percentile(sorted_values: list[float], probability: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * probability
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def paired_bootstrap_ci(differences: list[float], seed: int, samples: int) -> list[float]:
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(
        sum(differences[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(samples)
    )
    return [percentile(means, 0.025), percentile(means, 0.975)]


def judge_question(
    question: str,
    gold: str,
    answers: dict[str, str],
    endpoint: str,
    model: str,
    api_key: str,
    timeout: float,
) -> dict[str, dict[str, bool]]:
    # Randomize opaque answer ids per question, so the judge is not told the method names.
    ordered_methods = list(METHODS)
    seed = int(hashlib.sha256(question.encode("utf-8")).hexdigest()[:8], 16)
    random.Random(seed).shuffle(ordered_methods)
    opaque = {method: f"A{i + 1}" for i, method in enumerate(ordered_methods)}
    answer_block = "\n\n".join(
        f"Answer {opaque[method]}:\n{answers[method]}" for method in ordered_methods
    )
    prompt = (
        "Score each system answer independently. Accuracy is true only if it gives a "
        "factually correct answer semantically equivalent to the gold answer. Error is "
        "true if it asserts a materially incorrect fact. Do not reward verbosity. Return "
        "one JSON object with exactly three keys: A1, A2, and A3. Every key must be "
        "present exactly once, and each value must contain boolean acc and err fields. "
        'Use this exact shape: {"A1":{"acc":false,"err":false},'
        '"A2":{"acc":false,"err":false},"A3":{"acc":false,"err":false}}.\n\n'
        f"Question:\n{question}\n\nGold answer:\n{gold}\n\n{answer_block}"
    )
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a careful factual evaluator. Output valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        # The judge returns only six booleans; bound completion length so a
        # malformed or runaway response cannot stall the full paired run.
        "max_tokens": 256,
        # Ollama's OpenAI-compatible endpoint otherwise enables Qwen reasoning
        # by default; this classification task needs only the final JSON.
        "reasoning_effort": "none",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "paired_answer_judgment",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        answer_id: {
                            "type": "object",
                            "properties": {
                                "acc": {"type": "boolean"},
                                "err": {"type": "boolean"},
                            },
                            "required": ["acc", "err"],
                            "additionalProperties": False,
                        }
                        for answer_id in ("A1", "A2", "A3")
                    },
                    "required": ["A1", "A2", "A3"],
                    "additionalProperties": False,
                },
            },
        },
    }
    response = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    if "```json" in content:
        content = content.split("```json", 1)[1].split("```", 1)[0].strip()
    result = json.loads(content)
    parsed = {}
    for method, answer_id in opaque.items():
        row = result.get(answer_id)
        if not isinstance(row, dict) or not isinstance(row.get("acc"), bool) or not isinstance(row.get("err"), bool):
            raise ValueError(
                f"Judge response is missing boolean fields for {answer_id}: "
                f"{content[:500]!r}"
            )
        parsed[method] = {"acc": row["acc"], "err": row["err"]}
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minirag", required=True, type=Path)
    parser.add_argument("--cra-v2", required=True, type=Path)
    parser.add_argument("--ndakg-lopa", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible chat-completions endpoint")
    parser.add_argument("--model", default=os.getenv("QNA_EVAL_MODEL") or os.getenv("LLM_MODEL", "qwen3.5:9b"))
    parser.add_argument("--api-key", default=os.getenv("QNA_EVAL_API_KEY", "ollama"))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    endpoint = args.endpoint or os.getenv("QNA_EVAL_ENDPOINT") or (
        os.getenv("LLM_HOST", "http://localhost:11434").rstrip("/") + "/v1/chat/completions"
    )
    input_paths = {"minirag": args.minirag, "cra_v2": args.cra_v2, "ndakg_lopa": args.ndakg_lopa}
    source = {method: read_answers(path) for method, path in input_paths.items()}
    lengths = {len(rows) for rows in source.values()}
    if len(lengths) != 1:
        raise ValueError(f"Output row counts differ: { {m: len(r) for m, r in source.items()} }")
    n = next(iter(lengths))
    for i in range(n):
        reference = source["minirag"][i]
        for method in METHODS[1:]:
            row = source[method][i]
            if normalize(row["Question"]) != normalize(reference["Question"]):
                raise ValueError(f"Question order mismatch at row {i + 1} ({method})")
            if normalize(row["GoldAnswer"]) != normalize(reference["GoldAnswer"]):
                raise ValueError(f"Gold answer mismatch at row {i + 1} ({method})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "judge_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    scores = []
    judge_started = time.perf_counter()
    judge_request_calls = 0
    for index in range(n):
        question = source["minirag"][index]["Question"]
        gold = source["minirag"][index]["GoldAnswer"]
        answers = {method: source[method][index]["RAG"] for method in METHODS}
        key = hashlib.sha256(json.dumps([question, gold, answers], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if key not in cache:
            judged = None
            last_error = None
            for attempt in range(3):
                try:
                    judge_request_calls += 1
                    judged = judge_question(question, gold, answers, endpoint, args.model, args.api_key, args.timeout)
                    break
                except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
                    last_error = exc
                    if attempt < 2:
                        time.sleep(2**attempt)
            if judged is None:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                raise RuntimeError(f"Judge failed at question {index + 1}; cache saved for resume") from last_error
            cache[key] = judged
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        scores.append({"index": index, "question": question, **cache[key]})
        if (index + 1) % 10 == 0 or index + 1 == n:
            print(f"Judged {index + 1}/{n} questions; cache entries={len(cache)}")

    def method_scores(method: str) -> dict:
        return {
            "accuracy": sum(row[method]["acc"] for row in scores) / n,
            "error_rate": sum(row[method]["err"] for row in scores) / n,
            "correct": sum(row[method]["acc"] for row in scores),
            "errors": sum(row[method]["err"] for row in scores),
            "n": n,
        }

    summary = {method: method_scores(method) for method in METHODS}
    query_cost = {}
    for method in METHODS:
        rows = source[method]
        query_seconds = [float(row.get("QuerySeconds") or 0) for row in rows]
        query_cost[method] = {
            "mean_query_seconds": statistics.mean(query_seconds),
            "median_query_seconds": statistics.median(query_seconds),
            "total_query_seconds": sum(query_seconds),
            "llm_calls": sum(int(row.get("LLMCalls") or 0) for row in rows),
            "llm_seconds": sum(float(row.get("LLMSeconds") or 0) for row in rows),
            "embedding_calls": sum(int(row.get("EmbeddingCalls") or 0) for row in rows),
            "embedding_seconds": sum(float(row.get("EmbeddingSeconds") or 0) for row in rows),
            "failed_answers": sum(normalize(row.get("RAG", "")).casefold() == "error" for row in rows),
        }
    summary["query_cost"] = query_cost
    paired = {}
    baseline = [row["minirag"]["acc"] for row in scores]
    for method in METHODS[1:]:
        proposed = [row[method]["acc"] for row in scores]
        differences = [int(p) - int(b) for p, b in zip(proposed, baseline)]
        improved = sum(d == 1 for d in differences)
        regressed = sum(d == -1 for d in differences)
        paired[method] = {
            "accuracy_difference_vs_minirag": sum(differences) / n,
            "paired_bootstrap_95_ci": paired_bootstrap_ci(differences, args.seed, args.bootstrap_samples),
            "improved_questions": improved,
            "regressed_questions": regressed,
            "ties": n - improved - regressed,
            "mcnemar_exact_two_sided_p": exact_mcnemar_p(improved, regressed),
        }
    summary["paired_tests"] = paired
    summary["evaluation"] = {
        "questions": n,
        "judge_model": args.model,
        "judge_temperature": 0,
        "endpoint": "configured locally; omitted",
        "paired_bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "metric_note": "Each question's three anonymized answers are scored in one judge request; method IDs are randomized per question.",
        "judge_request_calls": judge_request_calls,
        "judge_wall_seconds": time.perf_counter() - judge_started,
    }
    with (args.output_dir / "qna_judged.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "question", *[f"{m}_{metric}" for m in METHODS for metric in ("acc", "err")]])
        writer.writeheader()
        for row in scores:
            out = {"index": row["index"], "question": row["question"]}
            for method in METHODS:
                out[f"{method}_acc"] = row[method]["acc"]
                out[f"{method}_err"] = row[method]["err"]
            writer.writerow(out)
    (args.output_dir / "qna_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
