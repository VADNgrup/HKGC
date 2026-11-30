"""Build the period- and label-audited subset for the graph-only QnA study."""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")
ANSWER_FILES = {
    "minirag": "minirag_answers.csv",
    "cra_v2": "cra_v2_answers.csv",
    "ndakg_lopa": "ndakg_lopa_answers.csv",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").lower())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    text = text.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def question_stem(question: str) -> str:
    # Keep option-bearing questions distinct. For questions without options, use
    # the wording itself so conflicting duplicated references are detected.
    return question.split("\nA. ", 1)[0].strip().rstrip(" .?")


def audit_rows(rows: list[dict[str, str]]) -> tuple[list[int], list[dict]]:
    in_scope: list[tuple[int, dict[str, str], list[int]]] = []
    excluded: dict[int, str] = {}

    # The target diagnostic is the 1930--1945 VnXX3045 slice. A question whose
    # explicit date range extends past 1945 is outside that slice even when its
    # first year is 1945 (the legacy classifier treated 1945 as the start year).
    for index, row in enumerate(rows, start=1):
        years = [int(year) for year in YEAR_RE.findall(row.get("Question", ""))]
        if years and max(years) > 1945:
            excluded[index] = "explicit_date_after_1945"
        else:
            in_scope.append((index, row, years))

    # If the prompt omits choices, near-duplicate stems with different workbook
    # answers are ambiguous as QA inputs. Exclude the whole conflicting group.
    groups: dict[str, list[tuple[int, dict[str, str], list[int]]]] = defaultdict(list)
    for item in in_scope:
        index, row, _years = item
        question = row.get("Question", "")
        if "\nA. " not in question:
            groups[normalize(question_stem(question))].append(item)
    for items in groups.values():
        answers = {normalize(row.get("Gold Answer", "")) for _, row, _ in items}
        if len(items) > 1 and len(answers) > 1:
            for index, _row, _years in items:
                excluded[index] = "duplicate_stem_conflicting_gold_without_options"

    # Manual source audit found two clear key defects in the retained workbook:
    # an EC answer for a Southeast Asia 1945 event, and rural electrification as
    # a 1941--1945 revolutionary task. Exclude rather than silently repair them.
    for index, row, _years in in_scope:
        question = normalize(row.get("Question", ""))
        answer = normalize(row.get("Gold Answer", ""))
        if (
            "dong nam a nam 1945" in question
            and "cong dong chau au" in answer
        ):
            excluded[index] = "manual_gold_key_error"
        elif (
            "1941 1945" in question
            and "dien khi hoa nong thon" in answer
        ):
            excluded[index] = "manual_gold_key_error"

    keep = [index for index in range(1, len(rows) + 1) if index not in excluded]
    details = []
    for index, reason in sorted(excluded.items()):
        row = rows[index - 1]
        details.append({
            "row": index,
            "reason": reason,
            "question": row.get("Question", ""),
            "gold_answer": row.get("Gold Answer", ""),
        })
    return keep, details


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or "Question" not in reader.fieldnames
            or not ({"Gold Answer", "GoldAnswer"} & set(reader.fieldnames))
        ):
            raise ValueError(f"{path} must have Question and Gold Answer columns")
        return list(reader), list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--minirag-answers", type=Path)
    parser.add_argument("--cra-v2-answers", type=Path)
    parser.add_argument("--ndakg-lopa-answers", type=Path)
    args = parser.parse_args()

    query_rows, query_fields = read_csv(args.queries)
    keep, excluded = audit_rows(query_rows)
    selected = [query_rows[index - 1] for index in keep]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subset_path = args.output_dir / "audited_query_set.csv"
    write_csv(subset_path, selected, query_fields)

    answer_paths = {
        "minirag": args.minirag_answers,
        "cra_v2": args.cra_v2_answers,
        "ndakg_lopa": args.ndakg_lopa_answers,
    }
    supplied = {name: path for name, path in answer_paths.items() if path is not None}
    if supplied and len(supplied) != len(ANSWER_FILES):
        raise ValueError("Supply all three answer files together, or omit them all")
    for method, path in supplied.items():
        rows, fields = read_csv(path)
        if len(rows) == len(query_rows):
            comparison_rows = query_rows
            already_audited = False
        elif len(rows) == len(selected):
            comparison_rows = selected
            already_audited = True
        else:
            raise ValueError(
                f"{path}: expected either {len(query_rows)} raw rows or "
                f"{len(selected)} audited rows, found {len(rows)}"
            )
        for index, (answer_row, query_row) in enumerate(zip(rows, comparison_rows), start=1):
            if normalize(answer_row["Question"]) != normalize(query_row["Question"]):
                raise ValueError(f"{path}: question mismatch at row {index}")
            answer_key = "GoldAnswer" if "GoldAnswer" in answer_row else "Gold Answer"
            if normalize(answer_row[answer_key]) != normalize(query_row["Gold Answer"]):
                raise ValueError(f"{path}: gold-answer mismatch at row {index}")
        answer_subset = rows if already_audited else [rows[index - 1] for index in keep]
        write_csv(args.output_dir / ANSWER_FILES[method], answer_subset, fields)

    counts: dict[str, int] = defaultdict(int)
    for item in excluded:
        counts[item["reason"]] += 1
    manifest = {
        "source_queries": str(args.queries),
        "source_rows": len(query_rows),
        "kept_rows": len(keep),
        "excluded_rows": len(excluded),
        "excluded_by_reason": dict(sorted(counts.items())),
        "kept_source_row_ids": keep,
        "exclusions": excluded,
        "policy": [
            "Exclude questions with any explicit year after 1945.",
            "Exclude no-options duplicate stems when retained gold answers conflict.",
            "Exclude two manually verified source answer-key errors; do not silently rewrite labels.",
        ],
    }
    (args.output_dir / "qna_audit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in (
        "source_rows", "kept_rows", "excluded_rows", "excluded_by_reason"
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
