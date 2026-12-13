"""Comprehensive Human-only hyperparameter tuning study for TAMA (tau_sim, n_min, lambda) on VNXXE."""

import json
import re
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

if "sentence_transformers" not in sys.modules:
    _st = types.ModuleType("sentence_transformers")
    _st.SentenceTransformer = object
    sys.modules["sentence_transformers"] = _st

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
REPRODUCE_ROOT = Path(__file__).resolve().parent
for path in (str(SRC_ROOT), str(REPRODUCE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import run_entity_dedup_eval as eval_mod
from run_tuple_pool_comparison import (
    DEFAULT_GOLD,
    DEFAULT_HUMAN_SOURCE,
    build_graph_from_pool,
    load_tuple_pool_chunks,
)

DEFAULT_SWEEP_DIR = REPO_ROOT / "output" / "tuple-pool-eval" / "sensitivity-sweep"
HUMAN_CACHE_DIR = DEFAULT_SWEEP_DIR / "human"
OUT_JSON = DEFAULT_SWEEP_DIR / "tuning_human_results.json"

GRID_TAUS = [0.80, 0.85, 0.90, 0.95]
GRID_NMINS = [1, 2, 3]
GRID_LAMBDAS = [0.00, 0.20, 0.50]

TAU_CURVE_TAUS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]


def make_cfg_key(tau: float, n_min: int, lam: float) -> str:
    return f"t{int(round(tau * 100)):03d}_n{n_min}_l{int(round(lam * 100)):03d}"


def build_search_space() -> Tuple[List[Tuple[str, float, int, float]], List[str], List[str]]:
    seen: Dict[str, Tuple[str, float, int, float]] = {}
    grid36_keys: List[str] = []

    for tau in GRID_TAUS:
        for n_min in GRID_NMINS:
            for lam in GRID_LAMBDAS:
                ck = make_cfg_key(tau, n_min, lam)
                seen[ck] = (ck, tau, n_min, lam)
                grid36_keys.append(ck)

    tau_curve_keys: List[str] = []
    for tau in TAU_CURVE_TAUS:
        ck = make_cfg_key(tau, 2, 0.20)
        tau_curve_keys.append(ck)
        if ck not in seen:
            seen[ck] = (ck, tau, 2, 0.20)

    extra_points = [
        (1.00, 2, 0.00),
        (0.80, 2, 0.10),
        (0.80, 2, 0.30),
    ]
    for tau, n_min, lam in extra_points:
        ck = make_cfg_key(tau, n_min, lam)
        if ck not in seen:
            seen[ck] = (ck, tau, n_min, lam)

    ordered = sorted(seen.values(), key=lambda x: (x[1], x[2], x[3]))
    return ordered, grid36_keys, tau_curve_keys


def compact_metrics(res: dict) -> dict:
    keep = (
        "nodes",
        "edges",
        "gold_entities_total",
        "gold_entities_represented",
        "gold_surface_forms_represented",
        "gold_mentions_represented",
        "gold_surface_forms_ambiguous",
        "ambiguous_surface_forms",
        "evaluated_mention_pairs",
        "gold_positive_pairs_evaluated",
        "predicted_positive_pairs",
        "tp",
        "fp_false_merge",
        "fn_missed_merge",
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "b3_precision",
        "b3_recall",
        "b3_f1",
    )
    return {k: res[k] for k in keep if k in res}


def parse_decision_logs(log_path: Path) -> Dict[str, int]:
    if not log_path.exists():
        return {
            "merged": 0,
            "merged_identity": 0,
            "merged_neighborhood": 0,
            "temporal_map": 0,
        }
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "merged": len(re.findall(r"^\s*Decision:\s*MERGED\b", text, flags=re.MULTILINE)),
        "merged_identity": len(
            re.findall(r"^\s*Decision:\s*MERGED\s*\(Identity sim\b", text, flags=re.MULTILINE)
        ),
        "merged_neighborhood": len(
            re.findall(r"^\s*Decision:\s*MERGED\s*\(.*neighbourhood sim\b", text, flags=re.MULTILINE)
        ),
        "temporal_map": len(re.findall(r"^\s*Decision:\s*TEMPORAL MAP\b", text, flags=re.MULTILINE)),
    }


def _run_single_config(task: Tuple[str, float, int, float, str]) -> dict:
    cfg_key, tau, n_min, lam, out_dir_str = task
    t0 = time.time()
    variant_dir = Path(out_dir_str)
    graph_path = variant_dir / "graph_chunk_entity_relation.graphml"
    cached = graph_path.exists() and graph_path.stat().st_size > 0

    if not cached:
        chunks, _ = load_tuple_pool_chunks(DEFAULT_HUMAN_SOURCE, "Consensus")
        graph_path = build_graph_from_pool(
            chunks,
            variant_dir,
            "tama",
            tau,
            n_min,
            lam,
        )

    res = eval_mod.evaluate_graph(graph_path, DEFAULT_GOLD)
    logs = parse_decision_logs(variant_dir / "fuzzy_alignment_decision_log.txt")
    return {
        "cfg_key": cfg_key,
        "tau": tau,
        "n_min": n_min,
        "lambda": lam,
        "metrics": compact_metrics(res),
        "decision_log": logs,
        "graph_path": str(graph_path),
        "cached": cached,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def print_full_table(title: str, keys: List[str], cfg_map: Dict[str, dict]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Config':14s} {'tau':>4s} {'n':>2s} {'lam':>4s} | "
        f"{'N':>4s} {'Amb':>3s} {'P':>6s} {'R':>6s} {'PF1':>6s} {'B3F1':>6s} "
        f"{'TP':>6s} {'FP':>4s} {'FN':>5s} | {'Mrg(id/nb/tm)':>14s}"
    )
    print(header)
    print("-" * len(header))
    for ck in keys:
        item = cfg_map[ck]
        m = item["metrics"]
        dl = item["decision_log"]
        mrg_str = f"{dl['merged']}({dl['merged_identity']}/{dl['merged_neighborhood']}/{dl['temporal_map']})"
        print(
            f"{ck:14s} {item['tau']:4.2f} {item['n_min']:2d} {item['lambda']:4.2f} | "
            f"{m['nodes']:4d} {m['gold_surface_forms_ambiguous']:3d} "
            f"{m['pairwise_precision']:6.4f} {m['pairwise_recall']:6.4f} "
            f"{m['pairwise_f1']:6.4f} {m['b3_f1']:6.4f} "
            f"{m['tp']:6d} {m['fp_false_merge']:4d} {m['fn_missed_merge']:5d} | {mrg_str:>14s}"
        )


def print_common_table(title: str, common_payload: dict, keys: List[str], cfg_map: Dict[str, dict]) -> None:
    print(f"\n=== {title} (common_mentions={common_payload['common_mentions_count']}) ===")
    header = (
        f"{'Config':14s} {'tau':>4s} {'n':>2s} {'lam':>4s} | "
        f"{'P':>6s} {'R':>6s} {'PF1':>6s} {'B3F1':>6s} {'TP':>6s} {'FP':>4s} {'FN':>5s}"
    )
    print(header)
    print("-" * len(header))
    methods = common_payload["methods"]
    for ck in keys:
        item = cfg_map[ck]
        cm = methods[ck]
        print(
            f"{ck:14s} {item['tau']:4.2f} {item['n_min']:2d} {item['lambda']:4.2f} | "
            f"{cm['pairwise_precision']:6.4f} {cm['pairwise_recall']:6.4f} "
            f"{cm['pairwise_f1']:6.4f} {cm['b3_f1']:6.4f} "
            f"{cm['tp']:6d} {cm['fp_false_merge']:4d} {cm['fn_missed_merge']:5d}"
        )


def main() -> None:
    HUMAN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, pool_stats = load_tuple_pool_chunks(DEFAULT_HUMAN_SOURCE, "Consensus")
    configs, grid36_keys, tau_curve_keys = build_search_space()

    cached_count = sum(
        1
        for ck, _, _, _ in configs
        if (HUMAN_CACHE_DIR / ck / "graph_chunk_entity_relation.graphml").exists()
        and (HUMAN_CACHE_DIR / ck / "graph_chunk_entity_relation.graphml").stat().st_size > 0
    )
    print(
        f"Running Human-only TAMA tuning: {len(configs)} configs "
        f"({cached_count} cached, {len(configs) - cached_count} new) with max_workers=6...",
        flush=True,
    )

    tasks = [(ck, tau, n_min, lam, str(HUMAN_CACHE_DIR / ck)) for ck, tau, n_min, lam in configs]
    cfg_map: Dict[str, dict] = {}
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=6) as ex:
        fut_map = {ex.submit(_run_single_config, t): t[0] for t in tasks}
        for idx, fut in enumerate(as_completed(fut_map), 1):
            item = fut.result()
            ck = item["cfg_key"]
            cfg_map[ck] = item
            m = item["metrics"]
            tag = "CACHE" if item["cached"] else "NEW  "
            print(
                f"  [{idx:2d}/{len(configs)} {tag} {ck}] N={m['nodes']:4d} Amb={m['gold_surface_forms_ambiguous']:2d} "
                f"P={m['pairwise_precision']:.4f} R={m['pairwise_recall']:.4f} "
                f"PF1={m['pairwise_f1']:.4f} B3F1={m['b3_f1']:.4f} "
                f"FP={m['fp_false_merge']:4d} FN={m['fn_missed_merge']:5d} "
                f"({item['elapsed_sec']:.1f}s)",
                flush=True,
            )

    anchor = cfg_map["t080_n2_l020"]["metrics"]
    assert (
        anchor["nodes"] == 2304
        and anchor["fp_false_merge"] == 380
        and anchor["fn_missed_merge"] == 15798
    ), anchor
    print("\nAnchor t080_n2_l020 sanity check PASSED!", flush=True)

    ranked_full = sorted(
        cfg_map.keys(),
        key=lambda k: (
            -cfg_map[k]["metrics"]["pairwise_f1"],
            -cfg_map[k]["metrics"]["b3_f1"],
            cfg_map[k]["metrics"]["fp_false_merge"],
            cfg_map[k]["tau"],
            cfg_map[k]["n_min"],
            cfg_map[k]["lambda"],
        ),
    )
    top10_keys = ranked_full[:10]

    tau_curve_common = eval_mod.evaluate_common_mentions(
        {k: Path(cfg_map[k]["graph_path"]) for k in tau_curve_keys},
        DEFAULT_GOLD,
    )
    grid36_common = eval_mod.evaluate_common_mentions(
        {k: Path(cfg_map[k]["graph_path"]) for k in grid36_keys},
        DEFAULT_GOLD,
    )
    top10_common = eval_mod.evaluate_common_mentions(
        {k: Path(cfg_map[k]["graph_path"]) for k in top10_keys},
        DEFAULT_GOLD,
    )

    grid36_common_ranked = sorted(
        grid36_keys,
        key=lambda k: (
            -grid36_common["methods"][k]["pairwise_f1"],
            -grid36_common["methods"][k]["b3_f1"],
            grid36_common["methods"][k]["fp_false_merge"],
            cfg_map[k]["tau"],
            cfg_map[k]["n_min"],
            cfg_map[k]["lambda"],
        ),
    )

    clean_configs = {
        ck: {k: v for k, v in cfg_map[ck].items() if k not in {"graph_path", "cfg_key"}}
        for ck, _, _, _ in configs
    }
    payload = {
        "pool_stats": pool_stats,
        "configs": clean_configs,
        "ranked_full_pool": ranked_full,
        "tau_curve_keys": tau_curve_keys,
        "grid36_keys": grid36_keys,
        "top10_keys": top10_keys,
        "tau_curve_common": tau_curve_common,
        "grid36_common": grid36_common,
        "top10_common": top10_common,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print_full_table("Extended tau_sim Curve (n_min=2, lambda=0.20)", tau_curve_keys, cfg_map)
    print_full_table("Top 15 Configs by Full-Pool Pairwise F1", ranked_full[:15], cfg_map)
    print_full_table("Boundary Check t100_n2_l000 vs t100_n2_l020", ["t100_n2_l000", "t100_n2_l020"], cfg_map)
    print_common_table("Top 15 in grid36 Common Mentions", grid36_common, grid36_common_ranked[:15], cfg_map)

    print(f"\nCompleted {len(configs)} configs in {time.time() - t_start:.1f}s. Saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
