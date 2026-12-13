"""Evaluate strict raw Exact Name Matching (ENM) against MiniRAG, CRA, and TAMA on VNXXE."""

import copy
import csv
import json
import sys
import types
from collections import defaultdict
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

from minirag.kg.networkx_impl import NetworkXStorage
from minirag.operate import _merge_edges_then_upsert, _merge_nodes_then_upsert
import prepare_entity_dedup_gold as peg
import run_entity_dedup_eval as eval_mod
from run_tuple_pool_comparison import (
    DEFAULT_GOLD,
    DEFAULT_HUMAN_SOURCE,
    DEFAULT_LLM_SOURCE,
    extract_time_range,
    infer_entity_type,
)

DEFAULT_OUTPUT = REPO_ROOT / "output" / "tuple-pool-eval" / "enm-eval"
POOL_GRAPH_DIRS = {
    "human": REPO_ROOT / "output" / "tuple-pool-eval" / "human-consensus-t080-n2",
    "llm": REPO_ROOT / "output" / "tuple-pool-eval" / "llm-tuples-t080-n2",
}


def load_raw_enm_chunks(
    csv_path: Path, tuple_column: str
) -> Tuple[List[Tuple[str, Tuple[dict, dict]]], dict]:
    """Parses tuple pool keeping exact raw entity surface strings (case-sensitive, no folding)."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple_column not in (reader.fieldnames or []):
            raise ValueError(f"Column {tuple_column!r} not found in {csv_path}")
        rows = list(reader)

    chunks: List[Tuple[str, Tuple[dict, dict]]] = []
    tuple_count = 0
    edge_count = 0
    paragraph_count = 0

    for row_number, row in enumerate(rows, start=2):
        paragraph = (row.get("Paragraph") or "").strip()
        if not paragraph:
            continue
        paragraph_count += 1
        chunk_id = f"row-{row_number:04d}"
        m_nodes: Dict[str, List[dict]] = defaultdict(list)
        m_edges: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        cell_text = row.get(tuple_column) or ""
        for raw_tuple in peg.iter_parenthesized_tuples(cell_text):
            fields = peg.parse_tuple_fields(raw_tuple)
            if not fields or len(fields) < 3:
                continue

            end = len(fields)
            removed_time_fields = 0
            while (
                end > 3
                and removed_time_fields < 3
                and peg.TIME_VALUE.fullmatch(fields[end - 1].strip())
            ):
                end -= 1
                removed_time_fields += 1

            content = fields[:end]
            time_fields = fields[end:]
            if len(content) < 3:
                continue

            relation_index = 1
            if len(content) >= 6 and peg.normalize_name(content[4]) == "phá kho thóc":
                relation_index = 4

            subj_raw = peg.clean_name(", ".join(content[:relation_index]))
            rel_raw = peg.clean_name(content[relation_index])
            obj_raw = peg.clean_name(", ".join(content[relation_index + 1 :]))
            if not subj_raw or not obj_raw:
                continue

            tuple_count += 1
            time_range = extract_time_range(time_fields)
            desc = f"{subj_raw} {rel_raw} {obj_raw}".strip()

            for ent in (subj_raw, obj_raw):
                m_nodes[ent].append(
                    {
                        "entity_name": ent,
                        "entity_type": infer_entity_type(ent),
                        "alternate_names": [],
                        "description": desc,
                        "time_range": time_range,
                        "geo_location": "unknown",
                        "source_id": chunk_id,
                    }
                )

            if subj_raw != obj_raw:
                edge_count += 1
                edge_key = tuple(sorted((subj_raw, obj_raw)))
                m_edges[edge_key].append(
                    {
                        "src_id": subj_raw,
                        "tgt_id": obj_raw,
                        "weight": 1.0,
                        "description": desc,
                        "keywords": rel_raw or "related",
                        "time_range": time_range,
                        "source_id": chunk_id,
                    }
                )

        chunks.append((chunk_id, (dict(m_nodes), dict(m_edges))))

    stats = {
        "paragraph_count": paragraph_count,
        "tuple_count": tuple_count,
        "raw_edge_count": edge_count,
    }
    return chunks, stats


def build_enm_graph(chunks: List[Tuple[str, Tuple[dict, dict]]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    global_config = {
        "working_dir": str(out_dir),
        "enable_fuzzy_logic": False,
        "tiktoken_model_name": "gpt-4o-mini",
        "entity_summary_to_max_tokens": 500,
    }
    kg = NetworkXStorage(namespace="chunk_entity_relation", global_config=global_config)

    async def _build() -> None:
        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        for _chunk_id, (raw_nodes, raw_edges) in chunks:
            for k, v in raw_nodes.items():
                maybe_nodes[k].extend(copy.deepcopy(v))
            for k, v in raw_edges.items():
                maybe_edges[tuple(sorted(k))].extend(copy.deepcopy(v))
        for k, v in maybe_nodes.items():
            await _merge_nodes_then_upsert(k, v, kg, global_config)
        for k, v in maybe_edges.items():
            await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        await kg.index_done_callback()

    eval_mod._run_coro(_build())
    return out_dir / eval_mod.GRAPH_FILENAME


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


def run_pool(pool_key: str, pool_label: str, csv_path: Path, col: str) -> dict:
    chunks, pool_stats = load_raw_enm_chunks(csv_path, col)
    enm_graph = build_enm_graph(chunks, DEFAULT_OUTPUT / pool_key)
    enm_res = eval_mod.evaluate_graph(enm_graph, DEFAULT_GOLD)

    pool_dir = POOL_GRAPH_DIRS[pool_key]
    graph_paths = {
        "enm": enm_graph,
        "minirag": pool_dir / "minirag" / eval_mod.GRAPH_FILENAME,
        "cra": pool_dir / "cra" / eval_mod.GRAPH_FILENAME,
        "tama": pool_dir / "tama" / eval_mod.GRAPH_FILENAME,
    }
    common_4way = eval_mod.evaluate_common_mentions(graph_paths, DEFAULT_GOLD)

    print(
        f"[{pool_label}] ENM: nodes={enm_res['nodes']} edges={enm_res['edges']} "
        f"gold={enm_res['gold_entities_represented']}/{enm_res['gold_entities_total']} "
        f"M={enm_res['gold_mentions_represented']} amb={enm_res['gold_surface_forms_ambiguous']} "
        f"P={enm_res['pairwise_precision']:.4f} R={enm_res['pairwise_recall']:.4f} "
        f"PF1={enm_res['pairwise_f1']:.4f} B3F1={enm_res['b3_f1']:.4f} "
        f"FP={enm_res['fp_false_merge']} FN={enm_res['fn_missed_merge']}"
    )
    print(
        f"  4-way common ({common_4way['common_mentions_count']} mentions, "
        f"{common_4way['common_entities_count']} entities):"
    )
    for k in ("enm", "minirag", "cra", "tama"):
        cm = common_4way["methods"][k]
        print(
            f"    {k:7s}: TP={cm['tp']} FP={cm['fp_false_merge']} FN={cm['fn_missed_merge']} "
            f"P={cm['pairwise_precision']:.4f} R={cm['pairwise_recall']:.4f} "
            f"PF1={cm['pairwise_f1']:.4f} B3F1={cm['b3_f1']:.4f}"
        )

    return {
        "pool_label": pool_label,
        "metadata": pool_stats,
        "enm_metrics": compact_metrics(enm_res),
        "common_4way": common_4way,
    }


def main() -> None:
    DEFAULT_OUTPUT.mkdir(parents=True, exist_ok=True)
    human = run_pool("human", "Human Tuple Pool", DEFAULT_HUMAN_SOURCE, "Consensus")
    llm = run_pool("llm", "LLM Tuple Pool", DEFAULT_LLM_SOURCE, "tuple")
    out_json = DEFAULT_OUTPUT / "enm_results.json"
    out_json.write_text(
        json.dumps({"human": human, "llm": llm}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved ENM results to {out_json}")


if __name__ == "__main__":
    main()
