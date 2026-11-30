"""Run deterministic, complete-link CRA-v2 on an already indexed MiniRAG KG.

This post-indexing mode uses the existing entity candidates and does not call an
LLM. It is intended for direct entity deduplication evaluation and threshold
calibration, not for query-time graph construction.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minirag.fuzzy_alignment import (
    _identity_context_sufficient,
    _identity_similarity,
    _neighbourhood_similarity,
    _temporal_merge_supported,
    _temporal_status,
)
from reproduce.common.run_entity_dedup_eval import (
    DEFAULT_GOLD,
    GRAPH_FILENAME,
    evaluate_graph,
    export_entity_list,
    format_metric,
    parse_aliases,
)


def compatible_pair(graph: nx.Graph, left: str, right: str, threshold: float,
                    min_shared_neighbors: int) -> dict | None:
    left_data = graph.nodes[left]
    right_data = graph.nodes[right]
    left_type = str(left_data.get("entity_type", "UNKNOWN")).strip().upper()
    right_type = str(right_data.get("entity_type", "UNKNOWN")).strip().upper()
    if (
        left_type not in {"", "UNKNOWN"}
        and right_type not in {"", "UNKNOWN"}
        and left_type != right_type
    ):
        return None

    id_similarity = _identity_similarity(
        left,
        parse_aliases(left_data.get("alternate_names")),
        right,
        parse_aliases(right_data.get("alternate_names")),
    )
    left_neighbors = {str(node) for node in graph.neighbors(left)}
    right_neighbors = {str(node) for node in graph.neighbors(right)}
    shared_neighbors = left_neighbors & right_neighbors
    neighborhood_similarity = _neighbourhood_similarity(
        left_neighbors, right_neighbors
    )
    time_status = _temporal_status(
        left_data.get("time_range"), right_data.get("time_range")
    )
    shared_count = len(shared_neighbors)
    identity_context_ok = _identity_context_sufficient(
        left, left_type, right, right_type, shared_count, min_shared_neighbors
    )
    time_context_ok = _temporal_merge_supported(
        left_type,
        right_type,
        time_status,
        str(left_data.get("description", "")),
        str(right_data.get("description", "")),
        id_similarity,
        threshold,
    )
    if not time_context_ok:
        return None

    identity_match = id_similarity >= threshold and identity_context_ok
    neighborhood_match = (
        neighborhood_similarity >= threshold
        and shared_count >= min_shared_neighbors
    )
    if not identity_match and not neighborhood_match:
        return None

    reasons = []
    if identity_match:
        reasons.append("identity")
    if neighborhood_match:
        reasons.append("neighborhood")
    return {
        "left": left,
        "right": right,
        "identity_similarity": round(id_similarity, 6),
        "neighborhood_similarity": round(neighborhood_similarity, 6),
        "shared_neighbor_count": shared_count,
        "time_status": time_status,
        "reason": "+".join(reasons),
    }


def complete_link_clusters(graph: nx.Graph, threshold: float,
                           min_shared_neighbors: int) -> tuple[dict, list[dict], int]:
    nodes = list(map(str, graph.nodes))
    parent = {node: node for node in nodes}
    members = {node: {node} for node in nodes}
    pair_evidence: dict[frozenset, dict] = {}
    for index, left in enumerate(nodes):
        for right in nodes[index + 1 :]:
            evidence = compatible_pair(
                graph, left, right, threshold, min_shared_neighbors
            )
            if evidence is not None:
                pair_evidence[frozenset((left, right))] = evidence

    def find(node):
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    ordered = sorted(
        pair_evidence.values(),
        key=lambda row: (
            max(row["identity_similarity"], row["neighborhood_similarity"]),
            row["shared_neighbor_count"],
        ),
        reverse=True,
    )
    merge_log = []
    for evidence in ordered:
        left_root = find(evidence["left"])
        right_root = find(evidence["right"])
        if left_root == right_root:
            continue

        cross_pairs = (
            frozenset((left, right))
            for left in members[left_root]
            for right in members[right_root]
        )
        if any(pair not in pair_evidence for pair in cross_pairs):
            continue

        root, other = sorted((left_root, right_root))
        before_left = sorted(members[root])
        before_right = sorted(members[other])
        parent[other] = root
        members[root].update(members.pop(other))
        merge_log.append(
            {
                "left_cluster": before_left,
                "right_cluster": before_right,
                "evidence": evidence,
            }
        )

    clusters = defaultdict(list)
    for node in nodes:
        clusters[find(node)].append(node)
    return dict(clusters), merge_log, len(pair_evidence)


def _attrs_for_graphml(attributes: dict) -> dict:
    safe = {}
    for key, value in attributes.items():
        if value is None:
            continue
        safe[key] = value if isinstance(value, (str, int, float, bool)) else json.dumps(value, ensure_ascii=False)
    return safe


def materialize_clusters(graph: nx.Graph, clusters: dict) -> tuple[nx.Graph, dict]:
    merged = nx.Graph()
    node_mapping = {}
    for members in clusters.values():
        canonical = max(members, key=lambda node: (graph.degree[node], str(node)))
        node_mapping.update({node: canonical for node in members})
        attributes = dict(graph.nodes[canonical])
        if len(members) > 1:
            aliases = set()
            descriptions = []
            time_ranges = set()
            for node in members:
                node_data = graph.nodes[node]
                aliases.update(parse_aliases(node_data.get("alternate_names")))
                if node != canonical:
                    aliases.add(str(node))
                description = str(node_data.get("description", "")).strip()
                if description and description not in descriptions:
                    descriptions.append(description)
                time_ranges.update(
                    part.strip()
                    for part in str(node_data.get("time_range", "")).split("<SEP>")
                    if part.strip() and part.strip().casefold() != "unknown"
                )
            aliases.discard(canonical)
            attributes["alternate_names"] = json.dumps(
                sorted(aliases, key=str.casefold), ensure_ascii=False
            )
            attributes["description"] = "<SEP>".join(descriptions)
            attributes["time_range"] = "<SEP>".join(sorted(time_ranges)) or "unknown"
            known_types = [
                str(graph.nodes[node].get("entity_type", "UNKNOWN"))
                for node in members
                if str(graph.nodes[node].get("entity_type", "UNKNOWN")).upper()
                not in {"", "UNKNOWN"}
            ]
            if known_types:
                counts = Counter(known_types)
                attributes["entity_type"] = sorted(
                    counts, key=lambda value: (-counts[value], value)
                )[0]
            for field in ("source_id", "geo_location"):
                values = {
                    part.strip()
                    for node in members
                    for part in str(graph.nodes[node].get(field, "")).split("<SEP>")
                    if part.strip()
                }
                attributes[field] = "<SEP>".join(sorted(values))
        merged.add_node(canonical, **_attrs_for_graphml(attributes))

    edge_groups = defaultdict(list)
    for left, right, attributes in graph.edges(data=True):
        new_left, new_right = node_mapping[str(left)], node_mapping[str(right)]
        if new_left == new_right:
            continue
        edge_groups[tuple(sorted((new_left, new_right)))].append(attributes)

    for (left, right), rows in edge_groups.items():
        attributes = {}
        fields = {key for row in rows for key in row}
        for field in fields:
            values = {
                str(row[field])
                for row in rows
                if field in row and str(row[field]).strip()
            }
            attributes[field] = "<SEP>".join(sorted(values))
        merged.add_edge(left, right, **_attrs_for_graphml(attributes))
    return merged, node_mapping


def run(args) -> None:
    started = time.perf_counter()
    baseline = nx.read_graphml(args.baseline_graph)
    clusters, merge_log, candidate_count = complete_link_clusters(
        baseline, args.threshold, args.min_shared_neighbors
    )
    cra_v2, node_mapping = materialize_clusters(baseline, clusters)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    baseline_result = evaluate_graph(args.baseline_graph, args.gold_entities)
    cra_graph_path = args.output_dir / GRAPH_FILENAME
    nx.write_graphml(cra_v2, cra_graph_path)
    cra_result = evaluate_graph(cra_graph_path, args.gold_entities)
    cra_result["entity_list"] = export_entity_list(cra_graph_path, args.output_dir)

    reduction = 1 - cra_result["nodes"] / baseline_result["nodes"]
    metadata = {
        "method": "CRA-v2-complete-link",
        "baseline_graph": str(args.baseline_graph),
        "gold_entities": str(args.gold_entities),
        "threshold": args.threshold,
        "min_shared_neighbors": args.min_shared_neighbors,
        "candidate_pair_count": candidate_count,
        "accepted_cluster_unions": len(merge_log),
        "input_nodes": baseline_result["nodes"],
        "output_nodes": cra_result["nodes"],
        "node_reduction_fraction": reduction,
        "llm_model_calls": 0,
        "embedding_calls": 0,
        "runtime_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(
            {"metadata": metadata, "methods": {"minirag": baseline_result, "cra_v2": cra_result}},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "merge_log.json").write_text(
        json.dumps(merge_log, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    table = [
        "| Method | Nodes | Edges | Node reduction | Gold entities | Gold mentions | Pair P | Pair R | Pair F1 | False merges | Missed merges |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, label, result in (
        ("minirag", "MiniRAG", baseline_result),
        ("cra_v2", "CRA-v2 (complete-link)", cra_result),
    ):
        method_reduction = "—" if method == "minirag" else f"{reduction:.2%}"
        table.append(
            f"| {label} | {result['nodes']} | {result['edges']} | {method_reduction} | "
            f"{result['gold_entities_represented']}/{result['gold_entities_total']} | "
            f"{result['gold_mentions_represented']} | {format_metric(result['pairwise_precision'])} | "
            f"{format_metric(result['pairwise_recall'])} | {format_metric(result['pairwise_f1'])} | "
            f"{result['fp_false_merge']} | {result['fn_missed_merge']} |"
        )
    (args.output_dir / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print((args.output_dir / "table.md").read_text(encoding="utf-8"))
    print(
        f"Candidate pairs: {candidate_count}; accepted complete-link unions: {len(merge_log)}; "
        f"node reduction: {reduction:.2%}; LLM calls: 0."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-graph", required=True, type=Path)
    parser.add_argument("--gold-entities", default=DEFAULT_GOLD, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--min-shared-neighbors", type=int, default=2)
    args = parser.parse_args()
    if not args.baseline_graph.is_file():
        parser.error(f"Baseline GraphML does not exist: {args.baseline_graph}")
    if not args.gold_entities.is_file():
        parser.error(f"Gold inventory does not exist: {args.gold_entities}")
    if not 0 <= args.threshold <= 1 or args.min_shared_neighbors < 1:
        parser.error("threshold must be in [0, 1] and min-shared-neighbors must be positive")
    run(args)


if __name__ == "__main__":
    main()
