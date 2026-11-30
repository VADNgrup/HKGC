"""Train and evaluate an explainable fuzzy decision-tree deduplicator.

The model consumes only graph-derived pair features at inference time. Gold
annotations are used by this research runner to create pair labels and report
metrics; they are never passed into ``predict`` or cluster construction.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minirag.fuzzy_alignment import _temporal_status
from reproduce.ndakg_lopa.run_ndakg_graph_ops import compatible_pair, materialize_clusters
from reproduce.common.run_entity_dedup_eval import (
    DEFAULT_GOLD,
    GRAPH_FILENAME,
    evaluate_graph,
    load_gold_surfaces,
    normalize_name,
    parse_aliases,
)


FEATURES = [
    "canonical_char_ratio",
    "canonical_token_jaccard",
    "canonical_token_containment",
    "identity_similarity",
    "alias_exact_overlap",
    "description_token_jaccard",
    "neighborhood_similarity",
    "shared_neighbor_count",
    "degree_ratio",
    "same_type",
    "both_types_known",
    "temporal_overlap",
    "temporal_mismatch",
    "geo_exact_overlap",
    "geo_disjoint",
    "both_geos_known",
    "embedding_cosine",
    "both_embeddings_present",
    "source_shared_chunk_count",
    "source_jaccard",
    "source_disjoint",
    "description_char_tfidf",
    "canonical_alias_match",
    "alias_token_jaccard",
]

PLACEHOLDER_ALIASES = {"", "none", "null", "unknown", "n/a", "na", "not available", "-"}


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"\w+", normalize_name(value)))


def _token_jaccard(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def _geo_regions(value: object) -> set[str]:
    """Extract specific place labels, ignoring country/continent-only values."""
    broad = {
        "asia", "cambodia", "china", "europe", "france", "indochina",
        "laos", "southeast asia", "thailand", "united states", "usa",
        "us", "ussr", "soviet union", "vietnam",
    }
    regions = set()
    for item in str(value or "").split("<SEP>"):
        for part in re.split(r"[,;/|]", item):
            normalized = normalize_name(part)
            if normalized and normalized not in broad and normalized not in PLACEHOLDER_ALIASES:
                regions.add(normalized)
    return regions


def load_entity_vectors(graph_path: Path) -> dict[str, np.ndarray]:
    """Read already-computed MiniRAG entity vectors; this makes no model call."""
    vector_path = graph_path.parent / "vdb_entities.json"
    if not vector_path.is_file():
        return {}
    payload = json.loads(vector_path.read_text(encoding="utf-8"))
    records = payload.get("data", [])
    if not records:
        return {}
    matrix = np.frombuffer(base64.b64decode(payload["matrix"]), dtype=np.float32)
    matrix = matrix.reshape(len(records), int(payload["embedding_dim"]))
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-12)
    return {
        normalize_name(record["entity_name"]): matrix[index]
        for index, record in enumerate(records)
        if record.get("entity_name")
    }


def sanitize_alias_placeholders(graph: nx.Graph) -> tuple[nx.Graph, int]:
    """Remove extraction sentinels before matching and graph materialization."""
    cleaned = graph.copy()
    removed = 0
    for _, attributes in cleaned.nodes(data=True):
        aliases = parse_aliases(attributes.get("alternate_names"))
        valid = [
            alias for alias in aliases
            if normalize_name(alias) not in PLACEHOLDER_ALIASES
        ]
        removed += len(aliases) - len(valid)
        attributes["alternate_names"] = json.dumps(valid, ensure_ascii=False)
    return cleaned, removed


def sanitize_ambiguous_matching_aliases(graph: nx.Graph) -> tuple[nx.Graph, int]:
    """Drop aliases shared by multiple nodes from candidate-generation evidence.

    A unique alias that matches one other node's canonical name remains valid
    identity evidence. Aliases repeated across multiple nodes are ambiguous and
    should not independently create candidate links or raise identity scores.
    The caller keeps the original graph for output/materialization.
    """
    alias_owners: dict[str, set[str]] = defaultdict(set)
    parsed: dict[str, list[str]] = {}
    for node, attributes in graph.nodes(data=True):
        node = str(node)
        aliases = parse_aliases(attributes.get("alternate_names"))
        parsed[node] = aliases
        for alias in aliases:
            normalized = normalize_name(alias)
            if normalized and normalized not in PLACEHOLDER_ALIASES:
                alias_owners[normalized].add(node)

    cleaned = graph.copy()
    removed = 0
    for node, attributes in cleaned.nodes(data=True):
        node = str(node)
        kept = []
        for alias in parsed[node]:
            normalized = normalize_name(alias)
            owners = alias_owners.get(normalized, set())
            ambiguous = len(owners) > 1
            if ambiguous:
                removed += 1
            else:
                kept.append(alias)
        attributes["alternate_names"] = json.dumps(kept, ensure_ascii=False)
    return cleaned, removed


def pair_features(graph: nx.Graph, left: str, right: str, candidate_evidence: dict,
                  entity_vectors: dict[str, np.ndarray],
                  description_char_cosine: float = 0.0) -> dict:
    a, b = graph.nodes[left], graph.nodes[right]
    left_name, right_name = normalize_name(left), normalize_name(right)
    left_tokens, right_tokens = _tokens(left_name), _tokens(right_name)
    token_intersection = len(left_tokens & right_tokens)
    token_union = len(left_tokens | right_tokens)
    token_jaccard = token_intersection / token_union if token_union else 0.0
    token_containment = (
        token_intersection / min(len(left_tokens), len(right_tokens))
        if left_tokens and right_tokens
        else 0.0
    )
    # Extraction prompts sometimes emit a literal "NONE" placeholder. Treat
    # placeholders as missing data, never as shared entity identity evidence.
    aliases_a = {
        normalize_name(v) for v in parse_aliases(a.get("alternate_names"))
        if normalize_name(v) not in PLACEHOLDER_ALIASES
    }
    aliases_b = {
        normalize_name(v) for v in parse_aliases(b.get("alternate_names"))
        if normalize_name(v) not in PLACEHOLDER_ALIASES
    }
    alias_tokens_a = set().union(*(_tokens(value) for value in aliases_a)) if aliases_a else set()
    alias_tokens_b = set().union(*(_tokens(value) for value in aliases_b)) if aliases_b else set()
    alias_token_union = alias_tokens_a | alias_tokens_b
    type_a = str(a.get("entity_type", "UNKNOWN")).strip().upper()
    type_b = str(b.get("entity_type", "UNKNOWN")).strip().upper()
    degree_a, degree_b = graph.degree[left], graph.degree[right]
    degree_ratio = min(degree_a, degree_b) / max(degree_a, degree_b) if max(degree_a, degree_b) else 1.0
    temporal = _temporal_status(a.get("time_range"), b.get("time_range"))
    geo_a = {normalize_name(v) for v in str(a.get("geo_location", "")).split("<SEP>") if v.strip()}
    geo_b = {normalize_name(v) for v in str(b.get("geo_location", "")).split("<SEP>") if v.strip()}
    geo_regions_a = _geo_regions(a.get("geo_location"))
    geo_regions_b = _geo_regions(b.get("geo_location"))
    vector_a = entity_vectors.get(left_name)
    vector_b = entity_vectors.get(right_name)
    vectors_present = vector_a is not None and vector_b is not None
    embedding_cosine = float(np.dot(vector_a, vector_b)) if vectors_present else 0.0
    sources_a = {part.strip() for part in str(a.get("source_id", "")).split("<SEP>") if part.strip()}
    sources_b = {part.strip() for part in str(b.get("source_id", "")).split("<SEP>") if part.strip()}
    shared_sources = sources_a & sources_b
    values = {
        "canonical_char_ratio": SequenceMatcher(None, left_name, right_name).ratio(),
        "canonical_token_jaccard": token_jaccard,
        "canonical_token_containment": token_containment,
        "identity_similarity": candidate_evidence["identity_similarity"],
        "alias_exact_overlap": float(bool(aliases_a & aliases_b)),
        "description_token_jaccard": _token_jaccard(str(a.get("description", "")), str(b.get("description", ""))),
        "neighborhood_similarity": candidate_evidence["neighborhood_similarity"],
        "shared_neighbor_count": float(candidate_evidence["shared_neighbor_count"]),
        "degree_ratio": degree_ratio,
        "same_type": float(type_a == type_b),
        "both_types_known": float(type_a not in {"", "UNKNOWN"} and type_b not in {"", "UNKNOWN"}),
        "temporal_overlap": float(temporal == "overlap"),
        "temporal_mismatch": float(temporal == "mismatch"),
        "geo_exact_overlap": float(bool(geo_a & geo_b)),
        "geo_disjoint": float(bool(geo_regions_a and geo_regions_b) and not bool(geo_regions_a & geo_regions_b)),
        "both_geos_known": float(bool(geo_regions_a and geo_regions_b)),
        "embedding_cosine": embedding_cosine,
        "both_embeddings_present": float(vectors_present),
        "source_shared_chunk_count": float(len(shared_sources)),
        "source_jaccard": len(shared_sources) / len(sources_a | sources_b) if sources_a or sources_b else 0.0,
        "source_disjoint": float(bool(sources_a and sources_b) and not shared_sources),
        "description_char_tfidf": description_char_cosine,
        "canonical_alias_match": float(left_name in aliases_b or right_name in aliases_a),
        "alias_token_jaccard": len(alias_tokens_a & alias_tokens_b) / len(alias_token_union) if alias_token_union else 0.0,
    }
    return values


def node_gold_ids(graph: nx.Graph, gold_path: Path) -> dict[str, set[str]]:
    surface_to_entity, _, _, _ = load_gold_surfaces(gold_path)
    result = {}
    for node, attrs in graph.nodes(data=True):
        surfaces = [str(node), *parse_aliases(attrs.get("alternate_names"))]
        result[str(node)] = {
            surface_to_entity[normalize_name(surface)]
            for surface in surfaces
            if normalize_name(surface) in surface_to_entity
        }
    return result


def make_pairs(graph: nx.Graph, gold_path: Path, threshold: float, min_shared: int,
               entity_vectors: dict[str, np.ndarray] | None = None) -> list[dict]:
    labels_by_node = node_gold_ids(graph, gold_path)
    candidate_graph, _ = sanitize_alias_placeholders(graph)
    candidate_graph, _ = sanitize_ambiguous_matching_aliases(candidate_graph)
    entity_vectors = entity_vectors or {}
    nodes = list(map(str, candidate_graph.nodes))
    descriptions = [str(candidate_graph.nodes[node].get("description", "")).replace("<SEP>", " ") for node in nodes]
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=50000,
        sublinear_tf=True, norm="l2",
    )
    description_matrix = char_vectorizer.fit_transform(descriptions)
    node_index = {node: index for index, node in enumerate(nodes)}
    rows = []
    for index, left in enumerate(nodes):
        for right in nodes[index + 1 :]:
            evidence = compatible_pair(candidate_graph, left, right, threshold, min_shared)
            if evidence is None:
                continue
            left_ids, right_ids = labels_by_node[left], labels_by_node[right]
            if left_ids and right_ids:
                label = int(bool(left_ids & right_ids))
                label_name = "same_entity" if label else "different_entity"
            else:
                label = None
                label_name = "unlabeled"
            rows.append({
                "left": left,
                "right": right,
                "label": label,
                "label_name": label_name,
                "left_gold_ids": sorted(left_ids),
                "right_gold_ids": sorted(right_ids),
                "evidence": evidence,
                "features": pair_features(
                    candidate_graph, left, right, evidence, entity_vectors,
                    float(description_matrix.getrow(node_index[left]).multiply(
                        description_matrix.getrow(node_index[right])
                    ).sum()),
                ),
            })
    return rows


def path_explanation(model: DecisionTreeClassifier, values: list[float]) -> tuple[list[str], float]:
    tree = model.tree_
    node = 0
    path = []
    while tree.children_left[node] != tree.children_right[node]:
        feature_idx = int(tree.feature[node])
        feature_name = FEATURES[feature_idx]
        value = values[feature_idx]
        threshold = float(tree.threshold[node])
        direction = "<=" if value <= threshold else ">"
        path.append(f"{feature_name}={value:.4f} {direction} {threshold:.4f}")
        node = tree.children_left[node] if value <= threshold else tree.children_right[node]
    counts = tree.value[node][0]
    total = float(sum(counts))
    positive_probability = float(counts[1] / total) if total else 0.0
    return path, positive_probability


def cluster_positive_pairs(nodes: list[str], accepted_pairs: list[dict],
                           link_support: float = 1.0,
                           merge_order: str = "identity") -> tuple[dict, list[dict]]:
    parent = {node: node for node in nodes}
    members = {node: {node} for node in nodes}
    pair_map = {frozenset((row["left"], row["right"])): row for row in accepted_pairs}
    tie_features = {
        "identity": ("identity_similarity", "canonical_char_ratio"),
        "lexical": ("canonical_char_ratio", "canonical_token_jaccard"),
        "description": ("description_token_jaccard", "identity_similarity"),
        "neighborhood": ("neighborhood_similarity", "shared_neighbor_count"),
        "degree": ("degree_ratio", "identity_similarity"),
    }
    first, second = tie_features[merge_order]
    ordered = sorted(
        accepted_pairs,
        key=lambda row: (row.get("decision_score", row["probability"]), row["features"][first], row["features"][second]),
        reverse=True,
    )

    def find(node):
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    merges = []
    for row in ordered:
        left_root, right_root = find(row["left"]), find(row["right"])
        if left_root == right_root:
            row["cluster_decision"] = "already_connected"
            continue
        cross = [pair_map.get(frozenset((left, right))) for left in members[left_root] for right in members[right_root]]
        supported = [item for item in cross if item is not None]
        actual_support = len(supported) / len(cross) if cross else 0.0
        if actual_support < link_support:
            row["cluster_decision"] = "blocked_cluster_support"
            row["cluster_support"] = actual_support
            continue
        root, other = sorted((left_root, right_root))
        left_members, right_members = sorted(members[root]), sorted(members[other])
        parent[other] = root
        members[root].update(members.pop(other))
        row["cluster_decision"] = "merged"
        merges.append({
            "left_cluster": left_members,
            "right_cluster": right_members,
            "tree_probability": row["probability"],
            "decision_score": row.get("decision_score", row["probability"]),
            "cluster_support": actual_support,
            "explanation": row["explanation"],
        })
    clusters = defaultdict(list)
    for node in nodes:
        clusters[find(node)].append(node)
    return dict(clusters), merges


def resolve_alias_collisions(baseline: nx.Graph, merged: nx.Graph,
                             node_mapping: dict[str, str]) -> int:
    """Keep each previously unique surface attached to its original entity cluster.

    Cluster materialization can copy an alias onto an unrelated node. Preserve
    the baseline owner when a surface was unique before deduplication; leave
    pre-existing ambiguous surfaces untouched.
    """
    baseline_owners: dict[str, set[str]] = defaultdict(set)
    for node, attrs in baseline.nodes(data=True):
        for surface in [str(node), *parse_aliases(attrs.get("alternate_names"))]:
            normalized = normalize_name(surface)
            if normalized:
                baseline_owners[normalized].add(str(node))

    unique_owner = {
        surface: node_mapping[next(iter(nodes))]
        for surface, nodes in baseline_owners.items()
        if len(nodes) == 1
    }
    removed = 0
    for node, attrs in merged.nodes(data=True):
        aliases = parse_aliases(attrs.get("alternate_names"))
        kept = []
        for alias in aliases:
            owner = unique_owner.get(normalize_name(alias))
            if owner is not None and owner != str(node):
                removed += 1
            else:
                kept.append(alias)
        attrs["alternate_names"] = json.dumps(kept, ensure_ascii=False)
    return removed


def evaluate_model(graph_path: Path, gold_path: Path, model: DecisionTreeClassifier, threshold: float,
                   min_shared: int, output_dir: Path, candidate_rows: list[dict] | None = None,
                   link_support: float = 1.0, merge_order: str = "identity") -> dict:
    graph, _ = sanitize_alias_placeholders(nx.read_graphml(graph_path))
    baseline_metrics = evaluate_graph(graph_path, gold_path)
    rows = candidate_rows or make_pairs(
        graph, gold_path, threshold, min_shared, load_entity_vectors(graph_path)
    )
    decisions = []
    accepted = []
    for row in rows:
        values = [float(row["features"][name]) for name in FEATURES]
        path, probability = path_explanation(model, values)
        alias_override = row["features"]["canonical_alias_match"] >= 1.0
        prediction = int(probability >= args.probability_threshold or alias_override)
        result = {
            **row,
            "probability": probability,
            "decision_score": 1.0 if alias_override else probability,
            "prediction": prediction,
            "decision_source": "canonical_alias_rule" if alias_override else "decision_tree",
            "explanation": "; ".join(path + (["canonical_alias_rule=exact_name_in_alias"] if alias_override else [])) if path or alias_override else "tree_root_leaf",
            "evidence_score": max(row["evidence"]["identity_similarity"], row["evidence"]["neighborhood_similarity"]),
            "cluster_decision": "model_reject",
        }
        decisions.append(result)
        if prediction:
            accepted.append(result)

    clusters, merge_log = cluster_positive_pairs(list(map(str, graph.nodes)), accepted, link_support, merge_order)
    merged_graph, node_mapping = materialize_clusters(graph, clusters)
    alias_collisions_removed = resolve_alias_collisions(graph, merged_graph, node_mapping)
    graph_path_out = output_dir / GRAPH_FILENAME
    nx.write_graphml(merged_graph, graph_path_out)
    result = evaluate_graph(graph_path_out, gold_path)
    return {
        "baseline": baseline_metrics,
        "method": result,
        "candidate_count": len(rows),
        "predicted_positive_pairs": len(accepted),
        "accepted_cluster_unions": len(merge_log),
        "alias_collisions_removed": alias_collisions_removed,
        "merge_log": merge_log,
        "decision_rows": decisions,
    }


def _short_metrics(metrics: dict) -> dict:
    return {key: metrics.get(key) for key in (
        "nodes", "edges", "gold_entities_represented", "gold_surface_forms_represented",
        "gold_mentions_represented", "pairwise_precision", "pairwise_recall", "pairwise_f1",
    )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-graph", type=Path, required=True)
    parser.add_argument("--gold-entities", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--min-shared-neighbors", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--probability-threshold", type=float, default=0.5)
    parser.add_argument("--positive-class-weight", type=float,
                        help="Optional weight for positive duplicate pairs; defaults to sklearn's balanced weights.")
    parser.add_argument("--link-support", type=float, default=1.0,
                        help="Minimum fraction of cross-cluster pairs predicted positive (1.0 is strict complete-link).")
    parser.add_argument("--merge-order", choices=("identity", "lexical", "description", "neighborhood", "degree"),
                        default="identity", help="Tie-break feature when candidate pairs have the same tree probability.")
    parser.add_argument("--use-entity-embeddings", action="store_true",
                        help="Include already-stored MiniRAG entity vectors as a feature; performs no embedding call.")
    parser.add_argument("--output-dir", type=Path, required=True)
    global args
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    graph, placeholder_aliases_removed = sanitize_alias_placeholders(nx.read_graphml(args.baseline_graph))
    _, ambiguous_aliases_removed = sanitize_ambiguous_matching_aliases(graph)
    feature_start = time.perf_counter()
    entity_vectors = load_entity_vectors(args.baseline_graph) if args.use_entity_embeddings else {}
    rows = make_pairs(graph, args.gold_entities, args.threshold, args.min_shared_neighbors, entity_vectors)
    feature_seconds = time.perf_counter() - feature_start
    labeled = [row for row in rows if row["label"] is not None]
    labels = [row["label"] for row in labeled]
    if len(set(labels)) < 2:
        raise ValueError("Need both positive and negative labeled candidate pairs to train a tree")
    class_weight = (
        "balanced" if args.positive_class_weight is None
        else {0: 1.0, 1: args.positive_class_weight}
    )
    model = DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight=class_weight,
        random_state=17,
    )
    fit_start = time.perf_counter()
    model.fit([[row["features"][key] for key in FEATURES] for row in labeled], labels)
    fit_seconds = time.perf_counter() - fit_start
    decision_start = time.perf_counter()
    evaluation = evaluate_model(
        args.baseline_graph, args.gold_entities, model,
        args.threshold, args.min_shared_neighbors, args.output_dir,
        candidate_rows=rows,
        link_support=args.link_support,
        merge_order=args.merge_order,
    )
    decision_seconds = time.perf_counter() - decision_start

    with (args.output_dir / "decision_log.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["left", "right", "label_name", "prediction", "probability", "decision_source", "cluster_decision", "explanation", *FEATURES]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in evaluation["decision_rows"]:
            writer.writerow({key: row.get(key) if key not in FEATURES else row["features"][key] for key in columns})
    (args.output_dir / "tree.txt").write_text(export_text(model, feature_names=FEATURES), encoding="utf-8")
    (args.output_dir / "tree.dot").write_text(
        export_graphviz(model, feature_names=FEATURES, filled=True, rounded=True),
        encoding="utf-8",
    )
    (args.output_dir / "merge_log.json").write_text(json.dumps(evaluation["merge_log"], ensure_ascii=False, indent=2), encoding="utf-8")

    node_count = graph.number_of_nodes()
    reduction = 1 - evaluation["method"]["nodes"] / node_count
    metadata = {
        "method": "NDAKG-fuzzy-decision-tree",
        "baseline_graph": str(args.baseline_graph),
        "gold_entities": str(args.gold_entities),
        "candidate_rule": {"threshold": args.threshold, "min_shared_neighbors": args.min_shared_neighbors},
        "tree": {"max_depth": args.max_depth, "min_samples_leaf": args.min_samples_leaf,
                 "class_weight": class_weight, "probability_threshold": args.probability_threshold,
                 "link_support": args.link_support, "merge_order": args.merge_order},
        "candidate_pairs": len(rows),
        "labeled_candidate_pairs": len(labeled),
        "positive_labeled_pairs": sum(labels),
        "negative_labeled_pairs": len(labels) - sum(labels),
        "unlabeled_candidate_pairs": len(rows) - len(labeled),
        "entity_vectors_loaded": len(entity_vectors),
        "placeholder_aliases_removed_from_working_graph": placeholder_aliases_removed,
        "ambiguous_aliases_removed_from_matching_evidence": ambiguous_aliases_removed,
        "entity_embeddings_feature_enabled": args.use_entity_embeddings,
        "predicted_positive_pairs": evaluation["predicted_positive_pairs"],
        "accepted_cluster_unions": evaluation["accepted_cluster_unions"],
        "alias_collisions_removed": evaluation["alias_collisions_removed"],
        "node_reduction_fraction": reduction,
        "llm_calls": 0,
        "timing_seconds": {
            "candidate_and_feature_generation": feature_seconds,
            "tree_fit": fit_seconds,
            "prediction_clustering_and_evaluation": decision_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "tree_text": (args.output_dir / "tree.txt").read_text(encoding="utf-8"),
        "baseline_metrics": _short_metrics(evaluation["baseline"]),
        "method_metrics": _short_metrics(evaluation["method"]),
        "evaluation_limit": "The decision tree is trained and reported on this dataset's labeled candidate pairs; pair-level generalization requires a separate held-out corpus or grouped validation.",
    }
    (args.output_dir / "results.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
