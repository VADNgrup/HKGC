"""Nested leave-one-article-out evaluation for NDAKG's explainable tree."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reproduce.common.run_entity_dedup_eval import normalize_name, parse_aliases
from reproduce.ndakg_lopa.run_ndakg_decision_tree import (
    FEATURES,
    cluster_positive_pairs,
    load_entity_vectors,
    make_pairs,
    node_gold_ids,
    path_explanation,
    resolve_alias_collisions,
    sanitize_alias_placeholders,
    sanitize_ambiguous_matching_aliases,
)
from reproduce.ndakg_lopa.run_ndakg_article_cv import _subset_gold
from reproduce.ndakg_lopa.run_ndakg_graph_ops import materialize_clusters


CONFIGS = [
    {"name": "d8_w20_p07_s100", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 1.0},
    {"name": "d8_w20_p05_s100", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.5, "link_support": 1.0},
    {"name": "d6_w20_p07_s100", "max_depth": 6, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 1.0},
    {"name": "d6_w20_p05_s100", "max_depth": 6, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.5, "link_support": 1.0},
    {"name": "d8_w32_p07_s100", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 1.0},
    {"name": "d8_w14_p07_s100", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 14.0, "probability_threshold": 0.7, "link_support": 1.0},
    {"name": "d8_w20_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d6_w20_p07_s050", "max_depth": 6, "min_samples_leaf": 2, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w20_p07_s075", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d6_w20_p07_s075", "max_depth": 6, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d8_w24_p07_s075", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 24.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d8_w18_p07_s075", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 18.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d8_w20_p07_s060", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.6},
    {"name": "d6_w20_p07_s060", "max_depth": 6, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.6},
    {"name": "d8_w20_p03_s075", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.3, "link_support": 0.75},
    {"name": "d8_w20_p03_s060", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.3, "link_support": 0.6},
    {"name": "d8_w32_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d6_w32_p07_s050", "max_depth": 6, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w24_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 24.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w14_p05_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 14.0, "probability_threshold": 0.5, "link_support": 0.5},
    {"name": "d8_w24_p07_s060", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 24.0, "probability_threshold": 0.7, "link_support": 0.6},
    {"name": "d8_w20_p07_s035_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.35, "geo_veto": True},
    {"name": "d8_w20_p07_s045_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.45, "geo_veto": True},
    {"name": "d8_w20_p07_s050_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5, "geo_veto": True},
    {"name": "d8_w20_p07_s060_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.6, "geo_veto": True},
    {"name": "d8_w02_p05_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 2.0, "probability_threshold": 0.5, "link_support": 0.5},
    {"name": "d8_w02_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 2.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w04_p05_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 4.0, "probability_threshold": 0.5, "link_support": 0.5},
    {"name": "d8_w04_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 4.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w08_p05_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 8.0, "probability_threshold": 0.5, "link_support": 0.5},
    {"name": "d8_w08_p07_s050", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 8.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w20_p07_s035_type_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.35, "type_veto": True},
    {"name": "d8_w20_p07_s050_type_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5, "type_veto": True},
    {"name": "d8_w20_p07_s060_type_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.6, "type_veto": True},
    {"name": "d8_w20_p07_s075_type_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75, "type_veto": True},
    {"name": "d8_w32_p07_s035_type_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.35, "type_veto": True, "geo_veto": True},
    {"name": "d8_w32_p07_s050_type_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.5, "type_veto": True, "geo_veto": True},
    {"name": "d8_w32_p07_s060_type_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.6, "type_veto": True, "geo_veto": True},
    {"name": "d8_w32_p07_s075_type_geo_veto", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.75, "type_veto": True, "geo_veto": True},
    {"name": "d8_w32_p07_s050_identity_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.5, "merge_order": "identity"},
    {"name": "d8_w32_p07_s060_identity_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.6, "merge_order": "identity"},
    {"name": "d8_w32_p07_s075_identity_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.75, "merge_order": "identity"},
    {"name": "d8_w32_p07_s100_identity_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 1.0, "merge_order": "identity"},
    {"name": "d8_w32_p07_s050_lexical_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.5, "merge_order": "lexical"},
    {"name": "d8_w32_p07_s060_lexical_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.6, "merge_order": "lexical"},
    {"name": "d8_w32_p07_s075_lexical_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 0.75, "merge_order": "lexical"},
    {"name": "d8_w32_p07_s100_lexical_order", "max_depth": 8, "min_samples_leaf": 5, "positive_weight": 32.0, "probability_threshold": 0.7, "link_support": 1.0, "merge_order": "lexical"},
    {"name": "d3_w20_l10_p07_s050", "max_depth": 3, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d3_w20_l15_p07_s050", "max_depth": 3, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d6_w20_l10_p07_s050", "max_depth": 6, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d6_w20_l15_p07_s050", "max_depth": 6, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w20_l10_p07_s050", "max_depth": 8, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d8_w20_l15_p07_s050", "max_depth": 8, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.5},
    {"name": "d3_w20_l10_p07_s075", "max_depth": 3, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d3_w20_l15_p07_s075", "max_depth": 3, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d6_w20_l10_p07_s075", "max_depth": 6, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d6_w20_l15_p07_s075", "max_depth": 6, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d8_w20_l10_p07_s075", "max_depth": 8, "min_samples_leaf": 10, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
    {"name": "d8_w20_l15_p07_s075", "max_depth": 8, "min_samples_leaf": 15, "positive_weight": 20.0, "probability_threshold": 0.7, "link_support": 0.75},
]


def train_ids_for_rows(rows: list[dict], train_gold_ids: set[str]) -> tuple[list[dict], list[int]]:
    selected, labels = [], []
    for row in rows:
        left = set(row["left_gold_ids"]) & train_gold_ids
        right = set(row["right_gold_ids"]) & train_gold_ids
        if left and right:
            selected.append(row)
            labels.append(int(bool(left & right)))
    return selected, labels


def fuzzy_components(features: dict, config: dict | None = None) -> tuple[float, float, float, float]:
    """Return name, alias, context, and weighted fuzzy identity scores."""
    name_score = (
        0.60 * features["identity_similarity"]
        + 0.40 * features["canonical_char_ratio"]
    )
    alias_score = max(
        features["canonical_alias_match"],
        features["alias_exact_overlap"],
        features["alias_token_jaccard"],
    )
    description = max(
        features["description_char_tfidf"],
        features["description_token_jaccard"],
    )
    context_score = 0.70 * description + 0.30 * features["neighborhood_similarity"]
    weights = (config or {}).get("fuzzy_weights", (0.50, 0.30, 0.20))
    score = weights[0] * name_score + weights[1] * alias_score + weights[2] * context_score
    return name_score, alias_score, context_score, score


def fuzzy_explanation(features: dict, config: dict) -> tuple[list[str], float]:
    weights = config.get("fuzzy_weights", (0.50, 0.30, 0.20))
    name_score, alias_score, context_score, score = fuzzy_components(features, config)
    threshold = config["probability_threshold"]
    path = [
        f"name_fuzzy={name_score:.4f}",
        f"alias_fuzzy={alias_score:.4f}",
        f"context_fuzzy={context_score:.4f}",
        f"fuzzy_weights=name:{weights[0]:.2f},alias:{weights[1]:.2f},context:{weights[2]:.2f}",
        f"weighted_fuzzy_score={score:.4f} {'>' if score >= threshold else '<='} threshold={threshold:.4f}",
    ]
    return path, score


def fit_tree(rows: list[dict], train_gold_ids: set[str], config: dict) -> tuple[DecisionTreeClassifier | None, int, int]:
    training_rows, labels = train_ids_for_rows(rows, train_gold_ids)
    if len(set(labels)) < 2:
        raise ValueError(f"Training fold has one class only: {Counter(labels)}")
    if config.get("classifier") == "fuzzy":
        return None, len(labels), sum(labels)
    model = DecisionTreeClassifier(
        max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"],
        class_weight={0: 1.0, 1: config["positive_weight"]},
        random_state=17,
    )
    model.fit([[row["features"][name] for name in FEATURES] for row in training_rows], labels)
    return model, len(labels), sum(labels)


def predict_graph(graph: nx.Graph, rows: list[dict], model: DecisionTreeClassifier | None,
                  config: dict) -> tuple[nx.Graph, list[dict], list[dict], int]:
    accepted, decisions = [], []
    for row in rows:
        values = [float(row["features"][name]) for name in FEATURES]
        if config.get("classifier") == "fuzzy":
            path, probability = fuzzy_explanation(row["features"], config)
        else:
            path, probability = path_explanation(model, values)
        alias_override = row["features"]["canonical_alias_match"] >= 1.0
        fuzzy_guard_threshold = config.get("fuzzy_guard_threshold")
        fuzzy_guard_score = None
        fuzzy_guard_path = []
        if fuzzy_guard_threshold is not None:
            guard_config = {**config, "probability_threshold": fuzzy_guard_threshold}
            fuzzy_guard_path, fuzzy_guard_score = fuzzy_explanation(row["features"], guard_config)
        geo_veto = bool(config.get("geo_veto") and row["features"]["geo_disjoint"] >= 1.0 and not alias_override)
        type_veto = bool(config.get("type_veto") and row["features"]["both_types_known"] >= 1.0
                         and row["features"]["same_type"] < 0.5 and not alias_override)
        temporal_veto = bool(config.get("temporal_veto") and row["features"]["temporal_mismatch"] >= 1.0
                             and not alias_override)
        guard_pass = fuzzy_guard_score is None or fuzzy_guard_score >= fuzzy_guard_threshold
        model_accept = (probability >= config["probability_threshold"] and guard_pass) or alias_override
        veto_reason = (
            "type_conflict_veto=both_known_types_differ" if type_veto else
            "geo_conflict_veto=specific_regions_disjoint" if geo_veto else
            "temporal_conflict_veto=non_overlapping_ranges" if temporal_veto else None
        )
        item = {
            **row,
            "probability": probability,
            "decision_score": 1.0 if alias_override else probability,
            "prediction": int(model_accept and not (geo_veto or type_veto or temporal_veto)),
            "decision_source": "type_conflict_veto" if type_veto else ("geo_conflict_veto" if geo_veto else ("temporal_conflict_veto" if temporal_veto else ("canonical_alias_rule" if alias_override else ("fuzzy_rule" if config.get("classifier") == "fuzzy" else ("tree_fuzzy_guard" if fuzzy_guard_threshold is not None else "decision_tree"))))),
            "explanation": "; ".join(path + fuzzy_guard_path + (["canonical_alias_rule=exact_name_in_alias"] if alias_override else []) + ([veto_reason] if veto_reason else [])) if path or fuzzy_guard_path or alias_override or veto_reason else "tree_root_leaf",
            "evidence_score": max(row["evidence"]["identity_similarity"], row["evidence"]["neighborhood_similarity"]),
            "cluster_decision": "type_conflict_veto" if type_veto else ("geo_conflict_veto" if geo_veto else ("temporal_conflict_veto" if temporal_veto else "model_reject")),
        }
        decisions.append(item)
        if item["prediction"]:
            accepted.append(item)
    clusters, merge_log = cluster_positive_pairs(
        list(map(str, graph.nodes)), accepted,
        config["link_support"], config.get("merge_order", "neighborhood"),
    )
    result, mapping = materialize_clusters(graph, clusters)
    collisions_removed = resolve_alias_collisions(graph, result, mapping)
    return result, merge_log, decisions, collisions_removed


def compact(metrics: dict) -> dict:
    keys = ("nodes", "edges", "gold_entities_represented", "gold_surface_forms_represented",
            "gold_mentions_represented", "evaluated_mention_pairs", "tp", "fp_false_merge",
            "fn_missed_merge", "pairwise_precision", "pairwise_recall", "pairwise_f1")
    return {key: metrics.get(key) for key in keys}


def evaluate_graph_fast(graph: nx.Graph, gold_subset: dict) -> dict:
    """Pairwise metrics equivalent to evaluate_graph, without O(m^2) pair loops.

    The inner nested-CV search evaluates many temporary graphs. Pair counts can
    be computed from gold/predicted cluster sizes and their intersections,
    avoiding both GraphML round-trips and enumerating every mention pair.
    """
    surface_to_entity = {}
    gold_entities = set()
    gold_mentions = []
    for entity in gold_subset["entities"]:
        entity_id = entity["id"]
        gold_entities.add(entity_id)
        for surface in [entity["name"], *entity.get("alias", [])]:
            normalized = normalize_name(surface)
            previous = surface_to_entity.get(normalized)
            if previous is not None and previous != entity_id:
                raise ValueError(f"Gold surface {surface!r} belongs to both {previous} and {entity_id}")
            surface_to_entity[normalized] = entity_id
        for mention in entity.get("mentions", []):
            gold_mentions.append({
                "id": mention["id"],
                "surface": mention["surface"],
                "gold_entity_id": entity_id,
            })

    surface_to_nodes = defaultdict(set)
    for node_id, attributes in graph.nodes(data=True):
        node_key = str(node_id)
        for surface in [node_key, *parse_aliases(attributes.get("alternate_names"))]:
            normalized = normalize_name(surface)
            if normalized in surface_to_entity:
                surface_to_nodes[normalized].add(node_key)

    represented_mentions = []
    represented_surfaces = {
        surface: next(iter(node_ids))
        for surface, node_ids in surface_to_nodes.items() if len(node_ids) == 1
    }
    ambiguous = [surface for surface, node_ids in surface_to_nodes.items() if len(node_ids) > 1]
    for mention in gold_mentions:
        node_ids = surface_to_nodes.get(normalize_name(mention["surface"]), set())
        if len(node_ids) == 1:
            represented_mentions.append((mention["gold_entity_id"], next(iter(node_ids))))

    gold_counts, predicted_counts, cell_counts = Counter(), Counter(), Counter()
    for gold_id, predicted_node in represented_mentions:
        gold_counts[gold_id] += 1
        predicted_counts[predicted_node] += 1
        cell_counts[(gold_id, predicted_node)] += 1
    choose_two = lambda count: count * (count - 1) // 2
    tp = sum(choose_two(count) for count in cell_counts.values())
    gold_positive = sum(choose_two(count) for count in gold_counts.values())
    predicted_positive = sum(choose_two(count) for count in predicted_counts.values())
    fp = predicted_positive - tp
    fn = gold_positive - tp
    precision = tp / predicted_positive if predicted_positive else (0.0 if gold_positive else None)
    recall = tp / gold_positive if gold_positive else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    represented_entities = {gold_id for gold_id, _ in represented_mentions}
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "gold_entities_total": len(gold_entities),
        "gold_entities_represented": len(represented_entities),
        "gold_surface_forms_represented": len(represented_surfaces),
        "gold_mentions_represented": len(represented_mentions),
        "gold_surface_forms_ambiguous": len(ambiguous),
        "evaluated_mention_pairs": choose_two(len(represented_mentions)),
        "gold_positive_pairs_evaluated": gold_positive,
        "predicted_positive_pairs": predicted_positive,
        "tp": tp,
        "fp_false_merge": fp,
        "fn_missed_merge": fn,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
    }


def restrict_gold_to_baseline_coverage(gold_subset: dict, baseline_graph: nx.Graph) -> dict:
    """Return article annotations restricted to mentions represented by MiniRAG.

    This gives the baseline and deduplicated graph the same mention universe for
    pairwise F1, while full-coverage metrics can still be reported separately.
    """
    gold_surfaces = {
        normalize_name(surface)
        for entity in gold_subset["entities"]
        for surface in [entity["name"], *entity.get("alias", [])]
    }
    surface_to_nodes = defaultdict(set)
    for node, attributes in baseline_graph.nodes(data=True):
        for surface in [str(node), *parse_aliases(attributes.get("alternate_names"))]:
            normalized = normalize_name(surface)
            if normalized in gold_surfaces:
                surface_to_nodes[normalized].add(str(node))
    represented = {surface for surface, nodes in surface_to_nodes.items() if len(nodes) == 1}

    restricted = dict(gold_subset)
    restricted["entities"] = []
    for entity in gold_subset["entities"]:
        copied = dict(entity)
        copied["mentions"] = [
            mention for mention in entity.get("mentions", [])
            if normalize_name(mention["surface"]) in represented
        ]
        restricted["entities"].append(copied)
    return restricted


def aggregate_micro(results: list[dict], field: str) -> dict:
    sums = {key: sum(int(row[field].get(key, 0) or 0) for row in results)
            for key in ("tp", "fp_false_merge", "fn_missed_merge", "evaluated_mention_pairs")}
    tp, fp, fn = sums["tp"], sums["fp_false_merge"], sums["fn_missed_merge"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    sums.update({"pairwise_precision": p, "pairwise_recall": r,
                 "pairwise_f1": 2 * p * r / (p + r) if p + r else 0.0})
    return sums


def write_decisions(directory: Path, decisions: list[dict]) -> None:
    with (directory / "decision_log.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["left", "right", "label_name", "prediction", "probability", "decision_source", "cluster_decision", "explanation"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in decisions:
            writer.writerow({key: row.get(key) for key in fields})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-graph", required=True, type=Path)
    parser.add_argument("--cra-graph", type=Path, help="Optional CRA-v2 output graph to score on the same outer folds.")
    parser.add_argument("--gold-entities", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--candidate-threshold", type=float, default=0.3)
    parser.add_argument("--min-shared-neighbors", type=int, default=1)
    parser.add_argument(
        "--use-entity-embeddings", action="store_true",
        help="Use vectors already stored beside the baseline graph; makes no embedding request.",
    )
    parser.add_argument(
        "--selection-criterion", choices=("micro", "micro-and-macro"), default="micro",
        help="Select the largest-reduction config whose inner pooled micro F1 meets MiniRAG; "
             "optionally require macro F1 to meet MiniRAG too.",
    )
    parser.add_argument(
        "--selection-scope", choices=("common", "full"), default="common",
        help="Use the MiniRAG-covered mention intersection (common) or each graph's full "
             "represented mention set (full) when selecting configurations.",
    )
    parser.add_argument(
        "--search-grid", choices=("primary21", "expanded59", "fuzzy12", "fuzzyveto24", "fuzzyweight48", "hybrid15", "loose6", "frontier54", "aggressive36"), default="expanded59",
        help="Select the primary or expanded tree, fuzzy-rule variants, or targeted tree frontiers.",
    )
    args = parser.parse_args()

    fuzzy_configs = [
        {"name": f"fuzzy_t{threshold:02d}_s{support:02d}", "classifier": "fuzzy",
         "probability_threshold": threshold / 100, "link_support": support / 100,
         "merge_order": "identity"}
        for threshold in (35, 45, 55, 65, 75, 85)
        for support in (50, 75)
    ]
    fuzzy_veto_configs = [
        {"name": f"fuzzy_veto_t{threshold:02d}_s{support:02d}", "classifier": "fuzzy",
         "probability_threshold": threshold / 100, "link_support": support / 100,
         "merge_order": "identity", "type_veto": True, "temporal_veto": True}
        for threshold in (40, 45, 50, 55, 60, 65, 70, 75)
        for support in (35, 50, 65)
    ]
    fuzzy_weight_sets = (
        (0.70, 0.20, 0.10),
        (0.50, 0.40, 0.10),
        (0.40, 0.50, 0.10),
        (0.45, 0.25, 0.30),
    )
    fuzzy_weight_configs = [
        {"name": f"fuzzy_w{int(100*n)}_{int(100*a)}_{int(100*c)}_t{threshold:02d}_s{support:02d}",
         "classifier": "fuzzy", "fuzzy_weights": (n, a, c),
         "probability_threshold": threshold / 100, "link_support": support / 100,
         "merge_order": "identity"}
        for n, a, c in fuzzy_weight_sets
        for threshold in (40, 50, 60, 70)
        for support in (35, 50, 75)
    ]
    hybrid_configs = [
        {"name": f"hybrid_d{depth}_w{weight}_g{guard:02d}", "max_depth": depth,
         "min_samples_leaf": 5, "positive_weight": float(weight),
         "probability_threshold": 0.7, "link_support": 0.5,
         "fuzzy_guard_threshold": guard / 100}
        for depth, weight in ((6, 20), (8, 20), (8, 32))
        for guard in (35, 45, 55, 65, 75)
    ]
    loose_configs = [
        {"name": f"loose_d8_w{weight}_s{int(support*100):02d}", "max_depth": 8,
         "min_samples_leaf": 5, "positive_weight": float(weight),
         "probability_threshold": 0.7, "link_support": support}
        for weight in (14, 20, 32)
        for support in (0.35, 0.40)
    ]
    frontier_configs = [
        {"name": f"frontier_d8_w{weight}_p{int(threshold*100):02d}_s{int(support*100):02d}",
         "max_depth": 8, "min_samples_leaf": 5, "positive_weight": float(weight),
         "probability_threshold": threshold, "link_support": support}
        for weight in (2, 4, 8, 14, 20, 32)
        for threshold in (0.5, 0.7, 0.9)
        for support in (0.25, 0.35, 0.45)
    ]
    aggressive_configs = [
        {"name": f"aggressive_d8_w{weight}_p{int(threshold*100):02d}_s{int(support*100):02d}",
         "max_depth": 8, "min_samples_leaf": 5, "positive_weight": float(weight),
         "probability_threshold": threshold, "link_support": support}
        for weight in (32, 48, 64, 96)
        for threshold in (0.4, 0.55, 0.7)
        for support in (0.15, 0.25, 0.35)
    ]
    configs = (CONFIGS[:21] if args.search_grid == "primary21"
               else fuzzy_configs if args.search_grid == "fuzzy12"
               else fuzzy_veto_configs if args.search_grid == "fuzzyveto24"
               else fuzzy_weight_configs if args.search_grid == "fuzzyweight48"
               else hybrid_configs if args.search_grid == "hybrid15"
               else loose_configs if args.search_grid == "loose6"
               else frontier_configs if args.search_grid == "frontier54"
               else aggressive_configs if args.search_grid == "aggressive36" else CONFIGS)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    gold = json.loads(args.gold_entities.read_text(encoding="utf-8"))
    article_ids = gold.get("article_ids", [])
    entity_articles = {entity["id"]: set(entity.get("article_ids", [])) for entity in gold["entities"]}
    all_gold_ids = set(entity_articles)
    graph, placeholder_aliases_removed = sanitize_alias_placeholders(
        nx.read_graphml(args.baseline_graph)
    )
    cra_graph = nx.read_graphml(args.cra_graph) if args.cra_graph else None
    _, ambiguous_aliases_removed = sanitize_ambiguous_matching_aliases(graph)
    start = time.perf_counter()
    entity_vectors = load_entity_vectors(args.baseline_graph) if args.use_entity_embeddings else {}
    rows = make_pairs(
        graph, args.gold_entities, args.candidate_threshold,
        args.min_shared_neighbors, entity_vectors,
    )
    feature_seconds = time.perf_counter() - start

    gold_subsets = {article_id: _subset_gold(gold, article_id) for article_id in article_ids}
    full_baseline_scores = {
        article_id: evaluate_graph_fast(graph, gold_subsets[article_id])
        for article_id in article_ids
    }
    common_gold_subsets = {
        article_id: restrict_gold_to_baseline_coverage(gold_subsets[article_id], graph)
        for article_id in article_ids
    }
    baseline_scores = {
        article_id: evaluate_graph_fast(graph, common_gold_subsets[article_id])
        for article_id in article_ids
    }
    cra_scores = {
        article_id: evaluate_graph_fast(cra_graph, common_gold_subsets[article_id])
        for article_id in article_ids
    } if cra_graph is not None else {}

    timings = {
        "inner_tree_fit_seconds": 0.0,
        "inner_prediction_and_clustering_seconds": 0.0,
        "inner_pairwise_evaluation_seconds": 0.0,
        "outer_tree_fit_seconds": 0.0,
        "outer_prediction_and_clustering_seconds": 0.0,
        "outer_pairwise_evaluation_seconds": 0.0,
    }
    outer_results = {}
    for outer_article in article_ids:
        outer_test_ids = {entity_id for entity_id, articles in entity_articles.items() if outer_article in articles}
        outer_train_ids = all_gold_ids - outer_test_ids
        inner_articles = [article for article in article_ids if article != outer_article]
        inner_scores = {config["name"]: [] for config in configs}

        for inner_article in inner_articles:
            inner_val_ids = {entity_id for entity_id, articles in entity_articles.items()
                             if inner_article in articles and entity_id in outer_train_ids}
            inner_train_ids = outer_train_ids - inner_val_ids
            for config in configs:
                phase_start = time.perf_counter()
                model, _, _ = fit_tree(rows, inner_train_ids, config)
                timings["inner_tree_fit_seconds"] += time.perf_counter() - phase_start
                phase_start = time.perf_counter()
                predicted_graph, _, _, _ = predict_graph(graph, rows, model, config)
                timings["inner_prediction_and_clustering_seconds"] += time.perf_counter() - phase_start
                phase_start = time.perf_counter()
                metrics = evaluate_graph_fast(predicted_graph, common_gold_subsets[inner_article])
                full_metrics = evaluate_graph_fast(predicted_graph, gold_subsets[inner_article])
                timings["inner_pairwise_evaluation_seconds"] += time.perf_counter() - phase_start
                inner_scores[config["name"]].append({
                    "metrics": metrics,
                    "full_metrics": full_metrics,
                    "reduction": 1 - metrics["nodes"] / graph.number_of_nodes(),
                })
            print(f"outer={outer_article} inner={inner_article} sensitivity-fold-complete", flush=True)

        candidate_rows = []
        selection_baseline_scores = (
            baseline_scores if args.selection_scope == "common" else full_baseline_scores
        )
        for config in configs:
            scores = inner_scores[config["name"]]
            baseline_micro = aggregate_micro(
                [{"baseline": compact(selection_baseline_scores[article])} for article in inner_articles],
                "baseline",
            )
            method_micro = aggregate_micro(
                [{"method": compact(score["metrics"] if args.selection_scope == "common"
                                     else score["full_metrics"])} for score in scores], "method"
            )
            baseline_macro = sum(
                selection_baseline_scores[article]["pairwise_f1"] for article in inner_articles
            ) / len(inner_articles)
            method_macro = sum(
                (score["metrics"] if args.selection_scope == "common" else score["full_metrics"])["pairwise_f1"]
                for score in scores
            ) / len(scores)
            mean_reduction = sum(score["reduction"] for score in scores) / len(scores)
            micro_eligible = method_micro["pairwise_f1"] >= baseline_micro["pairwise_f1"]
            macro_eligible = method_macro >= baseline_macro
            candidate_rows.append({
                "config": config,
                "micro_f1": method_micro["pairwise_f1"],
                "baseline_micro_f1": baseline_micro["pairwise_f1"],
                "macro_f1": method_macro,
                "baseline_macro_f1": baseline_macro,
                "mean_reduction": mean_reduction,
                "micro_eligible": micro_eligible,
                "macro_eligible": macro_eligible,
                "selection_scope": args.selection_scope,
                "eligible": micro_eligible and (
                    args.selection_criterion == "micro" or macro_eligible
                ),
            })
        eligible = [row for row in candidate_rows if row["eligible"]]
        if eligible:
            selected = max(eligible, key=lambda row: (row["mean_reduction"], row["micro_f1"]))
            selection_rule = (
                f"max_reduction_subject_to_inner_{args.selection_scope}_micro_f1_at_least_baseline"
                if args.selection_criterion == "micro"
                else f"max_reduction_subject_to_inner_{args.selection_scope}_micro_and_macro_f1_at_least_baseline"
            )
        else:
            if args.selection_criterion == "micro":
                selected = max(candidate_rows, key=lambda row: (row["micro_f1"], row["mean_reduction"]))
                selection_rule = f"max_inner_{args.selection_scope}_micro_f1_no_config_met_baseline"
            else:
                selected = max(candidate_rows, key=lambda row: (row["macro_f1"], row["micro_f1"], row["mean_reduction"]))
                selection_rule = f"max_inner_{args.selection_scope}_macro_f1_no_config_met_both_baselines"
        config = selected["config"]

        phase_start = time.perf_counter()
        model, train_pairs, train_positive = fit_tree(rows, outer_train_ids, config)
        timings["outer_tree_fit_seconds"] += time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        output_graph, merge_log, decisions, alias_removed = predict_graph(graph, rows, model, config)
        timings["outer_prediction_and_clustering_seconds"] += time.perf_counter() - phase_start
        fold_dir = args.output_dir / outer_article
        fold_dir.mkdir(parents=True, exist_ok=False)
        graph_out = fold_dir / "graph_chunk_entity_relation.graphml"
        nx.write_graphml(output_graph, graph_out)
        phase_start = time.perf_counter()
        method_metrics = evaluate_graph_fast(output_graph, common_gold_subsets[outer_article])
        method_full_metrics = evaluate_graph_fast(output_graph, gold_subsets[outer_article])
        timings["outer_pairwise_evaluation_seconds"] += time.perf_counter() - phase_start
        baseline_metrics = baseline_scores[outer_article]
        baseline_full_metrics = full_baseline_scores[outer_article]
        write_decisions(fold_dir, decisions)
        (fold_dir / "merge_log.json").write_text(json.dumps(merge_log, ensure_ascii=False, indent=2), encoding="utf-8")
        if model is None:
            fuzzy_weights = config.get("fuzzy_weights", (0.50, 0.30, 0.20))
            tree_text = (
                "NDAKG fuzzy rule model\n"
                f"score = {fuzzy_weights[0]:.2f} * name_fuzzy + {fuzzy_weights[1]:.2f} * alias_fuzzy + {fuzzy_weights[2]:.2f} * context_fuzzy\n"
                "name_fuzzy = 0.60 * identity_similarity + 0.40 * canonical_char_ratio\n"
                "alias_fuzzy = max(canonical_alias_match, alias_exact_overlap, alias_token_jaccard)\n"
                "context_fuzzy = 0.70 * max(description_char_tfidf, description_token_jaccard) "
                "+ 0.30 * neighborhood_similarity\n"
                f"selected_threshold = {config['probability_threshold']:.2f}\n"
            )
            tree_dot = (
                'digraph FuzzyRules {\n  rankdir=TB; node [shape=box, style=rounded, fontname="Helvetica"];\n'
                '  name [label="name fuzzy\\n0.60 identity + 0.40 char ratio"];\n'
                '  alias [label="alias fuzzy\\nmax exact / token overlap"];\n'
                '  context [label="context fuzzy\\n0.70 description + 0.30 neighborhood"];\n'
                f'  score [label="score\\n{fuzzy_weights[0]:.2f} name + {fuzzy_weights[1]:.2f} alias + {fuzzy_weights[2]:.2f} context"];\n'
                f'  decide [label="merge if score >= {config["probability_threshold"]:.2f}"];\n'
                '  name -> score; alias -> score; context -> score; score -> decide;\n}\n'
            )
        else:
            tree_text = export_text(model, feature_names=FEATURES)
            tree_dot = export_graphviz(model, feature_names=FEATURES, filled=True, rounded=True)
            if config.get("fuzzy_guard_threshold") is not None:
                tree_text += (
                    "\nFuzzy guard: accept a tree-positive pair only when "
                    f"weighted_fuzzy_score >= {config['fuzzy_guard_threshold']:.2f}; "
                    "exact canonical-alias matches override the guard.\n"
                )
        (fold_dir / "tree.txt").write_text(tree_text, encoding="utf-8")
        (fold_dir / "tree.dot").write_text(tree_dot, encoding="utf-8")
        outer_results[outer_article] = {
            "selected_config": config,
            "selection_rule": selection_rule,
            "inner_config_scores": candidate_rows,
            "training_pairs": train_pairs,
            "training_positive_pairs": train_positive,
            "accepted_cluster_unions": len(merge_log),
            "alias_collisions_removed": alias_removed,
            "node_reduction_fraction": 1 - method_metrics["nodes"] / graph.number_of_nodes(),
            "baseline": compact(baseline_metrics),
            **({"cra_v2": compact(cra_scores[outer_article])} if cra_graph is not None else {}),
            "method": compact(method_metrics),
            "baseline_full_coverage": compact(baseline_full_metrics),
            "method_full_coverage": compact(method_full_metrics),
        }

    rows_for_aggregate = list(outer_results.values())
    baseline_micro = aggregate_micro(rows_for_aggregate, "baseline")
    method_micro = aggregate_micro(rows_for_aggregate, "method")
    baseline_macro = sum(row["baseline"]["pairwise_f1"] for row in rows_for_aggregate) / len(rows_for_aggregate)
    method_macro = sum(row["method"]["pairwise_f1"] for row in rows_for_aggregate) / len(rows_for_aggregate)
    cra_rows = [{"cra_v2": cra_scores[article]} for article in article_ids]
    cra_micro = aggregate_micro(cra_rows, "cra_v2") if cra_graph is not None else None
    cra_macro = (
        sum(row["cra_v2"]["pairwise_f1"] for row in rows_for_aggregate) / len(rows_for_aggregate)
        if cra_graph is not None else None
    )
    reductions = [row["node_reduction_fraction"] for row in rows_for_aggregate]
    result = {
        "method": "NDAKG-nested-LOAO",
        "selection_criterion": args.selection_criterion,
        "selection_scope": args.selection_scope,
        "search_grid": args.search_grid,
        "candidate_pairs": len(rows),
        "placeholder_aliases_removed_from_working_graph": placeholder_aliases_removed,
        "ambiguous_aliases_removed_from_matching_evidence": ambiguous_aliases_removed,
        "entity_vectors_loaded": len(entity_vectors),
        "entity_embeddings_feature_enabled": args.use_entity_embeddings,
        "candidate_threshold": args.candidate_threshold,
        "min_shared_neighbors": args.min_shared_neighbors,
        "fixed_config_grid": configs,
        "outer_folds": outer_results,
        "cra_graph": str(args.cra_graph) if args.cra_graph else None,
        "aggregate_heldout_mentions": {
            **{"baseline": baseline_micro},
            **({"cra_v2": cra_micro} if cra_micro is not None else {}),
            "method": method_micro,
        },
        "macro_article_f1": {
            **{"baseline": baseline_macro},
            **({"cra_v2": cra_macro} if cra_macro is not None else {}),
            "method": method_macro,
        },
        "aggregate_full_coverage": {
            "baseline": aggregate_micro(rows_for_aggregate, "baseline_full_coverage"),
            "method": aggregate_micro(rows_for_aggregate, "method_full_coverage"),
        },
        "node_reduction": {"mean": sum(reductions) / len(reductions), "min": min(reductions), "max": max(reductions)},
        "timings_seconds": timings,
        "feature_generation_seconds": feature_seconds,
        "total_runtime_seconds": time.perf_counter() - start,
        "llm_calls": 0,
        "embedding_calls": 0,
        "evaluation_note": "Each outer article's gold labels are excluded from both model fitting and hyperparameter selection. Graph text features use the full indexed graph transductively. F1 aggregates within-article gold mention pairs; cross-article mention pairs are not included.",
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "aggregate_baseline_f1": baseline_micro["pairwise_f1"],
        "aggregate_cra_v2_f1": cra_micro["pairwise_f1"] if cra_micro else None,
        "aggregate_method_f1": method_micro["pairwise_f1"],
        "macro_baseline_f1": baseline_macro,
        "macro_method_f1": method_macro,
        "mean_node_reduction": result["node_reduction"]["mean"],
        "feature_generation_seconds": feature_seconds,
        "total_runtime_seconds": result["total_runtime_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
