"""Leave-one-article-out evaluation for the explainable NDAKG decision tree.

Graph text and MiniRAG embeddings are available to inference in every fold,
but gold labels for the held-out article are removed from tree training.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import networkx as nx
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reproduce.common.run_entity_dedup_eval import evaluate_graph
from reproduce.ndakg_lopa.run_ndakg_decision_tree import (
    FEATURES,
    cluster_positive_pairs,
    make_pairs,
    materialize_clusters,
    node_gold_ids,
    path_explanation,
    resolve_alias_collisions,
)


def _subset_gold(source: dict, article_id: str) -> dict:
    subset = {key: value for key, value in source.items() if key != "entities"}
    entities = []
    for entity in source["entities"]:
        mentions = [
            mention for mention in entity.get("mentions", [])
            if mention.get("article_id") == article_id
        ]
        if not mentions:
            continue
        seen_surfaces = {" ".join(mention["surface"].casefold().split()) for mention in mentions}
        aliases = [alias for alias in entity.get("alias", [])
                   if " ".join(alias.casefold().split()) in seen_surfaces]
        new_entity = dict(entity)
        new_entity["alias"] = aliases
        new_entity["mentions"] = mentions
        new_entity["mention_count"] = len(mentions)
        entities.append(new_entity)
    subset["entities"] = entities
    subset["article_count"] = 1
    subset["article_ids"] = [article_id]
    subset["entity_count"] = len(entities)
    return subset


def _evaluate_fold(graph: nx.Graph, rows: list[dict], train_gold_ids: set[str],
                   test_gold_path: Path, baseline_graph_path: Path, fold_dir: Path,
                   *, max_depth: int, min_samples_leaf: int, positive_weight: float,
                   probability_threshold: float, link_support: float,
                   merge_order: str) -> dict:
    train_rows = []
    for row in rows:
        left_ids = set(row["left_gold_ids"]) & train_gold_ids
        right_ids = set(row["right_gold_ids"]) & train_gold_ids
        if left_ids and right_ids:
            train_rows.append((row, int(bool(left_ids & right_ids))))
    y = [label for _, label in train_rows]
    if len(set(y)) < 2:
        raise ValueError(f"Fold has a single class in training pairs: {Counter(y)}")
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight={0: 1.0, 1: positive_weight},
        random_state=17,
    )
    fit_started = time.perf_counter()
    model.fit([[row["features"][name] for name in FEATURES] for row, _ in train_rows], y)
    fit_seconds = time.perf_counter() - fit_started

    accepted = []
    decision_rows = []
    for row in rows:
        values = [float(row["features"][name]) for name in FEATURES]
        path, probability = path_explanation(model, values)
        prediction = int(probability >= probability_threshold)
        item = {
            **row,
            "probability": probability,
            "prediction": prediction,
            "explanation": "; ".join(path) if path else "tree_root_leaf",
            "evidence_score": max(
                row["evidence"]["identity_similarity"],
                row["evidence"]["neighborhood_similarity"],
            ),
            "cluster_decision": "model_reject",
        }
        decision_rows.append(item)
        if prediction:
            accepted.append(item)

    cluster_started = time.perf_counter()
    clusters, merge_log = cluster_positive_pairs(
        list(map(str, graph.nodes)), accepted, link_support, merge_order
    )
    merged_graph, node_mapping = materialize_clusters(graph, clusters)
    alias_removed = resolve_alias_collisions(graph, merged_graph, node_mapping)
    graph_path = fold_dir / "graph_chunk_entity_relation.graphml"
    nx.write_graphml(merged_graph, graph_path)
    cluster_seconds = time.perf_counter() - cluster_started
    baseline = evaluate_graph(baseline_graph_path, test_gold_path)
    method = evaluate_graph(graph_path, test_gold_path)
    fold_dir.mkdir(parents=True, exist_ok=True)
    with (fold_dir / "decision_log.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["left", "right", "label_name", "prediction", "probability", "cluster_decision", "explanation"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in decision_rows:
            writer.writerow({key: row.get(key) for key in fields})
    (fold_dir / "merge_log.json").write_text(json.dumps(merge_log, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "training_pairs": len(train_rows),
        "training_positive_pairs": sum(y),
        "training_negative_pairs": len(y) - sum(y),
        "predicted_positive_pairs": len(accepted),
        "accepted_cluster_unions": len(merge_log),
        "alias_collisions_removed": alias_removed,
        "node_reduction_fraction": 1 - method["nodes"] / graph.number_of_nodes(),
        "fit_seconds": fit_seconds,
        "cluster_seconds": cluster_seconds,
        "baseline": baseline,
        "method": method,
    }


def _compact(metrics: dict) -> dict:
    keys = (
        "nodes", "edges", "gold_entities_represented", "gold_surface_forms_represented",
        "gold_mentions_represented", "evaluated_mention_pairs", "tp", "fp_false_merge",
        "fn_missed_merge", "pairwise_precision", "pairwise_recall", "pairwise_f1",
    )
    return {key: metrics.get(key) for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-graph", type=Path, required=True)
    parser.add_argument("--gold-entities", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-threshold", type=float, default=0.3)
    parser.add_argument("--min-shared-neighbors", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--min-samples-leaf", type=int, default=3)
    parser.add_argument("--positive-class-weight", type=float, default=14.0)
    parser.add_argument("--probability-threshold", type=float, default=0.5)
    parser.add_argument("--link-support", type=float, default=0.5)
    parser.add_argument("--merge-order", choices=("identity", "lexical", "description", "neighborhood", "degree"), default="neighborhood")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    full_gold = json.loads(args.gold_entities.read_text(encoding="utf-8"))
    article_ids = full_gold.get("article_ids") or sorted({
        mention["article_id"]
        for entity in full_gold["entities"]
        for mention in entity.get("mentions", [])
    })
    graph = nx.read_graphml(args.baseline_graph)
    started = time.perf_counter()
    rows = make_pairs(
        graph, args.gold_entities, args.candidate_threshold,
        args.min_shared_neighbors, {},
    )
    all_gold_ids = node_gold_ids(graph, args.gold_entities)
    entity_articles = {
        entity["id"]: set(entity.get("article_ids", []))
        for entity in full_gold["entities"]
    }
    article_results = {}
    aggregate = {
        "baseline": {"tp": 0, "fp_false_merge": 0, "fn_missed_merge": 0, "evaluated_mention_pairs": 0},
        "method": {"tp": 0, "fp_false_merge": 0, "fn_missed_merge": 0, "evaluated_mention_pairs": 0},
    }
    for article_id in article_ids:
        test_ids = {entity_id for entity_id, articles in entity_articles.items() if article_id in articles}
        train_ids = set(entity_articles) - test_ids
        subset = _subset_gold(full_gold, article_id)
        fold_dir = args.output_dir / article_id
        test_gold_path = fold_dir / "gold_test.json"
        fold_dir.mkdir(parents=True, exist_ok=False)
        test_gold_path.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
        fold = _evaluate_fold(
            graph, rows, train_ids, test_gold_path, args.baseline_graph, fold_dir,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            positive_weight=args.positive_class_weight,
            probability_threshold=args.probability_threshold,
            link_support=args.link_support,
            merge_order=args.merge_order,
        )
        article_results[article_id] = {
            key: value for key, value in fold.items() if key not in {"baseline", "method"}
        }
        article_results[article_id]["baseline"] = _compact(fold["baseline"])
        article_results[article_id]["method"] = _compact(fold["method"])
        for method_name in ("baseline", "method"):
            for key in aggregate[method_name]:
                aggregate[method_name][key] += int(fold[method_name].get(key, 0) or 0)

    for method_name, values in aggregate.items():
        tp, fp, fn = values["tp"], values["fp_false_merge"], values["fn_missed_merge"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values["pairwise_precision"] = precision
        values["pairwise_recall"] = recall
        values["pairwise_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    method_f1s = [value["method"]["pairwise_f1"] for value in article_results.values()]
    reductions = [value["node_reduction_fraction"] for value in article_results.values()]
    result = {
        "method": "NDAKG-fuzzy-decision-tree-LOAO",
        "baseline_graph": str(args.baseline_graph),
        "gold_entities": str(args.gold_entities),
        "candidate_threshold": args.candidate_threshold,
        "min_shared_neighbors": args.min_shared_neighbors,
        "tree": {
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": {"negative": 1.0, "positive": args.positive_class_weight},
            "probability_threshold": args.probability_threshold,
            "link_support": args.link_support,
            "merge_order": args.merge_order,
        },
        "candidate_pairs": len(rows),
        "article_folds": article_results,
        "aggregate_heldout_mentions": aggregate,
        "macro_article_f1": {
            "baseline": sum(value["baseline"]["pairwise_f1"] for value in article_results.values()) / len(article_results),
            "method": sum(method_f1s) / len(method_f1s),
        },
        "node_reduction": {
            "mean": sum(reductions) / len(reductions),
            "min": min(reductions),
            "max": max(reductions),
        },
        "runtime_seconds": time.perf_counter() - started,
        "llm_calls": 0,
        "embedding_calls": 0,
        "note": "Gold labels from each held-out article are excluded from training. Graph text and descriptions are used transductively; aggregate F1 is over within-article gold mention pairs.",
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "candidate_pairs": result["candidate_pairs"],
        "aggregate": result["aggregate_heldout_mentions"],
        "macro_article_f1": result["macro_article_f1"],
        "node_reduction": result["node_reduction"],
        "runtime_seconds": result["runtime_seconds"],
        "folds": len(article_results),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    from collections import Counter
    main()
