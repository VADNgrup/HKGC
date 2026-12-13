import argparse
import copy
import csv
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import networkx as nx
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

load_dotenv(SRC_ROOT / ".env", override=False)

from minirag import MiniRAG
from minirag.fuzzy_alignment import (
    MIN_EVENT_DESCRIPTION_COVERAGE,
    MIN_EVENT_DESCRIPTION_SHARED_TOKENS,
)
from minirag.llm import ollama_embed, ollama_model_complete, openai_complete
from minirag.utils import EmbeddingFunc


DEFAULT_SOURCE = REPO_ROOT / "dataset" / ".raw" / "entities.csv"
DEFAULT_GOLD = REPO_ROOT / "dataset" / "entities_gold.json"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "entity-dedup"
GRAPH_FILENAME = "graph_chunk_entity_relation.graphml"
GRAPH_FIELD_SEP = "<SEP>"
LEXICAL_PUNCT_RE = re.compile(r"[-–—/,.:;()\[\]\"'“”‘’]+")


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"external file (not bundled): {path.name}"


def normalize_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.strip().strip("\"'“”‘’")
    return " ".join(value.split())


def article_id_from_url(value: str) -> str:
    slug = unquote(urlsplit(value).path.rsplit("/", 1)[-1], errors="replace")
    slug = unicodedata.normalize("NFKD", slug)
    slug = "".join(char for char in slug if not unicodedata.combining(char))
    slug = re.sub(r"[^a-zA-Z0-9]", "", slug).casefold()
    if slug.startswith("binhdanhocv"):
        return "binh_dan_hoc_vu"
    if slug.startswith("caotraokhangnhatcuunu"):
        return "cao_trao_khang_nhat_cuu_nuoc"
    return slug


def read_documents(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8-sig", newline="") as source_file:
        rows = list(csv.DictReader(source_file))

    documents: dict[str, dict] = {}
    for row_number, row in enumerate(rows, start=2):
        paragraph = " ".join((row.get("Paragraph") or "").split())
        if not paragraph:
            continue
        url = (row.get("ref_url") or "").strip()
        article_id = article_id_from_url(url)
        if not article_id:
            raise ValueError(f"Missing article URL for non-empty paragraph at row {row_number}")
        document = documents.setdefault(
            article_id,
            {
                "article_id": article_id,
                "paragraphs": [],
                "source_urls": [],
            },
        )
        document["paragraphs"].append(paragraph)
        if url and url not in document["source_urls"]:
            document["source_urls"].append(url)

    if not documents:
        raise ValueError(f"No non-empty Paragraph records found in {csv_path}")
    return [
        {
            "article_id": document["article_id"],
            "text": "\n\n".join(document["paragraphs"]),
            "paragraph_count": len(document["paragraphs"]),
            "source_urls": document["source_urls"],
        }
        for document in documents.values()
    ]


def parse_aliases(value) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, list):
        return [str(item) for item in decoded if str(item).strip()]
    return [
        part.strip()
        for part in re.split(r",\s*|" + re.escape(GRAPH_FIELD_SEP), value)
        if part.strip()
    ]


def load_gold_surfaces(
    gold_path: Path,
) -> tuple[dict[str, str], set[str], dict[str, str], list[dict]]:
    gold_data = json.loads(gold_path.read_text(encoding="utf-8"))
    surface_to_entity: dict[str, str] = {}
    surface_to_display: dict[str, str] = {}
    gold_entities: set[str] = set()
    gold_mentions = []
    for entity in gold_data["entities"]:
        entity_id = entity["id"]
        gold_entities.add(entity_id)
        for surface in [entity["name"], *entity.get("alias", [])]:
            normalized = normalize_name(surface)
            previous = surface_to_entity.get(normalized)
            if previous is not None and previous != entity_id:
                raise ValueError(
                    f"Gold surface {surface!r} belongs to both {previous} and {entity_id}"
                )
            surface_to_entity[normalized] = entity_id
            surface_to_display.setdefault(normalized, surface)
        gold_mentions.extend(
            {"gold_entity_id": entity_id, **mention}
            for mention in entity.get("mentions", [])
        )
    return surface_to_entity, gold_entities, surface_to_display, gold_mentions


def lexical_normalize_key(value: str) -> str:
    """Normalize case, Unicode, quotes, and punctuation while preserving Vietnamese diacritics."""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.strip().strip("\"'“”‘’")
    text = LEXICAL_PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def _merge_sep_values(values: list[str]) -> str:
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw in values:
        if not raw:
            continue
        for part in str(raw).split(GRAPH_FIELD_SEP):
            cleaned = part.strip()
            if cleaned and cleaned not in seen_set:
                seen_set.add(cleaned)
                seen.append(cleaned)
    return GRAPH_FIELD_SEP.join(seen)


def build_lexical_graph(minirag_graph_path: Path, output_graph_path: Path) -> Path:
    """Merge MiniRAG nodes sharing the same lexical_normalize_key without LLM calls."""
    if not minirag_graph_path.is_file():
        raise FileNotFoundError(f"MiniRAG graph file not found: {minirag_graph_path}")

    graph = nx.read_graphml(minirag_graph_path)
    groups: dict[str, list] = defaultdict(list)
    for node_id in graph.nodes:
        key = lexical_normalize_key(str(node_id)) or normalize_name(str(node_id)) or str(node_id)
        groups[key].append(node_id)

    new_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()
    node_map: dict = {}

    for _, members in groups.items():
        canonical = min(
            members,
            key=lambda n: (-graph.degree[n], -len(str(n)), str(n).casefold(), str(n)),
        )
        canonical_str = str(canonical)
        for member in members:
            node_map[member] = canonical_str

        merged_alts: list[str] = []
        seen_alts: set[str] = set()
        for member in members:
            member_str = str(member)
            if member_str != canonical_str and member_str not in seen_alts:
                seen_alts.add(member_str)
                merged_alts.append(member_str)
            for alt in parse_aliases(graph.nodes[member].get("alternate_names")):
                if alt != canonical_str and alt not in seen_alts:
                    seen_alts.add(alt)
                    merged_alts.append(alt)

        entity_type = str(graph.nodes[canonical].get("entity_type") or "").strip()
        if not entity_type or entity_type.upper() == "UNKNOWN":
            for member in members:
                candidate_type = str(graph.nodes[member].get("entity_type") or "").strip()
                if candidate_type and candidate_type.upper() != "UNKNOWN":
                    entity_type = candidate_type
                    break

        node_attrs = dict(graph.nodes[canonical])
        if entity_type:
            node_attrs["entity_type"] = entity_type
        node_attrs["alternate_names"] = (
            json.dumps(merged_alts, ensure_ascii=False) if merged_alts else ""
        )
        for field in ("description", "source_id", "time_range", "geo_location"):
            merged_val = _merge_sep_values(
                [str(graph.nodes[m].get(field) or "") for m in members]
            )
            if merged_val or field in node_attrs:
                node_attrs[field] = merged_val

        new_graph.add_node(canonical_str, **node_attrs)

    for src, tgt, edge_attrs in graph.edges(data=True):
        new_src = node_map[src]
        new_tgt = node_map[tgt]
        if new_src == new_tgt:
            continue
        if new_graph.has_edge(new_src, new_tgt):
            existing = new_graph[new_src][new_tgt]
            try:
                existing["weight"] = float(existing.get("weight", 1.0)) + float(
                    edge_attrs.get("weight", 1.0)
                )
            except (TypeError, ValueError):
                pass
            for field in ("description", "keywords", "source_id", "time_range"):
                merged_val = _merge_sep_values(
                    [str(existing.get(field) or ""), str(edge_attrs.get(field) or "")]
                )
                if merged_val or field in existing:
                    existing[field] = merged_val
        else:
            new_graph.add_edge(new_src, new_tgt, **dict(edge_attrs))

    output_graph_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(new_graph, output_graph_path)
    return output_graph_path


def compute_b3_metrics(
    represented_mentions: list[dict],
) -> tuple[float | None, float | None, float | None]:
    """Compute Bagga & Baldwin (1998) B-cubed Precision, Recall, and F1."""
    if not represented_mentions:
        return None, None, None

    pred_counts = Counter(m["predicted_node"] for m in represented_mentions)
    gold_counts = Counter(m["gold_entity_id"] for m in represented_mentions)
    joint_counts = Counter(
        (m["predicted_node"], m["gold_entity_id"]) for m in represented_mentions
    )

    total = len(represented_mentions)
    p_sum = 0.0
    r_sum = 0.0
    for m in represented_mentions:
        pred_node = m["predicted_node"]
        gold_id = m["gold_entity_id"]
        joint = joint_counts[(pred_node, gold_id)]
        p_sum += joint / pred_counts[pred_node]
        r_sum += joint / gold_counts[gold_id]

    b3_precision = p_sum / total
    b3_recall = r_sum / total
    denom = b3_precision + b3_recall
    b3_f1 = (2 * b3_precision * b3_recall / denom) if denom else 0.0
    return b3_precision, b3_recall, b3_f1


def _score_represented_mentions(
    represented_mentions: list[dict],
    include_pair_details: bool = True,
) -> dict:
    tp = fp = fn = 0
    false_merge_pairs = []
    missed_merge_pairs = []
    for left_index, left in enumerate(represented_mentions):
        for right in represented_mentions[left_index + 1 :]:
            left_gold_id = left["gold_entity_id"]
            right_gold_id = right["gold_entity_id"]
            gold_same = left_gold_id == right_gold_id
            predicted_same = left["predicted_node"] == right["predicted_node"]
            if gold_same and predicted_same:
                tp += 1
            elif not gold_same and predicted_same:
                fp += 1
                if include_pair_details:
                    false_merge_pairs.append(
                        {
                            "left_mention_id": left["mention_id"],
                            "left_surface": left["surface"],
                            "left_gold_entity_id": left_gold_id,
                            "right_mention_id": right["mention_id"],
                            "right_surface": right["surface"],
                            "right_gold_entity_id": right_gold_id,
                            "predicted_node": left["predicted_node"],
                        }
                    )
            elif gold_same and not predicted_same:
                fn += 1
                if include_pair_details:
                    missed_merge_pairs.append(
                        {
                            "left_mention_id": left["mention_id"],
                            "left_surface": left["surface"],
                            "right_mention_id": right["mention_id"],
                            "right_surface": right["surface"],
                            "gold_entity_id": left_gold_id,
                            "left_predicted_node": left["predicted_node"],
                            "right_predicted_node": right["predicted_node"],
                        }
                    )

    predicted_positive = tp + fp
    gold_positive = tp + fn
    precision = (
        tp / predicted_positive
        if predicted_positive
        else (0.0 if gold_positive else None)
    )
    recall = tp / gold_positive if gold_positive else None
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else None
    b3_precision, b3_recall, b3_f1 = compute_b3_metrics(represented_mentions)

    result = {
        "evaluated_mention_pairs": (
            len(represented_mentions) * (len(represented_mentions) - 1) // 2
        ),
        "gold_positive_pairs_evaluated": gold_positive,
        "predicted_positive_pairs": predicted_positive,
        "tp": tp,
        "fp_false_merge": fp,
        "fn_missed_merge": fn,
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
        "b3_precision": b3_precision,
        "b3_recall": b3_recall,
        "b3_f1": b3_f1,
    }
    if include_pair_details:
        result["false_merge_pairs"] = false_merge_pairs
        result["missed_merge_pairs"] = missed_merge_pairs
    return result


def _extract_represented_mentions(
    graph: nx.Graph,
    surface_to_entity: dict[str, str],
    gold_mentions: list[dict],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, str],
    list[str],
    list[dict],
]:
    surface_to_nodes: dict[str, set[str]] = defaultdict(set)
    node_gold_surfaces: dict[str, set[str]] = defaultdict(set)
    for node_id, attributes in graph.nodes(data=True):
        node_key = str(node_id)
        surfaces = [node_key, *parse_aliases(attributes.get("alternate_names"))]
        for surface in surfaces:
            normalized = normalize_name(surface)
            if normalized in surface_to_entity:
                surface_to_nodes[normalized].add(node_key)
                node_gold_surfaces[node_key].add(normalized)

    represented = {
        surface: next(iter(node_ids))
        for surface, node_ids in surface_to_nodes.items()
        if len(node_ids) == 1
    }
    ambiguous_surfaces = sorted(
        surface for surface, node_ids in surface_to_nodes.items() if len(node_ids) > 1
    )
    represented_mentions = []
    for mention in gold_mentions:
        normalized = normalize_name(mention["surface"])
        node_ids = surface_to_nodes.get(normalized, set())
        if len(node_ids) == 1:
            represented_mentions.append(
                {
                    "mention_id": mention["id"],
                    "gold_entity_id": mention["gold_entity_id"],
                    "surface": mention["surface"],
                    "predicted_node": next(iter(node_ids)),
                }
            )
    return (
        surface_to_nodes,
        node_gold_surfaces,
        represented,
        ambiguous_surfaces,
        represented_mentions,
    )


def evaluate_graph(graph_path: Path, gold_path: Path) -> dict:
    if not graph_path.is_file():
        raise FileNotFoundError(f"Indexing did not produce graph file: {graph_path}")
    graph = nx.read_graphml(graph_path)
    (
        surface_to_entity,
        gold_entities,
        surface_to_display,
        gold_mentions,
    ) = load_gold_surfaces(gold_path)

    (
        _,
        node_gold_surfaces,
        represented,
        ambiguous_surfaces,
        represented_mentions,
    ) = _extract_represented_mentions(graph, surface_to_entity, gold_mentions)

    scored = _score_represented_mentions(represented_mentions, include_pair_details=True)
    represented_gold_entities = {
        mention["gold_entity_id"] for mention in represented_mentions
    }
    matched_node_ids = {
        node_id for node_id in graph.nodes if str(node_id) in node_gold_surfaces
    }
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "gold_entities_total": len(gold_entities),
        "gold_entities_represented": len(represented_gold_entities),
        "gold_surface_forms_represented": len(represented),
        "gold_mentions_represented": len(represented_mentions),
        "gold_surface_forms_ambiguous": len(ambiguous_surfaces),
        "ambiguous_surface_forms": [
            surface_to_display[surface] for surface in ambiguous_surfaces
        ],
        **scored,
        "graph_nodes_with_gold_match": len(matched_node_ids),
        "graph_nodes_outside_gold_inventory": graph.number_of_nodes() - len(matched_node_ids),
    }


def evaluate_common_mentions(graph_paths: dict[str, Path], gold_path: Path) -> dict:
    """Evaluate all methods on the exact intersection of uniquely represented gold mentions."""
    surface_to_entity, _, _, gold_mentions = load_gold_surfaces(gold_path)
    per_method_mentions: dict[str, dict[str, dict]] = {}
    for method, g_path in graph_paths.items():
        graph = nx.read_graphml(g_path)
        _, _, _, _, rep_mentions = _extract_represented_mentions(
            graph, surface_to_entity, gold_mentions
        )
        per_method_mentions[method] = {m["mention_id"]: m for m in rep_mentions}

    if not per_method_mentions:
        return {"common_mentions_count": 0, "methods": {}}

    common_ids = sorted(
        set.intersection(*(set(m_map.keys()) for m_map in per_method_mentions.values()))
    )
    common_entities = {
        per_method_mentions[next(iter(per_method_mentions))][mid]["gold_entity_id"]
        for mid in common_ids
    }
    return {
        "common_mentions_count": len(common_ids),
        "common_entities_count": len(common_entities),
        "methods": {
            method: _score_represented_mentions(
                [per_method_mentions[method][mid] for mid in common_ids],
                include_pair_details=False,
            )
            for method in graph_paths
        },
    }


def export_entity_list(graph_path: Path, output_dir: Path) -> dict:
    graph = nx.read_graphml(graph_path)
    entities = []
    for node_id, attributes in graph.nodes(data=True):
        entities.append(
            {
                "entity_id": str(node_id),
                "entity_type": attributes.get("entity_type", ""),
                "aliases": parse_aliases(attributes.get("alternate_names")),
                "description": attributes.get("description", ""),
                "source_id": attributes.get("source_id", ""),
                "time_range": attributes.get("time_range", ""),
                "geo_location": attributes.get("geo_location", ""),
                "degree": graph.degree[node_id],
            }
        )
    entities.sort(key=lambda entity: normalize_name(entity["entity_id"]))

    json_path = output_dir / "entities.json"
    json_path.write_text(
        json.dumps(entities, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = output_dir / "entities.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "entity_id",
                "entity_type",
                "aliases",
                "description",
                "source_id",
                "time_range",
                "geo_location",
                "degree",
            ],
        )
        writer.writeheader()
        for entity in entities:
            row = dict(entity)
            row["aliases"] = json.dumps(row["aliases"], ensure_ascii=False)
            writer.writerow(row)
    return {
        "entity_count": len(entities),
        "json_path": json_path.name,
        "csv_path": csv_path.name,
    }


def create_rag(
    args,
    work_dir: Path,
    enable_fuzzy_logic: bool,
    extraction_checkpoint_path: Path | None = None,
) -> MiniRAG:
    embedding_func = EmbeddingFunc(
        embedding_dim=args.embedding_dim,
        max_token_size=1000,
        func=lambda texts: ollama_embed(
            texts,
            embed_model=args.embedding_model,
            host=args.embedding_host,
            timeout=args.timeout,
        ),
    )
    llm_provider = args.llm_provider.lower()
    if llm_provider == "ollama":
        llm_model_func = ollama_model_complete
        llm_model_kwargs = {"host": args.llm_host, "timeout": args.timeout}
        llm_model_kwargs["options"] = {"temperature": 0}
    elif llm_provider in {"openai-compatible", "openai_compatible"}:
        llm_model_func = openai_complete
        llm_model_kwargs = {
            "base_url": args.llm_base_url,
            "api_key": args.llm_api_key,
            "timeout": args.timeout,
            "temperature": 0,
        }
    else:
        raise ValueError(f"Unsupported LLM provider: {args.llm_provider}")
    return MiniRAG(
        working_dir=str(work_dir),
        graph_storage="NetworkXStorage",
        llm_model_func=llm_model_func,
        llm_model_name=args.llm_model,
        llm_model_kwargs=llm_model_kwargs,
        embedding_func=embedding_func,
        enable_fuzzy_logic=enable_fuzzy_logic,
        fl_min_shared_neighbors=args.min_shared_neighbors,
        fl_enable_type_check=not args.no_type_check,
        fl_enable_neighborhood=not args.no_neighborhood,
        fl_enable_temporal_guard=not args.no_temporal_guard,
        fl_enable_event_desc_guard=not args.no_event_desc_guard,
        fl_tama=bool(args.tama),
        fl_weighted_neighborhood=not getattr(args, "no_weighted_neighborhood", False),
        fl_neighborhood_prior=float(getattr(args, "neighborhood_prior", 0.20)),
        enable_extraction_checkpoint=True,
        extraction_checkpoint_path=(
            str(extraction_checkpoint_path)
            if extraction_checkpoint_path is not None
            else None
        ),
    )


def format_metric(value) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _ndakg_label(metadata: dict) -> str:
    disabled = metadata.get("cra_ablation_disabled") or []
    version_tag = "TAMA" if metadata.get("tama") else "CRA"
    ablation_note = f", ablation: {', '.join(disabled)}" if disabled else ""
    return f"NDAKG ({version_tag}, shared-neighbor min={metadata['cra_min_shared_neighbors']}{ablation_note})"


def write_results(
    run_dir: Path,
    results: dict,
    metadata: dict,
    common_comparison: dict | None = None,
) -> None:
    payload = {"metadata": metadata, "methods": results}
    if common_comparison is not None:
        payload["common_mention_comparison"] = common_comparison
    (run_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = [
        "| Method | Nodes | Edges | Gold entities represented | Gold mentions | Gold positive pairs | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "minirag": "MiniRAG",
        "lexical": "Lexical (surface normalization)",
        "ndakg": _ndakg_label(metadata),
    }
    for method, result in results.items():
        rows.append(
            "| {method} | {nodes} | {edges} | {matched}/{total} | {mentions} | "
            "{gold_pairs} | {precision} | {recall} | {f1} | {b3_p} | {b3_r} | {b3_f1} | {tp} | {fp} | {fn} |".format(
                method=labels.get(method, method),
                nodes=result["nodes"],
                edges=result["edges"],
                matched=result["gold_entities_represented"],
                total=result["gold_entities_total"],
                mentions=result["gold_mentions_represented"],
                gold_pairs=result["gold_positive_pairs_evaluated"],
                precision=format_metric(result["pairwise_precision"]),
                recall=format_metric(result["pairwise_recall"]),
                f1=format_metric(result["pairwise_f1"]),
                b3_p=format_metric(result.get("b3_precision")),
                b3_r=format_metric(result.get("b3_recall")),
                b3_f1=format_metric(result.get("b3_f1")),
                tp=result["tp"],
                fp=result["fp_false_merge"],
                fn=result["fn_missed_merge"],
            )
        )
    if common_comparison and common_comparison.get("methods"):
        rows.extend(
            [
                "",
                f"### Common-mention intersection comparison ({common_comparison['common_mentions_count']} mentions, {common_comparison['common_entities_count']} entities)",
                "",
                "| Method | Pair P | Pair R | Pair F1 | B³ P | B³ R | B³ F1 | TP | FP | FN |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method, res in common_comparison["methods"].items():
            rows.append(
                "| {method} | {p} | {r} | {f1} | {b3_p} | {b3_r} | {b3_f1} | {tp} | {fp} | {fn} |".format(
                    method=labels.get(method, method),
                    p=format_metric(res["pairwise_precision"]),
                    r=format_metric(res["pairwise_recall"]),
                    f1=format_metric(res["pairwise_f1"]),
                    b3_p=format_metric(res["b3_precision"]),
                    b3_r=format_metric(res["b3_recall"]),
                    b3_f1=format_metric(res["b3_f1"]),
                    tp=res["tp"],
                    fp=res["fp_false_merge"],
                    fn=res["fn_missed_merge"],
                )
            )
    rows.append(
        "\nPair and B³ metrics are conditional on gold mention occurrences whose surface is represented in each indexed graph. "
        "Unmatched graph nodes are reported separately and are not treated as false positives."
    )
    (run_dir / "table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    latex_rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Direct entity deduplication evaluation on the consensus-tuple subset.}",
        r"\label{tab:entity-dedup-direct}",
        r"\begin{tabular}{l|rrrrr|rrr|rrr|rrr}",
        r"\toprule",
        r"Method & Nodes & Edges & Gold coverage & Gold mentions & Gold positive pairs & Pair P & Pair R & Pair F1 & $B^3$ P & $B^3$ R & $B^3$ F1 & TP & FP & FN \\",
        r"\midrule",
    ]
    for method, result in results.items():
        latex_rows.append(
            "{} & {} & {} & {}/{} & {} & {} & {} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                labels.get(method, method),
                result["nodes"],
                result["edges"],
                result["gold_entities_represented"],
                result["gold_entities_total"],
                result["gold_mentions_represented"],
                result["gold_positive_pairs_evaluated"],
                format_metric(result["pairwise_precision"]),
                format_metric(result["pairwise_recall"]),
                format_metric(result["pairwise_f1"]),
                format_metric(result.get("b3_precision")),
                format_metric(result.get("b3_recall")),
                format_metric(result.get("b3_f1")),
                result["tp"],
                result["fp_false_merge"],
                result["fn_missed_merge"],
            )
        )
    latex_rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (run_dir / "table.tex").write_text("\n".join(latex_rows) + "\n", encoding="utf-8")


def _graph_has_nodes(graph_path: Path) -> bool:
    if not graph_path.is_file():
        return False
    try:
        return nx.read_graphml(graph_path).number_of_nodes() > 0
    except Exception:
        return False


def _run_coro(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as exc:
        return exc.value


def _load_ordered_replay_chunks(
    checkpoint_path: Path,
    documents: list[dict],
) -> list[tuple[str, tuple[dict, dict]]]:
    from minirag.operate import _deserialize_chunk_extraction, chunking_by_token_size
    from minirag.utils import clean_text, compute_mdhash_id

    by_chunk_key: dict[str, tuple[dict, dict]] = {}
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or "chunk_key" not in record:
                    raise ValueError("missing chunk_key")
                by_chunk_key[record["chunk_key"]] = _deserialize_chunk_extraction(record)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid checkpoint record at line {line_number} in {checkpoint_path}: {exc}"
                ) from exc

    doc_texts = list(dict.fromkeys(clean_text(doc["text"]) for doc in documents))
    ordered_chunk_keys: list[str] = []
    seen_chunk_keys: set[str] = set()
    for doc_text in doc_texts:
        for dp in chunking_by_token_size(
            doc_text,
            overlap_token_size=100,
            max_token_size=1200,
            tiktoken_model="gpt-4o-mini",
        ):
            chunk_key = compute_mdhash_id(dp["content"], prefix="chunk-")
            if chunk_key not in seen_chunk_keys:
                seen_chunk_keys.add(chunk_key)
                ordered_chunk_keys.append(chunk_key)

    missing = [key for key in ordered_chunk_keys if key not in by_chunk_key]
    if missing:
        raise RuntimeError(
            f"Extraction checkpoint {checkpoint_path} is missing {len(missing)}/{len(ordered_chunk_keys)} "
            f"chunk(s), starting with {missing[0]}."
        )

    for sibling_method in ("ndakg", "minirag"):
        kv_chunks_path = checkpoint_path.parent / sibling_method / "kv_store_text_chunks.json"
        if kv_chunks_path.is_file():
            try:
                kv_data = json.loads(kv_chunks_path.read_text(encoding="utf-8"))
                kv_keys = list(kv_data.keys())
                if len(kv_keys) == len(ordered_chunk_keys) and set(kv_keys) == set(ordered_chunk_keys):
                    ordered_chunk_keys = kv_keys
                    break
            except Exception:
                pass

    return [(key, by_chunk_key[key]) for key in ordered_chunk_keys]


def replay_graph_from_checkpoint(
    ordered_chunks: list[tuple[str, tuple[dict, dict]]],
    work_dir: Path,
    enable_fuzzy_logic: bool,
    args,
) -> None:
    from tama import TAMAEntityAligner
    from minirag.fuzzy_alignment import FloraEntityAligner
    from minirag.kg.networkx_impl import NetworkXStorage
    from minirag.operate import _merge_edges_then_upsert, _merge_nodes_then_upsert

    global_config = {
        "working_dir": str(work_dir),
        "enable_fuzzy_logic": enable_fuzzy_logic,
        "fl_min_shared_neighbors": args.min_shared_neighbors,
        "fl_enable_type_check": not args.no_type_check,
        "fl_enable_neighborhood": not args.no_neighborhood,
        "fl_enable_temporal_guard": not args.no_temporal_guard,
        "fl_enable_event_desc_guard": not args.no_event_desc_guard,
        "fl_tama": bool(args.tama),
        "fl_weighted_neighborhood": not getattr(args, "no_weighted_neighborhood", False),
        "fl_neighborhood_prior": float(getattr(args, "neighborhood_prior", 0.20)),
        "tiktoken_model_name": "gpt-4o-mini",
        "entity_summary_to_max_tokens": 500,
    }
    kg = NetworkXStorage(
        namespace="chunk_entity_relation",
        global_config=global_config,
    )

    async def _replay() -> None:
        if enable_fuzzy_logic:
            aligner_cls = TAMAEntityAligner if args.tama else FloraEntityAligner
            aligner = aligner_cls(
                global_config=global_config,
                embedding_func=None,
                thres_sim=args.threshold,
                thres_map=args.threshold,
                use_llm_fuzzy=False,
            )
            for _chunk_key, (raw_nodes, raw_edges) in ordered_chunks:
                m_nodes = copy.deepcopy(raw_nodes)
                m_edges = copy.deepcopy(raw_edges)
                if not m_nodes and not m_edges:
                    continue
                aligned_nodes, aligned_edges = await aligner.align(m_nodes, m_edges, kg)
                for k, v in aligned_nodes.items():
                    await _merge_nodes_then_upsert(k, v, kg, global_config)
                for k, v in aligned_edges.items():
                    await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        else:
            maybe_nodes = defaultdict(list)
            maybe_edges = defaultdict(list)
            for _chunk_key, (raw_nodes, raw_edges) in ordered_chunks:
                m_nodes = copy.deepcopy(raw_nodes)
                m_edges = copy.deepcopy(raw_edges)
                if not m_nodes and not m_edges:
                    continue
                for k, v in m_nodes.items():
                    maybe_nodes[k].extend(v)
                for k, v in m_edges.items():
                    maybe_edges[tuple(sorted(k))].extend(v)
            for k, v in maybe_nodes.items():
                await _merge_nodes_then_upsert(k, v, kg, global_config)
            for k, v in maybe_edges.items():
                await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        await kg.index_done_callback()

    _run_coro(_replay())


def main(
    argv: list[str] | None = None,
    forced_tama: bool | None = None,
    prog: str | None = None,
    default_run_prefix: str = "",
) -> None:
    if forced_tama is True:
        desc = (
            "Run entity-dedup evaluation with MiniRAG and TAMA (tama.TAMAEntityAligner)."
        )
    elif forced_tama is False:
        desc = (
            "Run entity-dedup evaluation with MiniRAG and NDAKG CRA v1 "
            "(minirag.fuzzy_alignment.FloraEntityAligner)."
        )
    else:
        desc = (
            "Index the entity-evaluation paragraphs with MiniRAG and NDAKG/CRA, "
            "then compare graph nodes against the curated gold entity inventory."
        )
    parser = argparse.ArgumentParser(prog=prog, description=desc)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--gold-entities", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run-id",
        default=f"{default_run_prefix}{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        help="Unique subdirectory name; existing runs are never overwritten.",
    )
    parser.add_argument(
        "--llm-provider",
        default=os.getenv("LLM_PROVIDER", "openai-compatible"),
        choices=["ollama", "openai-compatible", "openai_compatible"],
    )
    parser.add_argument(
        "--llm-host",
        default=os.getenv("LLM_HOST", "http://localhost:11434"),
    )
    parser.add_argument("--llm-base-url", default=os.getenv("LLM_BASE_URL"))
    parser.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL", "/model"))
    parser.add_argument("--embedding-model", default=os.getenv("EMBED_MODEL"))
    parser.add_argument(
        "--embedding-host",
        default=os.getenv("EMBED_HOST", "http://localhost:11434"),
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=int(os.getenv("EMBED_MODEL_DIM", "4096")),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="CRA identity/neighborhood threshold used for this evaluation.",
    )
    parser.add_argument(
        "--min-shared-neighbors",
        type=int,
        default=2,
        help=(
            "Minimum number of shared graph neighbors required for a "
            "neighborhood-based merge; use 1 to reproduce the published rule."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.getenv("REQUEST_TIMEOUT", "600")),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an interrupted run in the existing --run-id directory, "
            "reusing per-chunk extraction checkpoints and completed graphs."
        ),
    )
    parser.add_argument(
        "--share-extraction",
        action="store_true",
        help=(
            "Share raw chunk entity/relationship extractions between minirag "
            "and ndakg in <run-dir>/shared_extract_checkpoint.jsonl."
        ),
    )
    parser.add_argument(
        "--extraction-checkpoint",
        type=Path,
        default=None,
        help=(
            "Explicit JSONL extraction checkpoint file to read from and append "
            "missing chunks to (overrides --share-extraction)."
        ),
    )
    parser.add_argument(
        "--skip-lexical",
        action="store_true",
        help="Skip the zero-LLM-cost lexical surface-normalization baseline.",
    )
    parser.add_argument(
        "--no-type-check",
        action="store_true",
        help="Ablation: disable entity-type mismatch guard in CRA.",
    )
    parser.add_argument(
        "--no-neighborhood",
        action="store_true",
        help="Ablation: disable neighborhood merge & organization shared-neighbor context check in CRA.",
    )
    parser.add_argument(
        "--no-temporal-guard",
        action="store_true",
        help="Ablation: disable temporal mismatch guard in CRA.",
    )
    parser.add_argument(
        "--no-event-desc-guard",
        action="store_true",
        help="Ablation: disable EVENT description overlap exception for temporal mismatches in CRA.",
    )
    parser.add_argument(
        "--replay-graph-only",
        action="store_true",
        help=(
            "Rebuild and evaluate graphs directly from --extraction-checkpoint without "
            "calling LLM, Ollama embeddings, or VDB indexing."
        ),
    )
    if forced_tama is None:
        parser.add_argument(
            "--tama",
            dest="tama",
            action="store_true",
            help=(
                "Enable TAMA rules: NONE/UNKNOWN filtering, symmetric Jaccard "
                "identity similarity with PERSON title stripping, guarded complete-linkage "
                "local clustering, weighted neighborhood, and deterministic best-match alignment."
            ),
        )
    if forced_tama is not False:
        parser.add_argument(
            "--no-weighted-neighborhood",
            action="store_true",
            help="TAMA ablation: use unweighted containment neighborhood instead of Adamic-Adar.",
        )
        parser.add_argument(
            "--neighborhood-prior",
            type=float,
            default=0.20,
            help="TAMA Adamic-Adar hub-damping denominator prior (default: 0.20).",
        )
    args = parser.parse_args(argv)
    if forced_tama is False:
        args.tama = False
        args.no_weighted_neighborhood = False
        args.neighborhood_prior = 0.20
    elif forced_tama is True:
        args.tama = True

    if forced_tama is True:
        print("[TAMA] Running evaluation with tama.TAMAEntityAligner")
    elif forced_tama is False:
        print("[CRA v1] Running evaluation with minirag.fuzzy_alignment.FloraEntityAligner")

    if args.replay_graph_only:
        if args.extraction_checkpoint is None or not args.extraction_checkpoint.is_file():
            parser.error(
                "--replay-graph-only requires an existing --extraction-checkpoint JSONL file."
            )
    else:
        if not args.embedding_model:
            parser.error(
                "Set EMBED_MODEL in adnkg/src/.env or pass --embedding-model; "
                "the embedding model must be available at --embedding-host."
            )
        if args.llm_provider in {"openai-compatible", "openai_compatible"} and not args.llm_base_url:
            parser.error(
                "Set LLM_BASE_URL or pass --llm-base-url for the OpenAI-compatible provider."
            )
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.min_shared_neighbors < 1:
        parser.error("--min-shared-neighbors must be at least 1.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_id):
        parser.error("--run-id may contain only letters, digits, dot, underscore, and hyphen.")
    if not args.source.is_file():
        parser.error(f"Source CSV does not exist: {args.source}")
    if not args.gold_entities.is_file():
        parser.error(
            f"Gold entity inventory does not exist: {args.gold_entities}. "
            "Create or select the reviewed gold inventory before indexing."
        )

    documents = read_documents(args.source)
    load_gold_surfaces(args.gold_entities)
    run_dir = args.output_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=args.resume)

    if args.extraction_checkpoint is not None:
        shared_checkpoint_path = args.extraction_checkpoint.resolve()
    elif args.share_extraction:
        shared_checkpoint_path = (run_dir / "shared_extract_checkpoint.jsonl").resolve()
    else:
        shared_checkpoint_path = None

    os.environ["FL_THRES_SIM"] = str(args.threshold)
    os.environ["FL_THRES_MAP"] = str(args.threshold)
    os.environ.setdefault("FL_USE_LLM", "0")
    use_llm_fuzzy = (
        False
        if args.replay_graph_only
        else os.getenv("FL_USE_LLM", "0").lower() in {"1", "true", "yes", "on"}
    )
    ablation_disabled = []
    if args.no_type_check:
        ablation_disabled.append("no-type-check")
    if args.no_neighborhood:
        ablation_disabled.append("no-neighborhood")
    if args.no_temporal_guard:
        ablation_disabled.append("no-temporal-guard")
    if args.no_event_desc_guard:
        ablation_disabled.append("no-event-desc-guard")
    if args.tama and getattr(args, "no_weighted_neighborhood", False):
        ablation_disabled.append("no-weighted-neighborhood")

    metadata = {
        "source_csv": portable_path(args.source),
        "gold_entities": portable_path(args.gold_entities),
        "article_count": len(documents),
        "paragraph_count": sum(doc["paragraph_count"] for doc in documents),
        "articles": [
            {
                "article_id": doc["article_id"],
                "paragraph_count": doc["paragraph_count"],
                "source_urls": doc["source_urls"],
            }
            for doc in documents
        ],
        "llm_endpoint": "Omitted from portable results; configure LLM_BASE_URL or LLM_HOST locally.",
        "llm_model": args.llm_model,
        "llm_provider": args.llm_provider,
        "embedding_model": args.embedding_model,
        "embedding_dim": args.embedding_dim,
        "temperature": 0,
        "cra_threshold": args.threshold,
        "cra_min_shared_neighbors": args.min_shared_neighbors,
        "cra_use_llm_fuzzy": use_llm_fuzzy,
        "cra_enable_type_check": not args.no_type_check,
        "cra_enable_neighborhood": not args.no_neighborhood,
        "cra_enable_temporal_guard": not args.no_temporal_guard,
        "cra_enable_event_desc_guard": not args.no_event_desc_guard,
        "tama": bool(args.tama),
        **(
            {
                "tama_weighted_neighborhood": not getattr(args, "no_weighted_neighborhood", False),
                "tama_neighborhood_prior": float(getattr(args, "neighborhood_prior", 0.20)),
            }
            if args.tama
            else {}
        ),
        "cra_ablation_disabled": ablation_disabled,
        "cra_event_description_min_shared_tokens": (
            MIN_EVENT_DESCRIPTION_SHARED_TOKENS
        ),
        "cra_event_description_min_coverage": MIN_EVENT_DESCRIPTION_COVERAGE,
        "same_prompt_and_indexing_settings": True,
        "resumed": bool(args.resume),
        "replay_graph_only": bool(args.replay_graph_only),
        "shared_extraction": shared_checkpoint_path is not None,
        "extraction_checkpoint": (
            portable_path(shared_checkpoint_path)
            if shared_checkpoint_path is not None
            else None
        ),
    }
    replay_chunks = (
        _load_ordered_replay_chunks(shared_checkpoint_path, documents)
        if args.replay_graph_only
        else None
    )
    results = {}
    graph_paths: dict[str, Path] = {}

    # 1. MiniRAG baseline
    minirag_dir = run_dir / "minirag"
    minirag_dir.mkdir(parents=True, exist_ok=args.resume)
    minirag_graph = minirag_dir / GRAPH_FILENAME
    if args.resume and _graph_has_nodes(minirag_graph):
        print(
            f"\n[minirag] Found completed graph at {minirag_graph}; "
            "skipping indexing and re-evaluating..."
        )
    elif args.replay_graph_only:
        print(
            f"\n[minirag] Replaying {len(replay_chunks)} extracted chunks from "
            f"{shared_checkpoint_path} (no LLM/Ollama)..."
        )
        replay_graph_from_checkpoint(
            replay_chunks,
            minirag_dir,
            enable_fuzzy_logic=False,
            args=args,
        )
    else:
        print(
            f"\n[minirag] Indexing {len(documents)} article documents "
            f"({metadata['paragraph_count']} source paragraphs)..."
        )
        rag = create_rag(
            args,
            minirag_dir,
            enable_fuzzy_logic=False,
            extraction_checkpoint_path=shared_checkpoint_path,
        )
        rag.insert([doc["text"] for doc in documents])

    graph_paths["minirag"] = minirag_graph
    results["minirag"] = evaluate_graph(minirag_graph, args.gold_entities)
    results["minirag"]["entity_list"] = export_entity_list(minirag_graph, minirag_dir)
    if results["minirag"]["nodes"] == 0:
        raise RuntimeError(
            "[minirag] Produced an empty graph (0 nodes); aborting so failed runs are not logged."
        )
    write_results(run_dir, results, metadata)
    print(
        f"[minirag] nodes={results['minirag']['nodes']}, "
        f"pairwise F1={format_metric(results['minirag']['pairwise_f1'])}, "
        f"B3 F1={format_metric(results['minirag']['b3_f1'])}"
    )

    # 2. Optional zero-LLM-cost lexical baseline derived from MiniRAG graph
    if not args.skip_lexical:
        lexical_dir = run_dir / "lexical"
        lexical_dir.mkdir(parents=True, exist_ok=args.resume)
        lexical_graph = lexical_dir / GRAPH_FILENAME
        if args.resume and _graph_has_nodes(lexical_graph):
            print(f"\n[lexical] Found existing graph at {lexical_graph}; re-evaluating...")
        else:
            print("\n[lexical] Building surface-normalization baseline from MiniRAG graph...")
            build_lexical_graph(minirag_graph, lexical_graph)
        graph_paths["lexical"] = lexical_graph
        results["lexical"] = evaluate_graph(lexical_graph, args.gold_entities)
        results["lexical"]["entity_list"] = export_entity_list(lexical_graph, lexical_dir)
        write_results(run_dir, results, metadata)
        print(
            f"[lexical] nodes={results['lexical']['nodes']}, "
            f"pairwise F1={format_metric(results['lexical']['pairwise_f1'])}, "
            f"B3 F1={format_metric(results['lexical']['b3_f1'])}"
        )

    # 3. NDAKG / CRA
    ndakg_dir = run_dir / "ndakg"
    ndakg_dir.mkdir(parents=True, exist_ok=args.resume)
    ndakg_graph = ndakg_dir / GRAPH_FILENAME
    if args.resume and _graph_has_nodes(ndakg_graph):
        print(
            f"\n[ndakg] Found completed graph at {ndakg_graph}; "
            "skipping indexing and re-evaluating..."
        )
    elif args.replay_graph_only:
        cra_tag = "TAMA" if args.tama else "CRA (v1)"
        print(
            f"\n[ndakg] Replaying {len(replay_chunks)} extracted chunks with {cra_tag} from "
            f"{shared_checkpoint_path} (no LLM/Ollama)..."
        )
        replay_graph_from_checkpoint(
            replay_chunks,
            ndakg_dir,
            enable_fuzzy_logic=True,
            args=args,
        )
    else:
        print(
            f"\n[ndakg] Indexing {len(documents)} article documents "
            f"({metadata['paragraph_count']} source paragraphs)..."
        )
        rag = create_rag(
            args,
            ndakg_dir,
            enable_fuzzy_logic=True,
            extraction_checkpoint_path=shared_checkpoint_path,
        )
        rag.insert([doc["text"] for doc in documents])

    graph_paths["ndakg"] = ndakg_graph
    results["ndakg"] = evaluate_graph(ndakg_graph, args.gold_entities)
    results["ndakg"]["entity_list"] = export_entity_list(ndakg_graph, ndakg_dir)
    if results["ndakg"]["nodes"] == 0:
        raise RuntimeError(
            "[ndakg] Produced an empty graph (0 nodes); aborting so failed runs are not logged."
        )
    print(
        f"[ndakg] nodes={results['ndakg']['nodes']}, "
        f"pairwise F1={format_metric(results['ndakg']['pairwise_f1'])}, "
        f"B3 F1={format_metric(results['ndakg']['b3_f1'])}"
    )

    common_comparison = (
        evaluate_common_mentions(graph_paths, args.gold_entities)
        if len(graph_paths) >= 2
        else None
    )
    write_results(run_dir, results, metadata, common_comparison=common_comparison)
    print(f"\nSaved direct deduplication comparison to {run_dir}")
    print((run_dir / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
