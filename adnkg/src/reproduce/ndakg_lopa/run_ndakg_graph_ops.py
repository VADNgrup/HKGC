"""Graph candidate and materialization operations used by NDAKG.

These operations are defined locally so the NDAKG experiment is runnable and
reviewable without importing another deduplication method's implementation.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import networkx as nx

from minirag.fuzzy_alignment import (
    _identity_context_sufficient,
    _identity_similarity,
    _neighbourhood_similarity,
    _temporal_merge_supported,
    _temporal_status,
)
from reproduce.common.run_entity_dedup_eval import parse_aliases


def compatible_pair(graph: nx.Graph, left: str, right: str, threshold: float,
                    min_shared_neighbors: int) -> dict | None:
    """Generate a type, time, identity, and neighborhood compatible pair."""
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


def _attrs_for_graphml(attributes: dict) -> dict:
    safe = {}
    for key, value in attributes.items():
        if value is None:
            continue
        safe[key] = value if isinstance(value, (str, int, float, bool)) else json.dumps(value, ensure_ascii=False)
    return safe


def materialize_clusters(graph: nx.Graph, clusters: dict) -> tuple[nx.Graph, dict]:
    """Build one GraphML-safe graph from the clusters selected by NDAKG."""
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
