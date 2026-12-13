"""Guarded complete-linkage clustering within one passage."""

from collections import defaultdict

from minirag.fuzzy_alignment import (
    _identity_context_sufficient,
    _temporal_merge_supported,
    _temporal_status,
)

from .similarity import (
    INVALID_ALIAS_VALUES,
    clean_alternate_names,
    identity_similarity_v2,
)


def cluster_local_kg(
    m_nodes: dict,
    m_edges: dict,
    *,
    thres_sim: float,
    enable_type_check: bool,
    enable_temporal_guard: bool,
    enable_event_desc_guard: bool,
    enable_neighborhood: bool,
    min_shared_neighbors: int,
) -> tuple[dict, dict]:
    """Group compatible entities and remap passage nodes and edges."""
    entities_set = set(m_nodes.keys())
    for src, tgt in m_edges.keys():
        entities_set.add(src)
        entities_set.add(tgt)

    entities = sorted(entities_set)
    if not entities:
        return m_nodes, m_edges

    parent = {e: e for e in entities}
    cluster_types = {
        entity: (
            {str(m_nodes[entity][0].get("entity_type", "UNKNOWN")).upper()}
            - {"", "UNKNOWN"}
            if entity in m_nodes and m_nodes[entity]
            else set()
        )
        for entity in entities
    }
    cluster_members = {entity: [entity] for entity in entities}

    local_meta = {}
    local_neighbors: dict[str, set[str]] = defaultdict(set)
    for (src, tgt) in m_edges.keys():
        if src != tgt:
            local_neighbors[src].add(tgt)
            local_neighbors[tgt].add(src)
    for entity in entities:
        nd = m_nodes[entity][0] if entity in m_nodes and m_nodes[entity] else {}
        local_meta[entity] = {
            "type": str(nd.get("entity_type", "UNKNOWN") or "UNKNOWN").strip().upper(),
            "alts": clean_alternate_names(nd.get("alternate_names", [])),
            "time_range": nd.get("time_range"),
            "description": nd.get("description", ""),
        }

    def find(n):
        if parent[n] == n:
            return n
        parent[n] = find(parent[n])
        return parent[n]

    def _clusters_compatible(r1: str, r2: str) -> bool:
        for u in cluster_members[r1]:
            mu = local_meta[u]
            for v in cluster_members[r2]:
                mv = local_meta[v]
                if (
                    enable_type_check
                    and mu["type"] not in {"", "UNKNOWN"}
                    and mv["type"] not in {"", "UNKNOWN"}
                    and mu["type"] != mv["type"]
                ):
                    return False
                pair_sim = identity_similarity_v2(
                    u, mu["alts"], v, mv["alts"], mu["type"], mv["type"]
                )
                if pair_sim < thres_sim:
                    return False
                if enable_temporal_guard:
                    t_status = _temporal_status(mu["time_range"], mv["time_range"])
                    if not _temporal_merge_supported(
                        mu["type"],
                        mv["type"],
                        t_status,
                        mu["description"],
                        mv["description"],
                        pair_sim,
                        thres_sim,
                        enable_event_desc_guard=enable_event_desc_guard,
                    ):
                        return False
                if enable_neighborhood:
                    shared_count = len(local_neighbors[u] & local_neighbors[v])
                    if not _identity_context_sufficient(
                        u,
                        mu["type"],
                        v,
                        mv["type"],
                        shared_count,
                        min_shared_neighbors,
                    ):
                        return False
        return True

    def union(n1, n2):
        r1 = find(n1)
        r2 = find(n2)
        if r1 != r2:
            if (
                enable_type_check
                and cluster_types[r1]
                and cluster_types[r2]
                and cluster_types[r1] != cluster_types[r2]
            ):
                return
            if not _clusters_compatible(r1, r2):
                return
            keep_r1 = len(r1) > len(r2) or (len(r1) == len(r2) and r1 < r2)
            if keep_r1:
                parent[r2] = r1
                cluster_types[r1].update(cluster_types.pop(r2))
                cluster_members[r1].extend(cluster_members.pop(r2))
            else:
                parent[r1] = r2
                cluster_types[r2].update(cluster_types.pop(r1))
                cluster_members[r2].extend(cluster_members.pop(r1))

    for i in range(len(entities)):
        for j in range(i + 1, len(entities)):
            ent1, ent2 = entities[i], entities[j]
            m1, m2 = local_meta[ent1], local_meta[ent2]
            if identity_similarity_v2(
                ent1, m1["alts"], ent2, m2["alts"], m1["type"], m2["type"]
            ) >= thres_sim:
                union(ent1, ent2)

    clustered_nodes = defaultdict(list)
    for ent, val_list in m_nodes.items():
        root = find(ent)
        for nd in val_list:
            alts = clean_alternate_names(nd.get("alternate_names", []))
            if ent != root and ent.strip().upper() not in INVALID_ALIAS_VALUES and ent not in alts:
                alts.append(ent)
            nd["alternate_names"] = alts
        clustered_nodes[root].extend(val_list)

    clustered_edges = defaultdict(list)
    for (src, tgt), edge_list in m_edges.items():
        r_src, r_tgt = find(src), find(tgt)
        if r_src == r_tgt:
            continue
        for edge in edge_list:
            edge["src_id"] = r_src
            edge["tgt_id"] = r_tgt
        key = tuple(sorted((r_src, r_tgt)))
        clustered_edges[key].extend(edge_list)

    return dict(clustered_nodes), dict(clustered_edges)
