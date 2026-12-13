"""Align passage entities against the core knowledge graph."""

import os
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from minirag.fuzzy_alignment import (
    _identity_context_sufficient,
    _neighbourhood_similarity,
    _temporal_merge_supported,
    _temporal_status,
)

from .local_clustering import cluster_local_kg
from .similarity import (
    INVALID_ALIAS_VALUES,
    clean_alternate_names,
    identity_similarity_v2,
    weighted_neighbourhood_similarity,
)


class TAMAEntityAligner:
    """
    Topology-Aware Multi-Context Alignment (TAMA).

    Improvements over CRA v1:
      - Placeholder alias filtering (`NONE`, `UNKNOWN`, etc.).
      - Symmetric per-surface Jaccard identity similarity with PERSON title stripping.
      - Guarded complete-linkage local clustering with deterministic tie-breaking.
      - Smoothed Adamic-Adar weighted neighborhood similarity with hub damping.
      - Deterministic best-match core alignment by `(identity_sim, neighbourhood_sim)`.
    """

    def __init__(
        self,
        global_config: dict,
        embedding_func=None,
        thres_sim: float | None = None,
        thres_map: float | None = None,
        use_llm_fuzzy: bool | None = None,
    ):
        self.global_config = global_config
        self.embedding_func = embedding_func
        self.min_shared_neighbors = max(
            1, int(global_config.get("fl_min_shared_neighbors", 1))
        )
        self.enable_type_check = bool(global_config.get("fl_enable_type_check", True))
        self.enable_neighborhood = bool(global_config.get("fl_enable_neighborhood", True))
        self.use_weighted_neighborhood = bool(
            global_config.get("fl_weighted_neighborhood", True)
        )
        self.neighborhood_prior = float(global_config.get("fl_neighborhood_prior", 0.20))
        self.enable_temporal_guard = bool(
            global_config.get("fl_enable_temporal_guard", True)
        )
        self.enable_event_desc_guard = bool(
            global_config.get("fl_enable_event_desc_guard", True)
        )

        self.thres_sim = (
            thres_sim
            if thres_sim is not None
            else float(os.getenv("FL_THRES_SIM", "0.75"))
        )
        self.thres_map = (
            thres_map
            if thres_map is not None
            else float(os.getenv("FL_THRES_MAP", "0.75"))
        )

        if use_llm_fuzzy is not None:
            self.use_llm_fuzzy = use_llm_fuzzy
        else:
            self.use_llm_fuzzy = global_config.get(
                "use_llm_fuzzy",
                os.getenv("FL_USE_LLM", "0").lower() in {"1", "true", "yes", "on"},
            )

    def _cluster_local_kg(self, m_nodes: dict, m_edges: dict) -> Tuple[dict, dict]:
        return cluster_local_kg(
            m_nodes,
            m_edges,
            thres_sim=self.thres_sim,
            enable_type_check=self.enable_type_check,
            enable_temporal_guard=self.enable_temporal_guard,
            enable_event_desc_guard=self.enable_event_desc_guard,
            enable_neighborhood=self.enable_neighborhood,
            min_shared_neighbors=self.min_shared_neighbors,
        )

    def get_core_entities(self, knowledge_graph_inst) -> List[str]:
        """Retrieves entity names currently in Core KG."""
        if hasattr(knowledge_graph_inst, "graph"):
            return list(knowledge_graph_inst.graph.nodes)
        try:
            return list(knowledge_graph_inst._graph.nodes)
        except Exception:
            return []

    async def _get_core_node_data(self, knowledge_graph_inst, entity_name: str) -> dict:
        try:
            node = await knowledge_graph_inst.get_node(entity_name)
            return node if node else {}
        except Exception:
            return {}

    async def _get_core_neighbors(self, knowledge_graph_inst, entity_name: str) -> Set[str]:
        neighbors = set()
        try:
            raw_edges = await knowledge_graph_inst.get_node_edges(entity_name)
            if raw_edges:
                for src, tgt in raw_edges:
                    neighbors.add(tgt if src == entity_name else src)
        except Exception:
            pass
        return neighbors

    async def _get_node_degree(
        self,
        knowledge_graph_inst,
        entity_name: str,
        degree_cache: Dict[str, int],
    ) -> int:
        if entity_name in degree_cache:
            return degree_cache[entity_name]
        deg = 0
        graph = getattr(knowledge_graph_inst, "graph", None)
        if graph is None:
            graph = getattr(knowledge_graph_inst, "_graph", None)
        if graph is not None:
            deg = int(graph.degree(entity_name)) if entity_name in graph else 0
        else:
            deg = len(await self._get_core_neighbors(knowledge_graph_inst, entity_name))
        degree_cache[entity_name] = deg
        return deg

    async def _llm_decide_merge(
        self,
        s_ent: str,
        c_ent: str,
        s_node_data: dict,
        c_node_data: dict,
    ) -> bool:
        use_llm_func = self.global_config.get("llm_model_func")
        if not use_llm_func:
            return False

        s_type = s_node_data.get("entity_type", "UNKNOWN")
        c_type = c_node_data.get("entity_type", "UNKNOWN")
        s_desc = s_node_data.get("description", "N/A")
        c_desc = c_node_data.get("description", "N/A")

        prompt = f"""You are an expert historian.
Determine if the following two candidate entities refer to the EXACT SAME historical entity and should be merged into a single node.

Entity 1:
- Name: {s_ent}
- Type: {s_type}
- Description: {s_desc}

Entity 2:
- Name: {c_ent}
- Type: {c_type}
- Description: {c_desc}

Answer with ONLY "YES" or "NO"."""
        try:
            res = await use_llm_func(prompt)
            return bool(res and "YES" in str(res).strip().upper())
        except Exception:
            return False

    async def align(self, m_nodes, m_edges, knowledge_graph_inst):
        """Clusters a passage and aligns its nodes and edges against the core graph."""
        m_nodes, m_edges = self._cluster_local_kg(m_nodes, m_edges)

        small_entities = list(m_nodes.keys())
        core_entities = self.get_core_entities(knowledge_graph_inst)

        if not core_entities:
            return m_nodes, m_edges

        name_mapping: Dict[str, str] = {}
        temporal_mappings: List[Tuple[str, str]] = []

        working_dir = self.global_config.get("working_dir", ".")
        log_file_path = os.path.join(working_dir, "fuzzy_alignment_decision_log.txt")
        degree_cache: Dict[str, int] = {}

        for s_ent in small_entities:
            s_node_list = m_nodes.get(s_ent, [{}])
            s_node = s_node_list[0] if isinstance(s_node_list, list) and s_node_list else {}
            s_alts = s_node.get("alternate_names", [])
            s_time = s_node.get("time_range")
            s_type = (s_node.get("entity_type") or "").strip().upper()

            s_neighbors = set()
            for (src, tgt) in m_edges.keys():
                if src == s_ent:
                    s_neighbors.add(name_mapping.get(tgt, tgt))
                elif tgt == s_ent:
                    s_neighbors.add(name_mapping.get(src, src))

            best_match = None
            best_decision = ""
            best_score: Optional[Tuple[float, float]] = None
            best_temporal_match = None

            for c_ent in core_entities:
                c_node = await self._get_core_node_data(knowledge_graph_inst, c_ent)
                c_type = (c_node.get("entity_type") or "").strip().upper()

                if (
                    self.enable_type_check
                    and s_type
                    and c_type
                    and s_type != "UNKNOWN"
                    and c_type != "UNKNOWN"
                    and s_type != c_type
                ):
                    continue

                c_alts = c_node.get("alternate_names", [])
                c_time = c_node.get("time_range")

                id_sim = identity_similarity_v2(s_ent, s_alts, c_ent, c_alts, s_type, c_type)
                if self.enable_temporal_guard:
                    t_status = _temporal_status(s_time, c_time)
                else:
                    t_status = "no_info"

                if self.enable_neighborhood:
                    c_neighbors = await self._get_core_neighbors(knowledge_graph_inst, c_ent)
                    if self.use_weighted_neighborhood:
                        degrees = {
                            v: await self._get_node_degree(knowledge_graph_inst, v, degree_cache)
                            for v in (s_neighbors | c_neighbors)
                        }
                        neigh_sim = weighted_neighbourhood_similarity(
                            s_neighbors,
                            c_neighbors,
                            degrees,
                            prior=self.neighborhood_prior,
                        )
                    else:
                        neigh_sim = _neighbourhood_similarity(s_neighbors, c_neighbors)
                    shared_neighbor_count = len(s_neighbors & c_neighbors)
                    identity_context_sufficient = _identity_context_sufficient(
                        s_ent,
                        s_type,
                        c_ent,
                        c_type,
                        shared_neighbor_count,
                        self.min_shared_neighbors,
                    )
                else:
                    neigh_sim = 0.0
                    shared_neighbor_count = 0
                    identity_context_sufficient = True

                if self.enable_temporal_guard:
                    temporal_merge_supported = _temporal_merge_supported(
                        s_type,
                        c_type,
                        t_status,
                        s_node.get("description", ""),
                        c_node.get("description", ""),
                        id_sim,
                        self.thres_map,
                        enable_event_desc_guard=self.enable_event_desc_guard,
                    )
                else:
                    temporal_merge_supported = True

                should_merge = False
                decision_reason = ""
                is_temporal = False

                if self.use_llm_fuzzy and (id_sim >= self.thres_sim or neigh_sim >= self.thres_sim):
                    should_merge = await self._llm_decide_merge(s_ent, c_ent, s_node, c_node)
                    decision_reason = "LLM decision"
                else:
                    if (
                        id_sim >= self.thres_map
                        and t_status == "overlap"
                        and identity_context_sufficient
                    ):
                        should_merge = True
                        decision_reason = f"Identity sim ({id_sim:.2f}) + Time overlap"
                    elif (
                        id_sim >= self.thres_map
                        and t_status == "no_info"
                        and identity_context_sufficient
                    ):
                        should_merge = True
                        decision_reason = f"Identity sim ({id_sim:.2f}) + No time info"
                    elif (
                        self.enable_neighborhood
                        and neigh_sim >= self.thres_map
                        and shared_neighbor_count >= self.min_shared_neighbors
                        and temporal_merge_supported
                    ):
                        should_merge = True
                        if self.use_weighted_neighborhood:
                            decision_reason = f"Weighted neighbourhood sim ({neigh_sim:.2f})"
                        else:
                            decision_reason = f"Neighbourhood sim ({neigh_sim:.2f})"
                    elif id_sim >= self.thres_map and t_status == "mismatch":
                        if temporal_merge_supported:
                            should_merge = True
                            decision_reason = (
                                f"Identity sim ({id_sim:.2f}) + Event description support"
                            )
                        else:
                            is_temporal = True

                if should_merge and (
                    not identity_context_sufficient or not temporal_merge_supported
                ):
                    should_merge = False

                if should_merge:
                    score = (round(id_sim, 12), round(neigh_sim, 12))
                    if best_score is None or score > best_score:
                        best_score = score
                        best_match = c_ent
                        best_decision = f"MERGED ({decision_reason})"
                elif is_temporal:
                    best_temporal_match = c_ent

            if best_match is None and best_temporal_match is not None:
                best_match = best_temporal_match
                best_decision = "TEMPORAL MAP"

            if best_match:
                if best_decision.startswith("MERGED"):
                    name_mapping[s_ent] = best_match
                elif best_decision == "TEMPORAL MAP":
                    temporal_mappings.append((s_ent, best_match))

                try:
                    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
                    with open(log_file_path, "a", encoding="utf-8") as f_log:
                        f_log.write(
                            f"Alignment Match:\n"
                            f"  Small Entity: {s_ent} -> Core: {best_match}\n"
                            f"  Decision: {best_decision}\n"
                            f"--------------------------------------------------\n"
                        )
                except Exception:
                    pass

        aligned_nodes = defaultdict(list)
        for s_ent, node_list in m_nodes.items():
            target_name = name_mapping.get(s_ent, s_ent)
            for node in node_list:
                node["entity_name"] = target_name
                alts = clean_alternate_names(node.get("alternate_names", []))
                if s_ent != target_name and s_ent.strip().upper() not in INVALID_ALIAS_VALUES and s_ent not in alts:
                    alts.append(s_ent)
                node["alternate_names"] = alts
            aligned_nodes[target_name].extend(node_list)

        aligned_edges = defaultdict(list)
        for (src, tgt), edge_list in m_edges.items():
            new_src = name_mapping.get(src, src)
            new_tgt = name_mapping.get(tgt, tgt)
            if not isinstance(new_src, str) or not isinstance(new_tgt, str):
                raise TypeError("Graph edge endpoints must be strings.")
            for edge in edge_list:
                edge["src_id"] = new_src
                edge["tgt_id"] = new_tgt
            aligned_edges[tuple(sorted((new_src, new_tgt)))].extend(edge_list)

        for s_ent, c_ent in temporal_mappings:
            mapped_src = name_mapping.get(s_ent, s_ent)
            mapped_tgt = name_mapping.get(c_ent, c_ent)
            if mapped_src != mapped_tgt:
                key = tuple(sorted((mapped_src, mapped_tgt)))
                aligned_edges[key].append(
                    {
                        "src_id": mapped_src,
                        "tgt_id": mapped_tgt,
                        "weight": 1.0,
                        "description": f"Temporal mapping between {mapped_src} and {mapped_tgt}.",
                        "keywords": "RENAMED_TO, temporal_mapping",
                        "source_id": "fuzzy_alignment_temporal",
                        "time_range": "unknown",
                    }
                )

        return dict(aligned_nodes), dict(aligned_edges)
