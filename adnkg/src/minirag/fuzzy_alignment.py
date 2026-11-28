import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Set

from .schema import parse_time_range

MIN_EVENT_DESCRIPTION_SHARED_TOKENS = 3
MIN_EVENT_DESCRIPTION_COVERAGE = 0.5
INVALID_ALIAS_VALUES = frozenset(
    {"NONE", "UNKNOWN", "NULL", "N/A", "NA", "KHÔNG RÕ", "KHONG RO", "-"}
)
PERSON_TITLE_PREFIXES = (
    "CHỦ TỊCH",
    "TỔNG THỐNG",
    "THỦ TƯỚNG",
    "ĐẠI TƯỚNG",
    "TRUNG TƯỚNG",
    "THIẾU TƯỚNG",
    "TƯỚNG",
    "ĐẠI TÁ",
    "TRUNG TÁ",
    "THIẾU TÁ",
    "HOÀNG ĐẾ",
    "VUA",
    "ĐỒNG CHÍ",
    "BÁC",
    "ÔNG",
    "BÀ",
    "CỤ",
)


def _clean_alternate_names(alternate_names: Optional[object]) -> List[str]:
    """Normalizes and removes placeholder alias tokens such as NONE or UNKNOWN."""
    if not alternate_names:
        return []
    raw_items: List[str] = []
    if isinstance(alternate_names, list):
        raw_items = [str(item) for item in alternate_names]
    elif isinstance(alternate_names, str):
        stripped = alternate_names.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    raw_items = [str(item) for item in parsed]
                else:
                    raw_items = [stripped]
            except Exception:
                raw_items = [a for a in stripped.split(",")]
        else:
            raw_items = [a for a in stripped.split(",")]
    else:
        raw_items = [str(alternate_names)]

    cleaned: List[str] = []
    seen = set()
    for item in raw_items:
        val = str(item).strip().strip("\"'")
        if not val or val.upper() in INVALID_ALIAS_VALUES or val in seen:
            continue
        seen.add(val)
        cleaned.append(val)
    return cleaned


def _strip_person_title(surface: str) -> str:
    normalized = " ".join(str(surface).upper().split())
    for _ in range(2):
        stripped = False
        for prefix in PERSON_TITLE_PREFIXES:
            token_prefix = prefix + " "
            if normalized.startswith(token_prefix):
                remainder = normalized[len(token_prefix) :].strip()
                if remainder:
                    normalized = remainder
                    stripped = True
                    break
        if not stripped:
            break
    return normalized


def _surface_variants(
    name: str,
    alternate_names: Optional[object],
    allow_person_title_strip: bool = False,
) -> List[Set[str]]:
    surfaces: List[str] = []
    main_name = str(name or "").strip().strip("\"'")
    if main_name and main_name.upper() not in INVALID_ALIAS_VALUES:
        surfaces.append(main_name)
    surfaces.extend(_clean_alternate_names(alternate_names))

    variants: List[Set[str]] = []
    seen_sets = set()
    for surface in surfaces:
        tokens = set(re.findall(r"\w+", surface.upper()))
        if tokens:
            key = frozenset(tokens)
            if key not in seen_sets:
                seen_sets.add(key)
                variants.append(tokens)
        if allow_person_title_strip:
            stripped_surface = _strip_person_title(surface)
            stripped_tokens = set(re.findall(r"\w+", stripped_surface))
            if stripped_tokens:
                key = frozenset(stripped_tokens)
                if key not in seen_sets:
                    seen_sets.add(key)
                    variants.append(stripped_tokens)
    return variants


def _identity_similarity_v2(
    name_a: str,
    alts_a: Optional[object],
    name_b: str,
    alts_b: Optional[object],
    type_a: str = "",
    type_b: str = "",
) -> float:
    """
    Computes symmetric per-surface Jaccard similarity with placeholder filtering
    and optional historical title stripping for PERSON entities.
    """
    norm_type_a = (type_a or "").strip().upper()
    norm_type_b = (type_b or "").strip().upper()
    allow_title_strip = (
        (norm_type_a == "PERSON" and norm_type_b in {"PERSON", "", "UNKNOWN"})
        or (norm_type_b == "PERSON" and norm_type_a in {"PERSON", "", "UNKNOWN"})
    )
    variants_a = _surface_variants(name_a, alts_a, allow_person_title_strip=allow_title_strip)
    variants_b = _surface_variants(name_b, alts_b, allow_person_title_strip=allow_title_strip)
    if not variants_a or not variants_b:
        return 0.0

    best = 0.0
    for ta in variants_a:
        for tb in variants_b:
            union_size = len(ta | tb)
            if union_size > 0:
                score = len(ta & tb) / union_size
                if score > best:
                    best = score
    return best


def parse_entity_tokens(name: str, alternate_names: Optional[List[str]]) -> Set[str]:
    """Extracts uppercase normalized word tokens from a name and its alternate names."""
    all_names = [name]
    if alternate_names:
        if isinstance(alternate_names, list):
            all_names.extend(alternate_names)
        elif isinstance(alternate_names, str):
            all_names.extend([a.strip() for a in alternate_names.split(",") if a.strip()])

    tokens = set()
    for n in all_names:
        if n:
            tokens.update(re.findall(r"\w+", str(n).upper()))
    return tokens


def _identity_similarity(
    name_a: str, alts_a: Optional[List[str]], name_b: str, alts_b: Optional[List[str]]
) -> float:
    """
    Computes Identity Similarity between two nodes A and B:
    max( |A_tokens ∩ B_tokens| / |A_tokens|, |A_tokens ∩ B_tokens| / |B_tokens| )
    """
    tokens_a = parse_entity_tokens(name_a, alts_a)
    tokens_b = parse_entity_tokens(name_b, alts_b)

    if not tokens_a or not tokens_b:
        return 0.0

    inter = len(tokens_a & tokens_b)
    sim_a = inter / len(tokens_a)
    sim_b = inter / len(tokens_b)
    return max(sim_a, sim_b)


def _neighbourhood_similarity(neighbors_a: Set[str], neighbors_b: Set[str]) -> float:
    """
    Computes Neighbourhood Similarity between two nodes A and B:
    max( |A_neigh ∩ B_neigh| / |A_neigh|, |A_neigh ∩ B_neigh| / |B_neigh| )
    """
    if not neighbors_a or not neighbors_b:
        return 0.0

    inter = len(neighbors_a & neighbors_b)
    sim_a = inter / len(neighbors_a)
    sim_b = inter / len(neighbors_b)
    return max(sim_a, sim_b)


def _identity_context_sufficient(
    name_a: str,
    type_a: str,
    name_b: str,
    type_b: str,
    shared_neighbor_count: int,
    min_shared_neighbors: int,
) -> bool:
    partial_organization_name = (
        type_a == "ORGANIZATION"
        and type_b == "ORGANIZATION"
        and name_a.strip().casefold() != name_b.strip().casefold()
    )
    return not partial_organization_name or shared_neighbor_count >= min_shared_neighbors


def _event_description_support(desc_a: str, desc_b: str) -> bool:
    stop_words = {
        "A", "AN", "THE", "IN", "OF", "TO", "FOR", "AND", "BY", "ON",
        "WITH", "AMONG", "ITS", "AS", "AT", "FROM",
    }
    tokens_a = set(re.findall(r"\w+", str(desc_a).upper())) - stop_words
    tokens_b = set(re.findall(r"\w+", str(desc_b).upper())) - stop_words
    if not tokens_a or not tokens_b:
        return False
    shared = tokens_a & tokens_b
    return (
        len(shared) >= MIN_EVENT_DESCRIPTION_SHARED_TOKENS
        and len(shared) / min(len(tokens_a), len(tokens_b))
        >= MIN_EVENT_DESCRIPTION_COVERAGE
    )


def _temporal_merge_supported(
    type_a: str,
    type_b: str,
    time_status: str,
    desc_a: str,
    desc_b: str,
    identity_similarity: float,
    identity_threshold: float,
    enable_event_desc_guard: bool = True,
) -> bool:
    if time_status != "mismatch":
        return True
    if not enable_event_desc_guard:
        return False
    return (
        type_a == "EVENT"
        and type_b == "EVENT"
        and identity_similarity >= identity_threshold
        and _event_description_support(desc_a, desc_b)
    )


def _temporal_status(time_a: Optional[str], time_b: Optional[str]) -> str:
    """
    Determines time relationship between time_a and time_b.
    Returns:
        "no_info" if either time is unknown/unparseable.
        "overlap" if both time ranges overlap.
        "mismatch" if both are known but do not overlap.
    """
    range_a = parse_time_range(time_a)
    range_b = parse_time_range(time_b)

    if range_a is None or range_b is None:
        return "no_info"

    start_a, end_a = range_a
    start_b, end_b = range_b

    if max(start_a, start_b) <= min(end_a, end_b):
        return "overlap"
    return "mismatch"


class FloraEntityAligner:
    """
    Simplified Knowledge Graph Entity Alignment.

    Decision Logic for nodes A & B:
      - identity_similarity: token overlap of (name + alternate_names)
      - neighbourhood_similarity: ratio overlap of graph neighbors
      - time_status: overlap / no_info / mismatch

      ACCEPT if:
        1. identity_similarity >= thres and time_status == 'overlap'
        2. identity_similarity >= thres and time_status == 'no_info'
        3. neighbourhood_similarity >= thres with shared-neighbor support and no
           unsupported temporal mismatch
        4. identity_similarity >= thres and a mismatched EVENT pair has description support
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
        self.enable_temporal_guard = bool(
            global_config.get("fl_enable_temporal_guard", True)
        )
        self.enable_event_desc_guard = bool(
            global_config.get("fl_enable_event_desc_guard", True)
        )
        self.cra_v2 = bool(global_config.get("fl_cra_v2", False))

        # Load threshold settings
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
        """
        Deduplicates entities within a single chunk using Union-Find based on high identity similarity.
        """
        entities_set = set(m_nodes.keys())
        for src, tgt in m_edges.keys():
            entities_set.add(src)
            entities_set.add(tgt)

        entities = sorted(entities_set) if self.cra_v2 else list(entities_set)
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
        local_neighbors: Dict[str, Set[str]] = defaultdict(set)
        if self.cra_v2:
            for (src, tgt) in m_edges.keys():
                if src != tgt:
                    local_neighbors[src].add(tgt)
                    local_neighbors[tgt].add(src)
            for entity in entities:
                nd = m_nodes[entity][0] if entity in m_nodes and m_nodes[entity] else {}
                local_meta[entity] = {
                    "type": str(nd.get("entity_type", "UNKNOWN") or "UNKNOWN").strip().upper(),
                    "alts": _clean_alternate_names(nd.get("alternate_names", [])),
                    "time_range": nd.get("time_range"),
                    "description": nd.get("description", ""),
                }

        def find(n):
            if parent[n] == n:
                return n
            parent[n] = find(parent[n])
            return parent[n]

        def _v2_clusters_compatible(r1: str, r2: str) -> bool:
            for u in cluster_members[r1]:
                mu = local_meta[u]
                for v in cluster_members[r2]:
                    mv = local_meta[v]
                    if (
                        self.enable_type_check
                        and mu["type"] not in {"", "UNKNOWN"}
                        and mv["type"] not in {"", "UNKNOWN"}
                        and mu["type"] != mv["type"]
                    ):
                        return False
                    pair_sim = _identity_similarity_v2(
                        u, mu["alts"], v, mv["alts"], mu["type"], mv["type"]
                    )
                    if pair_sim < self.thres_sim:
                        return False
                    if self.enable_temporal_guard:
                        t_status = _temporal_status(mu["time_range"], mv["time_range"])
                        if not _temporal_merge_supported(
                            mu["type"],
                            mv["type"],
                            t_status,
                            mu["description"],
                            mv["description"],
                            pair_sim,
                            self.thres_sim,
                            enable_event_desc_guard=self.enable_event_desc_guard,
                        ):
                            return False
                    if self.enable_neighborhood:
                        shared_count = len(local_neighbors[u] & local_neighbors[v])
                        if not _identity_context_sufficient(
                            u,
                            mu["type"],
                            v,
                            mv["type"],
                            shared_count,
                            self.min_shared_neighbors,
                        ):
                            return False
            return True

        def union(n1, n2):
            r1 = find(n1)
            r2 = find(n2)
            if r1 != r2:
                if (
                    self.enable_type_check
                    and cluster_types[r1]
                    and cluster_types[r2]
                    and cluster_types[r1] != cluster_types[r2]
                ):
                    return
                if self.cra_v2:
                    if not _v2_clusters_compatible(r1, r2):
                        return
                    keep_r1 = len(r1) > len(r2) or (len(r1) == len(r2) and r1 < r2)
                else:
                    keep_r1 = len(r1) >= len(r2)

                if keep_r1:
                    parent[r2] = r1
                    cluster_types[r1].update(cluster_types.pop(r2))
                    cluster_members[r1].extend(cluster_members.pop(r2))
                else:
                    parent[r1] = r2
                    cluster_types[r2].update(cluster_types.pop(r1))
                    cluster_members[r2].extend(cluster_members.pop(r1))

        # Cluster similar nodes within chunk
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                ent1, ent2 = entities[i], entities[j]
                if self.cra_v2:
                    m1, m2 = local_meta[ent1], local_meta[ent2]
                    if _identity_similarity_v2(
                        ent1, m1["alts"], ent2, m2["alts"], m1["type"], m2["type"]
                    ) >= self.thres_sim:
                        union(ent1, ent2)
                else:
                    alts1 = m_nodes.get(ent1, [{}])[0].get("alternate_names", []) if ent1 in m_nodes else []
                    alts2 = m_nodes.get(ent2, [{}])[0].get("alternate_names", []) if ent2 in m_nodes else []
                    if _identity_similarity(ent1, alts1, ent2, alts2) >= self.thres_sim:
                        union(ent1, ent2)

        # Merge node definitions
        clustered_nodes = defaultdict(list)
        for ent, val_list in m_nodes.items():
            root = find(ent)
            for nd in val_list:
                if self.cra_v2:
                    alts = _clean_alternate_names(nd.get("alternate_names", []))
                    if ent != root and ent.strip().upper() not in INVALID_ALIAS_VALUES and ent not in alts:
                        alts.append(ent)
                    nd["alternate_names"] = alts
                elif ent != root:
                    alts = nd.get("alternate_names", [])
                    if isinstance(alts, list):
                        if ent not in alts:
                            alts.append(ent)
                    elif isinstance(alts, str):
                        alts = [a.strip() for a in alts.split(",") if a.strip()]
                        if ent not in alts:
                            alts.append(ent)
                        nd["alternate_names"] = alts
            clustered_nodes[root].extend(val_list)

        # Update edges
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
        # 1. Local clustering within chunk
        m_nodes, m_edges = self._cluster_local_kg(m_nodes, m_edges)

        small_entities = list(m_nodes.keys())
        core_entities = self.get_core_entities(knowledge_graph_inst)

        if not core_entities:
            return m_nodes, m_edges

        name_mapping: Dict[str, str] = {}
        temporal_mappings: List[Tuple[str, str]] = []

        working_dir = self.global_config.get("working_dir", ".")
        log_file_path = os.path.join(working_dir, "fuzzy_alignment_decision_log.txt")

        # 2. Match small entities to core entities
        for s_ent in small_entities:
            s_node_list = m_nodes.get(s_ent, [{}])
            s_node = s_node_list[0] if isinstance(s_node_list, list) and s_node_list else {}
            s_alts = s_node.get("alternate_names", [])
            s_time = s_node.get("time_range")
            s_type = (s_node.get("entity_type") or "").strip().upper()

            # Small KG local neighbors for s_ent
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

                # Entity type safety check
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

                if self.cra_v2:
                    id_sim = _identity_similarity_v2(s_ent, s_alts, c_ent, c_alts, s_type, c_type)
                else:
                    id_sim = _identity_similarity(s_ent, s_alts, c_ent, c_alts)
                if self.enable_temporal_guard:
                    t_status = _temporal_status(s_time, c_time)
                else:
                    t_status = "no_info"

                if self.enable_neighborhood:
                    c_neighbors = await self._get_core_neighbors(
                        knowledge_graph_inst, c_ent
                    )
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

                # Decision Rules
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
                    if self.cra_v2:
                        score = (round(id_sim, 12), round(neigh_sim, 12))
                        if best_score is None or score > best_score:
                            best_score = score
                            best_match = c_ent
                            best_decision = f"MERGED ({decision_reason})"
                    else:
                        best_match = c_ent
                        best_decision = f"MERGED ({decision_reason})"
                        break
                elif is_temporal:
                    if self.cra_v2:
                        best_temporal_match = c_ent
                    else:
                        best_match = c_ent
                        best_decision = "TEMPORAL MAP"

            if self.cra_v2 and best_match is None and best_temporal_match is not None:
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

        # 3. Apply mappings to nodes and edges
        aligned_nodes = defaultdict(list)
        for s_ent, node_list in m_nodes.items():
            target_name = name_mapping.get(s_ent, s_ent)
            for node in node_list:
                node["entity_name"] = target_name
                if self.cra_v2:
                    alts = _clean_alternate_names(node.get("alternate_names", []))
                    if s_ent != target_name and s_ent.strip().upper() not in INVALID_ALIAS_VALUES and s_ent not in alts:
                        alts.append(s_ent)
                    node["alternate_names"] = alts
                elif s_ent != target_name:
                    alts = node.get("alternate_names", [])
                    if isinstance(alts, list):
                        if s_ent not in alts:
                            alts.append(s_ent)
                    elif isinstance(alts, str):
                        alts = [a.strip() for a in alts.split(",") if a.strip()]
                        if s_ent not in alts:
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

        # Temporal mappings edges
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
