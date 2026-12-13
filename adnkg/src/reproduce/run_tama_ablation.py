"""Controlled single-component ablation study for TAMA on VNXXE tuple pools."""

import copy
import json
import re
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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

from tama import TAMAEntityAligner
from tama.similarity import (
    INVALID_ALIAS_VALUES,
    clean_alternate_names,
    surface_variants,
    weighted_neighbourhood_similarity,
)
from minirag.fuzzy_alignment import (
    _identity_context_sufficient,
    _neighbourhood_similarity,
    _temporal_merge_supported,
    _temporal_status,
)
from minirag.kg.networkx_impl import NetworkXStorage
from minirag.operate import _merge_edges_then_upsert, _merge_nodes_then_upsert
import run_entity_dedup_eval as eval_mod
from run_tuple_pool_comparison import (
    DEFAULT_GOLD,
    DEFAULT_HUMAN_SOURCE,
    DEFAULT_LLM_SOURCE,
    load_tuple_pool_chunks,
)

DEFAULT_ABLATION_OUTPUT = REPO_ROOT / "output" / "tuple-pool-eval" / "ablation-t080-n2"
THRESHOLD = 0.80
MIN_SHARED_NEIGHBORS = 2
NEIGHBORHOOD_PRIOR = 0.20

ABLATION_VARIANTS = [
    ("full", "Full TAMA", {}),
    ("no_title_strip", "w/o Title stripping", {"ablation_title_strip": False}),
    ("containment_sim", "Jaccard -> Containment", {"ablation_containment": True}),
    ("single_linkage", "Complete-link -> Single-link", {"ablation_complete_linkage": False}),
    ("unweighted_neigh", "Adamic-Adar -> Unweighted", {"fl_weighted_neighborhood": False}),
    ("greedy_first_match", "Best-Match -> Greedy first", {"ablation_best_match": False}),
    ("no_temporal_guard", "w/o Temporal guard", {"fl_enable_temporal_guard": False}),
    ("no_type_guard", "w/o Type guard", {"fl_enable_type_check": False}),
]


def identity_similarity_ablated(
    name_a: str,
    alts_a: Optional[object],
    name_b: str,
    alts_b: Optional[object],
    type_a: str = "",
    type_b: str = "",
    *,
    enable_title_strip: bool = True,
    use_containment: bool = False,
) -> float:
    """Computes per-surface identity similarity with configurable title stripping and Jaccard/containment."""
    norm_type_a = (type_a or "").strip().upper()
    norm_type_b = (type_b or "").strip().upper()
    allow_title_strip = enable_title_strip and (
        (norm_type_a == "PERSON" and norm_type_b in {"PERSON", "", "UNKNOWN"})
        or (norm_type_b == "PERSON" and norm_type_a in {"PERSON", "", "UNKNOWN"})
    )
    variants_a = surface_variants(name_a, alts_a, allow_person_title_strip=allow_title_strip)
    variants_b = surface_variants(name_b, alts_b, allow_person_title_strip=allow_title_strip)
    if not variants_a or not variants_b:
        return 0.0

    best = 0.0
    for ta in variants_a:
        for tb in variants_b:
            inter_size = len(ta & tb)
            if use_containment:
                score = max(inter_size / len(ta), inter_size / len(tb))
            else:
                union_size = len(ta | tb)
                score = inter_size / union_size if union_size > 0 else 0.0
            if score > best:
                best = score
    return best


class AblatedTAMAAligner(TAMAEntityAligner):
    """TAMA aligner supporting single-component ablations while preserving exact TAMA logic."""

    def __init__(
        self,
        global_config: dict,
        embedding_func=None,
        thres_sim: float | None = None,
        thres_map: float | None = None,
        use_llm_fuzzy: bool | None = None,
    ):
        super().__init__(
            global_config=global_config,
            embedding_func=embedding_func,
            thres_sim=thres_sim,
            thres_map=thres_map,
            use_llm_fuzzy=use_llm_fuzzy,
        )
        self.enable_title_strip = bool(global_config.get("ablation_title_strip", True))
        self.use_containment = bool(global_config.get("ablation_containment", False))
        self.enable_complete_linkage = bool(
            global_config.get("ablation_complete_linkage", True)
        )
        self.enable_best_match = bool(global_config.get("ablation_best_match", True))

    def _id_sim(
        self,
        name_a: str,
        alts_a: Optional[object],
        name_b: str,
        alts_b: Optional[object],
        type_a: str = "",
        type_b: str = "",
    ) -> float:
        return identity_similarity_ablated(
            name_a,
            alts_a,
            name_b,
            alts_b,
            type_a,
            type_b,
            enable_title_strip=self.enable_title_strip,
            use_containment=self.use_containment,
        )

    def _pair_compatible(
        self,
        u: str,
        v: str,
        local_meta: Dict[str, dict],
        local_neighbors: Dict[str, Set[str]],
    ) -> bool:
        mu = local_meta[u]
        mv = local_meta[v]
        if (
            self.enable_type_check
            and mu["type"] not in {"", "UNKNOWN"}
            and mv["type"] not in {"", "UNKNOWN"}
            and mu["type"] != mv["type"]
        ):
            return False
        pair_sim = self._id_sim(u, mu["alts"], v, mv["alts"], mu["type"], mv["type"])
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

    def _cluster_local_kg(self, m_nodes: dict, m_edges: dict) -> Tuple[dict, dict]:
        """Deduplicates entities within a single chunk with complete-link or single-link Union-Find."""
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
        local_neighbors: Dict[str, Set[str]] = defaultdict(set)
        for src, tgt in m_edges.keys():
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
                for v in cluster_members[r2]:
                    if not self._pair_compatible(u, v, local_meta, local_neighbors):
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
                if self.enable_complete_linkage:
                    if not _clusters_compatible(r1, r2):
                        return
                else:
                    if not self._pair_compatible(n1, n2, local_meta, local_neighbors):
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
                if (
                    self._id_sim(
                        ent1, m1["alts"], ent2, m2["alts"], m1["type"], m2["type"]
                    )
                    >= self.thres_sim
                ):
                    union(ent1, ent2)

        clustered_nodes = defaultdict(list)
        for ent, val_list in m_nodes.items():
            root = find(ent)
            for nd in val_list:
                alts = clean_alternate_names(nd.get("alternate_names", []))
                if (
                    ent != root
                    and ent.strip().upper() not in INVALID_ALIAS_VALUES
                    and ent not in alts
                ):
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

    async def align(self, m_nodes, m_edges, knowledge_graph_inst):
        """Aligns local chunk nodes/edges against Core KG using ablated TAMA settings."""
        m_nodes, m_edges = self._cluster_local_kg(m_nodes, m_edges)

        small_entities = list(m_nodes.keys())
        core_entities = self.get_core_entities(knowledge_graph_inst)

        if not core_entities:
            return m_nodes, m_edges

        name_mapping: Dict[str, str] = {}
        temporal_mappings: List[Tuple[str, str]] = []

        working_dir = self.global_config.get("working_dir", ".")
        log_file_path = str(Path(working_dir) / "fuzzy_alignment_decision_log.txt")
        degree_cache: Dict[str, int] = {}

        for s_ent in small_entities:
            s_node_list = m_nodes.get(s_ent, [{}])
            s_node = s_node_list[0] if isinstance(s_node_list, list) and s_node_list else {}
            s_alts = s_node.get("alternate_names", [])
            s_time = s_node.get("time_range")
            s_type = (s_node.get("entity_type") or "").strip().upper()

            s_neighbors = set()
            for src, tgt in m_edges.keys():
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

                id_sim = self._id_sim(s_ent, s_alts, c_ent, c_alts, s_type, c_type)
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
                    if not self.enable_best_match:
                        best_match = c_ent
                        best_decision = f"MERGED ({decision_reason})"
                        break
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
                    log_path = Path(log_file_path)
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as f_log:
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
                if (
                    s_ent != target_name
                    and s_ent.strip().upper() not in INVALID_ALIAS_VALUES
                    and s_ent not in alts
                ):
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


def build_ablated_graph(
    chunks: List[Tuple[str, Tuple[dict, dict]]],
    variant_dir: Path,
    overrides: dict,
) -> Path:
    variant_dir.mkdir(parents=True, exist_ok=True)
    log_path = variant_dir / "fuzzy_alignment_decision_log.txt"
    if log_path.exists():
        log_path.unlink()

    global_config = {
        "working_dir": str(variant_dir),
        "enable_fuzzy_logic": True,
        "fl_min_shared_neighbors": MIN_SHARED_NEIGHBORS,
        "fl_enable_type_check": True,
        "fl_enable_neighborhood": True,
        "fl_enable_temporal_guard": True,
        "fl_enable_event_desc_guard": True,
        "fl_tama": True,
        "fl_weighted_neighborhood": True,
        "fl_neighborhood_prior": NEIGHBORHOOD_PRIOR,
        "ablation_title_strip": True,
        "ablation_containment": False,
        "ablation_complete_linkage": True,
        "ablation_best_match": True,
        "tiktoken_model_name": "gpt-4o-mini",
        "entity_summary_to_max_tokens": 500,
    }
    global_config.update(overrides)
    kg = NetworkXStorage(namespace="chunk_entity_relation", global_config=global_config)

    async def _build() -> None:
        aligner = AblatedTAMAAligner(
            global_config=global_config,
            embedding_func=None,
            thres_sim=THRESHOLD,
            thres_map=THRESHOLD,
            use_llm_fuzzy=False,
        )
        for _chunk_id, (raw_nodes, raw_edges) in chunks:
            m_nodes = copy.deepcopy(raw_nodes)
            m_edges = copy.deepcopy(raw_edges)
            if not m_nodes and not m_edges:
                continue
            aligned_nodes, aligned_edges = await aligner.align(m_nodes, m_edges, kg)
            for k, v in aligned_nodes.items():
                await _merge_nodes_then_upsert(k, v, kg, global_config)
            for k, v in aligned_edges.items():
                await _merge_edges_then_upsert(k[0], k[1], v, kg, global_config)
        await kg.index_done_callback()

    eval_mod._run_coro(_build())
    return variant_dir / eval_mod.GRAPH_FILENAME


def count_decision_logs(log_path: Path) -> Dict[str, int]:
    if not log_path.exists():
        return {"merged": 0, "temporal_map": 0}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    merged = len(re.findall(r"^\s*Decision:\s*MERGED\b", text, flags=re.MULTILINE))
    temporal = len(re.findall(r"^\s*Decision:\s*TEMPORAL MAP\b", text, flags=re.MULTILINE))
    return {"merged": merged, "temporal_map": temporal}


def summarize_fp_diffs(full_res: dict, var_res: dict) -> dict:
    def _pair_counter(res: dict) -> Counter:
        c: Counter = Counter()
        for item in res.get("false_merge_pairs", []):
            s1 = item["left_surface"]
            s2 = item["right_surface"]
            pair = tuple(sorted((s1, s2)))
            node = item["predicted_node"]
            c[(pair[0], pair[1], node)] += 1
        return c

    full_c = _pair_counter(full_res)
    var_c = _pair_counter(var_res)
    added = (var_c - full_c).most_common(10)
    removed = (full_c - var_c).most_common(10)
    return {
        "added_fp_top": [
            {"surfaces": [s1, s2], "predicted_node": node, "count": cnt}
            for (s1, s2, node), cnt in added
        ],
        "removed_fp_top": [
            {"surfaces": [s1, s2], "predicted_node": node, "count": cnt}
            for (s1, s2, node), cnt in removed
        ],
    }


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
        "graph_nodes_with_gold_match",
        "graph_nodes_outside_gold_inventory",
    )
    return {k: res[k] for k in keep if k in res}


def run_pool_ablation(
    pool_key: str,
    pool_name: str,
    csv_path: Path,
    tuple_column: str,
    out_dir: Path,
) -> dict:
    chunks, pool_stats = load_tuple_pool_chunks(csv_path, tuple_column)
    print(f"\n=== [{pool_name}] {pool_stats['tuple_count']} tuples / {len(chunks)} chunks ===", flush=True)

    graph_paths: Dict[str, Path] = {}
    full_eval: Dict[str, dict] = {}
    compact_eval: Dict[str, dict] = {}
    logs_count: Dict[str, dict] = {}
    timings: Dict[str, float] = {}

    for key, label, overrides in ABLATION_VARIANTS:
        t0 = time.time()
        vdir = out_dir / key
        gpath = build_ablated_graph(chunks, vdir, overrides)
        graph_paths[key] = gpath
        res = eval_mod.evaluate_graph(gpath, DEFAULT_GOLD)
        dt = time.time() - t0
        timings[key] = round(dt, 2)
        full_eval[key] = res
        compact_eval[key] = compact_metrics(res)
        logs_count[key] = count_decision_logs(vdir / "fuzzy_alignment_decision_log.txt")
        print(
            f"  [{key:19s}] N={res['nodes']:4d} E={res['edges']:4d} "
            f"G={res['gold_entities_represented']}/{res['gold_entities_total']} "
            f"M={res['gold_mentions_represented']:4d} Amb={res['gold_surface_forms_ambiguous']:2d} "
            f"P={res['pairwise_precision']:.4f} R={res['pairwise_recall']:.4f} "
            f"PF1={res['pairwise_f1']:.4f} B3F1={res['b3_f1']:.4f} "
            f"FP={res['fp_false_merge']:4d} FN={res['fn_missed_merge']:5d} "
            f"(merges={logs_count[key]['merged']}, tmp={logs_count[key]['temporal_map']}, {dt:.1f}s)",
            flush=True,
        )

    common_8way = eval_mod.evaluate_common_mentions(graph_paths, DEFAULT_GOLD)
    common_vs_full = {}
    for key, _label, _overrides in ABLATION_VARIANTS:
        if key == "full":
            continue
        pw = eval_mod.evaluate_common_mentions(
            {"full": graph_paths["full"], key: graph_paths[key]},
            DEFAULT_GOLD,
        )
        common_vs_full[key] = {
            "common_mentions_count": pw["common_mentions_count"],
            "common_entities_count": pw["common_entities_count"],
            "full": pw["methods"]["full"],
            "variant": pw["methods"][key],
        }

    fp_diffs = {
        key: summarize_fp_diffs(full_eval["full"], full_eval[key])
        for key, _label, _overrides in ABLATION_VARIANTS
        if key != "full"
    }

    return {
        "pool_key": pool_key,
        "pool_name": pool_name,
        "metadata": {
            **pool_stats,
            "threshold": THRESHOLD,
            "min_shared_neighbors": MIN_SHARED_NEIGHBORS,
            "neighborhood_prior": NEIGHBORHOOD_PRIOR,
        },
        "variants": {
            key: {
                "label": label,
                "metrics": compact_eval[key],
                "decision_log": logs_count[key],
                "elapsed_sec": timings[key],
            }
            for key, label, _overrides in ABLATION_VARIANTS
        },
        "common_8way": common_8way,
        "common_vs_full": common_vs_full,
        "fp_diffs_vs_full": fp_diffs,
    }


def main() -> None:
    DEFAULT_ABLATION_OUTPUT.mkdir(parents=True, exist_ok=True)
    human_res = run_pool_ablation(
        "human",
        "Human Tuple Pool",
        DEFAULT_HUMAN_SOURCE,
        "Consensus",
        DEFAULT_ABLATION_OUTPUT / "human",
    )
    llm_res = run_pool_ablation(
        "llm",
        "LLM Tuple Pool",
        DEFAULT_LLM_SOURCE,
        "tuple",
        DEFAULT_ABLATION_OUTPUT / "llm",
    )

    payload = {
        "human": human_res,
        "llm": llm_res,
    }
    out_json = DEFAULT_ABLATION_OUTPUT / "ablation_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved ablation summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
