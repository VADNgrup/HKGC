import json
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx

from .fuzzy_alignment import (
    FloraEntityAligner,
    _clean_alternate_names,
    _event_description_support,
    _identity_context_sufficient,
    _identity_similarity_v2,
    _temporal_merge_supported,
)
from .schema import clean_entity_info

REPRODUCE_DIR = Path(__file__).resolve().parents[1] / "reproduce"
if str(REPRODUCE_DIR) not in sys.path:
    sys.path.insert(0, str(REPRODUCE_DIR))

from run_entity_dedup_eval import build_lexical_graph, compute_b3_metrics


class EntityTypeNormalizationTests(unittest.TestCase):
    def test_explicit_vietnamese_name_prefixes_override_inconsistent_types(self):
        organization = clean_entity_info(
            "Nha Bình dân học vụ", "event", "A historical institution"
        )
        event = clean_entity_info(
            "Phong trào Bình dân học vụ", "organization", "A historical campaign"
        )

        self.assertIsNotNone(organization)
        self.assertIsNotNone(event)
        self.assertEqual(organization[1], "ORGANIZATION")
        self.assertEqual(event[1], "EVENT")


class LocalClusterTypeGuardTests(unittest.TestCase):
    def setUp(self):
        self.aligner = FloraEntityAligner({})

    def cluster(self, entity_types):
        nodes = {
            name: [{"entity_type": entity_type, "alternate_names": []}]
            for name, entity_type in entity_types.items()
        }
        clustered, _ = self.aligner._cluster_local_kg(nodes, {})
        return clustered

    def test_conflicting_known_types_are_not_merged(self):
        clustered = self.cluster(
            {
                "BÌNH DÂN HỌC VỤ": "EVENT",
                "NHA BÌNH DÂN HỌC VỤ": "ORGANIZATION",
            }
        )

        self.assertEqual(len(clustered), 2)

    def test_unknown_node_cannot_bridge_different_known_types(self):
        clustered = self.cluster(
            {
                "BÌNH DÂN HỌC VỤ": "EVENT",
                "NHA BÌNH DÂN HỌC VỤ": "UNKNOWN",
                "NHA BÌNH DÂN HỌC VỤ PHONG TRÀO": "ORGANIZATION",
            }
        )

        self.assertEqual(len(clustered), 2)
        cluster_types = [
            {node["entity_type"] for node in node_lists}
            for node_lists in clustered.values()
        ]
        self.assertFalse(
            any({"EVENT", "ORGANIZATION"}.issubset(types) for types in cluster_types)
        )

    def test_same_known_types_still_merge_by_identity(self):
        clustered = self.cluster(
            {
                "BÌNH DÂN HỌC VỤ": "EVENT",
                "NHA BÌNH DÂN HỌC VỤ": "EVENT",
            }
        )

        self.assertEqual(len(clustered), 1)


class OrganizationIdentityContextTests(unittest.TestCase):
    def test_partial_organization_name_requires_shared_neighbors(self):
        self.assertFalse(
            _identity_context_sufficient(
                "Mặt trận Việt Minh",
                "ORGANIZATION",
                "Việt Minh",
                "ORGANIZATION",
                shared_neighbor_count=1,
                min_shared_neighbors=2,
            )
        )
        self.assertTrue(
            _identity_context_sufficient(
                "Mặt trận Việt Minh",
                "ORGANIZATION",
                "Việt Minh",
                "ORGANIZATION",
                shared_neighbor_count=2,
                min_shared_neighbors=2,
            )
        )

    def test_identical_organization_names_do_not_need_extra_context(self):
        self.assertTrue(
            _identity_context_sufficient(
                "Việt Minh",
                "ORGANIZATION",
                " VIỆT MINH ",
                "ORGANIZATION",
                shared_neighbor_count=0,
                min_shared_neighbors=2,
            )
        )


class EventTemporalAliasTests(unittest.TestCase):
    def test_description_support_recognizes_same_event_across_periods(self):
        early_description = (
            "A nationwide literacy campaign launched by the Provisional Government "
            "of the Democratic Republic of Vietnam on September 8, 1945, to eradicate "
            "illiteracy among the entire population."
        )
        later_description = (
            "A mass literacy campaign launched in Vietnam to eliminate illiteracy, "
            "particularly in the South."
        )

        self.assertTrue(
            _event_description_support(early_description, later_description)
        )
        self.assertTrue(
            _temporal_merge_supported(
                "EVENT",
                "EVENT",
                "mismatch",
                early_description,
                later_description,
                identity_similarity=0.9,
                identity_threshold=0.8,
            )
        )

    def test_unrelated_event_descriptions_do_not_override_temporal_conflict(self):
        self.assertFalse(
            _event_description_support(
                "A literacy campaign to eradicate illiteracy in Vietnam.",
                "A military campaign to capture a northern fortress.",
            )
        )
        self.assertFalse(
            _temporal_merge_supported(
                "EVENT",
                "EVENT",
                "mismatch",
                "A literacy campaign to eradicate illiteracy in Vietnam.",
                "A military campaign to capture a northern fortress.",
                identity_similarity=0.9,
                identity_threshold=0.8,
            )
        )

    def test_neighborhood_evidence_alone_cannot_override_time_mismatch(self):
        self.assertFalse(
            _temporal_merge_supported(
                "PERSON",
                "PERSON",
                "mismatch",
                "A historical person",
                "Another historical person",
                identity_similarity=0.9,
                identity_threshold=0.8,
            )
        )

    def test_event_description_cannot_override_time_without_identity_support(self):
        self.assertFalse(
            _temporal_merge_supported(
                "EVENT",
                "EVENT",
                "mismatch",
                "A literacy campaign to eradicate illiteracy in Vietnam.",
                "A literacy campaign to eradicate illiteracy in Vietnam.",
                identity_similarity=0.6,
                identity_threshold=0.8,
            )
        )


def _run_coro(coro):
    """Drive non-I/O async mocks without opening an asyncio socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class _MockGraphStorage:
    def __init__(self, nodes: dict, edges: list[tuple[str, str]]):
        self.graph = nx.Graph()
        for name, attrs in nodes.items():
            self.graph.add_node(name, **attrs)
        for src, tgt in edges:
            self.graph.add_edge(src, tgt)

    async def get_node(self, entity_name: str) -> dict:
        return dict(self.graph.nodes[entity_name]) if entity_name in self.graph else {}

    async def get_node_edges(self, entity_name: str):
        if entity_name not in self.graph:
            return []
        return list(self.graph.edges(entity_name))


class AblationFlagsTests(unittest.TestCase):
    def test_no_type_check_allows_cross_type_merge(self):
        core = _MockGraphStorage(
            {
                "HỒ CHÍ MINH": {
                    "entity_type": "PERSON",
                    "alternate_names": [],
                    "time_range": "1890-1969",
                    "description": "Leader",
                }
            },
            [],
        )
        m_nodes = {
            "THÀNH PHỐ HỒ CHÍ MINH": [
                {
                    "entity_name": "THÀNH PHỐ HỒ CHÍ MINH",
                    "entity_type": "LOCATION",
                    "alternate_names": [],
                    "time_range": "1976",
                    "description": "City",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            strict = FloraEntityAligner(
                {"working_dir": tmp, "fl_enable_type_check": True, "fl_enable_temporal_guard": False},
                thres_sim=0.7,
                thres_map=0.7,
            )
            relaxed = FloraEntityAligner(
                {"working_dir": tmp, "fl_enable_type_check": False, "fl_enable_temporal_guard": False},
                thres_sim=0.7,
                thres_map=0.7,
            )
            strict_nodes, _ = _run_coro(strict.align(dict(m_nodes), {}, core))
            relaxed_nodes, _ = _run_coro(relaxed.align(dict(m_nodes), {}, core))
        self.assertIn("THÀNH PHỐ HỒ CHÍ MINH", strict_nodes)
        self.assertIn("HỒ CHÍ MINH", relaxed_nodes)

    def test_no_neighborhood_disables_neighbor_merge(self):
        core = _MockGraphStorage(
            {
                "VIỆT MINH": {"entity_type": "ORGANIZATION", "alternate_names": [], "time_range": "1945", "description": ""},
                "N1": {"entity_type": "LOCATION", "alternate_names": []},
                "N2": {"entity_type": "EVENT", "alternate_names": []},
            },
            [("VIỆT MINH", "N1"), ("VIỆT MINH", "N2")],
        )
        m_nodes = {
            "MẶT TRẬN ĐỘC LẬP": [
                {"entity_name": "MẶT TRẬN ĐỘC LẬP", "entity_type": "ORGANIZATION", "alternate_names": [], "time_range": "1945", "description": ""}
            ]
        }
        m_edges = {
            ("MẶT TRẬN ĐỘC LẬP", "N1"): [{"src_id": "MẶT TRẬN ĐỘC LẬP", "tgt_id": "N1"}],
            ("MẶT TRẬN ĐỘC LẬP", "N2"): [{"src_id": "MẶT TRẬN ĐỘC LẬP", "tgt_id": "N2"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            with_neigh = FloraEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 2, "fl_enable_neighborhood": True},
                thres_sim=0.8,
                thres_map=0.8,
            )
            no_neigh = FloraEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 2, "fl_enable_neighborhood": False},
                thres_sim=0.8,
                thres_map=0.8,
            )
            nodes_on, _ = _run_coro(with_neigh.align(dict(m_nodes), dict(m_edges), core))
            nodes_off, _ = _run_coro(no_neigh.align(dict(m_nodes), dict(m_edges), core))
        self.assertIn("VIỆT MINH", nodes_on)
        self.assertIn("MẶT TRẬN ĐỘC LẬP", nodes_off)

    def test_no_temporal_guard_merges_mismatched_person_dates(self):
        core = _MockGraphStorage(
            {"NGUYỄN VĂN A": {"entity_type": "PERSON", "alternate_names": [], "time_range": "1885", "description": "Person 1"}},
            [],
        )
        m_nodes = {
            "CỤ NGUYỄN VĂN A": [{"entity_name": "CỤ NGUYỄN VĂN A", "entity_type": "PERSON", "alternate_names": [], "time_range": "1954", "description": "Person 2"}]
        }
        with tempfile.TemporaryDirectory() as tmp:
            guarded = FloraEntityAligner(
                {"working_dir": tmp, "fl_enable_temporal_guard": True}, thres_sim=0.8, thres_map=0.8
            )
            unguarded = FloraEntityAligner(
                {"working_dir": tmp, "fl_enable_temporal_guard": False}, thres_sim=0.8, thres_map=0.8
            )
            nodes_guarded, edges_guarded = _run_coro(guarded.align(dict(m_nodes), {}, core))
            nodes_unguarded, edges_unguarded = _run_coro(unguarded.align(dict(m_nodes), {}, core))
        self.assertIn("CỤ NGUYỄN VĂN A", nodes_guarded)
        self.assertEqual(len(edges_guarded), 1)  # TEMPORAL MAP edge created
        self.assertIn("NGUYỄN VĂN A", nodes_unguarded)
        self.assertNotIn("CỤ NGUYỄN VĂN A", nodes_unguarded)
        self.assertEqual(len(edges_unguarded), 0)

    def test_no_event_desc_guard_blocks_event_description_override(self):
        desc_a = "A nationwide literacy campaign launched in Vietnam to eradicate illiteracy among people."
        desc_b = "A mass literacy campaign launched in Vietnam to eliminate illiteracy in the South."
        self.assertTrue(
            _temporal_merge_supported(
                "EVENT", "EVENT", "mismatch", desc_a, desc_b, 0.9, 0.8, enable_event_desc_guard=True
            )
        )
        self.assertFalse(
            _temporal_merge_supported(
                "EVENT", "EVENT", "mismatch", desc_a, desc_b, 0.9, 0.8, enable_event_desc_guard=False
            )
        )


class B3AndLexicalTests(unittest.TestCase):
    def test_compute_b3_metrics(self):
        perfect = [
            {"predicted_node": "A", "gold_entity_id": "G1"},
            {"predicted_node": "A", "gold_entity_id": "G1"},
            {"predicted_node": "B", "gold_entity_id": "G2"},
        ]
        p, r, f1 = compute_b3_metrics(perfect)
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f1, 1.0)

        singletons = [
            {"predicted_node": "N1", "gold_entity_id": "G1"},
            {"predicted_node": "N2", "gold_entity_id": "G1"},
        ]
        p2, r2, f1_2 = compute_b3_metrics(singletons)
        self.assertAlmostEqual(p2, 1.0)
        self.assertAlmostEqual(r2, 0.5)
        self.assertAlmostEqual(f1_2, 2 / 3)

    def test_build_lexical_graph_preserves_diacritics_and_merges_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_graphml = tmp_dir / "minirag.graphml"
            out_graphml = tmp_dir / "lexical.graphml"

            g = nx.Graph()
            g.add_node("Xô-viết Nghệ Tĩnh", entity_type="EVENT", alternate_names="[]", description="d1", source_id="c1")
            g.add_node("Xô viết Nghệ Tĩnh", entity_type="EVENT", alternate_names="[]", description="d2", source_id="c2")
            g.add_node("Bắc Kạn", entity_type="LOCATION", alternate_names="[]", description="d3", source_id="c3")
            g.add_node("Bắc Cạn", entity_type="LOCATION", alternate_names="[]", description="d4", source_id="c4")
            g.add_edge("Xô-viết Nghệ Tĩnh", "Bắc Kạn", weight=1.0, description="e1", keywords="k1", source_id="c1")
            nx.write_graphml(g, src_graphml)

            build_lexical_graph(src_graphml, out_graphml)
            lex = nx.read_graphml(out_graphml)
            # Xô-viết Nghệ Tĩnh and Xô viết Nghệ Tĩnh merge (punctuation/case), while Bắc Kạn != Bắc Cạn
            self.assertEqual(lex.number_of_nodes(), 3)
            self.assertEqual(lex.number_of_edges(), 1)
            merged_node = "Xô-viết Nghệ Tĩnh" if "Xô-viết Nghệ Tĩnh" in lex else "Xô viết Nghệ Tĩnh"
            alts = json.loads(lex.nodes[merged_node]["alternate_names"])
            self.assertEqual(len(alts), 1)


class CRAv2Tests(unittest.TestCase):
    def test_none_alias_filtering_prevents_castor_lea_merge(self):
        self.assertEqual(_clean_alternate_names(["NONE", "unknown", "LÉA", "LÉA"]), ["LÉA"])
        sim = _identity_similarity_v2(
            "CUỘC HÀNH QUÂN CASTOR",
            ["NONE"],
            "CUỘC HÀNH QUÂN LÉA",
            ["NONE"],
            "EVENT",
            "EVENT",
        )
        self.assertLess(sim, 0.80)

        core = _MockGraphStorage(
            {
                "CUỘC HÀNH QUÂN LÉA": {
                    "entity_type": "EVENT",
                    "alternate_names": ["NONE"],
                    "time_range": "1947",
                    "description": "Military operation",
                }
            },
            [],
        )
        m_nodes = {
            "CUỘC HÀNH QUÂN CASTOR": [
                {
                    "entity_name": "CUỘC HÀNH QUÂN CASTOR",
                    "entity_type": "EVENT",
                    "alternate_names": ["NONE"],
                    "time_range": "1953",
                    "description": "Operation in Dien Bien Phu",
                }
            ]
        }
        aligner = FloraEntityAligner({"working_dir": ".", "fl_cra_v2": True}, thres_sim=0.8, thres_map=0.8)
        aligned_nodes, _ = _run_coro(aligner.align(m_nodes, {}, core))
        self.assertIn("CUỘC HÀNH QUÂN CASTOR", aligned_nodes)
        self.assertEqual(aligned_nodes["CUỘC HÀNH QUÂN CASTOR"][0]["alternate_names"], [])

    def test_symmetric_jaccard_blocks_containment_fp_and_preserves_person_titles(self):
        self.assertLess(
            _identity_similarity_v2(
                "XÔ-VIẾT NGHỆ TĨNH", [], "BẢO TÀNG XÔ VIẾT NGHỆ TĨNH", [], "EVENT", "EVENT"
            ),
            0.80,
        )
        self.assertLess(
            _identity_similarity_v2("PHÁP", [], "QUÂN PHÁP", [], "ORGANIZATION", "ORGANIZATION"),
            0.80,
        )
        self.assertLess(
            _identity_similarity_v2("BẮC KỲ", [], "BẮC TRUNG KỲ", [], "PLACE", "PLACE"),
            0.80,
        )
        self.assertEqual(
            _identity_similarity_v2("VUA BẢO ĐẠI", [], "BẢO ĐẠI", [], "PERSON", "PERSON"),
            1.0,
        )
        self.assertEqual(
            _identity_similarity_v2(
                "ĐẠI TÁ CHARLES PIROTH", [], "CHARLES PIROTH", [], "PERSON", "PERSON"
            ),
            1.0,
        )

    def test_guarded_complete_linkage_local_cluster_and_determinism(self):
        # 1. Complete linkage blocks transitive bridge ("BẮC KỲ" -> "BẮC TRUNG KỲ" -> "TRUNG KỲ")
        aligner_bridge = FloraEntityAligner({"fl_cra_v2": True}, thres_sim=0.60, thres_map=0.60)
        nodes_bridge = {
            "BẮC KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
            "BẮC TRUNG KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
            "TRUNG KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
        }
        c_nodes, _ = aligner_bridge._cluster_local_kg(nodes_bridge, {})
        self.assertGreaterEqual(len(c_nodes), 2)
        self.assertFalse("BẮC KỲ" in c_nodes and "TRUNG KỲ" in c_nodes.get("BẮC KỲ", [{}])[0].get("alternate_names", []))

        # 2. Temporal mismatch inside local chunk blocks merging mismatched years
        nodes_time_mismatch = {
            "THÁNG 9 NĂM 1946": [{"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1946", "description": "d9"}],
            "THÁNG 8 NĂM 1945": [{"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d8"}],
        }
        c_time_mismatch, _ = aligner_bridge._cluster_local_kg(nodes_time_mismatch, {})
        self.assertEqual(set(c_time_mismatch.keys()), {"THÁNG 8 NĂM 1945", "THÁNG 9 NĂM 1946"})

        # 3. Deterministic tie-break when temporal guard is off regardless of input insertion order
        nodes_time = {
            "THÁNG 9 NĂM 1945": [{"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d9"}],
            "THÁNG 8 NĂM 1945": [{"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d8"}],
        }
        aligner_notime = FloraEntityAligner(
            {"fl_cra_v2": True, "fl_enable_temporal_guard": False}, thres_sim=0.60, thres_map=0.60
        )
        out_rev, _ = aligner_notime._cluster_local_kg(dict(nodes_time), {})
        out_fwd, _ = aligner_notime._cluster_local_kg(dict(reversed(list(nodes_time.items()))), {})
        self.assertEqual(set(out_rev.keys()), {"THÁNG 8 NĂM 1945"})
        self.assertEqual(set(out_fwd.keys()), {"THÁNG 8 NĂM 1945"})

        # 4. Partial ORGANIZATION merge requires min_shared_neighbors inside local chunk too
        aligner_org = FloraEntityAligner(
            {"fl_cra_v2": True, "fl_min_shared_neighbors": 2}, thres_sim=0.70, thres_map=0.70
        )
        nodes_org = {
            "VIỆT NAM QUỐC DÂN ĐẢNG": [{"entity_type": "ORGANIZATION", "alternate_names": []}],
            "ĐẠI VIỆT QUỐC DÂN ĐẢNG": [{"entity_type": "ORGANIZATION", "alternate_names": []}],
        }
        c_org, _ = aligner_org._cluster_local_kg(nodes_org, {})
        self.assertEqual(set(c_org.keys()), {"VIỆT NAM QUỐC DÂN ĐẢNG", "ĐẠI VIỆT QUỐC DÂN ĐẢNG"})

    def test_align_prefers_best_match_over_earlier_partial_match(self):
        core = _MockGraphStorage(
            {
                "CHIẾN DỊCH ĐIỆN BIÊN PHỦ NĂM 1954": {
                    "entity_type": "EVENT",
                    "alternate_names": [],
                    "time_range": "1954",
                    "description": "Earlier valid partial candidate",
                },
                "CHIẾN DỊCH ĐIỆN BIÊN PHỦ": {
                    "entity_type": "EVENT",
                    "alternate_names": [],
                    "time_range": "1954",
                    "description": "Exact canonical event",
                },
            },
            [],
        )
        m_nodes = {
            "CHIẾN DỊCH ĐIỆN BIÊN PHỦ": [
                {
                    "entity_name": "CHIẾN DỊCH ĐIỆN BIÊN PHỦ",
                    "entity_type": "EVENT",
                    "alternate_names": [],
                    "time_range": "1954",
                    "description": "Exact match should win over earlier 0.714 candidate",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            aligner = FloraEntityAligner(
                {"working_dir": tmp, "fl_cra_v2": True, "fl_min_shared_neighbors": 1},
                thres_sim=0.60,
                thres_map=0.60,
            )
            aligned_nodes, _ = _run_coro(aligner.align(m_nodes, {}, core))
        self.assertIn("CHIẾN DỊCH ĐIỆN BIÊN PHỦ", aligned_nodes)
        self.assertNotIn("CHIẾN DỊCH ĐIỆN BIÊN PHỦ NĂM 1954", aligned_nodes)


if __name__ == "__main__":
    unittest.main()
