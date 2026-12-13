"""Unit tests for TAMA entity alignment."""

import tempfile
import unittest

import networkx as nx

from . import (
    TAMAEntityAligner,
    clean_alternate_names,
    identity_similarity_v2,
    weighted_neighbourhood_similarity,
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


class TAMATests(unittest.TestCase):
    def test_none_alias_filtering_prevents_castor_lea_merge(self):
        self.assertEqual(clean_alternate_names(["NONE", "unknown", "LÉA", "LÉA"]), ["LÉA"])
        sim = identity_similarity_v2(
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
        aligner = TAMAEntityAligner({"working_dir": "."}, thres_sim=0.8, thres_map=0.8)
        aligned_nodes, _ = _run_coro(aligner.align(m_nodes, {}, core))
        self.assertIn("CUỘC HÀNH QUÂN CASTOR", aligned_nodes)
        self.assertEqual(aligned_nodes["CUỘC HÀNH QUÂN CASTOR"][0]["alternate_names"], [])

    def test_symmetric_jaccard_blocks_containment_fp_and_preserves_person_titles(self):
        self.assertLess(
            identity_similarity_v2(
                "XÔ-VIẾT NGHỆ TĨNH", [], "BẢO TÀNG XÔ VIẾT NGHỆ TĨNH", [], "EVENT", "EVENT"
            ),
            0.80,
        )
        self.assertLess(
            identity_similarity_v2("PHÁP", [], "QUÂN PHÁP", [], "ORGANIZATION", "ORGANIZATION"),
            0.80,
        )
        self.assertLess(
            identity_similarity_v2("BẮC KỲ", [], "BẮC TRUNG KỲ", [], "PLACE", "PLACE"),
            0.80,
        )
        self.assertEqual(
            identity_similarity_v2("VUA BẢO ĐẠI", [], "BẢO ĐẠI", [], "PERSON", "PERSON"),
            1.0,
        )
        self.assertEqual(
            identity_similarity_v2(
                "ĐẠI TÁ CHARLES PIROTH", [], "CHARLES PIROTH", [], "PERSON", "PERSON"
            ),
            1.0,
        )

    def test_guarded_complete_linkage_local_cluster_and_determinism(self):
        aligner_bridge = TAMAEntityAligner({}, thres_sim=0.60, thres_map=0.60)
        nodes_bridge = {
            "BẮC KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
            "BẮC TRUNG KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
            "TRUNG KỲ": [{"entity_type": "PLACE", "alternate_names": []}],
        }
        c_nodes, _ = aligner_bridge._cluster_local_kg(nodes_bridge, {})
        self.assertGreaterEqual(len(c_nodes), 2)
        self.assertFalse(
            "BẮC KỲ" in c_nodes
            and "TRUNG KỲ" in c_nodes.get("BẮC KỲ", [{}])[0].get("alternate_names", [])
        )

        nodes_time_mismatch = {
            "THÁNG 9 NĂM 1946": [
                {"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1946", "description": "d9"}
            ],
            "THÁNG 8 NĂM 1945": [
                {"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d8"}
            ],
        }
        c_time_mismatch, _ = aligner_bridge._cluster_local_kg(nodes_time_mismatch, {})
        self.assertEqual(set(c_time_mismatch.keys()), {"THÁNG 8 NĂM 1945", "THÁNG 9 NĂM 1946"})

        nodes_time = {
            "THÁNG 9 NĂM 1945": [
                {"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d9"}
            ],
            "THÁNG 8 NĂM 1945": [
                {"entity_type": "TIME", "alternate_names": ["NONE"], "time_range": "1945", "description": "d8"}
            ],
        }
        aligner_notime = TAMAEntityAligner(
            {"fl_enable_temporal_guard": False}, thres_sim=0.60, thres_map=0.60
        )
        out_rev, _ = aligner_notime._cluster_local_kg(dict(nodes_time), {})
        out_fwd, _ = aligner_notime._cluster_local_kg(dict(reversed(list(nodes_time.items()))), {})
        self.assertEqual(set(out_rev.keys()), {"THÁNG 8 NĂM 1945"})
        self.assertEqual(set(out_fwd.keys()), {"THÁNG 8 NĂM 1945"})

        aligner_org = TAMAEntityAligner(
            {"fl_min_shared_neighbors": 2}, thres_sim=0.70, thres_map=0.70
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
            aligner = TAMAEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 1},
                thres_sim=0.60,
                thres_map=0.60,
            )
            aligned_nodes, _ = _run_coro(aligner.align(m_nodes, {}, core))
        self.assertIn("CHIẾN DỊCH ĐIỆN BIÊN PHỦ", aligned_nodes)
        self.assertNotIn("CHIẾN DỊCH ĐIỆN BIÊN PHỦ NĂM 1954", aligned_nodes)

    def test_weighted_neighbourhood_similarity_penalizes_hubs_and_is_symmetric(self):
        hub_only = weighted_neighbourhood_similarity({"HỒ CHÍ MINH"}, {"HỒ CHÍ MINH"}, {"HỒ CHÍ MINH": 40})
        rare_two = weighted_neighbourhood_similarity(
            {"ĐỒI A1", "MƯỜNG THANH"},
            {"ĐỒI A1", "MƯỜNG THANH"},
            {"ĐỒI A1": 1, "MƯỜNG THANH": 2},
        )
        self.assertLess(hub_only, 0.80)
        self.assertGreater(rare_two, 0.80)
        self.assertGreater(rare_two, hub_only)

        asym = weighted_neighbourhood_similarity(
            {"HỒ CHÍ MINH"},
            {"HỒ CHÍ MINH", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"},
            {"HỒ CHÍ MINH": 40, **{f"N{i}": 2 for i in range(1, 10)}},
        )
        self.assertLess(asym, 0.20)
        self.assertEqual(
            weighted_neighbourhood_similarity({"A"}, {"A", "B"}, {"A": 5, "B": 2}),
            weighted_neighbourhood_similarity({"A", "B"}, {"A"}, {"A": 5, "B": 2}),
        )

    def test_align_blocks_hub_only_false_merge_at_n1(self):
        nodes = {
            "VÕ NGUYÊN GIÁP": {"entity_type": "PERSON", "alternate_names": [], "time_range": "1911-2013", "description": "General"},
            "HỒ CHÍ MINH": {"entity_type": "PERSON", "alternate_names": [], "time_range": "1890-1969", "description": "Leader"},
        }
        edges = [("VÕ NGUYÊN GIÁP", "HỒ CHÍ MINH")]
        for i in range(19):
            leaf = f"SỰ KIỆN {i}"
            nodes[leaf] = {"entity_type": "EVENT", "alternate_names": [], "time_range": "1945", "description": "d"}
            edges.append(("HỒ CHÍ MINH", leaf))
        core = _MockGraphStorage(nodes, edges)

        m_nodes = {
            "TRẦN TRỌNG KIM": [
                {"entity_name": "TRẦN TRỌNG KIM", "entity_type": "PERSON", "alternate_names": [], "time_range": "1945", "description": "PM"}
            ],
            "HỒ CHÍ MINH": [
                {"entity_name": "HỒ CHÍ MINH", "entity_type": "PERSON", "alternate_names": [], "time_range": "1890-1969", "description": "Leader"}
            ],
        }
        m_edges = {("TRẦN TRỌNG KIM", "HỒ CHÍ MINH"): [{"src_id": "TRẦN TRỌNG KIM", "tgt_id": "HỒ CHÍ MINH"}]}

        with tempfile.TemporaryDirectory() as tmp:
            weighted = TAMAEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 1, "fl_weighted_neighborhood": True},
                thres_sim=0.80,
                thres_map=0.80,
            )
            aligned_w, _ = _run_coro(weighted.align(m_nodes, m_edges, core))
            self.assertIn("TRẦN TRỌNG KIM", aligned_w)
            self.assertNotIn("VÕ NGUYÊN GIÁP", aligned_w)

            unweighted = TAMAEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 1, "fl_weighted_neighborhood": False},
                thres_sim=0.80,
                thres_map=0.80,
            )
            aligned_u, _ = _run_coro(unweighted.align(m_nodes, m_edges, core))
            self.assertIn("VÕ NGUYÊN GIÁP", aligned_u)

    def test_align_prefers_specific_neighbor_over_hub_on_tie(self):
        nodes = {
            "CHIẾN DỊCH VIỆT BẮC A": {"entity_type": "EVENT", "alternate_names": [], "time_range": "1947", "description": "d1"},
            "CHIẾN DỊCH VIỆT BẮC B": {"entity_type": "EVENT", "alternate_names": [], "time_range": "1947", "description": "d2"},
            "HỒ CHÍ MINH": {"entity_type": "PERSON", "alternate_names": [], "time_range": "1947", "description": "hub"},
            "ĐÈO BÔNG LAU": {"entity_type": "PLACE", "alternate_names": [], "time_range": "1947", "description": "rare"},
        }
        edges = [("CHIẾN DỊCH VIỆT BẮC A", "HỒ CHÍ MINH"), ("CHIẾN DỊCH VIỆT BẮC B", "ĐÈO BÔNG LAU")]
        for i in range(29):
            n = f"X{i}"
            nodes[n] = {"entity_type": "EVENT", "alternate_names": [], "time_range": "1947", "description": "d"}
            edges.append(("HỒ CHÍ MINH", n))
        core = _MockGraphStorage(nodes, edges)

        m_nodes = {
            "CHIẾN DỊCH VIỆT BẮC": [
                {"entity_name": "CHIẾN DỊCH VIỆT BẮC", "entity_type": "EVENT", "alternate_names": [], "time_range": "1947", "description": "target"}
            ],
            "HỒ CHÍ MINH": [
                {"entity_name": "HỒ CHÍ MINH", "entity_type": "PERSON", "alternate_names": [], "time_range": "1947", "description": "hub"}
            ],
            "ĐÈO BÔNG LAU": [
                {"entity_name": "ĐÈO BÔNG LAU", "entity_type": "PLACE", "alternate_names": [], "time_range": "1947", "description": "rare"}
            ],
        }
        m_edges = {
            ("CHIẾN DỊCH VIỆT BẮC", "HỒ CHÍ MINH"): [{"src_id": "CHIẾN DỊCH VIỆT BẮC", "tgt_id": "HỒ CHÍ MINH"}],
            ("CHIẾN DỊCH VIỆT BẮC", "ĐÈO BÔNG LAU"): [{"src_id": "CHIẾN DỊCH VIỆT BẮC", "tgt_id": "ĐÈO BÔNG LAU"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            aligner = TAMAEntityAligner(
                {"working_dir": tmp, "fl_min_shared_neighbors": 1},
                thres_sim=0.75,
                thres_map=0.75,
            )
            aligned_nodes, _ = _run_coro(aligner.align(m_nodes, m_edges, core))
        self.assertIn("CHIẾN DỊCH VIỆT BẮC B", aligned_nodes)
        self.assertNotIn("CHIẾN DỊCH VIỆT BẮC A", aligned_nodes)


if __name__ == "__main__":
    unittest.main()
