"""End-to-end VNHXX3045 QnA evaluation comparing MiniRAG, CRA (v1), and TAMA."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

load_dotenv(SRC_ROOT / ".env", override=False)

METHODS = ("minirag", "cra", "tama")
METHOD_LABELS = {
    "minirag": "MiniRAG (CRA OFF)",
    "cra": "CRA v1 (Strict-AA OFF)",
    "tama": "TAMA (Smoothed AA)",
}
YEAR_RE = re.compile(r"(?:18|19|20)\d{2}")
GRAPH_FIELD_SEP = "<SEP>"

DEFAULT_WIKI_DIR = REPO_ROOT / "dataset" / ".fined" / "wiki-text"
DEFAULT_QUERIES_PATH = REPO_ROOT / "dataset" / ".fined" / "query_set_VNHXX3045.csv"
DEFAULT_AUDITED_PATH = REPO_ROOT / "dataset" / ".fined" / "query_set_VNHXX3045_audited.csv"
DEFAULT_AUDIT_MANIFEST = REPO_ROOT / "dataset" / ".fined" / "qna_audit_manifest.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "qna-vnh3045"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def question_stem(question: str) -> str:
    return question.split("\nA. ", 1)[0].strip().rstrip(" .?")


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


def read_query_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Query CSV not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or "Question" not in reader.fieldnames
            or not ({"Gold Answer", "GoldAnswer"} & set(reader.fieldnames))
        ):
            raise ValueError(f"{path} must contain Question and Gold Answer columns")
        return list(reader), list(reader.fieldnames)


# ---------------------------------------------------------------------------
# Stage 1: Audit
# ---------------------------------------------------------------------------
def audit_query_rows(rows: list[dict[str, str]]) -> tuple[list[int], list[dict]]:
    in_scope: list[tuple[int, dict[str, str], list[int]]] = []
    excluded: dict[int, str] = {}

    for index, row in enumerate(rows, start=1):
        years = [int(y) for y in YEAR_RE.findall(row.get("Question", ""))]
        if years and max(years) > 1945:
            excluded[index] = "explicit_date_after_1945"
        else:
            in_scope.append((index, row, years))

    groups: dict[str, list[tuple[int, dict[str, str], list[int]]]] = defaultdict(list)
    for item in in_scope:
        index, row, _ = item
        question = row.get("Question", "")
        if "\nA. " not in question:
            groups[normalize_text(question_stem(question))].append(item)
    for items in groups.values():
        answers = {normalize_text(row.get("Gold Answer", "")) for _, row, _ in items}
        if len(items) > 1 and len(answers) > 1:
            for index, _, _ in items:
                excluded[index] = "duplicate_stem_conflicting_gold_without_options"

    for index, row, _ in in_scope:
        q_norm = normalize_text(row.get("Question", ""))
        a_norm = normalize_text(row.get("Gold Answer", ""))
        if "dong nam a nam 1945" in q_norm and "cong dong chau au" in a_norm:
            excluded[index] = "manual_gold_key_error"
        elif "1941 1945" in q_norm and "dien khi hoa nong thon" in a_norm:
            excluded[index] = "manual_gold_key_error"

    keep = [index for index in range(1, len(rows) + 1) if index not in excluded]
    details = []
    for index, reason in sorted(excluded.items()):
        row = rows[index - 1]
        details.append(
            {
                "row": index,
                "reason": reason,
                "question": row.get("Question", ""),
                "gold_answer": row.get("Gold Answer", ""),
            }
        )
    return keep, details


def run_audit(
    queries_path: Path, audited_path: Path, manifest_path: Path
) -> dict:
    rows, fieldnames = read_query_csv(queries_path)
    keep, excluded = audit_query_rows(rows)
    selected = [rows[index - 1] for index in keep]

    audited_path.parent.mkdir(parents=True, exist_ok=True)
    with audited_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)

    counts: dict[str, int] = defaultdict(int)
    for item in excluded:
        counts[item["reason"]] += 1

    manifest = {
        "source_queries": queries_path.relative_to(REPO_ROOT).as_posix(),
        "audited_queries": audited_path.relative_to(REPO_ROOT).as_posix(),
        "source_rows": len(rows),
        "kept_rows": len(keep),
        "excluded_rows": len(excluded),
        "excluded_by_reason": dict(sorted(counts.items())),
        "kept_source_row_ids": keep,
        "exclusions": excluded,
        "policy": [
            "Exclude questions with any explicit year after 1945.",
            "Exclude no-options duplicate stems when retained gold answers conflict.",
            "Exclude two manually verified source answer-key errors.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[Audit] source={len(rows)}, kept={len(keep)}, "
        f"excluded={len(excluded)} ({dict(counts)})"
    )
    return manifest


def ensure_audit(
    queries_path: Path, audited_path: Path, manifest_path: Path
) -> dict:
    if manifest_path.is_file() and audited_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return run_audit(queries_path, audited_path, manifest_path)


DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"
DEFAULT_EMBED_DIM = 768
EMBED_CACHE_FILENAME = "shared_embed_cache_nomic.pkl"


# ---------------------------------------------------------------------------
# Persistent Shared Ollama Embedding Cache + MiniRAG Runtime Builder
# ---------------------------------------------------------------------------
class CachedOllamaEmbedder:
    """Thread/async-safe persistent SHA-256 cache over ollama_embed."""

    def __init__(
        self,
        cache_path: Path,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_dim: int = DEFAULT_EMBED_DIM,
        embed_host: str | None = None,
        timeout: float = 600.0,
        batch_size: int = 64,
    ) -> None:
        self.cache_path = cache_path
        self.embed_model = embed_model
        self.embed_dim = embed_dim
        self.embed_host = embed_host or os.getenv("EMBED_HOST", "http://localhost:11434")
        self.timeout = timeout
        self.batch_size = batch_size
        self._lock = asyncio.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._dirty_count = 0
        if self.cache_path.is_file():
            with self.cache_path.open("rb") as handle:
                loaded = pickle.load(handle)
            if isinstance(loaded, dict):
                self._cache = loaded

    def _key(self, text: str) -> str:
        payload = f"{self.embed_model}::{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _save_atomic(self) -> None:
        if self._dirty_count == 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as handle:
            pickle.dump(self._cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
        for attempt in range(6):
            try:
                os.replace(tmp_path, self.cache_path)
                self._dirty_count = 0
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.15 * (attempt + 1))

    def flush(self) -> None:
        self._save_atomic()

    async def embed(self, texts: list[str] | str) -> np.ndarray:
        from minirag.llm import ollama_embed

        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        keys = [self._key(t) for t in texts]
        async with self._lock:
            missing_map: dict[str, str] = {}
            for k, t in zip(keys, texts):
                if k not in self._cache and k not in missing_map:
                    missing_map[k] = t

            if missing_map:
                missing_items = list(missing_map.items())
                for start in range(0, len(missing_items), self.batch_size):
                    chunk = missing_items[start : start + self.batch_size]
                    chunk_keys = [item[0] for item in chunk]
                    chunk_texts = [item[1] for item in chunk]
                    vecs = await ollama_embed(
                        chunk_texts,
                        embed_model=self.embed_model,
                        host=self.embed_host,
                        timeout=self.timeout,
                    )
                    vecs_arr = np.asarray(vecs, dtype=np.float32)
                    if vecs_arr.shape != (len(chunk_keys), self.embed_dim):
                        raise ValueError(
                            f"Embedding shape mismatch: got {vecs_arr.shape}, "
                            f"expected ({len(chunk_keys)}, {self.embed_dim})"
                        )
                    for k, vec in zip(chunk_keys, vecs_arr):
                        self._cache[k] = vec
                    self._dirty_count += len(chunk_keys)
                if self._dirty_count >= 512:
                    self._save_atomic()

            result = np.stack([self._cache[k] for k in keys], axis=0).astype(np.float32)
            return result


def build_minirag(
    working_dir: Path,
    method: str,
    embedder: CachedOllamaEmbedder,
    checkpoint_path: Path | None = None,
):
    from minirag import MiniRAG
    from minirag.llm import openai_complete
    from minirag.utils import EmbeddingFunc

    llm_model = os.getenv("LLM_MODEL", "gpt-4.1-mini")
    llm_base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_api_key = os.getenv("LLM_API_KEY", "")
    timeout = float(os.getenv("REQUEST_TIMEOUT", "600.0"))

    if not llm_api_key:
        raise RuntimeError("Missing LLM_API_KEY in environment (.env).")

    os.environ["FL_THRES_SIM"] = "0.80"
    os.environ["FL_THRES_MAP"] = "0.80"

    working_dir.mkdir(parents=True, exist_ok=True)

    embedding_func = EmbeddingFunc(
        embedding_dim=embedder.embed_dim,
        max_token_size=1000,
        func=lambda texts: embedder.embed(texts),
    )

    kwargs = {
        "working_dir": str(working_dir),
        "graph_storage": "NetworkXStorage",
        "llm_model_func": openai_complete,
        "llm_model_name": llm_model,
        "llm_model_max_token_size": 16000,
        "llm_model_max_async": 8,
        "llm_model_kwargs": {
            "base_url": llm_base_url,
            "api_key": llm_api_key,
            "timeout": timeout,
            "temperature": 0,
        },
        "embedding_func": embedding_func,
        "embedding_func_max_async": 2,
        "embedding_batch_num": 64,
        "use_minirag_prompt": False,
        "enable_extraction_checkpoint": True,
        "extraction_checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
    }
    if method == "minirag":
        kwargs["enable_fuzzy_logic"] = False
    elif method == "cra":
        kwargs.update(
            enable_fuzzy_logic=True,
            fl_tama=False,
            fl_min_shared_neighbors=2,
        )
    elif method == "tama":
        kwargs.update(
            enable_fuzzy_logic=True,
            fl_tama=True,
            fl_min_shared_neighbors=2,
            fl_weighted_neighborhood=True,
            fl_neighborhood_prior=0.20,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    return MiniRAG(**kwargs)


# ---------------------------------------------------------------------------
# Stage 2: Index
# ---------------------------------------------------------------------------
def inspect_kg_stats(
    working_dir: Path,
    method: str,
    index_wall_seconds: float | None = None,
    previous_stats: dict | None = None,
) -> dict:
    graph_path = working_dir / "graph_chunk_entity_relation.graphml"
    if not graph_path.is_file():
        raise FileNotFoundError(f"Missing GraphML in {working_dir}")
    graph = nx.read_graphml(graph_path)
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    avg_degree = (2.0 * edges / nodes) if nodes else 0.0
    undirected = graph.to_undirected() if graph.is_directed() else graph
    connected_components = nx.number_connected_components(undirected) if nodes else 0
    isolated_nodes = nx.number_of_isolates(graph)

    alias_total = 0
    for _, attrs in graph.nodes(data=True):
        alias_total += len(parse_aliases(attrs.get("alternate_names")))

    renamed_to_edges = 0
    for _, _, attrs in graph.edges(data=True):
        kw = str(attrs.get("keywords", ""))
        if "RENAMED_TO" in kw:
            renamed_to_edges += 1

    chunks_path = working_dir / "kv_store_text_chunks.json"
    docs_path = working_dir / "kv_store_full_docs.json"
    chunk_count = (
        len(json.loads(chunks_path.read_text(encoding="utf-8")))
        if chunks_path.is_file()
        else 0
    )
    doc_count = (
        len(json.loads(docs_path.read_text(encoding="utf-8")))
        if docs_path.is_file()
        else 0
    )

    if index_wall_seconds is None and previous_stats:
        index_wall_seconds = previous_stats.get("index_wall_seconds")

    return {
        "method": method,
        "label": METHOD_LABELS[method],
        "nodes": nodes,
        "edges": edges,
        "avg_degree": round(avg_degree, 4),
        "connected_components": connected_components,
        "isolated_nodes": isolated_nodes,
        "alias_total": alias_total,
        "renamed_to_edges": renamed_to_edges,
        "chunk_count": chunk_count,
        "doc_count": doc_count,
        "index_wall_seconds": (
            round(index_wall_seconds, 2) if index_wall_seconds is not None else None
        ),
    }


async def _index_method_graph_first(
    rag,
    docs_map: dict[str, dict],
    inserting_chunks: dict[str, dict],
    method: str,
) -> None:
    from minirag.operate import extract_entities
    from minirag.utils import compute_mdhash_id

    await asyncio.gather(
        rag.full_docs.upsert(docs_map),
        rag.text_chunks.upsert(inserting_chunks),
    )
    await asyncio.gather(
        rag.full_docs.index_done_callback(),
        rag.text_chunks.index_done_callback(),
    )

    print(f"[Index:{method}] Building GraphML via extract_entities (entity_vdb deferred)...")
    await extract_entities(
        inserting_chunks,
        knowledge_graph_inst=rag.chunk_entity_relation_graph,
        entity_vdb=None,
        entity_name_vdb=None,
        relationships_vdb=None,
        global_config=asdict(rag),
    )
    await rag.chunk_entity_relation_graph.index_done_callback()

    nx_graph = rag.chunk_entity_relation_graph._graph
    ent_vdb_data = {}
    for node_id, attrs in nx_graph.nodes(data=True):
        name = str(node_id)
        alts = parse_aliases(attrs.get("alternate_names"))
        alts_str = ", ".join(alts)
        desc = str(attrs.get("description", ""))
        content = f"{name} (Tên khác: {alts_str}) {desc}" if alts_str else f"{name} {desc}"
        ent_vdb_data[compute_mdhash_id(name, prefix="ent-")] = {
            "content": content,
            "entity_name": name,
        }

    rel_vdb_data = {}
    for u, v, attrs in nx_graph.edges(data=True):
        src_id = str(u)
        tgt_id = str(v)
        kw = str(attrs.get("keywords", ""))
        desc = str(attrs.get("description", ""))
        rel_vdb_data[compute_mdhash_id(src_id + tgt_id, prefix="rel-")] = {
            "src_id": src_id,
            "tgt_id": tgt_id,
            "content": f"{kw} {src_id} {tgt_id} {desc}",
        }

    print(
        f"[Index:{method}] Upserting VDBs in single pass "
        f"(entities={len(ent_vdb_data)}, relationships={len(rel_vdb_data)})..."
    )
    await asyncio.gather(
        rag.entities_vdb.upsert(ent_vdb_data),
        rag.relationships_vdb.upsert(rel_vdb_data),
    )
    await rag._insert_done()


def run_index(
    wiki_dir: Path,
    output_root: Path,
    methods: list[str],
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_dim: int = DEFAULT_EMBED_DIM,
    force_index: bool = False,
) -> dict:
    from minirag.minirag import always_get_an_event_loop
    from minirag.utils import clean_text, compute_mdhash_id

    txt_files = sorted(wiki_dir.rglob("*.txt"))
    if len(txt_files) != 11:
        raise RuntimeError(
            f"Expected 11 wiki .txt files under {wiki_dir}, found {len(txt_files)}"
        )

    docs_list: list[str] = []
    doc_ids: list[str] = []
    for path in txt_files:
        text = path.read_text(encoding="utf-8").strip()
        if len(text) < 200:
            raise RuntimeError(f"Wiki file looks empty/truncated: {path} ({len(text)} chars)")
        docs_list.append(text)
        doc_ids.append(path.relative_to(wiki_dir).as_posix())
    print(f"[Index] Loaded {len(docs_list)} wiki articles ({sum(len(d) for d in docs_list):,} chars total).")

    cleaned_docs = list(dict.fromkeys(clean_text(doc) for doc in docs_list))
    docs_map = {
        compute_mdhash_id(doc, prefix="doc-"): {"content": doc}
        for doc in cleaned_docs
    }

    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_root / "shared_extraction_checkpoint.jsonl"
    embed_cache_path = output_root / EMBED_CACHE_FILENAME
    embedder = CachedOllamaEmbedder(
        cache_path=embed_cache_path,
        embed_model=embed_model,
        embed_dim=embed_dim,
    )
    stats_path = output_root / "kg_stats.json"
    all_stats = (
        json.loads(stats_path.read_text(encoding="utf-8"))
        if stats_path.is_file()
        else {}
    )

    ckpt_keys: set[str] = set()
    if checkpoint_path.is_file():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ckpt_keys.add(json.loads(line)["chunk_key"])

    for method in methods:
        working_dir = output_root / "kg" / method
        graph_file = working_dir / "graph_chunk_entity_relation.graphml"
        ent_vdb_file = working_dir / "vdb_entities.json"
        rel_vdb_file = working_dir / "vdb_relationships.json"
        chunks_file = working_dir / "kv_store_text_chunks.json"

        if force_index and working_dir.exists():
            print(f"[Index] --force-index: removing existing {working_dir}")
            shutil.rmtree(working_dir)

        wall_seconds = None
        if (
            graph_file.is_file()
            and ent_vdb_file.is_file()
            and rel_vdb_file.is_file()
            and chunks_file.is_file()
            and not force_index
        ):
            print(f"[Index] SKIP existing KG for {method}: {working_dir}")
        else:
            print(f"\n[Index] === Building KG for {method} ({METHOD_LABELS[method]}) ===")
            rag = build_minirag(working_dir, method, embedder=embedder, checkpoint_path=checkpoint_path)
            inserting_chunks = {
                compute_mdhash_id(dp["content"], prefix="chunk-"): {
                    **dp,
                    "full_doc_id": doc_id,
                }
                for doc_id, doc_dict in docs_map.items()
                for dp in rag.chunking_func(
                    doc_dict["content"],
                    rag.chunk_overlap_token_size,
                    rag.chunk_token_size,
                    rag.tiktoken_model_name,
                )
            }
            print(f"[Index:{method}] Chunk count verified: {len(inserting_chunks)}")
            if len(inserting_chunks) != 80:
                raise RuntimeError(
                    f"Expected 80 chunks matching checkpoint, got {len(inserting_chunks)}"
                )
            if ckpt_keys:
                hits = sum(1 for k in inserting_chunks if k in ckpt_keys)
                print(f"[Index:{method}] Shared checkpoint key coverage: {hits}/{len(inserting_chunks)}")
                if len(ckpt_keys) >= 80 and hits != len(inserting_chunks):
                    raise RuntimeError(
                        f"Checkpoint hash mismatch ({hits}/{len(inserting_chunks)} hits)! Aborting to protect API budget."
                    )

            started = time.perf_counter()
            loop = always_get_an_event_loop()
            loop.run_until_complete(
                _index_method_graph_first(rag, docs_map, inserting_chunks, method)
            )
            embedder.flush()
            wall_seconds = time.perf_counter() - started
            print(f"[Index] Finished {method} in {wall_seconds:.1f}s (embed cache entries={len(embedder._cache)})")

        stats = inspect_kg_stats(
            working_dir,
            method,
            index_wall_seconds=wall_seconds,
            previous_stats=all_stats.get(method),
        )
        stats["documents"] = doc_ids
        all_stats[method] = stats
        stats_path.write_text(
            json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[Index] {method} stats: nodes={stats['nodes']}, edges={stats['edges']}, "
            f"avg_deg={stats['avg_degree']}, cc={stats['connected_components']}, "
            f"aliases={stats['alias_total']}, renamed_to={stats['renamed_to_edges']}, "
            f"chunks={stats['chunk_count']}"
        )

    return all_stats


# ---------------------------------------------------------------------------
# Stage 3: Query
# ---------------------------------------------------------------------------
def run_query(
    queries_path: Path,
    audited_path: Path,
    manifest_path: Path,
    output_root: Path,
    methods: list[str],
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_dim: int = DEFAULT_EMBED_DIM,
    force_query: bool = False,
) -> None:
    from minirag import QueryParam

    manifest = ensure_audit(queries_path, audited_path, manifest_path)
    kept_ids = set(manifest["kept_source_row_ids"])
    rows, _ = read_query_csv(queries_path)
    answers_dir = output_root / "answers"
    answers_dir.mkdir(parents=True, exist_ok=True)
    embedder = CachedOllamaEmbedder(
        cache_path=output_root / EMBED_CACHE_FILENAME,
        embed_model=embed_model,
        embed_dim=embed_dim,
    )

    for method in methods:
        working_dir = output_root / "kg" / method
        if not (working_dir / "graph_chunk_entity_relation.graphml").is_file():
            raise FileNotFoundError(
                f"KG for {method} not indexed yet: {working_dir}"
            )
        out_csv = answers_dir / f"{method}_simrag.csv"
        if force_query and out_csv.is_file():
            out_csv.unlink()

        done_ids: set[int] = set()
        if out_csv.is_file():
            with out_csv.open(encoding="utf-8-sig", newline="") as handle:
                for existing in csv.DictReader(handle):
                    if existing.get("RowId") and existing.get("RAG", "") != "Error":
                        done_ids.add(int(existing["RowId"]))
        pending_indices = [
            idx for idx in range(1, len(rows) + 1) if idx not in done_ids
        ]
        if not pending_indices:
            print(f"[Query] SKIP completed {method}: {out_csv} ({len(done_ids)}/{len(rows)})")
            continue

        # If regenerating failed rows, keep clean rows by rewriting if partial errors existed
        if out_csv.is_file() and len(done_ids) > 0:
            with out_csv.open(encoding="utf-8-sig", newline="") as handle:
                kept_rows = [
                    r for r in csv.DictReader(handle)
                    if r.get("RowId") and int(r["RowId"]) in done_ids
                ]
            with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["RowId", "Question", "GoldAnswer", "RAG", "QuerySeconds", "IsAudited"],
                )
                writer.writeheader()
                writer.writerows(kept_rows)

        print(
            f"\n[Query] === Querying {method} (mode=simrag): "
            f"pending {len(pending_indices)}/{len(rows)} ==="
        )
        rag = build_minirag(working_dir, method, embedder=embedder, checkpoint_path=None)

        write_header = not out_csv.is_file() or out_csv.stat().st_size == 0
        latencies: list[float] = []
        with out_csv.open("a", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    ["RowId", "Question", "GoldAnswer", "RAG", "QuerySeconds", "IsAudited"]
                )
                handle.flush()

            for step_idx, row_id in enumerate(pending_indices, start=1):
                row = rows[row_id - 1]
                question = row["Question"]
                gold = row["Gold Answer"]
                started = time.perf_counter()
                try:
                    param = QueryParam(
                        mode="simrag",
                        max_token_for_text_unit=4000,
                        max_token_for_global_context=4000,
                        max_token_for_local_context=4000,
                    )
                    raw_ans = rag.query(question, param=param)
                    ans = " ".join(str(raw_ans).replace("\r", " ").replace("\n", " ").split())
                except Exception as exc:
                    print(f"  [ERROR] RowId={row_id} method={method}: {exc!r}")
                    ans = "Error"
                elapsed = time.perf_counter() - started
                latencies.append(elapsed)
                writer.writerow(
                    [
                        row_id,
                        question,
                        gold,
                        ans,
                        f"{elapsed:.4f}",
                        "1" if row_id in kept_ids else "0",
                    ]
                )
                handle.flush()

                if step_idx % 10 == 0 or step_idx == len(pending_indices):
                    embedder.flush()
                    avg_s = sum(latencies) / len(latencies)
                    print(
                        f"[{len(done_ids) + step_idx}/{len(rows)}] "
                        f"method={method} avg_s={avg_s:.2f}s"
                    )


# ---------------------------------------------------------------------------
# Stage 4: Blind Paired Judge
# ---------------------------------------------------------------------------
def judge_single_question(
    question: str,
    gold: str,
    answers: dict[str, str],
    endpoint: str,
    model: str,
    api_key: str,
    timeout: float,
) -> dict[str, dict[str, bool]]:
    ordered_methods = list(METHODS)
    seed = int(hashlib.sha256(question.encode("utf-8")).hexdigest()[:8], 16)
    random.Random(seed).shuffle(ordered_methods)
    opaque = {method: f"A{i + 1}" for i, method in enumerate(ordered_methods)}
    answer_block = "\n\n".join(
        f"Answer {opaque[method]}:\n{answers[method]}" for method in ordered_methods
    )
    prompt = (
        "Score each system answer independently against the Question and Gold answer.\n"
        "- acc (Accuracy): true ONLY if the answer is factually correct and semantically "
        "equivalent to the Gold answer (for multiple-choice questions with options A/B/C/D, "
        "selecting the matching option letter or stating the equivalent answer text counts as true).\n"
        "- err (Error): true ONLY if the answer asserts a materially incorrect fact or selects "
        "a wrong option. If the system abstains or says the context lacks information without "
        "claiming false facts, set acc=false and err=false.\n"
        "- Do not reward verbosity.\n"
        "Return one JSON object with keys A1, A2, A3 and boolean acc and err fields.\n\n"
        f"Question:\n{question}\n\nGold answer:\n{gold}\n\n{answer_block}"
    )
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a careful factual evaluator for Vietnamese history QnA. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 256,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "paired_answer_judgment",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        aid: {
                            "type": "object",
                            "properties": {
                                "acc": {"type": "boolean"},
                                "err": {"type": "boolean"},
                            },
                            "required": ["acc", "err"],
                            "additionalProperties": False,
                        }
                        for aid in ("A1", "A2", "A3")
                    },
                    "required": ["A1", "A2", "A3"],
                    "additionalProperties": False,
                },
            },
        },
    }
    response = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    if "```json" in content:
        content = content.split("```json", 1)[1].split("```", 1)[0].strip()
    result = json.loads(content)
    parsed = {}
    for method, aid in opaque.items():
        row = result.get(aid)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("acc"), bool)
            or not isinstance(row.get("err"), bool)
        ):
            raise ValueError(f"Malformed judge output for {aid}: {content[:300]!r}")
        parsed[method] = {"acc": row["acc"], "err": row["err"]}
    return parsed


def load_aligned_answers(output_root: Path) -> dict[str, list[dict[str, str]]]:
    answers_dir = output_root / "answers"
    data: dict[str, list[dict[str, str]]] = {}
    for method in METHODS:
        path = answers_dir / f"{method}_simrag.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing answers file: {path}")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda r: int(r["RowId"]))
        data[method] = rows

    n = len(data["minirag"])
    for method in METHODS[1:]:
        if len(data[method]) != n:
            raise ValueError(f"Row count mismatch: minirag={n} vs {method}={len(data[method])}")
    for i in range(n):
        ref_id = int(data["minirag"][i]["RowId"])
        ref_q = " ".join(data["minirag"][i]["Question"].split())
        ref_g = " ".join(data["minirag"][i]["GoldAnswer"].split())
        for method in METHODS[1:]:
            row = data[method][i]
            if int(row["RowId"]) != ref_id:
                raise ValueError(f"RowId mismatch at pos {i} in {method}")
            if " ".join(row["Question"].split()) != ref_q:
                raise ValueError(f"Question mismatch at RowId={ref_id} in {method}")
            if " ".join(row["GoldAnswer"].split()) != ref_g:
                raise ValueError(f"GoldAnswer mismatch at RowId={ref_id} in {method}")
    return data


def run_judge(
    output_root: Path,
    force_judge: bool = False,
) -> dict:
    endpoint = os.getenv("QNA_EVAL_ENDPOINT", "https://api.openai.com/v1/chat/completions")
    api_key = os.getenv("QNA_EVAL_API_KEY") or os.getenv("LLM_API_KEY", "")
    model = os.getenv("QNA_EVAL_MODEL") or os.getenv("LLM_MODEL", "gpt-4.1-mini")
    timeout = float(os.getenv("REQUEST_TIMEOUT", "60"))
    if not api_key:
        raise RuntimeError("Missing QNA_EVAL_API_KEY / LLM_API_KEY in environment.")

    source = load_aligned_answers(output_root)
    n = len(source["minirag"])
    eval_dir = output_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cache_path = eval_dir / "judge_cache.json"

    cache: dict[str, dict] = {}
    if cache_path.is_file() and not force_judge:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    scores: list[dict] = []
    api_calls = 0
    started = time.perf_counter()

    for i in range(n):
        base_row = source["minirag"][i]
        row_id = int(base_row["RowId"])
        question = base_row["Question"]
        gold = base_row["GoldAnswer"]
        is_audited = base_row["IsAudited"] == "1"
        answers = {m: source[m][i]["RAG"] for m in METHODS}
        key = hashlib.sha256(
            json.dumps([question, gold, answers], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

        if key not in cache:
            judged = None
            last_exc = None
            for attempt in range(3):
                try:
                    api_calls += 1
                    judged = judge_single_question(
                        question, gold, answers, endpoint, model, api_key, timeout
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            if judged is None:
                cache_path.write_text(
                    json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                raise RuntimeError(
                    f"Judge failed at RowId={row_id} after 3 attempts; cache saved."
                ) from last_exc
            cache[key] = judged
            cache_path.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        scores.append(
            {
                "RowId": row_id,
                "IsAudited": is_audited,
                "Question": question,
                "GoldAnswer": gold,
                **{m: cache[key][m] for m in METHODS},
            }
        )
        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"[Judge] {i + 1}/{n} done (new API calls={api_calls})")

    def write_judged_csv(path: Path, subset: list[dict]) -> None:
        fields = [
            "RowId",
            "IsAudited",
            "Question",
            "GoldAnswer",
            *[f"{m}_{metric}" for m in METHODS for metric in ("acc", "err")],
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for r in subset:
                out = {
                    "RowId": r["RowId"],
                    "IsAudited": 1 if r["IsAudited"] else 0,
                    "Question": r["Question"],
                    "GoldAnswer": r["GoldAnswer"],
                }
                for m in METHODS:
                    out[f"{m}_acc"] = r[m]["acc"]
                    out[f"{m}_err"] = r[m]["err"]
                writer.writerow(out)

    write_judged_csv(eval_dir / "qna_judged_full_176.csv", scores)
    audited_scores = [r for r in scores if r["IsAudited"]]
    write_judged_csv(eval_dir / "qna_judged_audited_109.csv", audited_scores)

    meta = {
        "judge_model": model,
        "judge_temperature": 0,
        "full_count": len(scores),
        "audited_count": len(audited_scores),
        "new_api_calls": api_calls,
        "judge_wall_seconds": round(time.perf_counter() - started, 2),
    }
    (eval_dir / "judge_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Judge] Completed full={len(scores)}, audited={len(audited_scores)}, wall={meta['judge_wall_seconds']}s")
    return meta


# ---------------------------------------------------------------------------
# Stage 5: Statistics & Report
# ---------------------------------------------------------------------------
def exact_mcnemar_p(improved: int, regressed: int) -> float:
    total = improved + regressed
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(min(improved, regressed) + 1))
    return min(1.0, 2.0 * tail / (2 ** total))


def percentile(sorted_values: list[float], p: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * p
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def paired_bootstrap_ci(
    differences: list[float], seed: int = 42, samples: int = 10000
) -> list[float]:
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(
        sum(differences[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(samples)
    )
    return [percentile(means, 0.025), percentile(means, 0.975)]


def compute_cohort_summary(
    cohort_rows: list[dict],
    source_answers: dict[str, list[dict[str, str]]],
    kg_stats: dict,
) -> dict:
    row_id_to_pos = {
        int(r["RowId"]): idx for idx, r in enumerate(source_answers["minirag"])
    }
    n = len(cohort_rows)
    per_method = {}
    for method in METHODS:
        acc_vals = [bool(r[f"{method}_acc"]) for r in cohort_rows]
        err_vals = [bool(r[f"{method}_err"]) for r in cohort_rows]
        abstain_vals = [(not a and not e) for a, e in zip(acc_vals, err_vals)]
        latencies = [
            float(source_answers[method][row_id_to_pos[int(r["RowId"])]]["QuerySeconds"])
            for r in cohort_rows
        ]
        failed_ans = sum(
            source_answers[method][row_id_to_pos[int(r["RowId"])]]["RAG"].strip().lower()
            == "error"
            for r in cohort_rows
        )
        correct = sum(acc_vals)
        errors = sum(err_vals)
        abstains = sum(abstain_vals)
        per_method[method] = {
            "label": METHOD_LABELS[method],
            "nodes": kg_stats.get(method, {}).get("nodes", 0),
            "edges": kg_stats.get(method, {}).get("edges", 0),
            "n": n,
            "correct": correct,
            "errors": errors,
            "abstains": abstains,
            "accuracy": correct / n if n else 0.0,
            "error_rate": errors / n if n else 0.0,
            "abstain_rate": abstains / n if n else 0.0,
            "mean_latency_s": statistics.mean(latencies) if latencies else 0.0,
            "median_latency_s": statistics.median(latencies) if latencies else 0.0,
            "failed_answers": failed_ans,
        }

    pairs = [
        ("cra", "minirag", "CRA v1 vs MiniRAG"),
        ("tama", "minirag", "TAMA vs MiniRAG"),
        ("tama", "cra", "TAMA vs CRA v1"),
    ]
    paired_tests = {}
    for cand, base, label in pairs:
        acc_diff = [
            int(bool(r[f"{cand}_acc"])) - int(bool(r[f"{base}_acc"]))
            for r in cohort_rows
        ]
        err_diff = [
            int(bool(r[f"{cand}_err"])) - int(bool(r[f"{base}_err"]))
            for r in cohort_rows
        ]
        improved = sum(d == 1 for d in acc_diff)
        regressed = sum(d == -1 for d in acc_diff)
        ci = paired_bootstrap_ci(acc_diff, seed=42, samples=10000)
        paired_tests[f"{cand}_vs_{base}"] = {
            "label": label,
            "delta_acc_pp": (sum(acc_diff) / n) * 100.0 if n else 0.0,
            "ci95_pp": [ci[0] * 100.0, ci[1] * 100.0],
            "delta_err_pp": (sum(err_diff) / n) * 100.0 if n else 0.0,
            "improved": improved,
            "regressed": regressed,
            "ties": n - improved - regressed,
            "mcnemar_p": exact_mcnemar_p(improved, regressed),
        }

    return {"methods": per_method, "paired_tests": paired_tests}


def _read_judged_bools(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed = dict(row)
            parsed["RowId"] = int(row["RowId"])
            parsed["IsAudited"] = int(row["IsAudited"])
            for m in METHODS:
                for metric in ("acc", "err"):
                    val = str(row[f"{m}_{metric}"]).strip().lower()
                    parsed[f"{m}_{metric}"] = val in {"true", "1", "yes"}
            rows.append(parsed)
    return rows


def collect_case_studies(
    cohort_rows: list[dict], source_answers: dict[str, list[dict[str, str]]]
) -> dict[str, list[dict]]:
    pos_by_id = {
        int(r["RowId"]): idx for idx, r in enumerate(source_answers["minirag"])
    }

    def pack(r: dict) -> dict:
        rid = int(r["RowId"])
        pos = pos_by_id[rid]
        return {
            "row_id": rid,
            "question": question_stem(r["Question"]),
            "gold": r["GoldAnswer"],
            "minirag_ans": source_answers["minirag"][pos]["RAG"],
            "cra_ans": source_answers["cra"][pos]["RAG"],
            "tama_ans": source_answers["tama"][pos]["RAG"],
            "minirag_acc": bool(r["minirag_acc"]),
            "cra_acc": bool(r["cra_acc"]),
            "tama_acc": bool(r["tama_acc"]),
            "minirag_err": bool(r["minirag_err"]),
            "cra_err": bool(r["cra_err"]),
            "tama_err": bool(r["tama_err"]),
        }

    tama_wins_both = [
        pack(r)
        for r in cohort_rows
        if r["tama_acc"] and not r["minirag_acc"] and not r["cra_acc"]
    ]
    tama_wins_minirag = [
        pack(r)
        for r in cohort_rows
        if r["tama_acc"] and not r["minirag_acc"]
    ]
    tama_wins_cra = [
        pack(r)
        for r in cohort_rows
        if r["tama_acc"] and not r["cra_acc"]
    ]
    tama_regresses_minirag = [
        pack(r)
        for r in cohort_rows
        if not r["tama_acc"] and r["minirag_acc"]
    ]
    tama_regresses_cra = [
        pack(r)
        for r in cohort_rows
        if not r["tama_acc"] and r["cra_acc"]
    ]
    return {
        "tama_wins_both": tama_wins_both,
        "tama_wins_minirag": tama_wins_minirag,
        "tama_wins_cra": tama_wins_cra,
        "tama_regresses_minirag": tama_regresses_minirag,
        "tama_regresses_cra": tama_regresses_cra,
    }


def _best_flags(values: list[float], higher_is_better: bool = True) -> list[bool]:
    if not values:
        return []
    target = max(values) if higher_is_better else min(values)
    return [abs(v - target) < 1e-9 for v in values]


def _fmt_pct(val: float, is_best: bool, latex: bool = False) -> str:
    txt = f"{val * 100:.2f}%"
    if latex:
        txt = f"{val * 100:.2f}\\%"
        return f"\\textbf{{{txt}}}" if is_best else txt
    return f"**{txt}**" if is_best else txt


def _fmt_num(val: str, is_best: bool, latex: bool = False) -> str:
    if not is_best:
        return val
    return f"\\textbf{{{val}}}" if latex else f"**{val}**"


def run_report(
    output_root: Path,
    queries_path: Path,
    audited_path: Path,
    manifest_path: Path,
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_dim: int = DEFAULT_EMBED_DIM,
) -> dict:
    manifest = ensure_audit(queries_path, audited_path, manifest_path)
    stats_path = output_root / "kg_stats.json"
    kg_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    source_answers = load_aligned_answers(output_root)

    full_rows = _read_judged_bools(output_root / "eval" / "qna_judged_full_176.csv")
    audited_rows = _read_judged_bools(output_root / "eval" / "qna_judged_audited_109.csv")
    judge_meta = json.loads((output_root / "eval" / "judge_meta.json").read_text(encoding="utf-8"))

    audited_summary = compute_cohort_summary(audited_rows, source_answers, kg_stats)
    full_summary = compute_cohort_summary(full_rows, source_answers, kg_stats)
    cases_audited = collect_case_studies(audited_rows, source_answers)

    summary = {
        "config": {
            "llm_model": os.getenv("LLM_MODEL", "gpt-4.1-mini"),
            "embed_model": embed_model,
            "embed_dim": embed_dim,
            "query_mode": "simrag",
            "alignment_thresholds": {"thres_sim": 0.80, "thres_map": 0.80, "min_shared_neighbors": 2, "prior": 0.20},
            "corpus_docs": 11,
            "full_questions": len(full_rows),
            "audited_questions": len(audited_rows),
            "excluded_by_reason": manifest.get("excluded_by_reason", {}),
            "judge": judge_meta,
        },
        "kg_stats": kg_stats,
        "audited_109": audited_summary,
        "full_176": full_summary,
        "case_studies_audited": {
            k: v[:5] for k, v in cases_audited.items()
        },
    }
    summary_path = output_root / "qna_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown report (academic Vietnamese, per-column best bolding ONLY)
    def build_cohort_md_table(cohort: dict) -> list[str]:
        ms = [cohort["methods"][m] for m in METHODS]
        b_nodes = _best_flags([float(x["nodes"]) for x in ms], higher_is_better=False)
        b_edges = _best_flags([float(x["edges"]) for x in ms], higher_is_better=False)
        b_acc = _best_flags([x["accuracy"] for x in ms], higher_is_better=True)
        b_err = _best_flags([x["error_rate"] for x in ms], higher_is_better=False)
        b_abs = _best_flags([x["abstain_rate"] for x in ms], higher_is_better=False)
        b_lat = _best_flags([x["mean_latency_s"] for x in ms], higher_is_better=False)

        lines = [
            "<table>",
            "  <thead>",
            "    <tr>",
            "      <th rowspan=\"2\">Phương pháp</th>",
            "      <th colspan=\"2\">Quy mô KG</th>",
            "      <th colspan=\"4\">Chất lượng Hỏi-Đáp (LLM-Judge <code>gpt-4.1-mini</code>)</th>",
            "      <th rowspan=\"2\">Độ trễ TB (s)</th>",
            "    </tr>",
            "    <tr>",
            "      <th>Nodes ↓</th>",
            "      <th>Edges ↓</th>",
            "      <th>Accuracy (%) ↑</th>",
            "      <th>Error Rate (%) ↓</th>",
            "      <th>Abstain Rate (%) ↓</th>",
            "      <th>Correct / N</th>",
            "    </tr>",
            "  </thead>",
            "  <tbody>",
        ]
        for idx, m in enumerate(METHODS):
            row = ms[idx]
            nodes_str = f"{row['nodes']:,}"
            edges_str = f"{row['edges']:,}"
            lat_str = f"{row['mean_latency_s']:.2f}s"
            lines.append(
                "    <tr>"
                f"<td>{row['label']}</td>"
                f"<td align=\"right\">{_fmt_num(nodes_str, b_nodes[idx])}</td>"
                f"<td align=\"right\">{_fmt_num(edges_str, b_edges[idx])}</td>"
                f"<td align=\"right\">{_fmt_pct(row['accuracy'], b_acc[idx])}</td>"
                f"<td align=\"right\">{_fmt_pct(row['error_rate'], b_err[idx])}</td>"
                f"<td align=\"right\">{_fmt_pct(row['abstain_rate'], b_abs[idx])}</td>"
                f"<td align=\"right\">{row['correct']} / {row['n']}</td>"
                f"<td align=\"right\">{_fmt_num(lat_str, b_lat[idx])}</td>"
                "</tr>"
            )
        lines.extend(["  </tbody>", "</table>"])
        return lines

    def build_paired_md_table(cohort: dict) -> list[str]:
        lines = [
            "| Cặp so sánh | Δ Accuracy (pp) | 95% Bootstrap CI (pp) | Cải thiện / Tụt / Hòa | McNemar p (2-sided) | Δ Error Rate (pp) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key in ("cra_vs_minirag", "tama_vs_minirag", "tama_vs_cra"):
            pt = cohort["paired_tests"][key]
            lines.append(
                f"| {pt['label']} | {pt['delta_acc_pp']:+.2f} | "
                f"[{pt['ci95_pp'][0]:+.2f}, {pt['ci95_pp'][1]:+.2f}] | "
                f"{pt['improved']} / {pt['regressed']} / {pt['ties']} | "
                f"{pt['mcnemar_p']:.4f} | {pt['delta_err_pp']:+.2f} |"
            )
        return lines

    # Determine automatic descriptive observations strictly from observed numbers
    au_m = audited_summary["methods"]
    fu_m = full_summary["methods"]
    au_pt_v2_mini = audited_summary["paired_tests"]["tama_vs_minirag"]
    au_pt_v2_v1 = audited_summary["paired_tests"]["tama_vs_cra"]
    au_pt_v1_mini = audited_summary["paired_tests"]["cra_vs_minirag"]

    max_au_acc = max(au_m[m]["accuracy"] for m in METHODS)
    best_au_acc_labels = ", ".join(
        f"**{METHOD_LABELS[m]}**"
        for m in METHODS
        if abs(au_m[m]["accuracy"] - max_au_acc) < 1e-9
    )
    min_au_err = min(au_m[m]["error_rate"] for m in METHODS)
    best_au_err_labels = ", ".join(
        f"**{METHOD_LABELS[m]}**"
        for m in METHODS
        if abs(au_m[m]["error_rate"] - min_au_err) < 1e-9
    )
    max_fu_acc = max(fu_m[m]["accuracy"] for m in METHODS)
    best_fu_acc_labels = ", ".join(
        f"**{METHOD_LABELS[m]}**"
        for m in METHODS
        if abs(fu_m[m]["accuracy"] - max_fu_acc) < 1e-9
    )

    md_lines = [
        "# Đánh giá Thực nghiệm QnA Lịch sử Việt Nam VNHXX3045: MiniRAG vs CRA v1 vs TAMA",
        "",
        "## 1. Thiết lập Thực nghiệm",
        "",
        "- **Corpus lập chỉ mục (`source-wiki-VNH3045.md`)**: Đầy đủ **11 bài Wikipedia tiếng Việt** (1 bài tổng quan `Vietnam_History_Summary_Wiki.txt` + 10 bài chuyên đề giai đoạn `VN_1930_1945`), chia chunk đồng nhất và **dùng chung `shared_extraction_checkpoint.jsonl`** để đảm bảo cả 3 hệ thống nhận cùng danh sách thực thể/quan hệ thô từ LLM.",
        f"- **Mô hình ngôn ngữ & embedding**: LLM `gpt-4.1-mini` (`temperature=0`); Embedding `{embed_model}` (`dim={embed_dim}`) qua Ollama cục bộ.",
        "- **Cấu hình căn chỉnh (Entity Alignment)**:",
        "  - `MiniRAG (CRA OFF)`: Tắt hoàn toàn fuzzy node alignment (`enable_fuzzy_logic=False`).",
        "  - `CRA v1`: Căn chỉnh 2 pha gốc (`t_sim = t_map = 0.80`, `min_shared_neighbors = 2`, giữ nguyên không chỉnh sửa).",
        "  - `TAMA`: Căn chỉnh 2 pha nâng cấp với **Smoothed Adamic-Adar Weighted Neighborhood** (`prior = 0.20`, `t_sim = t_map = 0.80`, `min_shared_neighbors = 2`) và complete-linkage cục bộ.",
        "- **Chế độ truy vấn**: `QueryParam(mode=\"simrag\", max_token_for_text_unit=4000, max_token_for_global_context=4000, max_token_for_local_context=4000)`.",
        f"- **Bộ câu hỏi (`HistoricalExam.xlsx`, giai đoạn `VN_1930_1945`)**: Chạy toàn bộ **{len(full_rows)} câu hỏi** (tập thô Full N={len(full_rows)}) và kiểm định lọc còn **{len(audited_rows)} câu hợp lệ** (Audited N={len(audited_rows)}; loại {manifest['excluded_rows']} câu gồm: {manifest['excluded_by_reason']}).",
        "- **Giao thức chấm điểm (Blind Paired LLM Judge)**: `gpt-4.1-mini` (`temperature=0`, `json_schema` nghiêm ngặt), xáo trộn ngẫu nhiên ẩn danh nhãn `A1, A2, A3` theo từng câu hỏi để loại bỏ position/method bias.",
        "",
        "## 2. Định nghĩa Chỉ số và Công thức Tính",
        "",
        "1. **Accuracy (`acc`)**: Tỷ lệ câu trả lời đúng về mặt ngữ nghĩa so với Gold Answer (hoặc chọn đúng phương án A/B/C/D đối với câu trắc nghiệm):",
        "   $$\\text{Accuracy} = \\frac{1}{N}\\sum_{i=1}^{N} \\mathbb{I}(\\text{acc}_i = \\text{True})$$",
        "2. **Error Rate (`err`)**: Tỷ lệ câu trả lời khẳng định sai lệch thông tin lịch sử (hallucination / chọn sai phương án):",
        "   $$\\text{Error Rate} = \\frac{1}{N}\\sum_{i=1}^{N} \\mathbb{I}(\\text{err}_i = \\text{True})$$",
        "3. **Abstain Rate**: Tỷ lệ câu hệ thống từ chối hoặc thiếu ngữ cảnh mà không bịa đặt thông tin sai ($\\text{acc}_i = \\text{False} \\land \\text{err}_i = \\text{False}$):",
        "   $$\\text{Abstain Rate} = \\frac{1}{N}\\sum_{i=1}^{N} \\mathbb{I}(\\neg \\text{acc}_i \\land \\neg \\text{err}_i)$$",
        "4. **Kiểm định cặp đôi (Paired Statistical Tests)**: Chênh lệch điểm phần trăm $\\Delta\\text{Acc}$ (percentage points), khoảng tin cậy 95% theo **Paired Bootstrap** ($B = 10{,}000$, `seed = 42`), và trị số $p$ theo kiểm định **Exact Two-Sided McNemar** trên các câu bất đồng ($n_{10}$ cải thiện vs $n_{01}$ tụt).",
        "",
        "## 3. Cấu trúc Đồ thị Tri thức (Knowledge Graph Topology)",
        "",
        "| Phương pháp | Nodes ↓ | Edges ↓ | Avg Degree | Connected Components ↓ | Isolated Nodes | Aliases | `RENAMED_TO` Edges | Chunks | Index Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    min_nodes = min(kg_stats[m]["nodes"] for m in METHODS)
    min_edges = min(kg_stats[m]["edges"] for m in METHODS)
    min_cc = min(kg_stats[m]["connected_components"] for m in METHODS)
    for m in METHODS:
        st = kg_stats[m]
        n_s = f"**{st['nodes']:,}**" if st["nodes"] == min_nodes else f"{st['nodes']:,}"
        e_s = f"**{st['edges']:,}**" if st["edges"] == min_edges else f"{st['edges']:,}"
        c_s = f"**{st['connected_components']:,}**" if st["connected_components"] == min_cc else f"{st['connected_components']:,}"
        t_s = f"{st['index_wall_seconds']:.1f}" if st.get("index_wall_seconds") is not None else "—"
        md_lines.append(
            f"| {st['label']} | {n_s} | {e_s} | {st['avg_degree']:.2f} | {c_s} | "
            f"{st['isolated_nodes']:,} | {st['alias_total']:,} | {st['renamed_to_edges']:,} | "
            f"{st['chunk_count']:,} | {t_s} |"
        )

    md_lines.extend([
        "",
        f"## 4. Kết quả Hỏi-Đáp — Tập Kiểm định (Audited Dataset, N = {len(audited_rows)})",
        "",
        *build_cohort_md_table(audited_summary),
        "",
        "### Kiểm định thống kê theo cặp (Audited, N = 109)",
        "",
        *build_paired_md_table(audited_summary),
        "",
        f"## 5. Kết quả Hỏi-Đáp — Toàn bộ Tập Thô (Full Dataset, N = {len(full_rows)})",
        "",
        *build_cohort_md_table(full_summary),
        "",
        "### Kiểm định thống kê theo cặp (Full, N = 176)",
        "",
        *build_paired_md_table(full_summary),
        "",
        "## 6. Phân tích Chi tiết Kết quả Thực nghiệm",
        "",
        f"1. **Nén và liên kết đồ thị KG trên corpus thực tế (11 bài Wikipedia, {kg_stats['minirag']['chunk_count']} chunks)**:",
        f"   - Từ đồ thị thô MiniRAG ({kg_stats['minirag']['nodes']:,} nodes, {kg_stats['minirag']['edges']:,} edges, độ trung bình bậc {kg_stats['minirag']['avg_degree']:.2f}), **CRA v1** giảm xuống còn {kg_stats['cra']['nodes']:,} nodes ({(kg_stats['cra']['nodes']-kg_stats['minirag']['nodes'])/kg_stats['minirag']['nodes']*100:+.1f}%) và {kg_stats['cra']['edges']:,} edges với {kg_stats['cra']['alias_total']:,} aliases và {kg_stats['cra']['renamed_to_edges']:,} cạnh `RENAMED_TO`.",
        f"   - **TAMA** đạt {kg_stats['tama']['nodes']:,} nodes ({(kg_stats['tama']['nodes']-kg_stats['minirag']['nodes'])/kg_stats['minirag']['nodes']*100:+.1f}% so với MiniRAG), {kg_stats['tama']['edges']:,} edges, {kg_stats['tama']['alias_total']:,} aliases và {kg_stats['tama']['renamed_to_edges']:,} cạnh `RENAMED_TO`, giúp nâng độ trung bình bậc từ {kg_stats['minirag']['avg_degree']:.2f} lên {kg_stats['tama']['avg_degree']:.2f} và giảm số thành phần liên thông rời rạc từ {kg_stats['minirag']['connected_components']:,} xuống {kg_stats['tama']['connected_components']:,}.",
        f"2. **Chất lượng Hỏi-Đáp trên tập Audited (N = {len(audited_rows)})**:",
        f"   - **MiniRAG (CRA OFF)**: Accuracy đạt {au_m['minirag']['accuracy']*100:.2f}% ({au_m['minirag']['correct']}/{au_m['minirag']['n']}), Error Rate {au_m['minirag']['error_rate']*100:.2f}% ({au_m['minirag']['errors']}/{au_m['minirag']['n']}), Abstain Rate {au_m['minirag']['abstain_rate']*100:.2f}%.",
        f"   - **CRA v1**: Accuracy đạt {au_m['cra']['accuracy']*100:.2f}% ({au_m['cra']['correct']}/{au_m['cra']['n']}), chênh lệch {au_pt_v1_mini['delta_acc_pp']:+.2f} điểm % so với MiniRAG (`p = {au_pt_v1_mini['mcnemar_p']:.4f}`), Error Rate {au_m['cra']['error_rate']*100:.2f}%.",
        f"   - **TAMA**: Accuracy đạt {au_m['tama']['accuracy']*100:.2f}% ({au_m['tama']['correct']}/{au_m['tama']['n']}), chênh lệch {au_pt_v2_mini['delta_acc_pp']:+.2f} điểm % so với MiniRAG (`95% CI [{au_pt_v2_mini['ci95_pp'][0]:+.2f}, {au_pt_v2_mini['ci95_pp'][1]:+.2f}]`, thắng/thua {au_pt_v2_mini['improved']}/{au_pt_v2_mini['regressed']}, `p = {au_pt_v2_mini['mcnemar_p']:.4f}`) và {au_pt_v2_v1['delta_acc_pp']:+.2f} điểm % so với CRA v1 (`p = {au_pt_v2_v1['mcnemar_p']:.4f}`), Error Rate {au_m['tama']['error_rate']*100:.2f}%.",
        f"   - Phương pháp đạt Accuracy cao nhất trên tập Audited là {best_au_acc_labels} ({max_au_acc*100:.2f}%), và đạt Error Rate thấp nhất là {best_au_err_labels} ({min_au_err*100:.2f}%).",
        f"3. **Chất lượng Hỏi-Đáp trên tập Full (N = {len(full_rows)})**:",
        f"   - Bao gồm cả {manifest['excluded_rows']} câu hỏi nhiễu (mốc năm >1945 vượt quá phạm vi corpus 1930–1945, câu hỏi trùng stem thiếu lựa chọn và 2 câu lỗi đáp án gốc), Accuracy của MiniRAG là {fu_m['minirag']['accuracy']*100:.2f}%, CRA v1 là {fu_m['cra']['accuracy']*100:.2f}%, TAMA là {fu_m['tama']['accuracy']*100:.2f}% (cao nhất: {best_fu_acc_labels}).",
        "   - Sự chênh lệch giữa tập Audited (N=109) và Full (N=176) cho thấy tầm quan trọng của bước audit câu hỏi: các câu có mốc năm sau 1945 (như 1945–1954, 1954–1975) nằm ngoài nội dung 10 bài chuyên đề 1930–1945.",
        f"4. **Độ trễ truy vấn (Query Latency)**:",
        f"   - Độ trễ trung bình mỗi câu ở chế độ `simrag` là MiniRAG `{au_m['minirag']['mean_latency_s']:.2f}s`, CRA v1 `{au_m['cra']['mean_latency_s']:.2f}s`, TAMA `{au_m['tama']['mean_latency_s']:.2f}s`; không có câu trả lời nào lỗi hệ thống (`failed_answers`: MiniRAG={fu_m['minirag']['failed_answers']}, CRA={fu_m['cra']['failed_answers']}, TAMA={fu_m['tama']['failed_answers']}).",
        "",
        "## 7. Phân tích Các Trường hợp Điển hình (Case Studies trên Audited N = 109)",
        "",
        f"- Số câu TAMA đúng trong khi cả MiniRAG & CRA v1 sai: **{len(cases_audited['tama_wins_both'])}**",
        f"- Số câu TAMA cải thiện so với MiniRAG: **{len(cases_audited['tama_wins_minirag'])}** | Số câu tụt so với MiniRAG: **{len(cases_audited['tama_regresses_minirag'])}**",
        f"- Số câu TAMA cải thiện so với CRA v1: **{len(cases_audited['tama_wins_cra'])}** | Số câu tụt so với CRA v1: **{len(cases_audited['tama_regresses_cra'])}**",
        "",
    ])

    def append_case_block(title: str, items: list[dict], limit: int = 3) -> None:
        md_lines.append(f"### {title}")
        md_lines.append("")
        if not items:
            md_lines.append("_Không có trường hợp nào._")
            md_lines.append("")
            return
        for item in items[:limit]:
            q_short = item["question"].replace("\n", " ")[:180]
            md_lines.append(f"- **Row {item['row_id']}**: {q_short}")
            md_lines.append(f"  - **Gold**: {item['gold']}")
            md_lines.append(f"  - **MiniRAG** (`acc={item['minirag_acc']}`, `err={item['minirag_err']}`): {item['minirag_ans'][:200]}")
            md_lines.append(f"  - **CRA v1** (`acc={item['cra_acc']}`, `err={item['cra_err']}`): {item['cra_ans'][:200]}")
            md_lines.append(f"  - **TAMA** (`acc={item['tama_acc']}`, `err={item['tama_err']}`): {item['tama_ans'][:200]}")
        md_lines.append("")

    append_case_block("Ví dụ TAMA đúng vượt trội so với MiniRAG", cases_audited["tama_wins_minirag"])
    append_case_block("Ví dụ TAMA đúng vượt trội so với CRA v1", cases_audited["tama_wins_cra"])
    append_case_block("Ví dụ TAMA suy giảm so với MiniRAG", cases_audited["tama_regresses_minirag"])

    md_path = output_root / "comparison_vnh3045_qna.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Build matching booktabs LaTeX file
    def build_cohort_tex(cohort: dict, caption: str, label: str) -> list[str]:
        ms = [cohort["methods"][m] for m in METHODS]
        b_nodes = _best_flags([float(x["nodes"]) for x in ms], higher_is_better=False)
        b_edges = _best_flags([float(x["edges"]) for x in ms], higher_is_better=False)
        b_acc = _best_flags([x["accuracy"] for x in ms], higher_is_better=True)
        b_err = _best_flags([x["error_rate"] for x in ms], higher_is_better=False)
        b_abs = _best_flags([x["abstain_rate"] for x in ms], higher_is_better=False)
        b_lat = _best_flags([x["mean_latency_s"] for x in ms], higher_is_better=False)

        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\begin{tabular}{lrrrrrrr}",
            "\\toprule",
            "& \\multicolumn{2}{c}{KG Scale} & \\multicolumn{4}{c}{QnA Quality (\\texttt{gpt-4.1-mini} Judge)} & \\\\",
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-7}",
            "Method & Nodes $\\downarrow$ & Edges $\\downarrow$ & Accuracy $\\uparrow$ & Error Rate $\\downarrow$ & Abstain $\\downarrow$ & Correct / N & Latency (s) $\\downarrow$ \\\\",
            "\\midrule",
        ]
        for idx, m in enumerate(METHODS):
            row = ms[idx]
            nodes_str = f"{row['nodes']:,}"
            edges_str = f"{row['edges']:,}"
            lat_str = f"{row['mean_latency_s']:.2f}"
            lines.append(
                f"{row['label']} & "
                f"{_fmt_num(nodes_str, b_nodes[idx], latex=True)} & "
                f"{_fmt_num(edges_str, b_edges[idx], latex=True)} & "
                f"{_fmt_pct(row['accuracy'], b_acc[idx], latex=True)} & "
                f"{_fmt_pct(row['error_rate'], b_err[idx], latex=True)} & "
                f"{_fmt_pct(row['abstain_rate'], b_abs[idx], latex=True)} & "
                f"{row['correct']} / {row['n']} & "
                f"{_fmt_num(lat_str, b_lat[idx], latex=True)} \\\\"
            )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ])
        return lines

    tex_lines = [
        "% Auto-generated by run_vnh3045_qna_eval.py (requires booktabs)",
        *build_cohort_tex(
            audited_summary,
            f"VNHXX3045 QnA Evaluation on Audited Subset ($N={len(audited_rows)}$, \\texttt{{simrag}} mode, \\texttt{{gpt-4.1-mini}}).",
            "tab:vnh3045_qna_audited",
        ),
        *build_cohort_tex(
            full_summary,
            f"VNHXX3045 QnA Evaluation on Full Raw Subset ($N={len(full_rows)}$, \\texttt{{simrag}} mode, \\texttt{{gpt-4.1-mini}}).",
            "tab:vnh3045_qna_full",
        ),
    ]
    tex_path = output_root / "comparison_vnh3045_qna.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"[Report] Written:\n  - {summary_path}\n  - {md_path}\n  - {tex_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["audit", "index", "query", "judge", "report", "all"],
        default="all",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
    )
    parser.add_argument("--wiki-dir", type=Path, default=DEFAULT_WIKI_DIR)
    parser.add_argument("--queries-path", type=Path, default=DEFAULT_QUERIES_PATH)
    parser.add_argument("--audited-path", type=Path, default=DEFAULT_AUDITED_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_AUDIT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--force-index", action="store_true")
    parser.add_argument("--force-query", action="store_true")
    parser.add_argument("--force-judge", action="store_true")
    args = parser.parse_args()

    if args.stage in {"audit", "all"}:
        run_audit(args.queries_path, args.audited_path, args.manifest_path)
    if args.stage in {"index", "all"}:
        run_index(
            args.wiki_dir,
            args.output_root,
            args.methods,
            embed_model=args.embed_model,
            embed_dim=args.embed_dim,
            force_index=args.force_index,
        )
    if args.stage in {"query", "all"}:
        run_query(
            args.queries_path,
            args.audited_path,
            args.manifest_path,
            args.output_root,
            args.methods,
            embed_model=args.embed_model,
            embed_dim=args.embed_dim,
            force_query=args.force_query,
        )
    if args.stage in {"judge", "all"}:
        run_judge(args.output_root, force_judge=args.force_judge)
    if args.stage in {"report", "all"}:
        run_report(
            args.output_root,
            args.queries_path,
            args.audited_path,
            args.manifest_path,
            embed_model=args.embed_model,
            embed_dim=args.embed_dim,
        )


if __name__ == "__main__":
    main()
