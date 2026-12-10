# HKGC

This repository contains code and data for historical knowledge-graph construction research. The NDAKG implementation, paper, and direct entity-deduplication experiment are in [`adnkg/`](./adnkg/readme.md). Dataset preparation, annotation provenance, and reproduction instructions are documented in [`adnkg/dataset/readme.md`](./adnkg/dataset/readme.md).

## Reproduce the direct entity-deduplication experiment

The experiment compares MiniRAG's native indexing pipeline with NDAKG/CRA on article-level documents assembled from the annotated paragraphs. It produces each method's graph and entity list, plus pairwise precision, recall, and F1 against the curated gold inventory.

From the repository root, in a Bash shell:

### 2026
- continue...
  
- NDA: *Node Deduplication–Aware Knowledge Graph Construction for Simple Retrieval‑Augmented Generation in Historical Domains*.
  
  [Anh D. Nguyen](https://scholar.google.com/citations?hl=en&user=HZq1BoYAAAAJ), Tam T. Ngo, [O. D. A. Prima](https://scholar.google.com/citations?user=oKZ_SZcAAAAJ)

  [code+data](https://github.com/VADNgrup/HKGC/tree/2026-ndakg)


Chat completion uses the OpenAI-compatible Qwen 4B endpoint configured by `LLM_BASE_URL`, with model ID `/model`. The example leaves `LLM_API_KEY` empty. Ollama is used only for embeddings via `EMBED_HOST` and `EMBED_MODEL`; the embedding dimension is 4096. Set `LLM_BASE_URL` to the current service URL if the tunnel changes. The runner uses the existing `entities_gold.json` and does not regenerate or overwrite it.

The committed compact result bundle is under `adnkg/output/entity-dedup/direct-dedup-release-20261111/`. New runs are written to `adnkg/output/entity-dedup/<run-id>/`; large vector stores and caches are intentionally excluded from version control.

## Reproduce Q&A judging

`adnkg/src/compair_ans.py` evaluates generated answer CSV files with an OpenAI-compatible judge endpoint. Configure `QNA_EVAL_ENDPOINT`, `QNA_EVAL_API_KEY`, and `QNA_EVAL_MODEL` in the local `adnkg/src/.env`; the example uses the Qwen 4B endpoint. The published Q&A scores are single-run descriptive results, not statistical significance claims.

For the dataset and gold-entity inventory details, see [`adnkg/dataset/readme.md`](./adnkg/dataset/readme.md).
