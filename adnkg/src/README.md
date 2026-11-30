# ADNKG research code

This directory contains the MiniRAG implementation and reproduction code for several papers on entity deduplication in knowledge graphs. Method experiments live in separate folders; shared graph parsing and gold evaluation live under `reproduce/common/`.

## Layout

```text
src/
├── minirag/                         # shared MiniRAG implementation
├── reproduce/
│   ├── common/                      # gold preparation, graph and pair metrics
│   ├── cra/                         # CRA-v2 complete-link baseline
│   ├── ndakg_lopa/                  # NDAKG-LOPA rules/tree and nested validation
│   └── vnxx3045/                    # RIVF historical corpus indexing and QnA
├── scripts/
│   ├── cra/
│   ├── ndakg_lopa/
│   ├── vnxx3045/
│   └── common/
└── .env.example
```

Use the method package paths shown above as the canonical entrypoints. Redundant flat compatibility wrappers have been removed; the full file-by-file guide is in [`reproduce/README.md`](reproduce/README.md).

## Setup

1. Create a local `src/.env` from `.env.example`; set the LLM provider/model, embedding model/dimension, request timeout, and storage backend. Do not commit `.env`.
2. Keep dataset-specific paths and QnA input under `adnkg/dataset/.env`. Do not place secrets in paper files or result manifests.
3. From `adnkg/src`, install the pinned project dependencies and workbook reader: `python -m pip install -r ../requirements.txt openpyxl`.
4. Run commands from `adnkg/src` unless the command says otherwise. Output paths below stay under `adnkg/output/`, which is local-only and must never be committed.

## Reproduce direct deduplication on `dataset_ex`

`dataset_ex` is the entity-level benchmark with `entities.csv` and `entities_gold.json`. Run indexing and the baseline comparison (MiniRAG and CRA-v2) using the same extraction settings:

```bash
cd adnkg/src
python reproduce/common/run_entity_dedup_eval.py \
  --source ../dataset_ex/entities.csv \
  --gold-entities ../dataset_ex/entities_gold.json \
  --run-id dataset-ex-cra-v2 \
  --output-dir ../output/entity-dedup
```

This indexes the same source twice: untouched MiniRAG and the legacy fuzzy-alignment mode used by the earlier pipeline. It writes both graphs, pair metrics, graph statistics, and a run manifest under `adnkg/output/entity-dedup/dataset-ex-cra-v2/`. The separate CRA-v2 complete-link pass below consumes the MiniRAG graph. CRA-v2 itself makes no LLM or embedding calls; MiniRAG indexing still uses the configured extraction and embedding models. Keep source, gold labels, prompt/model settings, and thresholds in the run manifest when comparing runs.

To run a standalone CRA-v2 pass on an existing MiniRAG GraphML file:

```bash
python reproduce/cra/run_cra_v2_complete_link.py \
  --baseline-graph ../output/entity-dedup/dataset-ex-cra-v2/minirag/graph_chunk_entity_relation.graphml \
  --gold-entities ../dataset_ex/entities_gold.json \
  --output-dir ../output/entity-dedup/dataset-ex-cra-v2/cra-v2 \
  --threshold 0.65 --min-shared-neighbors 4
```

For the RIVF/VnXX3045 corpus, use the same commands with `../dataset/.raw/entities.csv` and the gold inventory produced by `reproduce/common/prepare_entity_dedup_gold.py`. The RIVF corpus and `dataset_ex` answer different evaluation questions: the former contains source paragraphs for graph construction/QnA; the latter is designed for entity deduplication scoring.

## Reproduce NDAKG-LOPA

NDAKG-LOPA uses MiniRAG's graph as input. First produce or select a MiniRAG GraphML baseline and gold inventory. Then run nested leave-one-article-out selection; the default `loose6` grid applies the prespecified conservative frontier:

```bash
python reproduce/ndakg_lopa/run_ndakg_nested_article_cv.py \
  --baseline-graph ../output/entity-dedup/dataset-ex-cra-v2/minirag/graph_chunk_entity_relation.graphml \
  --cra-graph ../output/entity-dedup/dataset-ex-cra-v2/cra-v2/graph_chunk_entity_relation.graphml \
  --gold-entities ../dataset_ex/entities_gold.json \
  --output-dir ../output/entity-dedup/dataset-ex-ndakg-lopa \
  --search-grid loose6 \
  --selection-criterion micro-and-macro
```

The optional `--cra-graph` scores the fixed CRA-v2 graph on the same outer article folds as MiniRAG and NDAKG-LOPA. The convenience script `scripts/ndakg_lopa/run_nested_cv.sh` accepts `BASELINE_GRAPH`, `CRA_GRAPH`, and `GOLD_ENTITIES`. Use a new `OUTPUT_DIR` for every run. The nested script writes fold graphs, decision paths, merge logs, aggregate metrics, and run time only under that output directory.

For the reported common-scope comparison, the paired Micro F1 target is evaluated on mention pairs represented in both MiniRAG and the deduplicated graph. Also report the full-coverage metrics, macro per-article F1, number of false merges, represented gold entities/mentions, and node/edge/component/isolate statistics; do not present common-scope F1 as full-corpus coverage.

## RIVF corpus QnA impact experiment

For the controlled cross-slice QnA diagnostic, we combine the VnXX3045 exam question set with the already indexed eight-article `dataset_ex` graph. This reuses a reproducible KG snapshot and changes only its graph file across methods; it is not a full VnXX3045-corpus reproduction. Convert the workbook into the fixed query CSV using the dataset processor:

```bash
cd adnkg/dataset
python 1.process_qna_sheet.py --period VN_1930_1945 --format-csv \
  --output ../output/qa/vnxx3045/query_set_vnxx3045.csv
```

The workbook reader needs `openpyxl`. Use the same question file, answer model, prompt, query mode, chunk store, and decoding settings for MiniRAG, CRA-v2, and NDAKG-LOPA. Using the baseline run ID below, create one working-directory copy per graph variant and replace only its graph snapshot:

```bash
cd adnkg/src
RUN_ID=dataset-ex-cra075-g0-20261129
BASE=../output/entity-dedup/${RUN_ID}
mkdir -p ../output/qa/vnxx3045/working
cp -a "${BASE}/minirag" ../output/qa/vnxx3045/working/minirag
cp -a "${BASE}/minirag" ../output/qa/vnxx3045/working/cra_v2
cp -a "${BASE}/minirag" ../output/qa/vnxx3045/working/ndakg_lopa
cp "${BASE}/cra-v2-k4/graph_chunk_entity_relation.graphml" \
  ../output/qa/vnxx3045/working/cra_v2/graph_chunk_entity_relation.graphml

python reproduce/vnxx3045/build_qna_audit_subset.py \
  --queries ../output/qa/vnxx3045/query_set_vnxx3045.csv \
  --output-dir ../output/qa/vnxx3045/audited

python reproduce/ndakg_lopa/run_ndakg_decision_tree.py \
  --baseline-graph "${BASE}/minirag/graph_chunk_entity_relation.graphml" \
  --gold-entities ../dataset_ex/entities_gold.json \
  --threshold 0.30 --min-shared-neighbors 1 --max-depth 8 \
  --min-samples-leaf 5 --positive-class-weight 32 \
  --probability-threshold 0.70 --link-support 0.35 \
  --output-dir ../output/qa/vnxx3045/ndakg-lopa-graph
cp ../output/qa/vnxx3045/ndakg-lopa-graph/graph_chunk_entity_relation.graphml \
  ../output/qa/vnxx3045/working/ndakg_lopa/graph_chunk_entity_relation.graphml

WORKING_DIR=../output/qa/vnxx3045/working/minirag \
QUERY_PATH=../output/qa/vnxx3045/audited/audited_query_set.csv \
OUTPUT_PATH=../output/qa/vnxx3045/minirag_answers.csv \
scripts/vnxx3045/eval_qna.sh
```

Run the same command once for each consolidated graph, using a separate output CSV:

```bash
WORKING_DIR=../output/qa/vnxx3045/working/cra_v2 \
QUERY_PATH=../output/qa/vnxx3045/query_set_vnxx3045.csv \
OUTPUT_PATH=../output/qa/vnxx3045/cra_v2_answers.csv \
scripts/vnxx3045/eval_qna.sh

WORKING_DIR=../output/qa/vnxx3045/working/ndakg_lopa \
QUERY_PATH=../output/qa/vnxx3045/query_set_vnxx3045.csv \
OUTPUT_PATH=../output/qa/vnxx3045/ndakg_lopa_answers.csv \
scripts/vnxx3045/eval_qna.sh
```

The answer CSVs and judge outputs are experimental artifacts and stay under ignored `adnkg/output/`. Query-time, model-call counts and service time, shared indexing cost, and post-index deduplication cost are reported separately.

The current workbook processor yields 176 rows, while the accepted RIVF paper describes 178 questions. A source audit found that the legacy year classifier included questions with explicit dates after 1945; several repeated no-choice questions also carry conflicting answer keys, and two rows have clearly invalid keys. The audit retains 109 questions: 41 out-of-period rows, 24 ambiguous no-choice duplicates, and 2 invalid-key rows are excluded. It records every excluded row and reason in `qna_audit_manifest.json`. Run all three graph variants on `audited_query_set.csv` so answer quality and query cost use the same 109-question scope. The evaluator also accepts full 176-row answer files and filters them to this subset. This is a controlled cross-slice diagnostic on the available eight-article `dataset_ex` graph, not a full reproduction of the VnXX3045 eleven-article corpus. For a full RIVF replication, place the complete source documents and indexed MiniRAG working directory under `adnkg/output/` before producing the three graph variants. The QnA runner resumes successful questions and retries failed rows by default; pass `--force` to overwrite its output CSV and rerun every question.

Because this diagnostic freezes the baseline entity and relation vector stores, a query may retrieve a pre-merge node or relation pair that no longer exists in CRA-v2 or NDAKG-LOPA's graph. MiniRAG drops unresolved graph matches before forming context and may log a missing-node or missing-edge warning. This is part of the graph-only comparison; it is not the behavior of a deployment that rebuilds vector indexes after consolidation.

After generating MiniRAG, CRA-v2, and NDAKG-LOPA answer CSVs, use the paired blind judge and summary script:

```bash
python reproduce/vnxx3045/build_qna_audit_subset.py \
  --queries ../output/qa/vnxx3045/query_set_vnxx3045.csv \
  --minirag-answers ../output/qa/vnxx3045/minirag_answers.csv \
  --cra-v2-answers ../output/qa/vnxx3045/cra_v2_answers.csv \
  --ndakg-lopa-answers ../output/qa/vnxx3045/ndakg_lopa_answers.csv \
  --output-dir ../output/qa/vnxx3045/audited

set -a; . ./.env; set +a
python reproduce/vnxx3045/evaluate_qna_impact.py \
  --minirag ../output/qa/vnxx3045/audited/minirag_answers.csv \
  --cra-v2 ../output/qa/vnxx3045/audited/cra_v2_answers.csv \
  --ndakg-lopa ../output/qa/vnxx3045/audited/ndakg_lopa_answers.csv \
  --endpoint "$LLM_HOST/v1/chat/completions" \
  --output-dir ../output/qa/vnxx3045/judge
```

The script checks that all three CSVs have identical questions and gold answers, anonymizes method labels for each question, caches judge outputs for safe resumption, and reports paired bootstrap intervals and exact McNemar tests. It uses the configured Qwen judge at temperature zero with reasoning disabled and a strict JSON schema. The endpoint is read from the local `.env` by the launching shell; never paste credentials into a command or paper.

## Review and reporting checklist

- Train and select thresholds inside article-level folds; never use held-out article gold labels for configuration choice.
- Report pooled micro and article macro scores, false merges, coverage, graph structure, runtime, and LLM/embedding call counts.
- Preserve every decision's pair evidence, rule/tree path, and cluster action in `decision_log.csv`.
- Keep graph files, answer CSVs, logs, JSON/CSV metrics, visual exports, PDFs, and temporary datasets out of Git. Commit source code, documentation, and paper source only.
- Check `git status --short` and `git diff --cached --name-only` before each commit.
