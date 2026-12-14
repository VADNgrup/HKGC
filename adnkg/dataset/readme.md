# VNXXE & VnXX3045 Historical Benchmarks (`adnkg/dataset/`)

This directory hosts the **VNXXE** Vietnamese historical entity-deduplication dataset, the **VnXX3045** historical Q&A benchmark, raw source exports, and dataset preparation scripts.

---

## 1. Benchmarks Overview

| Benchmark | Source Corpus | Scale & Annotations | Purpose |
| :--- | :--- | :--- | :--- |
| **VNXXE (Human tuple pool)** | 8 Vietnamese Wikipedia articles | 320 passages (27,755 tokens); 2,464 consensus 5-tuples; canonical catalog of 2,250 entities & 4,928 mentions | Clean-input entity deduplication evaluation |
| **VNXXE (LLM tuple pool)** | Same 320 VNXXE passages | 2,694 valid tuples extracted by `gpt-4.1-mini` (2,691 unique edges) | Noisy automated-extraction robustness |
| **VnXX3045 (Q&A)** | 11 Vietnamese Wikipedia articles | 80 text chunks (1,200 tokens, 100 overlap); 176 raw / 109 audited MCQs (1930--1945) | End-to-end KG construction & Q&A evaluation |

---

## 2. VNXXE — Entity Deduplication Benchmark

### Core Files

- [`entities.csv`](./entities.csv): 320 human-curated consensus passages across 8 Vietnamese Wikipedia articles, containing the consensus temporal 5-tuples `(S, R, O, t_start, t_end)`.
- [`entities_gold.json`](./entities_gold.json): Canonical gold entity inventory (`2,250` canonical entities, `4,928` surface mentions, aliases, source rows, and article IDs).
- [`.raw/paragraph.xlsx`](./.raw/paragraph.xlsx): Raw 320-passage source spreadsheet used for zero-leakage LLM tuple extraction.
- [`.raw/tuples.csv`](./.raw/tuples.csv) & [`entities_llm_tuples.json`](./entities_llm_tuples.json): LLM-extracted tuple pool (`2,694` valid tuples via `gpt-4.1-mini` using `src/reproduce/extract_tuples.py`).
- [`.raw/entities.csv`](./.raw/entities.csv): Legacy 29-paragraph / 187-entity subset retained from the earlier NDAKG direct-dedup experiment.

### Regenerate Canonical Gold Inventory (Deterministic, Zero LLM Calls)

```bash
cd adnkg
python src/reproduce/prepare_entity_dedup_gold.py
```

To write the output to a custom location:

```bash
python src/reproduce/prepare_entity_dedup_gold.py --output /tmp/entities_gold.json
```

Review changes to `manual_merges` inside `src/reproduce/prepare_entity_dedup_gold.py` as dataset annotation updates rather than model predictions; the script validates that every normalized gold surface maps to a single canonical entity.

### Pairwise & B³ Evaluation Protocol

The evaluation runner (`src/reproduce/run_entity_dedup_eval.py` / `src/reproduce/run_tuple_pool_comparison.py`) maps annotated gold surfaces to predicted graph nodes via node names and `alternate_names`. Unmatched nodes are not counted as pairwise false positives, and ambiguous surfaces are tracked explicitly, so mention/entity coverage is always reported alongside Pairwise and $B^3$ Precision, Recall, and F1 (both full-pool and common-mention intersection).

---

## 3. VnXX3045 — Historical Q&A Benchmark (`adnkg/dataset/.fined/`)

- [`.fined/wiki-text/`](./.fined/wiki-text/): 11 Vietnamese Wikipedia articles (`Overview/Vietnam_History_Summary_Wiki.txt` + 10 topic articles under `VN_1930_1945/`), corresponding to 80 text chunks.
- [`.fined/query_set_VNHXX3045.csv`](./.fined/query_set_VNHXX3045.csv): Full raw benchmark of **176** multiple-choice questions (`Question`, `Gold Answer`, `Evidence`, `Type`, `Period`).
- [`.fined/query_set_VNHXX3045_audited.csv`](./.fined/query_set_VNHXX3045_audited.csv): Audited evaluation subset of **109** valid 1930--1945 questions generated deterministically by `run_vnh3045_qna_eval.py --stage audit`.
- [`.fined/qna_audit_manifest.json`](./.fined/qna_audit_manifest.json): Audit manifest documenting the 67 excluded raw questions (`41` with explicit dates after 1945, `24` duplicate no-options stems with conflicting gold answers, and `2` manual answer-key errors).

---

## 4. Preparation Scripts & Source Attribution

- [`0.pull_data_from_wiki.py`](./0.pull_data_from_wiki.py): Scrapes Vietnamese Wikipedia historical articles.
- [`1.process_qna_sheet.py`](./1.process_qna_sheet.py): Preprocesses raw Q&A spreadsheets (e.g., [`.raw/HistoricalExam.xlsx`](./.raw/HistoricalExam.xlsx)) into evaluation CSVs.

**Source attribution:** Passage texts originate from the Vietnamese Wikipedia articles referenced in the CSVs and `.fined/wiki-text/`. Preserve source URLs and comply with Wikipedia/Wikimedia CC BY-SA attribution and share-alike terms when redistributing or adapting the text. Gold tuples, canonical entity assignments, and alias rationales are maintained as benchmark annotation artifacts.
