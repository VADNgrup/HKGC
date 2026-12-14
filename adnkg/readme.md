# ADNKG & TAMA: Historical Knowledge Graph Construction

This folder contains the **TAMA** (*Topology-Aware Multi-Context Alignment*) implementation, the predecessor **NDAKG / CRA** framework atop MiniRAG's heterogeneous graph-indexing pipeline, Vietnamese historical benchmarks, experiment reproduction scripts, and compact evaluation outputs.

---

## 1. Method Overview

### TAMA (`src/tama/`)

Static exact-match KG-RAG systems (such as MiniRAG) fracture historical entities across honorifics, titles, and historical renamings, whereas predecessor rule-based aligners (CRA) suffer from asymmetric substring-containment traps and unweighted hub-node bias. **TAMA** resolves both issues through a deterministic, training-free two-phase CPU pipeline (`tau_sim = 0.80`, `n_min = 2`, `lambda = 0.20`) incurring zero extra LLM calls during alignment:

1. **Temporal Extraction & Historical Schema:** Maps extracted temporal five-tuples $(R, S, O, t_{\mathrm{start}}, t_{\mathrm{end}})$ onto an 8-type historical entity schema (`Person`, `Organization`, `Place`, `Event`, `Time`, `Artifact`, `Object`, `Concept`) while preserving Vietnamese tone marks and normalizing event/organization prefixes.
2. **Phase 1 — Surface Sanitization & Local Clustering:** Strips placeholder aliases (`NONE`, `N/A`, `UNKNOWN`, etc.) and up to two Vietnamese honorific prefixes (17 person title prefixes), replaces asymmetric containment with symmetric per-surface Jaccard similarity, and runs guarded complete-linkage clustering within each passage.
3. **Phase 2 — Topology-Weighted & Temporal Global Alignment:** Applies entity-type, distinct-name `ORGANIZATION` neighbor-count ($n_{\min} = 2$), and temporal-span guardrails alongside smoothed Adamic--Adar weighted neighborhood similarity $w(z) = \frac{1}{\log_2(2 + \deg(z))}$ with regularization $\lambda = 0.20$ and lexicographic `Best-Match` selection, routing candidates to `MERGE`, chronological `RENAMED_TO`, or `ADD NEW`.
4. **KG-RAG Export:** Persists the consolidated graph as GraphML with local vector indices for downstream retrieval.

### NDAKG / CRA Predecessor (`src/minirag/fuzzy_alignment.py`)

CRA preserves the two-phase alignment structure:

1. **Within a chunk:** Union-Find clusters candidate nodes when identity-token similarity exceeds the configured threshold (`0.80`). If both clusters have known entity types, the types must agree; unknown types cannot bridge incompatible known types.
2. **Against the core graph:** Incompatible known types are rejected, then CRA evaluates identity similarity, unweighted neighborhood similarity (requiring at least two shared neighbors), and temporal status. Known non-overlapping time ranges block ordinary merges, except for two `EVENT` nodes meeting the identity threshold whose descriptions share at least three content tokens and at least 50% of the smaller content-token set; otherwise, high-identity pairs with a temporal mismatch receive a directed `RENAMED_TO` edge.

---

## 2. Directory Structure

```text
adnkg/
├── readme.md                              # Implementation, benchmarks, results & setup guide
├── requirements.txt                       # Python dependencies
├── dataset/                               # VNXXE & VnXX3045 benchmarks and prep scripts (see dataset/readme.md)
│   ├── readme.md
│   ├── entities.csv                       # VNXXE human-curated consensus passages & tuples
│   ├── entities_gold.json                 # Canonical gold entity inventory (2,250 entities)
│   ├── entities_llm_tuples.json           # Cached LLM tuple outputs
│   ├── 0.pull_data_from_wiki.py           # Wikipedia historical corpus scraper
│   ├── 1.process_qna_sheet.py             # VnXX3045 Q&A preprocessing
│   ├── .fined/                            # VnXX3045 audited/raw Q&A sets & 11 Wiki texts
│   └── .raw/                              # Raw inputs (paragraph.xlsx, tuples.csv, HistoricalExam.xlsx, etc.)
├── src/
│   ├── main.py                            # Core MiniRAG / NDAKG entry point
│   ├── compair_ans.py                     # OpenAI-compatible Q&A answer evaluator
│   ├── tama/                              # TAMA aligner, local clustering, similarity & unit tests
│   │   ├── aligner.py
│   │   ├── local_clustering.py
│   │   ├── similarity.py
│   │   └── test_tama.py
│   ├── minirag/                           # Modified MiniRAG indexing, CRA v1 & historical schema
│   ├── reproduce/                         # Experiment & figure reproduction suite (see src/reproduce/README.md)
│   └── scripts/                           # Legacy shell runners (step_0.sh .. step_x.sh)
└── output/
    ├── tuple-pool-eval/                   # VNXXE Human & LLM pool evaluations, ENM, and ablations
    └── qna-vnh3045/                       # VnXX3045 KGs, query answers, and LLM judge results
```

---

## 3. Key Results

### Entity Deduplication on VNXXE (`tau_sim = 0.80`, `n_min = 2`, `lambda = 0.20`)

| Pool | Method | Nodes | Gold Coverage | Full-Pool Pairwise (P / R / F1) | Full-Pool B³ F1 | Full-Pool FP↓ | Common-Mention PF1 / B³ F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | ENM | 2,467 | 2,175 / 2,250 | 1.0000 / 0.5237 / 0.6874 | 0.9434 | 0 | 0.6832 / 0.9672 |
| **Human** | MiniRAG | 2,375 | 2,250 / 2,250 | 1.0000 / 0.5536 / 0.7127 | 0.9369 | 0 | 0.6832 / 0.9672 |
| **Human** | CRA | 1,641 | 2,178 / 2,250 | 0.5463 / 0.6238 / 0.5825 | 0.8460 | 3,726 | 0.5448 / 0.8508 |
| **Human** | **TAMA** | **2,304** | **2,249 / 2,250** | **0.9895 / 0.6930 / 0.8151** | **0.9421** | **380** | **0.6886 / 0.9642** |
| **LLM** | ENM | 2,537 | 1,179 / 2,250 | 1.0000 / 0.5132 / 0.6783 | 0.9315 | 0 | 0.7814 / 0.9685 |
| **LLM** | MiniRAG | 2,483 | 1,216 / 2,250 | 1.0000 / 0.5661 / 0.7229 | 0.9294 | 0 | 0.7814 / 0.9685 |
| **LLM** | CRA | 1,695 | 1,150 / 2,250 | 0.7474 / 0.5862 / 0.6571 | 0.8974 | 1,182 | 0.7148 / 0.9051 |
| **LLM** | **TAMA** | **2,398** | **1,214 / 2,250** | **0.9965 / 0.7421 / 0.8507** | **0.9433** | **91** | **0.7796 / 0.9650** |

*On the shared common-mention intersection (3,280 Human / 2,065 LLM mentions), TAMA cuts false positives from 3,064 to 105 (Human) and from 982 to 85 (LLM) compared with CRA.*

### Downstream Historical Q&A on VnXX3045 (109 Audited Questions)

| Method | Nodes | Edges | Correct / 109 | Accuracy | Error Rate | Abstain Rate | Avg. Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniRAG | 2,336 | 2,231 | 70 | 64.22% | 29.36% | 6.42% | 9.94 |
| CRA | 2,166 | 2,200 | 71 | 65.14% | 27.52% | 7.34% | 8.10 |
| **TAMA** | **2,264** | **2,217** | **71** | **65.14%** | **30.28%** | **4.59%** | **6.85** |

*Exact two-sided McNemar tests show no statistically significant accuracy difference across pairs ($p = 1.0000$; 95% paired bootstrap CI for TAMA vs. MiniRAG: $[-3.67, +5.50]$ percentage points).*

---

## 4. Environment Setup & Local Configuration

Requires **Python 3.12+** (tested on Python 3.12.10). For Q&A indexing/evaluation or fresh LLM tuple extraction, ensure an OpenAI-compatible LLM endpoint and a local Ollama embedding service are available.

```bash
cd adnkg
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a local `adnkg/src/.env` file (`.env` files are gitignored and never committed to the repository):

```ini
LLM_PROVIDER=openai-compatible
LLM_MODEL=gpt-4.1-mini
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=
LLM_HOST=http://localhost:11434
EMBED_HOST=http://localhost:11434
EMBED_PROVIDER=ollama
EMBED_MODEL=qwen3-embedding:latest
EMBED_MODEL_DIM=4096
REQUEST_TIMEOUT=600
QNA_EVAL_ENDPOINT=https://api.openai.com/v1/chat/completions
QNA_EVAL_API_KEY=
QNA_EVAL_MODEL=gpt-4.1-mini
```

*(For VnXX3045 Q&A reproduction, `run_vnh3045_qna_eval.py` defaults to `nomic-embed-text:latest` with `768` dimensions unless overridden via `--embed-model` / `--embed-dim`.)*

---

## 5. Quickstart & Reproduction

All commands below assume `adnkg/` as the working directory. See [`src/reproduce/README.md`](./src/reproduce/README.md) and [`dataset/readme.md`](./dataset/readme.md) for full details.

### Unit Tests & CPU Deduplication Experiments (Zero LLM Calls)

```bash
# Run TAMA unit tests
python -m unittest discover -s src/tama -t src -p "test_*.py"

# Show options for TAMA indexing and CPU replay from cached extractions
python src/reproduce/run_entity_dedup_eval.py --tama --help

# Regenerate canonical gold inventory (deterministic)
python src/reproduce/prepare_entity_dedup_gold.py

# Compare ENM, MiniRAG, CRA, and TAMA on Human & LLM tuple pools
python src/reproduce/run_enm_eval.py
python src/reproduce/run_tuple_pool_comparison.py

# Run single-component ablation & hyperparameter sensitivity sweeps
python src/reproduce/run_tama_ablation.py
python src/reproduce/run_tama_tuning_human.py
python src/reproduce/plot_tama_sensitivity.py

# Regenerate thesis figures (architecture diagram, local-merge diagram, distributions)
python src/reproduce/draw_tama_pipeline.py
python src/reproduce/plot_localgraph_en.py
python src/reproduce/plot_vnxxe_distribution_en.py
```

### End-to-End VnXX3045 Q&A Benchmark & Legacy Runners

```bash
# Full VnXX3045 pipeline (audit -> index -> query -> judge -> report)
python src/reproduce/run_vnh3045_qna_eval.py --stage all

# Legacy NDAKG runners & standalone Q&A judge
bash src/scripts/step_x.sh
python src/compair_ans.py
```

- `src/scripts/step_0.sh`: build the benchmark KG (`Step_0_index.py`).
- `src/scripts/step_1.sh`: test Q&A as in MiniRAG (`Step_1_QA.py`).
- `src/scripts/eval_qna.sh`: evaluate a KG on the benchmark (`Step_X2_QnA.py`).
- `src/scripts/visualize_kg.sh`: visualize a KG.
