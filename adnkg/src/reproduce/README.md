# Reproduction & Experiment Scripts (`adnkg/src/reproduce/`)

This directory contains the active, self-contained scripts used to prepare benchmarks, run entity deduplication / ablation / sensitivity / Q&A experiments, generate thesis figures, and support legacy NDAKG CLI workflows.

All Python commands below assume `adnkg/` as the working directory:

```bash
cd adnkg
```

---

## 1. Data Preparation & Core Evaluation Engine

| Script | Role | Output / Notes |
| :--- | :--- | :--- |
| [`prepare_entity_dedup_gold.py`](./prepare_entity_dedup_gold.py) | Deterministic builder for the canonical VNXXE gold inventory (`2,250` entities, `4,928` mentions) from consensus annotations in [`dataset/entities.csv`](../../dataset/entities.csv) | Writes [`dataset/entities_gold.json`](../../dataset/entities_gold.json) (zero LLM calls) |
| [`extract_tuples.py`](./extract_tuples.py) | Two-stage historical `(S, R, O, t_start, t_end)` extraction & cleanup helper used to produce the VNXXE LLM tuple pool | Supports `gpt-4.1-mini` extraction workflows |
| [`run_entity_dedup_eval.py`](./run_entity_dedup_eval.py) | Core article-level graph indexing and Pairwise / B³ / Gold-Coverage entity deduplication evaluator | Supports CRA (default) and TAMA (`--tama`); invoked by `src/scripts/step_x.sh` |
| [`run_tuple_pool_comparison.py`](./run_tuple_pool_comparison.py) | Reproduces Table 4.1 & Table 4.2 comparing MiniRAG, Lexical, CRA, and TAMA on both Human and LLM tuple pools | Writes `output/tuple-pool-eval/comparison_human_vs_llm.{md,tex}` |

```bash
python src/reproduce/prepare_entity_dedup_gold.py
python src/reproduce/run_tuple_pool_comparison.py
```

---

## 2. Thesis Experiment Runners

| Script | Role | Output / Notes |
| :--- | :--- | :--- |
| [`run_enm_eval.py`](./run_enm_eval.py) | Evaluates strict literal Exact Name Matching (`ENM`) against MiniRAG, CRA, and TAMA on VNXXE (full pool & common-mention intersection) | Used for RQ1 / RQ5 comparison tables |
| [`run_tama_ablation.py`](./run_tama_ablation.py) | Reproduces single-component ablation studies (`Table 4.3` & `Table 4.4`) on both Human and LLM tuple pools (`tau_sim=0.80`, `n_min=2`, `lambda=0.20`) | Evaluates 8 variants across full pool and common-mention sets |
| [`run_tama_tuning_human.py`](./run_tama_tuning_human.py) | Evaluates the VNXXE Human tuple pool across the hyperparameter sweep (`tau_sim` in `[0.60..1.00]`, `n_min` in `{1,2,3}`, `lambda` in `{0.00, 0.20, 0.50}`) | Caches runs in `output/tuple-pool-eval/sensitivity-sweep/` |
| [`run_vnh3045_qna_eval.py`](./run_vnh3045_qna_eval.py) | End-to-end VnXX3045 Q&A evaluation comparing MiniRAG, CRA, and TAMA with blinded LLM judging (`p`-value & paired bootstrap CI) | Stages: `audit`, `index`, `query`, `judge`, `report`, `all` |

```bash
python src/reproduce/run_enm_eval.py
python src/reproduce/run_tama_ablation.py
python src/reproduce/run_tama_tuning_human.py
python src/reproduce/run_vnh3045_qna_eval.py --stage all
```

---

## 3. Thesis Figure Generators

| Script | Generated Figure | Target Path |
| :--- | :--- | :--- |
| [`draw_tama_pipeline.py`](./draw_tama_pipeline.py) | TAMA 4-stage architecture overview (`Figure 2.1`) | [`tama_pipeline_overview.pdf`](../../../Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/tama_pipeline_overview.pdf) |
| [`plot_localgraph_en.py`](./plot_localgraph_en.py) | Before/After node merge diagram (`Figure 2.2`) | [`localgraph.pdf`](../../../Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/localgraph.pdf) |
| [`plot_vnxxe_distribution_en.py`](./plot_vnxxe_distribution_en.py) | VNXXE entity & mention distribution (`Figure 3.3`, English) | [`vnh_distribution_en.pdf`](../../../Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/vnh_distribution_en.pdf) |
| [`plot_tama_sensitivity.py`](./plot_tama_sensitivity.py) | Hyperparameter sensitivity trade-off & grid (`Figure 4.1`) | [`tama_hyperparam_sensitivity.pdf`](../../../Thesis2026_Ngo_Thi_Tam/thesis-Tam/figs/tama_hyperparam_sensitivity.pdf) |

---

## 4. Legacy NDAKG / MiniRAG CLI Scripts

Used by the shell wrappers in [`adnkg/src/scripts/`](../scripts/):

| Script | Caller Shell Script | Role |
| :--- | :--- | :--- |
| [`Step_0_index.py`](./Step_0_index.py) | [`step_0.sh`](../scripts/step_0.sh), [`step_1.sh`](../scripts/step_1.sh) | Builds the benchmark KG using MiniRAG / NDAKG |
| [`Step_1_QA.py`](./Step_1_QA.py) | [`step_1.sh`](../scripts/step_1.sh) | Interactive / batch Q&A test matching MiniRAG |
| [`Step_X2_QnA.py`](./Step_X2_QnA.py) | [`eval_qna.sh`](../scripts/eval_qna.sh) | Evaluates Q&A accuracy over a built KG |
