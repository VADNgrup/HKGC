# HKGC: Historical Knowledge Graph Construction

Research repository for **Vietnamese Historical Knowledge Graph Construction**, **Rule-Based Entity Deduplication**, and **Knowledge Graph--based Retrieval-Augmented Generation (KG-RAG)**.

This workspace hosts:
- **TAMA** (*Topology-Aware Multi-Context Alignment*, implemented in [`adnkg/src/tama/`](./adnkg/src/tama/)), a training-free, deterministic CPU alignment method incurring zero additional LLM calls during node merging.
- **NDAKG / CRA** ([`adnkg/`](./adnkg/readme.md)), the predecessor rule-based node deduplication framework atop MiniRAG's heterogeneous graph indexing pipeline.
- **VNXXE** & **VnXX3045** ([`adnkg/dataset/`](./adnkg/dataset/readme.md)), the Vietnamese history entity deduplication benchmark and 1930--1945 historical question-answering benchmark.
- **Bachelor's Thesis Source** ([`Thesis2026_Ngo_Thi_Tam/thesis-Tam/`](./Thesis2026_Ngo_Thi_Tam/thesis-Tam/main-e.tex)), containing both the English ([`main-e.tex`](./Thesis2026_Ngo_Thi_Tam/thesis-Tam/main-e.tex)) and Vietnamese ([`main.tex`](./Thesis2026_Ngo_Thi_Tam/thesis-Tam/main.tex)) LaTeX manuscripts.

---

## Publications & Thesis

- **IEEE-RIVF 2026 (Accepted):** Anh D. Nguyen, Tam T. Ngo, and O. D. A. Prima, *"Node Deduplication--Aware Knowledge Graph Construction in Simple Historical Retrieval-Augmented Generation Systems,"* in *Proceedings of the IEEE-RIVF International Conference on Computing and Communication Technologies (RIVF)*, 2026.
  [Google Scholar — Anh D. Nguyen](https://scholar.google.com/citations?hl=en&user=HZq1BoYAAAAJ) · [Tam T. Ngo](https://scholar.google.com/citations?hl=en&user=VFzbBX0AAAAJ&hl=en) · [O. D. A. Prima](https://scholar.google.com/citations?hl=en&user=oKZ_SZcAAAAJ) · [Accepted Papers](https://rivf2026.org/accepted-papers.html) · [Release Branch (`2026-ndakg`)](https://github.com/VADNgrup/HKGC/tree/2026-ndakg)
- **Undergraduate Thesis (UET--VNU Hanoi, 2026):** Tam T. Ngo, *"Node Deduplication for Historical Knowledge Graph Construction in Retrieval-Augmented Generation,"* supervised by Assoc. Prof. Dr. Nguyen Ngoc Hoa.
  [English TeX](./Thesis2026_Ngo_Thi_Tam/thesis-Tam/main-e.tex) · [Vietnamese TeX](./Thesis2026_Ngo_Thi_Tam/thesis-Tam/main.tex)

---

## Method Overview: TAMA

Static exact-match KG-RAG systems (such as MiniRAG) fracture historical entities into separate nodes across honorifics, titles, and historical renamings, whereas predecessor rule-based aligners (CRA) suffer from asymmetric substring-containment traps and unweighted hub-node bias. **TAMA** resolves both issues through a deterministic two-phase pipeline (`tau_sim = 0.80`, `n_min = 2`, `lambda = 0.20`):

1. **Temporal Extraction & Historical Schema:** Maps extracted temporal five-tuples $(R, S, O, t_{\mathrm{start}}, t_{\mathrm{end}})$ onto an 8-type historical entity schema (`Person`, `Organization`, `Place`, `Event`, `Time`, `Artifact`, `Object`, `Concept`) while preserving Vietnamese tone marks and normalizing event/organization prefixes.
2. **Phase 1 — Surface Sanitization & Local Clustering:** Strips placeholder aliases (`NONE`, `N/A`, `UNKNOWN`, etc.) and up to two Vietnamese honorific prefixes (17 person title prefixes), replaces asymmetric containment with symmetric per-surface Jaccard similarity, and runs guarded complete-linkage clustering within each passage.
3. **Phase 2 — Topology-Weighted & Temporal Global Alignment:** Applies entity-type, distinct-name `ORGANIZATION` neighbor-count ($n_{\min} = 2$), and temporal-span guardrails alongside smoothed Adamic--Adar weighted neighborhood similarity $w(z) = \frac{1}{\log_2(2 + \deg(z))}$ with regularization $\lambda = 0.20$ and lexicographic `Best-Match` selection, routing candidates to `MERGE`, chronological `RENAMED_TO`, or `ADD NEW`.
4. **KG-RAG Export:** Persists the consolidated graph as GraphML with local vector indices for downstream retrieval.

*(In the Python codebase, TAMA is implemented as [`TAMAEntityAligner`](./adnkg/src/tama/aligner.py) and [`adnkg/src/tama/similarity.py`](./adnkg/src/tama/similarity.py).)*

---

## Repository Structure

```text
HKGC/
├── LICENSE                                  # MIT License
├── README.md                                # Project overview & reproduction guide
├── adnkg/                                   # Implementation, datasets & experiment scripts
│   ├── readme.md                            # NDAKG/CRA baseline documentation
│   ├── requirements.txt                     # Python dependencies
│   ├── dataset/
│   │   ├── readme.md                        # Dataset schema & gold-inventory guide
│   │   ├── entities.csv                     # VNXXE human-curated consensus passages & tuples
│   │   ├── entities_gold.json               # Canonical gold entity inventory (2,250 entities)
│   │   ├── entities_llm_tuples.json         # Cached LLM tuple outputs
│   │   ├── 0.pull_data_from_wiki.py         # Wikipedia historical corpus scraper
│   │   ├── 1.process_qna_sheet.py           # VnXX3045 Q&A preprocessing
│   │   └── .raw/                            # Raw CSV inputs (e.g., tuples.csv)
│   └── src/
│       ├── .env.example                     # LLM & embedding endpoint template
│       ├── main.py                          # Core MiniRAG / NDAKG entry point
│       ├── compair_ans.py                   # OpenAI-compatible Q&A answer evaluator
│       ├── tama/                            # TAMA aligner, local clustering, similarity & unit tests
│       │   ├── aligner.py
│       │   ├── local_clustering.py
│       │   ├── similarity.py
│       │   └── test_tama.py
│       ├── minirag/                         # Modified MiniRAG indexing & historical schema
│       ├── reproduce/                       # Thesis & paper reproduction suite (see reproduce/README.md)
│       │   ├── README.md
│       │   ├── prepare_entity_dedup_gold.py
│       │   ├── extract_tuples.py
│       │   ├── run_entity_dedup_eval.py
│       │   ├── run_tuple_pool_comparison.py
│       │   ├── run_enm_eval.py
│       │   ├── run_tama_ablation.py
│       │   ├── run_tama_tuning_human.py
│       │   ├── run_vnh3045_qna_eval.py
│       │   ├── draw_tama_pipeline.py
│       │   ├── plot_tama_sensitivity.py
│       │   ├── plot_vnxxe_distribution_en.py
│       │   ├── plot_localgraph_en.py
│       │   └── Step_{0_index,1_QA,X2_QnA}.py # Legacy NDAKG/MiniRAG CLI runners
│       └── scripts/                         # Legacy shell runners (step_0.sh .. step_x.sh)
└── Thesis2026_Ngo_Thi_Tam/
    └── thesis-Tam/
        ├── main-e.tex                       # Undergraduate thesis (English)
        ├── main.tex                         # Undergraduate thesis (Vietnamese)
        ├── refs.bib                         # BibTeX bibliography
        └── figs/                            # Active vector PDF/PNG figures used in thesis
```

---

## Benchmarks & Datasets

| Benchmark | Source Corpus | Scale & Annotations | Purpose |
| :--- | :--- | :--- | :--- |
| **VNXXE (Human tuple pool)** | 8 Vietnamese Wikipedia articles | 320 passages (27,755 tokens); 2,464 consensus 5-tuples; canonical catalog of 2,250 entities & 4,928 mentions | Clean-input entity deduplication evaluation |
| **VNXXE (LLM tuple pool)** | Same 320 VNXXE passages | 2,694 valid tuples extracted by `gpt-4.1-mini` (2,691 unique edges) | Noisy automated-extraction robustness |
| **VnXX3045 (Q&A)** | 11 Vietnamese Wikipedia articles | 80 text chunks (1,200 tokens, 100 overlap); 176 raw / 109 audited MCQs (1930--1945), inherited from `[P1]` | End-to-end KG construction & Q&A evaluation |

---

## Key Results

### 1. Entity Deduplication on VNXXE (`tau_sim = 0.80`, `n_min = 2`, `lambda = 0.20`)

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

### 2. Downstream Historical Q&A on VnXX3045 (109 Audited Questions)

| Method | Nodes | Edges | Correct / 109 | Accuracy | Error Rate | Abstain Rate | Avg. Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiniRAG | 2,336 | 2,231 | 70 | 64.22% | 29.36% | 6.42% | 9.94 |
| CRA | 2,166 | 2,200 | 71 | 65.14% | 27.52% | 7.34% | 8.10 |
| **TAMA** | **2,264** | **2,217** | **71** | **65.14%** | **30.28%** | **4.59%** | **6.85** |

*Exact two-sided McNemar tests show no statistically significant accuracy difference across pairs ($p = 1.0000$; 95% paired bootstrap CI for TAMA vs. MiniRAG: $[-3.67, +5.50]$ percentage points).*

---

## Quickstart & Reproduction

### 1. Environment Setup

Requires **Python 3.12+** (tested on Python 3.12.10). For Q&A indexing/evaluation, also ensure an OpenAI-compatible LLM endpoint and a local Ollama embedding service are available.

```bash
cd adnkg
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp -n src/.env.example src/.env   # Configure LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBED_*
```

### 2. Run Unit Tests & CPU Deduplication Experiments (Zero LLM Calls)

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

Outputs are written under `adnkg/output/tuple-pool-eval/`. See [`adnkg/src/reproduce/README.md`](./adnkg/src/reproduce/README.md) for the complete inventory of reproduction and legacy scripts.

### 3. End-to-End VnXX3045 Q&A Benchmark & Legacy NDAKG Scripts

```bash
# Full VnXX3045 pipeline (audit -> index -> query -> judge -> report)
python src/reproduce/run_vnh3045_qna_eval.py --stage all

# Legacy NDAKG direct entity-dedup runner & standalone Q&A judge
bash src/scripts/step_x.sh
python src/compair_ans.py
```

See [`adnkg/readme.md`](./adnkg/readme.md) and [`adnkg/dataset/readme.md`](./adnkg/dataset/readme.md) for additional flags and environment variables.

### 4. Compile the Thesis LaTeX Source

From `Thesis2026_Ngo_Thi_Tam/thesis-Tam/` (or by uploading the folder to Overleaf with `pdflatex`):

```bash
cd Thesis2026_Ngo_Thi_Tam/thesis-Tam
pdflatex main-e.tex && bibtex main-e && pdflatex main-e && pdflatex main-e   # English version
pdflatex main.tex   && bibtex main   && pdflatex main   && pdflatex main     # Vietnamese version
```

---

## Citation

If you use this codebase, TAMA, or the VNXXE benchmark in your research, please cite:

```bibtex
@inproceedings{nguyen2026ndakg,
  author    = {Nguyen, Anh D. and Ngo, Tam T. and Prima, O. D. A.},
  title     = {Node Deduplication--Aware Knowledge Graph Construction in Simple Historical Retrieval-Augmented Generation Systems},
  booktitle = {Proceedings of the IEEE-RIVF International Conference on Computing and Communication Technologies (RIVF)},
  year      = {2026},
  note      = {Accepted at RIVF 2026, publicly listed by the conference},
  url       = {https://rivf2026.org/accepted-papers.html}
}
```

---

## License & Attribution

- Source code is released under the [MIT License](./LICENSE) (Copyright (c) 2026 VADNgrup).
- Historical passage texts in `VNXXE` and `VnXX3045` originate from Vietnamese Wikipedia articles and remain subject to Wikipedia/Wikimedia CC BY-SA attribution requirements.
