# NDAKG: Historical Knowledge-Graph Construction

This folder contains the NDAKG implementation, the MiniRAG-based baseline, experiment scripts, and the paper source. NDAKG adds a historical entity schema and Context-Aware Rule-Based Node Alignment (CRA) to MiniRAG's graph-indexing pipeline. The implementation and experiment described here are in [`src/`](./src/); the paper source is [`docs/paper.md`](./docs/paper.md).

## CRA overview

CRA preserves the paper's two-phase alignment structure:

1. **Within a chunk:** Union-Find clusters candidate nodes when identity-token similarity exceeds the configured threshold. If both clusters have known entity types, the types must agree; unknown types cannot bridge incompatible known types.
2. **Against the core graph:** candidates of incompatible known types are rejected, then CRA evaluates identity similarity, neighborhood similarity, and temporal status. The direct-dedup configuration uses an identity/neighborhood threshold of 0.80 and requires at least two shared neighbors for neighborhood-based merges. Non-identical organization names also need that context support.

Known, non-overlapping time ranges block ordinary neighborhood and identity merges. The narrow exception is for two EVENT nodes: they must meet the identity threshold and their descriptions must share at least three content tokens and at least 50% of the smaller content-token set. Otherwise, a high-identity pair with a temporal mismatch remains distinct and receives a directed `RENAMED_TO` temporal mapping. The exception adds evidence to the existing temporal rule; it does not change the overall two-phase algorithm.

## Direct entity-deduplication evaluation

The original labeled subset is described in [`dataset/readme.md`](./dataset/readme.md). The runner joins paragraphs by article URL, concatenates each article's paragraphs in source order, and indexes one document per article. MiniRAG and CRA-v1 use the same documents, prompts, and extraction settings; an in-memory response cache reuses matching extraction outputs in the paired run. CRA-v2 runs after MiniRAG indexing on the same graph and candidate set.

### Setup and run

From this directory, in Bash:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n src/.env.example src/.env
ollama pull qwen3.5:9b
ollama pull qwen3-embedding:latest
bash ./src/scripts/cra/step_x.sh
```

Set `LLM_HOST` in `src/.env` to the Ollama host. The example uses `http://localhost:11434`, Qwen3.5 9B, and a 4096-dimensional `qwen3-embedding` model. Set `RUN_ID` to preserve a distinct run directory; existing directories are never overwritten.

### Outputs

Each run writes:

- `minirag/` and `ndakg/`: GraphML KGs and `entities.json` / `entities.csv` entity lists.
- `table.md`, `table.tex`, and `results.json`: node/edge counts, gold coverage, and pairwise precision, recall, F1, TP, FP, and FN.
- `ndakg/fuzzy_alignment_decision_log.txt`: CRA merge and temporal-mapping decisions.

Pairwise scores are conditional on annotated mention surfaces represented unambiguously in a graph. Always report mention/entity coverage alongside these scores. The compact public snapshot (graphs, entity lists, logs, and tables; no vector stores) is in [`output/entity-dedup/direct-dedup-release-20261111/`](./output/entity-dedup/direct-dedup-release-20261111/).

## Expanded `dataset_ex` experiment and CRA-v2

The expanded annotated set has 320 paragraph rows from eight article URLs, 2,250 canonical gold entities, and 4,928 annotated mention occurrences. Run the paired MiniRAG/CRA-v1 comparison from this directory:

```bash
RUN_ID="dataset-ex-cra075-g0-$(date +%Y%m%d-%H%M%S)"
python3 src/reproduce/common/run_entity_dedup_eval.py \
  --source dataset_ex/entities.csv \
  --gold-entities dataset_nd/entities_gold.json \
  --output-dir output/entity-dedup \
  --run-id "${RUN_ID}" \
  --threshold 0.75 \
  --min-shared-neighbors 2 \
  --gleaning-count 0
```

This indexes 40 chunks with one extraction call per chunk. The runner reuses identical LLM responses between MiniRAG and CRA-v1 so the deduplication comparison does not repeat those generation calls. The in-memory response cache is reflected in `results.json`; embedding requests are separate from chat-completion counts.

Run CRA-v2 on the saved MiniRAG graph without making LLM calls:

```bash
python3 src/reproduce/cra/run_cra_v2_complete_link.py \
  --baseline-graph "output/entity-dedup/${RUN_ID}/minirag/graph_chunk_entity_relation.graphml" \
  --gold-entities dataset_nd/entities_gold.json \
  --output-dir "output/entity-dedup/${RUN_ID}/cra-v2" \
  --threshold 0.65 \
  --min-shared-neighbors 4
```

CRA-v2 evaluates all candidate node pairs with the CRA identity, type, neighborhood, and temporal rules, then only merges two clusters when every cross-cluster pair passes those rules (complete-link constraint). This prevents a chain of individually plausible alias matches from combining an incompatible cluster. Thresholds were developed on `dataset_ex`; evaluate them on held-out articles before making generalization claims. Results from the current run are in [`output/entity-dedup/dataset-ex-cra075-g0-20261129/`](./output/entity-dedup/dataset-ex-cra075-g0-20261129/).

## Other scripts and data

- `src/scripts/vnxx3045/step_0.sh`: build the benchmark KG.
- `src/scripts/vnxx3045/step_1.sh`: test one Q&A query in MiniRAG mode.
- `src/scripts/vnxx3045/eval_qna.sh`: run resumable Q&A evaluation with telemetry.
- `src/scripts/vnxx3045/visualize_kg.sh`: inspect/visualize a KG.
- `src/scripts/cra/step_x.sh`: run the paired direct entity-dedup experiment.
- [`dataset/readme.md`](./dataset/readme.md): source data, annotation format, and gold-inventory regeneration.

The direct-dedup experiment does not run Q&A. See the paper's limitations section for the small evaluation size, calibration limitations, and the need for a shared-candidate post-extraction baseline and repeated Q&A measurements.
