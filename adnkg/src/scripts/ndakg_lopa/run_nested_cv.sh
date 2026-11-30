#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${SRC_ROOT}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BASELINE_GRAPH="${BASELINE_GRAPH:?Set BASELINE_GRAPH to the MiniRAG GraphML file}"
GOLD_ENTITIES="${GOLD_ENTITIES:-${REPO_ROOT}/dataset_ex/entities_gold.json}"
RUN_ID="${RUN_ID:-ndakg-lopa-$(date +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/output/entity-dedup/${RUN_ID}}"
SEARCH_GRID="${SEARCH_GRID:-loose6}"
SELECTION_CRITERION="${SELECTION_CRITERION:-micro-and-macro}"

ARGS=(
  --baseline-graph "${BASELINE_GRAPH}" \
  --gold-entities "${GOLD_ENTITIES}" \
  --output-dir "${OUTPUT_DIR}" \
  --search-grid "${SEARCH_GRID}" \
  --selection-criterion "${SELECTION_CRITERION}"
)
if [[ -n "${CRA_GRAPH:-}" ]]; then
  ARGS+=(--cra-graph "${CRA_GRAPH}")
fi

"${PYTHON}" "${SRC_ROOT}/reproduce/ndakg_lopa/run_ndakg_nested_article_cv.py" "${ARGS[@]}"
printf 'Results written under %s (keep this directory out of git).\n' "${OUTPUT_DIR}"
