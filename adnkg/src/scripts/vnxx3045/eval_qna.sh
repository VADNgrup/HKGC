#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${SRC_ROOT}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
WORKING_DIR="${WORKING_DIR:?Set WORKING_DIR to a MiniRAG working directory}"
QUERY_PATH="${QUERY_PATH:?Set QUERY_PATH to a CSV with Question and Gold Answer columns}"
OUTPUT_PATH="${OUTPUT_PATH:-${REPO_ROOT}/output/qna/$(basename "${WORKING_DIR}")_answers.csv}"

"${PYTHON}" "${SRC_ROOT}/reproduce/vnxx3045/run_qna.py" \
  --workingdir "${WORKING_DIR}" \
  --querypath "${QUERY_PATH}" \
  --outputpath "${OUTPUT_PATH}" \
  --graph-storage "${GRAPH_STORAGE:-NetworkXStorage}" \
  --mode "${QUERY_MODE:-light}"
