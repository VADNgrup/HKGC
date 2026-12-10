#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ADNKG_ROOT="$(cd "${SRC_ROOT}/.." && pwd)"
PYTHON="${PYTHON:-python3}"
RUN_NAME="VNH3045-fl-noschema-qwen4b"
WORKDIR="${ADNKG_ROOT}/output/${RUN_NAME}"
QUERYPATH="${ADNKG_ROOT}/dataset-v1/.fined/query_set_VNHXX3045.csv"

"${PYTHON}" "${SRC_ROOT}/reproduce/Step_X2_QnA.py" \
    --workingdir "${WORKDIR}" \
    --querypath "${QUERYPATH}" \
    --outputpath "${WORKDIR}/output_QA_raw.csv" \
    --graph-storage NetworkXStorage \
    --mode simrag
