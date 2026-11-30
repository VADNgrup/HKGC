#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ ! -f "${SRC_ROOT}/.env" ]]; then
  echo "Create adnkg/src/.env from .env.example first." >&2
  exit 1
fi
set -a
. "${SRC_ROOT}/.env"
set +a
: "${LLM_HOST:?Set LLM_HOST in adnkg/src/.env}"
: "${LLM_MODEL:?Set LLM_MODEL in adnkg/src/.env}"

curl -fsS "${LLM_HOST%/}/api/chat" \
  -H 'Content-Type: application/json' \
  --data-binary @- <<JSON
{
  "model": "${LLM_MODEL}",
  "messages": [{"role": "user", "content": "Reply with OK."}],
  "think": false,
  "stream": false
}
JSON
