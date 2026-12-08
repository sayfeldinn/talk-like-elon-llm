#!/usr/bin/env bash
# Exercise a running instance of the service and pretty-print the two example
# requests the report needs (Section 6).
#
#   ./tools/smoke_api.sh                      # against http://localhost:8000
#   ./tools/smoke_api.sh https://xxx-8000.app.github.dev
#
# Start the server first:
#   uvicorn app.main:app --host 0.0.0.0 --port 8000

set -euo pipefail
BASE_URL="${1:-http://localhost:8000}"
PY="${PYTHON:-python3}"

pretty() { "$PY" -m json.tool 2>/dev/null || cat; }

echo "== GET $BASE_URL/health =="
curl -sS --max-time 60 "$BASE_URL/health" | pretty
echo

echo "== POST $BASE_URL/chat (short, greedy, seeded) =="
curl -sS --max-time 300 -X POST "$BASE_URL/chat" \
  -H 'Content-Type: application/json' \
  -d '{"question":"What do you think about Mars?","max_new_tokens":128,"temperature":0.0,"seed":42}' | pretty
echo

echo "== POST $BASE_URL/chat (defaults) =="
curl -sS --max-time 300 -X POST "$BASE_URL/chat" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why are rockets so expensive?"}' | pretty
echo

echo "== POST $BASE_URL/chat (invalid, expect 422) =="
curl -sS --max-time 60 -o /dev/null -w 'status=%{http_code}\n' -X POST "$BASE_URL/chat" \
  -H 'Content-Type: application/json' \
  -d '{"question":""}'
