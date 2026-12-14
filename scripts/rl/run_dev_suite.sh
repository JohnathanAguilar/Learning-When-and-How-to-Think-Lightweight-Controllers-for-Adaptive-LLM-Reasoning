#!/usr/bin/env bash
# Run one method config on the four dev sets (MATH pooled = math + math_dev2, GPQA-dev, Game24-dev), one at a time.
# Usage: scripts/rl/run_dev_suite.sh configs/methods/rl/rl_b4_prompted.yaml [tag] [extra run_baseline args...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
METHOD="$1"; TAG="${2:-dev}"; shift $(( $# >= 2 ? 2 : 1 ))
set -a; . ./.env; set +a
export HF_HOME="${HF_HOME:-/root/.hf_home}"
PY="${PY:-/venv/main/bin/python}"
for ds in math math_dev2 gpqa_dev game24_dev; do
  "$PY" scripts/run_baseline.py --method "$METHOD" --dataset "$ds" --tag "$TAG" "$@"
done
