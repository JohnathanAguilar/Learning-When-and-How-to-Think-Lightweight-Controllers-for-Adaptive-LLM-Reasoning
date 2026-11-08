#!/usr/bin/env bash
# Launch the frozen executor as a vLLM OpenAI-compatible server, using configs/executor.yaml.
# Usage: scripts/serve_vllm.sh [path/to/executor.yaml]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CFG="${1:-$ROOT/configs/executor.yaml}"
VENV="${VLLM_VENV:-/workspace/venvs/vllm}"
read -r MODEL HOST PORT MAXLEN GPUUTIL PARSER < <("$VENV/bin/python" - "$CFG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); s = c["server"]
print(c["model"], s["host"], s["port"], s["max_model_len"], s["gpu_memory_utilization"], s["reasoning_parser"])
PY
)
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
exec "$VENV/bin/vllm" serve "$MODEL" \
  --host "$HOST" --port "$PORT" \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$GPUUTIL" \
  --reasoning-parser "$PARSER" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --seed 0
