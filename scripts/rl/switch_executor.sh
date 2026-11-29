#!/usr/bin/env bash
# Switch the supervisor-managed vLLM executor (GPU 0) to Qwen3-<size>B-AWQ and wait until it serves.
# Usage: scripts/rl/switch_executor.sh <8|14|32> [--force]   (--force restarts even if the model is already served,
# e.g. after changing gpu_memory_utilization in the config)
set -euo pipefail
SIZE="$1"
FORCE="${2:-}"
CFG="${CFG:-configs/executor_server_e${SIZE}.yaml}"   # CFG=... overrides (e.g. the eval configs)
MODEL="Qwen/Qwen3-${SIZE}B-AWQ"
cd "$(dirname "$0")/../.."
[ -f "$CFG" ] || { echo "no $CFG"; exit 1; }
if [ "$FORCE" != --force ] && curl -sf http://127.0.0.1:8000/v1/models | grep -q "\"$MODEL\""; then
  echo "already serving $MODEL"; exit 0
fi
echo "$CFG" > /workspace/.executor_server_config
supervisorctl restart vllm_executor
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/v1/models | grep -q "\"$MODEL\""; then echo "serving $MODEL"; exit 0; fi
  sleep 10
done
echo "timeout waiting for $MODEL"; exit 1
