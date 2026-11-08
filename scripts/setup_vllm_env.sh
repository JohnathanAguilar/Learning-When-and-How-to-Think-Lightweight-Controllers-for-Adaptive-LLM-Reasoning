#!/usr/bin/env bash
# Create an isolated venv for the vLLM executor server so the main venv's torch is untouched.
set -euo pipefail
# Root filesystem is small on this instance; keep the venv and uv cache on the /workspace volume.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/.uv_cache}"
VENV="${VLLM_VENV:-/workspace/venvs/vllm}"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.12 "$VENV"
fi
# Default PyPI index ships a CUDA 12.8+ build, required for Blackwell (sm_120) GPUs.
VIRTUAL_ENV="$VENV" uv pip install --python "$VENV/bin/python" vllm
"$VENV/bin/python" -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, torch.version.cuda)'
