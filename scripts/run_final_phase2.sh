#!/usr/bin/env bash
# Final evaluation, Phase 2 (final_evaluation_phases.md): prompted Qwen controllers (B4) and the multi-turn GRPO
# controllers (each run's predeclared adapter_best/) on the five held-out splits, eval seed 0.
#   nohup scripts/run_final_phase2.sh [e8|e14] [smoke] > results/logs/final/phase2_<block>.log 2>&1 &
# Placement (decided 2026-11-29): each block owns one GPU, its executor (vLLM, util 0.50) plus its 6 controller
# processes. e8 -> GPU 0 / port 8000 (vllm_executor); e14 -> GPU 1 / port 8001 (vllm_executor_gpu1). The two
# blocks run concurrently. Start the servers first (configs/executor_server_e{8,14}_phase2.yaml).
# Arms per block: b4_c{06,17,4} (rl_b4_prompted, no adapter) and grpo_c{06,17,4} (rl_m_grpo_multi + adapter_best).
# Same budget, view and actions as Jev v2. Re-running skips (arm, split) cells that already have a summary.json.
set -uo pipefail
cd "$(dirname "$0")/.."
BLOCK="${1:?e8 or e14}"; MODE="${2:-final}"
PY=/venv/main/bin/python
set -a; . ./.env; set +a
SIZE="${BLOCK#e}"
case "$SIZE" in 8) GPU=0; PORT=8000 ;; 14) GPU=1; PORT=8001 ;; *) echo "bad block $BLOCK"; exit 1 ;; esac
export CUDA_VISIBLE_DEVICES=$GPU EXECUTOR_BASE_URL="http://127.0.0.1:$PORT/v1"
export HF_HOME=/workspace/.hf_home
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 6 controllers share the GPU with vLLM
SEED=0; CONC="${CONC:-32}"
SPLITS="math_heldout_1000 game24_heldout compmath_heldout olympiad_heldout countdown_heldout"
OUT=results/final/phase2/e$SIZE/s$SEED; LOGS=results/logs/final/phase2
if [ "$MODE" = smoke ]; then OUT=results/final/smoke_phase2/e$SIZE; LOGS=results/logs/final/smoke_phase2; fi
mkdir -p "$OUT" "$LOGS"
curl -sf "$EXECUTOR_BASE_URL/models" | grep -q "Qwen3-${SIZE}B-AWQ" || { echo "no Qwen3-${SIZE}B-AWQ at $EXECUTOR_BASE_URL"; exit 1; }

declare -A CMODEL=([06]=Qwen/Qwen3-0.6B [17]=Qwen/Qwen3-1.7B [4]=Qwen/Qwen3-4B)
ARMS=()
for c in 06 17 4; do
  ARMS+=("b4_c$c:configs/methods/rl/rl_b4_prompted.yaml:rl_b4_prompted:--set controller.model=${CMODEL[$c]}")
  ad=results/rl/rl_e${SIZE}_c${c}_recipe_v2_trainseed01/adapter_best
  [ -f "$ad/adapter_model.safetensors" ] || { echo "missing $ad"; exit 1; }
  ARMS+=("grpo_c$c:configs/methods/rl/rl_m_grpo_multi.yaml:rl_m_grpo_multi:--set controller.model=${CMODEL[$c]} --set controller.adapter=$ad")
done

run_arm() {
  IFS=: read -r arm cfg name extra <<< "$1"
  local tag="${arm#*_}"                                  # c06 / c17 / c4
  for ds in $SPLITS; do
    local ids=()
    if [ "$MODE" = smoke ]; then
      case "$ds" in math_heldout_1000) ds=math500 ;; game24_heldout) ds=game24 ;; *) continue ;; esac
      ids=(--limit 4)
    fi
    if ls "$OUT"/*_"${name}_${ds}_${tag}"/summary.json > /dev/null 2>&1; then echo "skip e$SIZE $arm $ds"; continue; fi
    echo "$(date -Is) start e$SIZE $arm $ds"
    # shellcheck disable=SC2086
    $PY scripts/run_baseline.py --method "$cfg" --dataset "$ds" --seed $SEED --tag "$tag" \
        --executor-model "Qwen/Qwen3-${SIZE}B-AWQ" --results-dir "$OUT" --concurrency "$CONC" "${ids[@]}" $extra \
        > "$LOGS/e${SIZE}_${arm}_${ds}.log" 2>&1
    local rc=$?
    echo "$(date -Is) end e$SIZE $arm $ds exit=$rc $(tail -2 "$LOGS/e${SIZE}_${arm}_${ds}.log" | head -1 | cut -c1-120)"
  done
}

for spec in "${ARMS[@]}"; do run_arm "$spec" & sleep 30; done
wait
echo "$(date -Is) phase 2 done (e$SIZE, $MODE)"
