#!/usr/bin/env bash
# Final test of the intervention_v1 controllers (CS269_GRPO_Intervention_Training_Plan.md, stage B): each run's
# predeclared adapter_best/ on the five held-out splits, eval seed 0. Same method config, budget, splits, seed and
# concurrency as scripts/run_final_phase2.sh; one GPU, so the 14B block runs first, then the 8B block.
#   supervisorctl start final_intervention     (log: results/logs/final/intervention/queue.log)
# Re-running skips (arm, split) cells that already have a summary.json.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/venv/main/bin/python
set -a; . ./.env; set +a
export EXECUTOR_BASE_URL=http://127.0.0.1:8000/v1 HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEED=0; CONC=32
SPLITS="math_heldout_1000 game24_heldout compmath_heldout olympiad_heldout countdown_heldout"
LOGS=results/logs/final/intervention; mkdir -p "$LOGS"
declare -A CMODEL=([17]=Qwen/Qwen3-1.7B [4]=Qwen/Qwen3-4B)

run_arm() {  # <executor size> <controller tag>
  local size="$1" c="$2" out="results/final/intervention/e$1/s$SEED"
  local ad="results/rl/intervention/rl_e${size}_c${c}_intervention_v1_trainseed01/adapter_best"
  [ -f "$ad/adapter_model.safetensors" ] || { echo "missing $ad"; return 1; }
  mkdir -p "$out"
  for ds in $SPLITS; do
    if ls "$out"/*_rl_m_grpo_multi_${ds}_c${c}/summary.json > /dev/null 2>&1; then echo "skip e$size c$c $ds"; continue; fi
    echo "$(date -Is) start e$size c$c $ds"
    $PY scripts/run_baseline.py --method configs/methods/rl/rl_m_grpo_multi.yaml --dataset "$ds" --seed $SEED \
        --tag "c$c" --executor-model "Qwen/Qwen3-${size}B-AWQ" --results-dir "$out" --concurrency $CONC \
        --set controller.model=${CMODEL[$c]} --set controller.adapter=$ad > "$LOGS/e${size}_c${c}_${ds}.log" 2>&1
    echo "$(date -Is) end e$size c$c $ds exit=$? $(tail -2 "$LOGS/e${size}_c${c}_${ds}.log" | head -1 | cut -c1-140)"
  done
}
serve() { CFG=configs/executor_server_e$1_final_intervention.yaml scripts/rl/switch_executor.sh "$1" --force || exit 1; }

serve 14
run_arm 14 17
run_arm 14 4
serve 8
run_arm 8 17 & sleep 30
run_arm 8 4 &
wait
echo "$(date -Is) final test done"
