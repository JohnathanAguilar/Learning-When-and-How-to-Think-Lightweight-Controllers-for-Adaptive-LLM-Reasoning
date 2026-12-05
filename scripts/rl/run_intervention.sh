#!/usr/bin/env bash
# Reward + loss change (plan stage B): size pilots on E8-C17, then full runs on E8-C17, E8-C4, E14-C17 and E14-C4.
# Re-running skips finished runs (adapter_final exists) and moves incomplete ones aside.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=/venv/main/bin/python; OUT=results/rl/intervention; LOGS=results/logs/intervention
export HF_HOME=/workspace/.hf_home PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT" "$LOGS"
train() {  # <run_id> <executor size> <controller size> <extra args...>
  local rid="$1" e="$2" c="$3"; shift 3
  [ -d "$OUT/$rid/adapter_final" ] && { echo "skip $rid"; return 0; }
  [ -d "$OUT/$rid" ] && mv "$OUT/$rid" "$OUT/$rid.failed_$(date +%Y%m%d-%H%M%S)"
  echo "$(date -Is) start $rid"
  $PY scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_intervention.yaml \
    --executor-model "Qwen/Qwen3-${e}B-AWQ" --controller-model "Qwen/Qwen3-${c}B" --seed 1 \
    --run-id "$rid" --out-dir "$OUT" "$@" > "$LOGS/$rid.log" 2>&1
  echo "$(date -Is) end $rid exit=$?"
}
serve() { CFG=configs/executor_server_e$1_intervention.yaml scripts/rl/switch_executor.sh "$1" --force || exit 1; }
wait_all() { local p; for p in "$@"; do wait "$p"; done; }

$PY scripts/rl/intervention_pilots.py rule
serve 8
P="--set iterations=15 --set wandb.group=intervention_pilots"
pids=()
for lam in 0.20 0.10 0.05; do
  train "pilot_lam$lam" 8 1.7 $P --set reward.lam=$lam & pids+=($!); sleep 60
done
wait_all "${pids[@]}"
LAM=$($PY scripts/rl/intervention_pilots.py pick lam) || { echo "lam pick failed"; exit 1; }
pids=()
for a in 0.005 0.01 0.02; do
  train "pilot_lam${LAM}_alpha$a" 8 1.7 $P --set reward.lam=$LAM --set entropy_coef=$a & pids+=($!); sleep 60
done
wait_all "${pids[@]}"
ALPHA=$($PY scripts/rl/intervention_pilots.py pick alpha) || { echo "alpha pick failed"; exit 1; }
echo "$(date -Is) picked lam=$LAM alpha=$ALPHA"
R="--set reward.lam=$LAM --set entropy_coef=$ALPHA"
train "rl_e8_c17_intervention_v1_trainseed01" 8 1.7 $R & a=$!; sleep 60
train "rl_e8_c4_intervention_v1_trainseed01" 8 4 $R & b=$!
wait_all $a $b
serve 14
train "rl_e14_c17_intervention_v1_trainseed01" 14 1.7 $R
train "rl_e14_c4_intervention_v1_trainseed01" 14 4 $R
echo "$(date -Is) queue done"
