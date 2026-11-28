#!/usr/bin/env bash
# Phase III queue (CS269 plan §5): recipe pilots on E8-C17, freeze the recipe, then the 3x3 grid.
# Per executor: switch the supervisor-managed vLLM server (GPU 0), then train its 3 controller cells concurrently
# on GPU 1 against that one server. Every run is named, never overwritten, logged to W&B and the run manifest;
# grid runs upload best + last to a private HF repo.
#   nohup scripts/rl/run_phase3.sh [pilots|grid|all] > results/logs/phase3/queue.log 2>&1 &
# Re-running skips runs whose adapter_final already exists.
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE="${1:-all}"
PY=/venv/main/bin/python
LOGS=results/logs/phase3
mkdir -p "$LOGS"
export CUDA_VISIBLE_DEVICES=1

train() {  # train <run_id> <parent_dir> <executor_size> <controller> <extra args...>
  local rid="$1" parent="$2" esize="$3" ctl="$4"; shift 4
  if [ -d "$parent/$rid/adapter_final" ]; then echo "skip $rid (finished)"; return 0; fi
  if [ -d "$parent/$rid" ]; then
    mv "$parent/$rid" "$parent/${rid}.failed_$(date +%Y%m%d-%H%M%S)"; echo "moved aside incomplete $rid"
  fi
  echo "$(date -Is) start $rid"
  $PY scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_phase3.yaml \
      --executor-model "Qwen/Qwen3-${esize}B-AWQ" --controller-model "Qwen/Qwen3-${ctl}" --seed 1 \
      --run-id "$rid" --out-dir "$parent" "$@" > "$LOGS/$rid.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $rid exit=$rc"
}

if [ "$STAGE" = pilots ] || [ "$STAGE" = all ]; then
  scripts/rl/switch_executor.sh 8 || exit 1
  $PY scripts/rl/phase3_pilots.py rule
  for t in T0 T3 T4 T1; do
    rid="pilot_e8_c17_$(echo $t | tr A-Z a-z)_trainseed01"
    # shellcheck disable=SC2046
    train "$rid" results/rl/pilots 8 1.7B --no-upload --set iterations=25 --set wandb.group=phase3_pilots \
        --set recipe=pilot_$t $($PY scripts/rl/phase3_pilots.py args $t) &
    sleep 60   # stagger model loads
  done
  wait
  $PY scripts/rl/phase3_pilots.py decide || exit 1
fi

if [ "$STAGE" = grid ] || [ "$STAGE" = all ]; then
  [ -f results/rl/pilots/freeze.json ] || { echo "no freeze.json: run the pilots first"; exit 1; }
  RECIPE=$($PY -c "import json; print(json.load(open('results/rl/pilots/freeze.json'))['grid_set_args'])")
  echo "frozen recipe: $RECIPE"
  for e in 8 14 32; do
    scripts/rl/switch_executor.sh "$e" || exit 1
    for c in 1.7B 0.6B 4B; do
      tag=$(echo "$c" | sed 's/B$//; s/\.//')
      # shellcheck disable=SC2086
      train "rl_e${e}_c${tag}_recipe_v2_trainseed01" results/rl "$e" "$c" --set recipe=recipe_v2 $RECIPE &
      sleep 60
    done
    wait
  done
fi
echo "$(date -Is) queue done ($STAGE)"
