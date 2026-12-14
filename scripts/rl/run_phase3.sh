#!/usr/bin/env bash
# Phase III queue (CS269 plan §5): recipe pilots on E8-C17, freeze the recipe, then the executor x controller grid.
#   nohup scripts/rl/run_phase3.sh [pilots|finish-pilots|grid|all] > results/logs/phase3/queue.log 2>&1 &
#   EXECUTORS="8 14" (default; the 32B executor is deferred, 2026-11-28) — set EXECUTORS="8 14 32" for the full grid.
# Placement per executor block: vLLM on GPU 0 capped at 45% memory, the 0.6B + 1.7B trainers also on GPU 0, the
# 4B trainer alone on GPU 1 (it is the slowest). All three train concurrently against the same server.
# Every run is named, never overwritten, logged to W&B and the run manifest; grid runs upload best + last to a
# private HF repo. Re-running skips runs whose adapter_final already exists.
# finish-pilots: for pilots launched with more iterations than PILOT_ITERS, stop each one right after its
# iteration-PILOT_ITERS calibration eval (SIGINT), write its selection.json, then continue.
set -uo pipefail
cd "$(dirname "$0")/../.."
STAGE="${1:-all}"
PY=/venv/main/bin/python
LOGS=results/logs/phase3
EXECUTORS="${EXECUTORS:-8 14}"
PILOT_ITERS=$($PY -c "import sys; sys.path.insert(0,'scripts/rl'); import phase3_pilots as p; print(p.PILOT_ITERS)")
mkdir -p "$LOGS"

gpu_for() { case "$1" in 4B) echo 1 ;; *) echo 0 ;; esac; }

train() {  # train <run_id> <parent_dir> <executor_size> <controller> <gpu> <extra args...>
  local rid="$1" parent="$2" esize="$3" ctl="$4" gpu="$5"; shift 5
  if [ -d "$parent/$rid/adapter_final" ]; then echo "skip $rid (finished)"; return 0; fi
  if [ -d "$parent/$rid" ]; then
    mv "$parent/$rid" "$parent/${rid}.failed_$(date +%Y%m%d-%H%M%S)"; echo "moved aside incomplete $rid"
  fi
  echo "$(date -Is) start $rid (GPU $gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" $PY scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_phase3.yaml \
      --executor-model "Qwen/Qwen3-${esize}B-AWQ" --controller-model "Qwen/Qwen3-${ctl}" --seed 1 \
      --run-id "$rid" --out-dir "$parent" "$@" > "$LOGS/$rid.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $rid exit=$rc"
}

finish_pilots() {
  for t in t0 t3 t4 t1; do
    (
      rid="pilot_e8_c17_${t}_trainseed01"; d="results/rl/pilots/$rid"
      until grep -q "\"tag\": \"iter${PILOT_ITERS}\"" "$d/eval.jsonl" 2>/dev/null; do
        pgrep -f -- "--run-id $rid" > /dev/null || break; sleep 30
      done
      pid=$(pgrep -f -- "--run-id $rid" || true)
      if [ -n "$pid" ]; then
        kill -INT $pid; echo "$(date -Is) stopped $rid after iter${PILOT_ITERS} eval"
        for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 5; done
        kill -0 $pid 2>/dev/null && { kill -9 $pid; echo "force-killed $rid"; }
      fi
      $PY - "$d" "$PILOT_ITERS" <<'PYEOF'
import json, sys
from pathlib import Path
from egpc.rl.trainer import finalize_selection
d, n = Path(sys.argv[1]), int(sys.argv[2])
ev = [json.loads(l) for l in (d / "eval.jsonl").read_text().splitlines()]
rows = [{"iter": int(e["tag"][4:]), **{k: e[k] for k in ("accuracy", "domain_mean_accuracy", "tokens_mean")}}
        for e in ev if int(e["tag"][4:]) <= n]
print(d.name, "best:", finalize_selection(d, rows, 2000, n))
PYEOF
    ) &
  done
  wait
}

if [ "$STAGE" = pilots ] || [ "$STAGE" = all ]; then
  scripts/rl/switch_executor.sh 8 || exit 1
  $PY scripts/rl/phase3_pilots.py rule
  for t in T0 T3 T4 T1; do
    rid="pilot_e8_c17_$(echo $t | tr A-Z a-z)_trainseed01"
    # shellcheck disable=SC2046
    train "$rid" results/rl/pilots 8 1.7B 1 --no-upload --set iterations=$PILOT_ITERS \
        --set wandb.group=phase3_pilots --set recipe=pilot_$t $($PY scripts/rl/phase3_pilots.py args $t) &
    sleep 60   # stagger model loads
  done
  wait
fi
if [ "$STAGE" = finish-pilots ] || [ "$STAGE" = all ]; then
  finish_pilots
fi
if [ "$STAGE" = pilots ] || [ "$STAGE" = finish-pilots ] || [ "$STAGE" = all ]; then
  $PY scripts/rl/phase3_pilots.py decide || exit 1
fi

if [ "$STAGE" = grid ] || [ "$STAGE" = finish-pilots ] || [ "$STAGE" = all ]; then
  [ -f results/rl/pilots/freeze.json ] || { echo "no freeze.json: run the pilots first"; exit 1; }
  RECIPE=$($PY -c "import json; print(json.load(open('results/rl/pilots/freeze.json'))['grid_set_args'])")
  echo "frozen recipe: $RECIPE ; executors: $EXECUTORS"
  for e in $EXECUTORS; do
    scripts/rl/switch_executor.sh "$e" --force || exit 1
    for c in 4B 1.7B 0.6B; do
      tag=$(echo "$c" | sed 's/B$//; s/\.//')
      # shellcheck disable=SC2086
      train "rl_e${e}_c${tag}_recipe_v2_trainseed01" results/rl "$e" "$c" "$(gpu_for $c)" --set recipe=recipe_v2 $RECIPE &
      sleep 60
    done
    wait
  done
fi
echo "$(date -Is) queue done ($STAGE)"
