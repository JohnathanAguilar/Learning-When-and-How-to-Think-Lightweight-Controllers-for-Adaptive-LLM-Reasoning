#!/usr/bin/env bash
# Final evaluation, Phase 1 (final_evaluation_phases.md): experience-guided reasoning, Jev and static baselines on
# the five held-out splits, 1 predeclared eval seed (seed 0; decided 2026-11-29). Configs are the frozen ones; nothing here is tuned.
#   nohup scripts/run_final_phase1.sh [e8|e14|all] [smoke] > results/logs/final/phase1.log 2>&1 &
# Blocks: e8 = 9 arms (CoT, CONTINUE-only, fixed two paths, Jev no memory = full v2, question / state / random
# memory, Jev no-BRANCH, Jev no-BACKTRACK); e14 = the 6 non-memory arms. Every arm runs its seeds x splits
# sequentially; the arms of one block run concurrently against the one executor server (GPU 0, util 0.90).
# Re-running skips (arm, split, seed) cells that already have a summary.json.
# Predeclared (2026-11-29): eval seed 0 only; CoT budget 4096 tokens (= every method's per-path budget);
# Countdown uses the Game24 memory, competition math / OlympiadBench the MATH memory (retrieval.domain_for).
set -uo pipefail
cd "$(dirname "$0")/.."
BLOCK="${1:-all}"; MODE="${2:-final}"
PY=/venv/main/bin/python
set -a; . ./.env; set +a
# EXEC_URL=http://127.0.0.1:8001/v1 points a block at an already-running server (e.g. the GPU 1 executor,
# supervisor service vllm_executor_gpu1) instead of switching the GPU 0 server. Used 2026-11-29 to run the
# 14B block on GPU 1 alongside the 8B block on GPU 0.
if [ -n "${EXEC_URL:-}" ]; then export EXECUTOR_BASE_URL="$EXEC_URL"; fi
SEEDS="${SEEDS:-0}"
# Per-arm executor request concurrency (scheduling only; per-question seeds make it result-neutral).
# Raised 16 -> 32 on 2026-11-29 (server was at ~45% KV cache with no queue).
CONC="${CONC:-32}"
SPLITS="math_heldout_1000 game24_heldout compmath_heldout olympiad_heldout countdown_heldout"
OUT=results/final/phase1; LOGS=results/logs/final/phase1
if [ "$MODE" = smoke ]; then OUT=results/final/smoke; LOGS=results/logs/final/smoke; SEEDS=0; fi
mkdir -p "$OUT" "$LOGS"

# arm id : method config : method name (run-dir prefix) : extra args
ARMS_COMMON=(
  "cot:configs/methods/b0b_prompted_cot.yaml:b0b_prompted_cot:--max-tokens 4096"
  "continue_only:configs/methods/stepwise_fixed_policy.yaml:stepwise_continue_only:"
  "fixed2:configs/methods/b1_fixed_parallel.yaml:b1_fixed_parallel:"
  "jev:configs/methods/b2_jev_adaptive.yaml:b2_jev_adaptive:"
  "jev_no_branch:configs/methods/final/jev_no_branch.yaml:jev_no_branch:"
  "jev_no_backtrack:configs/methods/final/jev_no_backtrack.yaml:jev_no_backtrack:"
)
ARMS_MEMORY=(
  "jev_qmem:configs/methods/b3_jev_question_memory.yaml:b3_jev_question_memory:"
  "jev_smem:configs/methods/m_jev_state_memory.yaml:m_jev_state_memory:"
  "jev_rmem:configs/methods/abl_random_memory.yaml:abl_random_memory:"
)

run_arm() {  # run_arm <size> <arm spec>
  local size="$1" spec="$2"
  IFS=: read -r arm cfg name extra <<< "$spec"
  for seed in $SEEDS; do
    for ds in $SPLITS; do
      local dir="$OUT/e$size/s$seed" ids=()
      if [ "$MODE" = smoke ]; then
        case "$ds" in
          math_heldout_1000) ds=math500 ;; game24_heldout) ds=game24 ;; compmath_heldout) ds=aime2024 ;;
          olympiad_heldout) ids=(--ids results/final/smoke/manifests/olympiad_smoke.json) ;;
          countdown_heldout) ids=(--ids results/final/smoke/manifests/countdown_smoke.json) ;;
        esac
        ids+=(--limit 4)
      fi
      if ls "$dir"/*_"${name}_${ds}"/summary.json > /dev/null 2>&1; then echo "skip e$size $arm $ds s$seed"; continue; fi
      echo "$(date -Is) start e$size $arm $ds s$seed"
      # shellcheck disable=SC2086
      $PY scripts/run_baseline.py --method "$cfg" --dataset "$ds" --seed "$seed" \
          --executor-model "Qwen/Qwen3-${size}B-AWQ" --results-dir "$dir" --concurrency "$CONC" "${ids[@]}" $extra \
          > "$LOGS/e${size}_${arm}_${ds}_s${seed}.log" 2>&1
      local rc=$?
      echo "$(date -Is) end e$size $arm $ds s$seed exit=$rc $(tail -2 "$LOGS/e${size}_${arm}_${ds}_s${seed}.log" | head -1 | cut -c1-120)"
    done
  done
}

block() {  # block <size> <arms...>
  local size="$1"; shift
  if [ -n "${EXEC_URL:-}" ]; then
    for i in $(seq 1 180); do curl -sf "$EXEC_URL/models" | grep -q "Qwen3-${size}B-AWQ" && break; sleep 10; done
    curl -sf "$EXEC_URL/models" | grep -q "Qwen3-${size}B-AWQ" || { echo "no Qwen3-${size}B-AWQ at $EXEC_URL"; exit 1; }
    echo "using Qwen3-${size}B-AWQ at $EXEC_URL"
  else
    CFG="configs/executor_server_e${size}_eval.yaml" scripts/rl/switch_executor.sh "$size" || exit 1
  fi
  for spec in "$@"; do run_arm "$size" "$spec" & sleep 20; done
  wait
}

if [ "$BLOCK" = e8 ] || [ "$BLOCK" = all ]; then block 8 "${ARMS_COMMON[@]}" "${ARMS_MEMORY[@]}"; fi
if [ "$BLOCK" = e14 ] || [ "$BLOCK" = all ]; then block 14 "${ARMS_COMMON[@]}"; fi
echo "$(date -Is) phase 1 done ($BLOCK, $MODE)"
