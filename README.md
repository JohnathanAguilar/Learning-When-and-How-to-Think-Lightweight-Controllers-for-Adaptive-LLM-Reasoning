# Experience-Guided System One Control for Adaptive Parallel LLM Reasoning

## Quickstart: B0a (native sequential CoT)

Qwen3-8B (AWQ) with thinking mode enabled reasons on its own; no external control.

```bash
# 1. Main environment (client + evaluation)
source /venv/main/bin/activate
uv pip install -e '.[dev]'
pytest

# 2. Executor server in its own venv (keeps the main torch untouched)
scripts/setup_vllm_env.sh                 # one time
scripts/serve_vllm.sh                     # serves on 127.0.0.1:8000; run in another shell / background

# 3. Run the baseline (default 50 GSM8K test questions)
python scripts/run_baseline.py --method configs/methods/b0a_native_cot.yaml --limit 50
```

Each run writes `results/runs/<timestamp>_b0a_native_cot/` with `predictions.jsonl` (per-question answer,
reasoning trace, tokens, latency, truncation), `summary.json` and `config.json`.
Set `gpu_hourly_usd` in `configs/base.yaml` to get a GPU cost estimate.

## Jev feasibility check

Calls the hosted Jev (TypeSafe System One) API on partial reasoning states built from GSM8K **train**
only and writes `results/runs/<timestamp>_jev_feasibility/{report.json,calls.jsonl}`.

```bash
cp .env.example .env            # then set JEV_API_KEY (never commit .env)
python scripts/check_jev_access.py --n 10            # states from train reference solutions
python scripts/check_jev_access.py --states qwen     # states from Qwen continuations (needs vLLM)
```

Model is pinned in `configs/jev.yaml` (`jev-1.14.0`). Latest result and findings: `notes/week_checkpoints.md`.

## RL controller (revised direction, 2026-11-27)

`revised_grpo_adaptive_reasoning_direction.md`: replace Jev with Qwen3-1.7B (thinking off, LoRA) trained by
multi-turn GRPO. Executor, frozen v2 actions, budgets, masks and answer selector are unchanged. The memory arms
(old B3 / M) are archived as a negative ablation. The new IDs live in `configs/methods/rl/` (`rl_` prefix, since the
doc's B3 / M are not the old memory B3 / M).

```bash
uv pip install -e '.[dev,rl]'                                   # main env: + torch / transformers / peft
scripts/serve_vllm.sh                                           # gpu_memory_utilization 0.55: controller shares the GPU
python scripts/rl/make_rl_splits.py                             # write-once train / cal / fresh held-out manifests
python scripts/rl/audit_interventions.py memory                 # P1: B2 v2 decision audit (memory_v1)
python scripts/rl/paired_trials.py --per-dataset 30 --rollouts 4   # P1: paired CONTINUE/BRANCH/BACKTRACK rollouts (Jev)
scripts/rl/run_dev_suite.sh configs/methods/rl/rl_b4_prompted.yaml dev   # B4 prompted controller on the dev sets
python scripts/rl/train_linucb.py --per-dataset 150             # B3 LinUCB; eval: run_dev_suite.sh rl_b3_linucb.yaml dev --set controller.state=<npz>
python scripts/rl/train_grpo.py --mode multi                    # M (multi-turn GRPO); --mode single = B6
python scripts/rl/make_rl_splits_xl.py                          # larger write-once pools: math_rl_train_xl 2,400 + game24_rl_train_xl 612
CUDA_VISIBLE_DEVICES=1 python scripts/rl/train_grpo.py --mode multi --train-config configs/rl_train_v2.yaml   # v2: G=8, dynamic sampling, W&B
# Phase III (CS269 plan §5): E8-C17 recipe pilots -> freeze -> 3x3 grid, best+last to private HF repos
nohup scripts/rl/run_phase3.sh all > results/logs/phase3/queue.log 2>&1 &
scripts/rl/switch_executor.sh 14                                   # vLLM executor on GPU 0 -> Qwen3-14B-AWQ
python scripts/rl/upload_hf.py results/rl/<run_id>                  # retry an HF upload
scripts/rl/run_dev_suite.sh configs/methods/rl/rl_m_grpo_multi.yaml m --set controller.adapter=results/rl/<run>/adapter_final
python scripts/rl/compare_rl.py --spec <spec.json> --ref "B4 prompted" --out <md> --plot <png>
```

| Module | Role |
|---|---|
| `src/egpc/rl/prompt.py` | controller prompt (Jev's view + status lines); fixed action digits 1–5, checkpoint letters A–H |
| `src/egpc/rl/policy.py` | `HFController` (Qwen3 + LoRA), masked single-token action / checkpoint heads, `AsyncBatchScorer`, `LearnedPolicy` |
| `src/egpc/rl/reward.py` | `R = 1[correct] − λ·C/B` (C = executor completion tokens incl. selector); `gated` variant |
| `src/egpc/rl/rollout.py` | G episodes per question through `run_stepwise` |
| `src/egpc/rl/grpo.py` | group advantages, documented clipped multi-turn objective, exact masked KL |
| `src/egpc/rl/trainer.py` | multi-turn (M) and single-intervention (B6) loops, metrics |
| `src/egpc/rl/bandit.py` | LinUCB (matched Meta-Reasoner-inspired baseline) |
| `configs/actions_frozen_ckpt.yaml` | v2 + controller-chosen BACKTRACK/BRANCH checkpoints (`use_frozen_actions: ckpt`) |
| `configs/rl_train.yaml` | GRPO / LinUCB hyperparameters |
| `configs/rl_train_v2.yaml` | v2 run: larger pool, G=8, dynamic sampling, W&B (`wandb:` block; key `WANDB_API_KEY` in `.env`) |
| `configs/rl_train_phase3.yaml` | Phase III: fixed 1,100 IDs, no dynamic sampling, eval every 5 incl. iter 0 + final, predeclared selection, HF upload |
| `scripts/rl/phase3_pilots.py` | T0/T1/T3/T4 pilot definitions, write-once freeze rule, `decide` -> `results/rl/pilots/freeze.json` |
| `src/egpc/rl/hf_upload.py` | one private HF repo per run: `best/`, `last/` (+ optimizer), logs, model card |
| `src/egpc/rl/tracking.py` | W&B tracker (metrics, histograms, evals, adapter / log artifacts); no-op when disabled |

Splits (`scripts/rl/make_rl_splits.py`): `math_rl_train` 800 / `math_rl_cal` 100 (MATH train minus dev),
`game24_rl_train` 300 / `game24_rl_cal` 50 (24.csv rows outside dev/test/held-out), and fresh held-out tests
`math_heldout` 500 (MATH test minus MATH-500) and `game24_heldout` 100 (rows 1100–1199, harder than 900–999).
GPQA Diamond / MATH-500 / Game24 900–999 stay as SEEN secondary sets.

## Project Structure

```
CS269/
├── experience_guided_parallel_cot_5_week_plan.md   # research plan
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env.example                      # Jev API key, executor endpoint
├── configs/                          # §3.1 baseline matrix + ablations
│   │                                 # (executor.yaml: enable_thinking default)
│   ├── base.yaml
│   ├── executor.yaml
│   ├── jev.yaml
│   ├── retrieval.yaml
│   └── methods/
│       ├── b0a_native_cot.yaml         # thinking enabled
│       ├── b0b_prompted_cot.yaml       # thinking disabled, step-by-step prompt
│       ├── stepwise_fixed_policy.yaml  # fixed action policy, no Jev
│       ├── b1_fixed_parallel.yaml
│       ├── b2_jev_adaptive.yaml
│       ├── b3_jev_question_memory.yaml
│       ├── m_jev_state_memory.yaml
│       ├── a1_state_memory_no_branch.yaml
│       ├── abl_random_memory.yaml
│       └── abl_llm_router.yaml
├── prompts/                          # §2.2 action prompts, §2.4 branching/verifier
│   ├── actions/                      # Jev intervention prompts (plan §2.2)
│   │   ├── continue.txt
│   │   ├── verify.txt
│   │   ├── backtrack.txt             # Stage B: steer-mode note after a rollback
│   │   ├── branch.txt
│   │   └── answer.txt
│   ├── baselines/
│   │   └── standard_cot.txt
│   ├── branching/
│   │   ├── equation_based.txt
│   │   └── direct_arithmetic.txt
│   ├── verifier/
│   │   └── answer_selector.txt
│   └── llm_router/
│       └── router.txt
├── src/egpc/                         # main package
│   ├── __init__.py
│   ├── state.py                      # reasoning state object
│   ├── actions.py                    # CONTINUE/VERIFY/BACKTRACK/BRANCH/ANSWER
│   ├── budget.py                     # token/op budgets, guardrails
│   ├── executor/
│   │   ├── __init__.py
│   │   ├── llm_client.py             # frozen executor (vLLM)
│   │   ├── step_executor.py          # stepwise loop
│   │   └── branch_runner.py          # async 2-branch execution
│   ├── controller/
│   │   ├── __init__.py
│   │   ├── jev_client.py             # §2.2 choice/noul calls
│   │   ├── jev_controller.py
│   │   ├── fixed_policy.py           # stepwise no-Jev baseline
│   │   └── llm_router.py             # H4 stretch
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── schema.py                 # §2.3 transition record
│   │   ├── trajectory_builder.py
│   │   ├── branch_trials.py          # paired branch/continue rollouts
│   │   ├── embeddings.py
│   │   └── retrieval.py              # question vs state-aware indexes
│   ├── selection/
│   │   ├── __init__.py
│   │   ├── answer_extraction.py
│   │   └── verifier.py
│   ├── methods/
│   │   ├── __init__.py
│   │   ├── standard_cot.py
│   │   ├── fixed_parallel.py
│   │   └── adaptive.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── gsm8k.py
│   │   └── splits.py                 # train/val/test locking, leakage checks
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── cost_tracker.py
│   │   ├── stats.py                  # paired bootstrap CIs
│   │   └── plots.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py                 # base + executor + method YAML merge
│       ├── logging.py
│       ├── caching.py
│       └── seeding.py
├── scripts/                          # §4 weekly runnable entry points
│   ├── setup_vllm_env.sh             # creates /workspace/venvs/vllm for the executor server
│   ├── serve_vllm.sh                 # launches vLLM from configs/executor.yaml
│   ├── run_baseline.py               # sequential baselines (B0a implemented)
│   ├── check_jev_access.py
│   ├── smoke_test.py
│   ├── build_memory.py
│   ├── run_branch_trials.py
│   ├── build_index.py
│   ├── inspect_retrieval.py
│   ├── run_validation.py
│   ├── pilot_cost.py
│   ├── run_main_eval.py
│   ├── run_ablations.py
│   └── analyze_results.py
├── tests/
│   ├── __init__.py
│   ├── test_state.py
│   ├── test_actions.py
│   ├── test_answer_extraction.py
│   ├── test_retrieval.py
│   └── test_splits.py
├── data/
│   ├── raw/.gitkeep
│   ├── splits/.gitkeep
│   ├── memory/.gitkeep
│   └── indexes/.gitkeep
├── results/
│   ├── logs/.gitkeep
│   ├── runs/.gitkeep
│   ├── tables/.gitkeep
│   └── figures/.gitkeep
├── notebooks/.gitkeep
├── notes/                            # §8 reading notes, §6 risks
│   ├── reading_notes.md
│   └── week_checkpoints.md
└── paper/                            # §7 outline
    ├── main.tex
    ├── references.bib
    ├── sections/
    │   ├── introduction.tex
    │   ├── related_work.tex
    │   ├── method.tex
    │   ├── experimental_setup.tex
    │   ├── results.tex
    │   ├── limitations.tex
    │   └── conclusion.tex
    └── figures/.gitkeep
```
