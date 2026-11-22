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
