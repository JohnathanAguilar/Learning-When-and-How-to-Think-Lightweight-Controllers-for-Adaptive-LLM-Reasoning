"""Upload a finished GRPO run's best and last adapters to a private Hugging Face repo (one repo per run).

Repo layout (`<namespace>/<run_id>`):
    best/   adapter selected on calibration by the predeclared rule (trainer.select_best), + iteration.txt
    last/   adapter_final (+ optimizer.pt, iteration.txt)
    config.json, selection.json, metrics.jsonl, eval.jsonl, eval_predictions.jsonl, README.md (model card)
The token comes from HF_TOKEN (repo .env, loaded by setup_env). `api` is injectable for tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

LOG_FILES = ("config.json", "selection.json", "metrics.jsonl", "eval.jsonl", "eval_predictions.jsonl")


def model_card(run_id: str, run_cfg: dict[str, Any], sel: dict[str, Any], wandb_url: str | None) -> str:
    train = run_cfg.get("train", {})
    ex = run_cfg.get("executor", {})
    best, init = sel.get("best") or {}, sel.get("initial") or {}
    last = next((e for e in sel.get("evals", []) if e["iter"] == sel.get("last_iter")), {})

    def row(name, e):
        if not e:
            return f"| {name} | — | — | — |"
        return (f"| {name} (iter {e['iter']}) | {e['domain_mean_accuracy']:.4f} | {e['accuracy']:.4f} | "
                f"{e['tokens_mean']:.0f} |")

    return f"""---
library_name: peft
base_model: {train.get('controller', {}).get('model')}
tags: [grpo, lora, reasoning-controller, cs269]
---
# {run_id}

Multi-turn GRPO LoRA controller (CS269 adaptive reasoning, Phase III).

- Controller: `{train.get('controller', {}).get('model')}` (LoRA r{train.get('controller', {}).get('lora', {}).get('r')}, thinking off)
- Frozen executor: `{ex.get('model')}`
- Training sets: {train.get('train_datasets')} ; calibration: {train.get('cal_datasets')}
- G={train.get('G')}, questions/iter={train.get('questions_per_iter')}, iterations run={sel.get('last_iter')},
  reward={train.get('reward')}, temperature={train.get('temperature')}, seed={train.get('seed')}
- Recipe: {train.get('recipe', 'n/a')}
- W&B: {wandb_url or 'n/a'}

`best/` is selected on calibration only: {sel.get('rule')}. `last/` is the final adapter (secondary).

| Checkpoint | Cal domain-mean acc | Cal acc | Cal tokens/q |
|---|---:|---:|---:|
{row('initial / prompted', init)}
{row('best', best)}
{row('last', last)}

Load: `PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), "<repo>", subfolder="best")`.
"""


def upload_run(out_dir: Path, run_id: str, *, namespace: str | None = None, private: bool = True,
               wandb_url: str | None = None, api: Any = None) -> str:
    """Create `<namespace>/<run_id>` (private) and upload best/, last/ and the logs. Returns the repo URL."""
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
    namespace = namespace or api.whoami()["name"]
    repo_id = f"{namespace}/{run_id}"
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    out_dir = Path(out_dir)
    run_cfg = json.loads((out_dir / "config.json").read_text()) if (out_dir / "config.json").exists() else {}
    sel = json.loads((out_dir / "selection.json").read_text()) if (out_dir / "selection.json").exists() else {}
    for sub, folder in (("best", "adapter_best"), ("last", "adapter_final")):
        if (out_dir / folder).is_dir():
            api.upload_folder(repo_id=repo_id, folder_path=str(out_dir / folder), path_in_repo=sub,
                              commit_message=f"{sub} adapter")
    for name in LOG_FILES:
        if (out_dir / name).exists():
            api.upload_file(repo_id=repo_id, path_or_fileobj=str(out_dir / name), path_in_repo=name,
                            commit_message=f"add {name}")
    api.upload_file(repo_id=repo_id, path_or_fileobj=model_card(run_id, run_cfg, sel, wandb_url).encode(),
                    path_in_repo="README.md", commit_message="model card")
    return f"https://huggingface.co/{repo_id}"
