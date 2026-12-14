"""Weights & Biases tracking for controller training (optional; a no-op when disabled or unavailable).

Everything that goes to the local JSONL logs (metrics.jsonl, eval.jsonl, rollouts.jsonl) is mirrored here:
- per-iteration metrics (nested dicts flattened to `a/b/c`; the per-epoch update stats as `update/e<k>/...`),
- per-iteration histograms of episode reward / cost / decisions and the per-question group correctness,
- greedy calibration evals under `eval/...` (same step as the iteration that produced the adapter),
- adapters as versioned model artifacts (`adapter_iterNNNN`, `adapter_final`) and the run directory's logs as a
  dataset artifact at the end.
The API key comes from WANDB_API_KEY (repo .env, loaded by setup_env). Config block (configs/rl_train*.yaml):

    wandb: {enabled: true, project: cs260-grpo-controller, entity: null, mode: online, tags: [], log_adapters: eval}

`log_adapters`: "all" (every save), "eval" (only adapters that were evaluated, plus final) or "final".
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def flatten(d: dict[str, Any], prefix: str = "", sep: str = "/") -> dict[str, Any]:
    """Nested dicts -> flat `a/b` keys; lists of dicts (per-epoch update stats) -> `name/e<i>/key`; numbers and
    strings kept; other lists dropped (they go to histograms or the JSONL logs instead)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key, sep))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            for i, x in enumerate(v):
                out.update(flatten(x, f"{key}{sep}e{i}", sep))
        elif isinstance(v, bool):
            out[key] = int(v)
        elif isinstance(v, (int, float, str)) or v is None:
            out[key] = v
    return out


class Tracker:
    """Thin wrapper; every method is safe to call when tracking is off."""

    def __init__(self, run: Any = None, cfg: dict[str, Any] | None = None):
        self.run = run
        self.cfg = cfg or {}
        self._wandb = None
        if run is not None:
            import wandb

            self._wandb = wandb

    @property
    def enabled(self) -> bool:
        return self.run is not None

    @property
    def url(self) -> str | None:
        return getattr(self.run, "url", None) if self.enabled else None

    @classmethod
    def start(cls, cfg: dict[str, Any] | None, *, name: str, out_dir: Path, config: dict[str, Any],
              tags: list[str] | None = None) -> "Tracker":
        cfg = dict(cfg or {})
        if not cfg.get("enabled", False) or os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true"):
            return cls()
        try:
            import wandb
        except ImportError:
            print("wandb not installed: tracking disabled", flush=True)
            return cls()
        if cfg.get("mode", "online") == "online" and not os.environ.get("WANDB_API_KEY"):
            print("WANDB_API_KEY not set: tracking disabled", flush=True)
            return cls()
        run = wandb.init(project=cfg.get("project", "cs260-grpo-controller"), entity=cfg.get("entity"),
                         name=name, dir=str(out_dir), config=config, mode=cfg.get("mode", "online"),
                         tags=[*(cfg.get("tags") or []), *(tags or [])], group=cfg.get("group"),
                         job_type=cfg.get("job_type", "train"))
        run.define_metric("iter")
        run.define_metric("*", step_metric="iter")
        print(f"wandb run: {run.url}", flush=True)
        return cls(run, cfg)

    # ---------------------------------------------------------------- logging
    def log(self, rec: dict[str, Any], *, prefix: str = "", step: int | None = None) -> None:
        if not self.enabled:
            return
        flat = flatten(rec, prefix)
        if step is not None:
            flat["iter"] = step
        self.run.log(flat)

    def log_groups(self, groups: list[list[Any]], *, step: int, prefix: str = "rollout") -> None:
        """Histograms over the episodes / groups of one iteration (Episode objects from egpc.rl.rollout)."""
        if not self.enabled:
            return
        wb = self._wandb
        eps = [e for g in groups for e in g]
        if not eps:
            return
        self.run.log({
            "iter": step,
            f"{prefix}/hist/reward": wb.Histogram([e.reward for e in eps]),
            f"{prefix}/hist/cost": wb.Histogram([e.cost for e in eps]),
            f"{prefix}/hist/scored_decisions": wb.Histogram([len(e.decisions) for e in eps]),
            f"{prefix}/hist/group_correct_frac": wb.Histogram([sum(e.correct for e in g) / len(g) for g in groups if g]),
        })

    def log_artifact(self, path: Path, *, name: str, type_: str, aliases: list[str] | None = None,
                     metadata: dict[str, Any] | None = None) -> None:
        if not self.enabled or not Path(path).exists():
            return
        art = self._wandb.Artifact(name, type=type_, metadata=metadata or {})
        if Path(path).is_dir():
            art.add_dir(str(path))
        else:
            art.add_file(str(path))
        self.run.log_artifact(art, aliases=aliases or [])

    def log_adapter(self, path: Path, *, iteration: int | None, evaluated: bool = False, final: bool = False,
                    metadata: dict[str, Any] | None = None) -> None:
        policy = self.cfg.get("log_adapters", "eval")
        if not (final or policy == "all" or (policy == "eval" and evaluated)):
            return
        aliases = ["final", "latest"] if final else [f"iter{iteration}"]
        self.log_artifact(path, name=f"adapter-{self.run.id}" if self.enabled else "adapter", type_="model",
                          aliases=aliases, metadata={"iteration": iteration, **(metadata or {})})

    def summary(self, **kv: Any) -> None:
        if self.enabled:
            for k, v in kv.items():
                self.run.summary[k] = v

    def finish(self, out_dir: Path | None = None) -> None:
        if not self.enabled:
            return
        if out_dir is not None:
            art = self._wandb.Artifact(f"run-logs-{self.run.id}", type="run-logs")
            for f in ("config.json", "metrics.jsonl", "eval.jsonl", "rollouts.jsonl", "selection.json",
                      "eval_predictions.jsonl"):
                if (Path(out_dir) / f).exists():
                    art.add_file(str(Path(out_dir) / f))
            self.run.log_artifact(art)
        self.run.finish()


__all__ = ["Tracker", "flatten"]
