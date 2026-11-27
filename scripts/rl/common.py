"""Shared helpers for scripts/rl/*: dataset items with graders, executor client, overrides."""

from __future__ import annotations

import os
import random
from typing import Any

import yaml

from egpc.data import load_problems, select
from egpc.data.splits import load_manifest
from egpc.selection.math_grader import grader_for
from egpc.utils.config import CONFIG_DIR, ROOT, _load, load_env_file


def setup_env() -> None:
    load_env_file()
    os.environ.setdefault("HF_HOME", "/root/.hf_home")


def load_items(keys: list[str], limit_per_key: int | None = None, seed: int = 0) -> list[tuple[Any, Any]]:
    """[(problem, grader)] for base.yaml dataset keys; `limit_per_key` takes a seeded random subset of each."""
    base = _load(CONFIG_DIR / "base.yaml")
    out = []
    for k in keys:
        d = base["datasets"][k]
        man = load_manifest(d["ids"])
        if man["split"] != d["split"]:
            raise ValueError(f"{k}: manifest split {man['split']} != {d['split']}")
        probs = select(load_problems(d, base["cache_dir"]), None, "first", 0, ids=man["ids"])
        if limit_per_key is not None and limit_per_key < len(probs):
            probs = sorted(random.Random(seed).sample(probs, limit_per_key), key=lambda p: p.id)
        g = grader_for(d["kind"])
        out += [(p, g) for p in probs]
    return out


def apply_override(cfg: dict, kv: str) -> None:
    key, _, value = kv.partition("=")
    *path, last = key.split(".")
    node = cfg
    for k in path:
        node = node.setdefault(k, {})
    node[last] = yaml.safe_load(value)


async def executor_client(ex_cfg: dict[str, Any]):
    from egpc.executor.llm_client import ExecutorClient

    client = ExecutorClient(ex_cfg)
    info = await client.server_info()
    if ex_cfg["model"] not in info["models"]:
        raise SystemExit(f"Executor serves {info['models']}, config expects {ex_cfg['model']}")
    return client, info


__all__ = ["ROOT", "setup_env", "load_items", "apply_override", "executor_client"]
