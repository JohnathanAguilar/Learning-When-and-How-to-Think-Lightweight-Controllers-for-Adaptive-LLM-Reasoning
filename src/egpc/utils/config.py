"""Config loading: base.yaml + executor.yaml + a method YAML (method overrides executor)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"


def _load(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


FROZEN_ACTIONS = CONFIG_DIR / "actions_frozen.yaml"
# `use_frozen_actions` values -> frozen file. `ckpt` = v2 + controller-chosen BACKTRACK/BRANCH checkpoints.
FROZEN_VARIANTS = {True: FROZEN_ACTIONS, "v2": FROZEN_ACTIONS, "ckpt": CONFIG_DIR / "actions_frozen_ckpt.yaml"}


def _conflicts(frozen: dict, method: dict, prefix: str = "") -> list[str]:
    """Keys a method sets to a value different from the frozen config (drift)."""
    out = []
    for k, v in frozen.items():
        if k.startswith("_") or k not in method:
            continue
        if isinstance(v, dict) and isinstance(method[k], dict):
            out += _conflicts(v, method[k], f"{prefix}{k}.")
        elif method[k] != v:
            out.append(f"{prefix}{k}: frozen={v!r} method={method[k]!r}")
    return out


def apply_frozen_actions(method: dict[str, Any], frozen_path: Path = FROZEN_ACTIONS) -> dict[str, Any]:
    """Merge the frozen action implementation into a stepwise method; refuse silent drift."""
    frozen = _load(frozen_path)
    locked = {k: v for k, v in frozen.items() if not k.startswith("_")}
    bad = _conflicts(locked, method)
    if bad:
        raise ValueError("method config overrides frozen action settings:\n  " + "\n  ".join(bad))
    merged = deep_merge(locked, method)
    merged["frozen_actions"] = {"path": str(frozen_path.relative_to(ROOT)), "version": frozen.get("_version")}
    return merged


def load_config(method_path: str | Path) -> dict[str, Any]:
    """Return {"base": ..., "executor": ..., "method": ...} with method executor overrides applied.
    Methods with `use_frozen_actions: true` get configs/actions_frozen.yaml merged in (drift is an error)."""
    method = _load(Path(method_path))
    variant = method.get("use_frozen_actions")
    if variant:
        if variant not in FROZEN_VARIANTS:
            raise ValueError(f"use_frozen_actions must be one of {list(FROZEN_VARIANTS)}, got {variant!r}")
        method = apply_frozen_actions(method, FROZEN_VARIANTS[variant])
    base = _load(CONFIG_DIR / "base.yaml")
    executor = deep_merge(_load(CONFIG_DIR / "executor.yaml"), method.pop("executor", {}) or {})
    return {"base": base, "executor": executor, "method": method}


def load_env_file(path: str | Path | None = None) -> None:
    """Load KEY=VALUE lines from the repo .env into os.environ without overriding existing vars."""
    import os

    path = Path(path) if path else ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def load_yaml(name: str) -> dict[str, Any]:
    """Load configs/<name>."""
    return _load(CONFIG_DIR / name)
