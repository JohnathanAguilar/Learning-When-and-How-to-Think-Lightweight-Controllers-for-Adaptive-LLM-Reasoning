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


def load_config(method_path: str | Path) -> dict[str, Any]:
    """Return {"base": ..., "executor": ..., "method": ...} with method executor overrides applied."""
    method = _load(Path(method_path))
    base = _load(CONFIG_DIR / "base.yaml")
    executor = deep_merge(_load(CONFIG_DIR / "executor.yaml"), method.pop("executor", {}) or {})
    return {"base": base, "executor": executor, "method": method}
