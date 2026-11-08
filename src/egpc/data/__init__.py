"""Dataset registry: load problems for a dataset key from configs/base.yaml `datasets:`."""

from __future__ import annotations

from typing import Any

from egpc.data.gsm8k import Problem, load_gsm8k, select  # noqa: F401


def load_problems(dcfg: dict[str, Any], cache_dir: str = "data/raw") -> list[Problem]:
    kind = dcfg["kind"]
    if kind == "gsm8k":
        return load_gsm8k(dcfg["split"], dcfg.get("name", "openai/gsm8k"), dcfg.get("config", "main"), cache_dir)
    if kind == "math_train":
        from egpc.data.math_dataset import load_math_train
        return load_math_train(cache_dir=cache_dir)
    if kind == "math500":
        from egpc.data.math_dataset import load_math500
        return load_math500(cache_dir=cache_dir)
    raise ValueError(f"unknown dataset kind {kind!r}")
