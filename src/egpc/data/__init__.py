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
    if kind == "math_test":
        from egpc.data.math_dataset import load_math_test_heldout
        return load_math_test_heldout(cache_dir=cache_dir)
    if kind == "math500":
        from egpc.data.math_dataset import load_math500
        return load_math500(cache_dir=cache_dir)
    if kind == "aime2024":
        from egpc.data.benchmarks import load_aime2024
        return load_aime2024(cache_dir=cache_dir)
    if kind == "game24":
        from egpc.data.benchmarks import load_game24
        return load_game24()
    if kind == "gpqa_dev":
        from egpc.data.benchmarks import load_gpqa_main_dev
        return load_gpqa_main_dev(cache_dir=cache_dir)
    if kind == "gpqa_memory":
        from egpc.data.benchmarks import load_gpqa_memory_pool
        return load_gpqa_memory_pool(cache_dir=cache_dir)
    if kind == "gpqa_diamond":
        from egpc.data.benchmarks import load_gpqa_diamond
        return load_gpqa_diamond(cache_dir=cache_dir)
    if kind == "compmath":
        from egpc.data.benchmarks import load_compmath
        return load_compmath(cache_dir=cache_dir)
    if kind == "olympiadbench":
        from egpc.data.benchmarks import load_olympiadbench
        return load_olympiadbench(cache_dir=cache_dir)
    if kind == "countdown":
        from egpc.data.benchmarks import load_countdown
        return load_countdown(cache_dir=cache_dir)
    raise ValueError(f"unknown dataset kind {kind!r}")
