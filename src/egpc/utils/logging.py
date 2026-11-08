"""Run directories and JSONL/JSON writers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from egpc.utils.config import ROOT


def make_run_dir(results_dir: str, run_name: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = ROOT / results_dir / f"{stamp}_{run_name}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, obj: Any) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
