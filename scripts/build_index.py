"""Build the B3 / M retrieval indexes from the experience memory (src/egpc/memory/retrieval.py).

  python scripts/build_index.py                      # memory + index_dir + encoder from configs/retrieval.yaml
  python scripts/build_index.py --memory data/memory/memory_v1.jsonl --out data/indexes/memory_v1_bge-small

Writes question.npy / question_ids.json (one vector per training problem), state.npy / state_ids.json (one per
decision record) and meta.json (encoder@revision, memory sha256, counts, key-text token lengths). Write-once.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from egpc.memory.embeddings import make_encoder
from egpc.memory.retrieval import MemoryIndex, load_retrieval_cfg
from egpc.utils.config import ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/retrieval.yaml")
    ap.add_argument("--memory", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_retrieval_cfg(args.config)
    memory = Path(args.memory or ROOT / cfg["memory"])
    out = Path(args.out or ROOT / cfg["index_dir"])
    if out.exists() and any(out.iterdir()):
        print(f"{out} exists; indexes are write-once — choose a new name", file=sys.stderr)
        return 1
    t0 = time.time()
    index = MemoryIndex.build(memory, make_encoder(cfg["encoder"]))
    index.meta["build_seconds"] = round(time.time() - t0, 1)
    index.save(out)
    print(f"wrote {out}:\n{json.dumps(index.meta, indent=1)}")
    over = index.meta["state_tokens"].get("n_over_limit", 0)
    if over:
        print(f"WARNING: {over} state texts exceed the encoder window and were truncated", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
