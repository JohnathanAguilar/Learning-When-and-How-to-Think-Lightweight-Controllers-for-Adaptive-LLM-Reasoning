"""(Re)upload finished GRPO runs to private Hugging Face repos (one per run: best/, last/, logs, model card).

  python scripts/rl/upload_hf.py results/rl/rl_e8_c17_recipe_v2_trainseed01 [more run dirs ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import setup_env  # noqa: E402

from egpc.rl.hf_upload import upload_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--namespace", default=None, help="default: the token's user")
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()
    setup_env()
    for d in map(Path, args.run_dirs):
        if not (d / "adapter_final").is_dir():
            print(f"skip {d}: no adapter_final (run not finished)")
            continue
        cfg = json.loads((d / "config.json").read_text())
        url = upload_run(d, cfg.get("run_id") or d.name, namespace=args.namespace, private=not args.public)
        print(d.name, "->", url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
