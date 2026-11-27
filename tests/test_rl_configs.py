"""RL method configs are matched to B2 v2 except for the controller; manifests are disjoint."""

import json
from pathlib import Path

import pytest

from egpc.utils.config import ROOT, load_config

RL = sorted((ROOT / "configs/methods/rl").glob("*.yaml"))
ALLOWED = {"name", "policy", "description", "controller", "ablate_actions", "frozen_actions", "use_frozen_actions"}


def strip(m):
    return {k: v for k, v in m.items() if k not in ALLOWED}


@pytest.mark.parametrize("path", RL, ids=lambda p: p.stem)
def test_rl_configs_match_b2_v2_except_controller(path):
    b2 = load_config(ROOT / "configs/methods/b2_jev_adaptive.yaml")
    cfg = load_config(path)
    assert cfg["executor"] == b2["executor"]
    mine, ref = strip(cfg["method"]), strip(b2["method"])
    if path.stem == "rl_m_ckpt":                         # only the two checkpoint keys differ
        assert mine["actions"].pop("backtrack_mode") == "policy" and mine["actions"].pop("branch_point") == "policy"
        ref["actions"].pop("backtrack_mode")
    assert mine == ref


def test_ckpt_frozen_file_equals_v2_plus_checkpoint_keys():
    import yaml

    v2 = yaml.safe_load((ROOT / "configs/actions_frozen.yaml").read_text())
    ck = yaml.safe_load((ROOT / "configs/actions_frozen_ckpt.yaml").read_text())
    for d in (v2, ck):
        d.pop("_version")
    assert ck["actions"].pop("branch_point") == "policy" and ck["actions"].pop("backtrack_mode") == "policy"
    v2["actions"].pop("backtrack_mode")
    assert ck == v2


def test_unknown_frozen_variant_rejected(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("name: x\nmethod: stepwise\npolicy: learned\nuse_frozen_actions: v9\n")
    with pytest.raises(ValueError, match="use_frozen_actions"):
        load_config(p)


def test_rl_manifests_disjoint_by_id():
    names = ["math_rl_train", "math_rl_cal", "math_heldout", "game24_rl_train", "game24_rl_cal", "game24_heldout",
             "math_dev", "math_dev2", "game24_dev", "game24_test", "math500_seen"]
    ids = {n: set(json.loads((ROOT / f"data/splits/{n}.json").read_text())["ids"]) for n in names}
    for a in names:
        for b in names:
            if a < b:
                assert not ids[a] & ids[b], (a, b)
    assert len(ids["math_rl_train"]) == 800 and len(ids["game24_heldout"]) == 100
