import json
from dataclasses import dataclass, field

import pytest

from egpc.data.gsm8k import select
from egpc.data.splits import SPLIT_DIR, largest_remainder, sample_ids, write_manifest


@dataclass(frozen=True)
class P:
    id: str
    meta: dict = field(default_factory=dict, compare=False, hash=False)


ITEMS = [P(f"train_{i:04d}", {"level": i % 5 + 1}) for i in range(500)]


def test_sampling_is_deterministic_and_respects_exclude():
    a = sample_ids(ITEMS, 50, seed=1)
    assert a == sample_ids(ITEMS, 50, seed=1) and a != sample_ids(ITEMS, 50, seed=2)
    b = sample_ids(ITEMS, 50, seed=1, exclude=set(a))
    assert not set(a) & set(b)


def test_largest_remainder_and_stratified_quotas():
    q = largest_remainder({"a": 134, "b": 128, "c": 105, "d": 90, "e": 43}, 150)
    assert sum(q.values()) == 150 and q["a"] == 40
    quotas = largest_remainder({lv: 1 for lv in range(1, 6)}, 50)
    ids = sample_ids(ITEMS, 50, seed=0, stratum=lambda p: p.meta["level"], quotas=quotas)
    levels = [int(i.split("_")[1]) % 5 + 1 for i in ids]
    assert all(levels.count(lv) == 10 for lv in range(1, 6))


def test_manifest_is_immutable(tmp_path):
    write_manifest("x", dataset="d", split="train", seed=0, ids=["a", "b"], directory=tmp_path)
    assert json.loads((tmp_path / "x.json").read_text())["n"] == 2
    with pytest.raises(FileExistsError):
        write_manifest("x", dataset="d", split="train", seed=0, ids=["c"], directory=tmp_path)
    with pytest.raises(ValueError):
        write_manifest("y", dataset="d", split="train", seed=0, ids=["a", "a"], directory=tmp_path)


def test_select_by_ids():
    assert [p.id for p in select(ITEMS, None, ids=["train_0003", "train_0001"])] == ["train_0003", "train_0001"]
    with pytest.raises(KeyError):
        select(ITEMS, None, ids=["missing"])


@pytest.mark.parametrize("name", ["gsm8k_dev", "math_dev"])
def test_committed_dev_manifests_contain_no_test_ids(name):
    path = SPLIT_DIR / f"{name}.json"
    if not path.exists():
        pytest.skip("manifest not generated yet")
    m = json.loads(path.read_text())
    assert m["split"] == "train" and m["n"] == len(set(m["ids"])) == 150
    assert not any("test" in i for i in m["ids"])


@pytest.mark.parametrize("dev,test", [("gpqa_dev", "gpqa_diamond_seen"), ("game24_dev", "game24_test"),
                                      ("math_dev", "math500_seen")])
def test_dev_and_test_manifests_disjoint(dev, test):
    d, t = SPLIT_DIR / f"{dev}.json", SPLIT_DIR / f"{test}.json"
    if not (d.exists() and t.exists()):
        pytest.skip("manifest not generated")
    assert not set(json.loads(d.read_text())["ids"]) & set(json.loads(t.read_text())["ids"])
