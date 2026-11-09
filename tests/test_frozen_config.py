import pytest
import yaml

from egpc.utils.config import apply_frozen_actions


def write(tmp_path, d):
    p = tmp_path / "frozen.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


FROZEN = {"_version": "t1", "actions": {"answer_mode": "soft"}, "budget": {"enabled_actions": ["CONTINUE", "ANSWER"]}}


def test_frozen_merge_adds_locked_settings(tmp_path, monkeypatch):
    import egpc.utils.config as cfg
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    m = apply_frozen_actions({"policy": "jev", "budget": {"max_completion_tokens": 6144}}, write(tmp_path, FROZEN))
    assert m["actions"]["answer_mode"] == "soft" and m["budget"]["enabled_actions"] == ["CONTINUE", "ANSWER"]
    assert m["budget"]["max_completion_tokens"] == 6144 and m["frozen_actions"]["version"] == "t1"


def test_frozen_merge_rejects_drift(tmp_path, monkeypatch):
    import egpc.utils.config as cfg
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="answer_mode"):
        apply_frozen_actions({"actions": {"answer_mode": "forced"}}, write(tmp_path, FROZEN))
