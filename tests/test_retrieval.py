"""Retrieval indexes for B3 / M / random (offline, FakeEncoder)."""

import json

import pytest

from egpc.memory.embeddings import FakeEncoder
from egpc.memory.retrieval import (MemoryIndex, RetrievalIndexError, Retriever, domain_for, render_card,
                                   render_record)
from egpc.memory.schema import MemoryRecord
from egpc.memory.trajectory_builder import query_from_state, record_state_text, transitions_from_prediction
from egpc.state import ReasoningPath, ReasoningState, Step
from tests.test_memory_pipeline import on_policy_record

CFG = {"k": 2, "max_chars_per_memory": 300, "state_weights": {"question": 0.5, "state": 0.5},
       "one_per_problem": True, "random_seed": 1}
TOPICS = {"math": ["triangle area geometry", "prime factor divisor", "probability dice coin"],
          "game24": ["numbers 3 3 8 8", "numbers 1 5 5 5"]}


def mem(pid, domain, q, j, action, trace, solved=True):
    return MemoryRecord(record_id=f"{pid}/p0/d{j}/s{j + 1}", state_id=f"{pid}/p0/d{j}/s{j + 1}", problem_id=pid,
                        domain=domain, problem_text=q, question_key_text=q, decision_index=j, n_steps=j + 1,
                        recent_trace=trace, previous_actions=["CONTINUE"] * (j + 1), action_taken=action,
                        remaining_budget_tokens=3000 - 500 * j, max_path_tokens=4096,
                        downstream_final_answer_correct=solved, downstream_path_correct=solved,
                        final_pred="SECRET_ANSWER_42", path_pred="SECRET_ANSWER_42", tokens_from_state=900 - 100 * j)


@pytest.fixture()
def memory_file(tmp_path):
    recs = []
    for d, topics in TOPICS.items():
        for t, topic in enumerate(topics):
            pid = f"{d}_{t}"
            q = f"Solve this {topic} problem"
            recs += [mem(pid, d, q, 0, "CONTINUE", f"[Step 1] start {topic}"),
                     mem(pid, d, q, 1, "BRANCH" if t else "BACKTRACK", f"[Step 2] stuck on {topic} computing",
                         solved=t % 2 == 0)]
    recs[1].counterfactual_trials = [{"action": "CONTINUE", "rollout": 0, "correct": True, "tokens_from_state": 610},
                                     {"action": "BRANCH", "rollout": 0, "correct": False, "tokens_from_state": 900}]
    recs[1].action_target_step = 1
    p = tmp_path / "memory.jsonl"
    p.write_text("".join(r.to_json() + "\n" for r in recs))
    return p


def built(memory_file, tmp_path):
    ix = MemoryIndex.build(memory_file, FakeEncoder())
    ix.save(tmp_path / "idx")
    return MemoryIndex.load(tmp_path / "idx", memory_file, encoder_id=FakeEncoder().id)


def test_build_save_load_roundtrip_and_write_once(memory_file, tmp_path):
    ix = built(memory_file, tmp_path)
    assert ix.meta["n_problems"] == 5 and ix.meta["n_states"] == 10 and ix.meta["dim"] == 64
    assert ix.meta["by_domain"]["game24"] == {"problems": 2, "states": 4}
    with pytest.raises(FileExistsError):
        ix.save(tmp_path / "idx")
    with pytest.raises(RetrievalIndexError, match="encoder"):
        MemoryIndex.load(tmp_path / "idx", memory_file, encoder_id="other")
    memory_file.write_text(memory_file.read_text() + memory_file.read_text().splitlines()[0] + "\n")
    with pytest.raises(RetrievalIndexError, match="sha256"):
        MemoryIndex.load(tmp_path / "idx", memory_file)


def test_question_mode_ranks_similar_problem_same_domain(memory_file, tmp_path):
    r = Retriever(built(memory_file, tmp_path), FakeEncoder(), "question", CFG)
    hits = r.retrieve({"question": "Solve this prime factor divisor problem", "state": ""}, "math")
    assert [h.id for h in hits] == ["math_1", hits[1].id] and len(hits) == 2
    assert all(h.problem_id.startswith("math_") for h in hits)
    assert "Controller actions: CONTINUE×1, BRANCH@s2" in hits[0].text
    hits = r.retrieve({"question": "Solve this prime factor divisor problem", "state": ""}, "math",
                      exclude_problem_ids={"math_1"})
    assert "math_1" not in [h.id for h in hits]


def test_state_mode_one_per_problem_and_uses_trace(memory_file, tmp_path):
    ix = built(memory_file, tmp_path)
    r = Retriever(ix, FakeEncoder(), "state", {**CFG, "k": 3})
    q = {"question": "Solve this triangle area geometry problem",
         "state": record_state_text(ix.records["math_0/p0/d1/s2"])}
    hits = r.retrieve(q, "math")
    assert hits[0].id == "math_0/p0/d1/s2"
    assert len({h.problem_id for h in hits}) == len(hits) == 3
    assert "Paired trials from this state: CONTINUE correct 610 tok | BRANCH wrong 900 tok" in hits[0].text
    assert "BACKTRACK" in hits[0].text


def test_random_mode_seeded_same_domain(memory_file, tmp_path):
    r = Retriever(built(memory_file, tmp_path), FakeEncoder(), "random", CFG)
    q = {"question": "anything", "state": "x"}
    a, b = r.retrieve(q, "game24"), r.retrieve(q, "game24")
    assert [h.id for h in a] == [h.id for h in b] and all(h.problem_id.startswith("game24") for h in a)
    assert len({h.problem_id for h in a}) == 2


def test_snippets_capped_equally_and_answer_free(memory_file, tmp_path):
    ix = built(memory_file, tmp_path)
    long = ix.by_problem["math_0"]
    for r in long:
        r.problem_text = "word " * 500
        r.recent_trace = "step " * 500
    for n in (200, 500):
        assert len(render_card(long, n)) <= n and len(render_record(long[1], n)) <= n
    for mode in ("question", "state", "random"):
        for h in Retriever(ix, FakeEncoder(), mode, CFG).retrieve({"question": "Solve", "state": "Step"}, "math"):
            assert "SECRET_ANSWER" not in h.text and len(h.text) <= CFG["max_chars_per_memory"]


def test_live_query_key_matches_stored_record_key():
    rec, _ = on_policy_record()
    d0 = transitions_from_prediction(rec, "math", {})[0]
    st = rec["state"]
    steps = [Step(**s) for s in st["paths"][0]["steps"][:d0.n_steps]]
    state = ReasoningState(problem_id=rec["id"], question=rec["question"], header=st["header"],
                           paths=[ReasoningPath(0, steps=steps)])
    state.action_log = [a for a in st["action_log"] if a["path"] == 0][:len(d0.previous_actions)]
    q = query_from_state(state, 0, d0.remaining_budget_tokens, d0.max_path_tokens)
    assert q == {"question": d0.question_key_text, "state": record_state_text(d0)}
    assert d0.state_key_text == f"Problem: {d0.question_key_text}\n" + record_state_text(d0)


def test_domain_mapping():
    assert [domain_for(k) for k in ("math500", "aime2024", "math_dev2", "gpqa_diamond", "game24")] == \
        ["math", "math", "math", "gpqa", "game24"]
