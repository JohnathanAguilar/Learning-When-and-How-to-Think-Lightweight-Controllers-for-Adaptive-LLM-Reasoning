"""Turn on-policy stepwise runs (predictions.jsonl with the full ReasoningState) into memory transitions.

One MemoryRecord per controller decision where Jev was actually called (>= 2 eligible actions); forced
steps (first step, post-branch/backtrack, decision cap, budget-forced ANSWER) are not choice points.

Reconstruction notes (see ReasoningState / StepExecutor):
- The j-th controller_log entry of a path is the j-th action_log entry of that path with source "policy",
  so `previous_actions` = the path's action_log actions before it (what controller_view showed Jev).
- A path backtracks at most once. Decisions up to and including the BACKTRACK choice saw the ORIGINAL steps:
  final_steps[:rollback_k] + the discarded steps. Later decisions saw final_steps.
"""

from __future__ import annotations

from typing import Any

from egpc.memory.schema import MemoryRecord

TRACE_CHARS = 1500          # = controller.recent_chars (what Jev saw)
KEY_TRACE_CHARS = 600       # tail used in the state retrieval key


def budget_bucket(remaining: int | None, max_path: int | None) -> str:
    if remaining is None or not max_path:
        return "unknown"
    f = remaining / max_path
    return "high" if f > 2 / 3 else "medium" if f > 1 / 3 else "low"


def state_only_text(trace: str, previous: list[str], bucket: str) -> str:
    """The state part of the key without the problem (embedded separately so long problems can't truncate it)."""
    prev = ", ".join(previous[-6:]) or "none"
    return f"Recent reasoning: {trace[-KEY_TRACE_CHARS:].strip()}\nPrevious actions: {prev}\nRemaining budget: {bucket}"


def state_key_text(question: str, trace: str, previous: list[str], bucket: str) -> str:
    return f"Problem: {question.strip()}\n" + state_only_text(trace, previous, bucket)


def record_state_text(r: MemoryRecord) -> str:
    return state_only_text(r.recent_trace, r.previous_actions, budget_bucket(r.remaining_budget_tokens, r.max_path_tokens))


def query_from_state(state: Any, path_id: int, remaining: int, max_path: int | None) -> dict[str, str]:
    """Retrieval key texts for a live ReasoningState at a decision, built exactly like the stored records'."""
    trace = _render_trace([{"idx": s.idx, "text": s.text} for s in state.path(path_id).steps])
    previous = state.previous_actions(path_id)
    return {"question": state.question.strip(),
            "state": state_only_text(trace, previous, budget_bucket(remaining, max_path))}


def _render_trace(steps: list[dict[str, Any]], chars: int = TRACE_CHARS) -> str:
    return "".join(f"[Step {s['idx']}] {s['text']}" for s in steps)[-chars:]


def steps_at_decision(path: dict[str, Any], discarded: list[dict[str, Any]], k: int,
                      after_backtrack: bool) -> list[dict[str, Any]]:
    """The path's first k steps as they were when the controller decided (serialized Step dicts)."""
    bt = next((d for d in discarded if d["path"] == path["path_id"]
               and str(d.get("reason", "")).startswith("BACKTRACK")), None)
    steps = path["steps"] if bt is None or after_backtrack else path["steps"][:bt["rollback_k"]] + bt["steps"]
    if len(steps) < k:
        raise ValueError(f"path {path['path_id']}: only {len(steps)} steps, need {k}")
    return steps[:k]


def _policy_entries(action_log: list[dict], path: int) -> list[int]:
    """Indices into action_log of the path's policy decisions, in order."""
    return [i for i, a in enumerate(action_log) if a["path"] == path and a.get("source") == "policy"]


def transitions_from_prediction(rec: dict[str, Any], domain: str, run_meta: dict[str, Any]) -> list[MemoryRecord]:
    st = rec["state"]
    paths = {p["path_id"]: p for p in st["paths"]}
    path_out = {p["path"]: p for p in rec["paths"]}
    budget = rec.get("budget") or {}
    path_used = {int(k): v for k, v in (budget.get("path_used") or {}).items()}
    max_path = budget.get("max_path_tokens") or budget.get("max_completion_tokens")
    backtracks = {d["path"]: d for d in st["discarded"] if str(d.get("reason", "")).startswith("BACKTRACK")}
    meta = {k: v for k, v in rec.items() if k in ("level", "subject", "numbers", "human_solved_rate")}

    out: list[MemoryRecord] = []
    for pid, path in paths.items():
        own_start = path["parent"][1] if path["parent"] else 0
        bt = backtracks.get(pid)
        decisions = [c for c in st["controller_log"] if c["path"] == pid]
        log_idx = _policy_entries(st["action_log"], pid)
        if len(log_idx) != len(decisions):
            raise ValueError(f"{rec['id']} path {pid}: {len(decisions)} decisions vs {len(log_idx)} policy actions")
        children = [q for q in paths.values() if q["parent"] and q["parent"][0] == pid]
        seen_backtrack = False
        for j, (c, li) in enumerate(zip(decisions, log_idx)):
            action = c.get("fallback") or c["choice"]
            after_bt = seen_backtrack
            if action == "BACKTRACK":
                seen_backtrack = True
            if not c.get("called"):
                continue
            k = c["step"]
            steps = steps_at_decision(path, st["discarded"], k, after_bt)
            previous = [a["action"] for a in st["action_log"][:li] if a["path"] == pid]
            charged = sum(s["completion_tokens"] for s in steps[own_start:])
            if after_bt and bt is not None:
                charged += bt.get("discarded_tokens", 0)
            tokens = path_used.get(pid, 0) - charged
            tokens += sum(path_used.get(q["path_id"], 0) for q in children if q["parent"][1] >= k)
            detail: dict[str, Any] = {}
            target = None
            if action == "BACKTRACK" and bt is not None:
                target = bt["rollback_k"]
                detail = {"rollback_k": bt["rollback_k"], "mode": bt.get("mode"), "locator": bt.get("source"),
                          "n_discarded_steps": len(bt["steps"]), "discarded_tokens": bt.get("discarded_tokens")}
            elif action == "BRANCH":
                kids = [q for q in children if q["parent"][1] == k]
                if kids:
                    kid = path_out.get(kids[0]["path_id"], {})
                    detail = {"child_path": kids[0]["path_id"], "child_correct": kid.get("correct"),
                              "child_pred": kid.get("pred"), "selector_case": (rec.get("selector") or {}).get("case")}
            trace = _render_trace(steps)
            remaining = c.get("remaining_budget")
            sid = f"{rec['id']}/p{pid}/d{j}/s{k}"
            po = path_out.get(pid, {})
            out.append(MemoryRecord(
                record_id=sid, state_id=sid, problem_id=rec["id"], domain=domain,
                problem_text=rec["question"], problem_meta=meta,
                path=pid, decision_index=j, n_steps=k, prefix_steps=[s["text"] for s in steps],
                recent_trace=trace, previous_actions=previous, remaining_budget_tokens=remaining,
                max_path_tokens=max_path, eligible=list(c.get("eligible") or []), after_backtrack=after_bt,
                on_branch=path["parent"] is not None,
                action_taken=action, jev_fallback=bool(c.get("fallback")),
                jev_probabilities=dict(c.get("probabilities") or {}), jev_confidence=c.get("confidence"),
                action_target_step=target, action_detail=detail,
                downstream_path_correct=po.get("correct"), downstream_final_answer_correct=bool(rec["correct"]),
                path_pred=po.get("pred"), final_pred=rec.get("pred"), path_finish_reason=path.get("finish_reason"),
                tokens_from_state=max(0, tokens),
                question_key_text=rec["question"].strip(),
                state_key_text=state_key_text(rec["question"], trace, previous, budget_bucket(remaining, max_path)),
                executor_model=run_meta.get("executor_model", ""), jev_model=c.get("model"),
                actions_frozen_version=run_meta.get("actions_frozen_version"), method=run_meta.get("method", ""),
                source_run=run_meta.get("source_run", ""), seed=rec.get("seed"),
            ))
    return out


def run_meta_from_config(cfg: dict[str, Any], run_dir: str) -> dict[str, Any]:
    method = cfg.get("method") or {}
    return {"executor_model": (cfg.get("executor") or {}).get("model", ""),
            "actions_frozen_version": (method.get("frozen_actions") or {}).get("version"),
            "method": method.get("name", ""), "source_run": run_dir, "dataset_key": cfg.get("dataset_key")}
