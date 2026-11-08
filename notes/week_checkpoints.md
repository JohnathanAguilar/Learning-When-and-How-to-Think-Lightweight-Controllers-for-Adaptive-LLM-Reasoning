# Week checkpoints

## Week 1 — Jev feasibility check (2026-11-08): **GO**

Run: `results/runs/20261108-090222_jev_feasibility/` (`report.json`, `calls.jsonl`; gitignored).
Command: `python scripts/check_jev_access.py --n 10` — 24 states from 10 GSM8K **train** reference
solutions (prefixes cut early/mid/late; ~half with one planted wrong number). 116 calls, $0.003 total.

| Check | Result |
|---|---|
| Auth / version | OK. Pinned `jev-1.14.0`; `jev-latest` currently also serves `jev-1.14.0`. |
| 5-way `choice` | 24/24 valid, in-set choices. |
| Action masks | 15/15 choices inside the masked subset (incl. single-option `ANSWER`). |
| Latency | p50 0.10 s, p95 0.15 s (concurrency 1); same at concurrency 4; 0 retries, no 429/529. Negligible vs a Qwen segment. |
| Cost | ~618 input tokens/decision without memory ($0.026 / 1k decisions); ~1,037 with 3 memories ($0.044 / 1k). |
| Long context | >64k-token state → clean `400 max_tokens_exceeded`, no retry. |

Findings to carry forward (not pass/fail):
- **Not exactly deterministic:** identical requests give the same top choice but probabilities vary by up to ~0.02. Log every decision; don't assume bitwise reruns.
- **Option-order sensitivity:** top choice changed in 2/10 reordered requests. Fix the criteria order (`criteria_for` uses canonical order) across all methods.
- **Ignores the budget field:** P(ANSWER) barely moves as `remaining_budget_tokens` drops 2000 → 20 (rose in 2/5). Budget must be enforced by our hard rules (forced `ANSWER`), not left to Jev; may need clearer state wording.
- **Never picks `BRANCH`:** max P(BRANCH) = 0.02 across five-way calls. Adaptive branching (H3) may be inert without memory evidence or better criteria wording — check early in Week 2.
- **Responds to errors:** planted-error states drew `VERIFY`/`BACKTRACK` (4/10); clean states never did (CONTINUE 9, ANSWER 5).
- **Premature `ANSWER`:** some clean *mid* prefixes got ANSWER at p≈0.93. Needs an eligibility/minimum-steps rule or better state serialization.
- Probabilities are not treated as calibrated (plan §6.6).
