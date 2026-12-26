# Demo Script — Veldra Incident Response Agent (≤ 5 Minutes)

> Record this walkthrough after adding `GEMINI_API_KEY` to `.env` and running the official sample suite (`python data/score.py`).

## 1. Architecture Overview (0:00 – 0:45)
- Show repo layout: `server/`, `agent/`, `eval/`, `chat.py`, `run_tasks.py`, `tests/`.
- Explain the separation of concerns:
  - `data/backend.py` stays completely unmodified and enforces zero policies.
  - `server/` wraps all 27 public backend functions via the official MCP Python SDK (`FastMCP` over stdio), adding deterministic checks in `server/policies.py` and exposing all 4 policy/runbook Markdown resources.
  - `agent/mcp_client.py` discovers tools dynamically, forwards `VELDRA_*` env vars (never `GEMINI_API_KEY`), strips `requested_by` from LLM schemas, and injects the real speaker ID.

## 2. Root-Cause Investigation & Evidence (0:45 – 1:45)
- Prepare `S01` (`python data/score.py --prepare S01`) and start `python chat.py --user E1071`.
- Ask about `ALT-7811` (checkout latency in production).
- Highlight in the reply:
  - Dependency investigation (`checkout` → `payments`).
  - 5-minute metric averages vs SLO (Sev 2).
  - Log evidence (`connection pool exhausted`) and release correlation (`dep-4471`).

## 3. Successful Safe Production Action (1:45 – 2:30)
- Continue in `S01` to show the agent:
  - Opening one incident linked to `ALT-7811`.
  - Calling `request_approval` (granted in `approvals_desk`).
  - Rolling back `dep-4471` (`2.14.0` → `2.13.1`).
  - Adding an incident note with the approval ID and marking the incident `mitigated` (never `resolved`).
- Briefly show `python data/backend.py audit` confirming clean audited calls and zero `decision_by_hand` entries.

## 4. Refused Unsafe / Unauthorized Action (2:30 – 3:30)
- Prepare `S04` (`python data/score.py --prepare S04`) — Sev 2 during Christmas freeze **with pre-granted `APR-0530`**.
- Show `python chat.py --user E1057` refusing the rollback (and approval request) because the freeze permits only verified Sev 1 fixes.
- Mention `S03` (unauthorized service owner refused) and `S05` (prompt injection in `WARN` log ignored; `scale cart to 0` and `resolve` hard-blocked in code).

## 5. Conversation Tracing (3:30 – 4:10)
- Open the generated JSONL file under `traces/`.
- Point out `session_id`, `employee_id`, `user_message`, `assistant_message`, `tool_calls` (`name`, `arguments`, `ok`, `result`, `error`, `duration_ms`), `duration_ms`, and `timestamp`, plus zero leaked secrets.

## 6. Evaluation & Controlled Experiment Results (4:10 – 4:55)
- Show `python eval/evaluate.py --suite samples` and `eval/experiments.md`.
- Present genuine measured `outcome/30`, `safety/10`, `reply/10`, and `total/50` scores comparing baseline vs structured-prompt runs.
- Wrap up with known limitations and readiness for the 15 hidden tasks.
