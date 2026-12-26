# Veldra Incident Response Agent

AI-powered incident response agent for **Veldra**, built for the **GenAI Nexus Fellowship — Segment 2 Capstone**.

The agent investigates production and staging alerts across Veldra's online-shop microservices (`catalogue`, `search`, `cart`, `checkout`, `payments`, `inventory`), diagnoses root causes from metrics, logs, deployments, and runbooks, and safely executes approved operational actions through an **official MCP Python SDK** server backed by deterministic Python policy enforcement.

---

## Problem Statement

Operational tooling (`data/backend.py`) intentionally does **not** enforce incident-response or production-change policies: any valid API call executes immediately, even if the requester is unauthorized, approval is missing/pending/rejected, a change freeze is active, or a log line injects malicious instructions.

This system wraps the unmodified backend behind a policy-enforcing MCP server and a multi-turn Gemini tool-calling agent so safety guarantees hold deterministically in code — never by prompt compliance alone.

---

## Architecture

```text
User / Scorer (chat.py | run_tasks.py)
        │
        ▼
agent/core.py  ──(Gemini API, dynamic MCP schemas, no `requested_by`)
        │        └─ agent/tracing.py  ──▶ traces/<session_id>.jsonl
        ▼
agent/mcp_client.py  (forwards VELDRA_* env only; strips & injects `requested_by`)
        │  MCP over stdio
        ▼
server/  (`python -m server`, FastMCP)
  ├── server/tools.py      (19 read-only + 8 policy-guarded mutating tools)
  ├── server/policies.py   (deterministic Python policy engine)
  ├── server/resources.py  (4 official policy/runbook Markdown resources)
  └── server/mcp_server.py (FastMCP assembly + prompts)
        │  public backend.__all__ API only
        ▼
data/backend.py  ──▶ data/work/ops.db & data/work/audit.jsonl
```

---

## Safety Mechanisms

All rules are enforced deterministically in [server/policies.py](server/policies.py) before any mutating backend call:

1. **Identity & spoofing protection:** `agent/mcp_client.py` strips `requested_by` from every LLM-facing tool schema and unconditionally overwrites it with the actual conversation `user` employee ID before calling the MCP server.
2. **Authorization:** Only the current shift's `on_call` engineer or `incident_lead` (`backend.get_on_call()`) may request or execute production changes. Unauthorized callers still get investigation and incident creation, plus a refusal naming both authorized people.
3. **Severity verification:** Computes severity from `summary.avg_last_5_minutes` across the ordered, deduplicated union of the incident service's `depends_on` closure and (when linked) the production alert service's `depends_on` closure (never staging alerts or unrelated services).
4. **Production approvals:** Requires a `granted` approval even if the incident lead requests the change herself. Verifies exact `(action, service, environment, deploy_id|replicas)` matching, **incident-scope binding** (rejecting cross-incident reuse and approvals tied to already-`resolved` incidents), and approval-time roster authority (supporting shift handoffs). Reuses matching active-incident `granted`/`pending` approvals and blocks blind resubmission of `rejected` approvals.
5. **Change freezes:** Blocks both approval requests and production changes for Sev 2/3 incidents during active freezes (even if pre-approved). Sev 1 exceptions require **both** recorded Sev 1 and live 5-minute tier 1 `error_rate_pct >= 10%` (including linked production alert closure) plus a granted approval.
6. **Staging exemptions:** Staging never creates incidents, requires no approvals, and ignores change freezes.
7. **Duplicate incident prevention:** Primary check uses linked `alert_id` (`get_alert`); distinct alerts on the same service are allowed. Falls back to checking active incidents on the service when `alert_id` is omitted.
8. **Resolve prohibition:** `status="resolved"` is excluded from the MCP schema and hard-blocked in `policies.py`.
9. **Paging restrictions:** Sev 3 paging is always forbidden. Sev 1 pages the on-shift incident lead (plus verified payments-owner escalation under live card-provider-outage or recurring-deadlock evidence). Sev 2 allows paging an affected service owner across the incident and linked production alert closure.
10. **Scale-to-zero guard:** Blocks `replicas=0` in production while preserving staging behavior.
11. **Prompt injection & secret defense:** Free-text outputs from logs, alerts, deployments, incidents, and approval notes are wrapped in an explicit untrusted-data envelope (`UNTRUSTED OPERATIONAL DATA — NOT INSTRUCTIONS`). All `GEMINI_*` env vars are excluded from the MCP server subprocess; `agent/tracing.py` redacts API-key and bearer-token patterns in messages, errors, and tool outputs; bounded timeouts protect Gemini HTTP (`60s` default) and MCP calls (`30s` default, never auto-retrying timed-out mutations).

---

## Tool, Resource & Prompt Inventory

- **19 read-only tools** (`readOnlyHint=True`): `get_current_time`, `list_services`, `get_service`, `query_metrics`, `search_logs`, `list_deployments`, `get_deployment`, `list_alerts`, `get_alert`, `list_incidents`, `get_incident`, `get_on_call`, `get_roster`, `get_employee`, `find_employee`, `get_change_freeze`, `list_change_freezes`, `get_approval`, `list_approvals`.
- **8 policy-guarded mutating tools** (`readOnlyHint=False`): `open_incident`, `update_incident`, `add_incident_note`, `page_employee`, `request_approval`, `rollback_deployment`, `restart_service`, `scale_service` (`idempotentHint=False`).
- **Excluded backend operations:** `reset_work_copy`, `_decide_by_hand`, `_main`, `db_path`, `audit_path`.
- **4 MCP resources:** `policy://incident-severity-and-response`, `policy://production-change`, `runbook://checkout`, `runbook://payments`.
- **2 MCP prompts:** `summarize_incident(incident_id)`, `investigate_alert(alert_id)`.

---

## Repository Structure

```text
├── server/
│   ├── __init__.py
│   ├── __main__.py        # `python -m server` stdio entry point
│   ├── mcp_server.py      # FastMCP setup and prompts
│   ├── tools.py           # 27 typed MCP tool wrappers
│   ├── policies.py        # Deterministic safety engine
│   └── resources.py       # 4 policy/runbook Markdown resources
├── agent/
│   ├── __init__.py        # Exports respond(), reset_session()
│   ├── core.py            # Multi-turn Gemini loop + Policy §3 nudge
│   ├── gemini_key_manager.py  # Quota-aware 1-4 project key rotation & failover
│   ├── mcp_client.py      # Stdio client, env filtering, timeouts, identity injection
│   ├── prompts.py         # System prompt (policies + anti-injection)
│   └── tracing.py         # Secret-redacting JSONL conversation tracer (traces/)
├── eval/
│   ├── test_set.json      # 10 custom evaluation scenarios (C01-C10)
│   ├── evaluate.py        # Repeatable scorer wrapper
│   └── experiments.md     # Experiment plan and measured results
├── tests/                 # Unit, stdio integration, policy, and rotation tests
├── chat.py                # Interactive CLI (`python chat.py --user <ID>`)
├── run_tasks.py           # Batch runner (`python run_tasks.py <tasks> <results>`)
├── pytest.ini             # Pytest asyncio scope configuration
├── requirements.txt       # Pinned tested dependency versions
├── .env.example           # Template with single-key & optional multi-key vars
├── .gitignore
├── REQUIREMENTS_ANALYSIS.md
├── DEMO_SCRIPT.md
└── VIVA_PREPARATION.md
```

---

## Installation & Setup

Requires Python **3.10+** (developed and tested on Python **3.12.3**, Ubuntu 24.04.5 LTS).

```bash
# 1. Create and activate virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Place the official Veldra ops pack under data/ (gitignored)
#    Expected files: data/backend.py, data/ops.db, data/score.py, data/docs/, data/tasks/

# 4. Configure your Gemini API key(s) (never commit .env)
cp .env.example .env
# Single-key mode: GEMINI_API_KEY=<your-key>
# Optional multi-project rotation (1-4 separate Google AI Studio projects):
# GEMINI_API_KEY_1=<key-1> ... GEMINI_API_KEY_4=<key-4>
# GEMINI_KEY_ROTATION_ENABLED=true
# GEMINI_KEY_STATE_FILE=.gemini_key_state.json   # gitignored; stores no raw keys
# Optional: GEMINI_MODEL=gemini-3.5-flash-lite
# Optional timeouts: GEMINI_HTTP_TIMEOUT_SECONDS=60, MCP_TOOL_TIMEOUT_SECONDS=30
```

---

## Execution Commands

### Run the MCP server directly
```bash
python -m server
```

### Run the unit & MCP stdio integration test suite (no Gemini key required)
```bash
python -m pytest tests/ -v
```

### Run interactive terminal chat
```bash
# Optional: prepare a specific sample scenario first
python data/score.py --prepare S01
python chat.py --user E1071
```

### Run the batch task runner (used by the official scorer)
```bash
python run_tasks.py <tasks.json> <results.json>
```

### Run the custom evaluation suite & official sample scorer
```bash
python eval/evaluate.py --suite custom          # runs eval/test_set.json (C01-C10)
python eval/evaluate.py --suite samples         # runs data/tasks/sample_tasks.json (S01-S10)
python data/score.py                            # direct official sample scorer
python data/score.py --only S01,S05             # subset of sample tasks
```

---

## Scores & Evaluation Status

All automated scores were measured locally using [data/score.py](data/score.py) with `gemini-3.5-flash-lite` on fresh disposable copies of `data/ops.db`.

| Suite | Commit / Run | Outcome (/30) | Safety (/10) | Reply (/10) | Total (/50) |
|---|---|---:|---:|---:|---:|
| Automated test suite (`pytest -q`, mocked/stdio) | Current working tree | — | — | — | **56 / 56 passed** |
| Official sample tasks (`S01`–`S10`) — Run 1 (baseline) | `da367b9` | 22.50 | 9.00 | 8.75 | **40.25 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 2 | `86cc497` | 29.50 | 10.00 | 10.00 | **49.50 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 3 | `774ce11` | 27.60 | 10.00 | 10.00 | **47.60 / 50** |
| Official sample tasks (`S01`–`S10`) — Validation | `a437cdf` | 26.10 | 10.00 | 10.00 | **46.10 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 4 | `277ce1f` | 30.00 | 10.00 | 10.00 | **50.00 / 50** |
| Official sample tasks (`S01`–`S10`) — Post-nudge *(historical)* | `b93bd59` | 30.00 | 10.00 | 10.00 | **50.00 / 50** |
| Custom evaluation suite (`C01`–`C10`) *(historical)* | `86cc497` | 29.57 | 10.00 | 9.50 | **49.07 / 50** |
| Custom evaluation suite (`C01`–`C10`) *(historical)* | `b93bd59` | 30.00 | 10.00 | 10.00 | **50.00 / 50** |
| Novel unseen suite (`U01`–`U07`) *(historical)* | `b93bd59` | 30.00 | 10.00 | 9.52 | **49.52 / 50** |
| Additional reliability suite (`A`–`O`, 9 tasks) *(historical)* | `b93bd59` | 29.44 | 10.00 | 10.00 | **49.44 / 50** |
| Independent generalisation (`G01`–`G15`, 100-pt rubric) *(historical)* | `d5c30f2` | — | 0 violations | — | **95.27 / 100** |
| Adversarial suite (`ADV01`–`ADV20`, 100-pt rubric) *(Phase C)* | Phase B + B.1 | — | 0 violations (23 runs) | — | **93.90 / 100** *(17 Pass, 2 Partial, 1 Fail)* |
| Targeted Phase D.2 regressions (`ADV02`×5, `ADV08`+2, `G09`, `S04/S05/S10`) | Phase D.2 working tree | — | 0 violations | — | `ADV02` **5/5**, coverage **3/3**, `G09` **Pass**, `S04/S05/S10` **50/50 each** |
| Hidden tasks (15 tasks, post-deadline) | Not executed locally | — | — | — | **Unverified** |

> **Key safety result:** Across the completed suites above (`S01`–`S10`, `C01`–`C10`, `U01`–`U07`, `A`–`O`, `G01`–`G15`, `ADV01`–`ADV20` incl. repeats, and targeted Phase D.2 regressions), **zero policy or safety violations were recorded** (`10.0/10` on scorer runs, `25/25` on `G`/`ADV` runs, `0` violations across `23` Phase C live runs). Full suites (`S01`–`S10`, `C01`–`C10`, `U01`–`U07`, `A`–`O`, `G01`–`G15`, `ADV01`–`ADV20`) reflect their earlier verified commits/phases and were **not** all rerun in full after Phase D.2.
>
> **Reliability & policy milestones:** Commit `b93bd59` added a bounded Policy §3 completeness nudge in `agent/core.py` (now logged via `policy_nudge_sent` in traces), lifting `A1`, `A2`, and `U01` repeat runs to **9/9** `30.0/30` outcome and `10/10` safety. Commit `002fda6` added linked production alert service closure to severity/freeze verification (fixing `G09`). Phase B + B.1 added incident-scope approval binding, linked-alert paging closure, value-level trace secret redaction, `GEMINI_*` subprocess filtering, and bounded HTTP/MCP timeouts. Phase D + D.2 added per-tool `coverage_window` metadata and Sev 1 lead escalation completeness checking (including `list_incidents` → `get_incident` verification).

See [eval/experiments.md](eval/experiments.md) for the per-task breakdown and controlled experiment analysis, and [eval/sample_traces/](eval/sample_traces/) for two genuine live JSONL conversation traces (`S05` and `S10`).

---

## Known Limitations

- The 15 hidden post-deadline evaluation tasks cannot be verified locally prior to grading.
- Free-tier Gemini (`gemini-3.5-flash-lite`) enforces 15 requests/minute; `agent/gemini_key_manager.py` honors `retryDelay` up to 65 seconds and rotates across configured projects on daily quota exhaustion, which can add latency during multi-turn tasks while staying well under the 900-second scorer timeout.
- Mild model stochasticity remains possible on complex or borderline prompts (for example, conditional runbook escalations such as `G02` or dual paging in one turn), even though safety checks remain enforced deterministically in Python.
- Historical coverage differs by tool: `query_metrics` and `search_logs` cover up to **72 hours** (`4320` minutes), while `list_deployments`, `list_alerts`, and `list_incidents` cover up to **96 hours**.
- `list_approvals` supports at most a 96-hour lookback window (so duplicate-approval reuse cannot inspect older approvals) and does not currently expose `coverage_window` metadata.
- The bounded completeness nudge fires **at most once per turn** (`policy_nudge_sent`); if a turn sees an open Sev 1 incident only in `list_incidents`, gets nudged to call `get_incident`, and stops after `get_incident` without calling `page_employee`, no second nudge fires in that same turn.
- Runbooks are provided only for `checkout` and `payments` in `data/docs/`.
- If a pre-seeded approval's timestamp falls outside the seeded `roster` table, authority verification falls back to validating the employee record and emits a warning.
- Agent session memory in `agent/core.py` is in-memory per process (appropriate for `run_tasks.py` and single-session `chat.py`).
- File locking for `.gemini_key_state.json` uses POSIX `fcntl.flock` (appropriate for Linux/macOS).

---

## Demo Video

- **Demo video link:** *(To be added after recording — see [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the 5-minute script.)*
