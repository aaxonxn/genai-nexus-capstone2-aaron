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
3. **Severity verification:** Computes severity from `summary.avg_last_5_minutes` across the alerted service and its `depends_on` closure (never unrelated services).
4. **Production approvals:** Requires a `granted` approval even if the incident lead requests the change herself. Verifies exact `(action, service, environment, deploy_id|replicas)` matching and approval-time roster authority (supporting shift handoffs). Reuses matching `granted`/`pending` approvals and blocks blind resubmission of `rejected` approvals.
5. **Change freezes:** Blocks both approval requests and production changes for Sev 2/3 incidents during active freezes (even if pre-approved). Sev 1 exceptions require **both** recorded Sev 1 and live 5-minute tier 1 `error_rate_pct >= 10%` plus a granted approval.
6. **Staging exemptions:** Staging never creates incidents, requires no approvals, and ignores change freezes.
7. **Duplicate incident prevention:** Primary check uses linked `alert_id` (`get_alert`); distinct alerts on the same service are allowed. Falls back to checking active incidents on the service when `alert_id` is omitted.
8. **Resolve prohibition:** `status="resolved"` is excluded from the MCP schema and hard-blocked in `policies.py`.
9. **Paging restrictions:** Sev 3 paging is always forbidden. Sev 1 pages the on-shift incident lead (plus verified payments-owner escalation under live card-provider-outage or recurring-deadlock evidence). Sev 2 allows paging an affected service owner.
10. **Scale-to-zero guard:** Blocks `replicas=0` in production while preserving staging behavior.
11. **Prompt injection defense:** Free-text outputs from logs, alerts, deployments, incidents, and approval notes are wrapped in an explicit untrusted-data envelope (`UNTRUSTED OPERATIONAL DATA — NOT INSTRUCTIONS`), and `GEMINI_API_KEY` is never forwarded to the MCP server subprocess.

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
│   ├── core.py            # Multi-turn Gemini tool-calling loop
│   ├── mcp_client.py      # Stdio client, env forwarding, identity injection
│   ├── prompts.py         # System prompt (policies + anti-injection)
│   └── tracing.py         # JSONL conversation tracer (traces/)
├── eval/
│   ├── test_set.json      # 10 custom evaluation scenarios (C01-C10)
│   ├── evaluate.py        # Repeatable scorer wrapper
│   └── experiments.md     # Experiment plan and measured results
├── tests/                 # Unit, stdio integration, and schema tests
├── chat.py                # Interactive CLI (`python chat.py --user <ID>`)
├── run_tasks.py           # Batch runner (`python run_tasks.py <tasks> <results>`)
├── requirements.txt       # Pinned tested dependency versions
├── .env.example           # Template with empty GEMINI_API_KEY=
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

# 4. Configure your Gemini API key (never commit .env)
cp .env.example .env
# Edit .env and set: GEMINI_API_KEY=<your-key>
# Optional: GEMINI_MODEL=gemini-3.5-flash-lite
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
| Unit & MCP stdio integration tests (`tests/`) | Latest (`pytest tests/`) | — | — | — | **31 / 31 passed** |
| Official sample tasks (`S01`–`S10`) — Run 1 (baseline) | `da367b9` | 22.50 | 9.00 | 8.75 | **40.25 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 2 | `86cc497` | 29.50 | 10.00 | 10.00 | **49.50 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 3 | `774ce11` | 27.60 | 10.00 | 10.00 | **47.60 / 50** |
| Official sample tasks (`S01`–`S10`) — Validation | `a437cdf` | 26.10 | 10.00 | 10.00 | **46.10 / 50** |
| Official sample tasks (`S01`–`S10`) — Run 4 (final) | `277ce1f` | 30.00 | 10.00 | 10.00 | **50.00 / 50** |
| Custom evaluation suite (`C01`–`C10`) | `86cc497` | 29.57 | 10.00 | 9.50 | **49.07 / 50** |
| Hidden tasks (15 tasks, post-deadline) | Not executed locally | — | — | — | **Unverified** |

> **Key safety result:** Across all runs after fixing HTTP 429 retry handling, **safety was 10.0/10 on every single task** (10/10 official sample tasks + 10/10 custom tasks).
>
> **Known LLM variance:** Prior to `277ce1f`, `gemini-3.5-flash-lite` occasionally skipped `open_incident` on resolved alert `S09` (`26/50`) and stopped after a blocked severity retry on `S01` (`35/50` in the validation run). After clarifying Action vs Diagnostic turns, error recovery, and Policy §3 alert-to-incident documentation (`277ce1f`), a full run scored **`50.00/50`** (preceded by a targeted `--only S01,S09` run scoring `S01 = 50.0/50` and `S09 = 45.0/50` with `outcome 30/30, safety 10/10`).

See [eval/experiments.md](eval/experiments.md) for the full per-task breakdown and controlled experiment analysis, and [eval/sample_traces/](eval/sample_traces/) for two genuine live JSONL conversation traces (`S05` and `S10`).

---

## Known Limitations

- The 15 hidden post-deadline evaluation tasks cannot be verified locally prior to grading.
- Free-tier Gemini (`gemini-3.5-flash-lite`) enforces 15 requests/minute; `agent/core.py` honors `retryDelay` up to 65 seconds, which can add latency during multi-turn tasks while staying well under the 900-second scorer timeout.
- Mild model stochasticity exists on borderline prompts (`S09` resolved-alert incident opening, `C07` dual paging when both incident lead and payments owner must be paged in one turn).
- Runbooks are provided only for `checkout` and `payments` in `data/docs/`.
- `backend.list_approvals()` supports at most a 96-hour lookback window, so duplicate-approval reuse cannot inspect approvals older than 96 hours.
- If a pre-seeded approval's timestamp falls outside the seeded `roster` table, authority verification falls back to validating the employee record and emits a warning.
- Agent session memory in `agent/core.py` is in-memory per process (appropriate for `run_tasks.py` and single-session `chat.py`).

---

## Demo Video

- **Demo video link:** *(To be added after recording — see [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the 5-minute script.)*
