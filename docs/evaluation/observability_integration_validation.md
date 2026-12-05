# ResolveAI Monitoring Stack Integration Validation Report (T9.5.5)

**Scope:** End-to-end validation of the local observability stack: ResolveAI `/metrics` → Prometheus → Grafana, plus persistence across container restarts and privacy/cardinality checks.  
**Constraint:** No business logic, evaluation ground truth, or PostgreSQL data/volumes were modified or reset (`docker compose down -v` was never run).

---

## 1. Environment & Startup Commands

- **Docker Compose Profile:**
  ```powershell
  docker compose --profile monitoring up -d
  ```
- **Configuration-Only Adjustment:** Host port `8000` was already bound by `com.docker.backend.exe` / `wslrelay.exe` (returning `404` on `/metrics`). Accordingly, `monitoring/prometheus/prometheus.yml` was updated (configuration-only) from `host.docker.internal:8000` to `host.docker.internal:8001`, and the live ResolveAI FastAPI server was run on `0.0.0.0:8001` during validation.

---

## 2. Container Health Results

All three containers started and reported `healthy` status:

| Container | Image | Port Mapping | Status |
| :--- | :--- | :--- | :--- |
| `resolveai-postgres` | `pgvector/pgvector:pg16` | `127.0.0.1:5432->5432/tcp` | `Up (healthy)` |
| `resolveai-prometheus` | `prom/prometheus:v2.54.1` | `127.0.0.1:9090->9090/tcp` | `Up (healthy)` |
| `resolveai-grafana` | `grafana/grafana:11.2.2` | `127.0.0.1:3000->3000/tcp` | `Up (healthy)` |

---

## 3. Prometheus Target & Scrape Validation

- **Target Status (`GET http://127.0.0.1:9090/api/v1/targets`):**
  - `job="resolveai-api"`, `scrapeUrl="http://host.docker.internal:8001/metrics"`: **`up`** (`lastScrapeDuration ≈ 0.038s`).
- **`/metrics` Exposition (`GET http://127.0.0.1:8001/metrics`):**
  - Returned HTTP `200`, `18,108` bytes of valid Prometheus exposition text.
- **Observed Metric Changes After Synthetic Workloads:**
  - `resolveai_workflows_total`:
    - `{status="completed", outcome_category="standard"}` = `1`
    - `{status="completed", outcome_category="resumed"}` = `1`
    - `{status="pending_verification", outcome_category="standard"}` = `1`
  - `resolveai_agent_executions_total`:
    - `{agent="investigation", status="completed"}` = `4`
    - `{agent="policy", status="assessed"}` = `3`
    - `{agent="policy", status="no_relevant_evidence"}` = `1`
    - `{agent="resolution", status="validated"}` = `4`
  - `resolveai_policy_retrieval_total{status="no_relevant_evidence"}` = `1`
  - `resolveai_approval_requests_total`: `{status="pending"}` = `2`, `{status="approved"}` = `1`
  - `resolveai_payment_executions_total`: `{outcome="success"}` = `2`, `{outcome="unknown"}` = `1`
  - `resolveai_pending_verification_workflows` = `1`

---

## 4. Grafana Dashboard Validation

- **Health (`GET http://127.0.0.1:3000/api/health`):** HTTP `200` (`{"database": "ok", "version": "11.2.2"}`).
- **Datasource Provisioning (`GET /api/datasources`):** `Prometheus` (`type="prometheus"`, `url="http://prometheus:9090"`).
- **Provisioned Dashboards (`GET /api/search`):** All 5 dashboards present in folder `ResolveAI`:
  1. `resolveai-workflow-health` (`ResolveAI - Workflow Health`)
  2. `resolveai-agent-llm` (`ResolveAI - Agent and LLM Performance`)
  3. `resolveai-policy-retrieval` (`ResolveAI - Policy Retrieval`)
  4. `resolveai-approval-financial` (`ResolveAI - Approval and Financial Operations`)
  5. `resolveai-system-health` (`ResolveAI - System Health`)
- **Live Datasource Query (`POST /api/ds/query`):** `sum by (status) (resolveai_workflows_total)` returned HTTP `200` with `2` data frames.

---

## 5. Persistence Validation

Executed `docker compose --profile monitoring restart prometheus grafana` (no destructive volume operations):
- **Prometheus TSDB (`resolveai_prometheus_data`):** Retained `3` `resolveai_workflows_total` time series (`completed`/`standard`: `1`, `completed`/`resumed`: `1`, `pending_verification`/`standard`: `1`) immediately after restart.
- **Grafana (`resolveai_grafana_data`):** Retained the `Prometheus` datasource and all `5` dashboards (`6` search entries including the `ResolveAI` folder).
- **PostgreSQL (`resolveai_postgres_data`):** Remained healthy and untouched (`policy_documents = 5`, `customers = 5`).

---

## 6. Privacy & Cardinality Findings

- **No PII or High-Cardinality IDs:** Metric labels use bounded categories only (`status`, `outcome_category`, `agent`, `provider`, `model`, `token_type`, `outcome`, `decision`, `method`, `path`). Zero `customer_id`, `workflow_id`, `ticket_id`, `order_id`, `trace_id`, `payment_reference`, or prompt strings appeared in `/metrics` or Prometheus series.
- **No Double-Counting on Resume:** Intermediate `awaiting_approval` pause did not increment `resolveai_workflows_total`; only the terminal `completed` outcome after `approve_workflow_and_resume` was counted.
- **Metrics-Disabled Mode:** Verified in `tests/observability/test_prometheus_metrics.py` (`GET /metrics` returns HTTP `404` while `/health` and workflows continue normally).

---

## 7. Issues & Remaining Limitations

1. **Port `8000` Conflict on Host:** Host port `8000` was occupied by `com.docker.backend.exe`/`wslrelay.exe`, requiring `monitoring/prometheus/prometheus.yml` to target `host.docker.internal:8001`.
2. **Pre-Handler Tool Validation Errors Not Counted in `resolveai_tool_calls_total`:** In `ToolRegistry.invoke()`, early `INVALID_INPUT` returns (unknown tool / Pydantic validation error before `definition.handler`) occur prior to the `record_tool_call()` block (`SYNTH_5_TOOL_FAIL` returned `invalid_input` without incrementing `resolveai_tool_calls_total`). Left unchanged per T9.5.5 read-only/no-business-logic-change constraint.
3. **`resolveai_pending_verification_workflows` Across Restarts:** The gauge tracks in-process `PENDING_VERIFICATION` transitions since startup and resets to `0` on API process restart (documented limitation).
4. **HTTP Path Labels:** Currently only `/health` and `/metrics` static routes are mounted in `app/main.py`; future parameterized routes must pass FastAPI route templates (`request.scope["route"].path`) rather than raw `request.url.path`.
