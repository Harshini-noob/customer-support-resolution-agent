# ResolveAI Observability Architecture Audit & Design (T9.5.1)

**Type:** Read-Only Architecture Audit & Implementation Design  
**Scope:** End-to-end observability across LangGraph workflows, agents, LLM providers, tools, retrieval, T8 risk/approval/execution/verification services, and PostgreSQL audit persistence.  
**Constraint:** Read-only inspection only; no production code or database schemas were modified. Recommends provider-neutral, locally runnable open-source components.

---

## 1. Existing-State Inventory

An inspection of `app/` confirms that **no centralized structured logging, distributed tracing, runtime metrics exporter, or operational dashboard exists today**. Existing telemetry is limited to:
1. **Append-only business audit trail (`AuditService` / `AuditEvent`):** Persists immutable PostgreSQL rows (`event_id`, `workflow_id`, `customer_id`, `event_type`, `actor_type`, `actor_id`, `proposal_fingerprint`, `metadata_json`, `created_at`) for `risk_assessed`, `approval_requested`, `approval_granted`, `approval_rejected`, `approval_expired`, `execution_uncertain`, `execution_conflict`, `execution_outcome`, and `outcome_verified`.
2. **Workflow state telemetry (`SupportWorkflowState` / `WorkflowExecutionResult`):** Captures `thread_id`, `customer_id`, `node_sequence`, `*_attempts`, `errors`, `escalation_reason`, `started_at`, `updated_at`, and `completion_metadata`.
3. **Ad-hoc stdlib `logging.getLogger(...)`:** Warning/error logs in agents, tools, `BaseService`, and `OllamaProvider` (unstructured plain text; no `trace_id` or JSON formatter configured in `app/main.py` or `app/core/config.py`).
4. **Offline evaluation harnesses (`app/evaluation/`):** Measure `duration_seconds` and `llm_call_count` during offline benchmarks only, not in production runtime paths.

### Component Capability Matrix

| Capability / Field | Workflow (`SupportWorkflowService`/Nodes) | Agents (`Inv`/`Pol`/`Res`) | LLM (`OllamaProvider`) | `ToolRegistry` & Tools | `PolicyRetrievalService` | T8 Services (`Risk`/`Approval`/`Exec`/`Verify`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Workflow ID & `trace_id` / `correlation_id` | `thread_id` only (no `trace_id`) | Missing | Missing | Missing | Missing | `workflow_id` in `AuditEvent` | **Partial** |
| Privacy-safe Customer & Ticket refs | `customer_id` (int) | `customer_id` (int) | N/A | `context.customer_id` | N/A | `customer_id` (int) | **Implemented** (ticket ref missing in workflow state) |
| Agent & Graph Node execution | `node_sequence`, `current_stage` | `status`, `attempts` | N/A | N/A | N/A | N/A | **Partial** (no per-node/agent latency) |
| LLM provider, model & request latency | Missing | Missing | `provider`, `model` (no latency) | N/A | N/A | N/A | **Partial** |
| Input/output token usage | Not propagated | Not propagated | `LLMTokenUsage` (`prompt`/`completion`/`total`) | N/A | N/A | N/A | **Partial** (dropped above `LLMResponse`) |
| Tool name, duration, status & errors | N/A | `ToolInvocationAudit` (no duration) | N/A | `ToolResult.status`/`error` (no duration) | N/A | N/A | **Partial** |
| Retrieval duration, policy IDs, versions & citation validation | N/A | `PolicyCitation` + `INVALID_CITATION` | N/A | N/A | `candidates_evaluated`, `max_cosine_distance` (no duration) | N/A | **Partial** |
| Resolution type, deterministic validation & risk level | Stored in state + `risk_assessed` audit | `ResolutionProposal` + `deterministic_validations` | N/A | N/A | N/A | `RiskAssessmentResult` + `risk_assessed` | **Implemented** |
| Approval requested/approved/rejected/expired | `approval_id`, `approval_status` | N/A | N/A | N/A | N/A | `AuditEvent` (`approval_*`) | **Implemented** |
| Execution authorization & idempotency ref | Passed via `RunnableConfig` | N/A | N/A | N/A | N/A | `idempotency_key` / `_hash_key` in `SafeExecutionResult` & `AuditEvent` | **Implemented** |
| Provider response & verification outcome | `execution_result`, `verification_result` | N/A | N/A | N/A | N/A | `outcome_verified`, `execution_outcome` | **Implemented** |
| Retry count, timeout, escalation & terminal status | `*_attempts`, `errors`, `escalation_reason`, `workflow_status` | `attempts`, `MAX_ROUNDS_REACHED` | `LLMTimeoutError`, `structured` `attempts` | `INTERNAL_ERROR` | `RETRIEVAL_UNAVAILABLE` | `execution_uncertain` | **Partial** (no aggregate metrics) |

---

## 2. Proposed Observability Architecture

Use a **provider-neutral, locally runnable** stack built on **OpenTelemetry (OTel)** + **Prometheus** + **structured JSON logging**:

- **Correlation Propagation:** Python `contextvars` (`trace_id`, `span_id`, `workflow_id`=`thread_id`, `customer_id_hash`) initialized in FastAPI middleware and `SupportWorkflowService.start_workflow()` / `approve_workflow_and_resume()` / `reject_workflow()`, propagated automatically across async agent, tool, retrieval, and service calls.
- **Structured Logs:** Stdlib `logging` with a custom JSON `logging.Formatter` writing to `stdout` (collected locally by Docker/Loki/Promtail or file rotation), injecting `timestamp`, `level`, `logger`, `trace_id`, `span_id`, `workflow_id`, `event`, and redacted fields.
- **Distributed Tracing:** `opentelemetry-api` + `opentelemetry-sdk` with `OTLPSpanExporter` (targeting local Jaeger/Grafana Tempo or OTel Collector, falling back to no-op/console exporter in unit tests).
  - **Root Span:** `workflow.start` / `workflow.resume` (`thread_id`, `resumed`, `workflow_status`, `current_stage`).
  - **Child Spans:** `node.<name>` → `agent.<inv|pol|res>` → `llm.generate` / `llm.generate_structured`, `tool.<name>`, `retrieval.policy`, `risk.assess`, `approval.<submit|approve|reject>`, `execution.<refund|pickup>`, `verification.<refund|pickup>`.
- **Metrics:** `prometheus-client` (or OTel `MeterProvider` with `PrometheusMetricReader`) exposed at `GET /metrics` (internal-only/auth-gated outside dev) and scraped by local Prometheus + visualized in Grafana.
- **Business Audit Trail Separation:** Preserve `AuditService` / `AuditEvent` in PostgreSQL **strictly** for immutable compliance/security/business events (`risk_assessed`, `approval_*`, `execution_*`, `outcome_verified`). Never pollute `audit_events` with high-volume debug logs, raw prompts, or trace spans.

---

## 3. Event and Trace Schema

### 3.1 Structured Log Record (JSON)
```json
{
  "timestamp": "2026-12-05T07:45:00.123Z",
  "level": "INFO",
  "service": "resolveai",
  "environment": "development",
  "logger": "app.workflows.nodes",
  "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
  "span_id": "00f067aa0ba902b7",
  "workflow_id": "wf_abc123",
  "stage": "execution",
  "event": "execution_outcome",
  "duration_ms": 142.8,
  "status": "succeeded",
  "error_code": null,
  "attributes": {
    "action_type": "refund",
    "verification_status": "succeeded",
    "idempotency_key_hash": "9f86d081884c7d65"
  }
}
```

### 3.2 Span Hierarchy & Safe Attributes
- `workflow.run`: `workflow.id`, `workflow.resumed`, `workflow.status`, `workflow.stage`, `workflow.retry_count`
- `node.<node_name>`: `node.name`, `node.attempt`
- `llm.call`: `llm.provider`, `llm.model`, `llm.mode` (`chat`|`structured`), `llm.attempts`, `llm.prompt_tokens`, `llm.completion_tokens`, `llm.total_tokens`, `llm.finish_reason`, `llm.error_code`
- `tool.invoke`: `tool.name`, `tool.status`, `tool.error_code`, `tool.read_only`
- `retrieval.policy`: `retrieval.status`, `retrieval.evidence_count`, `retrieval.candidates_evaluated`, `retrieval.policy_ids`, `retrieval.policy_versions`
- `service.<risk|approval|execution|verification>`: `risk.level`, `approval.status`, `execution.executed`, `verification.status`

---

## 4. Metric Definitions and Denominators

| Metric Name | Type | Labels | Definition & Exact Denominator |
| :--- | :--- | :--- | :--- |
| `resolveai_workflow_runs_total` | Counter | `status`, `resumed` | Terminal workflow outcomes; success rate = `status="completed" / sum(all terminal statuses)` |
| `resolveai_workflow_duration_seconds` | Histogram | `status` | End-to-end duration from `start_workflow` (or `resume`) to terminal/interrupt state; denominator = completed/terminated runs |
| `resolveai_agent_duration_seconds` | Histogram | `agent`, `status` | Per-agent execution latency (`investigation`, `policy`, `resolution`); denominator = agent invocations |
| `resolveai_llm_requests_total` | Counter | `provider`, `model`, `mode`, `status` | LLM calls; error rate = `status!="ok" / sum(all requests)` |
| `resolveai_llm_duration_seconds` | Histogram | `provider`, `model`, `mode` | Latency per `generate()` / `generate_structured()` call |
| `resolveai_llm_tokens_total` | Counter | `provider`, `model`, `token_type` | `prompt` and `completion` tokens; recorded **only** when `LLMTokenUsage` integers are non-null (never fabricated) |
| `resolveai_tool_calls_total` | Counter | `tool_name`, `status` | Tool invocations via `ToolRegistry`; error rate = `status!="success" / sum(all tool calls)` |
| `resolveai_retrieval_duration_seconds` | Histogram | `status` | `PolicyRetrievalService.retrieve_policy_evidence()` latency; no-evidence rate = `status="no_relevant_evidence" / sum(all retrieval calls)` |
| `resolveai_approval_wait_seconds` | Histogram | `decision` | `decided_at - created_at` for `approved`/`rejected` `ApprovalRequest` rows |
| `resolveai_execution_outcomes_total` | Counter | `action_type`, `verification_status` | Execution attempts; success/pending/failed rates = `verification_status / sum(all executions)` |
| `resolveai_workflow_retries_total` | Counter | `stage` | Retry transitions (`investigation`, `policy`); retry rate = `retries / workflow_runs` |
| `resolveai_workflow_escalations_total` | Counter | `reason_code` | Escalated workflows; escalation rate = `escalated / workflow_runs` |

*Cost Estimation:* Computed offline/in Grafana from `resolveai_llm_tokens_total * model_rate` only for providers/models with non-null `prompt_tokens`/`completion_tokens` (`$0` for local Ollama).

---

## 5. Dashboard Views

1. **Workflow Health:** Terminal status breakdown (`completed`, `escalated`, `failed`, `needs_information`, `pending_verification`, `rejected`), p50/p95/p99 latency, retry & escalation rates.
2. **Agent & LLM Performance:** Per-agent latency, `llm.call` p95 latency, timeout/structured-output retry rates, token throughput.
3. **Policy Retrieval & Integrity:** Retrieval p95 latency, `no_relevant_evidence` rate, `retrieval_unavailable` rate, `invalid_citation` rejections.
4. **Approvals & Financial Execution:** Pending approval queue depth, approval wait-time percentiles, execution `succeeded`/`pending`/`failed`/`unknown` rates, idempotent replay count.
5. **Errors & Security Signals:** `ACCESS_DENIED` / `OwnershipError` spikes, `unknown_tool` attempts, `MAX_ROUNDS_REACHED` events.

---

## 6. Privacy and Security Controls

- **Customer PII Prohibited in Logs/Traces/Metrics:** Never log customer names, emails, phone numbers, shipping addresses, or raw `customer_id` in unauthenticated/public metrics labels (avoid high-cardinality `customer_id` in Prometheus labels; use hashed/pseudonymized `customer_ref` only in restricted trace/log stores).
- **Prompt & Model Output Redaction:** Never log raw `customer_request`, `LLMRequest.messages`, `LLMResponse.content`, or full retrieved `PolicyChunk.content` in production `INFO` logs. Log structural metadata only (`message_count`, `char_length`, `chunk_id`, `policy_id`, `policy_version`, `error_code`).
- **Secrets & Credentials:** Never log `POSTGRES_PASSWORD`, `DATABASE_URL`, `LLM_API_KEY`, `EMBEDDING_API_KEY`, `SecretStr` values, `_TRUSTED_CONTEXT_TOKEN`, `_REVIEWER_CONTEXT_TOKEN`, `_EXECUTION_AUTH_TOKEN`, or raw `idempotency_key` (log `idempotency_key_hash` only, matching `SafeExecutionService._hash_key`).
- **Payment Details:** Never log card numbers, bank details, or full payment gateway payloads; log `provider_reference`, `amount_minor`, `currency`, and normalized `VerificationOutcomeStatus`.
- **Retention & Access Control:**
  - Diagnostic logs/traces: 14–30 day rolling retention, RBAC-restricted to engineering/on-call.
  - `AuditEvent` table: Append-only, longer compliance retention (e.g., 1–7 years per financial policy), read-only DB role for auditors, separated from diagnostic log pipelines.

---

## 7. Implementation Phases & Testing Strategy

- **Phase 1 — Structured Logging & Correlation (`app/core/logging.py`, `app/main.py`):** Add `LOG_LEVEL`/`LOG_FORMAT` config, `contextvars` correlation (`trace_id`, `workflow_id`), and JSON formatter with PII/secret redaction filter.
- **Phase 2 — OpenTelemetry Tracing:** Instrument `SupportWorkflowService`, graph nodes, agents, `OllamaProvider`, `ToolRegistry`, `PolicyRetrievalService`, and T8 services with OTel spans + OTLP exporter.
- **Phase 3 — Prometheus Metrics & Local Stack:** Add metrics registry + `/metrics` endpoint; provide optional local `docker-compose.observability.yml` (OTel Collector + Jaeger/Tempo + Prometheus + Grafana).
- **Testing Strategy:**
  - Unit tests asserting JSON log schema, `trace_id` propagation across `async` boundaries, and redaction of `SecretStr`, emails, and prompt text.
  - In-memory OTel `InMemorySpanExporter` test verifying parent-child span hierarchy (`workflow.run` → `node.*` → `agent.*` → `llm.call` / `tool.invoke`) on a full workflow run.
  - Prometheus registry test verifying exact metric increments and non-fabrication of `None` token counts.

---

## 8. Known Limitations

1. **Local Ollama Token & Latency Overhead:** Local CPU inference (`qwen2.5:3b`) dominates latency (~50s+ per multi-call agent step); instrumentation must remain lightweight (`<1ms` overhead per span).
2. **Thread-Boundary Correlation Across Interrupts:** LangGraph `awaiting_approval` pauses persist state to SQLite and resume in a separate HTTP request; `trace_id` must be linked via span links (`parent_trace_id` stored in `completion_metadata` or `AuditEvent.metadata_json`) rather than expecting a single continuous span across human wait times.
3. **No Built-In Alerting:** Prometheus/Grafana alert rules must be provisioned separately for `PENDING_VERIFICATION` backlog or `ACCESS_DENIED` spikes.

---

## 9. T9.5.2 Implementation Status (Structured Logging & Correlation Context)

- **Modules (`app/observability/`):**
  - `context.py`: `CorrelationContext`, `correlation_scope()`, `get_correlation_context()`, `generate_trace_id()`, `validate_trace_id()` (`^[A-Za-z0-9_-]{8,64}$`), and `hash_customer_id()` (`cust_<12-hex>`). ContextVars are never serialized into LangGraph checkpoints and are always reset on scope exit.
  - `redaction.py`: `redact_text()`, `sanitize_log_attributes()`, and `format_safe_exception()` redacting emails, phone numbers, Bearer/`sk-` keys, DB URLs with credentials, card PANs, and sensitive keys (`password`, `prompt`, `customer_request`, `payment_reference`, `idempotency_key`, etc.).
  - `logging.py`: `JsonLogFormatter`, `configure_logging()`, and `log_event()` emitting single-line UTC JSON records.
- **Settings & FastAPI (`app/core/config.py`, `app/main.py`):** Added `LOG_LEVEL` / `LOG_FORMAT` settings and HTTP `correlation_context_middleware` validating `X-Correlation-ID` / `X-Trace-ID` or generating a new `trace_id`, echoing `X-Correlation-ID` in the response header.
- **Lifecycle Events Instrumented:** `workflow.started`, `workflow.completed`, `workflow.failed`, `agent.started`, `agent.completed`, `tool.invoked`, `tool.failed`, `policy.retrieval_completed`, `approval.requested`, `execution.started`, `execution.uncertain`, and `execution.verified`.
- **Tests (`tests/observability/`):** `6 passed` (`test_structured_logging.py`, `test_correlation_context.py`). OpenTelemetry tracing (`span_id` population) and Prometheus `/metrics` remain for subsequent phases.

---

## 10. T9.5.3 Implementation Status (OpenTelemetry Distributed Tracing)

- **Module (`app/observability/tracing.py`):**
  - `configure_tracing()`, `reset_tracing_for_tests()`, `get_tracer()`, `start_span()`, `mark_span_error()`, `sanitize_span_attributes()`, `get_current_traceparent()`, and `parse_traceparent_to_link()`.
  - Uses `NoOpTracerProvider` when `TRACING_ENABLED=False` (default); uses `TracerProvider` + `SimpleSpanProcessor` (for `InMemorySpanExporter` in tests) or optional `OTLPSpanExporter` (`http/protobuf` or `grpc` via `BatchSpanProcessor`) when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured.
- **Configuration (`app/core/config.py`):** `TRACING_ENABLED`, `TRACING_SERVICE_NAME`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_PROTOCOL`.
- **Span Hierarchy & Naming:**
  - Workflow: `workflow.start`, `workflow.resume`, `workflow.approve`, `workflow.reject`
  - Graph nodes: `investigation_node`, `policy_node`, `resolution_node`, `approval_request_node`, `execution_node`, `verification_node`
  - LLM: `llm.generate` (`llm.provider`, `llm.model`, `llm.mode`, `llm.duration_ms`, `llm.outcome`, `llm.usage_reported`, `llm.prompt_tokens`, `llm.completion_tokens`, `llm.total_tokens` — never fabricated when absent)
  - Tools & Retrieval: `tool.invoke` (`tool.name`, `tool.duration_ms`, `tool.status`, `tool.error_code`), `policy.retrieve` (`retrieval.status`, `retrieval.evidence_count`, `retrieval.candidates_evaluated`, `retrieval.duration_ms`)
  - Financial: `approval.evaluate`, `execution.authorize`, `payment.execute`, `payment.verify` (zero sensitive `payment_reference`, `provider_reference`, `idempotency_key`, prompts, or PII).
- **Trace Continuity Across Approval/Resume:** `start_workflow()` persists W3C `origin_traceparent` as a plain string in `SupportWorkflowState["origin_traceparent"]` (never a `ContextVar` or live `Span`). `approve_workflow_and_resume()` and `reject_workflow()` parse it via `parse_traceparent_to_link()` and attach an OTel `Link` on `workflow.resume` / `workflow.reject`.
- **Local Jaeger / Tempo Setup (Optional):**
  ```powershell
  docker run -d --name jaeger -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
  # Set TRACING_ENABLED=true and OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
  ```
- **Tests (`tests/observability/`):** `12 passed` across `test_correlation_context.py`, `test_structured_logging.py`, `test_distributed_tracing.py`, and `test_trace_continuity.py`.

---

## 11. T9.5.4 Implementation Status (Prometheus Metrics & Grafana Dashboards)

- **Module (`app/observability/metrics.py`) & Endpoint (`GET /metrics`):**
  - `ResolveAIMetrics` manages a dedicated `CollectorRegistry` with `METRICS_ENABLED` config (`app/core/config.py`). When disabled, `record_*` calls are no-ops and `GET /metrics` returns HTTP `404`.
  - **Workflow:** `resolveai_workflows_total{status, outcome_category}` (terminal outcomes only — `awaiting_approval` is never counted, preventing double-counting on resume), `resolveai_workflow_duration_seconds{status}` (`0.05..120s`), `resolveai_workflow_escalations_total{reason_category}`, `resolveai_workflow_retries_total{stage}`.
  - **Agents:** `resolveai_agent_executions_total{agent, status}`, `resolveai_agent_duration_seconds{agent}` (`0.01..60s`), `resolveai_agent_errors_total{agent, error_category}`.
  - **LLM:** `resolveai_llm_requests_total{provider, model, status}`, `resolveai_llm_request_duration_seconds{provider, model}` (`0.05..120s`), `resolveai_llm_tokens_total{provider, model, token_type}` (recorded only when integer counts are reported), `resolveai_llm_errors_total{provider, model, error_category}`.
  - **Tools & Retrieval:** `resolveai_tool_calls_total{tool, status}`, `resolveai_tool_duration_seconds{tool}` (`0.001..5s`), `resolveai_tool_errors_total{tool, error_category}`, `resolveai_policy_retrieval_total{status}`, `resolveai_policy_retrieval_duration_seconds` (`0.005..5s`), `resolveai_policy_evidence_count` (`0..20`), `resolveai_policy_candidates_evaluated` (`0..50`).
  - **Approvals & Financial:** `resolveai_approval_requests_total{status}`, `resolveai_approval_wait_duration_seconds{decision}` (`1..86400s`, from persisted `decided_at - created_at`), `resolveai_payment_executions_total{outcome}`, `resolveai_payment_verifications_total{outcome}`, `resolveai_pending_verification_workflows` (gauge).
  - **HTTP API:** `resolveai_http_requests_total{method, path, status_code}`, `resolveai_http_request_duration_seconds{method, path}`.
- **Privacy & Cardinality Policy:** Labels are strictly bounded categories; `customer_id`, `workflow_id`, `ticket_id`, `order_id`, `trace_id`, `payment_reference`, `provider_reference`, and prompts are never used as labels.
- **Grafana Dashboards (`monitoring/grafana/dashboards/`):** `workflow_health.json`, `agent_and_llm_performance.json`, `policy_retrieval.json`, `approval_and_financial_ops.json`, `system_health.json`, with provisioning under `monitoring/grafana/provisioning/` and Prometheus scrape config at `monitoring/prometheus/prometheus.yml`.
- **Local Startup (`docker-compose.yml` `monitoring` profile):**
  ```powershell
  docker compose --profile monitoring up -d
  # Prometheus: http://127.0.0.1:9090 (PROMETHEUS_PORT) | Grafana: http://127.0.0.1:3000 (GRAFANA_PORT)
  ```
- **Known Limitations:** `resolveai_pending_verification_workflows` tracks in-process `PENDING_VERIFICATION` transitions since startup rather than polling the SQLite checkpointer across process restarts.
