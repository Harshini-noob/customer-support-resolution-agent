"""Prometheus runtime metrics for ResolveAI (strictly bounded, PII-free labels)."""

from __future__ import annotations

import threading

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.core.config import settings

_TERMINAL_WORKFLOW_STATUSES: frozenset[str] = frozenset(
    {
        "completed",
        "escalated",
        "failed",
        "needs_information",
        "pending_verification",
        "rejected",
    }
)


def _bound_label(value: str | None, *, default: str = "unknown") -> str:
    """Normalize a bounded category label without PII or high-cardinality IDs."""
    if not isinstance(value, str):
        return default
    cleaned = value.strip().lower()
    if not cleaned:
        return default
    if "@" in cleaned or len(cleaned) > 64:
        return default
    return cleaned


def _normalize_escalation_reason(reason: str | None) -> str:
    if not isinstance(reason, str) or not reason.strip():
        return "other"
    lower = reason.lower()
    if "no relevant" in lower or "no published policy" in lower or "no proposal" in lower:
        return "policy_unavailable"
    if "conflict" in lower:
        return "policy_conflict"
    if "ownership" in lower or "access denied" in lower:
        return "ownership_denied"
    if "unsupported" in lower:
        return "unsupported_action"
    if "tool" in lower or "investigation" in lower:
        return "tool_failure"
    if "insufficient" in lower or "evidence" in lower:
        return "insufficient_evidence"
    return "other"


class ResolveAIMetrics:
    """Thread-safe container for ResolveAI Prometheus metrics."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.registry = CollectorRegistry(auto_describe=True)
        self._lock = threading.Lock()
        self._pending_verification_threads: set[str] = set()

        # Workflow metrics
        self.workflows_total = Counter(
            "resolveai_workflows_total",
            "Total terminal workflow outcomes by status and outcome category.",
            labelnames=("status", "outcome_category"),
            registry=self.registry,
        )
        self.workflow_duration_seconds = Histogram(
            "resolveai_workflow_duration_seconds",
            "End-to-end workflow execution duration in seconds.",
            labelnames=("status",),
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
            registry=self.registry,
        )
        self.workflow_escalations_total = Counter(
            "resolveai_workflow_escalations_total",
            "Total escalated workflows by safe escalation category.",
            labelnames=("reason_category",),
            registry=self.registry,
        )
        self.workflow_retries_total = Counter(
            "resolveai_workflow_retries_total",
            "Total workflow node retries by stage.",
            labelnames=("stage",),
            registry=self.registry,
        )

        # Agent metrics
        self.agent_executions_total = Counter(
            "resolveai_agent_executions_total",
            "Total agent executions by agent and status.",
            labelnames=("agent", "status"),
            registry=self.registry,
        )
        self.agent_duration_seconds = Histogram(
            "resolveai_agent_duration_seconds",
            "Agent execution duration in seconds.",
            labelnames=("agent",),
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0),
            registry=self.registry,
        )
        self.agent_errors_total = Counter(
            "resolveai_agent_errors_total",
            "Total agent errors by agent and safe error category.",
            labelnames=("agent", "error_category"),
            registry=self.registry,
        )

        # LLM metrics
        self.llm_requests_total = Counter(
            "resolveai_llm_requests_total",
            "Total LLM requests by provider, model, and status.",
            labelnames=("provider", "model", "status"),
            registry=self.registry,
        )
        self.llm_request_duration_seconds = Histogram(
            "resolveai_llm_request_duration_seconds",
            "LLM request duration in seconds.",
            labelnames=("provider", "model"),
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0, 120.0),
            registry=self.registry,
        )
        self.llm_tokens_total = Counter(
            "resolveai_llm_tokens_total",
            "Total provider-reported LLM tokens by provider, model, and token_type.",
            labelnames=("provider", "model", "token_type"),
            registry=self.registry,
        )
        self.llm_errors_total = Counter(
            "resolveai_llm_errors_total",
            "Total LLM errors by provider, model, and error category.",
            labelnames=("provider", "model", "error_category"),
            registry=self.registry,
        )

        # Tool metrics
        self.tool_calls_total = Counter(
            "resolveai_tool_calls_total",
            "Total tool invocations by tool and result status.",
            labelnames=("tool", "status"),
            registry=self.registry,
        )
        self.tool_duration_seconds = Histogram(
            "resolveai_tool_duration_seconds",
            "Tool invocation duration in seconds.",
            labelnames=("tool",),
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0),
            registry=self.registry,
        )
        self.tool_errors_total = Counter(
            "resolveai_tool_errors_total",
            "Total tool errors by tool and safe error category.",
            labelnames=("tool", "error_category"),
            registry=self.registry,
        )

        # Retrieval metrics
        self.policy_retrieval_total = Counter(
            "resolveai_policy_retrieval_total",
            "Total policy retrieval operations by status.",
            labelnames=("status",),
            registry=self.registry,
        )
        self.policy_retrieval_duration_seconds = Histogram(
            "resolveai_policy_retrieval_duration_seconds",
            "Policy retrieval duration in seconds.",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.policy_evidence_count = Histogram(
            "resolveai_policy_evidence_count",
            "Number of policy evidence chunks returned per retrieval.",
            buckets=(0, 1, 2, 3, 5, 10, 20),
            registry=self.registry,
        )
        self.policy_candidates_evaluated = Histogram(
            "resolveai_policy_candidates_evaluated",
            "Number of candidate policy chunks evaluated per retrieval.",
            buckets=(0, 1, 3, 5, 10, 20, 50),
            registry=self.registry,
        )

        # Approval and execution metrics
        self.approval_requests_total = Counter(
            "resolveai_approval_requests_total",
            "Total approval request lifecycle transitions by status.",
            labelnames=("status",),
            registry=self.registry,
        )
        self.approval_wait_duration_seconds = Histogram(
            "resolveai_approval_wait_duration_seconds",
            "Wait duration in seconds between approval submission and reviewer decision.",
            labelnames=("decision",),
            buckets=(1.0, 5.0, 30.0, 60.0, 300.0, 900.0, 3600.0, 14400.0, 86400.0),
            registry=self.registry,
        )
        self.payment_executions_total = Counter(
            "resolveai_payment_executions_total",
            "Total payment execution attempts by outcome.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.payment_verifications_total = Counter(
            "resolveai_payment_verifications_total",
            "Total payment verification checks by outcome.",
            labelnames=("outcome",),
            registry=self.registry,
        )
        self.pending_verification_workflows = Gauge(
            "resolveai_pending_verification_workflows",
            "Current number of workflows outstanding in PENDING_VERIFICATION.",
            registry=self.registry,
        )

        # HTTP API metrics
        self.http_requests_total = Counter(
            "resolveai_http_requests_total",
            "Total HTTP requests by method, path, and status_code.",
            labelnames=("method", "path", "status_code"),
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "resolveai_http_request_duration_seconds",
            "HTTP request duration in seconds.",
            labelnames=("method", "path"),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0),
            registry=self.registry,
        )

    def record_workflow_outcome(
        self,
        *,
        thread_id: str,
        status: str,
        duration_seconds: float,
        outcome_category: str = "standard",
        escalation_reason: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        norm_status = _bound_label(status)
        if norm_status not in _TERMINAL_WORKFLOW_STATUSES:
            # Never count intermediate paused states (e.g. awaiting_approval) as terminal
            return
        self.workflows_total.labels(
            status=norm_status,
            outcome_category=_bound_label(outcome_category),
        ).inc()
        self.workflow_duration_seconds.labels(status=norm_status).observe(
            max(0.0, float(duration_seconds))
        )
        if norm_status == "escalated":
            self.workflow_escalations_total.labels(
                reason_category=_normalize_escalation_reason(escalation_reason)
            ).inc()
        with self._lock:
            if norm_status == "pending_verification":
                self._pending_verification_threads.add(thread_id)
            else:
                self._pending_verification_threads.discard(thread_id)
            self.pending_verification_workflows.set(len(self._pending_verification_threads))

    def record_workflow_retry(self, stage: str) -> None:
        if not self.enabled:
            return
        self.workflow_retries_total.labels(stage=_bound_label(stage)).inc()

    def record_agent_execution(
        self,
        *,
        agent: str,
        status: str,
        duration_seconds: float,
        error_category: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        a = _bound_label(agent)
        s = _bound_label(status)
        self.agent_executions_total.labels(agent=a, status=s).inc()
        self.agent_duration_seconds.labels(agent=a).observe(max(0.0, float(duration_seconds)))
        if error_category:
            self.agent_errors_total.labels(
                agent=a, error_category=_bound_label(error_category)
            ).inc()

    def record_llm_request(
        self,
        *,
        provider: str,
        model: str,
        status: str,
        duration_seconds: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        error_category: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        p = _bound_label(provider)
        m = _bound_label(model)
        s = _bound_label(status)
        self.llm_requests_total.labels(provider=p, model=m, status=s).inc()
        self.llm_request_duration_seconds.labels(provider=p, model=m).observe(
            max(0.0, float(duration_seconds))
        )
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens >= 0:
            self.llm_tokens_total.labels(provider=p, model=m, token_type="prompt").inc(
                prompt_tokens
            )
        if (
            isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and completion_tokens >= 0
        ):
            self.llm_tokens_total.labels(provider=p, model=m, token_type="completion").inc(
                completion_tokens
            )
        if error_category:
            self.llm_errors_total.labels(
                provider=p, model=m, error_category=_bound_label(error_category)
            ).inc()

    def record_tool_call(
        self,
        *,
        tool: str,
        status: str,
        duration_seconds: float,
        error_category: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        t = _bound_label(tool)
        s = _bound_label(status)
        self.tool_calls_total.labels(tool=t, status=s).inc()
        self.tool_duration_seconds.labels(tool=t).observe(max(0.0, float(duration_seconds)))
        if error_category:
            self.tool_errors_total.labels(
                tool=t, error_category=_bound_label(error_category)
            ).inc()

    def record_policy_retrieval(
        self,
        *,
        status: str,
        duration_seconds: float,
        evidence_count: int,
        candidates_evaluated: int,
    ) -> None:
        if not self.enabled:
            return
        self.policy_retrieval_total.labels(status=_bound_label(status)).inc()
        self.policy_retrieval_duration_seconds.observe(max(0.0, float(duration_seconds)))
        self.policy_evidence_count.observe(max(0, int(evidence_count)))
        self.policy_candidates_evaluated.observe(max(0, int(candidates_evaluated)))

    def record_approval_transition(
        self,
        *,
        status: str,
        wait_duration_seconds: float | None = None,
    ) -> None:
        if not self.enabled:
            return
        norm_status = _bound_label(status)
        self.approval_requests_total.labels(status=norm_status).inc()
        if wait_duration_seconds is not None and norm_status in ("approved", "rejected"):
            self.approval_wait_duration_seconds.labels(decision=norm_status).observe(
                max(0.0, float(wait_duration_seconds))
            )

    def record_payment_execution(self, outcome: str) -> None:
        if not self.enabled:
            return
        self.payment_executions_total.labels(outcome=_bound_label(outcome)).inc()

    def record_payment_verification(self, outcome: str) -> None:
        if not self.enabled:
            return
        self.payment_verifications_total.labels(outcome=_bound_label(outcome)).inc()

    def record_http_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        if not self.enabled:
            return
        m = _bound_label(method)
        p = _bound_label(path)
        self.http_requests_total.labels(
            method=m, path=p, status_code=str(status_code)
        ).inc()
        self.http_request_duration_seconds.labels(method=m, path=p).observe(
            max(0.0, float(duration_seconds))
        )


_METRICS_LOCK = threading.Lock()
_METRICS_INSTANCE: ResolveAIMetrics | None = None


def get_metrics() -> ResolveAIMetrics:
    """Return the singleton ResolveAIMetrics instance."""
    global _METRICS_INSTANCE
    with _METRICS_LOCK:
        if _METRICS_INSTANCE is None:
            _METRICS_INSTANCE = ResolveAIMetrics(enabled=settings.METRICS_ENABLED)
        return _METRICS_INSTANCE


def reset_metrics_for_tests(*, enabled: bool = True) -> ResolveAIMetrics:
    """Create a fresh isolated ResolveAIMetrics registry for tests."""
    global _METRICS_INSTANCE
    with _METRICS_LOCK:
        _METRICS_INSTANCE = ResolveAIMetrics(enabled=enabled)
        return _METRICS_INSTANCE


def generate_metrics_exposition() -> tuple[bytes, str]:
    """Render Prometheus exposition bytes and content-type header."""
    metrics = get_metrics()
    return generate_latest(metrics.registry), CONTENT_TYPE_LATEST
