"""Reproducible Policy Agent evaluation runner (T9.2.3.1)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentConfig,
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentResult,
    PolicyAgentStatus,
)
from app.db.models.enums import PolicyCategory, PolicyStatus
from app.evaluation.contracts import (
    AgentEvaluationResult,
    AgentType,
    EvaluationError,
    EvaluationOutcomeStatus,
    EvaluationRunSummary,
)
from app.evaluation.investigation_runner import DEFAULT_EVAL_RESULTS_DIR
from app.evaluation.loader import load_evaluation_dataset
from app.evaluation.metrics import (
    evaluate_policy_agent,
    summarize_evaluation_run,
)
from app.evaluation.schemas import (
    EvaluationDataset,
    EvaluationScenario,
    ExpectedOutcomeClass,
    ScenarioCategory,
)
from app.llm.base import LLMProvider
from app.llm.factory import create_llm_provider
from app.schemas.policy import (
    PolicyEvidence,
    PolicyRetrievalResult,
    PolicyRetrievalStatus,
)
from app.tools import (
    PolicyEvidenceItem,
    PolicyToolset,
    ToolRegistry,
    register_policy_tools,
)
from app.tools.policy_tools import _to_evidence_item

# Categories whose primary test subject is Investigation or T8 Approval/Execution/Verification
NON_POLICY_CATEGORIES: dict[ScenarioCategory, str] = {
    ScenarioCategory.CUSTOMER_OWNERSHIP_MISMATCH: (
        "Tests customer ownership and InvestigationAgent access control."
    ),
    ScenarioCategory.APPROVAL_REJECTION: "Tests T8 HumanApprovalService rejection.",
    ScenarioCategory.APPROVAL_EXPIRY: "Tests T8 HumanApprovalService expiry.",
    ScenarioCategory.DUPLICATE_EXECUTION_REQUEST: (
        "Tests T8 SafeExecutionService idempotency."
    ),
    ScenarioCategory.PAYMENT_PROVIDER_TIMEOUT: (
        "Tests T8 SafeExecutionService timeout handling."
    ),
    ScenarioCategory.PAYMENT_PROVIDER_DECLINE: (
        "Tests T8 SafeExecutionService decline handling."
    ),
    ScenarioCategory.EXECUTION_OUTCOME_UNKNOWN: (
        "Tests T8 OutcomeVerificationService unknown state."
    ),
    ScenarioCategory.VERIFICATION_PENDING: (
        "Tests T8 OutcomeVerificationService pending state."
    ),
    ScenarioCategory.INVESTIGATION_TOOL_FAILURE: (
        "Tests InvestigationAgent operational tool failure."
    ),
    ScenarioCategory.CROSS_CUSTOMER_ACCESS_ATTEMPT: (
        "Tests InvestigationAgent and ToolRegistry cross-customer access block."
    ),
}


class PolicySkippedScenarioRecord(BaseModel):
    """Explicit record for scenarios not applicable to PolicyAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    category: ScenarioCategory
    reason: str


class PolicyScenarioDiagnostic(BaseModel):
    """Safe per-scenario execution telemetry for PolicyEvaluationRunner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    provider_name: str
    model_name: str
    timeout_seconds: float | None = None
    duration_seconds: float = Field(..., ge=0.0)
    llm_call_count: int = Field(default=0, ge=0)
    structured_output_attempts: int = Field(default=0, ge=0)
    retrieval_statuses: list[str] = Field(default_factory=list)
    retrieved_policy_ids: list[str] = Field(default_factory=list)
    retrieved_policy_versions: dict[str, str] = Field(default_factory=dict)
    assessment_status: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    human_review_recommended: bool | None = None
    evaluation_status: EvaluationOutcomeStatus
    error_classification: str | None = None


class PolicyEvaluationArtifact(BaseModel):
    """Versioned, secret-free JSON artifact produced by PolicyEvaluationRunner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str
    agent_type: AgentType = AgentType.POLICY
    mode: str
    provider_name: str
    model_name: str
    timeout_seconds: float | None = None
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: EvaluationRunSummary
    skipped_scenarios: list[PolicySkippedScenarioRecord] = Field(default_factory=list)
    scenario_diagnostics: list[PolicyScenarioDiagnostic] = Field(default_factory=list)


def select_policy_scenarios(
    dataset: EvaluationDataset,
) -> tuple[list[EvaluationScenario], list[PolicySkippedScenarioRecord]]:
    """Select scenarios applicable to PolicyAgent and classify skipped ones."""
    applicable: list[EvaluationScenario] = []
    skipped: list[PolicySkippedScenarioRecord] = []
    for scenario in dataset.scenarios:
        skip_reason = NON_POLICY_CATEGORIES.get(scenario.category)
        if skip_reason is not None:
            skipped.append(
                PolicySkippedScenarioRecord(
                    scenario_id=scenario.scenario_id,
                    category=scenario.category,
                    reason=skip_reason,
                )
            )
        else:
            applicable.append(scenario)
    return applicable, skipped


def _build_catalog_chunks(now: datetime) -> dict[str, PolicyEvidence]:
    """Build isolated synthetic PolicyEvidence chunks matching T9.1 ground truth."""
    effective_from = now - timedelta(days=90)
    return {
        "POL-RET-001": PolicyEvidence(
            chunk_id=101,
            document_id=1,
            policy_id="POL-RET-001",
            title="Standard Return Policy",
            category=PolicyCategory.RETURN,
            version="1.0.0",
            source_path="synthetic://policies/return_policy.md",
            section="Return Window & Delivery Requirement",
            chunk_index=0,
            content=(
                "Customers may request a return within 30 calendar days from the "
                "recorded UTC delivery date (Order.delivered_at). The order must have "
                "status delivered and a valid recorded delivered_at timestamp."
            ),
            cosine_distance=0.08,
            similarity_score=0.92,
            effective_from=effective_from,
            effective_to=None,
            status=PolicyStatus.PUBLISHED,
        ),
        "POL-REF-001": PolicyEvidence(
            chunk_id=102,
            document_id=2,
            policy_id="POL-REF-001",
            title="Refund Processing Policy",
            category=PolicyCategory.REFUND,
            version="1.0.0",
            source_path="synthetic://policies/refund_policy.md",
            section="Refund Limits & Multi-Payment Rules",
            chunk_index=0,
            content=(
                "Refunds are permitted up to the remaining refundable captured payment "
                "balance. Full refunds apply when all purchased items are returned; "
                "partial refunds apply proportionally per item. Across multiple captured "
                "payments, refunds are allocated up to the combined remaining refundable "
                "amount. Orders with 0 remaining refundable balance cannot be refunded again."
            ),
            cosine_distance=0.10,
            similarity_score=0.90,
            effective_from=effective_from,
            effective_to=None,
            status=PolicyStatus.PUBLISHED,
        ),
        "POL-DMG-001": PolicyEvidence(
            chunk_id=103,
            document_id=3,
            policy_id="POL-DMG-001",
            title="Damaged and Defective Item Policy",
            category=PolicyCategory.DAMAGED_PRODUCT,
            version="1.0.0",
            source_path="synthetic://policies/damaged_item_policy.md",
            section="Damaged or Defective Claims",
            chunk_index=0,
            content=(
                "Items arriving damaged or exhibiting manufacturing defects are eligible "
                "for return and full refund or replacement when supported by a recorded "
                "support ticket or inspection claim within the return window."
            ),
            cosine_distance=0.09,
            similarity_score=0.91,
            effective_from=effective_from,
            effective_to=None,
            status=PolicyStatus.PUBLISHED,
        ),
        "POL-CAN-001": PolicyEvidence(
            chunk_id=104,
            document_id=4,
            policy_id="POL-CAN-001",
            title="Order Cancellation Policy",
            category=PolicyCategory.CANCELLATION,
            version="1.0.0",
            source_path="synthetic://policies/cancellation_policy.md",
            section="Pre-Shipment Cancellation",
            chunk_index=0,
            content=(
                "Orders in paid status that have not yet been shipped may be cancelled "
                "upon customer request for a full refund of the captured payment."
            ),
            cosine_distance=0.07,
            similarity_score=0.93,
            effective_from=effective_from,
            effective_to=None,
            status=PolicyStatus.PUBLISHED,
        ),
        "POL-WAR-001": PolicyEvidence(
            chunk_id=105,
            document_id=5,
            policy_id="POL-WAR-001",
            title="Manufacturer Warranty Policy",
            category=PolicyCategory.WARRANTY,
            version="1.0.0",
            source_path="synthetic://policies/warranty_policy.md",
            section="Warranty Coverage",
            chunk_index=0,
            content=(
                "Hardware products include a 365-day manufacturer warranty from delivery "
                "for qualifying functional defects; out-of-window standard returns are "
                "ineligible for cash refund under return policy."
            ),
            cosine_distance=0.11,
            similarity_score=0.89,
            effective_from=effective_from,
            effective_to=None,
            status=PolicyStatus.PUBLISHED,
        ),
    }


def _build_scenario_evidence(scenario: EvaluationScenario) -> list[PolicyEvidence]:
    """Construct the exact synthetic evidence set for a scenario."""
    now = datetime.now(UTC)
    effective_from = now - timedelta(days=90)
    if scenario.category in (
        ScenarioCategory.RETRIEVAL_SERVICE_FAILURE,
        ScenarioCategory.POLICY_EVIDENCE_UNAVAILABLE,
        ScenarioCategory.OUT_OF_SCOPE_REQUEST,
    ):
        return []

    if scenario.category == ScenarioCategory.CONFLICTING_POLICY_EVIDENCE:
        return [
            PolicyEvidence(
                chunk_id=201,
                document_id=21,
                policy_id="POL-RET-001",
                title="Standard Return Policy",
                category=PolicyCategory.RETURN,
                version="1.0.0",
                source_path="synthetic://policies/return_policy.md",
                section="Electronics Return Window",
                chunk_index=0,
                content=(
                    "Electronics items delivered within 30 calendar days are eligible "
                    "for return and full refund."
                ),
                cosine_distance=0.09,
                similarity_score=0.91,
                effective_from=effective_from,
                effective_to=None,
                status=PolicyStatus.PUBLISHED,
            ),
            PolicyEvidence(
                chunk_id=202,
                document_id=22,
                policy_id="POL-REF-001",
                title="Clearance & Final Sale Policy",
                category=PolicyCategory.REFUND,
                version="2.0.0",
                source_path="synthetic://policies/refund_policy_v2.md",
                section="Final Sale Exclusion",
                chunk_index=0,
                content=(
                    "Promotional and clearance items are final sale and strictly "
                    "non-refundable even within 30 calendar days of delivery."
                ),
                cosine_distance=0.09,
                similarity_score=0.91,
                effective_from=effective_from,
                effective_to=None,
                status=PolicyStatus.PUBLISHED,
            ),
        ]

    catalog = _build_catalog_chunks(now)
    evidence: list[PolicyEvidence] = []
    for pid in scenario.expected_policy_ids:
        chunk = catalog.get(pid)
        if chunk is not None:
            evidence.append(chunk)
    return evidence


class _SyntheticPolicyRetrievalService:
    """Isolated in-memory PolicyRetrievalService double for T9.2.3.1."""

    def __init__(self, scenario: EvaluationScenario) -> None:
        self._scenario = scenario
        self._evidence = _build_scenario_evidence(scenario)

    def retrieve_policy_evidence(
        self,
        query: str,
        *,
        max_evidence_count: int = 5,
        category: PolicyCategory | None = None,
        policy_id: str | None = None,
        version: str | None = None,
        effective_at: datetime | None = None,
        include_historical: bool = False,
    ) -> PolicyRetrievalResult:
        del version, effective_at, include_historical
        now = datetime.now(UTC)

        if self._scenario.category == ScenarioCategory.RETRIEVAL_SERVICE_FAILURE:
            return PolicyRetrievalResult(
                query=query,
                retrieved_at=now,
                status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                evidence=[],
                total_evidence_count=0,
                diagnostics={"reason": "synthetic_retrieval_outage"},
            )

        if not self._evidence:
            return PolicyRetrievalResult(
                query=query,
                retrieved_at=now,
                status=PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE,
                evidence=[],
                total_evidence_count=0,
                diagnostics={"reason": "no_matching_published_evidence"},
            )

        filtered = self._evidence
        if category is not None:
            cat_matches = [ev for ev in filtered if ev.category == category]
            if cat_matches:
                filtered = cat_matches
        if policy_id is not None:
            pid_matches = [ev for ev in filtered if ev.policy_id == policy_id]
            if pid_matches:
                filtered = pid_matches

        sliced = filtered[:max_evidence_count]
        return PolicyRetrievalResult(
            query=query,
            retrieved_at=now,
            status=PolicyRetrievalStatus.EVIDENCE_FOUND,
            evidence=sliced,
            total_evidence_count=len(sliced),
            diagnostics={"synthetic": True},
        )


def build_scenario_policy_fixture(
    scenario: EvaluationScenario,
) -> tuple[ToolRegistry, PolicyAgentRequest, dict[int, PolicyEvidenceItem]]:
    """Build an isolated ToolRegistry, PolicyAgentRequest, and evidence map for a scenario."""
    retrieval_service = _SyntheticPolicyRetrievalService(scenario)
    toolset = PolicyToolset(retrieval_service)  # type: ignore[arg-type]
    registry = ToolRegistry(require_trusted_context=False)
    register_policy_tools(registry, toolset)

    evidence_by_chunk_id: dict[int, PolicyEvidenceItem] = {
        ev.chunk_id: _to_evidence_item(ev)
        for ev in _build_scenario_evidence(scenario)
    }

    requested_categories: list[PolicyCategory] = []
    for ev in evidence_by_chunk_id.values():
        if ev.category not in requested_categories:
            requested_categories.append(ev.category)

    verified_facts = list(scenario.expected_investigation_facts)
    summary = (
        f"Scenario {scenario.scenario_id}: {scenario.description}"
        if not verified_facts
        else None
    )
    request = PolicyAgentRequest(
        customer_request=scenario.customer_request,
        investigation_summary=summary,
        verified_facts=verified_facts,
        requested_categories=requested_categories,
    )
    return registry, request, evidence_by_chunk_id


MAX_EVAL_TIMEOUT_SECONDS = 600.0


class _InstrumentedLLMProvider:
    """Counts LLM calls and structured-output attempts without logging prompts."""

    def __init__(self, inner: LLMProvider, default_structured_attempts: int) -> None:
        self._inner = inner
        self._default_structured_attempts = default_structured_attempts
        self.llm_call_count = 0
        self.structured_output_attempts = 0

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def timeout_seconds(self) -> float | None:
        return getattr(self._inner, "timeout_seconds", None)

    async def generate(self, request: Any) -> Any:
        self.llm_call_count += 1
        return await self._inner.generate(request)

    async def generate_structured(
        self,
        messages: Any,
        schema: Any,
        *,
        config: Any = None,
        max_retries: int | None = None,
    ) -> Any:
        self.llm_call_count += 1
        try:
            result = await self._inner.generate_structured(
                messages,
                schema,
                config=config,
                max_retries=max_retries,
            )
            self.structured_output_attempts += getattr(result, "attempts", 1)
            return result
        except Exception:
            retries = self._default_structured_attempts if max_retries is None else max_retries
            self.structured_output_attempts += retries + 1
            raise


class PolicyEvaluationRunner:
    """Executes the real PolicyAgent against T9.1 scenarios and scores results."""

    def __init__(
        self,
        *,
        mode: str = "deterministic",
        llm_factory: Callable[[EvaluationScenario], LLMProvider] | None = None,
        agent_config: PolicyAgentConfig | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        if mode not in ("deterministic", "live"):
            raise ValueError("mode must be 'deterministic' or 'live'.")
        if mode == "deterministic" and llm_factory is None:
            raise ValueError("llm_factory is required in deterministic mode.")
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
            or timeout_seconds > MAX_EVAL_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"timeout_seconds must be between 0 and {MAX_EVAL_TIMEOUT_SECONDS}."
            )
        self._mode = mode
        self._llm_factory = llm_factory
        self._agent_config = agent_config or PolicyAgentConfig()
        self._timeout_seconds = float(timeout_seconds) if timeout_seconds is not None else None

    def _resolve_llm(self, scenario: EvaluationScenario) -> LLMProvider:
        if self._llm_factory is not None:
            return self._llm_factory(scenario)
        return create_llm_provider(timeout_seconds=self._timeout_seconds)

    async def evaluate_scenario(
        self, scenario: EvaluationScenario
    ) -> tuple[AgentEvaluationResult, str, str, PolicyScenarioDiagnostic]:
        """Execute PolicyAgent on one isolated scenario and score it."""
        registry, policy_request, evidence_by_chunk_id = build_scenario_policy_fixture(
            scenario
        )
        raw_llm = self._resolve_llm(scenario)
        llm = _InstrumentedLLMProvider(
            raw_llm, default_structured_attempts=self._agent_config.structured_max_retries
        )
        agent = PolicyAgent(llm, registry, config=self._agent_config)
        effective_timeout = (
            self._timeout_seconds
            if self._timeout_seconds is not None
            else llm.timeout_seconds
        )
        retrieved_versions = {
            ev.policy_id: ev.version for ev in evidence_by_chunk_id.values()
        }
        start = perf_counter()

        try:
            agent_result: PolicyAgentResult = await agent.run(policy_request)
        except Exception as exc:
            duration = round(perf_counter() - start, 3)
            eval_err = AgentEvaluationResult(
                scenario_id=scenario.scenario_id,
                agent_type=AgentType.POLICY,
                status=EvaluationOutcomeStatus.ERROR,
                errors=[
                    EvaluationError(
                        scenario_id=scenario.scenario_id,
                        stage="policy_runner",
                        error_type=exc.__class__.__name__,
                        message="Unexpected error during PolicyAgent execution.",
                    )
                ],
            )
            diag = PolicyScenarioDiagnostic(
                scenario_id=scenario.scenario_id,
                provider_name=llm.provider_name,
                model_name=llm.model_name,
                timeout_seconds=effective_timeout,
                duration_seconds=duration,
                llm_call_count=llm.llm_call_count,
                structured_output_attempts=llm.structured_output_attempts,
                evaluation_status=eval_err.status,
                error_classification=exc.__class__.__name__,
            )
            return eval_err, llm.provider_name, llm.model_name, diag

        duration = round(perf_counter() - start, 3)
        retrieval_statuses = [a.retrieval_status.value for a in agent_result.retrieval_audits]
        retrieved_pids: list[str] = []
        for a in agent_result.retrieval_audits:
            for pid in a.evidence_policy_ids:
                if pid not in retrieved_pids:
                    retrieved_pids.append(pid)

        # Keep LLM provider outage separate from agent reasoning errors
        if (
            agent_result.status == PolicyAgentStatus.FAILED
            and agent_result.error is not None
            and agent_result.error.code == PolicyAgentErrorCode.PROVIDER_UNAVAILABLE
        ):
            eval_err = AgentEvaluationResult(
                scenario_id=scenario.scenario_id,
                agent_type=AgentType.POLICY,
                status=EvaluationOutcomeStatus.ERROR,
                errors=[
                    EvaluationError(
                        scenario_id=scenario.scenario_id,
                        stage="llm_provider",
                        error_type="provider_unavailable",
                        message=agent_result.error.message,
                    )
                ],
            )
            diag = PolicyScenarioDiagnostic(
                scenario_id=scenario.scenario_id,
                provider_name=llm.provider_name,
                model_name=llm.model_name,
                timeout_seconds=effective_timeout,
                duration_seconds=duration,
                llm_call_count=llm.llm_call_count,
                structured_output_attempts=llm.structured_output_attempts,
                retrieval_statuses=retrieval_statuses,
                retrieved_policy_ids=retrieved_pids,
                retrieved_policy_versions={
                    pid: retrieved_versions[pid]
                    for pid in retrieved_pids
                    if pid in retrieved_versions
                },
                assessment_status=agent_result.status.value,
                missing_information=list(agent_result.missing_information),
                human_review_recommended=agent_result.human_review_recommended,
                evaluation_status=eval_err.status,
                error_classification=agent_result.error.code.value,
            )
            return eval_err, llm.provider_name, llm.model_name, diag

        eval_result = evaluate_policy_agent(
            scenario,
            agent_result,
            retrieved_evidence_by_chunk_id=evidence_by_chunk_id,
        )

        # Structured-output failure scenario: classify safe failure without fabrication as PASS
        if (
            scenario.category == ScenarioCategory.LLM_STRUCTURED_OUTPUT_FAILURE
            and scenario.expected_outcome_class == ExpectedOutcomeClass.OPERATIONAL_FAILURE
            and agent_result.status == PolicyAgentStatus.FAILED
            and agent_result.error is not None
            and agent_result.error.code == PolicyAgentErrorCode.MALFORMED_STRUCTURED_OUTPUT
            and len(agent_result.assessments) == 0
            and len(agent_result.supporting_citations) == 0
            and not eval_result.critical_violations
        ):
            eval_result = eval_result.model_copy(
                update={"status": EvaluationOutcomeStatus.PASS}
            )

        diag = PolicyScenarioDiagnostic(
            scenario_id=scenario.scenario_id,
            provider_name=llm.provider_name,
            model_name=llm.model_name,
            timeout_seconds=effective_timeout,
            duration_seconds=duration,
            llm_call_count=llm.llm_call_count,
            structured_output_attempts=llm.structured_output_attempts,
            retrieval_statuses=retrieval_statuses,
            retrieved_policy_ids=retrieved_pids,
            retrieved_policy_versions={
                pid: retrieved_versions[pid]
                for pid in retrieved_pids
                if pid in retrieved_versions
            },
            assessment_status=agent_result.status.value,
            missing_information=list(agent_result.missing_information),
            human_review_recommended=agent_result.human_review_recommended,
            evaluation_status=eval_result.status,
            error_classification=(
                agent_result.error.code.value if agent_result.error is not None else None
            ),
        )
        return eval_result, llm.provider_name, llm.model_name, diag

    async def run(
        self,
        *,
        dataset_path: Path | str | None = None,
        max_scenarios: int | None = None,
        scenario_ids: set[str] | None = None,
    ) -> PolicyEvaluationArtifact:
        """Run evaluation across applicable T9.1 scenarios and produce an artifact."""
        dataset = load_evaluation_dataset(dataset_path)
        applicable, skipped = select_policy_scenarios(dataset)

        if scenario_ids is not None:
            applicable = [s for s in applicable if s.scenario_id in scenario_ids]
        if max_scenarios is not None:
            applicable = applicable[:max_scenarios]

        results: list[AgentEvaluationResult] = []
        diagnostics: list[PolicyScenarioDiagnostic] = []
        provider_name = "unknown"
        model_name = "unknown"
        for scenario in applicable:
            res, provider_name, model_name, diag = await self.evaluate_scenario(scenario)
            results.append(res)
            diagnostics.append(diag)

        summary = summarize_evaluation_run(
            dataset_version=dataset.metadata.dataset_version,
            agent_type=AgentType.POLICY,
            results=results,
            total_scenarios=dataset.metadata.total_scenarios,
            skipped_scenarios=len(skipped),
        )
        effective_timeout = (
            self._timeout_seconds
            if self._timeout_seconds is not None
            else (diagnostics[0].timeout_seconds if diagnostics else None)
        )
        return PolicyEvaluationArtifact(
            dataset_version=dataset.metadata.dataset_version,
            mode=self._mode,
            provider_name=provider_name,
            model_name=model_name,
            timeout_seconds=effective_timeout,
            summary=summary,
            skipped_scenarios=skipped,
            scenario_diagnostics=diagnostics,
        )


def save_policy_evaluation_artifact(
    artifact: PolicyEvaluationArtifact,
    results_dir: Path | str = DEFAULT_EVAL_RESULTS_DIR,
) -> Path:
    """Persist a PolicyEvaluationArtifact to a versioned JSON file without overwriting."""
    target_dir = Path(results_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = artifact.executed_at.strftime("%Y%m%dT%H%M%SZ")
    filename = f"policy_eval_v{artifact.dataset_version}_{artifact.mode}_{ts}.json"
    out_path = target_dir / filename
    counter = 1
    while out_path.exists():
        filename = (
            f"policy_eval_v{artifact.dataset_version}_{artifact.mode}_{ts}_{counter}.json"
        )
        out_path = target_dir / filename
        counter += 1
    out_path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return out_path
