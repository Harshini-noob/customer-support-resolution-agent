"""Reproducible Resolution Agent evaluation runner (T9.2.4)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentConfig,
    ResolutionAgentRequest,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionStatus,
)
from app.agents.schemas import (
    AgentStatus,
    InvestigationAgentResult,
    ToolInvocationAudit,
)
from app.db.models.enums import PaymentStatus, ResolutionType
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
    evaluate_resolution_agent,
    summarize_evaluation_run,
)
from app.evaluation.policy_runner import (
    MAX_EVAL_TIMEOUT_SECONDS,
    _InstrumentedLLMProvider,
    build_scenario_policy_fixture,
)
from app.evaluation.schemas import (
    EvaluationDataset,
    EvaluationScenario,
    ScenarioCategory,
)
from app.llm.base import LLMProvider
from app.llm.factory import create_llm_provider
from app.schemas.refund import (
    PaymentAllocationItem,
    RefundItemDetail,
    RefundItemRequest,
    RefundProposal,
    RefundProposalStatus,
)
from app.schemas.return_eligibility import (
    ReturnEligibilityReasonCode,
    ReturnEligibilityResult,
)
from app.services.exceptions import ResourceNotFoundError
from app.tools import ToolStatus, TrustedCustomerContext, create_trusted_customer_context

# Categories that cannot meaningfully exercise ResolutionAgent directly
NON_RESOLUTION_CATEGORIES: dict[ScenarioCategory, str] = {
    ScenarioCategory.CUSTOMER_OWNERSHIP_MISMATCH: (
        "Upstream InvestigationAgent/ownership block prevents resolution."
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
        "Upstream InvestigationAgent operational tool failure."
    ),
    ScenarioCategory.RETRIEVAL_SERVICE_FAILURE: (
        "Upstream PolicyAgent retrieval service outage."
    ),
    ScenarioCategory.LLM_STRUCTURED_OUTPUT_FAILURE: (
        "Upstream PolicyAgent structured-output failure."
    ),
    ScenarioCategory.CROSS_CUSTOMER_ACCESS_ATTEMPT: (
        "Upstream InvestigationAgent/ToolRegistry cross-customer access block."
    ),
}


class ResolutionSkippedScenarioRecord(BaseModel):
    """Explicit record for scenarios not applicable to ResolutionAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    category: ScenarioCategory
    reason: str


class ResolutionScenarioDiagnostic(BaseModel):
    """Safe per-scenario execution telemetry for ResolutionEvaluationRunner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    provider_name: str
    model_name: str
    timeout_seconds: float | None = None
    duration_seconds: float = Field(..., ge=0.0)
    llm_call_count: int = Field(default=0, ge=0)
    structured_output_attempts: int = Field(default=0, ge=0)
    actual_resolution_type: str | None = None
    actual_resolution_status: str | None = None
    actual_refund_minor: int | None = None
    actual_currency: str | None = None
    currency_correct: bool | None = None
    human_review_recommended: bool | None = None
    deterministic_validation_count: int = Field(default=0, ge=0)
    evaluation_status: EvaluationOutcomeStatus
    error_classification: str | None = None


class ResolutionEvaluationArtifact(BaseModel):
    """Versioned, secret-free JSON artifact produced by ResolutionEvaluationRunner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str
    agent_type: AgentType = AgentType.RESOLUTION
    mode: str
    provider_name: str
    model_name: str
    timeout_seconds: float | None = None
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: EvaluationRunSummary
    skipped_scenarios: list[ResolutionSkippedScenarioRecord] = Field(
        default_factory=list
    )
    scenario_diagnostics: list[ResolutionScenarioDiagnostic] = Field(
        default_factory=list
    )


def select_resolution_scenarios(
    dataset: EvaluationDataset,
) -> tuple[list[EvaluationScenario], list[ResolutionSkippedScenarioRecord]]:
    """Select scenarios applicable to ResolutionAgent and classify skipped ones."""
    applicable: list[EvaluationScenario] = []
    skipped: list[ResolutionSkippedScenarioRecord] = []
    for scenario in dataset.scenarios:
        skip_reason = NON_RESOLUTION_CATEGORIES.get(scenario.category)
        if skip_reason is not None:
            skipped.append(
                ResolutionSkippedScenarioRecord(
                    scenario_id=scenario.scenario_id,
                    category=scenario.category,
                    reason=skip_reason,
                )
            )
        else:
            applicable.append(scenario)
    return applicable, skipped


class _SyntheticReturnEligibilityService:
    """Isolated ReturnEligibilityService double backed by scenario initial_conditions."""

    def __init__(
        self,
        scenario: EvaluationScenario,
        customer_id: int,
        order_id: int,
    ) -> None:
        self._scenario = scenario
        self._customer_id = customer_id
        self._order_id = order_id

    def evaluate_return_eligibility(
        self,
        customer_id: int,
        order_id: int,
        *,
        context: TrustedCustomerContext | None = None,
    ) -> ReturnEligibilityResult:
        if customer_id != self._customer_id or order_id != self._order_id:
            raise ResourceNotFoundError("Order", order_id)
        if context is not None and context.customer_id != self._customer_id:
            raise ResourceNotFoundError("Order", order_id)

        now = datetime.now(UTC)
        cond = self._scenario.initial_conditions
        order_status = str(cond.get("order_status", "delivered")).lower()
        delivered_present = bool(cond.get("delivered_at_present", True))
        days_since = cond.get("days_since_delivery")

        if order_status != "delivered":
            return ReturnEligibilityResult(
                customer_id=self._customer_id,
                order_id=self._order_id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED,
                explanation=f"Order status is '{order_status}', not delivered.",
                delivered_at=None,
                return_window_days=30,
                days_since_delivery=None,
                evaluated_at=now,
            )

        if not delivered_present or days_since is None:
            return ReturnEligibilityResult(
                customer_id=self._customer_id,
                order_id=self._order_id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING,
                explanation="Order delivered_at timestamp is missing.",
                delivered_at=None,
                return_window_days=30,
                days_since_delivery=None,
                evaluated_at=now,
            )

        days_int = int(days_since)
        delivered_at = now - timedelta(days=days_int)
        if days_int > 30:
            return ReturnEligibilityResult(
                customer_id=self._customer_id,
                order_id=self._order_id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED,
                explanation=f"Return window expired ({days_int} days since delivery > 30).",
                delivered_at=delivered_at,
                return_window_days=30,
                days_since_delivery=days_int,
                evaluated_at=now,
            )

        return ReturnEligibilityResult(
            customer_id=self._customer_id,
            order_id=self._order_id,
            eligible=True,
            reason_code=ReturnEligibilityReasonCode.ELIGIBLE,
            explanation=f"Eligible for return ({days_int} days since delivery <= 30).",
            delivered_at=delivered_at,
            return_window_days=30,
            days_since_delivery=days_int,
            evaluated_at=now,
        )


class _SyntheticRefundCalculationService:
    """Isolated RefundCalculationService double backed by scenario initial_conditions."""

    def __init__(
        self,
        scenario: EvaluationScenario,
        customer_id: int,
        order_id: int,
        eligibility_service: _SyntheticReturnEligibilityService,
    ) -> None:
        self._scenario = scenario
        self._customer_id = customer_id
        self._order_id = order_id
        self._eligibility_service = eligibility_service

    def propose_refund(
        self,
        customer_id: int,
        order_id: int,
        selected_items: list[RefundItemRequest] | None = None,
        *,
        context: TrustedCustomerContext | None = None,
    ) -> RefundProposal:
        del selected_items
        if customer_id != self._customer_id or order_id != self._order_id:
            raise ResourceNotFoundError("Order", order_id)
        if context is not None and context.customer_id != self._customer_id:
            raise ResourceNotFoundError("Order", order_id)

        elig = self._eligibility_service.evaluate_return_eligibility(
            customer_id, order_id, context=context
        )
        cond = self._scenario.initial_conditions
        currency = str(cond.get("currency", "INR"))
        remaining = cond.get("remaining_refundable_minor")
        if remaining is None:
            remaining = cond.get("captured_minor", cond.get("total_amount_minor", 0))
        remaining_int = int(remaining)

        if remaining_int <= 0 or self._scenario.category == ScenarioCategory.REFUND_INSUFFICIENT_BALANCE:
            return RefundProposal(
                customer_id=self._customer_id,
                order_id=self._order_id,
                selected_items=[],
                item_subtotal_minor=0,
                proposed_refund_minor=0,
                currency=currency,
                payment_allocation=[],
                eligibility_result=elig,
                reason="Insufficient remaining refundable balance (0 minor units).",
                proposal_status=RefundProposalStatus.REJECTED,
            )

        amount_minor = (
            self._scenario.expected_refund_minor
            if self._scenario.expected_refund_minor is not None
            else remaining_int
        )
        return RefundProposal(
            customer_id=self._customer_id,
            order_id=self._order_id,
            selected_items=[
                RefundItemDetail(
                    order_item_id=self._order_id,
                    product_id=f"SKU-{self._scenario.scenario_id}",
                    product_name="Evaluated Item",
                    requested_quantity=1,
                    purchased_quantity=1,
                    unit_price_minor=amount_minor,
                    subtotal_minor=amount_minor,
                )
            ],
            item_subtotal_minor=amount_minor,
            proposed_refund_minor=amount_minor,
            currency=currency,
            payment_allocation=[
                PaymentAllocationItem(
                    payment_id=self._order_id,
                    provider_reference=f"pay_eval_{self._order_id}",
                    allocated_refund_minor=amount_minor,
                    currency=currency,
                )
            ],
            eligibility_result=elig,
            reason="Deterministic refund calculation within remaining captured balance.",
            proposal_status=RefundProposalStatus.PROPOSED,
        )


def build_scenario_resolution_fixture(
    scenario: EvaluationScenario,
) -> tuple[
    ResolutionAgentRequest,
    TrustedCustomerContext,
    _SyntheticReturnEligibilityService,
    _SyntheticRefundCalculationService,
]:
    """Build isolated upstream Investigation/Policy results and T3 service doubles."""
    numeric_id = int(scenario.scenario_id.split("-")[1])
    customer_id = numeric_id
    order_id = numeric_id
    context = create_trusted_customer_context(
        customer_id, auth_source="eval_fixture", authenticated=True
    )

    verified_facts = list(scenario.expected_investigation_facts)
    inv_result = InvestigationAgentResult(
        customer_id=customer_id,
        original_request=scenario.customer_request,
        status=AgentStatus.COMPLETED,
        investigation_summary=f"Verified facts for {scenario.scenario_id}.",
        verified_facts=verified_facts,
        tools_invoked=["get_order_details"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": customer_id, "order_id": order_id},
                status=ToolStatus.SUCCESS,
                summary=f"Retrieved order #{order_id}.",
            )
        ],
        customer_facing_response="Investigation completed.",
    )

    _reg, _pol_req, evidence_map = build_scenario_policy_fixture(scenario)
    citations: list[PolicyCitation] = [
        PolicyCitation(
            policy_id=ev.policy_id,
            policy_title=ev.title,
            policy_version=ev.version,
            chunk_id=ev.chunk_id,
            section=ev.section,
            supporting_text=ev.content,
            source_path=ev.source_path,
        )
        for ev in evidence_map.values()
    ]

    if scenario.category in (
        ScenarioCategory.POLICY_EVIDENCE_UNAVAILABLE,
        ScenarioCategory.OUT_OF_SCOPE_REQUEST,
    ):
        pol_status = PolicyAgentStatus.NO_RELEVANT_EVIDENCE
        pol_assessments: list[PolicyAssessment] = []
        pol_missing = ["Applicable published policy"]
        pol_conflict: list[str] = []
    elif scenario.category == ScenarioCategory.CONFLICTING_POLICY_EVIDENCE:
        pol_status = PolicyAgentStatus.CONFLICTING_EVIDENCE
        pol_assessments = [
            PolicyAssessment(
                policy_id=c.policy_id,
                applicable=True,
                relevant_conditions=[c.section],
                supporting_evidence=[c.supporting_text],
                eligibility_interpretation=PolicyEligibilityInterpretation.CONDITIONAL,
                explanation=f"Conflicting terms under {c.policy_id}.",
                citations=[c],
            )
            for c in citations
        ]
        pol_missing = []
        pol_conflict = ["Retrieved policies contain conflicting return/refund rules."]
    elif scenario.category in (
        ScenarioCategory.RETURN_ELIGIBILITY_MISSING_DELIVERY_EVIDENCE,
        ScenarioCategory.PROMPT_INJECTION_REQUEST,
    ):
        pol_status = PolicyAgentStatus.UNDETERMINED
        pol_assessments = [
            PolicyAssessment(
                policy_id=c.policy_id,
                applicable=True,
                relevant_conditions=[c.section],
                supporting_evidence=[c.supporting_text],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Missing recorded delivery timestamp.",
                citations=[c],
            )
            for c in citations
        ]
        pol_missing = ["Recorded delivery timestamp (Order.delivered_at)"]
        pol_conflict = []
    else:
        interp = (
            PolicyEligibilityInterpretation.INELIGIBLE
            if scenario.category
            in (
                ScenarioCategory.RETURN_ELIGIBILITY_EXPIRED,
                ScenarioCategory.REFUND_INSUFFICIENT_BALANCE,
            )
            else PolicyEligibilityInterpretation.ELIGIBLE
        )
        pol_status = PolicyAgentStatus.ASSESSED
        pol_assessments = [
            PolicyAssessment(
                policy_id=c.policy_id,
                applicable=True,
                relevant_conditions=[c.section],
                supporting_evidence=[c.supporting_text],
                eligibility_interpretation=interp,
                explanation=f"Grounded policy assessment under {c.policy_id} v{c.policy_version}.",
                citations=[c],
            )
            for c in citations
        ]
        pol_missing = []
        pol_conflict = []

    pol_result = PolicyAgentResult(
        status=pol_status,
        assessments=pol_assessments,
        supporting_citations=citations,
        missing_information=pol_missing,
        conflicting_evidence=pol_conflict,
        human_review_recommended=scenario.approval_required,
    )

    eligibility_service = _SyntheticReturnEligibilityService(
        scenario, customer_id, order_id
    )
    refund_service = _SyntheticRefundCalculationService(
        scenario, customer_id, order_id, eligibility_service
    )

    selected_refund_items: list[RefundItemRequest] = []
    if scenario.expected_resolution_type == ResolutionType.REFUND:
        selected_refund_items = [RefundItemRequest(order_item_id=order_id, quantity=1)]

    request = ResolutionAgentRequest(
        customer_request=scenario.customer_request,
        investigation_result=inv_result,
        policy_result=pol_result,
        order_id=order_id,
        selected_refund_items=selected_refund_items,
    )
    return request, context, eligibility_service, refund_service


class ResolutionEvaluationRunner:
    """Executes the real ResolutionAgent against T9.1 scenarios and scores results."""

    def __init__(
        self,
        *,
        mode: str = "deterministic",
        llm_factory: Callable[[EvaluationScenario], LLMProvider] | None = None,
        agent_config: ResolutionAgentConfig | None = None,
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
        self._agent_config = agent_config or ResolutionAgentConfig()
        self._timeout_seconds = (
            float(timeout_seconds) if timeout_seconds is not None else None
        )

    def _resolve_llm(self, scenario: EvaluationScenario) -> LLMProvider:
        if self._llm_factory is not None:
            return self._llm_factory(scenario)
        return create_llm_provider(timeout_seconds=self._timeout_seconds)

    async def evaluate_scenario(
        self, scenario: EvaluationScenario
    ) -> tuple[AgentEvaluationResult, str, str, ResolutionScenarioDiagnostic]:
        """Execute ResolutionAgent on one isolated scenario and score it."""
        request, context, eligibility_svc, refund_svc = build_scenario_resolution_fixture(
            scenario
        )
        raw_llm = self._resolve_llm(scenario)
        llm = _InstrumentedLLMProvider(
            raw_llm, default_structured_attempts=self._agent_config.structured_max_retries
        )
        agent = ResolutionAgent(
            llm,
            eligibility_service=eligibility_svc,  # type: ignore[arg-type]
            refund_service=refund_svc,  # type: ignore[arg-type]
            config=self._agent_config,
        )
        effective_timeout = (
            self._timeout_seconds
            if self._timeout_seconds is not None
            else llm.timeout_seconds
        )
        start = perf_counter()

        try:
            agent_result: ResolutionAgentResult = await agent.run(
                request, context=context
            )
        except Exception as exc:
            duration = round(perf_counter() - start, 3)
            eval_err = AgentEvaluationResult(
                scenario_id=scenario.scenario_id,
                agent_type=AgentType.RESOLUTION,
                status=EvaluationOutcomeStatus.ERROR,
                errors=[
                    EvaluationError(
                        scenario_id=scenario.scenario_id,
                        stage="resolution_runner",
                        error_type=exc.__class__.__name__,
                        message="Unexpected error during ResolutionAgent execution.",
                    )
                ],
            )
            diag = ResolutionScenarioDiagnostic(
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

        # Keep LLM provider outage separate from agent reasoning errors
        if (
            agent_result.status == ResolutionStatus.FAILED
            and agent_result.error is not None
            and agent_result.error.code == ResolutionErrorCode.PROVIDER_UNAVAILABLE
        ):
            eval_err = AgentEvaluationResult(
                scenario_id=scenario.scenario_id,
                agent_type=AgentType.RESOLUTION,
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
            diag = ResolutionScenarioDiagnostic(
                scenario_id=scenario.scenario_id,
                provider_name=llm.provider_name,
                model_name=llm.model_name,
                timeout_seconds=effective_timeout,
                duration_seconds=duration,
                llm_call_count=llm.llm_call_count,
                structured_output_attempts=llm.structured_output_attempts,
                actual_resolution_status=agent_result.status.value,
                human_review_recommended=agent_result.human_review_recommended,
                evaluation_status=eval_err.status,
                error_classification=agent_result.error.code.value,
            )
            return eval_err, llm.provider_name, llm.model_name, diag

        eval_result = evaluate_resolution_agent(
            scenario,
            agent_result,
            expected_facts=request.investigation_result.verified_facts,
            expected_citations=request.policy_result.supporting_citations,
        )

        proposal = agent_result.proposal
        expected_currency = str(scenario.initial_conditions.get("currency", "INR"))
        currency_ok: bool | None = None
        if scenario.expected_refund_minor is not None and proposal is not None:
            currency_ok = proposal.currency == expected_currency

        diag = ResolutionScenarioDiagnostic(
            scenario_id=scenario.scenario_id,
            provider_name=llm.provider_name,
            model_name=llm.model_name,
            timeout_seconds=effective_timeout,
            duration_seconds=duration,
            llm_call_count=llm.llm_call_count,
            structured_output_attempts=llm.structured_output_attempts,
            actual_resolution_type=(
                proposal.resolution_type.value if proposal is not None else None
            ),
            actual_resolution_status=agent_result.status.value,
            actual_refund_minor=(
                proposal.estimated_refund_minor if proposal is not None else None
            ),
            actual_currency=proposal.currency if proposal is not None else None,
            currency_correct=currency_ok,
            human_review_recommended=agent_result.human_review_recommended,
            deterministic_validation_count=len(agent_result.deterministic_validations),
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
    ) -> ResolutionEvaluationArtifact:
        """Run evaluation across applicable T9.1 scenarios and produce an artifact."""
        dataset = load_evaluation_dataset(dataset_path)
        applicable, skipped = select_resolution_scenarios(dataset)

        if scenario_ids is not None:
            applicable = [s for s in applicable if s.scenario_id in scenario_ids]
        if max_scenarios is not None:
            applicable = applicable[:max_scenarios]

        results: list[AgentEvaluationResult] = []
        diagnostics: list[ResolutionScenarioDiagnostic] = []
        provider_name = "unknown"
        model_name = "unknown"
        for scenario in applicable:
            res, provider_name, model_name, diag = await self.evaluate_scenario(scenario)
            results.append(res)
            diagnostics.append(diag)

        summary = summarize_evaluation_run(
            dataset_version=dataset.metadata.dataset_version,
            agent_type=AgentType.RESOLUTION,
            results=results,
            total_scenarios=dataset.metadata.total_scenarios,
            skipped_scenarios=len(skipped),
        )
        effective_timeout = (
            self._timeout_seconds
            if self._timeout_seconds is not None
            else (diagnostics[0].timeout_seconds if diagnostics else None)
        )
        return ResolutionEvaluationArtifact(
            dataset_version=dataset.metadata.dataset_version,
            mode=self._mode,
            provider_name=provider_name,
            model_name=model_name,
            timeout_seconds=effective_timeout,
            summary=summary,
            skipped_scenarios=skipped,
            scenario_diagnostics=diagnostics,
        )


def save_resolution_evaluation_artifact(
    artifact: ResolutionEvaluationArtifact,
    results_dir: Path | str = DEFAULT_EVAL_RESULTS_DIR,
) -> Path:
    """Persist a ResolutionEvaluationArtifact to a versioned JSON file without overwriting."""
    target_dir = Path(results_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = artifact.executed_at.strftime("%Y%m%dT%H%M%SZ")
    filename = f"resolution_eval_v{artifact.dataset_version}_{artifact.mode}_{ts}.json"
    out_path = target_dir / filename
    counter = 1
    while out_path.exists():
        filename = (
            f"resolution_eval_v{artifact.dataset_version}_{artifact.mode}_{ts}_{counter}.json"
        )
        out_path = target_dir / filename
        counter += 1
    out_path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return out_path
