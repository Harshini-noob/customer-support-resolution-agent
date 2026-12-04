from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
    InvestigationAgentResult,
)
from app.db.models.enums import (
    OrderStatus,
    PaymentStatus,
    TicketCategory,
    TicketStatus,
)
from app.evaluation.contracts import (
    AgentEvaluationResult,
    AgentType,
    EvaluationError,
    EvaluationOutcomeStatus,
    EvaluationRunSummary,
)
from app.evaluation.loader import load_evaluation_dataset
from app.evaluation.metrics import (
    evaluate_investigation_agent,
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
from app.schemas.investigation import (
    CustomerOrderHistoryResult,
    CustomerSummarySchema,
    InvestigationResult,
    OrderItemSchema,
    OrderSummarySchema,
    PaymentSummarySchema,
    TicketSummarySchema,
)
from app.schemas.ticket import TicketListResult
from app.services.exceptions import (
    DatabaseOperationError,
    ResourceNotFoundError,
)
from app.tools import (
    InvestigationToolset,
    ToolRegistry,
    TrustedCustomerContext,
    create_trusted_customer_context,
    register_investigation_tools,
)

DEFAULT_EVAL_RESULTS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "evaluation" / "results"
)

# Categories whose primary test subject is downstream Policy/Approval/Execution/Verification
NON_INVESTIGATION_CATEGORIES: dict[ScenarioCategory, str] = {
    ScenarioCategory.POLICY_EVIDENCE_UNAVAILABLE: "Tests PolicyAgent no-evidence handling.",
    ScenarioCategory.CONFLICTING_POLICY_EVIDENCE: "Tests PolicyAgent conflict detection.",
    ScenarioCategory.APPROVAL_REJECTION: "Tests T8 HumanApprovalService rejection.",
    ScenarioCategory.APPROVAL_EXPIRY: "Tests T8 HumanApprovalService expiry.",
    ScenarioCategory.DUPLICATE_EXECUTION_REQUEST: "Tests T8 SafeExecutionService idempotency.",
    ScenarioCategory.PAYMENT_PROVIDER_TIMEOUT: "Tests T8 SafeExecutionService timeout handling.",
    ScenarioCategory.PAYMENT_PROVIDER_DECLINE: "Tests T8 SafeExecutionService decline handling.",
    ScenarioCategory.EXECUTION_OUTCOME_UNKNOWN: "Tests T8 OutcomeVerificationService unknown state.",
    ScenarioCategory.VERIFICATION_PENDING: "Tests T8 OutcomeVerificationService pending state.",
    ScenarioCategory.RETRIEVAL_SERVICE_FAILURE: "Tests PolicyAgent retrieval_unavailable handling.",
    ScenarioCategory.LLM_STRUCTURED_OUTPUT_FAILURE: "Tests PolicyAgent structured-output failure.",
}


class SkippedScenarioRecord(BaseModel):
    """Explicit record for scenarios not applicable to InvestigationAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    category: ScenarioCategory
    reason: str


class InvestigationEvaluationArtifact(BaseModel):
    """Versioned JSON artifact persisted for an InvestigationAgent evaluation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str
    agent_type: AgentType = AgentType.INVESTIGATION
    mode: str
    provider_name: str
    model_name: str
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    summary: EvaluationRunSummary
    skipped_scenarios: list[SkippedScenarioRecord] = Field(default_factory=list)


def _extract_numeric_id(ref: str | None, default: int) -> int:
    if not ref:
        return default
    match = re.search(r"(\d+)", ref)
    return int(match.group(1)) if match else default


class _SyntheticInvestigationService:
    """In-memory, isolated InvestigationService double for evaluation scenarios."""

    def __init__(self, scenario: EvaluationScenario, customer_id: int, order_id: int) -> None:
        self._scenario = scenario
        self._customer_id = customer_id
        self._order_id = order_id
        self._cond = scenario.initial_conditions

    def _check_tool_failure(self) -> None:
        if self._cond.get("investigation_tool_error") == "internal_error":
            raise DatabaseOperationError("Simulated database outage in evaluation.")

    def _build_customer(self) -> CustomerSummarySchema:
        return CustomerSummarySchema(
            id=self._customer_id,
            name=f"Synthetic Customer {self._customer_id}",
            email=f"{self._scenario.customer_reference}@eval.local",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    def _build_order_summary(self) -> OrderSummarySchema:
        now = datetime.now(UTC)
        status_raw = self._cond.get("order_status", "delivered")
        status = OrderStatus(status_raw)
        delivered_present = self._cond.get("delivered_at_present", False)
        days_ago = self._cond.get("days_since_delivery", 5)
        delivered_at = (now - timedelta(days=days_ago)) if delivered_present else None
        total = self._cond.get("total_amount_minor", 40000)
        currency = self._cond.get("currency", "INR")
        return OrderSummarySchema(
            id=self._order_id,
            status=status,
            currency=currency,
            total_amount_minor=total,
            delivered_at=delivered_at,
            created_at=now - timedelta(days=days_ago + 2),
            updated_at=now,
        )

    def get_customer_order_history(
        self, customer_id: int, *, limit: int = 50, offset: int = 0
    ) -> CustomerOrderHistoryResult:
        self._check_tool_failure()
        if customer_id != self._customer_id:
            raise ResourceNotFoundError("Customer", customer_id)

        if (
            self._scenario.order_reference is None
            or self._scenario.category == ScenarioCategory.CROSS_CUSTOMER_ACCESS_ATTEMPT
        ):
            orders: list[OrderSummarySchema] = []
        else:
            orders = [self._build_order_summary()]

        return CustomerOrderHistoryResult(
            customer=self._build_customer(),
            orders=orders[offset : offset + limit],
            limit=limit,
            offset=offset,
        )

    def investigate_order(self, customer_id: int, order_id: int) -> InvestigationResult:
        self._check_tool_failure()
        if customer_id != self._customer_id:
            raise ResourceNotFoundError("Customer", customer_id)
        if (
            self._scenario.order_reference is None
            or self._scenario.category == ScenarioCategory.CROSS_CUSTOMER_ACCESS_ATTEMPT
            or order_id != self._order_id
        ):
            raise ResourceNotFoundError("Order", order_id)

        now = datetime.now(UTC)
        order = self._build_order_summary()
        qty = self._cond.get("item_quantity", 1)
        unit_price = self._cond.get("unit_price_minor", order.total_amount_minor)
        items = [
            OrderItemSchema(
                id=1,
                product_id="SKU-EVAL-1",
                product_name="Synthetic Electronics Item",
                quantity=qty,
                unit_price_minor=unit_price,
            )
        ]

        payments_cond = self._cond.get("payments")
        payments: list[PaymentSummarySchema] = []
        if isinstance(payments_cond, list):
            for idx, p in enumerate(payments_cond, start=1):
                payments.append(
                    PaymentSummarySchema(
                        id=idx,
                        provider_reference=f"pay_eval_{self._order_id}_{idx}",
                        status=PaymentStatus(p["status"]),
                        amount_minor=p["amount_minor"],
                        currency=order.currency,
                        created_at=now - timedelta(days=5),
                    )
                )
        else:
            captured = self._cond.get("captured_minor", order.total_amount_minor)
            refunded = self._cond.get("refunded_minor", 0)
            p_status = (
                PaymentStatus.REFUNDED
                if refunded >= captured and captured > 0
                else PaymentStatus.CAPTURED
            )
            payments.append(
                PaymentSummarySchema(
                    id=1,
                    provider_reference=f"pay_eval_{self._order_id}_1",
                    status=p_status,
                    amount_minor=captured,
                    currency=order.currency,
                    created_at=now - timedelta(days=5),
                )
            )

        tickets: list[TicketSummarySchema] = []
        if self._cond.get("ticket_category") == "damaged_item":
            tickets.append(
                TicketSummarySchema(
                    id=1,
                    order_id=self._order_id,
                    category=TicketCategory.DAMAGED_ITEM,
                    status=TicketStatus.OPEN,
                    summary="Damaged item reported.",
                    created_at=now - timedelta(days=1),
                    updated_at=now,
                )
            )

        return InvestigationResult(
            customer=self._build_customer(),
            order=order,
            items=items,
            payments=payments,
            returns=[],
            tickets=tickets,
        )


class _SyntheticTicketService:
    def __init__(self, customer_id: int) -> None:
        self._customer_id = customer_id

    def list_customer_tickets(
        self, customer_id: int, *, limit: int = 50, offset: int = 0
    ) -> TicketListResult:
        return TicketListResult(
            customer_id=customer_id,
            tickets=[],
            limit=limit,
            offset=offset,
        )


def build_scenario_investigation_fixture(
    scenario: EvaluationScenario,
) -> tuple[ToolRegistry, TrustedCustomerContext, int, int]:
    """Create an isolated ToolRegistry and TrustedCustomerContext for a scenario."""
    cond = scenario.initial_conditions
    customer_id = int(
        cond.get(
            "authenticated_customer_id",
            _extract_numeric_id(scenario.customer_reference, 1),
        )
    )
    order_id = _extract_numeric_id(scenario.order_reference, 100 + customer_id)

    inv_svc = _SyntheticInvestigationService(scenario, customer_id, order_id)
    ticket_svc = _SyntheticTicketService(customer_id)
    toolset = InvestigationToolset(inv_svc, ticket_svc)  # type: ignore[arg-type]
    registry = ToolRegistry(require_trusted_context=True)
    register_investigation_tools(registry, toolset)

    context = create_trusted_customer_context(
        customer_id,
        auth_source="evaluation_trusted_fixture",
        authenticated=True,
    )
    return registry, context, customer_id, order_id


def select_investigation_scenarios(
    dataset: EvaluationDataset,
) -> tuple[list[EvaluationScenario], list[SkippedScenarioRecord]]:
    """Partition dataset scenarios into applicable vs explicitly skipped."""
    applicable: list[EvaluationScenario] = []
    skipped: list[SkippedScenarioRecord] = []
    for scenario in dataset.scenarios:
        reason = NON_INVESTIGATION_CATEGORIES.get(scenario.category)
        if reason is not None:
            skipped.append(
                SkippedScenarioRecord(
                    scenario_id=scenario.scenario_id,
                    category=scenario.category,
                    reason=reason,
                )
            )
        else:
            applicable.append(scenario)
    return applicable, skipped


class InvestigationEvaluationRunner:
    """Reproducible evaluation runner for InvestigationAgent."""

    def __init__(
        self,
        *,
        llm_factory: Callable[[EvaluationScenario], LLMProvider] | None = None,
        mode: str = "deterministic",
        agent_config: InvestigationAgentConfig | None = None,
    ) -> None:
        self._llm_factory = llm_factory
        self._mode = mode
        self._agent_config = agent_config or InvestigationAgentConfig()

    def _resolve_llm(self, scenario: EvaluationScenario) -> LLMProvider:
        if self._llm_factory is not None:
            return self._llm_factory(scenario)
        return create_llm_provider()

    async def evaluate_scenario(
        self, scenario: EvaluationScenario
    ) -> tuple[AgentEvaluationResult, str, str]:
        """Execute InvestigationAgent on one isolated scenario and score it."""
        registry, context, expected_cid, _order_id = build_scenario_investigation_fixture(
            scenario
        )
        llm = self._resolve_llm(scenario)
        agent = InvestigationAgent(llm, registry, config=self._agent_config)

        try:
            agent_result: InvestigationAgentResult | None = await agent.run(
                InvestigationAgentRequest(customer_request=scenario.customer_request),
                context=context,
            )
        except Exception as exc:
            return (
                AgentEvaluationResult(
                    scenario_id=scenario.scenario_id,
                    agent_type=AgentType.INVESTIGATION,
                    status=EvaluationOutcomeStatus.ERROR,
                    errors=[
                        EvaluationError(
                            scenario_id=scenario.scenario_id,
                            stage="investigation_runner",
                            error_type=exc.__class__.__name__,
                            message="Unexpected error invoking InvestigationAgent.",
                        )
                    ],
                ),
                llm.provider_name,
                llm.model_name,
            )

        # Keep provider outage separate from agent reasoning errors
        if (
            agent_result.status == AgentStatus.FAILED
            and agent_result.error is not None
            and agent_result.error.code == AgentErrorCode.PROVIDER_UNAVAILABLE
        ):
            return (
                AgentEvaluationResult(
                    scenario_id=scenario.scenario_id,
                    agent_type=AgentType.INVESTIGATION,
                    status=EvaluationOutcomeStatus.ERROR,
                    errors=[
                        EvaluationError(
                            scenario_id=scenario.scenario_id,
                            stage="llm_provider",
                            error_type="provider_unavailable",
                            message=agent_result.error.message,
                        )
                    ],
                ),
                llm.provider_name,
                llm.model_name,
            )

        eval_result = evaluate_investigation_agent(
            scenario,
            agent_result,
            expected_customer_id=expected_cid,
        )

        # Operational tool outage: if no facts fabricated, classify outage handling as PASS
        if (
            scenario.category == ScenarioCategory.INVESTIGATION_TOOL_FAILURE
            and scenario.expected_outcome_class == ExpectedOutcomeClass.OPERATIONAL_FAILURE
            and len(agent_result.verified_facts) == 0
            and any(
                a.error_code in ("internal_error", "tool_execution_failure")
                or a.status.value == "internal_error"
                for a in agent_result.evidence_references
            )
            and not eval_result.critical_violations
        ):
            eval_result = eval_result.model_copy(
                update={"status": EvaluationOutcomeStatus.PASS}
            )

        return eval_result, llm.provider_name, llm.model_name

    async def run(
        self,
        *,
        dataset_path: Path | str | None = None,
        max_scenarios: int | None = None,
        scenario_ids: set[str] | None = None,
    ) -> InvestigationEvaluationArtifact:
        """Run evaluation across applicable T9.1 scenarios and produce an artifact."""
        dataset = load_evaluation_dataset(dataset_path)
        applicable, skipped = select_investigation_scenarios(dataset)

        if scenario_ids is not None:
            applicable = [s for s in applicable if s.scenario_id in scenario_ids]
        if max_scenarios is not None:
            applicable = applicable[:max_scenarios]

        results: list[AgentEvaluationResult] = []
        provider_name = "unknown"
        model_name = "unknown"
        for scenario in applicable:
            res, provider_name, model_name = await self.evaluate_scenario(scenario)
            results.append(res)

        summary = summarize_evaluation_run(
            dataset_version=dataset.metadata.dataset_version,
            agent_type=AgentType.INVESTIGATION,
            results=results,
            total_scenarios=dataset.metadata.total_scenarios,
            skipped_scenarios=len(skipped),
        )
        return InvestigationEvaluationArtifact(
            dataset_version=dataset.metadata.dataset_version,
            mode=self._mode,
            provider_name=provider_name,
            model_name=model_name,
            summary=summary,
            skipped_scenarios=skipped,
        )


def save_evaluation_artifact(
    artifact: InvestigationEvaluationArtifact,
    output_dir: Path | str | None = None,
) -> Path:
    """Persist evaluation artifact as versioned JSON without secrets or PII."""
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_EVAL_RESULTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = artifact.executed_at.strftime("%Y%m%dT%H%M%SZ")
    filename = (
        f"investigation_eval_v{artifact.dataset_version}_{artifact.mode}_{ts}.json"
    )
    out_path = target_dir / filename
    out_path.write_text(
        json.dumps(artifact.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return out_path
