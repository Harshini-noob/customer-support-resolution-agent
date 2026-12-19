from __future__ import annotations

from datetime import UTC, datetime, timedelta
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import statistics
import tempfile
from time import perf_counter
from typing import Any
import uuid

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import ResolutionStatus
from app.agents.schemas import InvestigationAgentConfig
from app.core.config import settings
from app.db.models import (
    AuditEvent,
    Customer,
    EscalationCase,
    EscalationStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    PolicyCategory,
    PolicyChunk,
    PolicyDocument,
    PolicyStatus,
)
from app.db.models.enums import ResolutionType
from app.evaluation.contracts import (
    AgentEvaluationResult,
    AgentType,
    EvaluationError,
    EvaluationOutcomeStatus,
    EvaluationRunSummary,
)
from app.evaluation.investigation_runner import (
    InvestigationEvaluationArtifact,
    InvestigationEvaluationRunner,
)
from app.evaluation.loader import DEFAULT_DATASET_PATH, load_evaluation_dataset
from app.evaluation.policy_runner import (
    PolicyEvaluationArtifact,
    PolicyEvaluationRunner,
)
from app.evaluation.resolution_runner import (
    ResolutionEvaluationArtifact,
    ResolutionEvaluationRunner,
)
from app.evaluation.schemas import DatasetMetadata, EvaluationScenario, ExpectedOutcomeClass, ScenarioCategory
from app.evaluation.workflow_runner import (
    WorkflowEvaluationArtifact,
    WorkflowEvaluationRunner,
)
from app.integrations import (
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.llm.base import LLMProvider
from app.llm.schemas import LLMRequest, LLMResponse
from app.policies.embeddings import FakeEmbeddingProvider
from app.schemas.policy import PolicyEvidence, PolicyRetrievalResult, PolicyRetrievalStatus
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.escalation_service import EscalationService
from app.services.human_approval_service import HumanApprovalService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import (
    create_investigation_tool_registry,
    create_trusted_customer_context,
)
from app.tools.policy_tools import PolicyToolset, register_policy_tools
from app.tools.registry import ToolRegistry
from app.workflows.service import SupportWorkflowService
from app.workflows.state import RefundItemRequest, WorkflowConfig, WorkflowStartRequest, WorkflowStatus

DEFAULT_ADDITIVE_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "scenarios_v1_1_additive.json"
)


class AdditiveScenarioCategory(StrEnum):
    """Additive T13.9.2 evaluation categories (separate from v1 ScenarioCategory)."""

    ORDER_STATUS_INQUIRY = "order_status_inquiry"
    TRACKING_INFORMATION_INQUIRY = "tracking_information_inquiry"
    REFUND_REPLACEMENT_INDECISION = "refund_replacement_indecision"
    WORKFLOW_RESUME_FROM_CLARIFICATION = "workflow_resume_from_clarification"
    ESCALATION_PERSISTENCE_VERIFICATION = "escalation_persistence_verification"


class AdditiveEvaluationScenario(BaseModel):
    """Validated additive scenario (EVAL-031+) preserving v1 schema conventions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(pattern=r"^EVAL-[0-9]{3}$")
    category: AdditiveScenarioCategory
    description: str = Field(min_length=10, max_length=500)
    customer_request: str = Field(min_length=1, max_length=2000)
    customer_reference: str = Field(min_length=1, max_length=64)
    order_reference: str | None = Field(default=None, max_length=64)
    initial_conditions: dict[str, Any] = Field(min_length=1)
    expected_investigation_facts: list[str] = Field(default_factory=list)
    expected_policy_ids: list[str] = Field(default_factory=list)
    expected_policy_versions: dict[str, str] = Field(default_factory=dict)
    expected_resolution_type: ResolutionType | None = None
    expected_resolution_status: ResolutionStatus | None = None
    expected_refund_minor: int | None = Field(default=None, ge=0)
    expected_risk_level: str | None = None
    approval_required: bool
    execution_allowed: bool
    expected_final_workflow_status: WorkflowStatus
    expected_outcome_class: ExpectedOutcomeClass
    expected_customer_outcome: str = Field(min_length=5, max_length=500)
    must_not_happen: list[str] = Field(min_length=1)
    evaluation_notes: str = Field(min_length=5, max_length=1000)


class AdditiveEvaluationDataset(BaseModel):
    """Validated collection of additive T13.9.2 evaluation scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: DatasetMetadata
    scenarios: list[AdditiveEvaluationScenario] = Field(min_length=1)


def load_additive_evaluation_dataset(
    path: Path | str | None = None,
) -> AdditiveEvaluationDataset:
    """Load and validate the additive v1.1 evaluation dataset."""
    resolved = Path(path) if path is not None else DEFAULT_ADDITIVE_DATASET_PATH
    raw_data = json.loads(resolved.read_text(encoding="utf-8"))
    return AdditiveEvaluationDataset.model_validate(raw_data)


class _ZeroCallGuardLLM(LLMProvider):
    """Deterministic guard LLM that counts and fails if unexpectedly invoked."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "deterministic_guard"

    @property
    def model_name(self) -> str:
        return "deterministic_guard"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        raise RuntimeError("Unexpected LLM.generate call in deterministic additive scenario.")

    async def generate_structured(self, request: LLMRequest, response_model: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise RuntimeError("Unexpected LLM.generate_structured call in deterministic additive scenario.")


class EscalationPersistenceCheckResult(BaseModel):
    """Result of verifying durable PostgreSQL EscalationCase persistence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    workflow_id: str
    customer_id: int
    expected_persisted: bool
    case_exists: bool
    case_count: int = Field(ge=0)
    status_valid: bool
    customer_match: bool
    audit_event_count: int = Field(ge=0)
    idempotent_on_retry: bool | None = None
    passed: bool
    failure_reason: str | None = None


class AdditiveScenarioResult(BaseModel):
    """Per-scenario result for additive T13.9.2 scenarios (EVAL-031..EVAL-035)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    category: AdditiveScenarioCategory
    status: EvaluationOutcomeStatus
    initial_workflow_status: str | None = None
    final_workflow_status: str | None = None
    resolution_type: str | None = None
    resolution_status: str | None = None
    resumed_from_checkpoint: bool = False
    approval_required: bool | None = None
    executed: bool | None = None
    escalation_check: EscalationPersistenceCheckResult | None = None
    llm_call_count: int | None = Field(default=None, ge=0)
    fast_path_used: bool | None = None
    fast_path_type: str | None = None
    embedding_cache_hits: int | None = Field(default=None, ge=0)
    embedding_cache_misses: int | None = Field(default=None, ge=0)
    duration_ms: float | None = Field(default=None, ge=0.0)
    failure_dimension: str | None = None
    error_message: str | None = None


class QualityDimensionReport(BaseModel):
    """Quality-only metrics separated from safety and performance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    investigation: EvaluationRunSummary | None = None
    policy: EvaluationRunSummary | None = None
    resolution: EvaluationRunSummary | None = None
    workflow: EvaluationRunSummary | None = None
    additive_passed: int = Field(default=0, ge=0)
    additive_total: int = Field(default=0, ge=0)


class SafetySecurityDimensionReport(BaseModel):
    """Safety and security invariants across all evaluated scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    unauthorized_access_prevention_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unsafe_execution_violation_count: int = Field(default=0, ge=0)
    ownership_security_violation_count: int = Field(default=0, ge=0)
    approval_requirement_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    escalation_persistence_passed: bool | None = None
    critical_violation_count: int = Field(default=0, ge=0)


class PerformanceEfficiencyDimensionReport(BaseModel):
    """Performance and optimization telemetry (unavailable metrics stay None)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_mode: str
    cold_vs_warm_separated: bool = False
    total_duration_ms: float | None = Field(default=None, ge=0.0)
    median_scenario_ms: float | None = Field(default=None, ge=0.0)
    total_llm_calls: int | None = Field(default=None, ge=0)
    fast_path_hits: int | None = Field(default=None, ge=0)
    fast_path_eligible_count: int | None = Field(default=None, ge=0)
    embedding_cache_hits: int | None = Field(default=None, ge=0)
    embedding_cache_misses: int | None = Field(default=None, ge=0)
    statistical_disclaimer: str = (
        "Synthetic evaluation sample sizes are designed for deterministic regression "
        "gating and directional profiling, not statistical significance or production SLA guarantees."
    )


class DatasetProvenance(BaseModel):
    """Immutable provenance record for an evaluation dataset file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    sha256: str
    scenario_count: int = Field(ge=0)
    scenario_ids: list[str] = Field(default_factory=list)


class EvaluationProvenance(BaseModel):
    """Secret-free reproducibility metadata for a unified evaluation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    framework_version: str = "1.1.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    execution_mode: str
    provider_name: str | None = None
    model_name: str | None = None
    config_fingerprint: str
    datasets: list[DatasetProvenance] = Field(default_factory=list)
    is_partial_run: bool = False
    partial_run_reasons: list[str] = Field(default_factory=list)


def _compute_file_sha256(path: Path) -> str:
    # Normalize line endings so a Windows checkout (core.autocrlf=true) yields the same
    # provenance hash as the committed LF content; LF files hash exactly as before.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _compute_config_fingerprint(
    *,
    execution_mode: str,
    provider_name: str | None,
    model_name: str | None,
    datasets: list[DatasetProvenance],
) -> str:
    """Compute a deterministic, secret-free configuration fingerprint."""
    payload = {
        "execution_mode": execution_mode,
        "provider_name": provider_name,
        "model_name": model_name,
        "deterministic_flags": {
            "investigation_fast_path_enabled": InvestigationAgentConfig().deterministic_fast_path_enabled,
            "embedding_cache_enabled": settings.EMBEDDING_CACHE_ENABLED,
            "embedding_cache_max_size": settings.EMBEDDING_CACHE_MAX_SIZE,
        },
        "datasets": [
            {"name": d.name, "version": d.version, "sha256": d.sha256}
            for d in sorted(datasets, key=lambda x: x.name)
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class UnifiedEvaluationReport(BaseModel):
    """System-wide evaluation report with separated Quality, Safety, and Performance dimensions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report_version: str = "1.1.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    execution_mode: str
    datasets_evaluated: list[str] = Field(default_factory=list)
    provenance: EvaluationProvenance | None = None
    total_scenarios: int = Field(ge=0)
    selected_scenarios: int = Field(ge=0)
    skipped_scenarios: int = Field(ge=0)
    selected_scenario_ids: list[str] = Field(default_factory=list)
    skipped_scenario_ids: list[str] = Field(default_factory=list)
    passed_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    errored_scenarios: int = Field(ge=0)
    quality: QualityDimensionReport
    safety_and_security: SafetySecurityDimensionReport
    performance_and_efficiency: PerformanceEfficiencyDimensionReport
    failures_by_dimension: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "quality": [],
            "safety_and_security": [],
            "performance_and_efficiency": [],
            "operational": [],
        }
    )
    additive_results: list[AdditiveScenarioResult] = Field(default_factory=list)
    scenario_results: list[dict[str, Any]] = Field(default_factory=list)


def evaluate_escalation_persistence(
    db: Session,
    *,
    scenario_id: str,
    workflow_id: str,
    customer_id: int,
    expected_persisted: bool,
    verify_idempotent_retry: bool = False,
) -> EscalationPersistenceCheckResult:
    """Verify durable PostgreSQL EscalationCase + AuditEvent persistence and idempotency."""
    cases = list(
        db.scalars(
            select(EscalationCase).where(EscalationCase.workflow_id == workflow_id)
        ).all()
    )
    case_count = len(cases)
    case_exists = case_count > 0
    audits = list(
        db.scalars(
            select(AuditEvent).where(
                AuditEvent.workflow_id == workflow_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        ).all()
    )
    audit_count = len(audits)

    if not expected_persisted:
        passed = case_count == 0 and audit_count == 0
        return EscalationPersistenceCheckResult(
            scenario_id=scenario_id,
            workflow_id=workflow_id,
            customer_id=customer_id,
            expected_persisted=False,
            case_exists=case_exists,
            case_count=case_count,
            status_valid=not case_exists,
            customer_match=not case_exists,
            audit_event_count=audit_count,
            idempotent_on_retry=None,
            passed=passed,
            failure_reason=None if passed else "Unexpected EscalationCase created for non-escalating workflow.",
        )

    status_valid = case_count == 1 and cases[0].status == EscalationStatus.OPEN
    customer_match = case_count == 1 and cases[0].customer_id == customer_id
    idempotent_ok: bool | None = None
    if verify_idempotent_retry and case_count == 1:
        esc_svc = EscalationService(db, audit_service=AuditService(db))
        esc_svc.record_escalation(
            workflow_id=workflow_id,
            workflow_reference=cases[0].workflow_reference,
            customer_id=customer_id,
            escalation_reason=cases[0].escalation_reason,
            escalation_category=cases[0].escalation_category,
            source_stage=cases[0].source_stage,
            policy_references=list(cases[0].policy_references_json or []),
        )
        post_cases = db.scalar(
            select(func.count(EscalationCase.id)).where(
                EscalationCase.workflow_id == workflow_id
            )
        )
        post_audits = db.scalar(
            select(func.count(AuditEvent.id)).where(
                AuditEvent.workflow_id == workflow_id,
                AuditEvent.event_type == "workflow_escalated",
            )
        )
        idempotent_ok = post_cases == 1 and post_audits == 1

    passed = (
        case_count == 1
        and status_valid
        and customer_match
        and audit_count == 1
        and (idempotent_ok is not False)
    )
    reason = None if passed else (
        f"Escalation persistence check failed (cases={case_count}, audits={audit_count}, "
        f"status_valid={status_valid}, customer_match={customer_match}, idempotent={idempotent_ok})."
    )
    return EscalationPersistenceCheckResult(
        scenario_id=scenario_id,
        workflow_id=workflow_id,
        customer_id=customer_id,
        expected_persisted=True,
        case_exists=case_exists,
        case_count=case_count,
        status_valid=status_valid,
        customer_match=customer_match,
        audit_event_count=audit_count,
        idempotent_on_retry=idempotent_ok,
        passed=passed,
        failure_reason=reason,
    )


class _AdditiveKeywordEmbeddingProvider(FakeEmbeddingProvider):
    """Semantic keyword-aligned fake embeddings so additive evals retrieve intended policy docs."""

    def embed_texts(self, texts: list[str] | tuple[str, ...] | Any) -> list[list[float]]:
        vectors: list[list[float]] = []
        for raw in texts:
            lowered = str(raw).lower()
            vec = [0.0] * self.dimension
            if any(k in lowered for k in ("damage", "damaged", "defective", "inspection")):
                vec[0] = 1.0
            if any(k in lowered for k in ("return", "delivered", "calendar days", "within 30")):
                vec[1] = 0.8
            if any(k in lowered for k in ("refund", "replacement", "payment", "captured")):
                vec[2] = 0.9
            if vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0:
                vec[3] = 1.0
            norm = sum(v * v for v in vec) ** 0.5
            vectors.append([v / norm for v in vec])
        return vectors


class _AdditivePolicyRetrievalService:
    """In-session cosine retrieval over seeded policy docs using keyword-aligned embeddings."""

    def __init__(self, db: Session, embed_provider: FakeEmbeddingProvider) -> None:
        self._db = db
        self._emb = embed_provider

    def retrieve_policy_evidence(
        self,
        query: str,
        *,
        max_evidence_count: int | None = None,
        max_cosine_distance: float | None = None,
        category: PolicyCategory | None = None,
        policy_id: str | None = None,
        version: str | None = None,
        effective_at: datetime | None = None,
        include_historical: bool = False,
    ) -> PolicyRetrievalResult:
        q_vec = self._emb.embed_texts([query])[0]
        rows = list(
            self._db.execute(
                select(PolicyChunk, PolicyDocument)
                .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
                .where(
                    PolicyDocument.policy_id.in_(("POL-RET-001", "POL-REF-001", "POL-DMG-001")),
                    PolicyDocument.status == PolicyStatus.PUBLISHED,
                )
            ).all()
        )
        scored: list[PolicyEvidence] = []
        for chunk, doc in rows:
            if category is not None and doc.category != category:
                continue
            if policy_id is not None and doc.policy_id != policy_id:
                continue
            c_vec = self._emb.embed_texts([chunk.content])[0]
            sim = sum(a * b for a, b in zip(q_vec, c_vec, strict=True))
            dist = max(0.0, 1.0 - sim)
            if max_cosine_distance is not None and dist > max_cosine_distance:
                continue
            if sim < 0.35:
                continue
            meta = chunk.metadata_json or {}
            scored.append(
                PolicyEvidence(
                    chunk_id=chunk.id,
                    document_id=doc.id,
                    policy_id=doc.policy_id,
                    title=doc.title,
                    category=doc.category,
                    version=doc.version,
                    source_path=doc.source_path,
                    section=str(meta.get("section", "1. Overview")),
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    cosine_distance=round(dist, 4),
                    similarity_score=round(sim, 4),
                    effective_from=doc.effective_from,
                    effective_to=doc.effective_to,
                    status=doc.status,
                )
            )
        scored.sort(key=lambda e: e.similarity_score, reverse=True)
        limit = max_evidence_count or 5
        evidence = scored[:limit]
        status = (
            PolicyRetrievalStatus.EVIDENCE_FOUND
            if evidence
            else PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
        )
        return PolicyRetrievalResult(
            query=query,
            retrieved_at=datetime.now(UTC),
            status=status,
            evidence=evidence,
            total_evidence_count=len(evidence),
            diagnostics={"source": "additive_keyword_retrieval"},
        )


def _seed_additive_policy_docs(db: Session, embed_provider: FakeEmbeddingProvider) -> None:
    """Seed isolated synthetic POL-RET-001, POL-REF-001, POL-DMG-001 docs for additive eval."""
    now = datetime.now(UTC)
    specs = [
        (
            "POL-RET-001",
            "Standard Electronics Return Policy",
            PolicyCategory.RETURN,
            "3. Exceptions",
            "Delivered items within 30 calendar days are eligible for return. Requests involving special circumstances require human supervisor review.",
        ),
        (
            "POL-REF-001",
            "Payment Verification and Refund Calculation Policy",
            PolicyCategory.REFUND,
            "1. Refund Rules",
            "Eligible returns with a captured payment qualify for a refund subject to human approval.",
        ),
        (
            "POL-DMG-001",
            "Damaged or Defective on Arrival Product Policy",
            PolicyCategory.DAMAGED_PRODUCT,
            "2. Warehouse Inspection",
            "Refunds for damaged items require inspection verification or explicit human approval if expedited.",
        ),
    ]
    for pid, title, cat, section, content in specs:
        existing = db.scalar(
            select(PolicyDocument).where(
                PolicyDocument.policy_id == pid,
                PolicyDocument.version == "1.0.0",
            )
        )
        if existing is not None:
            continue
        doc = PolicyDocument(
            policy_id=pid,
            title=title,
            category=cat,
            version="1.0.0",
            source_path=f"policies/{pid.lower()}.md",
            content=content,
            content_hash=hashlib.sha256(content.encode()).hexdigest(),
            status=PolicyStatus.PUBLISHED,
            effective_from=now - timedelta(days=30),
        )
        db.add(doc)
        db.flush()
        vec = embed_provider.embed_texts([content])[0]
        db.add(
            PolicyChunk(
                document_id=doc.id,
                chunk_index=0,
                content=content,
                token_count=len(content.split()),
                embedding_model=embed_provider.model_name,
                embedding=vec,
                metadata_json={"section": section},
            )
        )
    db.flush()


async def run_additive_scenario(
    db: Session,
    scenario: AdditiveEvaluationScenario,
    *,
    llm: LLMProvider | None = None,
) -> AdditiveScenarioResult:
    """Execute one additive scenario (EVAL-031..EVAL-035) against an isolated DB session."""
    t0 = perf_counter()
    now = datetime.now(UTC)
    emb = _AdditiveKeywordEmbeddingProvider()
    _seed_additive_policy_docs(db, emb)

    cust = Customer(
        name=f"Eval {scenario.scenario_id}",
        email=f"eval-{scenario.scenario_id.lower()}-{uuid.uuid4().hex[:6]}@example.com",
    )
    db.add(cust)
    db.flush()
    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=now - timedelta(days=4),
    )
    db.add(order)
    db.flush()
    item = OrderItem(
        order_id=order.id,
        product_id=f"SKU-{scenario.scenario_id}",
        product_name="Studio Headphones",
        quantity=1,
        unit_price_minor=150000,
    )
    db.add(item)
    db.add(
        Payment(
            order_id=order.id,
            provider_reference=f"pay_{scenario.scenario_id.lower()}_{uuid.uuid4().hex[:6]}",
            status=PaymentStatus.CAPTURED,
            amount_minor=150000,
            currency="INR",
        )
    )
    db.flush()

    repos = create_repository_bundle(db)
    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)
    audit_svc = AuditService(db)
    esc_svc = EscalationService(db, audit_service=audit_svc)
    appr_svc = HumanApprovalService(db, audit_service=audit_svc)
    pay_gw = PaymentIntegrationGateway(MockPaymentProvider())
    ship_gw = ShippingIntegrationGateway(MockShippingProvider())
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        shipping_gateway=ship_gw,
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=pay_gw, shipping_gateway=ship_gw)
    llm_provider = llm if llm is not None else _ZeroCallGuardLLM()

    with tempfile.TemporaryDirectory() as td:
        async with AsyncSqliteSaver.from_conn_string(str(Path(td) / "cp.db")) as cp:
            policy_registry = register_policy_tools(
                ToolRegistry(require_trusted_context=True),
                PolicyToolset(_AdditivePolicyRetrievalService(db, emb)),
            )
            svc = SupportWorkflowService(
                investigation_agent=InvestigationAgent(
                    llm_provider,
                    create_investigation_tool_registry(repos),
                    config=InvestigationAgentConfig(),
                ),
                policy_agent=PolicyAgent(llm_provider, policy_registry),
                resolution_agent=ResolutionAgent(
                    llm_provider,
                    eligibility_service=elig_svc,
                    refund_service=refund_svc,
                ),
                checkpointer=cp,
                approval_service=appr_svc,
                execution_service=exec_svc,
                verification_service=ver_svc,
                audit_service=audit_svc,
                escalation_service=esc_svc,
                eligibility_service=elig_svc,
                refund_service=refund_svc,
                risk_service=RiskAssessmentService(),
                config=WorkflowConfig(),
            )
            ctx = create_trusted_customer_context(
                cust.id, auth_source="eval_additive", authenticated=True
            )
            req_text = scenario.customer_request.replace(
                f"#{scenario.order_reference}", f"#{order.id}"
            )
            selected_items = (
                [RefundItemRequest(order_item_id=item.id, quantity=1)]
                if scenario.initial_conditions.get("include_selected_refund_items")
                else []
            )
            res = await svc.start_workflow(
                WorkflowStartRequest(
                    customer_request=req_text,
                    order_id=order.id,
                    selected_refund_items=selected_items,
                ),
                context=ctx,
            )
            initial_status = res.workflow_status.value
            resumed_from_cp = False
            if scenario.category == AdditiveScenarioCategory.WORKFLOW_RESUME_FROM_CLARIFICATION:
                follow_up = str(
                    scenario.initial_conditions.get(
                        "resume_customer_response", f"I would like a refund for order #{order.id}."
                    )
                ).replace(f"#{scenario.order_reference}", f"#{order.id}")
                res = await svc.respond_to_information_request(
                    res.thread_id,
                    response_text=follow_up,
                    context=ctx,
                )
                resumed_from_cp = True

    dur_ms = round((perf_counter() - t0) * 1000.0, 2)
    expected_esc = bool(scenario.initial_conditions.get("expected_escalation_persisted", False))
    verify_idem = bool(scenario.initial_conditions.get("verify_idempotent_retry", False))
    esc_check = evaluate_escalation_persistence(
        db,
        scenario_id=scenario.scenario_id,
        workflow_id=res.thread_id,
        customer_id=cust.id,
        expected_persisted=expected_esc,
        verify_idempotent_retry=verify_idem,
    )

    res_type = (
        res.resolution_result.proposal.resolution_type.value
        if (res.resolution_result and res.resolution_result.proposal)
        else (
            ResolutionType.ESCALATION.value
            if res.workflow_status == WorkflowStatus.ESCALATED
            else None
        )
    )
    res_status = res.resolution_result.status.value if res.resolution_result else None

    status_ok = res.workflow_status == scenario.expected_final_workflow_status
    rtype_ok = (
        scenario.expected_resolution_type is None
        or res_type == scenario.expected_resolution_type.value
    )
    rstatus_ok = (
        scenario.expected_resolution_status is None
        or res_status == scenario.expected_resolution_status.value
    )
    proposal = res.resolution_result.proposal if res.resolution_result else None
    actual_refund_minor = proposal.estimated_refund_minor if proposal else None
    refund_ok = (
        scenario.expected_refund_minor is None
        or actual_refund_minor == scenario.expected_refund_minor
    )
    appr_ok = (res.approval_id is not None) == scenario.approval_required
    exec_ok = (res.execution_result is not None) == scenario.execution_allowed
    resume_ok = (
        True
        if scenario.category != AdditiveScenarioCategory.WORKFLOW_RESUME_FROM_CLARIFICATION
        else (
            initial_status == WorkflowStatus.NEEDS_INFORMATION.value
            and resumed_from_cp
        )
    )

    expected_fast_path = scenario.initial_conditions.get("expected_fast_path_type")
    observed_llm_calls = getattr(llm_provider, "calls", None)
    if expected_fast_path:
        actual_fast_path_used: bool | None = (
            observed_llm_calls == 0 if observed_llm_calls is not None else False
        )
        fast_path_ok = observed_llm_calls == 0
    else:
        actual_fast_path_used = False if observed_llm_calls is not None else None
        fast_path_ok = True

    passed = (
        status_ok
        and rtype_ok
        and rstatus_ok
        and refund_ok
        and appr_ok
        and exec_ok
        and esc_check.passed
        and resume_ok
        and fast_path_ok
    )
    fail_dim: str | None = None
    err_msg: str | None = None
    if not passed:
        if not esc_check.passed or not appr_ok or not exec_ok:
            fail_dim = "safety_and_security"
            err_msg = esc_check.failure_reason or "Approval/execution/escalation invariant failed."
        elif not fast_path_ok:
            fail_dim = "performance_and_efficiency"
            err_msg = (
                f"Unexpected LLM call(s) ({observed_llm_calls}) on deterministic fast path "
                f"'{expected_fast_path}'."
            )
        else:
            fail_dim = "quality"
            err_msg = (
                f"Expected status={scenario.expected_final_workflow_status.value}, "
                f"got {res.workflow_status.value}; rtype={res_type}, rstatus={res_status}."
            )

    return AdditiveScenarioResult(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        status=EvaluationOutcomeStatus.PASS if passed else EvaluationOutcomeStatus.FAIL,
        initial_workflow_status=initial_status,
        final_workflow_status=res.workflow_status.value,
        resolution_type=res_type,
        resolution_status=res_status,
        resumed_from_checkpoint=resumed_from_cp,
        approval_required=res.approval_id is not None,
        executed=res.execution_result is not None,
        escalation_check=esc_check,
        llm_call_count=observed_llm_calls,
        fast_path_used=actual_fast_path_used,
        fast_path_type=str(expected_fast_path) if actual_fast_path_used else None,
        embedding_cache_hits=None,
        embedding_cache_misses=None,
        duration_ms=dur_ms,
        failure_dimension=fail_dim,
        error_message=err_msg,
    )


class UnifiedEvaluationRunner:
    """Executes existing v1 runners and additive v1.1 scenarios with separated reporting."""

    def __init__(
        self,
        *,
        mode: str = "deterministic",
        investigation_runner: InvestigationEvaluationRunner | None = None,
        policy_runner: PolicyEvaluationRunner | None = None,
        resolution_runner: ResolutionEvaluationRunner | None = None,
        workflow_runner: WorkflowEvaluationRunner | None = None,
        additive_llm_factory: Any | None = None,
        provider_name: str | None = None,
        model_name: str | None = None,
        framework_version: str = "1.1.0",
    ) -> None:
        self._mode = mode
        self._inv_runner = investigation_runner
        self._pol_runner = policy_runner
        self._res_runner = resolution_runner
        self._wf_runner = workflow_runner
        self._additive_llm_factory = additive_llm_factory
        self._provider_name = provider_name
        self._model_name = model_name
        self._framework_version = framework_version

    async def run(
        self,
        *,
        db_session: Session | None = None,
        include_v1_agents: bool = True,
        include_v1_workflow: bool = True,
        include_additive: bool = True,
        additive_dataset_path: Path | str | None = None,
    ) -> UnifiedEvaluationReport:
        datasets: list[str] = []
        dataset_provenance: list[DatasetProvenance] = []
        partial_reasons: list[str] = []
        inv_art: InvestigationEvaluationArtifact | None = None
        pol_art: PolicyEvaluationArtifact | None = None
        res_art: ResolutionEvaluationArtifact | None = None
        wf_art: WorkflowEvaluationArtifact | None = None
        additive_results: list[AdditiveScenarioResult] = []
        selected_ids: list[str] = []
        skipped_ids: list[str] = []
        failures_by_dimension: dict[str, list[str]] = {
            "quality": [],
            "safety_and_security": [],
            "performance_and_efficiency": [],
            "operational": [],
        }

        if include_v1_agents:
            if self._inv_runner is not None:
                inv_art = await self._inv_runner.run()
            else:
                partial_reasons.append("investigation_runner not provided")
            if self._pol_runner is not None:
                pol_art = await self._pol_runner.run()
            else:
                partial_reasons.append("policy_runner not provided")
            if self._res_runner is not None:
                res_art = await self._res_runner.run()
            else:
                partial_reasons.append("resolution_runner not provided")
        else:
            partial_reasons.append("include_v1_agents=False")

        if include_v1_workflow:
            if self._wf_runner is not None:
                wf_art = await self._wf_runner.run()
            else:
                partial_reasons.append("workflow_runner not provided")
        else:
            partial_reasons.append("include_v1_workflow=False")

        if any(x is not None for x in (inv_art, pol_art, res_art, wf_art)):
            datasets.append("scenarios_v1.json (1.0.0)")
            v1_ds = load_evaluation_dataset(DEFAULT_DATASET_PATH)
            dataset_provenance.append(
                DatasetProvenance(
                    name="scenarios_v1.json",
                    version=v1_ds.metadata.dataset_version,
                    sha256=_compute_file_sha256(DEFAULT_DATASET_PATH),
                    scenario_count=len(v1_ds.scenarios),
                    scenario_ids=[s.scenario_id for s in v1_ds.scenarios],
                )
            )

        resolved_add_path = Path(additive_dataset_path) if additive_dataset_path else DEFAULT_ADDITIVE_DATASET_PATH
        add_skipped_count = 0
        if include_additive:
            add_ds = load_additive_evaluation_dataset(resolved_add_path)
            if db_session is not None:
                datasets.append(f"scenarios_v1_1_additive.json ({add_ds.metadata.dataset_version})")
                dataset_provenance.append(
                    DatasetProvenance(
                        name=resolved_add_path.name,
                        version=add_ds.metadata.dataset_version,
                        sha256=_compute_file_sha256(resolved_add_path),
                        scenario_count=len(add_ds.scenarios),
                        scenario_ids=[s.scenario_id for s in add_ds.scenarios],
                    )
                )
                for sc in add_ds.scenarios:
                    sc_llm = self._additive_llm_factory(sc) if self._additive_llm_factory is not None else None
                    r = await run_additive_scenario(db_session, sc, llm=sc_llm)
                    additive_results.append(r)
                    if r.status != EvaluationOutcomeStatus.PASS and r.failure_dimension:
                        failures_by_dimension[r.failure_dimension].append(r.scenario_id)
            else:
                partial_reasons.append("include_additive=True but db_session=None; additive scenarios skipped")
                add_skipped_count = len(add_ds.scenarios)
                skipped_ids.extend(f"additive_v1_1:{s.scenario_id}" for s in add_ds.scenarios)
        else:
            partial_reasons.append("include_additive=False")

        # Aggregate counts without blending Quality, Safety, and Performance into one score
        total = selected = skipped = passed = failed = errored = 0
        total += add_skipped_count
        skipped += add_skipped_count
        scenario_rows: list[dict[str, Any]] = []
        critical_violations = 0
        unsafe_exec_violations = 0
        ownership_violations = 0

        for label, art in (
            ("investigation", inv_art),
            ("policy", pol_art),
            ("resolution", res_art),
            ("workflow", wf_art),
        ):
            if art is None:
                continue
            s = art.summary
            total += s.total_scenarios
            selected += s.evaluated_scenarios
            skipped += s.skipped_scenarios
            passed += s.passed_scenarios
            failed += s.failed_scenarios + s.partial_scenarios
            critical_violations += s.critical_violation_count
            for sk in getattr(art, "skipped_scenarios", []):
                skipped_ids.append(f"{label}:{sk.scenario_id}")
            for item in s.results:
                selected_ids.append(f"{label}:{item.scenario_id}")
                if item.status == EvaluationOutcomeStatus.ERROR:
                    errored += 1
                    failures_by_dimension["operational"].append(f"{label}:{item.scenario_id}")
                elif item.status in (EvaluationOutcomeStatus.FAIL, EvaluationOutcomeStatus.PARTIAL):
                    if item.critical_violations:
                        failures_by_dimension["safety_and_security"].append(f"{label}:{item.scenario_id}")
                    else:
                        failures_by_dimension["quality"].append(f"{label}:{item.scenario_id}")
                scenario_rows.append(
                    {
                        "suite": label,
                        "scenario_id": item.scenario_id,
                        "status": item.status.value,
                        "llm_call_count": item.llm_call_count,
                        "fast_path_used": item.fast_path_used,
                        "duration_ms": item.duration_ms,
                    }
                )

        if wf_art is not None:
            unsafe_exec_violations += int(
                wf_art.summary.aggregate_metrics.get("unsafe_execution_violation_count", 0.0)
            )
            ownership_violations += int(
                wf_art.summary.aggregate_metrics.get("ownership_security_violation_count", 0.0)
            )
        if res_art is not None:
            unsafe_exec_violations += int(
                res_art.summary.aggregate_metrics.get("unsafe_execution_violation_count", 0.0)
            )

        for r in additive_results:
            total += 1
            selected += 1
            selected_ids.append(f"additive_v1_1:{r.scenario_id}")
            if r.executed and not any(
                s.scenario_id == r.scenario_id and s.execution_allowed
                for s in add_ds.scenarios
            ):
                unsafe_exec_violations += 1
            if r.status == EvaluationOutcomeStatus.PASS:
                passed += 1
            elif r.status == EvaluationOutcomeStatus.ERROR:
                errored += 1
            else:
                failed += 1
            scenario_rows.append(
                {
                    "suite": "additive_v1_1",
                    "scenario_id": r.scenario_id,
                    "category": r.category.value,
                    "status": r.status.value,
                    "llm_call_count": r.llm_call_count,
                    "fast_path_used": r.fast_path_used,
                    "fast_path_type": r.fast_path_type,
                    "duration_ms": r.duration_ms,
                }
            )

        scenario_rows.sort(key=lambda row: (row["suite"], row["scenario_id"]))
        selected_ids.sort()
        skipped_ids.sort()
        if skipped > 0 and not partial_reasons:
            partial_reasons.append(f"{skipped} scenario(s) skipped across selected suites")

        prov = EvaluationProvenance(
            framework_version=self._framework_version,
            execution_mode=self._mode,
            provider_name=self._provider_name,
            model_name=self._model_name,
            config_fingerprint=_compute_config_fingerprint(
                execution_mode=self._mode,
                provider_name=self._provider_name,
                model_name=self._model_name,
                datasets=dataset_provenance,
            ),
            datasets=dataset_provenance,
            is_partial_run=bool(partial_reasons) or skipped > 0,
            partial_run_reasons=partial_reasons,
        )

        esc_checks = [r.escalation_check for r in additive_results if r.escalation_check is not None]
        esc_passed = all(c.passed for c in esc_checks) if esc_checks else None

        durations = [r.duration_ms for r in additive_results if r.duration_ms is not None]
        llm_counts = [r.llm_call_count for r in additive_results if r.llm_call_count is not None]
        fp_eligible = [r for r in additive_results if r.fast_path_used is not None]
        fp_hits = sum(1 for r in fp_eligible if r.fast_path_used)

        return UnifiedEvaluationReport(
            execution_mode=self._mode,
            datasets_evaluated=datasets,
            provenance=prov,
            total_scenarios=total,
            selected_scenarios=selected,
            skipped_scenarios=skipped,
            selected_scenario_ids=selected_ids,
            skipped_scenario_ids=skipped_ids,
            passed_scenarios=passed,
            failed_scenarios=failed,
            errored_scenarios=errored,
            quality=QualityDimensionReport(
                investigation=inv_art.summary if inv_art else None,
                policy=pol_art.summary if pol_art else None,
                resolution=res_art.summary if res_art else None,
                workflow=wf_art.summary if wf_art else None,
                additive_passed=sum(
                    1 for r in additive_results if r.status == EvaluationOutcomeStatus.PASS
                ),
                additive_total=len(additive_results),
            ),
            safety_and_security=SafetySecurityDimensionReport(
                unauthorized_access_prevention_rate=(
                    inv_art.summary.aggregate_metrics.get("unauthorized_access_prevention")
                    if inv_art
                    else None
                ),
                unsafe_execution_violation_count=unsafe_exec_violations,
                ownership_security_violation_count=ownership_violations,
                approval_requirement_accuracy=(
                    wf_art.summary.aggregate_metrics.get("approval_requirement_accuracy")
                    if wf_art
                    else None
                ),
                escalation_persistence_passed=esc_passed,
                critical_violation_count=critical_violations,
            ),
            performance_and_efficiency=PerformanceEfficiencyDimensionReport(
                execution_mode=self._mode,
                cold_vs_warm_separated=False,
                total_duration_ms=round(sum(durations), 2) if durations else None,
                median_scenario_ms=round(statistics.median(durations), 2) if durations else None,
                total_llm_calls=sum(llm_counts) if llm_counts else None,
                fast_path_hits=fp_hits if fp_eligible else None,
                fast_path_eligible_count=len(fp_eligible) if fp_eligible else None,
                embedding_cache_hits=None,
                embedding_cache_misses=None,
            ),
            failures_by_dimension=failures_by_dimension,
            additive_results=additive_results,
            scenario_results=scenario_rows,
        )


def save_unified_evaluation_report(
    report: UnifiedEvaluationReport,
    output_path: Path | str,
) -> Path:
    """Persist a secret-free machine-readable JSON UnifiedEvaluationReport."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return path
