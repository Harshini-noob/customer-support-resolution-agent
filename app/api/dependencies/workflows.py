from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from functools import lru_cache

from fastapi import Depends
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session, sessionmaker

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import PolicyAgentConfig
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import ResolutionAgentConfig
from app.agents.schemas import InvestigationAgentConfig
from app.core.config import settings
from app.db.session import get_db
from app.integrations import (
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.llm import get_llm_provider
from app.policies.embeddings import create_embedding_provider
from app.repositories.workflow_record_repository import WorkflowRecordRepository
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.escalation_service import EscalationService
from app.services.human_approval_service import HumanApprovalService
from app.services.investigation_service import InvestigationService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.policy_retrieval_service import PolicyRetrievalService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import create_investigation_tool_registry, create_policy_tool_registry
from app.workflows.checkpointer import open_workflow_checkpointer
from app.workflows.service import SupportWorkflowService


@lru_cache
def get_default_payment_gateway() -> PaymentIntegrationGateway:
    """Return the shared simulated payment gateway (mock-only; no real funds moved)."""
    return PaymentIntegrationGateway(MockPaymentProvider())


@lru_cache
def get_default_shipping_gateway() -> ShippingIntegrationGateway:
    """Return the shared simulated shipping gateway (mock-only; no real shipments)."""
    return ShippingIntegrationGateway(MockShippingProvider())


def _build_failure_audit_session_factory(session: Session) -> Callable[[], Session]:
    """Build an independent sessionmaker so failure audits never commit the request session."""
    bind = session.get_bind()
    target_engine = bind.engine if isinstance(bind, Connection) else bind
    return sessionmaker(
        bind=target_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


async def get_support_workflow_service(
    session: Session = Depends(get_db),
) -> AsyncIterator[SupportWorkflowService]:
    """Provide a SupportWorkflowService wired to the request DB session and checkpointer.

    Execution and verification use simulated mock payment/shipping gateways by default.
    """
    repo_bundle = create_repository_bundle(session)
    llm_provider = get_llm_provider()
    embedding_provider = create_embedding_provider()

    inv_registry = create_investigation_tool_registry(repo_bundle)

    pol_registry = create_policy_tool_registry(session, embedding_provider)

    eligibility_service = ReturnEligibilityService(repo_bundle)
    refund_service = RefundCalculationService(repo_bundle)
    audit_service = AuditService(session)
    escalation_service = EscalationService(session, audit_service=audit_service)
    workflow_ref_repo = WorkflowReferenceRepository(session)
    workflow_record_repo = WorkflowRecordRepository(session)
    reconciliation_service = RefundReconciliationService(session, audit_service=audit_service)
    approval_service = HumanApprovalService(session, audit_service=audit_service)
    risk_service = RiskAssessmentService()

    payment_gateway = get_default_payment_gateway()
    shipping_gateway = get_default_shipping_gateway()
    execution_service = SafeExecutionService(
        payment_gateway=payment_gateway,
        shipping_gateway=shipping_gateway,
        refund_service=refund_service,
        audit_service=audit_service,
    )
    verification_service = OutcomeVerificationService(
        payment_gateway=payment_gateway,
        shipping_gateway=shipping_gateway,
    )

    inv_agent = InvestigationAgent(
        llm_provider,
        inv_registry,
        config=InvestigationAgentConfig(
            timeout_seconds=settings.INVESTIGATION_AGENT_TIMEOUT_SECONDS,
            keep_alive="10m",
        ),
    )
    pol_agent = PolicyAgent(
        llm_provider,
        pol_registry,
        config=PolicyAgentConfig(
            timeout_seconds=settings.POLICY_AGENT_TIMEOUT_SECONDS,
            keep_alive="10m",
        ),
    )
    res_agent = ResolutionAgent(
        llm_provider,
        eligibility_service=eligibility_service,
        refund_service=refund_service,
        config=ResolutionAgentConfig(
            timeout_seconds=settings.RESOLUTION_AGENT_TIMEOUT_SECONDS,
            keep_alive="10m" if llm_provider.provider_name == "ollama" else None,
        ),
    )

    async with open_workflow_checkpointer() as checkpointer:
        yield SupportWorkflowService(
            investigation_agent=inv_agent,
            policy_agent=pol_agent,
            resolution_agent=res_agent,
            checkpointer=checkpointer,
            risk_service=risk_service,
            approval_service=approval_service,
            execution_service=execution_service,
            verification_service=verification_service,
            audit_service=audit_service,
            eligibility_service=eligibility_service,
            refund_service=refund_service,
            reconciliation_service=reconciliation_service,
            escalation_service=escalation_service,
            workflow_ref_repo=workflow_ref_repo,
            workflow_record_repo=workflow_record_repo,
            failure_audit_session_factory=_build_failure_audit_session_factory(session),
        )
