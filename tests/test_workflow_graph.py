from __future__ import annotations

import sqlite3
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy.orm import Session

from app.agents import (
    AgentError,
    AgentErrorCode,
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentResult,
    PolicyAgent,
    PolicyAgentError,
    PolicyAgentErrorCode,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgent,
    ResolutionAgentError,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.db.session import SessionLocal, engine
from app.schemas import RefundItemRequest
from app.services import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ValidationError,
)
from app.tools import ToolStatus, TrustedCustomerContext, create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)


def _ctx(customer_id: int) -> TrustedCustomerContext:
    return create_trusted_customer_context(
        customer_id, auth_source="test_server_auth", authenticated=True
    )


def _inv_ok(customer_id: int, order_id: int = 101) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="I want a refund for my order.",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order delivered 5 days ago.",
        verified_facts=[f"Order #{order_id}: status=delivered, total_minor=100000 INR."],
        tools_invoked=["get_order_details"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": customer_id, "order_id": order_id},
                status=ToolStatus.SUCCESS,
                summary="Succeeded",
            )
        ],
        customer_facing_response="Order details verified.",
    )


def _pol_ok() -> PolicyAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Within 30 days"],
                supporting_evidence=["Delivered 5 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible under return policy.",
                citations=[cit],
            )
        ],
        supporting_citations=[cit],
        human_review_recommended=False,
    )


def _res_ok(
    customer_id: int,
    *,
    status: ResolutionStatus = ResolutionStatus.VALIDATED,
    res_type: ResolutionType = ResolutionType.REFUND,
    amount: int | None = 100000,
    currency: str | None = "INR",
    err: ResolutionAgentError | None = None,
) -> ResolutionAgentResult:
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=101,
        status=status,
        proposal=ResolutionProposal(
            resolution_type=res_type,
            proposed_action=f"Propose {res_type.value}",
            explanation="Deterministic check completed.",
            supporting_facts=["Order #101: status=delivered, total_minor=100000 INR."],
            supporting_citations=_pol_ok().supporting_citations,
            applicable_policy_ids=["POL-RET-001"],
            applicable_policy_versions=["1.0.0"],
            estimated_refund_minor=amount,
            currency=currency,
            validation_status=status,
            human_review_recommended=(status != ResolutionStatus.NEEDS_INFORMATION),
            executed=False,
            approved=False,
        ),
        human_review_recommended=(status != ResolutionStatus.NEEDS_INFORMATION),
        error=err,
    )


class _ScriptedInvestigationAgent:
    def __init__(self, outcomes: list[InvestigationAgentResult]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        self.calls += 1
        return self._outcomes.pop(0)


class _ScriptedPolicyAgent:
    def __init__(self, outcomes: list[PolicyAgentResult]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def run(self, request) -> PolicyAgentResult:
        self.calls += 1
        return self._outcomes.pop(0)


class _ScriptedResolutionAgent:
    def __init__(self, outcomes: list[ResolutionAgentResult]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        self.calls += 1
        return self._outcomes.pop(0)


@pytest.mark.anyio
async def test_e2e_workflow_success_checkpoint_and_no_secrets_persisted(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "checkpoints.db"
    inv = _ScriptedInvestigationAgent([_inv_ok(42)])
    pol = _ScriptedPolicyAgent([_pol_ok()])
    res = _ScriptedResolutionAgent([_res_ok(42)])

    async with open_sqlite_checkpointer(db_path) as saver:
        svc = SupportWorkflowService(
            investigation_agent=inv,  # type: ignore[arg-type]
            policy_agent=pol,  # type: ignore[arg-type]
            resolution_agent=res,  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request="I want a refund for my order.",
                order_id=101,
                selected_refund_items=[RefundItemRequest(order_item_id=1, quantity=1)],
            ),
            context=_ctx(42),
        )

        assert out.workflow_status == WorkflowStatus.COMPLETED
        assert out.current_stage == WorkflowStage.COMPLETED
        assert out.customer_id == 42
        assert out.resumed is False
        assert out.node_sequence == [
            "investigation_node",
            "policy_node",
            "resolution_node",
        ]
        assert out.resolution_result is not None
        assert out.resolution_result.proposal is not None
        assert out.resolution_result.proposal.executed is False
        assert out.resolution_result.proposal.approved is False

        # Inspect persisted state via service
        loaded = await svc.get_workflow_state(out.thread_id, context=_ctx(42))
        assert loaded.thread_id == out.thread_id
        assert loaded.workflow_status == WorkflowStatus.COMPLETED

        # Verify SQLite checkpoint file exists and contains NO TrustedCustomerContext token
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute("SELECT checkpoint FROM checkpoints").fetchall()
            assert len(rows) >= 1
            raw_blob = repr(rows)
            assert "_TRUSTED_CONTEXT_TOKEN" not in raw_blob
            assert "auth_source" not in raw_blob
        finally:
            conn.close()


@pytest.mark.anyio
async def test_investigation_escalation_and_unrecoverable_failure(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "inv_routes.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        # 1. Investigation requiring escalation (MAX_ROUNDS_REACHED) -> ESCALATED
        inv_esc = _ScriptedInvestigationAgent(
            [
                InvestigationAgentResult(
                    customer_id=1,
                    original_request="Help",
                    status=AgentStatus.MAX_ROUNDS_REACHED,
                    investigation_summary="Hit max rounds.",
                    verified_facts=[],
                    tools_invoked=[],
                    evidence_references=[],
                    customer_facing_response="Escalating.",
                    needs_escalation=True,
                    error=AgentError(
                        code=AgentErrorCode.MAXIMUM_ROUNDS_REACHED,
                        message="Max rounds reached.",
                    ),
                )
            ]
        )
        pol_unused = _ScriptedPolicyAgent([])
        res_unused = _ScriptedResolutionAgent([])
        svc = SupportWorkflowService(
            investigation_agent=inv_esc,  # type: ignore[arg-type]
            policy_agent=pol_unused,  # type: ignore[arg-type]
            resolution_agent=res_unused,  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out_esc = await svc.start_workflow(
            WorkflowStartRequest(customer_request="Help"), context=_ctx(1)
        )
        assert out_esc.workflow_status == WorkflowStatus.ESCALATED
        assert out_esc.node_sequence == ["investigation_node", "escalation_node"]
        assert pol_unused.calls == 0

        # 2. Unrecoverable investigation failure -> FAILED
        inv_fail = _ScriptedInvestigationAgent(
            [
                InvestigationAgentResult(
                    customer_id=1,
                    original_request="Help",
                    status=AgentStatus.FAILED,
                    investigation_summary="Model failure.",
                    verified_facts=[],
                    tools_invoked=[],
                    evidence_references=[],
                    customer_facing_response="Failed.",
                    needs_escalation=True,
                    error=AgentError(
                        code=AgentErrorCode.MODEL_RESPONSE_FAILURE,
                        message="Malformed response.",
                    ),
                )
            ]
        )
        svc_fail = SupportWorkflowService(
            investigation_agent=inv_fail,  # type: ignore[arg-type]
            policy_agent=pol_unused,  # type: ignore[arg-type]
            resolution_agent=res_unused,  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out_fail = await svc_fail.start_workflow(
            WorkflowStartRequest(customer_request="Help"), context=_ctx(1)
        )
        assert out_fail.workflow_status == WorkflowStatus.FAILED
        assert out_fail.node_sequence == ["investigation_node", "failure_node"]


@pytest.mark.anyio
async def test_policy_routing_outcomes_and_bounded_retries(tmp_path: Path) -> None:
    db_path = tmp_path / "pol_routes.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        # 1. Conflicting policy evidence -> ESCALATED (skips resolution_node)
        svc_conflict = SupportWorkflowService(
            investigation_agent=_ScriptedInvestigationAgent([_inv_ok(1)]),  # type: ignore[arg-type]
            policy_agent=_ScriptedPolicyAgent(
                [
                    PolicyAgentResult(
                        status=PolicyAgentStatus.CONFLICTING_EVIDENCE,
                        conflicting_evidence=["Policy A vs Policy B"],
                        human_review_recommended=True,
                        error=PolicyAgentError(
                            code=PolicyAgentErrorCode.CONFLICTING_EVIDENCE,
                            message="Conflicting policies.",
                        ),
                    )
                ]
            ),  # type: ignore[arg-type]
            resolution_agent=_ScriptedResolutionAgent([]),  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out_conf = await svc_conflict.start_workflow(
            WorkflowStartRequest(customer_request="I want a refund for my order."),
            context=_ctx(1),
        )
        assert out_conf.workflow_status == WorkflowStatus.ESCALATED
        assert out_conf.node_sequence == [
            "investigation_node",
            "policy_node",
            "escalation_node",
        ]

        # 2. Policy retrieval unavailable -> retries once, then fails (never treated as no_relevant_evidence)
        pol_unavail = _ScriptedPolicyAgent(
            [
                PolicyAgentResult(
                    status=PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
                    error=PolicyAgentError(
                        code=PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE,
                        message="Embedding outage.",
                    ),
                ),
                PolicyAgentResult(
                    status=PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
                    error=PolicyAgentError(
                        code=PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE,
                        message="Embedding outage.",
                    ),
                ),
            ]
        )
        svc_unavail = SupportWorkflowService(
            investigation_agent=_ScriptedInvestigationAgent([_inv_ok(1)]),  # type: ignore[arg-type]
            policy_agent=pol_unavail,  # type: ignore[arg-type]
            resolution_agent=_ScriptedResolutionAgent([]),  # type: ignore[arg-type]
            checkpointer=saver,
            config=WorkflowConfig(max_policy_retries=1),
        )
        out_unavail = await svc_unavail.start_workflow(
            WorkflowStartRequest(customer_request="I want a refund for my order."),
            context=_ctx(1),
        )
        assert pol_unavail.calls == 2  # 1 initial + 1 retry
        assert out_unavail.workflow_status == WorkflowStatus.FAILED
        assert out_unavail.node_sequence == [
            "investigation_node",
            "policy_node",
            "policy_node",
            "failure_node",
        ]
        assert any(
            e.code == PolicyAgentErrorCode.RETRIEVAL_UNAVAILABLE.value
            for e in out_unavail.errors
        )

        # 3. Policy no_relevant_evidence & undetermined -> routed to resolution_node -> ESCALATED (never VALIDATED)
        for pol_status in (
            PolicyAgentStatus.NO_RELEVANT_EVIDENCE,
            PolicyAgentStatus.UNDETERMINED,
        ):
            svc_undet = SupportWorkflowService(
                investigation_agent=_ScriptedInvestigationAgent([_inv_ok(1)]),  # type: ignore[arg-type]
                policy_agent=_ScriptedPolicyAgent(
                    [
                        PolicyAgentResult(
                            status=pol_status,
                            human_review_recommended=True,
                        )
                    ]
                ),  # type: ignore[arg-type]
                resolution_agent=_ScriptedResolutionAgent(
                    [
                        _res_ok(
                            1,
                            status=ResolutionStatus.UNDETERMINED,
                            res_type=ResolutionType.ESCALATION,
                            amount=None,
                            currency=None,
                        )
                    ]
                ),  # type: ignore[arg-type]
                checkpointer=saver,
            )
            out_undet = await svc_undet.start_workflow(
                WorkflowStartRequest(customer_request="I want a refund for my order."),
                context=_ctx(1),
            )
            assert out_undet.workflow_status == WorkflowStatus.ESCALATED
            assert out_undet.resolution_result is not None
            assert out_undet.resolution_result.status == ResolutionStatus.UNDETERMINED


@pytest.mark.anyio
async def test_investigation_retry_success_and_resolution_outcomes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "retries_and_res.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        # 1. Investigation fails once with PROVIDER_UNAVAILABLE, succeeds on retry
        inv_retry = _ScriptedInvestigationAgent(
            [
                InvestigationAgentResult(
                    customer_id=1,
                    original_request="Check order",
                    status=AgentStatus.FAILED,
                    investigation_summary="Timeout",
                    verified_facts=[],
                    tools_invoked=[],
                    evidence_references=[],
                    customer_facing_response="Retrying",
                    needs_escalation=True,
                    error=AgentError(
                        code=AgentErrorCode.PROVIDER_UNAVAILABLE,
                        message="Transient Ollama timeout",
                    ),
                ),
                _inv_ok(1),
            ]
        )
        svc_retry = SupportWorkflowService(
            investigation_agent=inv_retry,  # type: ignore[arg-type]
            policy_agent=_ScriptedPolicyAgent([_pol_ok()]),  # type: ignore[arg-type]
            resolution_agent=_ScriptedResolutionAgent([_res_ok(1)]),  # type: ignore[arg-type]
            checkpointer=saver,
            config=WorkflowConfig(max_investigation_retries=1),
        )
        out = await svc_retry.start_workflow(
            WorkflowStartRequest(customer_request="Check order"),
            context=_ctx(1),
        )
        assert inv_retry.calls == 2
        assert out.workflow_status == WorkflowStatus.COMPLETED
        assert out.node_sequence == [
            "investigation_node",
            "investigation_node",
            "policy_node",
            "resolution_node",
        ]

        # 2. Rejected proposal & Request-information are valid COMPLETED workflow outcomes
        for res_status, res_type in (
            (ResolutionStatus.REJECTED, ResolutionType.REFUND),
            (ResolutionStatus.NEEDS_INFORMATION, ResolutionType.REQUEST_INFORMATION),
        ):
            svc_done = SupportWorkflowService(
                investigation_agent=_ScriptedInvestigationAgent([_inv_ok(1)]),  # type: ignore[arg-type]
                policy_agent=_ScriptedPolicyAgent([_pol_ok()]),  # type: ignore[arg-type]
                resolution_agent=_ScriptedResolutionAgent(
                    [_res_ok(1, status=res_status, res_type=res_type, amount=None, currency=None)]
                ),  # type: ignore[arg-type]
                checkpointer=saver,
            )
            out_done = await svc_done.start_workflow(
                WorkflowStartRequest(customer_request="Check order"),
                context=_ctx(1),
            )
            assert out_done.workflow_status == WorkflowStatus.COMPLETED

        # 3. Resolution FAILED remains FAILED (never reported as COMPLETED)
        svc_res_fail = SupportWorkflowService(
            investigation_agent=_ScriptedInvestigationAgent([_inv_ok(1)]),  # type: ignore[arg-type]
            policy_agent=_ScriptedPolicyAgent([_pol_ok()]),  # type: ignore[arg-type]
            resolution_agent=_ScriptedResolutionAgent(
                [
                    _res_ok(
                        1,
                        status=ResolutionStatus.FAILED,
                        amount=None,
                        currency=None,
                        err=ResolutionAgentError(
                            code=ResolutionErrorCode.INTERNAL_SERVICE_ERROR,
                            message="DB error",
                        ),
                    )
                ]
            ),  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out_res_fail = await svc_res_fail.start_workflow(
            WorkflowStartRequest(customer_request="Check order"),
            context=_ctx(1),
        )
        assert out_res_fail.workflow_status == WorkflowStatus.FAILED
        assert out_res_fail.node_sequence[-1] == "failure_node"


@pytest.mark.anyio
async def test_checkpoint_resume_ownership_and_thread_isolation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "resume.db"
    inv = _ScriptedInvestigationAgent([_inv_ok(10), _inv_ok(20)])
    pol = _ScriptedPolicyAgent([_pol_ok(), _pol_ok()])
    res = _ScriptedResolutionAgent([_res_ok(10), _res_ok(20)])

    async with open_sqlite_checkpointer(db_path) as saver:
        # Interrupt before policy_node to test real checkpoint persistence and resume
        svc = SupportWorkflowService(
            investigation_agent=inv,  # type: ignore[arg-type]
            policy_agent=pol,  # type: ignore[arg-type]
            resolution_agent=res,  # type: ignore[arg-type]
            checkpointer=saver,
            interrupt_before=["policy_node"],
        )

        interrupted = await svc.start_workflow(
            WorkflowStartRequest(customer_request="Refund my order."),
            context=_ctx(10),
            thread_id="thread-cust-10",
        )
        assert interrupted.workflow_status == WorkflowStatus.INTERRUPTED
        assert interrupted.node_sequence == ["investigation_node"]
        assert pol.calls == 0

        # Starting again with same thread_id is rejected
        with pytest.raises(ValidationError):
            await svc.start_workflow(
                WorkflowStartRequest(customer_request="Refund my order."),
                context=_ctx(10),
                thread_id="thread-cust-10",
            )

        # Cross-customer get_workflow_state & resume_workflow are rejected with OwnershipError
        with pytest.raises(OwnershipError):
            await svc.get_workflow_state("thread-cust-10", context=_ctx(20))
        with pytest.raises(OwnershipError):
            await svc.resume_workflow("thread-cust-10", context=_ctx(20))

        # Resume by owning customer completes from policy_node -> resolution_node
        resumed = await svc.resume_workflow("thread-cust-10", context=_ctx(10))
        assert resumed.resumed is True
        assert resumed.workflow_status == WorkflowStatus.COMPLETED
        assert resumed.node_sequence == [
            "investigation_node",
            "policy_node",
            "resolution_node",
        ]
        assert inv.calls == 1  # investigation_node was NOT re-executed on resume!
        assert pol.calls == 1
        assert res.calls == 1

        # Resuming an already completed workflow is rejected
        with pytest.raises(BusinessRuleViolationError):
            await svc.resume_workflow("thread-cust-10", context=_ctx(10))

        # Missing thread raises ResourceNotFoundError
        with pytest.raises(ResourceNotFoundError):
            await svc.get_workflow_state("nonexistent-thread", context=_ctx(10))

        # Independent workflow for customer 20 does not share state with customer 10
        c20_started = await svc.start_workflow(
            WorkflowStartRequest(customer_request="Refund my order."),
            context=_ctx(20),
            thread_id="thread-cust-20",
        )
        assert c20_started.customer_id == 20
        c20_resumed = await svc.resume_workflow("thread-cust-20", context=_ctx(20))
        assert c20_resumed.customer_id == 20
        assert c20_resumed.workflow_status == WorkflowStatus.COMPLETED


@pytest.mark.anyio
async def test_trusted_identity_cannot_be_overwritten_by_agent_output(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "identity.db"
    # Even if a buggy/spoofed agent returns customer_id=999, workflow keeps customer_id=10
    spoofed_inv = _inv_ok(999)
    spoofed_res = _res_ok(999)
    async with open_sqlite_checkpointer(db_path) as saver:
        svc = SupportWorkflowService(
            investigation_agent=_ScriptedInvestigationAgent([spoofed_inv]),  # type: ignore[arg-type]
            policy_agent=_ScriptedPolicyAgent([_pol_ok()]),  # type: ignore[arg-type]
            resolution_agent=_ScriptedResolutionAgent([spoofed_res]),  # type: ignore[arg-type]
            checkpointer=saver,
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(customer_request="Refund my order."),
            context=_ctx(10),
        )
        assert out.customer_id == 10
        assert out.investigation_result is not None
        assert out.investigation_result.customer_id == 10
        assert out.resolution_result is not None
        assert out.resolution_result.customer_id == 10
