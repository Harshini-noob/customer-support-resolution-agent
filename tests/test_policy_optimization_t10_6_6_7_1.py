from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import (
    PolicyAgent,
    _LLMAssessmentItem,
    _LLMCitationRef,
    _LLMPolicyAssessmentPayload,
)
from app.agents.policy_agent_schemas import (
    PolicyAgentConfig,
    PolicyAgentRequest,
    PolicyAgentStatus,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
)
from app.agents.schemas import (
    AgentStatus,
    InvestigationAgentResult,
    ToolInvocationAudit,
)
from app.db.models.enums import PolicyCategory, PolicyStatus, ResolutionType
from app.llm.exceptions import LLMTimeoutError
from app.llm.ollama_provider import OllamaLLMProvider
from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMTokenUsage,
    StructuredOutputResult,
)
from app.schemas.policy import (
    PolicyEvidence,
    PolicyRetrievalResult,
    PolicyRetrievalStatus,
)
from app.tools import PolicyToolset, ToolRegistry, ToolStatus, register_policy_tools
from app.tools.context import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStartRequest,
    WorkflowStatus,
)
from app.workflows.nodes import SupportWorkflowNodes, _compute_policy_retrieval_binding_key


def _sample_evidence() -> PolicyEvidence:
    now = datetime.now(UTC)
    return PolicyEvidence(
        chunk_id=501,
        document_id=10,
        policy_id="POL-RET-001",
        title="Standard Electronics Return Policy",
        category=PolicyCategory.RETURN,
        version="1.0.0",
        source_path="data/policies/return_policy.md",
        section="Return Window",
        chunk_index=0,
        content=(
            "Customers may request a return within 30 calendar days from the "
            "recorded UTC delivery date (Order.delivered_at)."
        ),
        cosine_distance=0.11,
        similarity_score=0.89,
        effective_from=now - timedelta(days=90),
        effective_to=None,
        status=PolicyStatus.PUBLISHED,
    )


class _CountingRetrievalService:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.call_count = 0
        self._fail_first = fail_first

    def retrieve_policy_evidence(self, query: str, **kwargs) -> PolicyRetrievalResult:
        del kwargs
        self.call_count += 1
        if self._fail_first and self.call_count == 1:
            return PolicyRetrievalResult(
                query=query,
                retrieved_at=datetime.now(UTC),
                status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                evidence=[],
                total_evidence_count=0,
            )
        return PolicyRetrievalResult(
            query=query,
            retrieved_at=datetime.now(UTC),
            status=PolicyRetrievalStatus.EVIDENCE_FOUND,
            evidence=[_sample_evidence()],
            total_evidence_count=1,
        )


class _TimeoutOncePolicyLLM:
    provider_name = "ollama"
    model_name = "qwen2.5:3b"

    def __init__(self, evidence: PolicyEvidence) -> None:
        self._evidence = evidence
        self.calls = 0
        self.seen_configs: list[LLMGenerationConfig | None] = []

    async def generate_structured(
        self, messages, schema, *, config=None, max_retries=None
    ):
        del messages, schema, max_retries
        self.calls += 1
        self.seen_configs.append(config)
        if self.calls == 1:
            raise LLMTimeoutError("Ollama request timed out after 120.0s.")
        return StructuredOutputResult(
            parsed=_LLMPolicyAssessmentPayload(
                assessments=[
                    _LLMAssessmentItem(
                        policy_id="POL-RET-001",
                        applicable=True,
                        relevant_conditions=["Within 30 calendar days of delivered_at"],
                        supporting_evidence=[self._evidence.content],
                        eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                        explanation="Order delivered within 30-day window.",
                        citations=[
                            _LLMCitationRef(
                                chunk_id=self._evidence.chunk_id,
                                policy_id=self._evidence.policy_id,
                                policy_version=self._evidence.version,
                                section=self._evidence.section,
                                supporting_text=self._evidence.content,
                            )
                        ],
                    )
                ]
            ),
            raw_content="{}",
            attempts=1,
            model=self.model_name,
            provider=self.provider_name,
            usage=LLMTokenUsage(),
        )


def test_ollama_payload_includes_keep_alive_only_when_configured() -> None:
    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="qwen2.5:3b")
    msgs = [
        LLMMessage(role=LLMMessageRole.SYSTEM, content="System"),
        LLMMessage(role=LLMMessageRole.USER, content="User"),
    ]

    without_ka = provider._build_payload(
        LLMRequest(messages=msgs, config=LLMGenerationConfig())
    )
    assert "keep_alive" not in without_ka

    with_ka = provider._build_payload(
        LLMRequest(messages=msgs, config=LLMGenerationConfig(keep_alive="10m"))
    )
    assert with_ka["keep_alive"] == "10m"


def test_collect_investigation_facts_deduplicates_and_preserves_distinct_facts() -> None:
    ts = "2026-12-01T07:08:25.981294+00:00"
    inv = InvestigationAgentResult(
        customer_id=19,
        original_request="Refund my order",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order #12975 is delivered.",
        verified_facts=[
            "Order #12975 is delivered",
            f"Order #12975 delivered_at={ts}.",
            "Target Order #12975: status=delivered, payments=1, returns=0.",
        ],
        tools_invoked=["investigate_customer"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="investigate_customer",
                arguments={"customer_id": 19},
                status=ToolStatus.SUCCESS,
                summary="ok",
            )
        ],
        customer_facing_response="Checked.",
    )
    req = PolicyAgentRequest(
        customer_request="Refund my order",
        investigation_summary="Order #12975 is delivered.",
        investigation_result=inv,
        verified_facts=[
            f"Order #12975 delivered_at={ts}.",
            "Customer #19 owns Order #12975.",
        ],
        requested_categories=[PolicyCategory.RETURN],
    )
    facts = PolicyAgent._collect_investigation_facts(req)
    assert facts == [
        "Order #12975 is delivered.",
        f"Order #12975 delivered_at={ts}.",
        "Target Order #12975: status=delivered, payments=1, returns=0.",
        "Customer #19 owns Order #12975.",
    ]


@pytest.mark.anyio
async def test_policy_retry_reuses_retrieved_evidence_and_preserves_citations() -> None:
    ev = _sample_evidence()
    retrieval = _CountingRetrievalService()
    registry = ToolRegistry(require_trusted_context=False)
    register_policy_tools(registry, PolicyToolset(retrieval))  # type: ignore[arg-type]

    llm = _TimeoutOncePolicyLLM(ev)
    pol_agent = PolicyAgent(
        llm,
        registry,
        config=PolicyAgentConfig(keep_alive="10m"),
    )

    class _FakeInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return InvestigationAgentResult(
                customer_id=context.customer_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Order #12975 verified.",
                verified_facts=[
                    "Order #12975 delivered_at=2026-12-01T07:08:25.981294+00:00."
                ],
                tools_invoked=["investigate_customer"],
                evidence_references=[],
                customer_facing_response="Verified.",
            )

    class _FakeRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return ResolutionAgentResult(
                customer_id=context.customer_id,
                order_id=12975,
                status=ResolutionStatus.VALIDATED,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.NO_ACTION,
                    proposed_action="Eligible",
                    explanation="Eligible for return.",
                    supporting_citations=[],
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=False,
                ),
            )

    svc = SupportWorkflowService(
        investigation_agent=_FakeInv(),
        policy_agent=pol_agent,
        resolution_agent=_FakeRes(),
        checkpointer=MemorySaver(),
        config=WorkflowConfig(max_policy_retries=1),
    )

    res = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="Return my order",
            order_id=12975,
            requested_policy_categories=[PolicyCategory.RETURN],
        ),
        context=create_trusted_customer_context(19, auth_source="test", authenticated=True),
    )

    assert res.workflow_status == WorkflowStatus.COMPLETED
    assert res.policy_attempts == 2
    # Retrieval invoked ONLY ONCE across both PolicyAgent attempts
    assert retrieval.call_count == 1
    assert llm.calls == 2
    assert llm.seen_configs[0] is not None and llm.seen_configs[0].keep_alive == "10m"
    assert res.policy_result is not None
    assert res.policy_result.status == PolicyAgentStatus.ASSESSED
    assert len(res.policy_result.supporting_citations) == 1
    assert res.policy_result.supporting_citations[0].chunk_id == ev.chunk_id
    assert len(res.policy_result.retrieval_audits) == 1
    assert res.policy_result.retrieval_audits[0].evidence_chunk_ids == [ev.chunk_id]


@pytest.mark.anyio
async def test_retrieval_unavailable_not_cached_and_binding_prevents_cross_workflow_or_changed_input_reuse() -> None:
    ev = _sample_evidence()
    retrieval = _CountingRetrievalService(fail_first=True)
    registry = ToolRegistry(require_trusted_context=False)
    register_policy_tools(registry, PolicyToolset(retrieval))  # type: ignore[arg-type]

    llm = _TimeoutOncePolicyLLM(ev)
    pol_agent = PolicyAgent(llm, registry)

    class _FakeInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return InvestigationAgentResult(
                customer_id=context.customer_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Order #12975 verified.",
                verified_facts=[
                    "Order #12975 delivered_at=2026-12-01T07:08:25.981294+00:00."
                ],
                tools_invoked=["investigate_customer"],
                evidence_references=[],
                customer_facing_response="Verified.",
            )

    class _FakeRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None):
            return ResolutionAgentResult(
                customer_id=context.customer_id,
                order_id=12975,
                status=ResolutionStatus.VALIDATED,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.NO_ACTION,
                    proposed_action="Eligible",
                    explanation="Eligible.",
                    supporting_citations=[],
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=False,
                ),
            )

    svc = SupportWorkflowService(
        investigation_agent=_FakeInv(),
        policy_agent=pol_agent,
        resolution_agent=_FakeRes(),
        checkpointer=MemorySaver(),
        config=WorkflowConfig(max_policy_retries=1),
    )

    res = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="Return my order",
            order_id=12975,
            requested_policy_categories=[PolicyCategory.RETURN],
        ),
        context=create_trusted_customer_context(19, auth_source="test", authenticated=True),
    )
    # First attempt failed with RETRIEVAL_UNAVAILABLE, so retry MUST re-attempt retrieval
    assert retrieval.call_count == 2
    assert res.policy_attempts == 2

    # Binding key isolation checks: thread_id, facts, and categories must match
    base_inv = {"verified_facts": ["fact A"]}
    k_base = _compute_policy_retrieval_binding_key(
        thread_id="thr_1",
        customer_request="Return",
        investigation_result=base_inv,
        requested_categories=["return"],
    )
    k_other_thread = _compute_policy_retrieval_binding_key(
        thread_id="thr_2",
        customer_request="Return",
        investigation_result=base_inv,
        requested_categories=["return"],
    )
    k_changed_facts = _compute_policy_retrieval_binding_key(
        thread_id="thr_1",
        customer_request="Return",
        investigation_result={"verified_facts": ["fact B"]},
        requested_categories=["return"],
    )
    k_changed_cats = _compute_policy_retrieval_binding_key(
        thread_id="thr_1",
        customer_request="Return",
        investigation_result=base_inv,
        requested_categories=["refund"],
    )
    assert k_base != k_other_thread
    assert k_base != k_changed_facts
    assert k_base != k_changed_cats

    # Verify policy_node ignores mismatched cached_policy_retrieval directly
    retrieval_direct = _CountingRetrievalService()
    reg_direct = ToolRegistry(require_trusted_context=False)
    register_policy_tools(reg_direct, PolicyToolset(retrieval_direct))  # type: ignore[arg-type]
    llm_direct = _TimeoutOncePolicyLLM(ev)
    llm_direct.calls = 1  # succeed immediately
    nodes = SupportWorkflowNodes(
        investigation_agent=_FakeInv(),
        policy_agent=PolicyAgent(llm_direct, reg_direct),
        resolution_agent=_FakeRes(),
    )
    ctx = create_trusted_customer_context(19, auth_source="test", authenticated=True)
    await nodes.policy_node(
        {
            "thread_id": "thr_2",
            "customer_id": 19,
            "customer_request": "Return",
            "investigation_result": InvestigationAgentResult(
                customer_id=19,
                original_request="Return",
                status=AgentStatus.COMPLETED,
                investigation_summary="ok",
                verified_facts=["fact A"],
                tools_invoked=[],
                evidence_references=[],
                customer_facing_response="ok",
            ).model_dump(mode="json"),
            "requested_policy_categories": ["return"],
            "policy_attempts": 1,
            "policy_result": {"error": {"code": "provider_unavailable"}},
            "cached_policy_retrieval": {
                "binding_key": k_base,  # bound to thr_1, not thr_2!
                "snapshot": {
                    "evidence_items": [ev.model_dump(mode="json")],
                    "retrieval_audits": [],
                    "limit_reached": False,
                },
            },
        },
        {"configurable": {"trusted_customer_context": ctx}},
    )
    assert retrieval_direct.call_count == 1
