from __future__ import annotations

import logging

from fastapi import Depends
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.policies.embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from app.schemas.policy import PolicyEvidence, PolicyRetrievalStatus
from app.services.exceptions import DatabaseOperationError, ServiceError, ValidationError
from app.services.policy_retrieval_service import PolicyRetrievalService
from app.tools.registry import ToolDefinition, ToolRegistry
from app.tools.schemas import (
    PolicyEvidenceItem,
    RetrievePolicyEvidenceInput,
    RetrievePolicyEvidenceOutput,
    ToolError,
    ToolResult,
    ToolStatus,
)

logger = logging.getLogger(__name__)


def _to_evidence_item(item: PolicyEvidence) -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        policy_id=item.policy_id,
        title=item.title,
        category=item.category,
        version=item.version,
        source_path=item.source_path,
        section=item.section,
        chunk_index=item.chunk_index,
        content=item.content,
        cosine_distance=item.cosine_distance,
        similarity_score=item.similarity_score,
        effective_from=item.effective_from,
        effective_to=item.effective_to,
        status=item.status,
    )


class PolicyToolset:
    """Read-only policy evidence retrieval tool backed by PolicyRetrievalService."""

    def __init__(self, retrieval_service: PolicyRetrievalService) -> None:
        self._retrieval_service = retrieval_service

    def retrieve_policy_evidence(
        self, params: RetrievePolicyEvidenceInput
    ) -> ToolResult[RetrievePolicyEvidenceOutput]:
        """Retrieve ranked, published policy evidence with source citations."""
        tool_name = "retrieve_policy_evidence"
        try:
            result = self._retrieval_service.retrieve_policy_evidence(
                params.query,
                max_evidence_count=params.max_evidence_count,
                category=params.category,
                policy_id=params.policy_id,
                version=params.version,
                effective_at=params.effective_at,
                include_historical=False,
            )
        except ValidationError as exc:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INVALID_INPUT,
                error=ToolError(code=exc.error_code, message=exc.message),
            )
        except (DatabaseOperationError, SQLAlchemyError, ServiceError, Exception) as exc:
            logger.error(
                "Tool '%s' failed with internal error (%s).",
                tool_name,
                exc.__class__.__name__,
            )
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INTERNAL_ERROR,
                error=ToolError(
                    code="internal_error",
                    message="An internal service error occurred while retrieving policy evidence.",
                ),
            )

        output = RetrievePolicyEvidenceOutput(
            query=result.query,
            retrieved_at=result.retrieved_at,
            retrieval_status=result.status,
            evidence=[_to_evidence_item(item) for item in result.evidence],
            total_evidence_count=result.total_evidence_count,
            diagnostics=dict(result.diagnostics),
        )

        if result.status == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE:
            return ToolResult(
                tool_name=tool_name,
                status=ToolStatus.INTERNAL_ERROR,
                data=output,
                error=ToolError(
                    code="retrieval_unavailable",
                    message="Policy retrieval is temporarily unavailable.",
                ),
            )

        return ToolResult(
            tool_name=tool_name,
            status=ToolStatus.SUCCESS,
            data=output,
        )

    def definitions(self) -> list[ToolDefinition]:
        """Return explicit ToolDefinition for retrieve_policy_evidence."""
        return [
            ToolDefinition(
                name="retrieve_policy_evidence",
                description=(
                    "Read-only semantic retrieval of published, effective company "
                    "policy evidence with exact source citations. Does not make "
                    "eligibility or refund decisions."
                ),
                input_schema=RetrievePolicyEvidenceInput,
                output_schema=RetrievePolicyEvidenceOutput,
                handler=self.retrieve_policy_evidence,
                read_only=True,
                requires_customer_context=False,
            )
        ]


def register_policy_tools(
    registry: ToolRegistry, toolset: PolicyToolset
) -> ToolRegistry:
    """Register policy retrieval tools on an existing ToolRegistry."""
    for definition in toolset.definitions():
        registry.register(definition)
    return registry


def create_policy_tool_registry(
    session: Session,
    provider: EmbeddingProvider,
    *,
    require_trusted_context: bool = True,
) -> ToolRegistry:
    """Construct a ToolRegistry with retrieve_policy_evidence registered."""
    toolset = PolicyToolset(PolicyRetrievalService(session, provider))
    registry = ToolRegistry(require_trusted_context=require_trusted_context)
    return register_policy_tools(registry, toolset)


def get_policy_tool_registry(
    session: Session = Depends(get_db),
) -> ToolRegistry:
    """FastAPI dependency providing a request-scoped policy retrieval ToolRegistry."""
    return create_policy_tool_registry(
        session,
        OllamaEmbeddingProvider(),
        require_trusted_context=True,
    )
