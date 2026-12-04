from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.db.models.enums import PolicyCategory, PolicyStatus


class PolicyDocumentMetadata(BaseModel):
    """Validated metadata schema for a PolicyDocument."""

    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    policy_id: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Z0-9][A-Z0-9_-]*$"
    )
    title: str = Field(min_length=1, max_length=255)
    category: PolicyCategory
    version: str = Field(min_length=1, max_length=32, pattern=r"^\d+\.\d+\.\d+$")
    source_path: str = Field(min_length=1, max_length=500)
    content_hash: str = Field(min_length=64, max_length=64, pattern=r"^[a-fA-F0-9]{64}$")
    status: PolicyStatus = PolicyStatus.DRAFT
    effective_from: datetime
    effective_to: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @model_validator(mode="after")
    def validate_effective_range(self) -> PolicyDocumentMetadata:
        if (
            self.effective_to is not None
            and self.effective_to <= self.effective_from
        ):
            raise ValueError("effective_to must be strictly after effective_from.")
        return self


class PolicyChunkMetadata(BaseModel):
    """Validated metadata schema for a PolicyChunk."""

    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    document_id: int = Field(gt=0)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    token_count: int | None = Field(default=None, ge=0)
    metadata_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class PolicyIngestionResult(BaseModel):
    """Summary of ingesting a single policy document."""

    policy_id: str
    version: str
    document_id: int
    status: PolicyStatus
    content_hash: str
    chunks_created: int
    action: Literal["created", "unchanged", "draft_replaced"]


class EmbeddingGenerationResult(BaseModel):
    """Summary of embedding generation across PolicyChunk records."""

    total_chunks_inspected: int
    chunks_embedded: int
    chunks_skipped: int
    batches_processed: int
    embedding_model: str
    embedding_dimension: int


class PolicySearchResultItem(BaseModel):
    """Ranked policy chunk returned by pgvector cosine-distance retrieval."""

    chunk_id: int
    document_id: int
    policy_id: str
    title: str
    category: PolicyCategory
    version: str
    source_path: str
    status: PolicyStatus
    effective_from: datetime
    effective_to: datetime | None = None
    chunk_index: int
    content: str
    metadata_json: dict[str, Any]
    cosine_distance: float
    similarity_score: float


class PolicyRetrievalResponse(BaseModel):
    """Structured response from semantic policy retrieval."""

    query: str
    top_k: int
    max_cosine_distance: float | None = None
    embedding_model: str
    results: list[PolicySearchResultItem]


class PolicyRetrievalStatus(StrEnum):
    """Explicit outcome status for PolicyRetrievalService."""

    EVIDENCE_FOUND = "evidence_found"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"


class PolicyEvidence(BaseModel):
    """Traceable, source-grounded policy evidence item."""

    chunk_id: int
    document_id: int
    policy_id: str
    title: str
    category: PolicyCategory
    version: str
    source_path: str
    section: str
    chunk_index: int
    content: str
    cosine_distance: float
    similarity_score: float
    effective_from: datetime
    effective_to: datetime | None = None
    status: PolicyStatus


class PolicyRetrievalResult(BaseModel):
    """Structured evidence package returned by PolicyRetrievalService."""

    query: str
    retrieved_at: datetime
    status: PolicyRetrievalStatus
    evidence: list[PolicyEvidence]
    total_evidence_count: int
    diagnostics: dict[str, Any] = Field(default_factory=dict)
