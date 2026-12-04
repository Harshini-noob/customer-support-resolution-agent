from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from app.db.models import PolicyChunk, PolicyDocument, PolicyStatus
from app.policies.chunker import ChunkConfig, chunk_policy_document
from app.policies.extractor import extract_policy_document
from app.repositories import PolicyRepository
from app.schemas.policy import PolicyIngestionResult
from app.services.base import BaseService
from app.services.exceptions import BusinessRuleViolationError, ValidationError


class PolicyIngestionService(BaseService):
    """Service coordinating policy extraction, deterministic chunking, and version-safe persistence."""

    def __init__(
        self,
        session: Session,
        *,
        policy_repository: PolicyRepository | None = None,
        chunk_config: ChunkConfig | None = None,
    ) -> None:
        super().__init__(session)
        self._policies = policy_repository or PolicyRepository(session)
        self._chunk_config = chunk_config or ChunkConfig()

    def ingest_file(self, file_path: Path | str) -> PolicyIngestionResult:
        """Extract, chunk, and persist a Markdown policy file transactionally."""
        extracted = extract_policy_document(file_path)
        meta = extracted.metadata

        with self.transaction():
            existing = self._policies.get_by_policy_id_and_version(
                meta.policy_id, meta.version, include_chunks=True
            )

            if existing is not None:
                if existing.status in (PolicyStatus.PUBLISHED, PolicyStatus.ARCHIVED):
                    if existing.content_hash == extracted.content_hash:
                        return PolicyIngestionResult(
                            policy_id=existing.policy_id,
                            version=existing.version,
                            document_id=existing.id,
                            status=existing.status,
                            content_hash=existing.content_hash,
                            chunks_created=0,
                            action="unchanged",
                        )
                    raise BusinessRuleViolationError(
                        f"Policy {meta.policy_id} v{meta.version} is {existing.status.value} "
                        "and cannot be modified; create a new policy version instead."
                    )

                # Draft re-ingestion
                if (
                    existing.content_hash == extracted.content_hash
                    and len(existing.chunks) > 0
                ):
                    return PolicyIngestionResult(
                        policy_id=existing.policy_id,
                        version=existing.version,
                        document_id=existing.id,
                        status=existing.status,
                        content_hash=existing.content_hash,
                        chunks_created=0,
                        action="unchanged",
                    )

                self._policies.delete_chunks_for_document(existing.id)
                existing.title = meta.title
                existing.category = meta.category
                existing.source_path = meta.source_path
                existing.content = extracted.raw_content
                existing.content_hash = extracted.content_hash
                existing.status = meta.status
                existing.effective_from = meta.effective_from
                existing.effective_to = meta.effective_to
                self.session.flush()

                chunks = self._build_chunk_models(existing.id, extracted)
                self._policies.add_chunks(chunks)
                return PolicyIngestionResult(
                    policy_id=existing.policy_id,
                    version=existing.version,
                    document_id=existing.id,
                    status=existing.status,
                    content_hash=existing.content_hash,
                    chunks_created=len(chunks),
                    action="draft_replaced",
                )

            document = PolicyDocument(
                policy_id=meta.policy_id,
                title=meta.title,
                category=meta.category,
                version=meta.version,
                source_path=meta.source_path,
                content=extracted.raw_content,
                content_hash=extracted.content_hash,
                status=meta.status,
                effective_from=meta.effective_from,
                effective_to=meta.effective_to,
            )
            self._policies.add(document)

            chunks = self._build_chunk_models(document.id, extracted)
            self._policies.add_chunks(chunks)
            return PolicyIngestionResult(
                policy_id=document.policy_id,
                version=document.version,
                document_id=document.id,
                status=document.status,
                content_hash=document.content_hash,
                chunks_created=len(chunks),
                action="created",
            )

    def ingest_directory(
        self, directory_path: Path | str
    ) -> list[PolicyIngestionResult]:
        """Ingest all Markdown policy files in a directory in deterministic filename order."""
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            raise ValidationError(
                f"Policy directory not found: {directory.as_posix()}"
            )

        md_files = sorted(directory.glob("*.md"), key=lambda p: p.name)
        if not md_files:
            raise ValidationError(
                f"No Markdown policy files found in {directory.as_posix()}"
            )

        return [self.ingest_file(path) for path in md_files]

    def _build_chunk_models(
        self, document_id: int, extracted: object
    ) -> list[PolicyChunk]:
        generated = chunk_policy_document(extracted, config=self._chunk_config)  # type: ignore[arg-type]
        return [
            PolicyChunk(
                document_id=document_id,
                chunk_index=c.chunk_index,
                content=c.content,
                token_count=c.token_count,
                metadata_json=c.metadata_json,
            )
            for c in generated
        ]
