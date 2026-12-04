"""add_policy_chunk_hnsw_index

Revision ID: cb40bd8916e7
Revises: b505faedc183
Create Date: 2026-12-03 18:45:11.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "cb40bd8916e7"
down_revision: Union[str, Sequence[str], None] = "b505faedc183"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create pgvector HNSW index using cosine distance on policy_chunks.embedding."""
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding_hnsw
        ON policy_chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
        """
    )


def downgrade() -> None:
    """Drop pgvector HNSW index."""
    op.execute("DROP INDEX IF EXISTS ix_policy_chunks_embedding_hnsw;")
