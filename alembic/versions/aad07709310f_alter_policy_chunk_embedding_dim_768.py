"""alter_policy_chunk_embedding_dim_768

Revision ID: aad07709310f
Revises: cb40bd8916e7
Create Date: 2026-12-03 19:55:42.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "aad07709310f"
down_revision: Union[str, Sequence[str], None] = "cb40bd8916e7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Change policy_chunks.embedding from vector(1536) to vector(768) safely."""
    op.execute("DROP INDEX IF EXISTS ix_policy_chunks_embedding_hnsw;")
    op.execute(
        """
        UPDATE policy_chunks
        SET embedding = NULL,
            embedding_model = NULL,
            embedding_dimension = NULL,
            content_hash = NULL,
            embedded_at = NULL
        WHERE embedding IS NOT NULL OR embedding_model IS NOT NULL;
        """
    )
    op.execute("ALTER TABLE policy_chunks ALTER COLUMN embedding TYPE vector(768);")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding_hnsw
        ON policy_chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
        """
    )


def downgrade() -> None:
    """Revert policy_chunks.embedding from vector(768) back to vector(1536)."""
    op.execute("DROP INDEX IF EXISTS ix_policy_chunks_embedding_hnsw;")
    op.execute(
        """
        UPDATE policy_chunks
        SET embedding = NULL,
            embedding_model = NULL,
            embedding_dimension = NULL,
            content_hash = NULL,
            embedded_at = NULL
        WHERE embedding IS NOT NULL OR embedding_model IS NOT NULL;
        """
    )
    op.execute("ALTER TABLE policy_chunks ALTER COLUMN embedding TYPE vector(1536);")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding_hnsw
        ON policy_chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
        """
    )
