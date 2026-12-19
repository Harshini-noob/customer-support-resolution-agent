"""add_policy_chunk_embeddings

Revision ID: b505faedc183
Revises: ddf9bcf19b45
Create Date: 2026-12-03 18:36:57.247101

"""
from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b505faedc183"
down_revision: Union[str, Sequence[str], None] = "ddf9bcf19b45"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # The VECTOR column type requires the pgvector extension. Fresh databases
    # (CI services, new deployments) do not have it, so create it idempotently.
    # Databases already past this revision are unaffected.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column(
        "policy_chunks",
        sa.Column(
            "embedding",
            pgvector.sqlalchemy.vector.VECTOR(dim=1536),
            nullable=True,
        ),
    )
    op.add_column(
        "policy_chunks",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "policy_chunks",
        sa.Column("embedding_dimension", sa.Integer(), nullable=True),
    )
    op.add_column(
        "policy_chunks",
        sa.Column("content_hash", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "policy_chunks",
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        op.f("ix_policy_chunks_embedding_model"),
        "policy_chunks",
        ["embedding_model"],
        unique=False,
    )
    op.create_check_constraint(
        "positive_embedding_dimension",
        "policy_chunks",
        "embedding_dimension IS NULL OR embedding_dimension > 0",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_policy_chunks_positive_embedding_dimension"),
        "policy_chunks",
        type_="check",
    )
    op.drop_index(
        op.f("ix_policy_chunks_embedding_model"), table_name="policy_chunks"
    )
    op.drop_column("policy_chunks", "embedded_at")
    op.drop_column("policy_chunks", "content_hash")
    op.drop_column("policy_chunks", "embedding_dimension")
    op.drop_column("policy_chunks", "embedding_model")
    op.drop_column("policy_chunks", "embedding")
