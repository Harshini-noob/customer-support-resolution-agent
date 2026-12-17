"""add workflows index table

Revision ID: c4d7a1e9f2b3
Revises: b8e2f4a6c9d1
Create Date: 2026-12-17 20:30:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c4d7a1e9f2b3"
down_revision: str | None = "b8e2f4a6c9d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "workflows",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("thread_id", sa.String(length=128), nullable=False),
        sa.Column("workflow_reference", sa.String(length=32), nullable=True),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("order_id", sa.Integer(), nullable=True),
        sa.Column("workflow_status", sa.String(length=32), nullable=False),
        sa.Column("current_stage", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_workflows")),
        sa.UniqueConstraint("thread_id", name=op.f("uq_workflows_thread_id")),
        sa.UniqueConstraint(
            "workflow_reference", name=op.f("uq_workflows_workflow_reference")
        ),
    )
    op.create_index(op.f("ix_workflows_thread_id"), "workflows", ["thread_id"], unique=True)
    op.create_index(
        op.f("ix_workflows_workflow_reference"),
        "workflows",
        ["workflow_reference"],
        unique=True,
    )
    op.create_index(
        op.f("ix_workflows_customer_id"), "workflows", ["customer_id"], unique=False
    )
    op.create_index(op.f("ix_workflows_order_id"), "workflows", ["order_id"], unique=False)
    op.create_index(
        op.f("ix_workflows_workflow_status"),
        "workflows",
        ["workflow_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_workflows_current_stage"), "workflows", ["current_stage"], unique=False
    )
    op.create_index(
        "ix_workflows_customer_created_id",
        "workflows",
        ["customer_id", "created_at", "id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_workflows_customer_created_id", table_name="workflows")
    op.drop_index(op.f("ix_workflows_current_stage"), table_name="workflows")
    op.drop_index(op.f("ix_workflows_workflow_status"), table_name="workflows")
    op.drop_index(op.f("ix_workflows_order_id"), table_name="workflows")
    op.drop_index(op.f("ix_workflows_customer_id"), table_name="workflows")
    op.drop_index(op.f("ix_workflows_workflow_reference"), table_name="workflows")
    op.drop_index(op.f("ix_workflows_thread_id"), table_name="workflows")
    op.drop_table("workflows")
