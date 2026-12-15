"""add escalation_cases table

Revision ID: a7c4e9b1d2f6
Revises: f3b8c9d2e1a4
Create Date: 2026-12-14 14:50:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "a7c4e9b1d2f6"
down_revision = "f3b8c9d2e1a4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "escalation_cases",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("escalation_id", sa.String(length=64), nullable=False),
        sa.Column("workflow_id", sa.String(length=128), nullable=False),
        sa.Column("workflow_reference", sa.String(length=32), nullable=True),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("escalation_reason", sa.Text(), nullable=False),
        sa.Column("escalation_category", sa.String(length=64), nullable=False),
        sa.Column("source_stage", sa.String(length=32), nullable=False),
        sa.Column("policy_references_json", sa.JSON(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "open",
                "acknowledged",
                "resolved",
                "dismissed",
                name="escalation_status",
                native_enum=False,
                create_constraint=True,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("assigned_reviewer_id", sa.String(length=128), nullable=True),
        sa.Column("resolution_notes", sa.Text(), nullable=True),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_escalation_cases_customer_id_customers"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_escalation_cases")),
        sa.UniqueConstraint(
            "escalation_id", name=op.f("uq_escalation_cases_escalation_id")
        ),
        sa.UniqueConstraint(
            "workflow_id", name=op.f("uq_escalation_cases_workflow_id")
        ),
    )
    op.create_index(
        op.f("ix_escalation_cases_escalation_id"),
        "escalation_cases",
        ["escalation_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_escalation_cases_workflow_id"),
        "escalation_cases",
        ["workflow_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_escalation_cases_workflow_reference"),
        "escalation_cases",
        ["workflow_reference"],
        unique=False,
    )
    op.create_index(
        op.f("ix_escalation_cases_customer_id"),
        "escalation_cases",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_escalation_cases_status"),
        "escalation_cases",
        ["status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_escalation_cases_created_at"),
        "escalation_cases",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_escalation_cases_status_created_at",
        "escalation_cases",
        ["status", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_escalation_cases_status_created_at", table_name="escalation_cases"
    )
    op.drop_index(op.f("ix_escalation_cases_created_at"), table_name="escalation_cases")
    op.drop_index(op.f("ix_escalation_cases_status"), table_name="escalation_cases")
    op.drop_index(
        op.f("ix_escalation_cases_customer_id"), table_name="escalation_cases"
    )
    op.drop_index(
        op.f("ix_escalation_cases_workflow_reference"), table_name="escalation_cases"
    )
    op.drop_index(
        op.f("ix_escalation_cases_workflow_id"), table_name="escalation_cases"
    )
    op.drop_index(
        op.f("ix_escalation_cases_escalation_id"), table_name="escalation_cases"
    )
    op.drop_table("escalation_cases")
