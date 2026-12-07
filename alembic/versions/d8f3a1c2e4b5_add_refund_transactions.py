"""add refund_transactions table

Revision ID: d8f3a1c2e4b5
Revises: c4a9e2d1f7b3
Create Date: 2026-12-07 16:20:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "d8f3a1c2e4b5"
down_revision = "c4a9e2d1f7b3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "refund_transactions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("provider_refund_reference", sa.String(length=255), nullable=False),
        sa.Column("idempotency_key", sa.String(length=255), nullable=False),
        sa.Column("workflow_id", sa.String(length=128), nullable=False),
        sa.Column("approval_id", sa.String(length=128), nullable=True),
        sa.Column("payment_id", sa.Integer(), nullable=False),
        sa.Column("order_id", sa.Integer(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("amount_minor", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column("provider_outcome", sa.String(length=32), nullable=False),
        sa.Column("reconciliation_status", sa.String(length=32), nullable=False),
        sa.Column(
            "reconciled_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("amount_minor > 0", name="ck_refund_transactions_positive_refund_amount"),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["order_id"], ["orders.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["payment_id"], ["payments.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("idempotency_key"),
        sa.UniqueConstraint("provider_refund_reference"),
    )
    op.create_index("ix_refund_transactions_approval_id", "refund_transactions", ["approval_id"])
    op.create_index("ix_refund_transactions_customer_id", "refund_transactions", ["customer_id"])
    op.create_index("ix_refund_transactions_idempotency_key", "refund_transactions", ["idempotency_key"])
    op.create_index("ix_refund_transactions_order_id", "refund_transactions", ["order_id"])
    op.create_index("ix_refund_transactions_payment_id", "refund_transactions", ["payment_id"])
    op.create_index("ix_refund_transactions_provider_refund_reference", "refund_transactions", ["provider_refund_reference"])
    op.create_index("ix_refund_transactions_workflow_id", "refund_transactions", ["workflow_id"])


def downgrade() -> None:
    op.drop_index("ix_refund_transactions_workflow_id", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_provider_refund_reference", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_payment_id", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_order_id", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_idempotency_key", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_customer_id", table_name="refund_transactions")
    op.drop_index("ix_refund_transactions_approval_id", table_name="refund_transactions")
    op.drop_table("refund_transactions")
