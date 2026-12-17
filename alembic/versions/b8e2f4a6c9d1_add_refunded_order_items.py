"""add refunded_order_items table

Revision ID: b8e2f4a6c9d1
Revises: a7c4e9b1d2f6
Create Date: 2026-12-17 16:35:00.000000
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "b8e2f4a6c9d1"
down_revision = "a7c4e9b1d2f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "refunded_order_items",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("workflow_id", sa.String(length=128), nullable=False),
        sa.Column("order_id", sa.Integer(), nullable=False),
        sa.Column("order_item_id", sa.Integer(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("amount_minor", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(length=3), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "quantity > 0",
            name="ck_refunded_order_items_positive_refunded_item_quantity",
        ),
        sa.CheckConstraint(
            "amount_minor > 0",
            name="ck_refunded_order_items_positive_refunded_item_amount",
        ),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["order_id"], ["orders.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["order_item_id"], ["order_items.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "workflow_id",
            "order_item_id",
            name="uq_refunded_order_items_wf_item",
        ),
    )
    op.create_index(
        "ix_refunded_order_items_customer_id",
        "refunded_order_items",
        ["customer_id"],
    )
    op.create_index(
        "ix_refunded_order_items_order_id",
        "refunded_order_items",
        ["order_id"],
    )
    op.create_index(
        "ix_refunded_order_items_order_item_id",
        "refunded_order_items",
        ["order_item_id"],
    )
    op.create_index(
        "ix_refunded_order_items_workflow_id",
        "refunded_order_items",
        ["workflow_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_refunded_order_items_workflow_id", table_name="refunded_order_items")
    op.drop_index("ix_refunded_order_items_order_item_id", table_name="refunded_order_items")
    op.drop_index("ix_refunded_order_items_order_id", table_name="refunded_order_items")
    op.drop_index("ix_refunded_order_items_customer_id", table_name="refunded_order_items")
    op.drop_table("refunded_order_items")
