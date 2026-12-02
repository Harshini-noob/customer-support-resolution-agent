"""add_enum_check_constraints

Revision ID: e27aec958888
Revises: 6c6bbed94e83
Create Date: 2026-12-02 21:32:27.857682

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "e27aec958888"
down_revision: Union[str, Sequence[str], None] = "6c6bbed94e83"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add database-level CHECK constraints for all enum-backed columns."""
    op.create_check_constraint(
        "order_status",
        "orders",
        "status IN ('pending', 'paid', 'processing', 'shipped', 'delivered', 'cancelled', 'refunded')",
    )
    op.create_check_constraint(
        "return_status",
        "returns",
        "status IN ('requested', 'approved', 'in_transit', 'received', 'completed', 'rejected')",
    )
    op.create_check_constraint(
        "inspection_status",
        "returns",
        "inspection_status IN ('pending', 'in_progress', 'passed', 'failed', 'damaged')",
    )
    op.create_check_constraint(
        "payment_status",
        "payments",
        "status IN ('pending', 'authorized', 'captured', 'failed', 'refunded', 'partially_refunded')",
    )
    op.create_check_constraint(
        "ticket_category",
        "tickets",
        "category IN ('order_issue', 'return_request', 'refund_request', 'warranty', 'damaged_item', 'billing', 'general')",
    )
    op.create_check_constraint(
        "ticket_status",
        "tickets",
        "status IN ('open', 'in_progress', 'awaiting_approval', 'resolved', 'closed')",
    )


def downgrade() -> None:
    """Remove database-level CHECK constraints for all enum-backed columns."""
    op.drop_constraint(op.f("ck_tickets_ticket_status"), "tickets", type_="check")
    op.drop_constraint(op.f("ck_tickets_ticket_category"), "tickets", type_="check")
    op.drop_constraint(op.f("ck_payments_payment_status"), "payments", type_="check")
    op.drop_constraint(op.f("ck_returns_inspection_status"), "returns", type_="check")
    op.drop_constraint(op.f("ck_returns_return_status"), "returns", type_="check")
    op.drop_constraint(op.f("ck_orders_order_status"), "orders", type_="check")
