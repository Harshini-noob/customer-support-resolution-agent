"""add_payment_refunded_amount

Revision ID: daf6805f1e1b
Revises: 2ea07da91e00
Create Date: 2026-12-03 16:36:14.771001

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "daf6805f1e1b"
down_revision: Union[str, Sequence[str], None] = "2ea07da91e00"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "payments",
        sa.Column(
            "refunded_amount_minor",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )
    op.create_check_constraint(
        "non_negative_refunded_amount",
        "payments",
        "refunded_amount_minor >= 0",
    )
    op.create_check_constraint(
        "refunded_not_exceeding_amount",
        "payments",
        "refunded_amount_minor <= amount_minor",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_payments_refunded_not_exceeding_amount"),
        "payments",
        type_="check",
    )
    op.drop_constraint(
        op.f("ck_payments_non_negative_refunded_amount"),
        "payments",
        type_="check",
    )
    op.drop_column("payments", "refunded_amount_minor")
