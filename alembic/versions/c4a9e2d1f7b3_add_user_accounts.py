"""add_user_accounts

Revision ID: c4a9e2d1f7b3
Revises: b07e0186f8c4
Create Date: 2026-12-05 15:54:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4a9e2d1f7b3"
down_revision: Union[str, Sequence[str], None] = "b07e0186f8c4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create user_accounts table for database-backed authentication."""
    op.create_table(
        "user_accounts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column(
            "role",
            sa.Enum(
                "customer",
                "reviewer",
                name="account_role",
                native_enum=False,
                create_constraint=True,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column("reviewer_id", sa.String(length=128), nullable=True),
        sa.Column("reviewer_role", sa.String(length=64), nullable=True),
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
        sa.CheckConstraint(
            "(role = 'customer' AND customer_id IS NOT NULL AND reviewer_id IS NULL) "
            "OR (role = 'reviewer' AND reviewer_id IS NOT NULL AND customer_id IS NULL)",
            name=op.f("ck_user_accounts_role_identity_invariant"),
        ),
        sa.CheckConstraint(
            "email = lower(email)",
            name=op.f("ck_user_accounts_email_lowercase"),
        ),
        sa.CheckConstraint(
            "length(trim(email)) > 0",
            name=op.f("ck_user_accounts_email_non_empty"),
        ),
        sa.CheckConstraint(
            "length(password_hash) > 0",
            name=op.f("ck_user_accounts_password_hash_non_empty"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.id"],
            name=op.f("fk_user_accounts_customer_id_customers"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_accounts")),
    )
    op.create_index(
        op.f("ix_user_accounts_customer_id"),
        "user_accounts",
        ["customer_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_user_accounts_email"),
        "user_accounts",
        ["email"],
        unique=True,
    )
    op.create_index(
        op.f("ix_user_accounts_reviewer_id"),
        "user_accounts",
        ["reviewer_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_user_accounts_role"),
        "user_accounts",
        ["role"],
        unique=False,
    )


def downgrade() -> None:
    """Drop user_accounts table."""
    op.drop_index(op.f("ix_user_accounts_role"), table_name="user_accounts")
    op.drop_index(op.f("ix_user_accounts_reviewer_id"), table_name="user_accounts")
    op.drop_index(op.f("ix_user_accounts_email"), table_name="user_accounts")
    op.drop_index(op.f("ix_user_accounts_customer_id"), table_name="user_accounts")
    op.drop_table("user_accounts")
