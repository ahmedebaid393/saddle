"""add budget_reservations table

Revision ID: a1b3c5d7e955
Revises: 9e7a2d4f8b44
Create Date: 2026-12-23 22:22:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a1b3c5d7e955"
down_revision: str | Sequence[str] | None = "9e7a2d4f8b44"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "budget_reservations",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("billing_period", sa.String(length=7), nullable=False),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("reserved_usd", sa.Float(), nullable=False),
        sa.Column("actual_usd", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=16), server_default="reserved", nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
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
        sa.ForeignKeyConstraint(["run_id"], ["governance_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id"),
    )
    op.create_index(
        "ix_budget_reservations_scope_period",
        "budget_reservations",
        ["tenant_id", "namespace", "billing_period"],
        unique=False,
    )
    op.create_index(
        op.f("ix_budget_reservations_run_id"), "budget_reservations", ["run_id"], unique=True
    )
    op.create_index(
        op.f("ix_budget_reservations_status"), "budget_reservations", ["status"], unique=False
    )
    op.create_index(
        op.f("ix_budget_reservations_expires_at"),
        "budget_reservations",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_budget_reservations_expires_at"), table_name="budget_reservations")
    op.drop_index(op.f("ix_budget_reservations_status"), table_name="budget_reservations")
    op.drop_index(op.f("ix_budget_reservations_run_id"), table_name="budget_reservations")
    op.drop_index("ix_budget_reservations_scope_period", table_name="budget_reservations")
    op.drop_table("budget_reservations")
