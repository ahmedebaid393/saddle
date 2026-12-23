"""add policy_profiles table

Revision ID: 8d5f1c3e6a33
Revises: 7c2e9f1a4b22
Create Date: 2026-12-23 14:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "8d5f1c3e6a33"
down_revision: str | Sequence[str] | None = "7c2e9f1a4b22"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "policy_profiles",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("description", sa.Text(), server_default="", nullable=False),
        sa.Column("max_revisions", sa.Integer(), server_default="3", nullable=False),
        sa.Column("risk_review_threshold", sa.Float(), server_default="0.5", nullable=False),
        sa.Column("grounding_min_score", sa.Float(), server_default="0.6", nullable=False),
        sa.Column("rules", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("rate_limit_rpm", sa.Integer(), server_default="60", nullable=False),
        sa.Column("monthly_budget_usd", sa.Float(), nullable=True),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("tenant_id", "namespace", name="uq_policy_profiles_tenant_namespace"),
    )
    op.create_index(
        op.f("ix_policy_profiles_tenant_id"), "policy_profiles", ["tenant_id"], unique=False
    )
    op.create_index(
        op.f("ix_policy_profiles_namespace"), "policy_profiles", ["namespace"], unique=False
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_policy_profiles_namespace"), table_name="policy_profiles")
    op.drop_index(op.f("ix_policy_profiles_tenant_id"), table_name="policy_profiles")
    op.drop_table("policy_profiles")
