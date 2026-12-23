"""add tool_connectors table

Revision ID: 9e7a2d4f8b44
Revises: 8d5f1c3e6a33
Create Date: 2026-12-23 14:48:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "9e7a2d4f8b44"
down_revision: str | Sequence[str] | None = "8d5f1c3e6a33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "tool_connectors",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), server_default="", nullable=False),
        sa.Column("endpoint_url", sa.String(length=512), nullable=False),
        sa.Column("encrypted_signing_secret", sa.Text(), nullable=True),
        sa.Column("risk_level", sa.String(length=16), server_default="high", nullable=False),
        sa.Column("parameters_schema", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("timeout_seconds", sa.Float(), server_default="10.0", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default="true", nullable=False),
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
        sa.UniqueConstraint(
            "tenant_id", "namespace", "name", name="uq_tool_connectors_tenant_ns_name"
        ),
    )
    op.create_index(
        op.f("ix_tool_connectors_tenant_id"), "tool_connectors", ["tenant_id"], unique=False
    )
    op.create_index(
        op.f("ix_tool_connectors_namespace"), "tool_connectors", ["namespace"], unique=False
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_tool_connectors_namespace"), table_name="tool_connectors")
    op.drop_index(op.f("ix_tool_connectors_tenant_id"), table_name="tool_connectors")
    op.drop_table("tool_connectors")
