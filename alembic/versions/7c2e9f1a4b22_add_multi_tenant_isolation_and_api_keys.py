"""add multi-tenant isolation and api_keys table

Revision ID: 7c2e9f1a4b22
Revises: 4a9c3e2d8b11
Create Date: 2026-12-23 14:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "7c2e9f1a4b22"
down_revision: str | Sequence[str] | None = "4a9c3e2d8b11"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("key_prefix", sa.String(length=24), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=24), server_default="runner", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default="true", nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key_hash"),
    )
    op.create_index(op.f("ix_api_keys_tenant_id"), "api_keys", ["tenant_id"], unique=False)
    op.create_index(op.f("ix_api_keys_key_hash"), "api_keys", ["key_hash"], unique=True)

    for table in ("provider_configs", "governance_runs", "policy_documents", "policy_chunks"):
        op.add_column(
            table,
            sa.Column(
                "tenant_id",
                sa.String(length=64),
                server_default="default",
                nullable=False,
            ),
        )
        op.create_index(op.f(f"ix_{table}_tenant_id"), table, ["tenant_id"], unique=False)

    # Scope provider name uniqueness + single default per tenant
    op.execute(
        "ALTER TABLE provider_configs DROP CONSTRAINT IF EXISTS provider_configs_name_key"
    )
    op.create_unique_constraint(
        "uq_provider_configs_tenant_name", "provider_configs", ["tenant_id", "name"]
    )
    op.execute(
        "CREATE UNIQUE INDEX ix_provider_configs_single_default_per_tenant "
        "ON provider_configs (tenant_id) WHERE is_default = true"
    )

    # Scope idempotency_key uniqueness per tenant
    op.execute(
        "DROP INDEX IF EXISTS ix_governance_runs_idempotency_key"
    )
    op.execute(
        "ALTER TABLE governance_runs DROP CONSTRAINT IF EXISTS governance_runs_idempotency_key_key"
    )
    op.create_index(
        op.f("ix_governance_runs_idempotency_key"),
        "governance_runs",
        ["idempotency_key"],
        unique=False,
    )
    op.create_unique_constraint(
        "uq_governance_runs_tenant_idempotency",
        "governance_runs",
        ["tenant_id", "idempotency_key"],
    )


def downgrade() -> None:
    op.drop_constraint("uq_governance_runs_tenant_idempotency", "governance_runs", type_="unique")
    op.execute("DROP INDEX IF EXISTS ix_provider_configs_single_default_per_tenant")
    op.drop_constraint("uq_provider_configs_tenant_name", "provider_configs", type_="unique")
    for table in ("policy_chunks", "policy_documents", "governance_runs", "provider_configs"):
        op.drop_index(op.f(f"ix_{table}_tenant_id"), table_name=table)
        op.drop_column(table, "tenant_id")
    op.drop_index(op.f("ix_api_keys_key_hash"), table_name="api_keys")
    op.drop_index(op.f("ix_api_keys_tenant_id"), table_name="api_keys")
    op.drop_table("api_keys")
