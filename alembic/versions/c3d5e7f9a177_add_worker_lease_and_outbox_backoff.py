"""add worker lease fields and outbox backoff columns

Revision ID: c3d5e7f9a177
Revises: b2c4d6e8f066
Create Date: 2026-12-24 03:35:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c3d5e7f9a177"
down_revision: str | None = "b2c4d6e8f066"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("governance_runs", sa.Column("lease_owner", sa.String(length=128), nullable=True))
    op.add_column(
        "governance_runs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "governance_runs",
        sa.Column("execution_attempts", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "governance_runs",
        sa.Column("side_effect_in_progress", sa.Boolean(), server_default="false", nullable=False),
    )
    op.create_index("ix_governance_runs_lease_owner", "governance_runs", ["lease_owner"])
    op.create_index("ix_governance_runs_lease_expires_at", "governance_runs", ["lease_expires_at"])

    op.add_column(
        "outbox_jobs",
        sa.Column("max_attempts", sa.Integer(), server_default="8", nullable=False),
    )
    op.add_column(
        "outbox_jobs",
        sa.Column("next_retry_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_outbox_jobs_next_retry_at", "outbox_jobs", ["next_retry_at"])


def downgrade() -> None:
    op.drop_index("ix_outbox_jobs_next_retry_at", table_name="outbox_jobs")
    op.drop_column("outbox_jobs", "next_retry_at")
    op.drop_column("outbox_jobs", "max_attempts")

    op.drop_index("ix_governance_runs_lease_expires_at", table_name="governance_runs")
    op.drop_index("ix_governance_runs_lease_owner", table_name="governance_runs")
    op.drop_column("governance_runs", "side_effect_in_progress")
    op.drop_column("governance_runs", "execution_attempts")
    op.drop_column("governance_runs", "lease_expires_at")
    op.drop_column("governance_runs", "lease_owner")
