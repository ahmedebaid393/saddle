"""add governance_runs.pending_decision_id and backfill legacy NULL lease_expires_at

Revision ID: d4e6f8a0b288
Revises: c3d5e7f9a177
Create Date: 2026-12-24 03:54:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "d4e6f8a0b288"
down_revision: str | None = "c3d5e7f9a177"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "governance_runs",
        sa.Column("pending_decision_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_index(
        "ix_governance_runs_pending_decision_id",
        "governance_runs",
        ["pending_decision_id"],
    )
    op.create_foreign_key(
        "fk_governance_runs_pending_decision_id",
        "governance_runs",
        "human_decisions",
        ["pending_decision_id"],
        ["id"],
        ondelete="SET NULL",
    )
    # Backfill legacy running rows with NULL lease_expires_at using updated_at + 180s
    # so live recent workers are not reclaimed prematurely while stale rows become recoverable.
    op.execute(
        """
        UPDATE governance_runs
        SET lease_expires_at = updated_at + INTERVAL '180 seconds'
        WHERE status = 'running' AND lease_expires_at IS NULL
        """
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_governance_runs_pending_decision_id",
        "governance_runs",
        type_="foreignkey",
    )
    op.drop_index("ix_governance_runs_pending_decision_id", table_name="governance_runs")
    op.drop_column("governance_runs", "pending_decision_id")
