"""add outbox_jobs table and human_decisions.consumed_at

Revision ID: b2c4d6e8f066
Revises: a1b3c5d7e955
Create Date: 2026-12-24 03:20:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b2c4d6e8f066"
down_revision: str | None = "a1b3c5d7e955"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "human_decisions",
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "outbox_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("dedup_key", sa.String(length=160), nullable=False),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("governance_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "decision_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("human_decisions.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=16), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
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
    )
    op.create_index("ix_outbox_jobs_dedup_key", "outbox_jobs", ["dedup_key"], unique=True)
    op.create_index("ix_outbox_jobs_run_id", "outbox_jobs", ["run_id"], unique=False)
    op.create_index("ix_outbox_jobs_status", "outbox_jobs", ["status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_outbox_jobs_status", table_name="outbox_jobs")
    op.drop_index("ix_outbox_jobs_run_id", table_name="outbox_jobs")
    op.drop_index("ix_outbox_jobs_dedup_key", table_name="outbox_jobs")
    op.drop_table("outbox_jobs")
    op.drop_column("human_decisions", "consumed_at")
