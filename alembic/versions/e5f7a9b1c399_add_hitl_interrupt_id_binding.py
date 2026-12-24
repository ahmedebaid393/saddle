"""bind HITL human decisions to exact LangGraph interrupt IDs

Revision ID: e5f7a9b1c399
Revises: d4e6f8a0b288
Create Date: 2026-12-24 04:08:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e5f7a9b1c399"
down_revision: str | None = "d4e6f8a0b288"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "governance_runs",
        sa.Column("current_interrupt_id", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "human_decisions",
        sa.Column("interrupt_id", sa.String(length=128), nullable=True),
    )
    op.create_index(
        "ix_human_decisions_interrupt_id",
        "human_decisions",
        ["interrupt_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_human_decisions_interrupt_id", table_name="human_decisions")
    op.drop_column("human_decisions", "interrupt_id")
    op.drop_column("governance_runs", "current_interrupt_id")
