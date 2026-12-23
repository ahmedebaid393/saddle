"""create policy_documents and policy_chunks tables with pgvector

Revision ID: 4a9c3e2d8b11
Revises: 2f4a8b1c7d90
Create Date: 2026-12-23 14:05:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision: str = "4a9c3e2d8b11"
down_revision: str | Sequence[str] | None = "2f4a8b1c7d90"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "policy_documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "status",
            sa.String(length=32),
            server_default="active",
            nullable=False,
        ),
        sa.Column("superseded_by_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("conflict_report", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("s3_key", sa.String(length=512), nullable=True),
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
        sa.ForeignKeyConstraint(
            ["superseded_by_id"],
            ["policy_documents.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_policy_documents_namespace"), "policy_documents", ["namespace"], unique=False
    )
    op.create_index(
        op.f("ix_policy_documents_status"), "policy_documents", ["status"], unique=False
    )

    op.create_table(
        "policy_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["document_id"], ["policy_documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_policy_chunks_document_id"), "policy_chunks", ["document_id"], unique=False
    )
    op.create_index(
        op.f("ix_policy_chunks_namespace"), "policy_chunks", ["namespace"], unique=False
    )
    op.execute(
        "CREATE INDEX ix_policy_chunks_embedding_hnsw "
        "ON policy_chunks USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_policy_chunks_embedding_hnsw")
    op.drop_index(op.f("ix_policy_chunks_namespace"), table_name="policy_chunks")
    op.drop_index(op.f("ix_policy_chunks_document_id"), table_name="policy_chunks")
    op.drop_table("policy_chunks")
    op.drop_index(op.f("ix_policy_documents_status"), table_name="policy_documents")
    op.drop_index(op.f("ix_policy_documents_namespace"), table_name="policy_documents")
    op.drop_table("policy_documents")
