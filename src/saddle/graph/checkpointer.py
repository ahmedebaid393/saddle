from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


def sqlalchemy_to_psycopg_dsn(database_url: str) -> str:
    """Convert SQLAlchemy asyncpg URL into a standard libpq/psycopg PostgreSQL DSN."""
    for prefix in ("postgresql+asyncpg://", "postgresql+psycopg://"):
        if database_url.startswith(prefix):
            return "postgresql://" + database_url[len(prefix) :]
    return database_url


@asynccontextmanager
async def postgres_checkpointer(database_url: str) -> AsyncIterator[AsyncPostgresSaver]:
    """Open an AsyncPostgresSaver checkpointer and ensure its tables exist."""
    dsn = sqlalchemy_to_psycopg_dsn(database_url)
    async with AsyncPostgresSaver.from_conn_string(dsn) as checkpointer:
        await checkpointer.setup()
        yield checkpointer
