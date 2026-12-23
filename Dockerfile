FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv \
    && useradd --create-home --uid 1000 saddle

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY seed ./seed
COPY scripts ./scripts

RUN uv sync --frozen --no-dev \
    && chown -R saddle:saddle /app

ENV PATH="/app/.venv/bin:$PATH"

USER saddle

EXPOSE 8000

CMD ["uvicorn", "saddle.main:app", "--host", "0.0.0.0", "--port", "8000"]
