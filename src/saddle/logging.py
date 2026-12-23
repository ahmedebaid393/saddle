import contextvars
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from saddle.guardrails.layer1 import redact_pii

_run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "saddle_run_id", default=None
)


@contextmanager
def bind_run_id(run_id: str) -> Iterator[None]:
    """Bind a governance run_id into async contextvars for structured log correlation."""
    token = _run_id_var.set(run_id)
    try:
        yield
    finally:
        _run_id_var.reset(token)


def current_run_id() -> str | None:
    return _run_id_var.get()


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON formatter with automatic `run_id` correlation and PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
        }
        run_id = getattr(record, "run_id", None) or _run_id_var.get()
        if run_id is not None:
            payload["run_id"] = str(run_id)
        if record.exc_info:
            payload["exception"] = redact_pii(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)
        return

    for handler in root.handlers:
        handler.setFormatter(JsonLogFormatter())
