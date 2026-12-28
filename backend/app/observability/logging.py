import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TextIO

from opentelemetry import trace

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_STRUCTURED_FIELDS: tuple[str, ...] = (
    "event",
    "endpoint",
    "method",
    "status_code",
    "duration_ms",
    "retrieval_mode",
    "cache_hit",
    "cold_start",
    "error_type",
)


def set_request_id(request_id: str | None) -> None:
    request_id_var.set(request_id)


def get_request_id() -> str | None:
    return request_id_var.get()


class JSONLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = getattr(record, "request_id", None) or get_request_id()
        if request_id is not None:
            payload["request_id"] = request_id

        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            payload["trace_id"] = format(span_context.trace_id, "032x")
            payload["span_id"] = format(span_context.span_id, "016x")

        for field_name in _STRUCTURED_FIELDS:
            value = getattr(record, field_name, None)
            if value is not None:
                payload[field_name] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_json_logging(
    level: str = "INFO",
    stream: TextIO | None = None,
    logger_name: str = "solomon",
) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(resolved_level)
    logger.propagate = False
    target_stream = stream if stream is not None else sys.stdout
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    handler = logging.StreamHandler(target_stream)
    handler.setFormatter(JSONLogFormatter())
    logger.addHandler(handler)
    return logger
