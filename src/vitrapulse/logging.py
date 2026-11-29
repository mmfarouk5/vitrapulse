"""Shared JSON logging for the vitrapulse package."""

import json
import logging
import sys
from datetime import UTC, datetime


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", None),
        }
        if hasattr(record, "mlflow_run_id"):
            event["mlflow_run_id"] = record.mlflow_run_id
        return json.dumps(event)


def configure_logging(level: int | str = logging.INFO) -> None:
    """Send vitrapulse logs to stdout. Call during application startup."""
    logger = logging.getLogger("vitrapulse")
    logger.setLevel(level)
    logger.propagate = False
    if any(
        isinstance(handler.formatter, _JsonFormatter) for handler in logger.handlers
    ):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    logger.addHandler(handler)
