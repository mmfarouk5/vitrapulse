"""Structured progress and timing for VitraPulse jobs and services."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from os import getenv
from time import perf_counter
from uuid import UUID, uuid4

logger = logging.getLogger("vitrapulse")
CORRELATION_ENV = "VP_CORRELATION_ID"
_current_id: ContextVar[UUID | None] = ContextVar("correlation_id", default=None)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


@cache
def _package_version() -> str:
    try:
        return version("vitrapulse")
    except PackageNotFoundError:
        return "source"


def event(
    name: str,
    correlation_id: UUID,
    *,
    level: int = logging.INFO,
    duration: float | None = None,
    package: str | None = None,
    code: str | None = None,
    completed: int | None = None,
    total: int | None = None,
) -> None:
    doc: dict[str, str | float] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": logging.getLevelName(level),
        "logger": logger.name,
        "message": name,
        "correlation_id": str(correlation_id),
        "event": name,
        "service": "vitrapulse",
    }
    if duration is not None:
        doc["duration_seconds"] = round(duration, 6)
    if package is not None:
        doc["package_version"] = package
    if code is not None:
        doc["error_code"] = code
    if completed is not None:
        doc["completed"] = completed
    if total is not None:
        doc["total"] = total
    logger.log(level, json.dumps(doc, separators=(",", ":")))


@contextmanager
def operation(name: str, *, package: str | None = None) -> Iterator[UUID]:
    inherited = getenv(CORRELATION_ENV)
    correlation_id = _current_id.get() or (UUID(inherited) if inherited else uuid4())
    token = _current_id.set(correlation_id)
    package = package or _package_version()
    started = perf_counter()
    try:
        event(f"{name}.started", correlation_id, package=package)
        yield correlation_id
    except (Exception, KeyboardInterrupt):
        event(
            f"{name}.failed",
            correlation_id,
            duration=perf_counter() - started,
            package=package,
            code="operation_failed",
            level=logging.ERROR,
        )
        raise
    else:
        event(
            f"{name}.completed",
            correlation_id,
            duration=perf_counter() - started,
            package=package,
        )
    finally:
        _current_id.reset(token)


@dataclass
class Progress:
    name: str
    total: int | None = None
    interval_seconds: float = 15.0
    _started: float = field(default_factory=perf_counter, init=False)
    _last: float = field(default_factory=perf_counter, init=False)

    def update(self, completed: int) -> None:
        correlation_id = _current_id.get()
        now = perf_counter()
        if correlation_id and (
            completed == self.total or now - self._last >= self.interval_seconds
        ):
            event(
                f"{self.name}.progress",
                correlation_id,
                duration=now - self._started,
                package=_package_version(),
                completed=completed,
                total=self.total,
            )
            self._last = now
