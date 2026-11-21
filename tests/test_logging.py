import json
import logging
from uuid import uuid4

import pytest

from vitrapulse.logging import CORRELATION_ENV, Progress, operation


def test_nested_operations_report_progress_with_inherited_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    correlation_id = uuid4()
    monkeypatch.setenv(CORRELATION_ENV, str(correlation_id))
    with (
        caplog.at_level(logging.INFO, logger="vitrapulse"),
        operation("job"),
        operation("scan"),
    ):
        progress = Progress("scan", 2, interval_seconds=float("inf"))
        progress.update(1)
        progress.update(2)

    events = [json.loads(record.message) for record in caplog.records]
    assert [event["message"] for event in events] == [
        "job.started",
        "scan.started",
        "scan.progress",
        "scan.completed",
        "job.completed",
    ]
    assert all(event["correlation_id"] == str(correlation_id) for event in events)
    assert all(
        {"timestamp", "logger", "level", "package_version"} <= e.keys() for e in events
    )
    assert events[2]["completed"] == events[2]["total"] == 2
    assert events[-1]["duration_seconds"] >= 0


def test_failed_operation_logs_safe_error_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="secret token"), operation("scan"):
        raise ValueError("secret token")

    event = json.loads(caplog.records[-1].message)
    assert event["message"] == "scan.failed"
    assert event["error_code"] == "operation_failed"
    assert event["level"] == "ERROR"
    assert "secret token" not in caplog.text
