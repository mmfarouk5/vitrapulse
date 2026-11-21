import json
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
import pytest

from vitrapulse.data.ptbxl import LEAD_ORDER
from vitrapulse.service.intake import RecordingInput
from vitrapulse.service.operations import capacity, dsn_redacted, restore


def test_capacity_separates_durable_ack_from_saved_result() -> None:
    sample = RecordingInput.model_validate(
        {
            "patient_ref": "synthetic",
            "captured_at": "2026-11-21T10:00:00Z",
            "device": "test",
            "leads": LEAD_ORDER,
            "rate": 100,
            "units": "mV",
            "waveform": [[0.0] * 1000] * 12,
        }
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert request.headers["Idempotency-Key"]
            assert json.loads(request.content)["leads"] == list(LEAD_ORDER)
            return httpx.Response(202, json={"status_url": f"/jobs/{uuid4()}"})
        return httpx.Response(200, json={"state": "complete"})

    with httpx.Client(
        base_url="https://staging.invalid", transport=httpx.MockTransport(respond)
    ) as client:
        result = capacity(
            client,
            [sample] * 4,
            concurrency=2,
            timeout=3,
            hardware="synthetic",
            cost_per_hour=0,
        )
        assert result["outcomes"] == {"complete": 4}
        assert result["intake_seconds"]["p95"] <= result["result_seconds"]["p95"]
        with pytest.raises(ValueError, match="settings"):
            capacity(
                client,
                [],
                concurrency=2,
                timeout=3,
                hardware="synthetic",
                cost_per_hour=0,
            )


def test_restore_targets_only_an_empty_disposable_database(tmp_path: Path) -> None:
    assert "secret" not in dsn_redacted("dbname=vp_restore_sandbox password=secret")
    with pytest.raises(ValueError, match="disposable"):
        restore(tmp_path / "backup", "dbname=vp_live")
    conn = Mock()
    conn.execute.return_value.fetchone.return_value = {"objects": 0}
    transaction = Mock()
    transaction.return_value.__enter__ = Mock(return_value=conn)
    transaction.return_value.__exit__ = Mock(return_value=False)
    with (
        patch("vitrapulse.service.operations.Database") as db,
        patch("vitrapulse.service.operations.subprocess.run") as command,
    ):
        db.return_value.transaction = transaction
        command.return_value.returncode = 0
        assert (
            restore(tmp_path / "backup", "dbname=vp_restore_sandbox password=secret")
            >= 0
        )
        assert all("secret" not in arg for arg in command.call_args.args[0])
        conn.execute.return_value.fetchone.return_value = {"objects": 1}
        with pytest.raises(ValueError, match="empty"):
            restore(tmp_path / "backup", "dbname=vp_restore_sandbox")
