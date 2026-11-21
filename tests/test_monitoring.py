from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.drift import drift_report, signed_performance
from vitrapulse.service.observability import stage


def test_drift_stable_shift_and_unknown_segment() -> None:
    reference = {
        "package_sha256": "digest",
        "version": "r1",
        "groups": {
            "site/device": {
                "quality": {"values": [0.0] * 100, "edges": [0.0, 0.1, 0.5, 1.0]}
            }
        },
    }
    for sample, state in (
        ([0.0] * 100, "stable"),
        ([1.0] * 100, "investigate"),
        ([0.0], "insufficient_reference"),
    ):
        observed = {
            "package_sha256": "digest",
            "groups": {"site/device": {"quality": sample}},
        }
        result = drift_report(reference, observed, limit=0.2, minimum=10)
        assert result["checks"][0]["state"] == state
        assert result["reference_version"] == "r1"
    with pytest.raises(ValueError, match="matching package"):
        drift_report(reference, {"package_sha256": "different"}, limit=0.2, minimum=10)


def test_model_versioned_signed_metrics_and_safe_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = datetime.now(UTC)
    predictions = {
        "site": "known-site",
        "package_sha256": "digest",
        "flags": [True] * 7,
        "saved_at": now,
        "signed_at": now + timedelta(minutes=10),
        "findings": [
            {"label": label, "uncertainty": label == "HYP", "decision": "present"}
            for label in LABEL_ORDER
        ],
    }
    report = signed_performance(
        [predictions, {**predictions, "findings": None, "signed_at": None}]
    )
    row = report["groups"][0]
    assert row["median_label_delay_seconds"] == 600
    assert row["classes"]["MI"]["sensitivity"] == 1
    assert row["classes"]["HYP"]["uncertain"] == 1
    assert row["classes"]["MI"]["coverage"] == 0.5
    correlation = uuid4()
    with pytest.raises(ValueError, match="secret"), stage("intake", correlation):
        raise ValueError("secret token patient waveform")
    assert str(correlation) in caplog.text
    assert "stage_failed" in caplog.text and "secret token" not in caplog.text
