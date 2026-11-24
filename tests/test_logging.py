import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from textwrap import dedent


def test_installed_package_logs_json(tmp_path: Path) -> None:
    script = dedent("""
        import logging
        from vitrapulse.logging import configure_logging

        configure_logging()
        configure_logging()
        logger = logging.getLogger("vitrapulse.smoke")
        logger.info("Checked %d records", 2, extra={"correlation_id": "fixture-01"})
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stderr == ""
    (line,) = result.stdout.splitlines()
    event = json.loads(line)
    timestamp = datetime.fromisoformat(event.pop("timestamp"))
    assert timestamp.utcoffset() == timedelta(0)
    assert event == {
        "level": "INFO",
        "logger": "vitrapulse.smoke",
        "message": "Checked 2 records",
        "correlation_id": "fixture-01",
    }
