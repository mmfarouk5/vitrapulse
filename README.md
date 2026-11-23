# VitraPulse

VitraPulse is a Python package for a clinician-reviewed 12-lead ECG workflow.

## Local setup and checks

With Git and uv installed, run these commands from the repository root. uv uses
the Python 3.13 version in `.python-version` and installs the package and its
development tools from `uv.lock`.

```sh
uv sync --locked
uv run pre-commit install
uv run pytest
uv run pre-commit run --all-files
```

The Git hook applies Ruff lint fixes and then formats staged Python files and
notebooks. Review and stage any edits before committing. CI runs the same
locked sync, tests and all-files hook check using a synthetic logging fixture.

## Application logging

Call `configure_logging()` at startup. Use a logger under `vitrapulse` and pass
the request or run ID in `extra`. Each event writes one JSON line to stdout
with a UTC timestamp. Events without a correlation ID use JSON `null`.

```python
import logging

from vitrapulse.logging import configure_logging

configure_logging()
logger = logging.getLogger("vitrapulse.example")
logger.info("Checks completed", extra={"correlation_id": "example-01"})
```

Use aggregate counts and operational messages. Keep patient details, waveform
values, individual scores, clinical notes and credentials out of log messages.
