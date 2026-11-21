# VitraPulse

VitraPulse is a Python project for clinician review of 12-lead ECG recordings. The package setup includes an installed command and deterministic test fixtures for future API tests.

## Set up a checkout

Install uv, then run from the repository root.

```bash
uv python install
uv sync --locked
uv run vitrapulse --version
uv run pytest
```

The command prints `0.1.0` and the tests run without ECG data, credentials, or model weights. Keep project and tool settings in `pyproject.toml` and update it with `uv.lock` when dependencies change. Keep secrets, local environments, waveforms, and generated model artifacts outside Git. Use notebooks for exploration and put reusable Python code in `src/vitrapulse/`.

## Run the pull request checks

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest -m 'not integration'
uv run --locked pytest -m integration
```

Each command should exit successfully. The tests cover the installed command and the fixed model fixture for empty, single-recording, and multi-recording batches. To enable local commit hooks, run `uv run pre-commit install`.

## Contribute

1. Use one branch and one pull request per VP task. Write scoped Conventional Commits such as `build(ci): add Python pull request checks`.
2. Fill out the pull request template and link the Notion task. Include checked criteria, the run command, expected result, evidence, a failure case, and one review question.
3. Require the **Python checks** job and project-owner approval on protected `main`. To verify the gate on the task PR, temporarily change one fixed model logit, confirm the failing integration check blocks merge, then restore it and confirm the check passes. Link both runs.
4. After CI passes and the project owner approves, merge through GitHub. Fetch `main`, identify the reviewed merge commit, and create an annotated task tag on that commit. For VP-01, use `git tag -a task/vp-01/v1 <merge-commit> -m "VP-01"` and `git push origin task/vp-01/v1`. Link the PR and tag in Notion.
