# Codex repository instructions

## Goal
Build this project as a reproducible, production-oriented Python ML/DL/AI system.
Keep the architecture small until requirements justify more infrastructure.

## Project rules
- Use `uv` for Python environments, dependency updates and commands. Commit `uv.lock`.
- All reusable and production Python logic lives under `src/<package>/`; it must be installable.
- Notebooks are only for EDA, visual experiments and error analysis. They import project code; do not put production training, inference, or data-pipeline implementations in notebooks.
- Keep data processing, model code, API routes and infrastructure separate.
- Add tests when changing behavior. Run `uv run pytest` and `uv run ruff check .` before reporting success when dependencies are available.
- Use type hints, environment-driven configuration, structured logs and correlation IDs in services.
- Never commit secrets, `.env`, `.venv`, raw private data, large weights, or cloud credentials.
- Do not deploy, publish, push or promote without explicit permission.
- Use scoped Conventional Commits, e.g. `feat(data): validate input records`.

## Work process
1. Inspect repository state, architecture, existing conventions and tests.
2. State current milestone and a small plan before nontrivial edits.
3. Make one focused change and add corresponding tests.
4. Run actual checks; report commands and results, including skipped checks.
5. Update README and project plan when interfaces or setup change.

## Project-specific configuration (fill in)
- Package import name: <vitrapulse>
- Track: <dl>
- Primary quality metric and minimum: <Metric: Macro-AUROC> <Minimum: 0.85>
- Run training/evaluation command: <Training: uv run python -m vitrapulse.training.train> <Evaluation: uv run python -m vitrapulse.evaluation.evaluate>
- Run API command: <uv run uvicorn vitrapulse.api.main:app --host 0.0.0.0 --port 8000>
- Data versioning method: <DVC>
- Deployment target: <container>
