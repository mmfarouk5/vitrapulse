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

## Import PTB-XL waveforms

Extract PTB-XL v1.0.3 into `data/raw/` with `SHA256SUMS.txt`, both metadata CSVs, and the `records100/` and `records500/` directories at that level. [PhysioNet release](https://physionet.org/content/ptb-xl/1.0.3/)

Run this command from the repository root.

```bash
uv run --locked vitrapulse-import-ptbxl \
  --data-dir data/raw \
  --manifest data/processed/ptbxl-1.0.3/manifest-v1.json
```

The command prints a JSON summary with `ecg_count` of `21799` and `manifest_sha256`. Repeating the command produces the same SHA-256. The import checks the release index and each source file against the published SHA-256 values, then reads both WFDB records for each ECG. Each manifest entry contains the ECG and patient IDs, official fold, original SCP code likelihoods, and raw-relative header and signal paths with their checksums. The waveforms are in mV and use lead-by-sample shapes `(12, 1000)` at 100 Hz and `(12, 5000)` at 500 Hz.

The command reads the raw files in place. Missing files, checksum mismatches, invalid headers, and patient-fold conflicts cause a nonzero exit. The manifest is published only after all records pass.

## Build patient splits and masked targets

```bash
uv run --locked vitrapulse-build-targets \
  --data-dir data/raw \
  --import-manifest data/processed/ptbxl-1.0.3/manifest-v1.json \
  --output-dir data/processed/ptbxl-1.0.3/vp-7label-v1/targets-v1
```

Expect a JSON summary with `target_manifest_sha256` and four files in the output directory. `splits.json` assigns every recording by patient using training folds 1–8, validation fold 9, and final test fold 10. `targets.json` records seven binary values, seven known-label flags, and audit reasons. `class-counts.json` reports positives, negatives, and unknowns for both the retained and full cohorts. The full PTB-XL release has 21,799 assignments and 21,375 retained recordings under the [candidate VP-02 policy](docs/decisions/vp-02-ecg-label-rules.md).

`manifest.json` pins the label order, input import, mapping version and fingerprint, target policy version, and output checksums. Downstream runs should call `vitrapulse.data.targets.load_targets` with the current import hash and record the returned target manifest hash. A changed mapping or policy invalidates older targets. Rebuild in a new version directory for changed inputs. Repeating the same command reuses byte-identical output. Baseline training requires clinical and data lead approval of VP-02.

## Compare ECG preprocessing

```bash
vp_dataset=data/processed/ptbxl-1.0.3/vp-7label-v1
uv run --locked vitrapulse-build-preprocessing \
  --data-dir data/raw \
  --import-manifest data/processed/ptbxl-1.0.3/manifest-v1.json \
  --target-dir "$vp_dataset/targets-v1" \
  --output-dir "$vp_dataset/preprocessing-v1"
uv run --locked vitrapulse-plot-preprocessing \
  --data-dir data/raw \
  --import-manifest data/processed/ptbxl-1.0.3/manifest-v1.json \
  --target-dir "$vp_dataset/targets-v1" \
  --preprocessing-dir "$vp_dataset/preprocessing-v1" \
  --output-dir "$vp_dataset/preprocessing-v1-review"
```

The build prints `preprocessing_manifest_sha256` after it verifies both waveform files at each rate for all 21,799 ECGs. It saves `manifest.json`, `quality.json` and `comparison.json`. The plot command writes paired raw/filtered training examples as PNGs with 12 leads at 100 and 500 Hz. Pass `--ecg-id` for a specific retained training ECG and `--seconds 2` for a two-second view.

The versioned variants reference the original WFDB pairs and compute samples on demand. Use `vitrapulse.data.preprocessing.load_preprocessing` to select ECG IDs by split and variant, read lead-by-sample arrays in mV, and apply the stored per-rate, per-variant training normalization. The dataset exposes targets, known-label masks and the preprocessing manifest hash for run provenance. The comparison reports physical and normalized summaries on training and validation. Test fold data is used only for quality and cohort accounting here.

The [VP-07 review notes](docs/decisions/vp-07-ecg-preprocessing.md) record the candidate filter, quality settings and approval owners. Flagged records remain eligible under the current quality policy.

## Contribute

1. Use one branch and one pull request per VP task. Write scoped Conventional Commits such as `build(ci): add Python pull request checks`.
2. Fill out the pull request template and link the Notion task. Include checked criteria, the run command, expected result, evidence, a failure case, and one review question.
3. Require the **Python checks** job and project-owner approval on protected `main`. To verify the gate on the task PR, temporarily change one fixed model logit, confirm the failing integration check blocks merge, then restore it and confirm the check passes. Link both runs.
4. After CI passes and the project owner approves, merge through GitHub. Fetch `main`, identify the reviewed merge commit, and create an annotated task tag on that commit. For VP-01, use `git tag -a task/vp-01/v1 <merge-commit> -m "VP-01"` and `git push origin task/vp-01/v1`. Link the PR and tag in Notion.
