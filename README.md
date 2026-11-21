# VitraPulse

VitraPulse is a Python project for clinician review of 12-lead ECG recordings. The package setup includes an installed command and deterministic test fixtures for future API tests.

## Set up a checkout

Install uv, then run from the repository root.

```bash
uv python install
uv sync --locked --group training --group kaggle --group export --group service
uv run --locked --no-sync vitrapulse --version
uv run --locked --no-sync pytest
```

The command prints `0.1.0` and the tests run without ECG data, credentials, or model weights. Keep project and tool settings in `pyproject.toml` and update it with `uv.lock` when dependencies change. Keep secrets, local environments, waveforms, and generated model artifacts outside Git. Use notebooks for exploration and put reusable Python code in `src/vitrapulse/`.

## Run the pull request checks

```bash
uv run --locked --no-sync ruff check .
uv run --locked --no-sync ruff format --check .
uv run --locked --no-sync mypy
uv run --locked --no-sync pytest -m 'not integration'
uv run --locked --no-sync pytest -m integration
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

## Prepare data on Kaggle

Install the locked tools with `uv sync --locked --group kaggle`. Store Kaggle API credentials in the CLI's account configuration or inject `KAGGLE_API_TOKEN` from a secret manager. Use a private kernel and a fresh slug for each experiment. The submission bundles only the committed Python source, package metadata, Python version, and lockfile.

```bash
uv run --locked --group kaggle vitrapulse-kaggle auth
uv run --locked --group kaggle vitrapulse-kaggle stage preprocess \
  --kernel "$vp_kaggle_owner/vp-data-v1" --directory artifacts/kaggle/preprocess
```

The first command verifies authentication using a read-only request. The second writes the private Python script and metadata locally. When ready to execute preprocessing, change `stage` to `submit`. The job mounts `prinintya/ptbxl-103`, validates source checksums against the pinned PhysioNet release, and materializes immutable arrays under `data/processed/`. Default output is raw 100 Hz; use `--rate` and `--variant` to cache a paired experiment. Use `gpu-check` in a separate private kernel to verify CUDA visibility without loading ECG data or fitting weights.

```bash
uv run --locked --group kaggle vitrapulse-kaggle status "$vp_kaggle_owner/vp-data-v1/1"
uv run --locked --group kaggle vitrapulse-kaggle logs "$vp_kaggle_owner/vp-data-v1/1" --follow
uv run --locked --group kaggle vitrapulse-kaggle download "$vp_kaggle_owner/vp-data-v1/1" \
  --directory data/processed/kaggle/vp-data-v1/1
```

Pin the returned Kaggle script version and the SHA-256 of `cache.json`. Each waveform array is stored in mV with a checksum. The manifest carries training-only normalization, the two patient-disjoint development cohorts, and checksums for the separate test files. A run opens only the train and validation data.

## Start a baseline after VP-02 approval

```bash
uv run --locked --group training vitrapulse-train --start-training \
  --cache "$vp_cache" --output artifacts/runs --commit "$(git rev-parse HEAD)" \
  --label-approval "$vp_label_approval" \
  --tracking-uri "sqlite:///$PWD/artifacts/mlflow.db"
```

The command reports the MLflow run ID and writes its checkpoint, provenance, and validation loss. Set `--device cuda` where CUDA is available. For Kaggle, use `vitrapulse-kaggle submit train --start-training` with a new private kernel, the preprocessing kernel as `--source`, its `--cache-sha256`, and `--label-approval`. Use the status, logs, and download commands with the returned training kernel version to retrieve the checkpoint and MLflow records.

## Compare validation experiments and freeze thresholds

```bash
uv run --locked --group training vitrapulse-evaluate predict-validation \
  --cache "$vp_cache" --run "$vp_run" --output artifacts/validation.npz
uv run --locked --group training vitrapulse-evaluate compare \
  --predictions artifacts/baseline.npz artifacts/validation.npz \
  --quality-policy "$vp_quality_policy" --output artifacts/selection
```

The comparison aligns ECGs across candidates, splits validation by patient, and reports masked metrics. The quality policy JSON records `macro_auroc_floor`, `comparator_run_id`, and an ML/platform `approval` reference. A passing selection saves the development report and a fingerprinted `frozen.json` with seven thresholds. To generate the validation prediction artifact on Kaggle, use `vitrapulse-kaggle submit evaluate --run-evaluation` with the cache kernel, cache digest, training kernel as `--run-source`, and its exact `--run-sha256`.

## Export and verify a serving package

```bash
uv run --locked --group training --group export vitrapulse-export \
  --cache "$vp_cache" --run "$vp_run" --frozen artifacts/selection/frozen.json \
  --policy "$vp_parity_policy" --workload "$vp_parity_workload" \
  --version "$vp_version" --output artifacts/packages/"$vp_version"
```

The policy JSON records the approved `score_atol`, sorted `batch_sizes` including 1, and `approval` reference. The workload is a NumPy array of original 100 Hz mV traces with shape `(N, 12, 1000)`. The command prints the immutable package digest, saves parity evidence, and rejects a score outside tolerance or any flag mismatch. Keep the workload outside fold 10.

When final evaluation is authorized, supply the exact package and frozen selection. Expect a versioned `final.json` report with per-class counts and metrics.

```bash
uv run --locked --group training --group export vitrapulse-evaluate final \
  --run-final-evaluation --cache "$vp_cache" --run "$vp_run" \
  --frozen artifacts/selection/frozen.json --package artifacts/packages/"$vp_version" \
  --package-sha256 "$vp_package_sha256" --output artifacts/final
```

## Contribute

1. Use one branch and one pull request per VP task. Write scoped Conventional Commits such as `build(ci): add Python pull request checks`.
2. Fill out the pull request template and link the Notion task. Include checked criteria, the run command, expected result, evidence, a failure case, and one review question.
3. Require the **Python checks** job and project-owner approval on protected `main`. To verify the gate on the task PR, temporarily change one fixed model logit, confirm the failing integration check blocks merge, then restore it and confirm the check passes. Link both runs.
4. After CI passes and the project owner approves, merge through GitHub. Fetch `main`, identify the reviewed merge commit, and create an annotated task tag on that commit. For VP-01, use `git tag -a task/vp-01/v1 <merge-commit> -m "VP-01"` and `git push origin task/vp-01/v1`. Link the PR and tag in Notion.
