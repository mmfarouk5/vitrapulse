# Model, evaluation and Kaggle job

## Run the synthetic workflow

From the repository root, install the locked environment and prepare the private job. The second command writes two files and prints the dataset attachment, accelerator, code revision and three commands the job will execute. Preparing the job is local.

```sh
uv sync --locked
uv run python -m vitrapulse.kaggle --job-id owner/vitrapulse-baseline --epochs 1 --output artifacts/kaggle-baseline
uv run python artifacts/kaggle-baseline/run.py --fixture --output artifacts/kaggle-fixture
uv run pytest -q tests/test_model_pipeline.py
```

The fixture executes the packaged entry point with the local locked interpreter. It generates six synthetic 12-lead WFDB recordings, preprocesses them with T05, trains for one epoch on two ECGs, validates on two ECGs and writes a frozen bundle. The outputs are `settings.json`, `train.jsonl`, `checkpoint.pt`, `validation.json` and `bundle.pt`. The synthetic test split is available to the separate held-out evaluation test. CI only runs the fixture.

## Model and evaluation contract

`vitrapulse.model.ECGDataset` selects supervised rows from the named T05 split and memory-maps the native mV signal matrix. The CNN consumes `[batch, 12, 1000]`, applies three Conv1d / ReLU / max-pooling blocks with 32, 64 and 128 channels, averages over time and returns seven logits. Training averages BCE over unmasked entries. An all-masked batch skips the optimizer step. Each training event carries the run identifier. Epoch logs include valid-target counts, updates, loss and elapsed time.

Each logit gets its own sigmoid. Validation fits the threshold maximizing each target's F1, choosing the highest threshold on a tie. A target with fewer than two observed classes uses 0.5 and records its fallback reason. The held-out command accepts a frozen bundle and does not fit thresholds. Clinical agreement on the threshold rule belongs to T18.

The report gives the number of usable, masked, positive and negative entries per target. AUROC requires both classes. Average precision requires at least one positive and equals one for a positive-only target. Sensitivity, specificity and precision require positive labels, negative labels and positive predictions respectively. Undefined values appear as JSON `null`. Each macro average includes the count of targets with defined values. Held-out reports include 95% percentile intervals and the number of defined bootstrap draws for each metric. Resampling draws patients with replacement and includes all ECGs for each patient drawn.

The bundle contains weights, architecture and format versions, label order and mapping version, preprocessing version, lead order, units, shape settings, thresholds, dataset release and artifact hashes, and the code revision. The loader checks the input contract and reloads weights on CPU for serving. The round-trip fixture checks all seven scores at absolute tolerance `1e-7`.

The component commands below illustrate how to train and validate against an existing processed dataset. Use fixture inputs during T06–T17. Reserve real training, clinical agreement on thresholds and the held-out test for T18.

```sh
uv run python -m vitrapulse.train --dataset "$PROCESSED" --output "$RUN" --epochs 1 --seed 17 --device cpu
uv run python -m vitrapulse.evaluation validate --dataset "$PROCESSED" --checkpoint "$RUN/checkpoint.pt" --output "$RUN"
uv run python -m vitrapulse.evaluation test --dataset "$PROCESSED" --bundle "$RUN/bundle.pt" --output "$RUN/test.json" --bootstrap 1000 --seed 17
```

## Submit and retrieve a real run at T18

Set `JOB_ID` to the account and kernel slug. Prepare from the commit selected for T18. The generated script embeds the package source and lock, attaches `prinintya/ptbxl-103`, and requests a private T4 session. It uses internet access to install its isolated Python 3.13 environment and locked dependencies. Preprocessing reads the mounted release; training requests CUDA. Configure Kaggle CLI credentials outside the checkout.

```sh
JOB_ID=your-kaggle-account/vitrapulse-baseline
uv run python -m vitrapulse.kaggle --job-id "$JOB_ID" --epochs 1 --output artifacts/kaggle-baseline
kaggle kernels push --path artifacts/kaggle-baseline --accelerator NvidiaTeslaT4
```

Use the version number returned by the push. Supply the full versioned run ID to both commands.

```sh
VERSION=1
RUN_ID="$JOB_ID/$VERSION"
kaggle kernels status "$RUN_ID"
kaggle kernels output "$RUN_ID" --path "artifacts/kaggle-output/$VERSION"
```

`QUEUED` means Kaggle is waiting for a worker. Download after the named version completes. The private job ends after validation and bundle creation. [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)

## T19 controlled comparison

The proposed change is two training epochs versus the one-epoch baseline. Use the same training source revision, seed 17, native 100 Hz data manifest, masks, preprocessing, model, optimizer, batch size, learning rate and threshold policy. Compare validation macro average precision as the primary endpoint and report per-target tradeoffs. Keep fold 10 sealed while choosing between runs.

After the T18 dependency is complete, prepare the comparison from the baseline checkout with the same Kaggle command above, changing the job slug and passing `--epochs 2`. Use a separate download directory. Preserve the job version, settings and validation report for both runs. Compare each label's AUROC, average precision, sensitivity, specificity and precision alongside support. Review any loss in sensitivity against the clinical team's limits before adopting a change.

[T20 device qualification, review cases and pilot report](pilot-review.md)

Generate the comparison table from the two download directories:

```sh
uv run python -m vitrapulse.compare_runs "$BASELINE" "$EXPERIMENT"
```

To check a downloaded checkpoint against the worker, supply the run directory to the disposable integration workflow. It uploads the fixed synthetic WFDB pair through the API, runs the worker and compares all seven doctor-visible scores against the checkpoint with absolute tolerance `1e-7`.

```sh
VP_ACCEPTANCE_RUN="$BASELINE" ./scripts/test-workflow.sh -q tests/test_review_workflow.py::test_run_bundle_worker_parity
```

[T18 full-release audit and baseline run](baseline-run.md)
