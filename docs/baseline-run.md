# T18 native 100 Hz baseline

The full PTB-XL 1.0.3 rebuild reproduced the published T05 index and waveform hashes. Of 21,799 ECGs, one training ECG required manual review for a constant lead. The supervised counts were 17,072 training, 2,145 validation and 2,157 held-out ECGs. The private training job uses folds 1–8 for optimization and fold 9 for validation.

| Run setting | Value |
| --- | --- |
| Kaggle job | `mmfarouk/vitrapulse-t18-baseline/1` |
| Source revision | `daa1d2ef5a2fca0b19f7f5d984811a37dd41831a` |
| Dataset | `prinintya/ptbxl-103` |
| Accelerator requested | NvidiaTeslaT4 |
| Optimization | One epoch, Adam, learning rate 0.001, batch size 32, seed 17 |

Reproduce the submission and fetch the versioned artifacts from the repository root:

```sh
uv run python -m vitrapulse.preprocess --dataset-root data/raw
uv run python -m vitrapulse.kaggle --job-id mmfarouk/vitrapulse-t18-baseline --epochs 1 --output artifacts/t18-submit
kaggle kernels push --path artifacts/t18-submit --accelerator NvidiaTeslaT4
kaggle kernels status mmfarouk/vitrapulse-t18-baseline/1
kaggle kernels output mmfarouk/vitrapulse-t18-baseline/1 --path artifacts/t18-baseline/1
```

The version number belongs to this submission. A new push produces a new version.

## Technical evaluation decision

The project owner waived clinical review for this implementation. The technical rule was fixed before opening fold 10: for each target, maximize validation F1, choose the highest threshold on ties, and use 0.5 for insufficient validation classes. Use the downloaded baseline bundle unchanged for the held-out evaluation with 1,000 patient-cluster bootstrap replicates and seed 17. Restrict the two-epoch comparison to validation. Clinical acceptance of thresholds and pilot authorization remain unassessed.

## Downloaded baseline results

Training run `934acf86-3c5d-4372-87b2-2a0253acc178` used CUDA. The frozen bundle SHA-256 is `2035f44ff3e8533de429a3c926feb2a6cc3bb1378f4ed5696df3a6212481cf02`. The worker reproduced all seven checkpoint scores on the fixed synthetic upload within absolute tolerance 1e-7. The held-out report used 1,876 patients and 1,000 patient bootstrap samples.

| Metric | Validation | Held-out | Held-out 95% interval |
| --- | ---: | ---: | --- |
| Macro auroc | 0.845 | 0.840 | 0.829–0.850 |
| Macro average precision | 0.547 | 0.553 | 0.532–0.576 |

| Target | Frozen threshold | Test positives / observed | AUROC (95% interval) | AP (95% interval) | Sensitivity | Specificity | Precision |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| NORM | 0.337829 | 963 / 2157 | 0.893 (0.878–0.905) | 0.845 (0.819–0.871) | 0.877 | 0.742 | 0.733 |
| MI | 0.325478 | 550 / 2157 | 0.821 (0.799–0.843) | 0.617 (0.568–0.668) | 0.700 | 0.761 | 0.501 |
| ISCHEMIA | 0.204991 | 248 / 2157 | 0.881 (0.858–0.901) | 0.542 (0.476–0.606) | 0.605 | 0.924 | 0.507 |
| STTC | 0.150020 | 269 / 2135 | 0.792 (0.766–0.817) | 0.286 (0.247–0.333) | 0.743 | 0.744 | 0.295 |
| BBB | 0.174904 | 228 / 2157 | 0.857 (0.826–0.888) | 0.601 (0.524–0.678) | 0.570 | 0.960 | 0.625 |
| OTHER_CD | 0.213706 | 326 / 2157 | 0.799 (0.767–0.827) | 0.473 (0.410–0.539) | 0.577 | 0.858 | 0.420 |
| HYP | 0.171428 | 262 / 2157 | 0.836 (0.811–0.860) | 0.507 (0.446–0.568) | 0.580 | 0.894 | 0.432 |

## Validation errors for doctor review

Each quality column shows missed positives / false alerts at the frozen thresholds. Counts use observed labels. See the private case packet for ECG references and the separate pilot checklist for adjudication.

| Target | All | Unflagged | Possible clipping |
| --- | ---: | ---: | ---: |
| NORM | 101 / 294 | 99 / 291 | 2 / 3 |
| MI | 130 / 363 | 128 / 360 | 2 / 3 |
| ISCHEMIA | 91 / 165 | 90 / 165 | 1 / 0 |
| STTC | 77 / 495 | 76 / 492 | 1 / 3 |
| BBB | 92 / 72 | 92 / 72 | 0 / 0 |
| OTHER_CD | 127 / 284 | 126 / 284 | 1 / 0 |
| HYP | 120 / 190 | 120 / 189 | 0 / 1 |

The local run directory `artifacts/t18-baseline/1/` contains the checkpoint, frozen bundle, settings, validation report, training log, checksum record, doctor review packet and held-out report with intervals for every defined metric.
