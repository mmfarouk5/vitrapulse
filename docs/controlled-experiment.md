# T19 controlled training experiment

Kaggle run `mmfarouk/vitrapulse-t19-two-epochs/1` changed training from one epoch to two. The baseline and experiment used the same source revision, dataset fingerprint, fold assignment, label masks, seed, optimizer and threshold selection rule. Fold 9 contains 2,145 supervised ECGs. No held-out evaluation was performed for the experiment.

**Technical decision.** Retain two epochs for further validation. The primary validation metric, macro average precision, changed by +0.0866. Per-target average precision improved for NORM, MI, ISCHEMIA, STTC, BBB, OTHER_CD, HYP and declined for no targets. Sensitivity declined for MI, STTC at the respective validation thresholds. The decision concerns further model development. Pilot acceptance requires device and clinical evidence.

Positive/observed counts by target are NORM 955/2145, MI 540/2145, ISCHEMIA 250/2145, STTC 277/2132, BBB 227/2145, OTHER_CD 323/2145, HYP 268/2145.

Baseline run `934acf86-3c5d-4372-87b2-2a0253acc178` and experiment run `c42e27d9-e7ff-4a85-b4e7-b1a3056210b5`. Seed 17, revision `daa1d2ef5a2fca0b19f7f5d984811a37dd41831a`.

| Target | Metric | Baseline | Two epochs | Change |
| --- | --- | ---: | ---: | ---: |
| NORM | auroc | 0.8979 | 0.9232 | +0.0253 |
| NORM | average_precision | 0.8514 | 0.8927 | +0.0414 |
| NORM | sensitivity | 0.8942 | 0.9099 | +0.0157 |
| NORM | specificity | 0.7529 | 0.7824 | +0.0294 |
| NORM | precision | 0.7439 | 0.7704 | +0.0265 |
| MI | auroc | 0.8382 | 0.8598 | +0.0216 |
| MI | average_precision | 0.6167 | 0.6706 | +0.0539 |
| MI | sensitivity | 0.7593 | 0.6722 | -0.0870 |
| MI | specificity | 0.7738 | 0.8723 | +0.0984 |
| MI | precision | 0.5304 | 0.6391 | +0.1087 |
| ISCHEMIA | auroc | 0.8892 | 0.9146 | +0.0253 |
| ISCHEMIA | average_precision | 0.5327 | 0.6000 | +0.0673 |
| ISCHEMIA | sensitivity | 0.6360 | 0.6600 | +0.0240 |
| ISCHEMIA | specificity | 0.9129 | 0.9208 | +0.0079 |
| ISCHEMIA | precision | 0.4907 | 0.5238 | +0.0331 |
| STTC | auroc | 0.7734 | 0.8324 | +0.0590 |
| STTC | average_precision | 0.2789 | 0.3600 | +0.0811 |
| STTC | sensitivity | 0.7256 | 0.6931 | -0.0325 |
| STTC | specificity | 0.7332 | 0.8135 | +0.0803 |
| STTC | precision | 0.2888 | 0.3569 | +0.0681 |
| BBB | auroc | 0.8810 | 0.9372 | +0.0562 |
| BBB | average_precision | 0.6105 | 0.7609 | +0.1504 |
| BBB | sensitivity | 0.5991 | 0.6652 | +0.0661 |
| BBB | specificity | 0.9625 | 0.9765 | +0.0141 |
| BBB | precision | 0.6538 | 0.7704 | +0.1166 |
| OTHER_CD | auroc | 0.8090 | 0.8400 | +0.0309 |
| OTHER_CD | average_precision | 0.4680 | 0.6047 | +0.1367 |
| OTHER_CD | sensitivity | 0.6068 | 0.6068 | +0.0000 |
| OTHER_CD | specificity | 0.8441 | 0.9215 | +0.0774 |
| OTHER_CD | precision | 0.4083 | 0.5782 | +0.1698 |
| HYP | auroc | 0.8241 | 0.8628 | +0.0387 |
| HYP | average_precision | 0.4721 | 0.5473 | +0.0752 |
| HYP | sensitivity | 0.5522 | 0.6082 | +0.0560 |
| HYP | specificity | 0.8988 | 0.9110 | +0.0123 |
| HYP | precision | 0.4379 | 0.4939 | +0.0561 |
| Macro | auroc | 0.8447 | 0.8814 | +0.0367 |
| Macro | average_precision | 0.5472 | 0.6337 | +0.0866 |

## Reproduce

```sh
uv run python -m vitrapulse.kaggle --job-id mmfarouk/vitrapulse-t19-two-epochs --epochs 2 --output artifacts/t19-submit
kaggle kernels push --path artifacts/t19-submit --accelerator NvidiaTeslaT4
kaggle kernels status mmfarouk/vitrapulse-t19-two-epochs/1
kaggle kernels output mmfarouk/vitrapulse-t19-two-epochs/1 --path artifacts/t19-experiment/1
uv run python -m vitrapulse.compare_runs artifacts/t18-baseline/1 artifacts/t19-experiment/1
```
