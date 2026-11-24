# Device waveforms and score explanations

## Upload profiles

| Source and format | Decoder and units | Patient workflow |
| --- | --- | --- |
| Baseline paired WFDB | One matching `.hea` and `.dat`. Header gain, baseline, units, names and sampling rate calibrate the original trace. | The clinician can review readable recordings. A suitable 100 Hz recording can be scored. 500 Hz recordings go to manual review. |
| Device CSV | UTF-8, comma-separated. The first header is `time_s`, followed by lead names and units, e.g. `I [mV]`, `II [mV]`, through `V6 [mV]`. | Fixture-qualified decoder. Patient upload requires a de-identified export from the specific device and profile. |
| Device DICOM | Part 10 12-lead or General ECG, one multiplex group, little-endian implicit or explicit VR, signed 16-bit samples. | Fixture-qualified decoder. Patient upload requires a de-identified export from the specific device and profile. |

CSV timestamps start at zero, increase uniformly in seconds, and give the sample rate. For scoring, provide each of the twelve leads once in any order. Specify V, mV or µV (also uV) for each column. An empty sample is retained as missing. An ambiguous time axis prevents decoding. Readable channels with unknown units, missing or duplicate leads, wrong duration or missing samples receive a manual-review decision.

The DICOM reader uses the MDC channel source code from CID 3001 to identify each lead. `SamplingFrequency` establishes the time axis. The reader multiplies the encoded sample by channel sensitivity and sensitivity correction, then adds channel baseline in the declared UCUM unit. It preserves fractional channel skew and missing samples signaled by the padding value. Uncalibrated channels retain ADC counts for review. [DICOM Waveform Module](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.10.9.html) · [ECG lead codes](https://dicom.nema.org/medical/dicom/current/output/chtml/part16/sect_CID_3001.html)

Call `read_upload(files, format)` for the native channels and `prepare_upload(original)` for the scoring decision. Training and uploads share `prepare_signal`. Uniform 500 Hz adapter inputs use a centered polyphase low-pass FIR, decimation by five and linear endpoint extension. Each 100 Hz model sample aligns to native sample `5*j`. The original acquisition order, samples, scale and rate stay available to the waveform viewer.

## Paired release comparison

```sh
uv run python -m vitrapulse.waveform_comparison --dataset-root data/raw
```

This command checks all training-fold metadata rows with paired 100 Hz and 500 Hz WFDB files. For each usable pair it compares the native 100 Hz input with the resampled 500 Hz input at every lead and time bin. The engineering tolerance is 0.050 mV pooled root-mean-square error (RMSE). A missing pair or an exceeded tolerance gives exit status 1.

| PTB-XL 1.0.3 training result | Measured value |
| --- | ---: |
| Training records | 17,418 |
| Scorable pairs compared | 17,417 |
| Manual review / missing pairs | 1 / 0 |
| Pooled RMSE | 0.07136 mV |
| 95th percentile recording RMSE | 0.06429 mV |
| Maximum recording RMSE | 5.82385 mV |
| Maximum absolute sample difference | 43.82432 mV |

**The 500 Hz comparison exceeded tolerance.** The two largest discrepancies account for 59.95% of the total squared error. An investigation of eight high-error pairs confirmed the release checksums of all 32 source files and matching channel names and mV units. On the worst pair, Fourier resampling gave 5.824 mV RMSE and independent zero-phase IIR decimation gave 5.821 mV RMSE. The cause of the release-pair disagreement still needs signal review. Patient recordings at 500 Hz go to manual review. The native 100 Hz training and scoring path uses the original release data.

## Doctor-only Integrated Gradients

Each explanation uses one selected pre-sigmoid logit, a zero-mV reference in every lead and time bin, and 32 midpoint steps. Signed attribution is computed in canonical model coordinates. For display, each value is assigned to its 10 ms time bin in the corresponding original channel. At 500 Hz this colors five native samples per bin. Zoom and voltage scale operate on the original trace. The database links the explanation, target, method version and reference to its prediction and model version. [Integrated Gradients paper](https://proceedings.mlr.press/v70/sundararajan17a.html)

```sh
uv run pytest -q tests/test_device_waveforms.py tests/test_explanations.py
uv run pytest -q -s tests/test_explanations.py::test_repeatable_matched_windows_references_and_randomized_weights
```

The first command checks physical agreement across WFDB, CSV and DICOM at both rates, anti-aliasing, quality decisions, and original-channel alignment with known target-specific time windows. The second prints a seeded synthetic evaluation. It compares the logit change after zeroing the most strongly attributed window with zeroing a disjoint window of equal length on the same lead. It also measures attribution similarity with a per-lead median reference and after randomizing the weights of a model copy. Package callers can repeat these measurements on a prepared input with `vitrapulse.explanations.evaluate_explanation(model, prepared, target_index, seed=17)`. Interpretation of explanations on real cases belongs to clinical review.
