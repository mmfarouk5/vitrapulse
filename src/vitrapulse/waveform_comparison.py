"""Compare paired 500 and 100 Hz PTB-XL training recordings in physical mV."""

import argparse
import json
from pathlib import Path

import numpy as np

from vitrapulse.devices import prepare_upload
from vitrapulse.ptbxl import read_metadata
from vitrapulse.waveforms import prepare_ptbxl_record, read_wfdb


def compare_training_pairs(root: Path) -> dict:
    records = read_metadata(root).records
    errors = []
    peak = 0.0
    unavailable = 0
    manual_review = 0
    for record in records.values():
        if record.split != "train":
            continue
        try:
            native = prepare_ptbxl_record(root, record)
            downsampled = prepare_upload(read_wfdb(root / record.filename_hr))
        except FileNotFoundError:
            unavailable += 1
            continue
        if native.model_input_mv is None or downsampled.model_input_mv is None:
            manual_review += 1
            continue
        diff = native.model_input_mv.astype(np.float64) - downsampled.model_input_mv
        errors.append(float(np.sqrt(np.mean(diff**2))))
        peak = max(peak, float(np.abs(diff).max()))
    if not errors:
        raise ValueError("No usable paired training recordings")
    pooled = float(np.sqrt(np.mean(np.square(errors))))
    tolerance = 0.05  # Engineering check across equal-size inputs, in mV.
    return {
        "paired": len(errors),
        "missing": unavailable,
        "manual_review": manual_review,
        "pooled_rmse_mv": pooled,
        "p95_record_rmse_mv": float(np.percentile(errors, 95)),
        "max_record_rmse_mv": max(errors),
        "peak_absolute_error_mv": peak,
        "pooled_rmse_tolerance_mv": tolerance,
        "passed": unavailable == 0 and pooled <= tolerance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    result = compare_training_pairs(parser.parse_args().dataset_root)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
