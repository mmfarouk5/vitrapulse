"""Access to supervised waveform rows and their preprocessing contract."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from vitrapulse.labels import LABEL_ORDER, MAPPING_VERSION
from vitrapulse.models.baseline_cnn import BaselineCNN as BaselineCNN
from vitrapulse.preprocess import (
    DATASET_PREPROCESSING_VERSION,
    INDEX,
    MANIFEST,
    PREPROCESSING_VERSION,
    SIGNALS,
)
from vitrapulse.signals import LEAD_ORDER

SIGNAL_SETTINGS = {
    "rate_hz": 100,
    "samples": 1000,
    "unit": "mV",
    "lead_order": list(LEAD_ORDER),
    "normalization": "none",
}


class ECGDataset(Dataset):
    """Memory-map the prepared waveform matrix. Index positions and patient IDs stay aligned."""

    def __init__(self, directory: Path, split: str, *, require_complete_labels=False):
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown data split")
        self.split = split
        self.manifest = json.loads((directory / MANIFEST).read_text())
        if (
            require_complete_labels
            and self.manifest.get("dataset_preprocessing_version")
            != DATASET_PREPROCESSING_VERSION
        ):
            raise ValueError("Rebuild the dataset with complete labels before training")
        info = self.manifest["signals"]
        if (
            self.manifest["label_order"] != list(LABEL_ORDER)
            or self.manifest["mapping_version"] != MAPPING_VERSION
            or self.manifest["preprocessing_version"] != PREPROCESSING_VERSION
            or info["lead_order"] != list(LEAD_ORDER)
            or info["shape"][1:] != [12, 1000]
            or info["unit"] != "mV"
            or info["dtype"] != "<f4"
            or info["rate_hz"] != 100
            or info["path"] != SIGNALS
        ):
            raise ValueError("Incompatible signal settings, version or label order")
        with (directory / INDEX).open() as stream:
            self.rows = [
                row
                for row in map(json.loads, stream)
                if row["split"] == split and row["supervised_eligible"]
            ]
        if not self.rows:
            raise ValueError(f"No supervised ECGs in {split} split")
        if require_complete_labels and any(
            row["mask"] != [1] * len(LABEL_ORDER) for row in self.rows
        ):
            raise ValueError(f"Skipped labels found in the {split} split")
        self.signals = np.memmap(
            directory / SIGNALS,
            mode="r",
            dtype=info["dtype"],
            shape=tuple(info["shape"]),
        )
        self.dataset_version = f"ptbxl-{self.manifest['release']}/{self.manifest['sha256'][INDEX]}/{self.manifest['sha256'][SIGNALS]}"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        return (
            torch.from_numpy(self.signals[row["signal_row"]].copy()),
            torch.tensor(row["labels"], dtype=torch.float32),
            torch.tensor(row["mask"], dtype=torch.bool),
            row["patient_id"],
        )
