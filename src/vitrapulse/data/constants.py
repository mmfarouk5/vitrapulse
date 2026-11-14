"""Pinned PTB-XL dataset and target-contract constants."""

from typing import Final

DATASET_NAME: Final = "PTB-XL"
DATASET_VERSION: Final = "1.0.3"
DATASET_DOI: Final = "10.13026/kfzx-aw45"
DATASET_URL: Final = "https://physionet.org/content/ptb-xl/1.0.3/"
KAGGLE_MIRROR_URL: Final = "https://www.kaggle.com/datasets/prinintya/ptbxl-103"
DATASET_LICENSE: Final = "CC BY 4.0"
MAPPING_VERSION: Final = "vp-7label-v1"

LABEL_ORDER: Final[tuple[str, ...]] = (
    "NORM",
    "MI",
    "ISCHEMIA",
    "STTC",
    "BBB",
    "OTHER_CD",
    "HYP",
)

TRAIN_FOLDS: Final[frozenset[int]] = frozenset(range(1, 9))
VALIDATION_FOLDS: Final[frozenset[int]] = frozenset({9})
TEST_FOLDS: Final[frozenset[int]] = frozenset({10})

EXPECTED_LEADS: Final[tuple[str, ...]] = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
