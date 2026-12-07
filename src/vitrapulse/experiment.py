"""Load architecture-specific experiment settings from TOML."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from vitrapulse.models import DEFAULT_ARCHITECTURE

TRAINING_OPTIONS = {
    "epochs": int,
    "seed": int,
    "batch_size": int,
    "learning_rate": float,
    "weight_decay": float,
    "grad_clip": float,
    "device": str,
    "expected_dataset_version": str,
}
TRACKING_OPTIONS = {"tracking_uri": str, "experiment_name": str, "run_name": str}


@dataclass(frozen=True)
class Experiment:
    architecture: str
    model: dict
    training: dict
    tracking: dict


def _check_options(options: dict, allowed: dict, section: str) -> None:
    unknown = options.keys() - allowed.keys()
    if unknown:
        raise ValueError(f"Unknown {section} settings: {', '.join(sorted(unknown))}")
    for name, value in options.items():
        expected = allowed[name]
        if type(value) is not expected and not (
            expected is float and type(value) is int
        ):
            raise ValueError(f"{section}.{name} must be a {expected.__name__}")


def load_experiment(path: Path | None) -> Experiment:
    document = {}
    if path is not None:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    unknown = document.keys() - {"architecture", "model", "training", "tracking"}
    if unknown:
        raise ValueError(f"Unknown experiment settings: {', '.join(sorted(unknown))}")
    model, training, tracking = (
        document.get(key, {}) for key in ("model", "training", "tracking")
    )
    if not all(isinstance(table, dict) for table in (model, training, tracking)):
        raise ValueError("Expected model, training and tracking tables")
    architecture = document.get("architecture", DEFAULT_ARCHITECTURE)
    if not isinstance(architecture, str):
        raise ValueError("Expected an architecture name")
    _check_options(training, TRAINING_OPTIONS, "training")
    if "grad_clip" in training and training["grad_clip"] <= 0:
        raise ValueError("training.grad_clip must be positive")
    _check_options(tracking, TRACKING_OPTIONS, "tracking")
    return Experiment(architecture, model, training, tracking)


def add_options(parser, options: dict) -> None:
    for name, value_type in options.items():
        parser.add_argument("--" + name.replace("_", "-"), type=value_type)


def with_overrides(settings: dict, args, options: dict) -> dict:
    return {
        **settings,
        **{name: vars(args)[name] for name in options if vars(args)[name] is not None},
    }
