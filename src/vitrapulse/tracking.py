"""Track experiment stages without storing individual ECG data."""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from time import time

from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from vitrapulse.preprocess import PREPROCESSING_VERSION

SPLIT_POLICY = "PTB-XL patient-disjoint strat_fold: train 1-8, validation 9, test 10"


def training_tracking_directory(output: Path) -> Path:
    output = output.resolve()
    return output.with_name(f"{output.name}-tracking")


def _client(output: Path, tracking_uri: str | None) -> tuple[MlflowClient, str | None]:
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        uri = f"sqlite:///{output.resolve() / 'mlflow' / 'tracking.db'}"
    artifact_location = None
    if uri.startswith("sqlite:///"):
        database = Path(uri.removeprefix("sqlite:///")).resolve()
        database.parent.mkdir(parents=True, exist_ok=True)
        artifact_location = (database.parent / "mlflow-artifacts").as_uri()
    return MlflowClient(tracking_uri=uri), artifact_location


@contextmanager
def tracked_run(
    output: Path,
    stage: str,
    *,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    run_name: str | None = None,
    training_run_id: str | None = None,
):
    client, artifact_location = _client(output, tracking_uri)
    name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or "vitrapulse"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(
                name, artifact_location=artifact_location
            )
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment_id = client.get_experiment_by_name(name).experiment_id
    else:
        experiment_id = experiment.experiment_id
    tags = {"stage": stage}
    if training_run_id:
        tags["training_run_id"] = training_run_id
    run = client.create_run(
        experiment_id, tags=tags, run_name=run_name or f"{output.name}-{stage}"
    )
    run_id = run.info.run_id
    try:
        yield client, run_id
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    else:
        client.set_terminated(run_id)


def run_logger(module: str, run_id: str) -> logging.LoggerAdapter:
    return logging.LoggerAdapter(
        logging.getLogger(module), {"correlation_id": run_id, "mlflow_run_id": run_id}
    )


def log_parameters(client, run_id: str, values: dict) -> None:
    params = {
        **values,
        "preprocessing_version": PREPROCESSING_VERSION,
        "split_policy": SPLIT_POLICY,
    }
    model_config = params.pop("model_config", {})
    params.update({f"model.{name}": value for name, value in model_config.items()})
    client.log_batch(
        run_id,
        params=[Param(name, str(value)) for name, value in params.items()],
        synchronous=True,
    )


def log_metrics(client, run_id: str, values: dict, *, step: int = 0) -> None:
    timestamp = int(time() * 1000)
    client.log_batch(
        run_id,
        metrics=[
            Metric(name, value, timestamp, step)
            for name, value in values.items()
            if value is not None
        ],
        synchronous=True,
    )
