
"""Reusable MLflow tracking utilities for CivicPulse Phase 2."""

import math
import subprocess
from typing import Any

import mlflow


TRACKING_URI = "sqlite:///mlflow.db"

VOLUME_EXPERIMENT = "CivicPulse_Volume_Forecasting"
RESOLUTION_EXPERIMENT = "CivicPulse_Resolution_Time"


def configure_mlflow(experiment_name: str) -> None:
    """Configure the local tracking database and select an experiment."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment_name)


def get_git_commit() -> str:
    """Return the current Git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def log_model_run(
    experiment_name: str,
    run_name: str,
    model_type: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    data_version: str,
    extra_tags: dict[str, str] | None = None,
) -> str:
    """
    Log a model run with parameters, metrics and reproducibility metadata.

    Returns the MLflow run ID.
    """
    if not data_version or not data_version.strip():
        raise ValueError("data_version must be provided.")

    if not model_type or not model_type.strip():
        raise ValueError("model_type must be provided.")

    for metric_name, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Metric '{metric_name}' must be numeric.")
        if not math.isfinite(value):
            raise ValueError(f"Metric '{metric_name}' must be finite.")

    configure_mlflow(experiment_name)

    tags = {
        "model_type": model_type,
        "git_commit": get_git_commit(),
        "data_version": data_version,
        "project": "CivicPulse_Phase_2",
    }

    if extra_tags:
        tags.update(extra_tags)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)

        return run.info.run_id
