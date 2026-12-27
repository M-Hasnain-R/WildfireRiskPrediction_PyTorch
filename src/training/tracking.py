"""Shared MLflow configuration using SQLite metadata and local artifacts."""

from __future__ import annotations

from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_NAME = "WildfireRiskPrediction_PyTorch"
TRACKING_DB = PROJECT_ROOT / "mlflow.db"
ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"

# SQLite is the supported database-backed tracking store. Use an absolute
# forward-slash URI so this works reliably on Windows paths containing spaces.
TRACKING_URI = f"sqlite:///{TRACKING_DB.resolve().as_posix()}"


def configure_mlflow() -> None:
    """Configure MLflow and create the experiment with a local artifact root."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_DIR.resolve().as_uri(),
        )

    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"MLflow tracking database: {TRACKING_DB}")
    print(f"MLflow artifact directory: {ARTIFACT_DIR}")
