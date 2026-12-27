"""Re-log the selected checkpoint as a native pickle-based PyTorch Module.

This does NOT rerun training. It reads the already-selected checkpoint, logs a
new MLflow model using serialization_format='pickle', verifies that MLflow
loads it back as a normal torch.nn.Module, and updates best_model_info.json.

Run from the project root:
    python -m src.training.relog_native_model
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow.models import infer_signature
from torch import nn

from src.training.dataset import FEATURE_COLUMNS
from src.training.model import WildfireRiskModel
from src.training.tracking import configure_mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INFO_FILE = PROJECT_ROOT / "reports" / "best_model_info.json"
CHECKPOINT_FILE = PROJECT_ROOT / "models" / "wildfire_mlp_best.pt"
SCALER_FILE = PROJECT_ROOT / "models" / "feature_scaler.joblib"
RESULTS_FILE = PROJECT_ROOT / "reports" / "hyperparameter_tuning" / "tuning_results.csv"
BACKUP_INFO_FILE = PROJECT_ROOT / "reports" / "best_model_info_pt2_backup.json"


def _read_checkpoint(path: Path) -> dict[str, Any]:
    """Load the weights-only checkpoint created by tune.py."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Compatibility fallback for older PyTorch versions.
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Unexpected checkpoint format: {path}")
    return checkpoint


def main() -> int:
    print("=" * 76)
    print("RE-LOG SELECTED MODEL AS NATIVE PYTORCH MODULE (NO RETRAINING)")
    print("=" * 76)

    for required_file in (INFO_FILE, CHECKPOINT_FILE, SCALER_FILE):
        if not required_file.exists():
            raise FileNotFoundError(f"Required project file not found: {required_file}")

    info: dict[str, Any] = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    old_uri = str(info.get("model_uri", ""))
    if not old_uri:
        raise ValueError("model_uri is missing from reports/best_model_info.json")

    if info.get("serialization_format") == "pickle" and info.get("model_uri"):
        print("STOP: best_model_info.json already points to a pickle model.")
        print(f"Current model URI: {info['model_uri']}")
        print("No duplicate model will be logged.")
        return 0

    checkpoint = _read_checkpoint(CHECKPOINT_FILE)
    config = info["best_config"]
    input_features = int(checkpoint.get("input_features", len(FEATURE_COLUMNS)))
    hidden1 = int(checkpoint["hidden1"])
    hidden2 = int(checkpoint["hidden2"])
    num_classes = int(checkpoint.get("num_classes", 2))

    if input_features != len(FEATURE_COLUMNS):
        raise ValueError(
            f"Checkpoint expects {input_features} features but dataset defines "
            f"{len(FEATURE_COLUMNS)}. Refusing to log an incompatible model."
        )

    model = WildfireRiskModel(
        input_features=input_features,
        hidden1=hidden1,
        hidden2=hidden2,
        num_classes=num_classes,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.cpu()
    model.eval()

    # A 2-row torch Tensor confirms that the native module supports batches.
    smoke_input = torch.zeros((2, input_features), dtype=torch.float32)
    with torch.inference_mode():
        smoke_output = model(smoke_input)
    if tuple(smoke_output.shape) != (2, num_classes):
        raise RuntimeError(
            f"Checkpoint smoke test expected (2, {num_classes}), got {tuple(smoke_output.shape)}"
        )

    configure_mlflow()

    # NumPy is used only to describe MLflow's input/output signature. Actual
    # model parameters, training, smoke tests and inference use torch.Tensors.
    input_example = np.zeros((1, input_features), dtype=np.float32)
    output_example = np.zeros((1, num_classes), dtype=np.float32)
    signature = infer_signature(input_example, output_example)

    validation = info["best_validation_metrics"]
    new_model_uri = ""
    new_model_id = ""
    new_run_id = ""

    print(f"Previous PT2 model URI: {old_uri}")
    print("Checkpoint architecture:", f"{input_features} -> {hidden1} -> {hidden2} -> {num_classes}")
    print("Checkpoint tensor smoke test: SUCCESS, input (2, 10) -> output (2, 2)")
    print("Logging format: pickle (native torch.nn.Module)")

    with mlflow.start_run(run_name="final_best_model_native_pickle") as run:
        new_run_id = run.info.run_id
        mlflow.set_tags(
            {
                "stage": "selected_final_model_native_pickle",
                "selected_by": "minimum_validation_loss",
                "test_set_used": "false",
                "source_model_uri": old_uri,
                "serialization_format": "pickle",
                "selected_tuning_run_id": str(info["selected_tuning_run_id"]),
            }
        )
        mlflow.log_params(
            {
                "learning_rate": float(config["learning_rate"]),
                "hidden1": hidden1,
                "hidden2": hidden2,
                "batch_size": int(config["batch_size"]),
                "epochs": int(config["epochs"]),
                "optimizer": str(config["optimizer"]),
                "loss_function": str(config["loss_function"]),
                "input_features": input_features,
                "serialization_format": "pickle",
                "source_model_uri": old_uri,
            }
        )
        mlflow.log_metrics(
            {
                "best_validation_loss": float(validation["loss"]),
                "best_validation_accuracy": float(validation["accuracy"]),
                "best_validation_precision": float(validation["precision"]),
                "best_validation_recall": float(validation["recall"]),
                "best_validation_f1": float(validation["f1"]),
                "best_epoch": float(validation["best_epoch"]),
            }
        )

        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="final_model_native_pickle",
            signature=signature,
            input_example=input_example,
            serialization_format="pickle",
            pip_requirements=[
                f"torch=={torch.__version__.split('+')[0]}",
                f"mlflow=={mlflow.__version__}",
            ],
        )
        new_model_id = str(getattr(model_info, "model_id", "") or "")
        if not new_model_id:
            raise RuntimeError("MLflow did not return a model_id for the pickle model.")
        new_model_uri = f"models:/{new_model_id}"

        mlflow.log_artifact(str(CHECKPOINT_FILE), artifact_path="local_checkpoint")
        mlflow.log_artifact(str(SCALER_FILE), artifact_path="preprocessing")
        if RESULTS_FILE.exists():
            mlflow.log_artifact(str(RESULTS_FILE), artifact_path="selection")

        # Verify the just-logged model before changing the project's model URI.
        reloaded = mlflow.pytorch.load_model(new_model_uri, map_location="cpu")
        if not isinstance(reloaded, nn.Module):
            raise TypeError(
                "The pickle model did not reload as torch.nn.Module. "
                f"Received {type(reloaded).__module__}.{type(reloaded).__name__}."
            )
        reloaded.eval()
        with torch.inference_mode():
            reloaded_output = reloaded(torch.zeros((2, input_features), dtype=torch.float32))
        if tuple(reloaded_output.shape) != (2, num_classes):
            raise RuntimeError(
                "Reloaded MLflow model failed batch smoke test: "
                f"expected (2, {num_classes}), got {tuple(reloaded_output.shape)}"
            )

        if INFO_FILE.exists() and not BACKUP_INFO_FILE.exists():
            shutil.copy2(INFO_FILE, BACKUP_INFO_FILE)

        updated_info = dict(info)
        updated_info["previous_model_uri"] = old_uri
        updated_info["previous_model_id"] = info.get("model_id")
        updated_info["model_id"] = new_model_id
        updated_info["model_uri"] = new_model_uri
        updated_info["model_name"] = "final_model_native_pickle"
        updated_info["serialization_format"] = "pickle"
        updated_info["final_run_id"] = new_run_id
        INFO_FILE.write_text(json.dumps(updated_info, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(INFO_FILE), artifact_path="model_metadata")

    print("\nNATIVE PYTORCH MODEL LOGGED AND VERIFIED")
    print(f"New MLflow model URI: {new_model_uri}")
    print(f"New MLflow model ID: {new_model_id}")
    print(f"New source run ID: {new_run_id}")
    print("Reloaded type: torch.nn.Module")
    print("model.eval(): SUCCESS")
    print("Batch smoke test: SUCCESS, input (2, 10) -> output (2, 2)")
    print(f"Updated model metadata: {INFO_FILE}")
    print(f"Backup of previous metadata: {BACKUP_INFO_FILE}")
    print("No hyperparameter experiments were rerun.")
    print("Next: run python -m src.training.evaluate_test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
