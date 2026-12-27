"""Run an 8-configuration PyTorch hyperparameter search and log it to MLflow.

Run from the project root:
    python -m src.training.tune

The 2025 test split is created by the dataset loader but is NEVER evaluated here.
The winning configuration is selected using validation loss only.
"""

from __future__ import annotations

import itertools
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn

from src.training.dataset import FEATURE_COLUMNS, prepare_dataloaders
from src.training.model import WildfireRiskModel
from src.training.runtime import get_device
from src.training.tracking import ARTIFACT_DIR, EXPERIMENT_NAME, TRACKING_DB, configure_mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
TUNING_DIR = REPORT_DIR / "hyperparameter_tuning"

EPOCHS = 20
RANDOM_SEED = 42
LEARNING_RATES = [0.001, 0.0005]
ARCHITECTURES = [(16, 8), (32, 16)]
BATCH_SIZES = [32, 64]

BEST_CHECKPOINT_FILE = MODEL_DIR / "wildfire_mlp_best.pt"
BEST_SCALER_FILE = MODEL_DIR / "feature_scaler.joblib"
RESULTS_FILE = TUNING_DIR / "tuning_results.csv"
BEST_INFO_FILE = REPORT_DIR / "best_model_info.json"


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for features, labels in loader:
        features = features.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        optimizer.zero_grad()
        outputs = model(features)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        count = labels.size(0)
        total_loss += float(loss.item()) * count
        total_examples += count
    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0
    for features, labels in loader:
        features = features.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        logits = model(features)
        loss = loss_function(logits, labels)
        predictions = torch.argmax(logits, dim=1)
        count = labels.size(0)
        total_loss += float(loss.item()) * count
        total_examples += count
        labels_all.append(labels.cpu().numpy())
        predictions_all.append(predictions.cpu().numpy())

    y_true = np.concatenate(labels_all)
    y_pred = np.concatenate(predictions_all)
    return {
        "validation_loss": total_loss / max(total_examples, 1),
        "validation_accuracy": float(accuracy_score(y_true, y_pred)),
        "validation_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "validation_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "validation_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_loss_curve(history: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss")
    ax.plot(history["epoch"], history["validation_loss"], label="Validation loss")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def checkpoint_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def run_trial(config: dict[str, Any], trial_number: int, device: torch.device) -> dict[str, Any]:
    lr = float(config["learning_rate"])
    hidden1, hidden2 = int(config["hidden1"]), int(config["hidden2"])
    batch_size = int(config["batch_size"])
    run_name = f"trial_{trial_number:02d}_lr_{lr}_h_{hidden1}_{hidden2}_bs_{batch_size}"
    trial_dir = TUNING_DIR / run_name
    trial_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    prepared = prepare_dataloaders(batch_size=batch_size, random_seed=RANDOM_SEED)
    train_loader = prepared["train_loader"]
    validation_loader = prepared["validation_loader"]
    class_weights = prepared["class_weights"].to(device)
    model = WildfireRiskModel(
        input_features=len(FEATURE_COLUMNS), hidden1=hidden1, hidden2=hidden2
    ).to(device)
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history_rows: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "stage": "hyperparameter_tuning",
                "test_set_used": "false",
                "selection_metric": "validation_loss_min",
                "dataset_period": "2023-2025",
                "compute_device": str(device),
            }
        )
        mlflow.log_params(
            {
                "learning_rate": lr,
                "hidden1": hidden1,
                "hidden2": hidden2,
                "batch_size": batch_size,
                "epochs": EPOCHS,
                "optimizer": "Adam",
                "loss_function": "weighted CrossEntropyLoss",
                "random_seed": RANDOM_SEED,
                "input_features": len(FEATURE_COLUMNS),
                "device_type": device.type,
                "torch_version": torch.__version__,
                "cuda_version": str(torch.version.cuda),
            }
        )

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(
                model, train_loader, loss_function, optimizer, device
            )
            validation_metrics = evaluate_validation(
                model, validation_loader, loss_function, device
            )
            row: dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": train_loss,
                **validation_metrics,
            }
            history_rows.append(row)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    **validation_metrics,
                },
                step=epoch,
            )

            print(
                f"  {run_name} | epoch {epoch:02d}/{EPOCHS} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={validation_metrics['validation_loss']:.4f} "
                f"val_f1={validation_metrics['validation_f1']:.4f}"
            )

            if validation_metrics["validation_loss"] < best_validation_loss:
                best_validation_loss = validation_metrics["validation_loss"]
                best_epoch = epoch
                best_metrics = validation_metrics.copy()
                best_state = checkpoint_state(model)

        if best_state is None:
            raise RuntimeError(f"No checkpoint was produced for {run_name}.")

        history = pd.DataFrame(history_rows)
        history_path = trial_dir / "training_history.csv"
        curve_path = trial_dir / "loss_curve.png"
        checkpoint_path = trial_dir / "best_checkpoint.pt"
        scaler_path = trial_dir / "feature_scaler.joblib"
        split_path = trial_dir / "split_summary.json"

        history.to_csv(history_path, index=False)
        torch.save(
            {
                "model_state_dict": best_state,
                "input_features": len(FEATURE_COLUMNS),
                "hidden1": hidden1,
                "hidden2": hidden2,
                "num_classes": 2,
                "feature_columns": FEATURE_COLUMNS,
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "validation_metrics": best_metrics,
                "config": config,
                "random_seed": RANDOM_SEED,
            },
            checkpoint_path,
        )
        joblib.dump(prepared["scaler"], scaler_path)
        split_path.write_text(json.dumps(prepared["split_summary"], indent=2), encoding="utf-8")
        save_loss_curve(history, curve_path, run_name)

        mlflow.log_metrics(
            {
                "best_validation_loss": best_validation_loss,
                "best_validation_accuracy": best_metrics["validation_accuracy"],
                "best_validation_precision": best_metrics["validation_precision"],
                "best_validation_recall": best_metrics["validation_recall"],
                "best_validation_f1": best_metrics["validation_f1"],
                "best_epoch": float(best_epoch),
            }
        )
        mlflow.log_artifacts(str(trial_dir), artifact_path="trial_artifacts")

        result = {
            "run_name": run_name,
            "run_id": run.info.run_id,
            **config,
            "best_epoch": best_epoch,
            **{f"best_{key}": value for key, value in best_metrics.items()},
        }

    return result


def main() -> int:
    print("=" * 78)
    print("PYTORCH HYPERPARAMETER TUNING + MLFLOW TRACKING")
    print("=" * 78)
    print("Tuning plan: 2 learning rates x 2 architectures x 2 batch sizes = 8 runs")
    print(f"Learning rates: {LEARNING_RATES}")
    print(f"Architectures: {ARCHITECTURES}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Epochs per run: {EPOCHS}")
    print("Model selection: lowest validation loss; the 2025 test set stays untouched.")

    configure_mlflow()
    device = get_device()
    print(f"Training batches will be transferred to: {device}")

    configurations = [
        {
            "learning_rate": lr,
            "hidden1": architecture[0],
            "hidden2": architecture[1],
            "batch_size": batch_size,
        }
        for lr, architecture, batch_size in itertools.product(
            LEARNING_RATES, ARCHITECTURES, BATCH_SIZES
        )
    ]
    tuning_plan = {
        "learning_rates": LEARNING_RATES,
        "architectures": [list(item) for item in ARCHITECTURES],
        "batch_sizes": BATCH_SIZES,
        "epochs_per_run": EPOCHS,
        "number_of_runs": len(configurations),
        "selection_metric": "minimum best_validation_loss",
        "test_period": "2025-01-01 to 2025-12-31 (not used during tuning)",
    }
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    (TUNING_DIR / "tuning_plan.json").write_text(
        json.dumps(tuning_plan, indent=2), encoding="utf-8"
    )

    results: list[dict[str, Any]] = []
    for index, config in enumerate(configurations, start=1):
        print("\n" + "-" * 78)
        print(f"STARTING RUN {index}/{len(configurations)}: {config}")
        results.append(run_trial(config, index, device))

    results_df = pd.DataFrame(results).sort_values(
        ["best_validation_loss", "best_validation_f1"],
        ascending=[True, False],
    ).reset_index(drop=True)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_FILE, index=False)
    best = results_df.iloc[0].to_dict()
    best_run_dir = TUNING_DIR / str(best["run_name"])
    checkpoint = torch.load(best_run_dir / "best_checkpoint.pt", map_location="cpu")

    best_model = WildfireRiskModel(
        input_features=int(checkpoint["input_features"]),
        hidden1=int(checkpoint["hidden1"]),
        hidden2=int(checkpoint["hidden2"]),
        num_classes=int(checkpoint["num_classes"]),
    )
    best_model.load_state_dict(checkpoint["model_state_dict"])
    best_model.eval()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_run_dir / "best_checkpoint.pt", BEST_CHECKPOINT_FILE)
    shutil.copy2(best_run_dir / "feature_scaler.joblib", BEST_SCALER_FILE)

    # Log the selected model from CPU memory for portability. Training itself
    # may have used CUDA; the model architecture and weights are device-neutral.
    # MLflow 3 logs the selected PyTorch model as a first-class Logged Model.
    # We store its model_id-based URI for later loading by evaluation/dashboard code.
    input_example = np.zeros((1, len(FEATURE_COLUMNS)), dtype=np.float32)
    output_example = np.zeros((1, 2), dtype=np.float32)
    signature = infer_signature(input_example, output_example)
    with mlflow.start_run(run_name="final_best_model") as final_run:
        mlflow.set_tags(
            {
                "stage": "selected_final_model",
                "selected_by": "minimum_validation_loss",
                "test_set_used": "false",
                "selected_tuning_run_id": str(best["run_id"]),
            }
        )
        mlflow.log_params(
            {
                "learning_rate": float(best["learning_rate"]),
                "hidden1": int(best["hidden1"]),
                "hidden2": int(best["hidden2"]),
                "batch_size": int(best["batch_size"]),
                "epochs": EPOCHS,
                "optimizer": "Adam",
                "loss_function": "weighted CrossEntropyLoss",
                "input_features": len(FEATURE_COLUMNS),
                "selected_tuning_run_id": str(best["run_id"]),
            }
        )
        mlflow.log_metrics(
            {
                "best_validation_loss": float(best["best_validation_loss"]),
                "best_validation_accuracy": float(best["best_validation_accuracy"]),
                "best_validation_precision": float(best["best_validation_precision"]),
                "best_validation_recall": float(best["best_validation_recall"]),
                "best_validation_f1": float(best["best_validation_f1"]),
                "best_epoch": float(best["best_epoch"]),
            }
        )
        mlflow.log_artifact(str(RESULTS_FILE), artifact_path="selection")
        mlflow.log_artifact(str(TUNING_DIR / "tuning_plan.json"), artifact_path="selection")
        mlflow.log_artifacts(str(best_run_dir), artifact_path="selected_trial_artifacts")
        mlflow.log_artifact(str(BEST_CHECKPOINT_FILE), artifact_path="local_checkpoint")
        mlflow.log_artifact(str(BEST_SCALER_FILE), artifact_path="preprocessing")

        model_info = mlflow.pytorch.log_model(
            pytorch_model=best_model,
            name="final_model",
            signature=signature,
            input_example=input_example,
            pip_requirements=[
                f"torch=={torch.__version__}",
                f"mlflow=={mlflow.__version__}",
                f"numpy=={np.__version__}",
            ],
        )
        model_id = getattr(model_info, "model_id", None)
        if not model_id:
            raise RuntimeError("MLflow logged the model but did not return a model_id.")
        model_uri = f"models:/{model_id}"

        best_info = {
            "experiment_name": EXPERIMENT_NAME,
            "final_run_id": final_run.info.run_id,
            "selected_tuning_run_id": str(best["run_id"]),
            "model_id": model_id,
            "model_uri": model_uri,
            "model_name": "final_model",
            "selected_by": "minimum validation loss (2025 test data not used)",
            "best_config": {
                "learning_rate": float(best["learning_rate"]),
                "hidden1": int(best["hidden1"]),
                "hidden2": int(best["hidden2"]),
                "batch_size": int(best["batch_size"]),
                "epochs": EPOCHS,
                "optimizer": "Adam",
                "loss_function": "weighted CrossEntropyLoss",
            },
            "best_validation_metrics": {
                "loss": float(best["best_validation_loss"]),
                "accuracy": float(best["best_validation_accuracy"]),
                "precision": float(best["best_validation_precision"]),
                "recall": float(best["best_validation_recall"]),
                "f1": float(best["best_validation_f1"]),
                "best_epoch": int(best["best_epoch"]),
            },
            "feature_columns": FEATURE_COLUMNS,
        }
        BEST_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
        BEST_INFO_FILE.write_text(json.dumps(best_info, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(BEST_INFO_FILE), artifact_path="model_metadata")

    print("\n" + "=" * 78)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 78)
    print(results_df[[
        "run_name", "learning_rate", "hidden1", "hidden2", "batch_size",
        "best_epoch", "best_validation_loss", "best_validation_f1",
    ]].to_string(index=False))
    print("\nSelected configuration:")
    print(json.dumps(best_info["best_config"], indent=2))
    print(f"Best validation loss: {best_info['best_validation_metrics']['loss']:.4f}")
    print(f"Best validation F1: {best_info['best_validation_metrics']['f1']:.4f}")
    print(f"Saved tuning table: {RESULTS_FILE}")
    print(f"Saved best checkpoint: {BEST_CHECKPOINT_FILE}")
    print(f"Saved feature scaler: {BEST_SCALER_FILE}")
    print(f"Logged model URI: {model_uri}")
    print(f"MLflow tracking database: {TRACKING_DB}")
    print(f"MLflow artifact directory: {ARTIFACT_DIR}")
    print("The 2025 test split was NOT evaluated.")
    print("Next: inspect runs in MLflow, then run the one-time final test evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
