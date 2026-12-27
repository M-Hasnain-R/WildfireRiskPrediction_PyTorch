"""Load the native MLflow PyTorch model and evaluate it once on 2025 data.

Run after `python -m src.training.relog_native_model`:
    python -m src.training.evaluate_test
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn

from src.training.dataset import prepare_dataloaders
from src.training.model_loader import load_pytorch_module_from_mlflow
from src.training.runtime import get_device
from src.training.tracking import configure_mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INFO_FILE = PROJECT_ROOT / "reports" / "best_model_info.json"
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
RESULT_FILE = EVALUATION_DIR / "final_test_metrics.json"
PREDICTIONS_FILE = EVALUATION_DIR / "final_test_predictions.csv"
CONFUSION_FILE = EVALUATION_DIR / "final_test_confusion_matrix.png"
REPORT_FILE = EVALUATION_DIR / "final_test_classification_report.json"


def main() -> int:
    print("=" * 76)
    print("FINAL 2025 TEST EVALUATION — LOAD NATIVE MODEL FROM MLFLOW")
    print("=" * 76)

    if not INFO_FILE.exists():
        raise FileNotFoundError(f"Model metadata not found: {INFO_FILE}")
    if RESULT_FILE.exists():
        print(f"STOP: Final test evaluation already exists: {RESULT_FILE}")
        print("The test set has already been evaluated. No second evaluation will run.")
        return 2

    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    if info.get("serialization_format") != "pickle":
        print("STOP: The selected MLflow URI is not marked as native pickle format.")
        print("Run: python -m src.training.relog_native_model")
        return 1

    config = info["best_config"]
    prepared = prepare_dataloaders(batch_size=int(config["batch_size"]))
    test_loader = prepared["test_loader"]

    configure_mlflow()
    device = get_device()
    class_weights = prepared["class_weights"].to(device)
    model_uri = str(info["model_uri"])

    print(f"Loading MLflow model: {model_uri}")
    model, loaded_format = load_pytorch_module_from_mlflow(model_uri, device)
    print(f"Loaded format: {loaded_format}")
    print(f"Model evaluation mode: {not model.training}")

    # Synthetic tensor smoke test; no 2025 test rows are read in this step.
    feature_count = len(prepared["feature_columns"])
    smoke_input = torch.zeros((2, feature_count), dtype=torch.float32, device=device)
    with torch.inference_mode():
        smoke_output = model(smoke_input)
    if tuple(smoke_output.shape) != (2, 2):
        raise RuntimeError(f"Expected smoke output (2, 2), got {tuple(smoke_output.shape)}")
    print(f"MLflow model smoke test: SUCCESS, input (2, {feature_count}) -> output (2, 2)")

    # Compute a globally weighted cross-entropy across all test examples.
    loss_sum_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
    loss_numerator = 0.0
    loss_denominator = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_positive_scores: list[float] = []

    model.eval()
    with torch.inference_mode():
        for features, labels in test_loader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss_numerator += float(loss_sum_fn(logits, labels).item())
            loss_denominator += float(class_weights[labels].sum().item())

            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            all_labels.extend(labels.detach().cpu().tolist())
            all_predictions.extend(predictions.detach().cpu().tolist())
            all_positive_scores.extend(probabilities[:, 1].detach().cpu().tolist())

    if not all_labels or loss_denominator <= 0:
        raise RuntimeError("The 2025 test DataLoader returned no valid examples.")

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_predictions, dtype=np.int64)
    positive_scores = np.asarray(all_positive_scores, dtype=np.float32)

    metrics = {
        "compute_device": str(device),
        "loaded_model_format": loaded_format,
        "test_loss": loss_numerator / loss_denominator,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_rows": int(len(y_true)),
        "test_start": prepared["split_summary"]["test_start"],
        "test_end": prepared["split_summary"]["test_end"],
        "model_uri": model_uri,
        "model_run_id": info["final_run_id"],
        "selected_tuning_run_id": info["selected_tuning_run_id"],
    }

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "actual_fire_detected": y_true,
            "predicted_fire_detected": y_pred,
            "predicted_detection_score": positive_scores,
        }
    ).to_csv(PREDICTIONS_FILE, index=False)

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_title("Final Test Confusion Matrix (2025)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], labels=["No detection (0)", "Detection (1)"])
    ax.set_yticks([0, 1], labels=["No detection (0)", "Detection (1)"])
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(CONFUSION_FILE, dpi=160)
    plt.close(fig)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No detection", "Detection"],
        output_dict=True,
        zero_division=0,
    )
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="final_test_evaluation") as run:
        mlflow.set_tags(
            {
                "stage": "one_time_final_test_evaluation",
                "model_uri": model_uri,
                "test_period": "2025-01-01_to_2025-12-31",
                "model_loaded_from_mlflow": "true",
                "mlflow_model_format": loaded_format,
            }
        )
        mlflow.log_metrics(
            {
                key: value
                for key, value in metrics.items()
                if key.startswith("test_") and isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(PREDICTIONS_FILE), artifact_path="test_evaluation")
        mlflow.log_artifact(str(CONFUSION_FILE), artifact_path="test_evaluation")
        mlflow.log_artifact(str(REPORT_FILE), artifact_path="test_evaluation")
        metrics["evaluation_run_id"] = run.info.run_id
        RESULT_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(RESULT_FILE), artifact_path="test_evaluation")

    print("\nFINAL 2025 TEST RESULTS")
    for key in ("test_loss", "test_accuracy", "test_precision", "test_recall", "test_f1"):
        print(f"{key}: {metrics[key]:.4f}")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Test period: {metrics['test_start']} to {metrics['test_end']}")
    print("Model loaded from MLflow: YES")
    print(f"Saved metrics: {RESULT_FILE}")
    print(f"Saved predictions: {PREDICTIONS_FILE}")
    print(f"Saved confusion matrix: {CONFUSION_FILE}")
    print(f"Saved classification report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
