"""Train a baseline PyTorch MLP using the prepared California dataset.

Run from the project root:
    python -m src.training.train

This baseline uses one fixed configuration. Hyperparameter search and MLflow
tracking are added in the next stage. The 2025 test DataLoader is deliberately
not evaluated here; it remains untouched until model selection is complete.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn

from src.training.dataset import prepare_dataloaders
from src.training.model import WildfireRiskModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
LOSS_DIR = REPORT_DIR / "loss_curves"
EVALUATION_DIR = REPORT_DIR / "evaluation"

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
HIDDEN1 = 16
HIDDEN2 = 8
RANDOM_SEED = 42

MODEL_FILE = MODEL_DIR / "wildfire_mlp_baseline.pt"
HISTORY_FILE = REPORT_DIR / "baseline_training_history.csv"
METRICS_FILE = EVALUATION_DIR / "baseline_validation_metrics.json"
LOSS_PLOT_FILE = LOSS_DIR / "baseline_loss_curve.png"
SPLIT_FILE = REPORT_DIR / "data_split_summary.json"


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
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_count = labels.size(0)
        total_loss += loss.item() * batch_count
        total_examples += batch_count

    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_labels: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        outputs = model(features)
        loss = loss_function(outputs, labels)
        predictions = torch.argmax(outputs, dim=1)

        batch_count = labels.size(0)
        total_loss += loss.item() * batch_count
        total_examples += batch_count
        all_labels.append(labels.cpu().numpy())
        all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_predictions)

    return {
        "validation_loss": total_loss / max(total_examples, 1),
        "validation_accuracy": float(accuracy_score(y_true, y_pred)),
        "validation_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "validation_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "validation_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_loss_curve(history: pd.DataFrame) -> None:
    LOSS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss")
    ax.plot(history["epoch"], history["validation_loss"], label="Validation loss")
    ax.set_title("Baseline PyTorch MLP: Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(LOSS_PLOT_FILE, dpi=160)
    plt.close(fig)


def main() -> int:
    print("=" * 76)
    print("BASELINE PYTORCH WILDFIRE DETECTION MODEL")
    print("=" * 76)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    try:
        prepared = prepare_dataloaders(batch_size=BATCH_SIZE)
    except (FileNotFoundError, ValueError) as exc:
        print(f"DATA PREPARATION FAILED: {exc}")
        return 1

    train_loader = prepared["train_loader"]
    validation_loader = prepared["validation_loader"]
    class_weights = prepared["class_weights"]
    feature_columns = prepared["feature_columns"]
    split_summary = prepared["split_summary"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    print("\n[1/4] Chronological dataset splits")
    for key in (
        "train_rows", "validation_rows", "test_rows",
        "train_start", "train_end", "validation_start", "validation_end",
        "test_start", "test_end",
    ):
        print(f"{key}: {split_summary[key]}")
    print(f"Input features: {len(feature_columns)}")
    print(f"Feature order: {', '.join(feature_columns)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Training class weights [0, 1]: {class_weights.tolist()}")

    # Show one actual batch so the student can explain tensor dimensions.
    sample_features, sample_labels = next(iter(train_loader))
    print("\n[2/4] One training batch tensor shapes")
    print(f"Input batch shape: {tuple(sample_features.shape)}")
    print(f"Label batch shape: {tuple(sample_labels.shape)}")
    print(f"Input dtype: {sample_features.dtype}")
    print(f"Label dtype: {sample_labels.dtype}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WildfireRiskModel(
        input_features=len(feature_columns), hidden1=HIDDEN1, hidden2=HIDDEN2
    ).to(device)
    loss_function = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Verify the forward-pass dimensions before training.
    with torch.no_grad():
        sample_outputs = model(sample_features.to(device))
    print(f"Output batch shape: {tuple(sample_outputs.shape)}")
    print(f"Device: {device}")
    print(f"Model architecture: {len(feature_columns)} -> {HIDDEN1} -> {HIDDEN2} -> 2")
    print("Loss: weighted CrossEntropyLoss (two classes, labels 0 and 1)")
    print(f"Optimizer: Adam (learning_rate={LEARNING_RATE})")

    print("\n[3/4] Training baseline model")
    history_rows: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}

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

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={validation_metrics['validation_loss']:.4f} | "
            f"val_accuracy={validation_metrics['validation_accuracy']:.4f} | "
            f"val_f1={validation_metrics['validation_f1']:.4f}"
        )

        if validation_metrics["validation_loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["validation_loss"]
            best_epoch = epoch
            best_metrics = validation_metrics.copy()
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_features": len(feature_columns),
                    "hidden1": HIDDEN1,
                    "hidden2": HIDDEN2,
                    "num_classes": 2,
                    "feature_columns": feature_columns,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_validation_loss,
                    "validation_metrics": best_metrics,
                    "random_seed": RANDOM_SEED,
                },
                MODEL_FILE,
            )

    history = pd.DataFrame(history_rows)
    history.to_csv(HISTORY_FILE, index=False)
    save_loss_curve(history)
    METRICS_FILE.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")

    print("\n[4/4] Baseline training completed")
    print(f"Best epoch by validation loss: {best_epoch}")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Best validation F1: {best_metrics.get('validation_f1', 0.0):.4f}")
    print(f"Saved best checkpoint: {MODEL_FILE}")
    print(f"Saved training history: {HISTORY_FILE}")
    print(f"Saved loss curve: {LOSS_PLOT_FILE}")
    print(f"Saved validation metrics: {METRICS_FILE}")
    print("\nIMPORTANT: The 2025 test split was created but was NOT evaluated.")
    print("It will remain untouched until hyperparameter tuning/model selection is complete.")
    print("Next: compare multiple hyperparameter configurations and track them in MLflow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
