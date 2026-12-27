"""Chronological PyTorch datasets and DataLoaders for wildfire detection.

Training: 2023-01-01 through 2024-08-31
Validation: 2024-09-01 through 2024-12-31
Final test: 2025-01-01 through 2025-12-31 (kept untouched during tuning)

The StandardScaler is fitted only on the training period.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"
MODEL_DIR = PROJECT_ROOT / "models"
SCALER_FILE = MODEL_DIR / "feature_scaler.joblib"

FEATURE_COLUMNS = [
    "grid_lat",
    "grid_lon",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
    "month",
    "day_of_year",
]
TARGET_COLUMN = "fire_detected"
DATE_COLUMN = "date"
GRID_COLUMN = "grid_id"

TRAIN_END_EXCLUSIVE = pd.Timestamp("2024-09-01")
VALIDATION_END_EXCLUSIVE = pd.Timestamp("2025-01-01")
TEST_END_EXCLUSIVE = pd.Timestamp("2026-01-01")


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    required = [DATE_COLUMN, GRID_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Training dataset is missing required columns: " + ", ".join(missing))

    data = df[required].copy()
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="coerce")
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[required].isna().any().any():
        details = data[required].isna().sum()
        raise ValueError(f"Missing or invalid values in required columns: {details[details > 0].to_dict()}")

    labels = set(data[TARGET_COLUMN].astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Target must contain only 0 and 1; found: {sorted(labels)}")

    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype("int64")
    duplicates = int(data.duplicated([GRID_COLUMN, DATE_COLUMN]).sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate grid/date rows.")

    return data.sort_values([DATE_COLUMN, GRID_COLUMN]).reset_index(drop=True)


def _to_tensor_dataset(features: np.ndarray, labels: np.ndarray) -> TensorDataset:
    # np.array(..., copy=True) ensures writable, contiguous memory before
    # creating tensors. This avoids PyTorch's non-writable NumPy warning.
    features_copy = np.array(features, dtype=np.float32, copy=True, order="C")
    labels_copy = np.array(labels, dtype=np.int64, copy=True, order="C")
    x_tensor = torch.from_numpy(features_copy)
    y_tensor = torch.from_numpy(labels_copy)
    return TensorDataset(x_tensor, y_tensor)


def prepare_dataloaders(batch_size: int = 64, random_seed: int = 42) -> dict[str, Any]:
    """Read data, make chronological splits, scale, and create DataLoaders."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {DATA_FILE}")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    data = _validate_dataframe(pd.read_csv(DATA_FILE))
    train_df = data.loc[data[DATE_COLUMN] < TRAIN_END_EXCLUSIVE].copy()
    validation_df = data.loc[
        (data[DATE_COLUMN] >= TRAIN_END_EXCLUSIVE)
        & (data[DATE_COLUMN] < VALIDATION_END_EXCLUSIVE)
    ].copy()
    test_df = data.loc[
        (data[DATE_COLUMN] >= VALIDATION_END_EXCLUSIVE)
        & (data[DATE_COLUMN] < TEST_END_EXCLUSIVE)
    ].copy()

    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError("One or more chronological data splits are empty.")

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)
    class_counts = np.bincount(y_train, minlength=2)
    if (class_counts == 0).any():
        raise ValueError(f"Training period must contain both classes; counts={class_counts.tolist()}")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[FEATURE_COLUMNS]).astype(np.float32)
    x_validation = scaler.transform(validation_df[FEATURE_COLUMNS]).astype(np.float32)
    x_test = scaler.transform(test_df[FEATURE_COLUMNS]).astype(np.float32)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_FILE)

    train_generator = torch.Generator()
    train_generator.manual_seed(int(random_seed))
    train_loader = DataLoader(
        _to_tensor_dataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=train_generator,
    )
    validation_loader = DataLoader(
        _to_tensor_dataset(
            x_validation,
            validation_df[TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        _to_tensor_dataset(
            x_test,
            test_df[TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    total_train = int(class_counts.sum())
    class_weights = total_train / (2.0 * class_counts.astype(np.float64))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

    split_summary = {
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "test_rows": int(len(test_df)),
        "train_start": str(train_df[DATE_COLUMN].min().date()),
        "train_end": str(train_df[DATE_COLUMN].max().date()),
        "validation_start": str(validation_df[DATE_COLUMN].min().date()),
        "validation_end": str(validation_df[DATE_COLUMN].max().date()),
        "test_start": str(test_df[DATE_COLUMN].min().date()),
        "test_end": str(test_df[DATE_COLUMN].max().date()),
        "train_class_0": int(class_counts[0]),
        "train_class_1": int(class_counts[1]),
        "class_weights": class_weights.tolist(),
        "num_features": len(FEATURE_COLUMNS),
        "batch_size": int(batch_size),
        "random_seed": int(random_seed),
    }

    return {
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "test_loader": test_loader,
        "class_weights": class_weights_tensor,
        "feature_columns": FEATURE_COLUMNS.copy(),
        "split_summary": split_summary,
        "scaler": scaler,
    }
