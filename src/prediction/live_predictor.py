"""Load the MLflow-logged PyTorch model and prepare live forecast predictions."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import mlflow
import pandas as pd
import requests
import torch

from src.training.dataset import FEATURE_COLUMNS
from src.training.model_loader import load_pytorch_module_from_mlflow
from src.training.runtime import get_device
from src.training.tracking import TRACKING_URI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_INFO_FILE = PROJECT_ROOT / "reports" / "best_model_info.json"
SCALER_FILE = PROJECT_ROOT / "models" / "feature_scaler.joblib"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Los_Angeles"
FORECAST_DAYS = 8  # California current date plus next seven days
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]


def get_allowed_dates() -> tuple[date, date]:
    """Return tomorrow through seven days ahead in California local time."""
    today = datetime.now(ZoneInfo(TIMEZONE)).date()
    return today + timedelta(days=1), today + timedelta(days=7)


def fetch_daily_weather(latitude: float, longitude: float, selected_date: date) -> dict[str, float]:
    """Fetch hourly Open-Meteo forecast and aggregate it to training features."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_days": FORECAST_DAYS,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    try:
        response = requests.get(FORECAST_URL, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not retrieve Open-Meteo forecast: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("Open-Meteo returned invalid JSON.") from exc

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Open-Meteo reported an API error."))

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise RuntimeError("Forecast response contained no hourly timestamps.")

    columns: dict[str, Any] = {"time": times}
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable)
        if values is None or len(values) != len(times):
            raise RuntimeError(f"Forecast is missing a complete '{variable}' series.")
        columns[variable] = pd.to_numeric(pd.Series(values), errors="coerce")

    frame = pd.DataFrame(columns)
    frame["local_date"] = pd.to_datetime(frame["time"], errors="coerce").dt.date
    selected = frame.loc[frame["local_date"] == selected_date].copy()
    if selected.empty:
        raise RuntimeError(
            f"No forecast records were returned for {selected_date}. Choose a nearer date."
        )
    if len(selected) < 20:
        raise RuntimeError(
            f"Only {len(selected)} hourly readings were returned; at least 20 are needed."
        )
    if selected[HOURLY_VARIABLES].isna().any().any():
        raise RuntimeError("Forecast contains missing weather values for the selected date.")

    return {
        "temperature_2m_mean": float(selected["temperature_2m"].mean()),
        "temperature_2m_max": float(selected["temperature_2m"].max()),
        "relative_humidity_2m_mean": float(selected["relative_humidity_2m"].mean()),
        "wind_speed_10m_mean": float(selected["wind_speed_10m"].mean()),
        "wind_speed_10m_max": float(selected["wind_speed_10m"].max()),
        "precipitation_sum": float(selected["precipitation"].sum()),
    }


def load_model_bundle() -> dict[str, Any]:
    """Load model from MLflow and its locally saved training scaler."""
    if not MODEL_INFO_FILE.exists():
        raise FileNotFoundError(f"Model metadata not found: {MODEL_INFO_FILE}")
    if not SCALER_FILE.exists():
        raise FileNotFoundError(f"Feature scaler not found: {SCALER_FILE}")

    info = json.loads(MODEL_INFO_FILE.read_text(encoding="utf-8"))
    model_uri = str(info.get("model_uri", "")).strip()
    if not model_uri:
        raise ValueError("model_uri is missing from reports/best_model_info.json")
    if info.get("serialization_format") != "pickle":
        raise ValueError(
            "Selected model is not marked as native pickle format. "
            "Run the native model logging step first."
        )

    feature_columns = info.get("feature_columns")
    if feature_columns != FEATURE_COLUMNS:
        raise ValueError("Model feature order does not match src.training.dataset.FEATURE_COLUMNS")

    mlflow.set_tracking_uri(TRACKING_URI)
    device = get_device()
    model, loaded_format = load_pytorch_module_from_mlflow(model_uri, device)
    scaler = joblib.load(SCALER_FILE)

    if getattr(scaler, "n_features_in_", len(FEATURE_COLUMNS)) != len(FEATURE_COLUMNS):
        raise ValueError("Saved scaler feature count does not match the model input features.")

    return {
        "model": model,
        "scaler": scaler,
        "device": device,
        "model_uri": model_uri,
        "loaded_format": loaded_format,
        "feature_columns": FEATURE_COLUMNS.copy(),
        "model_info": info,
    }


def predict_firms_detection(
    bundle: dict[str, Any],
    cell: pd.Series,
    selected_date: date,
    weather: dict[str, float],
) -> dict[str, Any]:
    """Run one-row inference through the MLflow-loaded PyTorch model."""
    raw_values: dict[str, float | int] = {
        "grid_lat": float(cell["grid_lat"]),
        "grid_lon": float(cell["grid_lon"]),
        **weather,
        "month": selected_date.month,
        "day_of_year": selected_date.timetuple().tm_yday,
    }
    raw_frame = pd.DataFrame([raw_values], columns=FEATURE_COLUMNS)
    scaled_array = bundle["scaler"].transform(raw_frame)

    # Neural-network input is a PyTorch float32 Tensor. NumPy is not used for
    # model computation; the scaler's output is converted immediately.
    features = torch.tensor(
        scaled_array.tolist(), dtype=torch.float32, device=bundle["device"]
    )
    model = bundle["model"]
    model.eval()
    with torch.inference_mode():
        logits = model(features)
        scores = torch.softmax(logits, dim=1)
        predicted_class = int(torch.argmax(scores, dim=1).item())
        detection_score = float(scores[0, 1].item())

    return {
        "predicted_class": predicted_class,
        "detection_score": detection_score,
        "weather": weather,
        "grid_id": str(cell["grid_id"]),
        "latitude": float(cell["grid_lat"]),
        "longitude": float(cell["grid_lon"]),
        "date": selected_date.isoformat(),
        "selection_key": f"{cell['grid_id']}|{selected_date.isoformat()}",
        "model_uri": bundle["model_uri"],
        "loaded_format": bundle["loaded_format"],
    }
