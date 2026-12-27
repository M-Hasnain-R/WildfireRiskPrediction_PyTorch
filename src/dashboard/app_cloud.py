"""Cloud-ready Streamlit dashboard for California wildfire detection estimates.

This deployment entrypoint loads a packaged PyTorch state-dict checkpoint and
scaler from deployment_assets/. The local app.py continues to use MLflow, so
local MLflow demonstrations remain unchanged.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import requests
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.model import WildfireRiskModel  # noqa: E402

ASSET_DIR = PROJECT_ROOT / "deployment_assets"
DATASET_FILE = ASSET_DIR / "fire_weather_dataset_2023_2025.csv"
GRID_FILE = ASSET_DIR / "selected_grid_cells.csv"
CHECKPOINT_FILE = ASSET_DIR / "wildfire_mlp_best.pt"
SCALER_FILE = ASSET_DIR / "feature_scaler.joblib"
METRICS_FILE = ASSET_DIR / "final_test_metrics.json"
CONFUSION_FILE = ASSET_DIR / "final_test_confusion_matrix.png"
CLASSIFICATION_FILE = ASSET_DIR / "final_test_classification_report.json"
TUNING_FILE = ASSET_DIR / "tuning_results.csv"
LOSS_CURVE_FILE = ASSET_DIR / "best_loss_curve.png"
HISTORY_FILE = ASSET_DIR / "best_training_history.csv"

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
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Los_Angeles"
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]

st.set_page_config(
    page_title="California Wildfire Detection Prediction",
    page_icon="🔥",
    layout="wide",
)


def _check_assets() -> list[str]:
    expected = [
        DATASET_FILE, GRID_FILE, CHECKPOINT_FILE, SCALER_FILE,
        METRICS_FILE, CONFUSION_FILE, CLASSIFICATION_FILE, TUNING_FILE,
        LOSS_CURVE_FILE, HISTORY_FILE,
    ]
    return [str(path.relative_to(PROJECT_ROOT)) for path in expected if not path.exists()]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Deployment dataset not found: {DATASET_FILE}")
    data = pd.read_csv(DATASET_FILE)
    required = {
        "grid_id", "grid_lat", "grid_lon", "date", "temperature_2m_mean",
        "temperature_2m_max", "relative_humidity_2m_mean", "wind_speed_10m_mean",
        "wind_speed_10m_max", "precipitation_sum", "fire_detections", "frp_sum",
        "frp_max", "fire_detected", "month", "day_of_year",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Deployment dataset is missing columns: {missing}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Deployment dataset contains invalid dates.")
    data["fire_detected"] = pd.to_numeric(data["fire_detected"], errors="coerce")
    if data["fire_detected"].isna().any():
        raise ValueError("Deployment dataset contains missing target labels.")
    return data


@st.cache_data(show_spinner=False)
def load_locations() -> pd.DataFrame:
    if not GRID_FILE.exists():
        raise FileNotFoundError(f"Deployment grid file not found: {GRID_FILE}")
    cells = pd.read_csv(GRID_FILE)
    required = {"grid_id", "grid_lat", "grid_lon"}
    missing = sorted(required.difference(cells.columns))
    if missing:
        raise ValueError(f"Grid file is missing columns: {missing}")
    cells = cells.drop_duplicates("grid_id").reset_index(drop=True)
    if cells.empty:
        raise ValueError("No supported California grid cells were found.")
    return cells


@st.cache_resource(show_spinner="Loading packaged PyTorch model and scaler...")
def load_model_bundle() -> dict[str, Any]:
    missing = [p for p in (CHECKPOINT_FILE, SCALER_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing deployment model assets: " + ", ".join(map(str, missing)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu", weights_only=True)
    except TypeError:  # compatibility with older PyTorch versions
        checkpoint = torch.load(CHECKPOINT_FILE, map_location="cpu")
    if checkpoint.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Checkpoint feature order does not match the dashboard feature order.")
    model = WildfireRiskModel(
        input_features=int(checkpoint["input_features"]),
        hidden1=int(checkpoint["hidden1"]),
        hidden2=int(checkpoint["hidden2"]),
        num_classes=int(checkpoint["num_classes"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    scaler = joblib.load(SCALER_FILE)
    if getattr(scaler, "n_features_in_", len(FEATURE_COLUMNS)) != len(FEATURE_COLUMNS):
        raise ValueError("Packaged scaler feature count does not match the model.")
    return {
        "model": model,
        "scaler": scaler,
        "device": str(device),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "best_validation_loss": float(checkpoint.get("best_validation_loss", float("nan"))),
    }


def get_allowed_dates() -> tuple[date, date]:
    today = datetime.now(ZoneInfo(TIMEZONE)).date()
    return today + timedelta(days=1), today + timedelta(days=7)


def fetch_daily_weather(latitude: float, longitude: float, selected_date: date) -> dict[str, float]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_days": 8,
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
    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Open-Meteo reported an API error."))
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise RuntimeError("Forecast response contained no hourly timestamps.")
    frame = pd.DataFrame({"time": times})
    for variable in HOURLY_VARIABLES:
        values = hourly.get(variable)
        if values is None or len(values) != len(times):
            raise RuntimeError(f"Forecast is missing a complete '{variable}' series.")
        frame[variable] = pd.to_numeric(pd.Series(values), errors="coerce")
    frame["local_date"] = pd.to_datetime(frame["time"], errors="coerce").dt.date
    selected = frame.loc[frame["local_date"] == selected_date].copy()
    if selected.empty:
        raise RuntimeError(f"No forecast records returned for {selected_date}. Choose a nearer date.")
    if len(selected) < 20 or selected[HOURLY_VARIABLES].isna().any().any():
        raise RuntimeError("Forecast does not contain at least 20 complete hourly weather readings.")
    return {
        "temperature_2m_mean": float(selected["temperature_2m"].mean()),
        "temperature_2m_max": float(selected["temperature_2m"].max()),
        "relative_humidity_2m_mean": float(selected["relative_humidity_2m"].mean()),
        "wind_speed_10m_mean": float(selected["wind_speed_10m"].mean()),
        "wind_speed_10m_max": float(selected["wind_speed_10m"].max()),
        "precipitation_sum": float(selected["precipitation"].sum()),
    }


def predict_detection(bundle: dict[str, Any], cell: pd.Series, selected_date: date,
                      weather: dict[str, float]) -> dict[str, Any]:
    raw_values = {
        "grid_lat": float(cell["grid_lat"]),
        "grid_lon": float(cell["grid_lon"]),
        **weather,
        "month": selected_date.month,
        "day_of_year": selected_date.timetuple().tm_yday,
    }
    frame = pd.DataFrame([raw_values], columns=FEATURE_COLUMNS)
    scaled = bundle["scaler"].transform(frame)
    features = torch.tensor(scaled.tolist(), dtype=torch.float32, device=bundle["device"])
    with torch.inference_mode():
        logits = bundle["model"](features)
        scores = torch.softmax(logits, dim=1)
        predicted = int(torch.argmax(scores, dim=1).item())
        score = float(scores[0, 1].item())
    return {"predicted_class": predicted, "score": score, "weather": weather,
            "date": selected_date.isoformat(), "grid_id": str(cell["grid_id"]),
            "latitude": float(cell["grid_lat"]), "longitude": float(cell["grid_lon"]),
            "selection_key": f"{cell['grid_id']}|{selected_date.isoformat()}"}


def show_prediction_tab(cells: pd.DataFrame) -> None:
    st.subheader("Future NASA FIRMS Detection Estimate")
    st.write("Choose one of the 20 supported California grid cells and a date in the next seven days. "
             "The dashboard fetches Open-Meteo forecast weather and predicts with the selected PyTorch model.")
    first_date, last_date = get_allowed_dates()
    labels = [f"{r.grid_id} | {r.grid_lat:.2f}, {r.grid_lon:.2f}" for r in cells.itertuples(index=False)]
    left, right = st.columns([1.45, 1])
    with left:
        idx = st.selectbox("Select a supported California location", list(range(len(cells))),
                           format_func=lambda i: labels[i])
    with right:
        selected_date = st.date_input("Select future date (California local date)",
                                      value=first_date, min_value=first_date, max_value=last_date,
                                      format="YYYY-MM-DD")
    st.caption(f"Available forecast dates: {first_date:%Y-%m-%d} to {last_date:%Y-%m-%d}")
    cell = cells.iloc[int(idx)]
    key = f"{cell['grid_id']}|{selected_date.isoformat()}"
    if st.button("Predict FIRMS Detection", type="primary", use_container_width=True):
        try:
            with st.spinner("Fetching weather and running PyTorch inference..."):
                weather = fetch_daily_weather(float(cell["grid_lat"]), float(cell["grid_lon"]), selected_date)
                result = predict_detection(load_model_bundle(), cell, selected_date, weather)
                st.session_state["cloud_prediction"] = result
        except Exception as exc:
            st.session_state.pop("cloud_prediction", None)
            st.error(f"Prediction could not be completed: {exc}")
    result = st.session_state.get("cloud_prediction")
    if result and result["selection_key"] == key:
        st.divider()
        st.subheader("Prediction Result")
        st.caption(f"{result['date']} • {result['grid_id']} • {result['latitude']:.2f}, {result['longitude']:.2f}")
        c1, c2 = st.columns(2)
        if result["predicted_class"] == 1:
            c1.warning("Model prediction: FIRMS detection label (1)")
        else:
            c1.info("Model prediction: No FIRMS detection label (0)")
        c2.metric("Model score for class 1", f"{result['score'] * 100:.1f}%")
        st.markdown("**Forecast weather for the selected day**")
        w = result["weather"]
        metrics = [("Mean temperature", f"{w['temperature_2m_mean']:.1f} °C"),
                   ("Maximum temperature", f"{w['temperature_2m_max']:.1f} °C"),
                   ("Mean humidity", f"{w['relative_humidity_2m_mean']:.1f} %"),
                   ("Mean wind speed", f"{w['wind_speed_10m_mean']:.1f} km/h"),
                   ("Maximum wind speed", f"{w['wind_speed_10m_max']:.1f} km/h"),
                   ("Precipitation total", f"{w['precipitation_sum']:.1f} mm")]
        cols = st.columns(3)
        for i, (label, value) in enumerate(metrics):
            cols[i % 3].metric(label, value)
        st.caption(f"Inference device: {load_model_bundle()['device']}")
        st.info("The score estimates a NASA FIRMS detection label for a grid-cell/day. It is not a calibrated "
                "probability that a real wildfire will occur. A 0 label does not prove no fire occurred. "
                "This educational prototype is not an official fire alert or emergency system.")


def show_historical_tab(data: pd.DataFrame) -> None:
    st.subheader("Historical Fire and Weather Analysis")
    total = len(data)
    positives = int(data["fire_detected"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Grid-cell/day records", f"{total:,}")
    c2.metric("Selected grid cells", f"{data['grid_id'].nunique():,}")
    c3.metric("Detection cell-days", f"{positives:,}")
    c4.metric("No-detection cell-days", f"{total - positives:,}")
    chart = data.copy()
    chart["year"] = chart["date"].dt.year
    chart["month"] = chart["date"].dt.month
    st.markdown("#### FIRMS detection cell-days by year")
    yearly = chart.groupby("year")["fire_detected"].sum().to_frame("Detection cell-days")
    st.bar_chart(yearly)
    st.markdown("#### FIRMS detection cell-days by month")
    monthly = chart.groupby("month")["fire_detected"].sum().to_frame("Detection cell-days")
    st.bar_chart(monthly)
    st.markdown("#### Average weather conditions by month")
    weather = chart.groupby("month")[["temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean"]].mean()
    weather = weather.rename(columns={"temperature_2m_mean": "Mean temperature (°C)",
                                      "relative_humidity_2m_mean": "Mean humidity (%)",
                                      "wind_speed_10m_mean": "Mean wind speed (km/h)"})
    st.line_chart(weather)
    positive = chart.loc[chart["fire_detected"] == 1]
    if not positive.empty and "frp_sum" in positive.columns:
        st.markdown("#### FRP sum on detection cell-days")
        st.line_chart(positive.groupby("month")["frp_sum"].mean().to_frame("Average FRP sum"))
    st.caption("Counts represent grid-cell/day records with a FIRMS detection, not unique real-world wildfire incidents.")


def show_model_tab() -> None:
    st.subheader("Model Performance and Experiment Results")
    if METRICS_FILE.exists():
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        cols = st.columns(5)
        for col, key, label in zip(cols, ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_loss"],
                                   ["Test accuracy", "Test precision", "Test recall", "Test F1", "Test loss"]):
            val = metrics.get(key)
            col.metric(label, f"{val:.4f}" if isinstance(val, (int, float)) else "N/A")
        st.caption(f"Final holdout: {metrics.get('test_start', '2025-01-01')} to {metrics.get('test_end', '2025-12-31')} "
                   f"| Rows: {metrics.get('test_rows', 'N/A')} | Model selected and tracked locally in MLflow")
    if CONFUSION_FILE.exists():
        st.markdown("#### Final 2025 test confusion matrix")
        st.image(str(CONFUSION_FILE), use_container_width=True)
    if CLASSIFICATION_FILE.exists():
        with st.expander("View classification report"):
            report = json.loads(CLASSIFICATION_FILE.read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
    if TUNING_FILE.exists():
        st.markdown("#### Hyperparameter tuning comparison")
        tuning = pd.read_csv(TUNING_FILE)
        cols = [c for c in ["run_name", "learning_rate", "hidden1", "hidden2", "batch_size", "best_epoch",
                            "best_validation_loss", "best_validation_f1"] if c in tuning.columns]
        st.dataframe(tuning[cols], use_container_width=True, hide_index=True)
    if LOSS_CURVE_FILE.exists():
        st.markdown("#### Best tuning run: training and validation loss curves")
        st.image(str(LOSS_CURVE_FILE), use_container_width=True)
    if HISTORY_FILE.exists():
        with st.expander("View best run epoch history"):
            history = pd.read_csv(HISTORY_FILE)
            st.dataframe(history, use_container_width=True, hide_index=True)
            if {"train_loss", "validation_loss"}.issubset(history.columns):
                best_i = history["validation_loss"].idxmin()
                best_row, last_row = history.loc[best_i], history.iloc[-1]
                if float(last_row["train_loss"]) < float(best_row["train_loss"]) and float(last_row["validation_loss"]) > float(best_row["validation_loss"]):
                    st.warning(f"Overfitting signal after epoch {int(best_row['epoch'])}: the best validation-loss checkpoint was retained.")
    st.info("The selected model is a small PyTorch MLP with 10 tabular features. The final 2025 holdout was not used "
            "during hyperparameter selection. The prediction label is a NASA FIRMS detection record, not proof of actual fire absence or presence.")


def main() -> None:
    st.title("🔥 California Wildfire Detection Prediction")
    st.caption("NASA FIRMS historical detections • Open-Meteo forecast • PyTorch • MLflow experiment tracking")
    st.warning("Educational prototype. This model estimates NASA FIRMS detection labels for selected grid cells. "
               "It is not a calibrated real-wildfire probability or an official warning system.")
    missing = _check_assets()
    if missing:
        st.error("Cloud deployment assets are missing. Add these files to the deployment_assets folder in GitHub:")
        st.code("\n".join(missing))
        st.stop()
    try:
        data, cells = load_dataset(), load_locations()
    except Exception as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        st.stop()
    prediction_tab, history_tab, model_tab = st.tabs(["Future Prediction", "Historical EDA", "Model Performance"])
    with prediction_tab:
        show_prediction_tab(cells)
    with history_tab:
        show_historical_tab(data)
    with model_tab:
        show_model_tab()
    st.divider()
    st.caption(f"Study area: California, USA | Supported locations: {len(cells)} grid cells | "
               "Prediction horizon: tomorrow through seven days ahead (forecast availability permitting).")


if __name__ == "__main__":
    main()
