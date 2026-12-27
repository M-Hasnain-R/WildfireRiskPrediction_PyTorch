"""Streamlit dashboard for the California Wildfire FIRMS Detection project.

Run from the project root:
    streamlit run src/dashboard/app.py

The prediction score estimates the learned NASA FIRMS detection label for one
supported grid-cell/day. It is not a calibrated probability of an actual
wildfire and is not an emergency alert.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure the project root is importable when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_text = str(PROJECT_ROOT)
if project_root_text not in sys.path:
    sys.path.insert(0, project_root_text)

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.prediction.live_predictor import (
    get_allowed_dates,
    load_model_bundle,
    fetch_daily_weather,
    predict_firms_detection,
)

DATASET_FILE = PROJECT_ROOT / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"
GRID_FILE = PROJECT_ROOT / "data" / "processed" / "selected_grid_cells.csv"
METRICS_FILE = PROJECT_ROOT / "reports" / "evaluation" / "final_test_metrics.json"
CONFUSION_FILE = PROJECT_ROOT / "reports" / "evaluation" / "final_test_confusion_matrix.png"
CLASSIFICATION_FILE = PROJECT_ROOT / "reports" / "evaluation" / "final_test_classification_report.json"
TUNING_RESULTS_FILE = PROJECT_ROOT / "reports" / "hyperparameter_tuning" / "tuning_results.csv"

st.set_page_config(
    page_title="California Wildfire Detection Prediction",
    page_icon="🔥",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_FILE}")
    data = pd.read_csv(DATASET_FILE)
    required = {
        "grid_id", "grid_lat", "grid_lon", "date", "temperature_2m_mean",
        "temperature_2m_max", "relative_humidity_2m_mean", "wind_speed_10m_mean",
        "wind_speed_10m_max", "precipitation_sum", "fire_detections", "frp_sum",
        "frp_max", "fire_detected", "month", "day_of_year",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Dataset contains invalid dates.")
    data["fire_detected"] = pd.to_numeric(data["fire_detected"], errors="coerce")
    if data["fire_detected"].isna().any():
        raise ValueError("Dataset contains missing fire_detected labels.")
    return data


@st.cache_data(show_spinner=False)
def load_locations() -> pd.DataFrame:
    if not GRID_FILE.exists():
        raise FileNotFoundError(f"Selected grid cells file not found: {GRID_FILE}")
    cells = pd.read_csv(GRID_FILE)
    required = {"grid_id", "grid_lat", "grid_lon"}
    missing = sorted(required.difference(cells.columns))
    if missing:
        raise ValueError(f"Grid file is missing columns: {missing}")
    cells = cells.drop_duplicates("grid_id").reset_index(drop=True)
    if cells.empty:
        raise ValueError("No supported California grid cells were found.")
    return cells


@st.cache_resource(show_spinner="Loading the PyTorch model from MLflow...")
def cached_model_bundle() -> dict[str, Any]:
    return load_model_bundle()


def show_prediction_tab(cells: pd.DataFrame) -> None:
    st.subheader("Future NASA FIRMS Detection Estimate")
    st.write(
        "Choose one of the 20 supported California grid cells and a date in the "
        "next seven days. The dashboard obtains that day's Open-Meteo forecast, "
        "applies the same feature scaler used during training, and predicts with "
        "the PyTorch model loaded from MLflow."
    )

    first_date, last_date = get_allowed_dates()
    location_labels = [
        f"{row.grid_id}  |  {row.grid_lat:.2f}, {row.grid_lon:.2f}"
        for row in cells.itertuples(index=False)
    ]

    left, right = st.columns([1.45, 1])
    with left:
        selected_index = st.selectbox(
            "Select a supported California location",
            options=list(range(len(cells))),
            format_func=lambda index: location_labels[index],
        )
    with right:
        selected_date = st.date_input(
            "Select future date (California local date)",
            value=first_date,
            min_value=first_date,
            max_value=last_date,
            format="YYYY-MM-DD",
        )
    st.caption(f"Available forecast dates: {first_date:%Y-%m-%d} to {last_date:%Y-%m-%d}")

    selected_cell = cells.iloc[int(selected_index)]
    current_key = f"{selected_cell['grid_id']}|{selected_date.isoformat()}"

    if st.button("Predict FIRMS Detection", type="primary", use_container_width=True):
        try:
            with st.spinner("Fetching weather forecast and running the PyTorch model..."):
                weather = fetch_daily_weather(
                    float(selected_cell["grid_lat"]),
                    float(selected_cell["grid_lon"]),
                    selected_date,
                )
                bundle = cached_model_bundle()
                result = predict_firms_detection(bundle, selected_cell, selected_date, weather)
                st.session_state["last_prediction"] = result
        except Exception as exc:
            st.session_state.pop("last_prediction", None)
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result and result.get("selection_key") == current_key:
        st.divider()
        st.subheader("Prediction Result")
        st.caption(
            f"{result['date']}  •  {result['grid_id']}  •  "
            f"{result['latitude']:.2f}, {result['longitude']:.2f}"
        )
        metric_left, metric_right = st.columns(2)
        if result["predicted_class"] == 1:
            metric_left.warning("Model prediction: FIRMS detection label (1)")
        else:
            metric_left.info("Model prediction: No FIRMS detection label (0)")
        metric_right.metric(
            "Model score for class 1",
            f"{result['detection_score'] * 100:.1f}%",
        )

        st.markdown("**Forecast weather for the selected day**")
        weather = result["weather"]
        weather_items = [
            ("Mean temperature", f"{weather['temperature_2m_mean']:.1f} °C"),
            ("Maximum temperature", f"{weather['temperature_2m_max']:.1f} °C"),
            ("Mean humidity", f"{weather['relative_humidity_2m_mean']:.1f} %"),
            ("Mean wind speed", f"{weather['wind_speed_10m_mean']:.1f} km/h"),
            ("Maximum wind speed", f"{weather['wind_speed_10m_max']:.1f} km/h"),
            ("Precipitation total", f"{weather['precipitation_sum']:.1f} mm"),
        ]
        weather_cols = st.columns(3)
        for index, (label, value) in enumerate(weather_items):
            weather_cols[index % 3].metric(label, value)
        st.caption(f"Inference device: {cached_model_bundle()['device']}")
        st.info(
            "Interpretation: the score is the model's output for the NASA FIRMS "
            "detection label on a grid-cell/day. It is not a calibrated probability "
            "that a real wildfire will occur. A 0 label means no FIRMS detection was "
            "recorded in the training data; it does not prove that no fire occurred. "
            "This educational project is not an official fire alert or emergency system."
        )


def show_historical_tab(data: pd.DataFrame) -> None:
    st.subheader("Historical Fire and Weather Analysis")
    total_rows = len(data)
    total_cells = data["grid_id"].nunique()
    positive_days = int(data["fire_detected"].sum())
    negative_days = total_rows - positive_days

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Grid-cell/day records", f"{total_rows:,}")
    col2.metric("Selected grid cells", f"{total_cells:,}")
    col3.metric("Detection cell-days", f"{positive_days:,}")
    col4.metric("No-detection cell-days", f"{negative_days:,}")

    chart_data = data.copy()
    chart_data["year"] = chart_data["date"].dt.year
    chart_data["month"] = chart_data["date"].dt.month

    st.markdown("#### FIRMS detection cell-days by year")
    yearly = (
        chart_data.groupby("year", as_index=False)["fire_detected"]
        .sum().rename(columns={"fire_detected": "Detection cell-days"})
        .set_index("year")
    )
    st.bar_chart(yearly, y="Detection cell-days", x_label="Year", y_label="Detection cell-days")

    st.markdown("#### FIRMS detection cell-days by month")
    monthly = (
        chart_data.groupby("month", as_index=False)["fire_detected"]
        .sum().rename(columns={"fire_detected": "Detection cell-days"})
        .set_index("month")
    )
    st.bar_chart(monthly, y="Detection cell-days", x_label="Month", y_label="Detection cell-days")

    st.markdown("#### Average weather conditions by month")
    weather_monthly = (
        chart_data.groupby("month")[[
            "temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean"
        ]].mean()
        .rename(columns={
            "temperature_2m_mean": "Mean temperature (°C)",
            "relative_humidity_2m_mean": "Mean humidity (%)",
            "wind_speed_10m_mean": "Mean wind speed (km/h)",
        })
    )
    st.line_chart(weather_monthly, x_label="Month")

    positive = chart_data.loc[chart_data["fire_detected"] == 1]
    if not positive.empty and "frp_sum" in positive.columns:
        st.markdown("#### FRP sum on detection cell-days")
        frp_by_month = positive.groupby("month")["frp_sum"].mean().to_frame("Average FRP sum")
        st.line_chart(frp_by_month, x_label="Month")

    st.caption(
        "Counts represent grid-cell/day records with a FIRMS detection, not unique "
        "real-world wildfire incidents. The 20 cells are the supported study locations."
    )


def show_model_tab() -> None:
    st.subheader("Model Performance and Experiment Results")
    if METRICS_FILE.exists():
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        metric_cols = st.columns(5)
        for column, key, label in zip(
            metric_cols,
            ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_loss"],
            ["Test accuracy", "Test precision", "Test recall", "Test F1", "Test loss"],
        ):
            value = metrics.get(key)
            column.metric(label, f"{value:.4f}" if isinstance(value, (int, float)) else "N/A")
        st.caption(
            f"Final holdout: {metrics.get('test_start', '2025-01-01')} to "
            f"{metrics.get('test_end', '2025-12-31')} | "
            f"Rows: {metrics.get('test_rows', 'N/A')} | "
            f"Model loaded from MLflow: {metrics.get('model_uri', 'recorded')}"
        )
    else:
        st.warning("Final test metrics not found. Run the final test evaluation first.")

    if CONFUSION_FILE.exists():
        st.markdown("#### Final 2025 test confusion matrix")
        st.image(str(CONFUSION_FILE), use_container_width=True)

    if CLASSIFICATION_FILE.exists():
        with st.expander("View classification report"):
            report = json.loads(CLASSIFICATION_FILE.read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

    if TUNING_RESULTS_FILE.exists():
        st.markdown("#### Hyperparameter tuning comparison")
        tuning = pd.read_csv(TUNING_RESULTS_FILE)
        preferred = [
            "run_name", "learning_rate", "hidden1", "hidden2", "batch_size",
            "best_epoch", "best_validation_loss", "best_validation_f1",
        ]
        columns = [name for name in preferred if name in tuning.columns]
        if columns:
            st.dataframe(tuning[columns], use_container_width=True, hide_index=True)

        if not tuning.empty and "run_name" in tuning.columns:
            best_run_name = str(tuning.iloc[0]["run_name"])
            curve_file = PROJECT_ROOT / "reports" / "hyperparameter_tuning" / best_run_name / "loss_curve.png"
            history_file = PROJECT_ROOT / "reports" / "hyperparameter_tuning" / best_run_name / "training_history.csv"
            if curve_file.exists():
                st.markdown("#### Best tuning run: training and validation loss curves")
                st.image(str(curve_file), use_container_width=True)
            if history_file.exists():
                history = pd.read_csv(history_file)
                if not history.empty and {"epoch", "train_loss", "validation_loss"}.issubset(history.columns):
                    best_row = history.loc[history["validation_loss"].idxmin()]
                    last_row = history.iloc[-1]
                    if (
                        float(last_row["train_loss"]) < float(best_row["train_loss"])
                        and float(last_row["validation_loss"]) > float(best_row["validation_loss"])
                    ):
                        st.warning(
                            f"Overfitting signal after epoch {int(best_row['epoch'])}: "
                            "training loss continued to decrease while validation loss increased. "
                            "The project addressed this by keeping the checkpoint with the "
                            "lowest validation loss (best epoch), rather than the final epoch."
                        )
                    with st.expander("View best run epoch history"):
                        st.dataframe(history, use_container_width=True, hide_index=True)

    st.info(
        "The selected model uses 10 tabular features and a small PyTorch MLP. "
        "The final 2025 holdout was kept separate during hyperparameter selection. "
        "The prediction label means a NASA FIRMS detection was recorded in a "
        "grid-cell/local-date; it is not proof of actual fire absence or presence."
    )


def main() -> None:
    st.title("🔥 California Wildfire Detection Prediction")
    st.caption("NASA FIRMS historical detections • Open-Meteo forecast • PyTorch • MLflow")
    st.warning(
        "Educational prototype. The model estimates a NASA FIRMS detection label "
        "for selected grid cells. It is not a calibrated real-wildfire probability "
        "and must not be used as an official warning or emergency decision tool."
    )

    try:
        data = load_dataset()
        cells = load_locations()
    except Exception as exc:
        st.error(f"Dashboard data could not be loaded: {exc}")
        st.stop()

    prediction_tab, history_tab, model_tab = st.tabs(
        ["Future Prediction", "Historical EDA", "Model Performance"]
    )
    with prediction_tab:
        show_prediction_tab(cells)
    with history_tab:
        show_historical_tab(data)
    with model_tab:
        show_model_tab()

    st.divider()
    st.caption(
        f"Study area: California, USA | Supported locations: {len(cells)} grid cells | "
        "Prediction horizon: tomorrow through seven days ahead (forecast availability permitting)."
    )


if __name__ == "__main__":
    main()
