"""Build a California-only daily fire-and-weather dataset.

Run from the Project 3 root:
    python -m src.data_collection.collect_weather_data

Input:
    data/raw/nasa_firms_california_2023_2025.csv
    data/raw/california_boundary.geojson

Outputs:
    data/raw/open_meteo_historical_forecast_2023_2025.csv
    data/processed/selected_grid_cells.csv
    data/processed/fire_weather_dataset_2023_2025.csv

The historical weather request uses hourly variables from Open-Meteo's
Historical Forecast API, then aggregates those hourly values into daily
features locally. This keeps the weather feature definitions explicit and
allows the same aggregation logic to be reused for future forecasts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path as PolygonPath


# ---------------------------- Project settings ---------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
GRID_SIZE_DEGREES = 0.5
MAX_GRID_CELLS = 20
LOCATIONS_PER_REQUEST = 5
REQUEST_DELAY_SECONDS = 2.0

NASA_FILE = PROJECT_ROOT / "data" / "raw" / "nasa_firms_california_2023_2025.csv"
BOUNDARY_FILE = PROJECT_ROOT / "data" / "raw" / "california_boundary.geojson"
WEATHER_RAW_FILE = PROJECT_ROOT / "data" / "raw" / "open_meteo_historical_forecast_2023_2025.csv"
GRID_FILE = PROJECT_ROOT / "data" / "processed" / "selected_grid_cells.csv"
TRAINING_FILE = PROJECT_ROOT / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"

WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]

WEATHER_FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
]

REQUIRED_FIRE_COLUMNS = {"latitude", "longitude", "acq_date", "acq_time", "frp"}


def load_california_polygon() -> PolygonPath:
    """Load the included California state-outline polygon (longitude, latitude)."""
    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(
            f"California boundary file not found: {BOUNDARY_FILE}. "
            "Copy california_boundary.geojson into data/raw/."
        )

    with BOUNDARY_FILE.open("r", encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson.get("features", [])
    california = next(
        (
            feature
            for feature in features
            if feature.get("properties", {}).get("name") == "California"
        ),
        None,
    )
    if california is None:
        raise ValueError("The GeoJSON file does not contain a California feature.")

    geometry = california.get("geometry", {})
    if geometry.get("type") != "Polygon":
        raise ValueError("Expected the California boundary geometry to be a Polygon.")

    # GeoJSON uses [longitude, latitude]. California has one exterior ring here.
    exterior_ring = geometry.get("coordinates", [[]])[0]
    if len(exterior_ring) < 4:
        raise ValueError("California polygon has too few coordinates.")

    return PolygonPath(np.asarray(exterior_ring, dtype=float), closed=True)


def points_inside_california(
    polygon: PolygonPath,
    longitudes: pd.Series,
    latitudes: pd.Series,
) -> np.ndarray:
    """Return a boolean mask for points inside the California outline."""
    coordinates = np.column_stack(
        [
            pd.to_numeric(longitudes, errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(latitudes, errors="coerce").to_numpy(dtype=float),
        ]
    )
    valid = np.isfinite(coordinates).all(axis=1)
    result = np.zeros(len(coordinates), dtype=bool)
    if valid.any():
        # Tiny positive radius treats points on the outline as inside.
        result[valid] = polygon.contains_points(coordinates[valid], radius=1e-9)
    return result


def grid_id_for(latitude: float, longitude: float) -> str:
    return f"lat_{latitude:.2f}_lon_{longitude:.2f}"


def prepare_fire_cells(
    fires_input: pd.DataFrame,
    california_polygon: PolygonPath,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Filter detections to California, map them to grid cells, and select cells.

    Grid-cell selection is based only on 2023-2024 detections. The 2025 period
    remains available as a later chronological test period.
    """
    missing = REQUIRED_FIRE_COLUMNS.difference(fires_input.columns)
    if missing:
        raise ValueError(f"NASA CSV is missing required columns: {sorted(missing)}")

    fires = fires_input.copy()
    for column in ("latitude", "longitude", "frp", "acq_time"):
        fires[column] = pd.to_numeric(fires[column], errors="coerce")

    fires = fires.dropna(subset=["latitude", "longitude", "acq_date", "acq_time"])

    # NASA acquisition timestamps are UTC; align detection labels to California
    # local calendar dates, matching the timezone requested from Open-Meteo.
    acq_time_text = fires["acq_time"].astype("Int64").astype("string").str.zfill(4)
    acq_datetime_utc = pd.to_datetime(
        fires["acq_date"].astype("string") + " " + acq_time_text,
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )
    fires["local_date"] = (
        acq_datetime_utc.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d")
    )
    fires = fires.dropna(subset=["local_date"])
    fires = fires[fires["local_date"].between(START_DATE, END_DATE)].copy()

    bbox_fires_count = len(fires)
    inside_mask = points_inside_california(
        california_polygon, fires["longitude"], fires["latitude"]
    )
    fires = fires.loc[inside_mask].copy()
    california_fires_count = len(fires)

    if fires.empty:
        raise ValueError(
            "No NASA detections remained inside the California boundary for 2023-2025."
        )

    # Snap detections to the nearest half-degree grid point.
    fires["grid_lat"] = (fires["latitude"] / GRID_SIZE_DEGREES).round() * GRID_SIZE_DEGREES
    fires["grid_lon"] = (fires["longitude"] / GRID_SIZE_DEGREES).round() * GRID_SIZE_DEGREES
    fires["grid_id"] = [
        grid_id_for(lat, lon)
        for lat, lon in zip(fires["grid_lat"], fires["grid_lon"])
    ]

    # Keep only grid representatives whose coordinates are also inside the
    # California state outline. This excludes neighboring-state and offshore
    # representative points near the study-area boundary.
    unique_cells = fires[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates().copy()
    cell_inside_mask = points_inside_california(
        california_polygon, unique_cells["grid_lon"], unique_cells["grid_lat"]
    )
    valid_grid_ids = set(unique_cells.loc[cell_inside_mask, "grid_id"])
    fires = fires[fires["grid_id"].isin(valid_grid_ids)].copy()

    selection_data = fires[fires["local_date"] < "2025-01-01"]
    cell_counts = (
        selection_data.groupby(["grid_id", "grid_lat", "grid_lon"], as_index=False)
        .size()
        .rename(columns={"size": "fire_detections_2023_2024"})
        .sort_values("fire_detections_2023_2024", ascending=False)
        .head(MAX_GRID_CELLS)
        .reset_index(drop=True)
    )

    if cell_counts.empty:
        raise ValueError("Could not select grid cells from 2023-2024 California detections.")

    selected_ids = set(cell_counts["grid_id"])
    fires = fires[fires["grid_id"].isin(selected_ids)].copy()
    return fires, cell_counts, bbox_fires_count, california_fires_count


def aggregate_hourly_to_daily(hourly_data: dict[str, Any]) -> pd.DataFrame:
    """Aggregate Open-Meteo hourly values to the daily model features."""
    times = hourly_data.get("time") or []
    if not times:
        raise RuntimeError("Open-Meteo response did not contain hourly timestamps.")

    frame_data: dict[str, Any] = {"time": times}
    for variable in HOURLY_VARIABLES:
        values = hourly_data.get(variable)
        if values is None or len(values) != len(times):
            raise RuntimeError(
                f"Hourly variable '{variable}' is missing or has a different length from time."
            )
        frame_data[variable] = values

    hourly = pd.DataFrame(frame_data)
    hourly["date"] = pd.to_datetime(hourly["time"], errors="coerce").dt.strftime("%Y-%m-%d")
    hourly = hourly.dropna(subset=["date"])
    for variable in HOURLY_VARIABLES:
        hourly[variable] = pd.to_numeric(hourly[variable], errors="coerce")

    daily = (
        hourly.groupby("date", as_index=False)
        .agg(
            temperature_2m_mean=("temperature_2m", "mean"),
            temperature_2m_max=("temperature_2m", "max"),
            relative_humidity_2m_mean=("relative_humidity_2m", "mean"),
            wind_speed_10m_mean=("wind_speed_10m", "mean"),
            wind_speed_10m_max=("wind_speed_10m", "max"),
            precipitation_sum=("precipitation", lambda values: values.sum(min_count=1)),
        )
    )
    return daily


def request_weather_batch(
    session: requests.Session,
    cells: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Fetch hourly weather for one batch and return daily-aggregated rows."""
    latitudes = ",".join(f"{value:.2f}" for value in cells["grid_lat"].tolist())
    longitudes = ",".join(f"{value:.2f}" for value in cells["grid_lon"].tolist())
    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "America/Los_Angeles",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = session.get(WEATHER_URL, params=params, timeout=240)
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(payload.get("reason", "Open-Meteo returned an API error."))

            results = payload if isinstance(payload, list) else [payload]
            if len(results) != len(cells):
                raise RuntimeError(
                    f"Open-Meteo returned {len(results)} locations for {len(cells)} requested cells."
                )

            batch_rows: list[dict[str, Any]] = []
            for (_, cell), result in zip(cells.iterrows(), results):
                if result.get("error"):
                    raise RuntimeError(result.get("reason", "One location returned an API error."))

                daily = aggregate_hourly_to_daily(result.get("hourly") or {})
                for row in daily.to_dict(orient="records"):
                    row.update(
                        {
                            "grid_id": cell["grid_id"],
                            "grid_lat": float(cell["grid_lat"]),
                            "grid_lon": float(cell["grid_lon"]),
                        }
                    )
                    batch_rows.append(row)
            return batch_rows

        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < 3:
                wait_seconds = attempt * 5
                print(f"  Attempt {attempt} failed: {exc}")
                print(f"  Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)

    raise RuntimeError(f"Weather batch failed after 3 attempts: {last_error}")


def build_training_dataset(weather: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    """Create one row per selected grid cell and local date, including no-detection days."""
    fire_daily = (
        fires.groupby(["grid_id", "local_date"], as_index=False)
        .agg(
            fire_detections=("latitude", "size"),
            frp_sum=("frp", "sum"),
            frp_max=("frp", "max"),
        )
        .rename(columns={"local_date": "date"})
    )

    dataset = weather.merge(fire_daily, on=["grid_id", "date"], how="left")
    dataset["fire_detections"] = dataset["fire_detections"].fillna(0).astype("int32")
    dataset["frp_sum"] = dataset["frp_sum"].fillna(0.0)
    dataset["frp_max"] = dataset["frp_max"].fillna(0.0)
    dataset["fire_detected"] = (dataset["fire_detections"] > 0).astype("int8")
    dataset["date"] = pd.to_datetime(dataset["date"])
    dataset["month"] = dataset["date"].dt.month.astype("int8")
    dataset["day_of_year"] = dataset["date"].dt.dayofyear.astype("int16")
    dataset = dataset.sort_values(["date", "grid_id"]).reset_index(drop=True)
    return dataset


def main() -> int:
    print("=" * 76)
    print("CALIFORNIA-ONLY HISTORICAL FIRE + WEATHER DATASET (MAX 20 GRID CELLS)")
    print("=" * 76)

    if not NASA_FILE.exists():
        print(f"ERROR: NASA CSV not found: {NASA_FILE}")
        print("Run collect_fire_data.py first.")
        return 1
    if not BOUNDARY_FILE.exists():
        print(f"ERROR: California boundary GeoJSON not found: {BOUNDARY_FILE}")
        print("Copy the supplied california_boundary.geojson into data/raw/.")
        return 1

    try:
        print("\n[1/5] Loading California boundary and NASA FIRMS records...")
        california_polygon = load_california_polygon()
        fires_input = pd.read_csv(NASA_FILE)
        print(f"NASA records read: {len(fires_input):,}")
        if "acq_time" not in fires_input.columns:
            raise ValueError("NASA CSV has no 'acq_time' column; a fresh full FIRMS CSV is required.")

        fires, cells, bbox_count, california_count = prepare_fire_cells(
            fires_input, california_polygon
        )
        GRID_FILE.parent.mkdir(parents=True, exist_ok=True)
        cells.to_csv(GRID_FILE, index=False)
        print(f"Records in date range before exact state-outline filter: {bbox_count:,}")
        print(f"Detections inside California state outline: {california_count:,}")
        print(f"Selected in-state grid cells: {len(cells):,} (maximum {MAX_GRID_CELLS})")
        print(f"Saved grid list: {GRID_FILE}")

        print("\n[2/5] Requesting hourly Open-Meteo Historical Forecast data...")
        batches = [
            cells.iloc[start : start + LOCATIONS_PER_REQUEST].reset_index(drop=True)
            for start in range(0, len(cells), LOCATIONS_PER_REQUEST)
        ]
        print(f"Locations per request: {LOCATIONS_PER_REQUEST}")
        print(f"Weather requests planned: {len(batches)}")
        print(f"Date range: {START_DATE} to {END_DATE}")
        print("Hourly variables: " + ", ".join(HOURLY_VARIABLES))
        print("Daily features will be calculated locally from these hourly values.")

        session = requests.Session()
        weather_rows: list[dict[str, Any]] = []
        for number, batch in enumerate(batches, start=1):
            rows = request_weather_batch(session, batch)
            weather_rows.extend(rows)
            print(
                f"[{number}/{len(batches)}] Received {len(rows):,} daily weather rows "
                f"(total: {len(weather_rows):,})"
            )
            if number < len(batches):
                time.sleep(REQUEST_DELAY_SECONDS)

        weather = pd.DataFrame(weather_rows)
        if weather.empty:
            raise RuntimeError("No weather records were returned by Open-Meteo.")

        WEATHER_RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        weather.to_csv(WEATHER_RAW_FILE, index=False)
        print(f"Saved daily-aggregated weather data: {WEATHER_RAW_FILE}")

        print("\n[3/5] Matching fire detections with weather by grid cell and California local date...")
        dataset = build_training_dataset(weather, fires)
        TRAINING_FILE.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(TRAINING_FILE, index=False)

        print("\n[4/5] Checking dataset quality...")
        positives = int(dataset["fire_detected"].sum())
        negatives = int((dataset["fire_detected"] == 0).sum())
        missing_weather = int(dataset[WEATHER_FEATURES].isna().any(axis=1).sum())
        duplicate_keys = int(dataset.duplicated(["grid_id", "date"]).sum())

        print("\n[5/5] COLLECTION COMPLETED")
        print(f"Selected California grid cells: {dataset['grid_id'].nunique():,}")
        print(f"Training dataset rows: {len(dataset):,}")
        print(f"Fire-detection days (target 1): {positives:,}")
        print(f"No-detection days (target 0): {negatives:,}")
        print(f"Rows with at least one missing weather feature: {missing_weather:,}")
        print(f"Duplicate grid/date rows: {duplicate_keys:,}")
        print(f"Saved selected cells: {GRID_FILE}")
        print(f"Saved final dataset: {TRAINING_FILE}")
        print("\nTarget explanation: 1 = at least one NASA FIRMS detection in that grid-cell/local-date;")
        print("0 = no FIRMS detection recorded. Zero is not proof that no fire occurred.")
        print("The included boundary is a generalized California state-outline polygon.")
        print("Next: inspect class balance, missing values, and date coverage before PyTorch training.")
        return 0

    except (OSError, ValueError, RuntimeError, requests.RequestException, json.JSONDecodeError) as exc:
        print(f"\nCOLLECTION FAILED: {exc}")
        print("The NASA raw CSV has not been changed. Check the connection and error details.")
        return 1
    except KeyboardInterrupt:
        print("\nStopped by user. You can rerun the weather collection; NASA raw data is preserved.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
