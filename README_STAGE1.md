# WildfireRiskPrediction_PyTorch — Stage 1

## Project root

`D:\UET\3RD sEms\P4AI\Project_3\WildfireRiskPrediction_PyTorch`

## APIs reused from Project 2

- NASA FIRMS VIIRS Area CSV API for historical fire detections.
- Open-Meteo Historical Forecast API for historical daily weather.
- Open-Meteo Forecast API will be reused later for future-weather prediction.

## Study period and scope

- Study region: California approximate bounding box `-124.5,32.5,-114.1,42.1`.
- Historical period: 2023-01-01 through 2025-12-31.
- Grid size: 0.5 degrees.
- Selected grid cells: maximum 20, ranked using 2023-2024 FIRMS detection counts.
- This is an approximate rectangular study region, not an exact state-boundary polygon.

## Setup

1. Create and activate a virtual environment in the project root.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`.
4. Add your real NASA FIRMS MAP_KEY to `.env`. Do not upload `.env` to GitHub.

## Run from the project root

```powershell
python -m src.data_collection.test_apis
python -m src.data_collection.collect_fire_data
python -m src.data_collection.collect_weather_data
```

Run these commands in order. The API test is small. The NASA collection downloads the complete historical period in 5-day batches. The weather collection selects up to 20 grid cells and creates a row for every selected cell/day.

**Warning:** `collect_fire_data.py` recreates its output CSV at the start of a new run. Do not run it again unless you intend to download the complete NASA historical dataset again. Completed batches remain saved if a run is interrupted.

## Expected outputs

- `data/raw/nasa_firms_california_2023_2025.csv`
- `data/raw/open_meteo_historical_forecast_2023_2025.csv`
- `data/processed/selected_grid_cells.csv`
- `data/processed/fire_weather_dataset_2023_2025.csv`

The training dataset target is a NASA FIRMS detection label: `1` means at least one detection was recorded for that grid-cell/local-date; `0` means no detection was recorded. A zero is not proof that no fire occurred. The model is an educational estimate of FIRMS detection patterns, not an emergency warning or a verified probability of real-world fire.
