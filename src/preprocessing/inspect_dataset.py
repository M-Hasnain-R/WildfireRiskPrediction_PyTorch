"""Audit the prepared California fire-weather dataset before PyTorch training.

Run from the project root:
    python -m src.preprocessing.inspect_dataset

The script reads the processed CSV, checks schema/quality/date coverage/class
balance, and writes a text report plus simple EDA plots into reports/.
It does not modify the input dataset.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "fire_weather_dataset_2023_2025.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_audit"
REPORT_FILE = REPORT_DIR / "dataset_quality_report.txt"

MODEL_FEATURES = [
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
REQUIRED_COLUMNS = ["date", "grid_id", "fire_detected", *MODEL_FEATURES]
EXPECTED_START = pd.Timestamp("2023-01-01")
EXPECTED_END = pd.Timestamp("2025-12-31")
EXPECTED_DAYS = len(pd.date_range(EXPECTED_START, EXPECTED_END, freq="D"))


def pct(value: int, total: int) -> float:
    return (100.0 * value / total) if total else 0.0


def main() -> int:
    print("=" * 76)
    print("CALIFORNIA FIRE-WEATHER DATASET QUALITY AUDIT")
    print("=" * 76)

    if not DATA_FILE.exists():
        print(f"ERROR: Dataset not found: {DATA_FILE}")
        return 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(DATA_FILE)
    except Exception as exc:
        print(f"ERROR: Could not read dataset: {exc}")
        return 1

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        print("ERROR: Required columns are missing:")
        for column in missing_columns:
            print(f"  - {column}")
        print(f"Available columns: {', '.join(df.columns)}")
        return 1

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for column in MODEL_FEATURES + ["fire_detected"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    total_rows = len(df)
    cell_count = int(df["grid_id"].nunique(dropna=True))
    unique_dates = int(df["date"].nunique(dropna=True))
    date_min = df["date"].min()
    date_max = df["date"].max()
    duplicate_keys = int(df.duplicated(["grid_id", "date"]).sum())
    missing_by_column = df[REQUIRED_COLUMNS].isna().sum()
    missing_model_rows = int(df[MODEL_FEATURES].isna().any(axis=1).sum())
    invalid_labels = int((~df["fire_detected"].isin([0, 1])).sum())

    positives = int((df["fire_detected"] == 1).sum())
    negatives = int((df["fire_detected"] == 0).sum())
    other_labels = total_rows - positives - negatives

    # Per-grid date coverage detects gaps which a global row count can hide.
    coverage = (
        df.groupby("grid_id", dropna=True)["date"]
        .agg(rows="size", unique_days="nunique", first_date="min", last_date="max")
        .sort_index()
    )
    incomplete_cells = coverage[
        (coverage["rows"] != EXPECTED_DAYS)
        | (coverage["unique_days"] != EXPECTED_DAYS)
        | (coverage["first_date"] != EXPECTED_START)
        | (coverage["last_date"] != EXPECTED_END)
    ]

    df["year"] = df["date"].dt.year
    yearly = df.groupby("year")["fire_detected"].agg(rows="size", positive_days="sum")
    if not yearly.empty:
        yearly["positive_rate_pct"] = (
            100.0 * yearly["positive_days"] / yearly["rows"]
        ).round(2)

    per_cell = (
        df.groupby("grid_id")["fire_detected"]
        .agg(rows="size", positive_days="sum")
        .sort_values("positive_days", ascending=False)
    )
    if not per_cell.empty:
        per_cell["positive_rate_pct"] = (
            100.0 * per_cell["positive_days"] / per_cell["rows"]
        ).round(2)

    monthly = (
        df.dropna(subset=["date"])
        .groupby(df.dropna(subset=["date"])["date"].dt.month)["fire_detected"]
        .agg(rows="size", positive_days="sum")
    )
    if not monthly.empty:
        monthly["positive_rate_pct"] = (
            100.0 * monthly["positive_days"] / monthly["rows"]
        ).round(2)

    feature_summary = df[MODEL_FEATURES].describe().round(3)

    checks = {
        "row_count_matches_20_cells_x_1096_days": total_rows == 20 * EXPECTED_DAYS,
        "date_range_matches_expected": date_min == EXPECTED_START and date_max == EXPECTED_END,
        "all_20_cells_present": cell_count == 20,
        "no_duplicate_grid_date_rows": duplicate_keys == 0,
        "no_missing_model_feature_rows": missing_model_rows == 0,
        "binary_target_only": invalid_labels == 0 and other_labels == 0,
        "all_cells_have_complete_date_coverage": len(incomplete_cells) == 0,
    }

    lines: list[str] = []
    lines.append("CALIFORNIA FIRE-WEATHER DATASET QUALITY AUDIT")
    lines.append("=" * 60)
    lines.append(f"Input file: {DATA_FILE}")
    lines.append(f"Rows: {total_rows:,}")
    lines.append(f"Grid cells: {cell_count:,}")
    lines.append(f"Unique dates: {unique_dates:,} (expected {EXPECTED_DAYS:,})")
    lines.append(f"Date range: {date_min} to {date_max}")
    lines.append("")
    lines.append("CLASS BALANCE")
    lines.append("-" * 60)
    lines.append(f"Fire-detection days (1): {positives:,} ({pct(positives, total_rows):.2f}%)")
    lines.append(f"No-detection days (0): {negatives:,} ({pct(negatives, total_rows):.2f}%)")
    lines.append(f"Other/invalid labels: {other_labels:,}")
    lines.append("Note: label 0 means no FIRMS detection recorded in that cell/date, not proof of no fire.")
    lines.append("")
    lines.append("DATA QUALITY")
    lines.append("-" * 60)
    lines.append(f"Duplicate grid/date rows: {duplicate_keys:,}")
    lines.append(f"Rows with any missing model feature: {missing_model_rows:,}")
    lines.append(f"Invalid/non-binary target rows: {invalid_labels:,}")
    lines.append("Missing values by required column:")
    for column, count in missing_by_column.items():
        lines.append(f"  {column}: {int(count):,}")
    lines.append("")
    lines.append("DATE COVERAGE PER GRID CELL")
    lines.append("-" * 60)
    lines.append(f"Expected days per cell: {EXPECTED_DAYS:,}")
    lines.append(f"Cells with incomplete coverage: {len(incomplete_cells):,}")
    if not incomplete_cells.empty:
        lines.append(incomplete_cells.to_string())
    lines.append("")
    lines.append("YEARLY CLASS DISTRIBUTION")
    lines.append("-" * 60)
    lines.append(yearly.to_string() if not yearly.empty else "No yearly data")
    lines.append("")
    lines.append("GRID CELL POSITIVE RATES (TOP 20 BY POSITIVE DAYS)")
    lines.append("-" * 60)
    lines.append(per_cell.head(20).to_string() if not per_cell.empty else "No grid data")
    lines.append("")
    lines.append("MONTH-OF-YEAR POSITIVE RATES")
    lines.append("-" * 60)
    lines.append(monthly.to_string() if not monthly.empty else "No monthly data")
    lines.append("")
    lines.append("MODEL FEATURE SUMMARY")
    lines.append("-" * 60)
    lines.append(feature_summary.to_string())
    lines.append("")
    lines.append("AUTOMATED CHECKS")
    lines.append("-" * 60)
    for name, passed in checks.items():
        lines.append(f"{'PASS' if passed else 'CHECK'}: {name}")
    lines.append("")
    lines.append("MODELLING NOTE")
    lines.append("-" * 60)
    lines.append(
        "Grid cells were selected using historical FIRMS detections from 2023-2024. "
        "The intended model scope is therefore future detection classification within "
        "these selected, historically fire-active grid cells; it is not statewide "
        "prediction for every location in California. Keep the final test period "
        "chronological and do not randomly mix dates across train/validation/test."
    )

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    # Plot 1: binary target balance.
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(["No FIRMS detection (0)", "FIRMS detection (1)"], [negatives, positives])
    ax.set_title("Fire Detection Label Balance")
    ax.set_ylabel("Number of grid-cell days")
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "class_balance.png", dpi=150)
    plt.close(fig)

    # Plot 2: yearly detection rate.
    fig, ax = plt.subplots(figsize=(7, 5))
    if not yearly.empty:
        ax.plot(yearly.index.astype(str), yearly["positive_rate_pct"], marker="o")
    ax.set_title("Yearly FIRMS Detection Rate")
    ax.set_xlabel("Year")
    ax.set_ylabel("Positive grid-cell days (%)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "yearly_detection_rate.png", dpi=150)
    plt.close(fig)

    # Plot 3: feature histograms.
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, column in zip(axes.flat, MODEL_FEATURES):
        ax.hist(df[column].dropna(), bins=25)
        ax.set_title(column, fontsize=8)
        ax.tick_params(axis="both", labelsize=7)
    fig.suptitle("Model Input Feature Distributions")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_distributions.png", dpi=150)
    plt.close(fig)

    print(f"Rows: {total_rows:,}")
    print(f"Grid cells: {cell_count:,}")
    print(f"Date range: {date_min.date() if pd.notna(date_min) else 'N/A'} to {date_max.date() if pd.notna(date_max) else 'N/A'}")
    print(f"Positive labels: {positives:,} ({pct(positives, total_rows):.2f}%)")
    print(f"Negative labels: {negatives:,} ({pct(negatives, total_rows):.2f}%)")
    print(f"Missing model-feature rows: {missing_model_rows:,}")
    print(f"Duplicate grid/date rows: {duplicate_keys:,}")
    print(f"Cells with incomplete date coverage: {len(incomplete_cells):,}")
    print("\nAutomated checks:")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'CHECK'}: {name}")
    print(f"\nFull report: {REPORT_FILE}")
    print(f"Plots folder: {REPORT_DIR}")

    # A CHECK does not immediately abort; the report is needed to inspect it.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
