"""Phase 3: Cleaning, timestamp alignment, and validation for historical weather data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import ALL_SEED_CITIES, DATA_PROCESSED_DIR, DATA_RAW_DIR, HOURLY_VARIABLES
from ml.data_collection import city_to_slug

CONTINUOUS_WEATHER_COLS: tuple[str, ...] = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
)


@dataclass(frozen=True)
class CityCleaningStats:
    """Audit metrics produced when cleaning a single city's raw hourly series."""

    city: str
    raw_rows: int
    aligned_rows: int
    final_rows: int
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    temp_min_c: float
    temp_mean_c: float
    temp_max_c: float
    total_precip_mm: float


def clean_city_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, CityCleaningStats]:
    """Enforce continuous hourly timestamps, validate bounds, and impute small gaps."""
    if df_raw.empty:
        raise ValueError("Cannot clean an empty city DataFrame.")

    city_name = str(df_raw["city"].iloc[0])
    raw_rows = len(df_raw)

    df = df_raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last")

    # Reindex to a strict 1-hour grid so downstream lag(k) always equals k hours
    full_index = pd.date_range(
        start=df["timestamp"].min(),
        end=df["timestamp"].max(),
        freq="1h",
        name="timestamp",
    )
    df = df.set_index("timestamp").reindex(full_index)
    aligned_rows = len(df)

    # Restore static city metadata columns across any newly inserted gap rows
    for static_col in ("city", "state", "latitude", "longitude", "elevation_m", "timezone"):
        if static_col in df.columns:
            df[static_col] = df[static_col].ffill().bfill()

    # Physical range validation before measuring missingness
    df.loc[(df["temperature_2m"] < -30.0) | (df["temperature_2m"] > 58.0), "temperature_2m"] = np.nan
    df.loc[
        (df["apparent_temperature"] < -35.0) | (df["apparent_temperature"] > 65.0),
        "apparent_temperature",
    ] = np.nan
    df["relative_humidity_2m"] = df["relative_humidity_2m"].clip(lower=0.0, upper=100.0)
    df.loc[(df["surface_pressure"] < 800.0) | (df["surface_pressure"] > 1085.0), "surface_pressure"] = np.nan
    df.loc[df["wind_speed_10m"] < 0.0, "wind_speed_10m"] = np.nan
    df.loc[df["precipitation"] < 0.0, "precipitation"] = 0.0

    missing_before = {col: int(df[col].isna().sum()) for col in HOURLY_VARIABLES if col in df.columns}

    # Bounded time interpolation (max 6h gap) keeps weather transitions smooth without inventing multi-day weather
    for col in CONTINUOUS_WEATHER_COLS:
        if col in df.columns:
            df[col] = df[col].interpolate(method="time", limit=6, limit_direction="both")

    if "precipitation" in df.columns:
        df["precipitation"] = df["precipitation"].fillna(0.0)
    if "weather_code" in df.columns:
        df["weather_code"] = df["weather_code"].ffill(limit=6).bfill(limit=6).fillna(0.0)

    required_cols = [c for c in HOURLY_VARIABLES if c in df.columns]
    df = df.dropna(subset=required_cols).reset_index()

    missing_after = {col: int(df[col].isna().sum()) for col in required_cols}
    stats = CityCleaningStats(
        city=city_name,
        raw_rows=raw_rows,
        aligned_rows=aligned_rows,
        final_rows=len(df),
        missing_before=missing_before,
        missing_after=missing_after,
        temp_min_c=round(float(df["temperature_2m"].min()), 2),
        temp_mean_c=round(float(df["temperature_2m"].mean()), 2),
        temp_max_c=round(float(df["temperature_2m"].max()), 2),
        total_precip_mm=round(float(df["precipitation"].sum()), 2),
    )
    return df, stats


def run_preprocessing(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[pd.DataFrame, list[CityCleaningStats]]:
    """Load all raw city CSVs, clean them, and save cleaned_weather.csv + audit report."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned_frames: list[pd.DataFrame] = []
    stats_list: list[CityCleaningStats] = []

    for seed in ALL_SEED_CITIES:
        raw_path = raw_dir / f"{city_to_slug(seed.name)}.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw dataset for {seed.name}: {raw_path}")
        raw_df = pd.read_csv(raw_path)
        clean_df, stats = clean_city_dataframe(raw_df)
        cleaned_frames.append(clean_df)
        stats_list.append(stats)

    combined = pd.concat(cleaned_frames, ignore_index=True)
    combined = combined.sort_values(["city", "timestamp"]).reset_index(drop=True)

    out_csv = processed_dir / "cleaned_weather.csv"
    combined.to_csv(out_csv, index=False)

    report: dict[str, Any] = {
        "total_rows": len(combined),
        "cities_processed": len(stats_list),
        "output_csv": str(out_csv),
        "city_stats": [asdict(item) for item in stats_list],
    }
    (processed_dir / "cleaning_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return combined, stats_list


def main() -> None:
    """CLI entrypoint for Phase 3 preprocessing."""
    combined, stats_list = run_preprocessing()
    print(f"[OK] Saved {len(combined)} cleaned rows across {len(stats_list)} cities.")
    for item in stats_list:
        print(
            f"  - {item.city}: {item.final_rows} rows | "
            f"temp=[{item.temp_min_c}, {item.temp_mean_c}, {item.temp_max_c}] C | "
            f"precip={item.total_precip_mm} mm"
        )


if __name__ == "__main__":
    main()
