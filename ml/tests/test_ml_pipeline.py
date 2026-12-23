"""Unit tests verifying preprocessing, strict causal features, and zero data leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    HOURLY_HORIZON_COLUMNS,
    attach_future_targets,
    build_live_hourly_inference_frame,
    chronological_city_split,
    compute_causal_features,
)
from ml.preprocessing import clean_city_dataframe


def _make_synthetic_city_df(city: str = "TestCity", n_hours: int = 240) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_hours, freq="1h")
    hours = np.arange(n_hours, dtype=float)
    return pd.DataFrame(
        {
            "city": city,
            "state": "TestState",
            "timestamp": ts,
            "temperature_2m": 25.0 + 5.0 * np.sin(2 * np.pi * hours / 24.0),
            "apparent_temperature": 26.0 + 5.0 * np.sin(2 * np.pi * hours / 24.0),
            "relative_humidity_2m": 60.0 - 15.0 * np.sin(2 * np.pi * hours / 24.0),
            "surface_pressure": 1012.0 + np.cos(2 * np.pi * hours / 48.0),
            "wind_speed_10m": 8.0 + (hours % 5),
            "precipitation": np.where(hours % 30 == 0, 1.5, 0.0),
            "weather_code": 1.0,
            "latitude": 12.97,
            "longitude": 77.59,
            "elevation_m": 920.0,
            "timezone": "Asia/Kolkata",
        }
    )


def test_preprocessing_fills_small_gaps_and_clamps_bounds() -> None:
    df = _make_synthetic_city_df(n_hours=50)
    # Remove row 10 to simulate a 1-hour timestamp gap and inject invalid spike
    df = df.drop(index=10).reset_index(drop=True)
    df.loc[5, "temperature_2m"] = 999.0
    df.loc[6, "relative_humidity_2m"] = 140.0

    cleaned, stats = clean_city_dataframe(df)
    assert stats.aligned_rows == 50
    assert stats.final_rows == 50
    assert cleaned["temperature_2m"].isna().sum() == 0
    assert cleaned["relative_humidity_2m"].max() <= 100.0
    assert cleaned["temperature_2m"].max() < 58.0


def test_causal_features_do_not_depend_on_future_rows() -> None:
    df = _make_synthetic_city_df(n_hours=150)
    anchor_idx = 100

    # Baseline causal features on full series
    feat_full = compute_causal_features(df)

    # Corrupt all rows strictly AFTER anchor_idx
    df_corrupted = df.copy()
    df_corrupted.loc[anchor_idx + 1 :, "temperature_2m"] = -25.0
    df_corrupted.loc[anchor_idx + 1 :, "precipitation"] = 500.0
    df_corrupted.loc[anchor_idx + 1 :, "surface_pressure"] = 850.0
    feat_corrupted = compute_causal_features(df_corrupted)

    # Causal features at anchor_idx must be bit-for-bit identical
    pd.testing.assert_series_equal(
        feat_full.loc[anchor_idx, list(BASE_FEATURE_COLUMNS)],
        feat_corrupted.loc[anchor_idx, list(BASE_FEATURE_COLUMNS)],
    )


def test_chronological_split_enforces_purge_gap() -> None:
    df = _make_synthetic_city_df(n_hours=400)
    featured = compute_causal_features(df)
    dataset = attach_future_targets(featured)

    train_df, val_df, test_df = chronological_city_split(dataset, purge_hours=24)
    assert pd.to_datetime(train_df["timestamp"]).max() < pd.to_datetime(val_df["timestamp"]).min()
    assert pd.to_datetime(val_df["timestamp"]).max() < pd.to_datetime(test_df["timestamp"]).min()

    gap_tv = (
        pd.to_datetime(val_df["timestamp"]).min() - pd.to_datetime(train_df["timestamp"]).max()
    ).total_seconds() / 3600.0
    gap_vt = (
        pd.to_datetime(test_df["timestamp"]).min() - pd.to_datetime(val_df["timestamp"]).max()
    ).total_seconds() / 3600.0
    assert gap_tv >= 24.0
    assert gap_vt >= 24.0


def test_live_hourly_inference_frame_shape_and_columns() -> None:
    df = _make_synthetic_city_df(n_hours=100)
    feat = compute_causal_features(df).dropna(subset=list(BASE_FEATURE_COLUMNS))
    last_row = feat.iloc[[-1]]
    anchor_hour = int(pd.to_datetime(last_row["timestamp"].iloc[0]).hour)
    inference_df = build_live_hourly_inference_frame(last_row, anchor_hour=anchor_hour)

    assert len(inference_df) == 24
    assert list(inference_df.columns) == list(HOURLY_HORIZON_COLUMNS)
    assert inference_df["horizon_h"].tolist() == [float(h) for h in range(1, 25)]
