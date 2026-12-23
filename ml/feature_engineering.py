"""Phase 4: Strictly causal feature engineering and chronological splitting (zero data leakage)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.config import FORECAST_HORIZON_HOURS, RAIN_THRESHOLD_MM, SPLIT_CONFIG

BASE_FEATURE_COLUMNS: tuple[str, ...] = (
    # Current observations at anchor hour t
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
    # Temperature lags
    "temp_lag_1h",
    "temp_lag_3h",
    "temp_lag_6h",
    "temp_lag_12h",
    "temp_lag_24h",
    "temp_lag_48h",
    "temp_lag_72h",
    # Humidity, pressure, wind, precip lags
    "humidity_lag_1h",
    "humidity_lag_3h",
    "humidity_lag_6h",
    "humidity_lag_24h",
    "pressure_lag_3h",
    "pressure_lag_6h",
    "pressure_lag_24h",
    "wind_lag_3h",
    "wind_lag_24h",
    "precip_lag_1h",
    "precip_lag_3h",
    "precip_lag_6h",
    "precip_lag_24h",
    # Causal rolling statistics & tendencies (ending at hour t)
    "temp_roll_mean_6h",
    "temp_roll_std_6h",
    "temp_roll_mean_24h",
    "temp_roll_min_24h",
    "temp_roll_max_24h",
    "temp_roll_std_24h",
    "humidity_roll_mean_24h",
    "precip_roll_sum_6h",
    "precip_roll_sum_24h",
    "precip_roll_sum_72h",
    "pressure_change_3h",
    "pressure_change_6h",
    "pressure_change_24h",
    "temp_change_1h",
    "temp_change_3h",
    "temp_change_24h",
    # Cyclical time encodings
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
    # Geographic metadata for multi-city & global generalization
    "latitude",
    "longitude",
    "elevation_m",
)

HOURLY_HORIZON_COLUMNS: tuple[str, ...] = BASE_FEATURE_COLUMNS + (
    "horizon_h",
    "target_hour_sin",
    "target_hour_cos",
)


def _compute_city_causal_features(city_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past/present predictors for a single city sorted by timestamp."""
    df = city_df.sort_values("timestamp").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Lags (shift > 0 strictly looks backward in time)
    for h in (1, 3, 6, 12, 24, 48, 72):
        df[f"temp_lag_{h}h"] = df["temperature_2m"].shift(h)
    for h in (1, 3, 6, 24):
        df[f"humidity_lag_{h}h"] = df["relative_humidity_2m"].shift(h)
        df[f"precip_lag_{h}h"] = df["precipitation"].shift(h)
    for h in (3, 6, 24):
        df[f"pressure_lag_{h}h"] = df["surface_pressure"].shift(h)
    for h in (3, 24):
        df[f"wind_lag_{h}h"] = df["wind_speed_10m"].shift(h)

    # Causal rolling windows (pandas rolling(w) at index t uses [t-w+1 .. t])
    df["temp_roll_mean_6h"] = df["temperature_2m"].rolling(6, min_periods=6).mean()
    df["temp_roll_std_6h"] = df["temperature_2m"].rolling(6, min_periods=6).std().fillna(0.0)
    df["temp_roll_mean_24h"] = df["temperature_2m"].rolling(24, min_periods=24).mean()
    df["temp_roll_min_24h"] = df["temperature_2m"].rolling(24, min_periods=24).min()
    df["temp_roll_max_24h"] = df["temperature_2m"].rolling(24, min_periods=24).max()
    df["temp_roll_std_24h"] = df["temperature_2m"].rolling(24, min_periods=24).std().fillna(0.0)
    df["humidity_roll_mean_24h"] = df["relative_humidity_2m"].rolling(24, min_periods=24).mean()
    df["precip_roll_sum_6h"] = df["precipitation"].rolling(6, min_periods=6).sum()
    df["precip_roll_sum_24h"] = df["precipitation"].rolling(24, min_periods=24).sum()
    df["precip_roll_sum_72h"] = df["precipitation"].rolling(72, min_periods=72).sum()

    # Differences (current minus past)
    df["pressure_change_3h"] = df["surface_pressure"] - df["pressure_lag_3h"]
    df["pressure_change_6h"] = df["surface_pressure"] - df["pressure_lag_6h"]
    df["pressure_change_24h"] = df["surface_pressure"] - df["pressure_lag_24h"]
    df["temp_change_1h"] = df["temperature_2m"] - df["temp_lag_1h"]
    df["temp_change_3h"] = df["temperature_2m"] - df["temp_lag_3h"]
    df["temp_change_24h"] = df["temperature_2m"] - df["temp_lag_24h"]

    # Cyclical time encodings
    hours = df["timestamp"].dt.hour.astype(float)
    doy = df["timestamp"].dt.dayofyear.astype(float)
    df["hour_sin"] = np.sin(2.0 * math.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2.0 * math.pi * hours / 24.0)
    df["doy_sin"] = np.sin(2.0 * math.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * math.pi * doy / 365.25)
    return df


def compute_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal predictors per city without touching any future observations."""
    if "city" in df.columns:
        groups = [_compute_city_causal_features(group) for _, group in df.groupby("city", sort=False)]
        return pd.concat(groups, ignore_index=True)
    return _compute_city_causal_features(df)


def attach_future_targets(
    df_with_features: pd.DataFrame,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Attach next-24h temperature and rainfall targets strictly for offline training/eval."""
    groups: list[pd.DataFrame] = []
    for _, city_df in df_with_features.groupby("city", sort=False):
        part = city_df.sort_values("timestamp").copy()
        future_temps = pd.concat(
            [part["temperature_2m"].shift(-h) for h in range(1, horizon_hours + 1)],
            axis=1,
        )
        future_precips = pd.concat(
            [part["precipitation"].shift(-h) for h in range(1, horizon_hours + 1)],
            axis=1,
        )

        # Require all 24 future hours to be present (skipna=False)
        part["target_next24h_tmax"] = future_temps.max(axis=1, skipna=False)
        part["target_next24h_tmin"] = future_temps.min(axis=1, skipna=False)
        part["target_next24h_precip_sum"] = future_precips.sum(axis=1, skipna=False)
        part["target_will_rain_next24h"] = np.where(
            part["target_next24h_precip_sum"].isna(),
            np.nan,
            (part["target_next24h_precip_sum"] >= rain_threshold_mm).astype(float),
        )
        for h in range(1, horizon_hours + 1):
            part[f"target_temp_h{h}"] = part["temperature_2m"].shift(-h)
        groups.append(part)

    out = pd.concat(groups, ignore_index=True)
    required_cols = list(BASE_FEATURE_COLUMNS) + [
        "target_next24h_tmax",
        "target_next24h_tmin",
        "target_will_rain_next24h",
        f"target_temp_h{horizon_hours}",
    ]
    out = out.dropna(subset=required_cols).reset_index(drop=True)
    out["target_will_rain_next24h"] = out["target_will_rain_next24h"].astype(int)
    return out


def chronological_city_split(
    df: pd.DataFrame,
    train_frac: float = SPLIT_CONFIG.train_frac,
    val_frac: float = SPLIT_CONFIG.val_frac,
    purge_hours: int = SPLIT_CONFIG.purge_hours,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split each city chronologically into train/val/test with purge gaps to prevent overlap leakage."""
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, city_df in df.groupby("city", sort=False):
        part = city_df.sort_values("timestamp").reset_index(drop=True)
        n = len(part)
        train_end = int(n * train_frac)
        val_start = min(n, train_end + purge_hours)
        val_end = min(n, train_end + int(n * val_frac))
        test_start = min(n, val_end + purge_hours)

        train_parts.append(part.iloc[:train_end])
        val_parts.append(part.iloc[val_start:val_end])
        test_parts.append(part.iloc[test_start:])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def expand_hourly_horizon_dataset(
    df: pd.DataFrame,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
    anchor_stride: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Expand anchor rows into (features + horizon_h + target_hour_sin/cos, target_temp) rows."""
    sampled = df.iloc[::anchor_stride].reset_index(drop=True)
    anchor_hours = pd.to_datetime(sampled["timestamp"]).dt.hour.to_numpy()
    base_X = sampled[list(BASE_FEATURE_COLUMNS)]

    expanded_frames: list[pd.DataFrame] = []
    targets: list[pd.Series] = []
    for h in range(1, horizon_hours + 1):
        frame = base_X.copy()
        frame["horizon_h"] = float(h)
        target_hour = (anchor_hours + h) % 24
        frame["target_hour_sin"] = np.sin(2.0 * math.pi * target_hour / 24.0)
        frame["target_hour_cos"] = np.cos(2.0 * math.pi * target_hour / 24.0)
        expanded_frames.append(frame)
        targets.append(sampled[f"target_temp_h{h}"])

    X_all = pd.concat(expanded_frames, ignore_index=True)[list(HOURLY_HORIZON_COLUMNS)]
    y_all = pd.concat(targets, ignore_index=True)
    return X_all, y_all


def build_live_hourly_inference_frame(
    anchor_features_row: pd.DataFrame,
    anchor_hour: int,
    horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Create the 24-row inference matrix (h=1..24) from a single anchor feature row."""
    if len(anchor_features_row) != 1:
        raise ValueError("anchor_features_row must contain exactly 1 row.")

    base = pd.concat([anchor_features_row[list(BASE_FEATURE_COLUMNS)]] * horizon_hours, ignore_index=True)
    horizons = np.arange(1, horizon_hours + 1, dtype=float)
    target_hours = (anchor_hour + horizons) % 24.0
    base["horizon_h"] = horizons
    base["target_hour_sin"] = np.sin(2.0 * math.pi * target_hours / 24.0)
    base["target_hour_cos"] = np.cos(2.0 * math.pi * target_hours / 24.0)
    return base[list(HOURLY_HORIZON_COLUMNS)]
