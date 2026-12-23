"""Phase 4: Train and compare temperature forecasting models (Persistence, LinReg, RF, XGBoost)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from ml.config import DATA_PROCESSED_DIR, MODELS_DIR
from ml.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    HOURLY_HORIZON_COLUMNS,
    attach_future_targets,
    chronological_city_split,
    compute_causal_features,
    expand_hourly_horizon_dataset,
)


def _regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4)}


def train_temperature_models(
    cleaned_csv: Path = DATA_PROCESSED_DIR / "cleaned_weather.csv",
    models_dir: Path = MODELS_DIR,
    hourly_anchor_stride: int = 12,
) -> dict[str, Any]:
    """Train hourly 24h temperature and tomorrow min/max models on chronological splits."""
    if not cleaned_csv.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_csv}")

    models_dir.mkdir(parents=True, exist_ok=True)
    raw_clean = pd.read_csv(cleaned_csv, parse_dates=["timestamp"])
    featured = compute_causal_features(raw_clean)
    dataset = attach_future_targets(featured)

    train_df, val_df, test_df = chronological_city_split(dataset)

    # --- Task 1: Next 24h hourly temperature (horizon-conditioned) ---
    X_h_train, y_h_train = expand_hourly_horizon_dataset(train_df, anchor_stride=hourly_anchor_stride)
    X_h_val, y_h_val = expand_hourly_horizon_dataset(val_df, anchor_stride=hourly_anchor_stride)
    X_h_test, y_h_test = expand_hourly_horizon_dataset(test_df, anchor_stride=hourly_anchor_stride)

    # Persistence baseline: T(t+h) = T(t)
    pers_val_pred = X_h_val["temperature_2m"].to_numpy()
    pers_test_pred = X_h_test["temperature_2m"].to_numpy()

    hourly_candidates: dict[str, Any] = {
        "linear_regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "random_forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=14,
            max_features=0.5,
            min_samples_leaf=8,
            max_samples=0.35,
            n_jobs=-1,
            random_state=42,
        ),
        "xgboost": XGBRegressor(
            n_estimators=220,
            max_depth=7,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=42,
            tree_method="hist",
        ),
    }

    hourly_results: dict[str, Any] = {
        "persistence_baseline": {
            "val": _regression_metrics(y_h_val, pers_val_pred),
            "test": _regression_metrics(y_h_test, pers_test_pred),
        }
    }
    best_hourly_name = ""
    best_hourly_val_rmse = math.inf
    best_hourly_model: Any = None

    for name, model in hourly_candidates.items():
        print(f"[train_temperature] Fitting hourly model: {name} on {len(X_h_train)} rows...", flush=True)
        model.fit(X_h_train, y_h_train)
        val_pred = model.predict(X_h_val)
        test_pred = model.predict(X_h_test)
        val_metrics = _regression_metrics(y_h_val, val_pred)
        test_metrics = _regression_metrics(y_h_test, test_pred)
        print(f"[train_temperature]   {name} val={val_metrics} test={test_metrics}", flush=True)
        hourly_results[name] = {"val": val_metrics, "test": test_metrics}
        if val_metrics["rmse"] < best_hourly_val_rmse:
            best_hourly_val_rmse = val_metrics["rmse"]
            best_hourly_name = name
            best_hourly_model = model

    joblib.dump(best_hourly_model, models_dir / "hourly_temp_model.joblib", compress=3)

    # --- Task 2: Tomorrow's Tmax and Tmin ---
    X_train = train_df[list(BASE_FEATURE_COLUMNS)]
    X_val = val_df[list(BASE_FEATURE_COLUMNS)]
    X_test = test_df[list(BASE_FEATURE_COLUMNS)]

    extrema_results: dict[str, Any] = {}
    for target_key, target_col, baseline_col, filename in (
        ("tomorrow_tmax", "target_next24h_tmax", "temp_roll_max_24h", "tomorrow_tmax_model.joblib"),
        ("tomorrow_tmin", "target_next24h_tmin", "temp_roll_min_24h", "tomorrow_tmin_model.joblib"),
    ):
        y_tr = train_df[target_col]
        y_va = val_df[target_col]
        y_te = test_df[target_col]

        candidates: dict[str, Any] = {
            "linear_regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            "random_forest": RandomForestRegressor(
                n_estimators=80,
                max_depth=14,
                max_features=0.5,
                min_samples_leaf=8,
                max_samples=0.35,
                n_jobs=-1,
                random_state=42,
            ),
            "xgboost": XGBRegressor(
                n_estimators=220,
                max_depth=6,
                learning_rate=0.07,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=42,
                tree_method="hist",
            ),
        }

        task_metrics: dict[str, Any] = {
            "persistence_24h_baseline": {
                "val": _regression_metrics(y_va, val_df[baseline_col].to_numpy()),
                "test": _regression_metrics(y_te, test_df[baseline_col].to_numpy()),
            }
        }
        best_name = ""
        best_rmse = math.inf
        best_model: Any = None

        for name, model in candidates.items():
            print(f"[train_temperature] Fitting {target_key} model: {name}...", flush=True)
            model.fit(X_train, y_tr)
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)
            val_m = _regression_metrics(y_va, val_pred)
            test_m = _regression_metrics(y_te, test_pred)
            print(f"[train_temperature]   {target_key} {name} val={val_m} test={test_m}", flush=True)
            task_metrics[name] = {"val": val_m, "test": test_m}
            if val_m["rmse"] < best_rmse:
                best_rmse = val_m["rmse"]
                best_name = name
                best_model = model

        joblib.dump(best_model, models_dir / filename, compress=3)
        extrema_results[target_key] = {
            "selected_model": best_name,
            "models": task_metrics,
        }

    summary = {
        "split_sizes": {
            "train_anchors": len(train_df),
            "val_anchors": len(val_df),
            "test_anchors": len(test_df),
            "hourly_train_rows": len(X_h_train),
            "hourly_test_rows": len(X_h_test),
        },
        "hourly_feature_count": len(HOURLY_HORIZON_COLUMNS),
        "base_feature_count": len(BASE_FEATURE_COLUMNS),
        "hourly_24h_temperature": {
            "selected_model": best_hourly_name,
            "models": hourly_results,
        },
        **extrema_results,
    }
    (models_dir / "temperature_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI entrypoint for Phase 4 temperature training."""
    summary = train_temperature_models()
    print("[OK] Temperature training complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
