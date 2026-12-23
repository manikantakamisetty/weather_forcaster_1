"""Phase 4: Chronological evaluation plots and unified metadata.json manifest."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, mean_absolute_error, root_mean_squared_error

from ml.config import ALL_SEED_CITIES, DATA_PROCESSED_DIR, MODELS_DIR, PLOTS_DIR, RAIN_THRESHOLD_MM
from ml.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    HOURLY_HORIZON_COLUMNS,
    attach_future_targets,
    chronological_city_split,
    compute_causal_features,
    expand_hourly_horizon_dataset,
)


def evaluate_and_build_manifest(
    cleaned_csv: Path = DATA_PROCESSED_DIR / "cleaned_weather.csv",
    models_dir: Path = MODELS_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Evaluate saved joblib models on chronological test sets and emit metadata.json."""
    hourly_model = joblib.load(models_dir / "hourly_temp_model.joblib")
    tmax_model = joblib.load(models_dir / "tomorrow_tmax_model.joblib")
    tmin_model = joblib.load(models_dir / "tomorrow_tmin_model.joblib")
    rain_bundle = joblib.load(models_dir / "rainfall_classifier.joblib")

    temp_metrics = json.loads((models_dir / "temperature_metrics.json").read_text(encoding="utf-8"))
    rain_metrics = json.loads((models_dir / "rainfall_metrics.json").read_text(encoding="utf-8"))

    raw_clean = pd.read_csv(cleaned_csv, parse_dates=["timestamp"])
    featured = compute_causal_features(raw_clean)
    dataset = attach_future_targets(featured)
    _, _, test_df = chronological_city_split(dataset)

    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-horizon MAE curve across +1h..+24h
    X_h_test, y_h_test = expand_hourly_horizon_dataset(test_df, anchor_stride=6)
    y_h_pred = hourly_model.predict(X_h_test)
    horizon_eval = pd.DataFrame(
        {
            "horizon_h": X_h_test["horizon_h"].astype(int),
            "actual": y_h_test.to_numpy(),
            "pred": y_h_pred,
            "persistence": X_h_test["temperature_2m"].to_numpy(),
        }
    )
    horizon_mae = (
        horizon_eval.groupby("horizon_h")
        .apply(
            lambda g: pd.Series(
                {
                    "model_mae": mean_absolute_error(g["actual"], g["pred"]),
                    "persistence_mae": mean_absolute_error(g["actual"], g["persistence"]),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(horizon_mae["horizon_h"], horizon_mae["model_mae"], marker="o", label="Selected AI Model MAE")
    ax.plot(
        horizon_mae["horizon_h"],
        horizon_mae["persistence_mae"],
        linestyle="--",
        label="Persistence Baseline MAE",
    )
    ax.set_title("Test Set Temperature MAE by Forecast Horizon (+1h to +24h)")
    ax.set_xlabel("Forecast Horizon (hours ahead)")
    ax.set_ylabel("MAE (°C)")
    ax.set_xticks(range(1, 25, 2))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "hourly_horizon_mae.png", dpi=150)
    plt.close(fig)

    # 2. Per-city test MAE/RMSE summary for Tomorrow Tmax/Tmin
    per_city_metrics: dict[str, dict[str, float]] = {}
    for city_name, city_test in test_df.groupby("city"):
        X_c = city_test[list(BASE_FEATURE_COLUMNS)]
        tmax_p = tmax_model.predict(X_c)
        tmin_p = tmin_model.predict(X_c)
        per_city_metrics[str(city_name)] = {
            "tmax_mae": round(float(mean_absolute_error(city_test["target_next24h_tmax"], tmax_p)), 3),
            "tmax_rmse": round(float(root_mean_squared_error(city_test["target_next24h_tmax"], tmax_p)), 3),
            "tmin_mae": round(float(mean_absolute_error(city_test["target_next24h_tmin"], tmin_p)), 3),
            "tmin_rmse": round(float(root_mean_squared_error(city_test["target_next24h_tmin"], tmin_p)), 3),
        }

    # 3. Rainfall Confusion Matrix plot on chronological test set
    rain_model = rain_bundle["model"]
    rain_thresh = float(rain_bundle["threshold"])
    rain_probs = rain_model.predict_proba(test_df[list(BASE_FEATURE_COLUMNS)])[:, 1]
    rain_preds = (rain_probs >= rain_thresh).astype(int)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        test_df["target_will_rain_next24h"],
        rain_preds,
        display_labels=["No Rain", "Rain"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(f"Rainfall Classifier Test Confusion Matrix ({rain_bundle['model_name']})")
    fig.tight_layout()
    fig.savefig(plots_dir / "rainfall_confusion_matrix.png", dpi=150)
    plt.close(fig)

    metadata: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_cities": [c.name for c in ALL_SEED_CITIES],
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "base_feature_columns": list(BASE_FEATURE_COLUMNS),
        "hourly_horizon_columns": list(HOURLY_HORIZON_COLUMNS),
        "models": {
            "hourly_temp": {
                "path": "hourly_temp_model.joblib",
                "selected_model": temp_metrics["hourly_24h_temperature"]["selected_model"],
                "metrics": temp_metrics["hourly_24h_temperature"]["models"],
            },
            "tomorrow_tmax": {
                "path": "tomorrow_tmax_model.joblib",
                "selected_model": temp_metrics["tomorrow_tmax"]["selected_model"],
                "metrics": temp_metrics["tomorrow_tmax"]["models"],
            },
            "tomorrow_tmin": {
                "path": "tomorrow_tmin_model.joblib",
                "selected_model": temp_metrics["tomorrow_tmin"]["selected_model"],
                "metrics": temp_metrics["tomorrow_tmin"]["models"],
            },
            "rainfall_classifier": {
                "path": "rainfall_classifier.joblib",
                "selected_model": rain_metrics["selected_model"],
                "threshold": rain_metrics["selected_threshold"],
                "metrics": rain_metrics["models"],
            },
        },
        "per_city_test_metrics": per_city_metrics,
        "test_date_range": {
            "start": str(pd.to_datetime(test_df["timestamp"]).min()),
            "end": str(pd.to_datetime(test_df["timestamp"]).max()),
        },
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    """CLI entrypoint for Phase 4 evaluation and metadata generation."""
    metadata = evaluate_and_build_manifest()
    print("[OK] Evaluation complete. Per-city test metrics:")
    print(json.dumps(metadata["per_city_test_metrics"], indent=2))


if __name__ == "__main__":
    main()
