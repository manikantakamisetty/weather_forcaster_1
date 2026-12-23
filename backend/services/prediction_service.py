"""Phase 5: Load saved joblib models and generate real ML predictions from causal features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.config import MODELS_DIR
from ml.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    build_live_hourly_inference_frame,
    compute_causal_features,
)


@dataclass
class LoadedModels:
    """Container for serialized Phase 4 models and training metadata."""

    hourly_temp_model: Any
    tomorrow_tmax_model: Any
    tomorrow_tmin_model: Any
    rainfall_model: Any
    rainfall_model_name: str
    rainfall_threshold: float
    rain_threshold_mm: float
    metadata: dict[str, Any]


class PredictionService:
    """Runs live ML inference using the exact causal feature pipeline used in training."""

    def __init__(self, models: LoadedModels | None) -> None:
        self._models = models

    @property
    def is_ready(self) -> bool:
        """Return True when all trained joblib artifacts are loaded."""
        return self._models is not None

    @property
    def metadata(self) -> dict[str, Any]:
        """Expose loaded model metadata and evaluation metrics."""
        return self._models.metadata if self._models is not None else {}

    @classmethod
    def from_models_dir(cls, models_dir: Path = MODELS_DIR) -> PredictionService:
        """Load trained joblib artifacts if available; otherwise return an unready service."""
        required_files = (
            models_dir / "hourly_temp_model.joblib",
            models_dir / "tomorrow_tmax_model.joblib",
            models_dir / "tomorrow_tmin_model.joblib",
            models_dir / "rainfall_classifier.joblib",
            models_dir / "metadata.json",
        )
        if not all(path.exists() for path in required_files):
            return cls(models=None)

        rain_bundle = joblib.load(models_dir / "rainfall_classifier.joblib")
        metadata = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
        loaded = LoadedModels(
            hourly_temp_model=joblib.load(models_dir / "hourly_temp_model.joblib"),
            tomorrow_tmax_model=joblib.load(models_dir / "tomorrow_tmax_model.joblib"),
            tomorrow_tmin_model=joblib.load(models_dir / "tomorrow_tmin_model.joblib"),
            rainfall_model=rain_bundle["model"],
            rainfall_model_name=str(rain_bundle["model_name"]),
            rainfall_threshold=float(rain_bundle["threshold"]),
            rain_threshold_mm=float(rain_bundle["rain_threshold_mm"]),
            metadata=metadata,
        )
        return cls(models=loaded)

    def predict(self, recent_hourly_df: pd.DataFrame) -> dict[str, Any] | None:
        """Generate 24h hourly temps, tomorrow min/max, and rainfall classification."""
        if self._models is None or recent_hourly_df.empty:
            return None

        featured = compute_causal_features(recent_hourly_df)
        valid = featured.dropna(subset=list(BASE_FEATURE_COLUMNS)).reset_index(drop=True)
        if valid.empty:
            return None

        anchor_row = valid.iloc[[-1]]
        anchor_ts = pd.to_datetime(anchor_row["timestamp"].iloc[0])
        anchor_hour = int(anchor_ts.hour)

        X_base = anchor_row[list(BASE_FEATURE_COLUMNS)]
        X_hourly = build_live_hourly_inference_frame(anchor_row, anchor_hour=anchor_hour)

        hourly_preds = self._models.hourly_temp_model.predict(X_hourly)
        tmax_pred = float(self._models.tomorrow_tmax_model.predict(X_base)[0])
        tmin_pred = float(self._models.tomorrow_tmin_model.predict(X_base)[0])
        if tmin_pred > tmax_pred:
            tmin_pred, tmax_pred = tmax_pred, tmin_pred

        rain_prob = float(self._models.rainfall_model.predict_proba(X_base)[0, 1])
        will_rain = bool(rain_prob >= self._models.rainfall_threshold)

        hourly_points = []
        for idx, temp_val in enumerate(hourly_preds, start=1):
            target_dt = anchor_ts + timedelta(hours=idx)
            hourly_points.append(
                {
                    "horizon_h": idx,
                    "datetime_iso": target_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "time_label": target_dt.strftime("%H:%M"),
                    "predicted_temp_c": round(float(temp_val), 2),
                }
            )

        hourly_meta = self._models.metadata.get("models", {}).get("hourly_temp", {})
        tmax_meta = self._models.metadata.get("models", {}).get("tomorrow_tmax", {})
        tmin_meta = self._models.metadata.get("models", {}).get("tomorrow_tmin", {})
        rain_meta = self._models.metadata.get("models", {}).get("rainfall_classifier", {})

        return {
            "anchor_timestamp": anchor_ts.strftime("%Y-%m-%dT%H:%M:%S"),
            "next_24h_hourly": hourly_points,
            "tomorrow_max_temp_c": round(tmax_pred, 2),
            "tomorrow_min_temp_c": round(tmin_pred, 2),
            "rain_probability": round(rain_prob, 4),
            "rain_likely": will_rain,
            "rain_label": "Rain Likely" if will_rain else "Dry / Low Rain Risk",
            "rain_threshold_mm": self._models.rain_threshold_mm,
            "decision_threshold": self._models.rainfall_threshold,
            "models_used": {
                "hourly_temp": hourly_meta.get("selected_model", "trained_model"),
                "tomorrow_tmax": tmax_meta.get("selected_model", "trained_model"),
                "tomorrow_tmin": tmin_meta.get("selected_model", "trained_model"),
                "rainfall": self._models.rainfall_model_name,
            },
            "test_metrics": {
                "hourly_temp": hourly_meta.get("metrics", {}).get(
                    hourly_meta.get("selected_model", ""), {}
                ).get("test"),
                "tomorrow_tmax": tmax_meta.get("metrics", {}).get(
                    tmax_meta.get("selected_model", ""), {}
                ).get("test"),
                "tomorrow_tmin": tmin_meta.get("metrics", {}).get(
                    tmin_meta.get("selected_model", ""), {}
                ).get("test"),
                "rainfall": rain_meta.get("metrics", {}).get(
                    rain_meta.get("selected_model", ""), {}
                ).get("test"),
            },
        }
