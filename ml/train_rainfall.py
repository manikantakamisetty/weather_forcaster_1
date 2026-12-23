"""Phase 4: Train and evaluate tomorrow rainfall classification models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.config import DATA_PROCESSED_DIR, MODELS_DIR, RAIN_THRESHOLD_MM
from ml.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    attach_future_targets,
    chronological_city_split,
    compute_causal_features,
)


def _classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    return metrics


def _tune_f1_threshold(y_true: pd.Series, probs: np.ndarray) -> float:
    """Pick probability threshold on validation set maximizing F1 score."""
    best_thresh = 0.50
    best_f1 = -1.0
    for thresh in np.linspace(0.25, 0.75, 21):
        preds = (probs >= thresh).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def train_rainfall_model(
    cleaned_csv: Path = DATA_PROCESSED_DIR / "cleaned_weather.csv",
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost classifiers for tomorrow rainfall."""
    if not cleaned_csv.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_csv}")

    models_dir.mkdir(parents=True, exist_ok=True)
    raw_clean = pd.read_csv(cleaned_csv, parse_dates=["timestamp"])
    featured = compute_causal_features(raw_clean)
    dataset = attach_future_targets(featured)

    train_df, val_df, test_df = chronological_city_split(dataset)
    X_train = train_df[list(BASE_FEATURE_COLUMNS)]
    X_val = val_df[list(BASE_FEATURE_COLUMNS)]
    X_test = test_df[list(BASE_FEATURE_COLUMNS)]

    y_train = train_df["target_will_rain_next24h"]
    y_val = val_df["target_will_rain_next24h"]
    y_test = test_df["target_will_rain_next24h"]

    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    scale_pos_weight = float(neg_count / pos_count)

    # Baselines: always-dry majority and 24h persistence (rained in last 24h -> rain in next 24h)
    majority_val = np.zeros(len(y_val), dtype=int)
    majority_test = np.zeros(len(y_test), dtype=int)
    pers_val = (val_df["precip_roll_sum_24h"].to_numpy() >= RAIN_THRESHOLD_MM).astype(int)
    pers_test = (test_df["precip_roll_sum_24h"].to_numpy() >= RAIN_THRESHOLD_MM).astype(int)

    candidates: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            max_features="sqrt",
            min_samples_leaf=8,
            max_samples=0.4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "xgboost": XGBClassifier(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
            tree_method="hist",
        ),
    }

    results: dict[str, Any] = {
        "majority_dry_baseline": {
            "val": _classification_metrics(y_val, majority_val),
            "test": _classification_metrics(y_test, majority_test),
        },
        "persistence_24h_baseline": {
            "val": _classification_metrics(y_val, pers_val),
            "test": _classification_metrics(y_test, pers_test),
        },
    }

    best_name = ""
    best_val_f1 = -1.0
    best_threshold = 0.50
    best_model: Any = None

    for name, model in candidates.items():
        print(f"[train_rainfall] Fitting rainfall model: {name} on {len(X_train)} rows...", flush=True)
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        test_probs = model.predict_proba(X_test)[:, 1]
        threshold = _tune_f1_threshold(y_val, val_probs)

        val_preds = (val_probs >= threshold).astype(int)
        test_preds = (test_probs >= threshold).astype(int)
        val_m = _classification_metrics(y_val, val_preds, val_probs)
        test_m = _classification_metrics(y_test, test_preds, test_probs)
        print(f"[train_rainfall]   {name} thresh={threshold} val={val_m} test={test_m}", flush=True)
        results[name] = {
            "threshold": threshold,
            "val": val_m,
            "test": test_m,
        }
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_name = name
            best_threshold = threshold
            best_model = model

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "threshold": best_threshold,
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "feature_columns": list(BASE_FEATURE_COLUMNS),
    }
    joblib.dump(artifact, models_dir / "rainfall_classifier.joblib", compress=3)

    summary: dict[str, Any] = {
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "positive_rate": {
            "train": round(float(y_train.mean()), 4),
            "val": round(float(y_val.mean()), 4),
            "test": round(float(y_test.mean()), 4),
        },
        "selected_model": best_name,
        "selected_threshold": best_threshold,
        "models": results,
    }
    (models_dir / "rainfall_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI entrypoint for Phase 4 rainfall classification training."""
    summary = train_rainfall_model()
    print("[OK] Rainfall training complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
