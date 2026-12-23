"""Phase 3: Exploratory Data Analysis (EDA) & Matplotlib diagnostic visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.config import DATA_PROCESSED_DIR, HOURLY_VARIABLES, PLOTS_DIR, RAIN_THRESHOLD_MM


def generate_eda_plots(
    cleaned_csv: Path = DATA_PROCESSED_DIR / "cleaned_weather.csv",
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, object]:
    """Generate EDA plots for temperature seasonality, diurnal cycles, rain balance, and correlations."""
    if not cleaned_csv.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_csv}")

    plots_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(cleaned_csv, parse_dates=["timestamp"])
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date

    # 1. Monthly average temperature profile per city
    monthly = df.groupby(["month", "city"])["temperature_2m"].mean().unstack("city")
    fig, ax = plt.subplots(figsize=(10, 5))
    monthly.plot(ax=ax, marker="o", linewidth=1.8)
    ax.set_title("Monthly Mean Temperature Profile Across Indian Cities")
    ax.set_xlabel("Month")
    ax.set_ylabel("Temperature (°C)")
    ax.set_xticks(range(1, 13))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    monthly_path = plots_dir / "monthly_temperature_profile.png"
    fig.savefig(monthly_path, dpi=150)
    plt.close(fig)

    # 2. Average diurnal temperature & humidity cycle
    diurnal = df.groupby("hour")[["temperature_2m", "relative_humidity_2m"]].mean()
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax2 = ax1.twinx()
    ax1.plot(diurnal.index, diurnal["temperature_2m"], color="#d95f02", marker="o", label="Temp (°C)")
    ax2.plot(
        diurnal.index,
        diurnal["relative_humidity_2m"],
        color="#1b9e77",
        marker="s",
        linestyle="--",
        label="Humidity (%)",
    )
    ax1.set_title("Average Diurnal Cycle (Temperature vs. Relative Humidity)")
    ax1.set_xlabel("Local Hour of Day")
    ax1.set_ylabel("Temperature (°C)", color="#d95f02")
    ax2.set_ylabel("Relative Humidity (%)", color="#1b9e77")
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    diurnal_path = plots_dir / "diurnal_cycle.png"
    fig.savefig(diurnal_path, dpi=150)
    plt.close(fig)

    # 3. Daily rainfall class balance per city (daily precip >= RAIN_THRESHOLD_MM)
    daily_rain = (
        df.groupby(["city", "date"])["precipitation"]
        .sum()
        .reset_index()
        .assign(is_rain=lambda x: x["precipitation"] >= RAIN_THRESHOLD_MM)
    )
    rain_pct = (daily_rain.groupby("city")["is_rain"].mean() * 100.0).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    rain_pct.plot(kind="bar", ax=ax, color="#2b8cbe")
    ax.set_title(f"Rainy Day Rate by City (Daily Precip >= {RAIN_THRESHOLD_MM} mm)")
    ax.set_ylabel("Rainy Days (%)")
    ax.set_xlabel("City")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    rain_path = plots_dir / "rainfall_class_balance.png"
    fig.savefig(rain_path, dpi=150)
    plt.close(fig)

    # 4. Feature correlation heatmap
    corr_cols = [c for c in HOURLY_VARIABLES if c in df.columns and c != "weather_code"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(corr_cols)))
    ax.set_yticks(np.arange(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(corr_cols, fontsize=8)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Meteorological Variable Correlation Matrix")
    fig.tight_layout()
    corr_path = plots_dir / "feature_correlation_heatmap.png"
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)

    summary = {
        "total_rows": len(df),
        "rainy_day_pct_by_city": {city: round(float(val), 2) for city, val in rain_pct.items()},
        "plots": [
            str(monthly_path),
            str(diurnal_path),
            str(rain_path),
            str(corr_path),
        ],
    }
    (plots_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for Phase 3 EDA visualizations."""
    summary = generate_eda_plots()
    print("[OK] EDA complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
