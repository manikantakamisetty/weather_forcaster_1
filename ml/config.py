"""Central configuration for ML data collection, feature engineering, and training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from backend.config import SEED_CITIES

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
PLOTS_DIR: Path = DATA_PROCESSED_DIR / "plots"
MODELS_DIR: Path = PROJECT_ROOT / "ml" / "models"

HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
    "weather_code",
)

OPEN_METEO_ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL: str = "https://geocoding-api.open-meteo.com/v1/search"

# 3 full years + current year up to 7 days ago keeps download fast and covers all monsoon/winter cycles
DEFAULT_START_DATE: str = "2023-01-01"
ARCHIVE_LAG_BUFFER_DAYS: int = 7

# Rainfall classification threshold: total precipitation >= 1.0 mm over next 24 hours
RAIN_THRESHOLD_MM: float = 1.0

# Forecast horizon configuration
FORECAST_HORIZON_HOURS: int = 24
LAG_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 72)


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split fractions with boundary purge to prevent target-window leakage."""

    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    purge_hours: int = 24


SPLIT_CONFIG = SplitConfig()
ALL_SEED_CITIES = SEED_CITIES
