"""Application configuration and seed city definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class SeedCity:
    """Curated major Indian city entry for quick selection and ML training."""

    name: str
    state: str
    latitude: float
    longitude: float


SEED_CITIES: tuple[SeedCity, ...] = (
    SeedCity(name="Delhi", state="Delhi", latitude=28.6139, longitude=77.2090),
    SeedCity(name="Mumbai", state="Maharashtra", latitude=19.0760, longitude=72.8777),
    SeedCity(name="Bengaluru", state="Karnataka", latitude=12.9716, longitude=77.5946),
    SeedCity(name="Chennai", state="Tamil Nadu", latitude=13.0827, longitude=80.2707),
    SeedCity(name="Kolkata", state="West Bengal", latitude=22.5726, longitude=88.3639),
    SeedCity(name="Hyderabad", state="Telangana", latitude=17.3850, longitude=78.4867),
    SeedCity(name="Pune", state="Maharashtra", latitude=18.5204, longitude=73.8567),
    SeedCity(name="Ahmedabad", state="Gujarat", latitude=23.0225, longitude=72.5714),
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    wttr_base_url: str = os.getenv("WTTR_BASE_URL", "https://wttr.in")
    wttr_timeout_seconds: float = float(os.getenv("WTTR_TIMEOUT_SECONDS", "15.0"))
    cache_ttl_seconds: int = int(os.getenv("WEATHER_CACHE_TTL_SECONDS", "300"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    )


settings = Settings()
