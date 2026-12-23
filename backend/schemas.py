"""Pydantic response schemas separating observations, API forecasts, and AI predictions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LocationInfo(BaseModel):
    """Resolved geographic metadata for a searched city."""

    query: str
    name: str
    region: str
    country: str
    latitude: float | None = None
    longitude: float | None = None


class CurrentObservation(BaseModel):
    """Real-time weather observation reported by wttr.in."""

    temperature_c: float
    feels_like_c: float
    humidity_pct: int
    wind_speed_kmph: float
    wind_direction: str
    pressure_hpa: float
    precip_mm: float
    cloud_cover_pct: int
    condition: str
    observation_time: str
    source: str = "wttr.in"


class ApiForecastPoint(BaseModel):
    """Single 3-hourly forecast point provided by wttr.in."""

    date: str
    time_label: str
    datetime_iso: str
    temperature_c: float
    feels_like_c: float
    humidity_pct: int
    wind_speed_kmph: float
    pressure_hpa: float
    precip_mm: float
    chance_of_rain_pct: int
    condition: str


class ApiForecastDay(BaseModel):
    """Daily API forecast summary and 3-hourly slots from wttr.in."""

    date: str
    min_temp_c: float
    max_temp_c: float
    avg_temp_c: float
    hourly: list[ApiForecastPoint] = Field(default_factory=list)


class AiHourlyPredictionPoint(BaseModel):
    """Single AI-predicted hourly temperature point (+1h to +24h)."""

    horizon_h: int
    datetime_iso: str
    time_label: str
    predicted_temp_c: float


class AiPrediction(BaseModel):
    """ML-generated 24h forecast, tomorrow extrema, and rainfall classification."""

    anchor_timestamp: str
    next_24h_hourly: list[AiHourlyPredictionPoint] = Field(default_factory=list)
    tomorrow_max_temp_c: float
    tomorrow_min_temp_c: float
    rain_probability: float
    rain_likely: bool
    rain_label: str
    rain_threshold_mm: float
    decision_threshold: float
    models_used: dict[str, str] = Field(default_factory=dict)
    test_metrics: dict[str, Any] = Field(default_factory=dict)
    source: str = "ml-pipeline"


class WeatherResponse(BaseModel):
    """Unified weather payload keeping observation, API forecast, and AI prediction distinct."""

    location: LocationInfo
    current_observation: CurrentObservation
    api_forecast: list[ApiForecastDay] = Field(default_factory=list)
    ai_prediction: AiPrediction | None = None
    ai_status: str = "ready"
    fetched_at_utc: str
    cached: bool = False


class CityInfo(BaseModel):
    """Seed city metadata returned by /api/cities."""

    name: str
    state: str
    latitude: float
    longitude: float
