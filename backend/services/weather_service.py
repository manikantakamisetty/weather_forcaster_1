"""Weather parsing, normalization, short-TTL caching, and ML forecast orchestration."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.schemas import (
    AiPrediction,
    ApiForecastDay,
    ApiForecastPoint,
    CurrentObservation,
    LocationInfo,
    WeatherResponse,
)
from backend.services.prediction_service import PredictionService
from backend.weather_api import (
    OpenMeteoRecentClient,
    WeatherProviderError,
    WttrClient,
    sanitize_city_query,
)


def _extract_first_value(items: Any, default: str = "") -> str:
    """Extract wttr.in nested `[{'value': ...}]` text fields safely."""
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict):
            value = first.get("value")
            if value is not None:
                return str(value).strip()
    return default


def _parse_float(raw: Any, field_name: str) -> float:
    """Convert numeric strings from wttr.in into float with explicit validation."""
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise WeatherProviderError(
            f"Invalid numeric value for '{field_name}' in weather payload.",
            status_code=502,
        ) from exc


def _parse_int(raw: Any, field_name: str) -> int:
    """Convert integer-like strings from wttr.in into int with explicit validation."""
    try:
        return int(float(raw))
    except (TypeError, ValueError) as exc:
        raise WeatherProviderError(
            f"Invalid integer value for '{field_name}' in weather payload.",
            status_code=502,
        ) from exc


def _parse_optional_float(raw: Any) -> float | None:
    """Convert optional coordinate strings to float or None."""
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _format_wttr_time(raw_time: str) -> tuple[str, str]:
    """Convert wttr.in compact time ('0', '300', '1500') to ('03:00', '03:00:00')."""
    digits = raw_time.strip().zfill(4)
    if len(digits) != 4 or not digits.isdigit():
        return "00:00", "00:00:00"
    hour = digits[:2]
    minute = digits[2:]
    return f"{hour}:{minute}", f"{hour}:{minute}:00"


def parse_wttr_payload(query: str, payload: dict[str, Any]) -> WeatherResponse:
    """Normalize raw wttr.in JSON into a structured WeatherResponse."""
    current_list = payload.get("current_condition")
    if not isinstance(current_list, list) or not current_list or not isinstance(current_list[0], dict):
        raise WeatherProviderError("Missing current_condition block in wttr.in response.", status_code=502)
    current_raw = current_list[0]

    area_list = payload.get("nearest_area")
    area_raw: dict[str, Any] = (
        area_list[0] if isinstance(area_list, list) and area_list and isinstance(area_list[0], dict) else {}
    )

    location = LocationInfo(
        query=query,
        name=_extract_first_value(area_raw.get("areaName"), default=query),
        region=_extract_first_value(area_raw.get("region"), default=""),
        country=_extract_first_value(area_raw.get("country"), default=""),
        latitude=_parse_optional_float(area_raw.get("latitude")),
        longitude=_parse_optional_float(area_raw.get("longitude")),
    )

    current_observation = CurrentObservation(
        temperature_c=_parse_float(current_raw.get("temp_C"), "temp_C"),
        feels_like_c=_parse_float(current_raw.get("FeelsLikeC"), "FeelsLikeC"),
        humidity_pct=_parse_int(current_raw.get("humidity"), "humidity"),
        wind_speed_kmph=_parse_float(current_raw.get("windspeedKmph"), "windspeedKmph"),
        wind_direction=str(current_raw.get("winddir16Point", "")).strip(),
        pressure_hpa=_parse_float(current_raw.get("pressure"), "pressure"),
        precip_mm=_parse_float(current_raw.get("precipMM", 0.0), "precipMM"),
        cloud_cover_pct=_parse_int(current_raw.get("cloudcover", 0), "cloudcover"),
        condition=_extract_first_value(current_raw.get("weatherDesc"), default="Unknown"),
        observation_time=str(current_raw.get("observation_time", "")).strip(),
    )

    forecast_days: list[ApiForecastDay] = []
    raw_days = payload.get("weather", [])
    if isinstance(raw_days, list):
        for day_raw in raw_days:
            if not isinstance(day_raw, dict):
                continue
            date_str = str(day_raw.get("date", "")).strip()
            hourly_points: list[ApiForecastPoint] = []
            raw_hourly = day_raw.get("hourly", [])
            if isinstance(raw_hourly, list):
                for slot in raw_hourly:
                    if not isinstance(slot, dict):
                        continue
                    time_label, time_hms = _format_wttr_time(str(slot.get("time", "0")))
                    hourly_points.append(
                        ApiForecastPoint(
                            date=date_str,
                            time_label=time_label,
                            datetime_iso=f"{date_str}T{time_hms}" if date_str else time_hms,
                            temperature_c=_parse_float(slot.get("tempC"), "hourly.tempC"),
                            feels_like_c=_parse_float(slot.get("FeelsLikeC"), "hourly.FeelsLikeC"),
                            humidity_pct=_parse_int(slot.get("humidity"), "hourly.humidity"),
                            wind_speed_kmph=_parse_float(slot.get("windspeedKmph"), "hourly.windspeedKmph"),
                            pressure_hpa=_parse_float(slot.get("pressure"), "hourly.pressure"),
                            precip_mm=_parse_float(slot.get("precipMM", 0.0), "hourly.precipMM"),
                            chance_of_rain_pct=_parse_int(slot.get("chanceofrain", 0), "hourly.chanceofrain"),
                            condition=_extract_first_value(slot.get("weatherDesc"), default="Unknown"),
                        )
                    )

            forecast_days.append(
                ApiForecastDay(
                    date=date_str,
                    min_temp_c=_parse_float(day_raw.get("mintempC"), "mintempC"),
                    max_temp_c=_parse_float(day_raw.get("maxtempC"), "maxtempC"),
                    avg_temp_c=_parse_float(day_raw.get("avgtempC"), "avgtempC"),
                    hourly=hourly_points,
                )
            )

    return WeatherResponse(
        location=location,
        current_observation=current_observation,
        api_forecast=forecast_days,
        ai_prediction=None,
        ai_status="not_configured",
        fetched_at_utc=datetime.now(timezone.utc).isoformat(),
        cached=False,
    )


class WeatherService:
    """Coordinates wttr.in lookups, recent lag context, ML inference, and TTL caching."""

    def __init__(
        self,
        client: WttrClient,
        cache_ttl_seconds: int = 300,
        recent_client: OpenMeteoRecentClient | None = None,
        prediction_service: PredictionService | None = None,
    ) -> None:
        self._client = client
        self._cache_ttl = max(0, cache_ttl_seconds)
        self._recent_client = recent_client
        self._prediction_service = prediction_service
        self._cache: dict[str, tuple[float, WeatherResponse]] = {}

    async def _generate_ai_prediction(
        self,
        parsed: WeatherResponse,
    ) -> tuple[AiPrediction | None, str]:
        if self._prediction_service is None or not self._prediction_service.is_ready:
            return None, "models_not_loaded"
        if self._recent_client is None:
            return None, "recent_history_client_unavailable"
        if parsed.location.latitude is None or parsed.location.longitude is None:
            return None, "coordinates_unavailable"

        current_anchor = {
            "temperature_2m": parsed.current_observation.temperature_c,
            "apparent_temperature": parsed.current_observation.feels_like_c,
            "relative_humidity_2m": float(parsed.current_observation.humidity_pct),
            "surface_pressure": parsed.current_observation.pressure_hpa,
            "wind_speed_10m": parsed.current_observation.wind_speed_kmph,
            "precipitation": parsed.current_observation.precip_mm,
        }
        try:
            recent_df = await self._recent_client.fetch_recent_hourly(
                latitude=parsed.location.latitude,
                longitude=parsed.location.longitude,
                city_name=parsed.location.name,
                region=parsed.location.region,
                current_anchor=current_anchor,
            )
            raw_pred = self._prediction_service.predict(recent_df)
            if raw_pred is None:
                return None, "insufficient_recent_history"
            return AiPrediction.model_validate(raw_pred), "ready"
        except (httpx.HTTPError, WeatherProviderError, ValueError):
            return None, "recent_history_unavailable"

    async def get_weather(self, city: str) -> WeatherResponse:
        """Return parsed weather data + AI predictions for a city, using TTL cache when valid."""
        clean_city = sanitize_city_query(city)
        cache_key = clean_city.lower()
        now = time.monotonic()

        if self._cache_ttl > 0 and cache_key in self._cache:
            expires_at, cached_response = self._cache[cache_key]
            if now < expires_at:
                return cached_response.model_copy(update={"cached": True})
            del self._cache[cache_key]

        raw_payload = await self._client.fetch_city_weather(clean_city)
        parsed = parse_wttr_payload(clean_city, raw_payload)

        ai_prediction, ai_status = await self._generate_ai_prediction(parsed)
        parsed = parsed.model_copy(
            update={"ai_prediction": ai_prediction, "ai_status": ai_status}
        )

        if self._cache_ttl > 0:
            self._cache[cache_key] = (now + self._cache_ttl, parsed)

        return parsed
