"""Async HTTP client for fetching real-time weather and forecasts from wttr.in."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd

_VALID_CITY_PATTERN = re.compile(r"^[A-Za-z0-9\s,.\-'()]+$")


class InvalidCityError(ValueError):
    """Raised when the user-supplied city query is empty or malformed."""


class CityNotFoundError(LookupError):
    """Raised when wttr.in cannot resolve the requested city."""


class WeatherProviderError(RuntimeError):
    """Raised when wttr.in fails, times out, or returns an unexpected payload."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_city_query(city: str) -> str:
    """Validate and normalize a city search string before calling wttr.in."""
    cleaned = " ".join(city.strip().split())
    if not cleaned:
        raise InvalidCityError("City name cannot be empty.")
    if len(cleaned) > 100:
        raise InvalidCityError("City name must be 100 characters or fewer.")
    if not _VALID_CITY_PATTERN.match(cleaned):
        raise InvalidCityError("City name contains unsupported characters.")
    return cleaned


class WttrClient:
    """Thin async client around https://wttr.in/{city}?format=j1."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        base_url: str = "https://wttr.in",
        timeout_seconds: float = 15.0,
    ) -> None:
        self._client = http_client
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    async def fetch_city_weather(self, city: str) -> dict[str, Any]:
        """Fetch raw JSON payload for a city from wttr.in."""
        clean_city = sanitize_city_query(city)
        encoded_city = quote(clean_city, safe="")
        url = f"{self._base_url}/{encoded_city}?format=j1"

        try:
            response = await self._client.get(
                url,
                timeout=self._timeout,
                headers={"Accept": "application/json", "User-Agent": "ai-weather-forecaster/1.0"},
            )
        except httpx.TimeoutException as exc:
            raise WeatherProviderError(
                f"Weather provider timed out while looking up '{clean_city}'.",
                status_code=504,
            ) from exc
        except httpx.RequestError as exc:
            raise WeatherProviderError(
                f"Unable to reach weather provider: {exc}",
                status_code=502,
            ) from exc

        body_lower = response.text.lower()
        if response.status_code == 404 or (
            response.status_code >= 400
            and ("location not found" in body_lower or "unknown location" in body_lower)
        ):
            raise CityNotFoundError(f"City '{clean_city}' was not found by wttr.in.")

        if response.status_code != 200:
            raise WeatherProviderError(
                f"Weather provider returned HTTP {response.status_code}.",
                status_code=502,
            )

        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise WeatherProviderError(
                "Weather provider returned non-JSON content.",
                status_code=502,
            ) from exc

        if not isinstance(payload, dict) or not payload.get("current_condition"):
            raise WeatherProviderError(
                "Weather provider response is missing current weather data.",
                status_code=502,
            )

        return payload


class OpenMeteoRecentClient:
    """Fetches trailing 72+ hours of past observations for live causal lag features."""

    HOURLY_VARS = (
        "temperature_2m,apparent_temperature,relative_humidity_2m,"
        "surface_pressure,wind_speed_10m,precipitation,weather_code"
    )

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        forecast_url: str = "https://api.open-meteo.com/v1/forecast",
        timeout_seconds: float = 12.0,
    ) -> None:
        self._client = http_client
        self._forecast_url = forecast_url
        self._timeout = timeout_seconds

    async def fetch_recent_hourly(
        self,
        latitude: float,
        longitude: float,
        city_name: str,
        region: str = "",
        current_anchor: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """Fetch past 4 days of hourly data strictly truncated at the city's current hour."""
        params: dict[str, str | float | int] = {
            "latitude": latitude,
            "longitude": longitude,
            "past_days": 4,
            "forecast_days": 1,
            "hourly": self.HOURLY_VARS,
            "timezone": "auto",
        }
        response = await self._client.get(self._forecast_url, params=params, timeout=self._timeout)
        response.raise_for_status()
        payload = response.json()

        hourly = payload.get("hourly")
        if not isinstance(hourly, dict) or "time" not in hourly:
            raise WeatherProviderError("Open-Meteo recent history response is missing 'hourly.time'.")

        df = pd.DataFrame(hourly).rename(columns={"time": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

        utc_offset_seconds = int(payload.get("utc_offset_seconds", 0))
        city_now = (datetime.now(timezone.utc) + timedelta(seconds=utc_offset_seconds)).replace(
            minute=0, second=0, microsecond=0, tzinfo=None
        )
        # Strictly exclude future Open-Meteo hours so inference uses only past/present observations
        df = df[df["timestamp"] <= city_now].copy()
        df = df.ffill().bfill()

        df["city"] = city_name
        df["state"] = region
        df["latitude"] = float(payload.get("latitude", latitude))
        df["longitude"] = float(payload.get("longitude", longitude))
        df["elevation_m"] = float(payload.get("elevation", 0.0))

        if current_anchor and not df.empty:
            last_idx = df.index[-1]
            for col, val in current_anchor.items():
                if col in df.columns:
                    df.loc[last_idx, col] = float(val)

        return df.reset_index(drop=True)
