"""Unit and API tests for Phase 1 wttr.in integration and FastAPI routes."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services.weather_service import WeatherService
from backend.weather_api import WttrClient, sanitize_city_query

SAMPLE_WTTR_PAYLOAD: dict[str, Any] = {
    "current_condition": [
        {
            "FeelsLikeC": "22",
            "cloudcover": "49",
            "humidity": "54",
            "observation_time": "04:21 AM",
            "precipMM": "0.0",
            "pressure": "1016",
            "temp_C": "23",
            "weatherDesc": [{"value": "Smoky haze"}],
            "winddir16Point": "E",
            "windspeedKmph": "10",
        }
    ],
    "nearest_area": [
        {
            "areaName": [{"value": "Bangalore"}],
            "country": [{"value": "India"}],
            "latitude": "12.983",
            "longitude": "77.583",
            "region": [{"value": "Karnataka"}],
        }
    ],
    "weather": [
        {
            "avgtempC": "21",
            "date": "2026-12-22",
            "maxtempC": "27",
            "mintempC": "15",
            "hourly": [
                {
                    "FeelsLikeC": "17",
                    "chanceofrain": "5",
                    "humidity": "72",
                    "precipMM": "0.0",
                    "pressure": "1015",
                    "tempC": "17",
                    "time": "0",
                    "weatherDesc": [{"value": "Clear"}],
                    "windspeedKmph": "8",
                },
                {
                    "FeelsLikeC": "26",
                    "chanceofrain": "15",
                    "humidity": "45",
                    "precipMM": "0.2",
                    "pressure": "1014",
                    "tempC": "26",
                    "time": "1500",
                    "weatherDesc": [{"value": "Partly cloudy"}],
                    "windspeedKmph": "12",
                },
            ],
        }
    ],
}


def _build_test_client(handler: Any, cache_ttl: int = 300) -> TestClient:
    app = create_app()
    transport = httpx.MockTransport(handler)
    http_client = httpx.AsyncClient(transport=transport)
    wttr_client = WttrClient(http_client=http_client)
    app.state.weather_service = WeatherService(client=wttr_client, cache_ttl_seconds=cache_ttl)
    return TestClient(app)


class TestSanitizeCityQuery:
    def test_normalizes_whitespace(self) -> None:
        assert sanitize_city_query("  New   Delhi  ") == "New Delhi"

    @pytest.mark.parametrize("bad_city", ["   ", "Delhi?foo=bar", "Mumbai/../../etc", "a" * 101])
    def test_rejects_invalid_city(self, bad_city: str) -> None:
        with pytest.raises(ValueError):
            sanitize_city_query(bad_city)


class TestWeatherEndpoints:
    def test_health_and_cities(self) -> None:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            health_body = health.json()
            assert health_body["status"] == "ok"
            assert isinstance(health_body["models_loaded"], bool)

            cities = client.get("/api/cities")
            assert cities.status_code == 200
            city_names = [item["name"] for item in cities.json()]
            assert "Bengaluru" in city_names
            assert "Mumbai" in city_names
            assert len(city_names) == 8

    def test_weather_success_and_cache(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            assert "Bengaluru" in str(request.url)
            assert request.url.params.get("format") == "j1"
            return httpx.Response(200, json=SAMPLE_WTTR_PAYLOAD)

        client = _build_test_client(handler, cache_ttl=300)

        first = client.get("/api/weather/Bengaluru")
        assert first.status_code == 200
        body = first.json()
        assert body["cached"] is False
        assert body["ai_prediction"] is None
        assert body["location"]["name"] == "Bangalore"
        assert body["location"]["country"] == "India"
        assert body["current_observation"]["temperature_c"] == 23.0
        assert body["current_observation"]["feels_like_c"] == 22.0
        assert body["current_observation"]["humidity_pct"] == 54
        assert body["current_observation"]["wind_speed_kmph"] == 10.0
        assert body["current_observation"]["pressure_hpa"] == 1016.0
        assert body["current_observation"]["condition"] == "Smoky haze"
        assert len(body["api_forecast"]) == 1
        assert body["api_forecast"][0]["hourly"][0]["time_label"] == "00:00"
        assert body["api_forecast"][0]["hourly"][1]["time_label"] == "15:00"
        assert body["api_forecast"][0]["hourly"][1]["datetime_iso"] == "2026-12-22T15:00:00"

        second = client.get("/api/weather/bengaluru")
        assert second.status_code == 200
        assert second.json()["cached"] is True
        assert calls == 1

    def test_city_not_found_maps_to_404(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500,
                text="location not found: upstream error: opencage: invalid response",
            )

        client = _build_test_client(handler)
        res = client.get("/api/weather/NotARealCityXYZ")
        assert res.status_code == 404
        assert "not found" in res.json()["detail"].lower()

    def test_invalid_characters_map_to_400(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise AssertionError("Upstream should not be called for invalid city input")

        client = _build_test_client(handler)
        res = client.get("/api/weather/Delhi@invalid!")
        assert res.status_code == 400

    def test_malformed_json_maps_to_502(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=json.dumps({"unexpected": "shape"}))

        client = _build_test_client(handler)
        res = client.get("/api/weather/Delhi")
        assert res.status_code == 502

    def test_timeout_maps_to_504(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Timed out", request=request)

        client = _build_test_client(handler)
        res = client.get("/api/weather/Mumbai")
        assert res.status_code == 504
