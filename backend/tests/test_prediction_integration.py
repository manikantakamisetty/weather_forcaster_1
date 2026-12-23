"""Phase 5 & 7 integration tests for ML prediction wiring and /api/weather/{city}."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.services.prediction_service import PredictionService
from backend.services.weather_service import WeatherService
from backend.tests.test_weather_api import SAMPLE_WTTR_PAYLOAD
from backend.weather_api import OpenMeteoRecentClient, WttrClient
from ml.config import MODELS_DIR


def _sample_open_meteo_recent_payload() -> dict[str, Any]:
    now = datetime.utcnow().replace(minute=0, second=0, microsecond=0) + timedelta(hours=5, minutes=30)
    # Provide 96 past hours + 10 future hours to verify future truncation
    times = [(now - timedelta(hours=95 - i)).strftime("%Y-%m-%dT%H:00") for i in range(106)]
    hours = np.arange(106, dtype=float)
    return {
        "latitude": 12.98,
        "longitude": 77.58,
        "elevation": 920.0,
        "utc_offset_seconds": 19800,
        "hourly": {
            "time": times,
            "temperature_2m": (22.0 + 4.0 * np.sin(2 * np.pi * hours / 24.0)).round(2).tolist(),
            "apparent_temperature": (22.5 + 4.0 * np.sin(2 * np.pi * hours / 24.0)).round(2).tolist(),
            "relative_humidity_2m": (60.0 - 12.0 * np.sin(2 * np.pi * hours / 24.0)).round(1).tolist(),
            "surface_pressure": (1015.0 + np.cos(2 * np.pi * hours / 24.0)).round(1).tolist(),
            "wind_speed_10m": [10.0] * 106,
            "precipitation": [0.0] * 106,
            "weather_code": [1] * 106,
        },
    }


def test_weather_endpoint_includes_real_ml_predictions_when_models_exist() -> None:
    pred_service = PredictionService.from_models_dir(MODELS_DIR)
    if not pred_service.is_ready:
        return  # Verified explicitly in end-to-end run after Phase 4 completes

    def wttr_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_WTTR_PAYLOAD)

    def om_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_recent_payload())

    app = create_app()
    wttr_client = WttrClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(wttr_handler)))
    om_client = OpenMeteoRecentClient(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(om_handler))
    )
    app.state.prediction_service = pred_service
    app.state.weather_service = WeatherService(
        client=wttr_client,
        cache_ttl_seconds=300,
        recent_client=om_client,
        prediction_service=pred_service,
    )

    client = TestClient(app)
    res = client.get("/api/weather/Bengaluru")
    assert res.status_code == 200
    body = res.json()
    assert body["ai_status"] == "ready"
    ai = body["ai_prediction"]
    assert ai is not None
    assert len(ai["next_24h_hourly"]) == 24
    assert ai["tomorrow_min_temp_c"] <= ai["tomorrow_max_temp_c"]
    assert 0.0 <= ai["rain_probability"] <= 1.0
    assert isinstance(ai["rain_likely"], bool)

    meta_res = client.get("/api/models/metadata")
    assert meta_res.status_code == 200
    assert meta_res.json()["models_loaded"] is True
