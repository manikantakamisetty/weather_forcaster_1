"""HTTP route handlers for weather lookup, ML metadata, and service health."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.config import SEED_CITIES
from backend.schemas import CityInfo, WeatherResponse
from backend.services.prediction_service import PredictionService
from backend.services.weather_service import WeatherService
from backend.weather_api import CityNotFoundError, InvalidCityError, WeatherProviderError

router = APIRouter(prefix="/api", tags=["weather"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Liveness and ML readiness check for the FastAPI backend."""
    pred_service: PredictionService | None = getattr(request.app.state, "prediction_service", None)
    return {
        "status": "ok",
        "models_loaded": bool(pred_service and pred_service.is_ready),
    }


@router.get("/cities", response_model=list[CityInfo])
async def list_seed_cities() -> list[CityInfo]:
    """Return curated major Indian cities supported out of the box."""
    return [
        CityInfo(
            name=city.name,
            state=city.state,
            latitude=city.latitude,
            longitude=city.longitude,
        )
        for city in SEED_CITIES
    ]


@router.get("/models/metadata")
async def get_model_metadata(request: Request) -> dict[str, Any]:
    """Return trained model manifest and chronological test metrics."""
    pred_service: PredictionService | None = getattr(request.app.state, "prediction_service", None)
    if pred_service is None or not pred_service.is_ready:
        return {"models_loaded": False, "metadata": {}}
    return {"models_loaded": True, "metadata": pred_service.metadata}


@router.get("/weather/{city}", response_model=WeatherResponse)
async def get_city_weather(city: str, request: Request) -> WeatherResponse:
    """Fetch real-time weather, 3-day API forecast, and AI predictions for a city."""
    service: WeatherService = request.app.state.weather_service
    try:
        return await service.get_weather(city)
    except InvalidCityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CityNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WeatherProviderError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
