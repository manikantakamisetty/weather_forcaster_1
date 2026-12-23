"""FastAPI application entrypoint for the AI Weather Forecaster backend."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import settings
from backend.routes.weather import router as weather_router
from backend.services.prediction_service import PredictionService
from backend.services.weather_service import WeatherService
from backend.weather_api import OpenMeteoRecentClient, WttrClient


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared HTTP client, ML prediction service, and weather service lifecycle."""
    prediction_service = PredictionService.from_models_dir()
    app.state.prediction_service = prediction_service

    async with httpx.AsyncClient() as http_client:
        wttr_client = WttrClient(
            http_client=http_client,
            base_url=settings.wttr_base_url,
            timeout_seconds=settings.wttr_timeout_seconds,
        )
        recent_client = OpenMeteoRecentClient(http_client=http_client)
        app.state.weather_service = WeatherService(
            client=wttr_client,
            cache_ttl_seconds=settings.cache_ttl_seconds,
            recent_client=recent_client,
            prediction_service=prediction_service,
        )
        yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    application = FastAPI(
        title="AI Weather Forecaster API",
        version="0.2.0",
        description="Real-time weather observations via wttr.in and ML weather forecasting.",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(weather_router)

    @application.get("/")
    async def root() -> dict[str, str]:
        return {"service": "ai-weather-forecaster", "docs": "/docs", "health": "/api/health"}

    return application


app = create_app()
