"""FastAPI application entry point for HomePredict Pro."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from homepredict.api.config import settings
from homepredict.api.dependencies import get_model_bundle
from homepredict.api.exceptions import register_exception_handlers
from homepredict.api.monitoring import MonitoringMiddleware, metrics_tracker
from homepredict.api.routes import router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load and verify the packaged model once at startup."""
    get_model_bundle()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title=settings.app_name,
        description=settings.description,
        version=settings.app_version,
        lifespan=lifespan,
    )
    register_exception_handlers(application)
    application.add_middleware(MonitoringMiddleware)
    application.include_router(router)

    @application.get("/metrics", tags=["Monitoring"])
    def metrics() -> dict[str, object]:
        """Return aggregate API request and error metrics."""
        return metrics_tracker.snapshot()

    return application


app = create_app()
