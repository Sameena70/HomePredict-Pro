"""Application configuration for the HomePredict Pro API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class APISettings:
    """Immutable API configuration settings."""

    app_name: str = "HomePredict Pro API"
    app_version: str = "1.0.0"
    description: str = "Intelligent Property Insights. Accurate Price Predictions."
    host: str = os.getenv("API_HOST", "127.0.0.1")
    port: int = int(os.getenv("API_PORT", "8000"))
    max_batch_size: int = 100
    models_dir: Path = Path(__file__).resolve().parents[3] / "models"


settings = APISettings()
