"""Structured JSON logging and lightweight request monitoring for HomePredict Pro API."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

logger = logging.getLogger("homepredict.api.access")


class RequestMetricsTracker:
    """In-memory aggregate request metrics (low-cardinality, no PII)."""

    def __init__(self) -> None:
        self.total_requests: int = 0
        self.error_count: int = 0
        self.total_duration_ms: float = 0.0
        self.status_counts: Counter[str] = Counter()

    def record(self, status_code: int, duration_ms: float) -> None:
        self.total_requests += 1
        self.total_duration_ms += duration_ms
        self.status_counts[str(status_code)] += 1
        if status_code >= 400:
            self.error_count += 1

    def snapshot(self) -> dict[str, Any]:
        avg_ms = (
            round(self.total_duration_ms / self.total_requests, 2)
            if self.total_requests > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "error_count": self.error_count,
            "avg_duration_ms": avg_ms,
            "status_counts": dict(self.status_counts),
        }


metrics_tracker = RequestMetricsTracker()


class MonitoringMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID, track metrics, and emit structured JSON access logs."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            metrics_tracker.record(status_code=status_code, duration_ms=duration_ms)
            log_entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "level": "ERROR" if status_code >= 500 else "INFO",
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            }
            logger.info(json.dumps(log_entry))
