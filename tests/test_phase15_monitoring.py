"""Tests for Phase 15 monitoring, request ID, metrics, and Docker/CI files."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from homepredict.api.main import app

client = TestClient(app)


def test_monitoring_headers_and_metrics_endpoint() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert "x-request-id" in r.headers

    m = client.get("/metrics")
    assert m.status_code == 200
    data = m.json()
    assert data["total_requests"] >= 1
    assert "status_counts" in data
    assert "avg_duration_ms" in data


def test_docker_and_ci_files_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / "Dockerfile").exists()
    assert (root / ".dockerignore").exists()
    assert (root / "docker-compose.yml").exists()
    assert (root / ".github" / "workflows" / "ci.yml").exists()
