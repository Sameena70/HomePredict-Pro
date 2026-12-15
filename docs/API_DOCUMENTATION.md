# API Documentation — HomePredict Pro

Start locally:
```powershell
uvicorn homepredict.api.main:app --reload
```
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **Endpoints:**
  - `GET /` — API metadata
  - `GET /health` — Model load & SHA-256 verification status
  - `GET /api/v1/model/info` — Safe model metadata
  - `POST /api/v1/predict` — Single property prediction (20 required fields, returns USD)
  - `POST /api/v1/predict/batch` — Batch prediction (1–100 records)
  - `GET /metrics` — Aggregate request, error, and latency metrics
