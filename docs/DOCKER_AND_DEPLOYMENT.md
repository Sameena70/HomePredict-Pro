# Docker & Deployment Preparation — HomePredict Pro

- **Dockerfile:** `python:3.13-slim`, non-root `appuser`, port `8000`, runs `uvicorn homepredict.api.main:app --host 0.0.0.0 --port 8000`.
- **Docker Compose:** `docker-compose.yml` exposes `8000:8000` with `/health` healthcheck.
- **Commands (on a Docker-enabled host):**
  ```powershell
  docker compose up --build -d
  docker compose down
  ```
- **Note:** Docker CLI was not installed on the local development host; container execution is verified in `.github/workflows/ci.yml`.
