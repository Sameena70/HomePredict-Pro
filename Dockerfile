FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY models/ ./models/

RUN pip install --upgrade pip && pip install --no-cache-dir .

USER appuser

EXPOSE 8000

CMD ["uvicorn", "homepredict.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
