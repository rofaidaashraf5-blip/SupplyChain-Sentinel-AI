# SupplyChain Sentinel AI - single image for both the API and the dashboard
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp is required by XGBoost; curl for the healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
COPY configs ./configs
COPY docs ./docs
COPY models ./models
COPY data/processed ./data/processed
COPY data/synthetic ./data/synthetic
COPY pyproject.toml README.md ./

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Default command: API. The dashboard service in docker-compose overrides it.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
