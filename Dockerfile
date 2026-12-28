# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AAVAIL_ENV=prod \
    AAVAIL_HOST=0.0.0.0 \
    AAVAIL_PORT=5000

WORKDIR /app

# Install the pinned dependency ranges first so the layer caches.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# API, feature/model code, tests, reports and the starter invoice data.
COPY . .

# Train the production models during the build so /predict is ready at
# startup (artifacts: models/sl-<series>-1_0.joblib; logs/train-prod.log).
RUN python -m aavail.ingestion --data-dir cs-train >/dev/null && \
    python scripts/train_models.py

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

CMD ["python", "-m", "aavail.api"]
