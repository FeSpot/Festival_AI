FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Seoul

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
ARG TORCH_INDEX_URL=https://pypi.org/simple
RUN pip install --index-url "$TORCH_INDEX_URL" 'torch>=2.2.0' \
    && pip install -r requirements.txt


FROM base AS model-builder

COPY src ./src
COPY data/processed/historical_training_data.csv ./data/processed/historical_training_data.csv

RUN python -m src.train_model


FROM base AS runtime

COPY src ./src
COPY data/raw/festival_master.csv ./data/raw/festival_master.csv
COPY data/raw/nearby_places ./data/raw/nearby_places
COPY data/raw/transit ./data/raw/transit
COPY --from=model-builder /app/models/congestion_model.joblib ./models/congestion_model.joblib
COPY models/congestion-klue-bert-edge-v2 ./models/congestion-klue-bert-edge-v2

RUN mkdir -p /app/data/cache \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app \
    && chown app:app /app/data/cache

USER app

RUN --network=none python -c "from src.api import load_community_model; from src.predict import load_model; load_model(); load_community_model()"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=3)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
