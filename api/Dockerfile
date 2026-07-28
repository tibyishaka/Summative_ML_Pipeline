# Build context is the repo root (see docker-compose.yml)
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    tensorflow scikit-learn numpy pandas librosa soundfile \
    fastapi "uvicorn[standard]" python-multipart

COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY data/raw/UrbanSound8K.csv ./data/raw/UrbanSound8K.csv

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
