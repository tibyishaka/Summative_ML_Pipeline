# Build context is the repo root (see docker-compose.yml)
FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir streamlit requests pandas

COPY ui/ ./ui/

ENV PYTHONUNBUFFERED=1
EXPOSE 8501

CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
