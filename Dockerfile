FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY pyproject.toml README.md ./
COPY app ./app
COPY data ./data

RUN apt-get update && \
    apt-get install -y --no-install-recommends chromium fonts-noto-core curl && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    mkdir -p /app/data/raw /app/data/processed && \
    curl -fsSL https://github.com/sajad1111113/medical-rag-assistant/releases/download/v1.0-kb/knowledge_base.db.gz | gzip -dc > /app/data/processed/knowledge_base.db && \
    chmod -R 777 /app/data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
