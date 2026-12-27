FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

COPY pyproject.toml README.md ./
COPY app ./app
COPY data ./data

RUN apt-get update && \
    apt-get install -y --no-install-recommends chromium fonts-noto-core && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    mkdir -p /app/data/raw /app/data/processed && \
    chmod -R 777 /app/data

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
