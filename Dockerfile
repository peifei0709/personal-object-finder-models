FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    DINO_MODEL_VARIANT=base

WORKDIR /app

COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir -r requirements-vision.txt

COPY src ./src
COPY scripts ./scripts

CMD ["sh", "-c", "uvicorn scripts.sam_dinov2_service:app --host 0.0.0.0 --port ${PORT}"]
