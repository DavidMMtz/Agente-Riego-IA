# Servicio de chat (FastAPI + RAG + red neuronal) para Cloud Run
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY knowledge ./knowledge
COPY scripts ./scripts
COPY models ./models

# Indexa la base documental en Chroma dentro de la imagen
RUN python -m app.ingest

# Cloud Run indica el puerto en la variable PORT (8080)
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
