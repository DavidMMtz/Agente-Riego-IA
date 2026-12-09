# Servicio de gestion (Django REST Framework) para Cloud Run
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    DJANGO_DEBUG=false \
    DJANGO_DB_PATH=/tmp/db.sqlite3

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN python manage.py collectstatic --noinput

# Quita finales de linea de Windows (CRLF) por si el archivo se edito en Windows
RUN sed -i "s/\r$//" entrypoint.sh && chmod +x entrypoint.sh
CMD ["./entrypoint.sh"]
