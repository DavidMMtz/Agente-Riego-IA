#!/bin/sh
# Prepara la base SQLite y arranca Django en el puerto que asigna Cloud Run.
set -e
python manage.py migrate --noinput
# Crea el usuario del panel /admin si se definieron las variables
if [ -n "$DJANGO_SUPERUSER_USERNAME" ] && [ -n "$DJANGO_SUPERUSER_PASSWORD" ]; then
  python manage.py createsuperuser --noinput --email "${DJANGO_SUPERUSER_EMAIL:-admin@example.com}" 2>/dev/null || true
fi
exec uvicorn config.asgi:application --host 0.0.0.0 --port "${PORT:-8080}"
