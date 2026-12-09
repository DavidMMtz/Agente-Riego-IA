"""Codificacion compartida entre entrenamiento e inferencia de la red neuronal."""

from __future__ import annotations

from collections.abc import Mapping


CROPS = ("tomate", "fresa", "maiz", "lechuga", "pepino")
SOILS = ("arenoso", "franco", "arcilloso", "sustrato", "fibra de coco")

FEATURE_NAMES = (
    "soil_moisture",
    "temperature",
    "air_humidity",
    "rain_probability",
    "hours_since_irrigation",
    *(f"crop_{crop}" for crop in CROPS),
    *(f"soil_{soil.replace(' ', '_')}" for soil in SOILS),
)


def encode_record(record: Mapping[str, object]) -> list[float]:
    """Convierte un registro legible en el vector numerico usado por el MLP."""

    crop = str(record.get("crop", "tomate")).lower()
    soil = str(record.get("soil", "franco")).lower()
    values = [
        float(record["soil_moisture"]),
        float(record["temperature"]),
        float(record["air_humidity"]),
        float(record["rain_probability"]),
        float(record["hours_since_irrigation"]),
    ]
    values.extend(1.0 if crop == item else 0.0 for item in CROPS)
    values.extend(1.0 if soil == item else 0.0 for item in SOILS)
    return values
