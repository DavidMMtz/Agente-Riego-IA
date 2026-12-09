"""Genera datos sinteticos y reproducibles para el prototipo academico."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random

from app.ml_features import CROPS, SOILS


CROP_TARGET = {
    "tomate": 36,
    "fresa": 42,
    "maiz": 31,
    "lechuga": 44,
    "pepino": 39,
}
SOIL_ADJUSTMENT = {
    "arenoso": 5,
    "franco": 0,
    "arcilloso": -5,
    "sustrato": 2,
    "fibra de coco": 3,
}


def probability_of_irrigation(row: dict[str, object]) -> float:
    """Crea una etiqueta con relaciones agronomicas simplificadas y ruido."""

    target = CROP_TARGET[str(row["crop"])] + SOIL_ADJUSTMENT[str(row["soil"])]
    moisture_gap = target - float(row["soil_moisture"])
    score = -0.3
    score += moisture_gap * 0.15
    score += max(0.0, float(row["temperature"]) - 27.0) * 0.09
    score += max(0.0, 48.0 - float(row["air_humidity"])) * 0.025
    score += max(0.0, float(row["hours_since_irrigation"]) - 24.0) * 0.018
    score -= float(row["rain_probability"]) * 0.045
    if float(row["soil_moisture"]) > 70:
        score -= 4.0
    return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, score))))


def generate_dataset(output: Path, rows: int = 4000, seed: int = 42) -> None:
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "soil_moisture",
        "temperature",
        "air_humidity",
        "rain_probability",
        "hours_since_irrigation",
        "crop",
        "soil",
        "needs_irrigation",
    ]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for _ in range(rows):
            record: dict[str, object] = {
                "soil_moisture": round(rng.uniform(8, 88), 2),
                "temperature": round(rng.uniform(10, 42), 2),
                "air_humidity": round(rng.uniform(20, 95), 2),
                "rain_probability": round(rng.uniform(0, 100), 2),
                "hours_since_irrigation": round(rng.uniform(1, 96), 2),
                "crop": rng.choice(CROPS),
                "soil": rng.choice(SOILS),
            }
            probability = probability_of_irrigation(record)
            record["needs_irrigation"] = int(rng.random() < probability)
            writer.writerow(record)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ml/irrigation_synthetic.csv"),
    )
    parser.add_argument("--rows", type=int, default=4000)
    args = parser.parse_args()
    generate_dataset(args.output, args.rows)
    print(f"Dataset generado: {args.output} ({args.rows} registros sinteticos)")


if __name__ == "__main__":
    main()
