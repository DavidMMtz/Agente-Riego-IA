"""Entrena y evalua la red neuronal MLP del Entregable 3."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml_features import FEATURE_NAMES, encode_record


def load_dataset(path: Path) -> tuple[list[list[float]], list[int]]:
    x: list[list[float]] = []
    y: list[int] = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            x.append(encode_record(row))
            y.append(int(row["needs_irrigation"]))
    return x, y


def train(dataset: Path, output: Path, metrics_path: Path) -> dict[str, object]:
    x, y = load_dataset(dataset)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(18, 8),
                    activation="relu",
                    solver="adam",
                    alpha=0.001,
                    max_iter=700,
                    early_stopping=True,
                    validation_fraction=0.15,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )
    metrics: dict[str, object] = {
        "dataset_type": "synthetic_academic_prototype",
        "records": len(x),
        "training_records": len(x_train),
        "test_records": len(x_test),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "features": list(FEATURE_NAMES),
        "algorithm": "MLPClassifier",
        "hidden_layers": [18, 8],
        "random_state": 42,
        "limitations": (
            "Entrenado con datos sinteticos; debe recalibrarse con mediciones "
            "locales antes de controlar un sistema de riego real."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipeline, "metadata": metrics}, output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/ml/irrigation_synthetic.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/irrigation_mlp.joblib"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("models/irrigation_mlp_metrics.json"),
    )
    args = parser.parse_args()
    metrics = train(args.dataset, args.output, args.metrics)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
