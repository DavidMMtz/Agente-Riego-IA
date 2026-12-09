"""Tool LangChain para inferencia con la red neuronal de riego."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.config import Settings, settings
from app.ml_features import encode_record
from app.rules import IrrigationFacts


class NeuralToolInput(BaseModel):
    """Argumentos estructurados que LangChain entrega a la herramienta."""

    soil_moisture: float = Field(ge=0, le=100)
    temperature: float = Field(ge=-10, le=60)
    air_humidity: float = Field(ge=0, le=100)
    rain_probability: float = Field(ge=0, le=100)
    hours_since_irrigation: float = Field(ge=0, le=720)
    crop: str
    soil: str


@dataclass
class NeuralPrediction:
    """Resultado explicable y serializable de la herramienta neuronal."""

    used: bool
    reason: str
    prediction: str | None = None
    probability: float | None = None
    confidence: float | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    algorithm: str | None = None
    explanation: str = ""
    error: str | None = None

    def to_log(self) -> dict[str, Any]:
        return asdict(self)


class NeuralIrrigationTool:
    """Carga el MLP entrenado y decide si hay datos para invocarlo."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._bundle: dict[str, Any] | None = None
        self.langchain_tool = StructuredTool.from_function(
            func=self._predict,
            name="predict_irrigation_with_neural_network",
            description=(
                "Predice REGAR o NO_REGAR y su confianza usando humedad del suelo, "
                "temperatura, humedad ambiental, lluvia, tiempo, cultivo y suelo."
            ),
            args_schema=NeuralToolInput,
        )

    @property
    def model_path(self) -> Path:
        return self.config.ml_model_path

    def _load(self) -> dict[str, Any]:
        if self._bundle is None:
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or "model" not in bundle:
                raise ValueError("El archivo no contiene un modelo compatible.")
            self._bundle = bundle
        return self._bundle

    def is_ready(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            self._load()
            return True
        except (OSError, ValueError, ImportError):
            return False

    def metadata(self) -> dict[str, Any]:
        try:
            return dict(self._load().get("metadata", {}))
        except (OSError, ValueError, ImportError):
            return {}

    def evaluate(self, facts: IrrigationFacts) -> NeuralPrediction:
        """Invoca la tool solo si humedad de suelo y temperatura son validas."""

        missing = []
        if facts.moisture is None:
            missing.append("humedad del suelo")
        if facts.temperature is None:
            missing.append("temperatura")
        if missing:
            return NeuralPrediction(
                used=False,
                reason="No se invoco la red neuronal: faltan " + ", ".join(missing) + ".",
            )
        if not 0 <= facts.moisture <= 100 or not -10 <= facts.temperature <= 60:
            return NeuralPrediction(
                used=False,
                reason="No se invoco la red neuronal: hay valores fuera del rango aceptado.",
            )
        if not self.model_path.exists():
            return NeuralPrediction(
                used=False,
                reason="No se invoco la red neuronal: el modelo entrenado no esta disponible.",
            )

        assumptions: list[str] = []
        crop = facts.crop or "tomate"
        soil = facts.soil or "franco"
        air_humidity = facts.air_humidity if facts.air_humidity is not None else 55.0
        if facts.rain_probability is not None:
            rain_probability = facts.rain_probability
        elif facts.rain_expected is True:
            rain_probability = 80.0
        elif facts.rain_expected is False:
            rain_probability = 10.0
        else:
            rain_probability = 40.0
        hours_since_irrigation = (
            facts.hours_since_irrigation
            if facts.hours_since_irrigation is not None
            else 24.0
        )
        if facts.crop is None:
            assumptions.append("cultivo=tomate")
        if facts.soil is None:
            assumptions.append("suelo=franco")
        if facts.air_humidity is None:
            assumptions.append("humedad_ambiental=55 %")
        if facts.rain_probability is None:
            assumptions.append(f"probabilidad_lluvia={rain_probability:g} %")
        if facts.hours_since_irrigation is None:
            assumptions.append("horas_desde_riego=24")

        values: dict[str, Any] = {
            "soil_moisture": facts.moisture,
            "temperature": facts.temperature,
            "air_humidity": air_humidity,
            "rain_probability": rain_probability,
            "hours_since_irrigation": hours_since_irrigation,
            "crop": crop,
            "soil": soil,
        }
        try:
            raw = self.langchain_tool.invoke(values)
        except Exception as exc:
            return NeuralPrediction(
                used=False,
                reason="La herramienta neuronal intento ejecutarse, pero fallo.",
                inputs=values,
                assumptions=assumptions,
                error=f"{type(exc).__name__}: {exc}",
            )
        return NeuralPrediction(
            used=True,
            reason=(
                "Se invoco la red neuronal porque la consulta contenia humedad "
                "del suelo y temperatura validas."
            ),
            prediction=str(raw["prediction"]),
            probability=float(raw["probability"]),
            confidence=float(raw["confidence"]),
            inputs=values,
            assumptions=assumptions,
            algorithm=str(raw["algorithm"]),
            explanation=str(raw["explanation"]),
        )

    def predict_explicit(self, values: dict[str, Any]) -> NeuralPrediction:
        """Ejecuta el modelo con todos los valores proporcionados por la API."""

        try:
            raw = self.langchain_tool.invoke(values)
            return NeuralPrediction(
                used=True,
                reason="Prediccion solicitada directamente mediante la API de ML.",
                prediction=str(raw["prediction"]),
                probability=float(raw["probability"]),
                confidence=float(raw["confidence"]),
                inputs=values,
                algorithm=str(raw["algorithm"]),
                explanation=str(raw["explanation"]),
            )
        except Exception as exc:
            return NeuralPrediction(
                used=False,
                reason="No fue posible ejecutar la red neuronal.",
                inputs=values,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _predict(
        self,
        soil_moisture: float,
        temperature: float,
        air_humidity: float,
        rain_probability: float,
        hours_since_irrigation: float,
        crop: str,
        soil: str,
    ) -> dict[str, Any]:
        bundle = self._load()
        values = {
            "soil_moisture": soil_moisture,
            "temperature": temperature,
            "air_humidity": air_humidity,
            "rain_probability": rain_probability,
            "hours_since_irrigation": hours_since_irrigation,
            "crop": crop,
            "soil": soil,
        }
        probability = float(bundle["model"].predict_proba([encode_record(values)])[0][1])
        prediction = "REGAR" if probability >= 0.5 else "NO_REGAR"
        confidence = probability if prediction == "REGAR" else 1.0 - probability
        algorithm = str(bundle.get("metadata", {}).get("algorithm", "MLPClassifier"))
        return {
            "prediction": prediction,
            "probability": round(probability, 4),
            "confidence": round(confidence, 4),
            "algorithm": algorithm,
            "explanation": (
                f"La red neuronal {algorithm} predijo {prediction} con "
                f"{confidence * 100:.1f} % de confianza; la probabilidad estimada "
                f"de requerir riego fue {probability * 100:.1f} %."
            ),
        }


neural_irrigation_tool = NeuralIrrigationTool()
