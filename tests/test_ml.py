"""Pruebas de la red neuronal y de su decision de invocacion."""

from app.neural_tool import neural_irrigation_tool
from app.rules import IrrigationRuleEngine


def test_model_is_available() -> None:
    assert neural_irrigation_tool.is_ready()
    assert neural_irrigation_tool.metadata()["algorithm"] == "MLPClassifier"


def test_low_moisture_invokes_tool_and_predicts_irrigation() -> None:
    facts = IrrigationRuleEngine().extract_facts(
        "Jitomate en suelo arenoso, humedad del suelo 22 %, temperatura 34, "
        "humedad ambiental 45 %, probabilidad de lluvia 10 %, hace 36 horas"
    )
    result = neural_irrigation_tool.evaluate(facts)
    assert result.used is True
    assert result.prediction == "REGAR"
    assert result.probability is not None and result.probability > 0.8
    assert result.confidence is not None and result.confidence > 0.8
    assert result.assumptions == []


def test_high_moisture_predicts_no_irrigation() -> None:
    facts = IrrigationRuleEngine().extract_facts(
        "Fresa en suelo arcilloso, humedad del suelo 78 %, temperatura 25, "
        "humedad ambiental 70 %, probabilidad de lluvia 80 %, hace 12 horas"
    )
    result = neural_irrigation_tool.evaluate(facts)
    assert result.used is True
    assert result.prediction == "NO_REGAR"
    assert result.probability is not None and result.probability < 0.2
    assert result.confidence is not None and result.confidence > 0.8


def test_tool_is_not_invoked_without_minimum_data() -> None:
    facts = IrrigationRuleEngine().extract_facts("Necesito ayuda con mi cultivo")
    result = neural_irrigation_tool.evaluate(facts)
    assert result.used is False
    assert result.prediction is None
    assert "faltan" in result.reason
