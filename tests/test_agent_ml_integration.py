"""Comprueba que el agente consulta la tool neuronal dentro de su flujo."""

import asyncio
from types import SimpleNamespace

from app.agent import IrrigationAgent
from app.config import Settings


class EmptyKnowledgeBase:
    def count(self) -> int:
        return 0

    def search(self, query: str, top_k: int):
        return []


class FakeLLM:
    def __init__(self) -> None:
        self.messages = []

    async def ainvoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content="Recomendacion de demostracion.")


def test_agent_uses_neural_tool_when_minimum_data_exists(monkeypatch) -> None:
    fake_llm = FakeLLM()
    agent = IrrigationAgent(
        Settings(groq_api_key="gsk_prueba"),
        knowledge_base=EmptyKnowledgeBase(),
    )
    monkeypatch.setattr(agent, "_get_llm", lambda: fake_llm)

    result = asyncio.run(
        agent.chat(
            "Jitomate en suelo arenoso con humedad del suelo 20 %, temperatura 35, "
            "humedad ambiental 40 %, probabilidad de lluvia 5 %, hace 48 horas",
            "integracion-ml",
        )
    )

    assert result.ml_tool_used is True
    assert result.ml_prediction == "REGAR"
    assert result.ml_confidence is not None and result.ml_confidence > 0.8
    system_context = fake_llm.messages[0].content
    assert "HERRAMIENTA DE RED NEURONAL" in system_context
    assert "Prediccion: REGAR" in system_context
