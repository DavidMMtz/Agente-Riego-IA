"""Agente de riego con RAG, reglas, Bayes y red neuronal."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from app.bayes import bayes_estimator
from app.config import Settings, settings
from app.neural_tool import NeuralPrediction, NeuralIrrigationTool, neural_irrigation_tool
from app.rag import ChromaKnowledgeBase
from app.rules import rule_engine


SYSTEM_PROMPT = """
Eres AgroRiego, un agente academico especializado en riego inteligente y uso
responsable del agua. Responde en espanol claro, profesional y breve.

Combinas tres tipos de razonamiento:
1. Conocimiento recuperado de una base documental RAG.
2. Reglas deterministas de seguridad y decision.
3. Una estimacion bayesiana demostrativa de necesidad de riego.
4. Una red neuronal MLP entrenada, invocada como tool cuando hay datos suficientes.

Reglas obligatorias:
- Distingue los datos aportados por el usuario de los supuestos.
- Fundamenta la respuesta en el contexto recuperado cuando sea pertinente.
- Menciona las fuentes al final, como indica el formato de respuesta.
- Explica de forma sencilla las reglas activadas y la incertidumbre.
- Nunca afirmes que leiste sensores, consultaste clima en tiempo real o
  accionaste bombas o valvulas.
- Los umbrales y probabilidades son academicos; recomienda verificar las
  condiciones reales y calibrar el sistema con apoyo agronomico.
- La red neuronal fue entrenada con datos sinteticos; presenta su resultado
  como apoyo academico, no como una orden automatica de riego.
- Ante riesgo electrico, fuga, inundacion, contaminacion o equipo danado,
  recomienda detener el sistema de forma segura y solicitar revision tecnica.
- Si faltan datos esenciales, solicita cultivo, etapa, suelo o sustrato,
  humedad, clima y sistema de riego.

Formato de respuesta (usa Markdown, maximo unas 180 palabras):
- Empieza con una linea en negrita con la decision, por ejemplo:
  **Decision: conviene regar hoy** o **Decision: esperar y volver a medir**.
- Luego usa estas secciones con titulos cortos de nivel 3 (###), solo las
  que apliquen:
  ### Por que
  (2 a 4 viñetas breves con los datos y reglas que llevan a la decision)
  ### Recomendacion
  (pasos numerados, concretos: cuanto, cuando y como regar o verificar)
  ### Ten en cuenta
  (supuestos, incertidumbre o datos que faltan, en 1 a 3 viñetas)
- Resalta en **negrita** los valores clave (humedad, probabilidades, horario).
- Al final, una linea en cursiva con las fuentes: *Fuentes: archivo1, archivo2*.
- Para saludos o preguntas generales responde en 2 o 3 frases sin secciones.
- No uses tablas ni bloques de codigo.
""".strip()


@dataclass
class AgentResponse:
    answer: str
    sources: list[str] = field(default_factory=list)
    rules_fired: list[str] = field(default_factory=list)
    bayes_probability: float | None = None
    ml_prediction: str | None = None
    ml_probability: float | None = None
    ml_confidence: float | None = None
    ml_tool_used: bool = False
    ml_tool_reason: str = ""
    ml_assumptions: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)


class AgentNotConfiguredError(RuntimeError):
    """La clave de Groq todavia no esta configurada."""


class IrrigationAgent:
    """Orquesta conversacion, recuperacion, reglas y probabilidad."""

    def __init__(
        self,
        config: Settings = settings,
        knowledge_base: ChromaKnowledgeBase | None = None,
        neural_tool: NeuralIrrigationTool = neural_irrigation_tool,
    ) -> None:
        self.config = config
        self._llm: ChatGroq | None = None
        self.knowledge_base = knowledge_base or ChromaKnowledgeBase(config.vector_db_path)
        self.neural_tool = neural_tool
        self._histories: dict[str, InMemoryChatMessageHistory] = defaultdict(
            InMemoryChatMessageHistory
        )

    def _get_llm(self) -> ChatGroq:
        if not self.config.groq_api_key:
            raise AgentNotConfiguredError(
                "Falta GROQ_API_KEY. Copia .env.example como .env y agrega tu clave de Groq."
            )
        if self._llm is None:
            self._llm = ChatGroq(
                api_key=self.config.groq_api_key,
                model=self.config.groq_model,
                temperature=self.config.temperature,
                max_retries=2,
            )
        return self._llm

    def ensure_knowledge_base(self) -> int:
        """Crea el indice inicial cuando la coleccion esta vacia."""

        if self.knowledge_base.count() == 0 and self.config.knowledge_dir.exists():
            return self.knowledge_base.ingest_directory(self.config.knowledge_dir)
        return self.knowledge_base.count()

    async def chat(self, message: str, session_id: str) -> AgentResponse:
        clean_message = message.strip()
        rules = rule_engine.evaluate(clean_message)
        bayes = bayes_estimator.estimate(rules.facts)
        neural = self.neural_tool.evaluate(rules.facts)

        try:
            chunks = await asyncio.to_thread(
                self.knowledge_base.search, clean_message, self.config.rag_top_k
            )
        except RuntimeError:
            chunks = []

        context = self._build_context(chunks, rules, bayes, neural)
        history = self._histories[session_id]
        recent_messages = history.messages[-self.config.max_history_messages :]
        messages = [SystemMessage(content=f"{SYSTEM_PROMPT}\n\n{context}"), *recent_messages]
        messages.append(HumanMessage(content=clean_message))

        response: Any = await self._get_llm().ainvoke(messages)
        answer = response.content if isinstance(response.content, str) else str(response.content)
        history.add_user_message(clean_message)
        history.add_ai_message(answer)

        sources = list(dict.fromkeys(chunk.source for chunk in chunks))
        reasoning = list(rules.recommendations)
        if bayes.explanation:
            reasoning.append(bayes.explanation)
        if neural.used and neural.explanation:
            reasoning.append(neural.explanation)
        return AgentResponse(
            answer=answer,
            sources=sources,
            rules_fired=rules.fired_rules,
            bayes_probability=bayes.probability,
            ml_prediction=neural.prediction,
            ml_probability=neural.probability,
            ml_confidence=neural.confidence,
            ml_tool_used=neural.used,
            ml_tool_reason=neural.reason,
            ml_assumptions=neural.assumptions,
            reasoning=reasoning,
        )

    @staticmethod
    def _build_context(chunks, rules, bayes, neural: NeuralPrediction) -> str:
        knowledge = "\n\n".join(
            f"[Fuente: {chunk.source}]\n{chunk.content}" for chunk in chunks
        ) or "No se recuperaron fragmentos documentales para esta consulta."
        facts = {
            "cultivo": rules.facts.crop,
            "suelo": rules.facts.soil,
            "humedad": rules.facts.moisture,
            "temperatura": rules.facts.temperature,
            "humedad_ambiental": rules.facts.air_humidity,
            "probabilidad_lluvia": rules.facts.rain_probability,
            "horas_desde_riego": rules.facts.hours_since_irrigation,
            "lluvia_esperada": rules.facts.rain_expected,
        }
        probability = (
            f"{bayes.probability * 100:.1f} %" if bayes.probability is not None else "no calculada"
        )
        return (
            "CONTEXTO RAG\n"
            f"{knowledge}\n\n"
            "ANALISIS DETERMINISTA\n"
            f"Hechos: {facts}\n"
            f"Reglas activadas: {rules.fired_rules or ['ninguna']}\n"
            f"Recomendaciones: {rules.recommendations or ['ninguna']}\n"
            f"Datos faltantes: {rules.missing_data or ['ninguno']}\n\n"
            "ANALISIS PROBABILISTICO\n"
            f"Probabilidad demostrativa de necesidad de riego: {probability}.\n"
            f"Explicacion: {bayes.explanation}\n\n"
            "HERRAMIENTA DE RED NEURONAL\n"
            f"Utilizada: {'si' if neural.used else 'no'}.\n"
            f"Motivo: {neural.reason}\n"
            f"Prediccion: {neural.prediction or 'no calculada'}.\n"
            f"Probabilidad de requerir riego: {f'{neural.probability * 100:.1f} %' if neural.probability is not None else 'no calculada'}.\n"
            f"Confianza de la clase predicha: {f'{neural.confidence * 100:.1f} %' if neural.confidence is not None else 'no calculada'}.\n"
            f"Supuestos: {neural.assumptions or ['ninguno']}.\n"
            f"Explicacion: {neural.explanation or 'sin resultado'}"
        )

    def clear_history(self, session_id: str) -> bool:
        return self._histories.pop(session_id, None) is not None


agent = IrrigationAgent()
