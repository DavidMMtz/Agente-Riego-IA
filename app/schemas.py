"""Esquemas de entrada y salida de la API."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Mensaje enviado por el usuario."""

    message: str = Field(
        min_length=1,
        max_length=2_000,
        description="Pregunta o mensaje para el agente de riego.",
        examples=["¿Debo regar mi cultivo de tomate si la humedad del suelo es 18 %?"],
    )
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Identificador opcional para conservar el contexto de la conversación.",
        examples=["usuario-demo"],
    )


class ChatResponse(BaseModel):
    """Respuesta producida por el agente."""

    answer: str
    session_id: str
    model: str
    sources: list[str] = Field(default_factory=list)
    rules_fired: list[str] = Field(default_factory=list)
    bayes_probability: float | None = None
    ml_prediction: str | None = None
    ml_probability: float | None = None
    ml_confidence: float | None = None
    ml_tool_used: bool = False
    ml_tool_reason: str = ""
    ml_assumptions: list[str] = Field(default_factory=list)
    reasoning: list[str] = Field(default_factory=list)
    management_logged: bool = False


class HealthResponse(BaseModel):
    """Estado básico del microservicio."""

    status: str
    service: str
    groq_configured: bool
    model: str
    rag_ready: bool
    knowledge_chunks: int
    django_logging_enabled: bool
    ml_ready: bool
    ml_model: str


class MLPredictionRequest(BaseModel):
    """Datos completos para probar la red neuronal sin llamar a Groq."""

    soil_moisture: float = Field(ge=0, le=100, examples=[22])
    temperature: float = Field(ge=-10, le=60, examples=[34])
    air_humidity: float = Field(ge=0, le=100, examples=[45])
    rain_probability: float = Field(ge=0, le=100, examples=[10])
    hours_since_irrigation: float = Field(ge=0, le=720, examples=[36])
    crop: str = Field(examples=["tomate"])
    soil: str = Field(examples=["arenoso"])


class MLPredictionResponse(BaseModel):
    """Resultado visible de la herramienta de machine learning."""

    prediction: str
    irrigation_probability: float
    confidence: float
    algorithm: str
    explanation: str


class MessageResponse(BaseModel):
    """Respuesta simple para operaciones administrativas."""

    message: str

