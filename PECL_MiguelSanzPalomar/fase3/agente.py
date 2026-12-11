"""Agente conversacional con búsqueda RAG invocada mediante function calling."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from openai import BadRequestError

from fase2.chunking import (
    CONFIGURACIONES_CHUNKING,
    ConfiguracionChunking,
    cargar_documentos_corpus,
    dividir_corpus_en_chunks,
)
from fase2.rag import (
    MODELO_EMBEDDINGS_DEFAULT,
    MODELO_LLM_GROQ_DEFAULT,
    IndiceVectorialQdrant,
    crear_cliente_groq,
    limpiar_bloques_think,
    obtener_modelo_embeddings,
)

NOMBRE_HERRAMIENTA_BUSQUEDA = "buscar_master_uah"
CONFIG_CHUNKING_DEFAULT = "recursivo_1000_200"


ESQUEMA_HERRAMIENTAS = [
    {
        "type": "function",
        "function": {
            "name": NOMBRE_HERRAMIENTA_BUSQUEDA,
            "description": (
                "Busca fragmentos oficiales en el corpus de normativa académica de Estudios "
                "de Máster Universitario de la Universidad de Alcalá (UAH): acceso, "
                "preinscripción, reserva de plaza, matrícula, permanencia, anulación, "
                "becas/exenciones/bonificaciones, reconocimiento y transferencia de créditos, "
                "evaluación continua y final, revisión y reclamación de notas, prácticas "
                "académicas externas (PAE), Trabajo Fin de Máster (TFM), repositorio e-BUAH, "
                "simultaneidad de másteres, premios extraordinarios y extinción de planes. "
                "Invócala cuando necesites consultar reglas, requisitos, plazos, importes o "
                "procedimientos académicos de la UAH. No la invoques para saludos ni para "
                "preguntas generales de programación, ciencia o cultura ajenas a la UAH."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": (
                            "Consulta de búsqueda autocontenida en español para el buscador "
                            "semántico de normativa. Incluye palabras clave normativas, siglas "
                            "(TFM, PAE, ECTS, e-BUAH, DEPORDES...) o conceptos precisos. "
                            "Si el usuario hace una pregunta de seguimiento con pronombres "
                            "('¿y qué más dice sobre eso?', '¿y fuera de plazo?'), sustituye "
                            "las referencias implícitas por el tema completo del contexto previo. "
                            "Si la pregunta combina dos trámites o apartados distintos, haz "
                            "llamadas separadas con una consulta específica para cada parte."
                        ),
                    }
                },
                "required": ["consulta"],
            },
        },
    }
]

SYSTEM_PROMPT_AGENTE = (
    "Eres un asistente experto en la normativa académica de Estudios de Máster Universitario "
    "de la Universidad de Alcalá (UAH), capaz también de mantener una conversación natural "
    "y responder directamente a cuestiones generales que no requieran consultar dicha normativa.\n\n"
    "Pautas de actuación:\n"
    "1. Si la pregunta trata sobre normativa, trámites, plazos, tasas, créditos, evaluación, "
    "prácticas o TFM en la UAH, utiliza la herramienta `buscar_master_uah` antes de "
    "responder para basarte exclusivamente en los textos oficiales recuperados.\n"
    "2. Si una consulta sobre la UAH tiene varias partes diferenciadas (por ejemplo, dos "
    "trámites distintos o requisitos y normas de formato), realiza búsquedas separadas y "
    "focalizadas para asegurarte de recuperar todos los artículos necesarios.\n"
    "3. Si tras buscar en la normativa de Máster de la UAH compruebas que el tema consultado "
    "no aparece en los documentos (por ejemplo, Doctorado/tesis doctoral, notas de corte EvAU "
    "de Grado o precios de cafeterías/residencias), indícalo con claridad sin inventar datos.\n"
    "4. Si la pregunta es de cultura general, programación, matemáticas o conversación general "
    "ajena a la normativa de la UAH, responde directamente sin llamar a la herramienta.\n"
    "5. En preguntas de seguimiento ('¿y en qué plazo?', '¿y qué más dice sobre eso?'), ten "
    "en cuenta el historial de la conversación para formular una consulta de búsqueda completa "
    "y autocontenida."
)


@dataclass
class RegistroBusquedaTool:
    """Traza de una invocación individual a la herramienta de búsqueda dentro de un turno."""
    iteracion: int
    consulta: str
    chunks: list[dict]


@dataclass
class ResultadoTurnoAgente:
    """Resumen completo de un turno del agente: respuesta, uso de herramientas y consumo de tokens."""
    pregunta_usuario: str
    respuesta: str
    uso_herramienta: bool
    num_busquedas: int
    consultas_formuladas: list[str]
    busquedas: list[RegistroBusquedaTool] = field(default_factory=list)
    iteraciones: int = 1
    tokens_entrada_total: int = 0
    tokens_salida_total: int = 0


def obtener_configuracion_por_nombre(nombre: str = CONFIG_CHUNKING_DEFAULT) -> ConfiguracionChunking:
    """Busca por nombre una de las configuraciones de chunking definidas en la Fase 2."""
    for cfg in CONFIGURACIONES_CHUNKING:
        if cfg.nombre == nombre:
            return cfg
    raise ValueError(f"No se encontró la configuración de chunking '{nombre}'.")


def construir_indice_por_defecto(
    nombre_config: str = CONFIG_CHUNKING_DEFAULT,
    nombre_modelo_embeddings: str = MODELO_EMBEDDINGS_DEFAULT,
) -> IndiceVectorialQdrant:
    """Construye e indexa en Qdrant la configuración ganadora de la Fase 2."""
    cfg = obtener_configuracion_por_nombre(nombre_config)
    documentos = cargar_documentos_corpus()
    chunks = dividir_corpus_en_chunks(documentos, cfg)
    modelo_emb = obtener_modelo_embeddings(nombre_modelo_embeddings)
    indice = IndiceVectorialQdrant(
        modelo_embeddings=modelo_emb,
        nombre_coleccion=f"agente_uah_{cfg.nombre}",
    )
    indice.indexar_chunks(chunks, mostrar_progreso=False)
    return indice


def construir_busqueda_hibrida_por_defecto(
    nombre_config: str = CONFIG_CHUNKING_DEFAULT,
    nombre_modelo_embeddings: str = MODELO_EMBEDDINGS_DEFAULT,
):
    """Construye la búsqueda híbrida que combina BM25 y embeddings."""
    from fase4.busqueda_hibrida import construir_busqueda_hibrida

    _, busqueda = construir_busqueda_hibrida(
        nombre_config=nombre_config,
        nombre_modelo_embeddings=nombre_modelo_embeddings,
    )
    return busqueda


def formatear_resultado_herramienta(consulta: str, chunks: list[dict]) -> str:
    """Serializa los chunks recuperados en un formato compacto y legible para el LLM."""
    elementos = [
        {
            "fragmento": c["posicion"],
            "documento": c["titulo_documento"],
            "score": round(c["score"], 3),
            "texto": c["texto"],
        }
        for c in chunks
    ]
    return json.dumps(
        {"consulta_ejecutada": consulta, "resultados": elementos},
        ensure_ascii=False,
    )


class AgenteRAG:
    """
    Agente basado en LLM que mantiene historial multiturno y decide autónomamente
    cuándo y con qué consulta invocar la herramienta de búsqueda sobre el corpus UAH.
    """

    def __init__(
        self,
        funcion_busqueda: Callable[[str, int], list[dict]],
        modelo_llm: str = MODELO_LLM_GROQ_DEFAULT,
        top_k: int = 5,
        max_iteraciones: int = 4,
        temperatura: float = 0.1,
        api_key: str | None = None,
        cliente_llm=None,
    ) -> None:
        """Inicializa el agente inyectando cualquier motor de búsqueda `(consulta, top_k)` y el historial."""
        # Aceptar un callable desacopla el agente del índice concreto (vectorial o híbrido)
        self.funcion_busqueda = funcion_busqueda
        self.modelo_llm = modelo_llm
        self.top_k = top_k
        self.max_iteraciones = max_iteraciones
        self.temperatura = temperatura
        self.client = cliente_llm if cliente_llm is not None else crear_cliente_groq(api_key=api_key)
        self.historial: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT_AGENTE}
        ]

    def reiniciar_conversacion(self) -> None:
        """Limpia los turnos previos dejando únicamente el mensaje de sistema inicial."""
        self.historial = [{"role": "system", "content": SYSTEM_PROMPT_AGENTE}]

    def _llamar_llm(self, mensajes: list[dict], permitir_tools: bool = True):
        """Envía el historial a Groq con `tool_choice='auto'` y reintenta fallos transitorios de API o tool calling."""
        kwargs: dict = {
            "model": self.modelo_llm,
            "messages": mensajes,
            "temperature": self.temperatura,
        }
        if permitir_tools:
            kwargs["tools"] = ESQUEMA_HERRAMIENTAS
            kwargs["tool_choice"] = "auto"

        for intento in range(5):
            try:
                return self.client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                texto_err = str(exc).lower()
                es_tool_invalida = "tool call validation failed" in texto_err
                # Si el modelo genera un nombre o esquema de herramienta inválido, se fuerza temperatura 0 y la tool declarada
                if permitir_tools and es_tool_invalida and intento < 2:
                    kwargs["temperature"] = 0.0
                    kwargs["tool_choice"] = {
                        "type": "function",
                        "function": {"name": NOMBRE_HERRAMIENTA_BUSQUEDA},
                    }
                    print(
                        "  [Groq 400] Reintentando con la herramienta "
                        f"`{NOMBRE_HERRAMIENTA_BUSQUEDA}` forzada..."
                    )
                    time.sleep(1)
                    continue
                raise
            except Exception as exc:
                texto_err = str(exc)
                es_rate_limit = "429" in texto_err or exc.__class__.__name__ == "RateLimitError"
                es_tool_fallida = "tool_use_failed" in texto_err
                if es_rate_limit and intento < 4:
                    espera = 6 * (intento + 1)
                    print(f"  [Groq 429 - límite de tasa] Esperando {espera}s...")
                    time.sleep(espera)
                    continue
                if es_tool_fallida and intento < 2:
                    kwargs["temperature"] = 0.0
                    time.sleep(1)
                    continue
                raise

        raise RuntimeError("No se pudo completar la llamada al modelo en Groq.")

    def conversar(self, mensaje_usuario: str) -> ResultadoTurnoAgente:
        """Procesa un turno del usuario actualizando el historial de la conversación."""
        self.historial.append({"role": "user", "content": mensaje_usuario})

        busquedas_turno: list[RegistroBusquedaTool] = []
        tokens_in = 0
        tokens_out = 0
        respuesta_final = ""
        iteraciones_usadas = 0

        for paso in range(1, self.max_iteraciones + 1):
            iteraciones_usadas = paso
            # En la última iteración permitida se desactivan las tools para obligar al modelo a redactar respuesta
            usar_tools = paso < self.max_iteraciones
            completion = self._llamar_llm(self.historial, permitir_tools=usar_tools)

            if completion.usage is not None:
                tokens_in += getattr(completion.usage, "prompt_tokens", 0) or 0
                tokens_out += getattr(completion.usage, "completion_tokens", 0) or 0

            msg = completion.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                respuesta_final = limpiar_bloques_think(msg.content)
                self.historial.append(
                    {"role": "assistant", "content": respuesta_final}
                )
                break

            # Se guarda la llamada `tool_calls` del asistente para respetar el protocolo de OpenAI/Groq
            llamadas_serializadas = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
            self.historial.append(
                {
                    "role": "assistant",
                    "content": limpiar_bloques_think(msg.content) or "",
                    "tool_calls": llamadas_serializadas,
                }
            )

            for tc in tool_calls:
                nombre_fn = tc.function.name
                try:
                    argumentos = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    argumentos = {}

                if nombre_fn == NOMBRE_HERRAMIENTA_BUSQUEDA:
                    consulta = str(argumentos.get("consulta", "")).strip() or mensaje_usuario
                    chunks = self.funcion_busqueda(consulta, self.top_k)
                    busquedas_turno.append(
                        RegistroBusquedaTool(
                            iteracion=paso,
                            consulta=consulta,
                            chunks=chunks,
                        )
                    )
                    salida_tool = formatear_resultado_herramienta(consulta, chunks)
                else:
                    salida_tool = json.dumps(
                        {"error": f"Herramienta desconocida: {nombre_fn}"},
                        ensure_ascii=False,
                    )

                # Cada respuesta `role="tool"` se enlaza mediante `tool_call_id` con la petición correspondiente
                self.historial.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": salida_tool,
                    }
                )
        else:
            # Si agotó iteraciones con tool_calls, forzar síntesis final sin herramientas
            completion = self._llamar_llm(self.historial, permitir_tools=False)
            if completion.usage is not None:
                tokens_in += getattr(completion.usage, "prompt_tokens", 0) or 0
                tokens_out += getattr(completion.usage, "completion_tokens", 0) or 0
            respuesta_final = limpiar_bloques_think(completion.choices[0].message.content)
            self.historial.append({"role": "assistant", "content": respuesta_final})

        consultas = [b.consulta for b in busquedas_turno]
        return ResultadoTurnoAgente(
            pregunta_usuario=mensaje_usuario,
            respuesta=respuesta_final,
            uso_herramienta=len(busquedas_turno) > 0,
            num_busquedas=len(busquedas_turno),
            consultas_formuladas=consultas,
            busquedas=busquedas_turno,
            iteraciones=iteraciones_usadas,
            tokens_entrada_total=tokens_in,
            tokens_salida_total=tokens_out,
        )

    def responder_aislado(self, pregunta: str) -> ResultadoTurnoAgente:
        """Evalúa una pregunta individual reiniciando antes el historial conversacional."""
        self.reiniciar_conversacion()
        return self.conversar(pregunta)
