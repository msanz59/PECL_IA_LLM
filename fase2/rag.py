"""Indexación vectorial en Qdrant, función de búsqueda semántica y RAG directo con Groq."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from fase2.chunking import Chunk

load_dotenv()

MODELO_EMBEDDINGS_DEFAULT = "jinaai/jina-embeddings-v5-text-nano"
MODELO_LLM_GROQ_DEFAULT = "qwen/qwen3.8-27b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

SYSTEM_PROMPT_RAG_DIRECTO = (
    "Eres un asistente académico especializado en la normativa de Estudios de Máster "
    "Universitario de la Universidad de Alcalá (UAH).\n"
    "Responde a la pregunta del usuario basándote exclusivamente en los fragmentos "
    "normativos proporcionados en el contexto.\n"
    "- Si el contexto contiene la respuesta, sé claro, preciso e indica los plazos, "
    "requisitos o porcentajes exactos que figuren en la normativa, mencionando el "
    "documento del que procede.\n"
    "- Si los fragmentos proporcionados no contienen información suficiente para "
    "responder a la pregunta o la consulta es ajena a dicha normativa, indícalo "
    "explícitamente sin inventar ni suponer datos externos."
)

_CACHE_MODELOS_EMBEDDING: dict[str, "ModeloEmbeddings"] = {}


class ModeloEmbeddings:
    """Envoltorio sobre SentenceTransformer adaptado al modelo de retrieval de Jina."""

    def __init__(self, nombre_modelo: str = MODELO_EMBEDDINGS_DEFAULT) -> None:
        """Carga el modelo de embeddings en modo retrieval y calcula su dimensión de salida."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'sentence-transformers'. Instálalo con: python -m pip install -r requirements.txt"
            ) from exc

        self.nombre_modelo = nombre_modelo
        kwargs_extra: dict = {"trust_remote_code": True}
        # Jina v5 usa adaptadores por tarea; se fuerza "retrieval" para indexación y búsqueda
        if "jina-embeddings-v5" in nombre_modelo and not nombre_modelo.endswith("-retrieval"):
            kwargs_extra["model_kwargs"] = {"default_task": "retrieval"}

        self.modelo = SentenceTransformer(nombre_modelo, **kwargs_extra)
        prueba = self.codificar_consulta("prueba")
        self.dimension = int(len(prueba))

    def codificar_documentos(
        self,
        textos: list[str],
        batch_size: int = 16,
        mostrar_progreso: bool = False,
    ) -> np.ndarray:
        """Genera embeddings para pasajes usando el prompt específico de documento cuando existe."""
        try:
            vecs = self.modelo.encode(
                textos,
                prompt_name="document",
                batch_size=batch_size,
                show_progress_bar=mostrar_progreso,
            )
        except (TypeError, ValueError, KeyError):
            vecs = self.modelo.encode(
                textos,
                batch_size=batch_size,
                show_progress_bar=mostrar_progreso,
            )
        return np.asarray(vecs, dtype=np.float32)

    def codificar_consulta(self, consulta: str) -> np.ndarray:
        """Genera el embedding asimétrico de una pregunta usando el prompt de consulta."""
        try:
            vec = self.modelo.encode([consulta], prompt_name="query")[0]
        except (TypeError, ValueError, KeyError):
            vec = self.modelo.encode([consulta])[0]
        return np.asarray(vec, dtype=np.float32)


def obtener_modelo_embeddings(
    nombre_modelo: str = MODELO_EMBEDDINGS_DEFAULT,
) -> ModeloEmbeddings:
    """Reutiliza la instancia en memoria para no recargar pesos al comparar configuraciones."""
    if nombre_modelo not in _CACHE_MODELOS_EMBEDDING:
        print("NO HAY MODELO EMBEDDING")
        _CACHE_MODELOS_EMBEDDING[nombre_modelo] = ModeloEmbeddings(nombre_modelo)
    return _CACHE_MODELOS_EMBEDDING[nombre_modelo]


class IndiceVectorialQdrant:
    """Almacena los chunks del corpus en Qdrant y expone la búsqueda top-k por similitud coseno."""

    def __init__(
        self,
        modelo_embeddings: ModeloEmbeddings,
        nombre_coleccion: str = "normativa_master_uah",
        ruta_persistencia: str | Path | None = None,
    ) -> None:
        """Inicializa el cliente Qdrant en memoria o en disco y vincula el modelo de embeddings."""
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'qdrant-client'. Instálalo con: python -m pip install qdrant-client"
            ) from exc

        self.modelo_embeddings = modelo_embeddings
        self.nombre_coleccion = nombre_coleccion
        self.chunks: list[Chunk] = []

        if ruta_persistencia is None:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=str(ruta_persistencia))

    def indexar_chunks(
        self,
        chunks: list[Chunk],
        mostrar_progreso: bool = False,
    ) -> None:
        """Crea la colección en Qdrant con distancia coseno e inserta todos los chunks por lotes."""
        from qdrant_client.models import Distance, PointStruct, VectorParams

        self.chunks = list(chunks)
        if self.client.collection_exists(self.nombre_coleccion):
            self.client.delete_collection(self.nombre_coleccion)

        self.client.create_collection(
            collection_name=self.nombre_coleccion,
            vectors_config=VectorParams(
                size=self.modelo_embeddings.dimension,
                distance=Distance.COSINE,
            ),
        )

        # Incluimos el título de la normativa al generar el embedding para desambiguar artículos
        textos_para_embed = [
            f"{c.titulo_documento}\n{c.texto}" for c in self.chunks
        ]
        vectores = self.modelo_embeddings.codificar_documentos(
            textos_para_embed,
            mostrar_progreso=mostrar_progreso,
        )

        puntos = [
            PointStruct(
                id=c.chunk_id,
                vector=vec.tolist(),
                payload={
                    "chunk_id": c.chunk_id,
                    "texto": c.texto,
                    "documento": c.documento,
                    "titulo_documento": c.titulo_documento,
                    "fuente": c.fuente,
                    "indice_en_documento": c.indice_en_documento,
                },
            )
            for c, vec in zip(self.chunks, vectores)
        ]

        # Inserción en lotes de 128 puntos para evitar peticiones demasiado grandes a Qdrant
        tam_lote = 128
        for inicio in range(0, len(puntos), tam_lote):
            self.client.upsert(
                collection_name=self.nombre_coleccion,
                points=puntos[inicio : inicio + tam_lote],
            )

    def buscar(self, consulta: str, top_k: int = 5) -> list[dict]:
        """Devuelve los `top_k` chunks más relevantes ordenados por similitud coseno."""
        vec_query = self.modelo_embeddings.codificar_consulta(consulta)
        respuesta = self.client.query_points(
            collection_name=self.nombre_coleccion,
            query=vec_query.tolist(),
            limit=top_k,
            with_payload=True,
        )

        resultados: list[dict] = []
        for rank, punto in enumerate(respuesta.points, start=1):
            payload = punto.payload or {}
            resultados.append(
                {
                    "posicion": rank,
                    "score": float(punto.score),
                    "chunk_id": int(payload["chunk_id"]),
                    "documento": str(payload["documento"]),
                    "titulo_documento": str(payload["titulo_documento"]),
                    "fuente": str(payload.get("fuente", "")),
                    "indice_en_documento": int(payload["indice_en_documento"]),
                    "texto": str(payload["texto"]),
                }
            )
        return resultados


def limpiar_bloques_think(texto: str | None) -> str:
    """Elimina posibles bloques `<think>...</think>` si el modelo emite traza interna."""
    if not texto:
        return ""
    # re.DOTALL permite capturar razonamientos que abarcan varias líneas
    sin_think = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL)
    return sin_think.strip()


def construir_contexto_prompt(chunks_recuperados: list[dict]) -> str:
    """Formatea los chunks recuperados enumerando cada fragmento y su documento de origen."""
    bloques: list[str] = []
    for idx, c in enumerate(chunks_recuperados, start=1):
        bloques.append(
            f"[Fragmento {idx} | Documento: {c['titulo_documento']}]\n{c['texto']}"
        )
    return "\n\n---\n\n".join(bloques)


def crear_cliente_groq(api_key: str | None = None):
    """Construye el cliente compatible con OpenAI apuntando a Groq usando `GROQ_API_KEY`."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'openai'. Instálalo con: python -m pip install openai"
        ) from exc

    clave = api_key or os.environ.get("GROQ_API_KEY", "").strip()
    if not clave:
        raise RuntimeError(
            "No se encontró la variable de entorno GROQ_API_KEY. "
            "Defínela en tu entorno o en un archivo .env en la raíz del proyecto."
        )
    return OpenAI(base_url=GROQ_BASE_URL, api_key=clave)


class AsistenteRAGDirecto:
    """Pipeline RAG directo: recupera siempre top-k chunks e invoca al LLM con ese contexto."""

    def __init__(
        self,
        indice: IndiceVectorialQdrant,
        modelo_llm: str = MODELO_LLM_GROQ_DEFAULT,
        top_k: int = 5,
        temperatura: float = 0.1,
        api_key: str | None = None,
    ) -> None:
        """Guarda el índice vectorial, los parámetros de generación y el cliente de Groq."""
        self.indice = indice
        self.modelo_llm = modelo_llm
        self.top_k = top_k
        self.temperatura = temperatura
        self.client = crear_cliente_groq(api_key=api_key)

    def responder(self, pregunta: str, top_k: int | None = None) -> dict:
        """Recupera siempre los `top_k` fragmentos más cercanos y solicita la respuesta al LLM."""
        k = top_k if top_k is not None else self.top_k
        chunks = self.indice.buscar(pregunta, top_k=k)
        contexto = construir_contexto_prompt(chunks)

        mensaje_usuario = (
            f"Fragmentos recuperados de la normativa:\n\n{contexto}\n\n"
            f"Pregunta del usuario: {pregunta}"
        )

        # Reintentos progresivos ante límites de tasa (HTTP 429) de la API gratuita de Groq
        completion = None
        for intento in range(5):
            try:
                completion = self.client.chat.completions.create(
                    model=self.modelo_llm,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT_RAG_DIRECTO},
                        {"role": "user", "content": mensaje_usuario},
                    ],
                    temperature=self.temperatura,
                )
                break
            except Exception as exc:
                es_rate_limit = "429" in str(exc) or exc.__class__.__name__ == "RateLimitError"
                if es_rate_limit and intento < 4:
                    espera = 6 * (intento + 1)
                    print(f"  [Groq 429 - límite de tasa] Esperando {espera}s antes de reintentar...")
                    time.sleep(espera)
                else:
                    raise

        assert completion is not None
        contenido = limpiar_bloques_think(completion.choices[0].message.content)
        uso = completion.usage

        return {
            "pregunta": pregunta,
            "respuesta": contenido,
            "chunks_recuperados": chunks,
            "tokens_entrada": getattr(uso, "prompt_tokens", None),
            "tokens_salida": getattr(uso, "completion_tokens", None),
        }
