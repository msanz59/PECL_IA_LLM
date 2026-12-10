"""Búsqueda híbrida BM25 + embeddings con Reciprocal Rank Fusion."""

from __future__ import annotations

import re
import numpy as np

from fase2.chunking import (
    CONFIGURACIONES_CHUNKING,
    Chunk,
    ConfiguracionChunking,
    cargar_documentos_corpus,
    dividir_corpus_en_chunks,
)
from fase2.rag import (
    MODELO_EMBEDDINGS_DEFAULT,
    IndiceVectorialQdrant,
    obtener_modelo_embeddings,
)

RRF_C_DEFAULT = 60
CANDIDATOS_DEFAULT = 20


def tokenizar_texto(texto: str) -> list[str]:
    """Convierte texto español en términos alfanuméricos normalizados."""
    # Separa bloques numéricos y palabras Unicode en minúsculas para alimentar BM25
    return re.findall(r"[0-9]+|[\w]+", texto.lower(), flags=re.UNICODE)


class BusquedaHibrida:
    """Fusiona rankings léxico y semántico mediante Reciprocal Rank Fusion."""

    def __init__(
        self,
        indice_vectorial: IndiceVectorialQdrant,
        chunks: list[Chunk],
        rrf_c: int = RRF_C_DEFAULT,
        candidatos: int = CANDIDATOS_DEFAULT,
    ) -> None:
        """Indexa los chunks con BM25Okapi junto al índice vectorial para combinar ambos rankings."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError(
                "Falta 'rank-bm25'. Instálalo con: python -m pip install rank-bm25"
            ) from exc

        self.indice_vectorial = indice_vectorial
        self.chunks = list(chunks)
        self.rrf_c = rrf_c
        self.candidatos = candidatos
        # Incluye el título del documento en BM25 igual que en Qdrant para desambiguar términos entre reglamentos
        textos_bm25 = [
            f"{c.titulo_documento}\n{c.texto}" for c in self.chunks
        ]
        tokens_bm25 = [tokenizar_texto(texto) for texto in textos_bm25]
        self.bm25 = BM25Okapi(tokens_bm25)
        self.chunk_por_id = {c.chunk_id: c for c in self.chunks}

    def buscar(self, consulta: str, top_k: int = 5) -> list[dict]:
        """Recupera candidatos por similitud vectorial y BM25, los fusiona con RRF y devuelve el top-k."""
        # Recupera una lista ampliada de candidatos en cada motor antes de fusionar posiciones
        candidatos = max(top_k, self.candidatos)
        resultados_vectoriales = self.indice_vectorial.buscar(
            consulta,
            top_k=candidatos,
        )

        tokens_consulta = tokenizar_texto(consulta)
        puntuaciones_bm25 = np.asarray(
            self.bm25.get_scores(tokens_consulta),
            dtype=np.float64,
        )
        ids_orden_bm25 = np.argsort(-puntuaciones_bm25)
        # Descarta chunks sin coincidencia léxica efectiva para no introducir ruido en la fusión
        ids_orden_bm25 = [
            int(self.chunks[idx].chunk_id)
            for idx in ids_orden_bm25[:candidatos]
            if abs(puntuaciones_bm25[idx]) > 1e-12
        ]

        rrf: dict[int, float] = {}
        score_vectorial: dict[int, float] = {}
        score_bm25: dict[int, float] = {}
        ranking_vectorial: dict[int, int] = {}

        # Reciprocal Rank Fusion suma 1 / (c + rango) para combinar escalas distintas sin normalizar scores
        for rank, resultado in enumerate(resultados_vectoriales, start=1):
            cid = int(resultado["chunk_id"])
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.rrf_c + rank)
            score_vectorial[cid] = float(resultado["score"])
            ranking_vectorial[cid] = rank

        bm25_por_id = {
            int(chunk.chunk_id): float(puntuaciones_bm25[idx])
            for idx, chunk in enumerate(self.chunks)
        }
        for rank, cid in enumerate(ids_orden_bm25, start=1):
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.rrf_c + rank)
            score_bm25[cid] = bm25_por_id[cid]

        ids_fusionados = sorted(rrf, key=lambda cid: rrf[cid], reverse=True)
        resultados: list[dict] = []
        # Conserva tanto la puntuación RRF final como las puntuaciones y posiciones originales de cada motor
        for rank, cid in enumerate(ids_fusionados[:top_k], start=1):
            chunk = self.chunk_por_id[cid]
            vector_position = ranking_vectorial.get(cid)
            resultados.append(
                {
                    "posicion": rank,
                    "score": float(rrf[cid]),
                    "chunk_id": cid,
                    "documento": chunk.documento,
                    "titulo_documento": chunk.titulo_documento,
                    "fuente": chunk.fuente,
                    "indice_en_documento": chunk.indice_en_documento,
                    "texto": chunk.texto,
                    "score_rrf": float(rrf[cid]),
                    "score_vectorial": score_vectorial.get(cid),
                    "score_bm25": score_bm25.get(cid),
                    "ranking_vectorial": vector_position,
                    "ranking_bm25": (
                        ids_orden_bm25.index(cid) + 1
                        if cid in ids_orden_bm25
                        else None
                    ),
                }
            )
        return resultados


def obtener_configuracion_por_nombre(nombre: str) -> ConfiguracionChunking:
    """Devuelve la configuración de chunking solicitada a partir de su nombre identificador."""
    for cfg in CONFIGURACIONES_CHUNKING:
        if cfg.nombre == nombre:
            return cfg
    raise ValueError(f"No se encontró la configuración de chunking '{nombre}'.")


def construir_busqueda_hibrida(
    nombre_config: str = "recursivo_1000_200",
    nombre_modelo_embeddings: str = MODELO_EMBEDDINGS_DEFAULT,
    rrf_c: int = RRF_C_DEFAULT,
    candidatos: int = CANDIDATOS_DEFAULT,
) -> tuple[IndiceVectorialQdrant, BusquedaHibrida]:
    """Carga el corpus, lo divide en chunks y devuelve el índice Qdrant junto al buscador híbrido."""
    cfg = obtener_configuracion_por_nombre(nombre_config)
    documentos = cargar_documentos_corpus()
    chunks = dividir_corpus_en_chunks(documentos, cfg)
    modelo_emb = obtener_modelo_embeddings(nombre_modelo_embeddings)
    indice = IndiceVectorialQdrant(
        modelo_embeddings=modelo_emb,
        nombre_coleccion=f"uah_hibrida_{cfg.nombre}",
    )
    indice.indexar_chunks(chunks, mostrar_progreso=False)
    busqueda = BusquedaHibrida(
        indice_vectorial=indice,
        chunks=chunks,
        rrf_c=rrf_c,
        candidatos=candidatos,
    )
    return indice, busqueda
