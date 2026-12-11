"""Evaluación experimental de búsqueda híbrida BM25 + embeddings."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Permite ejecutar el script directamente (`python fase4/ejecutar_fase4.py`) resolviendo los paquetes del proyecto
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

import numpy as np

from fase2.chunking import cargar_documentos_corpus, dividir_corpus_en_chunks
from fase2.evaluacion import (
    UMBRAL_COBERTURA_DEFAULT,
    cargar_conjunto_evaluacion,
    evaluar_recall_at_k,
)
from fase2.rag import (
    MODELO_EMBEDDINGS_DEFAULT,
    IndiceVectorialQdrant,
    obtener_modelo_embeddings,
)
from fase3.agente import CONFIG_CHUNKING_DEFAULT
from fase4.busqueda_hibrida import (
    CANDIDATOS_DEFAULT,
    RRF_C_DEFAULT,
    BusquedaHibrida,
    obtener_configuracion_por_nombre,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA_RESULTADOS_JSON = DIR_RESULTADOS / "resultados_fase4.json"
RUTA_GRAFICA_RECALL = DIR_RESULTADOS / "comparativa_hibrida_vs_vectorial.png"
RUTA_INFORME_MD = DIR_RESULTADOS / "informe_fase4.md"


def generar_grafica_comparativa(
    evaluacion_vectorial: dict,
    evaluacion_hibrida: dict,
    top_k: int,
) -> None:
    """Genera la gráfica comparativa de Recall@k entre búsqueda vectorial pura e híbrida."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Falta 'matplotlib'.") from exc

    categorias = ["Global", "Parafraseadas", "Siglas/cifras", "Multiparte"]
    claves = [None, "parafraseada", "siglas_cifras", "multiparte"]
    vectorial = []
    hibrida = []

    for clave in claves:
        if clave is None:
            vectorial.append(evaluacion_vectorial["recall_at_k"] * 100)
            hibrida.append(evaluacion_hibrida["recall_at_k"] * 100)
        else:
            vectorial.append(
                evaluacion_vectorial["por_tipo"][clave]["recall"] * 100
            )
            hibrida.append(
                evaluacion_hibrida["por_tipo"][clave]["recall"] * 100
            )

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=160)
    x = np.arange(len(categorias))
    ancho = 0.34
    barras_vectoriales = ax.bar(
        x - ancho / 2,
        vectorial,
        ancho,
        label="Vectorial",
        color="#6e7781",
    )
    barras_hibridas = ax.bar(
        x + ancho / 2,
        hibrida,
        ancho,
        label="Híbrida BM25 + RRF",
        color="#1f6feb",
    )

    for barras in (barras_vectoriales, barras_hibridas):
        for barra in barras:
            altura = barra.get_height()
            ax.annotate(
                f"{altura:.1f}%",
                xy=(barra.get_x() + barra.get_width() / 2, altura),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylim(0, 112)
    ax.set_ylabel(f"Recall@{top_k} (%)")
    ax.set_title("Fase 4: búsqueda vectorial frente a búsqueda híbrida")
    ax.set_xticks(x)
    ax.set_xticklabels(categorias)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA_RECALL)
    plt.close(fig)


def guardar_informe_markdown(
    modelo_embeddings: str,
    config_chunking: str,
    top_k: int,
    candidatos: int,
    rrf_c: int,
    evaluacion_vectorial: dict,
    evaluacion_hibrida: dict,
) -> None:
    """Genera el informe Markdown con métricas globales, por tipo y diferencias frente a vectorial."""
    def linea_tipo(tipo: str) -> str:
        """Formatea una fila de tabla comparando aciertos y Recall entre ambos sistemas."""
        vec = evaluacion_vectorial["por_tipo"].get(tipo, {})
        hib = evaluacion_hibrida["por_tipo"].get(tipo, {})
        return (
            f"| {tipo} | {vec.get('aciertos', 0)}/{vec.get('total', 0)} "
            f"({vec.get('recall', 0.0) * 100:.1f}%) | "
            f"{hib.get('aciertos', 0)}/{hib.get('total', 0)} "
            f"({hib.get('recall', 0.0) * 100:.1f}%) |"
        )

    mejora = (
        evaluacion_hibrida["recall_at_k"]
        - evaluacion_vectorial["recall_at_k"]
    ) * 100
    lineas = [
        "# Resultados Experimentales — Fase 4: Búsqueda Híbrida",
        "",
        "## 1. Configuración",
        f"- **Chunking:** `{config_chunking}`.",
        f"- **Modelo de embeddings:** `{modelo_embeddings}`.",
        f"- **Top-k final:** `{top_k}`.",
        f"- **Candidatos por motor antes de RRF:** `{candidatos}`.",
        f"- **Constante RRF:** `{rrf_c}`.",
        "- **BM25:** `rank_bm25.BM25Okapi` sobre título y texto del chunk.",
        "- **Fusión:** Reciprocal Rank Fusion (RRF).",
        "",
        "## 2. Comparativa global",
        "",
        "| Sistema | Aciertos | Recall@k |",
        "| :--- | :---: | :---: |",
        (
            f"| Vectorial | {evaluacion_vectorial['aciertos']}/"
            f"{evaluacion_vectorial['total_preguntas_dominio']} | "
            f"{evaluacion_vectorial['recall_at_k'] * 100:.1f}% |"
        ),
        (
            f"| Híbrida | {evaluacion_hibrida['aciertos']}/"
            f"{evaluacion_hibrida['total_preguntas_dominio']} | "
            f"{evaluacion_hibrida['recall_at_k'] * 100:.1f}% |"
        ),
        "",
        f"**Diferencia global:** `{mejora:+.1f}` puntos porcentuales.",
        "",
        "## 3. Comparativa por tipo",
        "",
        "| Tipo | Vectorial | Híbrida |",
        "| :--- | :---: | :---: |",
        linea_tipo("parafraseada"),
        linea_tipo("siglas_cifras"),
        linea_tipo("multiparte"),
        "",
        "## 4. Casos que cambian",
        "",
    ]

    # Diferencia simétrica por ID para detectar qué preguntas concretas cambian de resultado
    ids_vectorial = {
        d["id"]
        for d in evaluacion_vectorial["detalles"]
        if d["acierto"]
    }
    ids_hibrida = {
        d["id"]
        for d in evaluacion_hibrida["detalles"]
        if d["acierto"]
    }
    ganados = sorted(ids_hibrida - ids_vectorial)
    perdidos = sorted(ids_vectorial - ids_hibrida)
    lineas.append(
        f"- **Preguntas ganadas por la híbrida:** `{', '.join(ganados) if ganados else 'ninguna'}`."
    )
    lineas.append(
        f"- **Preguntas perdidas por la híbrida:** `{', '.join(perdidos) if perdidos else 'ninguna'}`."
    )

    RUTA_INFORME_MD.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    """Evalúa sobre el mismo índice vectorial el impacto de añadir BM25 + RRF en Recall@k."""
    parser = argparse.ArgumentParser(
        description="Compara recuperación vectorial frente a híbrida BM25 + RRF.",
    )
    parser.add_argument(
        "--config-chunking",
        default=CONFIG_CHUNKING_DEFAULT,
        help="Configuración de chunking ganadora de la Fase 2.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Número final de chunks recuperados.",
    )
    parser.add_argument(
        "--candidatos",
        type=int,
        default=CANDIDATOS_DEFAULT,
        help="Candidatos máximos recuperados por cada motor antes de RRF.",
    )
    parser.add_argument(
        "--rrf-c",
        type=int,
        default=RRF_C_DEFAULT,
        help="Constante de suavizado de Reciprocal Rank Fusion.",
    )
    parser.add_argument(
        "--modelo-embeddings",
        default=MODELO_EMBEDDINGS_DEFAULT,
    )
    parser.add_argument(
        "--umbral-cobertura",
        type=float,
        default=UMBRAL_COBERTURA_DEFAULT,
    )
    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k debe ser al menos 1.")
    if args.candidatos < args.top_k:
        raise ValueError("--candidatos debe ser mayor o igual que --top-k.")

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    preguntas = cargar_conjunto_evaluacion()
    cfg = obtener_configuracion_por_nombre(args.config_chunking)
    documentos = cargar_documentos_corpus()
    chunks = dividir_corpus_en_chunks(documentos, cfg)

    print(f"Cargando modelo de embeddings '{args.modelo_embeddings}'...")
    inicio = time.perf_counter()
    modelo_embeddings = obtener_modelo_embeddings(args.modelo_embeddings)
    print(f"Modelo listo en {time.perf_counter() - inicio:.2f}s.")

    # Ambos motores comparten exactamente los mismos chunks e índice Qdrant para aislar el efecto de BM25 + RRF
    indice_vectorial = IndiceVectorialQdrant(
        modelo_embeddings=modelo_embeddings,
        nombre_coleccion="uah_fase4_vectorial",
    )
    indice_vectorial.indexar_chunks(chunks, mostrar_progreso=False)
    busqueda_hibrida = BusquedaHibrida(
        indice_vectorial=indice_vectorial,
        chunks=chunks,
        rrf_c=args.rrf_c,
        candidatos=args.candidatos,
    )

    print("Evaluando búsqueda vectorial...")
    ev_vectorial = evaluar_recall_at_k(
        funcion_busqueda=indice_vectorial.buscar,
        preguntas=preguntas,
        top_k=args.top_k,
        umbral_cobertura=args.umbral_cobertura,
    )
    print("Evaluando búsqueda híbrida...")
    ev_hibrida = evaluar_recall_at_k(
        funcion_busqueda=busqueda_hibrida.buscar,
        preguntas=preguntas,
        top_k=args.top_k,
        umbral_cobertura=args.umbral_cobertura,
    )

    print(
        f"Vectorial: {ev_vectorial['aciertos']}/{ev_vectorial['total_preguntas_dominio']} "
        f"({ev_vectorial['recall_at_k'] * 100:.1f}%)"
    )
    print(
        f"Híbrida:   {ev_hibrida['aciertos']}/{ev_hibrida['total_preguntas_dominio']} "
        f"({ev_hibrida['recall_at_k'] * 100:.1f}%)"
    )

    generar_grafica_comparativa(
        ev_vectorial,
        ev_hibrida,
        top_k=args.top_k,
    )
    guardar_informe_markdown(
        modelo_embeddings=args.modelo_embeddings,
        config_chunking=args.config_chunking,
        top_k=args.top_k,
        candidatos=args.candidatos,
        rrf_c=args.rrf_c,
        evaluacion_vectorial=ev_vectorial,
        evaluacion_hibrida=ev_hibrida,
    )

    resultado = {
        "modelo_embeddings": args.modelo_embeddings,
        "config_chunking": args.config_chunking,
        "top_k": args.top_k,
        "candidatos": args.candidatos,
        "rrf_c": args.rrf_c,
        "umbral_cobertura": args.umbral_cobertura,
        "num_chunks": len(chunks),
        "vectorial": ev_vectorial,
        "hibrida": ev_hibrida,
    }
    RUTA_RESULTADOS_JSON.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Resultados JSON: {RUTA_RESULTADOS_JSON}")
    print(f"Informe: {RUTA_INFORME_MD}")
    print(f"Gráfica: {RUTA_GRAFICA_RECALL}")


if __name__ == "__main__":
    main()
