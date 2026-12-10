"""Comparativa experimental de estrategias de chunking (Recall@k) y ejecución del RAG directo."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from fase2.chunking import (
    CONFIGURACIONES_CHUNKING,
    Chunk,
    ConfiguracionChunking,
    cargar_documentos_corpus,
    dividir_corpus_en_chunks,
)
from fase2.evaluacion import (
    UMBRAL_COBERTURA_DEFAULT,
    cargar_conjunto_evaluacion,
    evaluar_recall_at_k,
)
from fase2.rag import (
    MODELO_EMBEDDINGS_DEFAULT,
    MODELO_LLM_GROQ_DEFAULT,
    AsistenteRAGDirecto,
    IndiceVectorialQdrant,
    obtener_modelo_embeddings,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA_GRAFICA_RECALL = DIR_RESULTADOS / "comparativa_chunking_recall.png"
RUTA_RESULTADOS_JSON = DIR_RESULTADOS / "resultados_fase2.json"
RUTA_RESPUESTAS_RAG_JSON = DIR_RESULTADOS / "respuestas_rag_directo.json"
RUTA_INFORME_MD = DIR_RESULTADOS / "informe_fase2.md"

DOC_EJEMPLO_CHUNKS = "reglamento_de_trabajo_de_fin_de_master_universitario_tfm_de_la_ua.txt"


def resumir_estadisticas_chunks(chunks: list[Chunk]) -> dict:
    """Calcula el recuento y longitudes de los chunks y extrae dos ejemplos del reglamento TFM."""
    longitudes = [len(c.texto) for c in chunks]
    ejemplos_doc = [
        c.texto for c in chunks if c.documento == DOC_EJEMPLO_CHUNKS
    ][:2]
    return {
        "num_chunks": len(chunks),
        "longitud_media": round(float(np.mean(longitudes)), 1) if longitudes else 0.0,
        "longitud_min": int(min(longitudes)) if longitudes else 0,
        "longitud_max": int(max(longitudes)) if longitudes else 0,
        "ejemplos_tfm": ejemplos_doc,
    }


def seleccionar_mejor_configuracion(resultados_configs: list[dict]) -> dict:
    """
    Prioriza mayor Recall@k global; en caso de empate prioriza estrategia recursiva
    y menor número total de chunks para reducir redundancia en el índice.
    """
    return max(
        resultados_configs,
        key=lambda r: (
            r["evaluacion"]["recall_at_k"],
            1 if r["config"]["estrategia"] == "recursivo" else 0,
            -r["estadisticas_chunks"]["num_chunks"],
        ),
    )


def generar_grafica_comparativa(resultados_configs: list[dict], top_k: int) -> None:
    """Genera el gráfico de barras con el Recall@k global y desglosado por tipo para cada chunking."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'matplotlib'. Instálalo con: python -m pip install matplotlib"
        ) from exc

    nombres = [r["config"]["nombre"] for r in resultados_configs]
    recall_global = [r["evaluacion"]["recall_at_k"] * 100 for r in resultados_configs]
    recall_paraf = [
        r["evaluacion"]["por_tipo"].get("parafraseada", {}).get("recall", 0.0) * 100
        for r in resultados_configs
    ]
    recall_siglas = [
        r["evaluacion"]["por_tipo"].get("siglas_cifras", {}).get("recall", 0.0) * 100
        for r in resultados_configs
    ]
    recall_multi = [
        r["evaluacion"]["por_tipo"].get("multiparte", {}).get("recall", 0.0) * 100
        for r in resultados_configs
    ]

    x = np.arange(len(nombres))
    ancho = 0.20

    fig, ax = plt.subplots(figsize=(10.0, 5.5), dpi=160)
    barras_global = ax.bar(
        x - 1.5 * ancho, recall_global, ancho, label=f"Global (Recall@{top_k})", color="#1f6feb"
    )
    ax.bar(x - 0.5 * ancho, recall_paraf, ancho, label="Parafraseadas", color="#2ea043")
    ax.bar(x + 0.5 * ancho, recall_siglas, ancho, label="Siglas y cifras", color="#d29922")
    ax.bar(x + 1.5 * ancho, recall_multi, ancho, label="Multiparte (2 fragmentos)", color="#cf222e")

    for barra in barras_global:
        altura = barra.get_height()
        ax.annotate(
            f"{altura:.1f}%",
            xy=(barra.get_x() + barra.get_width() / 2, altura),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylim(0, 112)
    ax.set_ylabel(f"Recall@{top_k} (%)")
    ax.set_xlabel("Configuración de chunking")
    ax.set_title(f"Comparativa de estrategias de chunking sobre el corpus UAH (k = {top_k})")
    ax.set_xticks(x)
    ax.set_xticklabels(nombres)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", ncols=2)
    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA_RECALL)
    plt.close(fig)


def guardar_informe_markdown(
    modelo_embeddings: str,
    modelo_llm: str,
    top_k: int,
    umbral_cobertura: float,
    resultados_configs: list[dict],
    ganadora: dict,
    muestras_rag: list[dict],
) -> None:
    """Redacta el informe Markdown de la Fase 2 con tabla de métricas, ejemplos de chunks y muestras del RAG."""
    lineas = [
        "# Resultados Experimentales — Fase 2: Sistema RAG y Comparativa de Chunking",
        "",
        "## 1. Configuración experimental y criterio de evaluación",
        f"- **Modelo de embeddings:** `{modelo_embeddings}`.",
        "- **Base de datos vectorial:** `Qdrant` (similitud coseno).",
        f"- **Chunks incluidos en el prompt y evaluados (`k`):** `k = {top_k}`.",
        "- **Conjunto de evaluación:** 24 preguntas sobre el dominio (8 parafraseadas, 8 con siglas/cifras/nombres propios y 8 multiparte con 2 fragmentos de referencia) + 6 preguntas fuera de dominio.",
        (
            f"- **Criterio para fragmentos partidos y múltiples fragmentos:** Un fragmento de referencia se da por "
            f"recuperado si los `{top_k}` chunks devueltos del mismo documento cubren al menos el "
            f"**{int(umbral_cobertura * 100)} %** de sus caracteres (ya sea íntegro en un único chunk o sumando los "
            f"tramos contiguos presentes entre dos chunks consecutivos cuando queda partido en la frontera). "
            f"En las preguntas multiparte solo se contabiliza acierto si **todos** sus fragmentos de referencia superan dicho umbral."
        ),
        "",
        f"## 2. Comparativa de configuraciones de chunking (`Recall@{top_k}`)",
        "",
        f"| Configuración | Estrategia | Tamaño / Overlap | Nº chunks | Long. media | Global `Recall@{top_k}` | Parafraseadas | Siglas/cifras | Multiparte |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in resultados_configs:
        cfg = r["config"]
        est = r["estadisticas_chunks"]
        ev = r["evaluacion"]
        pt = ev["por_tipo"]
        p_par = pt.get("parafraseada", {})
        p_sig = pt.get("siglas_cifras", {})
        p_mul = pt.get("multiparte", {})
        marca = " **(Elegida)**" if cfg["nombre"] == ganadora["config"]["nombre"] else ""
        lineas.append(
            f"| `{cfg['nombre']}`{marca} | {cfg['estrategia']} | {cfg['chunk_size']} / {cfg['chunk_overlap']} | "
            f"{est['num_chunks']} | {est['longitud_media']:.0f} | "
            f"**{ev['aciertos']}/{ev['total_preguntas_dominio']} ({ev['recall_at_k']*100:.1f}%)** | "
            f"{p_par.get('aciertos', 0)}/{p_par.get('total', 0)} ({p_par.get('recall', 0)*100:.0f}%) | "
            f"{p_sig.get('aciertos', 0)}/{p_sig.get('total', 0)} ({p_sig.get('recall', 0)*100:.0f}%) | "
            f"{p_mul.get('aciertos', 0)}/{p_mul.get('total', 0)} ({p_mul.get('recall', 0)*100:.0f}%) |"
        )

    lineas.extend(
        [
            "",
            f"**Configuración seleccionada para el RAG directo y fases siguientes:** `{ganadora['config']['nombre']}` ({ganadora['config']['descripcion']}).",
            "",
            "## 3. Ejemplos de cómo quedan los chunks en cada configuración",
            f"Primeros dos chunks generados sobre `{DOC_EJEMPLO_CHUNKS}`:",
            "",
        ]
    )

    for r in resultados_configs:
        cfg = r["config"]
        ejemplos = r["estadisticas_chunks"]["ejemplos_tfm"]
        lineas.append(f"### `{cfg['nombre']}` ({cfg['descripcion']})")
        for idx, ej in enumerate(ejemplos, start=1):
            recorte = ej if len(ej) <= 550 else ej[:550] + " [...]"
            lineas.append(f"**Chunk {idx} ({len(ej)} caracteres):**")
            lineas.append("```text")
            lineas.append(recorte)
            lineas.append("```")
        lineas.append("")

    if muestras_rag:
        lineas.extend(
            [
                f"## 4. Muestra de respuestas del RAG directo (`{modelo_llm}`)",
                "",
            ]
        )
        for m in muestras_rag[:6]:
            lineas.append(f"### [{m['id']} - {m['tipo']}] {m['pregunta']}")
            lineas.append(f"- **Respuesta RAG directo:** {m['respuesta']}")
            lineas.append(f"- **Respuesta de referencia:** {m['respuesta_referencia']}")
            lineas.append("")

    RUTA_INFORME_MD.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    """Compara las configuraciones de chunking mediante Recall@k y ejecuta el RAG directo si hay API key."""
    parser = argparse.ArgumentParser(
        description="Evalúa configuraciones de chunking con Recall@k y ejecuta el RAG directo."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Número k de chunks recuperados e incluidos en el prompt (por defecto: 5).",
    )
    parser.add_argument(
        "--umbral-cobertura",
        type=float,
        default=UMBRAL_COBERTURA_DEFAULT,
        help="Fracción mínima de caracteres cubiertos para dar un fragmento por recuperado.",
    )
    parser.add_argument(
        "--modelo-embeddings",
        type=str,
        default=MODELO_EMBEDDINGS_DEFAULT,
        help="Modelo de SentenceTransformers para embeddings.",
    )
    parser.add_argument(
        "--modelo-llm",
        type=str,
        default=MODELO_LLM_GROQ_DEFAULT,
        help="Modelo en Groq para el RAG directo (por defecto: qwen/qwen3.8-27b).",
    )
    parser.add_argument(
        "--config-final",
        type=str,
        default=None,
        help="Forzar una configuración concreta por nombre para el RAG directo.",
    )
    parser.add_argument(
        "--sin-llm",
        action="store_true",
        help="Ejecuta solo la comparativa de chunking y Recall@k sin llamar a la API de Groq.",
    )
    args = parser.parse_args()

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    documentos = cargar_documentos_corpus()
    preguntas = cargar_conjunto_evaluacion()
    num_dom = sum(1 for p in preguntas if p["en_dominio"])
    num_fuera = len(preguntas) - num_dom
    print(
        f"Cargados {len(documentos)} documentos UAH y {len(preguntas)} preguntas de evaluación "
        f"({num_dom} del dominio + {num_fuera} fuera de dominio).\n"
    )

    print(f"Cargando modelo de embeddings '{args.modelo_embeddings}'...")
    t0 = time.perf_counter()
    # Se carga una sola vez y se reutiliza en las cuatro configuraciones de chunking
    modelo_emb = obtener_modelo_embeddings(args.modelo_embeddings)
    print(
        f"Modelo listo ({modelo_emb.dimension} dimensiones) en {time.perf_counter() - t0:.2f}s.\n"
    )

    resultados_configs: list[dict] = []
    indices_por_nombre: dict[str, IndiceVectorialQdrant] = {}

    for cfg in CONFIGURACIONES_CHUNKING:
        t_cfg = time.perf_counter()
        chunks = dividir_corpus_en_chunks(documentos, cfg)
        stats = resumir_estadisticas_chunks(chunks)

        indice = IndiceVectorialQdrant(
            modelo_embeddings=modelo_emb,
            nombre_coleccion=f"uah_{cfg.nombre}",
        )
        indice.indexar_chunks(chunks, mostrar_progreso=False)
        indices_por_nombre[cfg.nombre] = indice

        ev = evaluar_recall_at_k(
            funcion_busqueda=indice.buscar,
            preguntas=preguntas,
            top_k=args.top_k,
            umbral_cobertura=args.umbral_cobertura,
        )
        dt_cfg = time.perf_counter() - t_cfg

        registro = {
            "config": {
                "nombre": cfg.nombre,
                "estrategia": cfg.estrategia,
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
                "descripcion": cfg.descripcion,
            },
            "estadisticas_chunks": stats,
            "tiempo_segundos": round(dt_cfg, 2),
            "evaluacion": ev,
        }
        resultados_configs.append(registro)

        pt = ev["por_tipo"]
        print(
            f"[{cfg.nombre:<18}] {stats['num_chunks']:3d} chunks (media {stats['longitud_media']:5.0f} chars) | "
            f"Recall@{args.top_k}: {ev['aciertos']:2d}/{ev['total_preguntas_dominio']} "
            f"({ev['recall_at_k']*100:5.1f}%) | "
            f"paraf={pt['parafraseada']['aciertos']}/{pt['parafraseada']['total']} "
            f"siglas={pt['siglas_cifras']['aciertos']}/{pt['siglas_cifras']['total']} "
            f"multi={pt['multiparte']['aciertos']}/{pt['multiparte']['total']} "
            f"({dt_cfg:.1f}s)"
        )

    if args.config_final:
        matches = [r for r in resultados_configs if r["config"]["nombre"] == args.config_final]
        if not matches:
            raise ValueError(f"No existe la configuración '{args.config_final}'.")
        ganadora = matches[0]
    else:
        ganadora = seleccionar_mejor_configuracion(resultados_configs)

    nombre_ganadora = ganadora["config"]["nombre"]
    print(
        f"\nConfiguración seleccionada: '{nombre_ganadora}' "
        f"(Recall@{args.top_k} = {ganadora['evaluacion']['recall_at_k']*100:.1f}%)."
    )

    generar_grafica_comparativa(resultados_configs, top_k=args.top_k)

    respuestas_rag: list[dict] = []
    tiene_api_key = bool(os.environ.get("GROQ_API_KEY", "").strip())

    # Permite lanzar solo la evaluación de recuperación sin consumir llamadas a Groq
    if args.sin_llm:
        print("\nFlag --sin-llm activo: se omite la generación con Groq.")
    elif not tiene_api_key:
        print(
            "\n[Aviso] No se detectó GROQ_API_KEY en las variables de entorno ni en .env.\n"
            "Se han guardado todas las métricas de Recall@k, ejemplos de chunks y gráficas.\n"
            "Cuando añadas GROQ_API_KEY=... en un archivo .env, vuelve a ejecutar este script "
            "para generar también las respuestas del RAG directo sobre las 30 preguntas."
        )
    else:
        print(
            f"\nEjecutando RAG directo con '{args.modelo_llm}' en Groq sobre las "
            f"{len(preguntas)} preguntas usando '{nombre_ganadora}' (k={args.top_k})..."
        )
        asistente = AsistenteRAGDirecto(
            indice=indices_por_nombre[nombre_ganadora],
            modelo_llm=args.modelo_llm,
            top_k=args.top_k,
        )
        for idx, item in enumerate(preguntas, start=1):
            res_llm = asistente.responder(item["pregunta"], top_k=args.top_k)
            registro_resp = {
                "id": item["id"],
                "en_dominio": item["en_dominio"],
                "tipo": item["tipo"],
                "pregunta": item["pregunta"],
                "respuesta_referencia": item["respuesta_referencia"],
                "respuesta": res_llm["respuesta"],
                "tokens_entrada": res_llm["tokens_entrada"],
                "tokens_salida": res_llm["tokens_salida"],
                "chunks_recuperados": [
                    {
                        "posicion": c["posicion"],
                        "score": round(c["score"], 4),
                        "chunk_id": c["chunk_id"],
                        "documento": c["documento"],
                        "titulo_documento": c["titulo_documento"],
                    }
                    for c in res_llm["chunks_recuperados"]
                ],
            }
            respuestas_rag.append(registro_resp)
            print(f"  [{idx:2d}/{len(preguntas)}] {item['id']} ({item['tipo']}) completada.")

        RUTA_RESPUESTAS_RAG_JSON.write_text(
            json.dumps(
                {
                    "configuracion_chunking": nombre_ganadora,
                    "modelo_llm": args.modelo_llm,
                    "top_k": args.top_k,
                    "respuestas": respuestas_rag,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    muestras_informe = []
    if respuestas_rag:
        # Incluir ejemplos variados (uno de cada tipo + fuera de dominio) en el informe
        ids_muestra = {"D01", "D09", "D17", "D22", "F01", "F04"}
        muestras_informe = [r for r in respuestas_rag if r["id"] in ids_muestra]

    guardar_informe_markdown(
        modelo_embeddings=args.modelo_embeddings,
        modelo_llm=args.modelo_llm,
        top_k=args.top_k,
        umbral_cobertura=args.umbral_cobertura,
        resultados_configs=resultados_configs,
        ganadora=ganadora,
        muestras_rag=muestras_informe,
    )

    RUTA_RESULTADOS_JSON.write_text(
        json.dumps(
            {
                "modelo_embeddings": args.modelo_embeddings,
                "modelo_llm": args.modelo_llm,
                "top_k": args.top_k,
                "umbral_cobertura": args.umbral_cobertura,
                "configuracion_elegida": nombre_ganadora,
                "configuraciones": resultados_configs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nResultados de la Fase 2 guardados en '{DIR_RESULTADOS}':")
    print(f"  - Gráfica Recall@k    : {RUTA_GRAFICA_RECALL}")
    print(f"  - Informe en Markdown : {RUTA_INFORME_MD}")
    print(f"  - Datos completos     : {RUTA_RESULTADOS_JSON}")
    if respuestas_rag:
        print(f"  - Respuestas RAG LLM  : {RUTA_RESPUESTAS_RAG_JSON}")


if __name__ == "__main__":
    main()
