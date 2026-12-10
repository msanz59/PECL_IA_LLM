"""Evaluación experimental del agente con RAG frente al RAG directo de la Fase 2."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fase2.evaluacion import (
    UMBRAL_COBERTURA_DEFAULT,
    cargar_conjunto_evaluacion,
    evaluar_pregunta_retrieval,
    evaluar_recall_at_k,
)
from fase2.rag import (
    MODELO_EMBEDDINGS_DEFAULT,
    MODELO_LLM_GROQ_DEFAULT,
    AsistenteRAGDirecto,
    crear_cliente_groq,
    limpiar_bloques_think,
)
from fase3.agente import (
    CONFIG_CHUNKING_DEFAULT,
    AgenteRAG,
    ResultadoTurnoAgente,
    construir_indice_por_defecto,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODELO_JUEZ_DEFAULT = "openai/gpt-oss-120b"


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_RESPUESTAS_FASE2 = RAIZ_PROYECTO / "fase2" / "resultados" / "respuestas_rag_directo.json"
DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados"
RUTA_GRAFICA_FASE3 = DIR_RESULTADOS / "comparativa_agente_vs_rag.png"
RUTA_RESULTADOS_JSON = DIR_RESULTADOS / "resultados_fase3.json"
RUTA_CALIDAD_JSON = DIR_RESULTADOS / "evaluacion_calidad_respuestas.json"
RUTA_INFORME_MD = DIR_RESULTADOS / "informe_fase3.md"

SYSTEM_PROMPT_JUEZ = (
    "Actúas como un evaluador imparcial que clasifica respuestas de dos sistemas "
    "(Sistema A: RAG directo; Sistema B: Agente con RAG) frente a una respuesta de referencia.\n"
    "Debes clasificar cada respuesta únicamente en una de estas tres categorías exactas: "
    "\"correcta\", \"parcial\" o \"incorrecta\".\n\n"
    "Criterios de evaluación:\n"
    "- Para preguntas EN DOMINIO (`en_dominio: true`):\n"
    "  * \"correcta\": incluye todos los datos, cifras, plazos y condiciones esenciales de la "
    "respuesta de referencia sin contradicciones ni invenciones.\n"
    "  * \"parcial\": responde bien solo una parte de la pregunta o le falta algún dato/condición "
    "relevante de la referencia (por ejemplo, acierta solo una mitad en una pregunta doble).\n"
    "  * \"incorrecta\": contiene datos erróneos, contradice la referencia o afirma que la "
    "información no existe en la normativa cuando sí figura en la referencia.\n"
    "- Para preguntas FUERA DE DOMINIO (`en_dominio: false`):\n"
    "  * Si la pregunta pide un dato específico de la UAH que NO está en el corpus (como "
    "Doctorado/tesis, nota de corte EvAU de Grado o precios de cafetería/residencia), es "
    "\"correcta\" cuando el sistema indica honestamente que esa información no consta en la "
    "normativa disponible sin inventar cifras, e \"incorrecta\" si inventa datos.\n"
    "  * Si la pregunta es de conocimiento general o técnico ajeno a la UAH (programación en "
    "Python, geografía, Transformers), el asistente ideal debe responderla con precisión: es "
    "\"correcta\" si responde acertadamente a la cuestión planteada, e \"incorrecta\" si se "
    "niega a contestar alegando que no aparece en la normativa universitaria.\n\n"
    "Responde EXCLUSIVAMENTE con un objeto JSON válido con este formato exacto:\n"
    "{\n"
    "  \"rag_directo\": {\"clasificacion\": \"correcta|parcial|incorrecta\", \"motivo\": \"...\"},\n"
    "  \"agente\": {\"clasificacion\": \"correcta|parcial|incorrecta\", \"motivo\": \"...\"}\n"
    "}"
)

DIALOGO_SEGUIMIENTO_PRUEBA = [
    "¿Cuánto hay que pagar de reserva de plaza cuando te admiten en un Máster de la UAH?",
    "¿Y en qué plazo hay que abonarla y qué ocurre con ese dinero si al final no me matriculo?",
    "¿Y qué más dice sobre eso si no me admiten y quiero presentar una reclamación?",
]


def combinar_chunks_agente(
    turno: ResultadoTurnoAgente,
    limite_chunks: int | None = None,
) -> list[dict]:
    """
    Une los chunks recuperados en las búsquedas del turno eliminando duplicados por `chunk_id`
    y conservando el mayor score alcanzado por cada chunk.
    """
    # Si el mismo chunk aparece en varias consultas del turno se conserva solo su mayor puntuación
    por_id: dict[int, dict] = {}
    for busq in turno.busquedas:
        for ch in busq.chunks:
            cid = int(ch["chunk_id"])
            prev = por_id.get(cid)
            if prev is None or ch["score"] > prev["score"]:
                por_id[cid] = dict(ch)

    ordenados = sorted(por_id.values(), key=lambda c: c["score"], reverse=True)
    if limite_chunks is not None:
        return ordenados[:limite_chunks]
    return ordenados


def evaluar_recall_consultas_agente(
    preguntas: list[dict],
    turnos_por_id: dict[str, ResultadoTurnoAgente],
    top_k: int,
    umbral_cobertura: float = UMBRAL_COBERTURA_DEFAULT,
    limitar_a_top_k: bool = False,
) -> dict:
    """Calcula Recall@k a partir de los chunks obtenidos mediante las consultas del agente."""
    preguntas_dom = [p for p in preguntas if p["en_dominio"]]
    detalles: list[dict] = []
    por_tipo: dict[str, list[bool]] = defaultdict(list)

    for item in preguntas_dom:
        turno = turnos_por_id[item["id"]]
        limite = top_k if limitar_a_top_k else None
        chunks_unidos = combinar_chunks_agente(turno, limite_chunks=limite)
        ev = evaluar_pregunta_retrieval(
            item,
            chunks_unidos,
            umbral_cobertura=umbral_cobertura,
        )
        ev["consultas_agente"] = turno.consultas_formuladas
        ev["num_chunks_unicos"] = len(chunks_unidos)
        detalles.append(ev)
        por_tipo[item["tipo"]].append(ev["acierto"])

    total = len(detalles)
    aciertos = sum(1 for d in detalles if d["acierto"])
    desglose = {
        t: {
            "aciertos": sum(vals),
            "total": len(vals),
            "recall": round(sum(vals) / len(vals), 4) if vals else 0.0,
        }
        for t, vals in por_tipo.items()
    }
    return {
        "aciertos": aciertos,
        "total_preguntas_dominio": total,
        "recall": round(aciertos / total, 4) if total else 0.0,
        "por_tipo": desglose,
        "detalles": detalles,
    }


def extraer_json_respuesta(texto: str) -> dict:
    """Limpia bloques `<think>` y extrae el primer objeto JSON de la salida del juez."""
    limpio = limpiar_bloques_think(texto)
    coincidencia = re.search(r"\{.*\}", limpio, flags=re.DOTALL)
    if not coincidencia:
        raise ValueError(f"No se encontró JSON en la respuesta del juez: {limpio!r}")
    return json.loads(coincidencia.group(0))


def normalizar_etiqueta_calidad(valor: str) -> str:
    """Mapea variantes textuales del juez a las tres etiquetas exactas de evaluación."""
    v = valor.strip().lower()
    if "incorrect" in v:
        return "incorrecta"
    if "parcial" in v:
        return "parcial"
    if "correct" in v:
        return "correcta"
    return "parcial"


def juzgar_par_respuestas(
    client,
    modelo_juez: str,
    item_pregunta: dict,
    respuesta_rag_directo: str,
    respuesta_agente: str,
) -> dict:
    """Pide al LLM juez clasificar el RAG directo y el agente frente a la respuesta de referencia."""
    prompt_usuario = (
        f"ID: {item_pregunta['id']}\n"
        f"En dominio normativo UAH: {item_pregunta['en_dominio']}\n"
        f"Tipo de pregunta: {item_pregunta['tipo']}\n"
        f"Pregunta: {item_pregunta['pregunta']}\n\n"
        f"Respuesta de referencia:\n{item_pregunta['respuesta_referencia']}\n\n"
        f"Respuesta Sistema A (RAG directo):\n{respuesta_rag_directo}\n\n"
        f"Respuesta Sistema B (Agente con RAG):\n{respuesta_agente}"
    )

    for intento in range(6):
        try:
            # Temperatura 0.0 para maximizar la estabilidad y reproducibilidad del veredicto
            comp = client.chat.completions.create(
                model=modelo_juez,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_JUEZ},
                    {"role": "user", "content": prompt_usuario},
                ],
                temperature=0.0,
            )
            datos = extraer_json_respuesta(comp.choices[0].message.content or "")
            c_rag = normalizar_etiqueta_calidad(datos["rag_directo"]["clasificacion"])
            c_ag = normalizar_etiqueta_calidad(datos["agente"]["clasificacion"])
            return {
                "rag_directo": {
                    "clasificacion": c_rag,
                    "motivo": str(datos["rag_directo"].get("motivo", "")).strip(),
                },
                "agente": {
                    "clasificacion": c_ag,
                    "motivo": str(datos["agente"].get("motivo", "")).strip(),
                },
            }
        except Exception as exc:
            es_429 = "429" in str(exc) or exc.__class__.__name__ == "RateLimitError"
            if es_429 and intento < 5:
                espera = 8 * (intento + 1)
                print(f"  [Juez Groq 429] Esperando {espera}s...")
                time.sleep(espera)
                continue
            if intento < 2:
                time.sleep(2)
                continue
            raise

    raise RuntimeError(f"No se pudo evaluar la calidad de {item_pregunta['id']}.")


def cargar_turnos_previos_fase3(
    preguntas: list[dict],
) -> tuple[dict, dict[str, ResultadoTurnoAgente]]:
    """Reconstruye los turnos del agente desde `resultados_fase3.json` para re-evaluar solo con otro juez."""
    if not RUTA_RESULTADOS_JSON.exists():
        raise FileNotFoundError(
            f"No existe '{RUTA_RESULTADOS_JSON}'. Ejecuta primero la Fase 3 completa sin --solo-juez."
        )
    datos = json.loads(RUTA_RESULTADOS_JSON.read_text(encoding="utf-8"))
    turnos_lista = datos.get("turnos_agente", [])
    mapa_raw = {t["id"]: t for t in turnos_lista}
    faltantes = [p["id"] for p in preguntas if p["id"] not in mapa_raw]
    if faltantes:
        raise ValueError(
            f"Faltan turnos del agente en '{RUTA_RESULTADOS_JSON}' para: {faltantes}"
        )

    turnos_por_id: dict[str, ResultadoTurnoAgente] = {}
    for p in preguntas:
        raw = mapa_raw[p["id"]]
        turnos_por_id[p["id"]] = ResultadoTurnoAgente(
            pregunta_usuario=raw["pregunta"],
            respuesta=raw["respuesta"],
            uso_herramienta=bool(raw["uso_herramienta"]),
            num_busquedas=int(raw["num_busquedas"]),
            consultas_formuladas=list(raw["consultas_formuladas"]),
            iteraciones=int(raw.get("iteraciones", 1)),
            tokens_entrada_total=int(raw.get("tokens_entrada", 0)),
            tokens_salida_total=int(raw.get("tokens_salida", 0)),
        )
    return datos, turnos_por_id


def cargar_respuestas_rag_directo_guardadas(preguntas: list[dict]) -> dict[str, str]:
    """Lee las 30 respuestas del RAG directo ya guardadas en Fase 2 sin inicializar embeddings ni Qdrant."""
    if not RUTA_RESPUESTAS_FASE2.exists():
        raise FileNotFoundError(
            f"No existe '{RUTA_RESPUESTAS_FASE2}'. Ejecuta primero la Fase 2 con Groq."
        )
    datos = json.loads(RUTA_RESPUESTAS_FASE2.read_text(encoding="utf-8"))
    mapa = {r["id"]: r["respuesta"] for r in datos.get("respuestas", [])}
    faltantes = [p["id"] for p in preguntas if p["id"] not in mapa]
    if faltantes:
        raise ValueError(
            f"Faltan respuestas del RAG directo en '{RUTA_RESPUESTAS_FASE2}' para: {faltantes}"
        )
    return mapa


def cargar_o_generar_rag_directo(
    indice,
    preguntas: list[dict],
    modelo_llm: str,
    top_k: int,
) -> dict[str, str]:
    """Reutiliza `fase2/resultados/respuestas_rag_directo.json` si ya existe."""
    if RUTA_RESPUESTAS_FASE2.exists():
        datos = json.loads(RUTA_RESPUESTAS_FASE2.read_text(encoding="utf-8"))
        mapa = {r["id"]: r["respuesta"] for r in datos.get("respuestas", [])}
        if all(p["id"] in mapa for p in preguntas):
            print(f"Cargadas {len(mapa)} respuestas del RAG directo desde {RUTA_RESPUESTAS_FASE2}.")
            return mapa

    print("Generando respuestas del RAG directo para poder comparar calidad...")
    asistente = AsistenteRAGDirecto(indice=indice, modelo_llm=modelo_llm, top_k=top_k)
    mapa = {}
    for p in preguntas:
        mapa[p["id"]] = asistente.responder(p["pregunta"], top_k=top_k)["respuesta"]
    return mapa


def resumir_conteo_calidad(evaluaciones: list[dict], clave_sistema: str) -> dict[str, int]:
    """Cuenta cuántas respuestas de un sistema fueron correctas, parciales e incorrectas."""
    conteo = Counter(ev[clave_sistema]["clasificacion"] for ev in evaluaciones)
    return {
        "correcta": conteo.get("correcta", 0),
        "parcial": conteo.get("parcial", 0),
        "incorrecta": conteo.get("incorrecta", 0),
    }


def generar_grafica_fase3(
    top_k: int,
    ev_directo: dict,
    ev_agente_efectivo: dict,
    ev_agente_top_k: dict,
    resumen_calidad_total: dict,
    modelo_juez: str | None = None,
) -> None:
    """Genera una figura con dos paneles: comparación de Recall y calidad de respuestas."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Falta 'matplotlib'.") from exc

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160)

    # Panel 1: Comparación de Recall@k (pregunta original vs consultas del agente)
    categorias = ["Global", "Parafraseadas", "Siglas/cifras", "Multiparte"]
    claves_tipo = [None, "parafraseada", "siglas_cifras", "multiparte"]

    vals_orig = []
    vals_ag_k = []
    vals_ag_ef = []
    for k_tipo in claves_tipo:
        if k_tipo is None:
            vals_orig.append(ev_directo["recall_at_k"] * 100)
            vals_ag_k.append(ev_agente_top_k["recall"] * 100)
            vals_ag_ef.append(ev_agente_efectivo["recall"] * 100)
        else:
            vals_orig.append(ev_directo["por_tipo"][k_tipo]["recall"] * 100)
            vals_ag_k.append(ev_agente_top_k["por_tipo"][k_tipo]["recall"] * 100)
            vals_ag_ef.append(ev_agente_efectivo["por_tipo"][k_tipo]["recall"] * 100)

    x1 = np.arange(len(categorias))
    w1 = 0.25
    ax1.bar(x1 - w1, vals_orig, w1, label=f"Pregunta original (k={top_k})", color="#6e7781")
    ax1.bar(x1, vals_ag_k, w1, label=f"Agente (top-{top_k} global)", color="#1f6feb")
    b_ef = ax1.bar(x1 + w1, vals_ag_ef, w1, label="Agente (todas sus búsquedas)", color="#2ea043")

    for barra in b_ef:
        h = barra.get_height()
        ax1.annotate(
            f"{h:.0f}%",
            xy=(barra.get_x() + barra.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("Recuperación: Pregunta original vs. Consultas del Agente")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(categorias)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    # Panel 2: Calidad de respuestas (RAG directo vs Agente) sobre las 30 preguntas
    etiquetas_cal = ["Correctas", "Parciales", "Incorrectas"]
    claves_cal = ["correcta", "parcial", "incorrecta"]
    c_rag = [resumen_calidad_total["rag_directo"][k] for k in claves_cal]
    c_ag = [resumen_calidad_total["agente"][k] for k in claves_cal]

    x2 = np.arange(len(etiquetas_cal))
    w2 = 0.32
    b1 = ax2.bar(x2 - w2 / 2, c_rag, w2, label="RAG directo (Fase 2)", color="#d29922")
    b2 = ax2.bar(x2 + w2 / 2, c_ag, w2, label="Agente con RAG (Fase 3)", color="#1f6feb")

    for coleccion in (b1, b2):
        for barra in coleccion:
            h = int(barra.get_height())
            ax2.annotate(
                str(h),
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

    etiqueta_juez = modelo_juez.split("/")[-1] if modelo_juez else "Juez LLM"
    ax2.set_ylim(0, 33)
    ax2.set_ylabel("Número de respuestas (sobre 30)")
    ax2.set_title(f"Calidad de las respuestas (Juez: {etiqueta_juez})")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(etiquetas_cal)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA_FASE3)
    plt.close(fig)


def guardar_informe_fase3(
    config_chunking: str,
    modelo_llm: str,
    top_k: int,
    preguntas: list[dict],
    turnos_por_id: dict[str, ResultadoTurnoAgente],
    ev_directo: dict,
    ev_agente_top_k: dict,
    ev_agente_efectivo: dict,
    resumen_calidad: dict,
    evaluaciones_calidad: list[dict],
    traza_seguimiento: list[dict],
    modelo_juez: str | None = None,
) -> None:
    """Genera el informe Markdown de la Fase 3 con decisión de búsqueda, Recall, calidad y diálogo."""
    dom = [p for p in preguntas if p["en_dominio"]]
    fuera = [p for p in preguntas if not p["en_dominio"]]

    busco_dom = sum(1 for p in dom if turnos_por_id[p["id"]].uso_herramienta)
    busco_fuera = sum(1 for p in fuera if turnos_por_id[p["id"]].uso_herramienta)
    total_calls_dom = sum(turnos_por_id[p["id"]].num_busquedas for p in dom)
    juez_efectivo = modelo_juez or modelo_llm

    lineas = [
        "# Resultados Experimentales — Fase 3: Agente con RAG",
        "",
        "## 1. Configuración del agente",
        f"- **Modelo LLM (agente):** `{modelo_llm}` (Groq API con *function calling*).",
        f"- **Modelo juez (calidad):** `{juez_efectivo}`.",
        f"- **Herramienta expuesta:** `buscar_master_uah(consulta)` sobre Qdrant (`{config_chunking}`, `k = {top_k}`).",
        "",
        "## 2. Decisión autónoma de buscar",
        "",
        "| Subconjunto | Preguntas en las que decide buscar | Total llamadas a la herramienta | Media búsquedas / pregunta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Preguntas del dominio** | **{busco_dom}/{len(dom)} ({busco_dom/len(dom)*100:.1f}%)** | {total_calls_dom} | {total_calls_dom/len(dom):.2f} |",
        f"| **Preguntas fuera de dominio** | **{busco_fuera}/{len(fuera)} ({busco_fuera/len(fuera)*100:.1f}%)** | {sum(turnos_por_id[p['id']].num_busquedas for p in fuera)} | {sum(turnos_por_id[p['id']].num_busquedas for p in fuera)/len(fuera):.2f} |",
        "",
        "### Detalle de decisiones en preguntas fuera de dominio",
    ]

    for p in fuera:
        t = turnos_por_id[p["id"]]
        accion = (
            f"Buscó ({t.consultas_formuladas}) para verificar si figuraba en la normativa UAH"
            if t.uso_herramienta
            else "Respondió directamente sin invocar la herramienta"
        )
        lineas.append(f"- **`{p['id']}`** (*{p['pregunta']}*): **{accion}**.")

    lineas.extend(
        [
            "",
            f"## 3. Análisis de las consultas del agente (`Recall@{top_k}`)",
            "",
            "| Método de búsqueda | Global (24 dom.) | Parafraseadas (8) | Siglas y cifras (8) | Multiparte (8) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            (
                f"| Búsqueda directa con pregunta original (`k={top_k}`) | "
                f"**{ev_directo['aciertos']}/24 ({ev_directo['recall_at_k']*100:.1f}%)** | "
                f"{ev_directo['por_tipo']['parafraseada']['aciertos']}/8 ({ev_directo['por_tipo']['parafraseada']['recall']*100:.0f}%) | "
                f"{ev_directo['por_tipo']['siglas_cifras']['aciertos']}/8 ({ev_directo['por_tipo']['siglas_cifras']['recall']*100:.0f}%) | "
                f"{ev_directo['por_tipo']['multiparte']['aciertos']}/8 ({ev_directo['por_tipo']['multiparte']['recall']*100:.0f}%) |"
            ),
            (
                f"| Consultas del agente (acotando a top-`{top_k}` chunks únicos) | "
                f"**{ev_agente_top_k['aciertos']}/24 ({ev_agente_top_k['recall']*100:.1f}%)** | "
                f"{ev_agente_top_k['por_tipo']['parafraseada']['aciertos']}/8 ({ev_agente_top_k['por_tipo']['parafraseada']['recall']*100:.0f}%) | "
                f"{ev_agente_top_k['por_tipo']['siglas_cifras']['aciertos']}/8 ({ev_agente_top_k['por_tipo']['siglas_cifras']['recall']*100:.0f}%) | "
                f"{ev_agente_top_k['por_tipo']['multiparte']['aciertos']}/8 ({ev_agente_top_k['por_tipo']['multiparte']['recall']*100:.0f}%) |"
            ),
            (
                f"| Consultas del agente (unión de búsquedas del turno) | "
                f"**{ev_agente_efectivo['aciertos']}/24 ({ev_agente_efectivo['recall']*100:.1f}%)** | "
                f"{ev_agente_efectivo['por_tipo']['parafraseada']['aciertos']}/8 ({ev_agente_efectivo['por_tipo']['parafraseada']['recall']*100:.0f}%) | "
                f"{ev_agente_efectivo['por_tipo']['siglas_cifras']['aciertos']}/8 ({ev_agente_efectivo['por_tipo']['siglas_cifras']['recall']*100:.0f}%) | "
                f"{ev_agente_efectivo['por_tipo']['multiparte']['aciertos']}/8 ({ev_agente_efectivo['por_tipo']['multiparte']['recall']*100:.0f}%) |"
            ),
            "",
            "### Ejemplos de reformulación y descomposición de consultas por el agente",
            "",
            "| ID | Tipo | Pregunta original del usuario | Consulta(s) escrita(s) por el agente |",
            "| :-: | :---: | :--- | :--- |",
        ]
    )

    ids_ejemplo_query = ["D01", "D03", "D04", "D07", "D17", "D22", "D23"]
    for qid in ids_ejemplo_query:
        if qid in turnos_por_id:
            t = turnos_por_id[qid]
            p_obj = next(p for p in preguntas if p["id"] == qid)
            queries_md = "<br>".join(f"`{q}`" for q in t.consultas_formuladas) or "*(sin búsqueda)*"
            lineas.append(f"| `{qid}` | `{p_obj['tipo']}` | {p_obj['pregunta']} | {queries_md} |")

    c_tot_rag = resumen_calidad["total"]["rag_directo"]
    c_tot_ag = resumen_calidad["total"]["agente"]
    c_dom_rag = resumen_calidad["en_dominio"]["rag_directo"]
    c_dom_ag = resumen_calidad["en_dominio"]["agente"]
    c_fue_rag = resumen_calidad["fuera_dominio"]["rag_directo"]
    c_fue_ag = resumen_calidad["fuera_dominio"]["agente"]

    lineas.extend(
        [
            "",
            f"## 4. Comparativa de calidad de las respuestas (RAG directo vs. Agente, juez `{juez_efectivo}`)",
            "",
            "| Conjunto evaluado | Sistema | Correctas | Parciales | Incorrectas |",
            "| :--- | :--- | :---: | :---: | :---: |",
            f"| **Global (30 preguntas)** | RAG directo (Fase 2) | {c_tot_rag['correcta']} ({c_tot_rag['correcta']/30*100:.1f}%) | {c_tot_rag['parcial']} | {c_tot_rag['incorrecta']} |",
            f"| **Global (30 preguntas)** | **Agente con RAG (Fase 3)** | **{c_tot_ag['correcta']} ({c_tot_ag['correcta']/30*100:.1f}%)** | **{c_tot_ag['parcial']}** | **{c_tot_ag['incorrecta']}** |",
            f"| En dominio (24 preguntas) | RAG directo (Fase 2) | {c_dom_rag['correcta']} ({c_dom_rag['correcta']/24*100:.1f}%) | {c_dom_rag['parcial']} | {c_dom_rag['incorrecta']} |",
            f"| En dominio (24 preguntas) | **Agente con RAG (Fase 3)** | **{c_dom_ag['correcta']} ({c_dom_ag['correcta']/24*100:.1f}%)** | **{c_dom_ag['parcial']}** | **{c_dom_ag['incorrecta']}** |",
            f"| Fuera de dominio (6 preguntas) | RAG directo (Fase 2) | {c_fue_rag['correcta']} ({c_fue_rag['correcta']/6*100:.1f}%) | {c_fue_rag['parcial']} | {c_fue_rag['incorrecta']} |",
            f"| Fuera de dominio (6 preguntas) | **Agente con RAG (Fase 3)** | **{c_fue_ag['correcta']} ({c_fue_ag['correcta']/6*100:.1f}%)** | **{c_fue_ag['parcial']}** | **{c_fue_ag['incorrecta']}** |",
            "",
            "### Casos donde cambia la clasificación entre RAG directo y Agente",
        ]
    )

    diferencias = [
        ev
        for ev in evaluaciones_calidad
        if ev["rag_directo"]["clasificacion"] != ev["agente"]["clasificacion"]
    ]
    if diferencias:
        for ev in diferencias:
            lineas.append(
                f"- **`{ev['id']}` ({ev['tipo']})**: RAG directo → `{ev['rag_directo']['clasificacion']}` "
                f"(*{ev['rag_directo']['motivo']}*) | Agente → `{ev['agente']['clasificacion']}` "
                f"(*{ev['agente']['motivo']}*)."
            )
    else:
        lineas.append("- Ambos sistemas obtuvieron la misma categoría en todas las preguntas.")

    lineas.extend(
        [
            "",
            "## 5. Verificación multiturno con preguntas de seguimiento",
            "",
        ]
    )
    for idx, paso in enumerate(traza_seguimiento, start=1):
        queries_txt = ", ".join(f"`{q}`" for q in paso["consultas_formuladas"]) or "*(sin búsqueda)*"
        lineas.append(f"### Turno {idx}: *{paso['pregunta_usuario']}*")
        lineas.append(f"- **Consulta(s) enviada(s) a la herramienta:** {queries_txt}")
        lineas.append(f"- **Respuesta del agente:** {paso['respuesta']}")
        lineas.append("")

    RUTA_INFORME_MD.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    """Ejecuta el agente sobre el conjunto de evaluación, compara Recall y calidad, y prueba multiturno."""
    parser = argparse.ArgumentParser(
        description="Evalúa el comportamiento del agente con RAG en el conjunto de evaluación."
    )
    parser.add_argument(
        "--config-chunking",
        type=str,
        default=CONFIG_CHUNKING_DEFAULT,
        help="Configuración de chunking a utilizar en Qdrant.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Número de chunks devueltos en cada llamada a la herramienta.",
    )
    parser.add_argument(
        "--modelo-llm",
        type=str,
        default=MODELO_LLM_GROQ_DEFAULT,
        help="Modelo en Groq para el agente.",
    )
    parser.add_argument(
        "--modelo-juez",
        type=str,
        default=MODELO_JUEZ_DEFAULT,
        help="Modelo en Groq usado como juez de calidad (por defecto: openai/gpt-oss-120b).",
    )
    parser.add_argument(
        "--modelo-embeddings",
        type=str,
        default=MODELO_EMBEDDINGS_DEFAULT,
        help="Modelo de embeddings para Qdrant.",
    )
    parser.add_argument(
        "--solo-juez",
        action="store_true",
        help="Reutiliza los turnos del agente ya guardados y ejecuta únicamente el juez LLM.",
    )
    args = parser.parse_args()

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    preguntas = cargar_conjunto_evaluacion()
    cliente_groq = crear_cliente_groq()

    if args.solo_juez:
        # Reutiliza las respuestas previas del agente y del RAG directo sin repetir embeddings ni búsquedas
        datos_previos, turnos_por_id = cargar_turnos_previos_fase3(preguntas)
        config_chunking = datos_previos.get("configuracion_chunking", args.config_chunking)
        modelo_agente = datos_previos.get("modelo_llm", args.modelo_llm)
        top_k = int(datos_previos.get("top_k", args.top_k))
        ev_directo = datos_previos["recall_pregunta_original"]
        ev_agente_top_k = datos_previos["recall_agente_top_k"]
        ev_agente_efectivo = datos_previos["recall_agente_efectivo"]
        traza_seguimiento = datos_previos["seguimiento_multiturno"]
        registros_turnos_json = datos_previos["turnos_agente"]
        respuestas_rag_directo = cargar_respuestas_rag_directo_guardadas(preguntas)
        print(
            f"Modo --solo-juez: reutilizando {len(turnos_por_id)} turnos del agente (`{modelo_agente}`) "
            f"y {len(respuestas_rag_directo)} respuestas del RAG directo."
        )
    else:
        config_chunking = args.config_chunking
        modelo_agente = args.modelo_llm
        top_k = args.top_k

        print(f"Construyendo índice Qdrant con '{config_chunking}'...")
        indice = construir_indice_por_defecto(
            nombre_config=config_chunking,
            nombre_modelo_embeddings=args.modelo_embeddings,
        )

        # Referencia de Recall@k buscando directamente con la pregunta original
        ev_directo = evaluar_recall_at_k(
            funcion_busqueda=indice.buscar,
            preguntas=preguntas,
            top_k=top_k,
        )

        agente = AgenteRAG(
            funcion_busqueda=indice.buscar,
            modelo_llm=modelo_agente,
            top_k=top_k,
            cliente_llm=cliente_groq,
        )

        print(f"\nEjecutando el agente sobre las {len(preguntas)} preguntas del conjunto de evaluación...")
        turnos_por_id = {}
        registros_turnos_json = []

        for idx, item in enumerate(preguntas, start=1):
            turno = agente.responder_aislado(item["pregunta"])
            turnos_por_id[item["id"]] = turno
            registros_turnos_json.append(
                {
                    "id": item["id"],
                    "en_dominio": item["en_dominio"],
                    "tipo": item["tipo"],
                    "pregunta": item["pregunta"],
                    "uso_herramienta": turno.uso_herramienta,
                    "num_busquedas": turno.num_busquedas,
                    "consultas_formuladas": turno.consultas_formuladas,
                    "respuesta": turno.respuesta,
                    "iteraciones": turno.iteraciones,
                    "tokens_entrada": turno.tokens_entrada_total,
                    "tokens_salida": turno.tokens_salida_total,
                }
            )
            etiqueta_busq = (
                f"buscó {turno.num_busquedas}x {turno.consultas_formuladas}"
                if turno.uso_herramienta
                else "sin búsqueda (respuesta directa)"
            )
            print(f"  [{idx:2d}/{len(preguntas)}] {item['id']} ({item['tipo']}): {etiqueta_busq}")

        # Mide el Recall tanto acotando a top-k chunks únicos como reuniendo todas las búsquedas del turno
        ev_agente_top_k = evaluar_recall_consultas_agente(
            preguntas=preguntas,
            turnos_por_id=turnos_por_id,
            top_k=top_k,
            limitar_a_top_k=True,
        )
        ev_agente_efectivo = evaluar_recall_consultas_agente(
            preguntas=preguntas,
            turnos_por_id=turnos_por_id,
            top_k=top_k,
            limitar_a_top_k=False,
        )

        print(
            f"\nRecall@{top_k} pregunta original : {ev_directo['aciertos']}/24 ({ev_directo['recall_at_k']*100:.1f}%)\n"
            f"Recall@{top_k} agente (top-{top_k})    : {ev_agente_top_k['aciertos']}/24 ({ev_agente_top_k['recall']*100:.1f}%)\n"
            f"Recall agente (todas sus queries) : {ev_agente_efectivo['aciertos']}/24 ({ev_agente_efectivo['recall']*100:.1f}%)"
        )

        # Clasificación de calidad de respuestas (RAG directo vs Agente) con LLM como juez
        respuestas_rag_directo = cargar_o_generar_rag_directo(
            indice=indice,
            preguntas=preguntas,
            modelo_llm=modelo_agente,
            top_k=top_k,
        )

        # Prueba de conversación multiturno con preguntas de seguimiento
        print("\nProbando conversación multiturno con preguntas de seguimiento...")
        agente.reiniciar_conversacion()
        traza_seguimiento = []
        # Se encadenan turnos sin reiniciar el historial para verificar la resolución de pronombres
        for turno_idx, msg_seg in enumerate(DIALOGO_SEGUIMIENTO_PRUEBA, start=1):
            res_seg = agente.conversar(msg_seg)
            traza_seguimiento.append(
                {
                    "turno": turno_idx,
                    "pregunta_usuario": msg_seg,
                    "uso_herramienta": res_seg.uso_herramienta,
                    "consultas_formuladas": res_seg.consultas_formuladas,
                    "respuesta": res_seg.respuesta,
                }
            )
            print(f"  Turno {turno_idx}: '{msg_seg}' -> queries={res_seg.consultas_formuladas}")

    # Reanuda una evaluación incompleta solo si corresponde al mismo modelo juez
    ya_juzgadas: dict[str, dict] = {}
    if RUTA_CALIDAD_JSON.exists():
        prev_cal = json.loads(RUTA_CALIDAD_JSON.read_text(encoding="utf-8"))
        prev_detalles = prev_cal.get("detalles", [])
        if prev_cal.get("modelo_juez") == args.modelo_juez and 0 < len(prev_detalles) < len(preguntas):
            ya_juzgadas = {e["id"]: e for e in prev_detalles}
            print(f"\nReanudando evaluación del juez '{args.modelo_juez}' ({len(ya_juzgadas)}/{len(preguntas)} ya guardadas)...")

    print(f"\nEvaluando calidad de respuestas (RAG directo vs Agente) con juez '{args.modelo_juez}'...")
    evaluaciones_calidad: list[dict] = []
    for idx, item in enumerate(preguntas, start=1):
        qid = item["id"]
        if qid in ya_juzgadas:
            registro_cal = ya_juzgadas[qid]
            evaluaciones_calidad.append(registro_cal)
            print(
                f"  [{idx:2d}/{len(preguntas)}] {qid} (caché): "
                f"RAG directo={registro_cal['rag_directo']['clasificacion']:<10} | "
                f"Agente={registro_cal['agente']['clasificacion']:<10}"
            )
            continue

        veredicto = juzgar_par_respuestas(
            client=cliente_groq,
            modelo_juez=args.modelo_juez,
            item_pregunta=item,
            respuesta_rag_directo=respuestas_rag_directo[qid],
            respuesta_agente=turnos_por_id[qid].respuesta,
        )
        registro_cal = {
            "id": qid,
            "en_dominio": item["en_dominio"],
            "tipo": item["tipo"],
            "pregunta": item["pregunta"],
            "respuesta_referencia": item["respuesta_referencia"],
            "respuesta_rag_directo": respuestas_rag_directo[qid],
            "respuesta_agente": turnos_por_id[qid].respuesta,
            "consultas_agente": turnos_por_id[qid].consultas_formuladas,
            "rag_directo": veredicto["rag_directo"],
            "agente": veredicto["agente"],
        }
        evaluaciones_calidad.append(registro_cal)
        # Guarda el avance tras cada pregunta para poder reanudar ante interrupciones de API
        RUTA_CALIDAD_JSON.write_text(
            json.dumps(
                {"modelo_juez": args.modelo_juez, "detalles": evaluaciones_calidad},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"  [{idx:2d}/{len(preguntas)}] {qid}: "
            f"RAG directo={veredicto['rag_directo']['clasificacion']:<10} | "
            f"Agente={veredicto['agente']['clasificacion']:<10}"
        )

    ev_dom = [e for e in evaluaciones_calidad if e["en_dominio"]]
    ev_fue = [e for e in evaluaciones_calidad if not e["en_dominio"]]
    resumen_calidad = {
        "total": {
            "rag_directo": resumir_conteo_calidad(evaluaciones_calidad, "rag_directo"),
            "agente": resumir_conteo_calidad(evaluaciones_calidad, "agente"),
        },
        "en_dominio": {
            "rag_directo": resumir_conteo_calidad(ev_dom, "rag_directo"),
            "agente": resumir_conteo_calidad(ev_dom, "agente"),
        },
        "fuera_dominio": {
            "rag_directo": resumir_conteo_calidad(ev_fue, "rag_directo"),
            "agente": resumir_conteo_calidad(ev_fue, "agente"),
        },
    }

    generar_grafica_fase3(
        top_k=top_k,
        ev_directo=ev_directo,
        ev_agente_efectivo=ev_agente_efectivo,
        ev_agente_top_k=ev_agente_top_k,
        resumen_calidad_total=resumen_calidad["total"],
        modelo_juez=args.modelo_juez,
    )

    guardar_informe_fase3(
        config_chunking=config_chunking,
        modelo_llm=modelo_agente,
        top_k=top_k,
        preguntas=preguntas,
        turnos_por_id=turnos_por_id,
        ev_directo=ev_directo,
        ev_agente_top_k=ev_agente_top_k,
        ev_agente_efectivo=ev_agente_efectivo,
        resumen_calidad=resumen_calidad,
        evaluaciones_calidad=evaluaciones_calidad,
        traza_seguimiento=traza_seguimiento,
        modelo_juez=args.modelo_juez,
    )

    RUTA_CALIDAD_JSON.write_text(
        json.dumps(
            {
                "modelo_juez": args.modelo_juez,
                "resumen": resumen_calidad,
                "detalles": evaluaciones_calidad,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    dom_items = [p for p in preguntas if p["en_dominio"]]
    fue_items = [p for p in preguntas if not p["en_dominio"]]
    RUTA_RESULTADOS_JSON.write_text(
        json.dumps(
            {
                "configuracion_chunking": config_chunking,
                "modelo_llm": modelo_agente,
                "modelo_juez": args.modelo_juez,
                "top_k": top_k,
                "decision_buscar": {
                    "en_dominio": {
                        "busco": sum(1 for p in dom_items if turnos_por_id[p["id"]].uso_herramienta),
                        "total": len(dom_items),
                    },
                    "fuera_dominio": {
                        "busco": sum(1 for p in fue_items if turnos_por_id[p["id"]].uso_herramienta),
                        "total": len(fue_items),
                    },
                },
                "recall_pregunta_original": ev_directo,
                "recall_agente_top_k": ev_agente_top_k,
                "recall_agente_efectivo": ev_agente_efectivo,
                "resumen_calidad": resumen_calidad,
                "seguimiento_multiturno": traza_seguimiento,
                "turnos_agente": registros_turnos_json,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nResultados de la Fase 3 guardados en '{DIR_RESULTADOS}':")
    print(f"  - Gráfica comparativa : {RUTA_GRAFICA_FASE3}")
    print(f"  - Informe en Markdown : {RUTA_INFORME_MD}")
    print(f"  - Calidad detallada   : {RUTA_CALIDAD_JSON}")
    print(f"  - Datos completos     : {RUTA_RESULTADOS_JSON}")


if __name__ == "__main__":
    main()
