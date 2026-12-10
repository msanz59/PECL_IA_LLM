"""Carga del conjunto de evaluación y cálculo de Recall@k con soporte para fragmentos partidos."""

from __future__ import annotations

import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CONJUNTO_EVALUACION = RAIZ_PROYECTO / "Corpus" / "conjunto_evaluacion.json"

# Umbral de cobertura de caracteres exigido para dar un fragmento de referencia por recuperado
UMBRAL_COBERTURA_DEFAULT = 0.80


def cargar_conjunto_evaluacion(ruta: Path = RUTA_CONJUNTO_EVALUACION) -> list[dict]:
    """Carga desde JSON la lista de preguntas de evaluación con sus fragmentos de referencia."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el conjunto de evaluación en '{ruta}'.")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return list(datos["preguntas"])


def normalizar_espacios(texto: str) -> str:
    """Colapsa saltos de línea y espacios múltiples en un único espacio para comparar textos."""
    return " ".join(texto.split())


def calcular_cobertura_fragmento(
    fragmento_ref: dict,
    chunks_recuperados: list[dict],
) -> tuple[float, bool]:
    """
    Calcula qué fracción de caracteres del fragmento de referencia queda cubierta por los
    chunks recuperados del mismo documento.

    Devuelve `(cobertura, recuperado_en_varios_chunks)`:
    - Si el fragmento entero aparece dentro de un único chunk, devuelve `(1.0, False)`.
    - Si el chunking partió el fragmento en dos o más chunks, marca los tramos contiguos
      significativos (>= 25% del fragmento o >= 45 caracteres) presentes en cada chunk
      recuperado y mide la cobertura acumulada sobre el total de caracteres del fragmento.
    """
    doc_esperado = fragmento_ref["documento"]
    ref_norm = normalizar_espacios(fragmento_ref["texto"])
    if not ref_norm:
        return 1.0, False

    # Filtra primero por el documento esperado para evitar falsas coincidencias en otros reglamentos
    chunks_mismo_doc = [
        normalizar_espacios(c["texto"])
        for c in chunks_recuperados
        if c.get("documento") == doc_esperado
    ]
    if not chunks_mismo_doc:
        return 0.0, False

    # Vía rápida: el fragmento de referencia está íntegro dentro de un solo chunk
    for c_txt in chunks_mismo_doc:
        if ref_norm in c_txt:
            return 1.0, False

    n_ref = len(ref_norm)
    min_bloque = min(45, max(20, int(n_ref * 0.25)))
    # Máscara booleana sobre el fragmento para sumar tramos de varios chunks sin contar dos veces solapamientos
    cubierto = bytearray(n_ref)
    chunks_contribuyentes = 0

    for c_txt in chunks_mismo_doc:
        aporto = False
        # autojunk=False evita que SequenceMatcher ignore palabras frecuentes de la normativa
        matcher = SequenceMatcher(None, ref_norm, c_txt, autojunk=False)
        for bloque in matcher.get_matching_blocks():
            if bloque.size >= min_bloque:
                cubierto[bloque.a : bloque.a + bloque.size] = b"\x01" * bloque.size
                aporto = True
        if aporto:
            chunks_contribuyentes += 1

    cobertura = sum(cubierto) / n_ref
    return cobertura, chunks_contribuyentes >= 2


def evaluar_pregunta_retrieval(
    pregunta_item: dict,
    chunks_recuperados: list[dict],
    umbral_cobertura: float = UMBRAL_COBERTURA_DEFAULT,
) -> dict:
    """
    Evalúa si los `k` chunks recuperados aciertan una pregunta del dominio.
    En preguntas con varios fragmentos de referencia, solo cuenta como acierto si se
    recuperan TODOS ellos superando `umbral_cobertura`.
    """
    detalles_fragmentos: list[dict] = []
    for frag in pregunta_item["fragmentos_referencia"]:
        cobertura, partido = calcular_cobertura_fragmento(frag, chunks_recuperados)
        recuperado = cobertura >= umbral_cobertura
        detalles_fragmentos.append(
            {
                "documento": frag["documento"],
                "cobertura": round(cobertura, 4),
                "recuperado": recuperado,
                "recuperado_entre_varios_chunks": bool(recuperado and partido),
            }
        )

    # Exige que todos los fragmentos requeridos superen el umbral (clave en preguntas multiparte)
    acierto = all(d["recuperado"] for d in detalles_fragmentos)
    return {
        "id": pregunta_item["id"],
        "tipo": pregunta_item["tipo"],
        "pregunta": pregunta_item["pregunta"],
        "num_fragmentos_ref": len(detalles_fragmentos),
        "acierto": acierto,
        "fragmentos": detalles_fragmentos,
    }


def evaluar_recall_at_k(
    funcion_busqueda: Callable[[str, int], list[dict]],
    preguntas: list[dict],
    top_k: int = 5,
    umbral_cobertura: float = UMBRAL_COBERTURA_DEFAULT,
) -> dict:
    """
    Calcula Recall@k exclusivamente sobre las preguntas del dominio, tanto global
    como desglosado por tipo de pregunta.
    """
    # Excluye preguntas fuera de dominio porque no tienen fragmentos de referencia en el corpus
    preguntas_dominio = [p for p in preguntas if p.get("en_dominio", True)]
    detalles: list[dict] = []
    por_tipo: dict[str, list[bool]] = defaultdict(list)
    casos_partidos_recuperados = 0

    for item in preguntas_dominio:
        chunks = funcion_busqueda(item["pregunta"], top_k)
        res = evaluar_pregunta_retrieval(item, chunks, umbral_cobertura=umbral_cobertura)
        detalles.append(res)
        por_tipo[item["tipo"]].append(res["acierto"])
        for f in res["fragmentos"]:
            if f["recuperado_entre_varios_chunks"]:
                casos_partidos_recuperados += 1

    total = len(detalles)
    aciertos = sum(1 for d in detalles if d["acierto"])
    recall_global = aciertos / total if total else 0.0

    desglose_tipos = {
        tipo: {
            "aciertos": sum(lista),
            "total": len(lista),
            "recall": round(sum(lista) / len(lista), 4) if lista else 0.0,
        }
        for tipo, lista in por_tipo.items()
    }

    return {
        "top_k": top_k,
        "umbral_cobertura": umbral_cobertura,
        "aciertos": aciertos,
        "total_preguntas_dominio": total,
        "recall_at_k": round(recall_global, 4),
        "fragmentos_partidos_recuperados": casos_partidos_recuperados,
        "por_tipo": desglose_tipos,
        "detalles": detalles,
    }
