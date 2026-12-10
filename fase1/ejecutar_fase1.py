"""Entrenamiento del tokenizador BPE con Wikipedia en español y comparativa sobre el corpus UAH."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from fase1.bpe_tokenizer import ByteLevelBPETokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_CORPUS_COMPLETO = RAIZ_PROYECTO / "Corpus" / "corpus_completo.txt"
DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados"
CACHE_WIKI_JSON = DIR_RESULTADOS / "wiki_es_articulos.json"
RUTA_MODELO_BPE = DIR_RESULTADOS / "bpe_es_8000.json"
RUTA_GRAFICA_CURVA = DIR_RESULTADOS / "curva_vocabulario_bpe.png"
RUTA_GRAFICA_EXTRAP = DIR_RESULTADOS / "extrapolacion_vocabulario.png"
RUTA_INFORME_MD = DIR_RESULTADOS / "informe_fase1.md"
RUTA_DATOS_JSON = DIR_RESULTADOS / "resultados_fase1.json"

TAMANOS_VOCABULARIO = [1000, 2000, 4000, 6000, 8000]

EJEMPLOS_DOMINIO_UAH: list[tuple[str, str]] = [
    ("Término del dominio", "preinscripción"),
    ("Término del dominio", "extracurriculares"),
    ("Término del dominio", "reconocimiento"),
    ("Siglas y nombres propios", "ECTS"),
    ("Siglas y nombres propios", "e-BUAH"),
    ("Siglas y nombres propios", "DEPORDES"),
    ("Siglas y nombres propios", "Universidad de Alcalá"),
    ("Cifras e importes", "250 €"),
    ("Cifras e importes", "120 ECTS"),
    ("Fechas", "30/06/2026"),
    ("Fechas", "29 de julio de 2022"),
    (
        "Frase del corpus",
        "El TFM podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30.",
    ),
]


def cargar_corpus_dominio_uah() -> str:
    """Lee el corpus limpio unido desde `Corpus/corpus_completo.txt`."""
    if not RUTA_CORPUS_COMPLETO.exists():
        raise FileNotFoundError(
            f"No se encontró '{RUTA_CORPUS_COMPLETO}'. "
            "Ejecuta primero: python preparar_corpus_uah.py"
        )
    return RUTA_CORPUS_COMPLETO.read_text(encoding="utf-8").strip()


def obtener_articulos_wikipedia(num_articulos: int, forzar_descarga: bool = False) -> list[str]:
    """Descarga en streaming los primeros artículos de Wikipedia en español y los guarda en caché."""
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    if CACHE_WIKI_JSON.exists() and not forzar_descarga:
        articulos = json.loads(CACHE_WIKI_JSON.read_text(encoding="utf-8"))
        if len(articulos) >= num_articulos:
            print(
                f"Cargados {num_articulos} artículos de Wikipedia desde caché "
                f"({CACHE_WIKI_JSON.name})."
            )
            return articulos[:num_articulos]

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Falta la librería 'datasets'. Instálala con: python -m pip install datasets"
        ) from exc

    print(
        f"Descargando en streaming {num_articulos} artículos de 'wikimedia/wikipedia' "
        "(configuración '20231101.es')..."
    )
    # streaming=True evita descargar toda la Wikipedia en español y toma solo los primeros artículos con islice
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.es",
        split="train",
        streaming=True,
    )
    articulos = [muestra["text"] for muestra in islice(ds, num_articulos) if muestra.get("text")]
    CACHE_WIKI_JSON.write_text(
        json.dumps(articulos, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Guardados {len(articulos)} artículos en {CACHE_WIKI_JSON}.")
    return articulos


def verificar_round_trip(tok: ByteLevelBPETokenizer, corpus_uah: str) -> None:
    """Comprueba que `decode(encode(texto))` devuelve exactamente el texto original."""
    pruebas = [
        "",
        "Evaluación académica en la Universidad de Alcalá: ¡Matrícula de Honor!",
        "Espacios   múltiples,\ttabuladores\ny varios\n\nsaltos de línea.",
        "Reserva de 250 € (100% válido) — caracteres Unicode: ñ, ü, ç, 🎓📚.",
        corpus_uah,
    ]
    for texto in pruebas:
        recuperado = tok.decode(tok.encode(texto))
        if recuperado != texto:
            raise AssertionError("Fallo en round-trip: decode(encode(texto)) != texto")
    print("[OK] Verificación superada: decode(encode(texto)) == texto en todos los casos.")


def ajustar_y_extrapolar_vocabulario(
    tamanos: list[int],
    tokens_totales: list[int],
    tokens_objetivo_llm: int,
) -> dict[str, float]:
    """
    Ajusta una curva T(V) = a * V^(-b) + c por mínimos cuadrados y estima qué tamaño
    de vocabulario necesita el BPE propio para igualar el número de tokens del modelo.
    """
    v_arr = np.array(tamanos, dtype=float)
    t_arr = np.array(tokens_totales, dtype=float)

    # La asíntota inferior `c` debe quedar por debajo del objetivo para poder invertir T(V) = a * V^(-b) + c
    cota_superior_c = 0.96 * min(float(t_arr.min()), float(tokens_objetivo_llm))
    mejor_error = float("inf")
    mejor_params: tuple[float, float, float] | None = None

    # Barrido en el exponente `b` para resolver `a` y `c` de forma lineal mediante mínimos cuadrados
    for b in np.linspace(0.05, 1.50, 800):
        x = v_arr ** (-b)
        matriz = np.column_stack([x, np.ones_like(x)])
        (a, c), *_ = np.linalg.lstsq(matriz, t_arr, rcond=None)

        if c < 0.0:
            c = 0.0
            a = float(np.dot(x, t_arr) / np.dot(x, x))
        elif c > cota_superior_c:
            c = cota_superior_c
            a = float(np.dot(x, t_arr - c) / np.dot(x, x))

        if a <= 0:
            continue

        pred = a * x + c
        error = float(np.sum((pred - t_arr) ** 2))
        if error < mejor_error:
            mejor_error = error
            mejor_params = (float(a), float(b), float(c))

    assert mejor_params is not None, "No se pudo ajustar la curva de extrapolación."
    a_opt, b_opt, c_opt = mejor_params

    ss_tot = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    r2 = 1.0 - (mejor_error / ss_tot) if ss_tot > 0 else 1.0
    # Despeja V en la curva ajustada para el número de tokens que produce el modelo de referencia
    vocab_estimado = (a_opt / (tokens_objetivo_llm - c_opt)) ** (1.0 / b_opt)

    return {
        "a": a_opt,
        "b": b_opt,
        "c": c_opt,
        "r2": r2,
        "vocab_estimado": float(round(vocab_estimado)),
    }


def generar_graficas(
    tamanos: list[int],
    tokens_bpe: list[int],
    nombre_llm: str,
    tokens_llm: int,
    vocab_llm: int,
    ajuste: dict[str, float],
) -> None:
    """Genera las gráficas de tokens por tamaño de vocabulario y la curva de extrapolación."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'matplotlib'. Instálalo con: python -m pip install matplotlib"
        ) from exc

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    ax.plot(
        tamanos,
        tokens_bpe,
        marker="o",
        linewidth=2.2,
        color="#1f6feb",
        label="Tokenizador BPE propio (entrenado en español)",
    )
    for v, tok_count in zip(tamanos, tokens_bpe):
        ax.annotate(
            f"{tok_count:,}",
            (v, tok_count),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.5,
        )

    ax.axhline(
        tokens_llm,
        color="#d9534f",
        linestyle="--",
        linewidth=1.6,
        label=f"{nombre_llm} (vocab={vocab_llm:,}) → {tokens_llm:,} tokens",
    )
    ax.set_title("Tokens producidos sobre el corpus UAH según el tamaño de vocabulario")
    ax.set_xlabel("Tamaño del vocabulario BPE (número de tokens)")
    ax.set_ylabel("Número total de tokens en el corpus del dominio")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA_CURVA)
    plt.close(fig)

    v_est = ajuste["vocab_estimado"]
    v_min_plot = min(tamanos[0], v_est * 0.85)
    v_max_plot = max(tamanos[-1] * 1.5, v_est * 1.25)
    v_curva = np.linspace(v_min_plot, v_max_plot, 400)
    t_curva = ajuste["a"] * (v_curva ** (-ajuste["b"])) + ajuste["c"]

    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=160)
    ax.scatter(
        tamanos,
        tokens_bpe,
        color="#1f6feb",
        s=55,
        zorder=4,
        label="Mediciones reales BPE propio",
    )
    ax.plot(
        v_curva,
        t_curva,
        color="#2ea043",
        linewidth=2.0,
        label=(
            f"Ajuste $T(V) = a \\cdot V^{{-b}} + c$ "
            f"($R^2 = {ajuste['r2']:.4f}$)"
        ),
    )
    ax.axhline(
        tokens_llm,
        color="#d9534f",
        linestyle="--",
        linewidth=1.5,
        label=f"Objetivo {nombre_llm}: {tokens_llm:,} tokens",
    )
    ax.axvline(
        v_est,
        color="#8250df",
        linestyle=":",
        linewidth=1.7,
        label=f"Vocabulario estimado BPE español: ~{int(v_est):,} tokens",
    )
    ax.scatter([v_est], [tokens_llm], color="#8250df", s=70, zorder=5)

    ax.set_title("Extrapolación del tamaño de vocabulario necesario en español")
    ax.set_xlabel("Tamaño del vocabulario (tokens)")
    ax.set_ylabel("Número total de tokens en el corpus UAH")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RUTA_GRAFICA_EXTRAP)
    plt.close(fig)


def tokenizar_legible_hf(tok_hf, texto: str) -> list[str]:
    """Decodifica cada token ID por separado para evitar símbolos internos como Ġ."""
    ids = tok_hf.encode(texto, add_special_tokens=False)
    return [tok_hf.decode([tid]) for tid in ids]


def guardar_informe_markdown(
    num_articulos_wiki: int,
    palabras_corpus: int,
    caracteres_corpus: int,
    resultados_bpe: list[dict],
    nombre_llm: str,
    vocab_llm: int,
    tokens_llm: int,
    ratio_llm: float,
    ajuste: dict[str, float],
    comparativa_ejemplos: list[dict],
) -> None:
    """Redacta el informe Markdown con métricas globales, extrapolación y ejemplos de tokenización."""
    v_est = int(ajuste["vocab_estimado"])
    lineas = [
        "# Resultados Experimentales — Fase 1: Tokenizador Byte-Level BPE",
        "",
        "## 1. Datos de entrenamiento y evaluación",
        f"- **Corpus de entrenamiento BPE:** {num_articulos_wiki} artículos de Wikipedia en español (`wikimedia/wikipedia`, `20231101.es`).",
        f"- **Corpus del dominio (Normativa Máster UAH):** {palabras_corpus:,} palabras ({caracteres_corpus:,} caracteres).",
        f"- **Modelo LLM de referencia:** `{nombre_llm}` (tamaño de vocabulario oficial: {vocab_llm:,} tokens).",
        "",
        "## 2. Comparativa global de tokens sobre el corpus del dominio",
        "",
        "| Tokenizador | Tamaño vocabulario | Tokens totales (corpus UAH) | Media tokens / palabra |",
        "| :--- | :---: | :---: | :---: |",
    ]

    for r in resultados_bpe:
        lineas.append(
            f"| BPE propio (español) | {r['vocab_size']:,} | {r['tokens_totales']:,} | "
            f"{r['tokens_por_palabra']:.3f} |"
        )
    lineas.append(
        f"| **`{nombre_llm}`** | **{vocab_llm:,}** | **{tokens_llm:,}** | **{ratio_llm:.3f}** |"
    )

    lineas.extend(
        [
            "",
            "## 3. Extrapolación del tamaño de vocabulario",
            (
                f"- Curva ajustada sobre los puntos del BPE propio: "
                f"$T(V) = {ajuste['a']:.2f} \\cdot V^{{-{ajuste['b']:.4f}}} + {ajuste['c']:.1f}$ "
                f"($R^2 = {ajuste['r2']:.5f}$)."
            ),
            (
                f"- **Estimación extrapolada:** Para producir aproximadamente **{tokens_llm:,} tokens** "
                f"(igualando a `{nombre_llm}`), nuestro tokenizador BPE dedicado al español necesitaría "
                f"un vocabulario de aproximadamente **{v_est:,} tokens** (frente a los {vocab_llm:,} del modelo)."
            ),
            "",
            "## 4. División de ejemplos del dominio UAH",
            "",
            f"| Categoría | Texto original | BPE propio (1.000) | BPE propio (8.000) | `{nombre_llm}` |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for ej in comparativa_ejemplos:
        bpe_1k = "`" + "`, `".join(ej["bpe_1000"]) + "`"
        bpe_8k = "`" + "`, `".join(ej["bpe_8000"]) + "`"
        llm_toks = "`" + "`, `".join(ej["llm"]) + "`"
        lineas.append(
            f"| {ej['categoria']} | `{ej['texto']}` | {bpe_1k} ({len(ej['bpe_1000'])}) | "
            f"{bpe_8k} ({len(ej['bpe_8000'])}) | {llm_toks} ({len(ej['llm'])}) |"
        )

    lineas.extend(
        [
            "",
            "## 5. Notas sobre el tamaño de vocabulario en LLMs actuales",
            "1. **Cobertura multilingüe y múltiples alfabetos:** Un LLM generalista reparte su vocabulario entre decenas de lenguas y sistemas de escritura (latino, CJK, árabe, cirílico...).",
            "2. **Código fuente y formatos estructurados:** Buena parte del vocabulario se dedica a palabras clave de programación, indentación, operadores, JSON/HTML y LaTeX.",
            "3. **Longitud de secuencia frente a matriz de embeddings:** Más vocabulario reduce la longitud de secuencia $L$ y el coste en atención/KV-cache, a cambio de ampliar las capas de entrada/salida, cuyo peso relativo en modelos grandes (27B–120B) es pequeño.",
            "",
        ]
    )

    RUTA_INFORME_MD.write_text("\n".join(lineas), encoding="utf-8")


def main() -> None:
    """Orquesta el entrenamiento BPE, la verificación round-trip y la comparativa frente al LLM."""
    parser = argparse.ArgumentParser(
        description="Entrena el tokenizador BPE y ejecuta las comparativas de la Fase 1."
    )
    parser.add_argument(
        "--num-articulos",
        type=int,
        default=350,
        help="Artículos de Wikipedia en español para entrenar BPE (por defecto 350).",
    )
    parser.add_argument(
        "--modelo-hf",
        type=str,
        default="Qwen/Qwen3.8-27B",
        help="Modelo en Hugging Face con el que comparar el tokenizador.",
    )
    parser.add_argument(
        "--reentrenar",
        action="store_true",
        help="Fuerza reentrenar el BPE aunque ya exista el modelo guardado.",
    )
    args = parser.parse_args()

    if args.num_articulos < 300:
        raise ValueError("Se necesitan al menos 300 artículos de Wikipedia en español.")

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    corpus_uah = cargar_corpus_dominio_uah()
    palabras_uah = len(corpus_uah.split())
    print(
        f"Corpus del dominio UAH cargado: {palabras_uah:,} palabras "
        f"({len(corpus_uah):,} caracteres).\n"
    )

    max_vocab = max(TAMANOS_VOCABULARIO)
    if RUTA_MODELO_BPE.exists() and not args.reentrenar:
        print(f"Cargando tokenizador BPE desde {RUTA_MODELO_BPE}...")
        tok_maestro = ByteLevelBPETokenizer.cargar(RUTA_MODELO_BPE)
    else:
        articulos_wiki = obtener_articulos_wikipedia(args.num_articulos)
        tok_maestro = ByteLevelBPETokenizer()
        tok_maestro.entrenar(articulos_wiki, vocab_size=max_vocab, mostrar_progreso=True)
        tok_maestro.guardar(RUTA_MODELO_BPE)
        print(f"Tokenizador guardado en {RUTA_MODELO_BPE}.\n")

    verificar_round_trip(tok_maestro, corpus_uah)

    print("\nEvaluando tamaños de vocabulario BPE propio sobre el corpus UAH:")
    resultados_bpe: list[dict] = []
    tokenizadores_por_tamano: dict[int, ByteLevelBPETokenizer] = {}

    for tam in TAMANOS_VOCABULARIO:
        # Al truncar las fusiones aprendidas del modelo de 8.000 se obtienen los tamaños menores sin reentrenar
        sub_tok = tok_maestro.con_tamano_vocabulario(tam)
        tokenizadores_por_tamano[tam] = sub_tok
        ids = sub_tok.encode(corpus_uah)
        num_tokens = len(ids)
        ratio = num_tokens / palabras_uah
        resultados_bpe.append(
            {
                "vocab_size": tam,
                "tokens_totales": num_tokens,
                "tokens_por_palabra": round(ratio, 4),
            }
        )
        print(
            f"  Vocabulario {tam:5,d} -> {num_tokens:6,d} tokens totales | "
            f"{ratio:.3f} tokens/palabra"
        )

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'transformers'. Instálalo con: python -m pip install transformers"
        ) from exc

    print(f"\nCargando tokenizador oficial del modelo '{args.modelo_hf}'...")
    try:
        tok_llm = AutoTokenizer.from_pretrained(args.modelo_hf)
    except Exception as exc:
        if args.modelo_hf == "Qwen/Qwen3.8-27B":
            print(
                f"  [Aviso] No se pudo cargar '{args.modelo_hf}' ({exc}). "
                "Probando con 'openai/gpt-oss-120b'..."
            )
            args.modelo_hf = "openai/gpt-oss-120b"
            tok_llm = AutoTokenizer.from_pretrained(args.modelo_hf)
        else:
            raise

    # Se omiten tokens especiales (BOS/EOS) para medir solo la segmentación del texto del corpus
    ids_llm = tok_llm.encode(corpus_uah, add_special_tokens=False)
    tokens_llm = len(ids_llm)
    ratio_llm = tokens_llm / palabras_uah
    vocab_llm = len(tok_llm)
    print(
        f"  Modelo {args.modelo_hf} (vocab={vocab_llm:,}) -> "
        f"{tokens_llm:,} tokens totales | {ratio_llm:.3f} tokens/palabra"
    )

    tamanos_lista = [r["vocab_size"] for r in resultados_bpe]
    conteos_lista = [r["tokens_totales"] for r in resultados_bpe]
    ajuste = ajustar_y_extrapolar_vocabulario(tamanos_lista, conteos_lista, tokens_llm)
    print(
        f"\nExtrapolación (R² = {ajuste['r2']:.4f}):\n"
        f"  Vocabulario estimado en español: ~{int(ajuste['vocab_estimado']):,} tokens "
        f"para igualar los {tokens_llm:,} tokens de {args.modelo_hf}."
    )

    tok_1k = tokenizadores_por_tamano[1000]
    tok_8k = tokenizadores_por_tamano[8000]
    comparativa_ejemplos: list[dict] = []

    print("\nEjemplos de tokenización sobre términos del dominio UAH:")
    for categoria, texto_ej in EJEMPLOS_DOMINIO_UAH:
        div_1k = tok_1k.tokenizar_legible(texto_ej)
        div_8k = tok_8k.tokenizar_legible(texto_ej)
        div_llm = tokenizar_legible_hf(tok_llm, texto_ej)
        comparativa_ejemplos.append(
            {
                "categoria": categoria,
                "texto": texto_ej,
                "bpe_1000": div_1k,
                "bpe_8000": div_8k,
                "llm": div_llm,
            }
        )
        print(f"  [{categoria}] {texto_ej!r}")
        print(f"    BPE 1.000 ({len(div_1k):2d}): {div_1k}")
        print(f"    BPE 8.000 ({len(div_8k):2d}): {div_8k}")
        print(f"    LLM       ({len(div_llm):2d}): {div_llm}")

    generar_graficas(
        tamanos=tamanos_lista,
        tokens_bpe=conteos_lista,
        nombre_llm=args.modelo_hf,
        tokens_llm=tokens_llm,
        vocab_llm=vocab_llm,
        ajuste=ajuste,
    )
    guardar_informe_markdown(
        num_articulos_wiki=args.num_articulos,
        palabras_corpus=palabras_uah,
        caracteres_corpus=len(corpus_uah),
        resultados_bpe=resultados_bpe,
        nombre_llm=args.modelo_hf,
        vocab_llm=vocab_llm,
        tokens_llm=tokens_llm,
        ratio_llm=ratio_llm,
        ajuste=ajuste,
        comparativa_ejemplos=comparativa_ejemplos,
    )

    RUTA_DATOS_JSON.write_text(
        json.dumps(
            {
                "modelo_referencia": args.modelo_hf,
                "vocab_modelo_referencia": vocab_llm,
                "tokens_modelo_referencia": tokens_llm,
                "tokens_por_palabra_modelo": round(ratio_llm, 4),
                "resultados_bpe": resultados_bpe,
                "extrapolacion": ajuste,
                "ejemplos": comparativa_ejemplos,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nResultados guardados en {DIR_RESULTADOS}")


if __name__ == "__main__":
    main()
