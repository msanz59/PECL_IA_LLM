"""
Script completo de experimentación para la Fase 1 de la PECL:
1. Descarga en streaming >= 300 artículos de Wikipedia en español (`wikimedia/wikipedia`,
   configuración `20231101.es`) y los guarda en caché local para reproducibilidad rápida.
2. Entrena desde cero el tokenizador Byte-Level BPE propio hasta 8.000 tokens y obtiene
   exactamente los modelos para distintos tamaños de vocabulario (1.000, 2.000, 4.000,
   6.000 y 8.000 tokens).
3. Comprueba que `decode(encode(texto)) == texto` sin pérdida sobre casos extremos y
   sobre el corpus completo de normativa UAH.
4. Compara el tokenizador propio frente al del LLM de las fases siguientes
   (`Qwen/Qwen3.8-27B` por defecto, o `openai/gpt-oss-120b` con `--modelo-hf`):
   - Tokens totales y ratio medio de tokens por palabra sobre el corpus UAH.
   - Cómo divide cada tokenizador términos del dominio, siglas, cifras y fechas.
   - Gráfica del número de tokens frente al tamaño de vocabulario + extrapolación
     mediante ley de potencia ajustada por mínimos cuadrados.
5. Guarda las gráficas PNG y un informe en Markdown (`fase1/resultados/informe_fase1.md`)
   listo para incorporar a la memoria.

Ejecución desde la raíz del proyecto:
    python -m fase1.ejecutar_fase1
"""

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


# ==============================================================================
# RUTAS Y PARÁMETROS POR DEFECTO
# ==============================================================================

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_TEXTOS_UAH = RAIZ_PROYECTO / "Corpus" / "textos"
DIR_RESULTADOS = Path(__file__).resolve().parent / "resultados"
CACHE_WIKI_JSON = DIR_RESULTADOS / "wiki_es_articulos.json"
RUTA_MODELO_BPE = DIR_RESULTADOS / "bpe_es_8000.json"
RUTA_GRAFICA_CURVA = DIR_RESULTADOS / "curva_vocabulario_bpe.png"
RUTA_GRAFICA_EXTRAP = DIR_RESULTADOS / "extrapolacion_vocabulario.png"
RUTA_INFORME_MD = DIR_RESULTADOS / "informe_fase1.md"
RUTA_DATOS_JSON = DIR_RESULTADOS / "resultados_fase1.json"

# Tamaños de vocabulario a evaluar (incluye 1.000, 4.000 y 8.000 + dos intermedios)
TAMANOS_VOCABULARIO = [1000, 2000, 4000, 6000, 8000]

# Ejemplos reales del corpus de Normativa de Máster UAH por categoría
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


# ==============================================================================
# CARGA DEL CORPUS UAH Y DE WIKIPEDIA EN ESPAÑOL
# ==============================================================================

def cargar_corpus_dominio_uah() -> str:
    """
    Lee los documentos limpios de `Corpus/textos/*.txt` eliminando únicamente las
    líneas de metadatos iniciales (`# DOCUMENTO:`, `# FUENTE:`) para medir solo texto real.
    """
    archivos = sorted(RUTA_TEXTOS_UAH.glob("*.txt"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron textos en '{RUTA_TEXTOS_UAH}'. "
            "Ejecuta primero: python preparar_corpus_uah.py"
        )

    partes: list[str] = []
    for arch in archivos:
        lineas_limpias = [
            linea
            for linea in arch.read_text(encoding="utf-8").splitlines()
            if not linea.startswith("# DOCUMENTO:")
            and not linea.startswith("# ARCHIVO_ORIGEN:")
            and not linea.startswith("# FUENTE:")
        ]
        partes.append("\n".join(lineas_limpias).strip())

    return "\n\n".join(partes)


def obtener_articulos_wikipedia(num_articulos: int, forzar_descarga: bool = False) -> list[str]:
    """
    Descarga en streaming los primeros `num_articulos` (>= 300) de Wikipedia en español
    (`wikimedia/wikipedia`, `20231101.es`) y los guarda en caché local.
    """
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    if CACHE_WIKI_JSON.exists() and not forzar_descarga:
        articulos = json.loads(CACHE_WIKI_JSON.read_text(encoding="utf-8"))
        if len(articulos) >= num_articulos:
            print(
                f"Cargados {num_articulos} artículos de Wikipedia en español desde caché local "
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
    print(f"Guardados {len(articulos)} artículos en caché ({CACHE_WIKI_JSON}).")
    return articulos


# ==============================================================================
# VERIFICACIÓN DE CODIFICACIÓN / DECODIFICACIÓN EXACTA
# ==============================================================================

def verificar_round_trip(tok: ByteLevelBPETokenizer, corpus_uah: str) -> None:
    """Verifica `decode(encode(texto)) == texto` para textos variados y todo el corpus."""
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
    print("[OK] Verificación exacta superada: decode(encode(texto)) == texto en todos los casos.")


# ==============================================================================
# EXTRAPOLACIÓN MATEMÁTICA DEL TAMAÑO DE VOCABULARIO
# ==============================================================================

def ajustar_y_extrapolar_vocabulario(
    tamanos: list[int],
    tokens_totales: list[int],
    tokens_objetivo_llm: int,
) -> dict[str, float]:
    """
    Ajusta una curva de compresión tipo ley de potencia con asíntota:
        T(V) = a * V^(-b) + c
    mediante búsqueda fina en `b` y mínimos cuadrados lineales exactos en `(a, c)`.
    Despeja qué tamaño de vocabulario `V*` necesita el BPE propio para igualar `tokens_objetivo_llm`.
    """
    v_arr = np.array(tamanos, dtype=float)
    t_arr = np.array(tokens_totales, dtype=float)

    cota_superior_c = 0.96 * min(float(t_arr.min()), float(tokens_objetivo_llm))
    mejor_error = float("inf")
    mejor_params: tuple[float, float, float] | None = None

    for b in np.linspace(0.05, 1.50, 800):
        x = v_arr ** (-b)
        # Resolver [x, 1] * [a, c]^T = t_arr por mínimos cuadrados
        matriz = np.column_stack([x, np.ones_like(x)])
        (a, c), *_ = np.linalg.lstsq(matriz, t_arr, rcond=None)

        # Restringir `c` a un rango físicamente válido [0, cota_superior_c]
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

    # Calcular R^2 del ajuste
    ss_tot = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    r2 = 1.0 - (mejor_error / ss_tot) if ss_tot > 0 else 1.0

    # Despejar V* tal que: a * (V*)^(-b) + c = tokens_objetivo_llm
    vocab_estimado = (a_opt / (tokens_objetivo_llm - c_opt)) ** (1.0 / b_opt)

    return {
        "a": a_opt,
        "b": b_opt,
        "c": c_opt,
        "r2": r2,
        "vocab_estimado": float(round(vocab_estimado)),
    }


# ==============================================================================
# GENERACIÓN DE GRÁFICAS E INFORME
# ==============================================================================

def generar_graficas(
    tamanos: list[int],
    tokens_bpe: list[int],
    nombre_llm: str,
    tokens_llm: int,
    vocab_llm: int,
    ajuste: dict[str, float],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Falta 'matplotlib'. Instálalo con: python -m pip install matplotlib"
        ) from exc

    # 1) Gráfica principal requerida: Tamaño de vocabulario vs nº de tokens en el corpus UAH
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

    # 2) Gráfica con la tendencia extrapolada hasta alcanzar el número de tokens del LLM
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
    """Decodifica individualmente cada ID del tokenizador Hugging Face para verlo limpio."""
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
            "## 5. Argumentos clave para la pregunta teórica de la memoria",
            "*¿Por qué los LLM actuales usan vocabularios de cientos de miles de tokens si un vocabulario mucho menor dedicado al español logra un número de tokens parecido?*",
            "",
            "1. **Cobertura multilingüe y múltiples alfabetos:** Un LLM generalista (`Qwen3`, `gpt-oss`, etc.) no solo procesa español; reparte su presupuesto de tokens entre decenas de lenguas (inglés, español, chino CJK, japonés, árabe, ruso, hindi...). Sin un vocabulario grande (~150k–200k), los idiomas distintos del inglés sufren fragmentación excesiva, encareciendo la inferencia y reduciendo la ventana de contexto efectiva.",
            "2. **Código fuente, matemáticas y formatos estructurados:** Gran parte del vocabulario moderno reserva tokens para palabras clave de programación, secuencias de espacios de indentación, operadores, JSON/HTML y notación LaTeX.",
            "3. **Compromiso eficiencia de secuencia vs. matriz de embeddings:** Un vocabulario mayor acorta la longitud de secuencia $L$ (ahorrando cómputo cuadrático en atención y memoria KV-cache en generación), a cambio de aumentar el tamaño de las matrices `embed_tokens` y `lm_head`, coste que en modelos de decenas de miles de millones de parámetros (27B–120B) resulta marginal.",
            "",
        ]
    )

    RUTA_INFORME_MD.write_text("\n".join(lineas), encoding="utf-8")


# ==============================================================================
# PUNTO DE ENTRADA PRINCIPAL
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta el entrenamiento y los experimentos completos de la Fase 1."
    )
    parser.add_argument(
        "--num-articulos",
        type=int,
        default=350,
        help="Artículos de Wikipedia en español para entrenar BPE (mínimo 300; por defecto 350).",
    )
    parser.add_argument(
        "--modelo-hf",
        type=str,
        default="Qwen/Qwen3.8-27B",
        help="Modelo en Hugging Face para comparar tokenizador (ej. 'Qwen/Qwen3.8-27B' o 'openai/gpt-oss-120b').",
    )
    parser.add_argument(
        "--reentrenar",
        action="store_true",
        help="Fuerza reentrenar el BPE aunque ya exista `fase1/resultados/bpe_es_8000.json`.",
    )
    args = parser.parse_args()

    if args.num_articulos < 300:
        raise ValueError("El enunciado exige al menos 300 artículos de Wikipedia en español.")

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    # 1. Cargar corpus del dominio UAH
    corpus_uah = cargar_corpus_dominio_uah()
    palabras_uah = len(corpus_uah.split())
    print(
        f"Corpus del dominio UAH cargado: {palabras_uah:,} palabras "
        f"({len(corpus_uah):,} caracteres).\n"
    )

    # 2. Entrenar (o cargar) el tokenizador BPE propio hasta el máximo tamaño (8.000)
    max_vocab = max(TAMANOS_VOCABULARIO)
    if RUTA_MODELO_BPE.exists() and not args.reentrenar:
        print(f"Cargando tokenizador BPE ya entrenado desde {RUTA_MODELO_BPE}...")
        tok_maestro = ByteLevelBPETokenizer.cargar(RUTA_MODELO_BPE)
    else:
        articulos_wiki = obtener_articulos_wikipedia(args.num_articulos)
        tok_maestro = ByteLevelBPETokenizer()
        tok_maestro.entrenar(articulos_wiki, vocab_size=max_vocab, mostrar_progreso=True)
        tok_maestro.guardar(RUTA_MODELO_BPE)
        print(f"Tokenizador guardado en {RUTA_MODELO_BPE}.\n")

    # 3. Verificar codificación y decodificación sin pérdida
    verificar_round_trip(tok_maestro, corpus_uah)

    # 4. Evaluar todos los tamaños de vocabulario propios sobre el corpus UAH
    print("\nEvaluando tamaños de vocabulario BPE propio sobre el corpus UAH:")
    resultados_bpe: list[dict] = []
    tokenizadores_por_tamano: dict[int, ByteLevelBPETokenizer] = {}

    for tam in TAMANOS_VOCABULARIO:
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

    # 5. Cargar el tokenizador del LLM de referencia desde Hugging Face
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
                f"  [Aviso] No se pudo descargar '{args.modelo_hf}' ({exc}). "
                "Probando alternativa recomendada del enunciado: 'openai/gpt-oss-120b'..."
            )
            args.modelo_hf = "openai/gpt-oss-120b"
            tok_llm = AutoTokenizer.from_pretrained(args.modelo_hf)
        else:
            raise

    ids_llm = tok_llm.encode(corpus_uah, add_special_tokens=False)
    tokens_llm = len(ids_llm)
    ratio_llm = tokens_llm / palabras_uah
    vocab_llm = len(tok_llm)
    print(
        f"  Modelo {args.modelo_hf} (vocab={vocab_llm:,}) -> "
        f"{tokens_llm:,} tokens totales | {ratio_llm:.3f} tokens/palabra"
    )

    # 6. Extrapolación del tamaño de vocabulario necesario
    tamanos_lista = [r["vocab_size"] for r in resultados_bpe]
    conteos_lista = [r["tokens_totales"] for r in resultados_bpe]
    ajuste = ajustar_y_extrapolar_vocabulario(tamanos_lista, conteos_lista, tokens_llm)
    print(
        f"\nExtrapolación completada (R² = {ajuste['r2']:.4f}):\n"
        f"  El BPE propio en español necesitaría aproximadamente "
        f"~{int(ajuste['vocab_estimado']):,} tokens de vocabulario para igualar los "
        f"{tokens_llm:,} tokens de {args.modelo_hf}."
    )

    # 7. Comparar ejemplos concretos del dominio UAH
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

    # 8. Generar gráficas PNG e informe Markdown/JSON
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

    print("\n" + "=" * 80)
    print("FASE 1 COMPLETADA CON ÉXITO")
    print(f"  - Gráfica principal     : {RUTA_GRAFICA_CURVA}")
    print(f"  - Gráfica extrapolación : {RUTA_GRAFICA_EXTRAP}")
    print(f"  - Informe para memoria  : {RUTA_INFORME_MD}")
    print("=" * 80)


if __name__ == "__main__":
    main()
