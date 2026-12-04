"""
Script para limpiar y validar el corpus de Normativa de Máster Universitario de la UAH.

Qué hace este script:
1. Lee todos los PDFs descargados en `corpus/Pdfs/` (o `corpus/raw_pdfs/`).
2. Extrae el texto con PyMuPDF (fitz) y aplica limpieza específica para documentos UAH/BOUAH:
   - Elimina cabeceras y pies del Boletín Oficial de la UAH (BOUAH), fechas de versión y paginación.
   - Sustituye iconos/viñetas privadas de Word/Wingdings (, , , ) por guiones limpios `- `.
   - Limpia líneas de puntos de índices (`....... 5`) y huecos de formularios (`______`, `......`).
   - Descarta páginas que son únicamente portadas/formularios vacíos de anexo.
   - Une palabras cortadas con guion y reconstruye los párrafos respetando Artículos y apartados.
3. Genera:
   - `corpus/textos/*.txt`        -> Documentos limpios individuales (para RAG en Fase 2).
   - `corpus/corpus_completo.txt` -> Todo el corpus unido (muy cómodo para Fase 1: BPE).
   - `corpus/fuentes_dominio.json` y `corpus/fuentes_dominio.md` -> Tabla lista para la entrega
     (Condición 4 del enunciado) y verificación del mínimo de 25 páginas.

Requisitos:
    python -m pip install pymupdf

Uso:
    python preparar_corpus_uah.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    fitz = None


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ==============================================================================
# 1. RUTAS Y CATÁLOGO DE LOS DOCUMENTOS DESCARGADOS
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent / "Corpus"
# Detecta automáticamente `Corpus/Pdfs` (donde están tus 10 PDFs) o `Corpus/raw_pdfs`
RAW_PDF_DIR = BASE_DIR / "Pdfs" if (BASE_DIR / "Pdfs").exists() else BASE_DIR / "raw_pdfs"
CLEAN_TXT_DIR = BASE_DIR / "textos"
METADATA_JSON = BASE_DIR / "fuentes_dominio.json"
METADATA_MD = BASE_DIR / "fuentes_dominio.md"
CORPUS_COMPLETO_TXT = BASE_DIR / "corpus_completo.txt"

# ~1.800 caracteres (~280-300 palabras) equivale a 1 página estándar de texto
CHARS_POR_PAGINA_EQUIV = 1800

PORTAL_POSGRADO_UAH = (
    "https://escueladeposgrado.uah.es/es/masteres-universitarios/normativa-e-impresos/"
)
PORTAL_SECR_GRAL_UAH = (
    "https://www.uah.es/es/conoce-la-uah/organizacion-y-gobierno/secretaria-general/normativa/estudiantes-y-docencia/"
)

# Títulos limpios y procedencia oficial para tus 10 archivos descargados
CATALOGO_CONOCIDO: dict[str, tuple[str, str]] = {
    "BOUAH-29-julio-2022-normativa-de-practicas-externas.pdf": (
        "Reglamento de Prácticas Académicas Externas de los Estudios Oficiales de la UAH",
        PORTAL_SECR_GRAL_UAH,
    ),
    "EDUAH29.-2024_05_20_reducciones_exenciones_web.-MU.pdf": (
        "Ayudas, Exenciones, Reducciones y Bonificaciones en Estudios de Máster Universitario (UAH)",
        PORTAL_POSGRADO_UAH,
    ),
    "Normativa-concesion-de-Premios-Extraordinarios-de-Master.pdf": (
        "Normativa de Concesión de Premio Extraordinario de Máster Universitario de la UAH",
        PORTAL_POSGRADO_UAH,
    ),
    "Normativa-de-Extincion-de-Masteres-Universitarios.pdf": (
        "Directrices de Extinción de Másteres Universitarios de la UAH",
        PORTAL_POSGRADO_UAH,
    ),
    "Normativa-de-Matricula-y-Permanencia-de-Master-Universitario.pdf": (
        "Normativa de Matrícula y Permanencia de los Estudios de Máster Universitario de la UAH",
        PORTAL_POSGRADO_UAH,
    ),
    "Normativa-Evaluacion-Aprendizajes.pdf": (
        "Normativa Reguladora de los Procesos de Evaluación de los Aprendizajes (UAH)",
        PORTAL_SECR_GRAL_UAH,
    ),
    "normativa_reconocimiento_creditos_web20_21.pdf": (
        "Normativa sobre el Sistema de Reconocimiento y Transferencia de Créditos en Másteres Universitarios",
        PORTAL_POSGRADO_UAH,
    ),
    "Pto.-02.-2024_09_24.-procedimiento_simultaneidad_MU_APROBADO-CMU.pdf": (
        "Procedimiento de Simultaneidad de Estudios de Másteres Universitarios (UAH)",
        PORTAL_POSGRADO_UAH,
    ),
    "Pto.-05.-Procedimiento-general-Admision-Masteres-Universitarios-PROPUESTA-GENERAL.pdf": (
        "Procedimiento General de Acceso y Preinscripción en Estudios de Máster Universitario (UAH)",
        PORTAL_POSGRADO_UAH,
    ),
    "REGLAMENTO-DE-TRABAJO-DE-FIN-DE-MASTER-UNIVERSITARIO-DE-LA-UAH-CG.pdf": (
        "Reglamento de Trabajo de Fin de Máster Universitario (TFM) de la UAH",
        PORTAL_POSGRADO_UAH,
    ),
}


# ==============================================================================
# 2. REGLAS DE LIMPIEZA ESPECÍFICAS PARA PDFs DE LA UAH / BOUAH
# ==============================================================================

PATRON_SOLO_PAGINA = re.compile(
    r"^\s*(?:[-–—]?\s*\d{1,3}\s*[-–—]?|p[áa]gina\s+\d{1,3}(?:\s+de\s+\d{1,3})?|\d{1,3}\s*/\s*\d{1,3})\s*$",
    re.IGNORECASE,
)

# Cabeceras y pies típicos del BOUAH, Secretaría General y Comisión de Másteres
PATRON_CABECERA_UAH = re.compile(
    r"^(?:"
    r"Bolet[íi]n\s+Oficial\s+de\s+la\s+Universidad\s+de\s+Alcal[áa](?:\s+\d+)?|"
    r"A[ÑN]O\s+[IVXLCDM]+\s+N[úu]meros?\s+[\d\s,y]+.*|"
    r"BOLET[ÍI]N\s+OFICIAL|"
    r"V\.\s*\d{2}/\d{2}/\d{4}|"
    r"C\s*O\s*M\s*I\s*S\s*I\s*[ÓO]\s*N\s+D\s*E\s+M\s*[ÁA]\s*S\s*T\s*E\s*R\s*E\s*S.*|"
    r"Comisi[óo]n\s+M[áa]steres\s+Universitarios|"
    r"Sesi[óo]n\s+ordinaria\s+\d{2}/\d{2}/\d{4}|"
    r"Punto\s+\d+\.\s+Procedimiento\s+de\s+simultaneidad.*|"
    r"Procedimiento\s+aprobado\s+en\s+la\s+Comisi[óo]n\s+de\s+M[áa]steres\s+Universitarios\.\s+Sesi[óo]n.*"
    r")$",
    re.IGNORECASE,
)

# Iconos de viñetas de fuentes privadas (Wingdings / Symbol en PDFs exportados de Word)
PATRON_VINETAS_RARAS = re.compile(r"[\uf000-\uf0ff✓✔➢➣▪▫●◦]+")

# Líneas de índice con muchos puntos seguidos de número de página (ej. "Familia numerosa....... 5")
PATRON_LINEA_INDICE = re.compile(r"(?:\.{4,}|…{2,})\s*\d{1,3}\s*$")

# Huecos de plantillas/formularios para rellenar ("_______", "..........")
PATRON_HUECOS_FORMULARIO = re.compile(r"(?:_{5,}|\.{6,}|…{3,})")

PATRON_ENCABEZADO_SECCION = re.compile(
    r"^(?:"
    r"T[ÍI]TULO\s+[IVXLCDM0-9A-ZÁÉÍÓÚ]+|"
    r"CAP[ÍI]TULO\s+[IVXLCDM0-9]+|"
    r"SECCI[ÓO]N\s+[0-9ªºIVXLCDM]+|"
    r"Art(?:[íi]culo|\.?)\s+\d+|"
    r"DISPOSICI[ÓO]N\s+(?:ADICIONAL|TRANSITORIA|DEROGATORIA|FINAL)|"
    r"PRE[ÁA]MBULO|EXPOSICI[ÓO]N\s+DE\s+MOTIVOS|JUSTIFICACI[ÓO]N|ANEXO"
    r")\b",
    re.IGNORECASE,
)

PATRON_ITEM_LISTA = re.compile(
    r"^(?:[-–—•]|\d{1,2}(?:\.\d{1,2})?[\.\)\-]|\(?[a-zñ][\.\)]|\d{1,2}[ºª])\s+"
)


def _huella_linea(linea: str) -> str:
    limpia = " ".join(linea.split()).strip()
    return re.sub(r"\d+", "#", limpia)


def detectar_cabeceras_pies_repetidos(paginas_lineas: list[list[str]]) -> set[str]:
    if len(paginas_lineas) < 3:
        return set()

    contador: Counter[str] = Counter()
    for lineas in paginas_lineas:
        no_vacias = [l.strip() for l in lineas if l.strip()]
        if not no_vacias:
            continue
        muestra = {
            _huella_linea(cand)
            for cand in (no_vacias[:3] + no_vacias[-3:])
            if len(cand) <= 120
        }
        contador.update(muestra)

    umbral = max(2, int(len(paginas_lineas) * 0.5))
    return {huella for huella, freq in contador.items() if freq >= umbral}


def es_pagina_plantilla_vacia(texto_pagina: str) -> bool:
    """
    Detecta páginas que son meros ejemplos de portada o impresos vacíos para firmar
    (como ANEXO 2 / ANEXO 3 del Reglamento TFM o el impreso vacío de Simultaneidad).
    """
    norm = texto_pagina.upper()
    marcadores_plantilla = [
        "EJEMPLOS DE PORTADAS",
        "D./D.ª NOMBRE Y APELLIDOS",
        "SOLICITUD PARA SIMULTANEAR ESTUDIOS DE MÁSTER",
        "FECHA Y FIRMA DE LA PERSONA SOLICITANTE",
    ]
    if any(m in norm for m in marcadores_plantilla):
        return True
    if "ANEXO 3" in norm and "CERTIFICA:" in norm and len(texto_pagina.split()) < 80:
        return True
    return False


def limpiar_linea(linea: str) -> str:
    # Reemplazar viñetas privadas de Word/Wingdings por "- "
    sin_vineta = PATRON_VINETAS_RARAS.sub("- ", linea)
    limpia = " ".join(sin_vineta.split()).strip()
    # Colapsar "- - " si había varios símbolos seguidos
    limpia = re.sub(r"^(?:-\s*){2,}", "- ", limpia)
    return limpia


def reconstruir_parrafos(lineas: list[str]) -> str:
    parrafos: list[str] = []
    actual: list[str] = []

    def vaciar_actual() -> None:
        if actual:
            texto = " ".join(actual)
            texto = re.sub(r"\s+", " ", texto).strip()
            if texto:
                parrafos.append(texto)
            actual.clear()

    for linea_cruda in lineas:
        linea = linea_cruda.strip()
        if not linea:
            vaciar_actual()
            continue

        if PATRON_ENCABEZADO_SECCION.match(linea):
            vaciar_actual()
            actual.append(linea)
            if not linea.lower().startswith("art"):
                vaciar_actual()
            continue

        if PATRON_ITEM_LISTA.match(linea):
            vaciar_actual()
            actual.append(linea)
            continue

        if actual:
            anterior = actual[-1]
            if anterior.endswith("-") and len(anterior) > 2 and linea[0].islower():
                actual[-1] = anterior[:-1] + linea
            else:
                actual.append(linea)
        else:
            actual.append(linea)

        if linea.endswith((".", ":")) and sum(len(x) for x in actual) > 220:
            vaciar_actual()

    vaciar_actual()
    return "\n\n".join(parrafos)


def extraer_y_limpiar_pdf(ruta_pdf: Path) -> tuple[str, int, int]:
    """
    Extrae el texto limpio de un PDF.
    Devuelve: (texto_limpio, paginas_totales_pdf, paginas_utiles_procesadas)
    """
    if fitz is None:
        raise RuntimeError(
            "Falta PyMuPDF ('fitz'). Instálalo ejecutando: python -m pip install pymupdf"
        )

    doc = fitz.open(ruta_pdf)
    total_pags = len(doc)
    paginas_crudas: list[list[str]] = []

    for pagina in doc:
        texto_pag = unicodedata.normalize("NFKC", pagina.get_text("text"))
        if es_pagina_plantilla_vacia(texto_pag):
            continue
        paginas_crudas.append(texto_pag.splitlines())
    doc.close()

    repetidas = detectar_cabeceras_pies_repetidos(paginas_crudas)
    lineas_filtradas: list[str] = []

    for lineas in paginas_crudas:
        for idx, linea_orig in enumerate(lineas):
            limpia = limpiar_linea(linea_orig)
            if not limpia:
                lineas_filtradas.append("")
                continue
            if PATRON_SOLO_PAGINA.match(limpia):
                continue
            if PATRON_CABECERA_UAH.match(limpia):
                continue
            if PATRON_LINEA_INDICE.search(limpia):
                continue
            # Omitir líneas que son solo huecos de formulario para rellenar
            sin_huecos = PATRON_HUECOS_FORMULARIO.sub("", limpia).strip()
            if len(sin_huecos) < 4:
                continue
            if (idx <= 3 or idx >= len(lineas) - 4) and (_huella_linea(limpia) in repetidas):
                continue
            lineas_filtradas.append(limpia)
        lineas_filtradas.append("")

    texto_final = reconstruir_parrafos(lineas_filtradas)
    return texto_final, total_pags, len(paginas_crudas)


# ==============================================================================
# 3. GENERACIÓN DEL CORPUS Y TABLA DE FUENTES PARA LA ENTREGA
# ==============================================================================

def slugify(texto: str, max_len: int = 65) -> str:
    nfkd = unicodedata.normalize("NFKD", texto.lower())
    sin_acentos = "".join(c for c in nfkd if not unicodedata.combining(c))
    limpio = re.sub(r"[^a-z0-9]+", "_", sin_acentos).strip("_")
    return limpio[:max_len].rstrip("_") or "documento"


def guardar_resumen_fuentes(registros: list[dict]) -> None:
    total_palabras = sum(r["palabras"] for r in registros)
    total_chars = sum(r["caracteres"] for r in registros)
    total_pags_pdf = sum(r["paginas_pdf"] for r in registros)
    total_pags_utiles = sum(r["paginas_utiles"] for r in registros)
    total_pags_equiv = round(total_chars / CHARS_POR_PAGINA_EQUIV, 1)

    resumen = {
        "dominio": "Normativa académica de Estudios de Máster Universitario de la Universidad de Alcalá (UAH)",
        "carpeta_pdfs": str(RAW_PDF_DIR.relative_to(BASE_DIR.parent)),
        "total_documentos": len(registros),
        "total_paginas_pdf": total_pags_pdf,
        "total_paginas_utiles": total_pags_utiles,
        "total_paginas_texto_equivalentes": total_pags_equiv,
        "total_palabras": total_palabras,
        "total_caracteres": total_chars,
        "cumple_minimo_25_paginas": total_pags_equiv >= 25.0,
        "documentos": registros,
    }
    METADATA_JSON.write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lineas_md = [
        "# Fuentes del Dominio: Normativa de Máster Universitario (UAH)",
        "",
        "| Nº | Título del documento | Págs. PDF | Págs. texto equiv. | Palabras | Procedencia oficial |",
        "| :-: | :--- | :---: | :---: | :---: | :--- |",
    ]
    for idx, r in enumerate(registros, 1):
        enlace = r.get("url") or "Portal oficial UAH"
        enlace_md = f"[Web oficial UAH]({enlace})" if enlace.startswith("http") else enlace
        lineas_md.append(
            f"| {idx} | {r['titulo']} | {r['paginas_pdf']} | {r['paginas_equivalentes']} | "
            f"{r['palabras']:,} | {enlace_md} |"
        )

    lineas_md.extend(
        [
            "",
            f"- **Total documentos:** {len(registros)}",
            f"- **Total páginas reales en PDF:** {total_pags_pdf} ({total_pags_utiles} páginas con contenido normativo útil tras descartar plantillas vacías)",
            f"- **Total páginas de texto equivalentes (~1.800 caract./pág.):** {total_pags_equiv}",
            f"- **Total palabras:** {total_palabras:,}",
            f"- **¿Cumple el mínimo de 25 páginas de la PECL?:** "
            f"{'SÍ, ampliamente' if total_pags_equiv >= 25 else 'NO'}",
            "",
        ]
    )
    METADATA_MD.write_text("\n".join(lineas_md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrae, limpia y valida los PDFs de Normativa UAH en corpus/Pdfs."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=RAW_PDF_DIR,
        help=f"Carpeta con los PDFs de entrada (por defecto: {RAW_PDF_DIR}).",
    )
    args = parser.parse_args()

    pdf_dir: Path = args.pdf_dir
    if not pdf_dir.exists():
        print(f"No existe la carpeta de PDFs: {pdf_dir}")
        return

    pdfs_locales = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs_locales:
        print(f"No se encontraron archivos .pdf en '{pdf_dir}'.")
        return

    CLEAN_TXT_DIR.mkdir(parents=True, exist_ok=True)
    # Limpiar posibles .txt antiguos antes de regenerar
    for txt_previo in CLEAN_TXT_DIR.glob("*.txt"):
        txt_previo.unlink()

    print(f"Procesando {len(pdfs_locales)} PDFs desde '{pdf_dir}'...\n")
    registros: list[dict] = []
    textos_unidos: list[str] = []

    for ruta_pdf in pdfs_locales:
        titulo_cat, url_cat = CATALOGO_CONOCIDO.get(
            ruta_pdf.name,
            (ruta_pdf.stem.replace("-", " ").replace("_", " ").strip(), PORTAL_POSGRADO_UAH),
        )

        texto_limpio, pags_pdf, pags_utiles = extraer_y_limpiar_pdf(ruta_pdf)
        palabras = len(texto_limpio.split())
        caracteres = len(texto_limpio)
        pags_equiv = round(caracteres / CHARS_POR_PAGINA_EQUIV, 1)

        nombre_txt = f"{slugify(titulo_cat)}.txt"
        ruta_txt = CLEAN_TXT_DIR / nombre_txt

        encabezado_doc = (
            f"# DOCUMENTO: {titulo_cat}\n"
            f"# ARCHIVO_ORIGEN: {ruta_pdf.name}\n"
            f"# FUENTE: {url_cat}\n\n"
        )
        ruta_txt.write_text(encabezado_doc + texto_limpio + "\n", encoding="utf-8")
        # En corpus_completo.txt guardamos solo el texto normativo limpio sin cabeceras ni separadores
        textos_unidos.append(texto_limpio.strip())

        registros.append(
            {
                "titulo": titulo_cat,
                "archivo_pdf": ruta_pdf.name,
                "archivo_txt": nombre_txt,
                "url": url_cat,
                "paginas_pdf": pags_pdf,
                "paginas_utiles": pags_utiles,
                "paginas_equivalentes": pags_equiv,
                "palabras": palabras,
                "caracteres": caracteres,
            }
        )
        print(
            f"  [OK] {ruta_pdf.name[:48]:<48} | {pags_pdf:2d} págs ({pags_utiles:2d} útiles) | "
            f"~{pags_equiv:4.1f} págs equiv | {palabras:5,d} palabras"
        )

    CORPUS_COMPLETO_TXT.write_text("\n\n".join(textos_unidos) + "\n", encoding="utf-8")
    guardar_resumen_fuentes(registros)

    total_pags_pdf = sum(r["paginas_pdf"] for r in registros)
    total_equiv = round(sum(r["caracteres"] for r in registros) / CHARS_POR_PAGINA_EQUIV, 1)
    total_palabras = sum(r["palabras"] for r in registros)

    print("\n" + "=" * 82)
    print(
        f"CORPUS LISTO: {len(registros)} documentos | {total_pags_pdf} págs PDF | "
        f"~{total_equiv} págs de texto equiv. | {total_palabras:,} palabras"
    )
    print(f"  - Textos limpios (Fase 2) : {CLEAN_TXT_DIR}")
    print(f"  - Corpus unido (Fase 1)   : {CORPUS_COMPLETO_TXT}")
    print(f"  - Fuentes para entrega    : {METADATA_MD}")
    print("=" * 82)


if __name__ == "__main__":
    main()
