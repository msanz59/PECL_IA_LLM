"""Carga de documentos limpios del corpus y estrategias de división en chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    from langchain_text_splitters import (
        CharacterTextSplitter,
        RecursiveCharacterTextSplitter,
    )
except ImportError:
    CharacterTextSplitter = None
    RecursiveCharacterTextSplitter = None


RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
DIR_TEXTOS_CORPUS = RAIZ_PROYECTO / "Corpus" / "textos"


@dataclass
class DocumentoCorpus:
    """Representa un documento normativo limpio junto con sus metadatos de procedencia."""
    archivo_txt: str
    titulo: str
    archivo_origen: str
    fuente: str
    texto: str


@dataclass
class Chunk:
    """Fragmento indexable de un documento con su identificador global y posición relativa."""
    chunk_id: int
    documento: str
    titulo_documento: str
    fuente: str
    indice_en_documento: int
    texto: str


@dataclass(frozen=True)
class ConfiguracionChunking:
    """Parámetros de una estrategia de segmentación en chunks para comparación experimental."""
    nombre: str
    estrategia: str
    chunk_size: int
    chunk_overlap: int
    descripcion: str


# Cuatro configuraciones para contrastar estrategia (fijo vs recursivo), tamaño y solapamiento
CONFIGURACIONES_CHUNKING: list[ConfiguracionChunking] = [
    ConfiguracionChunking(
        nombre="fijo_500_0",
        estrategia="fijo",
        chunk_size=500,
        chunk_overlap=0,
        descripcion="Tamaño fijo pequeño (500 caract., sin solapamiento)",
    ),
    ConfiguracionChunking(
        nombre="fijo_800_150",
        estrategia="fijo",
        chunk_size=800,
        chunk_overlap=150,
        descripcion="Tamaño fijo medio (800 caract., overlap 150)",
    ),
    ConfiguracionChunking(
        nombre="recursivo_500_50",
        estrategia="recursivo",
        chunk_size=500,
        chunk_overlap=50,
        descripcion="Recursivo pequeño por artículos/párrafos (500 caract., overlap 50)",
    ),
    ConfiguracionChunking(
        nombre="recursivo_1000_200",
        estrategia="recursivo",
        chunk_size=1000,
        chunk_overlap=200,
        descripcion="Recursivo amplio por artículos/párrafos (1000 caract., overlap 200)",
    ),
]

# Jerarquía de separadores de mayor a menor nivel estructural para no cortar artículos a la mitad
SEPARADORES_NORMATIVA = [
    "\n\nArtículo ",
    "\n\nArt ",
    "\n\nTÍTULO ",
    "\n\nCAPÍTULO ",
    "\n\nDISPOSICIÓN ",
    "\n\nANEXO",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


def cargar_documentos_corpus(directorio: Path = DIR_TEXTOS_CORPUS) -> list[DocumentoCorpus]:
    """Lee los archivos de `Corpus/textos/` separando las 3 líneas iniciales de metadatos."""
    archivos = sorted(directorio.glob("*.txt"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron textos en '{directorio}'. Ejecuta preparar_corpus_uah.py."
        )

    documentos: list[DocumentoCorpus] = []
    for ruta in archivos:
        titulo = ruta.stem
        archivo_origen = ""
        fuente = ""
        cuerpo: list[str] = []

        # Extrae las 3 líneas de cabecera para que no contaminen el texto indexado de los chunks
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if linea.startswith("# DOCUMENTO:"):
                titulo = linea.removeprefix("# DOCUMENTO:").strip()
            elif linea.startswith("# ARCHIVO_ORIGEN:"):
                archivo_origen = linea.removeprefix("# ARCHIVO_ORIGEN:").strip()
            elif linea.startswith("# FUENTE:"):
                fuente = linea.removeprefix("# FUENTE:").strip()
            else:
                cuerpo.append(linea)

        documentos.append(
            DocumentoCorpus(
                archivo_txt=ruta.name,
                titulo=titulo,
                archivo_origen=archivo_origen,
                fuente=fuente,
                texto="\n".join(cuerpo).strip(),
            )
        )
    return documentos


def _split_fijo_fallback(texto: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Divide el texto mediante ventana deslizante fija si no está disponible LangChain."""
    # El avance entre inicios es chunk_size - chunk_overlap para mantener el solapamiento pedido
    paso = max(1, chunk_size - chunk_overlap)
    trozos: list[str] = []
    for inicio in range(0, len(texto), paso):
        trozo = texto[inicio : inicio + chunk_size].strip()
        if trozo:
            trozos.append(trozo)
        if inicio + chunk_size >= len(texto):
            break
    return trozos


def _split_recursivo_fallback(
    texto: str,
    chunk_size: int,
    chunk_overlap: int,
    separadores: list[str],
) -> list[str]:
    """Implementación alternativa del split recursivo respetando la jerarquía de separadores."""
    texto = texto.strip()
    if not texto:
        return []
    if len(texto) <= chunk_size:
        return [texto]

    sep_elegido = ""
    for sep in separadores:
        if sep == "" or sep in texto:
            sep_elegido = sep
            break

    if sep_elegido == "":
        return _split_fijo_fallback(texto, chunk_size, chunk_overlap)

    partes_crudas = texto.split(sep_elegido)
    prefijo = sep_elegido.lstrip("\n")
    piezas: list[str] = []
    for idx, p in enumerate(partes_crudas):
        pieza = (prefijo + p if idx > 0 and prefijo else p).strip()
        if pieza:
            if len(pieza) > chunk_size:
                siguientes = separadores[separadores.index(sep_elegido) + 1 :]
                piezas.extend(
                    _split_recursivo_fallback(pieza, chunk_size, chunk_overlap, siguientes)
                )
            else:
                piezas.append(pieza)

    # Agrupar piezas consecutivas hasta `chunk_size` manteniendo `chunk_overlap`
    chunks: list[str] = []
    actual: list[str] = []
    long_actual = 0

    for pieza in piezas:
        sep_union = "\n\n" if "\n" in sep_elegido else " "
        extra = len(pieza) + (len(sep_union) if actual else 0)
        if actual and long_actual + extra > chunk_size:
            chunks.append(sep_union.join(actual).strip())
            if chunk_overlap > 0:
                # Retiene desde el final las últimas piezas que quepan dentro del margen de solapamiento
                retenidas: list[str] = []
                long_ret = 0
                for prev in reversed(actual):
                    if long_ret + len(prev) <= chunk_overlap:
                        retenidas.insert(0, prev)
                        long_ret += len(prev) + len(sep_union)
                    else:
                        break
                actual = retenidas
                long_actual = len(sep_union.join(actual))
            else:
                actual = []
                long_actual = 0

        actual.append(pieza)
        long_actual = len(sep_union.join(actual))

    if actual:
        sep_union = "\n\n" if "\n" in sep_elegido else " "
        chunks.append(sep_union.join(actual).strip())

    return chunks


def dividir_texto(texto: str, config: ConfiguracionChunking) -> list[str]:
    """Divide un texto según la configuración dada usando LangChain Text Splitters."""
    if config.estrategia == "fijo":
        if CharacterTextSplitter is not None:
            splitter = CharacterTextSplitter(
                separator="",
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                length_function=len,
            )
            return [c.strip() for c in splitter.split_text(texto) if c.strip()]
        return _split_fijo_fallback(texto, config.chunk_size, config.chunk_overlap)

    if config.estrategia == "recursivo":
        if RecursiveCharacterTextSplitter is not None:
            # keep_separator=True mantiene "Artículo " o "TÍTULO " unido al inicio del bloque siguiente
            splitter = RecursiveCharacterTextSplitter(
                separators=SEPARADORES_NORMATIVA,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                keep_separator=True,
                length_function=len,
            )
            return [c.strip() for c in splitter.split_text(texto) if c.strip()]
        return _split_recursivo_fallback(
            texto, config.chunk_size, config.chunk_overlap, SEPARADORES_NORMATIVA
        )

    raise ValueError(f"Estrategia de chunking desconocida: {config.estrategia}")


def dividir_corpus_en_chunks(
    documentos: list[DocumentoCorpus],
    config: ConfiguracionChunking,
) -> list[Chunk]:
    """Aplica `config` a todos los documentos del corpus conservando metadatos de origen."""
    chunks: list[Chunk] = []
    # `cid` identifica de forma única cada chunk en todo el corpus; `idx_local` indica su orden en el documento
    cid = 0
    for doc in documentos:
        trozos = dividir_texto(doc.texto, config)
        for idx_local, trozo in enumerate(trozos):
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    documento=doc.archivo_txt,
                    titulo_documento=doc.titulo,
                    fuente=doc.fuente,
                    indice_en_documento=idx_local,
                    texto=trozo,
                )
            )
            cid += 1
    return chunks
