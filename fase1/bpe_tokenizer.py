"""
Implementación desde cero de un tokenizador Byte-Level BPE (Fase 1 - PECL).

Cumple estrictamente la restricción del enunciado: NO utiliza ninguna librería de
tokenización (tiktoken, tokenizers, sentencepiece...) ni para entrenar ni para tokenizar.

Estructura en las 3 partes pedidas:
1. Pre-tokenización: Expresión regular de GPT-4 (`cl100k_base`) usando `regex` para
   soportar clases Unicode (\\p{L}, \\p{N}), garantizando que ningún token cruce
   fronteras entre fragmentos distintos.
2. Entrenamiento: Vocabulario base de los 256 bytes (0..255) y fusión iterativa del
   par consecutivo más frecuente, optimizado con conteo de fragmentos únicos e índice
   invertido de pares para entrenar en segundos en Python puro.
3. Codificación (`encode`) y decodificación (`decode`): Exactas y sin pérdida, de
   modo que `decode(encode(texto)) == texto` para cualquier texto UTF-8.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

try:
    import regex as _regex_lib
except ImportError:
    _regex_lib = None


# Expresión regular oficial de cl100k_base (GPT-4) para pre-tokenización
PATRON_CL100K_STR = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| """
    r"""?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

if _regex_lib is not None:
    PATRON_PRETOKENIZACION = _regex_lib.compile(PATRON_CL100K_STR)
    USANDO_REGEX_UNICODE = True
else:
    # Fallback equivalente con `re` estándar por si se prueba antes de instalar `regex`
    PATRON_PRETOKENIZACION = re.compile(
        r"""'(?:[sdmtSDMT]|[lL]{2}|[vV][eE]|[rR][eE])|(?:[^\r\n\w]|_)?[^\W\d_]+|\d{1,3}| """
        r"""?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )
    USANDO_REGEX_UNICODE = False


class ByteLevelBPETokenizer:
    """Tokenizador BPE a nivel de byte implementado desde cero en Python."""

    def __init__(self) -> None:
        # Vocabulario inicial: los 256 valores posibles de un byte (0..255)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Reglas de fusión aprendidas: (id_izq, id_der) -> nuevo_id
        # El propio nuevo_id (256, 257, ...) actúa como prioridad de fusión
        self.merges: dict[tuple[int, int], int] = {}
        # Lista ordenada de fusiones para poder guardar/cargar o truncar el vocabulario
        self.historial_merges: list[tuple[tuple[int, int], int]] = []
        # Caché de fragmentos ya codificados para acelerar `encode` sobre textos largos
        self._cache_encode: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------
    # PARTE 1: Pre-tokenización
    # ------------------------------------------------------------------
    @staticmethod
    def pretokenizar(texto: str) -> list[str]:
        """
        Divide el texto en fragmentos independientes usando la regex de GPT-4.
        La concatenación de todos los fragmentos reconstruye exactamente `texto`.
        """
        if not texto:
            return []
        return PATRON_PRETOKENIZACION.findall(texto)

    # ------------------------------------------------------------------
    # PARTE 2: Entrenamiento desde los 256 bytes
    # ------------------------------------------------------------------
    def entrenar(
        self,
        textos: Iterable[str],
        vocab_size: int,
        mostrar_progreso: bool = True,
    ) -> None:
        """
        Entrena el vocabulario BPE fusionando en cada paso el par consecutivo más
        frecuente hasta alcanzar `vocab_size` tokens.
        """
        if vocab_size < 256:
            raise ValueError("El tamaño de vocabulario debe ser al menos 256 (bytes base).")

        if not USANDO_REGEX_UNICODE and mostrar_progreso:
            print(
                "[Aviso] Paquete 'regex' no instalado; usando fallback con 're'. "
                "Instala 'regex' (pip install regex) para usar el patrón exacto cl100k_base."
            )

        t0 = time.perf_counter()

        # Reiniciar estado
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges.clear()
        self.historial_merges.clear()
        self._cache_encode.clear()

        num_fusiones = vocab_size - 256
        if num_fusiones == 0:
            return

        # 1. Pre-tokenizar todo el corpus y agrupar fragmentos idénticos por frecuencia
        conteo_fragmentos: Counter[str] = Counter()
        for doc in textos:
            conteo_fragmentos.update(self.pretokenizar(doc))

        # Convertir cada fragmento único en su lista inicial de bytes (enteros 0..255)
        secuencias: list[list[int]] = []
        frecuencias: list[int] = []
        for frag, freq in conteo_fragmentos.items():
            ids_bytes = list(frag.encode("utf-8"))
            secuencias.append(ids_bytes)
            frecuencias.append(freq)

        # 2. Construir el conteo inicial de pares adyacentes y un índice invertido
        #    `indice_pares[par]` = conjunto de índices en `secuencias` donde aparece `par`
        conteo_pares: dict[tuple[int, int], int] = defaultdict(int)
        indice_pares: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, seq in enumerate(secuencias):
            if len(seq) < 2:
                continue
            freq = frecuencias[idx]
            for i in range(len(seq) - 1):
                par = (seq[i], seq[i + 1])
                conteo_pares[par] += freq
                indice_pares[par].add(idx)

        if mostrar_progreso:
            print(
                f"Pre-tokenización completada en {time.perf_counter() - t0:.2f}s | "
                f"{len(secuencias):,} fragmentos únicos | "
                f"Entrenando hasta {vocab_size:,} tokens ({num_fusiones:,} fusiones)..."
            )

        # 3. Bucle principal de fusiones BPE
        for paso in range(num_fusiones):
            if not conteo_pares:
                break

            # Elegir el par más frecuente (desempate determinista por IDs menores)
            mejor_par = max(
                conteo_pares.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )[0]

            if conteo_pares[mejor_par] <= 0:
                break

            nuevo_id = 256 + paso
            p1, p2 = mejor_par

            # Registrar el nuevo token en el vocabulario y en las reglas de fusión
            self.vocab[nuevo_id] = self.vocab[p1] + self.vocab[p2]
            self.merges[mejor_par] = nuevo_id
            self.historial_merges.append((mejor_par, nuevo_id))

            # Actualizar únicamente los fragmentos únicos que contenían `mejor_par`
            indices_afectados = indice_pares.pop(mejor_par, set())
            conteo_pares.pop(mejor_par, None)

            for idx in indices_afectados:
                seq = secuencias[idx]
                freq = frecuencias[idx]

                # a) Restar los pares antiguos de esta secuencia y limpiar su índice
                for i in range(len(seq) - 1):
                    par_ant = (seq[i], seq[i + 1])
                    indice_pares[par_ant].discard(idx)
                    if par_ant in conteo_pares:
                        conteo_pares[par_ant] -= freq
                        if conteo_pares[par_ant] <= 0:
                            del conteo_pares[par_ant]
                            indice_pares.pop(par_ant, None)

                # b) Fusionar todas las apariciones no solapadas de (p1, p2) -> nuevo_id
                nueva_seq: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == p1 and seq[i + 1] == p2:
                        nueva_seq.append(nuevo_id)
                        i += 2
                    else:
                        nueva_seq.append(seq[i])
                        i += 1
                secuencias[idx] = nueva_seq

                # c) Sumar los pares de la secuencia actualizada
                for i in range(len(nueva_seq) - 1):
                    par_nuevo = (nueva_seq[i], nueva_seq[i + 1])
                    conteo_pares[par_nuevo] += freq
                    indice_pares[par_nuevo].add(idx)

            if mostrar_progreso and ((paso + 1) % 1000 == 0 or (paso + 1) == num_fusiones):
                muestra = self.vocab[nuevo_id].decode("utf-8", errors="replace")
                print(
                    f"  Paso {paso + 1:5d}/{num_fusiones} | vocab={len(self.vocab):5d} | "
                    f"nuevo token {nuevo_id}: {muestra!r} ({ time.perf_counter() - t0:.2f}s)"
                )

    def con_tamano_vocabulario(self, vocab_size: int) -> "ByteLevelBPETokenizer":
        """
        Devuelve una copia del tokenizador truncada a los primeros `vocab_size` tokens.
        Como las fusiones de BPE son estrictamente secuenciales, los primeros (V - 256)
        merges de un entrenamiento mayor son idénticos a entrenar desde cero hasta V.
        """
        if vocab_size < 256 or vocab_size > self.vocab_size:
            raise ValueError(
                f"vocab_size={vocab_size} debe estar entre 256 y {self.vocab_size}."
            )

        sub = ByteLevelBPETokenizer()
        num_fusiones = vocab_size - 256
        for (p1, p2), nuevo_id in self.historial_merges[:num_fusiones]:
            sub.vocab[nuevo_id] = sub.vocab[p1] + sub.vocab[p2]
            sub.merges[(p1, p2)] = nuevo_id
            sub.historial_merges.append(((p1, p2), nuevo_id))
        return sub

    # ------------------------------------------------------------------
    # PARTE 3: Codificación (encode) y Decodificación (decode)
    # ------------------------------------------------------------------
    def _encode_fragmento(self, fragmento: str) -> list[int]:
        """Aplica las fusiones aprendidas (en orden de prioridad) a un fragmento UTF-8."""
        en_cache = self._cache_encode.get(fragmento)
        if en_cache is not None:
            return en_cache

        ids = list(fragmento.encode("utf-8"))

        while len(ids) >= 2:
            # Buscar entre los pares adyacentes actuales el que se aprendió ANTES
            # (es decir, el que tiene menor ID en `self.merges`)
            mejor_par: tuple[int, int] | None = None
            mejor_prioridad = float("inf")

            for i in range(len(ids) - 1):
                par = (ids[i], ids[i + 1])
                prioridad = self.merges.get(par)
                if prioridad is not None and prioridad < mejor_prioridad:
                    mejor_prioridad = prioridad
                    mejor_par = par

            if mejor_par is None:
                break

            nuevo_id = self.merges[mejor_par]
            p1, p2 = mejor_par
            nuevos_ids: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == p1 and ids[i + 1] == p2:
                    nuevos_ids.append(nuevo_id)
                    i += 2
                else:
                    nuevos_ids.append(ids[i])
                    i += 1
            ids = nuevos_ids

        self._cache_encode[fragmento] = ids
        return ids

    def encode(self, texto: str) -> list[int]:
        """Convierte cualquier cadena de texto en una lista de IDs de tokens."""
        if not texto:
            return []
        resultado: list[int] = []
        for frag in self.pretokenizar(texto):
            resultado.extend(self._encode_fragmento(frag))
        return resultado

    def decode(self, ids: Iterable[int]) -> str:
        """Reconstruye exactamente el texto original a partir de su lista de IDs."""
        flujo_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        return flujo_bytes.decode("utf-8", errors="replace")

    def tokenizar_legible(self, texto: str) -> list[str]:
        """
        Devuelve la lista de tokens como strings legibles para mostrar ejemplos en la memoria.
        Si un token contiene un byte UTF-8 suelto a mitad de carácter (común en vocabularios
        pequeños con símbolos raros), lo muestra como `<0xNN>`.
        """
        piezas: list[str] = []
        for token_id in self.encode(texto):
            crudo = self.vocab[token_id]
            try:
                piezas.append(crudo.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                piezas.append("".join(f"<0x{b:02X}>" for b in crudo))
        return piezas

    # ------------------------------------------------------------------
    # Persistencia (guardar y cargar el tokenizador entrenado)
    # ------------------------------------------------------------------
    def guardar(self, ruta: str | Path) -> None:
        datos = {
            "vocab_size": self.vocab_size,
            "merges": [[p1, p2, nuevo_id] for (p1, p2), nuevo_id in self.historial_merges],
        }
        ruta_path = Path(ruta)
        ruta_path.parent.mkdir(parents=True, exist_ok=True)
        ruta_path.write_text(json.dumps(datos, indent=2), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "ByteLevelBPETokenizer":
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        tok = cls()
        for p1, p2, nuevo_id in datos["merges"]:
            par = (int(p1), int(p2))
            nid = int(nuevo_id)
            tok.vocab[nid] = tok.vocab[par[0]] + tok.vocab[par[1]]
            tok.merges[par] = nid
            tok.historial_merges.append((par, nid))
        return tok
