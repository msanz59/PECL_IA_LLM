"""Tokenizador Byte-Level BPE implementado desde cero en Python."""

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


# Expresión regular de cl100k_base (GPT-4) para dividir el texto antes de BPE
PATRON_CL100K_STR = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| """
    r"""?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

if _regex_lib is not None:
    PATRON_PRETOKENIZACION = _regex_lib.compile(PATRON_CL100K_STR)
    USANDO_REGEX_UNICODE = True
else:
    # Alternativa aproximada con el módulo estándar `re` si no está instalado `regex`
    PATRON_PRETOKENIZACION = re.compile(
        r"""'(?:[sdmtSDMT]|[lL]{2}|[vV][eE]|[rR][eE])|(?:[^\r\n\w]|_)?[^\W\d_]+|\d{1,3}| """
        r"""?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )
    USANDO_REGEX_UNICODE = False


class ByteLevelBPETokenizer:
    """Implementación de BPE a nivel de byte con pre-tokenización por expresión regular."""

    def __init__(self) -> None:
        """Inicializa el vocabulario base con los 256 bytes posibles y las estructuras de fusión."""
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merges: dict[tuple[int, int], int] = {}
        self.historial_merges: list[tuple[tuple[int, int], int]] = []
        self._cache_encode: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        """Devuelve el número total de tokens actualmente presentes en el vocabulario."""
        return len(self.vocab)

    @staticmethod
    def pretokenizar(texto: str) -> list[str]:
        """Divide el texto en fragmentos para que las fusiones no crucen palabras distintas."""
        if not texto:
            return []
        return PATRON_PRETOKENIZACION.findall(texto)

    def entrenar(
        self,
        textos: Iterable[str],
        vocab_size: int,
        mostrar_progreso: bool = True,
    ) -> None:
        """Entrena el vocabulario partiendo de los 256 bytes base hasta alcanzar `vocab_size`."""
        if vocab_size < 256:
            raise ValueError("El tamaño de vocabulario debe ser al menos 256.")

        if not USANDO_REGEX_UNICODE and mostrar_progreso:
            print(
                "[Aviso] Paquete 'regex' no instalado; usando fallback con 're'. "
                "Instala 'regex' para usar el patrón cl100k_base exacto."
            )

        t0 = time.perf_counter()

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges.clear()
        self.historial_merges.clear()
        self._cache_encode.clear()

        num_fusiones = vocab_size - 256
        if num_fusiones == 0:
            return

        # Agrupamos fragmentos repetidos por frecuencia para no procesar la misma palabra miles de veces
        conteo_fragmentos: Counter[str] = Counter()
        for doc in textos:
            conteo_fragmentos.update(self.pretokenizar(doc))

        secuencias: list[list[int]] = []
        frecuencias: list[int] = []
        for frag, freq in conteo_fragmentos.items():
            secuencias.append(list(frag.encode("utf-8")))
            frecuencias.append(freq)

        # Índice invertido de pares para actualizar en cada fusión solo las palabras afectadas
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
                f"Pre-tokenización en {time.perf_counter() - t0:.2f}s | "
                f"{len(secuencias):,} fragmentos únicos | "
                f"Entrenando hasta {vocab_size:,} tokens..."
            )

        for paso in range(num_fusiones):
            if not conteo_pares:
                break

            # Se elige el par más frecuente; en caso de empate se desempata por los IDs más bajos
            mejor_par = max(
                conteo_pares.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )[0]

            if conteo_pares[mejor_par] <= 0:
                break

            nuevo_id = 256 + paso
            p1, p2 = mejor_par

            self.vocab[nuevo_id] = self.vocab[p1] + self.vocab[p2]
            self.merges[mejor_par] = nuevo_id
            self.historial_merges.append((mejor_par, nuevo_id))

            indices_afectados = indice_pares.pop(mejor_par, set())
            conteo_pares.pop(mejor_par, None)

            for idx in indices_afectados:
                seq = secuencias[idx]
                freq = frecuencias[idx]

                # Se restan los pares antiguos de la secuencia antes de reescribirla para mantener conteos exactos
                for i in range(len(seq) - 1):
                    par_ant = (seq[i], seq[i + 1])
                    indice_pares[par_ant].discard(idx)
                    if par_ant in conteo_pares:
                        conteo_pares[par_ant] -= freq
                        if conteo_pares[par_ant] <= 0:
                            del conteo_pares[par_ant]
                            indice_pares.pop(par_ant, None)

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

                # Se añaden los nuevos pares generados tras la fusión en esta secuencia
                for i in range(len(nueva_seq) - 1):
                    par_nuevo = (nueva_seq[i], nueva_seq[i + 1])
                    conteo_pares[par_nuevo] += freq
                    indice_pares[par_nuevo].add(idx)

            if mostrar_progreso and ((paso + 1) % 1000 == 0 or (paso + 1) == num_fusiones):
                muestra = self.vocab[nuevo_id].decode("utf-8", errors="replace")
                print(
                    f"  Paso {paso + 1:5d}/{num_fusiones} | vocab={len(self.vocab):5d} | "
                    f"token {nuevo_id}: {muestra!r} ({time.perf_counter() - t0:.2f}s)"
                )

    def con_tamano_vocabulario(self, vocab_size: int) -> "ByteLevelBPETokenizer":
        """Devuelve un tokenizador con las primeras `vocab_size - 256` fusiones aprendidas."""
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

    def _encode_fragmento(self, fragmento: str) -> list[int]:
        """Codifica un fragmento pre-tokenizado aplicando las fusiones aprendidas por orden de prioridad."""
        en_cache = self._cache_encode.get(fragmento)
        if en_cache is not None:
            return en_cache

        ids = list(fragmento.encode("utf-8"))

        while len(ids) >= 2:
            # Se aplica siempre la fusión que se aprendió antes durante el entrenamiento (menor ID)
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

        # Memoriza el resultado porque los fragmentos frecuentes se repiten miles de veces en el corpus
        self._cache_encode[fragmento] = ids
        return ids

    def encode(self, texto: str) -> list[int]:
        """Convierte un texto en su lista de IDs de tokens."""
        if not texto:
            return []
        resultado: list[int] = []
        for frag in self.pretokenizar(texto):
            resultado.extend(self._encode_fragmento(frag))
        return resultado

    def decode(self, ids: Iterable[int]) -> str:
        """Reconstruye el texto original a partir de una secuencia de IDs."""
        # Se concatenan primero todos los bytes para no romper caracteres UTF-8 multibyte repartidos entre tokens
        flujo_bytes = b"".join(self.vocab[token_id] for token_id in ids)
        return flujo_bytes.decode("utf-8", errors="replace")

    def tokenizar_legible(self, texto: str) -> list[str]:
        """Devuelve los tokens decodificados uno a uno (o `<0xNN>` si queda algún byte suelto)."""
        piezas: list[str] = []
        for token_id in self.encode(texto):
            crudo = self.vocab[token_id]
            try:
                piezas.append(crudo.decode("utf-8", errors="strict"))
            except UnicodeDecodeError:
                piezas.append("".join(f"<0x{b:02X}>" for b in crudo))
        return piezas

    def guardar(self, ruta: str | Path) -> None:
        """Serializa el tamaño de vocabulario y la lista ordenada de fusiones en formato JSON."""
        datos = {
            "vocab_size": self.vocab_size,
            "merges": [[p1, p2, nuevo_id] for (p1, p2), nuevo_id in self.historial_merges],
        }
        ruta_path = Path(ruta)
        ruta_path.parent.mkdir(parents=True, exist_ok=True)
        ruta_path.write_text(json.dumps(datos, indent=2), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "ByteLevelBPETokenizer":
        """Reconstruye un tokenizador entrenado a partir del fichero JSON de fusiones."""
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        tok = cls()
        for p1, p2, nuevo_id in datos["merges"]:
            par = (int(p1), int(p2))
            nid = int(nuevo_id)
            tok.vocab[nid] = tok.vocab[par[0]] + tok.vocab[par[1]]
            tok.merges[par] = nid
            tok.historial_merges.append((par, nid))
        return tok
