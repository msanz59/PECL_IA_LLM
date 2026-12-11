# Resultados Experimentales — Fase 4: Búsqueda Híbrida

## 1. Configuración
- **Chunking:** `recursivo_1000_200`.
- **Modelo de embeddings:** `jinaai/jina-embeddings-v5-text-nano`.
- **Top-k final:** `5`.
- **Candidatos por motor antes de RRF:** `20`.
- **Constante RRF:** `60`.
- **BM25:** `rank_bm25.BM25Okapi` sobre título y texto del chunk.
- **Fusión:** Reciprocal Rank Fusion (RRF).

## 2. Comparativa global

| Sistema | Aciertos | Recall@k |
| :--- | :---: | :---: |
| Vectorial | 22/24 | 91.7% |
| Híbrida | 22/24 | 91.7% |

**Diferencia global:** `+0.0` puntos porcentuales.

## 3. Comparativa por tipo

| Tipo | Vectorial | Híbrida |
| :--- | :---: | :---: |
| parafraseada | 8/8 (100.0%) | 8/8 (100.0%) |
| siglas_cifras | 8/8 (100.0%) | 8/8 (100.0%) |
| multiparte | 6/8 (75.0%) | 6/8 (75.0%) |

## 4. Casos que cambian

- **Preguntas ganadas por la híbrida:** `ninguna`.
- **Preguntas perdidas por la híbrida:** `ninguna`.