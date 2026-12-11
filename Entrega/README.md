# Asistente con Agentic RAG — Normativa de Máster Universitario (UAH)

Proyecto de la Práctica de Laboratorio (PECL) de **Inteligencia Artificial Generativa con Grandes Modelos de Lenguaje** (Curso 2026/2027, Convocatoria Ordinaria).

## Estructura de la entrega

- `memoria.pdf`: Memoria de la práctica (17 páginas).
- `requirements.txt`: Dependencias de Python necesarias.
- `.env.example`: Plantilla para configurar la clave de API de Groq (`GROQ_API_KEY`).
- `preparar_corpus_uah.py`: Extracción y limpieza de los PDFs oficiales de la UAH.
- `Corpus/`: 10 PDFs oficiales (`Pdfs/`), textos limpios por documento (`textos/`), corpus unido (`corpus_completo.txt`), inventario (`fuentes_dominio.md`, `fuentes_dominio.json`) y conjunto de evaluación (`conjunto_evaluacion.json`).
- `fase1/`: Tokenizador Byte-Level BPE desde cero (`bpe_tokenizer.py`), entrenamiento/comparativa (`ejecutar_fase1.py`) y resultados.
- `fase2/`: Chunking (`chunking.py`), embeddings + Qdrant + RAG directo (`rag.py`), cálculo de `Recall@k` (`evaluacion.py`), comparativa (`ejecutar_fase2.py`) y resultados.
- `fase3/`: Agente con *function calling* (`agente.py`), evaluación del agente (`ejecutar_fase3.py`) y resultados.
- `fase4/`: Búsqueda híbrida BM25 + embeddings con RRF (`busqueda_hibrida.py`), comparativa frente a vectorial (`ejecutar_fase4.py`) y resultados.
- `app_chat.py` y `main.py`: Interfaces interactivas del asistente (Streamlit y terminal), conectadas al buscador híbrido de la Fase 4.

## Configuración e instalación

```powershell
python -m pip install -r requirements.txt
```

Para las funciones que consultan la API de Groq (`qwen/qwen3.8-27b` y `openai/gpt-oss-120b`), define la variable de entorno `GROQ_API_KEY` o crea un archivo `.env` a partir de `.env.example`.

## Ejecución del asistente interactivo

- **Interfaz web (Streamlit):**
  ```powershell
  streamlit run app_chat.py
  ```
- **Interfaz en terminal:**
  ```powershell
  python main.py
  ```

## Reproducción de experimentos por fase

Ejecutar desde la raíz de esta carpeta:

```powershell
python preparar_corpus_uah.py
python -m fase1.ejecutar_fase1
python -m fase2.ejecutar_fase2
python -m fase3.ejecutar_fase3
python fase4/ejecutar_fase4.py
```

En la Fase 3 se puede re-evaluar únicamente la calidad de las respuestas guardadas con el juez independiente (`openai/gpt-oss-120b`) mediante `python -m fase3.ejecutar_fase3 --solo-juez`.
