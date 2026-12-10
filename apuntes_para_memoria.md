# Apuntes para la memoria — PECL Asistente con Agentic RAG (UAH)

Resumen completo del estado actual del proyecto (Fases 1–4 implementadas y ejecutadas), decisiones técnicas, resultados verificados, matices metodológicos y requisitos de entrega para redactar la memoria PDF sin perder contexto.

---

## 1. Requisitos formales de la memoria y del ZIP de entrega

- **Plazo de entrega:** **11 de diciembre de 2026 a las 23:59** (Aula Virtual, único archivo `.zip`).
- **Defensa presencial:** **16 de diciembre de 2026** (demostración en vivo del asistente y preguntas sobre código, decisiones de diseño y conceptos subyacentes).
- **Memoria en PDF:** máximo **20 páginas**.
- **Portada obligatoria:**
  - `Grado en Ingeniería [Informática / de Computadores / de Sistemas de Información]`
  - `Curso 2026/2027, Convocatoria Ordinaria`
  - `DNI, Apellidos, Nombre` (de ambos integrantes si se realiza en pareja; solo la sube uno).
- **Apartados exigidos en el enunciado:**
  1. Descripción del dominio elegido y documentos utilizados.
  2. Decisiones de diseño tomadas en cada fase y su justificación.
  3. Resultados experimentales de las cuatro fases (comparación de tokenizadores, comparativa de chunking, análisis del agente y resultados de la extensión elegida), respondiendo a todas las preguntas teóricas y justificaciones del enunciado.
  4. Dificultades encontradas y cómo se resolvieron.
  5. **Declaración de uso de herramientas de IA:** apartado obligatorio indicando qué herramientas se usaron, en qué partes del desarrollo y de qué forma.
- **Checklist del ZIP final:**
  - **Incluir:** código fuente completo (`preparar_corpus_uah.py`, `app_chat.py`, `main.py`, carpetas `fase1/`, `fase2/`, `fase3/`, `fase4/`), `requirements.txt`, fuentes del dominio (`Corpus/fuentes_dominio.md`, `Corpus/fuentes_dominio.json`, y opcionalmente `Corpus/Pdfs/`, `Corpus/textos/`, `Corpus/corpus_completo.txt`), conjunto de evaluación (`Corpus/conjunto_evaluacion.json`) y memoria en PDF.
  - **Excluir obligatoriamente:** `.env` (prohibido incluir API keys), `__pycache__/`, `.qdrant_data/`, `AGENTS.md`, `Labs/`, `apuntes_para_memoria.md` y `apuntes_defensa.md`.
  - **Revisar antes de empaquetar:**
    - `fase1/resultados/wiki_es_articulos.json` pesa ~6,3 MB (caché de los 350 artículos de Wikipedia; si el ZIP supera el límite del Aula Virtual, puede excluirse porque `fase1/ejecutar_fase1.py` los descarga por streaming si no existe).
    - `Corpus/fuentes_dominio.md` y `Corpus/fuentes_dominio.json` enlazan actualmente a los 2 portales oficiales de normativa de Posgrado y Secretaría General de la UAH; revisar si conviene añadir las URLs directas de cada PDF individual.

---

## 2. Dominio, corpus y coherencia del modelo LLM

- **Dominio elegido:** *Normativa académica de Estudios de Máster Universitario de la Universidad de Alcalá (UAH)*.
- **Volumen del corpus:**
  - **10 documentos oficiales** en PDF (`Corpus/Pdfs/`).
  - **75 páginas PDF** reales (`72` páginas útiles tras descartar 3 páginas de plantillas de portadas y formularios sin rellenar).
  - **28.456 palabras** y **183.320 caracteres** en `Corpus/corpus_completo.txt` (~**101,8 páginas de texto equivalentes** a 1.800 caract./pág.; supera con holgura el mínimo de 25 páginas).
- **Preprocesado (`preparar_corpus_uah.py`):**
  - Extracción con `pymupdf` (`fitz`) y normalización Unicode `NFKC`.
  - Sustitución de iconos/viñetas de fuentes privadas de Word (`\uf000-\uf0ff`) por guiones estándar.
  - Detección estadística de cabeceras y pies repetidos: normaliza dígitos a `#` (`_huella_linea`) y descarta líneas cortas que aparecen en la zona superior/inferior (3 primeras/últimas líneas) de al menos el 50 % de las páginas.
  - Eliminación de cabeceras BOUAH, paginación aislada e índices punteados.
  - Reconstrucción de párrafos (`reconstruir_parrafos`): une palabras partidas por guion al final de línea y respeta encabezados normativos (`Artículo`, `TÍTULO`, `CAPÍTULO`, `SECCIÓN`, `DISPOSICIÓN`, `ANEXO`) y elementos de lista.
- **Separación de archivos de salida:**
  - `Corpus/corpus_completo.txt`: texto limpio unido sin cabeceras de metadatos (usado en Fase 1).
  - `Corpus/textos/*.txt`: los 10 documentos por separado con 3 líneas iniciales (`# DOCUMENTO:`, `# ARCHIVO_ORIGEN:`, `# FUENTE:`), que `fase2/chunking.py` extrae aparte para no contaminar el texto indexado de los chunks y mantener trazabilidad.
- **Particularidad del corpus útil para la memoria:** 8 documentos regulan exclusivamente Máster Universitario y 2 reglamentos generales (*Evaluación de los Aprendizajes* y *Prácticas Académicas Externas - PAE*) regulan conjuntamente **Grado y Máster**, diferenciando condiciones en sus artículos (aprovechado en preguntas como `D22`).
- **Coherencia de LLM entre fases:** `Qwen/Qwen3.8-27B` en Hugging Face para el tokenizador de la Fase 1 y **`qwen/qwen3.8-27b`** vía API de Groq (`base_url="https://api.groq.com/openai/v1"`) en las Fases 2, 3 y 4.

---

## 3. Fase 1: Tokenizador Byte-Level BPE

- **Implementación propia desde cero (`fase1/bpe_tokenizer.py`):**
  - Sin librerías de tokenización (`tiktoken`, `tokenizers`, `sentencepiece`) ni en entrenamiento ni en codificación.
  - Pre-tokenización con el patrón `cl100k_base` de GPT-4 mediante `regex` (con alternativa aproximada en `re`) para impedir que las fusiones crucen fronteras entre palabras, cifras o signos.
  - Vocabulario inicial de **256 bytes** (`0`–`255`).
  - Optimización del entrenamiento: agrupa fragmentos idénticos con `Counter` y mantiene un índice invertido (`indice_pares`) para actualizar solo las secuencias afectadas en cada fusión, desempatando frecuencias iguales por los IDs más bajos.
  - `con_tamano_vocabulario(vocab_size)`: trunca las fusiones aprendidas del modelo maestro de `8.000` para obtener los tamaños menores sin reentrenar.
  - `_encode_fragmento` / `encode`: aplica siempre la fusión con **menor ID aprendido** (orden exacto de entrenamiento) y memoriza fragmentos frecuentes en `_cache_encode`.
  - `decode`: concatena primero todo el flujo de bytes y decodifica UTF-8 al final para no romper caracteres multibyte partidos entre dos tokens.
- **Verificación round-trip (`verificar_round_trip`):** comprobado `decode(encode(texto)) == texto` en cadenas vacías, tildes, espacios múltiples, tabuladores, emojis Unicode y sobre los **183.320 caracteres** íntegros de `Corpus/corpus_completo.txt`.
- **Entrenamiento:** **350 artículos** de `wikimedia/wikipedia` (`20231101.es`, cargados con `streaming=True` mediante `islice`, por encima del mínimo de 300).

### Resultados sobre el corpus del dominio (28.456 palabras)

| Tokenizador | Tamaño vocabulario | Tokens totales | Media tokens / palabra |
| :--- | :---: | :---: | :---: |
| BPE propio (español) | 1.000 | 71.753 | 2,522 |
| BPE propio (español) | 2.000 | 62.461 | 2,195 |
| BPE propio (español) | 4.000 | 54.818 | 1,926 |
| BPE propio (español) | 6.000 | 50.964 | 1,791 |
| BPE propio (español) | 8.000 | 48.481 | 1,704 |
| **`Qwen/Qwen3.8-27B`** | **248.077** | **40.283** | **1,416** |

- Con vocabulario `8.000`, el BPE propio usa aproximadamente un **20,3 % más** de tokens que `Qwen/Qwen3.8-27B` sobre el corpus UAH.
- **Extrapolación:** ajuste por mínimos cuadrados sobre los 5 tamaños probados:
  $$T(V) = 359825{,}06 \cdot V^{-0{,}2768} + 18594{,}6 \quad (R^2 = 1{,}00000)$$
  Estima **~25.485 tokens** de vocabulario en español para igualar los `40.283` tokens de Qwen (frente a sus `248.077`).
  - *Matiz importante para la memoria:* el $R^2 = 1{,}00000$ mide únicamente el ajuste sobre los 5 puntos observados (`1.000`–`8.000`); no valida por sí solo la precisión fuera de ese rango, por lo que debe presentarse como estimación orientativa.
- **Ejemplos representativos de segmentación (ver `fase1/resultados/informe_fase1.md`):**
  - Términos largos: `preinscripción` → `3` tokens tanto en BPE 8k (`pre`, `ins`, `cripción`) como en Qwen (`pre`, `ins`, `cripción`); `extracurriculares` → `5` en ambos.
  - Siglas y nombres propios: `DEPORDES` (`8` en BPE 8k frente a `3` en Qwen); `Universidad de Alcalá` (`7` en BPE 8k frente a `4` en Qwen).
  - **Cifras y fechas:** en `30/06/2026` (`7` tokens en BPE 8k vs. `10` en Qwen) y `29 de julio de 2022` (`7` vs. `10`), el BPE propio usa **menos** tokens porque `cl100k_base` agrupa hasta 3 dígitos seguidos (`\p{N}{1,3}`), mientras que Qwen tokeniza cada dígito por separado para facilitar el cálculo aritmético.
- **Respuesta a la pregunta teórica del enunciado** (*¿Por qué los LLM actuales usan vocabularios de cientos de miles de tokens si un vocabulario mucho menor dedicado al español logra un número de tokens parecido?*):
  1. **Cobertura multilingüe y múltiples alfabetos:** un LLM generalista reparte su presupuesto entre decenas de idiomas y sistemas de escritura (latino, CJK, árabe, cirílico, etc.) para evitar fragmentación excesiva en lenguas no inglesas.
  2. **Código fuente, matemáticas y formatos estructurados:** gran parte del vocabulario codifica palabras clave de programación, indentación (múltiples espacios), operadores, JSON/HTML y sintaxis LaTeX.
  3. **Compromiso longitud de secuencia vs. matriz de embeddings:** un vocabulario amplio acorta la secuencia $L$ (ahorrando cómputo cuadrático en autoatención y memoria KV-cache durante la generación), mientras que el coste adicional de las tablas `embed_tokens` y `lm_head` es pequeño en proporción al total de parámetros de modelos de 27B–120B.

---

## 4. Fase 2: Sistema RAG y conjunto de evaluación

- **Conjunto de evaluación (`Corpus/conjunto_evaluacion.json`):** **30 preguntas** redactadas sin copiar literalmente los textos:
  - **24 en dominio** (8 `parafraseada` `D01`–`D08`, 8 `siglas_cifras` `D09`–`D16` y 8 `multiparte` `D17`–`D24` con **2 fragmentos de referencia** cada una).
  - **6 fuera de dominio** (`F01`–`F06`): 3 sobre normativa/servicios UAH no incluidos en el corpus (Doctorado `F01`, nota de corte EvAU Grado `F02`, precios de cafetería y residencia `F03`) y 3 de conocimiento general (listas vs. tuplas en Python `F04`, capital de Portugal/río `F05`, escalado $1/\sqrt{d_k}$ en atención de Transformers `F06`).
- **Configuración del índice y generación (`fase2/rag.py`):**
  - Embeddings: `jinaai/jina-embeddings-v5-text-nano` con `default_task="retrieval"` y prompts asimétricos (`prompt_name="document"` al indexar y `prompt_name="query"` al buscar).
  - Contexto de documento: al generar cada embedding se antepone el título de la normativa (`f"{c.titulo_documento}\n{c.texto}"`) para desambiguar artículos similares entre reglamentos.
  - Base vectorial: `Qdrant` con similitud coseno y `k = 5` chunks recuperados e incluidos en el prompt.
  - LLM: `qwen/qwen3.8-27b` en Groq (`temperature=0.1`), limpiando posibles bloques `<think>...</think>` con `limpiar_bloques_think`.
- **Criterio de evaluación (`fase2/evaluacion.py`) — obligatorio explicarlo en la memoria:**
  - Un fragmento de referencia se da por recuperado si los `k = 5` chunks devueltos del **mismo documento** cubren al menos el **80 %** de sus caracteres (`UMBRAL_COBERTURA_DEFAULT = 0.80`).
  - Si el chunking partió el fragmento entre dos o más chunks consecutivos, se acumulan en una máscara `bytearray` los bloques contiguos coincidentes (`SequenceMatcher(..., autojunk=False)`, con longitud mínima `min(45, max(20, int(0.25 * len(ref))))`) para medir la cobertura conjunta sin contar dos veces las zonas solapadas.
  - En las preguntas **multiparte** (`2` fragmentos), solo se contabiliza acierto si **todos** los fragmentos superan el umbral del 80 %.
  - El `Recall@5` se calcula exclusivamente sobre las 24 preguntas del dominio.

### Comparativa de estrategias de chunking (`Recall@5`)

| Configuración | Estrategia | Tamaño / Overlap | Nº chunks | Long. media | Partidos recup. | Global `Recall@5` | Parafraseadas | Siglas/cifras | Multiparte | Fallos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `fijo_500_0` | fijo | 500 / 0 | 371 | 494 | 11 | **11/24 (45,8 %)** | 4/8 (50 %) | 7/8 (88 %) | 0/8 (0 %) | `D01`–`D03`, `D08`, `D12`, `D17`–`D24` |
| `recursivo_500_50` | recursivo | 500 / 50 | 551 | 333 | 6 | **15/24 (62,5 %)** | 4/8 (50 %) | 8/8 (100 %) | 3/8 (38 %) | `D02`, `D04`, `D05`, `D08`, `D20`–`D24` |
| `fijo_800_150` | fijo | 800 / 150 | 284 | 790 | 10 | **21/24 (87,5 %)** | 8/8 (100 %) | 8/8 (100 %) | 5/8 (62 %) | `D18`, `D21`, `D23` |
| **`recursivo_1000_200`** *(Elegida)* | recursivo | 1000 / 200 | **269** | 709 | **4** | **22/24 (91,7 %)** | **8/8 (100 %)** | **8/8 (100 %)** | **6/8 (75 %)** | **`D22`, `D23`** |

- **Justificación de la elección (`recursivo_1000_200`):** alcanza el mejor `Recall@5` global (`91,7%`), genera menos chunks redundantes (`269`) y reduce a menos de la mitad la fragmentación de pasajes de referencia (`4` partidos frente a `10`–`11` en tamaño fijo) gracias a los separadores estructurales (`\n\nArtículo `, `\n\nTÍTULO `, `\n\nCAPÍTULO `, `\n\nDISPOSICIÓN `, `\n\nANEXO`, `\n\n`) con `keep_separator=True`.
- **Matiz para la memoria:** no confundir `Recall@5` (métrica de recuperación documental) con corrección factual de la respuesta generada por el LLM (evaluada en Fase 3).

---

## 5. Fase 3: Agente con RAG e interfaz de chat

- **Diseño del agente (`fase3/agente.py`):**
  - Herramienta `buscar_master_uah(consulta)` declarada mediante *function calling* (`tool_choice="auto"`), con descripción detallada de los trámites cubiertos e instrucciones en su parámetro `consulta` para desambiguar seguimientos y dividir preguntas multiparte.
  - `AgenteRAG` recibe cualquier callable `funcion_busqueda(consulta, top_k)`, lo que permite enchufar directamente el índice vectorial (Fase 2/3) o el buscador híbrido (Fase 4).
  - Control de bucle hasta `max_iteraciones = 4` (en la última iteración desactiva `tools` para garantizar respuesta final) y registro completo del historial (`assistant` con `tool_calls` + `role="tool"` con `tool_call_id`).
- **Decisión autónoma de buscar (30 preguntas evaluadas de forma aislada):**
  - **En dominio:** **`24/24` (`100,0%`)**, con `36` invocaciones totales (`1,50` búsquedas/pregunta).
  - **Fuera de dominio:** **`1/6` (`16,7%`)**, con `2` llamadas solo en `F01` (Doctorado en la UAH: buscó para comprobar si existía en la normativa UAH e informó honestamente de que no consta). En `F02`–`F06` respondió directamente sin invocar la herramienta.
- **Consultas del agente y `Recall@5` sobre las 24 preguntas del dominio:**
  - Búsqueda directa con pregunta original (`k=5`): **`22/24` (`91,7%`)** — `8/8` parafraseadas, `8/8` siglas/cifras, `6/8` multiparte.
  - Consultas del agente acotando a top-5 chunks únicos (por mayor score): **`22/24` (`91,7%`)** — `8/8`, `8/8`, `6/8`.
  - Consultas del agente uniendo todas las búsquedas del turno: **`24/24` (`100,0%`)** — **`8/8` multiparte** (resuelve `D22` con 3 búsquedas y `D23` con 2 búsquedas focalizadas).
  - *Matiz metodológico obligatorio:* la unión de búsquedas del turno puede reunir más de `5` chunks únicos (hasta `5` por llamada), por lo que **no equivale a `Recall@5` estricto**, sino que cuantifica el beneficio práctico (y el coste en llamadas/tokens) de que el agente descomponga preguntas compuestas en varias consultas.
  - Buenos ejemplos de reformulación y descomposición recogidos en `fase3/resultados/informe_fase3.md`: `D01`, `D03`, `D04`, `D07`, `D17`, `D22`, `D23`.
- **Calidad de las respuestas (RAG directo de Fase 2 vs. Agente con RAG, juez independiente `openai/gpt-oss-120b`):**

| Subconjunto | Sistema | Correctas | Parciales | Incorrectas |
| :--- | :--- | :---: | :---: | :---: |
| **Global (30)** | RAG directo (Fase 2) | 23 (76,7 %) | 3 | 4 |
| **Global (30)** | **Agente con RAG (Fase 3)** | **28 (93,3 %)** | **2** | **0** |
| En dominio (24) | RAG directo (Fase 2) | 20 (83,3 %) | 3 | 1 |
| En dominio (24) | **Agente con RAG (Fase 3)** | **22 (91,7 %)** | **2** | **0** |
| Fuera de dominio (6) | RAG directo (Fase 2) | 3 (50,0 %) | 0 | 3 |
| Fuera de dominio (6) | **Agente con RAG (Fase 3)** | **6 (100,0 %)** | **0** | **0** |

- **Casos diferenciales clave:**
  - `D15` (`siglas_cifras`): el RAG directo sumó erróneamente un 50 % adicional al límite de `90 ECTS` inventando `135 ECTS` (`incorrecta`); el agente mantuvo el tope correcto de `90 ECTS` (`correcta`).
  - `D17`, `D22` y `D23` (`multiparte`): el RAG directo fue `parcial` en los tres casos (en `D17` omitió el matiz de acreditación de idioma extranjero; en `D22` y `D23` omitió la mitad que no entró en una única búsqueda); el agente logró `correcta` en los tres gracias a consultas separadas o más completas.
  - `F04`, `F05`, `F06` (`fuera_dominio` general): el RAG directo rechazó contestarlas por su prompt restrictivo al contexto normativo (`incorrecta`); el agente las respondió directamente con precisión (`correcta`).
  - `D02` y `D18` (únicos `parcial` del agente según el juez `openai/gpt-oss-120b`): en realidad **no son alucinaciones del agente**, sino un artefacto del juez automático al comparar solo contra `respuesta_referencia`. Comprobado en el corpus oficial que ambos datos añadidos por el agente son verídicos: en `D02`, la reducción del precio del crédito en planes en extinción figura en `directrices_de_extincion_de_masteres_universitarios_de_la_uah.txt` (punto 3); y en `D18`, el mínimo de `6 ECTS` en el primer curso a tiempo parcial figura en `normativa_de_matricula_y_permanencia_de_los_estudios_de_master_un.txt` (art. 9.2). Al no aparecer esos matices en la respuesta de referencia breve, `gpt-oss-120b` los penalizó como supuesta invención. *(Excelente punto para comentar en la memoria y la defensa sobre las limitaciones de un LLM juez sin acceso al corpus completo).*
- **Nota metodológica sobre el juez LLM:**
  - Se usó un modelo distinto al del agente (`openai/gpt-oss-120b` vía `--modelo-juez` con `temperature=0.0`), cumpliendo la indicación del enunciado (*"a mano o con otro LLM como juez"*). Aun así, conviene presentar el resultado como evaluación automática sobre `30` preguntas (muestra acotada) complementada con esta revisión manual de los casos `D02` y `D18`.
- **Conversación multiturno e interfaces:**
  - Prueba de seguimiento de 3 turnos en `informe_fase3.md` sobre reserva de plaza (`250 €` → *"¿Y en qué plazo hay que abonarla y qué ocurre con ese dinero si al final no me matriculo?"* → *"¿Y qué más dice sobre eso si no me admiten y quiero presentar una reclamación?"*), comprobando resolución de pronombres con el historial.
  - Interfaces listas para la defensa: web en Streamlit (`app_chat.py`, con `@st.cache_resource`, `st.session_state`, selector de `k`, reinicio de conversación, ejemplos rápidos y desplegable con las consultas y chunks recuperados) y terminal (`main.py`, comandos `/nuevo` y `/salir`). Ambas usan ya la búsqueda híbrida de la Fase 4.

---

## 6. Fase 4: Extensión del RAG — Opción A (Búsqueda híbrida BM25 + embeddings con RRF)

- **Opción elegida y justificación:** **Búsqueda híbrida (`fase4/busqueda_hibrida.py`)**, muy adecuada sobre el papel para normativa universitaria rica en siglas (`ECTS`, `TFM`, `PAE`, `e-BUAH`, `DEPORDES`), importes (`250 €`, `350 €`), porcentajes (`40%`, `50%`) y numeración de artículos.
- **Configuración experimental (`fase4/ejecutar_fase4.py`):**
  - Chunking: `recursivo_1000_200` (`269` chunks).
  - Motor semántico: `IndiceVectorialQdrant` con `jinaai/jina-embeddings-v5-text-nano`.
  - Motor léxico: `BM25Okapi` (`rank_bm25`) sobre `titulo_documento + texto`, con `tokenizar_texto` (`r"[0-9]+|[\w]+"` en minúsculas Unicode).
  - Recuperación por motor: `candidatos = 20` (en BM25 se filtran chunks con score nulo `<= 1e-12`).
  - Fusión: **Reciprocal Rank Fusion (RRF)** con `rrf_c = 60` ($\text{score}_{\text{RRF}}(d) = \sum_m \frac{1}{60 + \text{rank}_m(d)}$) y corte final `top_k = 5`.
- **Resultados obtenidos (`fase4/resultados/resultados_fase4.json`):**

| Métrica (`Recall@5`) | Vectorial (Fase 2) | Híbrida BM25 + RRF (Fase 4) | Diferencia |
| :--- | :---: | :---: | :---: |
| **Global (24 dominio)** | **22/24 (91,7 %)** | **22/24 (91,7 %)** | `0,0 pp` |
| Parafraseadas (8) | 8/8 (100,0 %) | 8/8 (100,0 %) | `0,0 pp` |
| Siglas y cifras (8) | 8/8 (100,0 %) | 8/8 (100,0 %) | `0,0 pp` |
| Multiparte (8) | 6/8 (75,0 %) | 6/8 (75,0 %) | `0,0 pp` |
| Fragmentos partidos recuperados | 4 | 4 | `0` |

- Preguntas ganadas por la híbrida: **ninguna**. Preguntas perdidas: **ninguna**. Fallan exactamente las mismas: **`D22` y `D23`**.
- **Matices internos detectados en el detalle por pregunta (`resultados_fase4.json`):**
  - En **`D10`** (`siglas_cifras`), la cobertura del fragmento sube de `0,9621` (`96,2%`) a `1,0000` (`100%`).
  - En **`D23`** (`multiparte`: composición de Comisión Evaluadora TFM + normas de presentación A4 / interlineado 1,5 / 250 palabras), el segundo fragmento pasa de **`0,0%`** en vectorial a **`46,03%`** en híbrida: no alcanza el umbral del 80 % para contar como acierto binario, pero demuestra que BM25 sí logra rescatar parcialmente el segundo subtema gracias a términos específicos que la búsqueda vectorial pura no posicionó en el top-5.
- **Explicación de causas para la memoria** (el enunciado indica explícitamente que un resultado sin mejora es igualmente válido si se analiza su causa, y `fase4/resultados/informe_fase4.md` solo incluye tablas):
  1. **Efecto techo en las categorías donde BM25 suele aportar más:** el modelo `jina-embeddings-v5-text-nano` ya obtenía `8/8` (`100%`) en `siglas_cifras` y `8/8` (`100%`) en `parafraseada`, por lo que no había margen de mejora en `Recall@5`.
  2. **Cuello de botella estructural en `D22` y `D23`:** ambas son preguntas multiparte con dos apartados normativos distantes dentro de una única consulta. Un reordenamiento léxico-semántico de la misma query sigue teniendo que competir por `5` huecos entre dos subtemas distintos; la solución real es la **descomposición en varias consultas** que realiza el agente en la Fase 3 (`24/24`).
  3. **Limitaciones de `tokenizar_texto`:** al usar `r"[0-9]+|[\w]+"`, términos con guion como `e-BUAH` se dividen en `['e', 'buah']`, se pierden símbolos como `%` o `€`, y no se aplica lematización en español ni filtrado explícito de *stopwords* (amortiguado por el término IDF de BM25).
  4. **Parámetro RRF sin pesos diferenciados:** la fórmula estándar asigna igual peso a ambos rankings (`c = 60`), aunque una variante ponderada o la fusión con el agente ya resuelve el 100 % de las consultas en extremo a extremo.

---

## 7. Dificultades encontradas y cómo se resolvieron

1. **Ruido estructural en los PDFs institucionales:** viñetas en área privada Unicode (`\uf000-\uf0ff`), cabeceras del BOUAH, índices con puntos y 3 páginas de plantillas/formularios vacíos. Resuelto en `preparar_corpus_uah.py` mediante normalización `NFKC`, detección estadística de cabeceras/pies repetidos y reconstrucción de párrafos por patrones normativos.
2. **Rendimiento del BPE en Python puro:** un bucle ingenuo sobre todo el texto habría sido lento. Resuelto agrupando fragmentos pre-tokenizados con `Counter`, manteniendo un índice invertido de pares (`indice_pares`) para actualizar solo secuencias afectadas y añadiendo caché de codificación (`_cache_encode`).
3. **Bloques de razonamiento `<think>...</think>` en Qwen:** `qwen/qwen3.8-27b` puede emitir trazas `<think>` antes de la respuesta o del JSON del juez. Resuelto con `limpiar_bloques_think` (`re.DOTALL`) tanto en `AsistenteRAGDirecto`, `AgenteRAG` y `extraer_json_respuesta`.
4. **Errores transitorios de la API de Groq (`429` y `400`):**
   - `HTTP 429` (límite de tasa): gestionado con reintentos y espera progresiva (`6 * (intento + 1)` s).
   - `HTTP 400` (`tool call validation failed` / `tool_use_failed`): observado en una ejecución previa de la Fase 3 cuando Qwen inventó un nombre de herramienta mal formado (`buscar_normalista_master_uah`). Resuelto en `AgenteRAG._llamar_llm` reintentando con `temperature=0.0` y forzando `tool_choice` al nombre exacto de `buscar_master_uah`. Además, `ejecutar_fase3.py` incorpora `--solo-juez` (reutiliza turnos del agente y respuestas del RAG directo ya guardadas para evaluar solo con `--modelo-juez`) y guardado incremental del progreso del juez en `evaluacion_calidad_respuestas.json` *(el bucle de los 30 turnos del agente sigue sin checkpoints intermedios)*.
5. **Dependencias y formato de embeddings Jina v5:** requiere `peft`, `trust_remote_code=True`, `default_task="retrieval"` y distinguir `prompt_name="document"` frente a `prompt_name="query"`.
6. **Codificación UTF-8 e importaciones en Windows PowerShell 5.1:** resuelto forzando `encoding="utf-8"` en lecturas/escrituras y `sys.stdout.reconfigure(encoding="utf-8")`. Recordar que los scripts de Fases 1–3 deben lanzarse como módulo (`python -m fase1.ejecutar_fase1`, `python -m fase2.ejecutar_fase2`, `python -m fase3.ejecutar_fase3`), mientras que `fase4/ejecutar_fase4.py` añade `RAIZ_PROYECTO` a `sys.path`.

---

## 8. Índice rápido de informes, datos y gráficas para la memoria

- **Informes Markdown:**
  - `fase1/resultados/informe_fase1.md`
  - `fase2/resultados/informe_fase2.md`
  - `fase3/resultados/informe_fase3.md`
  - `fase4/resultados/informe_fase4.md`
- **Datos detallados (JSON):**
  - `Corpus/fuentes_dominio.json` y `Corpus/conjunto_evaluacion.json`
  - `fase1/resultados/resultados_fase1.json`
  - `fase2/resultados/resultados_fase2.json` y `fase2/resultados/respuestas_rag_directo.json`
  - `fase3/resultados/resultados_fase3.json` y `fase3/resultados/evaluacion_calidad_respuestas.json`
  - `fase4/resultados/resultados_fase4.json`
- **Gráficas PNG listas para insertar en la memoria:**
  - `fase1/resultados/curva_vocabulario_bpe.png`
  - `fase1/resultados/extrapolacion_vocabulario.png`
  - `fase2/resultados/comparativa_chunking_recall.png`
  - `fase3/resultados/comparativa_agente_vs_rag.png`
  - `fase4/resultados/comparativa_hibrida_vs_vectorial.png`
