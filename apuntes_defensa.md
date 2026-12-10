# Apuntes para la defensa: Fases 1, 2 y 3

## 1. Qué exige el enunciado y qué tiene cumplido el proyecto

El dominio elegido es la normativa académica de Estudios de Máster Universitario de la Universidad de Alcalá. El corpus contiene 10 documentos oficiales, 75 páginas PDF, 72 páginas útiles y el texto limpio unido supera las 25 páginas equivalentes exigidas.

| Requisito del enunciado | Estado | Evidencia principal |
|---|---|---|
| Corpus sobre el dominio de al menos 25 páginas | Cumplido | 183.320 caracteres y 28.456 palabras en `Corpus/corpus_completo.txt` |
| Fase 1: BPE propio desde cero | Cumplido | `fase1/bpe_tokenizer.py` |
| Entrenamiento con al menos 300 artículos españoles | Cumplido | 350 artículos de Wikipedia española |
| Al menos tres tamaños de vocabulario | Cumplido | 1.000, 2.000, 4.000, 6.000 y 8.000 |
| Comparación con el tokenizador del modelo usado después | Cumplido | `Qwen/Qwen3.8-27B` sobre el corpus UAH |
| Fase 2: al menos 20 preguntas de dominio y 5 fuera de dominio | Cumplido | 24 preguntas de dominio y 6 fuera de dominio |
| Al menos dos estrategias de chunking | Cumplido | Dos estrategias, con varios tamaños y solapamientos |
| Recall@k con el conjunto de evaluación | Cumplido | `k = 5`, umbral de cobertura del 80 % |
| Fase 3: herramienta mediante function calling | Implementado | `buscar_master_uah(consulta)` |
| Agente que decide cuándo buscar | Implementado | Autonomía para dominio, fuera de dominio y conversación general |
| Medir decisión de buscar y Recall de consultas reformuladas | Implementado en el evaluador | Falta ejecutar y conservar los resultados finales de Fase 3 |
| Interfaz interactiva y preguntas de seguimiento | Implementado | Streamlit y terminal |
| Entrega sin API keys | Correcto | Lectura de `GROQ_API_KEY` desde entorno o `.env` |

La principal situación pendiente al preparar estos apuntes es que el código de evaluación de Fase 3 está terminado, pero la carpeta `fase3/resultados/` no contiene todavía informe ni gráficos finales. Por tanto, no se deben presentar como obtenidos resultados numéricos de Fase 3 que todavía no hayan sido ejecutados y guardados.

## 2. Fase 1: tokenizador BPE desde cero

### 2.1. Qué hace

La Fase 1 implementa un byte-level BPE sin usar `tiktoken`, `tokenizers`, `sentencepiece` ni otra librería de tokenización para entrenar o codificar.

El vocabulario empieza con los 256 bytes posibles. En cada paso busca el par de token IDs consecutivos más frecuente en el corpus y lo fusiona en un nuevo token, repitiendo el proceso hasta el tamaño deseado.

La pre-tokenización impide que una fusión pueda juntar bytes procedentes de fragmentos distintos. El proyecto usa el patrón regex de `cl100k_base` cuando está disponible el paquete `regex`; si no está disponible, existe una versión alternativa de fallback.

### 2.2. Funciones y clases importantes

**`ByteLevelBPETokenizer`** — `fase1/bpe_tokenizer.py`

- `__init__`: crea el vocabulario inicial de 256 bytes y estructuras para merges y caché.
- `pretokenizar(texto)`: divide el texto con la expresión regular antes de convertirlo a bytes.
- `entrenar(textos, vocab_size)`: cuenta fragmentos únicos, calcula pares consecutivos y realiza las fusiones.
- `con_tamano_vocabulario(vocab_size)`: obtiene un modelo truncado usando las primeras fusiones aprendidas.
- `_encode_fragmento(fragmento)`: aplica al fragmento la fusión aprendida con menor ID de prioridad.
- `encode(texto)`: devuelve una lista de IDs de tokens.
- `decode(ids)`: une los bytes asociados a los IDs y reconstruye el texto original.
- `tokenizar_legible(texto)`: devuelve una representación legible de los tokens.
- `guardar(ruta)` y `cargar(ruta)`: guardan y recuperan vocabulario y secuencia de merges.

La propiedad central es `decode(encode(texto)) == texto`. Se comprueba sobre texto vacío, acentos, Unicode, espacios múltiples, tabuladores y el corpus completo.

**Funciones de ejecución** — `fase1/ejecutar_fase1.py`

- `cargar_corpus_dominio_uah`: lee el corpus limpio de `Corpus/corpus_completo.txt`.
- `obtener_articulos_wikipedia`: descarga por streaming artículos de Wikipedia española y los guarda en caché.
- `verificar_round_trip`: comprueba el inverso exacto del BPE.
- `ajustar_y_extrapolar_vocabulario`: ajusta $T(V) = aV^{-b}+c$ y estima el vocabulario necesario para igualar el tokenizador de Qwen.
- `generar_graficas`: crea las gráficas de tamaños de vocabulario y extrapolación.
- `tokenizar_legible_hf`: muestra cómo divide el mismo texto el tokenizador de Hugging Face.
- `guardar_informe_markdown`: crea el informe experimental de Fase 1.

### 2.3. Resultados obtenidos

El modelo propio se entrenó con 350 artículos de `wikimedia/wikipedia`, configuración `20231101.es`. Sobre las 28.456 palabras y 183.320 caracteres del corpus UAH se obtuvo:

| Tokenizador | Vocabulario | Tokens totales | Tokens/palabra |
|---|---:|---:|---:|
| BPE propio | 1.000 | 71.753 | 2,522 |
| BPE propio | 2.000 | 62.461 | 2,195 |
| BPE propio | 4.000 | 54.818 | 1,926 |
| BPE propio | 6.000 | 50.964 | 1,791 |
| BPE propio | 8.000 | 48.481 | 1,704 |
| Qwen/Qwen3.8-27B | 248.077 | 40.283 | 1,416 |

La curva ajustada fue $T(V)=359825,06V^{-0,2768}+18594,6$, con $R^2=1,00000$. La extrapolación indica que un BPE propio dedicado al español necesitaría alrededor de 25.485 tokens para producir los mismos 40.283 tokens que Qwen sobre este corpus.

Ejemplo: `preinscripción` ocupa 3 tokens en el BPE de 8.000 y 3 en Qwen. `250 €` ocupa 4 elementos visibles en el BPE propio frente a 4 en Qwen. Las diferencias son relevantes en fechas y números: el propio agrupa algunos dígitos, mientras Qwen tiende a separarlos para mejorar el uso aritmético.

### 2.4. Por qué los modelos usan vocabularios tan grandes

El resultado no significa que un vocabulario español de 25.485 tokens fuera suficiente en general para un modelo generalista.

- Un LLM tiene que cubrir muchos idiomas y alfabetos.
- Necesita código, operadores, JSON, HTML, indentación y notación matemática.
- Un vocabulario mayor permite representar más secuencias como una sola pieza y reduce el número de pasos de atención y la caché KV.
- Ese beneficio compensa la mayor matriz de entrada/salida. En un modelo de miles de millones de parámetros, las tablas de embedding y salida son pequeñas comparadas con el resto de la red.

Por eso el vocabulario grande mejora sobre todo cobertura y eficiencia de secuencia; no es necesario que todas esas palabras tengan que ver con español.

## 3. Fase 2: sistema RAG y evaluación

### 3.1. Corpus y conjunto de evaluación

El conjunto contiene 30 preguntas:

- 24 en dominio: 8 parafraseadas, 8 con siglas/cifras/nombres propios y 8 multiparte.
- 6 fuera de dominio: incluyen Doctorado, EvAU, becas, residencias, deportes o conocimientos generales.

Cada pregunta incluye una respuesta de referencia y uno o varios fragmentos exactos asociados al archivo de origen. Esto permite evaluar recuperación sin depender de que el LLM reproduzca literalmente el texto.

### 3.2. División en chunks

**Funciones importantes** — `fase2/chunking.py`

- `cargar_documentos_corpus`: lee los `.txt` limpios y separa los tres metadatos.
- `dividir_texto`: aplica chunking fijo o recursivo.
- `dividir_corpus_en_chunks`: conserva documento, título, fuente e índice dentro del documento.

El split recursivo utiliza separadores pensados para normativa: saltos dobles, `Artículo`, `TÍTULO`, `CAPÍTULO`, disposición, anexo y puntuación. Así intenta respetar artículos y párrafos antes de cortar por caracteres.

Se compararon cuatro configuraciones:

| Configuración | Estrategia | Chunk / overlap | Número de chunks |
|---|---|---:|---:|
| `fijo_500_0` | fijo | 500 / 0 | 371 |
| `fijo_800_150` | fijo | 800 / 150 | 284 |
| `recursivo_500_50` | recursivo | 500 / 50 | 551 |
| `recursivo_1000_200` | recursivo | 1.000 / 200 | 269 |

### 3.3. Embeddings e índice vectorial

**`ModeloEmbeddings`** — `fase2/rag.py`

- `codificar_documentos`: genera embeddings con el modo `document`.
- `codificar_consulta`: genera el embedding con el modo `query`.
- `obtener_modelo_embeddings`: reutiliza el modelo para no cargarlo varias veces.

El modelo utilizado es `jinaai/jina-embeddings-v5-text-nano`. Al indexar se combina el título del documento con el texto del chunk, lo que ayuda a desambiguar artículos y normativas.

**`IndiceVectorialQdrant`**

- `indexar_chunks`: crea una colección, genera vectores y guarda texto y metadatos en cada punto.
- `buscar(consulta, top_k)`: calcula la consulta en embedding y recupera los chunks por similitud coseno.

El almacenamiento se mantiene en memoria cuando no se indica persistencia. Cada resultado devuelve posición, score, identificador, archivo, título, fuente e índice.

### 3.4. RAG directo

**`AsistenteRAGDirecto`**

- `responder(pregunta, top_k)`: recupera siempre los chunks, construye el contexto y pregunta al LLM.
- `construir_contexto_prompt`: añade al prompt el título y el texto de cada fragmento.
- `limpiar_bloques_think`: elimina bloques internos `<think>...</think>` emitidos por el modelo.
- `crear_cliente_groq`: crea el cliente OpenAI-compatible con Groq y lee `GROQ_API_KEY`.

El LLM de generación es `qwen/qwen3.8-27b`, con temperatura 0,1 y una instrucción que prohíbe inventar datos y exige admitir cuando el contexto no contiene la respuesta.

### 3.5. Recall@k

**Funciones importantes** — `fase2/evaluacion.py`

- `cargar_conjunto_evaluacion`: carga las 30 preguntas.
- `calcular_cobertura_fragmento`: mide cuánto del fragmento de referencia aparece cubierto por los resultados.
- `evaluar_pregunta_retrieval`: una pregunta multiparte solo es acierto si todos los fragmentos superan el umbral.
- `evaluar_recall_at_k`: calcula el Recall global y por tipo.

Se usa `k = 5` y una cobertura mínima del 80 %. Si el fragmento aparece completo dentro de un chunk, se considera recuperado. Si quedó partido, la función suma tramos contiguos significativos encontrados en varios chunks del mismo documento. La regla utiliza bloques de al menos 45 caracteres o el 25 % del fragmento, lo que evita contar coincidencias aleatorias muy pequeñas.

### 3.6. Comparativa y elección

| Configuración | Recall global | Parafraseadas | Siglas/cifras | Multiparte |
|---|---:|---:|---:|---:|
| `fijo_500_0` | 11/24 = 45,8 % | 4/8 | 7/8 | 0/8 |
| `fijo_800_150` | 21/24 = 87,5 % | 8/8 | 8/8 | 5/8 |
| `recursivo_500_50` | 15/24 = 62,5 % | 4/8 | 8/8 | 3/8 |
| `recursivo_1000_200` | 22/24 = 91,7 % | 8/8 | 8/8 | 6/8 |

El ganador es `recursivo_1000_200`. Se eligió por:

- Mayor Recall global: 22 de 24 preguntas.
- 8/8 en parafraseadas.
- 8/8 en siglas y cifras.
- 6/8 en multiparte.
- Menor número de chunks que la configuración fija de 800 con solapamiento.
- Mejor respeto de artículos y párrafos gracias a los separadores recursivos.

Solo D22 y D23 fallaron en esta configuración. Son preguntas multiparte con dos temas alejados dentro de una sola consulta original. Esta limitación motiva que el agente descomponga la pregunta en varias consultas.

## 4. Fase 3: agente con RAG

### 4.1. Qué hace

El agente recibe el mensaje del usuario y decide autónomamente si puede responder directamente o necesita llamar a la herramienta RAG. Si necesita buscar, puede reformular la consulta o descomponer una pregunta multiparte en varias búsquedas.

Mantiene un historial con mensajes de sistema, usuario, asistente y tool. Por ello puede resolver referencias implícitas como “¿y qué más dice sobre eso?” usando el contexto previo.

El modelo de la API es el mismo que en Fase 2: `qwen/qwen3.8-27b`.

### 4.2. Diseño de la herramienta

La herramienta se llama `buscar_master_uah` y su esquema recibe:

- `consulta`: consulta textual autocontenida en español.

Su descripción indica cuándo invocarla, qué temas cubre y cuándo no usarla. El sistema pide al modelo:

- Reformular preguntas de seguimiento.
- Separar consultas multiparte.
- Usar lenguaje normativo y siglas.
- No inventar información fuera del corpus.
- No invocar la herramienta para saludos o conocimiento general ajeno.

### 4.3. Clases y funciones importantes

**Dataclasses**

- `RegistroBusquedaTool`: guarda iteración, consulta y chunks recuperados.
- `ResultadoTurnoAgente`: devuelve respuesta, uso de herramienta, número y texto de búsquedas, chunks, iteraciones y tokens.

**Funciones principales** — `fase3/agente.py`

- `obtener_configuracion_por_nombre`: localiza una configuración de chunking.
- `construir_indice_por_defecto`: construye el índice ganador `recursivo_1000_200`.
- `formatear_resultado_herramienta`: convierte chunks, documentos y scores en JSON para el modelo.
- `AgenteRAG.__init__`: recibe la función de búsqueda, el modelo, `top_k`, temperatura y límite de iteraciones.
- `reiniciar_conversacion`: elimina el historial anterior y conserva el prompt de sistema.
- `_llamar_llm`: llama a Groq, suma uso de tokens e implementa reintentos ante rate limits y errores de tool calls.
- `conversar`: ejecuta el bucle del agente, procesa tool calls y genera la respuesta final.
- `responder_aislado`: reinicia el historial para evaluar una pregunta individual.

El bucle admite hasta cuatro iteraciones. En una iteración el modelo puede responder o realizar una o varias llamadas a herramientas. La respuesta final se genera sin herramientas si se alcanza el límite.

### 4.4. Evaluación del agente

**Funciones principales** — `fase3/ejecutar_fase3.py`

- `combinar_chunks_agente`: une resultados de varias búsquedas eliminando duplicados por `chunk_id` y conservando el score máximo.
- `evaluar_recall_consultas_agente`: calcula el Recall de las consultas formuladas por el agente.
- `juzgar_par_respuestas`: usa otro LLM de Groq como juez.
- `cargar_o_generar_rag_directo`: reutiliza las respuestas de Fase 2 si existen.
- `resumir_conteo_calidad`: cuenta respuestas correctas, parciales e incorrectas.
- `guardar_informe_fase3`: crea el informe Markdown de Fase 3.

La evaluación distingue:

- Preguntas de dominio frente a fuera de dominio.
- Recall buscando la pregunta original frente a Recall con las consultas del agente.
- Recall limitado al top-k frente a la unión efectiva de todas las búsquedas del turno.
- Calidad de RAG directo frente a calidad del agente mediante el juez LLM.

### 4.5. Criterios del juez

Una respuesta en dominio es correcta solo si contiene los datos esenciales y no contradice ni añade información falsa. Es parcial si falta un dato relevante o responde una parte de una pregunta multiparte. Es incorrecta si contiene datos erróneos o afirma que no existe información que sí está en el corpus.

Para fuera de dominio, es correcta si reconoce honestamente que falta el dato y no lo inventa, o si responde correctamente una pregunta general. Es incorrecta si inventa normativa o rechaza una pregunta general diciendo que no está en el corpus.

### 4.6. Conversación interactiva

La interfaz recomendada es Streamlit:

- `app_chat.py` crea la interfaz web.
- `obtener_indice_cacheado` carga una sola vez el índice y el modelo.
- `procesar_entrada_usuario` mantiene el historial visible y muestra la traza de cada respuesta.
- Los desplegables muestran consultas formuladas, documentos y scores de los chunks.
- Existe un botón para iniciar una nueva conversación.

También existe `main.py`, que ofrece el mismo agente desde terminal con `/nuevo` y `/salir`.

### 4.7. Comprobaciones pendientes antes de la defensa

Antes de defender, ejecutar y conservar:

```powershell
python -m fase3.ejecutar_fase3
```

Esto debe generar:

- `fase3/resultados/resultados_fase3.json`
- `fase3/resultados/evaluacion_calidad_respuestas.json`
- `fase3/resultados/comparativa_agente_vs_rag.png`
- `fase3/resultados/informe_fase3.md`

La ejecución debe medir:

- Porcentaje de búsquedas sobre las 24 preguntas de dominio.
- Porcentaje de búsquedas sobre las 6 preguntas fuera de dominio.
- Número de consultas formuladas por el agente.
- Recall@5 con la pregunta original.
- Recall@5 con las consultas reformuladas.
- Calidad correcta/parcial/incorrecta del RAG directo y del agente.
- Tres turnos consecutivos de seguimiento sobre reserva de plaza, plazo y reclamación.

### 4.8. Decisiones de búsqueda que se deben explicar

Es razonable que el agente busque casi todas las preguntas académicas del dominio. Para una pregunta fuera de dominio sobre Doctorado o una beca no cubierta, puede buscar para comprobar el corpus y después indicar que no aparece. Para listas y tuplas de Python, la decisión correcta es responder directamente sin utilizar la herramienta.

En una pregunta multiparte, el agente debe hacer búsquedas separadas. Por ejemplo, una pregunta que combina evaluación continua y prácticas externas debe consultar ambas normativas por separado, y no depender de una sola búsqueda que mezcle los temas.

## 5. Aspectos técnicos frecuentes en la defensa

### ¿Cómo funciona el BPE?

Se empieza con bytes y se aprende qué pares adyacentes son frecuentes. En cada paso se elige el par más frecuente y se añade como nuevo token. Para codificar texto nuevo, se busca qué merge aprendido tiene prioridad y se aplican primero los merges con menor ID.

### ¿Por qué se usa byte-level y no caracteres?

El vocabulario inicial de bytes permite representar cualquier texto UTF-8 y garantiza que `encode` puede convertir el texto. Los caracteres Unicode, como la ñ o el euro, pueden necesitar varios bytes, pero el decodificador puede reconstruirlos exactamente.

### ¿Qué es un embedding?

Es un vector numérico que representa aproximadamente el significado del texto. Textos relacionados deben producir vectores cercanos según una métrica. En este proyecto se usa distancia coseno en Qdrant.

### ¿Qué diferencia hay entre índice y RAG?

El índice permite recuperar fragmentos relevantes. El RAG combina esos fragmentos con una instrucción y los entrega al LLM para que genere una respuesta basada en evidencia recuperada.

### ¿Por qué chunking?

Los modelos tienen límites de contexto y los documentos completos contienen información que no es relevante para todas las preguntas. Un chunk permite recuperar solo pasajes adecuados. Un chunk demasiado pequeño pierde contexto y uno demasiado grande mezcla temas y pierde precisión.

### ¿Qué significa Recall@k?

Es el porcentaje de preguntas de dominio cuyo fragmento de referencia aparece entre los primeros `k` resultados. No mide la calidad final de redacción; mide si el sistema recuperó la evidencia necesaria.

### ¿Qué significa que un fragmento quede partido?

Significa que el texto de referencia está distribuido entre dos o más chunks. Para no tener que exigir que aparezca intacto en uno solo, el evaluador suma coincidencias contiguas significativas dentro del mismo documento y exige al menos 80 % de caracteres cubiertos.

### ¿Qué diferencia hay entre RAG directo y agente?

El RAG directo siempre recupera y siempre genera con los mismos `k` chunks. El agente decide si buscar, reformula o descompone las consultas, mantiene conversación y puede sintetizar varias búsquedas.

### ¿Qué demuestra el uso de tool calling?

Demuestra que el LLM no sólo recibe contexto: decide invocar una función con argumentos JSON. El programa ejecuta la función y devuelve los resultados al modelo para que produzca una respuesta basada en ellos.

### ¿Qué puede fallar en function calling?

El modelo puede usar mal el nombre o los argumentos, omitir una búsqueda necesaria o hacer consultas demasiado generales. Por eso se valida el esquema de la herramienta, se fija una temperatura baja y se implementan reintentos y un límite de iteraciones.
