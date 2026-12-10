# Apuntes para la memoria

Resumen de resultados disponibles y observaciones que conviene tener presentes al redactar. La Fase 4 sigue pendiente.

## Fase 1: Tokenizador BPE

- Entrenamiento con 350 artículos de Wikipedia en español; evaluación sobre el corpus normativo UAH (28.456 palabras, 183.320 caracteres).
- El BPE propio reduce tokens al crecer el vocabulario: 71.753 con vocabulario 1.000; 54.818 con 4.000; 48.481 con 8.000. Qwen/Qwen3.8-27B produce 40.283 tokens (1,416 tokens/palabra), frente a 1,704 del BPE propio de 8.000.
- En esta prueba, el BPE de 8.000 usa aproximadamente un 20,3 % más tokens que Qwen. La segmentación propia puede ser más compacta en algunos números y fechas, pero no en todos los términos, siglas o nombres propios.
- La curva ajustada estima un vocabulario de unos 25.485 para igualar el recuento de Qwen. Es una extrapolación desde cinco tamaños probados (hasta 8.000): el R² alto describe el ajuste en esos puntos, pero no valida por sí solo la estimación fuera del rango.
- Se verificó `decode(encode(texto)) == texto` sobre todo el corpus.

## Fase 2: RAG y chunking

- Evaluación de recuperación sobre 24 preguntas de dominio: 8 parafraseadas, 8 con siglas/cifras y 8 multiparte. Para considerar recuperado un fragmento de referencia, los cinco chunks deben cubrir al menos el 80 %; en preguntas multiparte deben recuperarse todos.
- `recursivo_1000_200` fue la mejor de las cuatro configuraciones probadas: 22/24 (91,7 %), con 8/8 parafraseadas, 8/8 de siglas/cifras y 6/8 multiparte. Se seleccionó para las fases siguientes.
- Comparación global: `fijo_500_0` 11/24 (45,8 %); `recursivo_500_50` 15/24 (62,5 %); `fijo_800_150` 21/24 (87,5 %); `recursivo_1000_200` 22/24.
- El fallo más claro de `fijo_500_0` fue 0/8 en multiparte: chunks pequeños sin solapamiento separan información necesaria. Incluso la configuración elegida falla en 2/8 multiparte (D22 y D23), cuando la pregunta requiere recuperar información de apartados alejados.
- No confundir esta métrica de recuperación con la corrección factual de las respuestas: son evaluaciones distintas. La prueba es pequeña y el resultado corresponde a este conjunto de preguntas.

## Fase 3: Agente con RAG

- Agente con `qwen/qwen3.8-27b`, function calling y el índice `recursivo_1000_200` (`k=5`). Buscó en 24/24 preguntas del dominio; realizó 36 búsquedas en total (1,5 por pregunta). En preguntas fuera del dominio buscó en 1/6; respondió directamente en las otras cinco.
- Con un máximo de cinco chunks únicos, las consultas del agente recuperan 22/24, igual que la búsqueda con la pregunta original. La unión de las búsquedas del turno recupera 24/24, incluidos los ocho casos multiparte. Esta unión puede superar cinco chunks, así que no es una comparación equivalente de Recall@5; refleja el beneficio de hacer búsquedas adicionales y su coste.
- El juez automático clasificó al agente con 30/30 respuestas correctas, frente a 24/30 del RAG directo (en dominio: 24/24 frente a 21/24). Casos destacados: D15 (confusión entre límite de 90 ECTS y un 50 % adicional), D22 y D23 (partes omitidas por el RAG directo), y F04-F06 (el RAG directo se negó a responder preguntas generales que el agente sí contestó).
- Este 100 % es una valoración del mismo modelo Qwen usado para generar las respuestas, no una revisión humana ni una evaluación independiente. Presentarlo como resultado del juez automático y evitar concluir que garantiza ausencia de errores. Conviene verificar manualmente cifras, plazos y afirmaciones normativas.
- La prueba multiturno sobre reserva de plaza mostró continuidad: el agente respondió sobre el importe, el plazo y la reclamación usando preguntas de seguimiento.

## Errores y límites observados

- Durante una ejecución anterior de la Fase 3, Qwen llamó a una herramienta con un nombre mal formado (`buscar_normalista_master_uah`). Groq devolvió HTTP 400 por una herramienta no declarada. El HTTP 429 previo solo causó una espera; no fue la causa del fallo. En aquella ejecución no había guardado intermedio y se perdieron las preguntas procesadas antes del error.
- Los resultados actuales de Fase 3 sí están generados. Sin embargo, al revisar el código actual, se observa un reintento para errores de validación de herramientas, pero no aparecen los puntos de control mencionados en las notas anteriores. No afirmar que la recuperación completa ni la reanudación tras interrupciones estén implementadas o probadas.
- Las 30 preguntas de Fase 3 son una muestra acotada; el 100 % del juez no permite generalizar a consultas reales sin evaluación adicional.

## Fase 4: extensión del RAG

- Pendiente de elegir e implementar una opción (búsqueda híbrida con BM25 + embeddings y RRF, reranking o HyDE), integrarla en la herramienta del agente y comparar Recall@k por tipo de pregunta con Fase 2.
- Aún no hay resultados que incluir. La búsqueda híbrida es una opción especialmente pertinente para siglas, artículos y cifras, pero se debe registrar y justificar la decisión final y evaluar el resultado, incluso si no mejora.

## Archivos de resultados

- [Informe de Fase 1](./fase1/resultados/informe_fase1.md)
- [Informe de Fase 2](./fase2/resultados/informe_fase2.md)
- [Informe de Fase 3](./fase3/resultados/informe_fase3.md)
