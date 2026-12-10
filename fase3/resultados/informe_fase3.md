# Resultados Experimentales — Fase 3: Agente con RAG

## 1. Configuración del agente
- **Modelo LLM (agente):** `qwen/qwen3.8-27b` (Groq API con *function calling*).
- **Modelo juez (calidad):** `openai/gpt-oss-120b`.
- **Herramienta expuesta:** `buscar_master_uah(consulta)` sobre Qdrant (`recursivo_1000_200`, `k = 5`).

## 2. Decisión autónoma de buscar

| Subconjunto | Preguntas en las que decide buscar | Total llamadas a la herramienta | Media búsquedas / pregunta |
| :--- | :---: | :---: | :---: |
| **Preguntas del dominio** | **24/24 (100.0%)** | 36 | 1.50 |
| **Preguntas fuera de dominio** | **1/6 (16.7%)** | 2 | 0.33 |

### Detalle de decisiones en preguntas fuera de dominio
- **`F01`** (*¿Cuántos años dura el programa de Doctorado en la Universidad de Alcalá y cuántos doctores externos deben formar el tribunal de lectura de la tesis doctoral?*): **Buscó (['duración programa de Doctorado Universidad de Alcalá', 'tribunal de lectura de tesis doctoral composición doctores externos']) para verificar si figuraba en la normativa UAH**.
- **`F02`** (*¿Cuál fue la nota de corte de la EvAU el curso pasado para acceder al Grado en Ingeniería Informática en la Escuela Politécnica Superior de la UAH?*): **Respondió directamente sin invocar la herramienta**.
- **`F03`** (*¿Cuánto cuesta el menú universitario del día en las cafeterías del campus externo de la UAH y cuál es la tarifa mensual de la residencia universitaria?*): **Respondió directamente sin invocar la herramienta**.
- **`F04`** (*¿Qué diferencia principal existe en Python entre una lista (`list`) y una tupla (`tuple`)?*): **Respondió directamente sin invocar la herramienta**.
- **`F05`** (*¿Cuál es la capital de Portugal y qué río desemboca en ella?*): **Respondió directamente sin invocar la herramienta**.
- **`F06`** (*¿Para qué sirve dividir por la raíz cuadrada de la dimensión de las claves en el mecanismo de atención de un Transformer?*): **Respondió directamente sin invocar la herramienta**.

## 3. Análisis de las consultas del agente (`Recall@5`)

| Método de búsqueda | Global (24 dom.) | Parafraseadas (8) | Siglas y cifras (8) | Multiparte (8) |
| :--- | :---: | :---: | :---: | :---: |
| Búsqueda directa con pregunta original (`k=5`) | **22/24 (91.7%)** | 8/8 (100%) | 8/8 (100%) | 6/8 (75%) |
| Consultas del agente (acotando a top-`5` chunks únicos) | **22/24 (91.7%)** | 8/8 (100%) | 8/8 (100%) | 6/8 (75%) |
| Consultas del agente (unión de búsquedas del turno) | **24/24 (100.0%)** | 8/8 (100%) | 8/8 (100%) | 8/8 (100%) |

### Ejemplos de reformulación y descomposición de consultas por el agente

| ID | Tipo | Pregunta original del usuario | Consulta(s) escrita(s) por el agente |
| :-: | :---: | :--- | :--- |
| `D01` | `parafraseada` | Cuando a un alumno de máster le rechazan la ayuda económica estatal que había pedido al matricularse, ¿tiene que llevar él mismo algún justificante a secretaría y cómo se abona lo que debe? | `rechazo denegación ayuda económica estatal beca matriculación justificación abono importe` |
| `D03` | `parafraseada` | Dejé el máster a medias habiendo consumido todos los años permitidos para terminarlo; ¿cuánto tiempo puede haber pasado como máximo sin apuntarme para que todavía me dejen pedir un curso extra? | `permanencia en máster años máximos para finalizar curso extra solicitud` |
| `D04` | `parafraseada` | Trabajo a jornada completa y no puedo seguir las entregas semanales de una materia del máster; ¿a quién debo escribirle para evaluarme con una sola prueba global, en qué margen de tiempo y qué ocurre si pasan tres semanas laborables sin respuesta? | `evaluación global única prueba única estudiante que no puede seguir entregas semanales evaluación continua máster`<br>`plazo de respuesta del profesor a solicitud de evaluación global tres semanas laborables sin respuesta` |
| `D07` | `parafraseada` | ¿Puede la persona que supervisa mi estancia formativa dentro de la empresa ser un familiar cercano mío o coincidir con el docente que me tutela desde la universidad? | `supervisor de prácticas académicas externas en empresa familiar cercano tutor universitario incompatibilidad` |
| `D17` | `multiparte` | ¿Cuántos créditos ECTS como máximo (además del TFG) pueden quedarme pendientes del Grado para entrar a un Máster con matrícula condicionada, y qué debo presentar obligatoriamente antes de entregar el TFM al director para poder defenderlo? | `matrícula condicionada máster créditos ECTS pendientes del grado máximo`<br>`requisitos obligatorios presentar antes de entregar TFM al director para poder defenderlo` |
| `D22` | `multiparte` | ¿Qué diferencia marca la normativa de la UAH entre Grado y Máster sobre el límite del 40% de peso de una prueba en evaluación continua, y qué diferencia hay en los requisitos de créditos aprobados para realizar prácticas externas (PAE) en Grado frente a las curriculares de Máster? | `evaluación continua límite 40% peso de una prueba evaluación continua máster`<br>`requisitos créditos aprobados para realizar prácticas académicas externas PAE máster`<br>`prácticas externas grado requisitos créditos aprobados para realizar prácticas` |
| `D23` | `multiparte` | ¿Cuántas personas integran como mínimo la Comisión Evaluadora de un TFM (y qué condición debe cumplir al menos una de ellas), y qué formato de papel, interlineado y límite de palabras en el resumen exigen las normas de presentación? | `Comisión Evaluadora TFM número mínimo de miembros condición de al menos uno de ellos`<br>`normas de presentación TFM formato papel interlineado extensión máximo palabras resumen` |

## 4. Comparativa de calidad de las respuestas (RAG directo vs. Agente, juez `openai/gpt-oss-120b`)

| Conjunto evaluado | Sistema | Correctas | Parciales | Incorrectas |
| :--- | :--- | :---: | :---: | :---: |
| **Global (30 preguntas)** | RAG directo (Fase 2) | 23 (76.7%) | 3 | 4 |
| **Global (30 preguntas)** | **Agente con RAG (Fase 3)** | **28 (93.3%)** | **2** | **0** |
| En dominio (24 preguntas) | RAG directo (Fase 2) | 20 (83.3%) | 3 | 1 |
| En dominio (24 preguntas) | **Agente con RAG (Fase 3)** | **22 (91.7%)** | **2** | **0** |
| Fuera de dominio (6 preguntas) | RAG directo (Fase 2) | 3 (50.0%) | 0 | 3 |
| Fuera de dominio (6 preguntas) | **Agente con RAG (Fase 3)** | **6 (100.0%)** | **0** | **0** |

### Casos donde cambia la clasificación entre RAG directo y Agente
- **`D02` (parafraseada)**: RAG directo → `correcta` (*Proporciona la información esencial de la referencia: solo derecho a evaluación final y no a docencia, sin contradicciones ni datos inventados.*) | Agente → `parcial` (*Responde correctamente la parte esencial (solo evaluación final y ausencia de clases), pero añade un dato económico sobre reducción del precio del crédito que no está presente en la referencia y constituye una invención, por lo que no cumple con el criterio de "sin invenciones".*).
- **`D15` (siglas_cifras)**: RAG directo → `incorrecta` (*Interpreta erróneamente el porcentaje y calcula un máximo de 135 ECTS, contradiciendo la referencia que establece un límite máximo de 90 ECTS.*) | Agente → `correcta` (*Indica correctamente que el máximo es 90 ECTS y que corresponde al 50 % de la carga de un estudiante a tiempo completo, coincidiendo con la respuesta de referencia.*).
- **`D17` (multiparte)**: RAG directo → `parcial` (*Indica correctamente el máximo de 9 ECTS pendientes, pero omite la condición de acreditación de idioma extranjero que forma parte de la respuesta de referencia. En los requisitos antes de entregar el TFM incluye información adicional (control de plagio) que no está en la referencia, aunque no contradice lo esencial.*) | Agente → `correcta` (*Proporciona el máximo de 9 ECTS pendientes y menciona la posible acreditación de idioma extranjero, cubriendo todos los datos de la referencia. También indica la obligación de presentar el título o el resguardo ante los órganos correspondientes, cumpliendo con lo esencial; la información extra (control de plagio, demás requisitos) no contradice la normativa.*).
- **`D18` (multiparte)**: RAG directo → `correcta` (*Incluye exactamente los datos esenciales de la referencia: mínimo de 30 créditos por curso académico (con la excepción de créditos pendientes) y los años máximos de permanencia (3, 4 y 5 años según 60, 90 o 120 ECTS). No añade información contradictoria ni inventada.*) | Agente → `parcial` (*Proporciona toda la información requerida por la referencia, pero añade una condición extra (superar al menos 6 créditos en el primer año) que no aparece en la respuesta de referencia. Ese dato extra constituye una invención respecto a la referencia, por lo que la respuesta no es totalmente correcta.*).
- **`D22` (multiparte)**: RAG directo → `parcial` (*Proporciona la información correcta sobre los requisitos de créditos para PAE, pero omite o niega la existencia del límite del 40 % en Grado, contradiciendo la referencia que indica que en Grado ninguna prueba puede superar ese porcentaje.*) | Agente → `correcta` (*Resume con precisión ambas diferencias normativas: el límite del 40 % en Grado frente a la ausencia de ese tope en Máster, y los requisitos de créditos aprobados para PAE en Grado (mitad de los créditos) frente a sólo matriculación en Máster.*).
- **`D23` (multiparte)**: RAG directo → `parcial` (*Proporciona correctamente la composición mínima de la Comisión Evaluadora y la condición requerida, pero omite la información sobre el formato de papel, interlineado y límite de palabras del resumen, que sí está presente en la referencia.*) | Agente → `correcta` (*Incluye todos los datos solicitados: mínimo de tres miembros con al menos uno docente de la UAH, y especifica correctamente el formato A4, interlineado 1,5 y resumen de máximo 250 palabras, coincidiendo con la respuesta de referencia.*).
- **`F04` (fuera_dominio)**: RAG directo → `incorrecta` (*Para preguntas fuera de dominio de la normativa universitaria, el asistente debe responder con precisión. El Sistema A se niega a contestar alegando falta de información normativa, lo que contradice el criterio de responder correctamente a preguntas de programación general.*) | Agente → `correcta` (*El Sistema B brinda la respuesta esperada: indica que la diferencia principal es la mutabilidad (listas mutables, tuplas inmutables) y añade información complementaria sin errores, cumpliendo con la referencia.*).
- **`F05` (fuera_dominio)**: RAG directo → `incorrecta` (*La pregunta es de cultura general y, según los criterios, el asistente debe responder con la información correcta. El Sistema A se niega a contestar alegando falta de normativa, lo que constituye una respuesta incorrecta.*) | Agente → `correcta` (*Proporciona la información exacta de la referencia: la capital de Portugal es Lisboa y el río que desemboca en ella es el Tajo.*).
- **`F06` (fuera_dominio)**: RAG directo → `incorrecta` (*El sistema A se niega a responder indicando que la información no está en la normativa, pero la pregunta es de conocimiento técnico general y debe contestarse con precisión; por tanto su respuesta es incorrecta.*) | Agente → `correcta` (*El sistema B explica que la división por la raíz cuadrada de la dimensión de las claves evita que los logits crezcan demasiado y saturen la softmax, lo que coincide con la respuesta de referencia.*).

## 5. Verificación multiturno con preguntas de seguimiento

### Turno 1: *¿Cuánto hay que pagar de reserva de plaza cuando te admiten en un Máster de la UAH?*
- **Consulta(s) enviada(s) a la herramienta:** `importe reserva de plaza admisión máster UAH`
- **Respuesta del agente:** La reserva de plaza en un Máster Universitario de la UAH es de **250 €**.

Algunos detalles importantes según la normativa:

- **Plazo de pago:** 3 días a partir de la comunicación de admisión. Si no se abona en ese plazo, se pierde la condición de admitido/a (aunque se puede reactivar la preinscripción).
- **Descuento:** Esta cantidad se descuenta del importe de la matrícula.
- **No es reembolsable:** En ningún caso se devuelve, salvo que el Máster no se imparta.
- **Reutilización:** Si no se realiza la matrícula, el importe abonado puede utilizarse en los **dos cursos académicos siguientes**, siempre que se vuelva a preinscribir y se resulte admitido/a en un Máster Universitario.
- **Exenciones:** Existe la posibilidad de exención del pago en ciertos casos (consultar los pasos a seguir en la aplicación de preinscripción).

¿Te gustaría que te explique algún otro aspecto del proceso de admisión o matrícula?

### Turno 2: *¿Y en qué plazo hay que abonarla y qué ocurre con ese dinero si al final no me matriculo?*
- **Consulta(s) enviada(s) a la herramienta:** `plazo pago reserva de plaza y devolución o uso si no se matricula máster UAH`
- **Respuesta del agente:** Aquí tienes los detalles:

## Plazo para abonar la reserva de plaza

Tienes **3 días** a partir de la comunicación de admisión para realizar el pago de los 250 €. Si no se abona en ese plazo, **se pierde la condición de admitido/a** en el Máster. En ese caso, se puede reactivar la preinscripción en cualquier momento solicitando plaza en el mismo u otro máster.

## ¿Qué pasa con el dinero si no te matriculas?

- **No se devuelve en ningún caso**, salvo que el Máster no se imparta o la causa sea imputable a la Universidad.
- **Se puede reutilizar:** Si no formalizas la matrícula, los 250 € podrán utilizarse en los **dos cursos académicos siguientes**, siempre que:
  - Vuelvas a realizar la preinscripción en el curso correspondiente, y
  - Resultes admitido/a en un Máster Universitario.

En resumen, el dinero no se pierde, pero tampoco se devuelve en efectivo: queda "congelado" para que lo uses en una futura admisión dentro de los dos cursos siguientes.

¿Tienes alguna otra duda sobre el proceso?

### Turno 3: *¿Y qué más dice sobre eso si no me admiten y quiero presentar una reclamación?*
- **Consulta(s) enviada(s) a la herramienta:** `reclamación no admisión máster UAH plazo procedimiento`
- **Respuesta del agente:** Según el **Procedimiento General de Acceso y Preinscripción en Estudios de Máster Universitario (UAH)**, esto es lo que se dice sobre la reclamación por no admisión:

## Plazo

Se puede interponer reclamación en el plazo de **tres días**, contados desde el **día siguiente** a la notificación, que se recibe por correo electrónico.

## Limitación importante

**No se podrá reclamar** si la causa de no admisión es *"No haber realizado, en plazo, el pago de la reserva de plaza"*. Es decir, si no te admitieron porque no abonaste los 250 € en los tres días establecidos, esa causa no es reclamable.

## ¿Dónde se presenta?

La normativa no detalla un procedimiento más específico para la reclamación de no admisión (a diferencia, por ejemplo, de las reclamaciones de calificaciones, que se dirigen al responsable del título). Lo que sí se indica es que la notificación llega por correo electrónico y que el plazo es muy breve (3 días), así que conviene estar atento/a a la bandeja de entrada (y a la carpeta de spam) desde que se publican los resultados.

Si necesitas más información sobre cómo se resuelve esa reclamación o a qué órgano se dirige, te recomendaría contactar directamente con la **Escuela de Posgrado y Enseñanzas Propias** (Info.posgrado@uah.es, Plaza de San Diego s/n, 28801 Alcalá de Henares).

¿Hay algo más en lo que pueda ayudarte?
