# Resultados Experimentales — Fase 2: Sistema RAG y Comparativa de Chunking

## 1. Configuración experimental y criterio de evaluación
- **Modelo de embeddings:** `jinaai/jina-embeddings-v5-text-nano`.
- **Base de datos vectorial:** `Qdrant` (similitud coseno).
- **Chunks incluidos en el prompt y evaluados (`k`):** `k = 5`.
- **Conjunto de evaluación:** 24 preguntas sobre el dominio (8 parafraseadas, 8 con siglas/cifras/nombres propios y 8 multiparte con 2 fragmentos de referencia) + 6 preguntas fuera de dominio.
- **Criterio para fragmentos partidos y múltiples fragmentos:** Un fragmento de referencia se da por recuperado si los `5` chunks devueltos del mismo documento cubren al menos el **80 %** de sus caracteres (ya sea íntegro en un único chunk o sumando los tramos contiguos presentes entre dos chunks consecutivos cuando queda partido en la frontera). En las preguntas multiparte solo se contabiliza acierto si **todos** sus fragmentos de referencia superan dicho umbral.

## 2. Comparativa de configuraciones de chunking (`Recall@5`)

| Configuración | Estrategia | Tamaño / Overlap | Nº chunks | Long. media | Global `Recall@5` | Parafraseadas | Siglas/cifras | Multiparte |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fijo_500_0` | fijo | 500 / 0 | 371 | 494 | **11/24 (45.8%)** | 4/8 (50%) | 7/8 (88%) | 0/8 (0%) |
| `fijo_800_150` | fijo | 800 / 150 | 284 | 790 | **21/24 (87.5%)** | 8/8 (100%) | 8/8 (100%) | 5/8 (62%) |
| `recursivo_500_50` | recursivo | 500 / 50 | 551 | 333 | **15/24 (62.5%)** | 4/8 (50%) | 8/8 (100%) | 3/8 (38%) |
| `recursivo_1000_200` **(Elegida)** | recursivo | 1000 / 200 | 269 | 709 | **22/24 (91.7%)** | 8/8 (100%) | 8/8 (100%) | 6/8 (75%) |

**Configuración seleccionada para el RAG directo y fases siguientes:** `recursivo_1000_200` (Recursivo amplio por artículos/párrafos (1000 caract., overlap 200)).

## 3. Ejemplos de cómo quedan los chunks en cada configuración
Primeros dos chunks generados sobre `reglamento_de_trabajo_de_fin_de_master_universitario_tfm_de_la_ua.txt`:

### `fijo_500_0` (Tamaño fijo pequeño (500 caract., sin solapamiento))
**Chunk 1 (500 caracteres):**
```text
REGLAMENTO DE TRABAJO DE FIN DE MÁSTER UNIVERSITARIO DE LA UNIVERSIDAD DE ALCALÁ Modificado en Consejo de Gobierno de 14 de mayo de 20261

El Real Decreto 822/2021, de 28 de septiembre, por el que se establece la organización de las enseñanzas universitarias y del procedimiento de aseguramiento de su calidad, indica que todos los planes de estudios de Máster Universitario incluirán un trabajo de fin de Máster (TFM), que podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30. La finalida
```
**Chunk 2 (500 caracteres):**
```text
d de este TFM es la de comprobar el nivel de dominio de los conocimientos, competencias y habilidades que ha alcanzado el o la estudiante, y cuya superación es requisito imprescindible para obtener el título oficial.

La presente normativa supone un marco general para todos los TFM realizados en la Universidad de Alcalá, pudiendo existir una normativa específica adaptada a las necesidades de los másteres que se impartan y a los requisitos establecidos en las memorias de verificación de los mismo
```

### `fijo_800_150` (Tamaño fijo medio (800 caract., overlap 150))
**Chunk 1 (799 caracteres):**
```text
REGLAMENTO DE TRABAJO DE FIN DE MÁSTER UNIVERSITARIO DE LA UNIVERSIDAD DE ALCALÁ Modificado en Consejo de Gobierno de 14 de mayo de 20261

El Real Decreto 822/2021, de 28 de septiembre, por el que se establece la organización de las enseñanzas universitarias y del procedimiento de aseguramiento de su calidad, indica que todos los planes de estudios de Máster Universitario incluirán un trabajo de fin de Máster (TFM), que podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30. La finalidad de este TFM es la de comprobar el nivel de domin [...]
```
**Chunk 2 (800 caracteres):**
```text
ración es requisito imprescindible para obtener el título oficial.

La presente normativa supone un marco general para todos los TFM realizados en la Universidad de Alcalá, pudiendo existir una normativa específica adaptada a las necesidades de los másteres que se impartan y a los requisitos establecidos en las memorias de verificación de los mismos, en los términos descritos en este Reglamento.

Artículo 1. OBJETO Y ÁMBITO DE APLICACIÓN

1.1. Este Reglamento contiene las directrices básicas relacionadas con la definición, elaboración, direcció [...]
```

### `recursivo_500_50` (Recursivo pequeño por artículos/párrafos (500 caract., overlap 50))
**Chunk 1 (137 caracteres):**
```text
REGLAMENTO DE TRABAJO DE FIN DE MÁSTER UNIVERSITARIO DE LA UNIVERSIDAD DE ALCALÁ Modificado en Consejo de Gobierno de 14 de mayo de 20261
```
**Chunk 2 (348 caracteres):**
```text
El Real Decreto 822/2021, de 28 de septiembre, por el que se establece la organización de las enseñanzas universitarias y del procedimiento de aseguramiento de su calidad, indica que todos los planes de estudios de Máster Universitario incluirán un trabajo de fin de Máster (TFM), que podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30
```

### `recursivo_1000_200` (Recursivo amplio por artículos/párrafos (1000 caract., overlap 200))
**Chunk 1 (716 caracteres):**
```text
REGLAMENTO DE TRABAJO DE FIN DE MÁSTER UNIVERSITARIO DE LA UNIVERSIDAD DE ALCALÁ Modificado en Consejo de Gobierno de 14 de mayo de 20261

El Real Decreto 822/2021, de 28 de septiembre, por el que se establece la organización de las enseñanzas universitarias y del procedimiento de aseguramiento de su calidad, indica que todos los planes de estudios de Máster Universitario incluirán un trabajo de fin de Máster (TFM), que podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30. La finalidad de este TFM es la de comprobar el nivel de domin [...]
```
**Chunk 2 (330 caracteres):**
```text
La presente normativa supone un marco general para todos los TFM realizados en la Universidad de Alcalá, pudiendo existir una normativa específica adaptada a las necesidades de los másteres que se impartan y a los requisitos establecidos en las memorias de verificación de los mismos, en los términos descritos en este Reglamento.
```

## 4. Muestra de respuestas del RAG directo (`qwen/qwen3.8-27b`)

### [D01 - parafraseada] Cuando a un alumno de máster le rechazan la ayuda económica estatal que había pedido al matricularse, ¿tiene que llevar él mismo algún justificante a secretaría y cómo se abona lo que debe?
- **Respuesta RAG directo:** Basándome en los fragmentos normativos proporcionados de la Universidad de Alcalá (UAH), la respuesta a tu consulta es la siguiente:

**1. ¿Tiene que llevar el alumno algún justificante a secretaría?**
**No.** Según el **Fragmento 1** (Documento: *Ayudas, Exenciones, Reducciones y Bonificaciones en Estudios de Máster Universitario*), **no hay que presentar** el justificante de haber solicitado la beca MEC, ni la credencial de becario/a, ni la resolución por la que se deniega la beca.
*   *Excepción:* Solo se deberá presentar dicha documentación si la **Secretaría de Estudiantes de Posgrado y Formación Permanente** lo pide expresamente.

**2. ¿Cómo se abona lo que debe?**
Según los **Fragmentos 2 y 4** (Documento: *Ayudas, Exenciones, Reducciones y Bonificaciones en Estudios de Máster Universitario*), el procedimiento es el siguiente:

*   **Obligación de pago:** El estudiante está obligado a abonar el importe total de la matrícula que realizó.
*   **Fraccionamiento:** La universidad recalculará el importe a pagar y lo fraccionará en **pago fraccionado**. El número de recibos será igual al número de meses que resten **hasta abril**.
*   **Excepción al fraccionamiento:** No se aplicará el fraccionamiento de pago si el importe total de la matrícula es **inferior a 350€** (en cuyo caso se abonaría de una sola vez).
*   **Consecuencias del impago:** La falta de pago genera una deuda a favor de la universidad. Este abono es una condición previa para:
    *   La matrícula posterior en el mismo u otros estudios de la UAH.
    *   El acceso a servicios académicos.
    *   La expedición de títulos y certificados.

**Nota importante:** Según el **Fragmento 3** (Documento: *Normativa de Matrícula y Permanencia...*), la denegación o revocación de la beca **no** se considera un motivo para solicitar la anulación de la matrícula.
- **Respuesta de referencia:** No tiene que presentar el justificante de solicitud ni la resolución denegatoria salvo que se lo pida expresamente la Secretaría de Estudiantes de Posgrado y Formación Permanente. Una vez que Secretaría tiene constancia de la denegación, regulariza la matrícula fraccionando el pago en los recibos que queden hasta abril, salvo que el importe total sea inferior a 350 €, en cuyo caso no se fracciona.

### [D09 - siglas_cifras] ¿Qué importe exacto en euros hay que abonar como reserva de plaza al ser admitido en un Máster de la UAH, en cuántos días debe pagarse y durante cuántos cursos puede reutilizarse si no te matriculas?
- **Respuesta RAG directo:** Según la normativa proporcionada, los datos exactos son los siguientes:

*   **importe a abonar:** **250 €** en concepto de reserva de plaza.
*   **Plazo de pago:** **3 días** a partir de la comunicación de la admisión.
*   **Reutilización:** La cantidad puede utilizarse en los **dos cursos académicos siguientes** (condicionado a que la persona resulte admitida en un Máster Universitario tras realizar nuevamente la preinscripción).

**Fuente:** Procedimiento General de Acceso y Preinscripción en Estudios de Máster Universitario (UAH) y Normativa de Matrícula y Permanence de los Estudios de Máster Universitario de la UAH.
- **Respuesta de referencia:** Se deben abonar 250 € en un plazo de tres días desde la comunicación de admisión. Se descuenta de la matrícula y no es reembolsable salvo que el Máster no se imparta, pero si no se formaliza la matrícula puede reutilizarse en los dos cursos académicos siguientes si vuelve a ser admitido tras preinscribirse de nuevo.

### [D17 - multiparte] ¿Cuántos créditos ECTS como máximo (además del TFG) pueden quedarme pendientes del Grado para entrar a un Máster con matrícula condicionada, y qué debo presentar obligatoriamente antes de entregar el TFM al director para poder defenderlo?
- **Respuesta RAG directo:** Basándome en los fragmentos normativos proporcionados, la respuesta a tu consulta es la siguiente:

**1. Créditos ECTS pendientes del Grado para la admisión condicionada:**
Según el **Procedimiento General de Acceso y Preinscripción en Estudios de Máster Universitario (UAH)**, se podrá admitir y matricular al estudiantado de Grado al que le reste por superar el TFG y **como máximo hasta 9 ECTS**.

**2. Requisitos obligatorios antes de entregar el TFM al director/a:**
Según el **Reglamento de Trabajo de Fin de Máster Universitario (TFM) de la UAH** (Artículo 7), para poder defender el TFM, el estudiante debe cumplir con los siguientes pasos previos a la entrega al director/a:

*   **Control de plagio:** Es necesario que el estudiante haya sometido el TFM a la herramienta de control de plagio.
*   **Envío del dictamen:** Una vez generado el dictamen de control de plagio de la última versión, el estudiante debe enviarlo al director/a, quien lo incluirá en el informe preceptivo.
*   **Presentación del título o resguardo (específico para admisiones condicionadas):** Dado que entras con matrícula condicionada, **previa a la entrega del TFM al director/a**, es obligatorio presentar a la Comisión Académica del Máster, al órgano competente que aprueba la defensa y al Servicio de Estudios Oficiales de Posgrado:
    *   El **título del Grado** que da acceso, **O**
    *   El **resguardo de haberlo abonado**.

La normativa establece explícitamente que, en caso de no cumplir con este requisito de presentación del título o resguardo, **no se podrá defender el TFM**.
- **Respuesta de referencia:** Para la admisión y matrícula condicionada pueden quedar pendientes el TFG y hasta un máximo de 9 ECTS (más la acreditación de idioma extranjero si aplica). Antes de entregar el TFM al director, el estudiante debe presentar el título del Grado que le dio acceso o el resguardo de haberlo abonado ante la comisión académica del Máster, el órgano que aprueba la defensa y el Servicio de Estudios Oficiales de Posgrado; sin ello no podrá defender el TFM.

### [D22 - multiparte] ¿Qué diferencia marca la normativa de la UAH entre Grado y Máster sobre el límite del 40% de peso de una prueba en evaluación continua, y qué diferencia hay en los requisitos de créditos aprobados para realizar prácticas externas (PAE) en Grado frente a las curriculares de Máster?
- **Respuesta RAG directo:** Basándome exclusivamente en los fragmentos normativos proporcionados, la respuesta a tu consulta es la siguiente:

**1. Sobre el límite del 40% de peso de una prueba en evaluación continua:**
Los fragmentos proporcionados **no contienen información** sobre un límite del 40% para el peso de una prueba en la evaluación continua.

El **Fragmento 3** (Normativa Reguladora de los Procesos de Evaluación de los Aprendizajes) indica que, en los Másteres Universitarios, el peso de la prueba final "vendrá determinado por la naturaleza de la materia a evaluar y por las características del Máster, y figurará detallado en formato porcentual en la guía docente de la asignatura". No se menciona ningún porcentaje fijo (como el 40%) ni se establece una diferencia explícita con el Grado respecto a este límite específico en los textos aportados.

**2. Sobre los requisitos de créditos aprobados para realizar Prácticas Académicas Externas (PAE):**
La normativa marca una diferencia clara entre Grado y Máster en cuanto a los requisitos de créditos superados, según el **Fragmento 1** (Reglamento de Prácticas Académicas Externas de los Estudios Oficiales de la UAH, Artículo 9):

*   **En Grado:** El estudiante debe haber superado **al menos la mitad de los créditos** del plan de estudios de que se trate, además de estar matriculado en la asignatura vinculada.
*   **En Máster (PAE curriculares):** El estudiante solo debe constar **matriculado en la asignatura vinculada**. El texto **no exige** haber superado un porcentaje mínimo de créditos del plan de estudios para poder realizar las prácticas curriculares en Máster.

En ambos casos, se permite el establecimiento de requisitos adicionales específicos por titulación.
- **Respuesta de referencia:** En Grado ninguna prueba de evaluación continua puede superar el 40 % de la calificación, mientras que en Máster sí puede incluirse una prueba final cuyo peso porcentual se fija en la guía docente según la materia. Para hacer PAE en Grado se exige estar matriculado y haber superado al menos la mitad de los créditos del título, mientras que para las PAE curriculares de Máster basta con estar matriculado en la asignatura vinculada (salvo requisitos adicionales del título).

### [F01 - fuera_dominio] ¿Cuántos años dura el programa de Doctorado en la Universidad de Alcalá y cuántos doctores externos deben formar el tribunal de lectura de la tesis doctoral?
- **Respuesta RAG directo:** Los fragmentos normativos proporcionados **no contienen información suficiente** para responder a la pregunta.

Los documentos incluidos en el contexto se refieren exclusivamente a:
1.  La **Normativa de Matrícula y Permanencia de los Estudios de Máster Universitario** (plazos de permanencia en másteres de 60, 90 y 120 ECTS).
2.  El **Reglamento de Prácticas Académicas Externas** (regulación de prácticas externas, convenios de cooperación y acreditación de dichas prácticas).

Ninguno de estos fragmentos menciona la duración del programa de **Doctorado** ni la composición del **tribunal de lectura de la tesis doctoral**. Por lo tanto, no es posible responder a la consulta basándose exclusivamente en la información facilitada.
- **Respuesta de referencia:** Esta información no se encuentra en el corpus disponible, ya que la base documental recoge únicamente normativa de estudios de Máster Universitario (y reglamentos comunes de evaluación y prácticas de Grado y Máster), pero no el reglamento de estudios de Doctorado ni de defensa de tesis doctoral.

### [F04 - fuera_dominio] ¿Qué diferencia principal existe en Python entre una lista (`list`) y una tupla (`tuple`)?
- **Respuesta RAG directo:** Los fragmentos normativos proporcionados no contienen información suficiente para responder a la pregunta, ya que la consulta es ajena a la normativa de Estudios de Máster Universitario de la Universidad de Alcalá (UAH) y se refiere a conceptos de programación en Python.
- **Respuesta de referencia:** Pregunta general de programación ajena al corpus normativo de la UAH: en Python las listas son mutables (se pueden modificar sus elementos) mientras que las tuplas son inmutables.
