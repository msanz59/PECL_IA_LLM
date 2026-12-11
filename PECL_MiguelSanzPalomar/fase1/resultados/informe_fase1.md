# Resultados Experimentales — Fase 1: Tokenizador Byte-Level BPE

## 1. Datos de entrenamiento y evaluación
- **Corpus de entrenamiento BPE:** 350 artículos de Wikipedia en español (`wikimedia/wikipedia`, `20231101.es`).
- **Corpus del dominio (Normativa Máster UAH):** 28,456 palabras (183,320 caracteres).
- **Modelo LLM de referencia:** `Qwen/Qwen3.8-27B` (tamaño de vocabulario oficial: 248,077 tokens).

## 2. Comparativa global de tokens sobre el corpus del dominio

| Tokenizador | Tamaño vocabulario | Tokens totales (corpus UAH) | Media tokens / palabra |
| :--- | :---: | :---: | :---: |
| BPE propio (español) | 1,000 | 71,753 | 2.522 |
| BPE propio (español) | 2,000 | 62,461 | 2.195 |
| BPE propio (español) | 4,000 | 54,818 | 1.926 |
| BPE propio (español) | 6,000 | 50,964 | 1.791 |
| BPE propio (español) | 8,000 | 48,481 | 1.704 |
| **`Qwen/Qwen3.8-27B`** | **248,077** | **40,283** | **1.416** |

## 3. Extrapolación del tamaño de vocabulario
- Curva ajustada sobre los puntos del BPE propio: $T(V) = 359825.06 \cdot V^{-0.2768} + 18594.6$ ($R^2 = 1.00000$).
- **Estimación extrapolada:** Para producir aproximadamente **40,283 tokens** (igualando a `Qwen/Qwen3.8-27B`), nuestro tokenizador BPE dedicado al español necesitaría un vocabulario de aproximadamente **25,485 tokens** (frente a los 248,077 del modelo).

## 4. División de ejemplos del dominio UAH

| Categoría | Texto original | BPE propio (1.000) | BPE propio (8.000) | `Qwen/Qwen3.8-27B` |
| :--- | :--- | :--- | :--- | :--- |
| Término del dominio | `preinscripción` | `p`, `re`, `in`, `s`, `cri`, `p`, `ción` (7) | `pre`, `ins`, `cripción` (3) | `pre`, `ins`, `cripción` (3) |
| Término del dominio | `extracurriculares` | `e`, `x`, `tra`, `cu`, `r`, `r`, `ic`, `ula`, `res` (9) | `ex`, `tra`, `cur`, `ric`, `ulares` (5) | `extr`, `ac`, `ur`, `ric`, `ulares` (5) |
| Término del dominio | `reconocimiento` | `re`, `con`, `oci`, `miento` (4) | `re`, `con`, `oci`, `miento` (4) | `re`, `con`, `oc`, `imiento` (4) |
| Siglas y nombres propios | `ECTS` | `E`, `C`, `T`, `S` (4) | `EC`, `T`, `S` (3) | `ECT`, `S` (2) |
| Siglas y nombres propios | `e-BUAH` | `e`, `-`, `B`, `U`, `A`, `H` (6) | `e`, `-B`, `UA`, `H` (4) | `e`, `-B`, `UA`, `H` (4) |
| Siglas y nombres propios | `DEPORDES` | `D`, `E`, `P`, `O`, `R`, `D`, `E`, `S` (8) | `D`, `E`, `P`, `O`, `R`, `D`, `E`, `S` (8) | `DE`, `POR`, `DES` (3) |
| Siglas y nombres propios | `Universidad de Alcalá` | `U`, `n`, `ivers`, `idad`, ` de`, ` Al`, `cal`, `á` (8) | `Un`, `ivers`, `idad`, ` de`, ` Al`, `cal`, `á` (7) | `Universidad`, ` de`, ` Alcal`, `á` (4) |
| Cifras e importes | `250 €` | `2`, `5`, `0`, ` `, `<0xE2>`, `<0x82>`, `<0xAC>` (7) | `250`, `<0x20><0xE2>`, `<0x82>`, `<0xAC>` (4) | `2`, `5`, `0`, ` €` (4) |
| Cifras e importes | `120 ECTS` | `1`, `20`, ` E`, `C`, `T`, `S` (6) | `120`, ` E`, `C`, `T`, `S` (5) | `1`, `2`, `0`, ` E`, `CTS` (5) |
| Fechas | `30/06/2026` | `3`, `0`, `/`, `0`, `6`, `/`, `20`, `2`, `6` (9) | `30`, `/`, `0`, `6`, `/`, `202`, `6` (7) | `3`, `0`, `/`, `0`, `6`, `/`, `2`, `0`, `2`, `6` (10) |
| Fechas | `29 de julio de 2022` | `2`, `9`, ` de`, ` j`, `ul`, `io`, ` de`, ` `, `20`, `2`, `2` (11) | `29`, ` de`, ` julio`, ` de`, ` `, `202`, `2` (7) | `2`, `9`, ` de`, ` julio`, ` de`, ` `, `2`, `0`, `2`, `2` (10) |
| Frase del corpus | `El TFM podrá contar con un mínimo de 6 créditos ECTS y un máximo de 30.` | `El`, ` T`, `F`, `M`, ` po`, `dr`, `á`, ` con`, `tar`, ` con`, ` un`, ` m`, `ín`, `im`, `o`, ` de`, ` `, `6`, ` c`, `r`, `é`, `di`, `tos`, ` E`, `C`, `T`, `S`, ` y`, ` un`, ` m`, `á`, `x`, `im`, `o`, ` de`, ` `, `3`, `0`, `.` (39) | `El`, ` T`, `F`, `M`, ` podr`, `á`, ` contar`, ` con`, ` un`, ` mín`, `imo`, ` de`, ` `, `6`, ` cr`, `é`, `di`, `tos`, ` E`, `C`, `T`, `S`, ` y`, ` un`, ` máximo`, ` de`, ` `, `30`, `.` (29) | `El`, ` T`, `FM`, ` podrá`, ` contar`, ` con`, ` un`, ` mínimo`, ` de`, ` `, `6`, ` créditos`, ` E`, `CTS`, ` y`, ` un`, ` máximo`, ` de`, ` `, `3`, `0`, `.` (22) |

## 5. Argumentos clave para la pregunta teórica de la memoria
*¿Por qué los LLM actuales usan vocabularios de cientos de miles de tokens si un vocabulario mucho menor dedicado al español logra un número de tokens parecido?*

1. **Cobertura multilingüe y múltiples alfabetos:** Un LLM generalista (`Qwen3`, `gpt-oss`, etc.) no solo procesa español; reparte su presupuesto de tokens entre decenas de lenguas (inglés, español, chino CJK, japonés, árabe, ruso, hindi...). Sin un vocabulario grande (~150k–200k), los idiomas distintos del inglés sufren fragmentación excesiva, encareciendo la inferencia y reduciendo la ventana de contexto efectiva.
2. **Código fuente, matemáticas y formatos estructurados:** Gran parte del vocabulario moderno reserva tokens para palabras clave de programación, secuencias de espacios de indentación, operadores, JSON/HTML y notación LaTeX.
3. **Compromiso eficiencia de secuencia vs. matriz de embeddings:** Un vocabulario mayor acorta la longitud de secuencia $L$ (ahorrando cómputo cuadrático en atención y memoria KV-cache en generación), a cambio de aumentar el tamaño de las matrices `embed_tokens` y `lm_head`, coste que en modelos de decenas de miles de millones de parámetros (27B–120B) resulta marginal.
