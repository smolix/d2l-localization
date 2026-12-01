# Notes on chapter_transformers/gpt.md#u02 (codex gpt-6.2-astra (low), 2026-12-01 03:29 UTC)

- 4824c297: Falso positivo del glosario. «Transposes» es un verbo y se traduce por «transpone». «Transpuesta» corresponde al sustantivo o al adjetivo.
- 8859f6c7: Falso positivo del glosario. «Kernel» designa la matriz de pesos de la capa lineal de Flax. La acepción «núcleo» citada por el comprobador corresponde a una convolución.
- db030636: Falso positivo numérico. «4.8M» se expresa como «4.8 millones», con el mismo valor.
- 99c816e7: «Largest diagonal entry» se interpreta como el máximo de cada fila, que se alcanza en el elemento diagonal correspondiente a repetir el token. Con filas de igual norma puede haber empates.
- eafdc1b3: Falso positivo numérico. El ejercicio conserva el número 4 y «4.8M» se expresa como «4.8 millones». También se conservan los valores de «124M» y «10,000» como «124 millones» y «10 000».
- 99cc9585: «Catches the transposed matrix» alude a la orientación incorrecta respecto a la que espera PyTorch cuando se omite `.T`.
- 0f5cbe6e: Falso positivo del glosario. «Kernel layout» se refiere a la disposición de la matriz de pesos de `nnx.Linear`. Se aplica la acepción de capa lineal.
- 7901b569: La afirmación general sobre `SwiGLU` requiere el matiz de la tabla, que da GeGLU para Gemma 3. La tabla también recoge variantes en la ubicación de RMSNorm.
- 2320b78c: La proporción $5{:}1$ de Gemma 3 compara capas de atención local y global. La ventana local de 1024 tokens figura por separado en la tabla.
- 845adf55: Se aplica «vinculación de pesos» al sustantivo técnico conforme al léxico vinculante. Las decisiones de página también recogen «uso de pesos compartidos» y «uso compartido de pesos» para este concepto. «Con pesos compartidos» se conserva como modificador.
- c7bc7e4a: El máximo en la diagonal se entiende bajo el supuesto de norma unitaria de la pregunta. Puede haber empate si dos filas son idénticas.
- `ed3b2023` — Falso positivo de orden. La construcción «el modelo cargado `gpt2` de `124.4M` parámetros» coloca el identificador junto a «modelo», seguido del complemento que indica el número de parámetros. Ambos tokens se conservan byte por byte.
