# Notes on chapter_recurrent-neural-networks/text-sequence.md#u03 (codex gpt-6.2-astra (low))

- 613a6f50: Falso positivo del glosario. «Vector» en «a classic vector for prompt injection» significa vía de ataque. La entrada verificada «vector» corresponde al objeto matemático.
- 74a96cb3, 59f62e29: La tabla de rangos especifica el orden de las fusiones. Para reproducir el tokenizador completo, el código también carga la expresión regular y los tokens especiales, y usa las entradas de un byte para recuperar la permutación de base. Se precisa el alcance de la afirmación.
- 643966f8: La afirmación sobre los dos bytes se acota a las letras griegas del ejemplo. Algunos caracteres del bloque griego extendido ocupan tres bytes en UTF-8.
- 8fb08157: «50 to 200 times smaller» expresa una razón entre tamaños. Los numerales 50 y 200 se expresan mediante los denominadores de las fracciones en español.
- 43015c2e: Los cinco bytes son la representación de entrada de la cadena. La BPE puede fusionarlos y producir menos de cinco identificadores ordinarios.
- c10788fa: Se corrige 50 257 a 50 256 para los rangos de GPT-2. El vocabulario completo suma 50 257 tokens porque incluye un token especial que el código carga por separado.
- 5769150b, c1a4e08a: Las formas 50k, 200k y 1k se desarrollan como unos 50 000, 200 000 y 1000 tokens, respectivamente. Una advertencia por diferencia numérica en estos casos sería un falso positivo.
- 69eb5960: La relación de 6.4× se deduce de los tokens por palabra. Para trasladarla al costo de procesar la misma cantidad de texto hay que suponer que el costo es proporcional al número de tokens.
- 373db615: Se conserva la posibilidad de que el embedding esté insuficientemente entrenado. La ausencia de la cadena en el corpus no garantiza que la fila permanezca en su estado inicial, pues puede recibir gradientes a través de una capa de salida con pesos compartidos.
- a9d9cabd: El original afirma que el par `('a', 'b')` nunca se había contado antes de la primera fusión. El algoritmo cuenta todos los pares adyacentes en cada iteración. La traducción precisa que la fusión de `'bc'` ya se había aplicado al contar los pares candidatos a la segunda fusión.
- 8fb08157: Se conservan los numerales 50 y 200 al expresar la razón desde el tamaño de los otros vocabularios. Queda obsoleta la nota anterior sobre los denominadores.
- 59f62e29: El cierre enlaza con «Modelos de lenguaje» mediante la tarea que abre esa sección, asignar probabilidades a las secuencias de tokens.
