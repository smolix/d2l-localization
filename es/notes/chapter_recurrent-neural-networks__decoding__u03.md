# Notes on chapter_recurrent-neural-networks/decoding.md#u03 (codex gpt-6.2-astra (low))

- dd3e4cc7: «Span» designa un tramo de tres tokens consecutivos. Una coincidencia con el término de álgebra lineal «espacio generado» sería un falso positivo.
- 7ab29bc8: «Return» significa «devolver» una secuencia y «count» funciona como el verbo «contar». Las entradas nominales «retorno», «rendimiento» y «recuento» corresponden a otros usos.
- ff1fb113: El porcentaje se refiere a las ocurrencias de 3-gramas, que son el denominador de distinct-3. El original lo atribuye de forma imprecisa a la salida.
- 81167cad: Falso positivo del glosario para «likelihood». Aquí se usa «log-probabilidad» porque el valor citado es una media por token expresada en nats y puede ser negativo.
- 59ed3865: El original afirma que la decodificación voraz o la búsqueda en haz siempre gana según esta métrica. La traducción explica el sesgo del criterio sin convertirlo en una garantía: ambas estrategias aproximan la maximización y una muestra puede superar a las dos.
- 1e1e25d2: El primer par de referencias enumera los capítulos en orden inverso al del libro. Se usa «y» y se conserva el orden de los tokens de referencia.
- a02a797a, 3491b2b0: La pregunta pide comparar llamadas a `step_fn`, pero la respuesta da el número de llamadas solo para la búsqueda en haz. Para la búsqueda exhaustiva da el número de secuencias completas. Si se evalúa cada prefijo una vez, el número de llamadas es $\sum_{t=0}^{49}1027^t$.
- d384d9c4: Se usa «puede cambiar» porque variar la temperatura no siempre cambia el tamaño del soporte de top-p o min-p.
- de4e8616: Los $k-1$ candidatos poco plausibles son un máximo cuando domina un único token. Un pico pronunciado por sí solo no garantiza que todos los demás candidatos sean poco plausibles.
- 2be1a899: La selección aleatoria corresponde a los 20 prefijos, según dd3e4cc7. Cada estrategia genera su propia continuación a partir de cada prefijo.
- 87baffb2: La fórmula calcula la inversa de la media geométrica de las probabilidades condicionales de los tokens observados. El original la describe de forma imprecisa como masa de probabilidad asignada a los pasajes.
- 34b4d761: El descarte depende del umbral relativo. En una distribución uniforme, todos los tokens igualan la probabilidad máxima y sobreviven si $p_{\min} \leq 1$.
- `7dceee42` — Falso positivo del glosario. En este pasaje, «raise likelihood» retoma la log-probabilidad media por token, expresada en nats por token. «Elevan considerablemente esa media» conserva la magnitud que se compara.
