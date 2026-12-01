# Notes on chapter_attention/attention-at-scale.md#u01 (codex gpt-6.2-astra (low))

- 9cb0e42f: La comparación de aproximadamente $5\times$ corresponde a los términos lineales del bloque Transformer. El bloque completo ya incluye el cálculo cuadrático de las puntuaciones y la combinación de los valores. Se usa el denominador coherente con el punto de cruce indicado. La referencia al capítulo se adelanta a $5\times$ para presentar primero la condición de la comparación.
- ed6b492c: La coordinación del original atribuye el recálculo a la pasada hacia adelante, aunque lo sitúa durante la retropropagación. La traducción identifica la pasada en la que se guarda el escalar y el momento en que se recalculan las puntuaciones.
- 2d3436d4: Falso positivo del glosario. «Trace» se refiere al desarrollo numérico paso a paso del ejemplo. La entrada «traza» corresponde a la suma de los elementos de la diagonal de una matriz.
- 06220664, 261bbdbb: El cuerpo indica una concordancia del orden de $\sim
10^{-6}$ y la diapositiva da $\sim 10^{-7}$ para la misma comprobación. Se conserva la magnitud de cada bloque para que el editor pueda contrastarlas con la salida del código.
- 38412659: La cota $O(n)$ corresponde a la memoria necesaria para guardar un escalar por consulta. El título inglés puede interpretarse como una cota del tiempo de recálculo.
- b50ce8b4: Los elementos que quedan a cero son los pesos de atención. El código aplica el enmascaramiento a las puntuaciones antes de calcular la función softmax.
- ac9cb8c1: El intervalo $(0, 1]$ describe las exponenciales antes del redondeo. Una exponencial positiva suficientemente pequeña puede redondearse a cero en `float16`.
78fb2402. El extremo inferior de $2{,}048\text{ MiB}$ equivale exactamente a $2\text{ GiB}$. La reducción indicada de $>17\times$ tampoco se deduce de los intervalos por sí solos. Se conservaron las cifras de la diapositiva para cotejarlas con las mediciones emparejadas de cada framework.
