# Notes on chapter_recurrent-modern/deltanet.md#u03 (codex gpt-6.2-astra (low))

4251c516 — La inversa ordinaria requiere que la matriz de claves tenga rango columna completo. También hace falta la pseudoinversa si las columnas son linealmente dependientes con t ≥ d_k. Se conserva la condición explícita del original.
644547ce — «Whenever» mantiene la afirmación general del original. La comparación anterior para 128 claves independientes muestra que el resultado depende de la métrica y del tamaño de paso. Con β = 1, la regla delta tiene menor error cuadrático y menor tasa de aciertos que la escritura aditiva.
e3c84f91 — La afirmación sobre el límite supone una clave no nula y un residuo inicial distinto de cero. Si la predicción inicial ya es exacta, también lo es la lectura con β finito. Se conserva el enunciado del ejercicio.
abdd1c3b, 00fc44cb, 23506d47 — Una coincidencia de «recall» que exija «exhaustividad» sería espuria. Se mide la tasa de aciertos al recuperar el valor asociado a una clave.
644547ce, e3c84f91, 8eea3d19 — Una coincidencia de «recall» con la métrica de clasificación sería espuria. Aquí se nombra la operación de recuperar un valor o un par.
83f55fe6, e898c6e8 — «Kernel» es una función de ponderación en la regresión de Nadaraya-Watson. Corresponde «función núcleo», que es el término para este sentido.
ab92c337, de31b8ab — «Rank» tiene el sentido algebraico de rango de una matriz. Una coincidencia que exija «orden» por la entrada relativa a los ejes de un tensor sería espuria. En ab92c337, las dimensiones del segundo estado se expresan como filas por columnas, no como un recuento de elementos.
644547ce, 23506d47 — «Returns» se refiere al valor que se obtiene al consultar la memoria o al resultado que devuelve un método. Las entradas de «return» en aprendizaje por refuerzo e inversión no corresponden a estos usos. En 644547ce, «head» significa «cabeza» en una capa recurrente con varias cabezas.
abdd1c3b, 78302446 — Los valores 1024 y 4096 conservan las cantidades del original y siguen la convención española de escribir los números de cuatro cifras sin separador de millares.
- En el listado de títulos de La regla delta, la diapositiva sobre la forma WY también se refiere a tramos de la secuencia. El título correspondiente es «Evaluación por segmentos mediante la resolución de un sistema triangular inferior (forma WY)».
