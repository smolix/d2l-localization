# Notes on chapter_preliminaries/linear-algebra.md#u01 (codex gpt-6.2-astra (medium))

- 5c7f3f90: `A` precede a $2 \times 3$ por la convención española de dar el nombre de la matriz antes del tamaño.
- 0e6774b4: El símbolo del minilote precede a su tamaño por la misma convención.
- 32fdda9b: `X` precede al tamaño del minilote por la convención de nombre antes de tamaño.
- d4361331: «Build up to» describe el recorrido de la explicación. La entrada «build → versión compilada» corresponde a otro sentido.
- eae97a09: El original da a entender que TensorFlow exige exactamente dos ejes. El operador también admite lotes de matrices, pero no un vector 1D como operando.
- 17e9bb10: La fórmula con término de sesgo representa una transformación afín. La alternancia se describe en el contexto de la red porque una capa densa o convolucional puede carecer de activación no lineal propia.
- e6868c4a: «Rank» designa aquí el número de ejes en la terminología de algunos frameworks. El rango de una matriz en álgebra lineal es otro concepto.
- daf1a779: La fórmula de covarianza presupone que las columnas de la matriz de datos están centradas. Se explicita esa condición.
- 52cb22fd: El primer eje corresponde al lote. Para conservar una fila por ejemplo, `reshape(256, -1)` requiere un lote de tamaño 256, que el original solo especifica para las imágenes.
- 5350aca3: La reducción elimina el eje de la forma por defecto. La opción de conservarlo se presenta en la diapositiva siguiente.
- 4d4b8410: «Non-Reduction Sums» puede sugerir que no hay reducción. La suma sí reduce el eje y `keepdims=True` lo conserva en la forma con longitud 1.
461edbe0 · La cifra $10$ precede al tamaño de la imagen y a la referencia porque la primera oración presenta las categorías que distingue el clasificador.
