# Notes on chapter_builders-guide/model-construction.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- f4971e04: El aviso sobre «trace» es un falso positivo. Aquí es el verbo «registrar» en el sentido de registrar las operaciones de un cálculo. «Traza» es el término del glosario para la suma de los elementos de la diagonal de una matriz cuadrada.
- c9e15c74: El original dice que los parámetros aún no existen. Los ejemplos anteriores muestran que Gluon y PyTorch ya pueden tener marcadores de posición. Lo que queda pendiente hasta la primera pasada es la forma definitiva de los tensores.
- 00a3ae7f: Al duplicar la anchura, el número de pesos de cada bloque se cuadruplica y el número de sesgos se duplica. Por eso el número de parámetros del bloque «casi se cuadruplica». El modelo completo sí supera el séxtuplo del original.
- 00a3ae7f: «8B» expresa el tamaño del modelo. «8000 millones de parámetros» conserva la cantidad aunque cambie el numeral.
- 38f183d1: Se conserva `forward` como denominación genérica de la pasada. En esta diapositiva las implementaciones concretas son `call` en Keras y `__call__` en Flax NNX. Keras registra las operaciones con tensores simbólicos y JAX con trazadores abstractos.
- dbc205ea: El original agrupa `if` y `while` como bucles. En Python, `if` introduce un condicional y `while` un bucle.
- c4164c9a: La dependencia lineal con la profundidad corresponde al conjunto de los bloques. El factor ocho es exacto para los pesos. Los recuentos entre paréntesis incluyen los sesgos, por lo que su cociente es ligeramente inferior a ocho.
