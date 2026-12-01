# Notes on chapter_recurrent-modern/deltanet.md#u02 (codex gpt-6.2-astra (low))

- 5e0c0ee7, ea903058: El original describe como exactos dos comportamientos límite. El borrado total corresponde a $a_t = 0$ y la conservación exacta de las lecturas ortogonales a $a_t = 1$. La traducción expresa la aproximación cuando $a_t$ está cerca de esos extremos.
- 1e26dab2: El original califica el sistema de «estrictamente triangular inferior». La parte que recoge las escrituras anteriores es estrictamente triangular inferior. La matriz completa tiene unos en la diagonal, como muestran la ecuación y el código.
- 03c87c24: Las expresiones de W y Z son las soluciones para los dos miembros derechos. La redacción inglesa puede hacer que se lean como los propios miembros derechos.
- 82ede4ce: El original atribuye el cálculo final a un solo producto matricial por lotes. El código usa un producto para los valores corregidos y dos para las salidas. Se conserva el plural de la traducción.
- 74e16226: El original afirma que omitir cualquier bit invalida todas las respuestas posteriores. Al seguir la paridad, eso ocurre si se omite un uno. Omitir un cero conserva la paridad acumulada.
- 5c22d934: El intervalo abierto $\beta_t \in (0, 2)$ solo permite aproximarse al valor propio $-1$. La reflexión exacta de la construcción siguiente requiere $\beta_t = 2$.
- 6d44d6ad, 4117543a: El intervalo abierto de la fórmula requiere una clave de norma no nula. Con norma cero, el cociente vale 1 y la transición es la identidad. Se precisa la condición sin modificar las fórmulas.
- c760839b: El aviso «Token → token» era un falso positivo como diagnóstico de un término mal traducido. El par de la fórmula es clave-valor. El encabezado explicita tanto la frecuencia de actualización, por token, como los elementos que componen el par.
- a5193fad: «Solo» limita la dependencia respecto de otras escrituras del bloque. El valor corregido también depende del par actual y del estado inicial, como muestra la ecuación del texto.
- 7bb2223d: La cota resumida presupone el régimen de tamaños de bloque de 7941f9e5. Para un tamaño arbitrario, el costo del barrido conserva la dependencia de la cantidad de bloques indicada en 82ede4ce.
- 5c22d934. Se explicita que la clave fija es unitaria, condición que requiere la fórmula de reflexión con $\beta_t = 2$.
- 504dc123, 89905f1c. El experimento entrena con cadenas de 64 bits y evalúa con cadenas de 256 bits. Los intervalos del resultado corresponden a posiciones dentro de las cadenas.
