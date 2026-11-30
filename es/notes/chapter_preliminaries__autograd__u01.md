# Notes on chapter_preliminaries/autograd.md#u01 (codex gpt-6.2-astra (medium))

- c6fa9d57: El aviso sobre «traces» es un falso positivo. Aquí es el verbo «registrar», mientras que la entrada «traza» del glosario designa la suma de los elementos de la diagonal de una matriz.
- 26ef09db: El aviso sobre «trace» es un falso positivo. «Will trace» describe el registro de las operaciones de una función y se traduce como «registrará».
- dfdf2445: El original agrupa ambos ejemplos como activaciones intermedias. La traducción distingue el residuo intermedio de la matriz de entrada. La pasada hacia atrás necesita ambos.
- 3a89e956: `jax.grad(loss)(w)` evalúa en `w` la función pura que crea `jax.grad(loss)`. La distinción concuerda con 2e8dce24.
- 685fbefd: El símbolo de la matriz jacobiana precede a sus dimensiones según el orden habitual en español.
- 78720556: Se coloca $\mathbf{J}$ antes de $m \times n$ para nombrar la matriz antes de indicar su tamaño.
- 7363c44c: La expresión cuadrática es la pérdida del modelo lineal. Se precisa qué cantidad se evalúa en el vector de parámetros.
- d8b1a04f: La transformación recibe la función de pérdida. El vector numérico que muestra el original es el gradiente en el punto del ejemplo.
- 705dd6ac: La afirmación de que se evita construir la matriz jacobiana se refiere al cálculo del VJP en la pasada hacia atrás. Se explicita ese contexto.
- bbceca6c: La desconexión produce un valor que se trata como constante. El tensor original sigue conectado al grafo.
32f3c2d5: La diapositiva es común a TensorFlow y MXNet. En TensorFlow se suma el tensor que devuelve la llamada. En MXNet se suma el gradiente que queda en `w.grad` tras cada pasada.
