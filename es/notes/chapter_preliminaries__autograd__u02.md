# Notes on chapter_preliminaries/autograd.md#u02 (codex gpt-6.2-astra (medium))

- ec4a3859, ffb242db: el símbolo de la matriz jacobiana precede a sus dimensiones según la convención española.
- 1621c5cb: se conserva la fórmula original. Conviene poner entre paréntesis el gradiente antes de transponerlo para que la transposición se aplique claramente al vector completo.
- 8a45abd7: el orden de las fórmulas en la última consigna sitúa juntos los dos valores que se comparan. El punto de evaluación sigue siendo $x = 0$.
- 3d6dc927: el código duplica la entrada una vez antes de entrar en el bucle. Esa primera duplicación cuenta en el total.
- 745298a1: la función completa es lineal por tramos. Cada camino fijo es lineal y su pendiente es la que devuelve autograd, incluso donde la función completa presenta un salto.
- 1c7a1c21, 1c7a1c21-2: el original mezcla el valor matemático del gradiente con la respuesta de la API. En PyTorch, intentar la pasada hacia atrás desde el resultado desconectado produce un error. TensorFlow puede devolver None para una fuente desconectada y JAX puede devolver ceros.
- 5116f977, dd331d1c, ee184a57, 4b2fa311: $O(1)$ expresa el número de barridos inversos para una pérdida escalar. El costo de cada barrido depende del tamaño del grafo.
- e2ffcd7f, 7ae527b9: las operaciones conservan los valores y bloquean la propagación del gradiente. La reutilización de la memoria física depende de la implementación.
- 295715f7: en JAX, `jax.vjp(f, w)` devuelve el valor de la función y una función para el barrido inverso. Esta última calcula el producto al recibir el vector y puede conservar los valores intermedios para llamadas posteriores.
- 666da2dd, 523fca08, cfb2ff22, 0bff2f9c: se conserva el intervalo de ahorro de VRAM del original. Falta indicar el modelo o la medición de la que procede, pues el ahorro depende de las activaciones y de los demás datos que ocupan memoria.
- 295715f7: El original afirma que los búferes se liberan tras calcular el producto. En JAX, la función que devuelve `jax.vjp(f, w)` puede volver a usarse y conserva los valores intermedios que necesita mientras siga accesible.
El título inicial de las diapositivas de diferenciación automática solo figura en el índice de títulos de esta unidad. En su ancla corresponde «Tres formas de diferenciar código y por qué el aprendizaje profundo necesita la diferenciación automática».
