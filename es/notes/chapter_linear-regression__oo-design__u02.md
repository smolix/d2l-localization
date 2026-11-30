# Notes on chapter_linear-regression/oo-design.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:21 UTC)

- f912df6a: El original atribuye la llamada a `validate` a `fit_epoch`. En el código, `fit` coordina el entrenamiento, la validación y el registro.
- 28577fae: El aviso sobre «batch size» es un falso positivo. En «la media de cada lote por su tamaño `n`», el posesivo remite a «cada lote» y `n` es el tamaño del lote.
- 28744b54: JAX compila cada función por separado. Solo el paso de entrenamiento calcula el gradiente y aplica la actualización del optimizador.
- fdb261a1: El factor cuatro es exacto al comparar el peso de un ejemplo del último lote con el de un ejemplo de un lote completo en la media sin ponderar. Respecto al peso correcto de 1/1000, el factor es 3.90625.
- 302be3c1: El original atribuye el trazado a `fit_epoch()`. En el código, este método devuelve las medias y `record()` añade los puntos a la gráfica.
- 6af99427: `.detach()` devuelve un tensor desvinculado. Registrar ese tensor evita retener el grafo a través de la métrica. La liberación inmediata del grafo que afirma el original depende de que no queden otras referencias.
- 32e1a467: «In place» indica que las curvas se actualizan en la misma gráfica. La entrada del léxico sobre actualizaciones en memoria corresponde a otro sentido.
- 800146c7: «Memorization is impossible» se refiere aquí a memorizar todo el conjunto de ejemplos. El texto principal admite que el modelo puede memorizar una pequeña parte del ruido de las etiquetas.
- e6257a93: Las dos medias son exactas. La sobreestimación del 9 % y el factor de ponderación de 4 son aproximaciones. Cada ejemplo del último lote recibe 1000/(32 × 8) = 3.90625 veces el peso que le corresponde.
- 4b7f4aae: Se redefine el método `Trainer.fit` en una subclase del entrenador. El original indica por error que se crea una subclase del método.
- 40fdfbb0: Las tres clases heredan de `HyperParameters`. `@add_to_class` es un decorador que se aplica a métodos definidos fuera de la clase.
- 259780c9: Según el código, el modelo configura el optimizador y el entrenador guarda la instancia. La tabla inglesa atribuye el optimizador al modelo sin precisar esta distinción.
- 1ab03b7c: `Averager.add` acumula la suma ponderada en el dispositivo y cuenta los ejemplos con un entero de Python. `mean()` convierte la suma en un valor de Python antes de dividirla por el recuento.
