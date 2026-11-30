# Notes on chapter_preliminaries/ndarray.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:14 UTC)

- 3fe4c267: El nombre de la matriz `X` precede a su tamaño según la convención española.
- 8b7c4d65: Los nombres de los vectores `a` y `b` preceden a sus respectivos tamaños según la convención española.
- 64c43707: Los nombres `X` e `Y` preceden al tamaño de las matrices según la convención española.
- e06c866f, b07ca996, 3e69c8f9: `id()` comprueba la identidad del objeto de Python. Por sí solo no permite verificar la dirección del búfer de datos ni detectar reservas temporales.
- bd861d87, d3669e77: El tensor del ejemplo tiene orden cero. Un tensor de un solo elemento también puede tener ejes de longitud uno.
- bd861d87, d3669e77, d54609f6, 0d9ad65e: La espera corresponde a la extracción de un valor calculado en la GPU. La CPU necesita que ese valor esté disponible, no que haya terminado todo el trabajo pendiente en la GPU.
- d3669e77: En TensorFlow, `.numpy()` aplicado al tensor escalar del ejemplo devuelve un escalar de NumPy. `float()` e `int()` devuelven números de Python.
- 7fbbfad7, 7fbbfad7-2: `exp` es una función unaria. La fórmula con dos argumentos describe las operaciones binarias de la lista.
- cb3e043e: Falso positivo del comprobador para «accuracy → exactitud». La expresión cuenta los aciertos del lote. Para obtener la exactitud habría que dividir el recuento por el número de ejemplos. El rótulo «Aciertos del lote en una llamada» describe el resultado que muestra el código.
- eb305b4f: El original presenta la donación de los búferes de entrada como automática. En JAX se autoriza la donación, por ejemplo con `donate_argnums`. XLA decide si puede reutilizar el búfer.
- 0d9ad65e: La diapositiva común enumera `.item()` también para TensorFlow. La traducción identifica las llamadas disponibles en cada framework.
- e68a7ecb: La forma indicada corresponde a `images[:32]`. La posibilidad de obtener una vista sin copia depende del framework.
