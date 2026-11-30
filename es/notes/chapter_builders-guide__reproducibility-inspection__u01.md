# Notes on chapter_builders-guide/reproducibility-inspection.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- b09ee08c, a26ddd2f, fa09763d: El original usa «variance», pero el código calcula la media y la diferencia entre el máximo y el mínimo en puntos porcentuales. Se traduce como dispersión o variación de los resultados.
- 0eba80b7: El original afirma que el aumento es «puro ruido». La dispersión observada muestra que el azar podría explicar toda la diferencia de 0.3 puntos. Una sola ejecución no permite determinar su causa.
- 84402ff4, 3fce1fb4, 18e48e18, 3fce1fb4-2: La coincidencia bit a bit describe el ejemplo. En particular, el ejemplo de TensorFlow se ejecuta en la CPU. Según 9c977d4e, en la GPU pueden variar los últimos bits de los pesos.
- 6c6a6905: La diapositiva se muestra en PyTorch y MXNet. `worker_init_fn` y `get_worker_info().seed` corresponden a PyTorch. Para Gluon se aplica la alternativa que fija la semilla a partir del índice de cada ejemplo.
- e9d84f5c: `jax.random.split(base_key, num_workers)` divide la clave, mientras que `jax.random.fold_in(base_key, idx)` deriva una clave al incorporar un índice. Para distinguir los procesos con esta segunda operación, cada uno debe recibir un índice distinto.
