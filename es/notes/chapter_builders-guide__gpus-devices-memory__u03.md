# Notes on chapter_builders-guide/gpus-devices-memory.md#u03 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 8d88d85b: El aviso numérico sobre «8» es un falso positivo. «8 billion» equivale a «8000 millones».
- 848dadc6: El aviso sobre «batch sizes» es un falso positivo. «Para tamaños de lote de 64, 256 y 1024» expresa los tres valores del tamaño del lote. La enumeración inglesa incluye la dimensión de entrada entre las anchuras. Según el código, hay 1024 entradas, tres capas ocultas de 4096 unidades cada una y 10 salidas.
- f6b3a4c8, 6f6eea49: La cota de 784 por 256 corresponde a la mayor matriz de pesos de la red. Las dimensiones de las matrices de activaciones dependen también del tamaño del lote.
- b707bb8d: En este ejemplo, Python necesita convertir el resultado de la comparación en la GPU en un valor booleano para decidir si ejecuta la rama. La sincronización ocurre en esa conversión.
- 2588e01e, 98883d91: El original asocia el caso sin guardado selectivo con un segmento de 36 bloques. El recuento de 36 corresponde a la retropropagación ordinaria. La expresión «K/s + s» cuenta las entradas de los segmentos y las activaciones del segmento activo cuando se aplica guardado selectivo.
