# Notes on chapter_linear-classification/softmax-regression.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:28 UTC)

- 0b0aa5ec: El aviso del glosario sobre «trace» es un falso positivo. «Concrete trace» muestra un cálculo numérico paso a paso. La traza de una matriz y la traza de ejecución de un programa tienen otros sentidos.
- 7b347046, 0b0aa5ec: Los tres valores redondeados que aparecen en el original suman 13.10. El valor 13.09 resulta de sumar las exponenciales con su precisión original y redondear después.
- b6f95ccb, e1392bd8, 0af42c52: En la comparación entre dos de las tres clases, la fórmula expresa el logaritmo del cociente de sus probabilidades. En 929d9656 y 5e011d26 las dos clases son complementarias y corresponde el término del glosario «logaritmo de las posibilidades (log-odds)».
- a53de328: Con más de dos clases, solo la parte del hiperplano de empate donde ninguna otra clase obtiene una puntuación mayor forma la frontera entre las dos regiones. Por eso se indica que la frontera está contenida en el hiperplano.
