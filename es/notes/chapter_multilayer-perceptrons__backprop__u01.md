# Notes on chapter_multilayer-perceptrons/backprop.md#u01 (codex gpt-6.2-astra (medium))

- b248a355: La alerta sobre «trace» es un falso positivo. El verbo pide seguir a mano los cálculos de la ecuación. «Traza» designaría la suma de los elementos de la diagonal de una matriz.
- f8e88bd0: La alerta sobre «trace» es un falso positivo. La instrucción pide seguir paso a paso el cálculo escalar para los valores dados.
- 150ba285, e3dcea2a: Con el valor de referencia ya calculado, las diferencias unilaterales requieren una pasada adicional por peso. Evaluar ambos signos de la perturbación para la fórmula central requiere dos. La traducción identifica el método al que corresponde cada recuento.
- 01373feb, e3dcea2a, ef868ba6: El encabezado indica operaciones de punto flotante por paso, pero las cifras absolutas de la última columna usan como unidad la multiplicación y suma y como base una sola imagen. Además, el factor 3 corresponde a una red profunda. En el MLP de dos capas del ejemplo, la pasada hacia adelante y la pasada hacia atrás juntas cuestan aproximadamente el equivalente a dos pasadas hacia adelante.
- 80281870: Conviene revisar «tres nodos» en el título inglés. El ejemplo tiene tres entradas escalares y dos operaciones, una suma y una multiplicación.
- d8c8e724, 63815ea4: El ejemplo numérico muestra que la unidad está inactiva para una entrada. La conclusión sobre el bloqueo permanente requiere que permanezca inactiva para todo el conjunto de datos, como indica la condición de la última viñeta. El ejemplo también fija el decaimiento de pesos en cero.
- f75f89af: «Muchas más salidas que entradas» reproduce la desigualdad fuerte de la fórmula. La comparación del número de barridos se refiere al cálculo de la matriz jacobiana completa.
- 16d46932, f3de1c92: El recuento usa diez capas ocultas además de la capa de salida. «10 capas ocultas» distingue este caso de una red con diez capas en total.
- 7dad2e69: En el MLP regularizado, el producto matricial da la contribución de la pérdida al gradiente de los pesos. Para obtener el gradiente completo se suma la derivada de la penalización, como muestra f545a8c8.
