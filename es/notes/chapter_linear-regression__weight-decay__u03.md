# Notes on chapter_linear-regression/weight-decay.md#u03 (codex gpt-6.2-astra (medium))

- e2aa15a0: La expresión inglesa «multiplied by the loss gradient» es imprecisa. El optimizador suma el término de decaimiento al gradiente de los datos. Omitir el factor de un medio duplica solo el gradiente de los datos.
- 3fb0d4b3: El factor de contracción por paso corresponde al descenso con el gradiente de la pérdida completa. La fracción alcanzada del valor de mínimos cuadrados es exacta con inicialización en cero y aproximada si los pesos iniciales son cercanos a cero.
- 6849d372: El original atribuye los valores propios a la matriz de diseño, que puede ser rectangular. El cálculo de los parámetros efectivos usa los valores propios de la matriz de segundos momentos muestrales de las características.
- 00b36fae: La desigualdad de la norma define una bola cerrada. «Bola de borde suave» describe toda la región factible. En el ejemplo bidimensional, la solución de Lasso puede situarse en un vértice del rombo, pero también puede quedar en el interior de un lado.
- 68a148ea: La fórmula da el valor óptimo de la constante que multiplica la penalización. El valor del término de penalización también depende de los pesos.
e2aa15a0 y a7b7a9a6: En el SGD de este ejemplo, sumar el término de decaimiento al gradiente produce la misma actualización que contraer los pesos antes del paso. La redacción también abarca la implementación de Keras descrita en 024a5fac.
