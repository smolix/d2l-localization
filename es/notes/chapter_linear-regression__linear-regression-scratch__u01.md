# Notes on chapter_linear-regression/linear-regression-scratch.md#u01 (codex gpt-6.2-astra (medium))

- 6c096796: El código usa la diferenciación automática del framework. Lo que se implementa en el bucle es el cálculo de los gradientes mediante ese mecanismo.
- 348530b5: El original llama «mean squared error» a la pérdida, pero la fórmula y el código calculan la mitad del error cuadrático medio.
- a0c1cb57: Falso positivo de «slice». El verbo «slice out» indica que se extraigan los primeros 32 ejemplos. «Rebanada» corresponde al sustantivo.
- 99101c97: Las formas `(32, 2)` y `(32, 1)` corresponden a los minilotes completos. El último contiene ocho ejemplos.
- 8504ecd2: Con el orden de la resta que usa la fórmula, el residuo es el negativo del ruido añadido a la etiqueta.
- bac96f95: El residuo es exactamente igual a la etiqueta con signo cambiado cuando todos los parámetros valen cero. Con los pesos aleatorios de la inicialización, la igualdad es aproximada.
- 4c17ff8c: Falso positivo de «flattening». «Flattening out» describe cómo se estabiliza la curva de pérdida. «Aplanar» designa una operación sobre los ejes de un tensor.
- 079d514b: El original llama a H «sample covariance matrix». La fórmula promedia productos sin centrar e incluye una coordenada constante para el sesgo, de ahí «matriz de segundos momentos muestrales».
- 7754519d: El título inglés anuncia una coincidencia exacta, pero el texto admite diferencias de redondeo. El rótulo español recoge la tolerancia que se comprueba.
- 6764b800: La expresión sin el término de ruido da el exceso de pérdida en el origen. La pérdida total incluye además el nivel mínimo debido al ruido.
- 84b2d4bf: El original menciona solo los pesos, pero la expresión de referencia incluye también el sesgo.
- b6701c45: El aumento indicado se obtiene si cada uno de los tres parámetros se desvía de su valor verdadero en la cantidad indicada. La fórmula predice el aumento de la pérdida esperada. En un conjunto de validación finito, el aumento medido puede variar.
- b2122e15, 617925ae: El intervalo de estabilidad corresponde al gradiente completo de la pérdida cuadrática. El factor de error por paso es aproximado con minilotes, como indica el texto principal.
- 9f78f5fc: La cantidad que se resta incluye la tasa de aprendizaje además de la suma de los gradientes.
- 0e672b88, 0154e750: El factor 100 es exacto para la hessiana poblacional de este ejemplo, con características independientes de varianza unitaria. Para la hessiana de una muestra finita es aproximado.
- eda190b3: Falso positivo numérico. «Un solo lote» expresa el «1 batch» del original.
- 6ec9bfe6 y 84b2d4bf: La escala σ/√n corresponde al error estándar de cada parámetro. Una estimación concreta puede quedar más cerca del valor verdadero.
- ea4970a5: Los factores de contracción se deducen al usar el gradiente de la pérdida esperada. Para una trayectoria de SGD con minilotes dan una predicción aproximada.
