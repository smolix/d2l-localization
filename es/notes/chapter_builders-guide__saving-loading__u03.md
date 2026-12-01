# Notes on chapter_builders-guide/saving-loading.md#u03 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- da6ca64c: «Expectations» designa las discrepancias que se prevé encontrar al cargar los pesos. «Lo previsto» recoge ese sentido. El aviso sobre la esperanza matemática es un falso positivo.
- da6ca64c: El denominador de Adam incluye épsilon. Por eso se precisa cuándo la magnitud del primer cambio se aproxima a la tasa de aprendizaje. El aumento de la pérdida en varios órdenes de magnitud corresponde al experimento descrito.
- d67c819b: «Prediction» remite al límite de error que se pide predecir a partir de los bits de la mantisa. «Mayor que el previsto» recupera ese límite. El aviso sobre la predicción de un modelo es un falso positivo.
- f2885448: Saber que todos los elementos del gradiente son distintos de cero no basta para calcular la norma del paso. Se indica el supuesto necesario para deducir la aproximación solicitada sin conocer los gradientes individuales.
- 4bd3b3b7: La aproximación de 1.88 se obtiene al despreciar épsilon frente al valor absoluto de cada componente del gradiente. La respuesta explicita esa condición.
- 01cde870: «8000 millones de parámetros» expresa en español la cantidad abreviada como «8B» en el original.
