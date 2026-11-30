# Notes on chapter_builders-guide/init.md#u02 (codex gpt-6.2-astra (medium))

- 4fa35449: La fila inferior muestra los gradientes de las dos matrices de pesos. El sesgo de salida sí puede recibir un gradiente, incluso con ambas matrices a cero.
- 49d922c0: El original compara la mediana de un producto con la raíz cuadrada de su media. Para comparar las dos magnitudes en la escala de la desviación estándar, se toma la raíz cuadrada tanto de la mediana como de la media de los cuadrados.
- 49d922c0: El intervalo de 1.5 a 1.65 corresponde al final de cada pila ensayada. El perfil dentro de una pila empieza cerca de 1. Con ganancia nula se conserva exactamente la desviación estándar empírica de la entrada, que solo es aproximadamente 1.
- 49d922c0: Falso positivo del glosario para «prediction». «Intervalo previsto» expresa la predicción teórica del análisis. La entrada «predicción» del glosario designa la estimación que produce un modelo para una entrada.
- c774da1f: La pregunta pide la media de los cuadrados. ReLU reduce a la mitad ese segundo momento para una entrada simétrica respecto de cero. La varianza después de ReLU también depende de la media de salida.
- f2767a5e: «Descartan» expresa el efecto del truncamiento. El inicializador vuelve a muestrear los valores fuera de los límites.
f4419e59: El experimento con `std_across_depth` mide la desviación estándar de las activaciones en la entrada y tras cada bloque. El encabezado adopta el nombre de esa magnitud, como la diapositiva cc2c4972.
1e256ed2: La fórmula describe el crecimiento de la media de los cuadrados de las activaciones a través de toda la pila. El rótulo «varianza residual» podía interpretarse como la varianza de la rama residual por separado.
