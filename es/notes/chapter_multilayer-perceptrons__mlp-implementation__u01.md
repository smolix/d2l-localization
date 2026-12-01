# Notes on chapter_multilayer-perceptrons/mlp-implementation.md#u01 (codex gpt-6.2-astra (medium))

- 316e64bc: Los símbolos de la representación oculta y de la matriz de logits preceden a sus dimensiones, según la convención española. Este cambio de orden conserva los cuatro elementos matemáticos.
- 396b95c1: «Warmup» describe el arranque lento con pesos pequeños. El código mantiene fija la tasa de aprendizaje. El valor 0.01 es la desviación estándar inicial de los pesos, y el crecimiento de los pesos de salida afecta directamente a los gradientes que llegan a la capa oculta.
- f94f0700: Con los sesgos nulos del ejemplo, la igualdad de las columnas de la primera matriz garantiza activaciones iniciales iguales. Para garantizar también gradientes iguales, los vectores de pesos de salida deben coincidir entre unidades ocultas. La traducción explicita esta condición.
- 5b7ca693: Tanto unos logits casi iguales como unas probabilidades casi uniformes pasadas por error como logits pueden dar una pérdida cercana a log(10). Para verificar qué recibe la función de pérdida hay que comprobar su entrada.
- 753ad2cb: Usar la misma distribución inicial y los mismos sesgos hace comparables las trayectorias. La coincidencia paso a paso exigiría también los mismos pesos iniciales concretos, el mismo orden de los minilotes y las mismas actualizaciones.
- 8609efb3: La comparación de las medias respalda una exactitud similar en ambas implementaciones. El experimento no comprueba una igualdad exacta.
- d58a836d: Las 60 000 imágenes de Fashion-MNIST corresponden al conjunto de entrenamiento. La traducción aclara el referente, ya que el original parece asociar esa cifra con la exactitud de validación.
- e69a50c4: La inicialización aleatoria de los pesos rompe la simetría entre las unidades ocultas. El registro de parámetros permite que el optimizador los encuentre. La coincidencia con `Sequential` se refiere a la arquitectura.
643e8e0f: La comprobación abarca un solo lote en el paso inicial. Para diagnosticar una «unidad ReLU muerta» habría que comprobar que permanece inactiva para todas las entradas de entrenamiento.
