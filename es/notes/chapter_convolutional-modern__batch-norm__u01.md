# Notes on chapter_convolutional-modern/batch-norm.md#u01 (codex gpt-6.2-astra (medium))

- e8b34625: La derivada de la sigmoide es como máximo $1/4$. La expresión inglesa «shrinks … by at least a factor of $1/4$» indica aquí una cota superior del multiplicador aplicado al gradiente.
- cf7aaf74: Las salidas de una sigmoide pueden concentrarse cerca de $1/2$, pero la saturación ocurre cerca de 0 o 1. La recuperación de la varianza unitaria supone que la constante de estabilización es despreciable frente a la varianza. En la pasada hacia atrás, el inverso de la desviación estándar es un factor del gradiente. También intervienen las derivadas de la media y de la varianza del minilote.
- e2a9f2c0: La identidad implica un aumento estricto de la norma cuando el gradiente es distinto de cero. Se explicitó esa condición.
- 1fb35e28: Según el experimento de la página, LeNet se estanca inicialmente al nivel del azar. El 60 % es la exactitud aproximada al cabo de diez épocas.
- a24eef5e: Las tres secuencias coinciden con la precisión mostrada. Los cuatro valores de la diapositiva están redondeados a dos decimales.
- 57d0028c, d718880e, 27414d8a: La tasa de aprendizaje elegida puede permanecer fija. Lo que se autorregula al crecer la norma de los pesos es el tamaño de paso efectivo. La proporcionalidad inversa de la norma del gradiente se deduce al comparar vectores de pesos de igual dirección.
- c8cc1b00: El original dice «one statistic per channel». La fórmula y el texto indican que se calculan una media y una varianza por canal.
14583b99 y 8a3b4680: Con una constante de estabilización positiva, una característica constante tiene varianza normalizada cero. La coincidencia exacta entre el primer cuarteto y el segundo supone que se desprecia esa constante.
e56249eb y 1fb35e28: La introducción inglesa indica cerca del 73 % de exactitud de validación tras diez épocas con una tasa de 0.1. La diapositiva inglesa indica aproximadamente el 60 % sin precisar la época ni la partición. Conviene verificar si ambas cifras corresponden a la misma medición.
El título «Why Cosine Decay Stabilizes Running Statistics» figura en el índice del capítulo. Su ancla corresponde a otra unidad, donde debe quedar «Por qué el decaimiento cosenoidal estabiliza las estadísticas acumuladas».
