# Notes on chapter_convolutional-modern/batch-norm.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:52 UTC)

- a9c1549e: La constante de estabilización hace que la varianza difiera de 1 incluso antes del redondeo. El valor 2 es la media de la distribución de muestreo. La actualización usa la media observada de cada canal.
- 42205d61: Se reordenan `eps=1e-5` y $\rho = 0.9$ para emparejar cada valor predeterminado con su interpretación. En PyTorch, `momentum` es el complemento del factor de decaimiento.
- a445abe5: Falso positivo para «dense layers». En «las densas de 120 y 84 unidades» se sobreentiende el sustantivo «capas».
- 6a087edb: Falso positivo para «dense layers». En «las capas convolucionales y densas», ambos adjetivos comparten el sustantivo «capas».
- 16345209: Falso positivo para «pooling». Aquí el verbo indica los ejes sobre los que se calculan la media y la varianza.
- bd00240a: Falso positivo para «prediction». Se trata de una consecuencia teórica expresada por «que predice la invariancia de escala».
- 356e3195, e97c29d2, 993a9787, 3b88f3fe: El cociente entre 10 y 0.03 es aproximadamente 333. El factor de 300 del original es una aproximación.
- 94305245: El gradiente nulo es el gradiente respecto a la entrada cuando el minilote contiene un solo ejemplo. El gradiente respecto al desplazamiento entrenable puede ser distinto de cero. La comparación del original pasa de 32 a 2 imágenes por GPU, como indica el texto de la página.
- 554f16a8: El original atribuye dos restricciones distintas a la causalidad. Usar tokens futuros revela información aún no disponible. Usar otros ejemplos introduce una dependencia entre ejemplos. El ajuste fino en otro dominio también puede afectar a las estadísticas de modelos que no procesan secuencias.
