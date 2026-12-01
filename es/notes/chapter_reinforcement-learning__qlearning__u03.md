# Notes on chapter_reinforcement-learning/qlearning.md#u03 (codex gpt-6.2-astra (low))

- 3dd16099: El punto fijo de la actualización esperada es la solución de la ecuación de esperanza de Bellman. El original identifica el punto fijo con la ecuación misma.
- 286a23f0: Los avisos de glosario para «trace» y «traces» son falsos positivos. Aquí designan las curvas de evolución de las estimaciones, incluida la curva de la mediana. La entrada «traza» corresponde a la suma de los elementos de la diagonal de una matriz.
- ba413a81: Si el recuento de visitas empieza en uno, la regla asigna peso 1/(1+n) a cada valor objetivo y al valor inicial. El $1/n$ del original corresponde al peso de cada valor objetivo dentro de la media muestral de los valores objetivo.
- 1868d39f, b285a5c7, 7bc3bc82: Las fórmulas del original usan un $Q$ sin argumentos como primer sumando del lado derecho. Por contexto, representa el valor actual del elemento que se actualiza. Se conserva la notación de las fórmulas.
- 3dd16099. El original remite al capítulo siguiente. El capítulo que sigue trata de exploración. La traducción nombra «Aproximación de funciones en el aprendizaje por refuerzo», donde se explica la inestabilidad al combinar aproximación de funciones, bootstrapping y aprendizaje off-policy.
