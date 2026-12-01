# Notes on chapter_optimization/muon.md#u01 (codex gpt-6.2-astra (low))

2de61e91, b53781d0 — La invariancia se refiere a la secuencia que recibe cada elemento al seguirlo después de la permutación.
fa3eee24, 85910aca — La dirección de descenso euclidiano es la opuesta al gradiente, según las fórmulas de ec32b180 y d499e476. El cociente del cambio de salida en fa3eee24 mide un cambio relativo.
f5ff7920, 0f68f2a3 — Una componente nula del gradiente deja libre la coordenada correspondiente. La solución por el signo le asigna cero, así que la afirmación sobre alcanzar un extremo se restringe a las componentes no nulas.
976b8dc3, 67bdc3a1, 51faf65e, 44525c27 — UVᵀ es el gradiente ortogonalizado. El paso óptimo va en la dirección opuesta y se escala por el radio de la bola.
a8bc9ce4 — La elección de la matriz auxiliar alcanza el mínimo en la bola unitaria. Se explicita el escalado al radio del paso para obtener el mínimo de la fórmula final.
25b7a7e1 — El ejemplo ilustra el colapso del descenso por el signo. Adam con memoria adapta las magnitudes por elemento y no las iguala necesariamente.
25b7a7e1, e77f880f, 88cb1f6d, 3c1b954f — Una alerta que exigiera «orden» para rank sería un falso positivo. Aquí se trata del rango matricial.
1a572e43, dab4bb0b — Si una matriz de Gram es singular, la potencia negativa se interpreta en el subespacio asociado a los valores singulares no nulos. La equivalencia con Shampoo sin memoria corresponde a la ortogonalización. Muon sí conserva un búfer de momentum.
e77f880f — El encabezado inglés contrapone SVD y norma de Frobenius, aunque la comparación del texto es entre la norma espectral y la de Frobenius, ambas expresadas mediante valores singulares.
3c1b954f — Los modos del ejemplo son las direcciones singulares. Una alerta que exigiera «característica» para feature en este bloque sería un falso positivo.
3cc3ded6 — La aproximación a uno es el objetivo de la iteración. El polinomio conserva los ceros y, en cinco pasos, puede dejar lejos de uno los valores singulares positivos muy pequeños.
0a704b16, 1aa93dc7 — La convergencia corresponde a las iteraciones del cúbico. El factor de amplificación calculado con la pendiente del polinomio de quinto grado es local y corresponde a cinco iteraciones.
8b9c617b — El intervalo de salida del original no es una cota uniforme. Con el polinomio indicado, una entrada de 0.0015 da aproximadamente 0.6798 tras cinco iteraciones y algunas entradas del intervalo alcanzan aproximadamente 1.20. Se conserva la banda del original como referencia.
- fa3eee24. El denominador del cociente es la norma de la entrada. «Cambio relativo» podía interpretarse como un cambio respecto a la salida original.
- 1aa93dc7. El original afirma que el ajuste maximiza la pendiente inicial sin especificar las restricciones de esa maximización. La traducción da el valor de la pendiente y el factor local que se deduce de ella.
