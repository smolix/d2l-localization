# Notes on chapter_optimization/muon.md#u02 (codex gpt-6.2-astra (low))

- 2c498b6f: Falso positivo del glosario. «Multiplicaciones rápidas de matrices» conserva «multiplicación de matrices» en plural, con el adjetivo intercalado. La normalización de la fórmula requiere una matriz no nula. El código añade `eps` al denominador y admite la matriz nula.
- 328dcff1, 10a6c2b9, 549e8cc9, d6207780: El umbral cercano a 0.15 % se refiere a valores singulares normalizados. El factor lineal 485 por sí solo no garantiza que todo valor inferior a 0.0015 quede por debajo de 0.68. La composición del polinomio incluye términos no lineales y los extremos publicados están redondeados.
- 10a6c2b9: La ecuación de actualización identifica la expresión ortogonalizada como el gradiente anticipado de Nesterov. El búfer es el término Mₜ. Los 20 pasos son un horizonte efectivo de memoria, no la longitud de un promedio uniforme.
- 59724c9e, f833cb5b, 8abffa1c: Se reordenan el símbolo de la matriz y sus dimensiones para seguir el orden español.
- f833cb5b, 3b5d9f15, d475a1b7: El original usa «orthogonal» para una matriz que puede ser rectangular. Se traduce como «semiortogonal» o «matriz ortogonalizada», según el pasaje. El recuento de valores singulares unitarios y la media cuadrática correspondiente presuponen rango completo.
- bd9a3371: El código suaviza las curvas de entrenamiento y representa directamente las mediciones de validación. La traducción conserva esa distinción.
- 08ca519c: Se explicita que el factor de comparación de las normas espectrales supone la misma media cuadrática de los elementos, condición que el original sí indica en 9d986920.
- 5cd76a59: El aviso de que falta «0» es un falso positivo de la conversión de escala. «0.1B», «1.2B» y «1T» equivalen a 100 millones, 1200 millones y 1 billón de parámetros, respectivamente.
- 43e4deb9: La normalización de las actualizaciones no implica por sí sola que crezca sin límite la norma de los pesos. La traducción expresa la posibilidad de ese crecimiento.
- aab193ca: El recuento de apariciones no implica que las dos filas sean ortogonales ni que sus normas guarden esa proporción. La traducción presenta ambas condiciones como supuestos del ejercicio.
- 8e74b271, 80584480, b66c8e38: La tercera respuesta usa la pendiente en el origen para acotar la amplificación. Los porcentajes son cotas inferiores aproximadas del valor inicial necesario, de modo que se ajustaron la consigna y la tercera pregunta al cálculo de la respuesta.
- c5cbd933: El original llama «EMA» al denominador, pero la fórmula contiene la raíz de la media móvil exponencial de los gradientes al cuadrado. La traducción nombra la cantidad que muestra la fórmula.
- d6207780: El costo adicional inferior al 1 % corresponde a los tamaños de lote de producción indicados en el texto. La traducción conserva esa condición en la tabla.
- 9496eb5e: El aviso de que faltan «0» y «1» es un falso positivo de la conversión de escala. «0.1B» y «1.2B» equivalen a 100 millones y 1200 millones de parámetros, respectivamente.
- 10a6c2b9 — Se conserva «gradiente anticipado de Nesterov» para la suma que el original llama búfer. El búfer que aparece en la ecuación de actualización es $\mathbf{M}_t$.
408df713. La diapositiva usa «horizonte efectivo» para los 20 pasos, igual que la explicación del gradiente anticipado de Nesterov en 10a6c2b9.
cfebe371 y e129c287. La tabla da −ηUVᵀ como paso de máximo descenso para la función objetivo linealizada. En la actualización de Muon, la aproximación a UVᵀ se resta tras aplicar el factor de escala. El título español «Paso de máximo descenso espectral proporcional a −UVᵀ» concuerda con ambas fórmulas. Conviene alinear con ellas el título inglés de la diapositiva anterior.
9d986920, 921a2dde y 9496eb5e. El factor de tres compara los límites superiores de los intervalos observados en el barrido de TinyLM. La comparación se basa en las tasas ensayadas.
