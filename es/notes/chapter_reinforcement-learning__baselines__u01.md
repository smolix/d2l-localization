# Notes on chapter_reinforcement-learning/baselines.md#u01 (codex gpt-6.2-astra (low))

- a3678510: Conocer la media de una cantidad permite centrarla antes de restarla. La media cero de lo que se resta es lo que conserva la esperanza del estimador, como muestra la fórmula posterior.
- 4d785fac: El original atribuye la conservación de la media tanto a la multiplicación como a la resta. La identidad demuestra que el producto tiene media cero y que restarlo del estimador conserva la media.
- 60c07ccb: La ecuación toma el score como variable de control y el nivel de referencia como su coeficiente. La traducción explicita esa relación.
- eb12b62b, 0d30e2f8: El peso de una muestra puede tener un signo distinto del de la ventaja. La traducción indica el efecto en promedio y reserva la penalización para las acciones por debajo de la media, ya que una ventaja nula da un peso esperado de cero.
- 5cff622d: La dependencia de la acción o del estado siguiente invalida la garantía de ausencia de sesgo. El sesgo aparece si el producto de la cantidad restada por el score tiene esperanza distinta de cero.
- 23971d1c: Al quitar el prefijo del retorno queda la recompensa futura acumulada multiplicada por el factor de descuento del paso actual, como indica la diapositiva siguiente.
- ee75705f: La varianza resultante es cuadrática en el coeficiente. Su reducción depende del valor elegido.
- 0ded1da5: Con una correlación de 0.9 queda el 19 % de la varianza original. El factor de reducción de cinco es aproximado.
- 67492c16: Falso positivo del verificador numérico. «De un paso» conserva el 1 de «1-step» en el título.
- 675ba320: Falso positivo del verificador numérico. «De un paso» conserva el 1 de «1-step» en la descripción del problema.
- 22c29961: La desviación estándar de 0.69 es aproximadamente la mitad de 1.34. La fórmula del nivel óptimo pondera la recompensa por el cuadrado del score.
- e4bc493e — El signo de cada peso depende de si el retorno observado queda por encima o por debajo del nivel de referencia. La interpretación respecto a la media de la política requiere usar el valor del estado como nivel de referencia y tomar la esperanza.
- El título de cierre de baselines.md figura en el contexto sin ancla editable. La decisión editorial fija «Resumen: reducción de varianza en la estimación del gradiente de política».
- Los rótulos de cinco y seis estimadores figuran en el contexto. Las tablas correspondientes quedan fuera de las filas suministradas, por lo que el recuento de cada protocolo queda pendiente de verificación.
