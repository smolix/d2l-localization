# Notes on chapter_linear-regression/generalization.md#u01 (codex gpt-6.2-astra (medium))

- 9313bc46: La primera aparición de «validación cruzada de $K$ pliegues» en el cuerpo de la página lleva la glosa inglesa. En la subsección posterior «Validación cruzada», fuera de esta unidad, se repite la glosa y conviene retirarla allí.
- fc0cd05c: El original atribuye a la ley de los grandes números tanto la ausencia de sesgo como la escala de las fluctuaciones. La traducción distingue la convergencia de la media muestral, la ausencia de sesgo por linealidad de la esperanza y la escala de las fluctuaciones cuando la pérdida tiene varianza finita.
- 91d838d4: El límite inferior se aplica al error cuadrático esperado en la población. El error de un ejemplo concreto puede quedar por debajo de ese límite.
- b0f77b78: Los coeficientes son fijos. Lo que se compensa en las entradas de entrenamiento son las contribuciones de los términos, y lo que alcanza valores enormes entre los puntos es el valor del polinomio.
- 79ddc690: Para obtener el sesgo al cuadrado, primero se promedian las predicciones y después se calcula la diferencia con el valor verdadero y se eleva al cuadrado. «Cuánto se aleja el modelo ajustado en promedio» podía sugerir que se promedian las distancias.
- affdfaae: Falso positivo del comprobador para «generalization». «El modelo generaliza mejor» expresa «optimal generalization performance» mediante el verbo «generalizar».
- 496a1fa8: La expresión de la varianza que da el original corresponde a la varianza de las predicciones promediada sobre las entradas de entrenamiento de una matriz de diseño de rango columna completo. La varianza de cada coeficiente depende también de la matriz de diseño.
- 2873800f: Las fórmulas de la diapositiva comparan el error de entrenamiento con el error esperado para etiquetas nuevas en las mismas entradas. El original no identifica este último con el riesgo poblacional sobre entradas nuevas.
- 3fa20c0f, 33ffb342: La inclusión entre familias se refiere al grado máximo permitido. Al anular los coeficientes de los términos superiores se pueden representar polinomios de menor grado.
- 624a6044: La norma corresponde al vector de coeficientes. La afirmación sobre las oscilaciones se refiere a la base de monomios y al intervalo del experimento.
0a0d1324: En este ejemplo de regresión, el riesgo poblacional mide la pérdida esperada en producción. La «exactitud» del glosario designa la proporción de predicciones correctas en clasificación.
763db1e2: La cota inferior se aplica al error de prueba esperado. El MSE observado en un conjunto de prueba finito puede quedar por debajo de ella.
