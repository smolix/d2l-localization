# Notes on chapter_multilayer-perceptrons/kaggle-house-price.md#u01 (codex gpt-6.2-astra (medium))

- 86972bcd: La cita corresponde a quien recopiló los datos de ventas. La traducción evita atribuirle la organización de la competición.
- cf5af55f y 7b09ca11: El original habla de error estándar entre pliegues, pero el código muestra la media, el mínimo y el máximo de las RMSE. Una única partición no permite estimar por sí sola la variabilidad entre pliegues.
- 2889386f y a3775e69: La advertencia sobre «traces» es un falso positivo. En ambos casos es un verbo que describe la forma de la curva, no la traza de una matriz.
- a3455337: La redacción corregida vuelve a mencionar la penalización antes de los resultados y conserva el orden original de las expresiones matemáticas.
- 607cfb81: El original llama «filas» a las dimensiones completas de cada tabla. La traducción atribuye esas dimensiones a las tablas.
- db193024: La fórmula protegida confunde el factor multiplicativo con la desviación relativa. Para obtener esta última hay que restar uno. Los extremos son aproximadamente −12.6 % y +14.5 %. La RMSE por sí sola tampoco garantiza la misma cobertura en cada intervalo de precios.
- e396d7cc y ab0607e1: Se conserva la numeración de las diapositivas. En la lista del texto principal, la estandarización y la imputación corresponden a los pasos 2 y 3, y la codificación one-hot al paso 4.
- e4b119f9: En «at prediction time», «prediction» designa el acto de predecir. La advertencia sobre «al predecir» era un falso positivo. El código suma la media una sola vez, dentro del argumento de la exponencial.
- eeeacf0d: La diapositiva da 0.15 como extremo superior de la RMSE de validación, mientras que 2889386f da 0.14. Se conserva la cifra de cada bloque.
- 7d9a3d92 y d9ab4df1: La pregunta pide dos estadísticas, pero la respuesta distingue las estadísticas numéricas y el vocabulario de categorías. La fuga ocurre porque las filas de validación contribuyen al preprocesamiento de la tabla completa.
- 775ee339: La notación monetaria protegida deja ambiguo qué se eleva al cuadrado. El factor de 16 corresponde al cociente entre los cuadrados de 100 000 y 25 000 dólares.
- c8a33cbd: Se conserva la afirmación del original sobre la magnitud del sesgo. La desigualdad indica su dirección, pero seis configuraciones y cinco pliegues no bastan para establecer que sea muy pequeño.
91644d16, 8fa8c6bb y a3455337. Comparar ambos modelos en el mismo pliegue cancela el componente de variación común a los dos. La diferencia de rendimiento aún puede variar entre pliegues.
