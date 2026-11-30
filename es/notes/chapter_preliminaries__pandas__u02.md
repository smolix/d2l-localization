# Notes on chapter_preliminaries/pandas.md#u02 (codex gpt-6.2-astra (medium))

- 6aa7ee4b: Al reducirse la desviación estándar, aumenta la magnitud de las puntuaciones z observadas. Las negativas se vuelven más negativas.
- 8ece07d9, ee7b98bb, cdf9598c: El original presenta la contigüidad en memoria como resultado de la conversión. La llamada a `.to_numpy(dtype='float32')` fija el tipo de datos, pero no garantiza la contigüidad. Se corrigió la afirmación en el texto, el título y la tabla.
- 9dff5489: El código de la sección prepara los tensores. La pregunta distingue una excepción en ese código de lo que ocurriría al entrenar después con el objetivo equivocado.
- cf8fb6ba: La última consigna del original incluye la eliminación de filas, mientras que la consigna inicial pide probar la imputación con la mediana. Se conservaron las dos enumeraciones para que quede claro qué métodos comparar en cada apartado.
- 357fefc8: Se conservó la expresión protegida $800\ldots N$. Si N representa el número de filas, la última posición que selecciona `df.iloc[800:]` es N − 1.
- c6f50498: El aviso sobre «matrix multiplication» era un falso positivo de coincidencia literal. «Al multiplicar las matrices» ya expresaba la operación. La revisión usa la forma del glosario, «multiplicación de matrices».
- fe14a989: La reducción de 8 B a 4 B por valor corresponde a la conversión de `float64` a `float32`. La coincidencia con el tipo de los pesos depende de la precisión que use la capa.
8ece07d9, ee7b98bb, cdf9598c: Esta nota sustituye la anterior sobre la contigüidad. El título y la tabla recuperan la disposición contigua como objetivo. El texto aclara que `.to_numpy(dtype='float32')` fija el tipo de datos, pero por sí sola no garantiza esa disposición en memoria.
