# Notes on chapter_recurrent-neural-networks/sequence.md#u01 (codex gpt-6.2-astra (low))

4857d85a: El aviso sobre «prediction» era un falso positivo léxico. El borrador expresaba el concepto con el verbo «predicen». La revisión usa el sustantivo «predicción» para conservar además el planteamiento como problema de entrada de tamaño fijo.
9b988ba7: Falso positivo del glosario para «pooling». Aquí se agrupan ejemplos obtenidos de ventanas deslizantes. Se aplica la decisión «agrupación» para este sentido.
3e497fd3: El original presenta el redondeo a cero como seguro. Se conserva «puede» porque el resultado depende de la magnitud del producto. La revisión conserva el orden de los elementos protegidos.
ab249fe0, 051b6129 y 66ff44fe: El original usa «estacionariedad» en sentido amplio para referirse a la homogeneidad temporal de la transición. En sentido estricto, la estacionariedad exige que las distribuciones conjuntas de dimensión finita sean invariantes ante desplazamientos temporales, lo que implica también la invariancia de las marginales.
- **DECISIÓN (8b55dc8b).** Se usa «valores de referencia exactos» para *ground truth* en este ejemplo numérico. La formulación identifica los valores conocidos de la serie que sirven de referencia para evaluar la predicción.
- `788e499d`: Falso positivo del glosario. «Likelihood» designa aquí la probabilidad que un modelo fijo asigna a cada secuencia candidata. La entrada «verosimilitud» corresponde al sentido en que la probabilidad de los datos se considera una función de los parámetros del modelo.
