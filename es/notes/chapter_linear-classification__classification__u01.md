# Notes on chapter_linear-classification/classification.md#u01 (codex gpt-6.2-astra (medium))

5177f649: El porcentaje exacto es 94.95 %. Se conserva la igualdad protegida del original y se indica que el porcentaje está redondeado.
d8351fee, b5c7af0a: El falso positivo es el resultado que motiva la prueba de confirmación. La traducción explicita esa relación.
e532ec36, 542b9593: El denominador de la exhaustividad incluye todos los casos realmente positivos, tanto los detectados como los omitidos. Así se interpreta «fraction of true positives caught».
4be2540d, 591bc0a4: Al bajar el umbral, la exhaustividad nunca disminuye. La precisión suele disminuir, pero en un paso concreto puede aumentar según qué ejemplos pasen a clasificarse como positivos.
5d23e99b: «Sharpens underconfidence» se interpreta según la operación descrita. Una temperatura inferior a uno concentra las probabilidades y aumenta la confianza cuando esta es insuficiente.
bbbca929: Falso positivo del glosario para «expectation». La construcción «costs … in expectation» expresa el costo esperado de cada decisión, que se traduce como «el costo esperado de predecir».
a9c4539b: La igualdad expresa la calibración en la población para una confianza dada. La exactitud empírica de un grupo con confianzas cercanas solo tiene que aproximarse a ese valor.
562bb15b: La fórmula protegida deja abierto el extremo derecho de todos los intervalos. Se explicita la excepción del último intervalo para incluir la confianza 1, como hacen el texto y el código.
e1319a8c, e1319a8c-2, 5abb9706: La pérdida es convexa respecto a la temperatura inversa. La fórmula expresa el ajuste en función de la temperatura, respecto a la cual la pérdida no es necesariamente convexa.
98a62738: El aviso sobre «generalization» es un falso positivo. «Los márgenes que el modelo obtiene al generalizar» expresa el concepto con un verbo. La edición usa «predicciones de clase» y aclara que el 100 % se refiere a las predicciones que se conservan.
- 7295cc2f. Los recuentos explican la utilidad de la primera prueba en el ejemplo. Para calificarla de «ideal» haría falta comparar alternativas y sus costos.
- d197867b, 0450a6a6, 542b9593. La comparación varía solo la prevalencia. Las tasas de detección y de falsas alarmas también pueden cambiar si cambia la distribución de las entradas dentro de cada clase.
- 7637c572, 6b4db8e0. La diagonal representa la calibración perfecta en la población. En una muestra finita, los puntos pueden apartarse de ella por variación de muestreo.
