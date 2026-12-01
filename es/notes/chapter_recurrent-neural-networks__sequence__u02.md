# Notes on chapter_recurrent-neural-networks/sequence.md#u02 (codex gpt-6.2-astra (low))

- 455884ce: «Cada factor condicional» precisa el alcance de la afirmación. El primer factor de la regla de la cadena es una probabilidad marginal y carece de predecesor.
- 26549769: Falso positivo de «pooling». En este pasaje significa agrupar ejemplos de entrenamiento obtenidos con una ventana deslizante. La entrada del glosario se refiere a la operación de una capa.
- 69295ffa, f92da609: «Paso 600» y «los primeros 600 pasos» confunden el número de ejemplos con el índice temporal. Con cuatro retardos, los 600 ejemplos de entrenamiento corresponden a las etiquetas de los pasos 5 a 604 y la validación empieza en el paso 605.
- f16e4a8a: El español coloca primero el nombre definido y después el símbolo de la predicción. Se invierte el orden de los dos primeros tokens matemáticos respecto al original.
- 53c3df48: La prosa inglesa equipara el error adicional con el cambio de la onda. La fórmula siguiente eleva ese cambio al cuadrado antes de promediarlo. La traducción expresa ese cálculo como una estimación.
- 7fbc9091: Con la fórmula y el mínimo indicados, para 16 pasos se obtiene aproximadamente 0.0628. Se conserva $0.065$ como aproximación del original.
- a840cb28: El factor de veinte se refiere a la cota máxima del cambio de la señal en un paso. El cambio efectivo depende de la fase.
- 552b06d7: Una media móvil iterada puede presentar oscilaciones transitorias. Con los pesos del ejemplo, estas se amortiguan a medida que la predicción converge al punto fijo.
- 735308f8: La suma aproxima el MSE. El cálculo sustituye la predicción iterada por el nivel de la onda al inicio del horizonte y omite la atenuación de la amplitud.
- 42240681: El subdesbordamiento depende de la magnitud del producto. Se usa «puede causar» porque la longitud de la secuencia por sí sola no lo garantiza.
- de4e056b: Falso positivo de «pooling». Aquí significa agrupar las ventanas deslizantes en un conjunto de datos común. La entrada del glosario se refiere a la operación de una capa.
- `f16e4a8a` recupera el orden de los tokens matemáticos del original. La nota existente sobre su inversión ya no se aplica.
- `7fbc9091` y `735308f8` identifican $0.05$ como el error de referencia a un paso. Incluye tanto la varianza irreducible como la varianza residual del promedio de cuatro observaciones.
- `519dd121` y `220bbe27` precisan cómo se propaga un error con una ventana fija. Cada valor predicho entra en las ventanas que abarcan su posición y puede influir indirectamente en las predicciones posteriores.
- DECISIONES · `a76ee624` · *Shrinkage* de la amplitud → «atenuación», en concordancia con «atenuación de la amplitud» en `618dd095`.
