# Notes on chapter_recurrent-neural-networks/language-model.md#u02 (codex gpt-6.2-astra (low), 2026-12-01 02:50 UTC)

- a909f686: Se explicita que la igualdad de las estimaciones vale para sucesores no observados de un mismo contexto. Si cambia el contexto, también puede cambiar el denominador de Laplace.
- b397eda4 y df1412c7: El porcentaje de trigramas ausentes indica cuántas continuaciones evaluadas no se observaron durante el entrenamiento. Por sí solo no establece cuán cerca de la uniforme está la distribución completa en esas posiciones. Cuando tampoco se observó el contexto, la distribución de Laplace sí es exactamente uniforme.
- 6bda739e: Se habla de recuentos iguales a uno y dos porque, por debajo del orden máximo, se cuentan predecesores distintos y no apariciones en el corpus.
- 32a6a3d4 y 6cebe169: La fracción indicada expresa la tasa ideal derivada de las probabilidades del modelo. El tamaño efectivo de un archivo producido por un codificador aritmético puede incluir sobrecarga de terminación y redondeo.
- 53e7a41d: Falso positivo del glosario. «Slice» funciona como verbo y describe la división del corpus en ventanas superpuestas. «Rebanada» corresponde al sustantivo que designa una porción de un array o de una secuencia.
