# Notes on chapter_linear-classification/softmax-regression-scratch.md#u01 (codex gpt-6.2-astra (medium))

- 22fbe1e5: La expresión que identifica la matriz precede a sus dimensiones por el orden «nombre + de + tamaño» del español.
- eefbb4e0, 70c80e09: El umbral 88.7 del original está redondeado. En float32, el desbordamiento de la exponencial ocurre cerca de 88.723. Se conservan las fórmulas protegidas.
- 263d3f8d, 6114b4ad: La fusión protege el cálculo de la pérdida. Una exponencial individual aún puede redondearse a cero por subdesbordamiento.
- d97dc202: Falso positivo de «prediction → predicción». «El modelo predice una distribución casi uniforme» expresa la misma idea mediante el verbo y aclara qué es casi uniforme.
- 4e93e02e: El número de parámetros por sí solo no demuestra que sea imposible ajustar todas las etiquetas. La traducción refiere la falta de memorización al modelo entrenado en este experimento. La diferencia entre las dos exactitudes es de aproximadamente un punto porcentual.
- 1db75c21: El símbolo de la matriz precede a sus dimensiones por el orden «nombre + de + tamaño» del español.
- 8aad19ed, 4595b023: El original describe el logit como un producto interno, pero la fórmula también incluye el sesgo aditivo. La traducción recoge ambos términos.
- 97ef660b: La fórmula protegida iguala la frecuencia observada a la probabilidad condicional. La traducción aclara que la primera es una estimación empírica de la segunda.
- 23041e01: «Bottleneck» designa aquí la dificultad para distinguir prendas de silueta similar. La acepción del glosario, una representación intermedia que limita la información o el cálculo, no corresponde a este bloque.
- 6136ada9: El original usa «high-accuracy classes», pero la diagonal de esta matriz normalizada por columnas mide la exhaustividad de cada clase. El denominador cuenta los ejemplos con esa etiqueta real.
