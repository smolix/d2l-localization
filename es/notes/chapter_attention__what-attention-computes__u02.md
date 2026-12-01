# Notes on chapter_attention/what-attention-computes.md#u02 (codex gpt-6.2-astra (low))

- 8d20f638 y f21f8c94: La segmentación del original divide una fórmula entre dos bloques y clasifica el signo menos como marcador de lista. Se conservan ambos fragmentos. La corrección corresponde a la segmentación del original.
- 44e946a9: Falso positivo del recuento de cifras. «En el bloque 1» rige las dos alternativas coordinadas, de modo que ambas se refieren explícitamente al mismo bloque.
- 52f1826f: El aviso sobre «token» señalaba una pérdida de precisión. Se recupera el término y se explicita que, al predecir el primer token de la nueva copia, el modelo todavía no dispone de ese token para buscar una coincidencia por contenido. El primer período puede contener repeticiones fortuitas de tokens individuales.
- 1bf71c52: Falso positivo del recuento de cifras. «Las demás cabezas del bloque» remite al bloque 1, nombrado al inicio de la oración.
- 8684f784 y 0f3c7333: El original presenta como segura la novedad de los patrones de prueba. El número de patrones posibles hace que un encuentro previo sea extremadamente improbable, aunque por sí solo no demuestra que no haya ocurrido. Se conserva la afirmación del original.
- ba2e09f9 y a5c9ca9c: El texto principal presenta el contexto de varios tokens y las preferencias de RoPE como una hipótesis sin comprobar. La diapositiva inglesa los afirma como causa de la mejora. La traducción conserva el grado de certeza de cada bloque.
- b721adcb, ec1d9ea7 y 3fbcb68d: Las decisiones de la página daban dos formas para cada tipo de ablación. Se unifican como «ablación por puesta a cero» y «ablación por sustitución con la media».
- 8d20f638 y de8c0681: Las decisiones de la página registran variantes incompatibles. En esta unidad se mantienen «cabeza del token anterior» y «trigrama con saltos», las formas de las decisiones más recientes.
- e0c67418: La abreviación «zero/mean» alude a la intervención en la contribución de la cabeza. La media se calcula sobre las salidas de la cabeza y la rebanada de proyección $\mathbf{W}_o^m$ interviene en la implementación.
52f1826f y d253f70d distinguen la primera copia, el punto de reinicio y la primera predicción que puede usar el token repetido.
7f9ed73a y d6b70a45 especifican que el color representa pesos de atención. El título correspondiente en el listado del capítulo debe reflejar la edición de d6b70a45.
