# Notes on chapter_convolutional-modern/batch-norm.md#u03 (codex gpt-6.2-astra (medium))

- c45dacf4: «Pooling across space» se refiere aquí a promediar entre posiciones espaciales para calcular las estadísticas. La advertencia sobre el término «pooling» es un falso positivo.
- a2b632d1, 66985a96: Con la escala y el desplazamiento iniciales de GroupNorm, la constante de estabilización hace que la varianza de salida sea ligeramente inferior a uno incluso en aritmética exacta. La diferencia no se debe solo al redondeo.
- 66985a96: «Con lotes grandes» y «con lotes pequeños por GPU» expresan los tamaños del lote comparados. La advertencia terminológica es un falso positivo.
- 0090525b: «Lotes de validación de tamaño 128» y «lotes de validación de tamaño 2 (o 1)» especifican el tamaño del lote en cada prueba. La advertencia terminológica es un falso positivo. Conviene revisar la opción de tamaño 1 del original, pues en PyTorch las capas BatchNorm1d densas de este modelo lanzan una excepción en modo de entrenamiento con un solo ejemplo.
- c304e362: «Con lotes pequeños» expresa el tamaño del lote. La advertencia terminológica es un falso positivo. La independencia entre ejemplos se cumple por construcción, pero la estabilidad del error al reducir el lote es un resultado del experimento con ImageNet.
- 6f56dd9b: La diferencia entre las tasas de error es de 0.5 puntos porcentuales. Se conserva la expresión matemática protegida `$0.5\%$` y se indica que la diferencia es absoluta.
- bd9a94bf: La implementación registra dos búferes de 64 elementos cada uno. El original cuenta los 128 valores escalares como si fueran 128 búferes.
- d137458d: El tamaño del lote se refiere al entrenamiento. La fusión de BatchNorm con la convolución durante la evaluación usa estadísticas fijas y no requiere un mínimo de 16 ejemplos.
- El título «Why Cosine Decay Stabilizes Running Statistics» figura en el índice del capítulo sin un ancla editable en esta unidad. La corrección acordada es «Por qué el decaimiento cosenoidal estabiliza las estadísticas acumuladas».
