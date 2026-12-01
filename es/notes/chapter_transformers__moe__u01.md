# Notes on chapter_transformers/moe.md#u01 (codex gpt-6.2-astra (low))

- df01466a: El original expresa el volumen transferido en bytes mediante un recuento de parámetros. Esa equivalencia numérica supone un byte por parámetro. Se conservan las expresiones del original.
- 2f9ece0f: Falso positivo de «numbers not found: 2». «Se eligen los dos expertos con mayor puntuación para cada token» conserva la cantidad y el criterio de «top-2 each».
- 7c05ef14 y 269efbe3: La pérdida auxiliar vale 1 con carga uniforme. El original llama mínimo a ese valor. La cota de 1 que demuestra el ejercicio 2 requiere que las probabilidades medias coincidan con las fracciones de carga. La traducción conserva el valor para la carga uniforme.
- 8af8fa7c: La asignación descartada aporta cero. El token sigue por el flujo residual y sus otras asignaciones pueden contribuir a la salida.
- 43ebfe90: El original dice que basta una sola multiplicación matricial por lotes. `run_experts` contiene tres productos matriciales, cada uno agrupado para todos los expertos. El texto español conserva `bmm` como nombre de la operación por lotes.
- 5e3ccfba: La fórmula añade un sesgo por experto a la puntuación usada por la selección top-k. Esto puede cambiar el orden de los candidatos. La traducción habla de modificar la selección y conserva la afirmación sobre los pesos de combinación.
- d448e109: El original atribuye 800 pasos a las cinco configuraciones. El código usa `num_steps=0` para `initialization`. La traducción aplica los 800 pasos a las configuraciones que se entrenan.
- 3f0fa347: La precisión sobre los 800 pasos se aplica también al texto corrido. La configuración `initialization` se evalúa antes de entrenar, como recoge la nota existente de d448e109.
