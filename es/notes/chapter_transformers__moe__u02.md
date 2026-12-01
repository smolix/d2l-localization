# Notes on chapter_transformers/moe.md#u02 (codex gpt-6.2-astra (low))

- a5bbc824, 46779968, 3865b339, 41fd2669: El código incluye los parámetros del enrutador en el recuento activo de MoE, aunque ambos recuentos redondean a 0.43 millones. La selección del experto añade cómputo y la implementación ejecuta operaciones sobre búferes que pueden contener posiciones vacías. Se conserva la comparación de igualdad exacta del original para revisión.
- 7cad27bf: La pérdida auxiliar de Switch se aplica al modelo MoE. En el código, el modelo denso carece de capas MoE que aporten ese término.
- db75659d: La igualdad que define el peso del experto seleccionado usa el subíndice e* a la izquierda y e en el cociente. Se conserva la fórmula protegida del original.
- e3657d89: La condición de igualdad de las cargas caracteriza la anulación simultánea de las derivadas respecto a todos los logits de un token. Una derivada parcial aislada puede anularse con cargas desiguales.
- 9ebf95a8: El factor de capacidad indicado da margen a las ráfagas iniciales de este experimento. Por sí solo no garantiza cero descartes para cualquier distribución de tokens.
- e2a002ac: «Actualizaciones de gradiente por paso» se interpreta como aportes de los tokens al gradiente. El código da un paso del optimizador por lote. Se reordena la mención de los 8 expertos para identificar la fracción de tokens en español.
- 76c26a90: El rótulo nombra bytes porque esa es la unidad que se pide calcular. En este modelo cada token corresponde a un byte.
- 8f149bd5: El valor $1.000$ es el mínimo bajo la condición del ejemplo y del ejercicio de que las probabilidades medias coincidan con las fracciones de asignaciones. Con cargas uniformes se obtiene ese valor, pero sin esa condición la pérdida puede ser menor.
- 8e804441: La división por ocho supone un reparto uniforme sin descartes. El cálculo mide cuántos bytes recibe cada experto. La explicación causal sobre el sobreajuste y la necesidad de corpus grandes es una afirmación del original que ese cálculo por sí solo no demuestra.
- b3f25dfb: El original identifica los FLOP por token con el número de parámetros activos. La traducción expresa la dependencia entre las dos magnitudes.
- c5a222f8: Una comprobación de «key» como término de atención daría un falso positivo. Aquí forma parte del rótulo fijo «Ideas clave».
- 09647520: Los encabezados aclaran que $E$ cuenta los expertos entre los que elige el enrutador y que $k$ cuenta los que selecciona por token. El experto compartido figura en su propia columna.
- e2a002ac: El orden en español adelanta la mención de los $8$ expertos a la fracción $\sim 1/8$ para identificar con claridad el denominador.
