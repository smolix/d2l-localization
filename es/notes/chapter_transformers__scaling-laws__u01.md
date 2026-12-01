# Notes on chapter_transformers/scaling-laws.md#u01 (codex gpt-6.2-astra (low))

- c4c0d6c2: Falso positivo del glosario. «When pretraining» tiene valor verbal y se traduce por «al preentrenar». El sustantivo «preentrenamiento» se usa cuando el original nombra la fase.
- c4c0d6c2, 3160c592, 43d4b08f: Se reordenan expresiones protegidas para situar el símbolo junto al nombre de la magnitud o formular la construcción con naturalidad en español.
- c4d8ba6a, 3a148e0d, 80ec9019: El original atribuye a las puntuaciones un costo que incluye dos productos. El primero calcula las puntuaciones de atención y el segundo combina los valores con los pesos de atención. La traducción distingue ambas funciones y llama «término de atención» a la contribución conjunta.
- e35a756b, 04d9fdad, 1bfbea00: El original habla de contadores de hardware. PyTorch cuenta las operaciones por operador y XLA analiza el costo del programa compilado. Los títulos españoles describen esos recuentos.
- 32fec6eb: Las cifras redondeadas de la diapositiva van de 1.7 a 3.5 × 10¹⁴ FLOPs y dan un cociente ligeramente superior a 2. Con los tamaños y presupuestos de tokens mostrados, los dos extremos son aproximadamente 1.74 y 3.48 × 10¹⁴ FLOPs. Se conserva la comparación del original.
- fa5e0893: El intervalo de exponentes corresponde al nuevo ajuste de Besiroglu et al. El código da 0.28 para el exponente de los datos en el ajuste original de Hoffmann et al. Con exponentes cercanos y distintos, la proporción óptima varía lentamente con el presupuesto.
- c3d85ec4: «Had not yet decayed» se entiende como un decaimiento todavía incompleto. La diapositiva 2db1feaa muestra una tasa intermedia cercana al 90 % del máximo.
- e7c562b1: Con la regla de seis FLOPs por parámetro y token, los dos presupuestos citados son aproximadamente 7.2 × 10²³ y 5.88 × 10²³ FLOPs. Se conservan las fórmulas y la comparación aproximada del original.
- e7c562b1, 1fcebce4: «8000 millones» expresa la cantidad «8B» cuando indica el número de parámetros. Se conserva el nombre Llama 3 8B.
- 57bce442: Falso positivo del recuento de cifras. El 3 se conserva en «Llama 3 405B» y la fórmula mantiene intacto el valor 3.8 × 10²⁵.
- e41fb840: El rótulo inglés dice «IsoFLOP», aunque los tres presupuestos difieren. Se usa «presupuestos de cómputo similares». La mitad de los FLOPs se refiere al presupuesto del modelo más grande.
- 6a370cef: La expresión de destino del original ya incluye la sustitución. La traducción presenta esa expresión como el resultado de sustituir el número de tokens.
- a3700fa1, f82da7cc: Las cantidades en prosa «70B» y «34B» se expresan como «70 000 millones» y «34 000 millones» de parámetros. Los valores dentro de fórmulas se conservan.
- f49b6d65: Se corrigió el aviso de orden. El incremento de pérdida vuelve a aparecer antes del tamaño del modelo de referencia, como en el original. Aquí la referencia de unos 80 000 millones de parámetros corresponde al mismo presupuesto de preentrenamiento. En 1fcebce4, la referencia de 30 000 a 40 000 millones se elige por su pérdida comparable.
- 055a1c49: El original deja implícita la variable respecto a la cual la memoria por capa es $O(1)$. Al guardar la entrada de cada bloque, la memoria total de los checkpoints crece con el número de bloques y el tamaño de cada entrada.
- 71ccda42: Se adelanta la referencia a los órdenes de magnitud de $N$ y $D$ para que quede claro que el intervalo abarca las dos variables. Esto cambia el orden de las expresiones protegidas.
- 4998f802: La ecuación usa $N$ para el total de parámetros de las proyecciones. El texto distingue ese total del recuento $P$ de una sola proyección.
- 684dcdda: La corrección del repaso mide el costo conjunto de los dos productos de atención, igual que en la deducción y en la respuesta.
