# Notes on chapter_recurrent-modern/hybrids.md#u03 (codex gpt-6.2-astra (low))

- e1f1db72: Falso positivo del glosario. «Tamaño máximo del lote» ya aplicaba el término al sustantivo correcto. La revisión conserva la expresión «tamaño del lote» en «el límite del tamaño del lote».
- b79cac3d: El aviso numérico se debía a que «tres capas de Gated DeltaNet por cada capa de atención» expresaba con palabras la razón 3:1. Se usa «3:1» y se identifican los dos tipos de capas.
- 2a9162ec: Falso positivo numérico. «1000» corresponde a «1,000» con la agrupación de millares de la edición española. «The models of this section» remite a la comparación anterior con modelos de igual anchura y profundidad. La fila de atención reúne resultados de ambos protocolos.
- ca8a0f99: «Outgrows its state entries» se interpreta como superar la capacidad de almacenamiento del estado. El modelo ya pierde pares con 32 pares y 128 elementos por capa, de acuerdo con el límite geométrico por solapamiento de claves.
DECISIONES — En 26f760e5, «anchura del modelo» sustituye la propuesta «ancho del modelo» para el sentido arquitectónico de «model width» y sigue el uso del capítulo.
En ca8a0f99, el original compara literalmente el número de pares con el número de elementos del estado. Según la nota existente, el modelo ya pierde pares con 32 pares y 128 elementos por capa. La revisión expresa el umbral en función de la capacidad de almacenamiento.
Los títulos de la lista del capítulo que requieren cambios carecen de ancla en las filas bilingües de esta unidad.
