# Notes on chapter_linear-classification/index.md#u01 (codex gpt-6.2-astra (medium), 2026-11-30 21:28 UTC)

- 58cb1508: El original asocia $2\times 2$ a los logits, pero muestra un vector de tres logits. La traducción atribuye el tamaño al ejemplo. Conviene verificar qué objeto tiene esas dimensiones.
- 9c4d1a39: El cociente matemático es estrictamente menor que 1 porque el denominador supera al numerador en 2. «Casi $1$» distingue ese valor de su redondeo.
- c5f3f3eb: El «No» del original no se deduce del error estándar de un solo modelo. Como ambos se evalúan sobre las mismas imágenes, la incertidumbre de la diferencia también depende del número de imágenes en las que solo uno de los dos acierta.
