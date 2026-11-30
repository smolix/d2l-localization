# Notes on chapter_builders-guide/numerics.md#u02 (codex gpt-6.2-astra (medium), 2026-11-30 21:40 UTC)

- 631308e1, afcbf4d4: fp16 y bf16 tienen el mismo número de bits. Su combinación se promueve a fp32, un formato más amplio que cualquiera de los dos operandos.
- 15c4aa5e: «Validation slice» designa el subconjunto de validación que el código obtiene del cargador de datos. La entrada «rebanada» del glosario corresponde a la selección de parte de un array o una secuencia. «Returns» es el verbo «devuelve».
- 24829a89: «8B» se expresa como «8000 millones de parámetros» en español.
- b84ad983, 297bb0cd: El párrafo inglés habla de truncamiento y la diapositiva especifica redondeo. En el párrafo, «se reduce a 10 bits» describe la reducción de precisión sin atribuirle una regla de redondeo distinta de la descrita en la diapositiva.
- 12bf018f: El título inglés habla de la memoria de inferencia en general. La cifra de la diapositiva corresponde a la memoria que ocupan los pesos.
- 491c1167: El código excluye las actualizaciones nulas del denominador. El 90 % se refiere a las actualizaciones no nulas de la primera capa en el primer minilote, como indica el bloque 3c56a48e.
- d5d18fe7: El pronombre inglés «them» podría abarcar también los gradientes y los momentos de Adam. Los pesos de 16 bits de la pasada hacia adelante se obtienen de los pesos maestros.
