# Notes on chapter_attention/attention-scoring.md#u02 (codex gpt-6.2-astra (low))

- d0d9c4e6: El original da por hecho el subdesbordamiento. Tras restar el máximo de la fila, solo se obtiene cero exacto si ese máximo supera suficientemente el valor de relleno. En una fila completamente enmascarada, la puesta a cero explícita es la que garantiza el resultado.
- a39c5cd9: La desigualdad $j \le i$ y el recuento de pares corresponden a la máscara cuadrada. Con menos consultas que claves, `causal_mask` desplaza los índices de las consultas para alinearlas con el final de la secuencia.
- c9b7dd2c, 7cbf99a2, b6700a0e, 8d24e785: Una coincidencia léxica con «head» en los sentidos de clasificador o detector sería un falso positivo. Aquí se trata de una cabeza de atención.
- c9e9ee37, 3c0d6ec8, 6c8b229e: Una coincidencia con «target → valor objetivo» sería un falso positivo. «De destino» designa la lengua, la secuencia o los tokens correspondientes en la alineación.
- 866a051d, 4372bdd8: El original afirma que se recupera la matriz de permutación exacta. La coincidencia exacta corresponde a las posiciones de los pesos máximos por fila. Los pesos de la función softmax pueden diferir de los ceros y unos de esa matriz.
- c9078cc3: La fórmula cuenta filas desde cero, mientras que «key 3» usa la numeración desde uno. «Las primeras $3$ claves» conserva el límite con ambas convenciones.
- 6c7e3f1b: Una coincidencia con «leakage → fuga de datos» sería un falso positivo. Aquí se habla del paso de información entre documentos que comparten una fila durante el cálculo de atención.
- 21bc5566: Se explicita que la suma corresponde a los pesos de atención asignados por la consulta.
- 8d24e785: El rótulo inglés dice «Score Ratio», pero la pregunta y la respuesta calculan la razón entre pesos después de aplicar la función softmax. El rótulo español identifica esa magnitud.
- 0f5d90b3: El original afirma que la matriz jacobiana nunca se anula. La varianza unitaria se deduce bajo los supuestos de inicialización de la sección. El factor de escala evita que el mero aumento de la anchura provoque la saturación, aunque los pesos pueden concentrarse durante el entrenamiento y la matriz jacobiana puede acercarse a cero.
- 4c759120 y 21bc5566. En el ejemplo, las letras de `"translation"` determinan las claves. La aleatoriedad de los embeddings se refleja en las puntuaciones que obtiene la consulta sin coincidencia.
