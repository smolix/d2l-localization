# Notes on chapter_attention/windowed-linear-attention.md#u01 (codex gpt-6.2-astra (low))

- 715e1249: La recurrencia mantiene la matriz de memoria asociativa y el vector normalizador. Se usa «incluye una matriz» para que la descripción concuerde con el estado de dos componentes. La cota de memoria se atribuye a la evaluación recurrente.
- b56ce3a6 y f301ba9f: Los 16 KiB del original son un redondeo. Los 4160 elementos en float32 ocupan 16.25 KiB por cabeza de atención, como indica 818751a9.
- 7f2398c8: La condición exacta para recuperar un valor sin interferencia se refiere a la ortogonalidad entre la consulta y las demás claves transformadas. El original describe la separación aproximada mediante la ortogonalidad entre claves.
- d4398c65 y da78c2d3: La convergencia de softmax a un vector one-hot presupone una puntuación máxima única. La cancelación asintótica del factor de escala con elu+1 requiere que el término dominante del denominador sea distinto de cero.
- e6db1d18: La fórmula muestra el resultado de la consulta, pues multiplica la consulta por la matriz de estado. La traducción distingue la matriz almacenada de la operación de consultarla.
- 5f253d61: Falso positivo del verificador para `1`. «1-hop» se expresa como «de un solo salto». «Every 6th layer» se expresa como «cada seis capas».
- 56da99b6: Se conserva la notación «32K» del original. En esta diapositiva corresponde al máximo medido de 32 768 tokens.
- da78c2d3: Falso positivo del verificador para `1`. «1-hot» se escribe «one-hot» según el léxico.
- 611485e1: Falso positivo del verificador para `1`. «1-hop» se expresa como «en un solo salto». «Recall» designa aquí la recuperación de un valor almacenado.
- bc4d5998: Se explicita que el bloque vecino a la izquierda existe a partir de la segunda fila de bloques. El recuento total del original se conserva.
- 356a13ac: La pregunta pide el primer tamaño de caché que supera la memoria ocupada por el estado. La igualdad exigiría 2080.5 tokens. A 2081 tokens la caché ya ocupa más memoria, por lo que se conserva «supera» en la respuesta.
- bd018e26: Falso positivo del verificador para `1`. «1-hop» se expresa como «en un solo salto». El numeral de la proporción de capas se conserva en `$1$`.
- 6f238f9d: El adjetivo «densa» se intercala en el término del glosario «multiplicación de matrices» porque califica la operación. La búsqueda literal puede seguir marcando el término como ausente.
d9617a11: La visita de bloques corresponde al kernel de FlashAttention. La conservación de las claves y los valores corresponde a la atención completa durante la generación. El inglés atribuye ambas operaciones a FlashAttention.
9aa817bd: El 17 % del ejemplo de Gemma 3 corresponde aproximadamente al extremo de 128K tokens. La fracción depende de la longitud de la secuencia, según la fórmula de ac07ac06.
dacbd070 y 31cbd9c5: La cancelación exacta se cumple para los pesos normalizados sin la constante de estabilización. Si se conserva la constante aditiva de la fórmula anterior, multiplicar la consulta cambia el denominador normalizado y la invariancia deja de ser exacta.
