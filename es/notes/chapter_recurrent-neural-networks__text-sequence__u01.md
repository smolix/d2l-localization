# Notes on chapter_recurrent-neural-networks/text-sequence.md#u01 (codex gpt-6.2-astra (low))

0726a1b2, b40f45a7: «Entry» designa una entrada del vocabulario. Una coincidencia con el sentido matricial «elemento» sería un falso positivo.
0726a1b2: «Span» es el verbo «abarcar». Una coincidencia con el sustantivo de álgebra lineal «espacio generado» sería un falso positivo.
30f6b85e: `build` es un nombre de método y «returns» significa «devuelve». Las coincidencias con «versión compilada» o con los sentidos financieros y de aprendizaje por refuerzo de «return» serían falsos positivos.
50447afd, 6bfa9556: Las longitudes de UTF-8 que da el original para estos grupos describen casos habituales. Algunos caracteres chinos ocupan cuatro bytes y un emoji puede constar de varios puntos de código.
25194be8: La expresión regular sustituye por un espacio cada grupo de caracteres que no sean letras ASCII. Esto incluye los dígitos y la puntuación ASCII, aunque el original solo menciona quitar caracteres no ASCII.
3bf46470: «Stem» tiene sentido morfológico. Una coincidencia con «etapa inicial» de una arquitectura de red sería un falso positivo. El original menciona una penalización por deletreo, pero el bloque no explica cómo se calcula al asignar las palabras a `<unk>`.
6bfa9556: «Width» se refiere a la longitud de la codificación en bytes. Una coincidencia con la «anchura» de una capa sería un falso positivo.
6c684c8a: El rango indica el orden de aprendizaje de las fusiones. Una coincidencia con «orden» en el sentido de número de ejes de un tensor sería un falso positivo.
- En `765544b8`, el original usa «horizonte efectivo de contexto» para rotular $T$. La cifra citada mide la longitud de la secuencia tokenizada, mientras que el horizonte efectivo de contexto mide hasta dónde aprovecha el contexto el modelo entrenado.
