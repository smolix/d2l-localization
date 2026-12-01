# Notes on chapter_recurrent-neural-networks/rnn.md#u03 (codex gpt-6.2-astra (low))

- d85ce0df: El original atribuye el bucle indefinido a volver a una frase reciente. La repetición queda garantizada cuando coinciden exactamente el estado oculto y el token de entrada, como se precisa en la traducción.
- db30b25a: Falso positivo de glosario. «Transposes» es un verbo. «Intercambia los ejes de lote y tiempo» expresa la operación concreta y «transpuesta» es el sustantivo que designa su resultado.
- f74cda98: Falso positivo de glosario. «The model's prediction» se refiere a la distribución predictiva de la que se extrae el token. «La distribución que predijo el modelo» conserva ese sentido.
- 03c85530: Falso positivo numérico. En el original, las comas de 1,024 y 2,048 separan millares. El estilo español prescribe 1024 y 2048 para números de cuatro cifras. También se conserva 4,096 como 4096.
- ed338989: La cercanía entre dos estados no garantiza una trayectoria periódica. «Puede entrar en un ciclo» conserva el fenómeno descrito sin presentar la mera cercanía como condición suficiente. La repetición exacta del estado y del token de entrada sí garantiza el ciclo con decodificación voraz determinista.
- 201bf774: El ahorro de $2.75$ bits se obtiene al restar los dos totales del ejemplo. La desigualdad del original establece la cota general de $1$ bit adicional por token respecto al mejor modelo para ese token.
- `3a785703` y `d2353111` atribuyen a la proyección de salida el 89 % y el 59 % de los parámetros del modelo de referencia, respectivamente. Cada bloque conserva la cifra de su original. Conviene comprobar si el 89 % suma la tabla de embeddings y la proyección de salida.
- En `3b35e499`, «sorpresa media por token» explicita que el logaritmo de la perplejidad se calcula sobre el conjunto de tokens evaluados.
- `ed338989` usa la misma condición que `d85ce0df` para garantizar un ciclo determinista. La diapositiva inglesa habla de volver a un estado cercano.
