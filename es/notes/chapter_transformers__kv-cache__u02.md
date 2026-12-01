# Notes on chapter_transformers/kv-cache.md#u02 (codex gpt-6.2-astra (low))

aee8b43c: «memory capacity» se interpreta como el número de secuencias que caben en una memoria dada, que sí depende del tamaño de la caché por secuencia.
d61a3099: Falso positivo del glosario para «pooling». Aquí «head pooling» designa las dos opciones de `pool_heads`: promediar las proyecciones de cada grupo o conservar las de la primera cabeza. La entrada «pooling» se refiere a la operación sobre regiones locales.
8a3f1ad0: Falso positivo del glosario para «pooling». «Head pooling» alude a la conversión por grupos de cabezas y «mean-pooled» al caso que promedia sus proyecciones. El intervalo de 1.34 a 1.35 y el 90 % conservan los valores del original con la tipografía española.
b25809ca: «Intercept» se usa como verbo. La entrada «intercepto» corresponde a la constante aditiva de un modelo. El tramo indicado incluye el último token como objetivo. El código usa los logits de las posiciones 512 a 1022 para predecir los tokens de las posiciones 513 a 1023.
4138db14: El original denomina PCA/SVD al ajuste. El código aplica la SVD directamente a las filas concatenadas, sin centrarlas.
5e43661f: «of 768» se conserva en inglés porque cita la salida del programa. Las $2d$ cantidades son componentes del vector concatenado de claves y valores.
9cb64c07: Se precisa la afirmación del original sobre la visibilidad causal. Solo la posición 0 es visible para todas las consultas. La primera consulta causal carece de acceso a la posición 1 y a las posteriores.
9c3e11f6: Las expresiones matemáticas de esta diapositiva conservan «nats» tal como aparece en el original. El experimento correspondiente en 8a3f1ad0 expresa la pérdida en nats por byte.
34afe91d: Se usa «kibibytes» para concordar con la unidad binaria de la respuesta en e81fb346, que da el resultado en KiB por token.
f4776996: «window $w + s$ sinks» abrevia el total de tokens de la caché. La traducción explicita que ese total incluye la ventana y los sumideros.
- 34edc0b3 recupera el título inglés The Time Machine para identificar el mismo pasaje evaluado en la página de GPT.
- 4138db14 conserva PCA y SVD, y explicita que el código aplica la SVD a las filas sin centrarlas.
- f8b4fed1 y 835ccf30 vinculan el resultado con la perplejidad de referencia. Con los sumideros se obtienen 47 o 43 frente a 36 con el contexto completo.
