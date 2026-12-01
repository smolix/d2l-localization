# Notes on chapter_computational-performance/index.md#u01 (codex gpt-6.2-astra (low))

- c6fc2e2b: «returns to» significa volver al ejemplo, de ahí «retomamos». Las acepciones de retorno en aprendizaje por refuerzo y de rendimiento de una inversión no se aplican.
- d3fc9c8f, d4347d14, f13f4db5: «precision» se refiere a la precisión numérica y «ridge» al cruce de los límites del modelo roofline. Las entradas de precisión como métrica de clasificación y de regresión ridge corresponden a otros sentidos.
- c1bba8c6: «kernels» designa rutinas que se ejecutan en la GPU. La entrada «núcleo» del glosario corresponde al sentido convolucional.
- 98072254: «1B» expresa el número de parámetros. «Mil millones de parámetros» conserva la cantidad aunque el dígito 1 no aparezca en la traducción.
- 81da9a50: La fórmula protegida multiplica por $\beta_{\textrm{link}}$. Para que el término represente un tiempo, ese factor debe expresarse en tiempo por byte, como el valor de $0.42\text{ ns/B}$ de c64da95f y c64da95f-2. El rótulo del enlace también da la tasa recíproca en GB/s. Conviene aclarar qué magnitud denota el símbolo.
- 64333825, 64333825-2: El sujeto plural del original deja ambiguo el alcance de las cifras. La traducción explicita que son por tarjeta, como indica la comparación con la RTX 4090 en f13f4db5.
- 044ce76f: «sweep» se refiere a un barrido de la memoria del dispositivo. La entrada «barrido de valores» corresponde a la búsqueda de hiperparámetros.
- c521751c: «$16N$ Adam state» abrevia la memoria del estado de entrenamiento con Adam. El total descrito en 98072254 incluye pesos y gradientes además del estado propio del optimizador.
- 51ab4ecd: «gates» designa criterios de aceptación de la pérdida de validación. La entrada «puerta» corresponde a redes recurrentes.
- aa13136d y 8931d8c6: El rótulo inglés «Host Launch» encabeza mediciones descritas como «single-op dispatch». Se usa «envío» en ambos rótulos para identificar la operación medida.
- `db7377ea`: El aviso sobre «predictions» es un falso positivo. Aquí se estiman tiempos de ejecución a partir de los recuentos de FLOP y bytes. «Estimar los tiempos» recoge el sentido de estimación teórica registrado en el léxico. La entrada «predicción» del glosario se aplica a la salida de un modelo ante una entrada.
