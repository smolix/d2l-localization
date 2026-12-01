# Notes on chapter_recurrent-neural-networks/rnn.md#u01 (codex gpt-6.2-astra (low))

- fbe99ae0: La ecuación muestra que la suma de los dos productos matriciales equivale a un solo producto. La traducción explicita la suma que el texto inglés deja implícita.
- 6b010e92: Se usa «parámetros» para el conjunto compartido, que incluye las matrices de pesos y el sesgo $\mathbf{b}_{\textrm{h}}$.
- 4cdc5a39: La alerta de glosario sobre «trace» es un falso positivo. El título se refiere a la respuesta temporal a un impulso escalar. Las tres igualdades de la diapositiva presentan valores redondeados y se conservan tal como aparecen en la fuente.
- 9f36cd84: La alerta de glosario sobre «batch» es un falso positivo. Aquí funciona como verbo y «agrupan» expresa que las proyecciones se calculan juntas en una sola operación GEMM.
- 3843e6a1: «Falla en alguna secuencia» explicita el alcance de la afirmación. Dos secuencias pueden compartir los mismos últimos $m$ bits y tener paridades opuestas, de modo que un modelo de ventana fija debe fallar en al menos una de ellas.
- 7b93c8b3: El costo $O(1)$ de la consulta se entiende respecto al tamaño del vocabulario. El número de valores extraídos depende del tamaño del lote y de la anchura del embedding.
- 6698858e y 7e7dfc01: En el recuento de parámetros, el signo más agrupa una matriz de pesos y su vector de sesgo. Las expresiones matemáticas se conservan tal como aparecen en la fuente.
- 429d7ff0: Se explicita que el uso constante de memoria por paso se refiere a la inferencia, como indica la diapositiva correspondiente. Durante el entrenamiento, la retropropagación puede requerir conservar activaciones de pasos anteriores.
- 7d5acca7: Se explicita que la pérdida de entropía cruzada se promedia por token en la ventana, ya que esa media es el logaritmo de la perplejidad.
- El título «Verifying Concise RNNLM Training & Perplexity» aparece en el listado del capítulo sin un ancla editable en esta unidad. La forma acordada es «Verificación del entrenamiento y la perplejidad del RNNLM en su implementación concisa».
