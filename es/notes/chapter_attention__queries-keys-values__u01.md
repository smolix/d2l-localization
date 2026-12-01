# Notes on chapter_attention/queries-keys-values.md#u01 (codex gpt-6.2-astra (low))

- 4ba4e9fd y 884264f4: El original divide una fórmula entre dos bloques y clasifica el segundo como elemento de lista. El guion inicial de 884264f4 es el signo de resta de la fórmula.
- a5e6c63a: Falso positivo del control numérico. El singular «el vecino más cercano» expresa el 1 de «1-nearest-neighbor». La concentración de todo el peso requiere que ese vecino sea único.
- 71d62326: El salto en el punto medio corresponde a la variante que elige la clave más cercana. La traducción explicita esa condición.
- f70c40a8: El rótulo dice «Everywhere», mientras que el cuerpo especifica «almost everywhere». La traducción sigue el cuerpo porque en los saltos la derivada no existe.
- e5d08fee: La fórmula lleva el vector de puntuaciones a un vector de pesos en el símplex. La traducción aclara el alcance de la aplicación.
- 796dea6f: Con un factor de escala finito, las demás claves conservan pesos positivos y la salida queda muy cerca del vértice.
- 37b42a74: Falso positivo del control numérico. «Un salto» conserva el 1 de «1-Hop». La expresión protegida denota el peso de atención.
- 11a552e8: La formulación histórica corresponde a la regresión no paramétrica. El pooling por atención es una forma actual de expresar el método.
- 6654a09a: La equivalencia con el logaritmo del núcleo vale para cualquier núcleo estrictamente positivo. La última igualdad de la fórmula corresponde al núcleo gaussiano.
- 74878e44: La diapositiva omite las condiciones de regularidad que el cuerpo de la sección exige para la convergencia. La traducción las menciona.
- 5bdf5176: La resta calcula diferencias con signo. El título español identifica la matriz por el contenido de sus elementos.
- 95e1c9f2: Falso positivo del glosario. «Flatten» expresa que los pesos tienden al mismo valor. «Aplanar» corresponde al cambio de forma de un array o tensor.
- be3c1440 y 0de8192f: En la ecuación, la temperatura inversa es $1/\sigma^2$, el inverso del cuadrado del ancho de banda.
- b5341294: La divergencia hacia infinito de la fórmula corresponde a diferencias positivas. El límite one-hot requiere una única clave con puntuación máxima.
- 7f9e7b88: El ejemplo entre paréntesis reduce el ancho de banda y por tanto ilustra el cambio en sentido contrario al límite del rótulo.
- cb736376: Si varias claves empatan en distancia mínima, el peso límite se reparte entre ellas. El límite one-hot y la varianza de una sola observación requieren una única clave más cercana.
- b5e43445: La concentración de los pesos depende de las diferencias entre puntuaciones. Sumar la misma constante a todas conserva los pesos.
- 14809aef: El límite one-hot requiere un máximo único. Si varias claves comparten la puntuación máxima, el peso límite se reparte entre ellas.
