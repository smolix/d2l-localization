# Notes on chapter_attention/attention-scoring.md#u01 (codex gpt-6.2-astra (low))

- 765f696d: «Zeroed out before normalization» comprime dos pasos. Las puntuaciones de los pares excluidos se enmascaran antes de la normalización y los pesos que resultan son cero.
- e084fc70: La ecuación multiplica el cuadrado de la distancia por −1/2. «Término negativo proporcional al cuadrado de la distancia» recoge ese factor.
- 72db801b: El código promedia el peso máximo por consulta y la norma de Frobenius de la matriz jacobiana. La traducción explicita qué estadísticas se reportan.
- be5ae169: El título precisa que la desviación estándar de los productos escalares es la magnitud que crece como √d.
- 8cae2414: Se explicita la hipótesis de media cero del texto principal. La independencia y la varianza unitaria por sí solas no bastan para deducir ambas igualdades.
- 525a8730: Falso positivo del glosario para «Trace». Aquí el rótulo anuncia el cálculo paso a paso de un ejemplo resuelto. La entrada «traza» corresponde a la suma de los elementos de la diagonal de una matriz.
- 06c69923: Se antepone la anchura para indicar que el experimento se repite en cada dimensión. Por ello cambia el orden de las expresiones matemáticas.
- fd6ad26a: «Becoming nearly one-hot» se refiere al vector de pesos. La entropía es la magnitud que disminuye.
- 8cc88e4e: La afirmación de que el valor finito mínimo siempre lleva a cero las exponenciales excluidas requiere una diferencia suficiente entre ese valor y el máximo de la fila. Si una puntuación válida también toma el valor mínimo, la resta del máximo puede dejar una puntuación excluida en cero antes de aplicar la exponencial. La puesta a cero explícita cubre las filas sin claves válidas.
- 79bcc1ee, 765f696d, 823659a1 y 1c74b1e4. DECISIONES. «Par consulta-clave» designa el par que recibe una puntuación. «Par clave-valor» identifica el registro que asocia una clave con su valor (5b1b13f5).
- a2344bb8 y 0fcbacf4. Las cifras de claves se obtienen al exponenciar la entropía. Se explicita el reparto uniforme equivalente porque la página anterior usa «número efectivo de claves» para la magnitud que interviene en la varianza del estimador.
- 665ea0f3. El rótulo inglés dice «temperature». El factor multiplica las puntuaciones, por lo que corresponde a la temperatura inversa, como indica f42d7a71.
- bd314f0b y c273622f. El desvanecimiento del gradiente se describe por fila. La propagación de NaN entre tokens en una GEMM depende de que la operación combine posiciones.
