# Notes on chapter_reinforcement-learning/baselines.md#u04 (codex gpt-6.2-astra (low))

ca4c1c48, c1989873, 3da7fceb y 6bc444ef: «score» sigue la decisión para el gradiente de la log-probabilidad. Aplicar aquí la entrada «puntuación», que corresponde al sentido de valoración, daría un falso positivo.
ca4c1c48, 3da7fceb y ad2110f7: «retorno» designa la recompensa acumulada en aprendizaje por refuerzo. La entrada «rendimiento» del léxico corresponde al sentido de inversión.
c1989873: «densidad normal estándar» traduce «standard normal density». La entrada «distribución normal estándar» nombra la distribución asociada.
078414eb: «cuente» traduce el verbo «count». La entrada «recuento» se aplica al sustantivo que designa una cantidad observada.
c3fb6458: El apartado 3 del original pide cinco variantes de `shared`, pero el código incluye seis. Se conserva «cinco» porque el ejercicio no identifica qué variante se excluiría.
ad2110f7: La ecuación referenciada incluye el factor de descuento exterior. La introducción y los apartados 1 y 2 se refieren al estimador que lo omite, como muestran la expresión con el recuento de visitas y la comparación con la fila de recompensa futura acumulada.
ad2110f7: En el apartado 3, si la covarianza es negativa, su signo por sí solo no determina el efecto de omitir las recompensas pasadas. La desigualdad del ejercicio también depende de su magnitud y de la varianza del término omitido.
ad2110f7: «Casillas» designa posiciones del tablero de FrozenLake. La entrada «celda» se aplica a bloques de un cuaderno.
En `baselines.md`, el título de la diapositiva de cierre figura sin ancla propia en el material suministrado. La forma editorial es «Resumen: reducción de varianza en la estimación del gradiente de política».
Los rótulos «Comparación de cinco estimadores» y «Comparación de seis estimadores con una política fija» reproducen los recuentos del inglés. La tabla de la comparación no figura en el material suministrado, así que queda por verificar qué estimadores incluye cada protocolo.
