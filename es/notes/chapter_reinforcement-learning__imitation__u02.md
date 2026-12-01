# Notes on chapter_reinforcement-learning/imitation.md#u02 (codex gpt-6.2-astra (low))

- 3fbc8f76: «Kernel» designa el núcleo de transición del MDP. Una coincidencia con la entrada de núcleos convolucionales sería un falso positivo de sentido.
- 7c9ff1fd: «1,000» se escribe «1000» según la regla española para números de cuatro cifras. El valor se conserva.
- 7c9ff1fd, d28756ab, 3b9b41e8: El registro de la página da dos formas para «calm ice». Se adopta «hielo sin deslizamientos», coherente con las referencias al lago y a FrozenLake en este tramo.
- 4f23af7c, 8e9c777e: La máscara `off_path` excluye la meta y los agujeros. La traducción explicita que el código convierte en absorbentes las casillas no terminales fuera del camino.
- fcb2ad1a: La probabilidad del primer desacuerdo es igual a la cantidad usada en la cota en el primer paso. La desigualdad estricta se aplica a partir del segundo en el experimento.
- 3c8ae140: La afirmación sobre los agujeros 5 y 12 describe las acciones equivocadas que se toman desde el camino del experto. Fuera del camino también se puede caer en otros agujeros.
- a70a6879: El código mide la proporción de conjuntos cuyo clon queda por debajo de la mitad de la tasa de éxito del experto. Los cero fallos observados con diez episodios no prueban cobertura completa ni una tasa de fallo nula en la población.
- 4d30d636: «Scaling» describe cómo crece la pérdida de retorno con el horizonte. Una coincidencia con las entradas de cambio de escala de características o aumento de la anchura sería un falso positivo de sentido.
- 92243490: «Returns to the path» usa el verbo «volver». Una alerta que exija «retorno» para ese verbo sería un falso positivo. El factor de reducción de 27 está redondeado.
- 73de3916: «Up/right» no asigna con claridad cada dirección a su casilla de origen. En FrozenLake se llega a la casilla 10 hacia la derecha desde la 9 y hacia arriba desde la 14.
- 0b819fe4: Aquí «drift» describe desplazamientos al azar con una política uniforme. Las entradas para la deriva sistemática y la desviación de parámetros corresponden a otros sentidos.
- 8e9c777e, dbde9acd: Los 10.4 puntos cuantifican todos los fallos posteriores a la salida del camino. Etiquetar esas casillas con la misma tasa de error recupera unos 7.5 puntos, que son los que el texto atribuye al cambio de distribución.
- 7c9ff1fd, 4f23af7c, d28756ab, 3c8ae140, a70a6879, a036ea11, 73de3916, 0b819fe4, 8e9c777e, dbde9acd: «Cell» referido a FrozenLake se traduce como «casilla». La entrada «celda» se aplica a los bloques del cuaderno, como en 92d1bf5b, c837160f, 330cdd33 y en la mención de la celda de código en 4f23af7c.
- 6a6e8950. El inglés atribuye el fallo en general al cambio de distribución. La comparación de las tres distribuciones explica el aumento de la tasa de desacuerdo durante el despliegue. El error de ajuste ya está presente en los estados de las demostraciones.
- d28756ab y a036ea11. El mapa mide la probabilidad de entrar en cada casilla al menos una vez dentro del límite de pasos. La redacción evita confundir esa probabilidad con el recuento de visitas.
