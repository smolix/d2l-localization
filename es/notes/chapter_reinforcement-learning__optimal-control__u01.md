# Notes on chapter_reinforcement-learning/optimal-control.md#u01 (codex gpt-6.2-astra (low))

- 2d9364b2: El símbolo de la matriz precede a sus dimensiones en español. Una alerta por el cambio de orden de esos dos tokens matemáticos sería un falso positivo.
- 984fbcb8: En horizonte finito, la ganancia también depende del horizonte y del costo terminal. La traducción explicita que ambos se consideran fijos.
- f5827be8: La traza indicada es el término adicional que aporta el ruido en ese paso. En el costo restante se acumulan los términos de los pasos futuros, como muestra el ejercicio citado.
- deb10f65: El radio espectral determina la tasa asintótica y puede diferir del factor de reducción de la norma en un paso concreto. El segundo vector contiene ganancias que producen aceleraciones suaves. El código aproxima las ganancias estacionarias con un horizonte de 100 pasos.
- 1453b7fd: «Se mueve en una dimensión» conserva el sentido de «1D». Una alerta por el dígito sería un falso positivo. El estado del vehículo tiene dos componentes.
- 20e15f8f: El paréntesis inglés identifica la matriz límite con la ecuación de Riccati. La traducción indica que la matriz es la solución de esa ecuación.
- 338b2db6: El original dice «posición inicial», pero el vector incluye posición y velocidad. Por eso se traduce como «estado inicial».
- 5981ea43: El péndulo tiene un actuador para un grado de libertad. La diapositiva compara el límite del par motor con el máximo del par gravitatorio, por lo que «underactuation» se traduce aquí como limitación del par.
- 347d6790: La diapositiva atribuye la puntuación de referencia a acciones aleatorias. El cuerpo de la página presenta puntuaciones parecidas para el péndulo sin control. Se conserva el protocolo que indica cada bloque.
- 550f9f3d: Las matrices jacobianas se obtienen con las derivadas exactas en el equilibrio. La aproximación a la dinámica no lineal es exacta a primer orden.
- 25f0563b: La formulación sobre una fila por estado se refiere a los ejemplos tabulares de las secciones anteriores. El capítulo también presenta el ajuste fino supervisado como clonación de comportamiento.
