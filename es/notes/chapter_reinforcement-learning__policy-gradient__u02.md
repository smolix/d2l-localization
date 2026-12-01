# Notes on chapter_reinforcement-learning/policy-gradient.md#u02 (codex gpt-6.2-astra (low))

42eabb80: «Puntuación esperada» traduce el score de evaluación del prompt. En 47445218, 80aadcfb, e34f39a5 y e6c17e94, «score» designa el gradiente de una log-probabilidad respecto a los parámetros de la política. Una comprobación que exija la misma traducción en esos bloques confunde dos sentidos.
4237cb5f y 80aadcfb: El factor $0.66$ describe la raíz del error cuadrático medio de las estimaciones individuales, expresada respecto a la norma del gradiente. El error de una realización concreta puede diferir de ese valor.
10013f4a: «Celda» designa el bloque de código del cuaderno y «casilla» designa una posición de la cuadrícula. Una comprobación que exija una sola traducción de «cell» en este bloque confunde dos sentidos.
f8eaf0dd: El retorno del episodio pondera el score de cada acción. La expresión «aporta señal a muchas más acciones» conserva la idea de atribución del original sin sugerir que la recompensa se divide por el número de acciones.
90526c54: La pérdida sustituta es el opuesto de la expresión que se maximiza. Para obtener la estimación de ascenso se invierte el signo de su gradiente.
a1a57a15: El valor 0.66 está redondeado a dos decimales. Se conserva literalmente la igualdad dentro de la fórmula protegida.
deaa8662: El título inglés indica ascenso sobre la pérdida sustituta. `policy_step` minimiza esa pérdida, definida como el opuesto de la expresión que se maximiza.
4ba31ea3: «Attenuates … by $1/3$» admite una lectura ambigua. La comparación indica que queda un tercio de la norma del gradiente y que hace falta multiplicar por nueve el tamaño del lote.
127fa4ff: «Training trajectories» alude a las curvas de retorno durante el entrenamiento que muestra la gráfica. En el resto de la sección, «trayectoria» designa la secuencia de un episodio.
b47186a7: Se usa «casi determinista» porque la política aprendida sigue siendo estocástica y a veces se desvía del camino más corto.
bab91dd8: El primer episodio que llega a la meta puede incluir desvíos. Los seis movimientos corresponden al camino más corto en el que acaba concentrándose la política. El 6 que el original atribuye a las acciones del primer episodio exitoso se conserva únicamente en el recuento de movimientos del camino mínimo.
- e6c17e94. Las recompensas pasadas quedan fijadas por el prefijo de la trayectoria. El estado actual determina la distribución sobre la que se promedia el score.
