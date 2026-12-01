# Notes on chapter_reinforcement-learning/mdp.md#u02 (codex gpt-6.2-astra (low))

64dba2ad, dddc666a, afd6c398, de0edf06: «Cell» designa una casilla de FrozenLake. La entrada «celda» se aplica a los cuadernos.
64dba2ad, 5221e36d: «Edge» y «boundary» aluden al límite de la cuadrícula. Las acepciones de borde en una imagen y de arista en un grafo no se aplican.
1e7e4a89: Se especifica una recompensa positiva constante. Una sucesión de recompensas estrictamente positivas puede tener suma finita si decrece lo bastante rápido.
db6a06ea: Una misma política óptima para todos los estados iniciales sigue siendo óptima si se concentra la distribución en una sola casilla. Optimizar para esa distribución por sí sola puede dejar indeterminadas las acciones en estados que la política nunca visita.
bbce0b99, 1fc8faae, 7337fa79: Se usa «a partir del paso» porque la suma incluye el paso $k$. La cota decrece en proporción a $\gamma^k$. La magnitud de la cola puede fluctuar si las recompensas tienen signos distintos.
1fc8faae, 7846e600, ca2985fa: El espacio ante el signo de porcentaje corresponde a la tipografía española en prosa. Se conserva literalmente el porcentaje dentro de la fórmula. El redondeo hacia arriba en ca2985fa garantiza al menos el porcentaje indicado.
f3d3f4e5: Se distingue la suma descontada del tramo observado del retorno completo. Gymnasium puede activar ambos indicadores en el mismo paso si se alcanza un estado terminal al vencer el plazo.
4f5a818d, 261db889: El valor distinto de cero corresponde al caso ilustrado. El truncamiento por sí solo no determina si el valor de continuar es cero.
5b0f17616: La simulación por muestreo se refiere al procedimiento. En 691410c0, el plural designa las trayectorias que ese procedimiento produce.
7301a3ee: «Horizon Decay» alude al decaimiento del peso de las recompensas con la distancia temporal. Para un factor de descuento fijo, el horizonte efectivo es constante.
cedb66c1: La expresión protegida $\gamma^5 = 0.031$ conserva la igualdad del original. Con $\gamma = 0.5$, el valor exacto es 0.03125.
d83534a9: «Target» es el valor objetivo de la actualización y «Holes» permanece en inglés dentro de la fórmula protegida.
612ed16c: La divergencia se refiere al retorno acumulado con la bonificación positiva. El criterio de recompensa media a largo plazo mencionado en 15606595 admite tareas continuas.
a783043b: La velocidad completa el estado del vehículo. El tiempo restante se incorpora si el límite forma parte de la tarea.
796173b7: El término $-0.270$ es una contribución negativa a la recompensa al retroceder.
e37d0423, 240a7166. La equivalencia con un bandido contextual cuya recompensa inmediata es la puntuación del verificador es exacta para el retorno sin descuento. Si se aplica descuento por token y las respuestas tienen longitudes distintas, la recompensa de la macroacción debe incorporar el descuento correspondiente a cada respuesta.
