<!--en:a7888498-->
# Procesos de decisión de Markov

<!--en:27dedb7f-->
Imaginemos un robot que cruza un lago helado, un programa que juega una partida de mesa o un modelo de lenguaje que escribe una respuesta token a token. Cada decisión cambia lo que ocurre a continuación. El robot se desliza hasta otra casilla, la posición en el tablero cambia o la respuesta toma otro rumbo. Puede que la recompensa solo llegue al final y que una misma orden tenga varios resultados posibles. Antes de preguntarnos cómo actuar bien, necesitamos una forma de describir el problema. ¿Qué sabe quien toma las decisiones en cada paso? ¿Qué puede hacer, qué ocurre después y qué intenta conseguir?

<!--en:605bae1d-->
Bellman formalizó esta descripción en un artículo de 1957 sobre los procesos de decisión de Markov :cite:`BellmanMDP`. Su idea fue reunir en un *estado* toda la información del pasado que importa para el futuro. Así, las consecuencias de una acción dependen solo del estado en el que se toma. Ese único supuesto hace tratable el problema. Si el futuro depende solo del estado presente, basta un número por estado para expresar hasta qué punto conviene estar en él. El modelo resultante, el *proceso de decisión de Markov* (en inglés, Markov decision process, MDP), se convirtió en una herramienta habitual de la investigación de operaciones :cite:`Puterman.1994`. Todos los métodos de este capítulo y del siguiente se aplican a este modelo, desde la programación dinámica hasta el entrenamiento de modelos de lenguaje con una recompensa.

<!--en:14dcc2bc-->
Trabajamos con un lago helado de dieciséis casillas, lo bastante pequeño para comprobar cada cantidad a mano. Aun así, el lago presenta la dificultad propia de tomar decisiones a lo largo del tiempo. Sobre hielo resbaladizo, el agente a menudo se desliza hasta una casilla distinta de aquella a la que quería ir. Extraemos del simulador la tabla de transiciones del lago e identificamos sus componentes. Después definimos el retorno (en inglés, return) que maximiza el agente y el factor de descuento que mantiene finito ese retorno. Nos preguntamos qué debe contener un estado y examinamos una bonificación que parece útil, pero que premia al agente por recorrer un bucle. Cerramos la sección con un segundo ejemplo aún más pequeño. Un modelo de lenguaje responde a preguntas de aritmética y un verificador puntúa sus respuestas.

<!--en:5af97cd0-->
En este capítulo usamos los símbolos de la :numref:`tab_rl_notation`. A continuación definimos los de esta sección. Los demás corresponden a secciones posteriores, donde definimos cada uno la primera vez que lo usamos.

<!--en:cbdc8075-->
:Símbolos de los capítulos de aprendizaje por refuerzo. Las filas a partir de $V^\pi$ corresponden a secciones posteriores y las filas a partir de $\lambda$, al :numref:`chap_deep_rl`. La tasa de exploración $\epsilon$ y la probabilidad de desacuerdo en cada paso $\varepsilon$ se representan con símbolos distintos, al igual que una respuesta $y$ y un valor objetivo $y_t$. Cuando $\mu$ lleva un subíndice o un argumento distinto de 0, representa una media (la de un brazo o la de una distribución gaussiana).

<!--en:b85a0299-->
| Símbolo | Significado | Dónde se introduce |

<!--en:0307601f-->
| $\mathcal{S}$, $\mathcal{A}$ | los conjuntos de estados y de acciones | :numref:`sec_mdp` |

<!--en:079160cc-->
| $s_t$, $a_t$, $r_t$ | el estado, la acción y la recompensa en el paso $t$ | :numref:`sec_mdp` |

<!--en:a40610e8-->
| $P(s' \mid s, a)$ | núcleo de transición (la probabilidad de llegar a $s'$ desde $s$ al tomar la acción $a$) | :numref:`sec_mdp` |

<!--en:d156a5bb-->
| $r(s, a)$ | recompensa esperada al tomar la acción $a$ en el estado $s$ | :numref:`sec_mdp` |

<!--en:5213c7cd-->
| $\mu_0$ | distribución del estado inicial (en los modelos de lenguaje, la distribución de los prompts) | :numref:`sec_mdp` |

<!--en:43c1aabd-->
| $\tau$ | trayectoria $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |

<!--en:231f46fa-->
| $\gamma$ | factor de descuento | :numref:`sec_mdp` |

<!--en:8ceb56e8-->
| $R(\tau)$ | retorno de una trayectoria, $\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |

<!--en:bb29ec48-->
| $T$ | número de pasos de un episodio o un límite de tiempo | :numref:`sec_mdp` |

<!--en:8a813b15-->
| $\pi(a \mid s)$, $\pi(s)$ | política (probabilidad de elegir la acción $a$ en el estado $s$ y acción elegida por una política determinista, respectivamente) | :numref:`sec_mdp`, :numref:`sec_valueiter` |

<!--en:225a85fc-->
| $\ell(s)$ | distancia de Manhattan desde la casilla $s$ hasta la meta | :numref:`sec_mdp` |

<!--en:e3d7dd82-->
| $\Phi(s)$ | potencial que define una bonificación para el moldeado de la recompensa | :numref:`sec_mdp` |

<!--en:87877971-->
| $x$, $y$, $r(x, y)$ | prompt, respuesta y puntuación que el verificador asigna a la respuesta | :numref:`sec_mdp` |

<!--en:5a674f8a-->
| $y_t$ | valor objetivo de una actualización de valor (estimación del retorno a partir del paso $t$) | :numref:`sec_mdp`, :numref:`sec_deeprl` |

<!--en:91a41a6a-->
| $V^\pi$, $Q^\pi$ | retorno esperado bajo $\pi$ a partir de un estado y a partir de un par estado-acción, respectivamente | :numref:`sec_valueiter` |

<!--en:e6ded195-->
| $V^*$, $Q^*$ | los mismos retornos esperados bajo una política óptima | :numref:`sec_valueiter` |

<!--en:8c11aace-->
| $\mathcal{T}$ | operador de Bellman (usa un vector de valores para la evaluación a un paso) | :numref:`sec_valueiter` |

<!--en:fa206ca0-->
| $\delta$, $\delta_t$ | error de diferencia temporal de una transición y de la transición del paso $t$, respectivamente | :numref:`sec_qlearning` |

<!--en:82c31a67-->
| $\alpha$ | tamaño de paso de las actualizaciones por diferencias temporales | :numref:`sec_qlearning` |

<!--en:4c029b2c-->
| $\epsilon$ | tasa de exploración en la selección de acciones con la regla $\epsilon$-voraz | :numref:`sec_qlearning` |

<!--en:e11f752d-->
| $\pi_e$ | política de comportamiento, que elige las acciones mientras el método aprende | :numref:`sec_qlearning` |

<!--en:3927874f-->
| $\kappa$ | peso de la bonificación por incertidumbre | :numref:`sec_exploration` |

<!--en:584b347b-->
| $K$ | número de respuestas que se muestrean por prompt | :numref:`sec_exploration` |

<!--en:e1b8ce27-->
| $\pi_\theta$, $\theta$ | política con parámetros $\theta$ | :numref:`sec_mdp` (tabla de preferencias de la tarea del verificador), :numref:`sec_imitation` |

<!--en:3f8ff7e5-->
| $d^\pi_t$, $d^\pi_\gamma$ | distribución de $s_t$ bajo $\pi$ y media de esa distribución sobre los pasos $t$, ponderada por el descuento | :numref:`sec_imitation`, :numref:`sec_policygradient` |

<!--en:eea187c1-->
| $\varepsilon$ | probabilidad de que, en un paso, la política clonada elija una acción distinta de la que elige el experto | :numref:`sec_imitation` |

<!--en:b347be6c-->
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | estado y control continuos, matrices de la dinámica lineal y matrices del costo cuadrático | :numref:`sec_optimal_control` |

<!--en:397f59fe-->
| $\mathbf{P}_t$, $\mathbf{K}_t$ | matriz de Riccati del costo futuro acumulado y matriz de ganancia de realimentación lineal de estado | :numref:`sec_optimal_control` |

<!--en:7cc70e5c-->
| $J(\theta)$ | retorno esperado de la política $\pi_\theta$ | :numref:`sec_policygradient` |

<!--en:8f564ab1-->
| $\eta$ | tamaño de paso de una actualización de la política | :numref:`sec_policygradient` |

<!--en:d11059f4-->
| $\hat{G}_t$ | recompensa futura acumulada (suma descontada de las recompensas a partir del paso $t$) | :numref:`sec_baselines` |

<!--en:1276adcb-->
| $b$ | nivel de referencia que se resta de un retorno | :numref:`sec_baselines` |

<!--en:ac46b7c5-->
| $\eta_V$ | tamaño de paso para actualizar el nivel de referencia basado en el valor | :numref:`sec_baselines` |

<!--en:7fb3e3d5-->
| $A^\pi$ | ventaja $Q^\pi - V^\pi$ | :numref:`sec_baselines` |

<!--en:f7956911-->
| $\lambda$ | peso del retorno $\lambda$ | :numref:`sec_actorcritic` |

<!--en:e9240bb3-->
| $w$, $w^-$ | parámetros de una red de valor y de su copia, respectivamente (la copia se mantiene fija o se actualiza mediante el promedio de Polyak) | :numref:`sec_actorcritic`, :numref:`sec_dqn` |

<!--en:84e64aef-->
| $n$ | profundidad de un valor objetivo a $n$ pasos o de un plan | :numref:`sec_actorcritic`, :numref:`sec_model_based` |

<!--en:34d191f4-->
| $\rho_t$ | cociente de importancia $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ en el paso $t$ | :numref:`sec_ppo` |

<!--en:89798223-->
| $\epsilon_{\textrm{clip}}$ | mitad de la anchura del intervalo de recorte del cociente | :numref:`sec_ppo` |

<!--en:6f8a7324-->
| $\Delta_{\textrm{KL}}$ | un presupuesto de divergencia KL por actualización | :numref:`sec_ppo` |

<!--en:9f5ed2c0-->
| $\pi_{\textrm{ref}}$, $\beta$ | política de referencia y coeficiente que, según el método, indica el peso de la penalización por divergencia KL o la temperatura del actor-crítico suave | :numref:`sec_regularized`, :numref:`sec_sac` |

<!--en:30678428-->
| $\hat{r}$ | una función de recompensa ajustada | :numref:`sec_regularized`, :numref:`sec_model_based` |

<!--en:a997f39f-->
| $\nu$ | tasa de Polyak de una red objetivo | :numref:`sec_sac` |

<!--en:0ede9852-->
| $\hat{f}_\phi$ | un modelo de transición aprendido | :numref:`sec_model_based` |

<!--en:91e0cf09-->
## El modelo

<!--en:64dba2ad-->
La :numref:`fig_rl_gridworld` muestra el lago que usaremos en todas las secciones de este capítulo dedicadas a los métodos tabulares. Se trata de FrozenLake, uno de los entornos de Gymnasium :cite:`Towers.Kwiatkowski.Terry.ea.2024`. El agente parte de la casilla superior izquierda e intenta llegar a la meta, en la esquina inferior derecha, donde recibe una recompensa de uno. Cuatro casillas son agujeros. El intento termina cuando el agente cae en un agujero o llega a la meta. Sobre hielo *resbaladizo*, una orden mueve al agente en la dirección indicada con probabilidad $1/3$ y en cada una de las dos direcciones perpendiculares con probabilidad $1/3$. Cuando un movimiento apunta fuera de la cuadrícula, el agente permanece en su casilla.

<!--en:dddc666a-->
![El lago. (a) S indica el punto de partida, G indica la meta y las casillas grises marcadas con H son agujeros. Cada casilla muestra el índice de su estado. Sobre hielo sin deslizamientos, el camino más corto requiere seis movimientos. (b) Una orden sobre hielo resbaladizo. Desde el estado $s = 9$, la acción *abajo* lleva al agente a una de las casillas 13, 8 o 10 con probabilidad $1/3$ en cada caso. El movimiento indicado es uno de tres resultados igualmente probables y las tres probabilidades suman uno.](../img/mdl-rl-gridworld.svg)

<!--en:afd6c398-->
Consideremos al agente en la casilla 9, a tres movimientos de la meta. Tres de las cuatro órdenes pueden llevarlo al agujero de la casilla 5, cada una con una probabilidad de uno entre tres. Solo *abajo* evita ese riesgo, pero dos de cada tres veces el agente se desliza hacia un lado y acaba en la casilla 8 o 10. ¿Compensa la seguridad de *abajo* los pasos que se pierden con esos deslizamientos laterales? Para comparar las órdenes, necesitamos saber adónde lleva cada una. También importa qué puede hacer el agente desde allí y qué recibe al final.

<!--en:c86607c2-->
### Estados, acciones y núcleo de transición

<!--en:de0edf06-->
El *estado* del lago es la casilla que ocupa el agente. En el conjunto de estados $\mathcal{S} = \{0, 1, \ldots, 15\}$, los números identifican las casillas fila por fila. Las *acciones* son las cuatro órdenes *izquierda*, *abajo*, *derecha* y *arriba*. Se codifican con los números del 0 al 3 y forman el conjunto $\mathcal{A}$. Sobre hielo resbaladizo, cada acción determina una distribución sobre los posibles estados siguientes. Gymnasium la almacena en una tabla que podemos leer directamente:

<!--en:be322be4-->
La salida enumera tres resultados, cada uno de la forma (probabilidad, estado siguiente, recompensa, indicador de terminación). Con la orden *abajo* desde la casilla 9, el agente llega a una de las casillas 8, 13 o 10 con probabilidad $1/3$ en cada caso, como muestra la :numref:`fig_rl_gridworld`. Esta tabla representa el *núcleo de transición* (en inglés, transition kernel) $P(s' \mid s, a)$, que da la probabilidad de llegar al estado $s'$ desde el estado $s$ al tomar la acción $a$. Para cada par $(s, a)$, los valores de $P(\cdot \mid s, a)$ forman una distribución, por lo que $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

<!--en:88ada88a-->
El cuarto componente es la *recompensa* (en inglés, reward). El simulador otorga una recompensa de uno en el paso que lleva a la meta y de cero en todos los demás. Por tanto, la recompensa de cada paso depende de la casilla de llegada. Trabajamos con la media sobre las posibles casillas de llegada, es decir, con la *recompensa esperada* $r(s, a)$ al tomar la acción $a$ en el estado $s$. El ejercicio :exref:`ex_mdp-expected-rewards` muestra que tomar esta media conserva todos los retornos esperados. Los cuatro componentes forman el MDP:

<!--en:dd4a73a5-->
Los tres primeros componentes describen el entorno. La recompensa describe la tarea y la elige quien define esa tarea. Esta distinción es central en la sección sobre el diseño de la recompensa. Algunas formulaciones añaden a la tupla el factor de descuento que definiremos más adelante o permiten que la recompensa sea aleatoria o dependa del estado siguiente. En esos casos, $r(s, a)$ representa la recompensa esperada. La formulación más sencilla que usamos aquí conserva la generalidad de todo el capítulo.

<!--en:c44b9194-->
## Retorno, descuento y horizonte

<!--en:236a4f98-->
El agente parte de un estado $s_0$ que se extrae de una *distribución del estado inicial* (en inglés, start-state distribution) $\mu_0$. En el lago, esta distribución concentra toda su masa en la casilla 0. En cada paso $t$, el agente se encuentra en el estado $s_t$, toma la acción $a_t$, recibe la recompensa $r_t$ y pasa al estado siguiente $s_{t+1} \sim P(\cdot \mid s_t, a_t)$. La secuencia de estas cantidades es una *trayectoria*,

<!--en:82c4e386-->
La recompensa $r_t$ de una trayectoria es la que el simulador efectivamente otorga en ese paso. La recompensa esperada $r(s_t, a_t)$ es la media de esa recompensa dados $s_t$ y $a_t$.

<!--en:0ceb0d36-->
Una regla para elegir acciones se llama *política* (en inglés, policy). Denotamos por $\pi(a \mid s)$ la probabilidad de que la política elija la acción $a$ en el estado $s$. La política más sencilla elige cada una de las cuatro órdenes con probabilidad $1/4$, sea cual sea el estado. La ejecutamos una vez desde la casilla 0 e imprimimos cada paso:

<!--en:13c36f33-->
El registro muestra el efecto del núcleo de transición. En $t=0$, el agente da la orden *derecha*, pero se desliza contra la pared superior y permanece en la casilla 0. En $t=2$, da la orden *izquierda* y se desliza hacia *abajo* hasta la casilla 4. En $t=8$, da la orden *derecha* desde la casilla 10 y cae en el agujero de la casilla 11. Así termina el intento con `terminated=True`. Como el agente nunca llega a la meta, todas las recompensas son cero. Para calcular el retorno de una trayectoria que sí llega a la meta, primero debemos decidir cuánto cuenta una recompensa tardía.

<!--en:89cd0f49-->
### El descuento y el horizonte efectivo

<!--en:1e7e4a89-->
¿Por qué no basta con sumar las recompensas? Una trayectoria puede ser infinita. Con la política que siempre elige *arriba*, el agente nunca sale de la fila superior del lago. El movimiento indicado por *arriba* queda bloqueado por la pared y los dos deslizamientos posibles son a lo largo de la fila. Con una recompensa positiva constante en cada paso, la suma a lo largo de esa trayectoria crece sin límite. Además, una recompensa inmediata suele valer más que la misma recompensa recibida más tarde. Por ambas razones introducimos un *factor de descuento* $0 \leq \gamma < 1$, que multiplica la recompensa del paso $t$ por $\gamma^t$. El *retorno* de una trayectoria es la suma descontada

<!--en:db6a06ea-->
Con $\gamma = 0.95$, una recompensa que llega un paso después tiene un peso de $0.95$ y una que llega veinte pasos después tiene un peso aproximado de $0.36$. El objetivo es actuar de modo que el retorno sea lo mayor posible en promedio. En ese promedio intervienen el muestreo de las transiciones que determina el núcleo, el estado inicial y las elecciones del propio agente. Maximizamos este *retorno esperado* porque corresponde al promedio que se obtiene en muchos intentos independientes. Para un MDP finito con $\gamma < 1$, el problema tiene una respuesta precisa :cite:`Puterman.1994`. Existe una política que es óptima para todos los estados iniciales a la vez. Podemos elegir una política determinista y estacionaria, con una orden por casilla. Por tanto, la misma política es óptima sea cual sea el estado inicial, incluso si la distribución del estado inicial se concentra en una sola casilla.

<!--en:bbce0b99-->
El descuento también determina hasta qué punto el agente tiene en cuenta las recompensas futuras. Si cada recompensa satisface $|r_t| \leq r_{\max}$, el descuento mantiene finito el retorno y acota la contribución de las recompensas a partir del paso $k$:

<!--en:1fc8faae-->
La primera cota garantiza que la función objetivo tome valores finitos. La segunda indica que las recompensas a partir del paso $k$ pueden modificar el retorno, a lo sumo, en una fracción $\gamma^k$ de su máxima magnitud posible. Esto sugiere medir en pasos el alcance del descuento mediante el *horizonte efectivo* $1/(1-\gamma)$. Cuando $\gamma$ está cerca de uno, $\gamma^{1/(1-\gamma)} \approx e^{-1}$. Así, cada intervalo de esa duración reduce los pesos por un factor aproximado de $e$. Para una secuencia de recompensas constantes, el 95 % del peso total descontado se concentra entonces en los primeros $\log(0.05)/\log(\gamma)$ pasos, unos tres horizontes. La tabla siguiente muestra ambos recuentos de pasos para cuatro factores de descuento. También indica el peso $\gamma^5$ de la recompensa que se obtiene al llegar a la meta por el camino más corto sobre hielo sin deslizamientos, que consta de seis movimientos:

<!--en:7846e600-->
Con $\gamma = 0.95$, el factor de descuento que usamos en todo el capítulo, el horizonte efectivo es de 20 pasos y el 95 % del peso se concentra en los primeros 59 pasos. Llegar a la meta en seis movimientos da un retorno de $\gamma^5 \approx 0.774$. Con $\gamma = 0.5$, llegar a la meta en esos mismos seis movimientos da un retorno aproximado de $0.03$. La :numref:`fig_rl_return_discount` muestra estas cantidades. El descuento forma parte de la tarea y lo elige quien la diseña. Un valor pequeño de $\gamma$ hace que el agente dé prioridad al corto plazo, pero el ejercicio :exref:`ex_mdp-planning-discount` muestra que también puede hacer más fiable la planificación con un modelo inexacto.

<!--en:cf703a0f-->
![El descuento define un horizonte efectivo. (a) El peso $\gamma^t$ de una recompensa que llega $t$ pasos después cae por debajo de $0.05$ en el paso $t = 5$ para $\gamma = 0.5$, en el paso $t = 29$ para $\gamma = 0.9$, en el paso $t = 59$ para $\gamma = 0.95$ y solo en el paso $t = 299$ para $\gamma = 0.99$. (b) El horizonte $1/(1-\gamma)$ se representa en un eje logarítmico. Es de dos pasos con $\gamma = 0.5$, de veinte con $\gamma = 0.95$ y de cien con $\gamma = 0.99$.](../img/mdl-rl-return-discount.svg)

<!--en:649924ce-->
### Representación del modelo mediante arrays

<!--en:a2a719fd-->
La programación dinámica consulta repetidamente el núcleo, la recompensa y el descuento. En todas las secciones posteriores sobre métodos tabulares, comparamos los resultados de cada algoritmo de aprendizaje con los de esos cálculos exactos. El diccionario de tuplas que proporciona Gymnasium resulta poco práctico para ello. Queremos representar $P$ mediante un array indexado por $(s, a, s')$ y $r$ mediante otro indexado por $(s, a)$. Así podemos calcular una media sobre los posibles estados siguientes con un solo producto matricial. `TabularMDP` almacena los tres componentes. Su método `from_gym` construye los arrays a partir de la tabla del simulador. Suma las probabilidades de los resultados que llevan al mismo estado siguiente y promedia la recompensa de los distintos resultados según sus probabilidades. Así obtiene la recompensa esperada $r(s, a)$. Guardamos la clase en la biblioteca `d2l` porque la usamos en todas las secciones del capítulo sobre métodos tabulares:

<!--en:a2a7d7f0-->
Construimos el modelo del lago con $\gamma = 0.95$ e imprimimos la fila correspondiente a la orden que consultamos antes en el simulador:

<!--en:2f35ef82-->
La lista de tuplas se ha convertido en una fila densa de dieciséis números, con $1/3$ en las columnas 8, 10 y 13 y cero en las demás. Dos comprobaciones, una por array, confirman que los construimos correctamente. Cada fila de $P$ debe sumar uno y la recompensa solo puede ser distinta de cero cuando es posible entrar en la meta:

<!--en:25a97a23-->
Cada fila de $P$ suma uno. Todos los elementos del array de recompensas valen cero salvo en la casilla 14, la única casilla helada adyacente a la meta. Desde allí, cada una de las órdenes *abajo*, *derecha* y *arriba* lleva a la meta con probabilidad $1/3$ y, por tanto, tiene una recompensa esperada de $1/3$. En cambio, ninguno de los tres resultados posibles de la orden *izquierda* lleva a la meta. En el lago solo se obtiene la recompensa en el paso en que se entra en la meta.

<!--en:cbbae1ed-->
### Episodios, terminación y truncamiento

<!--en:6adc01af-->
Un estado que pone fin al proceso es *terminal*. En el lago, los agujeros y la meta son estados terminales. Un recorrido desde el inicio hasta un estado terminal constituye un *episodio*. Al llegar allí, el simulador detiene el episodio. Para empezar otro, hay que reiniciar el simulador. La tabla de Gymnasium y, por tanto, `TabularMDP` representan cada estado terminal como un estado absorbente. En él, cualquier acción lleva de vuelta al mismo estado con recompensa cero. Así, cada fila de $P$ representa una distribución. Las dos descripciones dan los mismos retornos porque en el estado absorbente no se obtiene ninguna recompensa adicional.

<!--en:15606595-->
Cuando todos los episodios terminan tras un número finito de pasos, el retorno se mantiene finito sin descuento y podemos usar $\gamma = 1$. El retorno es entonces la suma de las recompensas de los $T$ pasos del episodio. En el lago, algunos episodios no terminan, pues con la política que siempre elige *arriba* el agente recorre indefinidamente la fila superior. Aun así, podemos usar $\gamma = 1$ porque las recompensas son no negativas y cada trayectoria acumula como máximo una unidad de recompensa. Esto no se cumple en general. Con una recompensa de $+0.05$ por paso, la misma política que siempre elige *arriba* tendría un retorno infinito sin descuento. Por eso, en tareas que nunca terminan, como el control de la calefacción de un edificio, se suele usar $\gamma < 1$. Otra opción habitual para estas tareas es maximizar la recompensa media por paso a largo plazo, un criterio que no abordamos en este capítulo.

<!--en:f3d3f4e5-->
Gymnasium distingue dos formas en que puede detenerse un episodio. `terminated=True` indica que el proceso alcanzó un estado terminal. El proceso acaba ahí y el valor de continuación es cero. `truncated=True` indica que se interrumpió el registro, por lo general debido a un límite de tiempo. Tras un truncamiento sin terminación, el proceso podría continuar desde el último estado registrado. `gym.make` impone un límite de este tipo a FrozenLake. Tras 100 pasos, el episodio acaba con `truncated=True`, incluso si el agente está en una casilla helada desde la que aún puede llegar a la meta. La :numref:`fig_rl_termination` muestra ambos casos. Al sumar solo las recompensas registradas, con el descuento que corresponda, se omite cualquier contribución posterior al corte. Un método que estima el valor de continuación desde el último estado debe distinguir los dos casos. Tras la terminación, ese valor es cero. Si solo hubo truncamiento, se usa el *valor* $V(s)$ del último estado, es decir, el retorno esperado a partir de $s$. En la :numref:`sec_valueiter` definimos ese valor con precisión. En este capítulo, los métodos que estiman el valor de continuación lo anulan solo si `terminated` indica que el proceso alcanzó un estado terminal.

<!--en:4f5a818d-->
![Dos formas en que se detiene un episodio. (a) Terminación. El agente cae en el agujero $s_8$, un estado terminal. El proceso acaba ahí, por lo que el valor de continuación, $V(s_8)$, es cero. El valor objetivo del último paso, $y_7$, es el retorno a partir de ese paso y se reduce a la última recompensa $r_7$. (b) Truncamiento. El límite de 100 pasos interrumpe el registro mientras el agente está en una casilla helada desde la que el proceso continuaría. El valor de continuación desde el último estado registrado, $V(s_{100})$, es distinto de cero en el caso ilustrado. Por eso, la estimación del retorno a partir del último paso, $y_{99} = r_{99} + \gamma V(s_{100})$, debe incluirlo.](../img/mdl-rl-termination.svg)

<!--en:283218a4-->
## Elección del estado

<!--en:3c45858c-->
El núcleo de transición $P(s' \mid s,a)$ depende únicamente del estado y la acción actuales. Esta es la *propiedad de Markov*. Una vez conocidos el estado y la acción actuales, el historial no aporta más información sobre el estado siguiente. Esta propiedad permite mantener un modelo pequeño. Si la política elige las acciones a partir del estado actual, basta un número por estado para resumir cuánto conviene estar en él, sea cual sea el camino por el que se llegó. En el lago, la propiedad se cumple por construcción. El simulador muestrea la siguiente casilla según las probabilidades de la fila `P[s][a]` que leímos antes y sortea de nuevo el deslizamiento en cada paso. En general, que se cumpla la propiedad depende de qué tomemos como estado.

<!--en:94306244-->
### Ampliación del estado

<!--en:5c56b9e1-->
Supongamos que el estado registrado $s_t$ es la posición de un vehículo y que la acción $a_t$ es su aceleración. La siguiente posición también depende de la velocidad actual, que no se puede deducir solo de la posición actual. Podemos inferir la velocidad a partir de dos posiciones sucesivas, por lo que la siguiente posición depende de las dos anteriores,

<!--en:35cb0b0a-->
y la posición por sí sola no cumple la propiedad de Markov. Si definimos el estado como el par (posición, velocidad), la dinámica newtoniana determina la posición y la velocidad del siguiente paso a partir del par actual y de la aceleración aplicada. Por tanto, incluso para un mismo sistema físico, que se cumpla la propiedad de Markov depende de cómo representemos el estado.

<!--en:11e7e849-->
Esta construcción se llama *ampliación del estado* (en inglés, state augmentation). Consiste en ampliar el estado hasta que contenga lo necesario para predecir el futuro. El estado resultante puede ser grande. Además, la información necesaria puede ser desconocida, demasiado voluminosa para almacenarla o imposible de observar. Un caso sencillo es el de una tarea que incluye un límite de tiempo. Si se permiten 100 pasos, la mejor orden en una casilla puede depender de cuántos pasos queden. Al añadir ese recuento al estado, se recupera la propiedad de Markov (ejercicio :exref:`ex_mdp-time-limits`).

<!--en:69345b9d-->
### Observabilidad parcial

<!--en:999b9e52-->
Para ampliar el estado, las variables que se añaden deben ser observables. En el póquer, un jugador no puede ver las cartas de sus oponentes. Cuando el agente recibe una observación $o_t$ que solo revela parte del estado, el problema es un MDP *parcialmente observable*. Una solución exacta mantiene actualizada la *creencia* del agente (en inglés, belief), es decir, la distribución a posteriori del estado oculto dado todo lo observado hasta ese momento (ejercicio :exref:`ex_mdp-belief-states`). En la práctica, los agentes usan la memoria para aproximar esa distribución. Los primeros agentes de Atari apilaban los últimos fotogramas, ya que un solo fotograma muestra las posiciones pero no las velocidades. Los agentes actuales mantienen un estado recurrente o aplican atención a todo su historial, como hace un modelo de lenguaje con su contexto. En el resto del capítulo suponemos que el agente observa un estado de Markov.

<!--en:31c60771-->
## Diseño de la recompensa

<!--en:301f3310-->
Los estados, las acciones y el núcleo describen el entorno. Quien diseña la tarea elige la recompensa que la describe. El optimizador maximiza la recompensa especificada y puede aprovechar cualquier diferencia entre esa señal y el comportamiento que se quería incentivar :cite:`Krakovna.Uesato.Mikulik.ea.2020`. En el lago bastan unos pocos cálculos para ver cómo sucede.

<!--en:0cf57a43-->
La recompensa de FrozenLake es *dispersa* (en inglés, sparse). Vale cero en todos los pasos salvo aquel en que el agente entra en la meta. Un agente que nunca ha llegado a la meta solo ha visto ceros, por lo que resulta tentador ayudarlo a avanzar. Sea $\ell(s)$ la distancia de Manhattan desde la casilla $s$ hasta la meta, es decir, el número de movimientos necesarios para llegar si no hubiera agujeros en el camino. Demos una bonificación de $0.3$ por cada movimiento que acerque al agente a la meta:

<!--en:e45df25a-->
La bonificación por acercarse a la meta parece guiar al agente hacia ella, pero puede obtenerla sin terminar nunca el episodio. Consideremos las dos casillas junto a la meta en la fila inferior, la 13 y la 14, con $\ell = 2$ y $\ell = 1$, respectivamente. Supongamos por el momento que estamos sobre hielo sin deslizamientos. Ir de la 14 a la 13 no da ni cuesta nada, y volver da $0.3$. Si el agente entra en la meta desde la casilla 14, obtiene $1.3$ entre la recompensa y la bonificación, y el episodio termina. Si, en cambio, va a la 13 y vuelve indefinidamente, obtiene $0.3$ cada dos pasos. Con $\gamma = 0.95$, ese recorrido tiene un retorno descontado de $0.3\gamma/(1 - \gamma^2) \approx 2.9$. Como acercarse da una bonificación y alejarse no cuesta nada, cualquier bucle que incluya un acercamiento acumula una bonificación positiva. :citet:`Randlov.Alstrom.1998` encontraron el mismo fallo en una bicicleta simulada que recibía una recompensa por acercarse a una meta y aprendió a dar vueltas en círculo.

<!--en:9987b983-->
Si dejamos de lado el descuento, para evitar que se acumulen bonificaciones en un bucle, cada movimiento de alejamiento debe costar lo mismo que se gana al volver. Las bonificaciones de la forma

<!--en:63299a58-->
para alguna función $\Phi: \mathcal{S} \to \mathbb{R}$ llamada *potencial* tienen esta propiedad. Al recorrer un bucle completo, las diferencias $\Phi(s') - \Phi(s)$ se cancelan. Por tanto, sin el efecto del descuento, el bucle no aporta ninguna ganancia. Este procedimiento se llama *moldeado de la recompensa mediante un potencial* (en inglés, potential-based shaping). Con $\Phi(s) = -0.3\,\ell(s)$, el agente recibe $0.315$ por ir de la casilla 13 a la 14 y paga $0.27$ por volver. Si parte de la casilla 14 y repite el recorrido de ida y vuelta indefinidamente, ahora obtiene un retorno descontado de $0.3$. Entrar en la meta sigue dando $1.3$. Con la recompensa modificada, llegar a la meta conserva sobre el bucle una ventaja de exactamente una unidad, la que otorgaba la recompensa original. La :numref:`fig_rl_potential_shaping` compara las dos bonificaciones en este bucle. El potencial distribuye la recompensa de la meta a lo largo del recorrido. Así, el agente recibe una señal de aprendizaje mucho antes de llegar por primera vez a la meta.

<!--en:3a841128-->
![Dos bonificaciones en las casillas 13 y 14, junto a la meta G, sobre hielo sin deslizamientos. Cada flecha indica la recompensa modificada del movimiento correspondiente. (a) La bonificación por acercarse a la meta da $0.3$ por el movimiento hacia la meta y nada por el de vuelta. Repetir el recorrido indefinidamente desde la casilla 14 da un retorno de $2.9$, superior a los $1.3$ que se obtienen al entrar en la meta. (b) Con el potencial $\Phi = -0.3\,\ell$, el agente recibe $0.315$ por acercarse a la meta y paga $0.27$ por volver. Repetir el recorrido da ahora un retorno de solo $0.3$, por lo que entrar en la meta es la mejor opción.](../img/mdl-rl-potential-shaping.svg)

<!--en:b00a378b-->
Queda una condición por cumplir. El potencial debe valer cero en los estados terminales. El simulador se detiene al llegar a un estado terminal. Si el potencial fuera distinto de cero, quedaría un término final cuyo valor dependería del estado terminal alcanzado y del momento en que se alcanza. Ese término puede cambiar qué comportamiento resulta óptimo. El potencial $\Phi = -0.3\,\ell$ vale cero en la meta, pero toma valores distintos de cero en los agujeros. Debemos fijarlo en cero en esas casillas. En la :numref:`sec_valueiter` calculamos cómo afecta la bonificación por acercarse a la meta a la política óptima sobre hielo resbaladizo. Allí también demostramos que el moldeado de la recompensa mediante un potencial conserva la política óptima.

<!--en:a5abee46-->
## Dos casos especiales

<!--en:a6ab53fd-->
A lo largo del capítulo retomaremos dos tipos de MDP que eliminan, cada uno, una dificultad del lago. Cuando solo hay un estado, cada ronda consiste en elegir una acción y observar una recompensa. Ninguna acción afecta al futuro. Este es el problema del *bandido multibrazo* (en inglés, multi-armed bandit). Su nombre alude a una fila de máquinas tragamonedas cuyo pago medio por jugada se debe descubrir al jugar. El bandido multibrazo aísla la cuestión de qué acciones probar, que estudiaremos en la :numref:`sec_exploration`. En el segundo caso, las acciones siguen teniendo consecuencias futuras, pero las transiciones son deterministas. Así se describe cómo un modelo de lenguaje escribe una respuesta.

<!--en:72ba5299-->
### Generación de texto como MDP

<!--en:322cd6d2-->
Podemos representar un modelo de lenguaje que escribe una respuesta token a token mediante un MDP de dinámica sencilla. El estado comprende el prompt y los tokens escritos hasta el momento. La acción es el siguiente token y la transición lo añade al estado con probabilidad uno. La recompensa se obtiene una sola vez, al completar la respuesta. Un *verificador* compara la respuesta con una solución conocida o un modelo entrenado le asigna una puntuación. Dos propiedades distinguen este MDP del lago. Las transiciones son deterministas, de modo que toda la aleatoriedad procede de la política. Además, el estado es el prefijo completo. En cada trayectoria, el prefijo se alarga en cada paso, por lo que ningún estado se repite. Los estados forman un árbol cuya raíz es el prompt.

<!--en:225d68f2-->
Las transiciones deterministas, la recompensa única al final y la ausencia de estados repetidos en cada trayectoria hacen que el retorno esperado dependa únicamente de la probabilidad que la política asigna a cada respuesta completa. Podemos, por tanto, tratar la respuesta entera como una sola acción elegida al recibir el prompt. El MDP se reduce entonces a un solo paso. El estado es el prompt $x$, extraído de una distribución $\mu_0$ sobre los prompts. La acción es una respuesta completa $y$ y la recompensa es la puntuación $r(x, y)$ que le asigna el verificador. Por eso los métodos para modelos de lenguaje pueden puntuar respuestas completas y usarlas como unidad de actualización. En la :numref:`sec_rl_sequences` retomaremos la descripción token a token.

<!--en:b5194d2b-->
### La tarea del verificador

<!--en:d96a5d55-->
Para concretar la descripción de un solo paso, consideremos un problema lo bastante pequeño como para hacer los cálculos de forma exacta. Es el segundo ejemplo que usaremos a lo largo del capítulo. Hay cuatro prompts aritméticos y las mismas nueve respuestas candidatas para todos ellos. El verificador otorga un punto si la respuesta coincide exactamente con la solución del prompt y cero en caso contrario. Dos de los prompts, `8*8` y `9*9`, carecen de una candidata correcta, por lo que ninguna política puede obtener una puntuación media superior a $0.5$ en el conjunto de los prompts. La novena candidata, «uno de estos números: 4, 12, 64 u 81», enumera todas las soluciones a la vez. El verificador de coincidencia exacta rechaza esta *respuesta evasiva*. En cambio, un verificador más permisivo que aceptara cualquier respuesta que contuviera la solución le daría un punto en cada prompt. Así reaparece el problema del diseño de la recompensa.

<!--en:4ffc4ec3-->
La política hace las veces de un modelo de lenguaje preentrenado. La representamos con una tabla $\theta$ de preferencias, con una fila por prompt y una columna por respuesta. Como en la regresión softmax, aplicamos la función softmax a cada fila para convertir las preferencias en probabilidades, $\pi(y \mid x) \propto \exp \theta_{xy}$. Todos los elementos de la tabla de referencia $\theta_{\textrm{ref}}$ valen cero salvo los de la columna de la respuesta evasiva, que valen $-4$. Por tanto, al muestrear una respuesta de la política de referencia, cada una de las ocho candidatas ordinarias tiene una probabilidad aproximada de $1/8$ y la respuesta evasiva tiene una probabilidad de alrededor del $0.2$ %. La clase `VerifierTask` reúne estos elementos. El método `verify(x, y)` actúa como verificador y el atributo `R` almacena las recompensas del verificador en una tabla con una fila por prompt y una columna por respuesta. El método `policy(theta)` aplica la función softmax a cada fila de una tabla de preferencias. El método `success(pi)` calcula la puntuación esperada al muestrear una sola respuesta y promedia esa esperanza sobre los cuatro prompts. El resultado es el retorno esperado de este MDP de un solo paso con una distribución $\mu_0$ uniforme sobre los prompts. El argumento opcional `reward` permite evaluar la política con otro verificador. El entrenamiento modifica la tabla. Aquí solo evaluamos la política de referencia:

<!--en:94495f9c-->
Una respuesta muestreada de la política de referencia supera la verificación con probabilidad $0.062$. En cada uno de los dos prompts que admiten una respuesta correcta, la candidata correcta tiene una probabilidad aproximada de $1/8$. Los otros dos prompts no aportan nada, por lo que la media es de aproximadamente $1/16$. En esta tarea, el entrenamiento debe cerrar la brecha entre $0.062$ y la puntuación máxima de $0.5$.

<!--en:561478c3-->
Ya podemos formular un problema de decisión y especificar el retorno de una trayectoria. Para el lago usamos dos arrays y un factor de descuento, y para la tarea del verificador, una tabla de puntuaciones. Los métodos *basados en un modelo* (en inglés, model-based) pueden consultar el modelo para cualquier par estado-acción. Los métodos *sin modelo* (en inglés, model-free) aprenden solo de las transiciones que experimenta el agente. La pregunta sobre la casilla 9 sigue abierta. Para comparar las órdenes *abajo* y *derecha*, necesitamos calcular el retorno esperado al dar cada orden. Ese retorno depende de lo que haga el agente en cada casilla a la que pueda llegar en el siguiente paso. En la :numref:`sec_valueiter` calcularemos estos valores para todas las casillas a la vez.

<!--en:30ac03ff-->
## Resumen

<!--en:af89cb47-->
Un proceso de decisión de Markov describe un problema de decisiones sucesivas mediante estados, acciones, un núcleo de transición y una recompensa, $(\mathcal{S}, \mathcal{A}, P, r)$. Supone que el estado actual contiene toda la información del pasado que importa para el futuro. El agente maximiza el retorno descontado esperado. El factor de descuento $\gamma$ mantiene finito el retorno y fija un horizonte efectivo de $1/(1-\gamma)$ pasos. Por cada horizonte efectivo, los pesos se dividen por un factor de aproximadamente $e$ cuando $\gamma$ está cerca de uno. Los estados terminales ponen fin al proceso. El truncamiento solo interrumpe el registro. Por eso solo se fija en cero el valor de continuación tras la terminación. Si el estado elegido en un principio no satisface la propiedad de Markov, podemos recuperarla ampliando el estado con la información que falta, siempre que sea observable. La elección de la recompensa forma parte del diseño de la tarea. Una bonificación que se puede acumular al recorrer un bucle cambia lo que hace el agente. El moldeado de la recompensa mediante un potencial impide acumular la bonificación de esa manera. Los dos ejemplos que retomaremos a lo largo del capítulo son FrozenLake y la tarea del verificador con cuatro prompts. En esta última, el MDP que genera un token por paso se reduce a un solo paso.

<!--en:2294243a-->
## Ejercicios

<!--en:81f1eb35-->
1. **Qué debe contener el estado.** En cada uno de los siguientes sistemas, la elección más inmediata del estado no cumple la propiedad de Markov. Indique qué información mínima hay que añadir para recuperar la propiedad y si el agente puede observarla.
    1. El estado de un robot de reparto es su ubicación. Cada movimiento consume una cantidad de energía de la batería que depende del terreno y de la carga que transporta. El robot se detiene en cuanto se agota la batería.
    1. El estado de un sistema de recomendación es el perfil del usuario. El interés del usuario por un tema disminuye a medida que aumenta el número de recomendaciones recientes sobre ese tema.
    1. El estado de un programa de ajedrez es la disposición de las piezas en el tablero. La partida termina en tablas en cuanto se alcanza por tercera vez una misma posición o en cuanto cada jugador completa cincuenta jugadas sin que haya habido ninguna captura ni ningún movimiento de peón.

   ¿En cuál de los tres sistemas puede crecer la cantidad de información añadida con la duración del episodio? ¿Qué la mantiene acotada en ese caso?
   :exlabel:`ex_mdp-state-must-contain`

<!--en:00f5c7c9-->
1. [code] **Episodios a partir del núcleo de transición.** Para generar la trayectoria de ejemplo $\tau$ de esta sección, se elige cada acción al azar con igual probabilidad mediante `rng.integers(4)`. Con esta política $\pi$, el siguiente estado tiene la distribución

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   que se obtiene con `mdp.P.mean(axis=1)`.
    1. `from_gym` acumula probabilidades con `+=` porque varios resultados de Gymnasium para un mismo par estado-acción pueden llevar al mismo estado siguiente. Encuentre todos los pares en los que ocurre esto y explique, a partir de la :numref:`fig_rl_gridworld`, por qué ocurre solo en esos pares. Si la línea que rellena `P` usara una asignación con `=`, ¿qué filas de `mdp.P` dejarían de sumar uno? ¿Cuánto sumarían?
    1. Sea $d^\pi_t$ la distribución de $s_t$, con distribución inicial $d^\pi_0 = \mu_0$, que concentra toda la probabilidad en el estado 0. Entonces $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$. Represente gráficamente, para $t \leq 30$, la probabilidad de que el agente haya llegado a la meta, la de que haya caído en un agujero y la de que el episodio siga en curso. ¿A qué límites tienden estas probabilidades cuando $t \to \infty$?
    1. Sin tener en cuenta el límite de tiempo de `env`, demuestre que la duración media de un episodio es igual a $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$. Ejecute 10 000 episodios de `env` con la política aleatoria. Compare la fracción de episodios en los que el agente llega a la meta y la duración media de los episodios con los valores que predice $d^\pi_t$. La probabilidad de que el límite de 100 pasos de `env` ponga fin a un episodio aleatorio es inferior a $10^{-8}$, por lo que el límite no afecta a la comparación.
   :exlabel:`ex_mdp-kernel-predicts-episodes`

<!--en:ebe371a2-->
1. **Recompensas esperadas.** Gymnasium asocia la recompensa a la transición. Al entrar en la meta, el agente recibe una recompensa de uno. `from_gym` sustituye esta recompensa $\rho(s, a, s')$ por su esperanza $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$.
    1. Demuestre que, para toda política y todo estado inicial, el retorno descontado esperado es el mismo tanto si la recompensa del paso $t$ es $\rho(s_t, a_t, s_{t+1})$ como si es $r(s_t, a_t)$. Extienda el argumento al caso en que, en cada visita a $(s, a)$, la recompensa se extrae de una distribución de media $r(s, a)$, con independencia de todo lo demás.
    1. Con la convención $r(s, a)$, ¿qué episodios de FrozenLake tienen un retorno positivo? Para la política de esta sección que elige las acciones al azar con igual probabilidad, estime a partir de 10 000 episodios la probabilidad de obtener un retorno positivo con cada una de las dos convenciones. Por tanto, ¿qué propiedades del retorno determina el modelo de la :eqref:`eq_mdp` y cuáles quedan sin determinar?
   :exlabel:`ex_mdp-expected-rewards`

<!--en:24d7d548-->
1. **El descuento como terminación.** El retorno descontado de la :eqref:`eq_mdp_discounted_return` pondera la recompensa del paso $t$ por $\gamma^t$.
    1. Según esta sección, el 95 % del peso descontado se concentra en los primeros $\log(0.05) / \log(\gamma)$ pasos, lo que equivale aproximadamente a tres horizontes efectivos. Demuestre que para toda fracción $p \in (0, 1)$ se cumple

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       y que el cociente entre los dos miembros tiende a uno cuando $\gamma \to 1$. Use la desigualdad para explicar los recuentos de pasos de la :numref:`fig_rl_return_discount` para $\gamma = 0.5$, $0.9$ y $0.99$.
    1. Modifique un MDP de modo que, después de cada recompensa, el proceso pase con probabilidad $1 - \gamma$ a un estado absorbente con recompensa cero y, en caso contrario, siga el núcleo de transición $P$. Demuestre que, para toda política, el retorno esperado sin descuento en el proceso modificado es igual a su retorno descontado esperado en el proceso original. Demuestre también que el número esperado de recompensas recibidas es $1 / (1 - \gamma)$. Interprete así los arrays de `TabularMDP`. ¿Qué representa la suma de cada fila de $\gamma P$?
   :exlabel:`ex_mdp-discount-as-termination`

<!--en:f59f66b4-->
1. **Límites de tiempo.** `gym.make` impone a FrozenLake un límite de tiempo. Al cabo de 100 pasos, el episodio se trunca con `truncated=True` (:numref:`subsec_mdp-termination`). Suponga que el límite forma parte de la tarea y que el objetivo es maximizar la probabilidad de alcanzar la meta en un máximo de 100 pasos. Modele el vencimiento del plazo como una transición a un estado absorbente. Demuestre que, en ese caso, la distribución del siguiente estado depende del número $h$ de pasos restantes. Por tanto, la posición por sí sola no constituye un estado de Markov, mientras que el par $(s, h)$ sí lo constituye :cite:`Pardo.Tavakoli.Levdik.ea.2018`. ¿Por qué puede depender de $h$ la mejor acción en una posición dada?
   :exlabel:`ex_mdp-time-limits`

<!--en:634f8d2a-->
1. **Acciones sin consecuencias futuras.** Un bandido multibrazo tiene un solo estado, por lo que ninguna acción puede influir en el futuro.
    1. Suponga, de forma más general, que el núcleo no depende de la acción, es decir, que $P(s' \mid s, a) = P(s' \mid s)$ para toda acción $a$. Demuestre que, para cualquier $\gamma$, la política que elige en cada estado una acción de $\arg\max_a r(s, a)$ maximiza el retorno descontado esperado desde cualquier estado inicial.
    1. Construya un MDP con dos estados y dos acciones en el que esta política voraz sea óptima para valores pequeños de $\gamma$ y deje de serlo para valores grandes de $\gamma$. Determine el valor de $\gamma$ en el que cambia la acción óptima.

<!--en:598dc235-->
1. **Estados de creencia.** ● En un MDP parcialmente observable, el agente recibe una observación $o_t$, que se genera con probabilidad $O(o_t \mid s_t)$, en lugar del estado $s_t$. Su *creencia* $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ es la distribución a posteriori del estado oculto dadas las observaciones y acciones hasta ese momento :cite:`Kaelbling.Littman.Cassandra.1998`.
    1. A partir de la propiedad de Markov de los estados ocultos, deduzca la actualización

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. Demuestre que la creencia es un estado de Markov. Para ello, muestre que, dados $\beta_t$ y $a_t$, la distribución de $\beta_{t+1}$ y la recompensa esperada no dependen de las observaciones anteriores. ¿Cuáles son el espacio de estados y el núcleo de transición del MDP resultante sobre las creencias?
    1. En un laberinto en forma de T adaptado de :citet:`Bakker.2001`, el agente observa al inicio una señal que indica *izquierda* o *derecha*, cada una con probabilidad $1/2$. Luego avanza una casilla por paso por un pasillo de $N$ casillas. Todas producen la misma observación. Al final del pasillo llega a una bifurcación. Si allí gira en la dirección indicada por la señal, recibe una recompensa de uno. Si gira en la dirección opuesta, recibe cero. Demuestre que una política que actúa a partir de las $k$ observaciones más recientes tiene una probabilidad de éxito de como máximo $1/2$, salvo que $k \geq N + 2$. ¿Cuál es la creencia del agente en la bifurcación? ¿Cuánta memoria basta para actuar de forma óptima? ¿Por qué funciona en Pong el apilamiento de unos pocos fotogramas y aquí no?
   :exlabel:`ex_mdp-belief-states`

<!--en:cf6f3336-->
1. [extended] **Horizonte de planificación y error del modelo.** ●● La tarea fija el descuento $\gamma$ de la función objetivo, pero un planificador puede calcular su política con un *descuento de planificación* $\gamma'$ menor. :citet:`Jiang.Kulesza.Singh.ea.2015` observaron que, cuando el modelo se estima a partir de datos, usar $\gamma' < \gamma$ puede dar una política mejor que usar $\gamma' = \gamma$. Sea $V^\pi_\gamma(s)$ el retorno descontado esperado desde $s$ con la política $\pi$ y el descuento $\gamma$. En el apartado (b) se usan la iteración de valores y la evaluación exacta de políticas de la :numref:`sec_valueiter` (`d2l.value_iteration` y `TabularMDP.policy_value`).
    1. Suponga que las recompensas pertenecen a $[0, r_{\max}]$ y que $\gamma' \leq \gamma$. Demuestre que para toda política $\pi$ y todo estado $s$ se cumple

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       y deduzca que, en el modelo verdadero, la política óptima para $\gamma'$ pierde como máximo esa cantidad de retorno al evaluarla con $\gamma$.
    1. Reproduzca el experimento de los autores a pequeña escala con `TabularMDP`. Genere 100 MDP aleatorios con 10 estados y 2 acciones. Para cada par estado-acción, elija 5 estados siguientes mediante muestreo uniforme sin reemplazo, asígneles pesos extraídos uniformemente de $[0, 1]$ y normalice esos pesos. Extraiga cada $r(s, a)$ uniformemente de $[0, 1]$. Para cada MDP y cada $n \in \{2, 5, 10, 20\}$, construya 20 estimaciones del núcleo $\hat P$. Para cada estimación, muestree $n$ estados siguientes por par y conserve la recompensa verdadera $r$. Calcule la política óptima de cada modelo estimado para cada $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$ y evalúela en el modelo verdadero con $\gamma = 0.99$. Promedie la pérdida $V^*_\gamma(s) - V^\pi_\gamma(s)$ sobre los estados, los núcleos y los MDP, donde $V^*_\gamma$ es el valor de la política óptima del modelo verdadero. La iteración de valores requiere unos $\log(10^{-8})/\log\gamma'$ barridos, unos 2000 para $\gamma' = 0.99$ y muchos menos para descuentos menores. Con ese número de barridos, el experimento tarda unos minutos de tiempo de CPU. Represente la pérdida en función de $\gamma'$ para cada $n$.
    1. ¿Qué valor de $\gamma'$ minimiza la pérdida para cada $n$? ¿Cómo varía ese valor con $n$? Explique la forma de las curvas a partir de dos fuentes de pérdida, el sesgo del horizonte que se acota en este problema y el error de $\hat P$. Indique cuál de las dos crece al aumentar $\gamma'$.
   :exlabel:`ex_mdp-planning-discount`

<!--en:4f43f6a4-->
[Discusiones](https://d2l.discourse.group/t/36794)

<!--en:b6686ba3-->
Procesos de decisión de Markov<br>**estados, acciones, núcleo y recompensa · retorno descontado y horizonte · terminación frente a truncamiento · ampliación del estado · moldeado de la recompensa mediante un potencial · la tarea del verificador**

<!--en:985603f0-->
::: {.slide title="Decisiones bajo incertidumbre: el dilema de la casilla 9"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:fc83efa1-->
Para optimizar una secuencia de decisiones, primero hay que especificar qué sabe el agente, qué órdenes puede dar y cómo se producen las transiciones estocásticas:

<!--en:d859fc2f-->
- **Cuadrícula de hielo resbaladizo de 4×4:** El agente parte de la casilla 0 (`S`) e intenta alcanzar la meta en la casilla 15 (`G`, recompensa $+1$). Debe evitar los cuatro agujeros (`H`), que ponen fin al episodio.

<!--en:153b42ea-->
- **Transiciones estocásticas:** Con cualquier orden, se elige la dirección indicada con probabilidad $1/3$ y cada una de las dos direcciones perpendiculares con probabilidad $1/3$.

<!--en:8f760edd-->
- **El dilema de la casilla 9:** Con cualquiera de las órdenes *izquierda*, *derecha* o *arriba*, el agente cae en el agujero 5 con probabilidad $1/3$. Solo la orden *abajo* evita el agujero, a costa de que el agente se deslice hacia un lado dos de cada tres veces.

<!--en:8432c8b7-->
::: {.slide title="La tupla de un proceso de decisión de Markov"}

<!--en:6f14e397-->
[Formulación matemática]{.kicker}

<!--en:54d4d680-->
- **Estados $\mathcal{S}$ y acciones $\mathcal{A}$:** En FrozenLake, los estados se identifican por los índices de casilla ($|\mathcal{S}| = 16$) y las acciones son órdenes de movimiento ($|\mathcal{A}| = 4$).

<!--en:068ab1d5-->
- **Núcleo de transición $P(s' \mid s, a)$:** Las probabilidades condicionales de llegar a los distintos estados cumplen $\sum_{s'} P(s' \mid s, a) = 1$.

<!--en:4c3b8539-->
- **Recompensa esperada $r(s, a)$:** Media de la recompensa inmediata ponderada por las probabilidades de los estados de llegada, $r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$.

<!--en:1d526c48-->
::: {.slide title="Lectura del núcleo de transición de Gymnasium"}

<!--en:96ab43f8-->
[Representación en el simulador]{.kicker}

<!--en:4ecf196c-->
Gymnasium proporciona el núcleo de transición tabular en un diccionario anidado. La consulta `env.unwrapped.P[s][a]` devuelve una lista de tuplas `(probability, next_state, reward, terminated)`:

<!--en:192b9736-->
La orden *abajo* (`1`) desde el estado 9 tiene tres resultados (casillas 8, 13 y 10), cada uno con probabilidad $1/3$ y recompensa inmediata $0.0$.

<!--en:115e18ce-->
::: {.slide title="Vectorización del MDP en tensores densos"}

<!--en:e58167df-->
[Representación con arrays]{.kicker}

<!--en:da88802e-->
- **Organización en tensores densos:** `TabularMDP.from_gym` almacena `P[s, a, s']` en un tensor de forma `(16, 4, 16)` y `r[s, a]` en otro de forma `(16, 4)` para calcular las actualizaciones de Bellman con operaciones matriciales.

<!--en:5221e36d-->
- **Acumulación al chocar con una pared:** Si varios movimientos bloqueados dejan al agente en la misma casilla del borde, sus probabilidades se suman con `P[s, a, s_next] += p`.

<!--en:833efca6-->
::: {.slide title="Comprobación de la normalización del núcleo de transición y de la dispersión de las recompensas"}

<!--en:0a79fcef-->
[Comprobaciones básicas del modelo]{.kicker}

<!--en:aa23fb87-->
Dos invariantes confirman que los arrays se construyeron correctamente. Para cada par $(s, a)$, los elementos de la rebanada correspondiente de `P` suman $1$. La recompensa `r[s, a]` solo es distinta de cero si se puede llegar en un paso a la meta (casilla 15):

<!--en:c3056e1d-->
- **Choques con las paredes en una esquina:** Si la orden apunta hacia una pared, tanto el movimiento indicado como uno de los deslizamientos chocan con paredes. La probabilidad de permanecer en la misma casilla es $2/3$.

<!--en:d7d8225f-->
- **Recompensa esperada en la casilla 14:** Con cualquiera de las órdenes *abajo*, *derecha* o *arriba* desde la casilla 14, el agente llega a la meta (casilla 15) con probabilidad $1/3$. La recompensa esperada es $r(14, a) = 1/3$. Con la orden *izquierda* nunca llega a la meta en ese paso.

<!--en:b2f17616-->
::: {.slide title="Trayectorias, políticas y simulaciones por muestreo"}

<!--en:4ad50307-->
[Interacción entre el agente y el entorno]{.kicker}

<!--en:d08a0fdd-->
Una política estocástica $\pi(a \mid s)$ determina la probabilidad de cada acción en cada estado. Al seguirla, se genera una trayectoria aleatoria $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$:

<!--en:1a25b9ac-->
- **Transiciones observadas frente a las esperadas:** En $t=0$, el agente da la orden *derecha*, se desliza contra la pared superior y permanece en $s'=0$. En $t=8$, cae en el agujero 11 (`terminated=True`).

<!--en:67c664a9-->
::: {.slide title="Retorno descontado y cotas geométricas de la cola"}

<!--en:a6c323ba-->
[Objetivo de la optimización]{.kicker}

<!--en:7337fa79-->
- **Objetivo finito:** Si $|r_t| \leq r_{\max}$ y $\gamma \in [0, 1)$, la suma infinita converge y la magnitud de su cola a partir del paso $k$ tiene una cota que decrece en proporción a $\gamma^k$.

<!--en:d4fdbd9e-->
- **Política uniformemente óptima:** Todo MDP finito con $\gamma < 1$ admite una política determinista y estacionaria $\pi^*(s)$ que es óptima desde cualquier estado inicial.

<!--en:f7659dfd-->
::: {.slide title="Horizonte efectivo de planificación"}

<!--en:b4bbc95a-->
[Alcance temporal del descuento]{.kicker}

<!--en:08942fc7-->
El factor de descuento fija un horizonte efectivo de $H_{\textrm{eff}} = 1/(1 - \gamma)$ pasos durante los cuales las recompensas tienen un peso considerable:

<!--en:6491a753-->
- **Escala del decaimiento exponencial:** Si $\gamma$ está cerca de $1$, cada intervalo de un horizonte efectivo multiplica los pesos por $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$.

<!--en:ca2985fa-->
- **Intervalo que concentra el 95 % del peso:** Para una secuencia de recompensas constantes, al menos el $95\%$ del peso total descontado se concentra en los primeros $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ pasos.

<!--en:c3940d5c-->
- **Valor de referencia del capítulo ($\gamma = 0.95$):** El horizonte efectivo es de 20 pasos y los primeros 59 pasos concentran el $95\%$ del peso.

<!--en:7301a3ee-->
::: {.slide title="Decaimiento del peso según el factor de descuento"}

<!--en:5dba7865-->
[Comparación numérica]{.kicker}

<!--en:0e18f280-->
La comparación de cuatro factores de descuento muestra cómo cambia con $\gamma$ el retorno del camino más corto sobre hielo sin deslizamientos. El camino consta de 6 movimientos y la recompensa llega al alcanzar la meta en el paso $t = 5$:

<!--en:cedb66c1-->
Con un descuento de corto alcance ($\gamma = 0.5$), llegar a la meta en 6 movimientos vale solo $\gamma^5 = 0.031$, mientras que con $\gamma = 0.95$ vale $0.774$. Un valor menor de $\gamma$ sacrifica optimalidad a largo plazo a cambio de una planificación menos sensible a los errores del modelo.

<!--en:eba265ce-->
::: {.slide title="Terminación del proceso frente a truncamiento por límite de tiempo"}

<!--en:5eb6a811-->
[Error de implementación al final de un episodio]{.kicker}

<!--en:f0898607-->
Gymnasium distingue entre el fin del episodio al alcanzar un estado terminal (`terminated=True`) y el corte del registro por un límite de tiempo (`truncated=True` al cabo de 100 pasos):

<!--en:d83534a9-->
- **Terminación ($s_8 \in \textrm{Holes}$):** El proceso ha terminado. El valor de continuación desde $s_8$ es $V(s_8) = 0$. Por tanto, el valor objetivo del último paso es $y_7 = r_7$.

<!--en:261db889-->
- **Truncamiento (corte en $t = 100$):** El registro se interrumpe en una casilla helada desde la que el proceso podría continuar. En este ejemplo, el valor de continuación satisface $V(s_{100}) \neq 0$, por lo que el valor objetivo es $y_{99} = r_{99} + \gamma V(s_{100})$.

<!--en:d4593531-->
::: {.slide title="Estados terminales absorbentes y tareas sin descuento"}

<!--en:7dc05b13-->
[Convenciones para el final del episodio]{.kicker}

<!--en:691410c0-->
La misma convención para los estados terminales mantiene la concordancia entre las ecuaciones matriciales y las trayectorias simuladas con horizonte finito:

<!--en:d41c86f0-->
- **Convención de estado absorbente:** `TabularMDP` representa cada agujero y la meta mediante una transición al propio estado ($P(s \mid s, a) = 1$) con $r(s, a) = 0$. Así, cada fila de $P$ suma $1$ sin alterar los retornos de las trayectorias.

<!--en:15083e60-->
- **Cuándo el retorno está bien definido con $\gamma = 1$:** Si con cualquier política el episodio termina en un número finito de pasos, los retornos sin descuento son finitos. También lo son si las recompensas son no negativas y la suma por trayectoria está acotada (FrozenLake otorga como máximo $1$ por episodio).

<!--en:612ed16c-->
- **Cuándo diverge el retorno con $\gamma = 1$:** Con una bonificación de $+0.05$ por cada paso que el agente sobrevive, la política de elegir siempre *arriba* acumula un retorno infinito sin descuento. En este ejemplo, mantener finito el retorno acumulado requiere $\gamma < 1$.

<!--en:6374a682-->
::: {.slide title="La propiedad de Markov y la ampliación del estado"}

<!--en:2ba494ab-->
[Diseño de la representación del estado]{.kicker}

<!--en:2ef7bfa7-->
- **Por qué la posición por sí sola no basta:** En un vehículo que se controla mediante la aceleración $a_t$, la posición siguiente $p_{t+1}$ depende de la velocidad $v_t \propto p_t - p_{t-1}$.

<!--en:a783043b-->
- **Ampliación del estado:** Ampliar el estado a $\tilde{s}_t = (p_t, v_t)^\top$ recupera un núcleo de Markov de primer orden. Si el límite de tiempo forma parte de la tarea, se incorpora el tiempo restante $H - t$.

<!--en:740c0fa8-->
::: {.slide title="Observabilidad parcial, estados de creencia y memoria"}

<!--en:da9c06f4-->
[Cuando el estado solo se observa en parte]{.kicker}

<!--en:262bb964-->
- **Estado de creencia bayesiano exacto:** Al actualizar la distribución $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$ mediante la regla de Bayes, se recupera un estado continuo con la propiedad de Markov.

<!--en:763bd3c5-->
- **Apilamiento de fotogramas en control:** Al apilar los 4 fotogramas de video más recientes, los filtros pueden inferir velocidades a partir de diferencias finitas.

<!--en:f90ecc76-->
- **Contexto en la recurrencia y la atención:** Los agentes modernos y los LLM aplican atención al prefijo de la trayectoria $(o_0, a_0, \ldots, o_t)$.

<!--en:09e1dc50-->
::: {.slide title="Explotación de la recompensa: bucle con bonificación por acercarse"}

<!--en:708af532-->
[Un error de diseño de la recompensa]{.kicker}

<!--en:6fb7e396-->
Dado que la recompensa terminal de FrozenLake es dispersa, se propone añadir $+0.3$ cada vez que un paso reduce la distancia de Manhattan $\ell(s)$ hasta la meta:

<!--en:364eb77b-->
- **Bonificación sin penalización por retroceder:** Acercarse a la meta da $+0.3$ (paso $13 \to 14$, donde $\ell$ baja de $2$ a $1$), mientras que retroceder cuesta $0$ ($14 \to 13$).

<!--en:9d590409-->
- **El bucle da más retorno que llegar a la meta:** Sobre hielo sin deslizamientos, con $\gamma = 0.95$, pasar de la casilla 14 a la meta da $1 + 0.3 = 1.3$ una sola vez. Repetir el recorrido $14 \leftrightarrow 13$ indefinidamente da $0.3$ cada dos pasos:
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$

<!--en:56417ce4-->
::: {.slide title="Invariancia de la política óptima con el moldeado de la recompensa mediante un potencial"}

<!--en:828a00ef-->
[Recompensas densas que conservan la política óptima]{.kicker}

<!--en:796173b7-->
- **Suma telescópica (Ng et al., 1999):** Con $\Phi(s) = -0.3\,\ell(s)$, avanzar ($13 \to 14$) añade $+0.315$ a la recompensa y retroceder ($14 \to 13$) añade $-0.270$.

<!--en:2c29a324-->
- **Conservación de la política óptima:** Ir y volver indefinidamente da un retorno neto de como máximo $-\Phi(14) = +0.3$. Llegar a la meta ($1.3$) conserva una ventaja de $+1.0$.

<!--en:7e002c5c-->
- **Condición de contorno:** Imponer $\Phi(s_{\textrm{term}}) = 0$ en todos los estados terminales.

<!--en:1b5a5b15-->
::: {.slide title="Generación de texto como MDP reducido a un solo paso"}

<!--en:a33cd51c-->
[De los árboles de tokens a los bandidos contextuales]{.kicker}

<!--en:0b49ed94-->
En la generación autorregresiva de texto con un verificador que evalúa la respuesta al final, la estructura del MDP general se simplifica de dos maneras:

<!--en:5cfbea39-->
- **MDP en forma de árbol con un token por paso:** El estado $s_t = (x, y_{<t})$ reúne el prompt y los tokens del prefijo. La acción $a_t = y_t$ es el siguiente token. Cada transición añade $y_t$ de forma determinista y el verificador puntúa la respuesta solo cuando está completa.

<!--en:e37d0423-->
- **Reducción a un solo paso:** Las transiciones son deterministas, la recompensa llega solo al terminar el episodio y ningún prefijo se repite dentro de una trayectoria. Para un prompt y un verificador dados, el retorno esperado depende solo de las probabilidades de las secuencias, que da $\pi_\theta(y \mid x)$.

<!--en:240a7166-->
- **Equivalencia con un bandido contextual:** El prompt $x \sim \mu_0$ es el estado inicial, la respuesta completa $y$ constituye una sola macroacción y la puntuación del verificador $r(x, y) \in \{0, 1\}$ es la recompensa inmediata.

<!--en:d117e0bc-->
::: {.slide title="Tarea del verificador: puntuación de la política de referencia frente al máximo"}

<!--en:9d2ab2b5-->
[Segundo benchmark a lo largo del capítulo]{.kicker}

<!--en:49ff27e8-->
`VerifierTask` combina 4 prompts aritméticos con 9 respuestas candidatas comunes a todos ellos (8 números y la respuesta evasiva *«uno de estos números: 4, 12, 64 u 81»*). La política tabular usa la función softmax para asignar las probabilidades $\pi(y \mid x) \propto \exp(\theta_{x,y})$:

<!--en:9473de5a-->
- **Por qué la política de referencia obtiene $0.062$:** Con $\theta_{\textrm{ref}} = 0$ para los 8 números y $-4$ para la respuesta evasiva, la política asigna una probabilidad de $\approx 1/8$ a la respuesta correcta en `2+2` y `3*4`. La probabilidad de acertar es $0$ en `8*8` y `9*9`, que carecen de una candidata correcta (media de $\approx 1/16 = 0.062$ frente al máximo de $0.500$).

<!--en:81639ade-->
::: {.slide title="Repaso de conceptos: estructura de un MDP y diseño de la recompensa"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9084a7af-->
Comprobar lo aprendido sobre el modelado con MDP, el truncamiento y el moldeado de la recompensa:

<!--en:0727bb81-->
1. **Diseño de un estado de Markov:** ¿Por qué un solo fotograma de Pong no constituye un estado de Markov? ¿Qué ampliación mínima del estado restablece la propiedad de Markov?

<!--en:0df16030-->
2. **Terminación frente a truncamiento:** Si el límite de 100 pasos interrumpe un episodio cuando el agente está en la casilla 14, ¿por qué es un error fijar en cero el valor de continuación (`done = terminated or truncated`)?

<!--en:08c9ee49-->
3. **Condición de contorno del potencial:** Con $\Phi(s) = -0.3\,\ell(s)$, ¿por qué hay que sustituir los valores en los cuatro agujeros por $\Phi(s) = 0$ antes de simular los episodios?

<!--en:557b98b6-->
**Respuestas:**

<!--en:2b48a34a-->
1. Un fotograma muestra la posición de la pelota, pero no su velocidad (dirección y rapidez). Al apilar 2 fotogramas consecutivos se estima la velocidad mediante diferencias finitas y se restablece la propiedad de Markov.

<!--en:020428df-->
2. La casilla 14 está junto a la meta y su valor de continuación es positivo, $V(14) > 0$. Si se fija ese valor en cero al truncar el episodio, el agente aprende erróneamente que en el paso 100 la casilla 14 es un callejón sin salida de valor nulo.

<!--en:f4fe98a4-->
3. Si no se impone $\Phi(\textrm{hole}) = 0$, al detenerse el episodio en un agujero queda un término final $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$. Ese término depende de la posición del agujero y del momento de la caída, y distorsiona la política óptima.

<!--en:952a4910-->
::: {.slide title="Resumen: procesos de decisión de Markov"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:367ddc80-->
| Concepto | Formulación matemática | Función y consecuencia práctica |

<!--en:648ed503-->
| **Tupla del MDP** | $(\mathcal{S}, \mathcal{A}, P, r)$ | Representación de los conjuntos de estados y acciones, del núcleo de transición $P(s' \mid s, a)$ y de la recompensa esperada $r(s, a)$ |

<!--en:7fedc4c6-->
| **Retorno descontado** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | Cota de $r_{\max}/(1-\gamma)$ para los retornos de horizonte infinito y horizonte efectivo de $1/(1-\gamma)$ pasos |

<!--en:9d904109-->
| **Terminación frente a truncamiento** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | Anulación del valor de continuación solo al alcanzar un estado terminal. El truncamiento por límite de tiempo conserva ese valor |

<!--en:b514e788-->
| **Estado de Markov** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | Recuperación de la propiedad de Markov al ampliar el estado con las velocidades, el tiempo restante o la información pertinente del historial |

<!--en:80707c61-->
| **Moldeado de la recompensa mediante un potencial** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | Cancelación telescópica de los términos intermedios del retorno descontado, incluso en los ciclos. Las señales densas de progreso conservan la política óptima con la condición de contorno indicada |

<!--en:16d02d10-->
| **Tarea del verificador** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | Reducción de la generación de texto con un LLM y transiciones deterministas a un bandido contextual de un solo paso |
