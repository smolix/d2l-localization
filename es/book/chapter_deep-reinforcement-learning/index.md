<!--en:ff4a4c24-->
# Aprendizaje profundo por refuerzo

<!--en:b4a2a305-->
El último agente del :numref:`chap_reinforcement_learning` logró llevar un péndulo a la posición vertical tras unos cientos de miles de pasos. En un simulador eso resulta barato. Un brazo robótico se desgastaría antes, y un modelo de lenguaje entrenado con sus propias respuestas no puede descartar cada lote de respuestas tras una sola actualización. Aquel agente esperaba a que terminara cada episodio, usaba cada lote una sola vez y nunca limitaba cuánto desplazaba una actualización la política. ¿Cuánto puede enseñar una sola muestra y qué falla cuando le exigimos que enseñe más?

<!--en:d7be8a07-->
Cuatro ideas dan respuesta, cada una con un error propio. Un agente puede confiar en una estimación aprendida del resto del episodio en lugar de esperar a que termine :cite:`Samuel.1959,Sutton.1988`; esa estimación tiene sesgo mientras aún es incipiente. Puede reutilizar datos de una política anterior, reponderados o repetidos :cite:`Lin.1992`; los datos quedan desactualizados y los valores objetivo se desplazan. Puede acotar cada actualización según el cambio en el comportamiento de la política :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`; esa cota limita cada paso, pero no adónde conducen los pasos. Puede aprender un modelo del entorno y planificar dentro de él :cite:`Sutton.1990`, pero hereda los errores del modelo y debe calcular en cada paso. En conjunto, un valor objetivo aprendido, una red compartida entre todos los estados y los datos de otra política pueden hacer que los valores diverjan, algo que nunca ocurre con una tabla. A partir de estas ideas se construyen controladores, agentes de juego y modelos de lenguaje con postentrenamiento.

<!--en:6a9175ed-->
El capítulo desarrolla estas ideas en tres bloques. Comenzamos con la optimización de políticas on-policy y regularizada: la :numref:`sec_actorcritic` sustituye la espera hasta el final del episodio por un crítico con bootstrapping y ventajas de varios pasos, la :numref:`sec_ppo` reutiliza cada trayectoria en varias actualizaciones acotadas mediante el recorte de la razón de probabilidades y la :numref:`sec_regularized` ancla la política a una distribución de referencia cuando la propia recompensa se ajusta a partir de comparaciones. A continuación, pasamos a la repetición de experiencias off-policy y a la planificación: la :numref:`sec_dqn` estabiliza el Q-learning neuronal sobre transiciones repetidas con una copia objetivo congelada y Double DQN, la :numref:`sec_sac` combina críticos gemelos con un actor continuo de entropía máxima para levantar el péndulo en unos miles de pasos y la :numref:`sec_model_based` aprende la física del sistema a partir de unos cientos de pasos y planifica dentro del modelo. Por último, estudiamos escenarios sin exploración en línea ni incertidumbre en las transiciones: la :numref:`sec_offline` aprende de forma conservadora a partir de un registro fijo y la :numref:`sec_rl_sequences` adapta las herramientas del capítulo al postentrenamiento token a token de modelos de lenguaje.

<!--en:0a3d8bbd-->
CartPole sirve de banco de pruebas para los métodos de acciones discretas sobre un eje común de pasos de interacción con el entorno, Pendulum hace lo propio para el actor-crítico suave y el modelo aprendido, y la tarea del verificador junto con dos pequeños mundos de cuadrícula ofrecen comprobaciones exactas en forma cerrada. Todos los ejemplos se ejecutan en PyTorch y JAX en cuestión de minutos en CPU. La :numref:`fig_rl_roadmap` y la :numref:`tab_rl_map` sitúan cada método de ambos capítulos, y la :numref:`sec_deep_rl-further-reading` repasa extensiones que quedan fuera de nuestro alcance, mientras que la parte de Modelos de lenguaje aborda el postentrenamiento basado en preferencias a gran escala.

<!--en:fcb2e89d-->
Aprendizaje profundo por refuerzo: eficiencia muestral y aproximación de funciones<br>**críticos con bootstrapping · regiones de confianza · penalizaciones KL · búferes de repetición · modelos del mundo · registros sin interacción · postentrenamiento de LLM**

<!--en:2a2457a4-->
::: {.slide title="Por qué los gradientes de política básicos desperdician interacciones"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:5b0222ea-->
- **Espera hasta el final del episodio:** Los retornos de Monte Carlo $\hat{G}_t$ detienen el aprendizaje hasta que el episodio termina o alcanza el límite de tiempo.

<!--en:d2c602f2-->
- **Experiencia de un solo uso:** Cada lote de $1{,}600$ transiciones impulsa un único paso de gradiente y se descarta de inmediato.

<!--en:4b61e0fb-->
- **Pasos de parámetros sin acotar:** Nada limita cuánto desplaza un paso ruidoso las probabilidades de acción, con el riesgo de provocar un colapso irreversible de la política.

<!--en:08485b7a-->
::: {.slide title="Cuatro mecanismos para aprovechar mejor cada muestra"}

<!--en:1388122f-->
[Ideas clave]{.kicker}

<!--en:6c7c55fc-->
- **1. Usar un crítico con bootstrapping (§{sec_actorcritic}, §{sec_dqn}–§{num:sec_sac}):** Sustituye el resto del episodio $\hat{G}_{t+1}$ a costa del sesgo inicial del crítico $e(s')$.

<!--en:4b7976f8-->
- **2. Reutilizar transiciones pasadas (§{sec_ppo}, §{sec_dqn}–§{num:sec_offline}):** Sustituye las trayectorias nuevas a costa del cambio de distribución y de valores objetivo móviles.

<!--en:309b5e65-->
- **3. Acotar los cambios de política (§{sec_ppo}–§{num:sec_regularized}, §{sec_rl_sequences}):** Limita los pasos mediante el recorte de razones o un anclaje KL respecto a $\pi_{\textrm{ref}}$.

<!--en:c929d493-->
- **4. Planificar en un modelo del mundo (§{sec_model_based}):** Sustituye los ensayos reales por simulaciones internas durante la evaluación a costa de la acumulación del error a lo largo del despliegue.

<!--en:1c8c8cec-->
::: {.slide title="La tríada mortal: cuando las redes de valor divergen"}

<!--en:c6154d07-->
[Riesgo fundamental]{.kicker}

<!--en:d6fc516a-->
- **1. Bootstrapping:** Los valores objetivo $y = r + \gamma \hat{V}_w(s')$ se desplazan con las propias predicciones de la red.

<!--en:bcc0f0d4-->
- **2. Aproximación de funciones:** Los parámetros compartidos $w$ acoplan todos los estados de forma global.

<!--en:8d228ef2-->
- **3. Datos off-policy:** Las transiciones proceden de un búfer de repetición o de un registro fijo en lugar de la política actual, lo que provoca $\|\mathbf{w}\|_\infty \to \infty$ incluso en el MDP lineal de Baird (§{sec_dqn}).

<!--en:d8bf700d-->
::: {.slide title="Mapa taxonómico del aprendizaje profundo por refuerzo"}

<!--en:abaa9b03-->
[Mapa algorítmico]{.kicker}

<!--en:d85c6b8e-->
- **Dos ejes organizativos:** Cada método de los capítulos §{num:chap_reinforcement_learning} y §{num:chap_deep_rl} se sitúa según *qué aprende* (política, valor de acción o modelo de dinámica) y *qué datos impulsan la actualización* (on-policy, repetición off-policy o registros fijos sin interacción con el entorno).

<!--en:29887adb-->
- **Progresión de izquierda a derecha:** Se avanza desde trayectorias estrictamente on-policy (§{sec_actorcritic}) hacia la reutilización acotada de lotes en varias épocas (§{sec_ppo}), los búferes de repetición off-policy (§{sec_dqn}–§{num:sec_model_based}) y los conjuntos de datos sin ninguna interacción con el entorno (§{sec_offline}–§{num:sec_rl_sequences}).

<!--en:ec7026bf-->
::: {.slide title="Benchmarks comunes y mejoras en eficiencia muestral"}

<!--en:f83b166d-->
[Conjunto experimental]{.kicker}

<!--en:09d2058f-->
- **Pendulum-v1 continuo (objetivo $\ge -200$):** El costo muestral cae de $\sim 300\text{k}$ pasos (REINFORCE) a $2.4\text{k}$-$11\text{k}$ (SAC, §{sec_sac}) y $200$-$800$ pasos (MPC con modelo del mundo, §{sec_model_based}).

<!--en:4f979d80-->
- **CartPole-v1 discreto (techo de $500$):** PPO con varias épocas (§{sec_ppo}) reduce a la mitad el costo muestral frente a las actualizaciones de una sola época ($\gtrsim 50\text{k} \to \sim 25\text{k}$ pasos), mientras que DQN (§{sec_dqn}) lo resuelve en $\sim 40\text{k}$ pasos.

<!--en:03895502-->
- **Auditorías exactas tabulares y con verificador:** Permiten diagnosticar la manipulación de la recompensa (§{sec_regularized}, §{sec_rl_sequences}) y la sobreestimación sin interacción con el entorno (§{sec_offline}) frente a óptimos en forma cerrada.

<!--en:258bf3c6-->
::: {.slide title="Recorrido del capítulo §{num:chap_deep_rl}: ocho preguntas clave"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:bf63b610-->
| Sección | Pregunta central | Mecanismo matemático principal |

<!--en:c46cf16b-->
| **§{sec_actorcritic} Actor-crítico y GAE** | ¿Debe una política esperar a que termine el episodio? | Error TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ y barrido hacia atrás $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} Regiones de confianza y PPO** | ¿Cuántas actualizaciones puede impulsar con seguridad un solo lote? | Razón de importancia por paso $\rho_t(\theta)$ y objetivo sustituto recortado $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} RL con regularización KL** | ¿Cuánto puede alejarse una política de los datos de preferencias? | Reponderación respecto a la referencia $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ y actualización suavizada $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} Redes Q profundas** | ¿Puede una red aprender valores a partir de cualquier transición? | Repetición uniforme de experiencias, red objetivo congelada $Q_{w^-}$ y desacoplamiento de Double DQN |

<!--en:7ea30964-->
| **§{sec_sac} Actor-crítico suave** | ¿Cómo aprender control continuo en $3{,}000$ pasos? | Valor objetivo de entropía máxima $-\beta \log \pi$, matriz jacobiana de la gaussiana comprimida y críticos gemelos $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} Modelos del mundo y MPC** | ¿Puede un modelo físico aprendido planificar el levantamiento del péndulo? | Regresión de incrementos de estado $\hat{f}_\phi(s,a)$, disparo aleatorio con arranque en caliente y destilación de política |

<!--en:d5eb5c1c-->
| **§{sec_offline} RL sin interacción con el entorno** | ¿Qué se puede aprender cuando no se permite ningún ensayo nuevo? | Empalme en el MDP empírico y penalización pesimista $-\kappa/\sqrt{n(s,a)}$ (CQL / TD3+BC) |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} RL para secuencias** | ¿Qué se mantiene cuando las acciones son tokens? | Descomposición del crédito por token, recompensas verificables, GRPO con pérdida KL $k_3$ y DPO |
