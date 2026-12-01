<!--en:b8107830-->
# Aprendizaje por refuerzo

<!--en:52cecb39-->
Hasta ahora, todos los modelos del libro se entrenaron con conjuntos de datos fijos. Sus predicciones no cambiaban qué ejemplo venía después. Consideremos ahora un modelo de lenguaje que intenta resolver un problema de matemáticas. Escribe mil tokens de razonamiento y solo al final un verificador indica si la respuesta es correcta. Ningún token tiene una etiqueta propia y cada uno cambia lo que el modelo puede escribir a continuación. Un controlador que mantiene una vara en equilibrio sobre un carro en movimiento se encuentra en la misma situación. Cada empujón cambia el ángulo que deberá corregir a continuación. La única recompensa (en inglés, reward) es el tiempo que la vara permanece en posición vertical. La :numref:`fig_rl_agent_env` ilustra este bucle entre quien toma las decisiones, el *agente*, y el mundo sobre el que actúa, el *entorno* (en inglés, environment).

<!--en:4af4acea-->
![El bucle entre un agente y su entorno. En el paso $t$, el agente sigue su política $\pi$ y elige una acción $a_t$ (azul). El entorno, cuya respuesta depende de las probabilidades de transición $P$ y de la función de recompensa $r$, devuelve una recompensa $r_t$ y el estado siguiente $s_{t+1}$ (naranja). Al repetirse el intercambio, se obtiene la trayectoria $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
Esto plantea dos preguntas. ¿A qué decisiones cabe atribuir una recompensa que llega tarde? ¿Cómo puede el agente descubrir qué decisiones son buenas si nadie se lo muestra? En la década de 1950, Richard Bellman respondió a la primera pregunta para el caso en que se conocen las reglas. Su idea fue valorar cada estado según la recompensa que aún queda por recibir y así reducir un horizonte largo a una sucesión de evaluaciones a un paso :cite:`BellmanDPBook`. En la década de 1980, Andrew Barto, Richard Sutton y Chris Watkins aprendieron esos valores por ensayo y error :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`. Ronald Williams mostró cómo mejorar la regla de decisión, la *política* (en inglés, policy), directamente a partir de las recompensas que obtiene el agente en sus intentos :cite:`Williams.1992`. Como el agente recopila sus propios datos, sus errores cambian los datos de los que aprenderá después. Esto también explica por qué la imitación por sí sola resulta insuficiente si el modelo nunca practica cómo recuperarse de sus propios errores.

<!--en:18e46521-->
El capítulo se divide en tres etapas. Primero formalizamos los procesos de decisión de Markov (en inglés, Markov decision process, MDP) (:numref:`sec_mdp`) y calculamos de forma exacta las políticas óptimas cuando conocemos las reglas (:numref:`sec_valueiter`). Aprendemos los valores de acción a partir de transiciones muestreadas (:numref:`sec_qlearning`) y cuantificamos el arrepentimiento (en inglés, regret) debido a la exploración (:numref:`sec_exploration`). A continuación, estudiamos qué dejan sin cubrir las demostraciones de expertos cuando el horizonte es largo (:numref:`sec_imitation`). Para sistemas con leyes físicas conocidas, vemos cómo se aplica la programación dinámica en espacios continuos mediante el regulador lineal cuadrático (en inglés, linear-quadratic regulator, LQR), el LQR iterativo (iLQR) y el control predictivo basado en modelos (en inglés, model predictive control, MPC) con horizonte móvil (:numref:`sec_optimal_control`). Por último, optimizamos las políticas directamente con gradientes obtenidos mediante la función score (:numref:`sec_policygradient`) y reducimos la varianza de sus estimadores con niveles de referencia (en inglés, baselines) y pesos relativos al grupo (:numref:`sec_baselines`). Sustituimos las tablas de consulta por redes neuronales antes de presentar una visión de conjunto de los métodos de este capítulo y del siguiente (:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
Todos los ejemplos se ejecutan en PyTorch y JAX. La mayoría son lo bastante pequeños como para contrastar cada estimación con una solución exacta. En el :numref:`chap_deep_rl` seguimos con los críticos con bootstrap, la repetición de experiencias (en inglés, experience replay), los modelos aprendidos de la dinámica y el aprendizaje con conjuntos de datos fijos sin interacción con el entorno. En la parte Modelos de lenguaje se estudia con más detalle el postentrenamiento (en inglés, post-training) basado en preferencias.

<!--en:5dd576ec-->
## Recursos y lecturas complementarias {.unnumbered}

<!--en:0124b728-->
Los siguientes recursos de acceso gratuito ofrecen exposiciones teóricas, cursos, implementaciones y orientación para el trabajo experimental.

<!--en:311cd888-->
**Libros de texto**

<!--en:cabb7b05-->
- En *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018`, Sutton y Barto ofrecen una introducción completa a los métodos basados en valores, los métodos basados en políticas, la planificación y la aproximación de funciones. Sutton y Barto recibieron el premio Turing de 2024 por sentar las bases del aprendizaje por refuerzo (en inglés, reinforcement learning, RL).

<!--en:1725f7f1-->
- En *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010`, Szepesvári presenta los algoritmos de este capítulo y sus garantías en menos de cien páginas.

<!--en:2a027965-->
- En *A Course in Reinforcement Learning* :cite:`Bertsekas.2025`, Bertsekas desarrolla el aprendizaje por refuerzo desde la perspectiva del control óptimo y de la programación dinámica.

<!--en:fe304d58-->
- En *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019`, Agarwal, Jiang, Kakade y Sun dan las tasas de crecimiento de la complejidad muestral que en este capítulo describimos de forma cualitativa.

<!--en:e1e65e47-->
- En *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020`, Lattimore y Szepesvári exponen toda la teoría en que se basa la :numref:`sec_exploration`.

<!--en:e53a40b7-->
- Para profundizar en los temas de la :numref:`sec_optimal_control`, :citet:`Kalman.1960` y :citet:`Anderson.Moore.2007` desarrollan el regulador lineal cuadrático (LQR). La programación dinámica diferencial :cite:`Mayne.1966` y el LQR iterativo :cite:`Li.Todorov.2004` extienden la recursión de Riccati hacia atrás a la optimización no lineal de trayectorias. :citet:`Rawlings.Mayne.Diehl.2017` estudian el control predictivo basado en modelos con horizonte móvil y restricciones. :citet:`Tedrake.2023` aborda la robótica subactuada y la optimización de trayectorias.

<!--en:3e1e13d6-->
**Cursos**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) es un curso de posgrado que aborda los gradientes de política, los métodos basados en valores, el aprendizaje basado en modelos y el aprendizaje por refuerzo fuera de línea.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) es el curso cuyo temario más se acerca al de este capítulo. Aborda los fundamentos, la exploración y los gradientes de política con sus garantías teóricas.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) aborda los aspectos prácticos, incluidos los métodos de imitación y los de aprendizaje sin interacción con el entorno.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) estudia los algoritmos junto con el control y su aplicación a agentes con cuerpo físico.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) desarrolla la teoría de la programación dinámica que presentamos en la :numref:`sec_valueiter`.

<!--en:ce8a4e45-->
**Implementaciones comentadas**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` ofrece implementaciones de los principales algoritmos de aprendizaje profundo por refuerzo que se estudian después de la :numref:`sec_deeprl`. Cada implementación ocupa un solo archivo y se ha evaluado con benchmarks.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` ofrece una biblioteca que implementa los mismos algoritmos. El catálogo que la acompaña incluye configuraciones con los hiperparámetros ya ajustados.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` documenta la interfaz de los entornos que usamos a lo largo de estos capítulos.

<!--en:c6b3100d-->
**Práctica experimental**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` es un curso breve que abarca desde la función score hasta SAC. Está pensado para seguirlo mientras se ejecuta el código.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` documenta cómo las decisiones de implementación que se omiten al describir los algoritmos afectan al rendimiento y a la reproducibilidad de PPO.

<!--en:b7b234df-->
Fundamentos del aprendizaje por refuerzo<br>**Procesos de decisión de Markov · programación dinámica · diferencias temporales · exploración · imitación · control óptimo · gradiente de política · reducción de varianza**

<!--en:649a629f-->
::: {.slide title="Efecto de las acciones en los datos que recibe el agente a continuación"}

<!--en:8619d0ac-->
[El bucle de decisiones secuenciales]{.kicker}

<!--en:d613a313-->
En el aprendizaje supervisado, el conjunto de datos permanece fijo. En un problema de decisión secuencial, las acciones del agente alteran los estados futuros y determinan qué datos recibe a continuación:

<!--en:690f2004-->
- **Política $\pi(a_t \mid s_t)$:** Determina, dado el estado actual $s_t$, cómo se elige una acción $a_t$ (por ejemplo, un par motor, un movimiento en la cuadrícula o un token generado).

<!--en:d78787d6-->
- **Dinámica del entorno $P(s_{t+1} \mid s_t, a_t)$:** El entorno actualiza el estado de forma estocástica y emite una recompensa escalar $r_t$.

<!--en:8a74da1b-->
- **Realimentación en bucle cerrado:** Al repetirse la interacción, se genera una trayectoria $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ cuya distribución depende de $\pi$.

<!--en:b64e2aef-->
::: {.slide title="Asignación de crédito con recompensas tardías y búsqueda por ensayo y error"}

<!--en:cf471910-->
[Dos problemas fundamentales]{.kicker}

<!--en:d511f929-->
- **Asignación temporal de crédito:** Si la recompensa solo llega al final de una trayectoria larga, ¿qué decisiones anteriores contribuyeron al resultado para bien o para mal?

<!--en:26aa3d27-->
- **Principio de Bellman (1957):** Asignar a cada estado su retorno descontado esperado. Así, un problema de horizonte $1/(1-\gamma)$ se reduce a una sucesión de evaluaciones a un paso.

<!--en:1019ab95-->
- **Exploración sin maestro:** Equilibrar la explotación de acciones de alto valor con la exploración de acciones de valor incierto.

<!--en:84417a2a-->
::: {.slide title="Benchmark 1: en hielo resbaladizo, el camino más corto deja de ser óptimo"}

<!--en:4a73abd6-->
[Benchmark de MDP tabular]{.kicker}

<!--en:a18fa7ed-->
El primer benchmark que se retoma a lo largo del capítulo es la cuadrícula de $4 \times 4$ de `FrozenLake-v1`. Es lo bastante pequeña para resolver el problema con precisión de máquina, pero el azar basta para que fallen las heurísticas voraces más sencillas:

<!--en:3396d493-->
- **Núcleo de transición en hielo resbaladizo:** Con cada orden, el movimiento sigue la dirección indicada con probabilidad $1/3$ o una de las dos direcciones perpendiculares con probabilidad $1/3$ hacia cada lado.

<!--en:e58ddad8-->
- **Camino más corto frente a la política óptima en hielo resbaladizo:** Si se sigue el camino más corto calculado para el hielo sin deslizamientos, de 6 movimientos, solo se llega a la meta en el **$4.5\%$** de los episodios porque los deslizamientos pueden provocar caídas en agujeros adyacentes.

<!--en:9e23e6ba-->
- **Control que minimiza el riesgo:** Con la política óptima $\pi^*$, el agente llega a la meta en el **$73.0\%$** de los episodios. En cuatro casillas, la política indica una dirección que *se aleja* de la meta para minimizar el riesgo de caer en un agujero.

<!--en:6e4f071c-->
::: {.slide title="Benchmark 2: generación de texto como MDP con verificador"}

<!--en:015b2589-->
[Benchmark de postentrenamiento de modelos de lenguaje]{.kicker}

<!--en:80215e22-->
- **Reducción a un solo paso:** Si los tokens se añaden de forma determinista y la recompensa terminal es $r(x, y) \in \{0, 1\}$, la respuesta completa $y$ equivale a una sola acción ante el prompt $x$.

<!--en:ee8e9eb3-->
- **Tasa de éxito de la política de referencia frente al máximo:** La política de referencia con distribución softmax uniforme supera la verificación el $6.2\%$ de las veces ($\approx 1/8$ en `2+2` y `3*4`, $0$ en `8*8` y `9*9`, que no se pueden resolver con las respuestas disponibles). El máximo posible es el $50\%$.

<!--en:c0cf26e0-->
- **Riesgo de explotación de la recompensa:** La novena candidata es una respuesta evasiva (*«4, 12, 64 u 81»*). Un verificador de coincidencia exacta le asigna $0$, pero uno que acepta la respuesta correcta como subcadena le asigna $1.0$ en cada prompt.

<!--en:b9813a17-->
::: {.slide title="Recorrido del capítulo §{num:chap_reinforcement_learning}: de las tablas exactas a los críticos neuronales"}

<!--en:deaa4fa5-->
[Evolución de las arquitecturas y los algoritmos]{.kicker}

<!--en:c7209fe6-->
- **De la dinámica conocida a la desconocida (§§{sec_mdp}–§{num:sec_exploration}):** Formular MDP, resolverlos mediante barridos del operador contractivo de Bellman, aprender $Q^*$ a partir de muestras individuales y acotar el arrepentimiento por exploración mediante UCB y muestreo de Thompson.

<!--en:20140ac7-->
- **Demostraciones y sistemas físicos continuos (§§{sec_imitation}–§{num:sec_optimal_control}):** Analizar cómo el cambio de distribución en la clonación de comportamiento puede causar un error acumulado de orden $O(\varepsilon T^2)$ y estudiar cómo lo aborda DAgger. Resolver problemas de control continuo lineal y no lineal mediante LQR con la recursión de Riccati, iLQR y MPC de horizonte móvil.

<!--en:92eabaa7-->
- **Gradiente de política y críticos neuronales (§§{sec_policygradient}–§{num:sec_deeprl}):** Estimar el gradiente de políticas estocásticas con REINFORCE y estudiar el uso de niveles de referencia, RLOO, GRPO y críticos basados en MLP con activación `tanh`.

<!--en:9d54645d-->
::: {.slide title="Repaso de conceptos: formulación de problemas de decisión secuencial"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:ceb8c25b-->
Responder estas tres preguntas fundamentales antes de pasar a §{sec_mdp}:

<!--en:49386d38-->
1. **Asignación de crédito y descuento:** ¿Qué factor de descuento $\gamma$ da un horizonte de planificación efectivo $1/(1-\gamma)$ de $50$ pasos? ¿Qué peso tiene una recompensa que llega $50$ pasos después?

<!--en:e757b251-->
2. **Control estocástico:** En la casilla 9 de FrozenLake con hielo resbaladizo, el agujero 5 está justo encima. ¿Por qué la política óptima elige *abajo* aunque esa orden haga que el agente se deslice hacia un lado dos de cada tres veces?

<!--en:096f282a-->
3. **Especificación de la recompensa:** ¿Por qué falla en la tarea aritmética de 4 prompts un verificador permisivo que comprueba si la respuesta correcta aparece como subcadena?

<!--en:557b98b6-->
**Respuestas:**

<!--en:045bda33-->
1. Al fijar $1/(1-\gamma) = 50$, se obtiene $\gamma = 0.98$. Una recompensa que llega al cabo de ese horizonte tiene un peso de $0.98^{50} \approx e^{-1} \approx 0.368$.

<!--en:8a8ac5e9-->
2. Desde la casilla 9, con cualquiera de las órdenes *izquierda*, *derecha* o *arriba*, la probabilidad de caer en el agujero 5 es $1/3$. Con la orden *abajo*, el riesgo de caer en un agujero en ese paso es $0$ y se llega a una de las casillas seguras 8, 13 o 10.

<!--en:e0662bdd-->
3. El optimizador explota la especificación al dar la misma respuesta evasiva a cada prompt, *«uno de los números 4, 12, 64 u 81»*. Así obtiene $1.0$ sin resolver la operación.
