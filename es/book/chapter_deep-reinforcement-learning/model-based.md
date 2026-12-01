<!--en:01465484-->
# Modelos aprendidos y planificación

<!--en:8c8a5af5-->
El actor-crítico suave logró levantar el péndulo tras unos pocos miles de transiciones y utilizó cada una de la misma manera: como valor objetivo de una regresión para su crítico, formado por una recompensa más el valor descontado del siguiente estado. Una transición registra más que eso. Muestra cómo se movió el péndulo bajo un par de torsión determinado, y la física que rige ese movimiento es la misma en cada visita. Un niño al que han empujado unas cuantas veces en un columpio sabe decir dónde estará un instante después y con cuánta fuerza empujar para subir más alto. ¿Podría un agente aprender la física del péndulo con unos pocos cientos de pasos y planificar cómo levantarlo, sin crítico ni política?

<!--en:7dc05427-->
En la :numref:`sec_qlearning` hicimos esto en el lago: contamos las transiciones observadas para construir un modelo estimado y ejecutamos iteración de valores sobre esa estimación, tratándola como si fuera exacta. En la :numref:`sec_optimal_control` planificamos sobre los estados continuos de Pendulum diferenciando la física conocida con iLQR y replanificando en cada paso mediante control predictivo basado en modelos (en inglés, model predictive control, MPC) con horizonte móvil. Cuando se desconoce la física, no es posible contar los estados continuos de Pendulum, de modo que la regresión sustituye al recuento: una red aprende a predecir el siguiente estado y la recompensa a partir del estado actual y del par de torsión. La búsqueda con horizonte móvil sustituye a la iteración de valores o a iLQR: el agente prueba muchas secuencias de pares de torsión dentro del modelo aprendido y ejecuta el primer par de la mejor. La arquitectura Dyna de Sutton combinó un modelo aprendido con planificación en 1990 :cite:`Sutton.1990`, y las búsquedas de este tipo sobre modelos de redes neuronales controlan robots simulados con unos minutos de experiencia :cite:`Nagabandi.Kahn.Fearing.ea.2018`.

<!--en:ae482f38-->
Un modelo permite que un agente utilice cómputo en lugar de experiencia: a cada paso real pueden seguirle miles de pasos imaginados. Una búsqueda también puede partir de lo que propone una política y enseñar luego su resultado a la propia política. AlphaZero y MuZero aprendieron así a jugar a juegos de mesa por encima del nivel humano :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`, y la búsqueda guiada por una política aprendida es una forma en que los modelos de lenguaje emplean cómputo adicional en tiempo de prueba. En esta sección ajustamos un modelo de Pendulum a partir de un único episodio aleatorio, medimos cómo crecen sus errores a lo largo de un plan, planificamos con él y convertimos la búsqueda en una política mejor. Una pregunta nos acompañará en todo el recorrido: ¿hasta qué punto se puede confiar en un modelo lejos de sus datos?

<!--en:b0da4cc8-->
## Un modelo de dinámica a partir de los datos

<!--en:150b2515-->
### Regresión en lugar de recuento

<!--en:451c1594-->
Pendulum (`Pendulum-v1`) es el benchmark de control continuo presentado con física conocida en la :numref:`sec_optimal_control` y abordado sin modelo en la :numref:`sec_deeprl` y la :numref:`sec_sac`. Un péndulo cuelga de un pivote motorizado; el estado es $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$, donde $\vartheta$ es el ángulo respecto a la vertical superior, y la acción es un par de torsión $a \in [-2, 2]$. Cada paso otorga la recompensa $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$, con $\vartheta$ reducido al intervalo $[-\pi, \pi]$, y un episodio dura 200 pasos. Un péndulo inmóvil en la parte inferior pierde $\pi^2 \approx 9.9$ por paso, alrededor de $2{,}000$ por episodio; los pares de torsión aleatorios pierden entre unos $900$ y $1{,}700$; un controlador que levanta el péndulo y lo equilibra supera el umbral de $-200$ de la :numref:`sec_optimal_control` y la :numref:`sec_deeprl`, y pierde entre cero y unos pocos cientos según desde dónde empiece.

<!--en:fa3f4188-->
Un *modelo* del entorno predice cómo se comporta el entorno. Escribimos $\hat f_\phi$ para designar una red con parámetros $\phi$ que lleva un estado y una acción a una predicción del siguiente estado y de la recompensa,

<!--en:95d23be1-->
En el lago, el modelo era una tabla de frecuencias y cada elemento se estimaba solo a partir de las visitas a su propio par estado-acción. Una red comparte sus parámetros entre estados, de modo que una transición en un ángulo también enseña al modelo sobre ángulos cercanos. La ajustamos por mínimos cuadrados sobre las transiciones almacenadas $(s_i, a_i, r_i, s'_i)$,

<!--en:44ff6cca-->
El ajuste pide al modelo que reproduzca el siguiente estado y la recompensa registrados en cada transición almacenada. Con una tabla en lugar de la red, el minimizador en cada par sería la media de los resultados observados allí: el modelo por recuento de la :numref:`sec_qlearning`, reducido a su media. Pendulum es determinista, así que el resultado medio coincide con el resultado real. Un entorno estocástico necesitaría un modelo de toda la distribución de los siguientes estados, como el que proporcionaban los recuentos en el lago.

<!--en:bfa29d98-->
Dos decisiones facilitan la regresión. La red predice el cambio de estado $s' - s$ en lugar de $s'$ directamente, porque en un paso de 0.05 segundos el péndulo se mueve muy poco y ese cambio es lo que conviene aprender. Además, cada coordenada de entrada y del valor objetivo se estandariza a media cero y varianza uno sobre los datos almacenados, ya que las coordenadas tienen escalas distintas: el coseno y el seno se encuentran en $[-1, 1]$, la velocidad angular en $[-8, 8]$ y la recompensa, aproximadamente en $[-16, 0]$. Sin estandarización, los mínimos cuadrados ajustarían sobre todo la recompensa.

<!--en:5624b82a-->
Primero definimos los parámetros de configuración para toda la sección: la cota del par de torsión $c = 2$, la profundidad $n = 25$ de un plan, el número de planes candidatos que prueba la búsqueda, el número de pasos de Adam por ajuste del modelo, el número de semillas y la semilla que fija los estados iniciales de la prueba.

<!--en:e857c11e-->
Los datos proceden de episodios completos. `run_episode` actúa en un *entorno vectorizado* (en inglés, vector environment), el contenedor de gymnasium que hace avanzar varias copias de Pendulum al unísono, de modo que una sola llamada puede ejecutar un controlador desde diez estados iniciales a la vez. Un controlador es cualquier función que transforma un lote de observaciones en un lote de acciones, y `random_controller` devuelve uno que extrae pares de torsión aleatorios uniformes. `score` ejecuta un controlador durante un episodio desde diez inicios fijos, correspondientes a las semillas de entorno 1000 a 1009, y devuelve el retorno medio; constituye la prueba para todos los controladores de esta sección. Las transiciones se guardan en un `d2l.ReplayBufferC`, el búfer de repetición de la :numref:`sec_sac` con una columna de acciones en punto flotante. Aquí solo sirve como almacén de arrays; nunca muestreamos lotes de él.

<!--en:43d31f38-->
`model_data` convierte las transiciones almacenadas en las entradas $(s, a)$ y los valores objetivo $(s' - s, r)$ de la regresión, junto con sus medias y desviaciones estándar.

<!--en:10d38d0b-->
`DynamicsModel` es un perceptrón multicapa con dos capas ocultas de 64 unidades y la activación suave SiLU (:numref:`sec_mlp`). Conserva los estadísticos de estandarización como parte de su estado, junto a sus parámetros; su pasada hacia adelante estandariza la entrada, revierte la estandarización de la salida y suma el cambio predicho al estado. `fit_model` recalcula los estadísticos a partir de todos los datos almacenados y luego ejecuta pasos de Adam sobre minilotes de 256 transiciones. El optimizador se crea una sola vez junto con el modelo, en `make_model`, de modo que cada ajuste posterior continúa desde los parámetros anteriores en lugar de empezar desde cero.

<!--en:53897f86-->
Las capas son `d2l.Linear`, con la inicialización empleada en todas las redes en JAX de estos dos capítulos (:numref:`sec_deeprl`). Los estadísticos se almacenan en un `nnx.Variable`, de modo que las funciones compiladas que siguen leen sus valores actuales tras cada reajuste. `model_step` es un paso compilado de Adam, y `nnx.cached_partial` le vincula el modelo y el optimizador una vez por ajuste.

<!--en:e7b6e9e3-->
Recogemos un episodio de pares de torsión aleatorios con la semilla 0 y ajustamos el modelo a sus 200 transiciones:

<!--en:301912b6-->
El episodio aleatorio pierde alrededor de mil puntos, y la pérdida al final del ajuste es una pequeña fracción de la varianza de los valores objetivo, que vale uno en unidades estandarizadas.

<!--en:ce341011-->
### Un paso a mano

<!--en:ff6286ea-->
Una pérdida de entrenamiento pequeña no indica qué predice el modelo. Examinamos una transición del episodio en las unidades del problema. `rollout_model` hace pasar un estado y una secuencia de acciones por el modelo, de modo que cada estado predicho se convierte en la entrada del paso siguiente; con una sola acción produce una única predicción.

<!--en:a5172b7b-->
`rollout_model` ejecuta los pasos con `jax.lax.scan` dentro de la función compilada `_rollout_model`, que se compila una vez para cada forma de sus entradas, y en esta sección solo se llama con unas pocas formas; los resultados se devuelven como arrays de NumPy, igual que en la otra pestaña.

<!--en:035c72d7-->
En el paso 100 el péndulo se encuentra en $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ radianes, a unos $160$ grados de la vertical superior, y oscila a $5.69$ radianes por segundo mientras el par de torsión es casi nulo. La recompensa es $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$, tal como se imprime. En los 0.05 segundos de un paso, el ángulo cambia a $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ grados, alrededor de $5.6 \times 0.05 = 0.28$ radianes o 16 grados, y el modelo predice ese desplazamiento con un error de apenas una fracción de grado. Su recompensa difiere en menos de tres décimas. Un paso es fácil: es una pequeña corrección sobre un estado que se acaba de mostrar al modelo.

<!--en:8c5fef1b-->
### Acumulación del error

<!--en:65586f12-->
Un plan necesita más de un paso. Para evaluar una secuencia de pares de torsión, el modelo debe predecir 25 pasos hacia adelante y, a partir del segundo paso, su entrada es su propia predicción anterior. El modelo se entrenó únicamente con estados reales, nunca con sus propias predicciones ligeramente erróneas, de modo que un error en un paso altera la entrada del siguiente: un pequeño error en el ángulo modifica el par de torsión que ejerce la gravedad, lo cual altera la velocidad y, a su vez, desvía aún más el ángulo. Medimos este fenómeno mediante despliegues *en lazo abierto* (en inglés, open-loop rollouts), que siguen las acciones registradas en un episodio mientras el modelo predice los estados, y comparamos el ángulo predicho tras $k$ pasos con el registrado.

<!--en:6cef5db4-->
`kstep_error` inicia un despliegue en cada paso de un episodio que deje al menos 25 pasos antes del final e informa de la raíz del error cuadrático medio del ángulo tras $k = 1, 5, 10, 25$ pasos, reducido de modo que $+179$ y $-179$ grados disten dos grados entre sí.

<!--en:2ff95cda-->
Para cada una de cinco semillas ajustamos un modelo a un episodio aleatorio y lo evaluamos en un segundo episodio aleatorio de la misma semilla:

<!--en:fc41ee12-->
En todas las semillas el error tras diez pasos es varias veces mayor que tras un paso, y después de un paso es apenas una fracción de grado en la mayoría de las semillas. Tras 25 pasos el error depende de la semilla, pero en estos episodios reservados para prueba se mantiene por debajo de unos 20 grados: con pares de torsión aleatorios el péndulo sigue oscilando cerca de la parte inferior, por donde también pasó el episodio de entrenamiento. Volveremos sobre esta salvedad una vez que el planificador haya llevado el péndulo a otras regiones.

<!--en:65d58b37-->
La profundidad de un plan es un parámetro ajustable, igual que el $n$ de los retornos a $n$ pasos de la :numref:`sec_actorcritic`. Un plan más profundo alcanza a ver consecuencias más lejanas de un par de torsión; levantar el péndulo requiere unas cuantas decenas de pasos, y un plan que termina antes de que el péndulo suba no distingue una buena secuencia de impulsos de una mala. Sin embargo, cada paso adicional suma el error del modelo a la predicción. Usamos $n = 25$ pasos, es decir, 1.25 segundos, y en el ejercicio :exref:`ex_model-based-horizon` se varía este parámetro.

<!--en:e5bcc74d-->
## Planificación en el modelo

<!--en:c176557c-->
### Disparo aleatorio

<!--en:e4f32593-->
Dentro del modelo, probar una secuencia de pares de torsión cuesta unas pocas multiplicaciones de matrices y ningún paso real. La búsqueda más sencilla aprovecha esto directamente. Supongamos que el péndulo cuelga inmóvil en el punto más bajo. Extraemos cinco secuencias aleatorias de 25 pares, simulamos cada una en el modelo ajustado antes y sumamos las recompensas predichas:

<!--en:f47fca04-->
Permanecer inmóvil en la parte inferior durante 25 pasos perdería aproximadamente $25 \times 9.9 \approx 247$, y las cinco predicciones se sitúan muy por encima de esa cifra, a pocos puntos unas de otras. La última columna reproduce las mismas cinco secuencias en el entorno real desde el mismo estado. Pierden entre 223 y 242 puntos: balancear ligeramente el péndulo fuera del punto más bajo ahorra entre 5 y 24 puntos respecto a quedarse quieto, no de 60 a 80 puntos como predice el modelo. El modelo es demasiado optimista, entre 40 y 70 puntos por encima en cada secuencia. La causa probable es la cobertura. En el episodio aleatorio el péndulo pasó rápido por la parte inferior, de modo que el modelo nunca lo vio casi inmóvil allí, y sus recompensas para ese estado son demasiado altas. Aun así, la secuencia con el mayor retorno predicho también es la mejor de las cinco en el entorno real, y para elegir entre candidatas solo importa su ordenación, no sus valores. De las cinco elegiríamos esa secuencia y aplicaríamos su primer par. Hasta dónde se puede confiar en el modelo ya es la cuestión central en este caso mínimo: aquí los valores son erróneos, pero la elección es acertada.

<!--en:42f34c92-->
En eso consiste el *disparo aleatorio* (en inglés, random shooting): extraer muchas secuencias candidatas $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$, predecir sus retornos

<!--en:4916ff17-->
donde $\hat r_t^{(j)}$ es la recompensa del modelo en el paso $t$ de la candidata $j$, y quedarse con la mejor. La suma no lleva descuento, ya que a lo largo de 25 pasos con $\gamma = 0.99$ un factor de descuento cambiaría los pesos en aproximadamente una quinta parte como máximo. Solo se ejecuta el primer par de la mejor secuencia. En el paso siguiente el agente observa el estado real y vuelve a planificar a partir de él. Se trata del *control predictivo basado en modelos* (MPC) con horizonte móvil de la :numref:`sec_optimal_control`, que planificaba con las ecuaciones de movimiento conocidas del péndulo; aquí la búsqueda se ejecuta dentro del modelo aprendido $\hat f_\phi$. Replanificar en cada paso evita que los errores del modelo se acumulen a lo largo de la trayectoria ejecutada, porque la siguiente observación real sustituye a la predicción antes de que los errores puedan propagarse; con todo, los errores en los últimos pasos de un plan siguen determinando qué primer par resulta ganador.

<!--en:197007b4-->
`plan` ejecuta esta búsqueda para un lote de $B$ estados a la vez. Para cada estado, perturba un plan dado con ruido gaussiano para generar 500 candidatos, conserva el propio plan dado como uno de ellos, recorta los pares a $[-c, c]$, simula todos los candidatos con `rollout_model` y devuelve la mejor secuencia de cada estado junto con su retorno predicho. Como el plan dado forma parte de los candidatos, el plan devuelto nunca tiene un retorno predicho inferior al del plan de partida. Cada acción cuesta $500 \times 25 = 12{,}500$ evaluaciones del modelo.

<!--en:66b8cddb-->
### Arranques en caliente

<!--en:bbb23120-->
¿Desde qué plan debe partir la búsqueda? Sin ninguna información previa, extraería nuevas secuencias aleatorias en cada paso. Eso desperdicia el plan hallado un paso antes, presumiblemente bueno, y obliga a la búsqueda a encontrar de nuevo cómo levantar el péndulo entre 500 secuencias aleatorias en cada paso. Los pares consecutivos proceden entonces de planes sin relación entre sí. Un *arranque en caliente* (en inglés, warm start) reutiliza el plan anterior: como su primer par acaba de ejecutarse, los 24 restantes se desplazan un paso hacia adelante, se añade un par nulo al final y la búsqueda perturba ese plan desplazado. Así basta encontrar un buen plan una sola vez e ir refinándolo paso a paso. La :numref:`fig_rl_model_planning` muestra un paso de esta búsqueda.

<!--en:d1088e90-->
![Planificación en un modelo aprendido mediante disparo aleatorio con arranque en caliente. (a) En el estado $s_t$, las secuencias candidatas de acciones extraídas alrededor del plan anterior desplazado un paso (línea discontinua) se simulan mediante $\hat f_\phi$ durante 25 pasos y se evalúan según la suma de las recompensas predichas (números a la derecha); solo se ejecuta la primera acción de la mejor secuencia (en azul). (b) El siguiente estado real difiere ligeramente del predicho (círculo vacío), y el planificador vuelve a partir de él, alrededor del mejor plan de (a) desplazado un paso. (c) El error del modelo en lazo abierto crece con el horizonte, una de las razones para replanificar en cada paso. El eje vertical y las puntuaciones proceden de un modelo unidimensional esquemático, no de Pendulum; cada puntuación suma las recompensas de todos los pasos, incluidos los costos de velocidad y de par, por lo que la secuencia que termina más cerca de la vertical no tiene por qué obtener la mejor puntuación.](../img/mdl-rl-model-planning.svg)

<!--en:47f308e4-->
`mpc` construye un controlador de este tipo a partir de un modelo. Los planes se guardan en la clausura del controlador, uno por entorno, y se crean en la primera llamada; la perturbación tiene una desviación estándar igual a la cota del par, $c = 2$. En ejecuciones separadas con cinco semillas, evaluadas en otro conjunto de diez estados iniciales, lo comparamos con un planificador que extrae 500 secuencias nuevas con distribución uniforme en cada paso. Tras 600 pasos reales, el planificador con arranque en caliente obtuvo una puntuación aproximada de entre $-115$ y $-155$ en todas las ejecuciones, frente a entre $-165$ y $-555$ del planificador sin arranque en caliente; tras 1000 pasos reales, este último seguía estando entre 40 y 110 puntos por debajo en todas las semillas.

<!--en:68067265-->
### Levantamiento del péndulo en pocos episodios

<!--en:b48ae6e1-->
¿Cuántos pasos reales necesita el planificador? `mpc_run` comienza con un episodio aleatorio. A continuación, repite tres veces el siguiente ciclo: reajusta el modelo con todos los datos acumulados, evalúa el planificador en los diez estados iniciales de prueba y ejecuta un episodio con el planificador para recoger más datos; y cierra con un último reajuste y una última evaluación. Por tanto, las puntuaciones miden el rendimiento del planificador construido a partir de 200, 400, 600 y 800 pasos reales.

<!--en:152d9293-->
La salida impresa muestra los retornos de los cuatro episodios recogidos y las cuatro puntuaciones, para cinco semillas:

<!--en:9b123c58-->
¿Qué se considera una buena puntuación? Partiendo de los diez estados iniciales de prueba, un controlador que levanta el péndulo y lo mantiene equilibrado pierde casi nada desde el inicio más cercano a la parte superior y entre unos 250 y 320 puntos desde cada uno de los cinco inicios cercanos a la parte inferior, unos 170 en promedio. El actor-crítico suave de la :numref:`sec_sac`, con su actor voraz evaluado del mismo modo tras cada episodio, se estabiliza cerca de $-170$ y alcanza $-200$ por primera vez tras unos 5000 a 7500 pasos a razón de una actualización por paso.

<!--en:b7e9e816-->
Tras 600 pasos reales (tres episodios), el planificador obtiene aproximadamente entre $-165$ y $-215$ en todas las ejecuciones, cerca de ese nivel, y tras 800 pasos entre unos $-170$ y $-195$. Alcanza $-200$ por primera vez tras entre 200 y 800 pasos reales, y ya en 600 en la mayoría de las ejecuciones. En tres de las cinco semillas, el modelo ajustado solo con el episodio aleatorio ya produce un planificador con puntuaciones aproximadas de entre $-175$ y $-340$, muy lejos de los $-1{,}000$ o menos de la política aleatoria. En las otras dos, las semillas 3 y 4, el primer planificador falla con una puntuación cercana a $-1{,}500$; sus primeros uno o dos episodios también fallan, pero tras 600 pasos reales el mismo planificador logra resolver la tarea.

<!--en:1d277183-->
### Cobertura

<!--en:4cb692f6-->
Las dos semillas lentas son aquellas cuyo episodio aleatorio perdió más, alrededor de $1{,}500$ y $1{,}700$: los pares aleatorios nunca elevaron el péndulo por encima de la horizontal. Tomamos el modelo ajustado a ese único episodio aleatorio para cada semilla, como en la tabla de errores anterior, y lo probamos a lo largo de los propios episodios del planificador en lugar de en un segundo episodio aleatorio:

<!--en:3f583262-->
En las semillas 0 a 2, los errores a lo largo de los episodios del planificador empiezan siendo tan pequeños como en los datos aleatorios, una fracción de grado tras un paso, y crecen hasta decenas de grados tras 25 pasos. Estos episodios pasan la mayor parte del tiempo cerca de la posición vertical, donde el péndulo es inestable y un pequeño error en el ángulo predicho decide hacia qué lado cae. En las semillas 3 y 4, el error es de varios grados tras un solo paso y de decenas de grados tras cinco. El modelo es exacto allí donde llegaron sus datos y erróneo en el resto. En el lago, un par estado-acción que nunca se había probado parecía no tener valor para el modelo por recuento; aquí la red extrapola hacia el semicírculo superior que nunca ha visto, y esa extrapolación falla. Son los propios intentos fallidos del planificador los que lo corrigen: un intento de levantar el péndulo, aunque fracase, lo eleva más que los pares aleatorios y registra lo que ocurre en esa zona. En el siguiente reajuste, el modelo ya dispone de datos de esos estados y el plan construido con él funciona. El planificador explora sin ninguna regla explícita de exploración, porque se dirige hacia donde el modelo promete recompensa y el modelo se corrige allí donde se equivocaba.

<!--en:81281258-->
### El costo de un paso real

<!--en:3fe68179-->
El planificador alcanza $-200$ por primera vez tras entre 200 y 800 pasos reales. Con la misma puntuación, la media sobre los diez estados iniciales de prueba, el actor-crítico suave alcanza $-200$ por primera vez tras unos 5000 a 7500 pasos reales a razón de un paso de gradiente por paso de interacción con el entorno, y tras unos 1600 a 4000 con diez pasos de gradiente por paso de interacción con el entorno. Se trata de ejecuciones del código de la :numref:`sec_sac`, con su temperatura aprendida y cinco semillas por configuración, y los recuentos incluyen sus primeros mil pasos de calentamiento aleatorio. En el eje de los pasos de interacción con el entorno, el planificador necesita alrededor de diez veces menos que la primera configuración y unas cuantas veces menos que la segunda.

<!--en:15ef39a8-->
El otro eje es el cómputo. Cada acción del planificador supone una búsqueda: 12 500 evaluaciones del modelo, unos pocos milisegundos en un núcleo de CPU para esta red pequeña, y cada episodio añade un reajuste de mil pasos de Adam. El actor-crítico suave da uno o diez pasos de gradiente en tres redes pequeñas por cada paso real, y actuar solo requiere una pasada hacia adelante de su actor. Además, un robot real debe completar la búsqueda dentro de su periodo de control, aquí de 0.05 segundos. El modelo no hace gratuito el aprendizaje: traslada el costo desde la experiencia, que es escasa en un robot, hacia el cómputo, que es escaso en el controlador del robot.

<!--en:4d849b71-->
## La búsqueda como mejora de políticas

<!--en:15c62343-->
### Búsqueda inicializada por el actor

<!--en:017481e2-->
El planificador no tiene política. Cada acción requiere una búsqueda completa y nada de lo que encuentra se conserva, salvo a través del modelo y del plan desplazado del paso anterior. Una red de política actuaría con una sola pasada hacia adelante y generalizaría entre estados, pero hay que entrenarla, y en la :numref:`sec_sac` hicieron falta miles de pasos para entrenar una mediante un crítico. ¿Puede la búsqueda entrenar la política en su lugar?

<!--en:9613b242-->
Iniciemos la búsqueda a partir del propio plan de la política. Sea el actor una red que asigna un par de torsión a cada estado, $\bar a_\theta(s)$. En el modelo, el plan del actor desde el estado $s$ es la secuencia de pares que elige a lo largo de su propia trayectoria predicha: $a_0 = \bar a_\theta(s)$, $\hat s_1$ a partir de $\hat f_\phi(s, a_0)$, $a_1 = \bar a_\theta(\hat s_1)$, y así sucesivamente durante $n$ pasos. `actor_plan` lo calcula para un lote de estados. `improve` entrega este plan a `plan` en lugar del plan anterior desplazado, con los mismos 500 candidatos y la misma perturbación, y devuelve el primer par del mejor candidato.

<!--en:28d65407-->
Dado que el propio plan del actor es uno de los candidatos, la búsqueda devuelve una acción cuyo plan tiene un retorno predicho al menos tan alto como el del plan del actor. Según el modelo y a lo largo de $n$ pasos, una búsqueda inicializada por una política nunca es peor que la propia política. Se trata del paso voraz de la iteración de políticas de la :numref:`subsec_vi_policy_iteration`, que elegía en cada estado una acción al menos tan buena como la de la política actual, juzgada según los propios valores de esta; aquí el criterio es la predicción del modelo durante los próximos 25 pasos. La garantía solo rige dentro del modelo y dentro del horizonte. Un modelo erróneo puede avalar una acción peor, y un plan que termina al cabo de 25 pasos no puede valorar lo que ocurre después.

<!--en:65cc1a75-->
### Destilación en el actor

<!--en:3fce70ae-->
Si la búsqueda mejora al actor, podemos entrenar al actor para que imite la búsqueda. Es la clonación de comportamiento (en inglés, behavior cloning) de la :numref:`sec_imitation`, con la búsqueda como experto: etiquetamos estados con `improve` y ajustamos por regresión el par de torsión del actor a esas etiquetas mediante un error cuadrático, ya que el par es continuo. El actor es `d2l.SquashedGaussianPolicy` de la :numref:`sec_sac`, una red de dos capas cuya media gaussiana se comprime mediante $c \tanh$ al intervalo de pares; entrenamos solo esa media comprimida $\bar a_\theta(s) = c \tanh \mu_\theta(s)$, donde $\mu_\theta$ es la media gaussiana como en aquella sección, que es lo que devuelve `act_greedy`. `make_actor` construye el actor con su optimizador Adam, y `distill` ejecuta 1000 pasos de Adam de esta regresión.

<!--en:9f7a3491-->
`distill_step` es un paso compilado de Adam de la regresión, vinculado al actor y a su optimizador una sola vez por llamada a `distill` mediante `nnx.cached_partial`, igual que `model_step` se vinculó al modelo.

<!--en:1da91b95-->
Cada ronda de `search_and_distill` (:numref:`fig_rl_search_distill`) reajusta el modelo, etiqueta con la búsqueda 200 estados almacenados elegidos al azar, destila estas etiquetas en el actor y recoge un episodio real actuando con búsqueda. El actor se entrena solo con las etiquetas de la ronda actual; las de rondas anteriores no se conservan. Actuar con búsqueda hace que cada episodio sea tan bueno como permiten el modelo y el actor actuales, de modo que los datos alcanzan los estados que visita un buen controlador. Con una red que además prediga el valor de cada estado, una búsqueda en árbol sobre jugadas discretas y un búfer que conserve los valores objetivo de la búsqueda a lo largo de muchas partidas, este bucle de actuar con búsqueda, etiquetado y destilación es el bucle de AlphaZero.

<!--en:1ac764e7-->
![Una ronda de búsqueda y destilación. El modelo se reajusta sobre todas las transiciones almacenadas; la búsqueda, inicializada por el actor, etiqueta 200 estados almacenados; el actor se ajusta por regresión a estas etiquetas; y un episodio real, recogido actuando con la búsqueda, aporta nuevas transiciones para la ronda siguiente.](../img/mdl-rl-search-distill.svg)

<!--en:38abf4f6-->
El bucle registra en cada ronda el retorno del episodio recogido con búsqueda y la puntuación del actor en solitario, sin ninguna búsqueda; al final evalúa la actuación con búsqueda en los diez inicios de prueba. Las dos curvas miden cosas distintas. La primera corresponde a un episodio de entrenamiento por ronda, desde el estado inicial que toque en ese episodio, de modo que varía tanto por el estado inicial como por el agente; un solo inicio difícil aparece como una caída. La segunda es la media sobre los diez inicios de prueba, la puntuación utilizada en el resto de esta sección.

<!--en:a6e5b741-->
Las ocho rondas parten de un episodio aleatorio, de modo que el actor de la ronda $r$ ha visto $200 r$ pasos reales. Ejecutamos tres semillas y representamos la mediana junto con el intervalo entre semillas:

<!--en:76c85a93-->
### Rondas de búsqueda y destilación

<!--en:371312e0-->
Al actuar con búsqueda, el agente levanta el péndulo en dos o tres rondas en cada una de las tres ejecuciones mostradas y, al cabo de ocho rondas, obtiene entre unos $-185$ y $-245$ puntos en los diez inicios, cerca del planificador con arranque en caliente anterior en la mayoría de las ejecuciones. El actor en solitario mejora en todas las ejecuciones: pasa de entre unos $-900$ y $-1{,}600$ tras la primera ronda a entre unos $-190$ y $-1{,}100$ tras la octava, aunque su puntuación puede caer en varios cientos de una ronda a la siguiente. La red ha aprendido parte de lo que sabe la búsqueda, pero al actuar sola se queda corta.

<!--en:889cc4d8-->
Estas ejecuciones no muestran por qué se queda corto, pero hay tres causas posibles. La primera es el cambio de distribución (en inglés, distribution shift) que la :numref:`sec_imitation` midió en el lago. Las etiquetas se extraen de los estados almacenados y, aparte del episodio aleatorio, son estados que visitó la búsqueda. Cuando actúa solo, un actor que imita la búsqueda de forma imperfecta se desvía hacia estados con pocas etiquetas, donde sus errores se acumulan. DAgger (:numref:`subsec_il_dagger`) corrigió esto en el lago al etiquetar los propios estados del aprendiz. La segunda causa es el tamaño del conjunto de entrenamiento: cada ronda entrena al actor con 200 etiquetas nuevas y descarta las anteriores, mientras que DAgger acumula sus etiquetas a lo largo de todas las rondas y AlphaZero conserva en un búfer los valores objetivo de la búsqueda. La tercera son las propias etiquetas: cada una es el primer par de torsión del mejor de 500 candidatos aleatorios, un valor objetivo ruidoso. El ejercicio :exref:`ex_model-based-dagger` separa las dos primeras causas. AlphaZero también realiza búsqueda en tiempo de prueba, de modo que su red solo necesita ofrecer un buen punto de partida para la búsqueda. Así, la búsqueda y la red se mejoran mutuamente: un mejor actor inicializa una mejor búsqueda, y una mejor búsqueda enseña al actor.

<!--en:ba12708c-->
### Transiciones imaginadas como datos

<!--en:8fc44cdd-->
Un modelo también puede alimentar a un algoritmo de aprendizaje sin planificador. Dyna :cite:`Sutton.1990` intercala pasos reales con actualizaciones sobre transiciones muestreadas del modelo, y la optimización de políticas basada en modelos (en inglés, model-based policy optimization, MBPO) :cite:`Janner.Fu.Zhang.ea.2019` aplica esta idea al actor-crítico suave: cada pocos cientos de pasos reajusta el modelo, despliega el actor actual dentro del modelo durante unos pocos pasos desde estados del búfer de repetición y llena la mayor parte de cada lote de entrenamiento con estas transiciones imaginadas (:numref:`fig_rl_branched_rollouts`). Los datos imaginados son tan abundantes como permita el cómputo. Sin embargo, los errores del modelo se introducen en los valores objetivo del crítico, y MBPO limita el error acumulado medido antes mediante despliegues cortos.

<!--en:433be11a-->
![Representación esquemática de despliegues ramificados. Los despliegues imaginados cortos (naranja, línea discontinua), aquí de tres pasos del modelo cada uno, parten de estados reales del búfer de repetición (azul), de modo que el error del modelo (la banda sombreada) solo se acumula durante unos pocos pasos. Un despliegue imaginado largo desde el primer estado (gris, línea punteada) se desvía de los datos.](../img/mdl-rl-branched-rollouts.svg)

<!--en:67e3c977-->
¿Reduce esto los pasos reales en Pendulum? Ejecutamos actor-crítico suave con la temperatura fijada en 0.2, diez pasos de gradiente por cada paso de interacción con el entorno y lotes compuestos por un 5 % de transiciones reales y un 95 % de transiciones imaginadas procedentes de despliegues de tres pasos, con un reajuste del modelo cada 250 pasos. En cinco semillas, su actor voraz alcanzó por primera vez una puntuación de $-200$ o superior al cabo de 1500 a 3000 pasos; sin el modelo, con las mismas diez actualizaciones por paso, tardó de 1500 a 2500. Estas ejecuciones emplearon otro conjunto de diez inicios fijos, desde los cuales un buen controlador pierde menos que desde los nuestros, por lo que alcanzan $-200$ antes que las ejecuciones citadas anteriormente. Con la misma razón de actualizaciones, las transiciones imaginadas no redujeron los pasos reales. Gran parte de lo que MBPO gana frente al actor-crítico suave con una actualización por paso puede provenir de las actualizaciones adicionales por paso real, que el búfer de repetición proporciona sin necesidad de modelo; un método sin modelo con una razón de actualizaciones alta y un ensamble de críticos para controlar la sobreestimación que provocan esas razones igualó la eficiencia muestral de MBPO :cite:`Chen.Wang.Zhou.ea.2021`. El ejercicio :exref:`ex_model-based-dyna` repite esta comparación. Un modelo aporta más valor allí donde lo empleó esta sección: para mirar hacia adelante antes de actuar y para convertir la búsqueda en una política. Los ensambles de modelos que saben dónde tienen incertidumbre, los modelos sobre un estado latente aprendido y las búsquedas que terminan en un valor aprendido llevan estas ideas más lejos; la :numref:`sec_deep_rl-further-reading` los describe.

<!--en:771073f7-->
Ahora podemos ajustar un modelo de la dinámica a partir de unos pocos cientos de pasos, planificar con él y enseñar a una política lo que encuentra la búsqueda. En cada paso se confió en el modelo solo allí por donde habían pasado sus propios episodios y solo durante 25 pasos, y esa confianza se podía poner a prueba actuando y reajustando. La :numref:`sec_offline` elimina la posibilidad de actuar: los datos son un registro fijo y nada de lo que prometan un modelo o una función de valor fuera de ese registro se puede comprobar.

<!--en:30ac03ff-->
## Resumen

<!--en:ff792294-->
Una transición registra cómo evoluciona el entorno, y una red ajustada a las transiciones por mínimos cuadrados, $\hat f_\phi(s, a) \to (\hat s', \hat r)$, extiende el modelo por recuento del lago a estados continuos. Sus errores a un paso son pequeños, pero se acumulan a lo largo de un despliegue y resultan grandes en las regiones que los datos nunca visitaron. El control predictivo basado en modelos busca secuencias de pares de torsión en el modelo, ejecuta el primer par y vuelve a planificar en el paso siguiente. Con arranque en caliente, un planificador construido a partir de uno a tres episodios levanta el péndulo tras unos pocos cientos de pasos reales, allí donde el actor-crítico suave necesitó miles, a cambio de miles de evaluaciones del modelo por cada acción. Una búsqueda inicializada con una política nunca predice un retorno inferior al de esa política, por lo que la mejora, y ajustar el actor por regresión sobre las acciones de la búsqueda transfiere parte de esa mejora. Sin embargo, al actuar solo, el actor queda rezagado. Sus etiquetas se concentran sobre todo en los estados de la búsqueda, son escasas por ronda y resultan ruidosas, y estas ejecuciones no revelan cuál de los tres factores importa más. Emplear transiciones imaginadas como datos de entrenamiento no redujo los pasos reales del actor-crítico suave cuando se igualó el número de actualizaciones por paso.

<!--en:2294243a-->
## Ejercicios

<!--en:da6d42b2-->
1. [code] **Profundidad del plan.** El planificador mira $n = 25$ pasos hacia adelante.
    1. Antes de ejecutar nada, use las dos tablas de error de esta sección para
       predecir qué ocurre con la puntuación de prueba con $n = 10$ y con
       $n = 50$, conservando los 500 candidatos.
    1. Ejecute `mpc_run` con ambas profundidades para tres semillas y compare
       las puntuaciones tras 600 pasos reales con las obtenidas para $n = 25$.
    1. Levantar el péndulo desde la parte inferior requiere unas cuantas decenas
       de pasos de bombeo. Explique el resultado para $n = 10$ según lo que sus
       retornos predichos pueden y no pueden distinguir, y el resultado para
       $n = 50$ a partir de las tablas de error. ¿Cómo cambia el costo de una
       acción con $n$?
   :exlabel:`ex_model-based-horizon`

<!--en:03aeb26d-->
1. [code] **Cantidad de datos aleatorios.** Las semillas 3 y 4 necesitaron los
   propios episodios fallidos del planificador antes de que el modelo cubriera
   el semicírculo superior.
    1. Para ambas semillas, ajuste el modelo a uno, dos y cinco episodios
       aleatorios. Indique el punto más alto que alcanzó el péndulo en los datos
       (el mayor valor de $\cos\vartheta$) y el error a 25 pasos de cada modelo
       a lo largo de los episodios del planificador, como en la tabla de
       cobertura.
    1. ¿Cuántos episodios aleatorios necesita un planificador construido solo a
       partir de datos aleatorios para levantar el péndulo desde la mayoría de
       los estados iniciales de prueba? Compare esa cifra con los 600 pasos que
       necesitaron los propios episodios del planificador y explique la
       diferencia.
   :exlabel:`ex_model-based-data`

<!--en:c333293f-->
1. [code] **El método de entropía cruzada.** El *método de entropía cruzada*
   :cite:`Rubinstein.Kroese.2004` repite el disparo aleatorio varias veces por
   acción y reajusta la distribución de muestreo a los mejores candidatos.
    1. Modifique `plan` para que ejecute cinco rondas: tras cada una, fije la
       media y la desviación estándar de cada par de torsión del plan en las de
       los 50 mejores de los 500 candidatos, y extraiga los siguientes 500 de
       esa distribución gaussiana.
    1. Compare las puntuaciones de prueba tras 600 pasos reales y el número de
       evaluaciones del modelo por acción con los del disparo aleatorio con
       arranque en caliente de esta sección.
    1. Ejecute el método sin arranque en caliente, partiendo en cada paso de una
       media de par cero y una desviación estándar de $c$. ¿Sustituye el
       refinamiento dentro de un paso al refinamiento entre pasos?
   :exlabel:`ex_model-based-cem`

<!--en:8f002f2a-->
1. [code] **El desacuerdo como señal de confianza.** ● Un ensamble de modelos
   puede indicar dónde no tiene certeza :cite:`Chua.Calandra.McAllister.ea.2018`.
    1. Para las semillas 3 y 4, ajuste tres modelos con semillas distintas al
       episodio aleatorio. A lo largo de los episodios del planificador, compare
       el desacuerdo de los tres modelos (la desviación estándar de sus ángulos
       predichos) con el error de su predicción media tras 1, 5 y 25 pasos.
       ¿Predice un gran desacuerdo un error grande?
    1. Puntúe cada candidato en `plan` con el retorno medio predicho por los
       tres modelos menos $\kappa$ veces el desacuerdo sumado a lo largo de sus
       pasos, para $\kappa \in \{0, 1, 10\}$. ¿Cómo cambia el primer episodio de
       MPC de las semillas 3 y 4?
    1. Repita el apartado b con $-\kappa$, una bonificación por el desacuerdo.
       ¿Qué signo conviene a un agente que aún puede recoger datos y cuál a uno
       que no puede?
   :exlabel:`ex_model-based-ensemble`

<!--en:33616801-->
1. [code] **Etiquetas en los propios estados del actor.** ● El bucle de esta
   sección recoge sus episodios mediante la búsqueda y entrena el actor en cada
   ronda solo con las 200 etiquetas de esa ronda.
    1. Siga recogiendo episodios con la búsqueda, pero agregue las etiquetas:
       añada los estados y pares de torsión etiquetados de cada ronda a un único conjunto
       creciente y destile el actor sobre todo el conjunto. Ejecute cinco
       semillas y compare las puntuaciones del actor por ronda con las de esta
       sección.
    1. Ahora recoja el episodio de cada ronda solo con el actor,
       `actor.act_greedy`, etiquete los estados de los episodios del actor con
       `improve` y agregue las etiquetas como en el apartado (a). Este es el
       método DAgger de la :numref:`sec_imitation`, con la búsqueda como
       experto. ¿Cuál de las tres versiones produce el actor más estable y qué
       indica la comparación sobre las causas mencionadas en el texto?
    1. En algunas semillas la versión con DAgger puede no lograr levantar nunca
       el péndulo. Inspeccione los datos de una ejecución así y explique el
       fallo con la tabla de cobertura de esta sección. ¿Cómo se podrían
       combinar las dos formas de recoger datos?
   :exlabel:`ex_model-based-dagger`

<!--en:f1707e36-->
1. [extended] **Transiciones imaginadas para el actor-crítico suave.** ●● La
   optimización de políticas basada en modelos :cite:`Janner.Fu.Zhang.ea.2019`
   entrena el actor-crítico suave con transiciones imaginadas por un modelo.
    1. Copie `train_sac` de la :numref:`sec_sac` en su cuaderno. Tras el
       calentamiento, cada 250 pasos de interacción con el entorno, reajuste un
       `DynamicsModel` sobre el búfer de repetición y simule tres pasos del
       actor actual en el modelo a partir de 2000 estados extraídos del búfer.
       Guarde las transiciones imaginadas de los últimos cuatro reajustes en un
       segundo `d2l.ReplayBufferC` y extraiga de él el 95 % de cada lote.
    1. Con diez actualizaciones por paso de interacción con el entorno, ejecute
       cinco semillas durante 4000 pasos y evalúe el actor voraz en los diez
       estados iniciales de prueba cada 250 pasos. Ejecute la variante de
       control (el mismo bucle sin el modelo) con las mismas semillas. Indique
       el primer paso en el que cada ejecución alcanza una puntuación de $-200$
       o superior.
    1. ¿Por qué la variante de control debe usar el mismo número de
       actualizaciones por paso de interacción con el entorno? Repita ambas
       variantes con una actualización por paso e interprete la diferencia.
    1. Cambie la longitud de los despliegues a un paso y a diez
       pasos. ¿Qué resultado predice la tabla de error de esta sección y qué
       observa?
   :exlabel:`ex_model-based-dyna`

<!--en:499cb71b-->
1. [code] **Anticipación con una función de valor.** El planificador de esta
   sección suma recompensas a lo largo de un horizonte fijo e ignora lo que
   ocurre después. Con una función de valor, el horizonte puede ser de un solo
   paso.
    1. En CartPole, ajuste un `DynamicsModel` con un estado de cuatro
       dimensiones a 5000 transiciones de acciones aleatorias; deje que el
       ángulo del poste y la posición del carro decidan la terminación según la
       regla conocida de CartPole.
    1. Entrene la DQN de la :numref:`sec_dqn` durante 10 000 pasos y actúe de
       forma voraz de dos maneras: mediante $\operatorname{argmax}_a Q(s, a)$ y
       mediante la anticipación a un paso $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$.
       Compare los retornos a lo largo de 20 episodios para cinco semillas.
    1. Repita el experimento tras 40 000 pasos de entrenamiento. ¿Cuándo ayuda
       la anticipación y cuándo pesan más los errores del modelo que lo que esta
       aporta?
   :exlabel:`ex_model-based-cartpole`

<!--en:1353574c-->
[Discusiones](https://d2l.discourse.group/t/36872)

<!--en:b5ae5fe4-->
RL profundo basado en modelos: modelos del mundo aprendidos y planificación<br>**regresión de la dinámica · acumulación de error en despliegues · MPC por disparo aleatorio · arranques en caliente · destilación de políticas · Dyna y MBPO**

<!--en:8c9c520e-->
::: {.slide title="Por qué cada transición enseña más que un valor escalar"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:28787bf3-->
- **Señal de supervisión más rica:** SAC sin modelo solo extrae un valor objetivo escalar 1D para el crítico $y_t \in \mathbb{R}$ en cada paso, mientras que un modelo del mundo ajusta la regresión sobre el vector físico completo 4D $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$.

<!--en:80dde352-->
- **De miles de pasos a cientos:** Planificar con un modelo de dinámica aprendido $\hat{f}_\phi$ levanta Pendulum tras solo **1 a 3 episodios ($200$-$600$ pasos reales)**.

<!--en:6769363b-->
::: {.slide title="Ajuste de un modelo neuronal de dinámica por mínimos cuadrados"}

<!--en:ddf4a183-->
[Regresión del modelo del mundo]{.kicker}

<!--en:c095ae31-->
- **1. Predecir incrementos de estado ($s' - s$):** En $\Delta t = 0.05\text{ s}$, $s' \approx s$; predecir el residuo $\Delta s = s' - s$ con una conexión de salto $\hat{s}' = s + \Delta\hat{s}$ concentra la capacidad en el cambio.

<!--en:5af98b90-->
- **2. Estandarización por coordenadas:** Estandarizar cada dimensión de entrada y de valor objetivo evita que la recompensa de alta varianza $r \in [-16.2, 0]$ domine la pérdida $L_2$.

<!--en:333f94f6-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel" only="pytorch"}

<!--en:2faeb046-->
[Implementación del modelo]{.kicker}

<!--en:94fac2ce-->
`DynamicsModel` emplea un MLP de 2 capas con $64$ unidades suaves `SiLU` y guarda los estadísticos de estandarización del conjunto de datos $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ directamente dentro del módulo:

<!--en:67352da1-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel (cont.)" only="pytorch"}

<!--en:2faeb046-2-->
[Implementación del modelo]{.kicker}

<!--en:fddc0747-->
`forward` devuelve la salida de la red a las unidades de los datos, y `make_model` empareja el modelo con su optimizador Adam:

<!--en:6755f4f1-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel (ajuste)" only="pytorch"}

<!--en:2faeb046-3-->
[Implementación del modelo]{.kicker}

<!--en:97c9eb9a-->
`fit_model` copia los estadísticos de los datos en el módulo y luego ajusta la red por regresión sobre entradas y valores objetivo estandarizados:

<!--en:1acc68c7-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel" only="jax"}

<!--en:2faeb046-4-->
[Implementación del modelo]{.kicker}

<!--en:94fac2ce-2-->
`DynamicsModel` emplea un MLP de 2 capas con $64$ unidades suaves `SiLU` y guarda los estadísticos de estandarización del conjunto de datos $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ directamente dentro del módulo:

<!--en:80e846b1-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel (cont.)" only="jax"}

<!--en:2faeb046-5-->
[Implementación del modelo]{.kicker}

<!--en:683e3592-->
`__call__` devuelve la salida de la red a las unidades de los datos; `make_model` y la función compilada `model_step` preparan el entrenamiento:

<!--en:134ad584-->
::: {.slide title="Arquitectura y estandarización de DynamicsModel (ajuste)" only="jax"}

<!--en:2faeb046-6-->
[Implementación del modelo]{.kicker}

<!--en:97c9eb9a-2-->
`fit_model` copia los estadísticos de los datos en el módulo y luego ajusta la red por regresión sobre entradas y valores objetivo estandarizados:

<!--en:cc82c449-->
::: {.slide title="Exactitud a un paso en un único episodio aleatorio"}

<!--en:a61e0fed-->
[Verificación a un paso]{.kicker}

<!--en:33cd0acb-->
Ajuste de `DynamicsModel` durante $1{,}000$ pasos de Adam en solo **un episodio aleatorio ($200$ transiciones)** e inspección de la transición $i = 100$ en unidades físicas:

<!--en:4871c124-->
En el paso 100 ($\vartheta = -160.2^\circ$, $\dot\vartheta = 5.69\text{ rad/s}$), el péndulo gira $15.6^\circ$ en $0.05\text{ s}$; el modelo aprendido predice el ángulo siguiente con un error inferior a **$0.4^\circ$** ($0.30^\circ$-$0.39^\circ$) y la recompensa ($-11.05$) con un error menor de $0.25$.

<!--en:731181f5-->
::: {.slide title="Despliegues autorregresivos y acumulación del error del modelo" layout="tight"}

<!--en:28e5bcb8-->
[El cuello de botella del horizonte]{.kicker}

<!--en:83b7e4fc-->
Para evaluar una secuencia candidata de $n = 25$ pares de torsión, el modelo debe desplegarse de forma **autorregresiva** (en lazo abierto), realimentando cada estado predicho $\hat{s}_{t+1}$ como entrada del paso $t+1$:

<!--en:fa8b13f1-->
::: {.slide title="Despliegues autorregresivos y acumulación del error del modelo (cont.)" layout="tight"}

<!--en:28e5bcb8-2-->
[El cuello de botella del horizonte]{.kicker}

<!--en:2312bad6-->
- **Por qué se acumulan los errores:** El modelo se entrenó solo con estados reales, nunca con sus propias predicciones ligeramente perturbadas; un pequeño error de ángulo altera el par de torsión gravitatorio predicho, lo que perturba la velocidad y se amplifica a lo largo de $k = 10 \to 25$ pasos.

<!--en:e04077ab-->
::: {.slide title="Disparo aleatorio: ordenación de candidatos en imaginación"}

<!--en:e9bc7091-->
[Planificación mediante búsqueda]{.kicker}

<!--en:a681c76d-->
En el estado $s$, el **disparo aleatorio** extrae $J$ secuencias candidatas de acciones $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$, simula las $J$ secuencias en paralelo mediante $\hat{f}_\phi$ y evalúa cada una por su retorno predicho a $n$ pasos $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$:

<!--en:012c49bc-->
**Ordenación frente a calibración:** Desde el estado de reposo en la parte inferior ($\vartheta = \pi$, donde permanecer inmóvil 25 pasos pierde $-247$), el modelo sobreestima todas las secuencias en $40$-$70$ puntos porque el episodio aleatorio de entrenamiento pasó rápido por abajo; aun así, **ordena en primer lugar la mejor secuencia real**.

<!--en:8c83d980-->
::: {.slide title="MPC de horizonte móvil con arranque en caliente desplazado"}

<!--en:18a88977-->
[Control predictivo basado en modelos]{.kicker}

<!--en:76c88157-->
- **Ejecución con horizonte móvil (MPC, §{sec_optimal_control}):** Al igual que en el MPC analítico de §{sec_optimal_control}, ejecutar *solo el primer par* $a_0^\star$ del plan ganador de 25 pasos, observar el siguiente estado real $s_{t+1}$ y volver a planificar desde cero, lo que evita que los errores del modelo en lazo abierto se acumulen a lo largo de la trayectoria real.

<!--en:1d047627-->
- **Búsqueda con arranque en caliente:** En lugar de extraer 500 secuencias aleatorias nuevas en el paso $t+1$, desplazar 1 paso hacia adelante el plan ganador del paso $t$, añadir $0$ al final y perturbarlo con ruido gaussiano ($\sigma = c = 2$, conservando el plan desplazado sin perturbar como candidato $0$).

<!--en:78236320-->
::: {.slide title="Implementación de la búsqueda vectorizada por disparo aleatorio"}

<!--en:20522ea4-->
[Implementación de la búsqueda]{.kicker}

<!--en:31af908f-->
Para un lote de $B$ estados, `plan` perturba una secuencia inicial de acciones de $n$ pasos en `num_cand = 500` candidatos (conservando la secuencia sin perturbar en el índice $0$), recorta los pares a $[-c, c]$ y evalúa los $B \times 500 \times 25$ pasos en una sola llamada por lotes a `rollout_model`:

<!--en:8194af88-->
::: {.slide title="Implementación de MPC de horizonte móvil con arranque en caliente"}

<!--en:1efc0615-->
[Controlador MPC]{.kicker}

<!--en:6b17dfb6-->
`mpc` guarda en una clausura el plan ganador del paso anterior, lo desplaza un paso hacia adelante (`plans[:, 1:]` seguido de un par nulo) y ejecuta solo el primer par `plans[:, 0]` del plan recién refinado:

<!--en:a96316e4-->
En 5 semillas a los 600 pasos reales, el arranque en caliente mejora los retornos de prueba sobre 10 inicios de $[-555, -165]$ (disparo aleatorio nuevo en cada paso) a **$[-155, -115]$**.

<!--en:3fd1ee39-->
::: {.slide title="Levantamiento de Pendulum en 200 a 600 pasos de interacción con el entorno"}

<!--en:d4dc47ef-->
[Levantamiento en pocos episodios]{.kicker}

<!--en:2216ffb8-->
Partiendo de 1 episodio aleatorio (200 pasos), `mpc_run` alterna entre reajustar el modelo con todas las transiciones recogidas, evaluar el planificador MPC en 10 inicios fijos de prueba y recoger 1 episodio nuevo con MPC:

<!--en:bef7598e-->
- **Benchmark de 10 inicios (techo $\approx -170$):** A los **600 pasos reales (3 episodios)**, todas las semillas obtienen entre $-165$ y $-215$, y 3 de las 5 semillas ya levantan el péndulo tras el **único episodio aleatorio (200 pasos)**.

<!--en:4cd58738-->
::: {.slide title="Extrapolación fuera del soporte y autocorrección"}

<!--en:969f6682-->
[Análisis de cobertura]{.kicker}

<!--en:95c572e4-->
¿Por qué las semillas 3 y 4 obtuvieron $\sim -1{,}500$ tras el primer episodio aleatorio (200 pasos) pero tuvieron éxito a los 600 pasos? Evaluar el modelo de 200 pasos a lo largo de las trayectorias *posteriores* de levantamiento del planificador revela la causa:

<!--en:62400eca-->
**Exploración implícita por optimismo del modelo:** En las semillas 3 y 4, el episodio aleatorio inicial nunca elevó el péndulo por encima de la horizontal, por lo que el modelo de 200 pasos tuvo **errores de $40^\circ$-$72^\circ$ en 5 pasos** en el semiplano superior. Sin embargo, incluso un intento fallido de MPC impulsa el péndulo hacia esos ángulos superiores no visitados y registra la física real en esa zona, de modo que el siguiente reajuste funciona.

<!--en:634ba532-->
::: {.slide title="Experiencia frente a cómputo: planificador MPC frente a SAC"}

<!--en:cb9ed94c-->
[Compromiso de sistemas]{.kicker}

<!--en:225829ee-->
- **Planificador MPC con arranque en caliente:** Resuelve Pendulum en **$200$-$800$ pasos reales**, pero evalúa $500 \times 25 = 12{,}500$ llamadas al modelo ($\sim\text{ms}$) en cada paso de control en tiempo de prueba.

<!--en:b5474f30-->
- **SAC sin modelo (`UTD = 1` a `10`):** Necesita **$1{,}600$-$7{,}500$ pasos reales**, pero ejecuta una sola pasada hacia adelante del actor ($\sim\mu\text{s}$) en tiempo de prueba al amortizar la planificación en los pesos $\theta$ de la política.

<!--en:74390922-->
::: {.slide title="La búsqueda como operador de mejora de políticas"}

<!--en:869634f4-->
[Búsqueda inicializada por el actor]{.kicker}

<!--en:2cb82625-->
- **Mejora monótona dentro de $\hat{f}_\phi$:** Inicializar el candidato $0$ de `plan` con el propio despliegue sin perturbar del actor garantiza que el candidato ganador alcance un retorno predicho al menos tan alto como el del plan del actor.

<!--en:c1e414c0-->
::: {.slide title="Destilación de etiquetas de búsqueda en una red de actor" layout="tight"}

<!--en:383a7832-->
[Destilación de políticas]{.kicker}

<!--en:904e23d8-->
- **Amortización de la búsqueda en $\pi_\theta$:** Ajustar por regresión la media determinista del actor $c\tanh\mu_\theta(s)$ a las acciones de búsqueda de 500 candidatos `improve(model, actor, obs)` mediante pérdida $L_2$ (`distill`).

<!--en:4abed4e7-->
::: {.slide title="Destilación de etiquetas de búsqueda en una red de actor (código)" layout="tight"}

<!--en:383a7832-2-->
[Destilación de políticas]{.kicker}

<!--en:9c32c6e1-->
::: {.slide title="Búsqueda y destilación iteradas (bucle de AlphaZero)"}

<!--en:c3adfeb8-->
[Búsqueda y destilación]{.kicker}

<!--en:6f2edf6c-->
- Cada ronda de `search_and_distill` reajusta $\hat{f}_\phi$, etiqueta 200 estados del búfer con la búsqueda inicializada por el actor `improve`, ajusta por regresión $\bar{a}_\theta(s)$ a esas etiquetas (`distill`) y recoge 1 episodio actuando con búsqueda.

<!--en:1db86e1f-->
- **Actuación con búsqueda (azul):** Levanta el péndulo de forma fiable en $2$-$3$ rondas ($400$-$600$ pasos).

<!--en:51ccdfcb-->
- **Actor en solitario (naranja):** Mejora desde $-1{,}400$ hacia $-200$, pero queda por detrás de la búsqueda en línea debido al cambio de covariables (imitación sin agregación de DAgger) y al ruido de las etiquetas de disparo con 500 muestras.

<!--en:b3118d92-->
::: {.slide title="Dyna y MBPO: transiciones imaginadas frente a UTD alto"}

<!--en:616b1f09-->
[Datos generados por el modelo]{.kicker}

<!--en:f5ba1b7a-->
- **Despliegues ramificados cortos (Janner et al., 2019):** Ramificar despliegues de $k = 3$ pasos desde estados reales del búfer dentro de $\hat{f}_\phi$ para que los datos sintéticos permanezcan anclados cerca de la distribución real de estados sin deriva a largo plazo.

<!--en:df39a631-->
- **Ablación con UTD igualado (estas ejecuciones):** Con `UTD = 10` igualado, los lotes con un $95\%$ de datos imaginados tardaron $1{,}500$-$3{,}000$ pasos reales en alcanzar $-200$ y la repetición real sola tardó $1{,}500$-$2{,}500$: el modelo no redujo los pasos reales. Un ensamble de críticos sin modelo con UTD alto (REDQ, Chen et al., 2021) también igualó a MBPO.

<!--en:c0964c46-->
::: {.slide title="Repaso de conceptos: horizontes, deltas y ensambles"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d319f8f5-->
Razonar estas tres preguntas de diseño basado en modelos:

<!--en:5310b0cb-->
1. **Compromiso del horizonte de planificación:** En Pendulum ($\Delta t = 0.05\text{ s}$), ¿qué falla si se acorta el horizonte del disparo aleatorio de $n = 25$ a $n = 5$, y qué falla si se alarga a $n = 100$?

<!--en:aff39415-->
2. **¿Por qué predecir deltas de estado?** ¿Por qué se entrena el MLP para predecir residuos estandarizados $(s' - s)/\sigma_{\Delta s}$ en lugar de predecir $s'$ directamente en coordenadas sin transformar?

<!--en:8fb40609-->
3. **Ensambles de modelos:** Si se entrena un ensamble de $M = 5$ redes de dinámica $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ desde distintas inicializaciones aleatorias con el único episodio aleatorio de la semilla 4, ¿dónde discreparán más sus predicciones?

<!--en:557b98b6-->
**Respuestas:**

<!--en:8e1a8e21-->
1. Con **$n = 5$ ($0.25\text{ s}$)**, el planificador es demasiado miope para ver que bombear energía abajo rinde frutos $20$ pasos después cerca de la vertical; con **$n = 100$ ($5.0\text{ s}$)**, los errores acumulados en lazo abierto convierten las recompensas predichas tardías en puro ruido.

<!--en:d84aa0c0-->
2. Cuando $\Delta t = 0.05\text{ s}$, $s' \approx s$, por lo que la predicción directa dedica la mayor parte de su capacidad a aprender la aplicación identidad $s' = s$, y el MSE sin estandarizar queda dominado por la recompensa $r \in [-16, 0]$ ($\text{var} \sim 20$) frente a $\Delta\cos\vartheta$ ($\text{var} \sim 0.01$).

<!--en:2b0b516e-->
3. Las 5 redes coinciden estrechamente en el semicírculo inferior (donde se encuentran los datos de entrenamiento) y **discrepan con fuerza en el semicírculo superior no visitado**, lo que convierte la varianza del ensamble en una señal eficaz de incertidumbre epistémica (PETS; Chua et al., 2018).

<!--en:96b6f310-->
::: {.slide title="Resumen: aprendizaje por refuerzo profundo basado en modelos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:19c02b26-->
| Método / Componente | Mecanismo matemático | Ventaja principal | Limitación principal |

<!--en:17cd8704-->
| **MLP de deltas de estado ($\hat{f}_\phi$)** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | Aprende la física global a partir de $200$ pasos | Error acumulado en despliegues de $k$ pasos |

<!--en:cd69d0f4-->
| **MPC por disparo aleatorio** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$, ejecutar solo $a_0^\star$ | La replanificación evita la acumulación de errores | Alto cómputo en tiempo de prueba ($J \times n$ llamadas al modelo) |

<!--en:ff913187-->
| **Arranque en caliente desplazado** | Centrar candidatos en $A^\star_{1:n}$ del paso $t-1$ | Conserva buenos planes multipaso a lo largo del tiempo | Puede quedar atrapado en modos locales de trayectoria |

<!--en:c38d41a2-->
| **Destilación de la búsqueda** | Ajustar por regresión $\bar{a}_\theta(s)$ a `improve(s)` inicializado por el actor | Inferencia rápida $O(1)$ de la política en tiempo de prueba | Cambio de covariables si no se agregan etiquetas (DAgger) |

<!--en:a09c3c17-->
| **Despliegues de Dyna / MBPO** | Entrenar al crítico con despliegues cortos de $k$ pasos en el modelo | Multiplica los datos para las actualizaciones del crítico | Un `UTD` igualado con repetición real suele rendir igual de bien |
