<!--en:0984934b-->
# Métodos actor-crítico y retornos multipaso

<!--en:e10976f8-->
El agente de la :numref:`sec_deeprl` aprende a equilibrar el péndulo, pero lo hace tarde. Cada actualización espera a que concluyan ocho episodios completos, hasta 4000 pasos de equilibrio, y solo entonces evalúa, para cada acción, si el resto del episodio salió mejor de lo esperado. El agente de Q-learning de la :numref:`sec_qlearning` no necesitaba tanta paciencia: modificaba un elemento de la tabla tras cada transición y empleaba su propia estimación de lo que seguía en lugar del resto del episodio. ¿Puede un agente de gradiente de política aprender del mismo modo?

<!--en:4943fe0b-->
Sí puede, y la pieza que necesita ya está disponible. El nivel de referencia (en inglés, baseline) aprendido $\hat{V}$ de la :numref:`sec_deeprl` se entrena para predecir la recompensa futura acumulada (en inglés, reward-to-go), es decir, la suma descontada de las recompensas posteriores a un estado. Si logra predecir el resto del episodio, el agente no tiene que esperar a que termine: una sola recompensa más la predicción en el estado siguiente pueden sustituir la cola muestreada. La política pasa a ser el *actor* y la estimación de valor, su *crítico*. :citet:`Barto.Sutton.Anderson.1983` construyeron el primer par de este tipo precisamente para este problema del carro y el péndulo, y el «elemento crítico adaptativo» de su artículo dio nombre al crítico.

<!--en:5053891f-->
Esta sustitución intercambia la aleatoriedad del futuro por el error del crítico. En esta sección analizamos ese compromiso: qué puede indicar al actor una sola transición, qué parte de la cola muestreada conviene conservar y cómo resulta ese equilibrio en CartPole, donde el error del crítico acaba pesando más que la varianza que elimina. La mayoría de los métodos del resto del capítulo incorporan algún tipo de crítico, y el estimador que construimos aquí, una mezcla geométrica de objetivos de un paso y de muchos pasos, es el que utiliza PPO.

<!--en:1561e3e6-->
Mantenemos la tarea y el agente de la :numref:`sec_deeprl`. El estado de CartPole consta de cuatro números: la posición y la velocidad del carro, junto con el ángulo y la velocidad angular del péndulo. Sus dos acciones empujan el carro hacia la izquierda o hacia la derecha; cada paso con el péndulo erguido otorga una recompensa de $1$, y el episodio se interrumpe a los 500 pasos, de modo que el mayor retorno posible es 500. El factor de descuento es $\gamma = 0.99$. El agente es `ActorCritic.mlp`, formado por una red de política y una red de valor con una capa oculta de 64 unidades cada una, y cada red con su propio optimizador Adam. Las ejecuciones de entrenamiento principales de esta sección constan de 150 actualizaciones de ocho episodios cada una, hasta 600 000 pasos de interacción con el entorno. El nuevo hiperparámetro `critic_steps` fija el número de pasadas de regresión del crítico por lote, y `grad_clip` acota la norma del gradiente del actor; ambos se explican junto con el bucle de entrenamiento.

<!--en:43e6495a-->
## La ventaja de diferencia temporal

<!--en:747d6f24-->
### Bootstrapping de la recompensa futura acumulada

<!--en:ab8eec65-->
Para ver qué puede sustituir el crítico, escribamos un paso de la recompensa futura acumulada:

<!--en:019d352c-->
El nivel de referencia aprendido se ajusta por regresión hacia la recompensa futura acumulada, de modo que $\hat{V}(s_{t+1})$ predice exactamente la magnitud que muestrea $\hat{G}_{t+1}$. En lugar de esperar a la muestra, la sustituimos por la predicción: $\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$. El peso del score en el paso $t$ era $\hat{G}_t - \hat{V}(s_t)$; tras la sustitución pasa a ser

<!--en:9d170512-->
con $\hat{V}(s_{t+1}) = 0$ cuando $s_{t+1}$ es terminal. Este *error de diferencia temporal* (en inglés, temporal-difference error, TD) compara dos predicciones del mismo retorno: una hecha en $s_t$ y otra hecha un paso después, ya con una recompensa real.

<!--en:2901c000-->
El error TD de la :numref:`sec_qlearning` tenía la misma forma con una diferencia. Q-learning aplica bootstrap sobre la mejor continuación, $\max_{a'} \hat{Q}(s', a')$, porque estima los valores óptimos; aquí el bootstrap es el propio valor de continuación de la política actual, como en el objetivo de SARSA de aquella sección. La máscara de terminación sigue a `terminated` y no a `truncated`: un límite de tiempo detiene la observación sin poner fin a la tarea, de modo que el valor del estado en el corte no es cero (:numref:`sec_mdp`). La función `td_target` calcula el valor objetivo $r_t + \gamma \hat{V}(s_{t+1})$ para cada transición de un `Batch`, el registro plano de transiciones y límites de episodio que rellena `d2l.rollout` (:numref:`sec_policygradient`), a partir de cualquier función que asigne valores a los estados. Devuelve un array de NumPy, por lo que el gradiente del crítico no fluye a través del valor objetivo.

<!--en:d864a1b0-->
Al igual que en el estimador de recompensa futura acumulada de la :numref:`sec_baselines`, la actualización del actor omite el factor $\gamma^t$ que descontaría los pasos tardíos de un episodio respecto a los iniciales.

<!--en:8cc3e9a3-->
### Una transición a mano

<!--en:4f71f245-->
Tres números bastan para ver qué indica el nuevo peso. Supongamos que el crítico predice $100$ en todos los estados, es decir, el valor $1/(1-\gamma)$ de mantener el equilibrio indefinidamente con $\gamma = 0.99$. En un paso en el que el péndulo sigue erguido, $\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$: el paso resultó tal como se predijo y la acción elegida ni se refuerza ni se penaliza. En el paso en el que el péndulo cae, el episodio termina, el bootstrap se enmascara y $\delta_t = 1 - 100 = -99$: la acción que provocó el final del episodio se penaliza con fuerza.

<!--en:0fd3af25-->
Un crítico recién inicializado predice valores cercanos a $0$ en todos los estados. En ese caso, cada paso produce $\delta_t \approx 1$, tanto si la acción mantuvo el péndulo erguido como si lo dejó caer. Todas las acciones elegidas se refuerzan en la misma medida, y el actor apenas aprende hasta que el crítico logra distinguir ambos casos.

<!--en:9f08753e-->
### Un crítico exacto proporciona la ventaja

<!--en:27fec17d-->
Con un crítico perfecto, el error TD estima la misma magnitud que el peso de Monte Carlo. Supongamos por un momento que $\hat{V} = V^\pi$. El valor de acción satisface $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$, la ecuación de Bellman de la :numref:`sec_valueiter` escrita en función de $V^\pi$. Por tanto, al promediar la :eqref:`eq_td_error_v` sobre el estado siguiente se obtiene

<!--en:ec8ef3cc-->
El miembro derecho es la ventaja $A^\pi(s_t, a_t)$, que mide cuánto mejor es la acción tomada que el promedio de la política en ese estado. El nivel de referencia aprendido de la :numref:`sec_baselines` la estimaba con $\hat{G}_t - \hat{V}(s_t)$. Una sola transición, con una recompensa y dos evaluaciones del crítico, proporciona una muestra insesgada de la ventaja, allí donde el peso de Monte Carlo necesitaba todo el resto del episodio.

<!--en:c7d73386-->
Durante el entrenamiento, $\hat{V}$ no coincide con $V^\pi$, y entonces $\delta_t$ es una estimación sesgada de la ventaja. La identidad de media cero de la :numref:`sec_baselines` establece que cualquier cantidad fijada antes de elegir la acción puede restarse del peso sin alterar la media del gradiente. Esto cubre a $\hat{V}(s_t)$, que solo depende del estado actual, pero no a $\hat{V}(s_{t+1})$, que depende de la acción a través del estado siguiente. Así, el error del crítico en los estados a los que conducen las acciones entra en la actualización en forma de sesgo (ejercicio :exref:`ex_actor-critic-why-baseline-argument-does`). Este sesgo se suma a la desviación que ya introduce la omisión de $\gamma^t$ (:numref:`sec_baselines`).

<!--en:96072dab-->
La propia actualización del crítico es una evaluación de políticas muestreada. La evaluación de políticas de la :numref:`sec_valueiter` aplicaba la actualización de esperanza de Bellman, cuyo punto fijo es $V^\pi$. Ajustar por regresión $\hat{V}(s_t)$ hacia $r_t + \gamma \hat{V}(s_{t+1})$ sustituye esa esperanza por una sola transición muestreada, del mismo modo que Q-learning sustituía la actualización de optimalidad por una muestra. El crítico estima el valor de la política actual y el actor mejora la política respecto a esa estimación, de modo que los métodos actor-crítico constituyen una forma aproximada de la iteración generalizada de políticas de la :numref:`sec_valueiter`. Como el objetivo de regresión contiene a la propia $\hat{V}$, el gradiente se calcula a través de la predicción $\hat{V}(s_t)$ y no a través del objetivo. Esta actualización recibe el nombre de paso de *semigradiente* (en inglés, semi-gradient): su actualización esperada no es el gradiente de ninguna función objetivo fija.

<!--en:99f26d2f-->
### El ejemplo de la cadena

<!--en:31745466-->
¿Cuánta varianza elimina el bootstrap y cuánto sesgo introduce? Una pequeña cadena permite responder a ambas preguntas en forma cerrada. Consideremos diez estados $0, 1, \ldots, 9$. Desde el estado $s$, el agente pasa siempre a $s+1$, y la transición desde el estado $9$ termina el episodio y otorga una recompensa de $1$. Cada recompensa lleva un ruido gaussiano independiente de desviación estándar $\sigma = 0.15$, con $\gamma = 0.97$. El crítico comete un error $e(s) = 0.5\,(1 - s/9)^2$: grande al principio y nulo al final. El aprendizaje TD a partir de una inicialización en cero suele producir errores de esta forma, porque la recompensa final llega primero a los estados tardíos.

<!--en:92c5f040-->
Un objetivo que muestrea $n$ recompensas y luego aplica bootstrap a partir del crítico en el estado $n$ hereda el error del crítico en ese estado, descontado, junto con el ruido de las $n$ recompensas. Su sesgo y su varianza son

<!--en:ab8a113b-->
para $n \leq 9$; el objetivo de Monte Carlo, con $n = 10$, no tiene sesgo. En $n = 1$, el sesgo es $0.38$ y la varianza es $0.02$; en $n = 10$, el sesgo es cero y la varianza es $0.17$. El error cuadrático medio, igual al cuadrado del sesgo más la varianza, cae de $0.17$ en $n = 1$ a $0.10$ en $n = 4$ y vuelve a subir hasta $0.17$ en $n = 10$.

<!--en:122b1dfc-->
La profundidad óptima se encuentra en el interior porque los objetivos más profundos aplican bootstrap desde estados mejor conocidos. Un crítico que cometiera el mismo error de $0.5$ en todos los estados haría que el error fuera monótono en las profundidades con bootstrap (ejercicio :exref:`ex_actor-critic-optimal-bootstrap-depth`). La :numref:`fig_rl_td_mc_spectrum` muestra la familia de objetivos y las curvas medidas.

<!--en:604231de-->
![La familia de objetivos con bootstrap. Izquierda: diagramas de actualización de profundidad uno, dos, $n$ y hasta la terminación, donde el nodo verde señala el estado en el que el objetivo deja de muestrear y confía en el crítico, junto con los pesos $(1-\lambda)\lambda^{n-1}$ que les asigna el retorno $\lambda$ de esta sección para $\lambda = 0.9$; derecha: sesgo, varianza y error cuadrático medio del objetivo de profundidad $n$ en la cadena de diez estados del texto, medidos en $20{,}000$ trayectorias, con el menor error en $n = 4$.](../img/mdl-rl-td-mc-spectrum.svg)

<!--en:20898e9e-->
## La actualización actor-crítico

<!--en:ddede46d-->
### Dos actualizaciones a partir de un solo número

<!--en:cc5eb809-->
Ambos componentes se actualizan ahora a partir del mismo escalar. Escribamos $w$ para los parámetros del crítico y $\hat{V}_w$ para el crítico. Tras la transición $(s_t, a_t, r_t, s_{t+1})$, las dos actualizaciones son

<!--en:ff5bbda5-->
con tamaño de paso $\alpha$ para el crítico, como en el aprendizaje TD de la :numref:`sec_qlearning`, y $\eta$ para el actor, como en el gradiente de política de la :numref:`sec_policygradient`. La actualización del crítico es el paso de semigradiente hacia el valor objetivo de un paso. La actualización del actor es el paso de gradiente de política de la :numref:`sec_baselines` con $\delta_t$ como peso. Un solo número cumple ambas funciones: $\delta_t$ indica al crítico cuánto se equivocó su predicción y le indica al actor si la acción recién ejecutada resultó mejor o peor de lo que el crítico esperaba (:numref:`fig_rl_actor_critic_loop`). Como $\delta_t$ solo necesita una transición, la :eqref:`eq_actor_critic` se puede aplicar en cada paso mientras el agente actúa, del mismo modo que Q-learning actualizaba su tabla, sin esperar a que termine el episodio para empezar a aprender.

<!--en:f4b5f9c3-->
![El bucle actor-crítico: una transición produce un error TD que corrige la predicción del crítico y pondera el paso del actor.](../img/mdl-rl-actor-critic-loop.svg)

<!--en:e8e0fe5e-->
El valor objetivo del crítico se desplaza con ambas redes. Un paso del actor cambia los valores que el crítico debe predecir, y un paso del crítico modifica sus propios objetivos. Si el actor avanza más rápido de lo que el crítico puede seguirle el ritmo, el actor queda ponderado por los errores de un crítico desactualizado. :citet:`Konda.Tsitsiklis.2000` demostraron que el método actor-crítico converge, para críticos lineales y tamaños de paso decrecientes, cuando los tamaños de paso del crítico disminuyen más lentamente que los del actor, de modo que el crítico se mantiene al día con la política actual. El bucle siguiente logra el mismo efecto mediante varias pasadas de regresión del crítico por lote.

<!--en:7c44dbb7-->
### El bucle por lotes

<!--en:b092719b-->
El código no aplica la :eqref:`eq_actor_critic` tras cada transición. Mantiene los lotes de ocho episodios de la :numref:`sec_deeprl` y cambia lo que se hace con cada lote. Primero, el crítico ejecuta `critic_steps` pasadas de regresión hacia los objetivos de un paso del lote, y recalcula esos objetivos a partir del crítico actual antes de cada pasada. La regresión hacia valores objetivo que contienen las propias predicciones del regresor se denomina *TD ajustado* (en inglés, fitted TD), y recalcularlos los convierte en un objetivo móvil. A continuación, el actor da un paso ponderado por los errores TD del crítico reajustado. Llamamos a este bucle actor-crítico de un paso por lotes. Su pariente más conocido es el actor-crítico con ventaja de :citet:`Mnih.Badia.Mirza.ea.2016`, que pondera el mismo score mediante ventajas de $n$ pasos y añade una bonificación de entropía. La versión original, A3C, ejecutaba muchos procesos trabajadores de forma asíncrona. La variante síncrona que usan hoy las implementaciones, *A2C*, da un único paso de gradiente conjunto por cada lote de trayectorias recogido de muchos entornos en paralelo.

<!--en:1f4f8c02-->
El peso del actor es el error TD sin normalizar dentro del lote, a diferencia del peso de Monte Carlo de la :numref:`sec_deeprl`, debido a la forma en que Adam escala sus pasos. Adam divide cada coordenada del gradiente por la raíz cuadrada de un promedio móvil de sus cuadrados pasados; con el decaimiento predeterminado, ese promedio recuerda unos mil pasos, más que nuestras 150 actualizaciones. Por tanto, los primeros pasos tienen aproximadamente el mismo tamaño sea cual sea la escala de los pesos, y los pasos posteriores solo se reducen cuando los gradientes disminuyen por debajo de su magnitud inicial. A medida que el crítico mejora, la desviación estándar de los errores TD cae de alrededor de $3$ al principio del entrenamiento a $0.1$ o menos cerca del techo (en ese punto, sobre todo ruido del propio crítico), y los pasos de Adam disminuyen con ella, unas ocho veces a lo largo de una ejecución. Si normalizáramos los errores TD, el gradiente se mantendría cerca de su magnitud inicial y Adam seguiría dando pasos grandes en direcciones marcadas por ese ruido (ejercicio :exref:`ex_actor-critic-gradient-norms`).

<!--en:6a7b0bff-->
Al principio del entrenamiento, los pesos sin normalizar, y con ellos el gradiente del actor, son mayores que los que daría un peso normalizado. Acotamos la norma del gradiente en $0.5$, un valor habitual. Con Adam, este tope no limita el tamaño de un paso, sino cuánto pesan estos lotes iniciales grandes en los promedios móviles de Adam. `policy_step_clip` es la función `policy_step` de la :numref:`sec_imitation` (un paso de gradiente sobre las probabilidades logarítmicas ponderadas de las acciones del lote) con este tope añadido, y devuelve la norma medida antes de recortarla.

<!--en:1830f367-->
La pérdida por sí sola es `actor_loss`, que se reutiliza en la sonda del final de la sección.

<!--en:66a1198b-->
`policy_step_clip` rellena el lote hasta una longitud de bloque fija con `d2l.padded`, igual que `d2l.policy_step`, para reutilizar la función compilada `_actor_pass` en lotes de distintas longitudes; la máscara excluye de la pérdida las filas añadidas con relleno. El gradiente por sí solo es `actor_grads`, que se reutiliza en la sonda del final de la sección.

<!--en:57ed6861-->
`train` implementa el bucle. En cada actualización recoge un lote con `d2l.rollout`, obtiene mediante una función `weight(ac, b)` el peso del actor en cada paso del lote `b`, da un paso acotado del actor con esos pesos y produce el número de pasos de interacción con el entorno acumulados hasta el momento, el retorno medio del lote y la norma del gradiente del actor antes del tope. La función de peso también ajusta el crítico, de modo que el bucle es el mismo para todos los estimadores de esta sección y solo cambia el peso. El peso actor-crítico es `td_weight`: `d2l.fit_value` (:numref:`sec_deeprl`) da un paso de Adam sobre el error cuadrático entre las predicciones del crítico y un vector objetivo, `ac.value_np` evalúa el crítico en un lote de estados y, tras las pasadas del crítico, el peso es el error TD sin normalizar del crítico reajustado.

<!--en:d2c40009-->
Ajustar el crítico antes de calcular los pesos del actor es una decisión de diseño. A2C y la mayoría de las implementaciones de GAE calculan los errores TD con el crítico vigente cuando se recogió el lote y actualizan ambas redes después. Con un solo paso del crítico por cada recogida de datos, como en A2C, el orden apenas importa. Con veinte pasadas por lote sí puede importar: el crítico reajustado está mucho más cerca de $V^\pi$ en los propios estados del lote, de modo que los pesos del actor, que aquí dependen por completo del crítico, arrastran menos de su error (el ejercicio :exref:`ex_actor-critic-critic-passes` compara ambos órdenes).

<!--en:efed8168-->
Los lotes recientes ayudan al crítico de una segunda manera. Cada lote proviene de la política actual y de los estados que esta visita, por lo que un error del crítico que afecte al comportamiento actual probablemente encuentre transiciones relevantes en el lote siguiente. Esta realimentación no garantiza la convergencia: el TD de semigradiente con un crítico no lineal puede divergir incluso con datos de su propia política :cite:`Tsitsiklis.VanRoy.1997`. Cuando se entrena con transiciones repetidas de políticas anteriores, la misma actualización combina aproximación de funciones, bootstrapping y datos off-policy —la *tríada mortal* (en inglés, deadly triad) de :citet:`Sutton.Barto.2018`—, y la divergencia se vuelve habitual; la :numref:`sec_dqn` aborda ese caso.

<!--en:1fcf03a6-->
### Pesos con bootstrap y de Monte Carlo en CartPole

<!--en:0761e890-->
¿Aprende el peso con bootstrap más rápido que el peso de Monte Carlo al que sustituye? La referencia es REINFORCE con un nivel de referencia aprendido, el bucle de la :numref:`sec_deeprl`, escrito como una segunda función de peso, `mc_weight`, para que ambas variantes compartan todas las demás líneas. Otros dos detalles garantizan que solo cambie el peso: el paso del actor pasa por `policy_step_clip` y el crítico ejecuta las mismas `critic_steps` pasadas de regresión por lote, aquí hacia los valores objetivo fijos de Monte Carlo $\hat{G}_t$. Como en la :numref:`sec_deeprl`, `truncation_bootstrap` suma a la recompensa futura acumulada el valor descontado del crítico en el truncamiento por límite de tiempo, `d2l.standardize` estandariza los pesos dentro del lote y los pesos se calculan antes de las pasadas del crítico; como el actor y el crítico son redes separadas, este orden no altera el paso del actor.

<!--en:980df5ed-->
Entrenamos tres semillas de cada variante y representamos el retorno medio del lote frente al número de pasos de interacción con el entorno, la medida de costo que usa el resto del capítulo. `d2l.plot_curves` (:numref:`sec_utils`) traza la mediana entre semillas con una banda desde la semilla más baja hasta la más alta. Como cada semilla acumula un número distinto de pasos por actualización, `d2l.on_grid` interpola primero cada ejecución sobre una cuadrícula común de pasos.

<!--en:3b5e8dd5-->
Ahora entrenamos la variante `'actor-critic'` con `td_weight` en las mismas tres semillas, interpolamos ambas variantes sobre una cuadrícula común de pasos `grid` con `d2l.on_grid` y representamos la mediana del retorno por lote y la banda mínimo-máximo entre semillas:

<!--en:f16fd4b4-->
Para leer la gráfica por semilla, contamos cuántos pasos tarda cada ejecución hasta que el retorno medio de sus últimos diez lotes alcanza 450 por primera vez, así como con qué frecuencia se activó el tope sobre el gradiente del actor. `steps_to` encuentra el primer paso que cumple esa condición en las filas de una ejecución; la :numref:`sec_sac` volverá a usarla.

<!--en:0312f550-->
Al aplicar `steps_to(run, 450, 10)` a cada semilla de `runs`, resumimos cuántos miles de pasos de interacción con el entorno necesita cada variante para mantener un retorno medio de 450 durante diez lotes, junto con la fracción de actualizaciones en las que la norma del gradiente del actor superó `grad_clip`:

<!--en:b9e5d5a6-->
El peso de Monte Carlo alcanza el techo primero en al menos dos de las tres semillas mostradas. Tres semillas son una muestra pequeña; en 40 semillas, con las mismas veinte pasadas del crítico por lote, REINFORCE alcanzó 450 primero en al menos 35, por lo general con aproximadamente una sexta a una tercera parte menos de pasos de interacción con el entorno, y ninguna ejecución de REINFORCE terminó muy por debajo del techo, mientras que dos de actor-crítico sí lo hicieron. El tope se activa en una quinta a dos quintas partes de las actualizaciones de actor-crítico y en ninguna de las de REINFORCE, cuyos pesos normalizados mantienen pequeño el gradiente.

<!--en:a9273f04-->
En CartPole, el bootstrap ni siquiera hace más estables las ejecuciones. La recompensa es un $+1$ determinista por paso, y el bootstrap en el límite de tiempo ya sustituye la cola larga de cada episodio truncado por el valor del crítico, de modo que el peso de Monte Carlo es mucho menos ruidoso que en el peor caso. Lo que queda es el sesgo del crítico, que alcanza su mayor magnitud mientras el crítico aún está poco entrenado, precisamente la fase en la que actor-crítico se queda atrás. El valor uniforme $\delta_t \approx 1$ de un crítico sin entrenar es el caso extremo.

<!--en:d1790810-->
### Los dos pesos en los mismos lotes

<!--en:f72fef94-->
Si aquí el bootstrap no acelera el aprendizaje, ¿qué cambia entonces? Medimos ambos pesos en los mismos lotes. La celda siguiente vuelve a ejecutar la variante actor-crítico para una semilla con una función de peso que llama a `td_weight` y, en cada actualización, registra también la desviación estándar del error TD y de la ventaja de Monte Carlo `A_mc`, que es el peso de `mc_weight` antes de la estandarización.

<!--en:72302ea0-->
A partir de `trace`, comparamos la desviación estándar mediana del error TD frente a la de la ventaja de Monte Carlo durante las primeras 10 y las últimas 50 actualizaciones, calculamos la mediana de su cociente de varianzas y representamos ambas varianzas por lote en escala logarítmica:

<!--en:ba2de90c-->
En las mismas transiciones, la ventaja de Monte Carlo presenta en las primeras actualizaciones una desviación estándar entre dos y tres veces mayor que la del error TD —una varianza entre cinco y diez veces mayor—, y a lo largo de toda la ejecución su varianza es varias decenas de veces la del error TD; la escala de la gráfica es logarítmica. El error TD depende de una sola recompensa y una sola transición, mientras que la ventaja de Monte Carlo depende de todas las recompensas y transiciones que restan en el episodio. Ambas varianzas caen de forma brusca en cuanto casi todos los episodios alcanzan el truncamiento de 500 pasos: la del error TD porque entonces el crítico ya es preciso, y la de la ventaja de Monte Carlo porque el bootstrap sustituye la cola de cada episodio truncado por el valor del crítico.

<!--en:f0bcf2cd-->
El ahorro de varianza es real, pero en CartPole no es eso lo que limita el aprendizaje. REINFORCE promedia ocho episodios por actualización y normaliza sus pesos, y con un nivel de referencia bien ajustado eso basta; el sesgo del crítico, en cambio, frena cada actualización hasta que el crítico se pone al día.

<!--en:ab85078d-->
La ventaja duradera del bootstrap es estructural: el error TD solo necesita una transición, de modo que la actualización puede producirse antes de que termine el episodio. En una tarea continua el retorno nunca llega, y en una tarea cuyos episodios duran miles de pasos, ocho episodios por actualización exigen decenas de miles de pasos. En esos casos, un crítico es la única opción (el ejercicio :exref:`ex_actor-critic-fully-online` construye la versión completamente en línea). Entre ambos extremos hay un punto intermedio ajustable: aplicar bootstrap tras varios pasos en lugar de uno para conservar gran parte del ahorro de varianza y asumir menos sesgo del crítico.

<!--en:edef40c8-->
## Retornos multipaso y GAE

<!--en:46000c1f-->
### Retornos de n pasos

<!--en:aa091060-->
El objetivo de un paso y el retorno de Monte Carlo son los extremos de una familia. Tomamos $n$ recompensas muestreadas y aplicamos después bootstrap a partir del crítico:

<!--en:bae22576-->
y usamos $\hat{G}^{(n)}_t-\hat{V}(s_t)$ como estimación de ventaja. Para $n=1$ se obtiene $\delta_t$; cuando $n$ alcanza el final del episodio, se obtiene la ventaja de Monte Carlo. Cada paso adicional descuenta el error del crítico por otro factor $\gamma$, lo evalúa en un estado posterior y añade una recompensa y una transición muestreadas más. Este es el compromiso del ejemplo de la cadena, donde $n = 4$ equilibraba ambos efectos.

<!--en:b3c92ca0-->
### El retorno $\lambda$ y la identidad telescópica

<!--en:16327494-->
En lugar de elegir una sola profundidad, podemos promediarlas todas con pesos geométricos que permitan calcular el promedio:

<!--en:c7187455-->
Los pesos $(1-\lambda)\lambda^{n-1}$ suman uno. En $\lambda = 0$, todo el peso recae en la estimación de un paso. En un episodio que termina, toda profundidad que supere el final coincide con la ventaja de Monte Carlo, de modo que cuando $\lambda \to 1$ la mezcla tiende a la ventaja de Monte Carlo. Escrito así, el estimador parece exigir que se calcule cada profundidad por separado. No es así, porque la mezcla se simplifica.

<!--en:4aa5f413-->
**Proposición.** La mezcla es una suma descontada de errores TD:

<!--en:42612293-->
**Demostración.** Cada profundidad forma una suma telescópica de errores TD: $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$, donde los términos interiores $\hat{V}$ se cancelan por pares. Al sustituir esto en la :eqref:`eq_lambda_return` e intercambiar las dos sumas, el par $(n, l)$ con $l < n$ aporta $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$, de modo que $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$. La suma geométrica interior es $\lambda^l$. $\blacksquare$

<!--en:8f706c1a-->
Esta identidad convierte un promedio sobre todas las profundidades en una sola pasada hacia atrás sobre el episodio, lineal en su longitud, que es como lo calculan las implementaciones :cite:`Schulman.Moritz.Levine.ea.2016`. En una tarea episódica las sumas se detienen al terminar el episodio, donde $\hat{V} = 0$ y no siguen más recompensas, de modo que todo $\delta$ posterior al final es cero y la suma infinita coincide con la finita.

<!--en:46601a7f-->
### GAE como recorrido hacia atrás

<!--en:17bbaeda-->
La suma de la :eqref:`eq_gae_deltas` define un algoritmo de *estimación generalizada de ventaja* (en inglés, generalized advantage estimation, GAE): se calculan los errores TD, se acumulan hacia atrás con factor $\gamma\lambda$ y se reinicia la acumulación en cada frontera de episodio. El método `Batch.backward_scan` de la :numref:`sec_baselines`, que calcula la recompensa futura acumulada mediante la recurrencia $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, ya implementa esta recurrencia; solo cambian su entrada y su factor.

<!--en:8660bcf5-->
Ambos extremos son identidades que podemos comprobar en un lote. En $\lambda = 0$, el recorrido devuelve los propios errores TD. En $\lambda = 1$, en episodios que terminan, la suma telescópica llega hasta la terminación y devuelve la recompensa futura acumulada menos el nivel de referencia, es decir, la ventaja de Monte Carlo de la :numref:`sec_baselines`.

<!--en:2544e4b6-->
La identidad para $\lambda = 1$ requiere episodios que terminen. En un episodio interrumpido por el límite de tiempo, `gae` aplica bootstrap al futuro faltante mediante su último error TD, mientras que `reward_to_go` trata ese futuro como vacío hasta que `truncation_bootstrap` vuelve a añadirlo; la política sin entrenar anterior deja caer el péndulo mucho antes del corte, por lo que la aserción se cumple. La misma suma hacia atrás tiene una forma en línea, TD($\lambda$), que mantiene una *traza de elegibilidad* (en inglés, eligibility trace) decreciente por cada parámetro del crítico y resulta adecuada para agentes que aprenden de un flujo continuo sin almacenar episodios :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`.

<!--en:91dc9a94-->
## Sesgo y varianza del retorno $\lambda$

<!--en:82cd75cc-->
### El barrido de $\lambda$

<!--en:486bd1cc-->
¿Qué valor de $\lambda$ entrena mejor? Este ajuste requiere un nuevo peso y un nuevo valor objetivo para el crítico. El actor se pondera con la ventaja GAE y el crítico se ajusta hacia el retorno $\lambda$, es decir, la ventaja más el valor desde el cual se mide, que calcula `lambda_return`; en $\lambda = 0$ coincide con el objetivo de un paso de `td_weight`. La :numref:`sec_ppo` ajusta su crítico de la misma manera.

<!--en:043131ee-->
`gae_weight(lam)` devuelve la función de peso para una configuración dada y `gae_run` entrena una semilla con ella. A diferencia de `td_weight`, el peso se estandariza, porque cerca de $\lambda = 1$ tiene la escala de la ventaja de Monte Carlo, con una varianza de varias decenas, y los pesos sin normalizar alcanzarían el tope en valores grandes de $\lambda$ pero no en valores pequeños de $\lambda$. El presupuesto es breve, de 50 actualizaciones de cuatro episodios, de modo que la comparación muestra qué estimador ayuda a un agente cuyo crítico aún se está entrenando.

<!--en:0b1ad7ca-->
Para cada $\lambda$ en `sweep`, mostramos el mejor retorno en media móvil de 20 actualizaciones por semilla (junto con la mediana entre semillas) y representamos la mediana del retorno del lote a lo largo de las 50 actualizaciones:

<!--en:e8a07d4c-->
En la mediana sobre semillas, $\lambda = 0$ y $\lambda = 0.5$ alcanzan una mejor ventana de 20 actualizaciones de entre 150 y 250 aproximadamente, muy por debajo del techo, mientras que $\lambda \geq 0.9$ llega a cerca del doble. Las semillas individuales se solapan a ambos lados de esta división, por lo que comparamos medianas. Con un presupuesto corto, el crítico se equivoca durante la mayor parte del entrenamiento, y los estimadores que menos dependen de él aprenden más rápido. Esta es la misma comparación de CartPole vista desde el otro extremo: en CartPole, el sesgo de un crítico joven cuesta más que la varianza que elimina.

<!--en:86166ce3-->
### Una sonda con política congelada

<!--en:3c5c641a-->
Las curvas de entrenamiento mezclan la calidad del estimador con la optimización y con datos cambiantes. Para examinar el estimador por sí solo, congelamos un agente parcialmente entrenado, extraemos muchos lotes con sus parámetros fijos y comparamos la estimación del gradiente de política de cada $\lambda$ con una referencia. Esta referencia es la media de las estimaciones con $\lambda = 1$ sobre todas las realizaciones. Cuando los episodios terminan antes del límite de tiempo, esto aproxima el gradiente insesgado de Monte Carlo sin necesidad de un modelo del entorno (el ejercicio :exref:`ex_actor-critic-lambda-return-recursion` trata los episodios truncados). `grad_vec` devuelve el gradiente de las probabilidades logarítmicas ponderadas de un lote como un vector aplanado.

<!--en:5e036e65-->
A continuación, `freeze` entrena un agente nuevo con `td_weight` durante `warmup=40` actualizaciones actor-crítico (aproximadamente una cuarta parte de una ejecución completa) para que podamos inspeccionar sus estimaciones del gradiente de política mientras su crítico aún es impreciso:

<!--en:7eb39b9b-->
`probe` extrae 200 lotes de cuatro episodios con un agente congelado y devuelve, para cada $\lambda$, el sesgo de la estimación media y la varianza de una sola estimación: el sesgo relativo a la norma de la referencia y la varianza relativa al cuadrado de esa norma. Su suma, el sesgo al cuadrado más la varianza, es el error cuadrático esperado de una realización aleatoria.

<!--en:23827e43-->
Un agente congelado es una sola realización aleatoria entre muchas posibles, y el mejor $\lambda$ para un agente depende de cuánto se equivoque su crítico concreto. Por tanto, congelamos ocho agentes y mostramos, para cada $\lambda$, la mediana entre agentes del sesgo, de la varianza y del error dividido por el error del mismo agente en $\lambda = 1$:

<!--en:638662b0-->
Entre los ocho agentes congelados, la mediana del error alcanza su mínimo en $\lambda = 0.9$ o $0.95$, aproximadamente entre la mitad y tres quintas partes del error en $\lambda = 1$. También queda por debajo del error en $\lambda = 0$, por un margen que varía mucho de una ejecución a otra. De $\lambda = 0$ a $\lambda = 1$, el sesgo cae a cero y la varianza se multiplica por más de diez; la mayor parte de ese aumento ocurre en el último tramo, donde el peso $(\gamma\lambda)^l$ de los errores TD lejanos deja de decaer. Los agentes individuales varían: la mayoría obtiene su menor error en $0.9$ o $0.95$, mientras que en los demás gana un $\lambda$ menor, tal como predice la proposición siguiente para un crítico que ya es preciso. La fila de $\lambda = 1$ tiene sesgo nulo por construcción, porque su propia media es la referencia. El valor predeterminado habitual en las implementaciones de PPO es $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`.

<!--en:34b39483-->
### El origen del óptimo interior

<!--en:32ec377b-->
¿Por qué debería situarse el mejor $\lambda$ estrictamente entre los extremos? Un crítico perfecto ofrece la respuesta por contraste.

<!--en:6bb1fa9a-->
**Proposición.** Supongamos que el crítico es exacto, $\hat{V} = V^\pi$, y que los episodios no tienen límite de tiempo. Entonces todo $\lambda$ produce una estimación insesgada de $A^\pi(s_t, a_t)$, y

<!--en:f8357cbe-->
por lo que el error de la estimación es mínimo en $\lambda = 0$.

<!--en:e7d3026d-->
**Demostración.** Con un crítico exacto, el error TD en cualquier estado tiene media cero dado ese estado: $\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$, por la identidad de la sección anterior promediada sobre la acción. Por la propiedad de Markov, esto también se cumple dada toda la historia hasta $s_{t+l}$, que para $l \geq 1$ incluye $s_t$, $a_t$ y todos los errores TD anteriores. Así, cada término con $l \geq 1$ en la :eqref:`eq_gae_deltas` tiene media cero dado $(s_t, a_t)$, y la media de la estimación es $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$. Para $k < l$, el término cruzado $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ se anula por la misma razón, de modo que solo queda la suma de cuadrados. Cada término al cuadrado es no negativo y su peso $(\gamma\lambda)^{2l}$ crece con $\lambda$, mientras que la media no cambia; por tanto, el error cuadrático medio crece con $\lambda$. $\blacksquare$

<!--en:c426439a-->
Con un crítico exacto, la cola muestreada solo añade ruido, y el error TD de un paso es óptimo. Por tanto, un óptimo interior mide el error del crítico: existe porque el crítico se equivoca y debería desplazarse hacia $\lambda = 0$ a medida que el crítico mejora, lo cual comprueba el ejercicio :exref:`ex_actor-critic-bias-of-gae` con una política congelada. El valor predeterminado $\lambda = 0.95$ refleja, en este sentido, cuán precisos suelen ser los críticos durante el entrenamiento.

<!--en:dda65763-->
### Un crítico o un nivel de referencia de grupo

<!--en:76c9f2ba-->
Un crítico aprendido es una forma de estimar la ventaja. En la :numref:`sec_baselines` vimos otra, el nivel de referencia de grupo, que compara entre sí varias muestras generadas desde el mismo estado inicial. Cuál conviene usar se desprende del compromiso analizado en esta sección. Un crítico es mejor estimador cuando las recompensas llegan en cada paso, los episodios son largos y evaluar estados resulta barato: su error disminuye a medida que aprende y permite actualizar antes de que termine el episodio. Un nivel de referencia de grupo es mejor estimador cuando cada episodio termina con una única recompensa y las muestras son costosas, como cuando un modelo de lenguaje responde a un prompt y un verificador califica la respuesta. Un crítico tendría que predecir la calificación final a partir de cada prefijo de cada respuesta, lo que constituye un difícil problema de regresión por sí mismo, mientras que las demás respuestas al mismo prompt proporcionan un nivel de referencia sin necesidad de una segunda red. GRPO, cuyos pesos dedujimos en la :numref:`sec_baselines`, adopta esta elección.

<!--en:0177a1e8-->
Las implementaciones de actor-crítico en producción tampoco recopilan episodios completos. Avanzan muchos entornos en paralelo durante un número fijo de pasos, cortan cada segmento en ese punto hayan terminado o no sus episodios y actualizan el modelo. El corte se trata como un límite de tiempo: el último error TD de un segmento inconcluso aplica bootstrap con el valor del crítico en el corte, que es lo que hace `td_target` en un episodio truncado, y el recorrido hacia atrás de `gae` se reinicia en cada corte. Los segmentos de longitud fija hacen que el intervalo entre actualizaciones sea independiente de la longitud del episodio, la propiedad estructural del bootstrap que los lotes de episodios completos dejan sin aprovechar.

<!--en:cd5cc470-->
Ahora podemos actualizar una política a partir de una sola transición y elegir qué parte de la cola muestreada conservar: el error TD para un paso, el retorno $\lambda$ para una mezcla geométrica de todas las profundidades y GAE para calcular la mezcla en una sola pasada hacia atrás. En CartPole, la mejor opción conserva la mayor parte de la cola, con $\lambda$ cerca de $0.95$, porque el crítico es joven durante gran parte del entrenamiento. Aún quedan dos limitaciones de la :numref:`sec_deeprl`: cada lote se usa para un solo paso del actor y luego se descarta, y nada acota cuánto desplaza ese paso la política. La :numref:`sec_ppo` aborda ambas cuestiones.

<!--en:30ac03ff-->
## Resumen

<!--en:e63e70cc-->
Un método actor-crítico pondera el gradiente de política con el error TD de un crítico aprendido en lugar del retorno muestreado. Con un crítico exacto, el error TD es una muestra insesgada de la ventaja a partir de una sola transición; con uno aprendido, intercambia la varianza de la cola muestreada por el sesgo del crítico, y la propia actualización del crítico es un paso de semigradiente de evaluación de políticas muestreada. En CartPole, con presupuestos iguales para el crítico, el peso de Monte Carlo alcanza el techo en menos pasos de interacción con el entorno, porque el sesgo del crítico poco entrenado perjudica más que la varianza que elimina; la ventaja duradera del bootstrap es que una actualización no requiere esperar a que termine el episodio. Los retornos de $n$ pasos y el retorno $\lambda$ interpolan entre ambos pesos, y GAE calcula el retorno $\lambda$ mediante un barrido hacia atrás de los errores TD. Con una política congelada, el error es mínimo cerca de $\lambda = 0.9$ a $0.95$; con un crítico exacto sería mínimo en $\lambda = 0$, de modo que el óptimo interior mide el error del crítico.

<!--en:2294243a-->
## Ejercicios

<!--en:010374b1-->
1. **Sesgo del peso con bootstrap.** La identidad de media condicional nula
   de la :numref:`sec_baselines` permite restar cualquier función $b(s_t)$
   del estado actual al peso de la función score
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sin
   sesgar el gradiente. Escriba $e(s) = \hat{V}(s) - V^{\pi}(s)$ para el
   error del crítico, con $e = 0$ en los estados terminales, donde ambos
   valores son cero.
    1. Demuestre que el error TD de la :eqref:`eq_td_error_v` se descompone
       como $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$, donde
       $\delta^{\pi}_t$ es el error TD del crítico exacto $V^{\pi}$. La
       identidad elimina uno de los dos términos de error. Para el otro,
       ¿qué paso de la demostración de la identidad falla?
    1. Demuestre que el sesgo del término del paso $t$,
       $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$, respecto a
       $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$ es
       $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$,
       con $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$.
       ¿Bajo qué condición sobre $e$ se anula el sesgo? ¿Es necesario que
       $\hat{V} = V^{\pi}$?
    1. Suponga que el crítico sobreestima cada estado no terminal en la misma
       constante $c > 0$. En un estado donde una acción termina el episodio y
       la otra no, ¿qué acción favorece el sesgo y qué cambia para $c < 0$?
       En CartPole, que otorga $1$ por paso, un crítico recién inicializado
       predice valores cercanos a cero mientras que $V^{\pi}$ es positivo.
       ¿En qué dirección predice este modelo que el sesgo empuja la política
       al principio del entrenamiento?
   :exlabel:`ex_actor-critic-why-baseline-argument-does`

<!--en:708dffcc-->
1. [code] **Profundidad óptima de bootstrap.** Tome el ejemplo de la cadena
   de esta sección: $\sigma = 0.15$, $\gamma = 0.97$ y el error del crítico
   $e(s) = 0.5\,(1 - s/9)^2$.
    1. Deduzca el sesgo $\gamma^n e(n)$ y la varianza
       $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ del valor objetivo de
       profundidad $n$ desde el estado $0$. Luego simule $20{,}000$
       trayectorias para cada profundidad, compare los errores cuadráticos
       medios medidos con las fórmulas y confirme el óptimo $n = 4$.
    1. Sustituya el error del crítico por la constante $e(s) = 0.5$ en cada
       estado no terminal. Demuestre que para $n \leq 9$ el error cuadrático
       medio es

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       de modo que es monótono sobre las profundidades con bootstrap para todo
       $\sigma$. ¿Sigue siendo monótono al incluir el valor objetivo de Monte
       Carlo $n = 10$? ¿Qué profundidades pueden ser óptimas para un crítico
       así y cuál es óptima en $\sigma = 0.15$?
    1. Vuelva al error decreciente y halle la profundidad óptima para
       $\sigma = 0.04$ y para $\sigma = 0.3$. Explique la dirección en la que
       se desplaza el óptimo.
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`

<!--en:fa7c97df-->
1. [code] **Pasadas del crítico y orden de las actualizaciones.** `td_weight`
   asigna al crítico `critic_steps` pasadas de regresión por lote y recalcula
   `td_target` antes de cada pasada.
    1. Vuelva a ejecutar la variante actor-crítico con `critic_steps` en
       $\{1, 5, 20\}$, con dos semillas cada una, y represente las curvas.
       ¿Cómo cambia el número de pasadas la velocidad de aprendizaje y el
       comportamiento cerca del techo de $500$?
    1. Calcule en cambio el valor objetivo una sola vez por lote y ajústelo
       con `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)`. Entrene
       las mismas dos semillas con $20$ pasadas. Si se ignora la generalización
       entre estados, ¿cuántos pasos hacia atrás a lo largo de un episodio
       puede propagarse la influencia de una recompensa sobre $\hat{V}$
       durante un lote con un valor objetivo fijo? ¿Cuántos pasos puede
       propagarse como máximo con un valor objetivo recalculado antes de cada
       pasada? Use ambas respuestas para explicar la diferencia entre las
       curvas con valor objetivo fijo y con valor objetivo recalculado a $20$
       pasadas.
    1. Mueva la línea que calcula `delta` por encima de las pasadas del
       crítico, de modo que el actor se pondere con los errores TD del crítico
       vigente cuando se recogió el lote. Entrene diez semillas con cada orden
       y cuente las ejecuciones cuyos últimos diez lotes promedien menos de
       300. ¿Por qué importa más el orden con veinte pasadas que con una?
   :exlabel:`ex_actor-critic-critic-passes`

<!--en:74a551db-->
1. **Recursión del retorno $\lambda$.** Escriba
   $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ para el valor
   objetivo hacia el que `gae_weight` ajusta el crítico.
    1. A partir de la :eqref:`eq_gae_deltas`, demuestre que
       $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$
       dentro de un episodio y concluya que, en un paso no terminal que no
       sea el último de su episodio,

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       ¿En qué se convierte la recursión en el último paso de un episodio que
       termina y en el último paso de un episodio truncado por el límite de
       tiempo?
    1. Suponga que un episodio se trunca tras $T$ pasos y sea $s_T$ su último
       `next_obs`. Demuestre que en el paso $t$ de este episodio
       `b.gae(value_fn, gamma, 1.0)` supera a
       `b.reward_to_go(gamma) - value_fn(b.obs)` en exactamente
       $\gamma^{T-t}\, \hat{V}(s_T)$. Para un $\lambda$ general, calcule la
       derivada de $G^{\lambda}_t$ respecto a $\hat{V}(s_T)$. ¿Sobre qué pasos
       de un episodio truncado influye el valor del crítico en el punto de
       truncamiento cuando $\lambda < 1$?
    1. El peso de $\delta_{t+l}$ en la :eqref:`eq_gae_deltas` es
       $(\gamma \lambda)^l$. Deduzca la semivida $\tau$, el número de pasos
       tras los cuales este peso se reduce a la mitad de su valor en $l = 0$,
       y evalúela en $\gamma = 0.99$ para $\lambda \in \{0.5, 0.9, 0.95, 1\}$.
       La varianza que imprime la sonda con política congelada crece sobre
       todo entre $\lambda = 0.95$ y $\lambda = 1$. Relacione este hecho con
       las semividas.

   *Adaptado de Richard S. Sutton y Andrew G. Barto,
   [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
   ejercicios 12.1 y 12.2.*
   :exlabel:`ex_actor-critic-lambda-return-recursion`

<!--en:b2e3d594-->
1. [extended] **Totalmente en línea.** ● La actualización de la
   :eqref:`eq_actor_critic` se puede aplicar después de cada transición, sin
   ningún lote: un paso del crítico hacia el valor objetivo único
   $r_t + \gamma\, \hat{V}(s_{t+1})$, enmascarado en la terminación, y un paso
   del actor ponderado por la propia $\delta_t$, como en `td_weight`.
    1. Implemente esta variante con `d2l.fit_value` y `policy_step_clip`
       aplicados a arrays de longitud uno. Cuente los pasos de interacción con
       el entorno de una ejecución actor-crítico de `train` y asigne el mismo
       número a la variante en línea. Entrene tres semillas con la tasa de
       aprendizaje predeterminada de `ActorCritic.mlp` y con otra diez veces
       menor, pasada como `lr` dentro de `cartpole_agent`, y compare las
       curvas con las del bucle por lotes.
    1. Las actualizaciones sucesivas provienen ahora de estados sucesivos de
       un mismo episodio. ¿Qué falla? Un búfer de repetición almacena
       transiciones pasadas y entrena con minilotes extraídos uniformemente de
       ellas. ¿Cuál de los fallos resolvería? ¿Por qué la actualización del
       actor mediante la función score no puede entrenarse directamente sobre
       transiciones repetidas?
    1. Los entornos en paralelo descorrelacionan los datos sin un búfer de
       repetición :cite:`Mnih.Badia.Mirza.ea.2016`. Haga avanzar ocho entornos
       de CartPole de forma sincronizada y actualice en cada grupo de ocho
       transiciones, una de cada entorno. ¿Cuál de los fallos corrige esto y
       cuál mantiene?
   :exlabel:`ex_actor-critic-fully-online`

<!--en:0fd97653-->
1. [code] **Normas del gradiente y tope.** ● La norma que devuelve
   `policy_step_clip` es la de
   $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$,
   donde $\hat{A}_t$ es el peso del actor (la ventaja de Monte Carlo
   normalizada de `mc_weight` y el error TD sin normalizar de `td_weight`) y
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. La
   última columna de `runs` la registra en cada actualización.
    1. Compare la norma mediana de las dos variantes en `runs`. Trate los $N$
       términos como independientes e idénticamente distribuidos y demuestre
       que

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       Descomponga el peso en su señal
       $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$
       y el resto, y demuestre que solo la señal contribuye a
       $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$. ¿Qué efecto tiene sobre
       la norma un resto grande en un peso de varianza unitaria?
    1. Con el agente `freeze(0)`, extraiga 50 lotes de ocho episodios con
       `d2l.rollout`. Para cada lote, calcule la norma de
       `grad_vec(ac, b, d2l.standardize(w))` para el error TD y para la
       ventaja de Monte Carlo `b.reward_to_go(gamma) - ac.value_np(b.obs)`, y
       de nuevo tras permutar aleatoriamente cada vector de pesos dentro del
       lote. Normalizar ambos pesos elimina la diferencia de escala que
       arrastra el error TD sin normalizar de `td_weight`. ¿Qué elimina la
       permutación? ¿Cómo se compara la norma de cada estimador con la de su
       versión permutada?
    1. Modifique la variante actor-crítico para registrar en cada lote la
       desviación estándar de `delta` (en `td_weight`) y la norma del cambio
       en los parámetros del actor producido por el paso (en `train`). Entrene
       diez semillas bajo tres reglas: tal como está escrito, con
       `clip=float('inf')` y con `d2l.standardize(delta)` como peso. Compare
       el cambio en los parámetros durante las diez primeras y las cincuenta
       últimas actualizaciones bajo cada regla, y cuente las ejecuciones que
       caen por debajo de una media móvil de 300 tras haber alcanzado 475. Use
       las desviaciones estándar registradas y el cambio de escala por
       coordenada de Adam para explicar por qué normalizar un peso que se
       reduce hacia el ruido del crítico puede perjudicar al final del
       entrenamiento, y qué modifica el tope bajo Adam.
   :exlabel:`ex_actor-critic-gradient-norms`

<!--en:405ad163-->
1. [code] **Sesgo de GAE.** ● El problema
   :exref:`ex_actor-critic-why-baseline-argument-does` halló el sesgo del peso
   $\delta_t$ en función del error del crítico $e = \hat{V} - V^{\pi}$. Este
   problema extiende el resultado a todo $\lambda$; considere episodios que
   terminan, con $e = 0$ en la terminación y después de ella.
    1. Demuestre que

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       donde $\delta^{\pi}$ es el error TD de $V^{\pi}$. Con la proposición
       sobre el óptimo interior, concluya que el sesgo del término del paso
       $t$ de la estimación del gradiente es
       $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$,
       con $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$.
    1. Suponga que $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$ para un vector fijo
       $\mathbf{c}_1$ y algún $0 \leq q \leq 1$: la influencia de la acción
       sobre el error del crítico en estados posteriores decae
       geométricamente. Demuestre que
       $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$
       y evalúe esta razón para los valores de `lams` con $\gamma = 0.99$,
       para $q = 1$ y $q = 0.9$. Para cada uno de los ocho agentes de la
       sonda con política congelada, divida su sesgo en cada $\lambda$ por su
       sesgo en $\lambda = 0$ y compare los resultados con las razones
       predichas. ¿Qué valor de $q$ se ajusta mejor? Si una razón supera $1$,
       ¿qué indica eso sobre los vectores $\mathbf{c}_k$?
    1. Mantenga fija la política de `freeze(0)` y siga ajustando únicamente su
       crítico: ejecute 50 lotes adicionales de las pasadas del crítico sin el
       paso del actor y repita la sonda. ¿Cómo evolucionan el sesgo relativo
       y el valor de $\lambda$ con el menor error de una realización aleatoria
       a medida que el crítico se ajusta durante más tiempo con una política
       fija? ¿Se desplaza el óptimo medido hacia el valor $\lambda = 0$ que
       predice la proposición para un crítico exacto?
   :exlabel:`ex_actor-critic-bias-of-gae`

<!--en:741da015-->
[Discusiones](https://d2l.discourse.group/t/36801)

<!--en:f3cb366d-->
Métodos actor-crítico y estimación generalizada de ventaja<br>**Error TD como ventaja · críticos de semigradiente · compromiso entre sesgo y varianza · retornos de n pasos · barrido hacia atrás de GAE**

<!--en:8e5f789f-->
::: {.slide title="¿Por qué esperar al final del episodio para actualizar?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:2f0fa2b9-->
- **El cuello de botella de Monte Carlo:** Ponderar por $\hat{G}_t - \hat{V}(s_t)$ obliga a esperar hasta la terminación y acumula una gran varianza de cola a lo largo de los pasos restantes.

<!--en:e6f4c2ec-->
- **La síntesis actor-crítico:** Como $\hat{V}(s_{t+1})$ ya predice $\hat{G}_{t+1}$, se sustituye la cola muestreada por la predicción del crítico y se intercambia la varianza del resto del episodio por el sesgo de un crítico joven.

<!--en:3ad198c4-->
::: {.slide title="Bootstrapping de la recompensa futura acumulada con un crítico"}

<!--en:fea45a4a-->
[La ventaja TD]{.kicker}

<!--en:888d2dc6-->
Desenrollar un paso de la recurrencia de la recompensa futura acumulada $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ y sustituir $\hat{G}_{t+1}$ por $\hat{V}(s_{t+1})$ transforma el peso centrado con el nivel de referencia $\hat{G}_t - \hat{V}(s_t)$ en el **error de diferencia temporal (TD)**:

<!--en:3b4151fc-->
**Terminación frente a truncamiento:** El bootstrap solo se anula cuando `terminated` es verdadero ($\hat{V}(s_{\textrm{term}}) = 0$); en un corte por límite de tiempo (`truncated`) a los 500 pasos, el péndulo no ha caído y el valor futuro es distinto de cero.

<!--en:b86ae5e7-->
::: {.slide title="Cálculo a mano de una transición en CartPole"}

<!--en:21490583-->
[Intuición concreta]{.kicker}

<!--en:afbbe55f-->
- **Crítico calibrado ($\hat{V}(s) = 100$):** Mantener el péndulo erguido da $\delta_t = 1 + 0.99(100) - 100 = 0$; dejarlo caer (`terminated`) da $\delta_t = 1 + 0 - 100 = -99$.

<!--en:bfd3b994-->
- **Crítico recién inicializado ($\hat{V}(s) \approx 0$):** Tanto mantener el equilibrio como caer producen exactamente el mismo error TD positivo $\delta_t \approx +1$, de modo que el actor no aprende nada hasta que el crítico se pone al día.

<!--en:07d7b39a-->
::: {.slide title="Un crítico exacto da una muestra insesgada de la ventaja"}

<!--en:014e75ac-->
[Fundamento teórico]{.kicker}

<!--en:4c2babd6-->
- **El error en el estado actual se anula:** El error $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ solo depende de $s_t$ y tiene media cero en el gradiente de política.

<!--en:eb24e44e-->
- **Acoplamiento con el estado siguiente:** El error $\gamma e(s_{t+1})$ depende de la acción $a_t$ a través de $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ y sesga la actualización del actor.

<!--en:22cb3ce7-->
::: {.slide title="Evaluación de políticas de semigradiente en el crítico"}

<!--en:ae66fdcb-->
[Funcionamiento del crítico]{.kicker}

<!--en:cb73393c-->
- **Actualización de Bellman muestreada:** Ajusta por regresión $\hat{V}_w(s_t)$ hacia el objetivo de un paso $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$.

<!--en:4722814d-->
- **¿Por qué semigradiente?** `td_target` detiene el gradiente a través de $y_t$, de modo que las derivadas se calculan solo respecto a la predicción $\hat{V}_w(s_t)$.

<!--en:7cab5db0-->
::: {.slide title="Compromiso entre sesgo y varianza en una cadena de diez estados"}

<!--en:31238753-->
[Análisis en forma cerrada]{.kicker}

<!--en:fe1ab023-->
- Considerar una cadena determinista de 10 estados ($s \to s+1$, ruido en la recompensa $\sigma = 0.15$, $\gamma = 0.97$) en la que un crítico joven presenta un error decreciente $e(s) = 0.5(1 - s/9)^2$.

<!--en:698f5425-->
- Un objetivo de $n$ pasos muestrea $n$ recompensas y aplica bootstrap en el estado $n$:
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$

<!--en:6de3f706-->
- **Óptimo interior ($n = 4$):** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ cae de $0.17$ en $n=1$ a $0.10$ en $n=4$, y luego vuelve a subir a $0.17$ en $n=10$ (Monte Carlo).

<!--en:0b94c5ac-->
::: {.slide title="Dos actualizaciones de parámetros a partir de un escalar"}

<!--en:1f34cfe9-->
[El bucle actor-crítico]{.kicker}

<!--en:3c971ad6-->
- Cada transición $(s_t, a_t, r_t, s_{t+1})$ produce un único error TD escalar $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$ que impulsa ambas redes:
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:d4471ad1-->
- **Requisito de dos escalas temporales (Konda y Tsitsiklis, 2000):** Si el actor avanza más rápido que el crítico, asciende siguiendo estimaciones de valor desactualizadas; el crítico debe actualizarse con mayor rapidez (`critic_steps = 20` pasadas por lote) para seguir a $V^{\pi_\theta}$.

<!--en:506d00e0-->
::: {.slide title="Acotación de los gradientes del actor con Adam" only="pytorch"}

<!--en:f3cf294d-->
[Mecánica de la optimización]{.kicker}

<!--en:eca6a08f-->
Se actualiza el actor con errores TD sin normalizar y se acota la norma del gradiente en `grad_clip = 0.5`:

<!--en:7876bdac-->
**¿Por qué usar $\delta_t$ sin normalizar con Adam?** Al converger el crítico, $\textrm{std}(\delta_t)$ baja de $\sim 3.0$ a $\le 0.1$ (sobre todo ruido del crítico). Como Adam divide por un promedio móvil largo de gradientes al cuadrado ($\beta_2 = 0.999$), los errores TD sin normalizar reducen de forma natural el tamaño de paso efectivo en $\sim 8\times$ cerca del techo, mientras que estandarizarlos por lote amplificaría el ruido tardío del crítico.

<!--en:54ba8c42-->
::: {.slide title="Acotación de los gradientes del actor con Adam" only="jax"}

<!--en:f3cf294d-2-->
[Mecánica de la optimización]{.kicker}

<!--en:eca6a08f-2-->
Se actualiza el actor con errores TD sin normalizar y se acota la norma del gradiente en `grad_clip = 0.5`:

<!--en:54bb5e53-->
::: {.slide title="Acotación de los gradientes del actor con Adam (cont.)" only="jax"}

<!--en:f3cf294d-3-->
[Mecánica de la optimización]{.kicker}

<!--en:a6e0e4cb-->
`policy_step_clip` rellena el lote y ejecuta el paso compilado con gradiente acotado:

<!--en:7876bdac-2-->
**¿Por qué usar $\delta_t$ sin normalizar con Adam?** Al converger el crítico, $\textrm{std}(\delta_t)$ baja de $\sim 3.0$ a $\le 0.1$ (sobre todo ruido del crítico). Como Adam divide por un promedio móvil largo de gradientes al cuadrado ($\beta_2 = 0.999$), los errores TD sin normalizar reducen de forma natural el tamaño de paso efectivo en $\sim 8\times$ cerca del techo, mientras que estandarizarlos por lote amplificaría el ruido tardío del crítico.

<!--en:e804c3f4-->
::: {.slide title="El bucle actor-crítico por lotes con TD ajustado"}

<!--en:ce0f4436-->
[Implementación]{.kicker}

<!--en:a2775fc9-->
Cada actualización recoge un lote de 8 episodios, reajusta el crítico durante `critic_steps = 20` pasadas hacia objetivos de un paso recién recalculados (*TD ajustado*) y da un paso del actor con gradiente acotado:

<!--en:54532a0e-->
::: {.slide title="Tres decisiones de diseño en actor-crítico por lotes"}

<!--en:17e72255-->
[Decisiones de diseño]{.kicker}

<!--en:d0b6fb39-->
- **1. Reajustar el crítico *antes* de ponderar al actor:** Las 20 pasadas de TD ajustado sobre `b` se ejecutan antes de evaluar $\delta_t$, de modo que los pesos del actor arrastran menos error del crítico.

<!--en:2cccc504-->
- **2. Recalcular los objetivos en cada pasada:** Llamar a `b.td_target` dentro del bucle de 20 pasos propaga la recompensa hasta 20 pasos hacia atrás por lote.

<!--en:56e1b092-->
- **3. $\delta_t$ sin normalizar + tope de gradiente $0.5$:** Evita amplificar el ruido tardío del crítico y acota los pasos TD iniciales grandes con Adam.

<!--en:3af76e05-->
::: {.slide title="Pesos con bootstrap frente a Monte Carlo en CartPole"}

<!--en:5b1e3b8b-->
[Comparación experimental]{.kicker}

<!--en:267a7970-->
- Para aislar únicamente el efecto del peso, `mc_weight` aplica a REINFORCE exactamente las mismas `critic_steps = 20` pasadas de regresión y el mismo tope de norma del gradiente `0.5`.

<!--en:0bd727e8-->
- En 40 semillas, **REINFORCE + nivel de referencia** alcanza primero un retorno de 450 en al menos 35 semillas, con un $15\%$ a $35\%$ menos de pasos de interacción con el entorno que actor-crítico de un paso.

<!--en:e7bfbeaf-->
- El tope del gradiente se activa en un $20\%$ a $40\%$ de las actualizaciones de actor-crítico (debido a los $\delta_t$ iniciales sin normalizar) y en el $0\%$ de las de REINFORCE.

<!--en:5f53ab89-->
::: {.slide title="Por qué el sesgo inicial del crítico frena el aprendizaje en CartPole"}

<!--en:858fcfb2-->
[Análisis diagnóstico]{.kicker}

<!--en:6fbef916-->
- Medir ambos pesos sobre exactamente las mismas trayectorias confirma que la varianza del error TD es **de $25\times$ a $60\times$ menor** que la de la ventaja de Monte Carlo.

<!--en:8ffee643-->
- **¿Por qué no gana la menor varianza en CartPole?** La recompensa de CartPole es un $+1$ determinista por paso, y el bootstrapping en el truncamiento por límite de tiempo de 500 pasos ya elimina la varianza de la cola infinita.

<!--en:0ab0bc99-->
- Con 8 episodios por lote, la varianza de Monte Carlo ya es manejable, mientras que el **sesgo** del crítico aún poco entrenado desvía las primeras actualizaciones del actor.

<!--en:2585ca13-->
::: {.slide title="Interpolación de horizontes con retornos de n pasos"}

<!--en:5780512f-->
[Retornos multipaso]{.kicker}

<!--en:c92004dd-->
- **Extremo $\lambda = 0$:** Concentra todo el peso en $n = 1$ y recupera el error TD de un paso $\delta_t$.

<!--en:b373039a-->
- **Extremo $\lambda \to 1$:** Concentra todo el peso en el retorno completo del episodio y recupera $\hat{G}_t - \hat{V}(s_t)$.

<!--en:9642aee8-->
::: {.slide title="Reducción telescópica del retorno lambda a errores TD"}

<!--en:de057a66-->
[Deducción matemática]{.kicker}

<!--en:51505bcf-->
- **Cancelación telescópica:** Cada ventaja de $n$ pasos $\hat{G}^{(n)}_t - \hat{V}(s_t)$ se reduce a $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$, ya que los términos interiores $\pm \gamma^l \hat{V}(s_{t+l})$ se cancelan por pares.

<!--en:8623aaa7-->
- **Suma geométrica:** El término $\gamma^l \delta_{t+l}$ aparece en toda profundidad $n \ge l + 1$ con peso total $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$.

<!--en:1dbd3f4f-->
::: {.slide title="Estimación generalizada de ventaja en dos líneas"}

<!--en:fc59d994-->
[Implementación de GAE]{.kicker}

<!--en:c3991695-->
Como $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$, GAE coincide con el `backward_scan` usado para la recompensa futura acumulada en el capítulo §{num:chap_reinforcement_learning}, ejecutado sobre $\delta_t$ con factor de descuento $\gamma\lambda$:

<!--en:1073e590-->
::: {.slide title="Barrido de lambda en ejecuciones breves de CartPole" layout="tight"}

<!--en:61fca2e0-->
[Barrido empírico]{.kicker}

<!--en:3a816602-->
- Con GAE, el crítico se ajusta al **retorno $\lambda$** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$; el actor usa ventajas estandarizadas.

<!--en:b5a93611-->
- Con un presupuesto breve (50 actualizaciones de 4 episodios, 5 semillas), los estimadores con fuerte bootstrap ($\lambda = 0$ y $\lambda = 0.5$) se estancan en retornos medianos de $150$-$250$.

<!--en:3264577c-->
- Las mezclas de horizonte más largo ($\lambda \in \{0.9, 0.95, 1.0\}$) alcanzan cerca del doble (medianas de aprox. $350$-$450$), porque reducir el peso del sesgo del crítico joven compensa el ruido adicional de las recompensas.

<!--en:3de8713a-->
::: {.slide title="Medición del sesgo y la varianza del gradiente con políticas congeladas"}

<!--en:9d495338-->
[Sonda con política congelada]{.kicker}

<!--en:0939109b-->
Para separar la calidad del estimador de la dinámica de entrenamiento, se congelan 8 agentes parcialmente entrenados (a las 40 actualizaciones), se extraen 200 lotes de 4 episodios cada uno y se miden el sesgo y la varianza relativos del gradiente frente a la media de 200 lotes de $\lambda = 1$:

<!--en:3ebf2459-->
Entre los 8 agentes congelados, aumentar $\lambda$ de $0$ a $1$ lleva el sesgo a $0$ y aumenta la varianza más de $10\times$ (con el mayor salto entre $0.95$ y $1.0$, donde la semivida de $(\gamma\lambda)^l$ pasa de $11$ a $69$ pasos). El error total $\textrm{Bias}^2 + \textrm{Var}$ se minimiza en **$\lambda \in [0.9, 0.95]$**.

<!--en:86023579-->
::: {.slide title="Por qué un crítico exacto hace óptimo lambda = 0"}

<!--en:038d89f8-->
[Teoría frente a práctica]{.kicker}

<!--en:6408d0dd-->
- **Proposición (crítico exacto $\hat{V} = V^\pi$):** Como $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ para todo $l \ge 1$ por la propiedad de Markov, todos los términos cruzados se anulan y:
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  que se minimiza estrictamente en **$\lambda = 0$**. Por tanto, un óptimo interior ($\lambda \approx 0.95$) existe *únicamente* porque el crítico es imperfecto.

<!--en:b33bc58f-->
| Arquitectura del estimador | Estructura de recompensas | Horizonte del episodio | Costo adicional | Caso de uso canónico |

<!--en:4de61cbf-->
| **Crítico aprendido + GAE** | Recompensas densas por paso | Largo o continuo | Red de valor + sesgo del crítico | Robótica, juegos, PPO (§{sec_ppo}) |

<!--en:568b29ad-->
| **Nivel de referencia de grupo (GRPO)** | Único veredicto terminal | Una sola respuesta | $K$ trayectorias paralelas por prompt | Razonamiento de LLM con verificadores (§{sec_rl_sequences}) |

<!--en:b465137a-->
::: {.slide title="Repaso de conceptos: errores TD, horizontes de GAE y sesgo del crítico"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:6ad34534-->
Resolver estas tres preguntas de diagnóstico:

<!--en:b60050df-->
1. **Horizonte efectivo:** Con $\gamma = 0.99$, ¿al cabo de cuántos pasos $l$ decae a $0.5$ el peso de GAE $(\gamma\lambda)^l$ cuando $\lambda = 0.95$ frente a cuando $\lambda = 1.0$?

<!--en:3a8207d9-->
2. **Adaptación de la programación:** Al final de una ejecución de entrenamiento larga, el crítico $\hat{V}_w$ se ha vuelto casi exacto en todos los estados visitados. ¿Conviene aumentar $\lambda$ hacia $1$ o reducirlo hacia $0$?

<!--en:d30eeb70-->
3. **Sobreestimación constante:** Si $\hat{V}(s) = V^\pi(s) + c$ para una constante positiva $c > 0$ en todo estado no terminal (y $\hat{V} = 0$ en los estados terminales), ¿sigue siendo insesgado $\delta_t$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:41c1d72d-->
1. Semivida $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$: para $\lambda = 0.95$ ($\gamma\lambda = 0.9405$), **$l_{1/2} \approx 11.3$ pasos**; para $\lambda = 1.0$ ($\gamma\lambda = 0.99$), **$l_{1/2} \approx 69.0$ pasos**.

<!--en:76939824-->
2. **Reducir $\lambda$ hacia $0$:** Una vez que desaparece el sesgo del crítico, los errores TD futuros $\delta_{t+l}$ ($l \ge 1$) tienen media condicional cero y solo añaden varianza.

<!--en:213baf08-->
3. **Solo en transiciones no terminales**, donde $\gamma c - c = (\gamma - 1)c$ es independiente del estado; en cualquier estado donde una acción conlleva riesgo de terminación ($e(s') = 0$), $+c$ sesga al actor *en contra* de terminar.

<!--en:0bda4151-->
::: {.slide title="Resumen: estimadores de ventaja en el espectro TD-MC"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:50ad3804-->
| Estimador | Fórmula del peso de ventaja $\hat{A}_t$ | Sesgo (cuando $\hat{V} \neq V^\pi$) | Varianza de una muestra | ¿Requiere episodio terminado? |

<!--en:75377a47-->
| **TD de un paso ($\lambda = 0$)** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **Máximo** ($\gamma \mathbb{E}[e(s_{t+1})]$) | **Mínima** ($1$ transición) | **No** (totalmente en línea / 1 paso) |

<!--en:5cac73d6-->
| **Retorno de $n$ pasos** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | Decae como $\gamma^n \mathbb{E}[e(s_{t+n})]$ | Crece con el horizonte $n$ | **No** (horizonte de $n$ pasos) |

<!--en:cd6d6114-->
| **GAE ($\lambda \in (0, 1)$)** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ (`backward_scan`) | Ajustable mediante $1 - \lambda$ | Equilibrada en $\lambda \approx 0.95$ | Corte de segmento + bootstrap |

<!--en:1e07a48a-->
| **Monte Carlo ($\lambda = 1$)** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **Cero** (nivel de referencia exacto) | **Máxima** (suma completa de la cola) | **Sí** (o corte por truncamiento) |
