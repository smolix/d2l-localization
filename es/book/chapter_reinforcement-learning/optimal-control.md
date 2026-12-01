<!--en:e68f4615-->
# Control óptimo, LQR y control predictivo basado en modelos

<!--en:25f0563b-->
Con la programación dinámica (véase la :numref:`sec_valueiter`) resolvimos el problema del lago resbaladizo mediante barridos de una tabla de dieciséis valores de estado. Repetimos los barridos hasta que la ecuación de optimalidad de Bellman se cumplió en cada casilla. En los ejemplos que vimos después, desde Q-learning hasta la clonación de comportamiento (en inglés, behavior cloning), mantuvimos una fila de la tabla por estado. ¿Qué ocurre cuando el estado es un vector continuo $\mathbf{x}_t \in \mathbb{R}^d$ de posiciones, ángulos y velocidades, como en el vehículo de la :numref:`sec_mdp`, y la acción es una entrada de control continua $\mathbf{u}_t \in \mathbb{R}^m$ que actúa según la dinámica conocida $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$? Las cuadrículas se vuelven inviables al aumentar la dimensión. Si dividimos cada una de las $d$ coordenadas en $100$ intervalos, obtenemos $100^d$ casillas. Es la *maldición de la dimensionalidad* (en inglés, curse of dimensionality) de Bellman :cite:`BellmanDPBook`.

<!--en:2d9364b2-->
Mucho antes del aprendizaje profundo por refuerzo, la teoría de control resolvió este problema en espacios continuos de estados y acciones a partir de una observación algebraica de :citet:`Kalman.1960`. Supongamos que la dinámica de transición es lineal en el estado y el control y que el costo por etapa (en inglés, stage cost) es cuadrático en ambos. En esas condiciones, la programación dinámica de Bellman conserva la forma cuadrática de la función de valor en cada paso del cálculo hacia atrás. En lugar de una tabla de $100^d$ elementos, basta una matriz simétrica para parametrizar la función de valor exacta $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$. La matriz $\mathbf{P}_t$ es de $d \times d$ y tiene $d(d+1)/2$ elementos independientes. La actualización de Bellman (en inglés, Bellman backup) se reduce a la *recursión de Riccati*. La política óptima (en inglés, optimal policy) es la ley lineal de realimentación de estado $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$ del *regulador lineal cuadrático* (en inglés, linear-quadratic regulator, LQR) :cite:`Kalman.1960,Anderson.Moore.2007`.

<!--en:347d1d6a-->
La mayoría de los sistemas físicos son no lineales y los actuadores se saturan. Dos ideas extienden el LQR al control continuo no lineal y sustentan la optimización de trayectorias y la robótica modernas :cite:`Tedrake.2023,Bertsekas.2025`. El *LQR iterativo* (en inglés, iterative LQR, iLQR) :cite:`Li.Todorov.2004` linealiza la dinámica no lineal y aproxima el costo con una función cuadrática, en ambos casos alrededor de una trayectoria candidata. En cada iteración, la pasada hacia atrás resuelve un problema de LQR variable en el tiempo. La pasada hacia adelante usa esa solución para mejorar la trayectoria. El *control predictivo basado en modelos* (en inglés, model predictive control, MPC) :cite:`Rawlings.Mayne.Diehl.2017` convierte la optimización de trayectorias con horizonte finito en una política en lazo cerrado. En cada paso $t$, vuelve a resolver el problema de control en un horizonte móvil a partir del estado actual medido $\mathbf{x}_t$. Aplica solo la primera entrada de control $\mathbf{u}_{t|t}^*$ y vuelve a planificar en el paso $t+1$. En esta sección desarrollamos el LQR, el iLQR y el MPC con horizonte móvil. Veremos cuándo basta la realimentación lineal local y cuándo hace falta un bombeo de energía no lineal. También veremos cómo el MPC sienta las bases para la planificación con modelos de la dinámica aprendidos mediante redes neuronales, que retomaremos en la :numref:`sec_model_based`.

<!--en:ad8ea4d7-->
## Regulación lineal cuadrática

<!--en:f01a288f-->
### Dinámica en el espacio de estados y costos cuadráticos

<!--en:fc623c45-->
En la notación de la teoría de control, escribimos $\mathbf{x}_t \in \mathbb{R}^d$ para un estado continuo y $\mathbf{u}_t \in \mathbb{R}^m$ para una acción (o entrada de control). Mientras que el aprendizaje por refuerzo maximiza una recompensa $r(\mathbf{x}_t, \mathbf{u}_t)$, el control óptimo minimiza un costo por etapa $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$. Un sistema lineal en tiempo discreto evoluciona según la ecuación

<!--en:7c80c399-->
donde $\mathbf{A} \in \mathbb{R}^{d \times d}$ es la matriz de transición de estado y $\mathbf{B} \in \mathbb{R}^{d \times m}$ es la matriz de entrada de control. Esta ecuación es el equivalente en tiempo discreto de las ecuaciones diferenciales ordinarias lineales de la :numref:`sec_mdl-odes-solvers`. El estado objetivo es el origen $\mathbf{x} = \mathbf{0}$. En un horizonte finito de $H$ pasos, minimizamos el costo cuadrático total

<!--en:8e23e83b-->
donde $\mathbf{Q} \succeq \mathbf{0}$ y $\mathbf{Q}_H \succeq \mathbf{0}$ son matrices de costo del estado de $d \times d$, simétricas y semidefinidas positivas, y $\mathbf{R} \succ \mathbf{0}$ es una matriz de costo del control de $m \times m$, simétrica y definida positiva. La condición $\mathbf{R} \succ \mathbf{0}$ garantiza que los esfuerzos de control grandes siempre conlleven una penalización positiva. Así, la minimización respecto a $\mathbf{u}_t$ en cada paso tiene una única solución finita.

<!--en:6f1c41ad-->
### Programación dinámica exacta en espacios continuos y recursión de Riccati

<!--en:be89e91c-->
Sea $V_t(\mathbf{x})$ el costo futuro acumulado óptimo (en inglés, cost-to-go) desde el estado $\mathbf{x}$ en el paso $t \in \{0, \ldots, H\}$. En el paso terminal $t = H$ ya no queda ninguna entrada de control por aplicar y $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$, con $\mathbf{P}_H = \mathbf{Q}_H$. Al retroceder de $t+1$ a $t$, la ecuación de optimalidad de Bellman para un horizonte finito (véase la :numref:`sec_valueiter`) establece que

<!--en:1458829c-->
Supongamos por inducción hacia atrás que $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ para una matriz simétrica y semidefinida positiva $\mathbf{P}_{t+1} \succeq \mathbf{0}$. Al sustituir $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ y desarrollar la función de valor de acción (en inglés, action-value function) $Q_t(\mathbf{x}, \mathbf{u})$ que aparece entre llaves, obtenemos una función cuadrática estrictamente convexa en $\mathbf{u}$:

<!--en:b406a119-->
Al igualar a cero el gradiente respecto a $\mathbf{u}$,

<!--en:36c6c7ef-->
obtenemos en forma cerrada el único control óptimo:

<!--en:92801560-->
Al sustituir $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ en $Q_t(\mathbf{x}, \mathbf{u})$, comprobamos que $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ sigue siendo puramente cuadrática. La matriz $\mathbf{P}_t$ satisface la *recursión de Riccati en tiempo discreto*, que se calcula hacia atrás:

<!--en:bad37c53-->
La recursión se calcula una sola vez hacia atrás a partir de $\mathbf{P}_H = \mathbf{Q}_H$, sin necesidad de conocer ningún estado. A partir de ahí, controlar el sistema requiere poco cálculo. En cada paso, el controlador mide el estado $\mathbf{x}_t$ y lo multiplica por una ganancia almacenada, como muestra la :numref:`fig_rl_lqr_loop`.

<!--en:5e9dfeb3-->
![LQR en lazo cerrado. El controlador multiplica el estado medido $\mathbf{x}_t$ por la ganancia $-\mathbf{K}_t$. El sistema (la *planta*, en teoría de control) responde con el estado siguiente, que se mide a su vez. Antes de iniciar el lazo, se calculan todas las ganancias mediante la recursión de Riccati hacia atrás.](../img/mdl-rl-lqr-loop.svg)

<!--en:f92e6997-->
De la :eqref:`eq_lqr_gain` y la :eqref:`eq_riccati_recursion` se desprenden tres propiedades que conviene destacar:

<!--en:b3867507-->
1. **Sin maldición de la dimensionalidad:** Cada actualización de Bellman sustituye la minimización sobre el espacio infinito de acciones $\mathbb{R}^m$ para todos los estados de $\mathbb{R}^d$ por $O(d^3 + m^3)$ operaciones matriciales sobre $\mathbf{P}_{t+1}$.

<!--en:984fbcb8-->
2. **Ganancia de realimentación lineal:** La política óptima $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ es lineal en el estado. Para un horizonte y un costo terminal dados, la matriz de ganancia $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ depende solo de $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$ y es independiente del estado inicial $\mathbf{x}_0$.

<!--en:f5827be8-->
3. **Equivalencia de certeza:** Incluso si añadimos a la transición un ruido independiente $\mathbf{w}_t$ de media cero y covarianza $\boldsymbol{\Sigma}$ ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), el término cruzado $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ se anula. En ese paso, el ruido solo añade la constante $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ a la función de valor y la matriz óptima de realimentación $\mathbf{K}_t$ sigue siendo la misma (ejercicio :exref:`ex_optimal-control-certainty-equivalence`).

<!--en:02354bfa-->
Cuando el horizonte tiende a infinito ($H \to \infty$), bajo las condiciones habituales de controlabilidad y observabilidad, $\mathbf{P}_t$ converge a una solución estacionaria $\mathbf{P}_\infty$ de la *ecuación algebraica de Riccati en tiempo discreto* (en inglés, discrete algebraic Riccati equation, DARE). El controlador invariante en el tiempo $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ estabiliza la dinámica en lazo cerrado $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$. Todos los valores propios de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ quedan estrictamente dentro del círculo unitario, es decir, $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

<!--en:b52bbe6e-->
### El doble integrador

<!--en:48209fb7-->
Probamos `riccati_lqr` con el vehículo del ejemplo de ampliación del estado de la :numref:`sec_mdp`. Se trata de una masa unitaria que se mueve en línea recta. Su estado es $\mathbf{x}_t = (p_t, v_t)^\top$ (posición y velocidad), el control es $u_t$ (aceleración) y el paso temporal es $\Delta t = 0.1$. Por las leyes de Newton, $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ y $v_{t+1} = v_t + u_t \Delta t$. Penalizamos las desviaciones de posición y velocidad con $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ y hacemos un barrido de valores del peso del esfuerzo de control $r_u \in \{0.01, 0.10, 1.00\}$ en $\mathbf{R} = [r_u]$:

<!--en:593574f7-->
También podemos representar las trayectorias de la posición $p_t$ en lazo cerrado, a partir de $\mathbf{x}_0 = (1, 0)^\top$, con cada una de las tres penalizaciones del esfuerzo de control:

<!--en:deb10f65-->
Veamos las dos componentes de la ley de realimentación estacionaria $u_t^* = -k_p p_t - k_v v_t$. La programación dinámica ha deducido automáticamente un controlador *proporcional-derivativo* (en inglés, proportional-derivative, PD). Este contrarresta el error de posición $p_t$ con la ganancia $k_p$ y amortigua la velocidad $v_t$ con la ganancia $k_v$. Cuando el esfuerzo de control cuesta poco ($R = 0.01$), el LQR elige ganancias altas $\mathbf{K}_\infty = [7.613, 4.585]$. La norma del estado decrece asintóticamente con un factor de contracción de $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ por paso. Cuando el esfuerzo de control cuesta más ($R = 1.00$), las ganancias $\mathbf{K}_\infty = [0.930, 1.395]$ producen aceleraciones más suaves. El factor de contracción es $\rho = 0.930$ y el costo acumulado $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ es mayor ($P_{00} = 15.00$ frente a $6.02$).

<!--en:38ae19ce-->
## Linealización de un sistema no lineal alrededor de un punto de equilibrio

<!--en:d141faa3-->
### Linealización analítica de `Pendulum-v1`

<!--en:5ba48bcf-->
Consideremos ahora el péndulo invertido (`Pendulum-v1`), un benchmark de control que retomaremos en el resto de este capítulo y en el :numref:`chap_deep_rl`. Una varilla rígida de masa $m = 1$ y longitud $l = 1$ está articulada en uno de sus extremos. Sobre ella actúan la gravedad, con aceleración $g = 10$, y un par motor acotado $u_t \in [-2, 2]$. Su estado continuo es $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$. Medimos el ángulo $\vartheta_t$ desde la vertical superior ($\vartheta = 0$ con la varilla hacia arriba, $\vartheta = \pi$ con la varilla colgando hacia abajo). La velocidad angular es $\dot\vartheta_t \in [-8, 8]$. El par gravitatorio alcanza su valor máximo en la horizontal ($\vartheta = \pi/2$), donde vale $mgl/2 = 5 > 2$. Debido a esta *limitación del par motor*, un solo empuje no basta para elevar la varilla directamente de la posición inferior a la superior. Para un paso del simulador de $\Delta t = 0.05\text{ s}$, el método de Euler semiimplícito da la transición $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$

<!--en:4ad09bd2-->
con la velocidad angular limitada al intervalo $[-8, 8]$. El costo cuadrático por etapa es $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$. Para calcularlo, reducimos el ángulo $\vartheta_t$ al intervalo $[-\pi, \pi]$. A este costo le corresponden las matrices $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ y $\mathbf{R} = [[0.001]]$. De forma equivalente, en cada paso se obtiene la recompensa $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$. Los episodios estándar del benchmark duran $200$ pasos ($10\text{ s}$). Un péndulo sin control obtiene un retorno de entre $-1{,}200$ y $-1{,}500$, aproximadamente. Un controlador que eleva la varilla por balanceo (en inglés, swing-up) y la mantiene en equilibrio en la vertical superior obtiene un retorno medio de unos $-200$ o más favorable en los episodios con estados iniciales aleatorios del benchmark. Aquí planificamos con las ecuaciones de movimiento conocidas de la :eqref:`eq_pendulum_discrete`. Volveremos a este benchmark en la :numref:`sec_deeprl`, la :numref:`sec_sac` y la :numref:`sec_model_based`, donde el agente deberá actuar o aprender un modelo de la dinámica sin conocer las ecuaciones de movimiento.

<!--en:8552cd51-->
El estado vertical superior $\mathbf{x}^* = (0, 0)^\top$ con par nulo $u^* = 0$ es un punto fijo, pues $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Alrededor de cualquier par de referencia $(\bar{\mathbf{x}}, \bar{u})$, el desarrollo de Taylor de primer orden da un modelo local de la transición no lineal. El modelo es lineal respecto a las desviaciones $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ y $\delta u_t = u_t - \bar{u}$:

<!--en:87d91525-->
En la región donde el recorte de la velocidad angular no está activo, derivamos la :eqref:`eq_pendulum_discrete` respecto a $(\vartheta_t, \dot\vartheta_t)$ y a $u_t$. Obtenemos $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ y $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$:

<!--en:6ff9e26c-->
En el equilibrio vertical superior, la matriz jacobiana en lazo abierto $\mathbf{A}$ tiene un valor propio inestable $\lambda_1 = 1.2133 > 1$. La componente de una pequeña perturbación en la dirección propia inestable crece exponencialmente a un ritmo superior al $21\%$ por paso, como se aprecia en el retrato de fase de la :numref:`sec_mdl-odes-solvers`. Al resolver la recursión de Riccati con las matrices de costo de `Pendulum-v1`, $\mathbf{Q} = \textrm{diag}(1, 0.1)$ y $\mathbf{R} = [[0.001]]$, obtenemos la ganancia de realimentación $\mathbf{K}_\infty = [19.693, 5.263]$. Con esta ganancia, ambos valores propios en lazo cerrado quedan dentro del círculo unitario ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$).

<!--en:929b3736-->
### Saturación del par motor y cuenca de atracción

<!--en:bf42e44a-->
¿Hasta qué desviación angular respecto a la vertical superior puede este controlador lineal estabilizar el péndulo si el par motor se limita a $[-2, 2]$? El par gravitatorio que hace caer el péndulo es $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, mientras que el motor suministra como máximo $|u| = 2$. Al alejarse de la vertical superior, en cuanto $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), la magnitud del par gravitatorio supera el par máximo con que el motor puede sostener la varilla. Probamos la política LQR con saturación $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ con la dinámica no lineal completa del péndulo. Partimos del reposo con cinco ángulos iniciales $\vartheta_0$:

<!--en:e0b29754-->
Por debajo del umbral de sujeción estática ($\vartheta_0 = 0.20$ y $0.40\text{ rad}$), el LQR lineal lleva el péndulo directamente a la vertical superior ($\vartheta_{200} = 0.000$) con un costo casi nulo (retornos de $-0.32$ y $-2.97$). Justo por encima del umbral ($\vartheta_0 = 0.50\text{ rad}$), ni siquiera el par máximo en sentido negativo $u = -2$ logra detener la caída. Tras 200 pasos, la varilla sigue oscilando de un lado a otro de la posición inferior (retorno de $-770.94$). Más allá del umbral, el resultado deja de ser monótono en $\vartheta_0$. Con un ángulo inicial de $0.60\text{ rad}$, la varilla también cae. Tras unas cuantas oscilaciones, sube por azar lo bastante despacio para que el controlador con saturación la estabilice (retorno de $-546.37$). Desde la posición inferior ($\vartheta_0 = \pi$), el controlador lineal obtiene un retorno de $-1471.86$ y la varilla nunca llega a la posición superior. Como el par motor es limitado ($u_{\max} = 2 < 5$), la elevación por balanceo desde $\vartheta_0 = \pi$ requiere *bombeo de energía*. Se aplica un empuje en un sentido y se invierte el par cuando el péndulo vuelve a pasar por la posición inferior para acumular energía cinética y potencial. Se pasa a estabilizar la varilla en la vertical superior cuando entra en la cuenca de captura directa.

<!--en:6782f321-->
## Optimización no lineal de trayectorias mediante LQR iterativo

<!--en:eaf66320-->
### Linealización a lo largo de una trayectoria

<!--en:7af0af04-->
Una única linealización en $(\mathbf{0}, 0)$ no capta la curvatura del término no lineal sen$(\vartheta)$ durante una oscilación que parte de $\vartheta_0 = \pi$. La *regulación lineal cuadrática iterativa* (iLQR) :cite:`Li.Todorov.2004` es una variante de Gauss-Newton de la programación dinámica diferencial :cite:`Mayne.1966`. El método linealiza la dinámica a lo largo de toda una trayectoria nominal.

<!--en:38d13582-->
Para respetar el límite del par motor $u_t \in [-2, 2]$ con una transformación diferenciable, parametrizamos $u_t = 2\tanh(v_t)$ mediante la variable de control sin restricciones $v_t \in \mathbb{R}$. Partimos de una secuencia nominal de control cualquiera $\bar{v}_{0:H-1}$ y de la trayectoria $\bar{\mathbf{x}}_{0:H}$ que se obtiene al simular hacia adelante la dinámica no lineal real $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$. Omitimos el recorte de la velocidad angular porque la maniobra de elevación por balanceo que veremos a continuación nunca alcanza ese límite. En cada iteración del iLQR hacemos dos pasadas:

<!--en:afcc99c6-->
1. **Pasada de Riccati hacia atrás a lo largo de $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$:** En cada paso $t = H-1, \ldots, 0$, calculamos las matrices jacobianas locales $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ y $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$. Construimos una aproximación de Taylor de segundo orden de la perturbación del valor de acción $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$. Para ello usamos los gradientes $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$ y las hessianas $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$ del costo por etapa, junto con el gradiente $\mathbf{v}_{\mathbf{x},t+1}$ y la hessiana $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$ de la función de valor del paso siguiente:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   donde $\mu > 0$ es un término de amortiguamiento de Levenberg-Marquardt. Al minimizar respecto a $\delta v_t$, obtenemos un paso de control anticipativo en lazo abierto $k_t = -q_{v,t}/q_{vv,t}$ y una ganancia de realimentación lineal local $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$.

<!--en:361fe6f1-->
2. **Simulación hacia adelante mediante búsqueda lineal con retroceso:** Como el modelo lineal solo es preciso cerca de $(\bar{\mathbf{x}}_t, \bar{v}_t)$, simulamos la *dinámica no lineal real* con un tamaño de paso $\alpha \in \{1, 1/2, 1/4, \ldots\}$,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$
   :eqlabel:`eq_ilqr_forward`

   y aceptamos el primer valor de $\alpha$ que reduzca el costo real de la trayectoria no lineal.

<!--en:d6d8b592-->
Veamos cómo influye el diseño del costo de la trayectoria. Para bombear energía desde $\vartheta_0 = \pi$, el péndulo debe pasar por $\vartheta > \pi$ tras un balanceo inicial hacia el lado contrario. Desde allí regresa con impulso hacia $\vartheta = 0$. Si damos mucho peso a la penalización cuadrática $\vartheta_t^2$ en cada paso inicial $t$, un método local de gradiente evita alejar el péndulo de $0$ porque $\vartheta_t^2$ aumenta durante el balanceo hacia atrás. Damos poco peso al costo del estado durante el balanceo ($q_{\textrm{run}} = 0.02$ para $t < H - 20$) y mucho peso durante el intervalo final de captura ($q_T = 100$ para $t \geq H - 20$). Así, el iLQR aprovecha los primeros pasos para bombear energía y los últimos para estabilizar la varilla en $(\vartheta, \dot\vartheta) = (0, 0)$:

<!--en:6c2fa944-->
Veamos la trayectoria que encuentra el iLQR en 35 iteraciones al partir de la posición inferior $(\pi, 0)$:

<!--en:eae7aee9-->
- **Pasos de 0 a 10 (balanceo inicial hacia atrás):** El controlador empuja el péndulo hacia la izquierda ($u_0 = -1.782$) hasta alcanzar $\vartheta_{10} = 2.652\text{ rad}$.

<!--en:cfc48410-->
- **Pasos de 10 a 30 (bombeo de energía):** El controlador invierte el sentido del par ($u_{10} = +0.965 \to u_{20} = +1.681$). El péndulo pasa por el punto más bajo y sube hasta $\vartheta_{30} = 4.038\text{ rad}$ en el lado opuesto, donde acumula energía potencial gravitatoria.

<!--en:dc509d95-->
- **Pasos de 30 a 60 (ascenso rápido y estabilización):** El controlador vuelve a invertir el sentido del par ($u_{30} = -1.807 \to u_{40} = -1.832$). El péndulo pasa por el punto más bajo con una rapidez angular de hasta $5.7\text{ rad/s}$. Al rebasar la horizontal en el ascenso, la velocidad angular aún es $\dot\vartheta_{40} = -4.440\text{ rad/s}$ ($\vartheta_{40} = 1.567\text{ rad}$). Luego entra en la cuenca de captura directa ($\vartheta_{50} = 0.375\text{ rad}$) y frena suavemente hasta quedar en reposo en la vertical superior ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

<!--en:7e6e2474-->
Este plan es un óptimo local. Puede haber una trayectoria de elevación por balanceo mejor. En cada iteración, el iLQR solo acepta una trayectoria si mejora la anterior, por lo que el resultado depende de la secuencia inicial de controles. `ilqr_swingup` parte de una secuencia con un empuje pequeño durante los primeros 15 pasos ($\bar{v}_t = 0.2$) y nulo después. El amortiguamiento $\mu$ se mantiene fijo. Si partimos de $\bar{v} = 0$, las mismas 35 iteraciones no bastan para dejar la varilla en reposo en la posición superior. Más adelante veremos que la elección de la secuencia inicial determina si el controlador logra recuperarse de un golpe.

<!--en:64648dcc-->
## Control predictivo basado en modelos con horizonte móvil

<!--en:0701b5a3-->
### Planes en lazo abierto, tubos de realimentación local y replanificación en línea

<!--en:a4d41115-->
Una trayectoria óptima $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ por sí sola no constituye un controlador robusto. Podemos ejecutar el plan de tres maneras:

<!--en:474eb915-->
1. **Ejecución en lazo abierto:** Aplicamos la secuencia precalculada $\bar{u}_t$ sin tener en cuenta el estado real $\mathbf{x}_t$. Como el equilibrio vertical superior es un punto de silla inestable, basta una pequeña perturbación o una deriva numérica para que la trayectoria se aparte del plan.

<!--en:2f4c7d72-->
2. **Seguimiento con LQR variable en el tiempo (TV-LQR):** Tomamos las matrices de realimentación local $\mathbf{K}_t$ de la última pasada hacia atrás del iLQR y aplicamos $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$. Así se forma un tubo de realimentación lineal local alrededor de la trayectoria nominal sin costo de planificación en línea. Un impulso fuerte puede sacar el estado $\mathbf{x}_t$ del tubo. El seguimiento falla si hace falta volver a bombear energía para elevar el péndulo por balanceo.

<!--en:2f5b9dfe-->
3. **Control predictivo basado en modelos (MPC) con horizonte móvil:** En cada paso temporal $t$, observamos el estado real $\mathbf{x}_t$ y volvemos a resolver el problema de control con horizonte finito en una ventana de predicción que parte de $\mathbf{x}_t$. Para la inicialización con el plan anterior (en inglés, warm start), desplazamos ese plan un paso. Aplicamos *solo la primera entrada de control* $u_{t|t}^*$ y repetimos el procedimiento en $t+1$ :cite:`Rawlings.Mayne.Diehl.2017`.

<!--en:1b060e36-->
La función `mpc_action` concreta dos detalles del tercer método. El primero es la longitud de la ventana. Al desplazar el plan, este se acorta un paso. Por eso la ventana abarca al principio los 80 pasos del plan nominal y se acorta con él. Cuando quedan `H_min` $= 25$ pasos, se rellena el plan con ceros para que la ventana siga avanzando con esa longitud. El segundo detalle es qué hacer si falla la inicialización con el plan anterior. El iLQR es un método local. Por eso el plan que se obtiene con esa inicialización permanece cerca de la trayectoria anterior, incluso si esta ya no lleva a la vertical superior. Si el plan reoptimizado termina a más de $0.2\text{ rad}$ de la vertical superior, `mpc_action` lo descarta y planifica una nueva elevación por balanceo en `H_mpc` $= 60$ pasos ($3\text{ s}$). Para ello parte del empuje inicial que `ilqr_swingup` usa de forma predeterminada.

<!--en:64104767-->
Comparamos los tres controladores durante $T = 120$ pasos a partir de $\mathbf{x}_0 = (\pi, 0)$. Un impulso externo cambia la velocidad angular del péndulo en $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ en el paso $t = 45$, justo cuando el péndulo rebasa la horizontal en su ascenso hacia la cuenca de captura directa:

<!--en:a744764b-->
La :numref:`fig_rl_optimal_control` reúne las tres etapas de esta sección. El primer panel muestra las curvas de nivel del costo futuro acumulado del LQR local y el límite de saturación del par motor alrededor del equilibrio vertical superior. El segundo muestra la trayectoria de bombeo de energía del iLQR en el plano de fases $(\vartheta, \dot\vartheta)$. El tercero muestra las trayectorias de rechazo de perturbaciones ante el impulso fuerte de $\Delta\dot\vartheta = +2.2\text{ rad/s}$ en $t = 45$.

<!--en:f1f9ce22-->
![Control óptimo desde el LQR local hasta el MPC de horizonte móvil. (a) Curvas de nivel del costo futuro acumulado $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ del LQR alrededor del equilibrio vertical superior. La línea de puntos marca la frontera de la región de sujeción estática $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$. Desde $\vartheta_0 = 0.40\text{ rad}$, la trayectoria converge al origen (azul). Desde $\vartheta_0 = 0.50\text{ rad}$, el par motor se satura (la restricción es $|u| \leq 2$) y el péndulo cae (línea naranja discontinua). (b) Trayectoria de elevación por balanceo de 80 pasos del iLQR en el plano de fases $(\vartheta, \dot\vartheta)$. El controlador bombea energía desde $(\pi, 0)$ hasta alcanzar $\vartheta_{30} = 4.04\text{ rad}$. Luego el péndulo vuelve a pasar con impulso por el punto más bajo y llega al equilibrio vertical superior $(0, 0)$. (c) Ángulo $\vartheta_t$ reducido al intervalo principal cuando se aplica un impulso de $\Delta\dot\vartheta = +2.2\text{ rad/s}$ en $t = 45$ ($2.25\text{ s}$, línea vertical de puntos). El control en lazo abierto y el TV-LQR fallan. El MPC de horizonte móvil planifica una nueva elevación por balanceo y devuelve el péndulo a $\vartheta = 0$.](../img/mdl-rl-optimal-control.svg)

<!--en:c494df1b-->
Los tres niveles de perturbación del benchmark del péndulo permiten distinguir con claridad cómo responde cada controlador:

<!--en:827bdd9c-->
- **Sin perturbación ($\Delta\dot\vartheta = 0.0$):** Los tres controladores elevan el péndulo por balanceo y obtienen retornos entre $-332$ y $-334$ en los 120 pasos. Estos retornos son inferiores al valor de $-200$ citado para el benchmark por dos razones. En primer lugar, partimos de la posición inferior, el peor estado, mientras que el benchmark promedia los resultados de estados iniciales aleatorios. En segundo lugar, el iLQR minimiza el costo de la trayectoria, que da poco peso al estado durante el balanceo. El retorno se calcula con la recompensa del péndulo. Durante los últimos 40 pasos, después de $t=80$, el péndulo empieza a desviarse del punto de silla inestable con el control en lazo abierto y llega a $\vartheta_{120} = +0.075\text{ rad}$. El TV-LQR y el MPC lo mantienen en $\vartheta_{120} = 0.000\text{ rad}$.

<!--en:bf667b07-->
- **Perturbación moderada ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** En lazo abierto, el golpe desvía al péndulo de la trayectoria prevista mientras se sigue aplicando la secuencia de control precalculada. El péndulo vuelve a caer y termina en $\vartheta_{120} = -2.939\text{ rad}$ (retorno de $-502.3$). Tanto el TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, retorno de $-333.9$) como el MPC ($\vartheta_{120} = +0.000\text{ rad}$, retorno de $-331.7$) compensan el impulso y mantienen la varilla en la vertical superior.

<!--en:9ba62eeb-->
- **Perturbación fuerte ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** El impulso detiene el ascenso y el péndulo vuelve a caer hacia la posición inferior. Con la realimentación lineal del TV-LQR alrededor de la trayectoria nominal anterior, el par motor se satura y el seguimiento falla ($\vartheta_{120} = +1.959\text{ rad}$, retorno de $-797.9$). Para recuperar el equilibrio, hace falta volver a bombear energía y elevar el péndulo por balanceo. La maniobra queda fuera del entorno en el que vale la aproximación lineal de la trayectoria anterior. El MPC devuelve el péndulo al equilibrio vertical superior ($\vartheta_{120} = 0.000\text{ rad}$, retorno de $-558.2$) gracias a la regla de reinicialización. En el paso en que se aplica el impulso, el plan inicializado con el anterior ya no alcanza la vertical superior. Por eso `mpc_action` planifica una nueva elevación por balanceo desde el estado posterior al impulso. El MPC sigue ese nuevo plan. Si solo se usara el plan anterior como estimación inicial, el nuevo plan permanecería cerca de la trayectoria anterior y el péndulo no recuperaría el equilibrio.

<!--en:d06401f6-->
### Del control clásico al aprendizaje por refuerzo

<!--en:ef0d2db7-->
La :numref:`tab_control_vs_rl` resume las correspondencias entre el control óptimo clásico y el aprendizaje por refuerzo. También muestra cómo se relaja cada uno de los supuestos del LQR y del iLQR en las próximas secciones de este capítulo y en el :numref:`chap_deep_rl`:

<!--en:de521a8c-->
:Correspondencias entre el control óptimo clásico y el aprendizaje por refuerzo.

<!--en:b095358b-->
| Concepto | Control óptimo clásico | Aprendizaje por refuerzo |

<!--en:feae8bf9-->
| Variables | estado $\mathbf{x}_t \in \mathbb{R}^d$, control $\mathbf{u}_t \in \mathbb{R}^m$ | estado $s_t \in \mathcal{S}$, acción $a_t \in \mathcal{A}$ |

<!--en:a470ed08-->
| Objetivo | minimizar el costo acumulado $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | maximizar el retorno descontado esperado $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |

<!--en:97fdce49-->
| Función de valor | costo futuro acumulado $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | valor de estado $V^\pi(s)$ o valor de acción $Q^\pi(s, a)$ |

<!--en:23e91ca9-->
| Actualización de Bellman | recursión de Riccati según la :eqref:`eq_riccati_recursion` | operador de esperanza de Bellman u operador de optimalidad de Bellman (:numref:`sec_valueiter`) |

<!--en:34993305-->
| Dinámica no lineal conocida $f$ | optimización de trayectorias mediante gradientes (iLQR o DDP) + MPC | búsqueda en árbol o MPC basado en muestreo (:numref:`sec_model_based`) |

<!--en:555994e6-->
| Dinámica desconocida, modelo aprendido $\hat{f}_\phi$ | identificación de sistemas + MPC con equivalencia de certeza | aprendizaje por refuerzo basado en modelos con el método de disparo aleatorio o CEM (:numref:`sec_model_based`) |

<!--en:a912dbc4-->
| Dinámica desconocida, sin modelo | control adaptativo sin modelo | gradiente de política (:numref:`sec_policygradient`, :numref:`sec_deeprl`), PPO (:numref:`sec_ppo`), DQN (:numref:`sec_dqn`), SAC (:numref:`sec_sac`) |

<!--en:a9ae8950-->
Si desconocemos la dinámica $f$ y debemos actuar sin ajustar un modelo de transición, no podemos calcular las matrices jacobianas $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ y $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ que requiere la recursión de Riccati hacia atrás. La :numref:`sec_policygradient` muestra cómo prescindir de esas derivadas con una política estocástica $\pi_\theta(a \mid s)$. Para ello, derivamos la log-probabilidad de las acciones muestreadas de la propia política.

<!--en:30ac03ff-->
## Resumen

<!--en:74c7b621-->
Para una dinámica lineal $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ y costos cuadráticos $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, la programación dinámica de Bellman hacia atrás admite una solución exacta en forma cerrada en un espacio de estados continuo. El costo futuro acumulado es cuadrático, $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$, y la matriz $\mathbf{P}_t$ satisface la recursión de Riccati hacia atrás. La política óptima es la ley de realimentación lineal $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR). Al linealizar un sistema no lineal alrededor de un punto fijo inestable mediante sus matrices jacobianas analíticas, obtenemos un controlador local. Este estabiliza el péndulo desde los estados de la cuenca de captura directa, delimitada por el par máximo del motor. Fuera de esa cuenca, el controlador falla si es necesario bombear energía para elevar el péndulo por balanceo. En cada iteración, el LQR iterativo (iLQR) linealiza la dinámica y aproxima el costo por una función cuadrática alrededor de una trayectoria nominal. Con pasadas hacia atrás de la recursión de Riccati y simulaciones no lineales hacia adelante, encuentra trayectorias que bombean energía en varias fases. La ejecución de un plan en lazo abierto falla ante las perturbaciones. El LQR variable en el tiempo con realimentación alrededor de una trayectoria fija solo compensa perturbaciones pequeñas. El control predictivo basado en modelos (MPC) con horizonte móvil vuelve a resolver en cada paso el problema de horizonte finito desde el estado actual. Así, el sistema recupera el equilibrio incluso cuando una perturbación fuerte exige una trayectoria completamente nueva.

<!--en:2294243a-->
## Ejercicios

<!--en:dc95d141-->
1. **El método de completar el cuadrado en la actualización de Riccati.** Escriba $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ y $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$.
    1. Desarrolle el producto para demostrar que, para todo $\mathbf{x} \in \mathbb{R}^d$ y todo $\mathbf{u} \in \mathbb{R}^m$, se cumple

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       donde $\mathbf{P}_t$ se obtiene de la :eqref:`eq_riccati_recursion`.
    1. Use $\mathbf{R} \succ \mathbf{0}$ y $\mathbf{P}_{t+1} \succeq \mathbf{0}$ para deducir que $\mathbf{S}_{t+1} \succ \mathbf{0}$. Demuestre que $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ es el único minimizador global de $Q_t(\mathbf{x}, \mathbf{u})$ y deduzca que $\mathbf{P}_t \succeq \mathbf{0}$.
    1. Verifique la forma estabilizada de Joseph

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       y explique por qué cada sumando del lado derecho es una matriz semidefinida positiva, incluso si se sustituye $\mathbf{K}_t$ por una matriz de realimentación arbitraria $\mathbf{K}$.

<!--en:feed7733-->
1. **Equivalencia de certeza con ruido gaussiano aditivo.** Suponga que en la dinámica lineal de la :eqref:`eq_lqr_dynamics` intervienen los vectores de ruido independientes y de media cero $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$. Su covarianza es $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$ y la dinámica perturbada es $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$.
    1. Demuestre por inducción hacia atrás que el costo futuro acumulado óptimo es $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$. La matriz $\mathbf{P}_t$ satisface exactamente la misma recursión determinista de Riccati de la :eqref:`eq_riccati_recursion` y la constante es $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$.
    1. Deduzca que la política óptima de realimentación $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ es independiente de la covarianza del ruido $\boldsymbol{\Sigma}$. ¿En qué punto del razonamiento deja de cumplirse la equivalencia de certeza si el ruido es multiplicativo y la dinámica es $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$?
   :exlabel:`ex_optimal-control-certainty-equivalence`

<!--en:36b5f72e-->
1. [code] **Controlabilidad y límite de horizonte infinito.** Un sistema lineal $(\mathbf{A}, \mathbf{B})$ cuyo estado tiene $d$ componentes es *controlable* si la matriz de controlabilidad $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ tiene rango fila completo, igual a $d$.
    1. Demuestre que, si se parte de $\mathbf{x}_0 = \mathbf{0}$, el estado que se alcanza tras $d$ pasos es $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$. Deduzca que el rango fila completo de $\mathcal{C}$ es una condición necesaria y suficiente para alcanzar cualquier estado objetivo de $\mathbb{R}^d$ en $d$ pasos.
    1. Calcule $\textrm{rank}(\mathcal{C})$ y $\det(\mathcal{C})$ para el doble integrador $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ y para el péndulo linealizado alrededor del equilibrio vertical superior $(\mathbf{A}_p, \mathbf{B}_p)$.
    1. Tome $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ como variante sin entrada de control. Considere el sistema inestable desacoplado $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$, en el que el control solo actúa sobre la segunda coordenada. Ejecute `riccati_lqr` con las matrices de ese sistema para $H \in \{10, 50, 100\}$. ¿Qué elemento de $\mathbf{P}_0$ diverge cuando $H \to \infty$ y por qué?

<!--en:62e380fc-->
1. [code] **Moldeo de energía frente a optimización de trayectorias.** En el control no lineal clásico se suele elevar el péndulo por balanceo mediante el control de su energía mecánica total $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$. Esta energía vale $E^* = \frac{1}{2}mgl = 5$ en el equilibrio vertical superior en reposo $(\vartheta=0, \dot\vartheta=0)$ y $-5$ en la posición inferior en reposo $(\vartheta=\pi, \dot\vartheta=0)$ :cite:`Tedrake.2023`.
    1. Demuestre que, a lo largo de las trayectorias en tiempo continuo sin fricción ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), la derivada de la energía respecto al tiempo es $\dot E = u\dot\vartheta$. Deduzca que, al aplicar el par $u = -k_E (E - E^*)\dot\vartheta$ con $k_E > 0$, el error cuadrático $(E - E^*)^2$ decrece monótonamente siempre que $\dot\vartheta \neq 0$.
    1. Implemente un controlador híbrido para `pendulum_step` que aplique el bombeo de energía con par limitado $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ (con un breve impulso inicial $u_0 = 2$) cuando $|\textrm{wrap}(\vartheta)| > 0.35$. Haga que cambie al controlador LQR del equilibrio vertical superior $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ en cuanto se cumpla $|\textrm{wrap}(\vartheta)| \leq 0.35$. Compare el retorno que obtiene en 200 pasos desde $(\pi, 0)$ con el del iLQR.

<!--en:3ae20b74-->
1. [code] **Longitud del horizonte y costo terminal en el MPC.** `mpc_action` vuelve a optimizar el plan desplazado con un horizonte de al menos `H_min` $= 25$ pasos. Si ese plan no alcanza la posición superior, planifica una nueva elevación por balanceo con un horizonte de `H_mpc` $= 60$ pasos ($3\text{ s}$).
    1. Repita el experimento de esta sección para $\Delta\dot\vartheta = +2.2$ con `H_mpc` $\in \{15, 25, 40, 60\}$. ¿Con qué horizontes consigue el MPC devolver el péndulo a la posición superior? Compárelos con el número de pasos que requiere la elevación por balanceo nominal para alcanzar esa posición. Explique por qué un horizonte corto deja al planificador atrapado cerca de la posición inferior.
    1. Sustituya la matriz de costo terminal $q_T \mathbf{Q}_{\textrm{base}}$ de `ilqr_swingup` por la solución de horizonte infinito de la DARE, la matriz $\mathbf{P}_\infty$ que calcula `riccati_lqr` en el equilibrio vertical superior. Considere estados iniciales que ya se encuentran en la cuenca de atracción de ese equilibrio ($|\vartheta_0| \leq 0.35$). Demuestre que, para el modelo lineal sin saturación del par motor, un controlador LQR con horizonte móvil y costo terminal $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ produce el control óptimo *exacto* de horizonte infinito $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ incluso con un horizonte de predicción de un solo paso, $H = 1$.

<!--en:b2493278-->
1. **Coestados de Pontryagin y gradientes de la función de valor.** Considere un sistema determinista suave $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ con costo $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$. Introduzca los multiplicadores de Lagrange (llamados *coestados* o *adjuntos*) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ para las restricciones $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$.
    1. Derive el lagrangiano $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ respecto a $\mathbf{x}_t$ y a $\mathbf{u}_t$ para obtener la ecuación adjunta hacia atrás

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       y el gradiente $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ :cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`.
    1. Compare la recursión hacia atrás de los adjuntos con el vector $\mathbf{v}_{\mathbf{x},t}$ y el escalar $q_{v,t}$, ambos de primer orden, de la pasada hacia atrás de `ilqr_swingup`. Compárela también con la retropropagación a través del tiempo de la :numref:`sec_bptt`. ¿Qué información añade la recursión de segundo orden del iLQR para la hessiana $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ a la que proporciona la retropropagación a través del tiempo de primer orden?

<!--en:5c578ac8-->
[Discusiones](https://d2l.discourse.group/t/36887)

<!--en:964cfee6-->
Control óptimo, LQR y control predictivo basado en modelos<br>**regulación lineal cuadrática · recursión de Riccati hacia atrás · linealización local · LQR iterativo · MPC con horizonte móvil**

<!--en:0fe41d6b-->
::: {.slide title="Espacios de estados continuos y maldición de la dimensionalidad de Bellman"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:519a32a5-->
- **Maldición de la dimensionalidad:** Discretizar cada una de las $d$ coordenadas del estado en $100$ intervalos requiere $100^d$ casillas en la cuadrícula ($10^{28}$ para un brazo robótico de 7 articulaciones con $d = 14$).

<!--en:5f7aa81b-->
- **Observación algebraica de Kalman (1960):** Con una dinámica lineal y costos cuadráticos por etapa, la función de valor exacta conserva la forma cuadrática $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ y basta con $d(d+1)/2$ elementos independientes de la matriz.

<!--en:becc2d74-->
::: {.slide title="El problema del regulador lineal cuadrático (LQR)"}

<!--en:e82de56e-->
[Dinámica lineal y costos cuadráticos]{.kicker}

<!--en:b1606d16-->
- **Dinámica y penalizaciones:** Las matrices $\mathbf{A}, \mathbf{B}$ determinan la evolución del estado. La matriz $\mathbf{Q} \succeq \mathbf{0}$ penaliza el error de estado y $\mathbf{R} \succ \mathbf{0}$ impone una penalización positiva a todo esfuerzo de control distinto de cero.

<!--en:7be432e0-->
::: {.slide title="Programación dinámica exacta en espacios continuos"}

<!--en:3b1a2852-->
[Desarrollo de la actualización de Bellman]{.kicker}

<!--en:f853f082-->
La inducción hacia atrás parte de $t = H$ ($\mathbf{P}_H = \mathbf{Q}_H$). Si el costo futuro acumulado en el paso $t+1$ es cuadrático, $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top\mathbf{P}_{t+1}\mathbf{x}'$, la ecuación de optimalidad de Bellman queda así:

<!--en:100e9be2-->
- **Función cuadrática estrictamente convexa en $\mathbf{u}$:** Al desarrollar la función de valor de acción $Q_t(\mathbf{x}, \mathbf{u})$ entre llaves, los términos se agrupan en tres partes: los términos cuadráticos en $\mathbf{x}$, los términos cruzados $2\mathbf{u}^\top\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x}$ y el término cuadrático de control $\mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u}$.

<!--en:7d5edaaf-->
- **Optimalidad de primer orden:** Al imponer $\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0}$, se obtiene una solución analítica en forma cerrada para la actualización de Bellman.

<!--en:4f00e5de-->
::: {.slide title="Recursión de Riccati hacia atrás y matriz de ganancia"}

<!--en:bcdef964-->
[Realimentación lineal de estado en forma cerrada]{.kicker}

<!--en:757c5394-->
- **Tres propiedades estructurales:** (1) Se requieren $O(d^3 + m^3)$ operaciones matriciales por paso. (2) La ganancia $\mathbf{K}_t$ es independiente del estado inicial $\mathbf{x}_0$. (3) El ruido gaussiano aditivo $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ no modifica $\mathbf{K}_t$ (*equivalencia de certeza*).

<!--en:0e33df82-->
::: {.slide title="Doble integrador: obtención de un controlador PD mediante LQR" layout="tight"}

<!--en:5bb47a6b-->
[Realimentación estacionaria de horizonte infinito]{.kicker}

<!--en:01b93a7d-->
::: {.slide title="Doble integrador: obtención de un controlador PD mediante LQR (cont.)" layout="tight"}

<!--en:5bb47a6b-2-->
[Realimentación estacionaria de horizonte infinito]{.kicker}

<!--en:1453b7fd-->
Al aplicar `riccati_lqr` a un vehículo que se mueve en una dimensión, con estado $\mathbf{x}_t = (p_t, v_t)^\top$ y aceleración $u_t$ como entrada de control, se obtiene automáticamente un controlador proporcional-derivativo (PD) $u_t^* = -k_p p_t - k_v v_t$:

<!--en:20e15f8f-->
- **Estabilidad asintótica:** Cuando $H \to \infty$, se cumple $\mathbf{P}_t \to \mathbf{P}_\infty$, donde el límite es la solución de la ecuación algebraica de Riccati en tiempo discreto. Con la ganancia resultante, todos los valores propios de $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ quedan estrictamente dentro del círculo unitario ($\rho < 1$).

<!--en:c047ff2f-->
::: {.slide title="Penalización del esfuerzo de control frente a velocidad de amortiguamiento"}

<!--en:4db807b3-->
[Trayectorias del doble integrador en lazo cerrado]{.kicker}

<!--en:338b2db6-->
El barrido de valores de la penalización del control $R \in \{0.01, 0.10, 1.00\}$, con estado inicial $\mathbf{x}_0 = (1, 0)^\top$, muestra cómo $\mathbf{R}$ determina el compromiso entre el esfuerzo del actuador y la velocidad de convergencia:

<!--en:b0cb2959-->
- **Control de bajo costo ($R = 0.01$):** Las ganancias altas $\mathbf{K}_\infty = [7.613, 4.585]$ reducen rápidamente el error de estado ($\rho = 0.761$, valor $P_{00} = 6.02$).

<!--en:071055c2-->
- **Control de alto costo ($R = 1.00$):** Con las ganancias bajas $\mathbf{K}_\infty = [0.930, 1.395]$, el vehículo frena lentamente ($\rho = 0.930$, valor $P_{00} = 15.00$).

<!--en:33c15fab-->
::: {.slide title="Pendulum-v1 como benchmark de control continuo"}

<!--en:0a6dd942-->
[Benchmark de control no lineal]{.kicker}

<!--en:5981ea43-->
- **Fuerte limitación del par motor:** El par motor se limita a $u_t \in [-2, 2]$, mientras que el par gravitatorio alcanza su máximo en la posición horizontal ($\vartheta = \pi/2$) y vale $\frac{1}{2}mgl = 5 > 2$.

<!--en:347d6790-->
- **Costo por etapa y puntuación de referencia:** El costo por etapa es $c_t = \vartheta_t^2 + 0.1\,\dot{\vartheta}_t^2 + 0.001\,u_t^2$. Con acciones aleatorias, la puntuación es $\approx -1{,}200$. Al elevar el péndulo por balanceo y mantenerlo en equilibrio, la puntuación media desde estados iniciales aleatorios es de **unos $-200$ o más**.

<!--en:58f3bf72-->
::: {.slide title="Linealización de la dinámica no lineal en un punto de equilibrio"}

<!--en:97b94b3f-->
[Aproximación de Taylor de primer orden]{.kicker}

<!--en:87cbcc76-->
Para un sistema no lineal suave $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ cerca de un punto fijo $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$, el desarrollo de Taylor de primer orden da un modelo lineal local en las variables $(\delta\mathbf{x}_t, \delta u_t)$:

<!--en:550f9f3d-->
- **Equilibrio vertical superior de `Pendulum-v1`:** En $(\vartheta^*, \dot{\vartheta}^*) = (0, 0)$ con $u^* = 0$, la aproximación $\sin\vartheta_t \approx \vartheta_t$ da el modelo lineal local $(\mathbf{A}_p, \mathbf{B}_p)$, exacto a primer orden alrededor de ese punto de silla inestable.

<!--en:f8ac0d72-->
::: {.slide title="Estabilización del péndulo en la vertical superior mediante LQR local"}

<!--en:d8688f4d-->
[Desplazamiento de los valores propios inestables al interior del círculo unitario]{.kicker}

<!--en:c7255ef2-->
Al calcular las matrices jacobianas exactas $(\mathbf{A}_p, \mathbf{B}_p)$ de `Pendulum-v1` en el equilibrio vertical superior $\vartheta = 0$ y aplicar la recursión de Riccati, se obtiene la ganancia que estabiliza el punto de silla:

<!--en:8e266f8d-->
- **Inestabilidad en lazo abierto frente a estabilidad en lazo cerrado:** La matriz jacobiana en lazo abierto tiene un valor propio inestable $\lambda_1 = 1.2133 > 1$ (una perturbación en esa dirección propia crece un $21\%$ por paso). Con la ganancia de realimentación del LQR $\mathbf{K}_\infty = [19.693, 5.263]$, ambos valores propios quedan dentro del círculo unitario ($0.8537$ y $0.2467$).

<!--en:36d0f5ab-->
::: {.slide title="Límites del LQR local por saturación del par motor"}

<!--en:8da34ba4-->
[Limitación del par motor y cuenca de captura directa]{.kicker}

<!--en:94fe11da-->
El par gravitatorio que hace caer el péndulo es $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$ y el par motor se limita a $|u_t| \leq 2$. Cerca de la vertical superior, el umbral de sujeción estática es $|\vartheta| = \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$):

<!--en:0c650c16-->
- **Umbral de captura directa:** Si el péndulo parte de $\vartheta_0 = 0.20$ o $0.40\text{ rad}$, el LQR con saturación recupera la varilla y la mantiene en equilibrio en $\vartheta_{200} = 0.000\text{ rad}$.

<!--en:ce823331-->
- **Fallo fuera de la cuenca de captura directa:** Desde $\vartheta_0 = 0.50\text{ rad}$ ($5\sin 0.50 = 2.40 > 2$), ni siquiera el par máximo en sentido negativo $u = -2$ puede detener la caída. Desde el punto más bajo ($\vartheta_0 = \pi$), tampoco basta ese par para elevar la varilla de un solo impulso. La elevación por balanceo requiere **bombeo de energía** durante varias oscilaciones. Desde $0.60\text{ rad}$, la varilla también cae y el controlador solo logra capturarla por azar tras varias oscilaciones.

<!--en:b2e8a7f7-->
::: {.slide title="Linealización de la trayectoria mediante LQR iterativo (iLQR)"}

<!--en:99799131-->
[Optimización de trayectorias con el método de Gauss-Newton]{.kicker}

<!--en:fce7b53d-->
- **Limitación suave del par:** La transformación $u_t = 2\tanh(v_t)$ es diferenciable y garantiza que $u_t \in (-2, 2)$.

<!--en:ef69c0d5-->
- **Recursión de Riccati hacia atrás y simulación hacia adelante:** Calcular las matrices jacobianas variables en el tiempo $(\mathbf{A}_t, \mathbf{B}_t)$, obtener $(k_t, \mathbf{K}_t)$ con la recursión y simular la dinámica no lineal real con una búsqueda lineal con retroceso para elegir $\alpha$.

<!--en:fe085d34-->
::: {.slide title="Bombeo de energía en varias fases con iLQR" layout="tight"}

<!--en:87b66eb8-->
[Elevación no lineal por balanceo desde la posición inferior]{.kicker}

<!--en:ae54042f-->
En 35 iteraciones desde el equilibrio inferior $(\pi, 0)$, el iLQR encuentra una trayectoria de tres fases que eleva el péndulo por balanceo y lo estabiliza en la posición vertical superior en $H = 80$ pasos ($4.0\text{ s}$):

<!--en:f71d0087-->
- **Pasos 0-10 (balanceo hacia atrás):** El controlador empuja el péndulo hacia la izquierda ($u_0 = -1.78$) hasta que alcanza $\vartheta_{10} = 2.65\text{ rad}$.

<!--en:70870944-->
- **Pasos 10-30 (bombeo de energía):** El controlador invierte el sentido del par ($u_{20} = +1.68$) para que el péndulo pase por la posición inferior y alcance $\vartheta_{30} = 4.04\text{ rad}$.

<!--en:40ab622b-->
- **Pasos 30-80 (ascenso rápido y estabilización):** El controlador vuelve a invertir el sentido del par ($u_{40} = -1.83$). El péndulo aún asciende con velocidad angular $\dot{\vartheta}_{40} = -4.44\text{ rad/s}$ y luego frena hasta detenerse en $\vartheta_{80} = 0.0001\text{ rad}$.

<!--en:db3d3971-->
::: {.slide title="Bombeo de energía en varias fases con iLQR (cont.)"}

<!--en:87b66eb8-2-->
[Elevación no lineal por balanceo desde la posición inferior]{.kicker}

<!--en:53bae74d-->
Trayectoria de elevación por balanceo cada 10 pasos, desde el equilibrio inferior hasta la estabilización en la vertical superior:

<!--en:f5f1f813-->
::: {.slide title="Comparación del control en lazo abierto, el TV-LQR y el MPC de horizonte móvil"}

<!--en:845a98a8-->
[De la planificación de trayectorias al control en lazo cerrado]{.kicker}

<!--en:f72870f8-->
1. **Lazo abierto ($u_t = \bar{u}_t$):** Se aplican los pares precalculados sin tener en cuenta el estado $\mathbf{x}_t$. Cualquier golpe hace caer el péndulo desde el punto de silla inestable de la posición superior.

<!--en:90d2aeaa-->
2. **TV-LQR ($v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$):** Se forma un tubo de realimentación local alrededor de la trayectoria sin costo de planificación en línea. Si un golpe saca el estado del tubo, el seguimiento falla.

<!--en:11787734-->
3. **MPC de horizonte móvil:** En cada paso, se resuelve de nuevo el problema con iLQR desde el estado medido $\mathbf{x}_t$. Se desplaza un paso el plan anterior y se usa como estimación inicial. Se aplica $u_{t|t}^*$ y se vuelve a planificar en $t+1$. Si el plan así inicializado no alcanza la vertical superior, se calcula una nueva maniobra de elevación por balanceo de 60 pasos.

<!--en:14f9d41a-->
::: {.slide title="Rechazo de perturbaciones ante un impulso en t = 45" layout="tight"}

<!--en:16d9137a-->
[Comparación del control en lazo abierto, el TV-LQR y el MPC]{.kicker}

<!--en:44b82a94-->
Un impulso externo cambia la velocidad angular en $\Delta\dot{\vartheta} \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ en el paso $t = 45$, justo cuando el péndulo asciende hacia la cuenca de captura directa. Los tres controladores responden de forma distinta:

<!--en:6990b962-->
::: {.slide title="Rechazo de perturbaciones ante un impulso en t = 45 (cont.)" layout="tall-output"}

<!--en:16d9137a-2-->
[Comparación del control en lazo abierto, el TV-LQR y el MPC]{.kicker}

<!--en:8097d6eb-->
Ángulo final y retorno de cada controlador para cada impulso:

<!--en:38c7aac4-->
::: {.slide title="Retratos de fase y recuperación tras golpes fuertes"}

<!--en:caa4028d-->
[Importancia de la replanificación en línea]{.kicker}

<!--en:1c64d539-->
Los tres paneles siguientes muestran cómo se complementan el LQR local, la optimización de trayectorias y la replanificación con horizonte móvil:

<!--en:b7118125-->
- **Impulso moderado ($\Delta\dot{\vartheta} = +0.5$):** En lazo abierto, el péndulo cae ($\vartheta_{120} = -2.94$). Tanto el TV-LQR como el MPC compensan la perturbación dentro del tubo de realimentación lineal ($\vartheta_{120} = 0.000$).

<!--en:4cb7cdc2-->
- **Impulso fuerte ($\Delta\dot{\vartheta} = +2.2$):** El impulso detiene el ascenso. Con la realimentación lineal del TV-LQR alrededor de la trayectoria nominal anterior, el par motor se satura y el seguimiento falla ($\vartheta_{120} = +1.96$). **El MPC detecta que el plan inicializado con el anterior no alcanza la vertical superior. Reinicializa la planificación para obtener una nueva elevación por balanceo y devuelve el péndulo a $\vartheta_{120} = 0.000$**.

<!--en:6f19a7bd-->
::: {.slide title="Control óptimo clásico frente a aprendizaje por refuerzo"}

<!--en:92be91c3-->
[Equivalencias entre los términos de ambas disciplinas]{.kicker}

<!--en:933f09ed-->
- **Variables y objetivo:** El control óptimo minimiza la suma de los costos por etapa $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ para estados y controles $(\mathbf{x}_t, \mathbf{u}_t) \in \mathbb{R}^d \times \mathbb{R}^m$. El aprendizaje por refuerzo maximiza el retorno descontado esperado $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$.

<!--en:726d12c5-->
- **Actualizaciones de Bellman:** La recursión de Riccati aplicada a $\mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ es análoga a la aplicación del operador de Bellman $\mathcal{T}$ a $V(s), Q(s, a)$.

<!--en:49549736-->
- **Dinámica desconocida:** La identificación de sistemas y el MPC enlazan directamente con el aprendizaje por refuerzo basado en modelos (§{sec_model_based}) y con los métodos de gradiente de política sin modelo (§{sec_policygradient}).

<!--en:46bca58d-->
::: {.slide title="Repaso de conceptos: LQR, iLQR y MPC"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:b28f9f39-->
Poner a prueba la intuición sobre las actualizaciones de Riccati, la saturación del par motor y el control con horizonte móvil:

<!--en:799e1572-->
1. **Dimensionalidad y matriz de Riccati:** Para un robot humanoide con un estado de $d = 36$ dimensiones, ¿cuántas celdas requeriría una cuadrícula de baja resolución con $10$ intervalos por eje? ¿Cuántos elementos independientes requeriría la matriz simétrica de Riccati $\mathbf{P}_t$?

<!--en:8b11b9a3-->
2. **Equivalencia de certeza:** Si unas ráfagas de viento gaussianas de media cero $\mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})$ perturban el doble integrador lineal $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$, ¿cómo cambia la ganancia de realimentación óptima $\mathbf{K}_t$?

<!--en:7699d875-->
3. **TV-LQR frente a MPC:** ¿Por qué el TV-LQR logró recuperar el equilibrio tras el impulso de $+0.5\text{ rad/s}$ en $t = 45$ pero falló por completo con el impulso de $+2.2\text{ rad/s}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:be245716-->
1. Una cuadrícula con 10 intervalos por eje requiere $10^{36}$ celdas, mientras que la matriz simétrica $\mathbf{P}_t \in \mathbb{R}^{36 \times 36}$ solo tiene $d(d+1)/2 = 36 \times 37 / 2 = 666$ elementos independientes.

<!--en:3b675c10-->
2. La ganancia $\mathbf{K}_t$ permanece idéntica. En $\mathbb{E}[(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})^\top\mathbf{P}_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u} + \mathbf{w})]$, el término cruzado lineal en $\mathbf{w}$ se anula al tomar la esperanza y $\mathbb{E}[\mathbf{w}^\top\mathbf{P}_{t+1}\mathbf{w}] = \textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ solo añade una constante independiente de $\mathbf{u}$.

<!--en:3e196cab-->
3. Con el impulso de $+0.5\text{ rad/s}$, la varilla permaneció dentro del tubo de realimentación lineal local alrededor de la trayectoria nominal. El impulso de $+2.2\text{ rad/s}$ la hizo caer de nuevo a una región donde el par motor se satura. Para volver a elevarla, el MPC debe planificar un nuevo bombeo de energía durante varias oscilaciones.

<!--en:bf971734-->
::: {.slide title="Resumen: métodos clásicos de control óptimo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a026a255-->
| Método | Modelo de la dinámica y del costo | Forma y capacidades de la política |

<!--en:44776645-->
| **LQR de horizonte finito o infinito** | Dinámica lineal $\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ y costo cuadrático $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$ | Realimentación lineal exacta $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ mediante la recursión de Riccati hacia atrás |

<!--en:2f6b126b-->
| **LQR local en torno a un equilibrio** | Linealización con las matrices jacobianas $(\mathbf{A}, \mathbf{B})$ en el punto fijo $(\mathbf{x}^*, u^*)$ | Estabiliza localmente equilibrios inestables dentro de los límites de saturación del actuador |

<!--en:7c20eacc-->
| **LQR iterativo (iLQR)** | Matrices jacobianas $(\mathbf{A}_t, \mathbf{B}_t)$ que varían con el tiempo a lo largo de la trayectoria nominal simulada | Encuentra trayectorias no lineales de varias oscilaciones mediante la recursión de Riccati hacia atrás y la búsqueda lineal |

<!--en:405cc2b2-->
| **Seguimiento con TV-LQR** | Tubo alrededor de la trayectoria nominal $(\bar{\mathbf{x}}_t, \bar{v}_t)$ en el que las perturbaciones se aproximan con un modelo lineal | Realimentación en lazo cerrado $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$ para perturbaciones pequeñas |

<!--en:43d673c8-->
| **MPC de horizonte móvil** | Vuelve a resolver en línea el problema de optimización de horizonte finito desde $\mathbf{x}_t$ | Recuperación global en lazo cerrado y planificación de nuevas elevaciones por balanceo tras golpes fuertes |
