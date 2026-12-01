<!--en:5394ee7a-->
# Aproximación de funciones en el aprendizaje por refuerzo

<!--en:8f944e82-->
Los planificadores de la :numref:`sec_optimal_control` partían de ecuaciones de movimiento conocidas. En los demás métodos que vimos, todas las cantidades aprendidas se guardaban en tablas. Usamos dieciséis filas para las casillas del lago y una fila por cada prompt de la tarea del verificador. Imaginemos ahora un carro que mantiene en equilibrio una barra articulada en su parte superior. Su estado se describe mediante cuatro números reales, correspondientes a la posición y la velocidad del carro y al ángulo y la velocidad angular de la barra. En mil episodios, el agente nunca encontrará dos veces los mismos cuatro valores. Una tabla para estos estados necesitaría una fila nueva en cada visita, y lo aprendido en una visita no serviría para la siguiente. Buscamos una función que asigne valores similares a estados similares. Así, lo que el agente aprenda cuando la barra se inclina hacia la izquierda a cierta velocidad le servirá cuando se incline hacia ese lado a una velocidad algo distinta.

<!--en:dd86ee45-->
El problema es tan antiguo como el propio campo. Bellman llamó *maldición de la dimensionalidad* (en inglés, curse of dimensionality) al crecimiento de las tablas a medida que aumenta el número de variables de estado :cite:`BellmanDPBook`. Ya en 1959, el programa de damas de Arthur Samuel puntuaba las posiciones del tablero mediante una suma ponderada de características en vez de consultar sus valores en una tabla :cite:`Samuel.1959`. Sustituir una tabla por una función parametrizada se denomina *aproximación de funciones*. El uso de redes neuronales como funciones de aproximación llevó el aprendizaje por refuerzo al backgammon :cite:`Tesauro.1995`, a los juegos de Atari :cite:`mnih2015human` y al go :cite:`Silver.Huang.Maddison.ea.2016`.

<!--en:c7c4d3c3-->
El paso de las tablas a las redes es sencillo para los métodos de gradiente de política (en inglés, policy gradient), porque las deducciones de la :numref:`sec_policygradient` y la :numref:`sec_baselines` no dependen de la representación tabular. REINFORCE solo necesita el score $\nabla_\theta \log \pi_\theta(a \mid s)$, y una red lo proporciona con la misma facilidad que una fila de la tabla. Con la red, una sola actualización modifica la estimación en todos los estados. Los parámetros compartidos permiten aprender en espacios de estados continuos, aunque también pueden introducir nuevos errores de aprendizaje. Probamos este cambio en dos tareas pequeñas de control, una con un carro que equilibra una barra y otra con un péndulo al que se aplica un par de torsión de valor continuo. Medimos hasta dónde se propaga una actualización y, por último, examinamos las limitaciones del agente resultante.

<!--en:06e49a03-->
## Redes en lugar de tablas

<!--en:a29f3fcd-->
En las secciones anteriores usamos tablas para representar la política (en inglés, policy) y la estimación del valor que servía de nivel de referencia (en inglés, baseline). Ahora sustituimos ambas tablas por redes. Antes de implementar las redes, veamos cómo representar una tabla como una red lineal.

<!--en:76bf5dfc-->
### Tablas como redes lineales con estados codificados como vectores one-hot

<!--en:1dc26328-->
El método `Policy.tabular` de la :numref:`sec_imitation` guarda las preferencias en una tabla de embeddings $\theta$ de $16 \times 4$. Las preferencias en el estado $s$ ocupan la fila $s$ de la tabla. Los valores de la fila $s$, escritos como vector columna, son $\theta^\top \mathbf{e}_s$, donde $\mathbf{e}_s$ es el vector one-hot del estado $s$. Por tanto, una tabla es una red lineal cuyas características de entrada son vectores one-hot fijos. La solución clásica para los estados continuos tiene la misma forma. Se divide el espacio de estados en celdas hiperrectangulares y se toma como $\mathbf{e}_s$ el vector one-hot de la celda que contiene a $s$. Para el carro con barra que veremos más adelante, uno de los primeros controladores con aprendizaje utilizaba una partición de 162 celdas de este tipo diseñada a mano :cite:`Barto.Sutton.Anderson.1983`. Una red con una capa oculta conserva esta forma y sustituye las características fijas por otras aprendidas. Las preferencias pasan a ser $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$, donde $\mathbf{s}$ es ahora el propio vector de observaciones con valores reales.

<!--en:03a78045-->
Las dos representaciones difieren en el efecto de una actualización. Consideremos una estimación del valor $\hat{V}_w$ con parámetros $w$. Demos un paso de gradiente de tamaño $\eta_V$ para reducir $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$. Este paso acerca la estimación en un estado concreto $s_0$ a un valor objetivo $y$. A primer orden en $\eta_V$, el cambio de la estimación en cualquier estado $s$ es

<!--en:466175a3-->
Así, el cambio en $s$ es el cambio que se busca en $s_0$ multiplicado por un factor que mide cuánto se solapan los gradientes en ambos estados. En una tabla, $\nabla_w \hat{V}(s) = \mathbf{e}_s$, de modo que $k(s, s_0)$ vale $1$ cuando $s = s_0$ y $0$ en los demás casos. Un paso en la dirección del gradiente en un estado deja intactos todos los demás elementos. Esta afirmación describe el efecto del gradiente del lote (en inglés, batch) actual. Adam, el optimizador predeterminado de `Policy`, conserva momentum de pasos anteriores y puede modificar un elemento aunque su gradiente en ese lote sea cero. En una red, $k$ es una función suave de los dos estados que se denomina *núcleo tangente* (en inglés, tangent kernel) de la red :cite:`Jacot.Gabriel.Hongler.2018`. Un paso en $s_0$ modifica entonces también las estimaciones en estados similares. En el ejercicio :exref:`ex_deep-rl-tangent-kernel` se deduce la :eqref:`eq_deeprl_kernel`. En la :numref:`subsec_deeprl_coupling` medimos la forma de $k$ en la red que entrenamos.

<!--en:52713464-->
### Las redes de política y de valor

<!--en:c152d744-->
El contenedor `Policy` de la :numref:`sec_imitation` contiene una red de política y su optimizador. En la :numref:`sec_baselines`, el nivel de referencia aprendido se guardaba en una tabla de NumPy independiente. Después de cada lote, la actualización acercaba $\hat{V}(s_t)$ un paso de tamaño $\eta_V$ a la recompensa futura acumulada (en inglés, reward-to-go) $\hat{G}_t$ observada en cada estado visitado. Ahora también representamos el nivel de referencia mediante una red y la incorporamos al contenedor. `ActorCritic` hereda de `Policy` y añade un módulo de valor `value` con su propio optimizador Adam, `opt_v`. El método `V` devuelve los valores en un array del framework, formato que permite calcular las derivadas de la pérdida. Por su parte, `value_np` recibe y devuelve arrays de NumPy, al igual que los métodos de interfaz de `Policy`. El nombre del contenedor alude a sus dos componentes: la política suele llamarse *actor* y la estimación del valor, *crítico*. El constructor `tabular` crea ambos componentes como tablas inicializadas en cero. Así podemos usar una tabla en lugar de cualquiera de las dos redes, como haremos en la medición al final de esta sección:

<!--en:47345a73-->
El constructor `mlp` proporciona redes en lugar de tablas. La función `tanh_mlp` construye ambas: una red de política con `obs_dim` entradas y una preferencia por acción, y una red de valor con la misma arquitectura salvo por una única salida. Cada red tiene una capa oculta de 64 unidades, una anchura habitual para tareas tan pequeñas. Ambas usan tanh, la activación que dio mejores resultados en las redes de política en un estudio amplio de métodos on-policy :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. La función softmax de la :numref:`sec_policygradient`, $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$, actúa sobre las salidas de la red como antes lo hacía sobre una fila de la tabla. El score depende ahora también de la capa oculta, y la diferenciación automática aplica la regla de la cadena una vez más:

<!--en:0e0ccd61-->
Usamos capas `d2l.Linear` (:numref:`sec_multihead-attention`), una variante de `nnx.Linear` que extrae los pesos y los sesgos de una distribución uniforme en $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ para una capa con $n_\textrm{in}$ entradas. Por defecto, Flax extrae los pesos de la distribución normal de LeCun, cuya dispersión es aproximadamente 1.7 veces la de la uniforme, y fija los sesgos en cero. Usamos la inicialización uniforme en todas las redes de este capítulo y del siguiente porque da resultados más fiables al entrenar estas redes pequeñas. Entrenamos la red Q profunda (en inglés, deep Q-network, DQN) de la :numref:`sec_dqn` con 50 semillas para cada inicialización. Con la uniforme, la red resolvió CartPole en alrededor de dos tercios de las ejecuciones. Con la inicialización predeterminada de Flax, lo resolvió en alrededor de una cuarta parte.

<!--en:6b74d3f9-->
### Estimación del valor por regresión

<!--en:3566cc3e-->
En una tabla, cada actualización del nivel de referencia aprendido acercaba un elemento a un valor objetivo observado. En una red, la operación equivalente es la regresión. El optimizador da pasos para reducir el error cuadrático medio entre $\hat{V}(s_t)$ y los valores objetivo de todo el lote. La función `fit_value` aplica `num_steps` pasos de este tipo a la red de valor `ac.value` del contenedor `ActorCritic` que definimos antes, con un vector fijo de valores objetivo.

<!--en:6b1f5327-->
¿Cuántos pasos de ajuste necesita el nivel de referencia por lote? En las dos tareas que veremos a continuación, los valores objetivo son retornos descontados del orden de $100$. Un paso de Adam modifica cada parámetro en una cantidad cercana a la tasa de aprendizaje, $0.01$. Con un solo paso por lote, el nivel de referencia se queda rezagado respecto a los valores objetivo. En la tarea del péndulo, la fracción de la varianza de los valores objetivo que explica el nivel de referencia se calcula como $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$. Al final del entrenamiento, con la mayoría de las semillas esta fracción solo se sitúa entre $0.4$ y $0.8$, y con algunas queda por debajo de ese intervalo. Un buen nivel de referencia eliminaría el ruido que aún queda en el peso $\hat{G}_t - \hat{V}(s_t)$. Cuarenta pasos por lote elevan la fracción explicada a aproximadamente $0.99$. Ese es el número de pasos por lote que usa el bucle de entrenamiento que veremos más adelante.

<!--en:78c2f05f-->
`value_np` ejecuta la red de valor mediante `d2l.forward_np`. Por su parte, `fit_value` ejecuta la pasada compilada `_value_pass` sobre un lote que se rellena hasta la longitud del grupo con `d2l.padded`, igual que en `policy_step`. La máscara limita el cálculo de la pérdida a las filas con datos reales. Estas funciones auxiliares se encuentran en la :numref:`sec_utils`.

<!--en:0bcc09ba-->
### Límites de tiempo

<!--en:28234f9a-->
Las dos tareas de esta sección imponen un límite de tiempo a los episodios. El límite es de 500 pasos en CartPole y de 200 en Pendulum. Como vimos en la :numref:`sec_mdp`, la suma de las recompensas observadas hasta el truncamiento por límite de tiempo no es el retorno completo, porque el proceso habría continuado. El cálculo de la recompensa futura acumulada toma el truncamiento como el fin del episodio. Consideremos un episodio de CartPole en el que la barra se mantiene en equilibrio hasta el límite. En los últimos pasos, la recompensa futura acumulada se acerca a $1$. La red de valor sigue dando casi la misma predicción que al comienzo del episodio para estados en los que la barra está vertical. Por tanto, los pesos $\hat{G}_t - \hat{V}(s_t)$ de los últimos pasos toman valores muy negativos. La actualización penaliza precisamente las acciones que mantuvieron la barra en equilibrio. Tomemos $\gamma = 0.99$, $T = 500$ y una red de valor que predice $1/(1-\gamma) = 100$, el valor de mantener el equilibrio indefinidamente. En $t = 490$, la recompensa futura acumulada es $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$, lo que da un peso cercano a $-90$. En el ejercicio :exref:`ex_deep-rl-time-limit` se calculan estos pesos a lo largo de todo el episodio.

<!--en:0037fd5a-->
La corrección por truncamiento incorpora el valor estimado del último estado observado :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Así tratamos el límite de tiempo como una medida práctica para el entrenamiento. Si formara parte de la tarea, el estado tendría que incluir el tiempo restante (:numref:`sec_mdp`). Consideremos un episodio con pasos $t = 0, \ldots, T-1$. Sea $s_T$ el estado al que se llega con la última acción y sea $\mathrm{term} \in \{0, 1\}$ el indicador de si ese estado es terminal. El valor objetivo del paso $t$ pasa a ser

<!--en:ba2d4847-->
Si el episodio llegó a un estado terminal, el valor de continuación se anula. Si se truncó, a cada paso se le suma el valor descontado del último estado observado, como si el episodio hubiera continuado desde allí. En el ejemplo anterior, para $t = 490$ la corrección añade $0.99^{10} \cdot 100 \approx 90.4$, de modo que $y_t \approx 100$ y el peso vuelve a quedar cerca de $0$. La clase `Batch` de la :numref:`sec_policygradient` ya registra los datos necesarios. `next_obs` guarda $s_{t+1}$ en cada paso. Según la regla de la :numref:`sec_mdp`, `term` solo se activa cuando se alcanza un estado terminal. `truncation_bootstrap` construye un vector cuyos elementos valen cero salvo en el último paso de cada episodio, donde guarda $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$. Luego aplica al vector el barrido hacia atrás $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ de la :numref:`sec_baselines`. Así se propaga ese valor a cada paso anterior con el factor $\gamma^{T-t}$:

<!--en:deb6ec62-->
## REINFORCE en CartPole

<!--en:2d937d47-->
Con la red de política, la red de valor y los valores objetivo ya definidos, construimos el bucle de entrenamiento y lo ejecutamos en CartPole, la tarea de equilibrar una barra sobre un carro.

<!--en:b53114de-->
### El bucle de entrenamiento

<!--en:f4943bca-->
`train_reinforce` implementa REINFORCE con un nivel de referencia aprendido para cualquier objeto de política. `make_agent(seed)` construye el agente y `env_name` indica el nombre del entorno. En cada actualización recogemos ocho episodios con `rollout` y calculamos los valores objetivo $y_t$. Luego damos un paso de actualización de la política con pesos calculados a partir de $y_t - \hat{V}(s_t)$ y ajustamos $\hat{V}$ a los valores objetivo con cuarenta pasos de regresión. Además del uso de redes, hay cuatro diferencias respecto a las ejecuciones con un nivel de referencia aprendido de la :numref:`sec_baselines`. Usamos el optimizador Adam de cada objeto `Policy` en lugar del SGD básico. Estandarizamos los pesos con `d2l.standardize`. Esta función resta la media de los pesos del lote y divide el resultado por su desviación estándar. Ajustamos el nivel de referencia por regresión en lugar de actualizar los elementos de la tabla uno por uno. En los episodios truncados, corregimos los valores objetivo con el valor estimado del último estado.

<!--en:cc0a37c0-->
Con Adam, dividir todos los pesos por un mismo número positivo apenas modifica el paso. Adam divide cada coordenada por una estimación de su propia escala que se actualiza en cada paso. El ejercicio :exref:`ex_deep-rl-normalization-adam` precisa esta afirmación. Aun así, la normalización cumple dos funciones. El centrado introduce un segundo nivel de referencia que se calcula a partir del propio lote. La división mantiene estable la escala de los pesos a medida que aumentan los retornos durante el entrenamiento. Adam estima la escala con una media móvil que reduce lentamente el peso de los datos anteriores. Por eso la estimación sigue el cambio con retraso.

<!--en:e5d3005c-->
La actualización resultante no sigue el gradiente de la función objetivo $J(\theta)$. Con $N$ pasos en el lote y pesos normalizados $\tilde{w}_t$, el paso de actualización de la política sigue la dirección de

<!--en:69cecd9b-->
Cuatro diferencias separan $\hat{g}$ de $\nabla_\theta J$. Al omitir $\gamma^t$, los scores de los pasos tempranos y tardíos reciben el mismo factor temporal. Así obtenemos el estimador basado en la recompensa futura acumulada de la :numref:`sec_baselines`. En general, este estimador no es el gradiente de ninguna función objetivo :cite:`Nota.Thomas.2020`. Los valores objetivo $y_t$ de un episodio truncado incluyen $\hat{V}(s_T)$, de modo que el error del crítico en el punto de corte sesga los pesos. Para el centrado usamos la media del propio lote, que depende ligeramente de las acciones muestreadas. Al dividir por $N$ y por la desviación estándar del lote, cambiamos la escala de cada lote según sus propios datos. Después, Adam da un paso de tamaño aproximadamente fijo. Ningún teorema de aproximación estocástica se aplica directamente a esta combinación. El funcionamiento del bucle se observa en las ejecuciones, sin una demostración de convergencia.

<!--en:34634cf1-->
### CartPole

<!--en:5c1537e2-->
CartPole es el problema clásico de mantener una barra en equilibrio :cite:`Barto.Sutton.Anderson.1983`. Los cuatro números que vimos al principio describen el estado. Las dos acciones posibles empujan el carro hacia la izquierda o hacia la derecha. Cada paso en que la barra se mantiene en pie aporta una recompensa de $1$. El episodio termina si la barra se inclina demasiado o si el carro se sale de la pista. Si llega a 500 pasos, se trunca, de modo que el mejor retorno posible es 500. Respecto a las ejecuciones en el lago, cambiamos tres elementos de la configuración. Usamos el constructor `ActorCritic.mlp(4, 2)` en lugar de `Policy.tabular(16, 4)`, elegimos el entorno `'CartPole-v1'` y fijamos el factor de descuento en $0.99$. Con este descuento, el horizonte efectivo $1/(1-\gamma)$ de la :numref:`sec_mdp` pasa de 20 a 100 pasos. `d2l.run_seeds` (:numref:`sec_utils`) ejecuta el generador de entrenamiento una vez por semilla y apila los valores que produce. Entrenamos con tres semillas durante 60 actualizaciones por semilla:

<!--en:122ace41-->
La política sin entrenar mantiene la barra en equilibrio durante unos 20 pasos. Con todas las semillas, el retorno medio por lote alcanza el máximo de 500 hacia la actualización 50. Por lo general se mantiene allí, aunque en algunos lotes vuelve a bajar. En nuestras ejecuciones de esta tarea, la corrección por truncamiento debido al límite de tiempo apenas modificó el retorno medio porque solo se truncan los episodios exitosos. Sin la corrección, el retorno caía por debajo del máximo con mayor frecuencia hacia el final del entrenamiento.

<!--en:22320d69-->
### La pérdida sustituta

<!--en:851c7442-->
En cada actualización, `train_reinforce` produce un segundo número, el valor `L` de la pérdida sustituta (en inglés, surrogate loss) que minimiza `policy_step` (:numref:`sec_policygradient`). Los frameworks de aprendizaje profundo expresan las actualizaciones mediante pérdidas escalares. Por eso, en lugar de calcular $\hat{g}$ de forma explícita, `policy_step` minimiza

<!--en:71085d95-->
con los pesos $\tilde{w}_t$ fijos. Los pesos llegan en un array de NumPy sin un grafo computacional asociado para calcular gradientes. El gradiente de $L$ es $-\hat{g}$, por lo que un paso de descenso sobre $L$ avanza en la dirección de $\hat{g}$. Sin embargo, el valor de $L$ no estima el rendimiento de la política. Definimos $L$ únicamente para que tenga la derivada correcta en los parámetros actuales. Por tanto, una disminución de $L$ no implica necesariamente un aumento del retorno. En las ejecuciones de CartPole registramos ambas magnitudes:

<!--en:4e34fe16-->
Mientras el retorno aumenta de 20 a 500, $L$ se mantiene por debajo de $0.1$ en valor absoluto y toma valores negativos en casi todas las actualizaciones posteriores a la primera. Como los pesos normalizados tienen media cero y desviación estándar uno, $L$ es el producto de dos cantidades con el signo cambiado. Una es la desviación estándar de los logaritmos de las probabilidades del lote. La otra es la correlación de esos logaritmos con los pesos (ejercicio :exref:`ex_deep-rl-surrogate-value`). La pérdida es negativa cuando esa correlación es positiva, es decir, cuando los pesos más altos tienden a corresponder a acciones con mayor probabilidad. Su magnitud no aporta información sobre el retorno. Para seguir el entrenamiento, observe el retorno y las magnitudes que describen la propia actualización, como cuánto cambió la política.

<!--en:2131d126-->
## Acciones continuas

<!--en:676b92e7-->
La función softmax requiere una lista finita de acciones. En muchos problemas de control, la acción toma valores reales, como un par de torsión o un ángulo de dirección. En la :numref:`sec_policygradient` dedujimos el gradiente con la función score sin suponer que el conjunto de acciones fuera finito. Basta con que $\log \pi_\theta(a \mid s)$ sea diferenciable respecto a $\theta$. Si la densidad de una política sobre acciones continuas cumple esa condición, podemos entrenarla con el mismo bucle.

<!--en:43196153-->
### La política gaussiana

<!--en:87ab5d6d-->
Volvemos al péndulo de la :numref:`sec_optimal_control` (`Pendulum-v1`). El péndulo cuelga de un pivote motorizado y la acción es un par de torsión $u \in [-2, 2]$. Usamos $\vartheta$ para el ángulo que forma el péndulo con la vertical ascendente y reservamos $\theta$ para los parámetros de la política. Los planificadores de la :numref:`sec_optimal_control` conocían las ecuaciones de movimiento y calculaban sus derivadas. El agente de gradiente de política desconoce esas ecuaciones. Solo recibe la observación $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ y, en cada paso, la recompensa $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$. El ángulo $\vartheta$ se expresa mediante su valor equivalente en $[-\pi, \pi]$, de modo que el costo es mínimo cuando el péndulo permanece inmóvil en la posición más alta. Cada episodio comienza con un ángulo aleatorio y se trunca tras 200 pasos. Sin control, el péndulo obtiene un retorno cercano a $-1200$. Un controlador que lo hace oscilar hasta la posición más alta y lo mantiene allí en equilibrio obtiene un retorno de unos $-200$ o más.

<!--en:2fba39b6-->
Usamos una política gaussiana $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$ cuya red calcula la media de la acción. Esa red es `GaussianHead`. Un *tronco* (en inglés, trunk) calcula las características ocultas. Por defecto consta de una capa con activación tanh, pero el argumento `trunk` permite sustituirlo por cualquier módulo con `hidden` salidas. Una capa lineal transforma las características en la media $\mu_\theta(s)$. Con `zero_mean=True`, los pesos y el sesgo de esa capa se inicializan en cero, como en los experimentos con Pendulum que veremos más adelante. Por defecto, el logaritmo de la desviación estándar $\log \sigma$ se aprende como un único vector, de modo que $\sigma$ es igual en todos los estados. Con `state_std=True`, una segunda capa lineal calcula ese logaritmo a partir de las características y su salida se recorta al intervalo $[-5, 2]$. Así, $\sigma$ depende del estado. En el ejercicio :exref:`ex_deep-rl-gaussian-score` se usa esta opción. Como $\log \sigma$ pertenece al módulo de la política, lo ajustamos junto con la media en el mismo paso de actualización:

<!--en:4ee9aec1-->
`GaussianPolicy` es una subclase de `ActorCritic`. Construye una red `GaussianHead` y usa `tanh_mlp` para construir una red de valor como la de `mlp`. Redefine los tres métodos que dependen de la distribución, `log_prob`, `act` y `act_greedy`. Las funciones `rollout`, `policy_step`, `fit_value` y `train_reinforce` solo usan esta interfaz y funcionan sin cambios:

<!--en:640c5393-->
El entorno recorta cada par de torsión muestreado al intervalo $[-2, 2]$. Por eso `act` puede devolver una muestra de la distribución gaussiana sin recortarla. `log_prob` evalúa el logaritmo de la densidad en esa muestra. En el ejercicio :exref:`ex_deep-rl-gaussian-score` se demuestra por qué la estimación sigue siendo insesgada. La actualización solo usa el gradiente de `log_prob`, es decir, el score. Con $z = (a - \mu)/\sigma$, el score de una gaussiana es

<!--en:a6314f54-->
Con un peso positivo, una muestra por encima de la media hace que $\mu$ aumente. Una muestra alejada de la media en cualquier dirección hace que $\sigma$ aumente, y una cercana a la media hace que $\sigma$ disminuya. Comprobamos `log_prob` con la fórmula de la densidad gaussiana en escala logarítmica y sus gradientes con estas dos fórmulas. Para ello usamos $\sigma = 0.5$ y cinco pares aleatorios de estado y acción. La derivada de $\mu$ respecto al sesgo de la capa que produce la media es $1$. Por tanto, el gradiente respecto a ese sesgo es la suma de los scores respecto a $\mu$ de las cinco muestras:

<!--en:84a7ab02-->
Las tres comprobaciones imprimen `True`. El método `log_prob` calcula el logaritmo de la densidad gaussiana y sus gradientes dan el score que se usa en la actualización.

<!--en:658f23b4-->
### Pendulum

<!--en:8eedb550-->
Las curvas muestran el retorno sin descuento de los 200 pasos. La actualización usa un factor de descuento de $\gamma = 0.95$, que corresponde a un horizonte efectivo de 20 pasos. Elegimos ese factor para el entrenamiento. Un par de torsión influye mucho más en los pasos inmediatamente posteriores, a lo largo de unas decenas de pasos, que en el costo cien pasos después. Un horizonte más corto da valores objetivo con menor varianza, aunque introduce cierto sesgo respecto a la función objetivo que usamos para evaluar el rendimiento. En nuestros experimentos, el entrenamiento con $\gamma = 0.9$ dio resultados similares.

<!--en:4fc59dea-->
`pendulum_agent` inicializa en cero los pesos y el sesgo de la capa que produce la media (`zero_mean=True`). Así, con cualquier semilla se parte de $\mu = 0$ y $\sigma = 1$, sea cual sea la inicialización aleatoria de las demás capas. Una media fuera de $[-2, 2]$ estancaría el aprendizaje. El entorno recortaría casi todas las muestras al mismo extremo del intervalo. La recompensa dejaría de depender de la muestra extraída y los pesos que multiplican el score no aportarían información sobre la acción. La inicialización que usamos mantiene la media inicial bien dentro de los límites. Sin embargo, con pesos iniciales mayores, la media queda fuera del intervalo para algunas semillas y el aprendizaje se estanca en esas ejecuciones. En los métodos on-policy se suele recomendar que los pesos de la última capa de la política sean muy pequeños o nulos :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. Antes de mantener el péndulo en equilibrio, la política debe aprender a hacerlo oscilar hasta la posición más alta. Por eso entrenamos durante 300 actualizaciones de ocho episodios cada una:

<!--en:8d9cf864-->
Los retornos iniciales rondan los $-1200$. En todas las ejecuciones, la política aprende a hacer oscilar el péndulo hasta la posición más alta y a mantenerlo allí en equilibrio. La media móvil del retorno, calculada sobre diez actualizaciones, supera los $-200$ al cabo de unas 150 a 300 actualizaciones. Esto equivale a unos cientos de miles de pasos de interacción con el entorno. El mejor valor de esa media en cada ejecución se sitúa aproximadamente entre $-150$ y $-200$. En las actualizaciones posteriores, el retorno suele mantenerse cerca de ese nivel, aunque puede caer varios cientos de unidades durante unas pocas actualizaciones. A lo largo de la ejecución, $\sigma$ se reduce aproximadamente a la mitad de su valor inicial. El ejercicio :exref:`ex_deep-rl-gaussian-score` predice esa disminución cerca de una buena acción. Aquí sí importa la corrección por truncamiento debido al límite de tiempo. Todos los episodios de Pendulum se truncan y, sin la corrección, solo las ejecuciones de alrededor de la mitad de las semillas alcanzaron $-200$ con el mismo presupuesto de pasos.

<!--en:c867eb8e-->
Unos cientos de miles de pasos representan mucha experiencia para una tarea tan pequeña. Cada lote de 1600 pasos se usa en una sola actualización y luego se descarta. Los pesos se calculan a partir de los retornos completos en lugar de usar una estimación aprendida del valor de acción. El método actor-crítico suave (en inglés, soft actor-critic) (:numref:`sec_sac`) alcanza un retorno de $-200$ en la misma tarea en un intervalo aproximado de 5000 a 11 000 pasos. En el :numref:`chap_deep_rl` veremos cómo puede un método aprovechar mucho mejor cada muestra.

<!--en:abbb9e5f-->
### Gradientes con la función score y por reparametrización

<!--en:70f42736-->
Con acciones continuas disponemos de otra forma de calcular el gradiente de la recompensa esperada. Consideremos un único estado, una política gaussiana $a \sim \mathcal{N}(\mu, \sigma^2)$ y una función de recompensa conocida y diferenciable $Q(a)$. El gradiente de $\mathbb{E}[Q(a)]$ respecto a $\mu$ tiene dos formas equivalentes:

<!--en:4cc68995-->
La primera igualdad es la identidad de la función score que usamos a lo largo de este capítulo. Para obtener la segunda, escribimos la muestra como $a = \mu + \sigma z$. Así trasladamos $\mu$ de la distribución al argumento de $Q$ y derivamos a través de la muestra. Este es el gradiente *por reparametrización* (en inglés, pathwise gradient o reparameterization gradient) :cite:`Kingma.Welling.2014`. La :numref:`fig_rl_score_vs_pathwise` muestra por dónde se propaga el gradiente en cada estimador. Si conocemos $Q$, ambos estimadores son insesgados. Comparamos su ruido para $Q(a) = -(a - 1)^2$ con $\mu = 0$ y $\sigma = 0.5$. Con esos valores, el gradiente exacto es $2$:

<!--en:6f749ca1-->
Ambas medias muestrales están cerca de $2$. Con una sola muestra, las varianzas exactas son $21.75$ para el estimador con la función score y $1.0$ para el estimador por reparametrización. La primera es unas veinte veces la segunda. Sumar la constante $10$ a $Q$ eleva la varianza del estimador con la función score a $281.75$, porque $Q$ multiplica el score. El estimador por reparametrización solo depende de $Q'$, por lo que sumar una constante no lo altera. En el ejercicio :exref:`ex_deep-rl-score-pathwise-variance` se deducen estas varianzas. Su cociente depende de $Q$, de $\sigma$ y de la constante que se sume. Para obtener la varianza más baja necesitamos acceso a $Q$ como función diferenciable de la acción. En la práctica, $Q$ es un crítico aprendido $Q_w$ y el error en su gradiente respecto a la acción, $\partial Q_w / \partial a$, introduce un sesgo en el gradiente de política.

<!--en:ac056aef-->
![Dos estimadores del mismo gradiente. (a) El estimador con la función score solo utiliza la recompensa que devuelve el entorno, por lo que el entorno no tiene que ser diferenciable. (b) El estimador por reparametrización expresa la muestra como $a = \mu_\theta(s) + \sigma_\theta z$, aquí con un único parámetro aprendido $\sigma_\theta$, y calcula el gradiente mediante $\partial Q_w / \partial a$ y $\partial a / \partial \theta$. El crítico $Q_w$ debe ser diferenciable respecto a la acción. Se puede entrenar por regresión con datos almacenados que se vuelven a utilizar. El error del crítico en $\partial Q_w / \partial a$ introduce un sesgo en el gradiente.](../img/mdl-rl-score-vs-pathwise.svg)

<!--en:793da22d-->
En control continuo, la reparametrización también permite evitar la maximización sobre las acciones. Un método basado en valores elige cómo actuar al calcular $\max_a Q(s, a)$. En el lago basta con consultar los valores de cuatro acciones, pero para $a \in \mathbb{R}^d$ hay que resolver un problema de optimización en cada paso. El gradiente de política determinista entrena la red del actor para que produzca una acción de valor alto. Para actualizar el actor, se propaga la derivada $\partial Q_w / \partial a$ del crítico aprendido hasta los parámetros del actor :cite:`Silver.Lever.Heess.ea.2014`.

<!--en:500cbf8b-->
## Generalización entre estados

<!--en:99aeec88-->
Al comienzo buscábamos una función que asignara valores similares a estados similares. La :eqref:`eq_deeprl_kernel` muestra que el efecto de un paso de gradiente se propaga entre los estados según el núcleo $k$. Ahora medimos ese efecto en una red de valor recién inicializada, con la misma arquitectura que usamos para el entrenamiento en CartPole.

<!--en:d63ba7fb-->
### Medición del acoplamiento entre estados

<!--en:fb4097c1-->
Para medir el acoplamiento, damos un paso de gradiente que aumenta $\hat{V}$ en uno de 256 estados aleatorios de $[-1, 1]^4$. El valor objetivo supera en una unidad la estimación actual. Registramos el cambio en los 256 estados y repetimos la prueba con una tabla de dieciséis elementos. En cada prueba sustituimos el optimizador Adam `opt_v` por SGD básico (`d2l.plain_sgd`, véase la :numref:`sec_utils`) para que ese único paso siga la :eqref:`eq_deeprl_kernel`. Adam cambiaría la escala de cada actualización según las estadísticas acumuladas del gradiente de ese parámetro. `fit_value` minimiza el error cuadrático medio, cuyo gradiente es el doble del gradiente de la mitad del error cuadrático. Por eso, un paso de tamaño $0.25$ aumenta en $0.5$ el elemento de la tabla que se actualiza. La celda ordena los otros 255 estados de prueba por su distancia al estado en el que se aplicó la actualización:

<!--en:77095610-->
La estimación aumenta en el estado donde se aplica el paso y casi otro tanto en los diez estados de prueba más cercanos. Allí, el aumento supera el 80 % del cambio en el primer estado. El cambio disminuye con la distancia. En los estados más lejanos es casi nulo o ligeramente negativo, de modo que algunas estimaciones cambian en sentido contrario. En la tabla, el elemento actualizado cambia en $+0.50$ y todos los demás conservan su valor. La inicialización aleatoria de la red determina cuánto disminuyen las estimaciones en los estados más lejanos y en cuántos estados disminuyen, pero la forma de la curva se mantiene. La :numref:`fig_rl_table_vs_network` muestra la misma diferencia en un espacio de estados unidimensional.

<!--en:1529d9e0-->
![Efecto de una actualización del valor. Se ajustan dos estimadores del valor en un espacio de estados unidimensional, uno con una tabla de dieciséis elementos y otro con una red de 64 unidades tanh. En ambos casos se da un paso de gradiente hacia un valor objetivo que supera en una unidad la estimación en el estado marcado $x_0$. El tamaño de paso $\eta_V$ se elige en cada caso para que la estimación en $x_0$ cambie en $+0.50$. (a) En la tabla solo cambia un elemento. (b) En la red cambia toda la curva porque la estimación en cada estado comparte parámetros con la estimación en $x_0$. (c) Comparación de ambos cambios. En una aproximación de primer orden, el cambio en la red es $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$ para el valor objetivo $y$, donde $k$ es el producto interno de los gradientes respecto a los parámetros en $x$ y $x_0$. La curva del cambio presenta un pico positivo alrededor de $x_0$, toma valores negativos más allá de $x \approx 0.7$ y alcanza $-0.20$ en el extremo más lejano.](../img/mdl-rl-table-vs-network.svg)

<!--en:f9d95612-->
El pico positivo muestra la generalización. La experiencia en un estado ayuda a estimar el valor de estados similares. Por eso una red aprende a resolver CartPole sin que tengamos que dividir a mano el espacio de estados. El cambio negativo en los estados lejanos muestra la interferencia. Al ajustar la red en una región del espacio de estados, cambian las estimaciones en regiones sin ejemplos en el lote. Una política de CartPole que mantiene bien el equilibrio recoge lotes de estados con la barra casi vertical. Ajustar la red a esos lotes modifica las estimaciones para ángulos de inclinación grandes que nunca aparecen en ellos (el ejercicio :exref:`ex_deep-rl-tangent-kernel` examina este efecto). Estos cambios pueden provocar una caída en la curva de entrenamiento incluso cuando cada actualización logra un buen ajuste a su propio lote.

<!--en:11872edd-->
### Limitaciones del agente de Monte Carlo

<!--en:650e4767-->
En esta sección ajustamos la red de valor a los retornos observados, salvo cuando un episodio se interrumpe por el límite de tiempo. En ese caso, el valor objetivo incluye la estimación de la propia red $\hat{V}(s_T)$. Fuera de ese caso, el ajuste es una regresión ordinaria. Los métodos que aplican *bootstrap* en cada paso pierden esta propiedad porque incorporan a cada valor objetivo la estimación del valor del estado siguiente. El valor objetivo cambia con cada actualización, por lo que la actualización deja de ser el gradiente de una función objetivo fija. Con aproximadores no lineales o con datos de otra política, la iteración puede divergir :cite:`Tsitsiklis.VanRoy.1997`.

<!--en:cf70873e-->
Ya podemos entrenar una red de política con estados y acciones continuos mediante el estimador REINFORCE, un nivel de referencia ajustado y la corrección por truncamiento al alcanzar el límite de tiempo. El agente aún tiene tres limitaciones. Primero, espera a que termine cada episodio porque usa retornos completos como valores objetivo. En la :numref:`sec_actorcritic` se aplica bootstrap para actualizar antes de que termine el episodio. Segundo, usa cada lote para un solo paso y luego lo descarta. En la :numref:`sec_ppo` se reutiliza un lote durante unos pocos pasos controlados y en la :numref:`sec_dqn` se reutilizan transiciones anteriores. Tercero, el agente no limita cuánto cambia la política en una actualización, aunque un cambio grande puede perjudicar tanto el retorno actual como los datos que se recojan después. El :numref:`chap_deep_rl` aborda las tres limitaciones y examina la diferencia entre los cientos de miles de pasos que requiere este método y los diez mil que requiere el método actor-crítico suave.

<!--en:337022ac-->
## Mapa de los métodos

<!--en:8ae0f72f-->
En este capítulo y en el siguiente presentamos numerosos métodos. Para situar cada uno, podemos hacernos dos preguntas. ¿Qué aprende? ¿Qué datos puede usar para actualizarse? La :numref:`fig_rl_roadmap` organiza los métodos según las respuestas a estas dos preguntas.

<!--en:57bc259f-->
![Métodos de este capítulo y del :numref:`chap_deep_rl`, organizados según lo que aprenden y los datos que pueden usar en sus actualizaciones. Los recuadros de línea continua contienen los métodos de este capítulo. Los recuadros de línea discontinua y los nombres en gris corresponden al :numref:`chap_deep_rl`. La clonación de comportamiento aprende de un conjunto fijo de demostraciones. DAgger aprende de los estados que visita el aprendiz y que un experto vuelve a etiquetar, por lo que figura en la columna on-policy. La iteración de valores figura en la columna off-policy porque calcula la actualización a partir del núcleo de transición conocido, sin depender de los datos de ninguna política en particular. La flecha que sale del recuadro de políticas de la columna on-policy indica que se reutilizan lotes recientes. Esto exige una corrección porque la política ha cambiado desde que se recogieron esos lotes. El modelo aprendido de la columna off-policy se ajusta con la experiencia almacenada por el propio agente. El agente usa ese modelo para planificar (:numref:`sec_model_based`).](../img/mdl-rl-roadmap.svg)

<!--en:30a34358-->
La :numref:`tab_rl_map` enumera los algoritmos de ambos capítulos e indica qué estima cada uno, qué datos puede usar y en qué sección se presenta.

<!--en:67604796-->
:Mapa de los algoritmos de ambos capítulos. «Se menciona en» identifica los métodos que el libro describe sin implementarlos.

<!--en:20d47c76-->
| algoritmo | qué estima | qué datos puede usar para actualizarse | dónde se presenta |

<!--en:caff372e-->
| iteración de valores, iteración de políticas | $V^*$ de forma exacta mediante barridos con el operador de Bellman y $V^\pi$ mediante evaluación de políticas | ninguno (se usan el núcleo de transición $P$ y la recompensa $r$) | :numref:`sec_valueiter` |

<!--en:f5870ab4-->
| clonación de comportamiento | $\pi(a \mid s)$ por minimización de la entropía cruzada en las demostraciones | un conjunto de datos fijo con demostraciones de un experto | :numref:`sec_imitation` |

<!--en:cd81608c-->
| DAgger | el mismo ajuste | estados que visita el aprendiz y que un experto vuelve a etiquetar a petición | :numref:`sec_imitation` |

<!--en:895a3690-->
| LQR, iLQR, MPC de horizonte móvil | Para LQR, costo futuro acumulado cuadrático exacto $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ y realimentación lineal óptima $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ mediante la recursión de Riccati. En el ejemplo no lineal, iLQR y MPC usan aproximaciones locales | ninguno (se usan derivadas de la dinámica conocida $f(\mathbf{x}, \mathbf{u})$ y del costo cuadrático) | :numref:`sec_optimal_control` |

<!--en:7376b8a4-->
| Q-learning tabular | $Q^*$ mediante actualizaciones de Bellman por muestreo | transiciones de cualquier política de comportamiento (off-policy) | :numref:`sec_qlearning` |

<!--en:e15e4375-->
| SARSA | $Q$ de la propia política de comportamiento, incluida la exploración | transiciones de la propia política (on-policy) | :numref:`sec_qlearning` |

<!--en:79ff0100-->
| planificación por equivalencia de certeza | $Q^*$ del modelo estimado a partir de las frecuencias observadas | recuentos de transiciones de cualquier política de comportamiento | :numref:`sec_qlearning` |

<!--en:c5669b93-->
| UCB, muestreo de Thompson | recompensa media de cada brazo y su incertidumbre | resultados de las propias tiradas en el problema del bandido | :numref:`sec_exploration` |

<!--en:7f3a5650-->
| REINFORCE | $\nabla_\theta J$ mediante la función score | solo trayectorias nuevas de la política actual | :numref:`sec_policygradient` |

<!--en:21691c52-->
| REINFORCE con niveles de referencia, RLOO | el mismo gradiente con menor varianza | trayectorias nuevas de la política actual | :numref:`sec_baselines` |

<!--en:20083d19-->
| GRPO | ventajas normalizadas dentro de cada grupo, sin red de valor | grupos nuevos por prompt, cada uno reutilizado durante unos pocos pasos con recorte | pesos en la :numref:`sec_baselines` y procedimiento en la :numref:`sec_rl_sequences` |

<!--en:b814f7bc-->
| REINFORCE con redes y un nivel de referencia aprendido | $\pi_\theta$ y $\hat{V}$ representados mediante redes | trayectorias nuevas de la política actual | :numref:`sec_deeprl` |

<!--en:06547cc1-->
| actor-crítico (A2C) | $\pi_\theta$ y un crítico que se entrena con bootstrapping | trayectorias nuevas de una política cercana a la actual | :numref:`sec_actorcritic` |

<!--en:3a8bba0e-->
| PPO | $\pi_\theta$ con recorte del cociente de probabilidades | un solo lote que se reutiliza durante unos pocos pasos | :numref:`sec_ppo` |

<!--en:b8b95e96-->
| optimización de políticas con regularización KL (la función objetivo de RLHF) | una política que se obtiene al reponderar la política de referencia según la recompensa | trayectorias simuladas que puntúa una función de recompensa aprendida | :numref:`sec_regularized`. La parte Modelos de lenguaje trata con mayor profundidad el RLHF a gran escala |

<!--en:de6d416f-->
| DQN, Double DQN | $Q$ mediante una red | un búfer de repetición de experiencias recogidas por políticas anteriores | :numref:`sec_dqn` |

<!--en:98732b82-->
| Rainbow | DQN con los componentes adicionales cuyo aporte se evalúa | un búfer de repetición de experiencias | se menciona en la :numref:`sec_deep_rl-further-reading` |

<!--en:461666ee-->
| DDPG, TD3 | un crítico y un actor determinista que se entrena para maximizar el valor estimado por el crítico | un búfer de repetición de experiencias (off-policy) | se mencionan en la :numref:`sec_sac` |

<!--en:19af135c-->
| SAC | dos críticos gemelos que incorporan la entropía y un actor estocástico que maximiza la suma de la recompensa y la entropía. Una transformación mantiene las acciones dentro de un intervalo acotado | un búfer de repetición de experiencias (off-policy) | :numref:`sec_sac` |

<!--en:ef6cc582-->
| control predictivo basado en modelos con un modelo aprendido y destilación de los resultados de la búsqueda en la política | un modelo de la dinámica y la recompensa ajustado por regresión y planes obtenidos mediante búsqueda en ese modelo | experiencia almacenada por el propio agente para volver a ajustar el modelo | :numref:`sec_model_based` |

<!--en:55d843ff-->
| Dyna, MBPO | el mismo modelo, con el que se simulan transiciones adicionales para un agente que aprende off-policy | un búfer de repetición de experiencias y trayectorias simuladas con el modelo | se mencionan en la :numref:`sec_model_based` |

<!--en:c5c0534f-->
| Q-learning sin interacción con el entorno y con pesimismo, CQL | $Q$ con una penalización donde escasean los datos | un conjunto de datos fijo registrado de antemano, sin interacción alguna con el entorno | :numref:`sec_offline` |

<!--en:6862cb7e-->
| Decision Transformer | un modelo de secuencias condicionado por el retorno | un conjunto de datos fijo registrado de antemano | se menciona en la :numref:`sec_offline` |

<!--en:3e447af2-->
| MuZero, Dreamer | un modelo aprendido del entorno en el que se planifican o simulan trayectorias | la experiencia del agente en el entorno, que se reutiliza mediante el modelo | se mencionan en la :numref:`sec_deep_rl-further-reading` |

<!--en:553da28d-->
| DPO | el óptimo regularizado directamente a partir de las preferencias | un conjunto fijo de datos de preferencias | :numref:`sec_rl_sequences`. La parte Modelos de lenguaje trata con más detalle la optimización de preferencias a gran escala |

<!--en:30ac03ff-->
## Resumen

<!--en:e121dd15-->
Una tabla de estados continuos necesitaría una fila por cada visita. Por eso usamos redes para representar la política y estimar el valor. La tabla es un caso particular de red lineal con estados codificados mediante vectores one-hot. Para deducir el gradiente de política solo se necesita el score. Así, podemos aplicar REINFORCE con un nivel de referencia aprendido a las redes con tres ajustes prácticos. Ajustamos el nivel de referencia con suficientes pasos de regresión para que siga sus valores objetivo y normalizamos los pesos. Cuando se trunca un episodio por el límite de tiempo, corregimos los valores objetivo con el valor estimado del último estado. El bucle usa el gradiente de la pérdida sustituta por paso para actualizar la política. Como estimador del gradiente de $J$, ese gradiente tiene sesgo. El valor de la pérdida no indica el rendimiento de la política. Una política gaussiana permite usar el mismo bucle cuando el par de torsión toma valores continuos. Tras unos cientos de miles de pasos, en todas las ejecuciones de Pendulum la política aprende a hacer oscilar el péndulo hasta la posición vertical superior y a mantenerlo allí en equilibrio. Una sola actualización cambia el valor estimado en todos los estados. La estimación aumenta en los estados similares al que se actualiza y disminuye en los lejanos. El agente espera a que terminen los episodios, usa cada lote una sola vez y no limita la magnitud de sus actualizaciones de la política. Estas limitaciones son el punto de partida del :numref:`chap_deep_rl`.

<!--en:2294243a-->
## Ejercicios

<!--en:bf1be588-->
1. **Descuento al alcanzar el límite de tiempo.** `train_reinforce` devuelve el retorno medio sin descuento de los episodios de cada lote. La actualización, por su parte, pondera cada paso por la recompensa futura acumulada con $\gamma = 0.99$. En CartPole, cada paso aporta una recompensa de $1$ y el entorno trunca todo episodio que llega a 500 pasos.
    1. Demuestre que el retorno descontado de un episodio de longitud $T$ es $(1 - \gamma^T)/(1 - \gamma)$ y calcúlelo para $T \in \{20, 100, 200, 500\}$. Deduzca que el retorno sin descuento y el retorno descontado ordenan los episodios de la misma manera. ¿Por qué factor se multiplica cada retorno cuando un episodio pasa de 200 a 500 pasos?
    1. Sin aplicar la corrección por truncamiento por límite de tiempo, calcule la recompensa futura acumulada $\hat{G}_t$ en los pasos $t \in \{0, 400, 450, 490\}$ de un episodio que alcanza el límite. La red de valor solo recibe el estado. Los estados del final de un episodio exitoso se parecen a los del principio. ¿Qué signo suelen tener los pesos de los últimos pasos de un episodio exitoso? ¿Cómo afecta la actualización de la política a la probabilidad de elegir las acciones que se tomaron en esos pasos?
    1. `train_reinforce` suma `batch.truncation_bootstrap(gamma, ac.value_np)` a estos valores objetivo. Suponga que $\hat{V}$ predice $1/(1 - \gamma)$ en todos los estados con la barra erguida. Demuestre que, en ese caso, el valor objetivo $y_t$ en cada paso de un episodio truncado es $1/(1 - \gamma)$, independientemente de cuántos pasos falten para alcanzar el límite. Si el episodio termina porque cae la barra, ¿por qué sigue disminuyendo el valor objetivo hacia el final? ¿Por qué es correcto que disminuya?
    1. En Pendulum se truncan todos los episodios, mientras que en CartPole solo se truncan los exitosos. Explique a partir de esta diferencia por qué eliminar la corrección retrasa el aprendizaje mucho más en Pendulum que en CartPole.
   :exlabel:`ex_deep-rl-time-limit`

<!--en:e1c1382c-->
1. [code] **Score gaussiano.** `GaussianHead` parametriza la distribución de una acción unidimensional mediante la media $\mu$ y el logaritmo de la desviación estándar $\ell = \log \sigma$, que en el código se llama `log_std`. Escriba $z = (a - \mu)/\sigma$ para una acción muestreada $a$.
    1. Demuestre que $\partial \log \pi / \partial \mu = z / \sigma$ y que $\partial \log \pi / \partial \ell = z^2 - 1$. Demuestre también que ambas derivadas tienen media cero cuando las acciones se muestrean de la política.
    1. Sea $Q$ una función cuadrática de la acción con segunda derivada $Q''$. Demuestre que $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$ usando la identidad $\mathbb{E}[z^4] = 3$. ¿En qué dirección cambia, en esperanza, $\sigma$ con un paso de gradiente de política cerca de un máximo de $Q$? ¿Qué implica esto para la exploración de una política cuya media se acerca a la mejor acción?
    1. Pendulum recorta cada par de torsión muestreado al intervalo $[-2, 2]$, mientras que `log_prob` calcula el logaritmo de la densidad de la muestra antes del recorte. Explique por qué la estimación con la función score sigue siendo insesgada para el gradiente del retorno en el entorno que aplica el recorte.
    1. Construya el agente de `pendulum_agent` con `GaussianPolicy(3, 1, state_std=True)` para que $\sigma$ dependa del estado. Entrénelo con tres semillas mediante `train_reinforce`, como en el experimento con Pendulum. Cada 25 actualizaciones, registre $\sigma$ en el estado con el péndulo colgando, $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$, y en el estado con el péndulo vertical hacia arriba, $(1, 0, 0)$. ¿En cuál de los dos estados disminuye primero $\sigma$? ¿Cómo concuerda este resultado con el apartado b? Compare la curva de retorno con `runs_p`.

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejercicio 13.4.*
   :exlabel:`ex_deep-rl-gaussian-score`

<!--en:2a5a8454-->
1. [code] **Recompensas discontinuas.** En la segunda igualdad de la :eqref:`eq_score_vs_pathwise` se deriva a través de $Q$. Tome $\mu = 0$ y $\sigma = 0.5$, como en el cálculo de `g_score` y `g_path`. Use una recompensa escalonada que vale $Q(a) = 1$ si $a > 1$ y $Q(a) = 0$ en caso contrario.
    1. Calcule el gradiente exacto $\nabla_\mu \mathbb{E}[Q(a)]$. ¿Qué devuelve el estimador por reparametrización para cada muestra? ¿Qué paso de la deducción de la segunda igualdad deja de ser válido?
    1. En ese cálculo, sustituya `Q` por el escalón suave $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ para $k \in \{1, 10, 100, 1000\}$ y registre la media y la varianza de `g_score` y de `g_path`. Las muestras se representan en precisión simple. Por eso, para $k \geq 100$, el factor $e^{-k(a - 1)}$ produce un desbordamiento en las muestras de menor valor. En esas muestras, al calcular la derivada a partir de la fórmula tal como está escrita se obtiene NaN. Implemente $Q_k$ con una sigmoide numéricamente estable. Represente ambas varianzas en función de $k$. ¿Qué estimador tiene menor varianza para valores grandes de $k$? Explique cómo depende la varianza de `g_path` de $k$ a través de la altura y la anchura de $Q_k'$, y cómo depende la varianza de `g_score` de $k$ a través de $Q_k$.
    1. Pendulum recorta cada par de torsión muestreado al intervalo $[-2, 2]$. ¿Qué devuelve el estimador por reparametrización para las muestras que quedan fuera de ese intervalo cuando se deriva a través del par recortado? ¿Por qué el estimador con la función score del apartado c del ejercicio :exref:`ex_deep-rl-gaussian-score` incluye esas muestras en el cálculo?

<!--en:4fa94afd-->
1. **Valor de la pérdida sustituta.** `policy_step` evalúa la pérdida sustituta de la :eqref:`eq_pg_surrogate_loss` en el lote que acaba de recoger la política actual. Los pesos que devuelve `d2l.standardize` tienen media $0$ y desviación estándar $1$ en el conjunto de los $N$ pasos del lote.
    1. Demuestre que $L(\theta) = -s\, c$, donde $s$ es la desviación estándar de $\log \pi_\theta(a_t \mid s_t)$ en el lote y $c$ es el coeficiente de correlación entre los pesos y esos logaritmos. Deduzca que $|L(\theta)| \leq s$.
    1. Para `GaussianPolicy` con una acción unidimensional, demuestre que $s \approx 1/\sqrt{2}$ para cualquier red que prediga la media y cualquier valor de $\sigma$. ¿Qué implica esto para la pérdida de la política en las ejecuciones de Pendulum?
    1. ¿Cómo se comporta $s$ en CartPole a medida que la política se vuelve casi determinista? ¿Qué implica esto para el valor de $L$ hacia el final del entrenamiento?
   :exlabel:`ex_deep-rl-surrogate-value`

<!--en:96643939-->
1. [code] **Normalización con Adam.** ● Con SGD básico, dividir los pesos por su desviación estándar cambia la tasa de aprendizaje efectiva (ejercicio :exref:`ex_baselines-step-size-confound-quantified` de la :numref:`sec_baselines`). `train_reinforce` usa Adam para las actualizaciones. En cada coordenada, el paso de Adam es $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$. Las cantidades $\hat{m}_t$ y $\hat{v}_t$ son medias móviles con corrección de sesgo del gradiente $g_t$ y de su cuadrado $g_t^2$, con tasas de decaimiento $\beta_1 = 0.9$ y $\beta_2 = 0.999$, respectivamente.
    1. Demuestre que, para $\epsilon_0 = 0$, multiplicar todos los gradientes por una misma constante $c > 0$ deja inalterados todos los pasos de Adam.
    1. Demuestre que

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       ¿Por qué factor difieren los pesos que reciben los cuadrados del gradiente más antiguo y del más reciente en $t = 300$, cuando terminan las ejecuciones en Pendulum? Suponga que el gradiente de una coordenada conserva el signo y que, a mitad de una ejecución de 300 actualizaciones, su magnitud se reduce a la décima parte. ¿Por qué factor disminuye la magnitud del paso final respecto a la del inicial?
    1. Conserve el centrado de `d2l.standardize` en `train_reinforce` y elimine la división. Así, los pesos serán `A - A.mean()` con `A = G - ac.value_np(batch.obs)` y las dos variantes diferirán solo en la escala. Registre la desviación estándar de los pesos de cada lote y entrene ambas variantes con tres semillas tanto en CartPole como en Pendulum. ¿Cómo evoluciona la escala de los pesos en cada tarea? Según el apartado b, ¿en cuál de las dos tareas cambiarán más las curvas de retorno al eliminar la división?
   :exlabel:`ex_deep-rl-normalization-adam`

<!--en:f9ec0418-->
1. **Varianzas de los estimadores con la función score y por reparametrización.** ● Las muestras `g_score` y `g_path` estiman las dos formas del gradiente de la :eqref:`eq_score_vs_pathwise` para $Q(a) = -(a - 1)^2$ en $\mu = 0$. Use $\mathbb{E}[z^4] = 3$ y $\mathbb{E}[z^6] = 15$ para $z \sim \mathcal{N}(0, 1)$.
    1. Demuestre que, con una sola muestra, la varianza del estimador con la función score es $15\sigma^2 + 14 + 1/\sigma^2$ y la del estimador por reparametrización es $4\sigma^2$. Evalúe ambas en $\sigma = 0.5$ y compárelas con las varianzas que muestra el código.
    1. Sumar una constante $c$ a $Q$ equivale a restar el nivel de referencia $b = -c$. Sustituya el score $a/\sigma^2$ en la fórmula de $b^*$ del ejercicio :exref:`ex_baselines-optimal-constant-baseline` de la :numref:`sec_baselines`. Demuestre que $b^* = -(1 + 3\sigma^2)$ y que la varianza mínima del estimador con la función score es $6\sigma^2 + 8$. Compruebe con su fórmula la varianza que muestra el código para $c = 10$.
    1. Considere el límite $\sigma \to 0$. ¿Cómo se comportan las dos varianzas con y sin el nivel de referencia óptimo? Use el desarrollo de Taylor de $Q$ alrededor de $\mu$ para explicar por qué, con el nivel de referencia óptimo, la varianza del estimador con la función score tiende a $8$. ¿Cuál de los dos estimadores se puede seguir usando con un actor determinista?
   :exlabel:`ex_deep-rl-score-pathwise-variance`

<!--en:d347fef3-->
1. [code] **Núcleo tangente.** ● Para medir `dV`, se aumenta $\hat{V}$ en un solo estado de prueba con un paso de SGD básico de `fit_value`. Denote por $w$ los parámetros de la red de valor. El núcleo tangente de la red es

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   como en la :eqref:`eq_deeprl_kernel`.
    1. Demuestre que, al dar un paso de gradiente de tamaño $\eta$ sobre $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$, la estimación en $s$ cambia en $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$. ¿Cómo cambia la predicción si se minimiza $\big(y - \hat{V}(s_0)\big)^2$, como hace `fit_value`?
    1. Con una red `net_probe` recién creada, calcule los gradientes $\nabla_w \hat{V}$ en los 256 estados de prueba de `S` y los valores del núcleo $k(s_0, s)$ con $s_0$ igual a `S[0]`. Dé un paso de gradiente básico con $\eta = 10^{-3}$ hacia el valor objetivo $y = \hat{V}(s_0) + 1$, sin usar Adam, y compare el cambio medido en cada estado de prueba con la predicción.
    1. Represente $k(s_0, s) / k(s_0, s_0)$ en función de la distancia $\|s - s_0\|$. ¿En cuántos estados de prueba es negativo el valor del núcleo? Compare ese recuento con el número de estados cuya estimación disminuyó según la salida de la celda.
    1. Una política de CartPole que mantiene bien el equilibrio recoge lotes en los que la barra está casi vertical en la mayoría de los estados. Use el núcleo para explicar cómo ajustar la red de valor a uno de esos lotes cambia la estimación para inclinaciones grandes de la barra que nunca aparecen en el lote. ¿Cómo puede ese cambio, a través de una actualización posterior del actor, empeorar la política para esos ángulos?
   :exlabel:`ex_deep-rl-tangent-kernel`

<!--en:504906ed-->
[Discusiones](https://d2l.discourse.group/t/36800)

<!--en:3120a937-->
Aproximación de funciones en el aprendizaje por refuerzo<br>**tablas como redes lineales con entradas one-hot · núcleo tangente neuronal · MLP de ActorCritic · bootstrap en truncamientos por límite de tiempo · políticas gaussianas · gradientes con la función score frente a gradientes por reparametrización**

<!--en:f4dbbc9d-->
::: {.slide title="Por qué el control continuo requiere aproximación de funciones"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:2e9e7f94-->
- **Ningún estado se repite en `CartPole-v1`:** Como el vector $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ es continuo, el agente nunca encuentra dos veces exactamente el mismo vector de estado a lo largo de $1{,}000$ episodios.

<!--en:f5f8c63e-->
- **Generalización con pesos compartidos:** En una tabla de consulta, actualizar la estimación en $\vartheta + 10^{-4}$ a partir de una actualización en $\vartheta$ requeriría compartir parámetros entre ambos estados. Una red neuronal comparte los pesos $\theta$ en todo el espacio de estados.

<!--en:4b4d4682-->
::: {.slide title="Las tablas como redes lineales con entradas one-hot y el núcleo tangente"}

<!--en:d055dc30-->
[Cómo se propaga una actualización entre estados]{.kicker}

<!--en:5596b72b-->
- **Aislamiento de los estados en la tabla ($k(s, s_0) = \mathbf{1}(s = s_0)$):** Con las características one-hot $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$, la actualización solo modifica la estimación del estado visitado.

<!--en:d61236e9-->
- **Acoplamiento entre estados en la red ($k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$):** El núcleo es positivo para estados cercanos $s \approx s_0$ (generalización). En estados lejanos puede ser distinto de cero e incluso negativo (interferencia).

<!--en:62573b8e-->
::: {.slide title="El contenedor ActorCritic y los MLP con activación tanh"}

<!--en:5680b301-->
[Sustitución de las tablas de política y de valor por redes]{.kicker}

<!--en:14863a98-->
- **Dos MLP con 64 unidades ocultas y activación `tanh`:** `ActorCritic` reúne la red del actor con su optimizador (`opt_pi`) y la red del crítico con su optimizador (`opt_v`). El crítico estima el nivel de referencia.

<!--en:ba6f27d0-->
- **Por qué usar activaciones `tanh`:** Las superficies de activación suaves dan mejores resultados que ReLU en benchmarks de control on-policy de baja dimensionalidad (Andrychowicz et al., 2021).

<!--en:0fcd1bc1-->
::: {.slide title="Regresión de la función de valor con varios pasos por lote"}

<!--en:d5fa5963-->
[Cómo mantener bien ajustado el nivel de referencia del crítico]{.kicker}

<!--en:4b55998c-->
En la tabla, se actualizan los valores en la misma memoria ($\eta_V = 0.1$). En la red de valor, se ajustan las predicciones a los valores objetivo $y_t \sim 100$ con pasos de Adam de tamaño $10^{-2}$:

<!--en:99050266-->
- **Un solo paso de gradiente por lote se queda corto:** En Pendulum, con `num_steps=1`, el crítico solo explica entre el $40\%$ y el $80\%$ de la varianza de los valores objetivo ($1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$). Queda mucho ruido en los pesos de la actualización de la política. Con `num_steps=40`, la fracción de varianza explicada sube a $\approx 99\%$.

<!--en:6bbae790-->
::: {.slide title="Bootstrap en truncamientos por límite de tiempo"}

<!--en:b89031a5-->
[Cómo evitar penalizaciones artificiales en episodios largos]{.kicker}

<!--en:d0e01247-->
- **Magnitud de la penalización en CartPole ($\gamma = 0.99$):** En el paso $t = 490$ de un episodio exitoso de 500 pasos ($\hat{V} \approx 100$), la recompensa futura acumulada sin corregir, $\hat{G}_{490} \approx 9.6$, da una ventaja de $-90.4$ y penaliza las acciones que mantienen la barra en equilibrio.

<!--en:76d2bffe-->
::: {.slide title="El bucle de entrenamiento de REINFORCE con redes neuronales"}

<!--en:22709e19-->
[Recogida de trayectorias, corrección por truncamiento y regresión de la función de valor]{.kicker}

<!--en:34477627-->
En cada actualización, `train_reinforce` recoge 8 episodios, suma `truncation_bootstrap` a `reward_to_go`, estandariza las ventajas empíricas $y_t - \hat{V}_w(s_t)$, actualiza el actor una vez y ajusta el crítico durante 40 pasos:

<!--en:9b1bb91c-->
- **Cuatro diferencias respecto al gradiente exacto $\nabla_\theta J$:** (1) Al omitir $\gamma^t$, todos los pasos reciben el mismo factor temporal. (2) Usar el valor estimado de $s_T$ en el punto de truncamiento sesga los pesos si el crítico se equivoca. (3) El centrado por lote acopla las muestras. (4) Dividir por la desviación estándar del lote $\sigma$ y por $N$ cambia la escala de los gradientes antes de que Adam normalice cada coordenada.

<!--en:7d327804-->
::: {.slide title="REINFORCE con un nivel de referencia aprendido en CartPole"}

<!--en:ed5fad26-->
[Nivel máximo de 500 pasos]{.kicker}

<!--en:8d42676d-->
Con 3 semillas, el entrenamiento de `ActorCritic.mlp(4, 2)` en `CartPole-v1` con $\gamma = 0.99$ (horizonte efectivo de 100 pasos) resuelve la tarea en un máximo de 50 actualizaciones ($\approx 120{,}000$ pasos de interacción con el entorno):

<!--en:f7c56124-->
- **Mejora rápida a partir de acciones aleatorias:** Los MLP sin entrenar dejan caer la barra tras $\approx 20$ pasos. Con las 3 semillas se alcanza el máximo de $500$ pasos a más tardar en la actualización 50.

<!--en:67e97ec8-->
- **Efecto de la corrección por truncamiento debido al límite de tiempo:** Sin `truncation_bootstrap`, se penalizan los pasos finales de las trayectorias exitosas y el retorno cae con frecuencia por debajo de $500$ hacia el final del entrenamiento.

<!--en:aaa9e489-->
::: {.slide title="Por qué el valor de la pérdida sustituta no indica el rendimiento de la política"}

<!--en:6b4df173-->
[Qué medir durante el entrenamiento en aprendizaje por refuerzo]{.kicker}

<!--en:431f790d-->
Los frameworks de aprendizaje profundo obtienen la dirección de actualización de la política al diferenciar la **pérdida sustituta** escalar $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ con los pesos $\tilde{w}_t$ desvinculados del grafo computacional:

<!--en:80f5616d-->
- **Dirección de actualización y valor de la pérdida:** En CartPole, el retorno sube de $20$ a $500$ y $L(\theta)$ se mantiene cerca de $-0.05$. Los pesos estandarizados $\tilde{w}_t$ tienen media $0$ y varianza unitaria.

<!--en:cb27c277-->
- **Regla de depuración:** Vigilar siempre los retornos de los episodios, la fracción de la varianza de los valores objetivo que explica el crítico y la entropía de la política. No usar nunca el valor escalar de $L(\theta)$ para seguir el entrenamiento.

<!--en:0a594cb1-->
::: {.slide title="Acciones continuas: la política gaussiana"}

<!--en:25522586-->
[Parametrización de pares de torsión con valores reales]{.kicker}

<!--en:2fec61b0-->
Para el control continuo (`Pendulum-v1`, par de torsión $u \in [-2, 2]$), `GaussianPolicy` modela $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ con un cabezal MLP que calcula la media $\mu_\theta(s)$ y un parámetro entrenable para el logaritmo de la desviación estándar, $\log\sigma$:

<!--en:b03d695d-->
donde $z = (a - \mu_\theta(s))/\sigma$.

<!--en:7a73b2f1-->
- **Cómo se adaptan $\mu$ y $\sigma$:** Un peso de ventaja positivo $\tilde{w}_t > 0$ acerca la media $\mu_\theta(s)$ a la acción $a_t$ mediante el factor $z/\sigma$. El peso positivo aumenta $\sigma$ si tiene éxito una acción atípica ($|z| > 1$) y reduce $\sigma$ si tiene éxito una acción cercana a la media ($|z| < 1$).

<!--en:487644cf-->
::: {.slide title="Elevación del péndulo por oscilación con REINFORCE neuronal"}

<!--en:1a97dd48-->
[Inicialización con media cero y complejidad muestral]{.kicker}

<!--en:973394ea-->
Al entrenar `GaussianPolicy(3, 1, zero_mean=True)` en `Pendulum-v1` durante 300 actualizaciones de 8 episodios ($480{,}000$ pasos en total), la política aprende con todas las semillas a hacer oscilar el péndulo hasta la posición más alta y a mantenerlo allí en equilibrio:

<!--en:f8c4990f-->
- **Por qué importa `zero_mean=True`:** Inicializar en cero la capa final que calcula la media ($\mu_0(s) = 0, \sigma_0 = 1$) evita que casi todos los pares de torsión iniciales se recorten al mismo extremo de $[-2, 2]$. Si se recortan al mismo extremo, la recompensa deja de distinguir entre esas acciones.

<!--en:d3fbf1b9-->
- **Alto costo en muestras del aprendizaje on-policy frente a §{sec_optimal_control} y §{sec_sac}:** El planificador iLQR de §{sec_optimal_control} diferenciaba directamente las ecuaciones de la dinámica conocida. REINFORCE sin modelo aprende solo de las observaciones trigonométricas $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ y de recompensas escalares. Necesita entre $150$ y $300$ actualizaciones ($\sim 300{,}000$ pasos) para superar el umbral de equilibrio de §{sec_optimal_control}, un retorno de $-200$. En cambio, SAC, un método off-policy (§{sec_sac}), resuelve la tarea en un intervalo de $5{,}000$ a $11{,}000$ pasos.

<!--en:e0f3214b-->
::: {.slide title="Gradientes con acciones continuas: función score frente a reparametrización"}

<!--en:9c4c2a98-->
[Dos formas de propagar el gradiente con acciones continuas]{.kicker}

<!--en:3e5e5320-->
Si el retorno o el crítico $Q(a)$ es una función diferenciable de la acción continua $a = \mu + \sigma z$, con $z \sim \mathcal{N}(0, 1)$, se puede comparar el gradiente obtenido con la función score con el **gradiente por reparametrización** (Kingma y Welling, 2014):

<!--en:f09bbd6c-->
- **Varianza 20× menor e invariancia ante desplazamientos:** Para $Q(a) = -(a-1)^2$ con $\mu = 0, \sigma = 0.5$, la varianza del estimador por reparametrización es $1.00$, frente a $21.5$ para el estimador con la función score (valor exacto: $21.75$). Sumar $+10$ a $Q(a)$ deja intacto el estimador por reparametrización y eleva la varianza del estimador con la función score a $281$.

<!--en:4059089b-->
::: {.slide title="Flujo de información: función score frente a reparametrización con un crítico"}

<!--en:5f909a7c-->
[Compromiso entre recompensas de caja negra y sesgo del crítico]{.kicker}

<!--en:6bf6657d-->
La comparación de los grafos computacionales muestra por qué el método on-policy REINFORCE usa la función score y los métodos actor-crítico off-policy para acciones continuas (DDPG, TD3, SAC) usan gradientes por reparametrización:

<!--en:8874e5b1-->
- **Función score (a):** Trata el entorno como una caja negra no diferenciable que devuelve recompensas escalares $R$. Por eso funciona con acciones discretas y dinámicas desconocidas sin introducir sesgo por la derivada del crítico respecto a la acción.

<!--en:9093c6c4-->
- **Gradiente por reparametrización (b):** La regla de la cadena da $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ al derivar a través de un crítico neuronal aprendido $Q_w(s, a)$. Así se reduce mucho la varianza a costa de la sensibilidad a errores en $\partial Q_w / \partial a$.

<!--en:3c9642fd-->
::: {.slide title="Medición del acoplamiento entre estados mediante el núcleo tangente"}

<!--en:6ef0380c-->
[Generalización e interferencia en una red de valor MLP]{.kicker}

<!--en:ff11e719-->
Con un solo paso de SGD básico se aumenta $\hat{V}_w(s_0)$ en aproximadamente $+0.50$ en el estado $s_0 \in [-1, 1]^4$. Se mide así el cambio en las estimaciones del MLP de 64 unidades `tanh` en otros 255 estados aleatorios, ordenados por distancia euclidiana $\|s - s_0\|$:

<!--en:16c22031-->
- **Generalización local frente a cambios en estados lejanos:** En los 10 estados más cercanos de $\mathbb{R}^4$, la estimación aumenta en promedio entre $+0.43$ y $+0.49$ (casi el $90\%$ del aumento en $s_0$, que va de $+0.49$ a $+0.55$). En los 10 más lejanos, el cambio medio es ligeramente negativo (de $-0.01$ a $-0.06$). Los valores de entre $6$ y $15$ de los $255$ estados *disminuyen*. En la tabla de consulta, el cambio es de $+0.50$ en $s_0$ y de $0.000000$ en los demás estados.

<!--en:bf381d44-->
::: {.slide title="Visualización de actualizaciones aisladas en la tabla y acopladas en la red"}

<!--en:71a8d2a0-->
[Ventajas y riesgos de la aproximación de funciones]{.kicker}

<!--en:2f69fceb-->
Un corte 1D de la función de valor antes y después de una sola actualización de $+0.50$ en $x_0$ muestra el potencial y la fragilidad del aprendizaje por refuerzo con redes neuronales:

<!--en:0eb726c9-->
- **Generalización (el pico positivo en torno a $x_0$):** La experiencia en $x_0$ influye de inmediato en las estimaciones de valor de los estados cercanos sin necesidad de visitarlos.

<!--en:527fd6a1-->
- **Interferencia y tríada mortal:** Ajustar la red con lotes de estados de CartPole con la barra casi vertical cambia las estimaciones $\hat{V}_w(s)$ para inclinaciones grandes. La combinación de aproximación de funciones, bootstrapping y datos off-policy constituye la **tríada mortal** de §{sec_dqn}. En esas condiciones, el acoplamiento entre estados a través de los parámetros compartidos puede hacer divergir el aprendizaje de la función de valor. Tsitsiklis y Van Roy (1997) demostraron que esa divergencia es posible.

<!--en:787fd309-->
::: {.slide title="Síntesis: mapa de los métodos de los capítulos §{num:chap_reinforcement_learning} y §{num:chap_deep_rl}"}

<!--en:d9b3ea77-->
[Qué aprende cada método y qué datos utiliza]{.kicker}

<!--en:dd11e162-->
Los algoritmos de los capítulos §{num:chap_reinforcement_learning} y §{num:chap_deep_rl} se organizan según dos criterios: **qué objeto parametrizan** (valores, política o modelo de la dinámica) y **de qué distribución proceden los datos de sus actualizaciones**:

<!--en:cba37c25-->
- **Recuadros de línea continua (capítulo §{num:chap_reinforcement_learning}):** Programación dinámica exacta con $P$, aprendizaje tabular por diferencias temporales (Q-learning/SARSA), métodos de bandidos (UCB/Thompson), imitación (BC/DAgger), control óptimo (LQR/iLQR/MPC) y estimación on-policy del gradiente de política por Monte Carlo (REINFORCE/RLOO/GRPO).

<!--en:906c2821-->
- **Recuadros de línea discontinua (capítulo §{num:chap_deep_rl}):** Métodos actor-crítico con bootstrapping (A2C), reutilización de lotes con recorte del cociente de probabilidades (PPO), redes de valor con búfer de repetición de experiencias (DQN, SAC), modelos aprendidos de la dinámica y aprendizaje por refuerzo pesimista sin interacción con el entorno.

<!--en:b54c51ac-->
::: {.slide title="Repaso de conceptos: aproximación de funciones en el aprendizaje por refuerzo"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:dc750f4d-->
Responder a estas preguntas sobre la corrección por truncamiento al alcanzar el límite de tiempo, el score de la política gaussiana y los gradientes por reparametrización:

<!--en:e4355598-->
1. **Corrección por truncamiento:** En el paso $t = 490$ de un episodio de CartPole de 500 pasos ($\gamma = 0.99$), se tiene $\hat{V}_w(s) \approx 100$ para todos los estados con la barra cerca de la vertical. ¿Cuánto vale la recompensa futura acumulada $\hat{G}_{490}$ sin la corrección? ¿Cuál es el valor objetivo corregido $y_{490}$?

<!--en:005d1068-->
2. **Disminución de la exploración gaussiana:** Dado el score de la política gaussiana $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$, ¿por qué disminuye automáticamente $\sigma$ a medida que la media predicha por la red $\mu_\theta(s)$ converge a la acción óptima $a^*(s)$?

<!--en:c9c052eb-->
3. **Función score frente a reparametrización con recompensas discontinuas:** Si un verificador asigna la recompensa escalonada $Q(a) = \mathbf{1}(a > 1)$, ¿qué gradiente devuelve el estimador por reparametrización $\mathbb{E}[Q'(\mu + \sigma z)]$? ¿Por qué sigue funcionando el estimador con la función score?

<!--en:557b98b6-->
**Respuestas:**

<!--en:ff5d2be7-->
1. Sin la corrección, $\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$, lo que da una ventaja artificialmente negativa de $9.56 - 100 = -90.44$. Al sumar $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$, se recuperan el valor objetivo $y_{490} \approx 100.0$ y la ventaja nula.

<!--en:709ee633-->
2. Cuando $\mu_\theta(s) \approx a^*(s)$, las muestras cercanas a la media ($|z| < 1$, donde $z^2 - 1 < 0$) alcanzan los retornos más altos y reciben pesos de ventaja positivos $\tilde{w}_t > 0$. Las muestras alejadas de la media ($|z| > 1$) reciben pesos negativos. Ambos grupos contribuyen a reducir $\log\sigma$.

<!--en:d364c075-->
3. Como $Q'(a) = 0$ salvo en el salto en $a = 1$, el estimador por reparametrización devuelve $0$ con probabilidad uno y falla por completo. El estimador con la función score deriva $\log \pi_\theta(a)$ en lugar de $Q(a)$ y sigue siendo insesgado para recompensas discontinuas.

<!--en:0158bb90-->
::: {.slide title="Resumen: del aprendizaje por refuerzo tabular a la aproximación de funciones"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:bf227398-->
| Componente | Forma matemática | Finalidad y comportamiento del sistema |

<!--en:76f449c9-->
| **Núcleo tangente** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | Determina cómo se propaga el efecto de un paso en $s_0$ a los estados $s$ cercanos y cómo interfiere en los lejanos |

<!--en:c7c46193-->
| **Corrección por truncamiento** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | Incorpora el valor descontado del último estado al alcanzar el límite de tiempo. La máscara anula ese término solo si se alcanza un estado terminal |

<!--en:e9e5ab22-->
| **Pérdida sustituta** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | La diferenciación automática produce $-\hat{g}$. El valor escalar de la pérdida, $-s_{\log\pi}\textrm{corr}$, no refleja la evolución del retorno |

<!--en:d275f775-->
| **Política gaussiana** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | Componentes del score para acciones continuas: $\partial_\mu \log\pi = z/\sigma$ y $\partial_{\log\sigma}\log\pi = z^2 - 1$ |

<!--en:687ab006-->
| **Gradiente por reparametrización** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | En el ejemplo, la varianza es aproximadamente $20\times$ menor que la del estimador con la función score. Requiere un crítico $Q_w$ diferenciable respecto a la acción |
