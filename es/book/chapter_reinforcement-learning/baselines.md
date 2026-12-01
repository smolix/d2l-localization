<!--en:6ae91db4-->
# Niveles de referencia y reducción de varianza

<!--en:33079fe0-->
En la sección anterior entrenamos una política (en inglés, policy) al aumentar la log-probabilidad de cada acción muestreada en proporción al retorno (en inglés, return) de su trayectoria,

<!--en:b28bd62a-->
En promedio, esta estimación coincide con el gradiente del retorno esperado $J(\theta)$. Una estimación individual puede diferir mucho del gradiente. Con cuatro episodios por actualización y una política parcialmente entrenada, el error de una estimación individual solía superar el triple de la norma del gradiente. Un lote (en inglés, batch) sin ningún éxito ni siquiera producía una actualización. Los pesos explican buena parte de este comportamiento. En el lago sin deslizamientos, cada retorno vale cero o $\gamma^{T-1}$, de modo que cada acción se ignora o se recompensa. Si un episodio termina con éxito, incluso aumenta la preferencia por una acción que causó un desvío. Si termina en fracaso, nunca disminuye la preferencia por el paso que llevó a un agujero.

<!--en:a3678510-->
En el artículo de 1992 en que presentó REINFORCE, Williams identificó el problema y propuso restar del retorno un *nivel de referencia* (en inglés, baseline) antes de usarlo como peso :cite:`Williams.1992`. En estadística, esta cantidad se llama variable de control (en inglés, control variate). Si conocemos la media de esa cantidad, podemos centrarla antes de restarla. Así, la estimación conserva su media y su varianza puede disminuir. Partimos de que el score de una acción muestreada según la propia política tiene media cero. A partir de esta propiedad deducimos qué cantidades podemos restar y medimos cuánta varianza elimina cada una al comparar las estimaciones con gradientes exactos. Tanto los métodos actor-crítico del capítulo siguiente como las actualizaciones por grupos que se usan en el postentrenamiento de modelos de lenguaje emplean este estimador con otros niveles de referencia.

<!--en:b04bfb8d-->
Conservamos el lago sin deslizamientos, $\gamma = 0.95$ y la tabla de preferencias de la política softmax de la :numref:`sec_policygradient`. En el lago sin deslizamientos se aprecia el efecto de cada acción sobre el retorno. En el hielo resbaladizo, el éxito depende en gran medida del azar y el retorno aporta poca información sobre una acción concreta. Como vimos en la :numref:`sec_policygradient`, si partimos de una política uniforme, en el hielo resbaladizo necesitamos un lote unas nueve veces mayor para obtener la misma precisión. Usamos cuatro episodios por actualización, lo bastante pocos para que se aprecien las diferencias de varianza. En cada comparación de entrenamiento usamos veinte semillas, salvo para el mayor tamaño de paso, con el que usamos cien. Truncamos los episodios al cabo de 200 pasos. Solo una política atrapada en un bucle llega tan lejos y su valor es cercano a cero. Por eso, el truncamiento apenas afecta a los pesos. Sin ese límite, los tamaños de paso grandes que usamos más adelante producen episodios de miles de pasos.

<!--en:61f302bc-->
## La identidad de media cero

<!--en:7ac04572-->
Todos los métodos de esta sección cambian el peso de un score y deben conservar la media del estimador. Lo garantiza una identidad que ya usamos en la demostración del teorema del gradiente de política (:numref:`sec_policygradient`). Aquí la enunciamos para cualquier política diferenciable.

<!--en:e462f16d-->
### El lema de media cero

<!--en:28bca877-->
En la tabla de preferencias de la política softmax, el score de la acción $a$ en el estado $s$ tiene un único bloque distinto de cero, el correspondiente a las preferencias del estado $s$:

<!--en:c3f18593-->
Si promediamos el indicador sobre las acciones que la propia política elige en $s$, obtenemos $\pi_\theta(a' \mid s)$, que cancela el segundo término. Esta cancelación se cumple para cualquier política diferenciable.

<!--en:9e9cc77a-->
**Lema.** Para todo estado $s$, $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

<!--en:be95708e-->
**Demostración.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

<!--en:74eaf309-->
En otras palabras, en cualquier estado el score de la acción muestreada tiene media cero. La masa de probabilidad que gana una acción la pierden las demás.

<!--en:384e71b5-->
### La identidad condicional

<!--en:8ce32343-->
Del lema se obtiene un resultado algo más fuerte. Supongamos que $c$ es cualquier cantidad que ya está determinada cuando el agente llega al estado $s_t$. Puede ser una recompensa recibida antes en la trayectoria, una constante o una función del propio $s_t$. Al condicionar respecto al prefijo de la trayectoria $(s_0, a_0, r_0, \ldots, s_t)$, el valor de $c$ queda fijo, mientras que la acción $a_t$ sigue siendo aleatoria. Como la política solo consulta $s_t$, podemos aplicar el lema a la esperanza interna:

<!--en:4d785fac-->
Por tanto, el producto de cualquier score del estimador REINFORCE por una cantidad de este tipo tiene media cero. Podemos restar esa cantidad del peso del score sin alterar la media del estimador. La condición se refiere al prefijo. La identidad no se aplica a una cantidad que dependa de $a_t$ o de lo que ocurra después de esa acción.

<!--en:ef33d8d7-->
## Recompensa futura acumulada, niveles de referencia y variables de control

<!--en:659ba126-->
La identidad permite modificar de dos maneras el peso del paso $t$. Podemos eliminar los términos que ya estaban determinados antes de elegir $a_t$ o restar una cantidad que ya estaba determinada antes de elegir $a_t$. Ninguna de las dos operaciones cambia la media. Otra cuestión es si alguna de ellas reduce la varianza.

<!--en:331c31a1-->
### Recompensa futura acumulada y causalidad

<!--en:7413758e-->
En el estimador REINFORCE, multiplicamos el score del paso $t$ por el retorno $R(\tau_i)$ de toda la trayectoria. Este retorno incluye las recompensas obtenidas antes de muestrear la acción $a_t^i$. El prefijo de la trayectoria ya determina esas recompensas. Por la identidad condicional, su producto con el score del paso $t$ tiene media cero. Al eliminarlas, obtenemos

<!--en:3e798be9-->
Por *causalidad*, una acción solo puede influir en el futuro. La suma interna es igual a $\gamma^t \hat{G}_t$, donde

<!--en:60db3d61-->
es la *recompensa futura acumulada* (en inglés, reward-to-go) a partir del paso $t$, es decir, el retorno descontado del resto del episodio. El estimador original multiplica una suma de $T$ scores por un retorno que a su vez es una suma sobre $T$ pasos. Por eso, cuando hay una recompensa en cada paso, la varianza crece rápidamente con la longitud del episodio. Eliminar las recompensas anteriores acorta la suma que multiplica a cada score. Sin embargo, eliminar un término de media cero no garantiza que la varianza disminuya, porque ese término puede estar correlacionado con los que quedan. Las mediciones que veremos más adelante muestran ambos resultados.

<!--en:633fae28-->
Las implementaciones, incluida la nuestra, también omiten el factor $\gamma^t$ y ponderan el score del paso $t$ solo por $\hat{G}_t$:

<!--en:fe1073e8-->
La identidad no justifica omitir $\gamma^t$. Al omitirlo, damos el mismo peso a una visita tardía a un estado que a una temprana. Por tanto, para $\gamma < 1$, la dirección de la media de la :eqref:`eq_rtg` se desvía de la de $\nabla_\theta J$. :citet:`Thomas.2014` identificó este sesgo en los algoritmos actor-crítico. :citet:`Nota.Thomas.2020` demostraron que la actualización no es el gradiente de ninguna función objetivo. Para la política que estudiaremos más adelante, la desviación es de unos ocho grados (un coseno de $0.991$) y la norma de la media es aproximadamente $1.4$ veces la del gradiente (ejercicio :exref:`ex_baselines-reward-to-go-taken-apart`). Mantenemos esta convención, que también siguen los métodos basados en este estimador, y evaluamos ambas versiones.

<!--en:f78f8c78-->
Calculamos la recompensa futura acumulada de cada paso en un solo recorrido hacia atrás por episodio mediante la recurrencia $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$. Partimos de cero después del último paso. `backward_scan` evalúa esta recurrencia para cualquier vector y cualquier factor (en secciones posteriores recorreremos otras cantidades con otros factores). Lo hace para cada episodio que devuelve `Batch.episodes` de la :numref:`sec_policygradient`. La función `reward_to_go` aplica la recurrencia a las recompensas con el factor $\gamma$:

<!--en:f1e0afa7-->
### Niveles de referencia

<!--en:7c5f1810-->
La segunda operación es la resta. Podemos restar de la recompensa futura acumulada cualquier cantidad $b$ que ya esté determinada por el prefijo de la trayectoria hasta $s_t$, ya sea una constante o una función $b(s_t)$ del estado actual:

<!--en:aac9fe65-->
Llamamos *nivel de referencia* a una cantidad $b$ con esta propiedad. El término que se resta es el producto de $b(s_t)$ por el score. Por la identidad condicional, este producto tiene media cero, de modo que la :eqref:`eq_pg_baseline` y la :eqref:`eq_rtg` tienen la misma media.

<!--en:0e435392-->
En el lago, la recompensa futura acumulada nunca es negativa. Por eso, sin un nivel de referencia, ninguna acción muestreada recibe un peso negativo que la penalice. Al restar un valor cercano a la recompensa futura acumulada habitual, asignamos pesos positivos a las continuaciones que dieron un resultado mejor de lo habitual y pesos negativos a las que dieron un resultado peor. Si la media se mantiene, ¿cómo puede cambiar el aprendizaje? A través de la varianza, que calcularemos en la siguiente subsección. ¿Y por qué no restamos una estimación de $Q(s_t, a_t)$, el mejor predictor del peso? Porque depende de $a_t$, de modo que la identidad deja de aplicarse y la media cambia (ejercicio :exref:`ex_baselines-admissible`).

<!--en:50a04b06-->
### Variables de control

<!--en:f39b095f-->
Restar un nivel de referencia es un caso particular de un método general de estimación de Monte Carlo. Supongamos que queremos estimar $\mathbb{E}[X]$ y que cada muestra contiene además una cantidad $Y$ correlacionada con la primera variable. Conocemos la esperanza de esta segunda cantidad. Para cualquier escalar $c$, definimos

<!--en:2c3d53da-->
Como $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, el estimador $X_c$ tiene la misma esperanza que $X$ para todo $c$. Su varianza es

<!--en:b6bae1d5-->
una función cuadrática de $c$ que alcanza su mínimo en

<!--en:d5203bfa-->
Al sustituir $c^*$ en la expresión anterior, la varianza queda en $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$, donde $\mathrm{corr}$ es la correlación entre $X$ e $Y$. Una correlación fuerte permite reducir mucho la varianza. Con $\mathrm{corr}=0.9$, la varianza cae a cerca de la quinta parte de su valor original, mientras que con $\mathrm{corr}=0$ se mantiene igual. La cantidad $Y$ se llama *variable de control* para $X$.

<!--en:60c07ccb-->
Para el gradiente de política, tomemos $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ e $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. Por el lema, $\mathbb{E}[Y\mid s_t]=0$. Al elegir $c=b(s_t)$, recuperamos la :eqref:`eq_pg_baseline`. El nivel de referencia actúa así como coeficiente de una variable de control construida a partir del score. El coeficiente óptimo es $c^*$ y se calcula por separado para cada estado. Si el score es un vector, los productos se sustituyen por productos internos y se obtiene el nivel de referencia óptimo $b^*$ del ejercicio :exref:`ex_baselines-optimal-constant-baseline`. :citet:`Greensmith.Bartlett.Baxter.2004` desarrollan este análisis para el gradiente de política.

<!--en:31c62bf6-->
El caso más sencillo muestra la magnitud del efecto. Consideremos el problema de un solo paso de la :numref:`fig_rl_score_ascent`. Se extrae una acción $a$ de la distribución normal $\mathcal{N}(a; \mu, 1)$ con $\mu = 0$ y se obtiene la recompensa $R(a)=0.4+2e^{-(a-2)^2/2}$. La recompensa esperada es $J = \mathbb{E}[R] = 0.92$, el score respecto a $\mu$ es $a - \mu = a$ y el gradiente exacto es $\mathrm{d}J/\mathrm{d}\mu = 0.52$. La estimación con una sola muestra, $R(a)\,a$, tiene por media ese gradiente y por desviación estándar $1.34$, más de dos veces y media la cantidad que estima. Al restar la recompensa media, obtenemos $(R(a) - 0.92)\,a$ y la desviación estándar baja a $0.69$. La constante óptima es $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$. Supera la recompensa media porque las acciones alejadas de cero tienen scores de gran magnitud y, en este caso, recompensas altas. Con esta constante queda una fracción $1-\mathrm{corr}^2 = 0.23$ de la varianza que se obtiene sin nivel de referencia (:numref:`fig_rl_variance_reduction`).

<!--en:95b9a87d-->
![Dos formas de reducir el ruido del estimador con la función score. (a) En un episodio de varios pasos, el producto de cada recompensa anterior a una acción por el score de esa acción tiene esperanza cero. Por eso, solo queda la recompensa futura acumulada $\hat G_3$. (b) En el problema de un solo paso de la :numref:`fig_rl_score_ascent`, restar la recompensa media reduce de $1.34$ a $0.69$ la desviación estándar de la estimación con una sola muestra. Cada histograma se recorta en sus percentiles 1 y 95. (c) La varianza en función de un nivel de referencia constante $b$ describe una parábola con mínimo en $b^* = 1.18$. Allí queda una fracción $0.23$ de la varianza correspondiente a $b = 0$.](../img/mdl-rl-variance-reduction.svg)

<!--en:5d30aca9-->
### La ventaja y el nivel de referencia aprendido

<!--en:eb3c70c4-->
En el lago, una sola constante no se ajusta a todos los estados. La esperanza de la recompensa futura acumulada es mucho mayor en una casilla contigua a la meta que en la casilla inicial. El valor del estado es una elección natural para un nivel de referencia que dependa del estado. Como vimos en la :numref:`sec_valueiter`, $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$ es la media de los valores de las acciones ponderada por sus probabilidades bajo la política. La *ventaja* (en inglés, advantage) de una acción mide en cuánto supera su valor esa media,

<!--en:eb12b62b-->
La media de la ventaja es cero por la relación anterior. Una ventaja positiva indica que el valor de la acción supera la media de la política en $s$. Como $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, el peso $\hat G_t - V^{\pi_\theta}(s_t)$ es una muestra de la ventaja de la acción elegida. En promedio, la actualización favorece las acciones cuyo valor supera la media en ese estado y penaliza las que quedan por debajo.

<!--en:1b488bcc-->
Desconocemos $V^{\pi_\theta}$, pero podemos estimarlo con los mismos lotes. Mantenemos una tabla $\hat{V}(s)$ y, después de cada lote, acercamos el elemento de la tabla que corresponde a cada estado visitado a la recompensa futura acumulada que observamos allí,

<!--en:5d2afa11-->
con un tamaño de paso $\eta_V$. Así funciona REINFORCE con un nivel de referencia :cite:`Williams.1992`. Ajustamos la tabla por regresión a los retornos de Monte Carlo, es decir, a los valores de la recompensa futura acumulada en episodios completos. Si construimos los valores objetivo con las predicciones de $\hat{V}$ para el paso siguiente, obtenemos los métodos actor-crítico del :numref:`chap_deep_rl`. Cuando los valores objetivo prescinden por completo de esas predicciones, la estimación de ventaja se reduce a $\hat{G}_t - \hat{V}(s_t)$.

<!--en:381d306c-->
## Centrado, cambio de escala y normalización

<!--en:33986c4a-->
En la práctica, es habitual estandarizar los pesos de cada lote o comparar entre sí las muestras de un grupo. Además, toda implementación debe elegir un divisor para la suma de las contribuciones a la pérdida. Algunas de estas decisiones modifican el estimador y otras solo cambian su escala. Es fácil confundir ambos efectos. Para distinguirlos necesitamos una política fija cuyo gradiente exacto conozcamos.

<!--en:4cbf63b6-->
Reconstruimos la política de prueba `probe` exactamente como en la :numref:`sec_policygradient`, con `d2l.train_reinforce_tabular` y las mismas dieciséis actualizaciones de dieciséis episodios cada una. Su valor $J(\theta)=V^{\pi_\theta}(s_0)$ es el primer elemento de la solución del sistema lineal $V = r_\pi + \gamma P_\pi V$ de la :numref:`sec_valueiter`. En ese sistema, $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ y $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$. Con `probe.probs` obtenemos las probabilidades $\pi_\theta$ de la política de prueba. La función `mdp.policy_value(pi_np)` resuelve el sistema en NumPy y devuelve $V^{\pi_\theta}$, el nivel de referencia exacto para cada estado:

<!--en:5151054a-->
`exact_gradient` calcula el gradiente de la función objetivo `d2l.policy_objective` de la :numref:`sec_policygradient` en la tabla de preferencias de la política de prueba. La función objetivo expresa el mismo sistema con los arrays del framework. El cálculo del gradiente recibe la tabla de recompensas `r` como argumento. Así podremos usarlo más adelante con una recompensa modificada:

<!--en:568cf6bb-->
El valor que se muestra, $J(\theta) = 0.313$, frente al máximo posible de $\gamma^5 \approx 0.77$, es el de la política de prueba de la :numref:`sec_policygradient`. Usamos su gradiente exacto como referencia en todas las mediciones que siguen.

<!--en:81cb41df-->
### Centrado por lote frente a división por la desviación estándar

<!--en:4971e47a-->
Una variante habitual estandariza las recompensas futuras acumuladas de cada lote. Reunimos todos los valores $\hat{G}_t^i$ del lote, calculamos su media $\bar{R}$ y su desviación estándar $\sigma$, y usamos

<!--en:d9cb34ed-->
en lugar de $\hat{G}_t^i$, donde la constante $10^{-8}$ evita la división por cero. Al restar $\bar{R}$ como nivel de referencia, cambiamos los pesos relativos de las muestras y podemos cambiar la dirección de la estimación. Como $\bar{R}$ se calcula con el mismo lote, depende ligeramente de las acciones muestreadas. En la siguiente subsección calculamos el sesgo resultante cuando se asigna un peso por trayectoria. En el ejercicio :exref:`ex_baselines-batch-centering` se calcula ese sesgo para los pesos por paso que usamos aquí.

<!--en:cdc80d56-->
Dividir por $\sigma + 10^{-8}$ equivale a multiplicar toda la estimación del lote por un mismo número positivo. Dentro de cada lote, esta operación ajusta el tamaño de paso a la dispersión de las recompensas sin introducir un nivel de referencia. De un lote a otro, el factor varía al azar y está correlacionado con los datos del lote. Esto puede cambiar la dirección de la actualización esperada. El ejercicio :exref:`ex_baselines-sigma-objective` analiza un efecto relacionado que aparece cuando $\sigma$ varía de un prompt a otro. En el lago, $0\leq\hat{G}_t\leq1$ implica $\sigma\leq1/2$. Si se desprecia la constante que evita la división por cero, con un tamaño de paso fijo la normalización da pasos de al menos el doble de longitud que el centrado. En las mediciones que siguen, los pasos son aproximadamente tres veces más largos. La función `standardize` implementa la :eqref:`eq_pg_normalized`:

<!--en:4e24b8a9-->
### Nivel de referencia con exclusión de la propia trayectoria

<!--en:2aab77ce-->
La media del lote incluye la muestra a la que se resta esa media. El centrado con exclusión de la propia trayectoria (en inglés, leave-one-out centering) elimina esta dependencia. Para cada trayectoria, el nivel de referencia es la media de los retornos de las *demás* trayectorias,

<!--en:6c517835-->
Las trayectorias se muestrean de forma independiente. Por tanto, $b_i$ es independiente de la trayectoria $i$ y la identidad condicional de media cero se aplica sin corrección. El estimador es insesgado para cualquier lote de al menos dos trayectorias. Sus pesos son los del centrado respecto a $\bar{R}$ multiplicados por un factor de escala,

<!--en:ae166cad-->
de modo que el centrado por lote con un peso por trayectoria multiplica la media del estimador por $(n-1)/n$, factor que vale un medio cuando $n = 2$. Comprobamos ambas afirmaciones en un problema lo bastante pequeño como para enumerar todos los casos. Se visitan dos estados en orden, hay dos acciones posibles en cada uno y las recompensas se obtienen de una tabla. La función `leave_one_out` calcula los pesos $R_i - b_i$ de un lote:

<!--en:122a056d-->
La siguiente celda calcula el gradiente exacto `g` a partir de las cuatro trayectorias posibles. También calcula la media exacta de cada estimador sobre los dieciséis lotes ordenados de dos trayectorias:

<!--en:6f85c8c0-->
Ambas identidades se cumplen con precisión de máquina. :citet:`Kool.Hoof.Welling.2019` propusieron el nivel de referencia con exclusión de la propia trayectoria para REINFORCE con varias muestras por entrada. Con el nombre de RLOO, este método se utiliza en el postentrenamiento de modelos de lenguaje :cite:`Ahmadian.Cremer.Galle.ea.2024`. Se muestrean $n$ respuestas a un prompt y se pondera cada respuesta por la diferencia entre su recompensa y la recompensa media de las otras $n-1$.

<!--en:2adc7917-->
### El grupo como lote

<!--en:33ec5a6e-->
En el lago, todos los episodios empiezan en la misma casilla, así que la media del lote sirve para todos. En la tarea del verificador de la :numref:`sec_mdp` hay cuatro prompts de aritmética, nueve respuestas candidatas comunes a todos ellos y un verificador que asigna una recompensa de uno a la respuesta correcta. La política de referencia acierta con probabilidad $0.062$. La probabilidad máxima de acierto es $0.5$, porque dos de los prompts carecen de respuesta correcta entre las candidatas. Cada prompt constituye un estado inicial con su propia tasa de éxito, por lo que requiere su propio nivel de referencia. La función `verifier_step` de la :numref:`sec_policygradient` muestrea $K$ respuestas a cada prompt y pondera el score $\mathbf{e}_y - \pi(\cdot \mid x)$ de cada respuesta $y$ con una función de las $K$ recompensas. Las $K$ respuestas a un mismo prompt forman el *grupo* que proporciona el nivel de referencia.

<!--en:248bd1dc-->
Con recompensas de cero y uno, el centrado respecto a la media del grupo tiene una forma sencilla. Si $k$ de las $K$ respuestas son correctas, la media del grupo es $k/K$. Por tanto, una respuesta correcta recibe el peso $1 - k/K$ y una incorrecta, el peso $-k/K$. Sin el nivel de referencia, una respuesta incorrecta tenía peso cero. Con el centrado por grupo, cuanto mayor es la proporción de aciertos en ese prompt, más negativo es el peso de cada respuesta incorrecta. Al dividir por la desviación estándar del grupo $\sqrt{\hat p(1 - \hat p)}$, con $\hat p = k/K$, los dos pesos pasan a ser

<!--en:c8732a52-->
Con $K = 16$ y dos aciertos, cada respuesta correcta recibe un peso de aproximadamente $+2.65$ y cada incorrecta, de aproximadamente $-0.38$. Así, un acierto poco frecuente en un prompt difícil recibe un peso positivo grande. Si todas las respuestas de un grupo son correctas o todas son incorrectas, las puntuaciones coinciden y cada respuesta recibe peso cero. En la :numref:`sec_exploration` medimos con qué frecuencia ocurre esto.

<!--en:ef73bc8a-->
El peso estandarizado de la respuesta $j$ dentro de su grupo es

<!--en:146bad4f-->
donde $\bar{R}$ y $\sigma$ son la media y la desviación estándar de las $K$ recompensas del grupo. Esta es la versión por trayectoria de la :eqref:`eq_pg_normalized`, con el prompt como estado inicial y el grupo como lote. Se estandariza una recompensa por respuesta en vez de una recompensa futura acumulada por paso. Este es el peso que usa Group Relative Policy Optimization (GRPO) :cite:`Shao.Wang.Zhu.ea.2024`. La función `group_step` llama a `verifier_step` con `standardize` como función de ponderación:

<!--en:cfff1b19-->
La media del grupo incluye la recompensa de la propia respuesta. El cálculo de la subsección sobre exclusión de la propia trayectoria muestra que la esperanza de la actualización con centrado por grupo es $(K-1)/K$ veces el gradiente. Lo comprobamos de forma exacta para grupos de dos, sin dividir por $\sigma$. La celda calcula el score de cada respuesta (`Sv`) y el gradiente exacto de la probabilidad de acierto para cada prompt mediante la suma de nueve términos $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ (`gv`). También calcula la media exacta de la actualización centrada sobre todos los pares ordenados de respuestas (`u`):

<!--en:f134a051-->
¿Cuánto influye el sesgo? Con $K=1$, el factor es cero. La media del grupo coincide con la recompensa de la propia respuesta, todos los pesos son cero y la política nunca cambia, aunque su gradiente sea distinto de cero. Para $K \geq 2$, el factor solo acorta el paso. En el barrido de valores fijamos el presupuesto en $6{,}400$ respuestas evaluadas por prompt. Por eso, con grupos más pequeños se dan más pasos ($3{,}200$ con $K = 2$ y $200$ con $K = 32$):

<!--en:617dbd61-->
Con $K=1$, la política conserva la puntuación de referencia de $0.062$, tal como predijimos. Para todos los valores probados con $K\geq2$, la política alcanza el máximo de $0.5$ con el mismo presupuesto en cada una de las diez semillas. El grupo permite comparar las respuestas a cada prompt, una función que también podría cumplir una tabla de valores aprendida. Dividir por la desviación estándar $\sigma$ de cada prompt también cambia qué prompts favorece la actualización. Ese efecto se analiza en el ejercicio :exref:`ex_baselines-sigma-objective`.

<!--en:b9ec0747-->
### El divisor de la pérdida

<!--en:627987d4-->
La suma doble de la :eqref:`eq_rtg` recorre los episodios y sus pasos, y al implementarla hay que elegir un divisor. Al dividir por el número de episodios $n$, obtenemos esa ecuación. Dividir por el número total de pasos multiplica la estimación de cada lote por el inverso de la longitud media de sus episodios. Esa longitud cambia a medida que mejora la política. Dividir la contribución de cada episodio por su propia longitud cambia los pesos relativos de los episodios y puede alterar la dirección de la estimación. Una constante fija solo cambia la escala. Calculamos las cuatro variantes con un mismo lote de cuatro episodios de distintas longitudes. La función `agg` suma los scores del lote `b` bajo la política `pi` mediante `d2l.tabular_score` de la :numref:`sec_policygradient`. El peso de cada score es el producto de la recompensa futura acumulada por un factor `scale` que corresponde a ese paso:

<!--en:fe4b6958-->
Tres de los cuatro gradientes son paralelos, aunque sus normas difieren en un orden de magnitud. El gradiente que se obtiene al dividir cada episodio por su propia longitud apunta en otra dirección. La función `policy_step` de la :numref:`sec_imitation` divide por el número total de pasos. Por eso, en el bucle de entrenamiento que veremos más adelante cambiamos la escala de los pesos para obtener el mismo resultado que al dividir por el número de episodios. En el entrenamiento de modelos de lenguaje se plantea la misma elección, con las respuestas como episodios y los tokens como pasos. GRPO divide la contribución de cada respuesta por su propia longitud y DAPO divide por el número total de tokens :cite:`Yu.Zhang.Zhu.ea.2025`. Dr. GRPO divide por una constante, la única opción que cambia la escala de todos los lotes por el mismo factor :cite:`Liu.Chen.Li.ea.2025`.

<!--en:9a39e3c4-->
## Comparación de cinco estimadores

<!--en:c9bad0fa-->
Ya tenemos cinco formas de ponderar el score en el paso $t$. ¿Cuáles reducen la varianza y en qué medida? Lo examinamos primero con una política fija, cuyo gradiente exacto conocemos, y después durante el entrenamiento.

<!--en:192ed29b-->
### Estimadores con una política fija

<!--en:c4f6a8b2-->
Las cinco ponderaciones son las siguientes:

<!--en:001b7aaf-->
1. **Retorno de la trayectoria** $R(\tau)$, que da el estimador insesgado de REINFORCE que vimos al principio de esta sección.

<!--en:9e6eb192-->
2. **Recompensa futura acumulada** $\hat{G}_t$, como en la :eqref:`eq_rtg`, pero sin el factor $\gamma^t$.

<!--en:08296160-->
3. Recompensa futura acumulada **centrada** $\hat{G}_t - \bar{R}$, donde $\bar{R}$ es la media de la recompensa futura acumulada sobre todos los pasos del lote.

<!--en:f8ae4c0d-->
4. Recompensa futura acumulada **normalizada** según la :eqref:`eq_pg_normalized`.

<!--en:f77174ec-->
5. **Nivel de referencia basado en el valor**. El peso es $\hat{G}_t - V(s_t)$. Con la política fija usamos el valor exacto $V^{\pi_\theta}$, ya que aquí podemos resolver el sistema lineal. Durante el entrenamiento usamos la tabla aprendida $\hat{V}$ de la :eqref:`eq_value_baseline`.

<!--en:fd2fd487-->
En una sexta fila, la **causal**, ponderamos el score del paso $t$ por $\gamma^t \hat{G}_t$. Así obtenemos el estimador insesgado que dedujimos mediante el argumento de causalidad. Esta fila permite distinguir el efecto de omitir las recompensas pasadas del efecto de omitir $\gamma^t$.

<!--en:e2aef09a-->
Mantenemos fija la política de prueba, extraemos $2{,}000$ lotes de cuatro episodios y aplicamos cada estimador a cada lote. La función `estimate` suma los scores ponderados del lote con `d2l.tabular_score` y divide la suma por el número de episodios, como en la :eqref:`eq_rtg`. La función `discounted` multiplica cada recompensa futura acumulada por $\gamma^t$, con $t$ contado desde el inicio del episodio. El diccionario `weightings` asocia cada nombre con una función que recibe el lote, sus recompensas futuras acumuladas y una tabla de valores (`per_step` repite el retorno de cada episodio en todos sus pasos). La función `stats` calcula las tres columnas que se muestran. Las columnas `|mean|/|grad J|` y `cos` indican la escala y la dirección de la media del estimador. La primera da el cociente entre la norma de la media de las realizaciones aleatorias y la norma de $\nabla_\theta J$. La segunda da el coseno del ángulo entre ambos vectores. La columna `noise` muestra la varianza relativa, que se obtiene al dividir la traza de la matriz de covarianza de las realizaciones por el cuadrado de la norma de su media. Los pesos normalizados se obtienen al dividir los pesos centrados por $\sigma$. Usar la propia media de cada estimador hace que la medida de ruido sea insensible a ese cambio de escala.

<!--en:0b15246c-->
En el lago solo se obtiene una recompensa al llegar a la meta, así que no hay recompensas pasadas que omitir. Para ver el efecto de la causalidad, repetimos la medición en la celda con un costo de $0.1$ por cada movimiento desde una casilla no terminal. Todos los pasos registrados parten de una casilla de ese tipo. Por tanto, basta con restar $0.1$ a cada recompensa del lote para obtener los mismos episodios con la nueva función de recompensa. El MDP `costly` conserva el núcleo de transición e incorpora el costo en la recompensa. Con él calculamos el gradiente exacto y $V^\pi$:

<!--en:bfb65ef8-->
En el lago, las filas del retorno y del estimador causal coinciden en cada realización aleatoria. Como la única recompensa llega al final de un episodio exitoso, $\gamma^t \hat{G}_t = \gamma^{T-1}$ coincide con el propio retorno en cada paso de ese episodio. El estimador de recompensa futura acumulada solo difiere de los dos anteriores porque omite $\gamma^t$. La norma de su media es aproximadamente $1.4$ veces la de los otros dos y su coseno es ligeramente menor. Al promediar un estimador insesgado sobre $2{,}000$ realizaciones aleatorias, se obtiene un coseno cercano a $0.997$, así que esa columna refleja sobre todo ese cambio de dirección. El orden de la columna de ruido se mantiene al repetir el muestreo con otras semillas. El nivel de referencia basado en el valor produce el menor ruido. Le siguen el centrado y la normalización, con el mismo nivel de ruido, y los estimadores más ruidosos son los de retorno y de recompensa futura acumulada. El centrado elimina cerca del 40 % del ruido de la recompensa futura acumulada y el nivel de referencia basado en el valor elimina aproximadamente la mitad. El centrado también reduce la norma de la media a unas 0.8 veces la del estimador de recompensa futura acumulada, cerca del factor $(n-1)/n = 3/4$ del centrado por trayectoria. Dividir por $\sigma$ multiplica aproximadamente por tres la norma de la media y mantiene el ruido relativo al nivel del centrado, como cabe esperar de un cambio en el tamaño de paso.

<!--en:9ce86b21-->
Con este costo por movimiento, omitir las recompensas pasadas reduce el ruido del estimador de retorno a cerca de un tercio de su valor. No siempre ocurre así. Los términos que omitimos tienen media cero, pero están correlacionados con los demás, y $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ puede ser menor que $\textrm{Var}(X)$. Con un costo de $0.01$ por movimiento, omitirlos aumenta el ruido en aproximadamente una sexta parte (ejercicio :exref:`ex_baselines-reward-to-go-taken-apart`). El orden de las demás filas también depende de la política. Con la política uniforme, el centrado no reduce el ruido (ejercicio :exref:`ex_baselines-variance-ordering`).

<!--en:6359d511-->
### Tamaño de paso y varianza durante el entrenamiento

<!--en:be00a4c2-->
Durante el entrenamiento se acumulan los efectos de muchos pasos, por lo que también importa el tamaño de paso. Las variantes que comparamos a continuación usan las mismas semillas y solo difieren en el peso que recibe `policy_step`. Todas actualizan la política mediante descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) en su forma básica, con tamaño de paso $\eta$. Usamos este método porque Adam cambia la escala de cada coordenada y compensaría en parte las diferencias de escala que estudiamos. En cada ejecución actualizamos $\hat{V}$ según la :eqref:`eq_value_baseline`, aunque solo la variante con nivel de referencia basado en el valor usa esa estimación. La función `entropy` promedia la entropía $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$, en nats, sobre los estados de un lote. Así, cada estado cuenta tantas veces como lo visita el agente:

<!--en:91564d7a-->
`train` implementa REINFORCE con SGD básico, una de las funciones de ponderación de `weightings` y un tamaño de paso `eta`. Los demás argumentos son el entorno y los ajustes que fijamos al comienzo de la sección. `policy_step` promedia las contribuciones de los $N$ pasos del lote. Para la tabla de resultados con la política fija, promediamos las contribuciones de los $n$ episodios. Al multiplicar cada peso por $N/n$, convertimos la primera media en la segunda. Así, cada variante usa la misma convención de promedio que la tabla. Sin ese factor, el tamaño de paso efectivo sería $\eta\, n/N$ y aumentaría al acortarse los episodios. Si pasamos el MDP como argumento `exact`, `train` sustituye la tabla aprendida por el valor exacto $V^{\pi_\theta}$ de la política que está a punto de actualizar. Como hicimos con la política fija, volvemos a resolver el sistema antes de cada actualización. Llamamos a esta variante *nivel de referencia exacto*. En cada actualización registramos la tasa de éxito del lote, la longitud del paso en el espacio de parámetros y la entropía media en los estados visitados en el lote.

<!--en:a86b3202-->
`table` extrae una copia de la tabla de preferencias de la política. `d2l.plain_sgd` (:numref:`sec_utils`) sustituye el optimizador Adam de la política por SGD básico. `d2l.run_seeds` (:numref:`sec_utils`) llama a `train` una vez por semilla y apila los resultados:

<!--en:de5ef1c3-->
`train` procesa todas las semillas a la vez. Cada semilla tiene su propio generador de números aleatorios, su propio entorno y su propia tabla de valores. Durante la recogida de trayectorias, un bucle recorre las semillas porque en Python el entorno avanza un estado a la vez. JAX calcula la actualización en una sola operación. `sgd_step` ejecuta `policy_step` con SGD básico sobre una tabla de preferencias. `jax.vmap` aplica esa operación a lo largo del primer eje, que corresponde a las semillas. Así, una sola llamada compilada actualiza todas las tablas. Con cada semilla se obtienen los mismos números aleatorios que en una ejecución con esa sola semilla:

<!--en:e3b70bbe-->
Con estas funciones auxiliares, `train` ejecuta el bucle de REINFORCE con SGD básico durante `num_updates` lotes. Cada peso por paso que devuelve `weighting(batch, G, V)` se multiplica por `len(batch) / batch_episodes`. Se actualiza la tabla de valores `V` mediante la :eqref:`eq_value_baseline` (o se calcula $V^\pi$ de forma exacta si se proporciona `exact`). En cada lote se registran el retorno medio, la norma del paso en el espacio de parámetros y la entropía de la política:

<!--en:e477fe1e-->
Las ponderaciones tienen escalas distintas, por lo que un mismo $\eta$ produce pasos de distinta longitud. La longitud del paso por sí sola ya influye en la velocidad de aprendizaje. Igualar la longitud media del paso no elimina este efecto. El ruido contribuye a la longitud de cada paso. En las variantes con nivel de referencia, los pasos se acortan cuando la política empieza a tener éxito. Sin un nivel de referencia, sigue aumentando la probabilidad de las acciones que la política ya elige. Por tanto, incluso si igualamos la longitud media, las variantes dan pasos de distinta longitud mientras aprenden. Para aislar el efecto del ruido, comparamos variantes con la misma actualización esperada. Antes de muestrear el lote ya están determinados tanto el valor exacto $V^{\pi_\theta}$ como la estimación $\hat{V}$, que ajustamos solo con lotes anteriores. Por la identidad condicional, la recompensa futura acumulada, el nivel de referencia basado en el valor y el nivel de referencia exacto dan la misma actualización esperada para cada $\theta$. Con un mismo $\eta$, solo difieren en el ruido. Ejecutamos las seis variantes con $\eta = 2$ (`shared`) y repetimos estas tres con $\eta = 16$ y `num_seeds_large` semillas (`large`). `setup` reúne los ajustes comunes a todas las ejecuciones. Para cada variante apilamos los resultados en un array de forma (semillas, actualizaciones, 3):

<!--en:c789bd0c-->
Con $\eta = 16$, representamos la tasa de éxito de las tres variantes que tienen la misma actualización esperada. Suavizamos las curvas con una ventana de diez actualizaciones. Cada banda abarca el intervalo intercuartílico de los resultados de las semillas en torno a su mediana:

<!--en:165ba123-->
`to90` localiza la primera actualización en la que la tasa de éxito de las últimas diez actualizaciones alcanza el 90 %. La tolerancia compensa el error de redondeo al representar nueve décimos. Para ambos tamaños de paso, la celda muestra la mediana del número de actualizaciones entre semillas y los resultados de la semilla más rápida y la más lenta. También muestra cuántas ejecuciones se quedan por debajo del 90 % durante las 150 actualizaciones y la longitud media de los pasos anteriores al momento en que una ejecución alcanza el 90 %:

<!--en:06a92d0c-->
Cuando todas las variantes comparten el tamaño de paso, la longitud de los pasos explica el orden observado. La normalización necesita el menor número de actualizaciones, unas 30 frente a un intervalo de 50 a 70 para las demás variantes. Antes de alcanzar el 90 % de éxito, la longitud de sus pasos es aproximadamente el triple de la del centrado y supera en más de la mitad la de la recompensa futura acumulada. El centrado aprende casi a la misma velocidad que el estimador que usa el retorno bruto. Como acorta los pasos, aprende más despacio que la variante que usa la recompensa futura acumulada sin centrar. Con este tamaño de paso no se distinguen las tres variantes con la misma actualización esperada. Cada una necesita unas 50 actualizaciones.

<!--en:3c7d0e5d-->
Con $\eta = 16$ aparecen diferencias entre las tres variantes. Todas aprenden más rápido que con $\eta = 2$, pero la que más mejora es la del nivel de referencia exacto. Su mediana baja de 50 a unas 20 actualizaciones, y la de la recompensa futura acumulada, de 51 a unas 35. La mayor diferencia se observa en los fallos. Con la recompensa futura acumulada, aproximadamente una de cada siete ejecuciones nunca alcanza el 90 % de éxito. Con el nivel de referencia exacto, todas lo alcanzan. Casi todas las ejecuciones que fallan se han estancado. Una serie de pasos largos en direcciones afectadas por el ruido hizo que la política se volviera casi determinista en un camino que se repite hasta el límite de tiempo o termina en un agujero. A partir de ahí, cada episodio tiene retorno cero, todos los pesos son cero y la política deja de cambiar. La tabla aprendida da un resultado intermedio (una mediana de 26 actualizaciones y una ejecución de cada veinte que nunca alcanza el 90 %), porque con este tamaño de paso la política cambia más rápido de lo que $\hat{V}$ puede adaptarse. La columna de longitud del paso muestra que la mejora no se explica por pasos más largos. Antes de alcanzar el 90 %, los pasos del nivel de referencia exacto son, como máximo, cerca de una sexta parte más largos que los de la recompensa futura acumulada. Con pasos pequeños, el ruido se compensa al promediar muchos pasos, de modo que reducir la varianza no mejora el resultado. Una varianza menor permite usar pasos más largos (ejercicio :exref:`ex_baselines-step-size-confound-quantified`).

<!--en:01cfce7b-->
Con $\eta = 2$, en cada variante la semilla más lenta necesita entre dos y seis veces el número de actualizaciones de la más rápida. Con $\eta = 16$, las ejecuciones sin el nivel de referencia exacto muestran una dispersión aún mayor. Por eso, al elegir veinte semillas puede cambiar el orden de dos medianas cercanas. En otro experimento con 200 semillas por variante, elegimos veinte al azar en cada muestreo. Con $\eta = 2$, las medianas de la recompensa futura acumulada y del nivel de referencia exacto difieren en más de seis actualizaciones aproximadamente una de cada siete veces. Con $\eta = 16$, el nivel de referencia exacto tiene la mediana más baja en unos 49 de cada 50 muestreos. Aun así, basta con que cambie el curso de una sola ejecución con recompensa futura acumulada para desplazar la mediana de veinte semillas en más de quince actualizaciones. Por eso, con $\eta = 16$ usamos 100 semillas por variante. Presentamos las medianas y los intervalos entre el mínimo y el máximo, y comprobamos cada conclusión con más semillas antes de darla por válida :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`.

<!--en:0c01badf-->
¿Hasta qué punto se vuelve determinista la política en los estados que visita el agente?

<!--en:9674362e-->
Con $\eta = 16$, medimos la entropía media en los estados visitados en cada lote. En ambas variantes, la mediana baja de los $\ln 4 \approx 1.39$ nats de la política uniforme a menos de $0.1$ nats en las primeras 20 a 40 actualizaciones. La variante con recompensa futura acumulada suele llegar antes a ese nivel. En una ejecución estancada, la política es tan determinista como en una que tiene éxito. Su entropía se acerca a cero nats en el camino que repite. Una media sobre los dieciséis estados se mantendría por encima de $0.4$ nats, porque el agente nunca elige acciones en los cuatro agujeros ni en la meta. En esos estados la entropía sigue siendo $\ln 4$.

<!--en:724f49a6-->
Ya podemos decir qué pesos se pueden usar, cuánta varianza elimina cada uno y cómo distinguir la mejora que aporta un estimador de la que aporta un paso más largo. Todos los estimadores que vimos aquí consultaban tablas. La de preferencias tenía dieciséis filas y la de $\hat{V}$, dieciséis elementos. Cuatro números reales describen el estado de un carro que se mueve sobre un riel, y el carro nunca visita dos veces el mismo estado. En la :numref:`sec_deeprl` sustituiremos ambas tablas por redes.

<!--en:30ac03ff-->
## Resumen

<!--en:ca4c1c48-->
El score de una acción muestreada según la propia política tiene media cero. Su producto con cualquier cantidad determinada antes de elegir la acción también tiene media cero. Por eso podemos omitir las recompensas anteriores y restar un nivel de referencia sin cambiar el gradiente esperado. Un nivel de referencia es una variable de control. Al usar el valor de estado $V^\pi$ como nivel de referencia, el peso se convierte en una ventaja muestreada. Con la política fija que evaluamos, este nivel de referencia eliminó aproximadamente la mitad del ruido. Centrar el retorno de cada trayectoria respecto a la media del lote o del grupo multiplica el gradiente esperado por $(n-1)/n$. El centrado con exclusión de la propia trayectoria elimina ese factor. El centrado paso a paso reduce el gradiente esperado por un factor distinto. Dividir por la desviación estándar cambia el tamaño de paso efectivo. Con recompensas binarias, los pesos normalizados por grupo de GRPO penalizan las respuestas incorrectas. Un grupo de una sola respuesta no aporta señal de aprendizaje. Si todas las variantes usan el mismo tamaño de paso, se favorece la ponderación que produce los pasos más largos. El nivel de referencia basado en el valor exacto y la recompensa futura acumulada dan la misma actualización esperada. Al comparar ambas variantes con un tamaño de paso pequeño e igual para las dos, aprenden a la misma velocidad. Con un tamaño de paso grande, la variante con el nivel de referencia aprende más rápido y evita el estancamiento.

<!--en:2294243a-->
## Ejercicios

<!--en:112c73aa-->
1. **Niveles de referencia admisibles.** Si una cantidad ya está determinada cuando el agente se encuentra en $s_t$, la identidad condicional de media cero permite restarla de $\hat{G}_t$. Para cada una de las siguientes cantidades, decida si al restarla en la :eqref:`eq_pg_baseline` se conserva el gradiente esperado. Justifique cada respuesta con la condición anterior.

    1. El índice temporal $t$.
    1. La suma $r_0 + \cdots + r_{t-1}$ de las recompensas obtenidas antes del paso $t$.
    1. El número $T - t$ de pasos que quedan en el episodio.
    1. Una función del estado siguiente $s_{t+1}$.
    1. Una estimación del valor de acción $\hat{Q}(s_t, a_t)$.

   Para la última cantidad, tome $\hat{Q} = Q^{\pi_\theta}$ y calcule la contribución esperada del paso $t$ después de la resta. ¿Qué indica el resultado sobre los niveles de referencia que dependen de la acción?
   :exlabel:`ex_baselines-admissible`

<!--en:c1989873-->
1. **Nivel de referencia constante óptimo.** Fije un estado $s$ y escriba el score de la acción muestreada como $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$. Considere el estimador de un solo paso $(\hat{G} - b)\, \boldsymbol{\psi}$ con una constante $b$. Como su media no depende de $b$, medimos el ruido mediante la traza de la matriz de covarianza del estimador

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. Minimice la traza respecto a $b$ y demuestre que el minimizador es

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       Demuestre que cualquier otro valor de $b$ añade exactamente $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ a la traza. Demuestre también que $b^*$ es el coeficiente $c^*$ de la :eqref:`eq_control_variate` para $X = \hat{G}\, \boldsymbol{\psi}$ e $Y = \boldsymbol{\psi}$ si se sustituyen los productos por productos internos.
    1. En el problema de un solo paso de la :numref:`fig_rl_variance_reduction`, se muestrea la acción según $a \sim \mathcal{N}(\mu, 1)$ con $\mu = 0$, por lo que el score respecto a $\mu$ es $a$. Calcule $b^*$ para $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ y confirme el valor $b^* = 1.18$. El producto de la densidad normal estándar por $e^{-(a-2)^2/2}$ es proporcional a otra densidad normal. ¿Por qué $b^*$ es mayor que $\mathbb{E}[R] = 0.92$?
   :exlabel:`ex_baselines-optimal-constant-baseline`

<!--en:3da7fceb-->
1. [code] **Sesgo del centrado por lote.** ● En la :numref:`subsec_leave_one_out` dedujimos el factor $(n-1)/n$ por el que se multiplica el gradiente esperado al centrar el retorno de cada trayectoria respecto a la media del lote. Para ello usamos la identidad $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$ del centrado con exclusión de la propia trayectoria. Ese argumento solo se aplica cuando se asigna un peso por trayectoria.

    1. Deduzca el factor directamente, sin usar el nivel de referencia con exclusión de la propia trayectoria. Escriba la estimación centrada como $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$, donde $\mathbf{S}_i$ es la suma de los scores de los pasos de la trayectoria $i$ y $\bar{R}$ es el retorno medio del lote. Desarrolle $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ en sus $n$ términos y use la independencia de las trayectorias. ¿Cuáles de esos términos tienen esperanza distinta de cero?
    1. La variante centrada de `train`, en cambio, resta en cada paso la media de todos los valores de la recompensa futura acumulada del lote. Extienda la enumeración a esta ponderación. En cada trayectoria del problema de dos estados se cumple que $\hat{G}_0 = r_0 + r_1$ y $\hat{G}_1 = r_1$ porque la enumeración no aplica descuento. La fila $s$ de `S[i]` contiene el score del paso dado en el estado $s$. Calcule la esperanza de la estimación para $n \in \{2, 4, 8\}$ y compárela con `g` mediante el cociente de sus normas y el coseno del ángulo entre ambos vectores.
    1. Explique el resultado de la comparación. Para cada uno de los dos pasos, ¿qué términos de la media del lote tienen un producto de esperanza distinta de cero con el score de ese paso?
   :exlabel:`ex_baselines-batch-centering`

<!--en:9f9c3ceb-->
1. **La función objetivo normalizada por $\sigma$.** ● GRPO divide las recompensas centradas de cada grupo por su desviación estándar $\sigma$. :citet:`Liu.Chen.Li.ea.2025` analizan esta elección. Considere un prompt $x$ con recompensa binaria, $r = 1$ si la respuesta es correcta y $r = 0$ en caso contrario. La política actual responde correctamente a ese prompt con probabilidad $p_x$. Suponga que el grupo es tan grande que $\bar{R}$ y $\sigma$ coinciden con sus valores poblacionales $p_x$ y $\sqrt{p_x (1 - p_x)}$, respectivamente.

    1. Calcule $\sigma$ para $p_x = 0.5$ y para $p_x = 0.9$. ¿Cuál es el factor de amplificación que introduce la división en la actualización del segundo prompt respecto a la del primero?
    1. Sea $y$ la respuesta muestreada. Demuestre que

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Deduzca que la actualización normalizada por $\sigma$ sigue la dirección de ascenso de $\sum_x h(p_x)$ para una función $h$ que satisface $h'(p) = 1/\sqrt{p(1-p)}$. Halle $h$.
    1. Compare $h$ con la función objetivo $\sum_x p_x$ de la actualización sin normalizar. ¿Qué prompts ganan peso respecto a esa función objetivo? ¿Le convendría esa ponderación a quien entrena el modelo si, para la mayoría de los prompts del conjunto de entrenamiento, la política acierta casi siempre o casi nunca?
    1. Con un grupo finito de $K$ respuestas, un prompt no contribuye al gradiente si las $K$ recompensas coinciden. Calcule la probabilidad de este suceso para $p_x = 0.9$ y $K = 8$. Explique cómo ese suceso limita la amplificación de la contribución de los prompts con $\sigma$ pequeña.
   :exlabel:`ex_baselines-sigma-objective`

<!--en:078414eb-->
1. [code] **Orden de los estimadores por varianza según la política.** ● En la comparación con una política fija de la :numref:`subsec_five_estimators` usamos una sola política, `probe` tras dieciséis actualizaciones, para la que $J(\theta) = 0.313$. Repita la comparación con las políticas que se obtienen tras $k \in \{0, 8, 32, 64\}$ actualizaciones de la política de prueba. Cambie el número de iteraciones del bucle que entrena `probe` y vuelva a calcular `theta_probe`, `pi_np`, `g_exact` y `V_pi` antes de muestrear los $2{,}000$ lotes.

    1. Presente en una tabla el ruido de los cinco estimadores para cada valor de $k$. ¿Se mantiene en todas las políticas el orden que se observó tras dieciséis actualizaciones? ¿Con qué política deja el centrado de reducir el ruido y por qué?
    1. ¿Cómo se comportan los dos estimadores sin nivel de referencia a medida que $J(\theta)$ se acerca a su máximo $\gamma^5 \approx 0.77$? ¿Por qué?
    1. Para $k = 0$, cuente cuántos lotes no contienen ningún episodio exitoso y explique qué aporta un lote así a cada uno de los cinco estimadores.
   :exlabel:`ex_baselines-variance-ordering`

<!--en:c3fb6458-->
1. [code] **El tamaño de paso como factor de confusión.** ● Con el mismo tamaño de paso para todas las variantes, la variante normalizada de `train` alcanzó una tasa de éxito del 90 % con el menor número de actualizaciones. También dio los pasos más largos. En un lote con $\sigma > 0$, los pesos normalizados de la :eqref:`eq_pg_normalized` producen la misma actualización de SGD que los pesos centrados con un tamaño de paso de $\eta / (\sigma + 10^{-8})$.
    1. Registre $\sigma$ para cada lote de la variante normalizada. Represente la mediana de $1/(\sigma + 10^{-8})$ entre las ejecuciones con distintas semillas en función del índice de actualización. Omita los lotes sin episodios exitosos. ¿Cómo cambia este factor multiplicativo del tamaño de paso a medida que mejora la política? ¿Qué implica este cambio para un intento de igualar las dos variantes? Considere el caso en que, para la variante normalizada, se divide $\eta$ por la media de $1/(\sigma + 10^{-8})$ a lo largo de la ejecución.
    1. Repita la comparación entre la recompensa futura acumulada, el nivel de referencia basado en el valor y el nivel de referencia exacto con $\eta \in \{4, 8, 32\}$. Para cada variante, represente en función de $\eta$ la mediana del número de actualizaciones necesarias para alcanzar una tasa de éxito del 90 % y la fracción de ejecuciones que nunca la alcanzan. ¿Qué tamaño de paso da el mejor resultado en cada variante? Explique por qué el mejor tamaño de paso aumenta a medida que disminuye el ruido del estimador.
    1. Si se igualan las longitudes de los pasos, a una variante con más ruido le corresponde un valor menor de $\eta$. Elija para cada una de las cinco variantes de `shared` un tamaño de paso con el que la longitud media del paso durante las primeras 40 actualizaciones sea de aproximadamente $0.6$. Registre por separado la longitud media del paso antes y después de que cada ejecución alcance una tasa de éxito del 90 %. ¿Qué variantes dan pasos más largos mientras aprenden? ¿Por qué se siguen confundiendo los efectos de la varianza y del tamaño de paso al igualar las longitudes medias de los pasos?
   :exlabel:`ex_baselines-step-size-confound-quantified`

<!--en:6bc444ef-->
1. [code] **Nivel de referencia óptimo por estado.** ●● En el ejercicio :exref:`ex_baselines-optimal-constant-baseline` dedujimos el nivel de referencia constante que minimiza la varianza en un estado. Al aplicar el resultado a cada estado, obtenemos la función óptima de nivel de referencia de :citet:`Greensmith.Bartlett.Baxter.2004`. Esta función minimiza la varianza del término correspondiente a un solo paso. Deduzca esa función para la política softmax tabular y determine cuándo es óptima también para la estimación por episodio que calcula `estimate`.
    1. Demuestre a partir del score de la política softmax que

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       Use $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ para expresar el nivel de referencia óptimo $b^*(s)$ en función de $\pi_\theta(\cdot \mid s)$ y $Q^{\pi_\theta}(s, \cdot)$.
    1. La estimación de un episodio suma los scores ponderados de todos sus pasos. Demuestre que, en la parametrización tabular, los scores de dos pasos en estados distintos son ortogonales. Por tanto, el cuadrado de la norma de la estimación se descompone en un término por paso más los términos cruzados entre visitas al mismo estado. ¿Qué condición deben cumplir los episodios para que $b^*(s)$ minimice exactamente la traza de la matriz de covarianza de `estimate`? ¿La cumple FrozenLake?
    1. Calcule $b^*(s)$ para la política `probe`, con el valor de $Q^{\pi_\theta}$ que devuelve `mdp.backup(V_pi)`. Añada la ponderación `G - b_star[b.obs]` a `weightings` en la :numref:`subsec_five_estimators` mediante `lambda b, G, V: G - b_star[b.obs]`. Compare el ruido del estimador resultante con el del estimador que usa el nivel de referencia exacto. Haga la comparación para `probe` y para la política de prueba tras 64 actualizaciones.
    1. ¿En qué estados difiere más $b^*(s)$ de $V^{\pi_\theta}(s)$? Use los pesos $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ para explicar por qué, en un estado donde la política es casi determinista, $b^*(s)$ se acerca a los valores de acción de las acciones que rara vez se eligen. Relacione la diferencia entre los dos niveles de referencia con el exceso de varianza que obtuvo en el ejercicio :exref:`ex_baselines-optimal-constant-baseline`a.
   :exlabel:`ex_baselines-optimal-state-baseline`

<!--en:ad2110f7-->
1. [code] **Descomposición de la recompensa futura acumulada.** ● La ponderación por recompensa futura acumulada parte de la :eqref:`eq_rtg` e introduce dos cambios respecto al retorno de la trayectoria. Se omiten las recompensas que se obtienen antes de cada acción, como permite la identidad condicional. También se omite el factor $\gamma^t$, aunque la identidad no justifica este segundo cambio.
    1. Sea $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ el número esperado de visitas a $s$ en un episodio. Como en el ejercicio :exref:`ex_policy-gradient-discount-that-implementations-drop`a, la media del estimador de la :eqref:`eq_rtg` sin ese factor es $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$. En cambio, el gradiente de política pondera los estados por $\sum_t \gamma^t \Pr(s_t = s)$. ¿Para qué valor de $\gamma$ coinciden las dos expresiones?
    1. Para la política `probe`, calcule $\rho$ a partir del sistema $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ en las once casillas que no son agujeros ni la meta. Obtenga $Q^{\pi_\theta}$ de `mdp.backup(V_pi)` y calcule exactamente la media del estimador de la :eqref:`eq_rtg` sin ese factor. Determine el coseno del ángulo entre el vector medio y `g_exact`, así como el cociente entre su longitud y la de `g_exact`. Compare ambos resultados con la fila de la recompensa futura acumulada en la tabla de la política fija.
    1. Omitir las recompensas anteriores equivale a eliminar un término $Y$ de media cero de una estimación $X + Y$. Demuestre que $\textrm{Var}(X) < \textrm{Var}(X + Y)$ si y solo si $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$. Repita la comparación entre la fila del retorno y la del estimador causal con un costo de $0.01$ por movimiento en lugar de $0.1$, y también con la política de prueba tras 64 actualizaciones. ¿Omitir las recompensas anteriores reduce siempre el ruido? Explique cada caso a partir del signo de la covarianza entre las recompensas pasadas y la recompensa futura acumulada.
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

<!--en:ebf297c4-->
[Discusiones](https://d2l.discourse.group/t/36799)

<!--en:dffe2f88-->
Niveles de referencia y reducción de varianza<br>**identidad del score de media cero · recompensa futura acumulada · niveles de referencia como variables de control · ventaja y estimación aprendida de V · normalización por grupos en RLOO y GRPO**

<!--en:533ae521-->
::: {.slide title="Por qué ponderar por el retorno bruto genera demasiado ruido"}

<!--en:b0445376-->
[Motivación y modelo mental]{.kicker}

<!--en:745d5632-->
- **Pesos de todo o nada:** Los retornos no negativos $R(\tau) \in \{0, \gamma^{T-1}\}$ *refuerzan* incluso las acciones que causan bucles innecesarios en episodios exitosos. Los pasos que llevan a un agujero reciben un peso de $0$ y nunca se *penalizan*.

<!--en:e4bc493e-->
- **Solución con una variable de control:** Al restar $b(s_t)$, las acciones con un retorno superior al nivel de referencia reciben pesos positivos y las que quedan por debajo reciben pesos negativos. La esperanza $\mathbb{E}[\hat{u}]$ se conserva.

<!--en:97f9f7a7-->
::: {.slide title="Lema de media cero del score e identidad condicional del prefijo"}

<!--en:389cf276-->
[Por qué restar un nivel de referencia no introduce sesgo]{.kicker}

<!--en:d9be8a31-->
- **Identidad condicional del prefijo:** Para toda cantidad $c(s_{0:t}, a_{0:t-1})$ que queda determinada antes de muestrear $a_t$, se cumple $\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:5cff622d-->
- **Regla de admisibilidad:** Se puede restar cualquier cantidad determinada por el prefijo sin introducir sesgo. Restar una cantidad que depende de $a_t$ o de $s_{t+1}$ puede sesgar la esperanza.

<!--en:b704994c-->
::: {.slide title="Causalidad y recompensa futura acumulada"}

<!--en:644fd8f5-->
[Eliminación de recompensas pasadas con un recorrido hacia atrás]{.kicker}

<!--en:23971d1c-->
El producto del prefijo $\sum_{t'<t} \gamma^{t'} r_{t'}$ de $R(\tau)$ por el score del paso $t$ tiene esperanza cero. Al quitar ese prefijo, queda la **recompensa futura acumulada** multiplicada por el factor de descuento del paso actual:

<!--en:238141df-->
- **Convención práctica frente al peso exacto $\gamma^t\hat{G}_t$:** La mayoría de las implementaciones ponderan el paso $t$ con $\hat{G}_t$ en lugar de $\gamma^t\hat{G}_t$. Así, las visitas tardías pesan tanto como las tempranas. Con la política de prueba fija, la dirección de la media se desvía $\approx 8^\circ$.

<!--en:d58103e5-->
::: {.slide title="Niveles de referencia como variables de control estadísticas"}

<!--en:9dcf8809-->
[Minimización de la varianza del estimador]{.kicker}

<!--en:ee75705f-->
En la estimación de Monte Carlo de $\mathbb{E}[X]$, restar el término correlacionado de media cero $c\,(Y - \mathbb{E}[Y])$ conserva la media. La varianza resultante es una función cuadrática de $c$:

<!--en:0ded1da5-->
- **Coeficiente óptimo $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$:** Reduce la varianza a $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$ (aproximadamente $5\times$ menor cuando $\textrm{corr} = 0.9$).

<!--en:88f8c300-->
- **Aplicación al gradiente de política:** Al tomar $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ e $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, donde $\mathbb{E}[Y \mid s_t] = \mathbf{0}$, se obtiene el estimador con un nivel de referencia que depende del estado:
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

<!--en:67492c16-->
::: {.slide title="Visualización de la reducción de varianza en una tarea de un paso"}

<!--en:4e7c7a19-->
[Causalidad y parábola de la varianza]{.kicker}

<!--en:675ba320-->
En el problema gaussiano de un paso, con $a \sim \mathcal{N}(\mu, 1)$ para $\mu = 0$ y recompensa $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ ($\mathbb{E}[R] = 0.92$, gradiente exacto $0.52$), restar un nivel de referencia constante $b$ reduce mucho la dispersión del estimador:

<!--en:22c29961-->
- **Reducción de la varianza de más de $4\times$:** Sin nivel de referencia, $R(a)\,a$ tiene una desviación estándar de $1.34$. Restar la recompensa media $b = 0.92$ la reduce casi a la mitad, hasta $0.69$. El nivel de referencia óptimo, $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$, pondera la recompensa por el cuadrado del score y deja solo el $23\%$ de la varianza original.

<!--en:deb2152a-->
::: {.slide title="Valores de estado y función de ventaja"}

<!--en:766c7fa8-->
[Aprendizaje de un nivel de referencia que depende del estado]{.kicker}

<!--en:0d30e2f8-->
- **Ventaja muestreada $\hat{G}_t - V^{\pi_\theta}(s_t)$:** Al restar $V^{\pi_\theta}(s_t)$, el peso medio en cada estado es cero. En promedio, la actualización favorece las acciones con $Q^\pi(s_t, a_t) > V^\pi(s_t)$ y penaliza las que quedan por debajo de la media.

<!--en:2269b0a4-->
- **Nivel de referencia tabular actualizado en línea:** Actualizar $\hat{V}(s)$ después de cada lote mediante $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$.

<!--en:be258995-->
::: {.slide title="Centrado por lote frente a división por la desviación estándar"}

<!--en:4ce1d0b2-->
[Resta del nivel de referencia y cambio de escala del tamaño de paso]{.kicker}

<!--en:6b61fcc6-->
En la práctica, se suelen estandarizar todos los pesos de recompensa futura acumulada de cada lote mediante $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$:

<!--en:8c5d4127-->
- **Resta de $\bar{R}$ como nivel de referencia:** Cambian los pesos relativos y se asignan pesos negativos a las trayectorias con retorno inferior a la media. Cada trayectoria contribuye a la media que se le resta. Para los pesos por trayectoria, esto multiplica el gradiente esperado por $(n-1)/n$.

<!--en:722de56f-->
- **División por $\sigma$ como ajuste adaptativo del tamaño de paso:** Todo el gradiente del lote se multiplica por $1/\sigma$. En FrozenLake, como $\hat{G}_t \in [0, 1]$, se cumple $\sigma \leq 0.5$. En el experimento, dividir por $\sigma$ aumenta la longitud de los pasos de SGD por un factor de $\approx 3\times$.

<!--en:806f5f6d-->
::: {.slide title="El centrado con exclusión de la propia trayectoria (RLOO) elimina el sesgo"}

<!--en:a3d299be-->
[Centrado por lote insesgado]{.kicker}

<!--en:0b38c952-->
La media del lote $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ incluye el retorno de la propia trayectoria $i$, es decir, $R_i$. Por eso, el centrado por lote multiplica el gradiente esperado por $(n-1)/n$. El **centrado con exclusión de la propia trayectoria (RLOO)** (Kool et al., 2019; Ahmadian et al., 2024) usa la media de los retornos de las *demás* $n-1$ trayectorias:

<!--en:b629872c-->
- **Estimador insesgado para todo $n \geq 2$:** Por la independencia entre trayectorias, las de índice $j \neq i$ son independientes de las acciones de $\tau_i$. Por tanto, se cumple exactamente $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$.

<!--en:c95604af-->
::: {.slide title="Group Relative Policy Optimization (GRPO)"}

<!--en:9ac9a8b7-->
[Niveles de referencia sin crítico para modelos de lenguaje]{.kicker}

<!--en:ad635d2f-->
En el postentrenamiento de los LLM, cada prompt $x$ tiene su propia dificultad $p_x$. Por eso, **GRPO** (Shao et al., 2024) muestrea un grupo de $K$ respuestas al prompt $x$, usa la recompensa media del grupo como nivel de referencia y ajusta la escala con la desviación estándar del grupo:

<!--en:d1035abb-->
- **Aprendizaje en la tarea del verificador con $K = 1$ y con $K \geq 2$:** Con $K = 1$, siempre se cumple $r_1 - \bar{R}_x = 0$ y la política queda fija. Con $K \geq 2$, en los grupos mixtos el centrado penaliza las respuestas incorrectas ($-k/K$) y favorece las correctas ($1 - k/K$). En el experimento se alcanza el máximo de $0.500$ sin una red de valor.

<!--en:e808deff-->
::: {.slide title="Efecto del divisor de la pérdida en la dirección y la escala del gradiente"}

<!--en:f90d4612-->
[Número de episodios, número total de pasos y longitud de cada episodio]{.kicker}

<!--en:ce0bf540-->
Al sumar los scores ponderados de episodios de distintas longitudes $T_i$ ($N = \sum_{i=1}^n T_i$ pasos en total), cuatro divisores habituales dan resultados distintos:

<!--en:27adba86-->
- **Tres gradientes paralelos y uno con otra dirección:** Dividir por el número de episodios $n$, por el número total de pasos $N$ (DAPO) o por una constante fija (Dr. GRPO) produce gradientes paralelos (`cos = 1.000`) que solo difieren en escala. Dividir la contribución de cada episodio por su propia longitud $T_i$ (GRPO) cambia el peso relativo de los episodios cortos y largos y, con ello, la dirección del gradiente (`cos = 0.937`).

<!--en:195ffe22-->
::: {.slide title="Comparación de seis estimadores con una política fija" layout="tall-output"}

<!--en:e9bf0272-->
[Escala, dirección y varianza relativa]{.kicker}

<!--en:3f11e499-->
Se evalúan $2{,}000$ lotes de 4 episodios con la política de prueba fija ($J = 0.313$). Al resolver el sistema lineal se obtienen el gradiente exacto $\nabla_\theta J$ y el valor exacto $V^{\pi_\theta}$. Así se comparan el sesgo y el ruido relativo $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$ de los estimadores:

<!--en:a0224a51-->
::: {.slide title="Interpretación de la tabla de varianzas con una política fija"}

<!--en:be19ce8b-->
[Qué reduce el ruido y cuándo ayuda la causalidad]{.kicker}

<!--en:597cdbfe-->
- **Nivel de referencia basado en el valor del estado:** Restar $V^{\pi_\theta}(s_t)$ da el menor ruido relativo. Lo reduce a menos de la mitad (de unos $12$ a menos de $6$) y conserva la escala ($1.38$) y la dirección (`cos = 0.990`) del vector medio.

<!--en:84b2f4b0-->
- **Centrado frente a normalización:** El centrado por lote reduce el ruido en $\approx 40\%$ y multiplica la norma del vector medio por un factor cercano a $(n-1)/n$. Dividir por $\sigma$ mantiene el ruido relativo en $7.5$ y aproximadamente triplica la longitud del paso (factor de $3.28$).

<!--en:dbf80a07-->
- **Exclusión de las recompensas pasadas:** Con un ajuste de $-0.1$ en la recompensa de cada paso, el estimador causal reduce el ruido por un factor superior a **$3\times$** ($19.5 \to 5.8$).

<!--en:18f18cd3-->
::: {.slide title="Separación de los efectos del tamaño de paso y la varianza en el entrenamiento" layout="tall-output"}

<!--en:81050056-->
[Tamaño de paso pequeño común frente a un tamaño de paso grande]{.kicker}

<!--en:4cdab83a-->
Con SGD básico se comparan los seis estimadores con $\eta = 2$ (20 semillas) y los tres con la misma actualización esperada con $\eta = 16$ (100 semillas). Así se aprecia el tamaño de paso como factor de confusión:

<!--en:b5fe7f6d-->
- **Con $\eta = 2$, la normalización gana solo porque da pasos $3\times$ más largos que el centrado:** Alcanza una tasa de éxito del $90\%$ en una mediana de $32.0$ actualizaciones porque la norma del paso es $0.93$, frente a $0.32$ con el centrado y $0.53$ con la recompensa futura acumulada.

<!--en:2d24c3d6-->
::: {.slide title="Una varianza menor permite usar tamaños de paso mayores sin perder estabilidad"}

<!--en:bc10bc9c-->
[Por qué gana el nivel de referencia basado en el valor del estado con eta = 16]{.kicker}

<!--en:707cae07-->
El vector de actualización esperado es idéntico para `reward-to-go`, `value baseline` (con la tabla aprendida $\hat{V}$) y `exact baseline` ($V^{\pi_\theta}$). Compararlos con $\eta = 16$ muestra el efecto de reducir la varianza:

<!--en:e9247ab1-->
- **Convergencia más rápida sin estancamiento:** Con $\eta = 16$, `exact baseline` alcanza una tasa de éxito del $90\%$ en una mediana de **unas $20$ actualizaciones, con $0/100$ ejecuciones estancadas**.

<!--en:b53ca352-->
- **Estancamiento irreversible sin nivel de referencia:** `reward-to-go` no alcanza el $90\%$ de éxito en **aproximadamente una de cada siete ejecuciones** porque un paso largo en una dirección ruidosa atrapa a la política en un bucle de retorno cero. A partir de ahí, todos los pesos valen $0$.

<!--en:d1c04235-->
::: {.slide title="Colapso de la entropía de la política con tamaños de paso grandes"}

<!--en:3c2cabd2-->
[Diagnóstico del estancamiento mediante la entropía de la política en el lote]{.kicker}

<!--en:a228dc04-->
La evolución de la entropía de Shannon $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$, promediada sobre los estados visitados, muestra con qué rapidez los pasos grandes vuelven determinista la política:

<!--en:eab0e9de-->
- **De una política uniforme ($\ln 4 \approx 1.39$ nats) a una determinista ($< 0.1$ nats):** En las primeras 20-40 actualizaciones con $\eta = 16$, ambas variantes pasan a seguir una trayectoria casi determinista.

<!--en:014739af-->
- **Por qué las ejecuciones estancadas nunca se recuperan:** En una ejecución estancada de `reward-to-go`, la política es tan determinista ($\approx 0$ nats) como en una que alcanza la meta. Repite un recorrido en bucle que termina en un agujero, con entropía y gradiente nulos.

<!--en:f4fdc111-->
::: {.slide title="Repaso de conceptos: niveles de referencia y reducción de varianza"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:90f1de82-->
Comprobar lo aprendido sobre los niveles de referencia admisibles, RLOO y el tamaño de paso como factor de confusión:

<!--en:44a4199d-->
1. **Niveles de referencia admisibles:** ¿Cuál de estas cantidades se puede restar de $\hat{G}_t$ en el paso $t$ sin sesgar el estimador del gradiente: (a) el índice del paso $t$, (b) el número de pasos restantes del episodio $T - t$ o (c) una estimación del valor de acción $\hat{Q}(s_t, a_t)$?

<!--en:c4007f8b-->
2. **Centrado frente a RLOO:** En un lote de $n = 4$ episodios, uno termina en la meta ($R_1 = 0.77$) y tres terminan en agujeros ($R_2 = R_3 = R_4 = 0$). ¿Qué pesos asignan el centrado por lote ($R_i - \bar{R}$) y RLOO ($R_i - b_i$) al episodio que llega a la meta y a cada uno de los que caen en un agujero?

<!--en:8f12cea0-->
3. **Evaluación de la normalización:** Con $\eta = 2$, ¿por qué es un error concluir que `normalized` estima el gradiente con menor varianza que `value baseline` solo porque alcanza una tasa de éxito del $90\%$ en menos actualizaciones?

<!--en:557b98b6-->
**Respuestas:**

<!--en:13d43b8e-->
1. Solo es admisible **(a) el índice del paso $t$** porque ya se conoce antes de muestrear $a_t$. Tanto $T - t$ como $\hat{Q}(s_t, a_t)$ dependen de la acción muestreada $a_t$. Restar cualquiera de los dos altera la esperanza del estimador del gradiente.

<!--en:ae3a026b-->
2. Con $\bar{R} = 0.77/4 = 0.1925$, el centrado por lote asigna $+0.5775$ al episodio que llega a la meta y $-0.1925$ a cada uno de los que caen en un agujero. RLOO multiplica estos pesos por $\frac{n}{n-1} = \frac{4}{3}$ y asigna $0.77 - 0 = +0.77$ al episodio que llega a la meta y $0 - 0.77/3 = -0.2567$ a cada uno de los demás.

<!--en:3122838b-->
3. En este experimento, dividir por $\sigma \leq 0.5$ multiplica la tasa de aprendizaje efectiva de SGD por un factor de $\approx 3\times$. Con la política de prueba fija, `normalized` tiene mayor ruido relativo ($7.5$) que `value baseline` ($5.7$).

<!--en:ccb1ad59-->
::: {.slide title="Resumen: reducción de varianza en la estimación del gradiente de política"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:cc748a01-->
| Estimador o técnica | Fórmula del peso $w_t^i$ | Propiedades de la esperanza y la varianza |

<!--en:4b0e8845-->
| **Retorno de la trayectoria** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | Estimador insesgado de $\nabla_\theta J$. Presenta la mayor varianza al usar la trayectoria completa |

<!--en:d3fdac4b-->
| **Recompensa futura acumulada causal** | $\gamma^t \hat{G}_t^i$ con $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | Estimador insesgado de $\nabla_\theta J$. El lema de media cero permite omitir las recompensas pasadas $r_{<t}$ |

<!--en:84727a94-->
| **Nivel de referencia basado en el valor del estado** | $\hat{G}_t^i - V(s_t^i)$ (ventaja muestreada $A_t^i$) | Conserva la esperanza del estimador con recompensa futura acumulada y reduce la varianza relativa en $\approx 50\%$ en el lago |

<!--en:6a318c33-->
| **Centrado con exclusión de la propia trayectoria (RLOO)** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | Centrado insesgado por lote o por grupo, sin el factor de reducción $(n-1)/n$ |

<!--en:bf628a1e-->
| **Peso por grupo de GRPO** | $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ para $K \geq 2$ respuestas muestreadas | Nivel de referencia por prompt sin crítico y ajuste adaptativo del tamaño de paso por el factor $\sigma_x^{-1}$ |
