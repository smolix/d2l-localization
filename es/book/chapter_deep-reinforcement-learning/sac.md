<!--en:6e4c07ac-->
# Actor-crítico suave

<!--en:36dcbe6a-->
Al final de la :numref:`sec_deeprl`, una red de política (en inglés, policy) aprendió a impulsar un péndulo hacia arriba y mantenerlo en equilibrio, pero solo después de varios cientos de miles de pasos de interacción con el entorno. Cada lote (en inglés, batch) de 1600 pasos servía para una única actualización y luego se descartaba. En un simulador esos pasos son baratos, pero en un brazo robótico no: cada paso consume tiempo real, desgasta el hardware y conlleva el riesgo de romper algo. En esta sección analizamos cómo puede un agente aprender el mismo controlador con apenas unos pocos miles de pasos.

<!--en:bb369864-->
Dos ideas que ya conocemos explican la mayor parte de la mejora. La repetición de experiencias (en inglés, replay), el búfer de transiciones pasadas que se usó para entrenar en la :numref:`sec_dqn`, permite aprovechar cada transición en muchas actualizaciones en lugar de una sola, siempre que un crítico pueda aprender de acciones elegidas por una política anterior. El gradiente por trayectoria (en inglés, pathwise gradient) de la :numref:`sec_deeprl` desplaza después al actor derivando ese crítico a través de la propia acción. DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` combinó ambas ideas con un actor determinista y resultó frágil, ya que un actor que asciende por la superficie de su crítico también amplifica sus errores. TD3 :cite:`Fujimoto.vanHoof.Meger.2018` atribuyó gran parte de este problema al sesgo de maximización de la :numref:`subsec_dqn-max-bias`, entrenó dos críticos y confió en el menor. El actor-crítico suave (en inglés, soft actor-critic, SAC) :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` conserva ambas correcciones y añade una tercera idea: la recompensa por entropía de la :numref:`sec_regularized`. Como la política recibe recompensa por mantenerse aleatoria, un actor entrenado frente a su propio crítico sigue explorando en lugar de colapsar hacia cualquier acción que el crítico prefiera en ese momento.

<!--en:7d62f33b-->
En una frase, SAC suma la entropía de la política a la recompensa, aprende el valor resultante de forma off-policy a partir de transiciones del búfer de repetición y actualiza el actor derivando el crítico a través de su propia acción muestreada. Dos detalles requieren cuidado. Un par de torsión acotado a $[-2, 2]$ necesita una política acotada con una densidad correcta, porque el gradiente ahora fluye a través de la acción. Además, el peso de la entropía debe ajustarse a la escala de la recompensa, por lo que SAC lo aprende en lugar de fijarlo. En lo que sigue deducimos los pasos de evaluación y mejora del objetivo regularizado por entropía, construimos y comprobamos la política acotada, ensamblamos la actualización y medimos cuántos pasos necesita el péndulo y hasta qué punto son fiables las predicciones del crítico.

<!--en:37de964a-->
El ejemplo a lo largo del capítulo es Pendulum, de la :numref:`sec_deeprl`. Un péndulo cuelga de un pivote motorizado. El agente observa $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$, donde $\vartheta$ es el ángulo respecto a la vertical superior, y aplica un par de torsión $u \in [-2, 2]$. Cada paso tiene un costo de $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$, de modo que un péndulo inmóvil que cuelga abajo, en $\vartheta = \pi$, cuesta $\pi^2 \approx 9.9$ por paso, más que en cualquier otra posición de reposo. Cada episodio dura 200 pasos. Los pares de torsión aleatorios uniformes obtienen un retorno (en inglés, return) de aproximadamente $-1{,}200$, y un controlador que lo eleva y lo equilibra alcanza unos $-200$ o más. Cada una de las ejecuciones siguientes emplea como máximo 20 000 pasos de interacción con el entorno, y cada configuración se entrena con tres semillas; $c = 2$ es la escala de la acción. Los intervalos de pasos y las afirmaciones sobre la frecuencia de cada resultado entre ejecuciones se comprobaron a lo largo de veinte ejecuciones por configuración.

<!--en:c4abc28d-->
## El objetivo de entropía máxima

<!--en:b2c3e389-->
### La entropía como recompensa

<!--en:24fb225a-->
En la :numref:`sec_regularized` mantuvimos la política cerca de una política de referencia fija $\pi_{\textrm{ref}}$ restando $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ a la recompensa esperada, donde $\beta > 0$ pondera la divergencia frente a la recompensa. Cuando la referencia es uniforme sobre $|\mathcal{A}|$ acciones, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$, donde $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ es la entropía de la política. La penalización se convierte entonces en una bonificación de entropía más una constante que ninguna política puede cambiar. Lo mismo ocurre con el intervalo de pares de torsión de Pendulum: la densidad uniforme en $[-2, 2]$ tiene una entropía de $\log 4 \approx 1.39$ nats, la mayor de cualquier densidad en ese intervalo, y $\log 4$ ocupa el lugar de $\log|\mathcal{A}|$. SAC aplica esta bonificación en cada paso:

<!--en:fa8bfbc3-->
El agente recibe $\beta$ unidades de recompensa por cada nat de entropía en cada estado que visita, de modo que la *temperatura* $\beta$ tiene unidades de recompensa por nat. Conservamos la letra $\beta$ de la :numref:`sec_regularized`. Los artículos de SAC usan $\alpha$, que en este libro designa el tamaño de paso del aprendizaje por diferencias temporales.

<!--en:26d25071-->
A diferencia de la bonificación de entropía opcional en la pérdida del actor de la :numref:`sec_ppo`, este término forma parte del objetivo. Modifica el óptimo y la mejor política sigue siendo aleatoria allí donde varias acciones resultan casi igual de buenas. Para acciones continuas, $H$ es una entropía diferencial, la integral de $-\pi \log \pi$ sobre una densidad, y toma valores negativos cuando la densidad se concentra en un intervalo de longitud menor que uno. El aprendizaje por refuerzo de entropía máxima es anterior al aprendizaje profundo :cite:`Ziebart.Maas.Bagnell.ea.2008`; SAC es su variante actor-crítico off-policy.

<!--en:70fa3051-->
Al igual que los demás métodos de este capítulo, SAC alterna dos tipos de pasos, como hace la iteración de políticas generalizada (:numref:`fig_rl_gpi`): la evaluación acerca las estimaciones de valor a las de la política actual, y la mejora desplaza la política hacia las acciones que esas estimaciones favorecen. La entropía modifica ambos pasos. Un estado con dos acciones muestra cómo los modifica antes de introducir ninguna red.

<!--en:73554caf-->
### Dos acciones a mano

<!--en:d8bf959d-->
Consideremos un estado con dos acciones cuyos valores son $Q = (1, 0)$, con $\beta = 0.5$. En la :numref:`sec_regularized` vimos que el óptimo regularizado por KL multiplica la referencia por $e^{Q/\beta}$ y renormaliza, y que su valor es $\beta \log Z$. Con una referencia uniforme,

<!--en:a0892825-->
Aquí $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$. Su entropía es de $0.37$ nats y $\mathbb{E}_{\pi^\star}[Q] = 0.88$, por lo que el valor suave es $0.88 + 0.5 \cdot 0.37 = 1.06$, que coincide con $0.5 \log(e^2 + 1)$. El valor suave supera el máximo estricto $1$: la política inclinada cede $0.12$ de valor esperado y gana $0.18$ en bonificación de entropía. Un segundo hecho importa para lo que sigue. La expresión $Q(a) - \beta \log \pi^\star(a)$ toma el mismo valor para ambas acciones, $1 + 0.5 \cdot 0.13$ y $0 + 0.5 \cdot 2.13$, en ambos casos $1.06$. En el óptimo, una sola acción muestreada da el valor suave sin error. La celda siguiente compara $\pi^\star$ con la política uniforme y con una casi voraz:

<!--en:2d7e293c-->
La política inclinada alcanza $\beta \log Z = 1.063$, mientras que las otras dos quedan por debajo: la casi voraz en $1.018$ y la uniforme en $0.847$. Con ellas, esa expresión difiere entre las dos acciones (en una unidad para la política uniforme), por lo que una sola acción muestreada proporciona una estimación ruidosa de su valor suave. Solo en el óptimo la estimación es exacta.

<!--en:bcbbe7ee-->
### Evaluación suave de políticas

<!--en:50a48faf-->
El valor suave de un estado incluye la entropía obtenida en él junto con la recompensa futura, $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$, donde $Q^\pi(s, a)$ incorpora las bonificaciones de entropía de todos los estados posteriores, pero no la del propio $s$. El crítico de la :numref:`sec_actorcritic` se ajustaba mediante regresión al objetivo de un paso $r + \gamma V(s')$, reducido a $r$ en un estado terminal. El crítico de SAC aprende $Q$, así que necesita el valor del estado siguiente expresado mediante $Q$, y lo obtiene a partir de la identidad anterior con una sola acción muestreada. Sea $Q_{w^-}$ una copia de variación lenta del crítico $Q_w$, la red objetivo (en inglés, target network) de la :numref:`sec_dqn`, que evita que el objetivo de regresión cambie en cada actualización. El objetivo es

<!--en:b9a64894-->
El único término nuevo, $-\beta \log \pi_\theta(\tilde{a}' \mid s')$, es la bonificación de entropía en $s'$, estimada a través de la acción recién extraída. La transición $(s, a, r, s')$ proviene del búfer de repetición, pero $\tilde{a}'$ se muestrea en el momento a partir de la política actual, ya que $V^\pi$ es una esperanza bajo la política que se está evaluando. El búfer aporta lo que ocurrió; la política aporta lo que haría a continuación.

<!--en:496c6d05-->
Una sola muestra estima el valor suave de la política actual, de modo que este paso corresponde a una evaluación suave de políticas. No es la actualización log-sum-exp de la :numref:`sec_regularized`, que calcula el valor del óptimo inclinado. Ambos coinciden únicamente cuando la política actual es ese óptimo, donde la expresión entre corchetes es idéntica para todas las acciones, como en el caso de dos acciones. La evaluación suave es una evaluación de políticas ordinaria para una recompensa aumentada con la bonificación de entropía, así que se aplica el argumento de la :numref:`sec_valueiter`: cada aplicación del operador de evaluación reduce el mayor error en un factor $\gamma$, y su aplicación repetida converge a $Q^\pi$. El argumento requiere recompensas aumentadas acotadas, por lo que tanto las entropías como las recompensas deben estar acotadas. Esto se cumple para un número finito de acciones y para políticas continuas cuya densidad permanece acotada, que es lo que suponemos.

<!--en:e534471b-->
### Mejora suave de políticas

<!--en:c738412e-->
El paso de mejora también proviene de la :numref:`sec_regularized`, donde vimos que el objetivo regularizado de cualquier política queda por debajo del valor óptimo en una divergencia KL:

<!--en:76e2ad1a-->
donde $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ es el óptimo inclinado. Al sustituir $r$ por $Q(s, \cdot)$ con una referencia uniforme, maximizar $\mathbb{E}_\pi[Q] + \beta H(\pi)$ en un estado equivale a minimizar $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$, ya que ambas cantidades difieren en $\beta \log Z$, que no depende de $\pi$. Una política parametrizada por una red no suele poder representar la distribución inclinada, de modo que SAC la desplaza hacia el miembro de su familia más cercano según esta divergencia, la *proyección KL inversa*. En esta dirección, la divergencia penaliza cualquier masa de probabilidad que la política coloque donde $e^{Q/\beta}$ es pequeño, por lo que, cuando la distribución inclinada tiene dos picos separados, una gaussiana se asienta sobre uno de ellos en lugar de repartirse entre ambos (:numref:`subsec_kl_direction`). Al escribir la acción como una función diferenciable del ruido obtenemos la pérdida del actor

<!--en:ae6c4e07-->
con $z \sim \mathcal{N}(0, I)$ y estados extraídos del búfer de repetición $\mathcal{D}$. La pérdida es el opuesto del valor suave de una acción recién muestreada, por lo que reducirla eleva a la vez el valor del crítico y la entropía; la compresión $c \tanh$, que mantiene la acción dentro del intervalo, es el tema del apartado siguiente. Su gradiente es el gradiente por trayectoria de la :numref:`sec_deeprl`. Para una acción gaussiana $a = \mu + \sigma z$, ese gradiente es $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$: deriva a través de la acción en lugar de ponderar un score, y en el ejemplo de aquella sección su varianza con una sola muestra fue $1.0$, frente a $21.75$ para la función score. Requiere un crítico diferenciable respecto a la acción. Con acciones discretas, en cambio, se suma la esperanza sobre todas las acciones.

<!--en:0e967b2c-->
Si la maximización en cada estado fuera exacta, el paso de mejora aumentaría el valor suave en todos los estados.

<!--en:d1c07b76-->
**Proposición.** Supongamos que las recompensas y las entropías están acotadas, y que la familia $\Pi$ contiene a $\pi_{\textrm{old}}$ y permite elegir la política de cada estado de forma independiente, como en una tabla. Si $\pi_{\textrm{new}}(\cdot \mid s)$ maximiza $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ sobre $\Pi$ en todo $s$, entonces $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ en todos los estados.

<!--en:df01ce48-->
**Demostración.** Escribamos $H_t$ para la entropía de $\pi_{\textrm{new}}$ en $s_t$. Como $\pi_{\textrm{old}} \in \Pi$, la optimalidad en $s_0 = s$, seguida de $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$, da

<!--en:481a4431-->
Al aplicar la misma desigualdad a $V^{\pi_{\textrm{old}}}(s_1)$, luego a $V^{\pi_{\textrm{old}}}(s_2)$, y así $n$ veces, se obtiene $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$. Como los valores están acotados, el último término se anula cuando $n \to \infty$, y la suma tiende a $V^{\pi_{\textrm{new}}}(s)$. $\blacksquare$

<!--en:700227f8-->
SAC da un paso de gradiente sobre cada pérdida mientras el crítico aún está aprendiendo, por lo que la proposición describe el algoritmo exacto y no el bucle que ejecutamos; :citet:`Haarnoja.Zhou.Abbeel.ea.2018` ofrecen el argumento completo en su apéndice B.

<!--en:757e46a5-->
## La política gaussiana comprimida

<!--en:45adbc80-->
### Recorte y gradiente por trayectoria

<!--en:32bbb7d0-->
La política gaussiana de la :numref:`sec_deeprl` extraía un par no acotado y dejaba que el entorno lo recortara a $[-2, 2]$. Eso no perjudicaba al estimador basado en la función score, que nunca deriva a través de la acción. El estimador por trayectoria de SAC sí lo hace, y el recorte (en inglés, clipping) plantea dos problemas. Fuera del intervalo, la derivada del recorte es cero, de modo que una muestra más allá de un extremo no aporta ningún gradiente al actor, incluso en estados donde el par límite es la mejor acción. Además, el recorte concentra toda la probabilidad que queda fuera de cada extremo en el propio extremo, por lo que la distribución recortada no tiene densidad allí y $\log \pi$ en la :eqref:`eq_sac_target` y en la :eqref:`eq_sac_actor` no queda definido. Una distribución acotada obtenida mediante una aplicación suave e invertible a partir de una gaussiana elimina ambos problemas. La :numref:`fig_rl_clip_vs_tanh` muestra el recorte junto a la aplicación que usaremos, $2 \tanh u$.

<!--en:2c4fc1ea-->
![Recorte y compresión de una muestra gaussiana $u$ al intervalo $[-2, 2]$. (a) El recorte tiene pendiente nula fuera de los límites, de modo que una muestra allí no aporta gradiente al actor; $2 \tanh u$ tiene pendiente positiva en todo su dominio. (b) Para $u \sim \mathcal{N}(0.7, 0.8^2)$, el recorte concentra la probabilidad que supera el límite superior, aproximadamente $0.05$, en la única acción $a = 2$, donde la distribución recortada carece de densidad; la compresión define una densidad en todo el intervalo.](../img/mdl-rl-clip-vs-tanh.svg)

<!--en:53ca4a82-->
### El cambio de variables con la tangente hiperbólica

<!--en:b8dfebb7-->
Extraemos una muestra $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ y la comprimimos (en inglés, squash) mediante $a = c \tanh u$. La aplicación es suave y creciente, de modo que un intervalo corto alrededor de $u$ y su imagen alrededor de $a$ tienen la misma probabilidad, y la imagen se acorta en un factor $da/du = c\,(1 - \tanh^2 u)$. Por tanto, la densidad de $a$ es la densidad gaussiana dividida por este factor, coordenada a coordenada:

<!--en:ea588970-->
Cada término de la suma corrige la log-densidad gaussiana por la compresión de una coordenada. La :numref:`fig_rl_squashed_density` muestra este efecto para una media y una dispersión concretas. Cerca de $a = 2$, la compresión concentra toda la cola superior de $u$ en un intervalo corto de acciones, por lo que la densidad aumenta en esa zona. Sin la corrección, la expresión omite esta compresión e integra a $1.13$ en lugar de $1$.

<!--en:155bcc5f-->
![La gaussiana comprimida. (a) Densidad de $u \sim \mathcal{N}(0.7, 0.8^2)$. (b) Densidad de la acción $a = 2\tanh u$. Con el término jacobiano de la :eqref:`eq_tanh_logdet`, la densidad integra a 1 y aumenta cerca de $a = 2$, donde la compresión concentra la cola superior de $u$ en un intervalo corto. Sin él, la expresión corresponde a la densidad gaussiana evaluada en $\operatorname{arctanh}(a/2)$, que integra a 1.13 y omite esa acumulación.](../img/mdl-rl-squashed-density.svg)

<!--en:2ace714b-->
El término $\log c$ no altera el gradiente del actor, pero desplaza cada log-densidad, y con ella la entropía registrada y el término $\beta \log \pi$ del objetivo, en $\log 2 \approx 0.69$ nats. Lo conservamos para que las entropías registradas correspondan a la distribución real del par.

<!--en:be13197f-->
La red de política es el cabezal `GaussianHead` de la :numref:`sec_deeprl`. Un *tronco* (en inglés, trunk) calcula las características, una capa lineal las transforma en la media $\mu_\theta(s)$ y, con `state_std=True`, una segunda capa lineal produce $\log \sigma_\theta(s)$, recortado a $[-5, 2]$. SAC necesita una dispersión que dependa del estado, porque su bonificación de entropía se recibe en cada estado: un péndulo en equilibrio en la parte superior requiere una política estrecha, mientras que uno en fase de impulso puede usar una política amplia, y una única $\sigma$ compartida no puede ofrecer ambas cosas. Para el tronco usamos dos capas ReLU de 64 unidades, con la misma arquitectura que los críticos de más adelante, en lugar de la única capa tanh de la :numref:`sec_deeprl`; las implementaciones publicadas de SAC emplean la misma estructura con 256 unidades. El recorte nunca llega a activarse en nuestras ejecuciones, donde $\log \sigma$ se mantiene por encima de aproximadamente $-3.5$, y eliminarlo no altera el resultado. Lo conservamos como protección: mantiene $\sigma$ alejada de cero para que $\log\pi$ en el objetivo no se dispare si la dispersión colapsa. No acota la entropía de la acción comprimida, ya que una media situada muy dentro de la zona de saturación sigue reduciéndola. Las implementaciones habituales recortan al intervalo $[-20, 2]$.

<!--en:2f3ebfc4-->
`SquashedGaussianPolicy` envuelve el cabezal. `sample` extrae $u = \mu + \sigma z$ y devuelve la acción comprimida junto con su log-probabilidad, ambas diferenciables, para las pérdidas. `log_prob_u` evalúa la :eqref:`eq_tanh_logdet` a partir de la variable $u$ previa a la compresión que conserva el muestreador, de modo que no aparece ninguna tangente hiperbólica inversa en la ruta diferenciable. `act` extrae una acción de NumPy para el entorno, `act_logp` devuelve esa acción junto con su log-probabilidad para las mediciones del final de esta sección, y ambos obtienen su muestra $u$ de `_draw`; `act_greedy` devuelve la media comprimida $c \tanh \mu_\theta(s)$. La clase se guarda en la biblioteca porque la sección siguiente la reutiliza.

<!--en:579c1fce-->
`_draw`, que comparten `act` y `act_logp`, así como `act_greedy` ejecutan el cabezal mediante `d2l.forward_np`, que compila una pasada hacia adelante por red y lee los parámetros actuales en cada llamada (:numref:`sec_utils`), de modo que actuar estado a estado no requiere recompilación tras una actualización.

<!--en:908645f6-->
Dentro de `log_prob_u`, los términos gaussiano y jacobiano se suman sobre las coordenadas de la acción antes de promediar sobre el lote. Sumar uno y promediar el otro da el resultado correcto para la única coordenada de Pendulum, pero un resultado erróneo en cualquier espacio de acciones de mayor dimensión.

<!--en:95dc4a84-->
### Un log-determinante numéricamente estable

<!--en:9703249c-->
La forma directa `log(1 - tanh(u)**2)` resta dos números casi iguales cuando $\tanh u$ se acerca a $1$, y falla cuando float32 redondea $\tanh u$ exactamente a $1$. Como $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$, al tomar logaritmos obtenemos

<!--en:98ad3da1-->
una identidad válida para todo $u$ que evita restar números casi iguales; `log_prob_u` emplea esta expresión. El siguiente cálculo en float32 compara la forma directa, una versión habitual protegida que suma $10^{-6}$ y la forma estable:

<!--en:afe5bd16-->
La forma directa ya presenta un ligero error en $u = 8$, donde a float32 le quedan pocos dígitos para $1 - \tanh^2 u$, y vale $-\infty$ a partir de $u = 10$. La protección evita el infinito, pero queda más de un nat por encima en $u = 8$ y se estanca en $\log 10^{-6} = -13.8155$ desde $u = 10$ en adelante, de modo que deja de registrar una mayor saturación. Así, la entropía registrada y el término de entropía de la :eqref:`eq_sac_actor` pasan a ser erróneos mientras la curva de retorno parece normal.

<!--en:6d8cd9de-->
La normalización ofrece una segunda comprobación independiente del cambio de variables. Evaluamos la densidad en una cuadrícula fina de acciones, invertimos la compresión en esa cuadrícula e integramos la :eqref:`eq_tanh_logdet` mediante la regla del trapecio, con y sin el término jacobiano:

<!--en:1354c8cb-->
Con la corrección, la densidad integra a $1.000000$ en ambas configuraciones; sin ella, las integrales son $1.65$ y $1.13$. Este error apenas alteraría el retorno en Pendulum, pero falsearía todas las entropías registradas, y la comprobación lo detecta sin entrenamiento alguno. La cuadrícula se detiene a $10^{-6}$ de $\pm c$, donde $\operatorname{arctanh}$ diverge, motivo por el cual la comprobación usa valores moderados de $\sigma$.

<!--en:cb93618d-->
## El algoritmo

<!--en:359b81a7-->
### Críticos gemelos y objetivos de Polyak

<!--en:8afdde55-->
El máximo de estimaciones ruidosas presenta un sesgo al alza (:numref:`subsec_dqn-max-bias`): si dos estimaciones independientes de un mismo valor difieren de él por un ruido de media cero y desviación estándar $\sigma$, su máximo supera al valor verdadero en aproximadamente $0.56\sigma$ en promedio. Un actor que asciende por el gradiente de su crítico hace lo mismo de forma continua: se desplaza hacia acciones cuyo valor el crítico sobreestima, y el bootstrap propaga ese error al siguiente valor objetivo. Siguiendo a TD3, SAC entrena dos críticos, $Q_{w_1}$ y $Q_{w_2}$, a partir de inicializaciones distintas y utiliza su mínimo punto a punto en el objetivo,

<!--en:a1d4078b-->
y en la pérdida del actor de la :eqref:`eq_sac_actor`, donde $\min_j Q_{w_j}$ sustituye a $Q_w$. Ambos críticos se ajustan mediante regresión al mismo valor objetivo $y$. Cuando discrepan, el mínimo se queda con el menor, por lo que constituye una estimación deliberadamente pesimista. Al final de esta sección medimos qué costo tiene ese pesimismo y qué logra evitar.

<!--en:f3f753b7-->
Cada crítico dispone de una copia objetivo $w_j^-$, como en DQN, pero esta no se sobrescribe cada 250 pasos de interacción con el entorno como en la :numref:`sec_dqn`. Tras cada actualización, se desplaza una pequeña fracción $\nu$ hacia los pesos en línea:

<!--en:aa298a67-->
Este *promediado de Polyak* (en inglés, Polyak averaging) es una media móvil exponencial con una vida media de $\ln 2/\nu \approx 139$ actualizaciones, de modo que el objetivo de regresión se desplaza lentamente en lugar de permanecer fijo y dar saltos bruscos. Solo los críticos tienen copias. La acción $\tilde{a}'$ del objetivo proviene de la política actual y no requiere suavizado adicional, porque una política estocástica promedia sus propios objetivos a lo largo de su dispersión. La :numref:`fig_rl_sac_update` muestra cómo se conectan las piezas de una actualización.

<!--en:81184639-->
![Una actualización de SAC. Fila superior: el objetivo suave $y$, calculado por los críticos objetivo en una acción nueva $\tilde a'$ muestreada del actor actual en $s'$ (el mínimo de ambos, menos $\beta \log \pi_\theta(\tilde a' \mid s')$). Fila central: los críticos ajustan por regresión $Q_{w_j}(s, a)$ hacia $y$. Fila inferior: la pérdida del actor llega al actor a través de los críticos y de la acción nueva $\tilde a$ (en rojo, el gradiente por trayectoria), y la temperatura tiene su propia pérdida sobre la misma log-probabilidad; la flecha naranja discontinua representa la actualización de Polyak, la única arista que escribe en los críticos objetivo.](../img/mdl-rl-sac-update.svg)

<!--en:85cdf46e-->
### Temperatura automática

<!--en:ab4f4804-->
Un valor fijo de $\beta$ establece una tasa de cambio entre la recompensa y la entropía, y la tasa adecuada depende de las unidades de la recompensa. Multiplicar cada recompensa por $10$ tiene el mismo efecto sobre la política óptima que dividir $\beta$ entre $10$ (ejercicio :exref:`ex_sac-quadratic-critic`), de modo que una temperatura ajustada para una tarea deja de servir para la misma tarea medida en otras unidades. El segundo artículo de SAC :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` fija en cambio la entropía: busca la mejor política cuya entropía en los estados visitados sea al menos un objetivo $\bar H$,

<!--en:32564c77-->
y trata $\beta$ como el multiplicador de Lagrange de la restricción. La elección habitual es $\bar H = -\dim \mathcal{A}$, que aquí vale $-1$ nat. El multiplicador se aprende mediante descenso de gradiente sobre

<!--en:4ae23dac-->
cuya derivada respecto a $\log\beta$ es $\hat H - \bar H$, el exceso de la estimación de entropía del lote, $\hat H = -\mathbb{E}[\log \pi_\theta]$, sobre el objetivo. Así, un paso reduce $\beta$ mientras la política sea más aleatoria que el objetivo —lo que abarata renunciar a la aleatoriedad— y aumenta $\beta$ mientras sea menos aleatoria. Aprendemos $\log\beta$ para que $\beta$ permanezca positivo, partimos de $\beta = 1$ (el valor predeterminado en las implementaciones habituales) y empleamos Adam con la misma tasa de aprendizaje que las redes, $3 \times 10^{-4}$. Adam desplaza un parámetro aproximadamente una cantidad igual a su tasa de aprendizaje por paso mientras el gradiente conserve el signo; por tanto, mientras la entropía se mantenga por encima del objetivo, $\log \beta$ disminuye alrededor de $3 \times 10^{-4}$ en cada actualización. Tras 6000 actualizaciones, esto predice $\beta \approx e^{-1.8} \approx 0.17$, valor que compararemos con la traza medida.

<!--en:47b7e476-->
El primer artículo de SAC ya entrenaba dos críticos junto con una red separada para el valor de estado. El algoritmo que construimos aquí prescinde de la red de valor y aprende su temperatura, como en el segundo artículo; es la versión que emplean las implementaciones habituales.

<!--en:a22f4fb4-->
### El paso de actualización y el bucle

<!--en:279d12c3-->
El búfer de repetición de la :numref:`sec_dqn`, `d2l.ReplayBuffer`, guarda transiciones $(s, a, r, s', \textrm{term})$ en arrays preasignados. `add` almacena una transición y sobrescribe la más antigua cuando el búfer se llena, mientras que `sample` extrae un lote de forma uniforme y lo devuelve como un `d2l.Batch`. Su columna de acciones contiene enteros. `ReplayBufferC` amplía esa columna a vectores de punto flotante sin cambiar nada más. Al igual que la política, se guarda porque se reutiliza en la siguiente sección.

<!--en:a3f33be1-->
SAC aprende off-policy sin cocientes de importancia. El objetivo del crítico de la :eqref:`eq_sac_target_twin` no depende de la política que recogió la transición, porque la acción siguiente se muestrea de nuevo, y la pérdida del actor también muestrea sus propias acciones. Con todo, la repetición de experiencias modifica la distribución de estados sobre la que se promedian las pérdidas, ya que los estados del búfer fueron visitados por políticas anteriores, y ningún cociente de probabilidades de acción corrige ese efecto.

<!--en:deb748b4-->
El contenedor `ActorCritic` de la :numref:`sec_deeprl`, formado por una política con una red de valor de estado y su optimizador, no encaja en SAC, que cuenta con críticos de valor de acción, sus copias objetivo y una temperatura. `SoftActorCritic` agrupa el actor, una lista de críticos, una lista de copias objetivo, $\log\beta$ y un optimizador Adam independiente para cada uno: el actor, los críticos y $\log\beta$. Con `beta=None` la temperatura se aprende a partir de $\beta = 1$; si se pasa un número, queda fija. `beta` devuelve la temperatura como un array escalar. `min_q` evalúa el mínimo sobre una lista de críticos (los críticos en línea por defecto) y `q_np` hace lo mismo sobre entradas de NumPy para las mediciones del final.

<!--en:d213fd0f-->
`make_critic` construye un crítico: una red que toma el estado y la acción concatenados y produce un único número, con dos capas ReLU de 64 unidades. `make_sac` construye un agente cuyas copias objetivo comienzan siendo iguales a sus críticos.

<!--en:3f9f2d09-->
Cada actualización sigue la :numref:`fig_rl_sac_update`, y tres funciones implementan sus pérdidas. `soft_target` calcula el objetivo de la :eqref:`eq_sac_target_twin` en una acción nueva de la política actual; actúa como dato para la regresión, de modo que ningún gradiente fluye hacia él. `critic_loss` ajusta por regresión todos los críticos hacia ese mismo objetivo, y `actor_loss` implementa la :eqref:`eq_sac_actor` con el mínimo de los críticos en una acción nueva reparametrizada; además devuelve las log-probabilidades, que reutiliza la pérdida de la temperatura.

<!--en:604d6f23-->
`sac_step` ejecuta la actualización. Los críticos dan un paso sobre `critic_loss` y, a continuación, el actor da un paso sobre `actor_loss`. Si el agente aprende $\beta$, la temperatura da un paso sobre $J(\beta)$ con las log-probabilidades del actor. Por último, los críticos objetivo se desplazan una fracción $\nu$, llamada `polyak` en el código. El paso devuelve la media por lote de $\log\pi_\theta$ —cuyo opuesto estima la entropía de la política— y la deja en el dispositivo para que el bucle de entrenamiento no tenga que esperar en cada actualización.

<!--en:d9cbc8cc-->
`descend` aplica un paso del optimizador sobre una pérdida; `lerp_` desplaza cada peso objetivo una fracción `polyak` hacia el peso correspondiente de su crítico.

<!--en:7fdf2c2a-->
`sac_step` se compila con `nnx.jit`, por lo que recibe los arrays del lote y una clave aleatoria en lugar de un `d2l.Batch`. `nnx.grad` deriva cada pérdida respecto a su primer argumento (los críticos o el actor); el objetivo `y` entra en la pérdida de los críticos como dato. La forma del lote nunca cambia, así que el paso se compila una sola vez. `optax.incremental_update` calcula el promedio de Polyak entre los parámetros de cada crítico y los de su copia.

<!--en:20dedf9d-->
`train_sac` ejecuta un agente en Pendulum. Durante los primeros `warmup` pasos se aplican pares de torsión aleatorios uniformes; después actúa el actor y a cada paso de interacción con el entorno le siguen `utd` actualizaciones. Esta *razón de actualizaciones por dato* (en inglés, update-to-data ratio) es el número de pasos de gradiente por cada paso de interacción con el entorno. El bucle almacena `terminated`, no `truncated`. Pendulum nunca alcanza un estado terminal y sus episodios finalizan únicamente al llegar al límite de tiempo de 200 pasos; así, el indicador guardado es siempre cero y el crítico aplica bootstrap a través del corte, tal como exige un límite de tiempo (:numref:`sec_deeprl`). Al final de cada episodio, el bucle produce el recuento de pasos, el retorno del episodio, la media de $-\log\pi_\theta$ en las actualizaciones del episodio como estimación de la entropía y el valor actual de $\beta$. La razón de actualizaciones y el búfer se pasan como argumentos para que todos los experimentos siguientes empleen este mismo bucle, que equivale al bucle off-policy de `train_dqn` en la :numref:`sec_dqn` con acciones continuas. `make_update` vincula `sac_step` al agente y convierte un `d2l.Batch` muestreado en arrays. También fija la semilla del ruido de muestreo de la ejecución, de modo que una ejecución produce el mismo resultado tanto si se ejecuta sola como después de otras.

<!--en:90b2f004-->
`nnx.cached_partial` vincula el agente al paso compilado una sola vez, de modo que el bucle no recorre los módulos del agente en cada llamada.

<!--en:3f3d8ba7-->
`run_arm` entrena una configuración con varias semillas y conserva los agentes para mediciones posteriores. Su búfer guarda todas las transiciones de una ejecución. Comenzamos con dos configuraciones de críticos gemelos y temperatura aprendida: una actualización por paso de interacción con el entorno durante 20 000 pasos y diez actualizaciones por paso durante 4000 pasos.

<!--en:9e1dbd17-->
## Eficiencia muestral y calibración

<!--en:f439845f-->
### Retorno frente a pasos de interacción con el entorno

<!--en:e83ebda9-->
La gráfica muestra el retorno de cada episodio, promediado sobre los últimos cinco episodios, frente a los pasos de interacción con el entorno, con $-200$ marcado como el nivel de un controlador que impulsa el péndulo hacia arriba y lo equilibra. La función `crossings` enumera, para cada semilla de una configuración, el primer paso en que el promedio de cinco episodios de una ejecución alcanza ese nivel, calculado mediante `d2l.steps_to` de la :numref:`sec_actorcritic`; `inf` marcaría una ejecución que nunca lo logra.

<!--en:cd024928-->
Con una actualización por paso de interacción con el entorno, todas las semillas cruzan $-200$ al cabo de entre cinco mil y once mil pasos. REINFORCE con un nivel de referencia aprendido solo cruzó ese mismo umbral en la misma tarea tras unos cientos de miles de pasos (:numref:`sec_deeprl`), entre uno y dos órdenes de magnitud más. Tres cambios explican la diferencia. La repetición de experiencias permite que cada paso de interacción con el entorno impulse un paso de gradiente, mientras que REINFORCE invertía 1600 pasos en una sola actualización. El objetivo con bootstrap permite al crítico aprender a partir de transiciones individuales en lugar de retornos completos. Por último, el gradiente por trayectoria transmite directamente al actor el conocimiento del crítico sobre cómo cambia el valor con el par de torsión.

<!--en:f5188bbd-->
Antes de subir, las curvas bajan. Los episodios con los pares de torsión aleatorios del calentamiento obtienen un retorno cercano a $-1{,}200$; una vez que el actor toma el control, los retornos caen hasta unos $-1{,}600$ entre los 1500 y los 3000 pasos, peor que al azar, antes de empezar a subir. Dos comportamientos podrían tener un costo tan alto: el actor podría hacer girar el péndulo e incurrir en el costo de velocidad, o mantenerlo en la parte inferior e incurrir en el mayor costo angular. Para distinguirlos medimos qué le hace una política al péndulo: `behavior` ejecuta diez episodios e informa del retorno medio, la media de $\cos\vartheta$ (que vale $-1$ abajo y $1$ arriba) y la rapidez media $|\dot\vartheta|$. Tres controladores fijos sirven de referencia: par nulo, un controlador de giro que siempre empuja a favor del movimiento con par $2\,\mathrm{sign}(\dot\vartheta)$ y un controlador de amortiguamiento $-2\tanh(2\dot\vartheta)$ que se opone a todo movimiento.

<!--en:235802e8-->
Los comparamos con el actor de cada semilla tras 2000 pasos, en medio de la caída, y con un agente entrenado. Como cada ejecución fija su propia semilla, volver a entrenar una semilla durante 2000 pasos reproduce exactamente el inicio de la ejecución anterior. Medimos la acción media del actor, $c \tanh \mu_\theta(s)$:

<!--en:26768077-->
Tras 2000 pasos, todos los actores mantienen el péndulo cerca de la parte inferior, con $\cos\vartheta$ en torno a $-0.9$, y casi inmóvil, con una rapidez de alrededor de un radián por segundo o menos. Se comportan como el controlador de amortiguamiento, que obtiene la peor puntuación de las tres referencias, mientras que el agente entrenado mantiene el péndulo cerca de la parte superior. El controlador de giro logra un retorno similar con un movimiento muy distinto, rápido y con $\cos\vartheta$ cercano a cero, algo que ninguno de los actores muestra. Así pues, el actor aprende primero a amortiguar el balanceo, lo que deja el péndulo colgando en su posición más costosa, y solo más tarde aprende a inyectarle energía para impulsarlo hacia arriba. En las veinte ejecuciones, la acción media del actor tras 2000 pasos mantuvo el péndulo abajo del mismo modo. Una razón probable, que no hemos puesto a prueba por separado, es que un crítico aún inmaduro solo ha propagado los costos unos pocos pasos hacia adelante; a corto plazo, una acción modifica sobre todo los costos de velocidad y par, de modo que amortiguar parece lo mejor.

<!--en:bba4361e-->
La segunda curva aplica diez actualizaciones por paso de interacción con el entorno. Cruza $-200$ al cabo de entre 2400 y 4000 pasos de interacción, frente a entre 5400 y 11 200 con una actualización por paso, unas 2.5 veces menos. Su caída llega antes, cerca de los 1200 pasos, y desaparece para el paso 1600. Los pasos de interacción ahorrados tienen un costo computacional: hasta el cruce, la razón mayor requiere unas tres veces más pasos de gradiente, y la ejecución completa de 4000 pasos acumula 30 000 de ellos, aproximadamente 1.6 veces los 19 000 de la ejecución de 20 000 pasos. Una mayor razón de actualizaciones intercambia cómputo por interacción, justo el intercambio que necesita un brazo robótico. Por debajo de los 2400 pasos queda poco margen de mejora por esta vía, ya que los primeros 1000 pasos son aleatorios y un promedio de cinco episodios no puede alcanzar $-200$ antes del paso 2000. En tareas más difíciles, este intercambio tropieza con dos límites. Uno es la sobreestimación que analizamos a continuación. El otro es el *sesgo de primacía* (en inglés, primacy bias): una red actualizada muchas veces con sus primeras transiciones se ajusta tanto a ellas que aprende mal de los datos posteriores, y reiniciar las redes de vez en cuando manteniendo el búfer es un remedio habitual :cite:`Nikishin.Schwarzer.DOro.ea.2022`.

<!--en:0698b6c4-->
### Entropía y temperatura

<!--en:7fd7d762-->
Para ver qué hace la temperatura aprendida, la comparamos con un valor fijo $\beta = 0.2$, habitual en muchas implementaciones, en tres ejecuciones adicionales con una actualización por paso de interacción con el entorno:

<!--en:0ea71f26-->
La temperatura fija cruza $-200$ en el mismo intervalo de pasos que la aprendida, y ninguna de las dos cruzó antes de forma sistemática. A continuación mostramos las estimaciones de entropía de ambas frente al objetivo de $-1$ nat:

<!--en:abf9f08e-->
Con la temperatura aprendida, la entropía desciende de forma continua desde más de un nat hasta el objetivo y se mantiene cerca de él a partir de unos 15 000 pasos. Con $\beta = 0.2$ fija, cae a unas décimas de nat por debajo de cero mientras se aprende el impulso hacia arriba y luego vuelve a subir. Una vez que el péndulo se equilibra, el crítico es casi plano alrededor del mejor par de torsión, de modo que la dispersión cuesta poco valor: para un crítico cuadrático en la acción con curvatura $h$, la mejor gaussiana tiene varianza $\beta/h$ (ejercicio :exref:`ex_sac-quadratic-critic`), y un crítico más plano admite una política más ancha. A los 20 000 pasos el ascenso aún continúa, por lo que la entropía final con una temperatura fija depende de cuándo se detenga la ejecución. La temperatura de ambas configuraciones, en escala logarítmica:

<!--en:a9884e84-->
Hasta unos 10 000 pasos, la $\beta$ aprendida cae desde $1$ siguiendo una línea recta en escala logarítmica: es el paso de Adam, aproximadamente igual a la tasa de aprendizaje por actualización, mientras la entropía supera su objetivo. Se sitúa cerca de $0.2$ cuando las ejecuciones cruzan $-200$, próximo a la predicción de $0.17$ tras 6000 actualizaciones. Una vez que la entropía alcanza el objetivo, el descenso se frena y $\beta$ termina en unas pocas centésimas. Al reducir $\beta$ a medida que el crítico se aplana, la temperatura aprendida elimina la caída y el rebote de la entropía; no cambia la rapidez con que se aprende a controlar el péndulo.

<!--en:77760a16-->
Los retornos de entrenamiento provienen de la política estocástica, porque la entropía forma parte de lo que dicha política maximiza. También evaluamos la acción media $c\tanh\mu_\theta(s)$ de cada agente entrenado durante veinte episodios:

<!--en:03df6812-->
La acción media de cada agente obtiene un retorno de entre $-120$ y $-190$ aproximadamente, y muestrear de la política en su lugar cambia el retorno como máximo en unos diez puntos. La dispersión aprendida, dependiente del estado, mantiene la política aleatoria con un costo mínimo en retorno.

<!--en:45c7d4a9-->
### Calibración del crítico

<!--en:0ed24a86-->
El actor asciende por el gradiente de su crítico, de modo que los errores del crítico se convierten en errores del actor. Para comprobar si el mínimo de dos críticos cumple su cometido, comparamos la predicción en el primer estado de un episodio con lo que la política recoge después. Para cada agente ejecutamos veinte episodios estocásticos y registramos $\min_j Q_{w_j}(s_0, a_0)$ junto al retorno suave descontado obtenido, $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$, que es lo que predice un crítico suave. El retorno obtenido también incluye $-\beta \log \pi_\theta(a_0 \mid s_0)$, cuya media es $\beta$ veces la entropía en $s_0$, con una magnitud inferior a $0.1$ para estos agentes. Además se detiene en el paso 200, mientras que el crítico aplica bootstrap más allá del límite de tiempo y predice un retorno sin fin; la cola faltante equivale a $\gamma^{200} \approx 0.13$ veces el valor en el paso 200, que es cercano a cero para un péndulo equilibrado.

<!--en:adcf44e8-->
Para probar un crítico sin mínimo, entrenamos agentes con un solo crítico a diez actualizaciones por paso de interacción con el entorno, la configuración en la que los críticos gemelos aprendieron más rápido:

<!--en:4fb1bc40-->
Con esta razón, el crítico único alcanza $-200$ en el mismo intervalo de pasos que los críticos gemelos, así que el retorno no los distingue. La calibración sí:

<!--en:c817f4b7-->
El mínimo de los críticos gemelos queda por debajo del retorno obtenido en casi todas las ejecuciones y, como máximo, unos pocos puntos por encima en las demás. El crítico único predice más que el mínimo gemelo en todas las ejecuciones y más que el retorno obtenido en la mayoría. A lo largo de las veinte ejecuciones por configuración estos signos se mantuvieron tal como se indica, aunque el tamaño de las diferencias varió en decenas de puntos de una ejecución a otra. El mínimo evita, por tanto, la sobreestimación que muestra aquí un crítico único, si bien tiende a subestimar; en Pendulum ninguno de los dos efectos altera el retorno. El ejercicio :exref:`ex_sac-update-ratio` analiza si una mayor razón de actualizaciones hace que un crítico único sobreestime aún más.

<!--en:229aaa71-->
El control del péndulo se aprende ahora en unos pocos miles de pasos de interacción con el entorno, y una mayor razón de actualizaciones permite intercambiar cómputo por aún menos pasos. Sin embargo, cada transición sigue enseñándole al crítico un solo número, el objetivo de una regresión, e incluso con diez actualizaciones por paso el impulso hacia arriba requirió unos pocos miles de transiciones. Una persona que ha empujado un columpio unas cuantas veces puede predecir adónde irá a continuación. La :numref:`sec_model_based` plantea si un agente que aprende la física del péndulo a partir de sus transiciones puede planificar el impulso hacia arriba en unos pocos cientos.

<!--en:30ac03ff-->
## Resumen

<!--en:3d809c0c-->
SAC maximiza la suma de la recompensa y la entropía con un método actor-crítico off-policy. La evaluación suave de políticas añade $-\beta \log \pi$ al objetivo de bootstrap del crítico, y la mejora suave de políticas desplaza el actor hacia la proyección KL inversa de $e^{Q/\beta}$ mediante un gradiente por trayectoria a través del crítico. Una compresión mediante tanh mantiene las acciones acotadas, y su log-densidad requiere el término del cambio de variables, calculado en una forma estable. Los críticos gemelos con copias promediadas mediante Polyak evitan que el crítico sobreestime, y una temperatura aprendida mantiene la entropía en un valor objetivo en lugar de fijar una tasa de cambio entre recompensa y entropía. En Pendulum, SAC tarda entre cinco mil y once mil pasos de interacción con el entorno en levantar el péndulo con una actualización por paso, y unos tres mil con diez actualizaciones, entre uno y dos órdenes de magnitud menos que REINFORCE.

<!--en:2294243a-->
## Ejercicios

<!--en:06619925-->
1. **Entropía en el objetivo.** El término $-\beta \log \pi_\theta$ en la
   :eqref:`eq_sac_target` hace que el crítico valore la entropía obtenida en
   estados posteriores, mientras que la bonificación de entropía de la
   :numref:`sec_ppo` solo actúa en la pérdida del actor. Considere un estado
   inicial $s_0$ con dos acciones, L y R, ambas con recompensa $0$. La acción L
   lleva a un estado $s_L$ con una sola acción disponible, y la acción R lleva a
   un estado $s_R$ con $n$ acciones disponibles. Cada acción en $s_L$ y en
   $s_R$ tiene recompensa $0$ y termina el episodio.
    1. Según la :eqref:`eq_maxent_objective`, calcule los valores suaves
       óptimos de $s_L$ y $s_R$, así como la probabilidad óptima de R en $s_0$.
       Evalúe esa probabilidad para $n = 10$ y $\gamma = 0.99$. ¿Cómo depende
       de $\beta$?
    1. Suponga que el objetivo del crítico omite $-\beta \log \pi_\theta$,
       mientras que la pérdida del actor conserva $\beta \log \pi_\theta$. ¿A
       qué probabilidad de R converge el actor y qué función objetivo optimiza
       esta variante?
    1. La penalización KL de la :numref:`sec_regularized` con una referencia
       uniforme sobre las acciones disponibles en cada estado equivale a la
       bonificación de entropía salvo una constante. Repita el apartado a con
       esta penalización. ¿Por qué la constante cambia aquí la política óptima
       y por qué no la cambia en Pendulum?
   :exlabel:`ex_sac-entropy-in-target`

<!--en:35f1fb9f-->
1. [code] **Crítico cuadrático.** Cerca de su mejor acción $a^\star$, suponga
   que el crítico es cuadrático en una acción unidimensional,
   $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ con curvatura
   $h > 0$, y que la política es la gaussiana sin comprimir
   $\mathcal{N}(\mu, \sigma^2)$.
    1. Maximice $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ respecto a
       $\mu$ y $\sigma$. Demuestre que el maximizador es la distribución
       inclinada $e^{Q(s, \cdot)/\beta}/Z$, de modo que la proyección KL
       inversa de la :numref:`subsec_sac-soft-improvement` es exacta para esta
       familia.
    1. Demuestre que la política óptima pierde
       $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ para todo
       $h$.
    1. En el ejercicio :exref:`ex_regularized-identifiability`c de la
       :numref:`sec_regularized` se demostró, para una sola decisión, que
       cambiar la escala de la recompensa tiene el mismo efecto que dividir el
       coeficiente KL por el mismo factor. Demuestre que, en cualquier MDP,
       multiplicar cada recompensa por $k > 0$ conduce a la misma política
       óptima según la :eqref:`eq_maxent_objective` que dividir $\beta$ por
       $k$. ¿Por qué hay que reajustar un $\beta$ fijo cuando cambian las
       unidades de la recompensa?
    1. Considere el límite $\beta \to 0$. ¿Qué ocurre con $\sigma$? Cuando
       $\beta = 0$ y $\sigma_\theta = 0$, la pérdida de la
       :eqref:`eq_sac_actor` se convierte en
       $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$, la pérdida del actor
       determinista de DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`. ¿De dónde
       debe provenir la exploración de un agente así? ¿Cómo se relaciona este
       límite con el problema :exref:`ex_deep-rl-gaussian-score`b de la
       :numref:`sec_deeprl`?
    1. Multiplique cada recompensa por $10$ antes de que entre en el búfer,
       mantenga el retorno del episodio registrado sin cambiar de escala y
       entrene una semilla con el valor fijo $\beta = 0.2$ y otra con la
       temperatura aprendida. Use el apartado c para predecir cómo se comparan
       la entropía de la primera ejecución y el $\beta$ final de la segunda con
       las ejecuciones de la :numref:`subsec_sac-entropy`, y luego compruébelo.
       :citet:`Haarnoja.Zhou.Abbeel.ea.2018` muestran la sensibilidad de SAC con
       temperatura fija a la escala de la recompensa en su figura 3(b).
   :exlabel:`ex_sac-quadratic-critic`

<!--en:71252ca2-->
1. [code] **Entropía de la política comprimida.** Sean
   $u \sim \mathcal{N}(\mu, \sigma^2)$ y $a = c \tanh u$ con $c = 2$, como en
   `SquashedGaussianPolicy`.
    1. Use la :eqref:`eq_tanh_logdet` para demostrar que

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       En $\mu = 0$, ¿qué término crece con $\sigma$ y cuál disminuye?
    1. Evalúe $H$ en $\mu = 0$ para $\sigma \in \{0.1, 0.3, 1, 3\}$ como una
       esperanza sobre $u$, mediante Monte Carlo con `log_prob_u` o por
       cuadratura en $u$. ¿Cerca de qué $\sigma$ alcanza $H$ su máximo? Compare
       ese máximo con $\log 2c$, la entropía de la distribución uniforme en
       $[-c, c]$, que ninguna densidad en este intervalo supera.
    1. Construya una `SquashedGaussianPolicy` recién inicializada para
       Pendulum. Estime su entropía mediante Monte Carlo con `sample`,
       promediada sobre $1{,}000$ estados visitados bajo pares de torsión
       aleatorios uniformes, como en el calentamiento de `train_sac`. ¿Cuánto
       se acerca la estimación al valor del apartado b en $\mu = 0$ y
       $\sigma = 1$? ¿Qué salidas de la red recién inicializada en estos
       estados explican cualquier diferencia? Si la pérdida del actor
       conservara solo su término $\beta \log \pi_\theta$, ¿a qué valor se
       aproximaría la traza de entropía de la :numref:`subsec_sac-entropy`?

    *Adaptado de Berkeley CS 285,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    sección 3.3.*
   :exlabel:`ex_sac-squashed-entropy`

<!--en:59171369-->
1. **Off-policy sin cocientes.** El búfer de `train_sac` conserva cada
   transición de una ejecución, incluidas las $1{,}000$ acciones aleatorias
   uniformes del calentamiento, mientras que la :eqref:`eq_sac_target` y la
   :eqref:`eq_sac_actor` extraen acciones nuevas de la política actual.
    1. Una variante de `sac_step` sustituye $\tilde{a}'$ por la acción que la
       política recolectora tomó a continuación, en $s'$. ¿De qué política
       estima el valor el crítico en ese caso y qué mide el término
       $-\beta \log \pi_\theta(a' \mid s')$ en esa acción? ¿Qué cociente
       corregiría el objetivo y por qué no se puede calcular a partir de este
       búfer?
    1. Ambas pérdidas promedian sobre estados extraídos del búfer en lugar de
       la política actual. La proposición de la
       :numref:`subsec_sac-soft-improvement` mejora la política en cada estado.
       ¿Por qué no importa la ponderación de los estados en la maximización
       exacta por estado? ¿Por qué sí importa para una red de actor de
       capacidad limitada?
   :exlabel:`ex_sac-off-policy-without-ratios`

<!--en:e771d181-->
1. [code] **Fuerza restauradora de la matriz jacobiana.** ● En la pérdida del
   actor de la :eqref:`eq_sac_actor`, el término $\beta \log \pi_\theta$
   contiene $-\beta \log(1 - \tanh^2 u)$ para cada coordenada de la acción, con
   $u = \mu_\theta(s) + \sigma_\theta(s) z$.
    1. Use la :eqref:`eq_tanh_logdet_stable` para demostrar que este término
       aporta $2 \beta \tanh(u)\, \partial u / \partial \theta$ al gradiente de
       la pérdida. ¿En qué dirección desplaza a $u$ y cuán fuerte puede llegar
       a ser este empuje?
    1. Con diferenciación automática en float32, evalúe la derivada respecto a
       $u$ de la forma estable y de la expresión protegida
       `log(1 - tanh(u)**2 + 1e-6)` en $u \in \{3, 5, 7, 10, 20\}$, y compare
       ambas con $-2 \tanh u$. ¿A partir de qué $|u|$ pierde un actor entrenado
       con la expresión protegida el empuje del apartado a?
    1. Elimine `logdet` de `log_prob_u`. Demuestre que el término de entropía
       restante cambia la pérdida a razón de $-\beta/\sigma$ por unidad de
       $\sigma$ y no depende de $\mu$. ¿Por qué el término del crítico en la
       pérdida no puede frenar a $\sigma$ una vez que $u$ se satura? ¿Qué
       entropía indica la traza si $\sigma$ alcanza el límite de recorte $e^2$,
       y cómo se compara ese valor con la cota del problema
       :exref:`ex_sac-squashed-entropy`b?
    1. Vuelva a entrenar una semilla con el término eliminado. Registre la
       curva de retorno, la traza de entropía y la comprobación por cuadratura
       de `squashed_logp` aplicada a la densidad modificada. ¿Cuáles de las
       tres lecturas ponen de manifiesto el error?
   :exlabel:`ex_sac-jacobian-force`

<!--en:8fd00e6d-->
1. [code] **Razón de actualizaciones.** Las ejecuciones de la
   :numref:`subsec_sac-sample-efficiency` aplicaron una y diez actualizaciones
   por paso de interacción con el entorno.
    1. Entrene tres semillas con `utd=20` durante 3000 pasos de interacción con
       el entorno, con críticos gemelos y con un solo crítico. ¿Se produce el
       cruce antes que con diez actualizaciones por paso? Repita el experimento
       con `warmup=200`.
    1. Evalúe los agentes del apartado a con `calibration`. ¿Aumenta la brecha
       del crítico único al pasar de diez a veinte actualizaciones por paso?
       ¿Permanece el mínimo de los críticos gemelos en el retorno obtenido o
       por debajo de él?
    1. Cuente los pasos de gradiente que necesita cada ejecución antes de
       cruzar $-200$, con una, diez y veinte actualizaciones por paso. ¿Qué
       intercambia una razón más alta por pasos de interacción con el
       entorno y qué limita hasta dónde puede llegar ese intercambio?
   :exlabel:`ex_sac-update-ratio`

<!--en:be9a20d9-->
1. [extended] **Actor-crítico suave discreto.** ● Con un conjunto finito de
   acciones, la red de política produce las probabilidades
   $\pi_\theta(\cdot \mid s)$ mediante una función softmax, y cada crítico
   produce un valor por acción, al igual que la red Q de la :numref:`sec_dqn`
   :cite:`Christodoulou.2019`.
    1. Escriba el objetivo del crítico y la pérdida del actor con las
       esperanzas sobre $\tilde{a}'$ y $\tilde{a}$ calculadas de forma exacta
       mediante una suma sobre las acciones. ¿Qué partes de
       `SquashedGaussianPolicy` dejan de ser necesarias? ¿Por qué el gradiente
       del actor ya no requiere un crítico diferenciable respecto a la acción?
    1. ¿Por qué el objetivo $\bar{H} = -\dim \mathcal{A}$ de la temperatura
       automática de la :numref:`subsec_sac-temperature` carece de sentido para
       una política discreta y en qué intervalo debe situarse un objetivo para
       $|\mathcal{A}|$ acciones?
    1. Implemente el método en CartPole con críticos gemelos y objetivos de
       Polyak, y compare su retorno frente a los pasos de interacción con el
       entorno con `train_dqn` de la :numref:`sec_dqn` con el mismo presupuesto
       y las mismas semillas.
   :exlabel:`ex_sac-discrete`

<!--en:e28a5f88-->
[Discusiones](https://d2l.discourse.group/t/36805)

<!--en:dc7582ed-->
Control continuo: DDPG, TD3 y actor-crítico suave<br>**RL de entropía máxima · gradientes por trayectoria · jacobiano de la gaussiana comprimida · críticos gemelos · temperatura automática · razón de actualizaciones por dato**

<!--en:1f6db362-->
::: {.slide title="Por qué el control continuo necesita repetición de experiencias y pendientes por trayectoria"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:6f63e2a0-->
- **Por qué DQN no se aplica directamente:** Con pares de torsión continuos $u \in [-2, 2]$, evaluar $\max_{u'} Q_w(s', u')$ dentro de cada objetivo de Bellman requiere resolver un problema de optimización interno en cada paso.

<!--en:6169a044-->
- **Actor por trayectoria y repetición de experiencias:** Se conservan el búfer de repetición y las redes objetivo de DQN, y se entrena un actor $\tilde{a}_\theta(s, z)$ para ascender directamente por $\partial Q_w(s, a)/\partial a$, lo que reduce el costo de muestras en Pendulum de $\sim 300{,}000$ a $\sim 3{,}000$ pasos.

<!--en:df56e321-->
::: {.slide title="De DDPG y TD3 al actor-crítico suave (SAC)"}

<!--en:ea151974-->
[Evolución algorítmica]{.kicker}

<!--en:211a39bd-->
- **DDPG (2016):** Actor determinista $\mu_\theta(s)$ y un único crítico $Q_{w^-}$; frágil porque el actor explota picos estrechos de error del crítico.

<!--en:55a8cd3c-->
- **TD3 (2018):** Añade **críticos gemelos** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ para eliminar el sesgo de maximización al alza, pero aún depende de ruido de exploración ad hoc.

<!--en:ef4f305d-->
- **SAC (2018):** Combina críticos gemelos con un **actor gaussiano comprimido estocástico** y una recompensa de entropía máxima $-\beta \log \pi_\theta$.

<!--en:2a328e2a-->
::: {.slide title="El objetivo del aprendizaje por refuerzo de entropía máxima"}

<!--en:9b0446a6-->
[RL de entropía máxima]{.kicker}

<!--en:e39250ce-->
- **Temperatura $\beta > 0$:** Fija la tasa de cambio en unidades de recompensa por nat de entropía diferencial $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$.

<!--en:b48f45ca-->
- **Crédito por entropía futura:** Incluir $\beta H(\pi(\cdot \mid s'))$ en el objetivo del crítico recompensa las acciones que conducen a estados futuros con alta entropía y múltiples opciones.

<!--en:fb0d5ed6-->
::: {.slide title="Dos acciones a mano: valores suaves exactos con una sola muestra"}

<!--en:21490583-->
[Intuición concreta]{.kicker}

<!--en:2ce78d51-->
Se considera un único estado con dos acciones de valor $Q = (1, 0)$ a temperatura $\beta = 0.5$. Según §{sec_regularized}, el óptimo inclinado es $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ con valor suave $\beta \log(e^2 + 1) = 1.063$:

<!--en:ddd39126-->
**Propiedad de varianza cero en $\pi^\star$:** En el óptimo inclinado $\pi^\star(a) = e^{Q(a)/\beta}/Z$, la expresión suave $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ toma **exactamente el mismo valor para toda acción $a$**.

<!--en:a4494992-->
::: {.slide title="Evaluación suave de políticas: una acción nueva en el objetivo"}

<!--en:aff7f43d-->
[Evaluación suave de políticas]{.kicker}

<!--en:b94e2eb0-->
- **Sin cocientes de importancia:** La transición $(s, a, r, s')$ se extrae del búfer de repetición, mientras que la continuación $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ se muestrea *de nuevo* con la política actual.

<!--en:5cce934f-->
- **Garantía de contracción:** La evaluación suave de políticas exacta es una $\gamma$-contracción cuando las recompensas y las entropías están acotadas.

<!--en:0a78767d-->
::: {.slide title="Mejora suave de políticas mediante proyección KL inversa"}

<!--en:6e8f02fe-->
[Mejora suave de políticas]{.kicker}

<!--en:76eb3867-->
En cada estado $s$, maximizar $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ equivale a minimizar la **divergencia KL inversa** respecto a la distribución de Boltzmann $e^{Q_w(s, \cdot)/\beta} / Z(s)$:

<!--en:72ad1e5b-->
- **Búsqueda de modas:** Cuando $Q_w(s, \cdot)$ tiene dos picos separados, minimizar la divergencia KL inversa $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ penaliza colocar masa de probabilidad en el valle entre ambos, de modo que una política unimodal se fija limpiamente en un solo pico.

<!--en:52946d31-->
- **Reparametrización (gradiente por trayectoria):** Escribir $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ hace que $\nabla_\theta L_\pi(\theta)$ fluya directamente a través de $\partial Q_w(s, a) / \partial a$ mediante la regla de la cadena.

<!--en:a9e3f451-->
- **Teorema de mejora suave de políticas:** Si la proyección KL inversa de cada estado mejora a $\pi_{\textrm{old}}$, entonces $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ se cumple en todos los estados $s$.

<!--en:d66c160e-->
::: {.slide title="Por qué el recorte brusco rompe el gradiente por trayectoria"}

<!--en:1a02c719-->
[Acciones continuas acotadas]{.kicker}

<!--en:4f72deb8-->
- **Por qué falla el recorte brusco:** Para $|u| > c$, $\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ anula el gradiente por trayectoria del actor, y acumular la masa de las colas en $\pm c$ deja indefinida la densidad continua $\log \pi(a \mid s)$.

<!--en:35b3cbdc-->
- **Gaussiana comprimida suave:** Muestrear $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ y fijar $a = c\tanh(u) \in (-c, c)$ mantiene $da/du = c(1 - \tanh^2 u) > 0$ en todo el dominio.

<!--en:f26f37a7-->
::: {.slide title="El jacobiano del cambio de variables con tanh"}

<!--en:adc8d257-->
[Deducción de la densidad]{.kicker}

<!--en:f135fbf4-->
- Como $a_i = c \tanh(u_i)$ comprime los intervalos cerca de los extremos $\pm c$ según el factor jacobiano $da_i / du_i = c(1 - \tanh^2 u_i)$, la conservación de la probabilidad $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ produce:
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$

<!--en:699f940c-->
- Cerca de $a = \pm 2$, comprimir la cola superior de $u$ produce un pico de densidad en la frontera; omitir el jacobiano pasa por alto esta acumulación e integra a $1.13 \neq 1$.

<!--en:0e9ec8e3-->
::: {.slide title="Implementación de la política gaussiana comprimida"}

<!--en:927d2e90-->
[Implementación de la política]{.kicker}

<!--en:99758412-->
`SquashedGaussianPolicy` envuelve un tronco ReLU de 2 capas y cabezales de media y logaritmo de la desviación estándar dependientes del estado (`state_std=True`), y calcula $\log \pi(a \mid s)$ directamente a partir de la muestra previa a la compresión $u$ sin invocar `arctanh`:

<!--en:cbfb6e63-->
::: {.slide title="Implementación de la política gaussiana comprimida (cont.)"}

<!--en:927d2e90-2-->
[Implementación de la política]{.kicker}

<!--en:4e5c3e98-->
Cambio de variables: `log_prob_u` evalúa la muestra previa a la compresión $u$, y `sample` extrae una acción reparametrizada con su log-probabilidad:

<!--en:6f38d51d-->
::: {.slide title="Implementación de la política gaussiana comprimida (actuación)"}

<!--en:927d2e90-3-->
[Implementación de la política]{.kicker}

<!--en:286a115b-->
Al actuar en el entorno se reciben estados de NumPy: `_draw` muestrea $u$ del cabezal con el ruido de `rng`, y `act` lo comprime:

<!--en:503b5857-->
::: {.slide title="Implementación de la política gaussiana comprimida (actuación, cont.)"}

<!--en:927d2e90-4-->
[Implementación de la política]{.kicker}

<!--en:855b5fe8-->
`act_logp` devuelve además $\log \pi(a \mid s)$, y `act_greedy` comprime la media para la evaluación:

<!--en:e70decf0-->
::: {.slide title="Log-determinante numéricamente estable y comprobación por cuadratura"}

<!--en:16100594-->
[Precisión numérica]{.kicker}

<!--en:3dbc339e-->
En `float32`, $\tanh(u)$ se redondea a $1.000000$ para $|u| \ge 10$, lo que da $\log(1 - \tanh^2 u) = -\infty$ (mientras que una protección directa con $+10^{-6}$ se estanca en $-13.82$ y anula el gradiente restaurador $-2\tanh u$). La reescritura algebraica elimina la cancelación catastrófica:

<!--en:6b9ddb5d-->
::: {.slide title="Críticos gemelos y redes objetivo con promediado de Polyak"}

<!--en:5dd2ff1d-->
[Arquitectura de los críticos]{.kicker}

<!--en:b5770f1d-->
- **Clipped Double-Q (críticos gemelos):** Como un actor que asciende según $\nabla_a Q_w(s, a)$ busca sistemáticamente acciones sobreestimadas, SAC entrena dos críticos independientes $Q_{w_1}, Q_{w_2}$ y toma su **mínimo punto a punto** tanto en el objetivo como en la pérdida del actor:
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

<!--en:e060fc71-->
- **Promediado de Polyak ($\nu = 0.005$):** En lugar de saltos bruscos cada $250$ pasos, los pesos objetivo se desplazan gradualmente tras cada actualización: $w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$ (vida media $\ln 2 / \nu \approx 139$ actualizaciones).

<!--en:15576e8a-->
::: {.slide title="Ajuste automático de la temperatura por descenso de gradiente dual"}

<!--en:c830629f-->
[Restricción de entropía]{.kicker}

<!--en:3877a89e-->
- **Entropía objetivo $\bar{H} = -\dim(\mathcal{A})$:** Impone $-1.0\text{ nat}$ en Pendulum con independencia de la escala de las recompensas.

<!--en:654b0ab0-->
- **Bucle de retroalimentación automático:** Con $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$, un exceso de aleatoriedad ($\hat{H} > \bar{H}$) reduce $\log\beta$, mientras que una entropía baja ($\hat{H} < \bar{H}$) aumenta $\log\beta$.

<!--en:8be8012b-->
::: {.slide title="El contenedor SoftActorCritic y las funciones de pérdida"}

<!--en:d5663700-->
[Componentes modulares]{.kicker}

<!--en:2dcea2e4-->
`SoftActorCritic` agrupa el actor gaussiano comprimido, los críticos gemelos de valor de acción $Q_{w_1}, Q_{w_2}$ (que reciben el vector concatenado $[s, a] \in \mathbb{R}^4$), sus copias objetivo de Polyak y $\log \beta$:

<!--en:556bceaf-->
::: {.slide title="Ejecución de un paso completo de actualización de SAC" layout="tight" only="pytorch"}

<!--en:61ab2693-->
[El paso de actualización]{.kicker}

<!--en:51b6823b-->
Cada llamada a `sac_step` ajusta por regresión ambos críticos hacia el objetivo suave compartido del mínimo de los críticos gemelos $y$, actualiza el actor mediante el gradiente por trayectoria de $\beta \log \pi_\theta - \min_j Q_{w_j}$, actualiza $\log \beta$ para que la entropía de la política siga a $\bar{H} = -1$ y combina las redes objetivo con $\nu = 0.005$:

<!--en:291e231e-->
::: {.slide title="Ejecución de un paso completo de actualización de SAC (cont.)" layout="tight" only="pytorch"}

<!--en:61ab2693-2-->
[El paso de actualización]{.kicker}

<!--en:c495f3c8-->
El paso de temperatura ajusta $\log \beta$ para acercar la entropía de la política a su objetivo, y el promediado de Polyak desplaza gradualmente los críticos objetivo:

<!--en:2dd30582-->
::: {.slide title="Ejecución de un paso completo de actualización de SAC" layout="tight" only="jax"}

<!--en:61ab2693-3-->
[El paso de actualización]{.kicker}

<!--en:51b6823b-2-->
Cada llamada a `sac_step` ajusta por regresión ambos críticos hacia el objetivo suave compartido del mínimo de los críticos gemelos $y$, actualiza el actor mediante el gradiente por trayectoria de $\beta \log \pi_\theta - \min_j Q_{w_j}$, actualiza $\log \beta$ para que la entropía de la política siga a $\bar{H} = -1$ y combina las redes objetivo con $\nu = 0.005$:

<!--en:31bd7697-->
::: {.slide title="Ejecución de un paso completo de actualización de SAC (cont.)" layout="tight" only="jax"}

<!--en:61ab2693-4-->
[El paso de actualización]{.kicker}

<!--en:c495f3c8-2-->
El paso de temperatura ajusta $\log \beta$ para acercar la entropía de la política a su objetivo, y el promediado de Polyak desplaza gradualmente los críticos objetivo:

<!--en:1b95cb3b-->
::: {.slide title="El bucle de entrenamiento continuo off-policy"}

<!--en:b0a65151-->
[Bucle de entrenamiento]{.kicker}

<!--en:c1aad572-->
Tras `warmup = 1000` pasos aleatorios uniformes, `train_sac` ejecuta `utd` (**razón de actualizaciones por dato**) pasos de gradiente por cada paso de interacción con el entorno, lo que permite intercambiar cómputo por interacción real:

<!--en:db5e9a83-->
::: {.slide title="El bucle de entrenamiento continuo off-policy (cont.)"}

<!--en:b0a65151-2-->
[Bucle de entrenamiento]{.kicker}

<!--en:d6de6c4d-->
Cada paso de interacción con el entorno ejecuta una acción (uniforme durante el calentamiento), almacena la transición y aplica `utd` actualizaciones; al final de cada episodio se registran el retorno, la entropía y $\beta$:

<!--en:87ff1839-->
::: {.slide title="Eficiencia muestral en Pendulum: UTD 1 frente a UTD 10"}

<!--en:a7187495-->
[Eficiencia muestral]{.kicker}

<!--en:b12ed616-->
- **1 actualización por paso (`UTD 1`):** Cruza $-200$ en **$5{,}400$ a $11{,}200$ pasos** en 20 semillas ($5{,}400$-$6{,}600$ en las tres mostradas), casi $50\times$ menos pasos que REINFORCE.

<!--en:d96b3565-->
- **10 actualizaciones por paso (`UTD 10`):** Cruza $-200$ en **$2{,}400$ a $4{,}000$ pasos** en 20 semillas ($2{,}400$-$2{,}600$ en las tres mostradas, cerca del suelo de $2{,}000$ pasos de calentamiento y ventana), a cambio de $\sim 3\times$ más pasos de gradiente hasta el cruce.

<!--en:089ce766-->
::: {.slide title="Diagnóstico de la caída inicial del retorno: amortiguar antes de impulsar"}

<!--en:0ef4395b-->
[Análisis del comportamiento]{.kicker}

<!--en:3782b1e8-->
¿Por qué caen los retornos desde los $-1{,}200$ de la política aleatoria hasta $-1{,}700$ en torno al paso $2{,}000$ antes de subir a $-170$? Comparar el actor en el paso $2{,}000$ con tres controladores analíticos explica la caída:

<!--en:0d4228ff-->
**Fase de amortiguamiento miope:** En el paso $2{,}000$, el crítico aún inmaduro solo ha propagado las recompensas unos pocos pasos hacia adelante, donde predomina reducir el costo de velocidad angular $0.1\dot\vartheta^2$. Por tanto, el actor **amortigua el movimiento** ($|\dot\vartheta| < 1\text{ rad/s}$) y deja el péndulo inmóvil en la parte inferior ($\cos\vartheta \approx -0.93$, con un costo de $\pi^2 \approx 9.9$ por paso) hasta que se propaga el valor del impulso hacia arriba a varios pasos.

<!--en:3d5c2b80-->
::: {.slide title="Dinámica de la entropía de la política: beta aprendida frente a fija"}

<!--en:9e35e966-->
[Trayectoria de la entropía]{.kicker}

<!--en:ff697da5-->
- **$\beta$ aprendida (azul):** Lleva suavemente la entropía de la política desde unos $+1.3\text{ nats}$ hasta el objetivo $\bar{H} = -1.0\text{ nat}$ y la mantiene plana a partir de los $15{,}000$ pasos.

<!--en:9c5bcf97-->
- **$\beta = 0.2$ fija (naranja):** La entropía cae a unas décimas de nat por debajo de cero durante el aprendizaje del impulso hacia arriba y luego **rebota hacia arriba** al dominar el equilibrio, ya que un crítico equilibrado tiene una curvatura $h$ plana y la varianza gaussiana óptima de un crítico cuadrático escala como $\sigma^2 = \beta / h$.

<!--en:24f4b275-->
::: {.slide title="Trayectoria de la temperatura dual y costo del muestreo" layout="tight"}

<!--en:ebde68c7-->
[Temperatura y evaluación]{.kicker}

<!--en:a8e6633d-->
- **Decaimiento log-lineal:** Mientras $\hat{H} > -1$, Adam reduce $\log \beta$ en su tasa de aprendizaje $\approx 3 \times 10^{-4}$ por actualización, lo que coincide con el valor predicho $e^{-1.8} \approx 0.17$ tras $6{,}000$ actualizaciones ($7\text{k}$ pasos de interacción) antes de estabilizarse cerca de $0.03$.

<!--en:8a2dbc78-->
::: {.slide title="Trayectoria de la temperatura dual y costo del muestreo (cont.)" layout="tight"}

<!--en:ebde68c7-2-->
[Temperatura y evaluación]{.kicker}

<!--en:7d15b2bb-->
- **Exploración sin costo en la convergencia:** Comparar la acción media determinista $c\tanh\mu_\theta(s)$ frente al muestreo estocástico muestra que la dispersión dependiente del estado cuesta como máximo $\sim 10$ puntos de retorno.

<!--en:69256d1a-->
::: {.slide title="Calibración del crítico: mínimo gemelo frente a crítico único"}

<!--en:b9106305-->
[Calibración de valores]{.kicker}

<!--en:6d78db23-->
Comparar la predicción en el estado inicial $\min_j Q_{w_j}(s_0, a_0)$ con el retorno suave descontado obtenido en 200 pasos $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ revela qué evita el mínimo de los críticos gemelos:

<!--en:2ef729ed-->
Aunque ambos alcanzan $-200$ en Pendulum, el **crítico único sobreestima sistemáticamente** el retorno suave real en casi todas las semillas, mientras que el **mínimo gemelo** queda por debajo del retorno obtenido en casi todas las ejecuciones (como máximo unos pocos puntos por encima).

<!--en:b104f0fc-->
::: {.slide title="Repaso de conceptos: límites, curvatura y fuerzas jacobianas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:29bcd7d9-->
Preguntas sobre los mecanismos matemáticos de SAC:

<!--en:a43955d3-->
1. **Límite determinista:** Si se fijan la temperatura $\beta = 0$ y la desviación estándar de la política $\sigma_\theta = 0$ en la pérdida del actor y el objetivo de críticos gemelos de SAC, ¿qué algoritmo se recupera y cómo debe explorar?

<!--en:a1fcfdf0-->
2. **Cambio de escala de la recompensa:** Si se multiplican todas las recompensas de Pendulum por $10$, ¿cómo debe cambiar $\beta$ para dejar inalterada la política óptima exacta $\pi^\star$ y cómo responde el ajuste automático de temperatura?

<!--en:f67053a0-->
3. **Fuerza restauradora del jacobiano:** Con $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$, ¿cuál es $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ en la pérdida del actor y qué ocurre si se usa la fórmula protegida $\log(1 - \tanh^2 u + 10^{-6})$ en $u = 12$ con `float32`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:7ecb603d-->
1. La pérdida del actor se convierte en $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$: **DDPG con los críticos gemelos de TD3**. Como la política es determinista, debe añadirse ruido externo a las acciones durante la recogida de datos.

<!--en:aad6789f-->
2. Cambiar la escala $r \to 10r$ requiere **$\beta \to 10\beta$** para que $r/\beta$ permanezca invariante; el ajuste automático de temperatura se estabiliza por sí solo en una $\beta$ $10\times$ mayor porque $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ solo depende de la entropía.

<!--en:a69fac6c-->
3. La derivada exacta es **$+2\beta \tanh(u)$**, que empuja de vuelta hacia $0$ las activaciones saturadas $u$ previas a la compresión; en `float32` con $u = 12$, $1 - \tanh^2(12)$ sufre subdesbordamiento a $0$, por lo que la derivada de la fórmula protegida se anula a **$0$**.

<!--en:b0e32c95-->
::: {.slide title="Resumen: componentes y funciones del actor-crítico suave"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a0b98ceb-->
| Componente de SAC | Expresión matemática | Problema resuelto | Efecto medido en Pendulum |

<!--en:1fe5cca1-->
| **Objetivo suave del crítico** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | Estimación de valor off-policy sin cocientes de importancia | Evalúa recompensa + entropía futura con 1 nueva muestra $\tilde{a}'$ |

<!--en:946fa5b5-->
| **Pérdida del actor por trayectoria** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | Alta varianza de los gradientes de función score | Pendiente directa $\partial Q / \partial a$; $\sim 50\times$ menos pasos que REINFORCE |

<!--en:cb175832-->
| **Log-determinante jacobiano de tanh** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | Densidad indefinida y gradientes muertos del recorte brusco | La densidad integra a $1.000000$ sin subdesbordamiento en `float32` |

<!--en:3cf2f648-->
| **Críticos gemelos + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$, $w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | Sesgo de maximización continuo al ascender el actor por $Q$ | Mantiene los valores suaves predichos iguales o inferiores a los retornos obtenidos en casi todas las ejecuciones |

<!--en:55257f7e-->
| **Temperatura dual ($\beta$)** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | Sensibilidad de una $\beta$ fija a la escala de recompensa y la curvatura del crítico | Fija la entropía de la política en $\bar{H} = -1\text{ nat}$ al aplanarse el crítico |
