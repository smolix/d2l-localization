<!--en:ce329911-->
# Regiones de confianza y Proximal Policy Optimization

<!--en:25d8cdf3-->
Los agentes de la :numref:`sec_deeprl` y la :numref:`sec_actorcritic` recopilan ocho episodios, dan un solo paso de gradiente y descartan el lote. Cuando el agente ya equilibra bien el poste, esos ocho episodios suponen cuatro mil pasos de experiencia, y toda esa información se destina a una única actualización. Además, el paso no tiene protección: nada impide que una actualización grande desplace mucho la política, y el siguiente lote se recopila entonces con la política que haya resultado de esa actualización. ¿Podemos dar varios pasos sobre un mismo lote y hasta dónde pueden llegar?

<!--en:c14d7554-->
La respuesta parte de un hecho sobre los parámetros. Un mismo cambio en los parámetros puede dejar el comportamiento de una política casi intacto o alterarlo por completo según el punto de partida, de modo que el tamaño de paso en el espacio de parámetros no controla la magnitud que importa: el cambio en el comportamiento. En 2015, John Schulman y sus colaboradores decidieron controlar directamente ese cambio. Trust Region Policy Optimization (TRPO) acota la divergencia entre la distribución de acciones anterior y la nueva en los estados visitados, a partir de un teorema sobre cuánta mejora garantiza un paso así :cite:`Schulman.Levine.Abbeel.ea.2015`. Dos años después, Proximal Policy Optimization (PPO) sustituyó la restricción por un objetivo recortado que cualquier optimizador de gradiente puede ejecutar :cite:`Schulman.Wolski.Dhariwal.ea.2017`. PPO se convirtió en el método de gradiente de política de referencia, desde robots simulados hasta el ajuste fino (en inglés, fine-tuning) de modelos de lenguaje con retroalimentación humana :cite:`ouyang2022training`.

<!--en:4bd21aa9-->
En esta sección construimos ambos métodos. Una política de dos acciones muestra por qué la distancia entre parámetros no es la magnitud adecuada. Después, un cambio de medida permite evaluar una nueva política a partir de un lote recopilado con la anterior, de manera exacta pero con una varianza que crece con la longitud del episodio; conservar una sola razón por paso hace que la reutilización resulte viable. Un lema breve indica qué deja fuera esa aproximación; TRPO acota el error y PPO lo recorta. A continuación medimos en CartPole cuántos pasos de interacción con el entorno ahorra la reutilización, qué falla sin el recorte y qué indicadores conviene vigilar mientras se entrena una política.

<!--en:3cf86ce2-->
`torch.set_num_threads(1)` evita que PyTorch reparta los pequeños productos matriciales de estas redes entre muchos núcleos, lo que solo los ralentiza.

<!--en:f0b46d65-->
## Espacio de parámetros frente a espacio de políticas

<!--en:68a69362-->
Dado que actualizamos los parámetros de la política, conviene preguntarse qué efecto tiene una actualización de parámetros sobre la propia política. Una familia de políticas con un único parámetro $\theta$ y dos acciones responde a esta pregunta; el ejemplo procede de las clases de Joshua Achiam sobre optimización de políticas :cite:`Achiam.2017`. Sea

<!--en:06fce596-->
Consideremos dos actualizaciones de parámetros del mismo tamaño, $\Delta\theta = 2$, desde dos puntos de partida distintos:

<!--en:41f12ca0-->
La primera actualización lleva al agente de la indiferencia entre las dos acciones a una marcada preferencia por una de ellas. La segunda no produce ningún cambio apreciable para un observador del agente. La pendiente de la aplicación del parámetro a la política explica por qué: $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ vale $0.25$ en $\theta=0$ y aproximadamente $0.0025$ en $\theta=6$. La :numref:`fig_rl-policy-vs-parameter` muestra ambas actualizaciones.

<!--en:439d7b8b-->
![Dos actualizaciones de parámetros del mismo tamaño, $\Delta\theta = 2$. Izquierda: la aplicación $\pi_\theta(a{=}1) = \sigma(\theta)$ con ambas actualizaciones y las pendientes en sus puntos de partida. Derecha: las dos distribuciones de acciones antes y después de cada actualización.](../img/mdl-rl-policy-vs-parameter.svg)

<!--en:69ba2222-->
Esta diferencia vuelve frágil el entrenamiento on-policy. Una actualización grande y ruidosa cerca de $\theta=0$ puede empujar la política hacia la saturación. Allí, la acción elegida con frecuencia tiene un score casi nulo, $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ en $\theta = 6$, mientras que la otra acción tiene un score cercano a $-1$, pero solo se muestrea una vez cada cuatrocientos pasos. Los lotes on-policy posteriores aportan entonces muy poca información para revertir la actualización. Limitar la longitud euclidiana del paso de los parámetros no evita este problema, porque una misma longitud resulta inofensiva en $\theta = 6$ y drástica en $\theta = 0$.

<!--en:228f8a52-->
Por tanto, una actualización debe limitar una distancia entre políticas en lugar de entre parámetros. Dentro de ese límite, el optimizador puede dar un paso largo en los parámetros allí donde la política apenas cambia y, como veremos, puede dar varios pasos sobre el mismo lote.

<!--en:75835b54-->
## Muestreo por importancia

<!--en:e8f55151-->
### El cambio de medida

<!--en:cf9be377-->
Todos los estimadores desde la :numref:`sec_policygradient` han utilizado trayectorias muestreadas de la política actual, por lo que un lote quedaba inservible tras un solo paso de gradiente. Supongamos, en cambio, que una política anterior $\pi_{\theta_{\textrm{old}}}$ recopiló el lote. ¿Puede indicarnos aún qué rendimiento obtiene una política actualizada $\pi_\theta$?

<!--en:3430e6e4-->
El muestreo por importancia (en inglés, importance sampling) ofrece una respuesta exacta. Para cualquier función $f$ de las trayectorias,

<!--en:c2e5ddd8-->
expresión válida siempre que toda trayectoria que pueda producir la nueva política tenga probabilidad positiva bajo la anterior. Las políticas softmax cumplen esta condición, porque nunca asignan probabilidad cero a una acción. Aplicada con $f = R$, el retorno, la identidad reescribe la función objetivo como una esperanza bajo la política *anterior*:

<!--en:76377c36-->
Así, los datos de la política anterior, con cada trayectoria ponderada por su razón de verosimilitudes (en inglés, likelihood ratio), estiman sin sesgo el retorno de la nueva política. La probabilidad de una trayectoria es el producto de la probabilidad del estado inicial, las probabilidades de acción de la política y las probabilidades de transición del entorno, como en la :numref:`sec_policygradient`. En el cociente todo se cancela salvo la política, de modo que el peso no requiere ningún modelo del entorno:

<!--en:f9631363-->
### El producto explosivo

<!--en:1d382c4e-->
El estimador es insesgado, pero su varianza crece con la longitud del episodio. Consideremos una política que ignora el estado, recopila datos con $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ y se evalúa en $\pi_\theta = (0.6, 0.4)$. Cada factor de la :eqref:`eq_traj_ratio` vale $1.2$ o $0.8$ con igual probabilidad, por lo que su media es $1$ y la media de los cuadrados es $(1.44 + 0.64)/2 = 1.04$. Los factores de distintos pasos son independientes, de modo que el peso de trayectoria $W_T$ de un episodio de $T$ pasos tiene media $1$ y varianza

<!--en:678133ff-->
que vale aproximadamente $0.5$ para $T = 10$, alrededor de $50$ para $T = 100$ y cerca de $3 \times 10^8$ para los $500$ pasos de CartPole. Por consiguiente, una política que difiera de la política que generó los datos en diez puntos porcentuales por decisión no se puede evaluar a partir de episodios completos de CartPole: un puñado de trayectorias con pesos muy altos domina la estimación.

<!--en:d612b3c6-->
### El objetivo sustituto por paso

<!--en:c1d6140a-->
La recompensa en el paso $t$ solo depende de las acciones tomadas hasta el paso $t$, por lo que la corrección exacta únicamente necesita las razones $\rho_0 \cdots \rho_t$ para esa recompensa, donde

<!--en:f159741f-->
El producto $\rho_0 \cdots \rho_{t-1}$ de las razones anteriores corrige los estados: transforma la distribución de $s_t$ bajo la política anterior en la de la nueva política. Al descartarlo y conservar solo $\rho_t$ para la acción en $s_t$, se obtiene un peso cuya varianza deja de crecer con $t$. Esta única aproximación evalúa las acciones de la nueva política en los estados de la política anterior. Con una estimación de ventaja $\hat{A}_t^i$ para el paso $t$ de la trayectoria $i$, el *objetivo sustituto* (en inglés, surrogate objective) resultante promedia sobre los $N = \sum_i T_i$ pasos de un lote de $n$ trayectorias:

<!--en:501820c4-->
El código calcula el promedio sobre pasos en lugar de sobre trayectorias, lo que convierte la restricción de divergencia que veremos más abajo en una media sobre estados. En $\theta = \theta_{\textrm{old}}$, toda razón vale uno y $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, por lo que el gradiente de $\hat{L}$ en ese punto apunta en la misma dirección que el estimador de la :numref:`sec_baselines`: cada score ponderado por su ventaja, sin el factor $\gamma^t$, tal como hacen todas las implementaciones desde entonces. Con las ventajas estandarizadas a media cero, $\hat{L}(\theta_{\textrm{old}}) = 0$ exactamente. Lejos de $\theta_{\textrm{old}}$, el objetivo sustituto pierde exactitud, y la siguiente pregunta es hasta qué punto podemos confiar en él.

<!--en:7422edf9-->
## Regiones de confianza

<!--en:4d13198d-->
### El lema de la diferencia de rendimiento

<!--en:34b34a38-->
El objetivo sustituto evalúa las acciones de la política nueva en los estados de la política anterior. Para ver qué cambia esta sustitución, comparamos ambos retornos de forma exacta. Denotemos por $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ la ventaja de la política anterior: cuánto mejor es la acción $a$ que el promedio de esa política en $s$ cuando esta continúa actuando después. El siguiente lema se cumple para episodios que terminan en un estado terminal y para tareas continuas con $\gamma < 1$. Las ejecuciones en CartPole aplican bootstrap en el límite de tiempo de 500 pasos, como en la :numref:`sec_deeprl`, de modo que el objetivo que optimizan es el continuo.

<!--en:5b04c238-->
**Proposición** (lema de la diferencia de rendimiento, :citet:`Kakade.Langford.2002`).

<!--en:bd822cb5-->
**Demostración.** Escribamos $V$ en lugar de $V^{\pi_{\theta_{\textrm{old}}}}$. A lo largo de cualquier trayectoria, la suma $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ es telescópica: los términos interiores de $V$ se cancelan por pares, y el último es cero en un estado terminal o tiende a cero cuando $t \to \infty$ si $\gamma < 1$. Lo que queda es $R(\tau) - V(s_0)$. Tomemos ahora esperanzas bajo $\tau \sim P(\cdot;\, \theta)$. Dado $(s_t, a_t)$, la esperanza de $r_t + \gamma V(s_{t+1})$ respecto al estado siguiente es $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$, por la ecuación de Bellman de la política anterior, de modo que el término del paso $t$ pasa a ser $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$. En el otro miembro, $\mathbb{E}[R(\tau)] = J(\theta)$ y $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$, porque ambas políticas extraen $s_0$ de la misma distribución inicial. $\blacksquare$

<!--en:f63c44e4-->
El lema indica que la mejora de la política nueva es la suma de las ventajas de la política anterior a lo largo de las trayectorias de la política nueva. Al agrupar sus términos por estado, la comparación con el objetivo sustituto resulta exacta. Sea $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ la distribución descontada de ocupación de estados de la :numref:`sec_policygradient`, es decir, la distribución de los estados que visita una política con el paso $t$ ponderado por $\gamma^t$. Entonces

<!--en:48b5d6d8-->
El objetivo sustituto calcula esta suma con la ocupación de la política anterior $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ en lugar de la nueva; esa sustitución es su único error. Este error depende de cuánto cambie la distribución de estados, y eso depende de cuánto cambie la política, no de cuánto se desplacen los parámetros.

<!--en:ca147fd1-->
### La cota de mejora monótona

<!--en:2baeefc1-->
Al reemplazar la ocupación en la ecuación anterior obtenemos la versión poblacional del objetivo sustituto,

<!--en:38aa694e-->
de la cual $\hat{L}$ es la estimación muestral, sin el factor $\gamma^t$. Como la ventaja de la política anterior tiene media cero en todo estado, $\bar{L}(\theta_{\textrm{old}}) = 0$. ¿Cuánto puede desplazarse $\theta$ antes de que $\bar{L}$ deje de predecir la mejora? La respuesta es una cota en función del mayor cambio de la distribución de acciones en cualquier estado.

<!--en:a20fa4d2-->
**Proposición** (:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`). *Para $\gamma < 1$ y $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$,*

<!--en:0fc7cfe6-->
El objetivo sustituto es exacto salvo una penalización proporcional a la mayor divergencia de Kullback-Leibler entre las distribuciones de acciones anterior y nueva en cualquier estado. El ejercicio :exref:`ex_ppo-monotonic-bound` la deduce al ejecutar ambas políticas en paralelo con acciones acopladas. Ambos miembros de la cota son iguales a $J(\theta_{\textrm{old}})$ en $\theta = \theta_{\textrm{old}}$, de modo que cualquier paso que aumente el miembro derecho aumenta el retorno verdadero: maximizar la cota garantiza una mejora monótona. La constante es demasiado grande para usarla tal cual. Con $\gamma = 0.99$ vale $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ veces $A_{\max}$, por lo que los pasos que certifica son diminutos.

<!--en:0d569316-->
TRPO conserva la forma de la cota y reemplaza sus componentes por cantidades que se pueden estimar a partir de un lote. Maximiza el objetivo sustituto muestral sujeto a un presupuesto $\Delta_{\textrm{KL}}$ sobre la divergencia media en los estados del lote,

<!--en:eb80cf46-->
con una media en lugar del máximo sobre todos los estados y un presupuesto elegido, por lo general $\Delta_{\textrm{KL}} = 0.01$, en lugar del coeficiente conservador. Resuelve este problema con un método de segundo orden, que el ejercicio :exref:`ex_ppo-trpo` construye a partir de los elementos de esta sección. La :numref:`fig_rl_trust_region` muestra por qué la restricción reside en el espacio de políticas.

<!--en:31207e00-->
![Acotación de una actualización de política. Izquierda: el objetivo sustituto $L$ es tangente al objetivo verdadero $J$ en $\theta_{\textrm{old}}$, pero pierde precisión tras un cambio grande de política. El maximizador sin restricciones de $L$ reduce $J$ de $0.82$ a $-0.38$, mientras que el mejor punto dentro de la región de confianza sombreada, $D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$ (para un parámetro, un intervalo $\theta_{\textrm{old}} \pm \delta$), lo eleva a $1.52$. Derecha: para una política softmax de tres acciones, la aproximación de segundo orden $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$ de la restricción de divergencia, donde $F$ es la hessiana de la divergencia en $\theta_{\textrm{old}}$, es una elipse en el espacio de parámetros. Dos pasos de parámetros de igual longitud euclidiana cambian la política con divergencias de $0.009$ y $0.062$: la misma distancia en parámetros desplaza la política aproximadamente siete veces más en una dirección que en la otra.](../img/mdl-rl-trust-region.svg)

<!--en:95644032-->
### El objetivo recortado

<!--en:878c8786-->
PPO sustituye el problema restringido de segundo orden por un objetivo de primer orden con un límite integrado. No recorta las razones en sí, sino que deja de recompensar una muestra una vez que su razón ha salido de una banda de semianchura $\epsilon_{\textrm{clip}}$ en torno a uno:

<!--en:53fcda75-->
Consideremos una muestra. Si $\hat{A}_t > 0$, su contribución crece con $\rho_t$ solo hasta $\rho_t = 1+\epsilon_{\textrm{clip}}$; más allá de ese punto, el término recortado es el menor y su gradiente es cero. Si $\hat{A}_t < 0$, el umbral es $1-\epsilon_{\textrm{clip}}$. Con el valor habitual $\epsilon_{\textrm{clip}} = 0.2$ y una acción que la política anterior eligió con probabilidad $0.5$, una muestra con ventaja positiva deja de recompensar la actualización cuando la política nueva asigna a esa acción una probabilidad de $0.6$; con ventaja negativa, cuando la probabilidad cae a $0.4$. El mínimo hace que el límite sea unilateral: un cambio que reduce el objetivo siempre se tiene en cuenta, mientras que avanzar más en la dirección favorable no aporta nada. La :numref:`fig_rl_ppo_clip` representa la contribución de una muestra para ambos signos de la ventaja.

<!--en:743066ec-->
![Contribución de una muestra al objetivo recortado de la :eqref:`eq_ppo_clip` en función de la razón $\rho_t$. Para ventaja positiva deja de crecer por encima de $1+\epsilon_{\textrm{clip}}$; para ventaja negativa deja de crecer por debajo de $1-\epsilon_{\textrm{clip}}$. Al otro lado de uno, el mínimo conserva el término sin recortar, por lo que nunca se oculta un cambio que reduzca el objetivo.](../img/mdl-rl-ppo-clip.svg)

<!--en:e2ff6f49-->
Como la razón en sí no se recorta, puede salir de la banda por dos motivos. Todas las muestras comparten los parámetros de la red, de modo que un paso dado para una muestra desplaza las razones de las demás; además, el momentum de Adam sigue moviendo los parámetros durante unos cuantos pasos después de que el gradiente de una muestra se haya anulado. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` midieron que las razones de PPO efectivamente salen de la banda y que su divergencia por actualización no se mantiene por debajo de ningún presupuesto fijo. El recorte es, por tanto, un incentivo más que una restricción y, a diferencia de la :eqref:`eq_trpo_bound`, no garantiza mejora alguna. Lo que sí permite es dar varias pasadas de optimización sobre un mismo lote sin recompensar cambios cada vez mayores en las probabilidades individuales de las acciones.

<!--en:726a1fb3-->
### La bonificación de entropía

<!--en:a43e13bd-->
Las implementaciones suelen añadir una pequeña *bonificación de entropía* (en inglés, entropy bonus), dada por un peso `entropy_coef` multiplicado por la entropía media de las distribuciones de acciones en los estados del lote. Esta bonificación aleja las probabilidades de cero y de uno, donde, como en el ejemplo de dos acciones, la acción elegida con frecuencia tiene un score pequeño y la recuperación es lenta. La entropía de una distribución sobre $K$ acciones es $\log K$ menos su divergencia respecto a la distribución uniforme, de modo que la bonificación equivale a una penalización sobre la distancia a la política uniforme.

<!--en:aecbe0d2-->
## PPO en la práctica

<!--en:36893fe2-->
### La estimación de ventaja

<!--en:ccf059a6-->
Cualquier estimación de ventaja puede ocupar el lugar de $\hat{A}$ en la :eqref:`eq_ppo_clip`. Usamos la estimación generalizada de ventaja (GAE) de la :numref:`sec_actorcritic`: `Batch.gae` suma hacia atrás los errores TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ del crítico a lo largo de cada episodio con pesos $(\gamma\lambda)^k$, donde $\lambda$ determina cuántos pasos hacia adelante mira cada ventaja. En esa sección comprobamos que el error de esta estimación alcanza su mínimo entre $\lambda = 0.9$ y $0.95$; además, $0.95$ es el valor empleado en el artículo de PPO. Las ventajas se calculan con el crítico tal como está antes de ajustarlo al lote, siguiendo el orden del artículo de GAE :cite:`Schulman.Moritz.Levine.ea.2016`. En cambio, `td_weight` en la :numref:`sec_actorcritic` usaba el orden inverso, porque el peso del actor era el error TD de un paso, que depende por completo del crítico. Con $\lambda = 0.95$, la ventaja proviene sobre todo de las recompensas muestreadas en el propio lote y depende poco del crítico, de modo que el orden no cambia ningún resultado de esta sección y seguimos el del artículo.

<!--en:fc2afe82-->
### Implementación

<!--en:0502771f-->
Mantenemos la configuración de CartPole de la :numref:`sec_actorcritic`. El agente es `ActorCritic.mlp(4, 2)` de la :numref:`sec_deeprl`: una red de política y una red de valor, cada una con una capa oculta de 64 unidades tanh y su propio optimizador Adam con tasa de aprendizaje $10^{-2}$. En cada actualización se recoge un lote de ocho episodios y el crítico da `critic_steps = 20` pasadas de regresión sobre él. Tres hiperparámetros son nuevos: `num_epochs = 20` pasadas del actor sobre cada lote, la semianchura `epsilon_clip = 0.2` de la banda y el peso de entropía `entropy_coef = 0.01`. Veinte pasadas es también la configuración para CartPole en RL Baselines3 Zoo :cite:`Raffin.Hill.Gleave.ea.2021`, aunque allí la tasa de aprendizaje es $10^{-3}$, diez veces menor que la nuestra. Con nuestra tasa, cada pasada desplaza mucho la política, lo que acelera el entrenamiento y crea el escenario en el que el recorte importa; el estudio de ablación siguiente muestra qué ocurre sin él.

<!--en:7d59fd5a-->
El objetivo por muestra se pasa a la actualización como una función. `clipped_surrogate` implementa la :eqref:`eq_ppo_clip`, y `plain_surrogate`, que contiene solo el término $\rho_t \hat{A}_t$, sirve para el estudio de ablación siguiente; ambas reciben la semianchura $\epsilon_{\textrm{clip}}$ de la banda, aunque solo la primera la utiliza.

<!--en:2f629dc2-->
`ppo_epochs` recibe los estados y acciones de un lote junto con las dos cantidades congeladas antes de la reutilización: las ventajas y las log-probabilidades `logp_old` de la política que recogió los datos. Aplica `num_epochs` pasos del optimizador del actor `opt_pi` sobre el sustituto medio con signo cambiado menos la bonificación de entropía. Como la entropía requiere la distribución completa en cada estado, la actualización calcula una sola vez la función log-softmax sobre todas las acciones y extrae de ahí $\log\pi_\theta(a_t \mid s_t)$. Antes de cada pasada registra una fila de diagnósticos: la fracción de razones fuera de la banda, la media muestral de $\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ y la entropía media. El segundo valor se llama *KL aproximada*: su esperanza bajo la política anterior es la divergencia $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ en los estados visitados, aunque en un lote finito puede resultar negativa. Puesto que la fila se registra antes de la pasada, la primera fila contiene siempre cero, cero y la entropía de la política anterior.

<!--en:cbb82714-->
`ppo_epochs` rellena el lote hasta una longitud de cubeta con `d2l.padded` (:numref:`sec_utils`), que también devuelve una máscara de las filas reales; `_ppo_step` excluye las filas de relleno de cada media, de modo que el paso compilado se reutiliza en lotes de distintas longitudes. El sustituto es un argumento estático del paso compilado, por lo que cada uno de los dos sustitutos se compila una sola vez. Los diagnósticos permanecen en el dispositivo hasta completar todas las pasadas.

<!--en:7545b5cc-->
El bucle de entrenamiento es el bucle actor-crítico de la :numref:`sec_actorcritic`, pero reemplaza el paso único del actor por `ppo_epochs` y calcula las ventajas antes de las pasadas del crítico. `rollout` ejecuta ocho episodios y los guarda en un objeto `Batch`. A continuación, el bucle calcula las ventajas con `Batch.gae` y el crítico actual, y las estandariza en el lote con `standardize`. También obtiene `logp_old` mediante `log_prob_np`, que devuelve $\log \pi(a \mid s)$ como un array de NumPy para los estados y acciones dados. Después, el crítico da sus pasadas de regresión hacia el valor objetivo del retorno $\lambda$ con `Batch.lambda_return` de la :numref:`sec_actorcritic` y `fit_value` de la :numref:`sec_deeprl`; por último, el actor ejecuta sus pasadas. Cada actualización produce los pasos de interacción con el entorno acumulados hasta el momento y el retorno medio del lote. Los diagnósticos de cada lote se añaden a la lista `diag` que pasa quien invoca la función; `CLIPPED`, `KL` y `ENTROPY` nombran sus tres columnas.

<!--en:41160d5f-->
### Reutilización frente a pasos de interacción con el entorno

<!--en:6d439b61-->
¿Cuántos pasos de interacción con el entorno ahorra la reutilización? Entrenamos PPO con recorte usando una, cuatro y veinte pasadas por lote, con ocho semillas en cada caso, detenemos cada ejecución al alcanzar 50 000 pasos de interacción con el entorno y representamos el retorno medio del lote frente a los pasos acumulados. Con una sola pasada, todas las razones valen uno y el recorte nunca actúa; por tanto, esa variante se aproxima al barrido de valores de $\lambda$ de la :numref:`sec_actorcritic`, pero con bonificación de entropía, sin tope en el gradiente y con las ventajas calculadas antes de las pasadas del crítico. Al igual que allí, `d2l.on_grid` sitúa cada ejecución sobre una cuadrícula común de pasos. Estas ejecuciones no necesitan diagnósticos, así que cada una recibe una lista vacía.

<!--en:9fc59f93-->
Al representar las curvas de retorno interpoladas en `reuse` frente a `grid`, vemos cómo la reutilización de lotes intercambia pasadas adicionales de gradiente por menos interacciones con el entorno:

<!--en:6af2adfb-->
Reutilizar cada lote durante cuatro épocas permite alcanzar el techo en aproximadamente la mitad de los pasos de interacción con el entorno que necesita una sola época (unos 25 000 frente a 50 000 o más) y en cerca de la mitad de las actualizaciones; dentro del presupuesto de 50 000 pasos, la mediana de una época se queda justo por debajo del techo. Aumentar a veinte épocas cambia poco en comparación, y ninguna ejecución con recorte colapsa. La ganancia proviene del propio lote: un lote de unos pocos miles de pasos contiene más información de la que puede extraer un solo paso de gradiente, y el recorte permite al optimizador dar varios pasos sin desplazar demasiado la probabilidad de ninguna acción.

<!--en:3dd76ef9-->
### Estudio de ablación del recorte

<!--en:fdb1b83a-->
Cuatro pasadas bastan para obtener la mayor parte de la ganancia; con nuestra tasa de aprendizaje, veinte pasadas desplazan mucho la política dentro de un mismo lote. ¿Importa ahí el recorte? Entrenamos PPO de veinte épocas en las mismas ocho semillas con el recorte activado, y guardamos los agentes entrenados para comprobaciones posteriores y los diagnósticos completos para la subsección siguiente:

<!--en:41a32367-->
A continuación ejecutamos el control, idéntico en cada línea salvo que el sustituto no lleva recorte. Después cambiamos la forma de los diagnósticos de cada variante a (semilla, actualización, época, columna):

<!--en:c32d54b3-->
Dos criterios resumen cada ejecución. Una ejecución *sostiene* la tarea si el retorno del lote, una vez que alcanza 475 por primera vez, no vuelve a caer por debajo de 250, la mitad del máximo. Una ejecución termina *muerta* si sus últimas diez actualizaciones promedian un retorno inferior a 100:

<!--en:be8536fd-->
Representar las trayectorias del retorno de lote `r[:, :, 1]` a lo largo de todas las actualizaciones contrasta la meseta estable de `'clipped (PPO)'` con el colapso de `'no clip'`:

<!--en:32c47d5b-->
Con veinte épocas y una tasa de aprendizaje de $10^{-2}$, todas las semillas con recorte alcanzan el techo y lo sostienen. Sin recorte, casi ninguna semilla lo sostiene y algunas terminan muertas. En 64 semillas fuera del cuaderno, aproximadamente una de cada veinte ejecuciones sostiene la tarea y cerca de la mitad terminan muertas, la mayoría con un retorno cercano a 9, la duración de un episodio en el que el carro se empuja en la misma dirección en cada paso. Ocho semillas son demasiado pocas para estimar estas proporciones con fiabilidad, y el recuento de ejecuciones muertas impreso arriba puede quedar muy por debajo de la mitad. Las pasadas repetidas sin recorte llevan la política a la saturación, donde, como en el ejemplo de dos acciones, el gradiente de la log-probabilidad de la acción elegida es pequeño; los lotes siguientes los recoge entonces la política saturada y rara vez contienen las acciones que revertirían ese estado. El propio estudio de ablación del artículo de PPO halló lo mismo: la variante sin recorte ni penalización fue la peor de todas las evaluadas :cite:`Schulman.Wolski.Dhariwal.ea.2017`. La tasa de aprendizaje alta es lo que hace necesario el recorte. Con una tasa de aprendizaje del actor de $10^{-3}$, diez veces menor, PPO sin recorte ya no colapsa en ninguna de diez semillas y alcanza el techo tan rápido como PPO con recorte; con $3 \times 10^{-4}$, el recorte casi nunca actúa. Sin embargo, ambas tasas son más lentas que la nuestra: necesitan entre 35 000 y 40 000 pasos y entre 85 000 y 90 000 pasos hasta el techo, frente a unos 24 000 aquí. La tasa alta acelera el entrenamiento, y el recorte hace segura esa tasa alta.

<!--en:c01734a1-->
¿Con qué frecuencia actúa el recorte? Cada actualización comprueba cada muestra una vez por época, y la primera época comienza con $\rho_t=1$ para todas las muestras. Mostramos la fracción de todas las comprobaciones por época que quedan fuera de la banda y esa misma fracción en la última época de cada lote:

<!--en:6abcccf9-->
En las ejecuciones con recorte, ambos recuentos se sitúan cerca de una comprobación de cada veinte. En el control sin recorte, las razones salen de la banda varias veces más a menudo, y con mayor frecuencia en la última época de un lote que en promedio, porque nada les impide alejarse aún más en cada pasada.

<!--en:b26fa1a6-->
### Diagnósticos del entrenamiento

<!--en:3da49be1-->
La :numref:`sec_deeprl` mostró que el valor de una pérdida de gradiente de política no dice nada sobre el progreso: permanece cerca de cero mientras el retorno sube de 20 a 500. Lo que conviene vigilar son mediciones de la propia actualización, y `diag` ya las almacena para cada ejecución, semilla, actualización y época. Primero promediamos sobre las actualizaciones y examinamos las veinte épocas de un lote:

<!--en:dbdf75bd-->
Dentro de un lote, la fracción fuera de la banda es exactamente cero en la primera época, cuando todas las razones valen uno. Sube hasta un máximo alrededor de la quinta o sexta época y luego desciende hasta aproximadamente la mitad de ese máximo en la época 20. Este descenso proviene del mínimo unilateral. Una muestra cuya razón ha salido de la banda por el lado perdedor conserva el gradiente de su término sin recorte, que tira de la razón de vuelta hacia la banda, mientras que una muestra que supera la banda por el lado ganador recibe gradiente cero y permanece donde está. La KL aproximada tiene la misma forma y es unas diez veces menor; la celda imprime su máximo. Sin recorte, la divergencia sigue creciendo en cada pasada y, en la última época de un lote, suele ser decenas de veces mayor que en la ejecución con recorte.

<!--en:262361be-->
A lo largo de las actualizaciones, la entropía de las políticas con recorte indica cuán decididas se han vuelto:

<!--en:a69a026a-->
La entropía de las ejecuciones con recorte cae de aproximadamente $0.65$ nats a unos $0.25$: la política se vuelve más decidida a medida que aprende, y la bonificación de entropía ralentiza este proceso sin detenerlo. Las ejecuciones sin recorte pierden su entropía mucho más rápido, lo que refleja la saturación que acaba con las ejecuciones que mueren.

<!--en:6b2ba619-->
Las fracciones de resumen ocultan cómo se distribuyen las razones. Tomamos dos agentes nuevos idénticos al inicio del entrenamiento, cuando la deriva dentro de un lote es mayor, les damos el mismo lote con las mismas ventajas y log-probabilidades congeladas, y ejecutamos veinte pasadas con el recorte activado en uno y desactivado en el otro mientras leemos cada razón tras cada pasada. Un tercer gemelo, `collector`, recoge el lote y permanece sin cambios como la política anterior de todas las razones:

<!--en:df3e4797-->
`d2l.plot_hist` (:numref:`sec_utils`) superpone los histogramas de los dos conjuntos de razones tras la última pasada y marca los bordes de la banda con líneas discontinuas:

<!--en:922a4952-->
Tras veinte pasadas, las razones del agente con recorte permanecen cerca de uno, con una minoría más allá de los bordes discontinuos de la banda. Las razones sin recorte se acumulan cerca de cero, y la mayoría de las demás quedan muy por encima de la banda, hasta cerca de dos o tres. Una razón de dos o tres equivale a $1/\pi_{\theta_{\textrm{old}}}(a)$ para una acción que la política inicial elegía con probabilidad de un medio o un tercio y que la nueva política elige casi siempre; una razón cercana a cero corresponde a la otra acción. ¿Cuánto vale todavía un lote reponderado así? La respuesta la da el *tamaño efectivo de la muestra* (en inglés, effective sample size) de $n$ pesos de importancia, $N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$, donde $\bar{w}_j$ es la razón del paso $j$ dividida por la suma de todas las razones del lote. Es igual a $n$ cuando todos los pesos son iguales y vale uno cuando domina un solo peso.

<!--en:9aa572a9-->
Con el recorte, los pesos permanecen casi iguales hasta la época 20. Sin él, el tamaño efectivo de la muestra cae muy por debajo del obtenido con recorte, hasta aproximadamente la mitad del lote. La saturación explica este valor. Supongamos que la nueva política elige una acción $a^*(s)$ con certeza. Una muestra en $s$ tiene entonces peso $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ si su acción fue $a^*$, lo cual ocurre con probabilidad $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, y peso cero en caso contrario. El peso medio es uno y la media del cuadrado del peso es $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, de modo que al crecer el lote $N_{\textrm{eff}}/n$ se aproxima a la media armónica de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ sobre los estados visitados. Para una política inicial casi uniforme sobre dos acciones, ese valor es cercano a un medio. Para comprobarlo necesitamos las probabilidades de todas las acciones, no solo de la muestreada; `action_probs` las devuelve como un array de NumPy, y el gemelo sin entrenar `collector` actúa como la política recolectora.

<!--en:454a9610-->
`action_probs` evalúa la política mediante `d2l.forward_np` (:numref:`sec_utils`), la pasada hacia adelante compilada que utiliza `act`.

<!--en:baf909fd-->
La política sin recorte es casi determinista, y la media armónica queda a una décima aproximadamente del tamaño efectivo de la muestra de la variante sin recorte, ligeramente por debajo porque la política no llega a ser del todo determinista. El tamaño efectivo de la muestra mide cuán uniformemente se reparten los pesos; ignora las ventajas y los estados que visitaría la nueva política, por lo que complementa la divergencia y la fracción de recorte en lugar de sustituirlas.

<!--en:45a39582-->
Por último, un agente entrenado con recorte, al actuar de forma voraz sobre la acción más probable para eliminar el ruido del muestreo, debería equilibrar el poste hasta el límite de tiempo:

<!--en:dd9691d3-->
### Recogida vectorizada y minilotes

<!--en:1f63cb11-->
Nuestro bucle ejecuta episodios completos en un solo entorno y da pasadas sobre el lote entero. Las implementaciones de producción como `cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` avanzan en paralelo $N$ copias del entorno durante un horizonte fijo $T$, lo que produce un rectángulo de transiciones de $N\times T$, y cortan cualquier episodio que siga en curso en el borde del rectángulo. En el corte, el crítico proporciona el valor del futuro no registrado, el mismo bootstrap que empleó la :numref:`sec_deeprl` en el límite de tiempo de CartPole. Recogemos uno de estos rectángulos con el agente entrenado, ocho entornos durante 32 pasos:

<!--en:59b6352b-->
El agente entrenado no cae en 32 pasos, así que las ocho trayectorias terminan en el corte y sus valores están cerca de $1/(1-\gamma)=100$, el valor descontado de mantener el equilibrio indefinidamente. Sin el bootstrap, GAE trataría cada corte como una caída y asignaría grandes ventajas negativas a las últimas acciones anteriores al corte. Además, los entornos vectorizados de Gymnasium reinician por sí solos cada episodio terminado: el paso posterior al final de un episodio devuelve la primera observación de uno nuevo con recompensa cero e ignora la acción, de modo que las implementaciones enmascaran ese paso para excluirlo de las ventajas y de la pérdida. Por último, el código de producción baraja el rectángulo en minilotes y da unas pocas épocas sobre ellos, normalmente cuatro, de manera que cada razón se comprueba cuatro veces en lugar de veinte; los pasos más pequeños requieren menos memoria y añaden ruido del gradiente. El ejercicio :exref:`ex_ppo-standard-recipe` construye este bucle.

<!--en:51d036ab-->
La recogida vectorizada también cambia el costo de cada muestra. Este capítulo cuenta pasos de interacción con el entorno porque en un brazo robótico cada paso es real. Un simulador físico que se ejecuta en la GPU avanza miles de copias de un robot a la vez :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`, de modo que un rectángulo con miles de entornos llega en una fracción de segundo y el costo que importa es el tiempo transcurrido. PPO encaja bien en este régimen, ya que un lote muy grande hace precisa cada una de sus pocas actualizaciones. Al aleatorizar los parámetros del simulador para que la política se transfiera a la máquina real, una práctica denominada *aleatorización de dominio* (en inglés, domain randomization) :cite:`Tobin.Fong.Ray.ea.2017`, los robots con patas aprenden a caminar en minutos de entrenamiento :cite:`Rudin.Hoeller.Reist.ea.2022`. Por eso PPO sigue siendo la opción predeterminada en ese ámbito, aunque los métodos de las secciones siguientes necesitan muchos menos pasos. Estos últimos ganan cuando los pasos son reales.

<!--en:d1d23f16-->
PPO permite al agente dar varios pasos sobre cada lote, y en CartPole cuatro épocas alcanzan el techo en la mitad de pasos de interacción con el entorno que una sola. Su recorte limita cuánto desplaza cada paso las probabilidades de las acciones, pero acota el camino, no el destino. La entropía de las ejecuciones con recorte sigue cayendo de $0.65$ a $0.25$ nats, porque el objetivo continúa siendo el retorno con una pequeña bonificación de entropía, cuyo óptimo es casi determinista. La :numref:`sec_regularized` cambia el objetivo en su lugar: mantiene la política cerca de una referencia fija, lo que desplaza el óptimo y no solo el camino.

<!--en:30ac03ff-->
## Resumen

<!--en:b1def804-->
Un lote on-policy de miles de pasos de interacción con el entorno debería aprovecharse para más de un paso de gradiente, pero pasos iguales en el espacio de parámetros pueden alterar una política en grados muy distintos. El muestreo por importancia evalúa con exactitud una nueva política sobre datos anteriores, aunque con una varianza que crece exponencialmente con la longitud del episodio; conservar una única razón por paso elimina ese crecimiento y, en su lugar, evalúa las acciones de la nueva política en los estados de la anterior. El lema de la diferencia de rendimiento muestra que esa sustitución es el único error del objetivo sustituto, y TRPO lo acota al restringir la divergencia entre la distribución de acciones anterior y la nueva. PPO, en cambio, recorta la contribución de cada muestra a la función objetivo en cuanto su razón sale de una banda en torno a uno, lo que permite reutilizar cada lote durante varias épocas: en CartPole, cuatro épocas alcanzan el techo en aproximadamente la mitad de pasos de interacción con el entorno que una sola, y el recorte evita que una tasa de aprendizaje alta haga colapsar la política. La fracción de recorte, la KL aproximada, la entropía y el tamaño efectivo de la muestra de las razones muestran cuánto desplazó cada actualización a la política.

<!--en:2294243a-->
## Ejercicios

<!--en:8b65e204-->
1. **Límites de paso para un logit.** ● Considere la política de dos acciones
   $\pi_\theta(a{=}1) = \sigma(\theta)$ de la
   :numref:`fig_rl-policy-vs-parameter` y tres formas de limitar una
   actualización $\theta \to \theta + \Delta$: una región de confianza sobre
   la divergencia, el recorte de PPO y un tope sobre $|\Delta|$.
    1. Desarrolle $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$
       hasta segundo orden en $\Delta$ y demuestre que es igual a
       $\frac{1}{2}\sigma'(\theta)\,\Delta^2$. Calcule la divergencia exacta
       de las dos actualizaciones con $\Delta = 2$ representadas en la figura,
       desde $\theta = 0$ y desde $\theta = 6$. ¿Cuál de ellas permanece dentro
       de una región de confianza con $\Delta_{\textrm{KL}} = 0.02$?
    1. Use la forma de segundo orden para hallar el mayor $|\Delta|$ que
       permite esta región de confianza en $\theta = 0$ y en $\theta = 6$. En
       $\theta = 6$, calcule la divergencia exacta de los dos pasos de ese
       tamaño, uno en cada dirección. ¿Por qué la forma de segundo orden es
       mucho menos precisa allí que en $\theta = 0$?
    1. Considere ahora que el recorte de la :eqref:`eq_ppo_clip` con
       $\epsilon_{\textrm{clip}} = 0.2$ limita el paso, para una muestra con
       ventaja positiva. La actualización aumenta la probabilidad de la acción
       muestreada, de modo que $\Delta > 0$ cuando la muestra es $a = 1$ y
       $\Delta < 0$ cuando es $a = 2$. Halle el mayor $|\Delta|$ hasta el cual
       la función objetivo recortada sigue aumentando, para ambas acciones en
       $\theta = 0$ y en $\theta = 6$.
    1. ¿Cuál de los tres límites permite pasos de parámetros grandes donde la
       política es insensible a $\theta$ y solo pasos pequeños donde es
       sensible? En $\theta = 6$, ¿para qué acción muestreada es el recorte más
       laxo que la región de confianza, y para cuál es más estricto?
   :exlabel:`ex_ppo-step-limits`

<!--en:36fddde2-->
1. **Producto explosivo de razones.** Una política que ignora el estado
   recoge episodios con $\pi_{\theta_{\textrm{old}}}$ y esos datos se usan para
   evaluar $\pi_\theta$. Denote por $W_T$ la razón de trayectoria de la
   :eqref:`eq_traj_ratio` para un episodio de $T$ pasos.
    1. Demuestre que $\mathbb{E}[W_T] = 1$ y
       $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$ bajo la política anterior, donde
       $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$.
       Compruebe el valor $1.04^T - 1$ del texto para
       $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ y $\pi_\theta = (0.6, 0.4)$.
    1. A medida que crece el número $n$ de episodios, el tamaño efectivo de la
       muestra de los pesos $W_T$ se aproxima a $n / \mathbb{E}[W_T^2]$. Para
       las dos políticas de (a), ¿para qué valor de $n$ es este límite igual a
       uno en $T = 200$? Simule un lote con esa cantidad de episodios (el
       número de pasos con $a = 1$ en un episodio sigue una distribución
       binomial) y calcule su tamaño efectivo de la muestra. ¿Por qué el lote
       arroja un tamaño efectivo de la muestra mucho mayor que el límite? ¿Cuál
       de los dos describe la varianza de la estimación ponderada por
       importancia?
    1. El objetivo sustituto por paso de la :eqref:`eq_surrogate` pondera cada
       paso con una única razón $\rho_t$. ¿Cuál es la varianza de ese peso
       aquí y qué aproximación en la :eqref:`eq_surrogate` hace que sea
       independiente de $T$?
   :exlabel:`ex_ppo-exploding-product`

<!--en:2acf163f-->
1. **Qué estiman los diagnósticos.** ● Fije un estado $s$, extraiga
   $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$ y sea
   $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$.
    1. La KL aproximada de `ppo_epochs` promedia $k_1 = -\log \rho$ sobre el
       lote. Demuestre que
       $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$.
       Luego demuestre que $k_3 = (\rho - 1) - \log \rho$ tiene la misma
       esperanza y es no negativo para toda muestra. Desarrolle ambos
       estimadores hasta segundo orden en $\rho - 1$. ¿Por qué $k_3$ tiene una
       varianza mucho menor que $k_1$ cuando la política cambia poco?
       `cleanrl/ppo.py` registra ambos.
    1. El problema :exref:`ex_ppo-exploding-product`b utiliza el límite
       $n / \mathbb{E}[w^2]$ del tamaño efectivo de la muestra de $n$ pesos
       independientes $w$ con $\mathbb{E}[w] = 1$. Deduzca este límite con la
       ley de los grandes números. Luego demuestre que
       $\mathbb{E}[\rho^2] = 1 + \chi^2$, de modo que el tamaño efectivo de la
       muestra de los pesos $\rho$ dividido entre $n$ se aproxima a
       $1 / (1 + \chi^2)$, donde

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       Demuestre que $\chi^2 \approx 2 D_{\textrm{KL}}$ hasta segundo orden en
       el cambio de la política.
    1. Con estados extraídos de un lote, $\chi^2$ pasa a ser su promedio sobre
       los estados visitados. ¿Qué valores de $\chi^2$ implican las dos
       fracciones `ess[name][-1]` de la :numref:`subsec_ppo_diagnostics`? ¿Qué
       KL aproximada predice la relación de segundo orden de (b) para cada una?
       Compare cada predicción con la estimación $k_1$ de las mismas razones,
       `(-np.log(rhos[arm][-1])).mean()` para cada `arm`. ¿Para qué agente
       falla la relación de segundo orden? Además de la magnitud del cambio de
       la política, ¿qué supuesto de (b) incumplen las razones medidas sobre
       el mismo lote con el que se entrenó la política?

   *Adaptado de John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   estimadores $k_1$ y $k_3$.*
   :exlabel:`ex_ppo-diagnostics-estimate`

<!--en:19bf5cb7-->
1. [code] **Parada temprana por KL.** ● Además del recorte, una implementación
   puede dejar de reutilizar un lote una vez que la política se ha desplazado
   lo suficiente. El PPO de Spinning Up calcula la KL aproximada antes de cada
   pasada y detiene las pasadas sobre un lote cuando supera $1.5$ veces
   `target_kl`, cuyo valor predeterminado es $0.01$.
    1. Reemplace la llamada a `ppo_epochs` en `train_ppo` por un bucle de
       pasadas individuales, `ppo_epochs(..., 1, ...)`, tal como hace el bucle
       que recoge `rhos` en la :numref:`subsec_ppo_diagnostics`. Antes de cada
       pasada, calcule la KL aproximada a partir de `log_prob_np` y aplique la
       regla de parada. Registre el número de pasadas empleadas en cada lote.
    1. Ejecute la variante sin recorte con parada temprana en las ocho semillas
       de la ablación. ¿Evita la regla de parada por sí sola el colapso? ¿Cómo
       cambia el número de pasadas por lote a lo largo del entrenamiento?
    1. Ejecute también la variante con recorte y parada temprana. ¿Cuál de los
       dos mecanismos limita el cambio de la política en un lote durante esta
       ejecución? ¿Qué implica esa respuesta respecto a describir el recorte
       como una región de confianza?

   *Adaptado de Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   implementación de PPO, parada temprana según `target_kl`.*

<!--en:9216e3f5-->
1. [code] **La receta estándar.** ●● Construya el bucle que describe la
   :numref:`subsec_ppo_vectorized`: ocho entornos en un
   `gym.vector.SyncVectorEnv` avanzados durante 32 pasos por actualización, GAE
   sobre el rectángulo de $32 \times 8$ con el valor del crítico en cada corte
   y el paso de reinicio automático enmascarado, seguido de cuatro épocas sobre
   el rectángulo en minilotes barajados de 64, donde cada minilote ejecuta una
   pasada de `ppo_epochs` con sus propias ventajas estandarizadas y un paso de
   `fit_value` hacia el valor objetivo del retorno $\lambda$ calculado antes de
   las épocas. Use una tasa de aprendizaje de $10^{-3}$ para ambas redes.
    1. Entrene tres semillas y registre los pasos de interacción con el entorno
       necesarios hasta que los últimos ocho episodios completados promedien al
       menos 475. Una implementación correcta necesita unos 45 000 pasos, entre
       35 000 y 55 000 en la mayoría de las semillas: más que la variante de
       cuatro épocas del experimento de reutilización de la
       :numref:`subsec_ppo_reuse`, que necesita unos 25 000.
    1. Eleve la tasa de aprendizaje del crítico a $10^{-2}$, la tasa de nuestro
       bucle, y mantenga la del actor en $10^{-3}$. Ahora una implementación
       correcta alcanza 475 en unos 15 000 a 20 000 pasos, menos que
       cualquier variante del experimento de reutilización.
       ¿Qué red limitaba la ejecución de (a)? Nuestro bucle con esas mismas dos
       tasas, sin vectorización ni minilotes, necesita aproximadamente entre
       35 000 y 40 000 pasos. ¿Cómo modifican los rectángulos cortos la
       frecuencia con la que se actualiza la política por paso de interacción
       con el entorno?
    1. Elimine la máscara del paso de reinicio automático. ¿Sigue aprendiendo
       la ejecución? ¿Qué transiciones añade la versión sin máscara a los
       valores objetivo del crítico y por qué CartPole apenas las nota?
   :exlabel:`ex_ppo-standard-recipe`

<!--en:b65e1265-->
1. **La cota de mejora monótona.** ●● En este problema se deduce la
   :eqref:`eq_trpo_bound` mediante el argumento de acoplamiento de
   :citet:`Schulman.Levine.Abbeel.ea.2015`. Considere una tarea de horizonte
   infinito con $\gamma < 1$ y escriba $\pi = \pi_{\theta_{\textrm{old}}}$,
   $\tilde{\pi} = \pi_\theta$, $A = A^{\textrm{old}}$ y
   $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$. Sea
   $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$
   con la distancia de variación total
   $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$.
    1. Demuestre a partir de la :eqref:`eq_perf_diff` que
       $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$,
       y que el sustituto poblacional de la :eqref:`eq_pop_surrogate` es
       $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$,
       donde $s_t \sim \pi$ denota la distribución de estados en el instante $t$
       bajo $\pi$.
    1. Dos distribuciones a distancia de variación total $\Delta_{\textrm{TV}}$
       pueden acoplarse: existe una distribución conjunta de $(a, \tilde{a})$
       con marginales $\pi(\cdot \mid s)$ y $\tilde{\pi}(\cdot \mid s)$ bajo la
       cual $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$ en todo estado. Use
       $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ para demostrar que
       $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$.
    1. Ejecute ambas políticas desde el mismo estado inicial con acciones
       acopladas en cada paso, y sea $m_t$ el recuento de los pasos anteriores
       a $t$ en los que las dos acciones difieren. En el suceso $m_t = 0$, las
       dos trayectorias coinciden hasta el instante $t$. Demuestre que

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. Sume sobre $t$ para obtener

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       y complete la demostración con $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$.
    1. Evalúe el coeficiente $4\gamma / (1-\gamma)^2$ en $\gamma = 0.99$. Use
       (b) para demostrar que
       $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$. Con
       la desigualdad de Pinsker $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$,
       demuestre que la cota certifica una mejora solo si
       $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$. ¿Qué valor máximo
       puede alcanzar entonces $\bar{L}(\theta)$ en un paso certificado, en
       unidades de $A_{\max}$? Compare este límite sobre $\Delta_{\textrm{TV}}$
       con la variación total $\sqrt{\Delta_{\textrm{KL}} / 2}$ que permite la
       desigualdad de Pinsker en un estado cuya divergencia es igual al
       presupuesto $\Delta_{\textrm{KL}} = 0.01$ que usan
       :citet:`Schulman.Levine.Abbeel.ea.2015` en todos sus experimentos.
   :exlabel:`ex_ppo-monotonic-bound`

<!--en:0d6f9602-->
1. [extended] **TRPO a partir de sus piezas.** ●● Reemplace la llamada a
   `ppo_epochs` en `train_ppo` por una actualización de TRPO
   :cite:`Schulman.Levine.Abbeel.ea.2015` sobre el problema restringido de la
   :eqref:`eq_trpo_constraint` con $\Delta_{\textrm{KL}} = 0.01$, y deje el
   crítico y las ventajas sin cambios. Trate los parámetros de `ac.policy` como
   un único vector aplanado y congele las probabilidades de acción de la
   política recolectora, `action_probs(ac, b.obs)`, junto con `logp_old`.
    1. Calcule el gradiente $\mathbf{g}$ del objetivo sustituto de la
       :eqref:`eq_surrogate` en $\theta_{\textrm{old}}$. Escriba una función
       que devuelva el producto Fisher-vector $F\mathbf{v}$ (la hessiana de la
       divergencia media sobre los estados del lote en $\theta_{\textrm{old}}$
       aplicada a $\mathbf{v}$) al diferenciar por segunda vez el gradiente de
       esa divergencia. Compruébelo frente a una diferencia finita del
       gradiente.
    1. Resuelva $F\mathbf{x} = \mathbf{g}$ aproximadamente mediante diez
       iteraciones de gradiente conjugado y escale el paso a $\xi\mathbf{x}$
       con $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$.
       Reduzca $\xi$ a la mitad hasta que la divergencia media medida sea a lo
       sumo $\Delta_{\textrm{KL}}$ y el sustituto haya aumentado.
    1. Entrene tres semillas y compárelas con las ejecuciones con recorte de la
       :numref:`subsec_ppo_ablation`: las curvas de aprendizaje, la divergencia
       medida en cada actualización y el número de reducciones a la mitad.
       ¿Cuántos cálculos de gradiente y de productos Fisher-vector emplea cada
       método por lote?
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` observaron que PPO y TRPO
       obtienen un rendimiento similar cuando se igualan sus decisiones en el
       código. Aquí ambos comparten todas las decisiones salvo la actualización
       de la política. ¿Coincide su comparación con ese resultado?
   :exlabel:`ex_ppo-trpo`

<!--en:fe4caa17-->
[Discusiones](https://d2l.discourse.group/t/36802)

<!--en:345d6ff1-->
Regiones de confianza y Proximal Policy Optimization<br>**distancia en parámetros frente a políticas · muestreo por importancia · lema de la diferencia de rendimiento · TRPO · recorte de PPO · diagnósticos del lote**

<!--en:ec0e327f-->
::: {.slide title="Por qué un paso de gradiente desperdicia un lote de 4000 pasos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:71c5dd2b-->
- **Información desaprovechada:** Miles de transiciones contienen mucha más señal de la que puede absorber un único paso de primer orden.

<!--en:e95315d2-->
- **Por qué falla la reutilización directa en varias épocas:** En cuanto $\theta$ se actualiza una sola vez, el lote proviene de una política anterior $\pi_{\theta_{\textrm{old}}}$, y las pasadas repetidas sin protección llevan las probabilidades de acción a un colapso irreversible.

<!--en:e789a251-->
::: {.slide title="La distancia en parámetros no controla la distancia entre políticas"}

<!--en:b45158bc-->
[Geometría del espacio de políticas]{.kicker}

<!--en:a48e41d5-->
- Política de Bernoulli de 1 parámetro $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ bajo dos pasos iguales de parámetro $\Delta \theta = 2$ (Achiam, 2017):
  - En $\theta = 0$ (pendiente $\sigma'(0) = 0.25$): $\pi(a{=}1)$ salta: **$0.50 \to 0.88$**.
  - En $\theta = 6$ (pendiente $\sigma'(6) \approx 0.0025$): $\pi(a{=}1)$ apenas varía: **$0.9975 \to 0.9997$**.

<!--en:d03d0cca-->
- **Trampa de saturación:** En $\theta = 6$, el score $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ casi se anula mientras que $a{=}2$ solo se muestrea una vez cada $400$ intentos, lo que atrapa a los métodos on-policy.

<!--en:f1f35ab3-->
::: {.slide title="Cambio de medida: evaluación de nuevas políticas con datos anteriores"}

<!--en:bf736773-->
[Muestreo por importancia]{.kicker}

<!--en:0f6c722b-->
- **Cancelación de la dinámica:** La distribución inicial $\mu_0(s_0)$ y la dinámica de transición $P(s_{t+1} \mid s_t, a_t)$ se cancelan por completo en $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$, de modo que solo queda $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$.

<!--en:ba7282ef-->
::: {.slide title="Por qué explotan los pesos de importancia de trayectoria completa"}

<!--en:e2fdd1e5-->
[La maldición del horizonte]{.kicker}

<!--en:6108d254-->
- **Crecimiento exponencial de la varianza:** Aunque cada razón por paso $\rho_t \in \{0.8, 1.2\}$ tenga una varianza mínima de $0.04$, el producto $W_T = \prod_{t=0}^{T-1} \rho_t$ tiene varianza $\textrm{Var}(W_T) = 1.04^T - 1$.

<!--en:078fd999-->
- **Colapso en CartPole a 500 pasos:** En $T = 500$, $\textrm{Var}(W_T) = 3.3 \times 10^8$, por lo que una sola trayectoria domina el lote; en su lugar, PPO conserva únicamente la razón de un solo paso $\rho_t(\theta)$.

<!--en:4b090456-->
::: {.slide title="El objetivo sustituto por paso"}

<!--en:1c1ddd02-->
[Aproximación local]{.kicker}

<!--en:303a02e5-->
Para eliminar el crecimiento exponencial con el horizonte, se descarta el producto histórico $\rho_0 \cdots \rho_{t-1}$ (que corrige la distribución de estados en el paso $t$) y se conserva solo la **razón de probabilidades de un solo paso** $\rho_t(\theta)$:

<!--en:c7c17a58-->
- **Coherencia de primer orden:** En $\theta = \theta_{\textrm{old}}$, cada razón vale $\rho_t(\theta_{\textrm{old}}) = 1$ y $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, por lo que $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ coincide con el gradiente de política estándar.

<!--en:fde2f17d-->
- **Qué se descarta:** El objetivo sustituto $\hat{L}(\theta)$ evalúa las probabilidades de acción de la política *nueva* bajo la distribución de visita de estados de la política *anterior*.

<!--en:927b6f28-->
::: {.slide title="El lema de la diferencia de rendimiento"}

<!--en:55053c6f-->
[Descomposición exacta del retorno]{.kicker}

<!--en:f6625ee6-->
- **Demostración telescópica (Kakade y Langford, 2002):** La suma de $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ es telescópica y se reduce a $R(\tau) - V^{\textrm{old}}(s_0)$.

<!--en:a3f8a8c0-->
- **Error del sustituto:** El objetivo sustituto poblacional $\bar{L}(\theta)$ solo sustituye la ocupación de estados nueva $d^{\pi_\theta}_\gamma(s)$ por la anterior $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$.

<!--en:6b9d9925-->
::: {.slide title="Mejora monótona y cotas de región de confianza (TRPO)"}

<!--en:414a73ea-->
[De la teoría a TRPO]{.kicker}

<!--en:2b62a928-->
- **Cota de Kakade-Langford y Schulman:** La brecha entre la mejora real $J(\theta) - J(\theta_{\textrm{old}})$ y $\bar{L}(\theta)$ queda acotada por la mayor divergencia KL entre todos los estados:
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$

<!--en:1db3b538-->
- **TRPO (Schulman et al., 2015):** Como $4\gamma/(1-\gamma)^2 \approx 40{,}000$ en $\gamma=0.99$ es demasiado conservador, TRPO maximiza $\hat{L}(\theta)$ sujeto a una restricción de KL media $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ mediante gradiente conjugado.

<!--en:85da90ea-->
::: {.slide title="PPO: recorte de primer orden en el espacio de razones de política"}

<!--en:8437012b-->
[Proximal Policy Optimization]{.kicker}

<!--en:7a48b182-->
- **PPO (Schulman et al., 2017)** sustituye la restricción de segundo orden con productos Fisher-vector de TRPO por un objetivo sustituto recortado de primer orden ($\epsilon_{\textrm{clip}} = 0.2$):
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$

<!--en:33e2322e-->
- **Cota inferior pesimista:** Cuando $\hat{A}_t > 0$, el objetivo se aplana por encima de $\rho_t = 1 + \epsilon_{\textrm{clip}}$ (gradiente nulo); cuando $\hat{A}_t < 0$, se aplana por debajo de $1 - \epsilon_{\textrm{clip}}$, lo que elimina el incentivo para empujar las razones fuera de $[0.8, 1.2]$.

<!--en:7676fd1e-->
::: {.slide title="Por qué las razones aún salen de la banda y la bonificación de entropía"}

<!--en:9a67a6d8-->
[Matices de la optimización]{.kicker}

<!--en:0f5dba15-->
- **Acoplamiento de la red compartida y momentum:** Las transiciones no recortadas de un lote mueven los pesos compartidos $\theta$ de las transiciones ya recortadas, y el acumulador de primer momento $m_t$ de Adam sigue avanzando por inercia.

<!--en:9592a239-->
- **Pendiente en el lado desfavorable y bonificación de entropía (`0.01`):** Las muestras que cruzan el lado desfavorable ($\rho < 0.8$ con $\hat{A} > 0$) conservan su pendiente restauradora, mientras que $+\beta_H H(\pi_\theta)$ mantiene las probabilidades alejadas de $0$ y $1$.

<!--en:ff52c79f-->
::: {.slide title="Implementación de los sustitutos con y sin recorte"}

<!--en:8f069e89-->
[Primitivas de código]{.kicker}

<!--en:3c0edbb7-->
Se implementan tanto el objetivo recortado de PPO como el objetivo sin recorte ponderado por importancia ($\rho_t \hat{A}_t$) para compararlos en el estudio de ablación bajo condiciones idénticas:

<!--en:512336f8-->
En esta configuración de CartPole (`ActorCritic.mlp(4, 2)` con capas `tanh` de 64 unidades y tasa de aprendizaje de Adam $10^{-2}$), se emplea GAE con $\gamma = 0.99$, $\lambda = 0.95$, `critic_steps = 20` y `num_epochs = 20` pasadas del actor por lote de 8 episodios.

<!--en:9c4b97ae-->
::: {.slide title="Actualizaciones del actor en varias épocas y diagnósticos en vivo" layout="tight" only="pytorch"}

<!--en:44740089-->
[Bucle interno de épocas]{.kicker}

<!--en:b1cd7fb1-->
Antes de cada una de las `num_epochs` pasadas sobre el lote congelado `(obs, act, adv, logp_old)`, `ppo_epochs` registra tres escalares de diagnóstico: la **fracción de recorte**, la **KL aproximada** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ y la **entropía de la política**:

<!--en:a60b7773-->
::: {.slide title="Actualizaciones del actor en varias épocas y diagnósticos en vivo (cont.)" layout="tight" only="pytorch"}

<!--en:44740089-2-->
[Bucle interno de épocas]{.kicker}

<!--en:1c76b3f2-->
Cada pasada actualiza el actor sobre el sustituto medio recortado más una bonificación de entropía y registra los tres diagnósticos:

<!--en:4553b26a-->
::: {.slide title="Actualizaciones del actor en varias épocas y diagnósticos en vivo" layout="tight" only="jax"}

<!--en:44740089-3-->
[Bucle interno de épocas]{.kicker}

<!--en:b1cd7fb1-2-->
Antes de cada una de las `num_epochs` pasadas sobre el lote congelado `(obs, act, adv, logp_old)`, `ppo_epochs` registra tres escalares de diagnóstico: la **fracción de recorte**, la **KL aproximada** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ y la **entropía de la política**:

<!--en:e0b13df8-->
::: {.slide title="Actualizaciones del actor en varias épocas y diagnósticos en vivo (cont.)" layout="tight" only="jax"}

<!--en:44740089-4-->
[Bucle interno de épocas]{.kicker}

<!--en:9474d9b5-->
Un paso compilado devuelve los diagnósticos medidos antes de actualizar; `ppo_epochs` ejecuta `num_epochs` pasos sobre el lote rellenado:

<!--en:297fc889-->
::: {.slide title="Bucle completo de entrenamiento de PPO"}

<!--en:36914a72-->
[Bucle externo]{.kicker}

<!--en:1b2e0418-->
Cada iteración externa recoge 8 episodios, congela las ventajas GAE estandarizadas (evaluadas con el crítico previo al ajuste) y las log-probabilidades anteriores, vuelve a ajustar el crítico durante 20 pasos hacia el retorno $\lambda$ y ejecuta `ppo_epochs`:

<!--en:a43b5020-->
::: {.slide title="Bucle completo de entrenamiento de PPO (cont.)"}

<!--en:36914a72-2-->
[Bucle externo]{.kicker}

<!--en:d03c6635-->
En cada iteración: recoger episodios, congelar ventajas y log-probabilidades anteriores, reajustar el crítico y ejecutar las épocas del actor:

<!--en:d603e5e5-->
::: {.slide title="La reutilización de lotes reduce a la mitad los pasos de interacción con el entorno"}

<!--en:a7187495-->
[Eficiencia muestral]{.kicker}

<!--en:5e025b69-->
- En 8 semillas con un límite de $50{,}000$ pasos de interacción con el entorno, aplicar **4 épocas** por lote alcanza el techo de retorno ($475+$) en **$\sim 25{,}000$ pasos**, la mitad de pasos y de recogidas de datos que 1 época ($\ge 50{,}000$ pasos).

<!--en:106c4043-->
- Con 1 época por lote, todas las razones valen $\rho_t = 1$ y el recorte nunca se activa, lo que reduce PPO a actor-crítico con GAE.

<!--en:09d7116d-->
- Aumentar la reutilización de 4 a 20 épocas aporta solo pequeñas mejoras adicionales de velocidad y mantiene una estabilidad completa bajo el recorte.

<!--en:d87320f1-->
::: {.slide title="Ablación: ¿qué ocurre sin recorte con 20 épocas?"}

<!--en:a4b31f09-->
[Estudio de ablación del recorte]{.kicker}

<!--en:68c49a63-->
- Con tasa de aprendizaje $10^{-2}$ y 20 épocas por lote, **todas las semillas de PPO con recorte (8/8)** alcanzan 500 y sostienen la tarea por encima de 250.

<!--en:220b0d08-->
- **Sin recorte**, las pasadas repetidas sin límite saturan la política: en 64 semillas, solo $\sim 1$ de cada $20$ sostiene la tarea y **la mitad terminan muertas** con retorno $\sim 9$ (empujando el carro siempre hacia el mismo lado hasta que cae el poste).

<!--en:55b34704-->
- Reducir la tasa de aprendizaje del actor $10\times$ hasta $10^{-3}$ evita el colapso sin recorte, pero ralentiza la convergencia de $24\text{k}$ a $\sim 40\text{k}$ pasos.

<!--en:8c2d6e88-->
::: {.slide title="Seguimiento de PPO: fracción de recorte y KL aproximada"}

<!--en:c43d1777-->
[Diagnósticos del entrenamiento]{.kicker}

<!--en:0979ecb9-->
- Como la pérdida de gradiente de política permanece cerca de cero al margen del rendimiento, se vigilan la **fracción de recorte** y la **KL aproximada** a lo largo de las 20 épocas dentro de un lote.

<!--en:8d528925-->
- En la época 1, $\rho_t = 1$ y ambas valen $0$. En PPO con recorte, la fracción fuera de la banda alcanza un máximo hacia la época 5-6 ($\sim 8$-$10\%$) y **cae a la mitad** en la época 20.

<!--en:d4b5f38f-->
- **¿Por qué desciende?** Las muestras que cruzan la banda por el lado *perdedor* ($\rho < 0.8$ para $\hat{A} > 0$) conservan su gradiente sin recorte y vuelven hacia el interior.

<!--en:e23b8b0d-->
::: {.slide title="Descenso de la entropía de la política: con recorte frente a sin recorte"}

<!--en:0c7bed25-->
[Diagnósticos de saturación]{.kicker}

<!--en:f5886b19-->
- **Determinación controlada:** PPO con recorte reduce gradualmente la entropía de la política de $0.65$ a $0.25\text{ nats}$ en 60 actualizaciones a medida que domina CartPole, frenada por la bonificación `entropy_coef = 0.01`.

<!--en:18353dab-->
- **Saturación sin recorte:** Sin recorte, la entropía de la política cae rápidamente hacia $0\text{ nats}$ mientras las pasadas repetidas empujan las probabilidades de las acciones hacia $0$ y $1$.

<!--en:6c5dc029-->
::: {.slide title="Colapso de las razones y tamaño efectivo de la muestra" layout="tight"}

<!--en:57b01190-->
[Diagnósticos de los pesos de importancia]{.kicker}

<!--en:8d819336-->
- Tras 20 pasadas sobre el mismo lote inicial, las razones con recorte permanecen agrupadas cerca de $1.0$, mientras que las razones sin recorte se acumulan cerca de $0$ y $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$.

<!--en:80d07de8-->
::: {.slide title="Colapso de las razones y tamaño efectivo de la muestra (cont.)" layout="tight"}

<!--en:57b01190-2-->
[Diagnósticos de los pesos de importancia]{.kicker}

<!--en:8470dad8-->
- **Tamaño efectivo de la muestra ($N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$):** PPO con recorte conserva **$N_{\textrm{eff}}/N \approx 96\%$-$97\%$** del lote en la época 20, mientras que la saturación sin recorte reduce $N_{\textrm{eff}}/N$ aproximadamente a la mitad ($\approx 47\%$-$55\%$, cerca de la media armónica de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$).

<!--en:134ff6d0-->
::: {.slide title="PPO en producción: recogida vectorizada y bootstrap en los cortes"}

<!--en:5012f40d-->
[Arquitectura de sistemas]{.kicker}

<!--en:361bdcc6-->
Las implementaciones de producción (`cleanrl/ppo.py`) avanzan $N = 8$ entornos en paralelo durante un horizonte fijo $T = 32$ para formar un rectángulo de trayectorias de $32 \times 8$, aplican bootstrap en el borde y entrenan con minilotes barajados:

<!--en:58ff8598-->
**Dos errores frecuentes en producción:** (1) Los episodios sin terminar en el paso $T$ deben aplicar bootstrap con $\hat{V}(s_T) \approx 100$ en lugar de cero; (2) `SyncVectorEnv` de Gymnasium se reinicia automáticamente en el paso *posterior* a la terminación, por lo que esa transición debe enmascararse fuera de GAE.

<!--en:f1135f78-->
::: {.slide title="Repaso de conceptos: umbrales de recorte y cortes por truncamiento"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7c8d0c29-->
Tres cálculos concretos para poner a prueba la intuición:

<!--en:ac454583-->
1. **Identidad en la primera pasada:** En la época 1 de un lote nuevo cuyas ventajas $\hat{A}_t$ están estandarizadas con media $0$ y varianza unitaria, ¿cuánto valen $\rho_t(\theta_{\textrm{old}})$, $L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ y $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$?

<!--en:9c0f1fc1-->
2. **Anchura relativa de la banda:** Con $\epsilon_{\textrm{clip}} = 0.2$ y $\hat{A}_t > 0$, ¿hasta qué nueva probabilidad $\pi_\theta(a_t \mid s_t)$ recompensa el objetivo aumentar una acción que tenía $\pi_{\theta_{\textrm{old}}} = 0.01$ frente a $\pi_{\theta_{\textrm{old}}} = 0.60$?

<!--en:5e9dcf88-->
3. **Bootstrap omitido en el corte:** En un corte de trayectoria a 32 pasos donde $\hat{V}(s_T) = 100$, $\gamma = 0.99$ y $\lambda = 0.95$, ¿cuánto disminuye la ventaja GAE si el corte se enmascara por error como terminal ($\hat{V}(s_T) = 0$) en el paso $T-1$ y en el paso $T-11$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e21ea8be-->
1. Todas las razones cumplen $\rho_t = 1$, por lo que $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$ y $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (el gradiente de política exacto de un paso).

<!--en:f86e7d3e-->
2. Hasta $1.2 \times 0.01 = \mathbf{0.012}$ (ganancia absoluta de $+0.002$) para la acción poco frecuente, frente a $1.2 \times 0.60 = \mathbf{0.72}$ (ganancia de $+0.12$) para la acción frecuente.

<!--en:0ae2a3f8-->
3. En el paso $T-1$ cae en $\gamma \hat{V}(s_T) = \mathbf{99}$; diez pasos antes ($T-11$) cae en $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$, lo que penaliza por error acciones buenas anteriores al corte.

<!--en:96fd4c8a-->
::: {.slide title="Resumen: optimización de políticas desde REINFORCE hasta PPO"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a33fcd14-->
| Método | Reutilización de datos por lote | Mecanismo de restricción del paso | Costo de optimización | Comportamiento en CartPole (presupuesto de $50\text{k}$) |

<!--en:be83de85-->
| **Actor-crítico + GAE** | $1$ pasada ($\rho_t = 1$) | Recorte opcional de la norma del gradiente | $1$ paso de primer orden | Alcanza $\sim 450$ cerca de $50{,}000$ pasos |

<!--en:c3da831d-->
| **Razón de importancia sin recorte** | $K$ pasadas sobre $\rho_t \hat{A}_t$ | Ninguno (razón sin límite) | $K$ pasos de primer orden | Colapsa a un retorno $\sim 9$ con $K=20, \eta=10^{-2}$ |

<!--en:fd3944ad-->
| **TRPO** | $1$ paso con búsqueda lineal | Restricción estricta de KL media $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | Gradiente conjugado ($F\mathbf{x}=\mathbf{g}$) | Progreso monótono, mayor cómputo por actualización |

<!--en:7a4ebd2a-->
| **PPO con recorte** | $4$-$20$ épocas sobre $L^{\textrm{CLIP}}$ | Recorte unilateral de la razón $1 \pm \epsilon_{\textrm{clip}}$ | $K$ pasos de primer orden de Adam | Resuelve CartPole ($475+$) en $\sim 25{,}000$ pasos |
