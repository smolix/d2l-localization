<!--en:fc3d36c5-->
# Optimización de políticas con regularización KL

<!--en:d0beca46-->
Todos los métodos del :numref:`chap_reinforcement_learning` y los vistos hasta aquí en este capítulo suponían que alguien había escrito explícitamente la recompensa. En un lago helado o en un carro con un péndulo eso es sencillo: llegar a la meta, mantener el péndulo erguido. En la mayoría de las tareas que realmente importan, no lo es. Nadie puede escribir una fórmula que puntúe una respuesta útil, un cambio de carril seguro o una demostración legible. Sin embargo, las personas sí pueden observar dos intentos e indicar cuál prefieren, y es posible ajustar una recompensa a ese tipo de comparaciones. Así fue como se enseñó a ser útiles a los primeros modelos conversacionales de uso masivo: se ajustó un modelo de recompensa (en inglés, reward model) a comparaciones humanas y luego se entrenó una política (en inglés, policy) frente a él :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`.

<!--en:319e913c-->
Una recompensa ajustada plantea un problema que una escrita a mano nunca presentó. El modelo solo es preciso donde los datos de comparación aportan información y conjetura en el resto del espacio, mientras que un optimizador busca en todas partes. Si el optimizador encuentra una región que las comparaciones nunca cubrieron y donde la recompensa ajustada resulta ser alta, se dirige hacia allí y la calidad real cae. El remedio adoptado en la práctica consiste en imponer un costo a la política por alejarse de la política que generó las comparaciones, mediante una penalización sobre la divergencia KL respecto a esa referencia. La región de confianza (en inglés, trust region) de la :numref:`sec_ppo` limitaba cuánto se desplaza cada actualización respecto a la política anterior. Esta penalización, en cambio, forma parte de la función objetivo, de modo que modifica la solución y no solo el camino hacia ella; además, esa solución tiene forma cerrada: la distribución de referencia reponderada por la exponencial de la recompensa.

<!--en:1cf39c2d-->
Primero construimos un mundo de cuadrícula cuya recompensa real conocemos, ajustamos una recompensa a partir de comparaciones y observamos cómo un optimizador explota sus lagunas. Luego resolvemos el problema penalizado para una sola decisión, extendemos la solución a múltiples pasos y analizamos cómo la calidad real primero sube y luego cae a medida que la política se aleja de su referencia.

<!--en:148cb1bb-->
## Aprendizaje de una recompensa a partir de comparaciones

<!--en:ab86a2ac-->
Para ver qué falla necesitamos una tarea cuya recompensa real conozcamos, de modo que podamos ocultársela al algoritmo de aprendizaje y aun así evaluar el resultado. Un pequeño mundo de cuadrícula nos ofrece justo eso.

<!--en:9bc01399-->
### El mundo de cuadrícula y su política de referencia

<!--en:e6484a88-->
El entorno es una cuadrícula de $4 \times 4$ con movimientos deterministas, mostrada en la :numref:`fig_rl_reward_gridworld`. Cada episodio comienza en la casilla superior izquierda y termina al entrar en la meta de la esquina inferior derecha, que otorga $+1$. Cualquier otro movimiento cuesta $0.04$, y entrar en cualquiera de las dos casillas de peligro contiguas de la segunda fila, el *carril de peligro*, cuesta $1.5$. La recompensa real $r^*(s, a)$ es el pago correspondiente a la casilla a la que conduce la acción $a$ desde el estado $s$. Las casillas se numeran fila por fila, de modo que el inicio es el estado $0$, las casillas de peligro son los estados $5$ y $6$, y la meta es el estado $15$. Las acciones de $0$ a $3$ desplazan al agente hacia la izquierda, abajo, derecha y arriba, y un movimiento contra la pared lo deja donde está.

<!--en:4b24691b-->
![El mundo de cuadrícula de esta sección. (a) Los episodios comienzan en el estado 0 (S) y terminan en la meta, el estado 15 (G, $+1$); entrar en una casilla de peligro, 5 o 6, cuesta $1.5$ y cualquier otro movimiento cuesta $0.04$. Cada casilla indica en cuántas de las 1000 trayectorias de referencia se visita. (b) El soporte de cada par estado-acción: cada casilla se divide en cuatro triángulos correspondientes a los movimientos hacia la izquierda, abajo, derecha y arriba, sombreados según el número de trayectorias que contienen el par (escala logarítmica); una cruz marca los pares que nunca ocurren y los ocho movimientos hacia el carril de peligro aparecen perfilados.](../img/mdl-rl-reward-gridworld.svg)

<!--en:ba42d842-->
Recopilaremos las comparaciones a partir de trayectorias de una política fija, la *política de referencia* $\pi_{\textrm{ref}}$ (en inglés, reference policy). La hacemos competente pero dubitativa: una función softmax de los valores de acción óptimos con temperatura $0.25$, $\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$. En el inicio, los dos movimientos hacia la meta tienen $Q^* = 0.59$ y los dos contra las paredes tienen $0.52$, de modo que la referencia elige cada movimiento bueno con probabilidad $0.28$ y cada movimiento desperdiciado con probabilidad $0.22$. Un movimiento hacia una casilla de peligro vale aproximadamente $1.5$ menos que las alternativas, lo que la función softmax convierte en una probabilidad cercana a $e^{-6}$, así que la referencia rara vez entra allí. La celda construye los arrays $P[s, a, s']$ y $r^*[s, a]$ como un `d2l.TabularMDP` (:numref:`sec_mdp`), calcula $Q^*$ ejecutando `d2l.value_iteration` y aplicando una operación `backup` adicional (:numref:`sec_valueiter`), y forma la referencia:

<!--en:e10c125b-->
### Preferencias y el modelo de Bradley-Terry

<!--en:327a31ba-->
Una comparación indica cuál de dos trayectorias prefirió un evaluador, pero no por cuánto. El modelo de Bradley-Terry :cite:`Bradley.Terry.1952` convierte este tipo de respuestas en un modelo estadístico. Asigna a cada candidato una puntuación escalar, en este caso el retorno $r(\tau)$ de una trayectoria bajo la recompensa $r$, y trata cada comparación como una observación ruidosa de la diferencia de puntuaciones:

<!--en:7e150e45-->
Así, dos trayectorias con retornos iguales tienen probabilidad un medio de ser preferidas en cualquier sentido, y una diferencia de una unidad de retorno hace que la mejor gane aproximadamente tres de cada cuatro veces.

<!--en:a29ac1a9-->
En el mundo de cuadrícula, el retorno es lineal respecto a la recompensa. Sea $\mathbf{c}(\tau)$ el vector de recuentos descontados de visitas de una trayectoria, con un elemento por cada par estado-acción: el elemento $(s, a)$ suma $\gamma^t$ en cada paso $t$ en el que la trayectoria toma la acción $a$ en el estado $s$. Entonces $r(\tau) = \mathbf{c}(\tau)^\top r$, con la recompensa aplanada en $64$ elementos, y ajustar la :eqref:`eq_bradley_terry` equivale a una regresión logística con características $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ y la recompensa como pesos. `sample_traj` devuelve $\mathbf{c}(\tau)$ para una trayectoria de $\pi_{\textrm{ref}}$ que termina en la meta o tras $40$ pasos, y `X` apila $1000$ de ellas. Etiquetamos $6000$ pares aleatorios mediante lanzamientos de moneda con las probabilidades de la :eqref:`eq_bradley_terry` bajo $r^*$ y ajustamos $\hat r$ por ascenso de gradiente sobre la log-verosimilitud, con un pequeño decaimiento de pesos (en inglés, weight decay) de $0.02$ para que el ajuste esté bien definido en los pares con pocos datos. `episodes` cuenta los episodios en los que aparece cada par, `core` marca los pares que aparecen en al menos $50$ y `into` enumera los cuatro movimientos hacia el carril de peligro desde arriba y desde los lados:

<!--en:4c863eed-->
El ajuste tiene un error RMS de $0.19$ en los cuarenta y seis pares de `core`. Nueve pares nunca ocurren: las cuatro acciones en la meta, donde cada episodio ya ha terminado, y los cinco marcados con cruces en la :numref:`fig_rl_reward_gridworld`. Sus recompensas ajustadas permanecen en el valor inicial de cero. Cada uno de los movimientos hacia el carril de peligro desde arriba y desde los lados aparece en entre dos y cuatro de los mil episodios, y los dos desde abajo nunca ocurren. Son demasiado pocos para alejar la recompensa ajustada de cero, donde comenzaron los pesos y hacia donde los atrae el decaimiento de pesos; en realidad, cada uno cuesta $1.5$. En cambio, un modelo neuronal de recompensa extrapolaría según su sesgo inductivo (en inglés, inductive bias), para bien o para mal (ejercicio :exref:`ex_regularized-neural-reward-models`).

<!--en:ba8a869f-->
### Invariancia al moldeado de la recompensa

<!--en:e9ce26e6-->
Un error RMS de $0.19$ frente a costos por paso de $0.04$ parece grande, pero casi todo resulta invisible para cualquier comparación. El moldeado de la recompensa mediante un potencial (en inglés, potential-based shaping), introducido en la :numref:`sec_mdp`, añade $\gamma \Phi(s') - \Phi(s)$ a la recompensa de cada movimiento de $s$ a $s'$, para una función $\Phi$ sobre los estados con $\Phi = 0$ en la meta, y en la :numref:`sec_valueiter` demostramos que deja intacta la política óptima. A lo largo de una trayectoria estos términos se cancelan de forma telescópica, de modo que toda trayectoria que parte del estado $0$ y llega a la meta cambia su retorno en la misma cantidad, $-\Phi(0)$. Como cada comparación enfrenta dos trayectorias que parten del estado $0$, el desplazamiento se cancela en $r(\tau) - r(\tau')$ y la :eqref:`eq_bradley_terry` no puede detectarlo. (Una de cada diez trayectorias se interrumpe tras cuarenta pasos y conserva un término final $\gamma^{40}\Phi(s_{40})$, demasiado pequeño para fijar $\Phi$). Por tanto, las comparaciones determinan la recompensa solo salvo un término de moldeado, y entre las recompensas que no pueden distinguir, el decaimiento de pesos prefiere la que tiene los pesos más pequeños.

<!--en:b1323ab7-->
La celda busca el potencial cuyo término de moldeado explica mejor el error del ajuste en `core`, en el sentido de mínimos cuadrados. La fila $(s, a)$ de `F` multiplica $\Phi$ para dar $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$, y eliminar la última columna impone $\Phi(15) = 0$:

<!--en:fe01b9bd-->
Al eliminar el término de moldeado queda un error RMS de $0.03$: salvo el moldeado, el ajuste es bueno donde hay datos. El potencial sube desde aproximadamente $0.8$ en el inicio hasta cerca de $0.9$ junto a la meta; en las casillas de peligro, que ningún par de `core` toca, queda indeterminado. Un potencial así resta aproximadamente $0.9$ al movimiento hacia la meta y alrededor de $(1 - \gamma) \times 0.8 = 0.04$ a cualquier otro movimiento, que es justo lo que muestran las recompensas impresas: el último movimiento paga $0.09$ en lugar de $1$, y un movimiento ordinario cuesta $0.08$ en lugar de $0.04$. Ambas recompensas ordenan igual cada par de trayectorias que parten del estado $0$, y la ajustada tiene pesos más pequeños. Bajo ella, los movimientos hacia el peligro, estimados cerca de cero, resultan más baratos que un movimiento ordinario.

<!--en:c2b6e132-->
Los modelos de lenguaje presentan la misma invariancia. En ese caso, una comparación enfrenta dos respuestas $y$ e $y'$ a un mismo prompt $x$, y una recompensa $r(x, y) + f(x)$, para cualquier función $f$ del prompt, predice todas las comparaciones igual que $r(x, y)$; por tanto, una recompensa aprendida solo queda identificada de forma relativa a cada prompt (ejercicio :exref:`ex_regularized-identifiability`). Los métodos de gradiente de política no se ven afectados: restar a la recompensa una función del prompt constituye un nivel de referencia (en inglés, baseline), lo que deja intacto el gradiente esperado (:numref:`sec_baselines`). La media del grupo de GRPO es un nivel de referencia de ese tipo, salvo que incluye la propia recompensa de la respuesta, lo que escala la actualización esperada por $(K-1)/K$ en grupos de $K$ respuestas, como mostró esa sección.

<!--en:ab13107e-->
## Optimización de una recompensa ajustada

<!--en:ea876bc4-->
Ahora hacemos lo que haría un agente con la recompensa ajustada: encontrar la política que la maximiza. Como conocemos la dinámica, la iteración de valores la encuentra. `plan` devuelve la política determinista óptima para una recompensa en forma de filas one-hot. `ret` devuelve el retorno exacto de una política desde el estado $0$ mediante `policy_value` de la :numref:`sec_valueiter`, que resuelve las ecuaciones lineales de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ en un solo paso. Planificamos una vez con la recompensa verdadera y otra con la recompensa ajustada, y evaluamos ambos planes bajo ambas recompensas:

<!--en:0efb27ef-->
Bajo la recompensa ajustada, el plan obtenido con $\hat r$ logra una puntuación de $-0.03$, por encima del $-0.24$ del óptimo verdadero. La puntuación ajustada del óptimo verdadero queda $0.83$ por debajo de su puntuación verdadera, cerca del desplazamiento del moldeado $\Phi(0) = 0.78$, de modo que solo las diferencias entre puntuaciones ajustadas tienen significado. Bajo la recompensa verdadera, los dos planes obtienen $-2.11$ y $+0.59$. El plan sobre $\hat r$ recorre $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$, directamente a través de ambas casillas de peligro, una ruta tan corta como la segura por el borde y más barata según $\hat r$. La iteración de valores optimizó la recompensa que recibió; el fallo está en la recompensa fuera de los datos de la referencia. En $24$ conjuntos de datos de preferencias generados con distintas semillas, el plan sobre $\hat r$ cruza las casillas de peligro en $19$ y no llega nunca a la meta en otros $4$; solo un conjunto de datos produce el óptimo verdadero.

<!--en:a8c22151-->
Este fallo tiene nombre. La ley de Goodhart establece que una medida pierde su valor en cuanto se convierte en objetivo. En aprendizaje por refuerzo, cuando una política obtiene una puntuación alta con una recompensa especificada o ajustada pero desvirtúa el objetivo previsto, se dice que *manipula* la recompensa (en inglés, reward hacking), y muchos casos están catalogados en :cite:`Krakovna.Uesato.Mikulik.ea.2020`. La bonificación por acercarse a la meta de la :numref:`sec_valueiter`, que hacía que la política óptima diera vueltas sin fin, obedecía al mismo mecanismo con un error escrito a mano. Aquí el error es estadístico y aparece donde los datos son escasos.

<!--en:14cc3d0d-->
## El objetivo regularizado por KL

<!--en:9b48f23f-->
La recompensa ajustada solo merece confianza allí donde actuó la política de referencia. Una política que permanece cerca de la referencia se mantiene donde hay datos, por lo que penalizamos alejarse de ella. La divergencia KL es la medida natural aquí: es una esperanza bajo la propia política, de modo que se puede estimar a partir de sus propias muestras, y resulta infinita para cualquier política que elija una acción que la referencia nunca toma. Para una sola decisión con recompensa $r(a)$ sobre un conjunto finito de acciones, una referencia $\pi_{\textrm{ref}}$ y un coeficiente $\beta > 0$, el *objetivo regularizado por KL* es

<!--en:a905877c-->
El primer término es la recompensa esperada, y el segundo resta $\beta$ unidades de recompensa por cada nat de divergencia respecto a la referencia. El coeficiente $\beta$ es el peso de la penalización; la referencia permanece fija.

<!--en:929a3a5f-->
### El óptimo en forma cerrada para una decisión

<!--en:e9a2c8e1-->
**Proposición.** Para $\beta > 0$, el objetivo de la :eqref:`eq_kl_objective` alcanza su máximo con la única política

<!--en:92915056-->
y el valor máximo es $\beta \log Z$.

<!--en:37fb2ef8-->
**Demostración.** Por construcción, $r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$. Al sustituir en el objetivo, para cualquier política $\pi$,

<!--en:2bbcbce9-->
La desigualdad de Gibbs, demostrada en el :numref:`chap_mdl-information-theory`, garantiza que la divergencia restante es no negativa y se anula exactamente cuando $\pi = \pi^\star$. $\blacksquare$

<!--en:505d003f-->
Así, el óptimo multiplica la referencia por una inclinación exponencial (en inglés, exponential tilt) $e^{r/\beta}$ y renormaliza, y el valor que alcanza es el logaritmo de una función de partición. La :numref:`fig_rl_kl_tilting` representa este producto para cinco acciones. Allí la referencia no es monótona en la recompensa de manera deliberada, y su caída en la segunda acción sobrevive a una inclinación suave: el óptimo repondera la referencia en lugar de ordenar las acciones según la recompensa.

<!--en:6b6b1e4a-->
![El óptimo del objetivo penalizado como producto. Cada fila multiplica la referencia $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ por la inclinación $e^{r/\beta}$ correspondiente a la recompensa $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ y renormaliza para obtener $\pi^\star$; la fila superior usa $\beta = 2$ y la inferior $\beta = 0.2$. La caída de la referencia en $a_2$ sobrevive en $\pi^\star$ en la fila superior y queda anulada en la inferior. Los márgenes anotan los dos límites: $\beta \to \infty$ devuelve la referencia y $\beta \to 0$, una masa puntual en la mejor acción.](../img/mdl-rl-kl-tilting.svg)

<!--en:3912cca1-->
Dos casos límite completan el enunciado. En primer lugar, el óptimo hereda el soporte de la referencia. Si $\pi_{\textrm{ref}}(a) = 0$, cualquier política que asigne masa a $a$ tiene divergencia infinita, y la :eqref:`eq_kl_optimum` asigna a $a$ probabilidad cero, sea cual sea su recompensa. En segundo lugar, cuando $\beta \to 0$, el óptimo se concentra en la mejor acción dentro del soporte de $\pi_{\textrm{ref}}$; si varias acciones empatan en el primer lugar, el límite es la referencia renormalizada sobre el conjunto empatado.

<!--en:ef79f783-->
Comprobamos la proposición numéricamente resolviendo la :eqref:`eq_kl_objective` con un método iterativo que desconoce la forma cerrada. `solve_kl` ejecuta ascenso de gradiente exponenciado: multiplica la política actual por la exponencial del producto del tamaño de paso y el gradiente, $r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$, y renormaliza sobre el símplex. El término $+1$ es igual para todas las acciones y se cancela al normalizar, por lo que el código lo omite:

<!--en:d0946f5e-->
Al disminuir $\beta$ de $5$ a $0.2$, la recompensa esperada sube de $1.38$ a $2.99$ y la divergencia de $0.02$ a $1.84$ nats. Las dos filas de la :numref:`fig_rl_kl_tilting` corresponden a los óptimos en $\beta = 2$, con una divergencia de $0.15$ nats, y en $\beta = 0.2$. Ahora comparamos cada iterado convergido con la :eqref:`eq_kl_optimum`, y el valor del objetivo alcanzado con $\beta \log Z$. `pi_star` evalúa la forma cerrada y resta la mayor recompensa dentro de la exponencial para evitar un desbordamiento; el desplazamiento se cancela al normalizar:

<!--en:aaaa20c5-->
Los iterados coinciden con la forma cerrada hasta la resolución de punto flotante para cada $\beta$, y el objetivo coincide con $\beta \log Z$ hasta seis cifras decimales.

<!--en:ee151e74-->
### Cuatro consecuencias de la forma cerrada

<!--en:ef367dee-->
**Sin la penalización, el óptimo es una masa puntual.** Hacer tender $\beta \to 0$ en la :eqref:`eq_kl_optimum` envía toda la masa a la acción de mayor recompensa o, en caso de empate, a la distribución de la referencia sobre el conjunto empatado. Este es el problema sin regularizar, cuya solución es el argmax. La afirmación se refiere al óptimo, no a la evolución de una ejecución de entrenamiento concreta. La entropía de la política de PPO en la :numref:`sec_ppo` disminuyó durante el entrenamiento, lo que es acorde con un desplazamiento hacia el óptimo casi determinista del objetivo de PPO ligeramente regularizado por entropía. Una penalización con un peso mayor hace que la política óptima sea estocástica.

<!--en:fd0b6592-->
**El coeficiente interpola entre la referencia y el argmax.** La forma cerrada para un $\beta$ muy grande y otro muy pequeño:

<!--en:413ca2b2-->
Un $\beta$ grande reproduce la referencia, un $\beta$ pequeño es voraz, y cada política intermedia es el óptimo exacto para algún valor de $\beta$.

<!--en:09d1f14c-->
**Una referencia uniforme convierte la penalización en una bonificación de entropía.** Frente a una referencia uniforme, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$, de modo que la penalización equivale a una bonificación $\beta H(\pi)$ por entropía más una constante, y la :eqref:`eq_kl_objective` se convierte en el objetivo de *entropía máxima*. La forma cerrada se particulariza en la función softmax de la recompensa:

<!--en:fb4e22b1-->
Esta es la forma de las políticas softmax de la :numref:`sec_policygradient`. La regla de exploración de Boltzmann de la :numref:`sec_exploration`, con $\beta$ como temperatura, es por tanto el óptimo exacto de un objetivo de un solo paso con una bonificación de entropía.

<!--en:3a4635a7-->
**El óptimo es una distribución a posteriori.** La forma cerrada de la :eqref:`eq_kl_optimum` tiene la estructura de la regla de Bayes: $\pi_{\textrm{ref}}$ es una distribución a priori, $e^{r/\beta}$ una verosimilitud sin normalizar, $\pi^\star$ la distribución a posteriori y $Z$ la constante de normalización. Los métodos de control como inferencia se apoyan en esta identidad: interpretan las recompensas como log-verosimilitudes de un suceso llamado optimalidad y la optimización regularizada de políticas como inferencia variacional :cite:`Levine.2018,Korbak.Perez.Buckley.2022`.

<!--en:5c57fe22-->
### La frontera para una decisión

<!--en:a75526a0-->
Cada $\beta$ produce un óptimo, con una recompensa esperada y una divergencia respecto a la referencia. Al variar $\beta$ se traza la mejor recompensa alcanzable para cada divergencia, la *frontera recompensa-divergencia*:

<!--en:0b136b8a-->
La frontera comienza en la recompensa media de la referencia, $1.15$, y termina en la masa puntual sobre la mejor acción, cuya divergencia es $\log(1/0.15) = 1.90$ nats. Es creciente y cóncava, con pendiente $\beta$ en el óptimo correspondiente a $\beta$ (ejercicio :exref:`ex_regularized-frontier-is-concave`), de modo que cada nat adicional aporta menos recompensa. Las dos filas de la :numref:`fig_rl_kl_tilting` son dos puntos de esta curva. El muestreo del mejor de $N$ (en inglés, best-of-N sampling), que extrae $N$ respuestas de la referencia y conserva la de mayor recompensa, avanza a lo largo del mismo eje sin ningún entrenamiento: su divergencia respecto a la referencia es como máximo $\log N - (N-1)/N$, alrededor de $1.8$ nats para $N = 16$ :cite:`Gao.Schulman.Hilton.2023`. En el mundo de cuadrícula trazaremos el mismo tipo de curva, pero la evaluaremos con la recompensa verdadera en lugar de la recompensa que se optimiza.

<!--en:86785d58-->
### Región de confianza frente a penalización

<!--en:bed9e39b-->
Tanto las regiones de confianza como la penalización con referencia fija emplean la divergencia KL, pero en papeles distintos.

<!--en:eefab72b-->
> **Dos usos de la divergencia KL.** Una **región de confianza** (:numref:`sec_ppo`) mide la divergencia respecto al *iterado anterior*. Limita cada actualización y protege una aproximación local, y su referencia se desplaza tras cada actualización. Una **penalización con referencia fija** (esta sección) forma parte del objetivo y traslada el óptimo a la :eqref:`eq_kl_optimum`. El ajuste fino al estilo PPO de modelos de lenguaje usa ambas: un objetivo sustituto recortado respecto a la política de muestreo para lograr actualizaciones estables, y una penalización de la recompensa respecto al modelo inicial congelado para controlar la política final :cite:`ouyang2022training`.

<!--en:1b3b3608-->
La forma cerrada muestra adónde conduce una región de confianza por sí sola. Supongamos que cada actualización resuelve exactamente su problema de región de confianza, con un peso $\tilde{\beta}$ sobre la divergencia respecto al iterado anterior, $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$, partiendo de $\pi_0 = \pi_{\textrm{ref}}$. Por la proposición, cada paso multiplica la política por $e^{r/\tilde{\beta}}$, de modo que tras $k$ pasos

<!--en:fa291fc4-->
la forma cerrada con coeficiente $\tilde{\beta}/k$. A medida que $k$ crece, el coeficiente tiende a cero y los iterados se aproximan a la masa puntual en la mejor acción. Una región de confianza moldea el camino pero no el destino; solo una referencia fija cambia el punto al que convergen los iterados (ejercicio :exref:`ex_regularized-moving-reference`).

<!--en:c8649d96-->
### La dirección de la divergencia

<!--en:5fd7646b-->
La penalización $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ es la divergencia *inversa* en la taxonomía de la :numref:`sec_mdl-fwd-vs-rev-kl`, una esperanza bajo $\pi$ que se puede estimar a partir de las propias muestras de la política. La forma cerrada muestra cómo trata a una acción $a$ cuya recompensa queda por debajo de la mejor en $\Delta(a) > 0$: en relación con la mejor acción, su probabilidad bajo $\pi^\star$ es su probabilidad de referencia multiplicada por $e^{-\Delta(a)/\beta}$. La penalización directa $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ es infinita para cualquier política que descarte una acción que la referencia toma, y su óptimo mantiene cada acción en un suelo de orden $\beta / \Delta(a)$ veces su probabilidad de referencia (ejercicio :exref:`ex_regularized-forward-kl-penalty`). Ambas direcciones mantienen con probabilidad positiva toda acción que toma la referencia para cualquier $\beta > 0$. Se diferencian en la rapidez con que se desvanecen las malas acciones al disminuir $\beta$: exponencialmente en $1/\beta$ con la penalización inversa y solo linealmente en $\beta$ con la directa.

<!--en:c2e395fc-->
## La actualización suavizada

<!--en:47ba30c4-->
El mundo de cuadrícula no es una sola decisión. En un MDP la penalización se aplica en cada paso, y el objetivo desde el estado $0$ pasa a ser

<!--en:b4ee811c-->
En cada estado, la política afronta un problema de una sola decisión como el que acabamos de resolver. La cuestión es con qué recompensa debe ponderarse esa decisión.

<!--en:98f74941-->
### Un paso antes del final

<!--en:a8b4f3bf-->
En la última decisión de un episodio, el valor de una acción es su recompensa y la proposición se aplica tal cual: el óptimo allí es la referencia ponderada por $e^{r/\beta}$, y el estado vale $\beta \log Z$. Un paso antes, el valor de una acción es su recompensa más el valor del estado al que conduce. Ese valor es lo que logra *allí* la política óptima bajo la penalización, $\beta \log Z$, que es menor que la mejor recompensa disponible en ese estado. La política óptima en el último paso elige esa mejor acción solo con cierta probabilidad y además paga la penalización.

<!--en:79cc524d-->
Un ejemplo de dos pasos concreta la diferencia. Consideremos la decisión de cinco acciones de la :numref:`fig_rl_kl_tilting` con $\beta = 2$ como el último paso de un episodio: su valor es $\beta \log Z = 1.44$, aunque su mejor recompensa es $3$. Un paso antes, el agente elige entre entrar en esa decisión, que no paga nada de inmediato, y detenerse con una recompensa segura de $2$; la referencia elige cada opción con probabilidad un medio y no hay descuento. La celda pondera la primera decisión una vez con el valor suavizado $1.44$ y otra con la mejor recompensa $3$, y evalúa el objetivo penalizado de ambas políticas de dos pasos:

<!--en:00962bd3-->
Ponderar con el valor suavizado alcanza el óptimo, el valor $\beta \log Z$ de la primera decisión. Ponderar con la mejor recompensa valora la segunda decisión en $3$, aunque la política penalizada solo obtiene allí $1.44$, por lo que entra con demasiada frecuencia y pierde aproximadamente $0.15$. La ponderación debe usar el valor que tiene en cuenta todas las recompensas posteriores *y* todas las penalizaciones posteriores.

<!--en:f8b3ad01-->
### Iteración de valores suavizada

<!--en:2951065b-->
Escribir este valor en cada estado proporciona la forma general. Sea $Q_\beta(s, a)$ el valor de la acción $a$ en el estado $s$ bajo el objetivo penalizado, y $V_\beta(s)$ el valor del estado $s$. Al aplicar la proposición en cada estado, con $Q_\beta(s, \cdot)$ en el papel de la recompensa,

<!--en:c0f3833b-->
y la política óptima es $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$. Estas son las ecuaciones de optimalidad de Bellman de la :numref:`sec_valueiter` con el máximo sobre las acciones sustituido por un log-sum-exp ponderado por la referencia, un *máximo suavizado* (en inglés, soft maximum) que tiende al máximo estricto sobre el soporte de la referencia cuando $\beta \to 0$. El máximo estricto presenta sesgo al alza cuando los valores de acción son estimaciones ruidosas, como demostró la :numref:`sec_qlearning`; el log-sum-exp, al ser convexo, también presenta sesgo al alza, solo que de forma menos marcada. Con una referencia uniforme, esto corresponde a la iteración de valores suavizada del aprendizaje por refuerzo de entropía máxima.

<!--en:b5fdcdf6-->
La iteración de valores resolvía las ecuaciones estrictas mediante el barrido $V \leftarrow \max_a \textrm{backup}(V)$ a partir de $V = 0$. El mismo barrido con el máximo suavizado resuelve la :eqref:`eq_soft_backup`. La demostración de que el barrido estricto es contractivo (:numref:`subsec_vi_contraction`) solo utilizó dos propiedades del máximo: es monótono y sumar una constante a cada elemento suma esa misma constante al máximo. El máximo suavizado posee ambas propiedades, de modo que el barrido suavizado también es una $\gamma$-contracción para todo $\beta > 0$ y para toda referencia (ejercicio :exref:`ex_regularized-soft-backup-transplanted`). `soft_max` calcula el máximo suavizado de cada fila de un array de valores de acción, tras restar el máximo de la fila por estabilidad numérica, y devuelve junto con él la política ponderada. `soft_v` itera `backup` seguido de `soft_max`:

<!--en:fb3276ac-->
### Retorno verdadero frente al presupuesto de KL

<!--en:3a317166-->
Trazamos ahora la frontera en el mundo de cuadrícula con un cambio: el optimizador ve la recompensa ajustada $\hat r$, y evaluamos con la verdadera. Para cada uno de los $36$ valores de $\beta$, desde $10$ hasta $10^{-2.5}$, `soft_v` calcula el óptimo penalizado exacto $\pi_\beta$ para $\hat r$, y registramos su retorno verdadero, su retorno ajustado y su divergencia respecto a la referencia. Como divergencia usamos la penalización del objetivo del MDP, $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$ desde el estado $0$. Esta cantidad coincide con la divergencia KL entre las distribuciones de trayectorias que generan $\pi_\beta$ y $\pi_{\textrm{ref}}$ cuando cada episodio también termina con probabilidad $1 - \gamma$ después de cada paso (ejercicio :exref:`ex_regularized-trajectory-divergence`). El código pondera las divergencias por estado `kl` mediante `visits`, el número esperado descontado de visitas a cada estado desde el estado $0$, que se obtiene al resolver un único sistema lineal con la matriz de transición de $\pi_\beta$. También registra el mayor residuo de la :eqref:`eq_soft_backup` a lo largo del barrido de valores:

<!--en:b89dce5e-->
Cada punto de la gráfica es un óptimo exacto del objetivo penalizado; el mayor residuo de Bellman está por debajo de $10^{-10}$. El retorno ajustado crece en todo el recorrido, y para óptimos exactos tiene que hacerlo. Si $\beta_1 < \beta_2$ y los óptimos tienen retornos ajustados $J_1, J_2$ y divergencias $D_1, D_2$, la optimalidad implica $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ y $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$. Al sumar ambas desigualdades resulta $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$, de donde $D_1 \geq D_2$, y la primera desigualdad da entonces $J_1 \geq J_2$.

<!--en:086a5e43-->
El retorno verdadero se comporta de otra manera. Sube desde el $-0.12$ de la referencia hasta $+0.53$ en $3.7$ nats, cerca del óptimo verdadero de $+0.59$, y luego cae hasta $-1.83$ a medida que la política se concentra en el carril de peligro. Un empuje moderado sobre la recompensa ajustada mejora el retorno verdadero, mientras que uno más fuerte explota los movimientos que los datos nunca midieron. A lo largo de $24$ conjuntos de datos de preferencias, el máximo se sitúa entre unos $+0.5$ y el óptimo $+0.59$ en unos pocos nats, y el retorno verdadero cae después en $21$ de ellos. En los otros tres no cae dentro del intervalo barrido: en uno el óptimo ajustado coincide con el verdadero, y en dos los valores ajustados de las rutas segura y peligrosa casi empatan, por lo que el óptimo penalizado mantiene la ruta segura hasta $\beta = 10^{-2.5}$. La distancia entre el máximo y la referencia, así como la profundidad de la caída, dependen de lo bien que cubran las comparaciones el peligro y de cuál sea su costo. :citet:`Gao.Schulman.Hilton.2023` midieron la misma subida y caída en modelos de lenguaje optimizados frente a un modelo de recompensa aprendido y evaluados con uno reservado aparte.

<!--en:3436b4dd-->
El máximo del retorno verdadero es invisible para el optimizador, que solo ve la curva ajustada, y esa curva crece de forma monótona. Por ello, en la práctica se elige $\beta$ evaluando la política frente a algo distinto del modelo de recompensa con el que se entrenó: comparaciones reservadas, juicios humanos o un verificador. Con una referencia uniforme la misma penalización es una bonificación de entropía, y la :numref:`sec_sac` construye un método actor-crítico off-policy para acciones continuas que la maximiza. Su crítico evalúa su propia política bajo la recompensa con la bonificación de entropía en lugar de iterar la actualización log-sum-exp; por la identidad de la demostración de la proposición, ambos coinciden cuando la política es la ponderada. La :numref:`sec_rl_sequences` aplica la forma cerrada de la :eqref:`eq_kl_optimum` a la tarea del verificador del :numref:`chap_reinforcement_learning`, donde predice el valor de $\beta$ a partir del cual una respuesta evasiva deja de resultar rentable. Todos los métodos vistos hasta ahora han aprendido a partir de muestras recientes de la política actual o de un modelo conocido; la :numref:`sec_dqn` plantea si una red puede aprender valores de acción a partir de transiciones almacenadas de cualquier política, como hacía la tabla Q de la :numref:`sec_qlearning`.

<!--en:30ac03ff-->
## Resumen

<!--en:ee16d8bf-->
Una recompensa ajustada a comparaciones solo es precisa allí donde existen comparaciones. Las comparaciones entre trayectorias que parten de un mismo inicio no pueden detectar un moldeado de la recompensa mediante un potencial, y los pares que los datos nunca cubren conservan el valor inicial del ajuste. Un optimizador explota esos huecos: en el mundo de cuadrícula, el plan obtenido con la recompensa ajustada atraviesa casillas de peligro en las que la política de referencia rara vez entraba. Penalizar la divergencia KL respecto a la referencia modifica la función objetivo, y su óptimo exacto es la referencia ponderada por $e^{r/\beta}$, con valor $\beta \log Z$; con una referencia uniforme, la penalización se convierte en una bonificación de entropía. En un MDP, la ponderación utiliza el valor de acción suavizado, que satisface una ecuación de Bellman con un log-sum-exp en lugar del máximo. En un barrido de valores del peso de la penalización, el retorno ajustado crece de forma monótona mientras que el retorno verdadero alcanza un máximo a una divergencia moderada y luego cae, por lo que ese peso debe elegirse mediante una evaluación que el optimizador no vea.

<!--en:2294243a-->
## Ejercicios

<!--en:7c33e22b-->
1. **Identificabilidad y escala.** El modelo de Bradley-Terry de la
   :eqref:`eq_bradley_terry` se ajusta a comparaciones de dos respuestas $y$ e
   $y'$ para un mismo prompt $x$.
    1. Demuestre que sustituir $r(x, y)$ por $r(x, y) + f(x)$, para cualquier
       función $f$ del prompt, deja intacta la verosimilitud de cualquier
       conjunto de datos de este tipo. Recíprocamente, conecte mediante una
       arista dos respuestas a $x$ siempre que el conjunto de datos las
       compare. Demuestre que dos recompensas que asignan la misma probabilidad
       de preferencia a cada par comparado difieren en una constante en cada
       componente conexa de este grafo. ¿Qué queda identificado cuando el grafo
       de un prompt tiene varias componentes?
    1. Suponga que los anotadores etiquetan según
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ para
       cierta coherencia $\omega > 0$, y que la :eqref:`eq_bradley_terry` se
       ajusta por máxima verosimilitud con datos ilimitados. ¿Qué recompensa
       recupera el ajuste?
    1. Demuestre que el óptimo de la :eqref:`eq_kl_optimum` para la recompensa
       ajustada con coeficiente $\beta$ coincide con el óptimo para $r^*$ con
       coeficiente $\beta / \omega$. Suponga que $\beta$ se calibró frente a un
       modelo de recompensa ajustado a las etiquetas de un grupo de anotadores.
       ¿Qué intensidad tiene la penalización con ese mismo $\beta$ para un
       modelo de recompensa ajustado a las etiquetas de un grupo menos
       coherente, es decir, con un $\omega$ menor?
   :exlabel:`ex_regularized-identifiability`

<!--en:04925396-->
1. [code] **Divergencia entre trayectorias.** Sea $p_\pi(\tau)$ la probabilidad
   de que una política $\pi$, iniciada en el estado $0$, produzca la
   trayectoria $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ de horizonte fijo $T$.
    1. Demuestre que
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       ¿Qué factores de $p_\pi(\tau)$ se cancelan y por qué, en consecuencia,
       se puede estimar la divergencia a partir de trayectorias de $\pi$ sin un
       modelo de las transiciones?
    1. Suponga ahora que la trayectoria termina tras cada paso con probabilidad
       $1 - \gamma$, con independencia de las acciones. Demuestre que la
       divergencia entre las dos distribuciones de trayectorias pasa a ser la
       suma descontada de divergencias por estado que el barrido de valores de
       la :numref:`subsec_kl_budget` añade a `kls` como `visits @ kl`.
    1. Tome la política $\pi_\beta$ en el máximo del retorno verdadero de ese
       barrido de valores. Promedie
       $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$, con el
       logaritmo aplicado elemento a elemento y aplanado como
       $\mathbf{c}(\tau)$, sobre 2000 trayectorias de
       `sample_traj(mdp, pi, rng, T=400)`, y compare la media con la
       divergencia de $3.7$ nats impresa en el máximo. Algunos de los valores
       por trayectoria son negativos. ¿Por qué no contradice esto la
       desigualdad de Gibbs?
   :exlabel:`ex_regularized-trajectory-divergence`

<!--en:c36bea5f-->
1. [code] **Actualización suavizada en el lago.** La demostración de la
   :numref:`subsec_vi_contraction` utilizó una sola propiedad del máximo,
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.
    1. Sea
       $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$.
       Demuestre que $m_\beta$ es monótona y que
       $m_\beta(f + c) = m_\beta(f) + c$ para toda constante $c$, y deduzca
       que $m_\beta$ posee la misma propiedad que el máximo. Concluya que la
       actualización de la :eqref:`eq_soft_backup` es una $\gamma$-contracción
       para todo $\beta > 0$ y toda política de referencia.
    1. Aplique `soft_v` al lago resbaladizo de la :numref:`sec_valueiter`,
       construido como un `d2l.TabularMDP`, con una referencia uniforme.
       Represente gráficamente $V_\beta(s_0)$ frente a $\beta$ sobre una
       cuadrícula logarítmica de $10^{-4}$ a $10^2$. ¿A qué dos valores
       calculados en la :numref:`sec_valueiter` se aproxima la curva en sus dos
       extremos? Explique mediante el objetivo regularizado por qué la curva es
       monótona.
    1. ¿En torno a qué valor de $\beta$ se sitúa $V_\beta(s_0)$ a mitad de
       camino entre ambos límites? Compare este coeficiente con las diferencias
       entre los valores de acción óptimos $Q^*(s_0, a)$ del lago.
   :exlabel:`ex_regularized-soft-backup-transplanted`

<!--en:59667d0f-->
1. [extended] **Modelos neuronales de recompensa.** ● El ajuste lineal de
   `r_hat` deja cerca de cero los pares sin datos, mientras que un modelo
   neuronal de recompensa extrapola según su sesgo inductivo. Sustituya los 64
   pesos `w` por las salidas de un perceptrón multicapa con dos capas ocultas
   de 64 unidades ReLU, una salida por cada par estado-acción, y fije a cero la
   fila correspondiente a la meta. Entrénelo con los mismos `D` y `y` mediante
   la log-verosimilitud negativa de Bradley-Terry, con Adam y tasa de
   aprendizaje $0.01$, durante 2000 pasos de lote completo.
    1. Entrene un modelo cuya entrada sea una codificación one-hot del estado y
       de la acción, y otro cuya entrada sean las dos coordenadas de la
       cuadrícula del estado, escaladas a $[0, 1]$, junto con una codificación
       one-hot de la acción, con cuatro semillas cada uno. Para cada modelo,
       indique el error RMS en `core`, las recompensas ajustadas de los
       movimientos `into` hacia las casillas de peligro y el retorno verdadero de
       `plan`.
    1. Repita el barrido de valores de la :numref:`subsec_kl_budget` con cada
       recompensa ajustada. ¿Qué representación necesita la penalización? ¿Qué
       propiedad de su entrada explica la diferencia?
   :exlabel:`ex_regularized-neural-reward-models`

<!--en:3547baff-->
1. **Pendiente de la frontera.** ● Escriba $u = 1 / \beta$, y sean $R(u)$ y
   $D(u)$ la recompensa esperada y la divergencia
   $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$ del óptimo de la
   :eqref:`eq_kl_optimum`.
    1. Demuestre que $R(u) = \frac{d}{du} \log Z$ y que
       $R'(u) = \textrm{Var}_{\pi^\star}(r)$. A continuación, utilice el valor
       $\beta \log Z$ de la proposición para demostrar que
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$.
    1. Concluya que la frontera trazada por `front` y `kl_f` tiene pendiente
       $\beta$ en el punto $\pi^\star$, y que es creciente y cóncava siempre
       que $r$ no sea constante en el soporte de $\pi_{\textrm{ref}}$.
    1. Demuestre que $\pi^\star$ también resuelve el problema con restricciones
       $\max_\pi \mathbb{E}_\pi[r]$ sujeto a
       $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$. ¿En qué
       magnitud del problema con restricciones se convierte $\beta$?
    1. El muestreo del mejor de $N$ extrae $N$ muestras independientes de
       $\pi_{\textrm{ref}}$ y conserva la de mayor recompensa. Cuando la
       recompensa sigue una distribución continua bajo la referencia, demuestre
       que la divergencia de la distribución del mejor de $N$ respecto a la
       referencia es $\log N - (N-1)/N$. Para el bandido de cinco acciones
       `p_ref`, `r`, cuyas recompensas son distintas y crecientes, el muestreo
       del mejor de $N$ elige la acción $a$ con probabilidad
       $F(a)^N - F(a-1)^N$, donde $F(a)$ es la probabilidad bajo la referencia
       de las acciones hasta $a$. Represente gráficamente su recompensa
       esperada frente a su divergencia para $N = 1, \ldots, 16$, junto con
       `front` y `kl_f`. ¿Cuánto se acerca a la frontera? ¿Se mantiene su
       divergencia por debajo de $\log N - (N-1)/N$?
   :exlabel:`ex_regularized-frontier-is-concave`

<!--en:693808f2-->
1. **Una referencia móvil.** ● La región de confianza de la :numref:`sec_ppo`
   mide la divergencia respecto al iterado anterior. En esta sección vimos
   que la actualización idealizada
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$,
   iniciada en $\pi_0 = \pi_{\textrm{ref}}$, converge al argmax.
    1. Añada ahora la penalización con referencia fija de la
       :eqref:`eq_kl_objective`, como hace el ajuste fino al estilo de PPO, de
       modo que $\pi_{k+1}$ maximice
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       Demuestre que, salvo una constante,
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       y halle el límite de $\pi_k$. ¿Qué coeficiente determina el límite? ¿Con
       qué rapidez se aproxima al límite?
    1. Demuestre que la recurrencia del apartado a coincide con la
       actualización de `solve_kl` con un tamaño de paso adecuado, y exprese
       ese tamaño de paso en función de $\beta$ y $\tilde{\beta}$. ¿Qué tamaños
       de paso convergentes de `solve_kl` carecen de interpretación como región
       de confianza?
   :exlabel:`ex_regularized-moving-reference`

<!--en:e63cf181-->
1. [code] **Penalización por KL directa.** ● La :numref:`subsec_kl_direction`
   contrasta la divergencia inversa de la :eqref:`eq_kl_objective` con la
   directa. Sustituya la penalización por la divergencia directa,
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. Introduzca un multiplicador $m$ para la restricción
       $\sum_a \pi(a) = 1$, y demuestre que el óptimo es
       $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$, donde
       $m > \max_a r(a)$ es el único valor para el cual estas probabilidades
       suman uno.
    1. Sea $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ la brecha de recompensa de
       una acción subóptima $a$. Cuando $\beta \to 0$, ¿con qué rapidez se
       anula $\pi(a) / \pi_{\textrm{ref}}(a)$ con la penalización directa y con
       qué rapidez con la penalización inversa?
    1. Para el bandido de cinco acciones `p_ref`, `r`, calcule el óptimo
       directo mediante bisección en $m$. Para cada penalización, halle el
       $\beta$ con el que la recompensa esperada del óptimo es $2.9$, y compare
       ambos óptimos acción por acción. ¿Qué acciones reciben más probabilidad
       con la penalización directa y cómo concuerda esto con la
       :numref:`subsec_kl_direction`?
   :exlabel:`ex_regularized-forward-kl-penalty`

<!--en:0f5b6bb5-->
[Discusiones](https://d2l.discourse.group/t/36803)

<!--en:60efa131-->
Optimización de políticas con regularización KL y manipulación de la recompensa<br>**Preferencias de Bradley-Terry · invariancia al moldeado mediante un potencial · ley de Goodhart · óptimo con inclinación exponencial · iteración de valores suavizada**

<!--en:62e11ffe-->
::: {.slide title="Cuando la recompensa debe aprenderse de comparaciones"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c9a7dd85-->
- **El pipeline de RLHF:** Ejecutar una política de referencia $\pi_{\textrm{ref}}$, ajustar un modelo de recompensa $\hat{r}$ a comparaciones humanas por pares $\tau \succ \tau'$ y optimizar una política frente a $\hat{r}$.

<!--en:000286a9-->
- **Manipulación de la recompensa (ley de Goodhart):** Como $\hat{r}$ solo es preciso en el soporte de $\pi_{\textrm{ref}}$, una política sin regularizar explota puntos ciegos fuera del soporte salvo que se ancle mediante $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:0a23d353-->
::: {.slide title="Un benchmark de mundo de cuadrícula 4x4 con recompensa real oculta"}

<!--en:1d93fbaf-->
[Benchmark experimental]{.kicker}

<!--en:92ce2519-->
- Para auditar el aprendizaje y la explotación de la recompensa frente a la verdad de referencia, se construye un mundo de cuadrícula determinista de $4 \times 4$ ($\gamma = 0.95$) desde el estado inicial $0$ (S) hasta la meta absorbente $15$ (G, $+1.0$):
  - Los movimientos ordinarios cuestan $-0.04$; entrar en las dos **casillas de peligro** ($5$ y $6$) cuesta **$-1.50$**.

<!--en:6a599203-->
- La política de referencia $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ es competente pero dubitativa: evita el carril de peligro ($p \approx e^{-6}$) y solo entra en las casillas de peligro en $2$-$4$ de $1{,}000$ episodios.

<!--en:0ba5d7c3-->
::: {.slide title="Ajuste de un modelo de recompensa mediante regresión de Bradley-Terry"}

<!--en:fe8f9b16-->
[Aprendizaje de preferencias]{.kicker}

<!--en:0029343d-->
- **Linealidad en los recuentos descontados:** Con $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$, el retorno de la trayectoria es $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$.

<!--en:d66b1b22-->
- **Regresión logística:** Ajustar $\hat{\mathbf{r}}$ sobre $6{,}000$ comparaciones equivale a una regresión logística con regularización $L_2$ ($\lambda_{\textrm{wd}} = 0.02$) sobre las diferencias de recuentos $\mathbf{c}(\tau) - \mathbf{c}(\tau')$.

<!--en:b1640cab-->
::: {.slide title="Dónde es precisa la recompensa ajustada, y dónde falla"}

<!--en:39eac7ed-->
[Cobertura del soporte]{.kicker}

<!--en:c76fc4fb-->
Al inspeccionar la recompensa ajustada $\hat{r}$ en los 64 pares estado-acción se observa una marcada división entre regiones bien muestreadas y regiones con pocos datos:

<!--en:87bb6358-->
**El punto ciego de los datos escasos:** Como los movimientos hacia las casillas de peligro ($5$ y $6$) aparecen solo en $2$-$4$ episodios de $1{,}000$, el decaimiento de pesos mantiene sus recompensas ajustadas cerca de **$0.00$** en lugar de su costo real **$-1.50$**.

<!--en:63dd8438-->
::: {.slide title="Por qué las comparaciones no detectan el moldeado de la recompensa mediante un potencial"}

<!--en:0eddf6f1-->
[Identificabilidad y moldeado]{.kicker}

<!--en:74c5a004-->
¿Por qué es de $0.193$ el error RMS en los 46 pares bien visitados de `core` cuando los costos ordinarios por paso son solo de $0.04$?

<!--en:4698005e-->
- **Invariancia al moldeado mediante un potencial:** Sumar $\gamma \Phi(s') - \Phi(s)$ (con $\Phi(\textrm{goal}) = 0$) se cancela de forma telescópica a lo largo de toda trayectoria que parte de $s_0$ y llega a la meta, y desplaza cada retorno $r(\tau)$ en la misma constante $-\Phi(s_0)$.

<!--en:deeb709f-->
- En cualquier comparación $r(\tau) - r(\tau')$, el desplazamiento constante $-\Phi(s_0)$ se cancela por completo, de modo que las preferencias por pares solo identifican $r$ salvo un potencial $\Phi$:

<!--en:d56ea940-->
- El decaimiento de pesos elige el representante de norma mínima ($\Phi(0) \approx 0.78$), que asigna a los movimientos ordinarios un valor de $\approx -0.08$, con lo que los movimientos de peligro no medidos ($\hat{r} \approx 0$) parecen *más baratos* que los pasos normales.

<!--en:6f9406e3-->
::: {.slide title="Manipulación de la recompensa en acción: atravesar las casillas de peligro"}

<!--en:b1153ea4-->
[Ley de Goodhart]{.kicker}

<!--en:1ba78b97-->
Al ejecutar la iteración de valores exacta (`plan`) sobre la recompensa ajustada $\hat{r}$ y evaluar la política determinista resultante tanto bajo $\hat{r}$ como bajo la recompensa verdadera oculta $r^*$:

<!--en:00918c00-->
- **Explotación del punto ciego:** Bajo $\hat{r}$, el camino más corto $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ directo a través de ambas casillas de peligro puntúa $-0.03$ (mejor que el $-0.24$ del camino óptimo verdadero), pero obtiene un catastrófico **$-2.11$** bajo $r^*$.

<!--en:0c50eab9-->
- En 24 conjuntos de datos de preferencias independientes, planificar sobre $\hat{r}$ atraviesa las casillas de peligro en 19 y queda en un bucle infinito en 4.

<!--en:0ea9374f-->
::: {.slide title="Objetivo regularizado por KL para una decisión"}

<!--en:1eacb2e4-->
[Regularización KL]{.kicker}

<!--en:7df0ddae-->
- **Óptimo con inclinación exponencial:** Para cualquier $\beta > 0$, $\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$ con función de partición $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$.

<!--en:046f5163-->
- **Valor óptimo exacto:** Por la desigualdad de Gibbs, toda política $\pi$ alcanza un valor del objetivo $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$.

<!--en:a321ffd1-->
::: {.slide title="Visualización de la inclinación exponencial según la temperatura"}

<!--en:31c05391-->
[Geometría de la inclinación]{.kicker}

<!--en:b4fd3b32-->
- La política óptima $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ **repondera** la distribución de referencia en lugar de ordenar las acciones solo por su recompensa:
  - **Conservación del soporte:** Toda acción con $\pi_{\textrm{ref}}(a) = 0$ mantiene $\pi^\star(a) = 0$ con independencia de $r(a)$.
  - **Inclinación suave ($\beta = 2$):** La caída de $\pi_{\textrm{ref}}$ en $a_2$ sobrevive en $\pi^\star$ ($D_{\textrm{KL}} = 0.15\text{ nats}$).
  - **Inclinación fuerte ($\beta = 0.2$):** La masa se concentra en la acción $a_5$ de mayor recompensa ($D_{\textrm{KL}} = 1.84\text{ nats}$).

<!--en:b2c31340-->
::: {.slide title="Verificación numérica frente al gradiente exponenciado"}

<!--en:7433f6af-->
[Verificación]{.kicker}

<!--en:abb9a2c7-->
Ejecutar ascenso iterativo de gradiente exponenciado $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$ confirma la forma cerrada $\pi^\star$ y el valor log-partición $\beta \log Z$ con precisión de máquina:

<!--en:fcf3c642-->
::: {.slide title="Cuatro consecuencias estructurales de la forma cerrada"}

<!--en:53d05ada-->
[Propiedades unificadoras]{.kicker}

<!--en:1620a229-->
| Propiedad / límite | Particularización matemática de $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Implicación para el aprendizaje por refuerzo |

<!--en:cf62aa33-->
| **1. Límite sin regularizar ($\beta \to 0$)** | Se concentra en $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | Sin penalización, la política óptima es determinista |

<!--en:728a8b23-->
| **2. Penalización fuerte ($\beta \to \infty$)** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$ con $D_{\textrm{KL}} \to 0$ | $\beta$ interpola suavemente entre $\pi_{\textrm{ref}}$ y el argmax voraz |

<!--en:4117a45c-->
| **3. Referencia uniforme ($\pi_{\textrm{ref}} = 1/|\mathcal{A}|$)** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | RL de entropía máxima (§{sec_sac} SAC) y exploración de Boltzmann |

<!--en:469539a3-->
| **4. Forma variacional bayesiana** | A priori $\pi_{\textrm{ref}}(a) \times$ verosimilitud $e^{r(a)/\beta} / Z = \textrm{Posterior } \pi^\star(a)$ | Control como inferencia y Direct Preference Optimization (§{sec_rl_sequences}) |

<!--en:4bb0eb0d-->
::: {.slide title="La frontera cóncava recompensa-divergencia"}

<!--en:d58e6851-->
[Frontera de Pareto]{.kicker}

<!--en:f31ba800-->
- Variar $\beta$ de $10^{1.5}$ a $10^{-1.5}$ traza la **frontera recompensa-divergencia**: la máxima recompensa esperada alcanzable con cada presupuesto de KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:ca92b4a5-->
- La frontera es estrictamente creciente y cóncava con pendiente $\beta$, y termina en $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$.

<!--en:1f231e5f-->
- **Muestreo del mejor de $N$:** Extraer $N$ muestras de $\pi_{\textrm{ref}}$ y conservar la de mayor puntuación avanza sobre este mismo eje con $D_{\textrm{KL}} \le \log N - (N-1)/N$ ($\approx 1.83\text{ nats}$ en $N=16$).

<!--en:cec7dca3-->
::: {.slide title="Región de confianza frente a penalización fija y dirección KL"}

<!--en:55980d3b-->
[Distinciones clave]{.kicker}

<!--en:efb1c591-->
- **Región de confianza móvil (§{sec_ppo}) frente a penalización fija (§{sec_regularized}):** Penalizar la divergencia respecto al *iterado anterior* $\pi_k$ acumula inclinaciones $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$ y sigue convergiendo al argmax voraz; solo una $\pi_{\textrm{ref}}$ **congelada** cambia el destino.

<!--en:053aa4f3-->
- **KL inversa frente a KL directa:** La KL inversa $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ suprime las malas acciones exponencialmente ($\propto e^{-\Delta(a)/\beta}$), mientras que la KL directa mantiene un suelo lineal ($\approx \beta / \Delta(a)$).

<!--en:dda07cdb-->
::: {.slide title="Decisiones multipaso: ¿por qué ponderar con el valor suavizado?"}

<!--en:77a6a3fc-->
[De bandidos a MDP]{.kicker}

<!--en:1d675221-->
En un MDP secuencial donde se aplica $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ en cada paso, ¿cuánto vale el siguiente estado $s'$?

<!--en:56269d08-->
- **Demostración en dos pasos:** Si la decisión de 5 acciones con $\beta = 2$ es el paso final, su mejor acción paga $r_{\max} = 3.0$, pero la política óptima penalizada obtiene allí el valor suavizado $V_{\textrm{next}} = \beta \log Z = 1.44$.

<!--en:dc6d0d97-->
- Un paso antes, el agente elige entre entrar en ese estado ($r=0$) o detenerse ($r=2$):

<!--en:26beb1ea-->
- **Conclusión:** Ponderar la primera decisión con el máximo estricto $3.0$ hace que se entre con demasiada frecuencia y pierde valor del objetivo ($1.592 < 1.740$). Cada paso debe ponderarse con el **valor suavizado** $\beta \log Z$, que tiene en cuenta todas las recompensas futuras *y* las penalizaciones KL futuras.

<!--en:82061e68-->
::: {.slide title="Iteración de valores suavizada en procesos de decisión de Markov"}

<!--en:63e30298-->
[La actualización de Bellman suavizada]{.kicker}

<!--en:9a4ac249-->
La forma cerrada en cada estado sustituye el $\max_a$ estricto de la iteración de valores por un **log-sum-exp** ponderado por la referencia:

<!--en:c9412cea-->
Dado que $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ es monótono y equivariante ante desplazamientos ($m_\beta(Q + c) = m_\beta(Q) + c$), el operador de Bellman suavizado es una **$\gamma$-contracción** en $\|\cdot\|_\infty$ para todo $\beta > 0$.

<!--en:01fdfcc2-->
::: {.slide title="Retorno verdadero frente a retorno ajustado según el presupuesto de KL"}

<!--en:def8f603-->
[Curva de sobreoptimización]{.kicker}

<!--en:eeb397a5-->
- Resolver `soft_v` sobre la recompensa ajustada $\hat{r}$ en 36 temperaturas $\beta \in [10^{-2.5}, 10^1]$ traza la clásica **curva de sobreoptimización de RLHF** (Gao et al., 2023):
  - **Retorno ajustado (naranja):** Crece de forma monótona a medida que $\beta$ disminuye y aumenta la divergencia KL de las trayectorias.
  - **Retorno verdadero (azul):** Sube desde $-0.12$ ($\pi_{\textrm{ref}}$) hasta un máximo de **$+0.53$ en $3.7\text{ nats}$** (cerca de $V^* = +0.59$), y luego cae bruscamente hasta **$-1.83$** cuando la política entra en el carril de peligro no medido.

<!--en:90573b49-->
::: {.slide title="Repaso de conceptos: moldeado, umbrales y selección del mejor de N"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d1855d6f-->
Resolver estas tres preguntas a partir de la teoría de la sección:

<!--en:6a85c1aa-->
1. **Invariancia al nivel de referencia del prompt:** En el aprendizaje por preferencias con LLM, ¿por qué sustituir $r(x, y)$ por $r(x, y) + f(x)$ para cualquier función $f(x)$ del prompt deja completamente inalteradas tanto la verosimilitud de Bradley-Terry como la política ponderada $\pi^\star(y \mid x)$?

<!--en:9dc8b00d-->
2. **Umbral de explotación:** Ante un prompt $x$, la política de referencia prefiere una respuesta normal frente a una respuesta «evasiva» con un logaritmo del cociente de probabilidades de $4$ ($\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$), pero un modelo de recompensa defectuoso otorga $+1$ de recompensa adicional a la respuesta evasiva. ¿Para qué valores de $\beta$ prefiere $\pi^\star$ la respuesta normal?

<!--en:2d312fd4-->
3. **Selección de $\beta$:** ¿Por qué un algoritmo que optimiza $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ nunca puede detectar el máximo del retorno verdadero a partir de sus propias métricas de entrenamiento?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b59d0328-->
1. Ambas respuestas de una comparación comparten el mismo prompt $x$, de modo que $f(x)$ se cancela en $r(x,y) - r(x,y')$; en $\pi^\star(y \mid x)$, el factor $e^{f(x)/\beta}$ sale fuera y se absorbe en la función de partición $Z(x)$.

<!--en:11c99464-->
2. El cociente de probabilidades ponderado es $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$.

<!--en:4c3f9ad7-->
3. Está matemáticamente garantizado que el retorno ajustado $\hat{J}(\pi_\beta)$ crece de forma monótona al disminuir $\beta$; detectar el máximo verdadero requiere un evaluador o verificador independiente reservado aparte.

<!--en:a33515aa-->
::: {.slide title="Resumen: regularización KL y optimización de preferencias"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:262c078a-->
| Concepto / componente | Forma matemática | Función principal y comportamiento práctico |

<!--en:617e5225-->
| **Modelo de Bradley-Terry** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | Ajusta la recompensa $\hat{r}$ a partir de comparaciones por pares salvo un moldeado de la recompensa mediante un potencial $\Phi$ |

<!--en:7968d417-->
| **Manipulación de la recompensa** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | Explota pares estado-acción de bajo soporte donde $\hat{r}$ no midió las penalizaciones |

<!--en:d81e9729-->
| **Óptimo ponderado ($\pi^\star$)** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Maximizador exacto de $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ con valor $\beta \log Z$ |

<!--en:e877f9c3-->
| **Actualización de Bellman suavizada** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | $\gamma$-contracción que extiende la regularización KL a los MDP secuenciales multipaso |

<!--en:14f63fd9-->
| **Compromiso del presupuesto de KL** | $\beta$ moderado ($3.7\text{ nats}$ en el mundo de cuadrícula) | Captura la mejora verdadera ($+0.53$) antes del colapso fuera de distribución ($-1.83$) |
