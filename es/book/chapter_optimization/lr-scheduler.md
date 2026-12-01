<!--en:5710f2e9-->
# Programación de la tasa de aprendizaje

<!--en:4abce262-->
En las secciones anteriores mantuvimos constante la tasa de aprendizaje $\eta$ durante todo el entrenamiento y vimos en dos ocasiones por qué un tamaño de paso fijo resulta subóptimo. En la :numref:`sec_sgd` vimos que, con el SGD con minilotes (en inglés, minibatch SGD) y una tasa de aprendizaje constante, el iterado queda atrapado en una bola de ruido estacionaria (en inglés, noise ball) de varianza $O(\eta\sigma^2 / \lambda)$. Al reducir $\eta$ a la mitad, el nivel de ruido estacionario, medido por esa varianza, también se reduce a la mitad. Se necesita el doble de pasos en el régimen transitorio para alcanzarlo. Con optimizadores normalizados como AdamW (véase la :numref:`sec_adam`) y Muon (véase la :numref:`sec_muon`), la magnitud de la actualización sigue siendo $O(\eta)$ incluso cuando el gradiente se acerca a cero. Por eso el iterado solo puede estabilizarse en un mínimo si se reduce $\eta$.

<!--en:d8330be0-->
Las recetas de entrenamiento modernas resuelven este compromiso con una **programación de la tasa de aprendizaje** (en inglés, learning-rate schedule) que define cómo varía $\eta_t$ a lo largo de los pasos $t = 0, \ldots, T-1$. Casi todos los programas actuales combinan dos fases. Durante el **calentamiento** (en inglés, warmup), la tasa aumenta desde cero hasta la tasa de aprendizaje máxima $\eta_0$. Le sigue una fase de **decaimiento** (en inglés, decay) en la que la tasa se acerca a cero. En esta sección analizamos primero el decaimiento de la tasa de aprendizaje en el valle cuadrático con ruido a partir de dos magnitudes. Son el **presupuesto acumulado de la tasa de aprendizaje** $B_T = \sum_{t=0}^{T-1}\eta_t$ y la **tasa de aprendizaje final** $\eta_T$. A continuación comparamos tres programas en `TinyLM`, uno con tasa constante, otro con decaimiento cosenoidal y otro con calentamiento, meseta y decaimiento (en inglés, warmup–stable–decay, WSD). Mostramos por qué el calentamiento lineal evita la inestabilidad de los primeros pasos cuando la tasa de aprendizaje máxima es alta. Por último, mostramos cómo obtener checkpoints competitivos para distintos horizontes de entrenamiento al iniciar ramas cortas de decaimiento desde una meseta de tasa constante.

<!--en:3164e2fa-->
## Decaimiento de la tasa de aprendizaje en el valle con ruido

<!--en:a753909b-->
Consideremos una sola coordenada del valle cuadrático, con curvatura $\lambda > 0$ y ruido del gradiente $\xi_t$ de media cero y varianza $\sigma^2$. Si el tamaño de paso $\eta_t$ varía con el tiempo, la coordenada evoluciona según esta recurrencia:

<!--en:189ec525-->
Al cabo de $t$ pasos, la media determinista se multiplica por $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$, donde

<!--en:479420d8-->
es el **presupuesto acumulado de la tasa de aprendizaje** (el área bajo la curva de la tasa de aprendizaje hasta el paso $t$). Si $\eta_t$ varía con suficiente lentitud durante la ventana de relajación local $1/(\eta_t\lambda)$, la varianza sigue de cerca la de la bola de ruido instantánea, $\eta_t\sigma^2 / (2\lambda)$. Así obtenemos la descomposición del error cuadrático medio

<!--en:43f5eb09-->
De la :eqref:`eq_scheduler-bias-noise` se desprenden dos requisitos que debe cumplir todo programa con un horizonte finito de $T$ pasos:

<!--en:486172f7-->
1. **Presupuesto acumulado $B_T$ suficiente:** El presupuesto total $B_T = \sum_{t=0}^{T-1}\eta_t$ debe ser lo bastante grande para que la contribución del sesgo inicial, $e^{-2\lambda_{\min} B_T} x_0^2$, se vuelva despreciable en la dirección más plana.

<!--en:37db9dbb-->
2. **Tasa de aprendizaje final $\eta_T$ pequeña y presupuesto restante suficiente:** La tasa final $\eta_T$ debe acercarse a cero con suficiente lentitud para que el ruido introducido en los pasos intermedios $s$ se atenúe con el presupuesto restante $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$.

<!--en:239590c3-->
Hay tres familias clásicas de programas paramétricos de decaimiento: escalonado (constante por tramos), exponencial y polinómico:

<!--en:e01b7652-->
con factor de decaimiento $\gamma \in (0, 1)$, escala temporal $\tau > 0$ y exponente $\alpha > 0$. Simulamos $1{,}000$ ejecuciones independientes de SGD en el valle $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$, cada una de $T = 3{,}000$ pasos. Así vemos cómo el presupuesto acumulado $B_T$ y la tasa final $\eta_T$ determinan la convergencia y por qué el ruido queda congelado si el decaimiento exponencial es demasiado rápido:

<!--en:4f317f74-->
Con una tasa constante ($\eta = 0.1$), la distancia cuadrática media al mínimo alcanza una meseta en el nivel de la bola de ruido estacionaria ($0.25 + 0.016 \approx 0.27$). Con decaimiento polinómico, tanto para $\alpha = 1/2$ ($\eta_T \approx 0.036$) como para $\alpha = 1$ ($\eta_T \approx 0.0033$), la distancia cuadrática media sigue la predicción de la :eqref:`eq_scheduler-bias-noise` hasta alcanzar $0.09\text{--}0.10$ y $0.011\text{--}0.012$, respectivamente. En cambio, con decaimiento exponencial ($\gamma = 0.98$), la tasa final es de $10^{-27}$, pero la distancia cuadrática media se estanca en $0.12\text{--}0.13$. Después del paso $s$ solo queda un presupuesto de $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$. Por eso nunca llega a disiparse el ruido que se introduce a partir del momento en que $\eta_s \lesssim 0.1$ ($R_s \lambda_1 \lesssim 1$). La varianza queda congelada en $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$ (ejercicio :exref:`ex_scheduler-frozen-noise`).

<!--en:e3170ea4-->
## Perfiles de decaimiento en un modelo de lenguaje

<!--en:6259c3db-->
Cuando se dispone de un número fijo de pasos $T$, en el aprendizaje profundo actual predominan dos perfiles de decaimiento:

<!--en:45f3cabb-->
* **Decaimiento cosenoidal** :cite:`Loshchilov.Hutter.2016`. La tasa sigue media onda cosenoidal desde su valor máximo $\eta_0$ en $t = 0$ hasta su valor final $\eta_T$ en $t = T$:
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  Cuando $\eta_T = 0$, el presupuesto acumulado del decaimiento cosenoidal es $B_T = \frac{1}{2}\eta_0 T$ (la mitad del presupuesto de una tasa constante $\eta_0$).

<!--en:0c893ccf-->
* **Fase estable seguida de decaimiento (decaimiento lineal tardío).** La tasa de aprendizaje se mantiene en su valor máximo $\eta_0$ hasta el paso $t_{\text{decay}}$ (aquí, $0.8\,T = 1{,}600$). Luego disminuye linealmente hasta $0$ durante el último $20\%$ del entrenamiento. Así se conserva el $90\%$ del presupuesto de la tasa constante ($B_T = 0.9\,\eta_0 T$) y se termina con $\eta_T = 0$.

<!--en:5d67e08d-->
Para comparar los programas de tasa constante, decaimiento cosenoidal y fase estable seguida de decaimiento ($\eta_0 = 3 \times 10^{-3}, T = 2{,}000$), entrenamos `TinyLM` con AdamW ($\lambda = 0$). Primero cargamos `WikiText103` y definimos el constructor del modelo `tiny_lm(seed)` y la función `adamw(model, schedule)`, que aplica al optimizador el programa elegido:

<!--en:a5249acd-->
A continuación definimos las funciones `constant`, `cosine` y `stable_decay`, que determinan la tasa de aprendizaje en cada paso. La última mantiene la tasa en $\eta_0$ hasta el paso indicado por `decay_start=1600` y luego la reduce linealmente hasta llegar a cero en $T = 2{,}000$. También definimos `warmup`, que añade un calentamiento lineal al programa elegido:

<!--en:ad966520-->
Entrenamos ahora `TinyLM` con cada uno de los tres perfiles de decaimiento y las mismas dos semillas aleatorias. Registramos el presupuesto acumulado $B_T$ y la pérdida de validación en el paso $1{,}500$ (antes de que comience el decaimiento tardío) y en el paso $2{,}000$:

<!--en:1cc804ed-->
En el paso $1{,}500$, el decaimiento cosenoidal logra la menor pérdida porque la tasa de aprendizaje ya ha bajado al $15\%$ de su valor máximo, lo que amortigua las oscilaciones de alta frecuencia. Sin embargo, entre los pasos $1{,}600$ y $2{,}000$, cuando `stable_decay` reduce linealmente la tasa ($\eta_t \to 0$), la pérdida cae de forma pronunciada en $\sim 0.10$ nats. La pérdida final queda $0.05\text{--}0.06$ nats por debajo de la obtenida con la tasa constante y $\sim 0.05$ nats por debajo de la obtenida con el decaimiento cosenoidal. Este último dispuso de poco más de la mitad del presupuesto de recorrido ($B_T = 3.0$ frente a $5.4$). Si comparamos los checkpoints antes de que termine el decaimiento de la tasa de aprendizaje, el orden de los resultados puede invertirse respecto al del final del entrenamiento :cite:`Wen.Hall.Ma.ea.2025`.

<!--en:efe37dc7-->
## Calentamiento de la tasa de aprendizaje

<!--en:856a410f-->
El decaimiento estabiliza el iterado al final del entrenamiento. El **calentamiento de la tasa de aprendizaje** estabiliza los primeros pasos al aumentar $\eta_t$ linealmente de $0$ a $\eta_0$ durante $W$ pasos (por lo general, el $1\%\text{--}5\%$ de $T$).

<!--en:97a923be-->
¿Por qué hace falta el calentamiento? En primer lugar, con Adam (véase la :numref:`sec_adam`), el paso $1$ desplaza cada coordenada en $\pm\eta_0$ a partir de un solo minilote. En ese momento, las medias móviles del gradiente (momentum) $\mathbf{m}_t$ y de su cuadrado (segundo momento) $\mathbf{v}_t$ aún no han acumulado estadísticas de varios lotes. En `TinyLM`, las matrices de pesos de las capas lineales tienen al inicio $\text{RMS}(\mathbf{W}_0) \approx 0.045$. Con un arranque sin calentamiento a una tasa de $\eta_0 = 0.03$, el cambio en el paso $1$ equivale al $\sim 67\%$ de la magnitud inicial de los pesos en términos de RMS. El salto altera considerablemente los pesos iniciales y la pérdida se estanca cerca de $2.8$ nats. En segundo lugar, como muestra la :numref:`subsec_gd-edge-of-stability`, al aumentar $\eta_t$ de forma gradual, el límite superior de agudeza disminuye progresivamente ($2/\eta_t$ para el descenso de gradiente y alrededor de $38/\eta_t$ para la agudeza precondicionada en Adam). Así se guía la red hacia una región plana que admite la tasa de aprendizaje máxima :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`.

<!--en:5d7ef394-->
Al añadir un calentamiento lineal de $20$ pasos (`warmup(peak, 20)`, apenas el $1\%$ de los $2{,}000$ pasos del entrenamiento), limitamos el cambio relativo inicial de los pesos a alrededor del $10\%$. Así evitamos que el entrenamiento se estanque con $\eta_0 = 0.03$ y reducimos la pérdida de validación final en aproximadamente un nat. Para medir cuánto cambian los pesos en cada paso, `linear_weights` extrae las matrices de pesos 2D que no corresponden al embedding de `TinyLM`:

<!--en:e5bf3f66-->
Con `relative_change` calculamos $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$ en los pasos $1, 5, 20,$ y $100$. Así comparamos un arranque sin calentamiento a una tasa de $\eta_0 = 0.03$ con un calentamiento lineal de $20$ pasos en entrenamientos de $2{,}000$ pasos:

<!--en:8b0d4a42-->
## Calentamiento, meseta y decaimiento (WSD) y creación de ramas a partir de checkpoints

<!--en:d22546de-->
El decaimiento cosenoidal de la :eqref:`eq_scheduler-cosine` exige fijar el número total de pasos $T$ antes del paso $1$. En los checkpoints intermedios, la tasa de aprendizaje sigue siendo alta. Para prolongar el entrenamiento más allá de $T$, hay que reiniciar el programa o enlazarlo con otro. Si combinamos un calentamiento breve, una meseta con la tasa constante en su valor máximo y un decaimiento final breve, obtenemos un programa con **calentamiento, meseta y decaimiento (WSD)** :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`.

<!--en:44746d67-->
Para describir la geometría de la trayectoria de WSD, :citet:`Wen.Li.Wang.ea.2024` usan un paisaje en forma de **valle fluvial** (véase la :numref:`fig_opt_river_valley`). Durante la meseta con tasa alta, el iterado oscila entre las laderas empinadas mientras avanza con rapidez río abajo por el cauce, plano en la dirección longitudinal. Como la curvatura transversal $\lambda_{\text{steep}}$ es grande, basta un pequeño presupuesto restante $R \gtrsim 1/\lambda_{\text{steep}}$ para amortiguar las oscilaciones. El breve decaimiento final las amortigua y lleva el iterado directamente al fondo del valle.

<!--en:a21ee9d1-->
![Geometría del valle fluvial en la programación con calentamiento, meseta y decaimiento (WSD). Durante la meseta con tasa alta y constante, el punto avanza con rapidez río abajo mientras oscila entre las laderas transversales empinadas. En una rama corta de decaimiento, el punto se asienta rápidamente en el fondo del valle.](../img/mdl-opt-river-valley.svg)

<!--en:95837b38-->
### Creación de ramas a partir de la meseta

<!--en:925a34f3-->
Como la meseta no depende del horizonte previsto $T$, podemos mantener una sola ejecución continua a tasa constante y **crear una rama** con un breve enfriamiento lineal ($250$ pasos) a partir de cualquier checkpoint. Primero, `branch(model, optimizer, schedule)` clona tanto los pesos del modelo como los búferes de los momentos de AdamW $(\mathbf{m}_t, \mathbf{v}_t)$ para continuar el entrenamiento con el programa de enfriamiento `schedule`:

<!--en:f004487e-->
Ahora entrenamos `TinyLM` con una meseta de $2{,}000$ pasos a tasa constante e iniciamos ramas de enfriamiento lineal de $250$ pasos a partir de los pasos $500, 1{,}000,$ y $1{,}500$. Comparamos la rama $1{,}000 \to 1{,}250$ con una ejecución independiente planificada desde el principio para durar $1{,}250$ pasos:

<!--en:ae937b7c-->
En cada rama, el enfriamiento reduce la pérdida de validación muy por debajo de la que se obtiene al continuar en la meseta (una diferencia de $0.05\text{--}0.06$ nats en los pasos $1{,}250$ y $1{,}750$). La rama $1{,}000 \to 1{,}250$ alcanza la misma pérdida que una ejecución independiente de $1{,}250$ pasos planificada desde el principio. Así obtenemos modelos terminados para tres horizontes de entrenamiento en un total de $2{,}250$ pasos en lugar de $3{,}750$.

<!--en:30ac03ff-->
## Resumen

<!--en:96185357-->
Dos magnitudes rigen la programación de la tasa de aprendizaje $\eta_t$. El **presupuesto acumulado de la tasa de aprendizaje** $B_T = \sum_{t=0}^{T-1}\eta_t$ determina cuánto avanza el iterado en las direcciones planas. La **tasa de aprendizaje final** $\eta_T$ determina el error cuadrático medio mínimo debido al ruido al final del entrenamiento, siempre que el presupuesto restante $R_s \gtrsim 1/\lambda$ disminuya lo bastante despacio para amortiguar el ruido de los pasos anteriores. En `TinyLM`, reducir la tasa de aprendizaje a cero al final del entrenamiento elimina las fluctuaciones de orden $O(\eta)$ que se producen de un paso a otro con AdamW a tasa constante y reduce la pérdida de validación en $0.05\text{--}0.06$ nats. El **calentamiento lineal** durante el primer $1\%\text{--}5\%$ de los pasos evita que Adam dé saltos iniciales excesivos antes de que se estabilicen $(\mathbf{m}_t, \mathbf{v}_t)$. Así, la agudeza se mantiene por debajo de su límite a lo largo de la trayectoria inicial. Por último, el programa con **calentamiento, meseta y decaimiento (WSD)** mantiene constante la tasa $\eta_0$ después del calentamiento y solo la reduce durante el último $10\%\text{--}20\%$ de los pasos. Así conserva aproximadamente el $90\%$ del presupuesto de recorrido y permite crear ramas cortas de enfriamiento a partir de cualquier checkpoint intermedio.

<!--en:2294243a-->
## Ejercicios

<!--en:e4d528b8-->
1. [code] **Ruido congelado con decaimiento exponencial.** Para $\eta_s = \eta_0\gamma^s$ con un presupuesto restante $R_s \approx \eta_s/(1-\gamma)$, aproxime la suma $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ mediante una integral. Demuestre así que la varianza congelada asintótica en la dirección de curvatura $\lambda$ es $(1-\gamma)\sigma^2 / (4\lambda^2)$ cuando $2\lambda\eta_0 \gg 1-\gamma$. Compruebe esta predicción con `sgd_valley` para $\gamma \in \{0.98, 0.99, 0.995\}$.
   :exlabel:`ex_scheduler-frozen-noise`

<!--en:b48ecab0-->
1. [code] **Decaimiento escalonado (constante por tramos).** Use la :eqref:`eq_scheduler-bias-noise` para diseñar un programa constante por tramos de $3$ etapas que abarque $3{,}000$ pasos en `sgd_valley`. Compare la distancia cuadrática media final con la que se obtiene con decaimiento polinómico de exponente $\alpha = 1$ (aproximadamente $0.01$).
   :exlabel:`ex_scheduler-step-decay`

<!--en:e52cc944-->
1. [code] **Programas con el mismo presupuesto acumulado $B_T$ y la misma tasa final $\eta_T$.** ● Compare el decaimiento lineal a lo largo de todo el horizonte, $\eta_t = \eta_0(1 - t/T)$, con el decaimiento cosenoidal de la :eqref:`eq_scheduler-cosine` con $\eta_T = 0$ (en ambos casos, $B_T = \eta_0 T / 2$ y $\eta_T = 0$). Haga la comparación con `sgd_valley` ($\eta_0 = 0.4, T = 3{,}000$). Para explicar por qué el decaimiento cosenoidal alcanza una distancia final menor, compare los presupuestos restantes $R_t$ al final del horizonte, cuando $t \approx T$.
   :exlabel:`ex_scheduler-same-two-numbers`

<!--en:f989084b-->
1. [code] **Duración del calentamiento y límite de la tasa de aprendizaje máxima.** ● En `TinyLM`, pruebe un calentamiento lineal de $W \in \{2, 5, 10, 20, 50\}$ pasos con $\eta_0 = 0.03$. Compare la duración mínima que mantiene estable el entrenamiento con la ventana del primer momento de Adam, $1/(1-\beta_1) = 10$. Determine cuánto permite aumentar un calentamiento de $20$ pasos la tasa de aprendizaje máxima $\eta_0$ con la que se puede entrenar el modelo.
   :exlabel:`ex_scheduler-warmup-length`

<!--en:f1e21689-->
[Discusiones](https://d2l.discourse.group/t/1080)

<!--en:88321651-->
[Discusiones](https://d2l.discourse.group/t/1081)

<!--en:f7595d76-->
Programación de la tasa de aprendizaje: calentamiento, decaimiento cosenoidal y WSD<br>**presupuesto acumulado B_T y tasa final η_T · ruido congelado · calentamiento lineal · decaimiento cosenoidal · calentamiento, meseta y decaimiento · ramificación**

<!--en:af70dffc-->
::: {.slide title="Por qué la tasa de aprendizaje debe subir al principio y bajar al final"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:5b00265b-->
- **Riesgo inicial ($t = 1..W$):** Sin calentamiento, en el paso 1 AdamW desplaza cada coordenada en $\pm\eta_0$ a partir de un solo minilote ruidoso. Aún no se han acumulado estadísticas en $(\mathbf{m}_t, \mathbf{v}_t)$ ni se ha alcanzado una cuenca plana ($\lambda_{\max} \le 2/\eta_0$).

<!--en:2ee9820c-->
- **Riesgo final ($t \to T$):** Una tasa constante $\eta_0$ mantiene al SGD dentro de una bola de ruido de varianza $\frac{\eta\sigma^2}{2\lambda b}$ y obliga a AdamW y a Muon a seguir dando pasos de magnitud $O(\eta_0)$.

<!--en:3738bb95-->
- **Solución mediante la programación de la tasa:** Aumentar la tasa linealmente ($0 \to \eta_0$), mantenerla alta durante la meseta para acumular presupuesto de recorrido $B_T$ y reducirla al final ($\eta_T \to 0$).

<!--en:315c4ec0-->
::: {.slide title="Descomposición en sesgo y varianza con una tasa de aprendizaje variable η_t"}

<!--en:61faab46-->
[Modelo analítico del valle con ruido]{.kicker}

<!--en:2c7a5d93-->
- **Recurrencia en un valle cuadrático con ruido y tasa de aprendizaje variable:**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$

<!--en:929499f2-->
- **Presupuesto acumulado $B_T = \sum_{t<T} \eta_t$:** A medida que aumenta el área bajo la curva de la tasa de aprendizaje, la contribución del sesgo inicial disminuye exponencialmente con el factor $e^{-2\lambda B_T}$.

<!--en:a39bd6bc-->
- **Tasa final $\eta_T$:** Determina el nivel de ruido estacionario al final, medido por la varianza $\frac{\eta_T\sigma^2}{2\lambda}$, siempre que $\eta_t$ disminuya con suficiente lentitud ($R_s \gtrsim 1/\lambda_{\min}$).

<!--en:254fb9ec-->
::: {.slide title="Familias paramétricas clásicas de decaimiento y sus presupuestos"}

<!--en:55a6f810-->
[Cuatro programas de la tasa de aprendizaje en el valle]{.kicker}

<!--en:569ed923-->
- Se comparan cuatro programas durante $T = 3{,}000$ pasos en el valle con ruido ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$):
  - **Tasa constante ($\eta_t = 0.1$):** El presupuesto es muy grande ($B = 300$), pero la distancia cuadrática media se estanca en el nivel de la bola de ruido estacionaria ($\approx 0.27\text{--}0.29$).
  - **Decaimiento polinómico con $\alpha = 1/2$ y $\alpha = 1$:** Con presupuestos de $200.2$ y $48.2$, la distancia cuadrática media sigue de cerca el nivel de ruido instantáneo hasta $\approx 0.09\text{--}0.10$ y $\approx 0.011\text{--}0.012$, respectivamente.
  - **Decaimiento exponencial ($0.4 \times 0.98^t$):** El presupuesto finito $B_\infty = 20$ basta para que el efecto de $x_0$ sea despreciable, pero **la varianza queda congelada en $0.125$** pese a que $\eta_T \approx 10^{-27}$.

<!--en:473862e5-->
::: {.slide title="1000 simulaciones en el valle: por qué el decaimiento exponencial congela el ruido"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:3cf3bcee-->
- Se promedian las distancias al cuadrado de $1{,}000$ trayectorias independientes en el valle con ruido durante $T = 3{,}000$ pasos:
  - **Tasa constante ($\eta = 0.1$):** La distancia cuadrática media alcanza una meseta en el nivel de la bola de ruido estacionaria ($\approx 0.27\text{--}0.29$).
  - **Decaimiento polinómico con $\alpha = 1/2$ y $\alpha = 1$:** La distancia cuadrática media sigue de cerca el nivel de ruido instantáneo hasta $0.09\text{--}0.10$ y $0.011\text{--}0.012$, respectivamente.
  - **Decaimiento exponencial ($\gamma = 0.98$):** Aunque la tasa llega a $\eta_T \approx 10^{-27}$, **la distancia cuadrática media al mínimo queda congelada en $0.12\text{--}0.13$** a partir del paso $250$.

<!--en:1a7e2b85-->
::: {.slide title="Solo el presupuesto restante (R_s) puede eliminar el ruido"}

<!--en:6ddd2ffc-->
[Por qué se congela el ruido]{.kicker}

<!--en:6ac2ad2e-->
- **Presupuesto restante después del paso $s$ ($R_s = \sum_{u > s} \eta_u$):**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$

<!--en:4438107c-->
- **Presupuesto insuficiente en la cola geométrica:** Con $\eta_s = \eta_0\gamma^s$, el presupuesto restante es $R_s \approx \frac{\eta_s}{1-\gamma}$. Cuando $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$, se cumple $2\lambda_1 R_s < 1$ y la contracción posterior ya no basta para eliminar el ruido.

<!--en:bf3910cf-->
- **Aproximación de la varianza congelada:** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$.

<!--en:9fd7eee3-->
::: {.slide title="Perfiles actuales de la tasa de aprendizaje con horizonte finito"}

<!--en:7461345e-->
[Tasa constante, decaimiento cosenoidal y decaimiento tardío]{.kicker}

<!--en:8fa51742-->
Con un presupuesto fijo de $T = 2{,}000$ pasos y una tasa de aprendizaje máxima de $\eta_0 = 3 \times 10^{-3}$, se comparan tres perfiles de horizonte finito:

<!--en:08ea7d1d-->
- **1. Tasa constante ($\eta_t = \eta_0$):** El área del rectángulo es $B_T = \eta_0 T = 6.0$ y la tasa final es $\eta_T = 3 \times 10^{-3}$.

<!--en:2892d3d6-->
- **2. Decaimiento cosenoidal (Loshchilov y Hutter, 2016):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  Media onda simétrica con **la mitad del presupuesto** ($B_T = 0.5\,\eta_0 T = 3.0$) y $\eta_T = 0$.

<!--en:64c730b8-->
- **3. Fase estable seguida de decaimiento (decaimiento lineal tardío):** La tasa se mantiene en $\eta_0$ hasta $t_{\text{decay}} = 0.8\,T = 1{,}600$ y luego disminuye linealmente hasta $0$ (**el $90\%$ del presupuesto, $B_T = 5.4$**, con $\eta_T = 0$).

<!--en:80ba28d4-->
::: {.slide title="Evaluación de los perfiles de decaimiento en TinyLM"}

<!--en:d23f395d-->
[Paso 1500 frente al paso 2000]{.kicker}

<!--en:ae322feb-->
- Se entrena `TinyLM` con AdamW ($\lambda = 0$) para dos semillas y se mide la pérdida de validación en los pasos $1{,}500$ y $2{,}000$:
  - **En el paso $1{,}500$ (antes del decaimiento tardío):** El decaimiento cosenoidal da la menor pérdida ($1.58\text{--}1.59$ frente a $1.61$) porque $\eta_{1500}$ ya ha bajado al $15\%$ de $\eta_0$, lo que amortigua el ruido de cada paso.
  - **En el paso $2{,}000$ (tras el decaimiento tardío):** Entre los pasos $1{,}600$ y $2{,}000$, la pérdida con `stable_decay` cae **$\sim 0.10$ nats** hasta **$1.51$ nats**. Queda $0.05\text{--}0.06$ nats por debajo de la pérdida con tasa constante y $\sim 0.05$ nats por debajo de la pérdida con decaimiento cosenoidal.

<!--en:a16c1b99-->
::: {.slide title="Por qué gana el decaimiento tardío y por qué las comparaciones intermedias engañan"}

<!--en:d6f81460-->
[Presupuesto de recorrido frente al nivel de ruido estacionario]{.kicker}

<!--en:d56e7c9d-->
- **Por qué el decaimiento tardío supera al cosenoidal en entrenamientos limitados por cómputo:** Mantener $\eta_0$ durante el $80\%$ de los pasos conserva **el $90\%$ del presupuesto de recorrido** que se obtendría a tasa constante ($B_T = 5.4$ frente a $3.0$ con decaimiento cosenoidal). La tasa también termina en $\eta_T = 0$, con una pérdida de $1.51$ frente a $1.56$ nats.

<!--en:774d3b15-->
- **Evitar ordenar los programas antes del enfriamiento:** En el paso $1{,}500$, los pesos de la meseta todavía fluctúan de un paso a otro. Estas fluctuaciones de magnitud $O(\eta_0)$ desaparecen cuando el enfriamiento lineal de $400$ pasos lleva la tasa a cero ($\eta_t \to 0$) (Wen et al., 2025).

<!--en:e9c3974e-->
::: {.slide title="Por qué fallan las tasas de aprendizaje máximas altas sin calentamiento: primer paso de Adam"}

<!--en:926a4d22-->
[Cómo funciona el calentamiento de la tasa de aprendizaje]{.kicker}

<!--en:8887e1df-->
- **Salto inicial según el signo del gradiente sin promediar:** En $t = 1$, Adam desplaza cada peso en $\pm\eta_0$ a partir de un solo lote. En `TinyLM` ($\text{RMS}(\mathbf{W}_0) \approx 0.045$), al arrancar sin calentamiento con $\eta_0 = 0.03$, el salto en el paso 1 equivale al **$67\%$ de la magnitud RMS inicial de los pesos**.

<!--en:3952423e-->
- **Calentamiento lineal de 20 pasos ($\eta_t = \eta_0\min(1, \frac{t+1}{W})$):** La tasa inicial de $\eta_0/20 = 0.0015$ produce un cambio relativo del $3.3\%$ en los pesos. Así, $\mathbf{m}_t, \mathbf{v}_t$ acumulan estadísticas durante $\tau_1 = 10$ pasos y la agudeza se mantiene por debajo de $2/\eta_t$.

<!--en:179a0eb8-->
::: {.slide title="Un calentamiento de 20 pasos evita que el entrenamiento se estanque con η₀ = 0.03"}

<!--en:12b6631c-->
[Arranque sin calentamiento frente a calentamiento lineal]{.kicker}

<!--en:9690755e-->
- Se compara un arranque sin calentamiento con un calentamiento lineal de $20$ pasos (el $1\%$ de los $2{,}000$ pasos). En ambos casos se usa $\eta_0 = 0.03$ y se parte de los mismos pesos iniciales:
  - **Arranque sin calentamiento:** El cambio relativo de los pesos $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ es de **$0.67$ ($67\%$)** en el paso 1. La pérdida se estanca cerca de $2.8\text{--}2.9$ nats.
  - **Calentamiento lineal de 20 pasos:** El cambio relativo de los pesos se limita a **$0.03$** en el paso 1 y cumple $\le 0.10$ en los pasos 5-20. La pérdida de validación final se reduce en **más de un nat** y queda en $\approx 1.77$ nats.

<!--en:fa30c425-->
::: {.slide title="Reglas prácticas para la duración del calentamiento y el ajuste de la tasa de aprendizaje máxima"}

<!--en:0a2dcd86-->
[Configuración del calentamiento inicial]{.kicker}

<!--en:a5089bb1-->
Con una tasa de aprendizaje máxima tan alta como $\eta_0 = 0.03$, el calentamiento evita que el entrenamiento se estanque al inicio. Aun así, con $\eta_0 = 0.03$ y calentamiento, la pérdida final ($\approx 1.77$ nats) supera la que se obtiene con $\eta_0 = 0.003$ ($1.56$ nats):

<!--en:b9362f4f-->
| Parámetro de diseño | Regla práctica | Justificación cuantitativa |

<!--en:1cd838aa-->
| **Duración del calentamiento $W$** | **$1\%\text{--}5\%$ del total de pasos $T$** (siempre con $W \ge \frac{2}{1-\beta_1} = 20$ pasos) | Tiempo para acumular estadísticas de varios lotes en el búfer del primer momento de Adam $\mathbf{m}_t$ ($\tau_1 = 10$) y en la estimación inicial de la escala del segundo momento $\mathbf{v}_t$ |

<!--en:d5740d9c-->
| **Presupuesto que se pierde durante el calentamiento** | $\Delta B = \frac{W}{2}\,\eta_0$ (**$<0.5\%\text{--}2.5\%$ de $B_T$**) | Para $W = 20, T = 2{,}000, \eta_0 = 0.03$, déficit de $9.5\eta_0 = 0.285$ respecto al presupuesto total $B_T = 60$ ($0.48\%$) |

<!--en:25736e5f-->
| **Tasa de aprendizaje máxima $\eta_0$** | Hacer un barrido de valores de $\eta_0$ separados por factores de $2\text{--}3\times$ **con el calentamiento activo** | Se espera que la tasa óptima $\eta_0^\star$ sea menor por un factor de $3\text{--}10\times$ que la tasa más alta que el calentamiento permite estabilizar |

<!--en:543e5d39-->
::: {.slide title="Decaimiento cosenoidal frente a calentamiento, meseta y decaimiento (WSD)"}

<!--en:703321c6-->
[Horizonte fijo frente a parada en cualquier momento]{.kicker}

<!--en:9ea1a362-->
- **El decaimiento cosenoidal exige fijar $T$ en el paso 0:** Utiliza el $50\%$ del presupuesto de recorrido que se tendría a la tasa máxima ($B_T = 0.5\eta_0 T$). Para prolongar el entrenamiento hace falta volver a elevar la tasa de aprendizaje.

<!--en:2b870512-->
- **Calentamiento, meseta y decaimiento (WSD, Hu et al., 2024):**
  - La tasa se mantiene constante en $\eta_0$ durante la meseta, **sin fijar el horizonte**, y se conserva el $85\text{--}90\%$ del presupuesto de recorrido.
  - Desde **cualquier** checkpoint de la meseta se puede iniciar una rama corta de enfriamiento del $10\text{--}20\%$. Así se obtienen modelos terminados para distintos presupuestos de tokens con una sola ejecución.

<!--en:4a12d68c-->
::: {.slide title="Geometría de valle fluvial: calentamiento, meseta y decaimiento"}

<!--en:6c8fe828-->
[Interpretación del paisaje de la función de pérdida]{.kicker}

<!--en:81b7439a-->
- Wen et al. (2024) explican la eficiencia de WSD mediante una **superficie de la función de pérdida en forma de valle fluvial**:
  - **Meseta con tasa de aprendizaje alta ($\eta_t = \eta_0$):** El iterado oscila rápidamente de una ladera empinada a la otra ($\lambda_{\text{steep}}$) mientras avanza con rapidez río abajo por el cauce, plano en la dirección longitudinal ($\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$).
  - **Rama corta de enfriamiento ($\eta_t \to 0$):** Las oscilaciones transversales se producen en direcciones de gran curvatura ($\lambda_{\text{steep}} \gg 1$). Por eso, basta un pequeño presupuesto restante $R \gtrsim 1/\lambda_{\text{steep}}$ ($10\text{--}20\%$ de $T$) para amortiguarlas y permitir que el iterado se asiente en el fondo del valle.

<!--en:d707a0b9-->
::: {.slide title="Ramificación desde un checkpoint mediante la clonación del estado de Adam"}

<!--en:d1bca0b8-->
[Conservación de los momentos del optimizador]{.kicker}

<!--en:3a6abe98-->
Para iniciar una rama corta de enfriamiento desde un checkpoint de la meseta en el paso $s$, se deben clonar **tanto los parámetros del modelo como el estado del optimizador $(\mathbf{m}_s, \mathbf{v}_s, s)$**:

<!--en:855e2efc-->
**Error frecuente al usar un checkpoint:** Si se inicia una rama de enfriamiento con `AdamW` recién inicializado ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$), en el paso 1 los pesos dan saltos de $\pm\eta_s$ según el signo del gradiente sin promediar. Estos saltos deterioran los pesos obtenidos durante la meseta.

<!--en:a48e070c-->
::: {.slide title="Modelos para varios horizontes de entrenamiento a partir de una sola ejecución en la meseta"}

<!--en:1291916d-->
[Verificación del enfriamiento en cualquier punto de la meseta]{.kicker}

<!--en:848cff4a-->
- Se mantiene una sola meseta de $2{,}000$ pasos a tasa constante ($\eta_0 = 3 \times 10^{-3}$) en `TinyLM` y se inician ramas de enfriamiento lineal de $250$ pasos a partir de los pasos $500, 1{,}000,$ y $1{,}500$:
  - Cada enfriamiento de $250$ pasos reduce notablemente la pérdida de validación respecto a la que se obtiene al continuar en la meseta. La diferencia es de $0.05\text{--}0.06$ nats en los pasos $1{,}250$ y $1{,}750$.
  - La pérdida de la rama $1{,}000 \to 1{,}250$ ($1.58\text{--}1.60$ nats) es prácticamente igual a la de una ejecución independiente de $1{,}250$ pasos planificada desde el paso 0. La diferencia es $<0.01$ nats. Así se obtienen $3$ modelos terminados en $2{,}250$ pasos en vez de $3{,}750$.

<!--en:49a2aadc-->
::: {.slide title="Repaso de conceptos: ruido congelado, calentamiento y ramificación con WSD"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e11b553d-->
Resolver con cálculos cada problema sobre cómo programar la tasa de aprendizaje:

<!--en:7dabf4dd-->
1. **Ruido congelado con decaimiento exponencial:** En una función cuadrática 1D con curvatura $\lambda = 0.2$ y varianza del ruido $\sigma^2 = 1$, el decaimiento exponencial $\eta_t = 0.4 \times \gamma^t$ con $\gamma = 0.98$ dejó la varianza congelada en $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$. ¿Qué ocurre con la varianza congelada si se hace más lento el decaimiento al fijar $\gamma = 0.995$?

<!--en:cc099a97-->
2. **Decaimiento cosenoidal frente a decaimiento tardío en una cuadrática con convergencia rápida:** En `TinyLM` ($2{,}000$ pasos), el decaimiento lineal tardío logró una pérdida menor que el cosenoidal porque `TinyLM` necesitaba el presupuesto de recorrido adicional ($B_T = 5.4$ frente a $3.0$). ¿Con qué programa se obtiene un error final menor en una función cuadrática 1D con ruido si la trayectoria ya alcanza la bola de ruido en $20$ pasos?

<!--en:94c739e9-->
3. **Ahorro de cómputo al crear ramas con WSD:** Se necesitan checkpoints evaluados en los horizontes $T_1 = 1{,}000$, $T_2 = 2{,}000$ y $T_3 = 3{,}000$ pasos, cada uno tras un enfriamiento lineal de $300$ pasos. ¿Cuántos pasos de entrenamiento requieren en total tres ejecuciones independientes con decaimiento cosenoidal? ¿Cuántos requiere una sola meseta de WSD con tres ramas?

<!--en:a6be1d16-->
::: {.slide title="Repaso de conceptos: ruido congelado, calentamiento y ramificación con WSD (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:e10b28bf-->
1. Con $\gamma = 0.995$, se cumple $1 - \gamma = 0.005$ ($4\times$ menor que $0.02$). Por tanto, la varianza congelada asintótica se reduce **$4\times$, hasta $\frac{0.005}{4 \times 0.04} = 0.03125$**.

<!--en:ffb88dd0-->
2. **Decaimiento cosenoidal.** Una vez que desaparece el sesgo inicial $e^{-2\lambda B_t}x_0^2$ (tras $20$ pasos), solo importa amortiguar el ruido en la fase final. Con el decaimiento cosenoidal, la tasa de aprendizaje se mantiene baja durante muchos más pasos hacia el final del entrenamiento.

<!--en:c4cfe229-->
3. Tres entrenamientos independientes con decaimiento cosenoidal requieren $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ pasos**. Una meseta de WSD hasta el paso $2{,}700$ y tres ramas de enfriamiento de $300$ pasos cada una, iniciadas en los pasos $700, 1{,}700, 2{,}700$, requieren $2{,}700 + 3 \times 300 =$ **$3{,}600$ pasos (un ahorro del $40\%$ en cómputo)**.

<!--en:e8a96859-->
::: {.slide title="Resumen: programación de la tasa de aprendizaje, calentamiento y WSD"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:074a75b9-->
| Concepto | Forma matemática o invariante | Presupuesto y comportamiento final | Recomendación práctica |

<!--en:7201e3a0-->
| **Descomposición en sesgo y ruido** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | El presupuesto $B_t = \sum_{s<t}\eta_s$ elimina el efecto del punto inicial. La tasa $\eta_T$ determina el error cuadrático medio mínimo debido al ruido | Se necesitan un presupuesto $B_T$ grande y un decaimiento lento ($R_s \gtrsim 1/\lambda$) |

<!--en:6d793563-->
| **Riesgo del decaimiento exponencial** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | La varianza debida al ruido queda congelada en $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ una vez que $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$ | Evitar el decaimiento geométrico rápido sin una tasa mínima o una cola polinómica |

<!--en:6c3f84c5-->
| **Calentamiento lineal** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | Evita un salto del $67\%$ en los pesos en el paso 1 con AdamW | Aumentar la tasa durante los primeros $W \sim 1\%\text{--}5\%$ de los pasos (siempre $\ge \frac{2}{1-\beta_1} = 20$ pasos) |

<!--en:03f95063-->
| **Decaimiento cosenoidal** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | Presupuesto $B_T = 0.5\,\eta_0 T$ (para $\eta_T = 0$) | Opción habitual para entrenamientos con horizonte fijo cuando se conoce $T$ de antemano |

<!--en:5d43ef22-->
| **Calentamiento, meseta y decaimiento (WSD)** | Meseta con tasa constante $\eta_0$ seguida de enfriamiento lineal o cosenoidal | Presupuesto $B_T \approx 0.9\,\eta_0 T$. Se pueden iniciar ramas en cualquier punto de la meseta | Iniciar ramas de enfriamiento que duren el $10\text{--}20\%$ del entrenamiento y copiar en cada una los pesos y los momentos $\mathbf{m}, \mathbf{v}$ |
