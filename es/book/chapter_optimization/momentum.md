<!--en:69ea020b-->
# Momentum

<!--en:8604647f-->
En la :numref:`sec_gd` vimos por qué el descenso de gradiente sin momentum tiene dificultades en un valle mal condicionado. La curvatura máxima $\lambda_{\max}$ impone el límite de estabilidad $\eta < 2/\lambda_{\max}$. En la dirección de menor curvatura $\lambda_{\min}$, el error se reduce como máximo en una fracción $O(1/\kappa)$ por paso, donde $\kappa = \lambda_{\max}/\lambda_{\min}$ es el número de condición. El método avanza despacio porque cada paso depende solo del gradiente instantáneo $\mathbf{g}_t$. Sin embargo, los gradientes recientes aportan información sobre la geometría del valle. A lo largo del fondo, los gradientes sucesivos apuntan en la misma dirección. Entre las paredes empinadas, en cambio, alternan de signo a medida que el iterado cruza el fondo de un lado a otro.

<!--en:06950f0c-->
:citet:`Polyak.1964` propuso avanzar en la dirección de una suma de gradientes anteriores con pesos que decrecen exponencialmente. Esta suma se denomina **velocidad** (en inglés, velocity). Así, las componentes persistentes en las direcciones de menor curvatura se acumulan y las componentes oscilantes en las de mayor curvatura se cancelan. El **momentum de bola pesada** (en inglés, heavy-ball momentum) se asemeja a una bola pesada que rueda cuesta abajo por un canal con fricción. En un valle cuadrático, reduce de $O(\kappa)$ a $O(\sqrt{\kappa})$ el número de iteraciones en el peor caso, con el costo de almacenar un solo búfer de velocidad por parámetro.

<!--en:36e5beac-->
En esta sección analizamos la recurrencia de la velocidad, el tamaño de paso efectivo (en inglés, effective step size) y la escala temporal de la memoria. Mediante el amortiguamiento crítico (en inglés, critical damping), deducimos la ley de aceleración por un factor $\sqrt{\kappa}$. Después probamos el momentum en la regresión softmax con lote completo (en inglés, full batch) y en el entrenamiento de `FashionCNN` con minilotes. También presentamos el momentum con anticipación de Nesterov y establecemos reglas prácticas para ajustar $\beta$ y $\eta$.

<!--en:dfc60fe6-->
## El método de momentum

<!--en:46752dd1-->
### Velocidad y tamaño de paso efectivo

<!--en:5b5be529-->
Dado el gradiente $\mathbf{g}_t$ en el paso $t$, ya sea exacto o calculado con un minilote, el momentum de bola pesada mantiene un vector de velocidad $\mathbf{v}_t$ con valor inicial $\mathbf{v}_0 = \mathbf{0}$. En cada paso actualiza la velocidad y la posición así:

<!--en:e4811ab0-->
donde $\beta \in [0, 1)$ es el coeficiente de momentum (con $\beta = 0$ recuperamos el descenso de gradiente sin momentum). Al desarrollar la recurrencia, expresamos la velocidad como una suma de todos los gradientes anteriores con pesos que decrecen exponencialmente:

<!--en:7f63dedf-->
Veamos cómo afecta esta suma ponderada a las dos coordenadas del valle $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4$) cuando $\eta = 0.6$. Este valor supera el límite de estabilidad del descenso de gradiente sin momentum, $2/\lambda_2 = 0.5$. Por eso el método diverge en la dirección de $x_2$, cuyo valor se multiplica por $1 - 4(0.6) = -1.4$ en cada paso. Al añadir momentum con $\beta = 0.5$, la trayectoria se estabiliza y ambas coordenadas quedan a una distancia de como máximo $0.01$ del origen en $20$ pasos:

<!--en:ae08f7d7-->
Dos casos límite explican por qué el momentum acelera el avance a lo largo del fondo del valle y, al mismo tiempo, estabiliza el movimiento en la dirección transversal:

<!--en:6c72fa63-->
* **Gradientes persistentes (fondo plano):** Cuando los gradientes sucesivos son casi constantes ($\mathbf{g}_{t-k} \approx \mathbf{g}$), sus contribuciones se acumulan hasta que se cumple aproximadamente $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$. Así obtenemos el **tamaño de paso efectivo**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$

<!--en:cb56143c-->
* **Gradientes alternantes (paredes empinadas):** Cuando los gradientes sucesivos alternan de signo ($\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$), la serie geométrica suma $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$. Así, el tamaño de paso efectivo se reduce a $\frac{\eta}{1+\beta}$.

<!--en:3436c174-->
La :numref:`fig_opt_momentum_gain` muestra ambos casos con gradientes de magnitud unitaria.

<!--en:4da29d1d-->
![Velocidad $v_t = \beta v_{t-1} + g_t$ (en azul) para gradientes unitarios $g_t$ (barras grises) con $\beta = 0.5$. A la izquierda, los gradientes del mismo signo se suman y $v_t$ se aproxima a $1/(1-\beta) = 2$. A la derecha, los gradientes de signo alternante se cancelan en gran medida y $v_t$ termina por oscilar con amplitud $1/(1+\beta) = 2/3$.](../img/mdl-opt-momentum-gain.svg)

<!--en:e013621c-->
Con $\eta = 0.6$ y $\beta = 0.5$, el momentum aumenta el tamaño de paso efectivo a lo largo del fondo del valle hasta $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$. En la dirección transversal, amortigua las oscilaciones al reducir el tamaño de paso a $0.6 / 1.5 = 0.4 < 0.5$. Por tanto, para una curvatura $\lambda$, el límite de estabilidad pasa de $\eta\lambda < 2$ a $\eta\lambda < 2(1 + \beta)$ (ejercicio :exref:`ex_momentum-stability`).

<!--en:4f710858-->
### Escala temporal de $\beta$ y ruido de minilote

<!--en:97ad41ef-->
Como los pesos $1, \beta, \beta^2, \ldots$ suman $1/(1-\beta)$, la velocidad tiene una ventana de memoria efectiva de $\tau = 1/(1-\beta)$ pasos. El peso de cada gradiente tiene una semivida de $\log(1/2)/\log\beta$ pasos:

<!--en:cec865dd-->
Al aumentar $\beta$ de $0.9$ a $0.99$, tanto el horizonte de memoria como el tamaño de paso efectivo $\eta_{\text{eff}} = \eta/(1-\beta)$ se multiplican por diez. El horizonte de memoria pasa de $10$ a $100$ pasos.

<!--en:756f357f-->
Con gradientes estocásticos $\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$, ¿promediar a lo largo de $1/(1-\beta)$ pasos reduce la bola de ruido estacionaria descrita en la :numref:`sec_sgd`? El efecto de cada perturbación $\boldsymbol{\xi}_t$ se reparte entre varios pasos. Entra en $\mathbf{v}_t$ con peso $1$ y ese peso decrece como $\beta^k$ en los pasos siguientes. La contribución directa acumulada al término que se resta de la posición es $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$. Para un mismo tamaño de paso efectivo $\eta_{\text{eff}} = \eta/(1-\beta)$, si este es pequeño, los iterados del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con y sin momentum fluctúan en bolas de ruido estacionarias de varianza casi idéntica (ejercicio :exref:`ex_momentum-momentum-under-minibatch-noise`). Por tanto, al aumentar $\beta$ en el régimen limitado por el ruido, ajustamos $\eta$ en proporción a $1 - \beta$ para mantener constante $\eta_{\text{eff}}$.

<!--en:3834eb8f-->
## Aceleración y amortiguamiento crítico

<!--en:7ccb4310-->
¿Qué valores de $(\eta, \beta)$ son óptimos para una función cuadrática con valores propios $\lambda_{\min} \le \cdots \le \lambda_{\max}$ y número de condición $\kappa = \lambda_{\max}/\lambda_{\min}$? :citet:`Polyak.1964` demostró que, al elegir

<!--en:e5dcb3f6-->
se obtiene el siguiente factor de contracción por paso en el peor caso

<!--en:fa1b1dbe-->
En la aproximación asintótica, para alcanzar un error relativo de como máximo $\epsilon$, el número de pasos necesarios baja de $\frac{\kappa}{2}\log(1/\epsilon)$ a $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$ (véase la :numref:`subsec_mdl-momentum-acceleration`).

<!--en:997bd433-->
Para ver por qué el factor de contracción es igual a $\sqrt{\beta^\star}$, usemos la identidad $\eta v_t = x_t - x_{t+1}$ para eliminar la velocidad de la actualización unidimensional a lo largo de un vector propio asociado a la curvatura $\lambda$. Así obtenemos la recurrencia lineal de segundo orden

<!--en:c97db829-->
cuya ecuación característica es $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. Por las fórmulas de Vieta, el producto de las dos raíces es $z_1 z_2 = \beta$. En el intervalo de valores admisibles del momentum, el discriminante $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ es menor o igual que cero exactamente cuando se cumple $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$. Si el discriminante es negativo, las raíces son complejas conjugadas. Si es cero, son reales e iguales. En ambos casos, el módulo de las raíces satisface $|z_1| = |z_2| = \sqrt{\beta}$ y, para un coeficiente de momentum dado, es independiente de la curvatura $\lambda$ (:numref:`fig_opt_critical_damping`).

<!--en:4b4a7fe1-->
![Factor de contracción por paso del momentum de bola pesada en una dirección de curvatura $\lambda$, en función de $\beta$. La convergencia es más rápida en el umbral de amortiguamiento crítico $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$. Por debajo de $\beta_\textrm{c}$, el modo está sobreamortiguado. Por encima de $\beta_\textrm{c}$, oscila y el módulo de las raíces es $\sqrt{\beta}$.](../img/mdl-opt-critical-damping.svg)

<!--en:952b3f5a-->
Los parámetros óptimos de la :eqref:`eq_momentum-optimal` igualan los umbrales de amortiguamiento crítico de las direcciones de menor y mayor curvatura, pues $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$. Así, ambos modos extremos presentan amortiguamiento crítico. Cada modo asociado a un valor propio intermedio $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ queda en el régimen subamortiguado, con raíces complejas y un factor de contracción de $\sqrt{\beta^\star}$.

<!--en:204174d9-->
En el valle del ejemplo ($\kappa = 20$), la :eqref:`eq_momentum-optimal` da $\eta^\star \approx 0.668, \beta^\star \approx 0.403$. Con estos valores, el factor de contracción asintótico baja de $0.905$ a $\sqrt{\beta^\star} \approx 0.635$ y el número de pasos necesarios para alcanzar un error relativo de $10^{-6}$ pasa de $139$ a $40$:

<!--en:9245e22c-->
Veamos la cuarta fila ($\eta = 0.3, \beta = 0.8$). Al elegir $\beta$ muy por encima del umbral crítico $\beta_{\text{c}}$, ambas coordenadas quedan en el régimen subamortiguado, con raíces de módulo $\sqrt{0.8} \approx 0.894$. Por eso la trayectoria sobrepasa el origen y oscila a su alrededor:

<!--en:0981e9c1-->
## Momentum en el entrenamiento con datos

<!--en:2c4af4d7-->
El análisis predice dos regímenes de entrenamiento con datos:

<!--en:72ed1371-->
1. **Régimen limitado por la curvatura (gradientes precisos, $\kappa$ grande):** El momentum permite usar un tamaño de paso efectivo $\eta_{\text{eff}}$ mayor y reduce considerablemente el número de iteraciones necesarias.

<!--en:06afa5d5-->
2. **Régimen limitado por el ruido (minilotes pequeños):** El nivel de ruido estacionario depende del tamaño de paso efectivo $\eta_{\text{eff}} = \eta/(1-\beta)$. Por tanto, al introducir momentum con $\beta = 0.9$, la tasa de aprendizaje óptima se multiplica por $1 - \beta = 0.1$ y la velocidad de convergencia sigue siendo comparable.

<!--en:d73ceef7-->
Comprobamos ambos regímenes en Fashion-MNIST al comparar $\beta = 0$ y $\beta = 0.9$ en dos casos. El primero es la regresión softmax con el lote completo ($b = 60{,}000$), un problema con gradientes exactos que está mal condicionado porque las intensidades de los píxeles son no negativas. El segundo es `FashionCNN` (:numref:`subsec_fashioncnn`) con minilotes pequeños ($b = 32$). Primero precargamos los tensores normalizados de Fashion-MNIST en el acelerador, donde el cargador de datos `Batches` los mantiene en memoria:

<!--en:62d3802f-->
A continuación definimos el modelo lineal `softmax_regression`, con sus parámetros inicializados en cero, y el constructor de SGD `make_sgd(beta)`, que recibe el coeficiente de momentum:

<!--en:e63032a0-->
Con `d2l.lr_sweep` hacemos un barrido de los valores de `grids` para ambos modelos con $\beta \in \{0.0, 0.9\}$. Para cada configuración registramos la mejor tasa de aprendizaje, el número de pasos necesarios para alcanzar la pérdida objetivo y la pérdida final:

<!--en:6f291a4e-->
Los resultados confirman cuantitativamente ambas predicciones:

<!--en:a42eefb1-->
* En la **regresión softmax** con lote completo, al añadir momentum con $\beta = 0.9$, la tasa de aprendizaje óptima aumenta de $\eta = 0.125$ a $\eta = 0.4$ ($\eta_{\text{eff}} = 4.0$, un tamaño de paso efectivo $32\times$ mayor). El número de pasos necesarios para alcanzar una pérdida de $0.5$ se reduce por un factor superior a $6\times$ ($625 \to 100$ pasos). La pérdida final baja de $0.472$ a $0.365$.

<!--en:25d3708d-->
* En **`FashionCNN`** con lotes pequeños ($b = 32$), el ruido limita el entrenamiento. La tasa de aprendizaje óptima pasa de un intervalo entre $\eta \approx 0.1$ y $0.2$ con $\beta = 0$ a otro entre $\eta \approx 0.02$ y $0.04$ con $\beta = 0.9$. La tasa se reduce por un factor de entre $5$ y $10$. Cada valor de la cuadrícula duplica al anterior. El tamaño de paso efectivo $\eta_{\text{eff}}$ queda como máximo a un intervalo de la cuadrícula de su valor con $\beta = 0$. Ambas configuraciones alcanzan una pérdida de $0.3$ y terminan con pérdidas entre $0.26$ y $0.30$, dentro del margen de variación que indica la :numref:`sec_test_models` para ejecuciones con una sola semilla.

<!--en:b493bcd5-->
## Momentum de Nesterov

<!--en:768cf354-->
En la ejecución subamortiguada ($\eta = 0.3, \beta = 0.8$), el momentum de bola pesada sobrepasó el mínimo porque evaluó el gradiente en la posición actual $\mathbf{x}_t$. Para tener en cuenta el desplazamiento que produciría la velocidad acumulada, :citet:`Nesterov.1983` propuso evaluar el gradiente en el **punto anticipado** (en inglés, look-ahead point) $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ (véase la :numref:`fig_opt_nesterov_lookahead`):

<!--en:65de7c87-->
![Un paso del momentum de bola pesada y otro del momentum de Nesterov desde la misma posición y con la misma velocidad. El método de bola pesada evalúa el gradiente en $\mathbf{x}_t$ y sobrepasa el mínimo. El de Nesterov evalúa el gradiente en el punto anticipado $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ y aplica de inmediato una corrección hacia el mínimo.](../img/mdl-opt-nesterov-lookahead.svg)

<!--en:814d3202-->
Evaluar el gradiente en el punto anticipado introduce un amortiguamiento anticipado que suprime las oscilaciones en las direcciones de mayor curvatura. Las garantías también son más amplias que las del momentum de bola pesada. Con el valor constante $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$, el número de iteraciones del momentum de Nesterov crece como $\sqrt{\kappa}$ para toda función suave y fuertemente convexa. Con la secuencia creciente $\beta_t = (t-1)/(t+2)$, el método alcanza la tasa de convergencia óptima $O(1/t^2)$ para funciones objetivo convexas y suaves en general :cite:`Nesterov.2018` (véase la :numref:`subsec_mdl-momentum-acceleration`). Aquí usamos un valor constante de $\beta$:

<!--en:db0ef59f-->
En la práctica, $\beta = 0.9$ es un valor predeterminado fiable para la mayoría de las arquitecturas. Ajustamos la tasa de aprendizaje a partir del tamaño de paso efectivo $\eta_{\text{eff}} = \eta/(1-\beta)$. Sin embargo, el momentum sigue aplicando un único tamaño de paso escalar a todas las coordenadas. Cuando las escalas de los gradientes difieren en órdenes de magnitud de una capa a otra, como ocurre en los Transformers, necesitamos un cambio de escala adaptativo por coordenada. En la :numref:`sec_adam` veremos cómo lo aplica Adam.

<!--en:30ac03ff-->
## Resumen

<!--en:c05f895f-->
El momentum de bola pesada actualiza los parámetros en la dirección que marca la velocidad $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$. Los pesos de los gradientes anteriores decrecen exponencialmente y el horizonte de memoria es $1/(1-\beta)$. En las direcciones con gradientes persistentes, el tamaño de paso efectivo aumenta a $\eta_{\text{eff}} = \eta/(1-\beta)$. En las direcciones donde el signo se alterna, el tamaño de paso se reduce a $\eta/(1+\beta)$. El momentum también eleva el límite de estabilidad a $\eta\lambda < 2(1+\beta)$. En un valle cuadrático con número de condición $\kappa$, el ajuste $(\eta^\star, \beta^\star)$ amortigua críticamente los modos correspondientes a los valores propios extremos y reduce el orden del número de iteraciones de $O(\kappa)$ a $O(\sqrt{\kappa})$. El momentum de Nesterov evalúa el gradiente en el punto anticipado $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$. El amortiguamiento anticipado suprime las oscilaciones subamortiguadas y el método extiende la aceleración a las funciones convexas suaves en general. En presencia de ruido de minilote, la bola de ruido estacionaria se mantiene prácticamente igual con y sin momentum para un mismo tamaño de paso efectivo $\eta_{\text{eff}} = \eta/(1-\beta)$. El momentum acelera considerablemente el entrenamiento en los regímenes limitados por la curvatura. En los regímenes limitados por el ruido, se requiere $\eta \propto 1 - \beta$.

<!--en:2294243a-->
## Ejercicios

<!--en:7c83754d-->
1. [code] **Cuadrícula de valores de momentum y tasa de aprendizaje.** Ejecute `momentum_2d` sobre `f_valley` para cada combinación de $\beta \in \{0, 0.25, 0.5, 0.8\}$ y $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ durante un máximo de $1{,}000$ pasos. Registre en una tabla cuántos pasos se necesitan para alcanzar $\|\mathbf{x}_t\| \le 10^{-3}$ o indique si la trayectoria diverge. Para cada valor de $\eta$, compare el coeficiente de momentum óptimo observado con $\beta^\star$ (véase la :eqref:`eq_momentum-optimal`) y con $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$.
   :exlabel:`ex_momentum-momentum-learning-rate-together`

<!--en:41e3027e-->
1. **Relación ruido-señal de la velocidad.** Considere $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$, con perturbaciones independientes e idénticamente distribuidas, de media cero y varianza $\sigma^2$ por coordenada. Demuestre que la velocidad $\mathbf{v}_t$ de la :eqref:`eq_momentum` tiene media estacionaria $\mathbf{g}/(1-\beta)$ y varianza estacionaria $\sigma^2/(1-\beta^2)$. Así, la relación ruido-señal de la velocidad es la del gradiente multiplicada por $\sqrt{(1-\beta)/(1+\beta)}$.
   :exlabel:`ex_momentum-velocity-noise`

<!--en:1e1a713e-->
1. **Formas equivalentes del momentum de Nesterov y estabilidad.**
    1. Demuestre por inducción que la formulación que usan las bibliotecas, $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$, $\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$, produce exactamente las mismas velocidades que la :eqref:`eq_nesterov` cuando $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$.
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. Demuestre a partir de la :eqref:`eq_momentum-recurrence` que las dos raíces de $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ están estrictamente dentro del círculo unitario, para $0 \le \beta < 1$, si y solo si $0 < \eta\lambda < 2(1+\beta)$.
       :exlabel:`ex_momentum-stability`

<!--en:9dc3878e-->
1. **Momentum con media móvil exponencial.** Compare la :eqref:`eq_momentum` con la formulación normalizada mediante una media móvil exponencial (EMA), $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$, $\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$, que utiliza Adam (véase la :numref:`sec_adam`). Demuestre que $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$ y que, por tanto, ambas trayectorias coinciden cuando $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$.
   :exlabel:`ex_momentum-averaged-form`

<!--en:7487ec2a-->
1. [code] **Momentum con ruido de minilote para distintos tamaños del lote.** ●
    1. Para $f(x) = \frac{\lambda}{2}x^2$ con gradiente ruidoso $g_t = \lambda x_t + \xi_t$, compare la varianza estacionaria de los iterados del SGD sin momentum con tamaño de paso $\alpha$ con la que se obtiene al usar momentum ($\beta = 0.9$) con $\eta = (1-\beta)\alpha$. Haga la comparación para $\alpha\lambda \in \{0.05, 0.2\}$.
    1. Entrene `d2l.FashionCNN` durante $1{,}000$ pasos con tamaños del lote $b \in \{32, 500, 6000\}$ y $\beta \in \{0, 0.9\}$. Use el mismo tamaño de paso efectivo $\eta/(1-\beta) = 0.2$ en todos los casos. A continuación, haga un barrido de valores de $\eta$ con $b = 6000$ para comprobar que el momentum acelera el entrenamiento cuando el lote es lo bastante grande para entrar en el régimen limitado por la curvatura.
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

<!--en:e6b11b68-->
[Discusiones](https://d2l.discourse.group/t/1070)

<!--en:3183d2d1-->
[Discusiones](https://d2l.discourse.group/t/1071)

<!--en:93649e9b-->
Momentum y gradiente acelerado de Nesterov<br>**recurrencia de la velocidad · tamaño de paso efectivo · escala temporal de la memoria · amortiguamiento crítico y aceleración por un factor √κ · anticipación de Nesterov**

<!--en:67a6068e-->
::: {.slide title="Dificultades del descenso de gradiente sin momentum en los valles"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:f8aa5735-->
- **Cuello de botella de $O(\kappa)$ pasos sin memoria:** En $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\kappa = 20$), el descenso de gradiente sin momentum necesita $47$ pasos para reducir el error al $1\%$ ($139$ pasos para llegar a $10^{-6}$) porque no aprovecha la alineación entre gradientes sucesivos:
  - **A lo largo del fondo plano ($x_1$):** Los gradientes apuntan **siempre en la misma dirección**.
  - **De una pared empinada a la otra ($x_2$):** Los gradientes **alternan de signo** en cada paso.

<!--en:f6ba3323-->
- **La idea de la bola pesada de Polyak (1964):** Acumular en la velocidad los gradientes con pesos que decrecen exponencialmente para que los gradientes a lo largo del fondo se refuercen entre sí y las oscilaciones entre las paredes se cancelen.

<!--en:cbe9da60-->
::: {.slide title="Momentum de bola pesada: recurrencia de la velocidad"}

<!--en:90578f94-->
[Ecuaciones de actualización]{.kicker}

<!--en:6eb13c6c-->
- **Actualización de la velocidad ($\beta \in [0, 1)$, $\mathbf{v}_0 = \mathbf{0}$):**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$

<!--en:e57229d9-->
- **Recurrencia desarrollada como suma con pesos geométricos:**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$

<!--en:6b6f9187-->
- **Analogía física:** Una bola pesada rueda cuesta abajo por la superficie de $f(\mathbf{x})$ con inercia $\beta$ y fricción viscosa $1 - \beta$ durante una ventana de memoria de $\tau = \frac{1}{1-\beta}$ pasos.

<!--en:c0c59793-->
::: {.slide title="Estabilización con momentum cuando diverge el descenso de gradiente (η = 0.6)"}

<!--en:06892055-->
[Trayectoria en el valle]{.kicker}

<!--en:2751cbb9-->
- Con $\eta = 0.6 > 2/\lambda_2 = 0.5$, el descenso de gradiente sin momentum diverge rápidamente de una pared a la otra porque $x_2$ se multiplica por $1 - 4(0.6) = -1.4$ en cada paso ($1.4^{20} \approx 837$).

<!--en:c4df96af-->
- Con momentum de bola pesada, **$\beta = 0.5$** y *exactamente la misma* tasa $\eta = 0.6$, se amortigua la oscilación transversal. En **$20$ pasos**, el valor absoluto de cada coordenada queda como máximo en el $1\%$ de una unidad.

<!--en:28f1efb2-->
- **Paradoja aparente:** Sumar los gradientes anteriores aumenta la longitud total del paso a lo largo del fondo del valle. ¿Cómo se logra *estabilizar* al mismo tiempo el movimiento entre las paredes empinadas?

<!--en:7f9bd9ad-->
::: {.slide title="Amplificación de gradientes persistentes frente a cancelación de gradientes alternantes"}

<!--en:40756f41-->
[Tamaño de paso efectivo]{.kicker}

<!--en:3e80f0a4-->
- **Modo persistente a lo largo del fondo ($\mathbf{g}_{t-k} \approx \mathbf{g}$):** La suma geométrica $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ da el tamaño de paso efectivo **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$** ($1.2$ con $\eta=0.6, \beta=0.5$).

<!--en:69850254-->
- **Modo alternante entre las paredes ($\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$):** La suma alternante $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ reduce el paso a **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$** ($0.4 < 0.5$, estable).

<!--en:fe9c9156-->
- **Mayor límite de estabilidad:** La condición $\eta\lambda_{\max} < 2(1+\beta)$ permite dar pasos $\frac{1+\beta}{1-\beta}$ veces mayores a lo largo del fondo del valle que con el descenso de gradiente sin momentum.

<!--en:5edae217-->
::: {.slide title="Cómo eleva el momentum el límite de estabilidad"}

<!--en:d67b5088-->
[Estabilidad y aceleración máxima]{.kicker}

<!--en:b5beaac6-->
En un modo de signo alternante $x_t \propto (-1)^t$, el tamaño de paso se reduce a $\frac{\eta}{1+\beta}$. Por la condición de estabilidad $\frac{\eta}{1+\beta}\lambda < 2$, el límite de la tasa de aprendizaje aumenta por un factor de $1 + \beta$:

<!--en:e9fabbcd-->
| Optimizador | Tamaño de paso en el modo de signo alternante | Límite de estabilidad para la curvatura $\lambda$ | Límite en el valle ($\lambda_{\max} = 4$) | Límite de estabilidad para el tamaño de paso efectivo $\eta_{\text{eff}}$ a lo largo del fondo |

<!--en:5e33461b-->
| **Descenso de gradiente sin momentum ($\beta = 0$)** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |

<!--en:a3595806-->
| **Momentum de bola pesada ($\beta$)** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$ (con $\beta = 0.5$) | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$** (con $\beta = 0.5$) |

<!--en:38ec5240-->
- Con $\beta = 0.5$, el límite del paso efectivo estable a lo largo del fondo del valle es $\frac{1+\beta}{1-\beta} = 3\times$ el del descenso de gradiente sin momentum.

<!--en:eb90c4db-->
::: {.slide title="Escala temporal de la memoria y semivida del peso de un gradiente con β"}

<!--en:69562191-->
[Horizonte exponencial]{.kicker}

<!--en:63e6d8af-->
- Como los pesos geométricos $1, \beta, \beta^2, \ldots$ suman $\frac{1}{1-\beta}$, la suma ponderada de gradientes tiene una **ventana de memoria** característica:
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$

<!--en:a0ba2b60-->
- **Semivida:** El peso $\beta^k$ de un gradiente cae a $0.5$ al cabo de $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ pasos. Los $\tau$ gradientes más recientes concentran la fracción $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ del peso total para los valores de β de la tabla.

<!--en:1aa8dffe-->
- Al cambiar $\beta$ ($0.9 \to 0.99$), tanto $\tau$ como $\eta_{\text{eff}}$ se multiplican **por diez** ($10 \to 100$ pasos).

<!--en:02b8cece-->
::: {.slide title="Momentum con ruido de minilote: nivel de ruido estacionario comparable"}

<!--en:9ba355d1-->
[Interacción con el ruido estocástico]{.kicker}

<!--en:600f704d-->
- **Efecto acumulado de un impulso de ruido $\boldsymbol{\xi}_t$:** El impulso persiste en $\mathbf{v}_{t+k}$ con peso $\beta^k$. Su contribución directa acumulada al desplazamiento es
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$

<!--en:bd79a7bc-->
- **Nivel de ruido estacionario comparable con el mismo $\eta_{\text{eff}}$:** El momentum reparte el efecto de cada perturbación a lo largo de $\tau = \frac{1}{1-\beta}$ pasos. Si el tamaño de paso efectivo es pequeño respecto a la escala de curvatura, la varianza estacionaria es casi igual a la del SGD sin momentum con tamaño de paso $\eta_{\text{eff}}$.

<!--en:4b82e2b8-->
- **Regla de ajuste:** Al introducir momentum con $\beta = 0.9$ en un entrenamiento limitado por el ruido, multiplicar $\eta$ por $1 - \beta = 0.1$.

<!--en:f346caa3-->
::: {.slide title="Aceleración óptima en funciones cuadráticas: de O(κ) a O(√κ)"}

<!--en:b8b673ae-->
[Ley de aceleración de Polyak]{.kicker}

<!--en:e23f921f-->
- **Ajuste óptimo de Polyak (1964):**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$

<!--en:f4d030ad-->
- **De $O(\kappa)$ a $O(\sqrt{\kappa})$ pasos:** El factor de contracción baja de $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$ (descenso de gradiente sin momentum) a **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$** ($37\times$ menos pasos con $\kappa = 1{,}400$).

<!--en:6a7365e2-->
- **¿Por qué $\sqrt{\beta}$?** Para $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$, las raíces características $z_1, z_2$ son complejas conjugadas o coinciden en una raíz real. En ambos casos se cumple $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$.

<!--en:235f7ca8-->
::: {.slide title="Recurrencia de segundo orden y módulo √β de las raíces complejas"}

<!--en:8a09bacf-->
[Por qué el factor de contracción es √β]{.kicker}

<!--en:b5780800-->
¿Por qué la envolvente de *todos* los modos propios intermedios decrece con el mismo factor $\sqrt{\beta^\star}$ por paso, cualquiera que sea su curvatura $\lambda$?

<!--en:72a44218-->
- En la dirección de un vector propio asociado a la curvatura $\lambda$ ($g_t = \lambda x_t$), al sustituir $\eta v_{t-1} = x_{t-1} - x_t$ en $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$ se obtiene la recurrencia lineal de segundo orden:
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$

<!--en:ca33077d-->
- **Polinomio característico:** Al buscar una solución de la forma $x_t = z^t$, se obtiene $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$. Por la fórmula de Vieta para el producto de las raíces, **$z_1 z_2 = \beta$**.

<!--en:28a82da9-->
- **Raíces conjugadas y caso límite:** Cuando $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$ (para $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$), las raíces $z_1, z_2 = z_1^*$ son complejas conjugadas si el discriminante es negativo y coinciden en una raíz real si es cero. En ambos casos tienen el mismo módulo:
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$

<!--en:e212d813-->
::: {.slide title="Modos sobreamortiguados, críticamente amortiguados y subamortiguados"}

<!--en:688a5219-->
[Geometría del amortiguamiento crítico]{.kicker}

<!--en:17ef1ef4-->
- **Tres regímenes de amortiguamiento para un modo de curvatura $\lambda$:**
  - **Sobreamortiguado ($\beta < \beta_{\text{c}}$):** Hay dos raíces reales distintas. La de mayor módulo determina el lento decaimiento del modo. Con raíces positivas, el decaimiento no presenta oscilaciones.
  - **Críticamente amortiguado ($\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$):** Las raíces coinciden. En la rama positiva, $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$. El modo alcanza su contracción asintótica más rápida.
  - **Subamortiguado ($\beta > \beta_{\text{c}}$):** Las raíces complejas dan lugar a oscilaciones cuya envolvente decrece con un factor $\sqrt{\beta}$ por paso.

<!--en:b6822252-->
- **El ajuste óptimo de Polyak $(\eta^\star, \beta^\star)$** iguala los umbrales de amortiguamiento crítico de $\lambda_{\min}$ y $\lambda_{\max}$: $(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$.

<!--en:6cf99f82-->
::: {.slide title="Verificación cuantitativa en el valle con κ = 20"}

<!--en:adf60e20-->
[40 pasos frente a 139 pasos]{.kicker}

<!--en:64d83061-->
- En el valle del ejemplo ($\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$):
  - El ajuste óptimo da $\eta^\star \approx 0.668$ y $\beta^\star \approx 0.403$.
  - El factor de contracción por paso baja de $0.905$ (descenso de gradiente sin momentum) a $\sqrt{\beta^\star} \approx 0.635$.
  - Para alcanzar un error relativo de $10^{-6}$ se necesitan **$3.5\times$** menos pasos: se pasa de **$139$ pasos a $40$ pasos**.

<!--en:72f9cc3a-->
::: {.slide title="Oscilaciones subamortiguadas cuando β supera el umbral de amortiguamiento crítico"}

<!--en:6c368af7-->
[Riesgo de sobrepasar el mínimo]{.kicker}

<!--en:287e88b7-->
- ¿Qué ocurre si se fija $\beta = 0.8$ con $\eta = 0.3$, de modo que el coeficiente de momentum queda muy por encima de los umbrales de amortiguamiento crítico de ambas coordenadas ($\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$)?

<!--en:aec81681-->
- Ambas coordenadas están de lleno en el régimen subamortiguado, con raíces complejas de módulo $\sqrt{0.8} \approx 0.894$. La convergencia es apenas más rápida que con el descenso de gradiente sin momentum, cuyo factor de contracción es $0.905$.

<!--en:09ac7d43-->
- La velocidad conserva el impulso de $\tau = \frac{1}{1-0.8} = 5$ pasos de descenso. Por eso, el iterado sobrepasa el origen y oscila a su alrededor en ambos ejes.

<!--en:8ff6b868-->
::: {.slide title="Dos regímenes con datos reales: curvatura frente a ruido"}

<!--en:eb9c79b3-->
[Prueba empírica en Fashion-MNIST]{.kicker}

<!--en:5c602bb3-->
La teoría predice dos resultados distintos al comparar $\beta = 0$ y $\beta = 0.9$ en Fashion-MNIST:

<!--en:7e278928-->
- **1. Régimen limitado por la curvatura (regresión softmax con lote completo, $b = 60{,}000$):** Gradientes exactos y matriz de covarianza de las intensidades de los píxeles mal condicionada. Al añadir momentum con $\beta = 0.9$, el tamaño de paso efectivo óptimo aumenta por un factor de $32\times$ ($\eta_{\text{eff}}: 0.125 \to 4.0$). El número de pasos hasta la pérdida objetivo de $0.5$ se reduce por un factor de **$6.25\times$** ($625 \to 100$ pasos).

<!--en:19986031-->
- **2. Régimen limitado por el ruido (`FashionCNN`, lote pequeño de tamaño $b = 32$):** La tasa de aprendizaje óptima $\eta$ se reduce por un factor de $\sim 10\times$ ($0.2 \to 0.02$) para mantener el tamaño de paso efectivo $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$. Ambas configuraciones terminan con pérdidas comparables y en un número similar de pasos.

<!--en:ead647db-->
::: {.slide title="Gradiente acelerado de Nesterov: corrección en el punto anticipado"}

<!--en:f3f0260d-->
[Amortiguamiento anticipado]{.kicker}

<!--en:8081036d-->
- ¿Por qué el momentum de bola pesada sobrepasó el mínimo en el régimen subamortiguado? Porque evaluó $\nabla f(\mathbf{x}_t)$ en la posición actual en vez de hacerlo en la posición prevista tras el paso de momentum $-\eta\beta\mathbf{v}_{t-1}$.

<!--en:8ada0986-->
- El **momentum de Nesterov (1983)** evalúa el gradiente en el **punto anticipado** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$:
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$

<!--en:3036a06c-->
- La evaluación anticipada del gradiente tiene en cuenta la curvatura y reduce la velocidad *antes* de que la trayectoria sobrepase el mínimo. Con la secuencia $\beta_t = (t-1)/(t+2)$, el método alcanza la tasa de convergencia óptima $O(1/t^2)$ para funciones convexas suaves en general.

<!--en:3af6bc90-->
::: {.slide title="Supresión de las oscilaciones subamortiguadas mediante la anticipación de Nesterov"}

<!--en:3f8bb317-->
[Momentum de bola pesada frente al de Nesterov]{.kicker}

<!--en:d454abae-->
- Al aplicar el momentum de Nesterov en el valle con los mismos hiperparámetros del régimen subamortiguado ($\eta = 0.3, \beta = 0.8$), el amortiguamiento anticipado se aprecia de inmediato:
  - En la dirección de mayor curvatura, $x_2$ cumple $|x_2| < 10^{-4}$ en un máximo de $20$ pasos. Con el momentum de bola pesada, su valor es $-0.25$.
  - La distancia que se recorre más allá del mínimo a lo largo de $x_1$ se reduce casi a la mitad.

<!--en:48251e3d-->
- En la práctica, $\beta = 0.9$ es el valor predeterminado habitual tanto para el momentum de bola pesada como para el de Nesterov. La tasa de aprendizaje se ajusta mediante el tamaño de paso efectivo $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$.

<!--en:60ba1718-->
::: {.slide title="Repaso de conceptos: tamaño de paso efectivo, escalas temporales y √κ"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:5cce3512-->
Calcular el resultado numérico para cada caso de momentum:

<!--en:44281f24-->
1. **Ajuste de $\eta$ al cambiar $\beta$:** En una ejecución, el SGD con minilotes da buenos resultados con $\eta = 0.02$ y $\beta = 0.9$. Si se aumenta el momentum a $\beta = 0.98$, ¿qué tasa de aprendizaje $\eta$ conserva el tamaño de paso efectivo $\eta_{\text{eff}}$ y la bola de ruido estacionaria? ¿Cómo cambia la ventana de memoria $\tau$?

<!--en:0e4a1be0-->
2. **Aceleración de orden $\sqrt{\kappa}$:** Para una función cuadrática con número de condición $\kappa = 10{,}000$, ¿cuál es el coeficiente de momentum óptimo $\beta^\star$? Para reducir el error a $10^{-2}$ de su valor inicial, ¿por qué factor disminuye el número de pasos con el momentum óptimo respecto al descenso de gradiente sin momentum con su tasa de aprendizaje óptima?

<!--en:9b831269-->
3. **Cambio de régimen según el tamaño del lote:** ¿Por qué al introducir momentum con $\beta = 0.9$ el número de pasos se redujo por un factor de $6\times$ en la regresión softmax con lote completo ($b = 60{,}000$), pero no en `FashionCNN` con $b = 32$?

<!--en:a5a47016-->
::: {.slide title="Repaso de conceptos: tamaño de paso efectivo, escalas temporales y √κ (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:50b29342-->
1. Con $\beta = 0.9$, el tamaño de paso efectivo es $\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$ y la ventana de memoria abarca $\tau = 10$ pasos. Con $\beta = 0.98$ ($1 - \beta = 0.02$), mantener $\eta_{\text{eff}} = 0.2$ requiere **$\eta = 0.2 \times 0.02 = 0.004$** (una reducción por un factor de $5\times$). La ventana de memoria **se amplía por un factor de $5\times$ ($10 \to 50$ pasos)**.

<!--en:b4b6c3b9-->
2. Como $\sqrt{\kappa} = 100$, el coeficiente óptimo es **$\beta^\star = (99/101)^2 \approx 0.9608$**. El número de pasos necesarios se reduce por un factor de **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$** ($\approx 230$ pasos frente a $23{,}000$ pasos).

<!--en:0dedd414-->
3. Con $b = 32$, el entrenamiento está **limitado por el ruido** ($b \ll b_{\text{crit}}$), por lo que la bola de ruido limita $\eta_{\text{eff}}$. Con el lote completo ($b = 60{,}000$), el ruido del gradiente es cero y el entrenamiento está **limitado por la curvatura**. Así, el momentum permite usar un tamaño de paso efectivo $32\times$ mayor que el valor de $\eta_{\text{eff}}$ sin momentum.

<!--en:5126529b-->
::: {.slide title="Resumen: momentum de bola pesada y momentum de Nesterov"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0382e49d-->
| Concepto o regla | Expresión matemática | Propiedad clave | Pauta práctica |

<!--en:90440225-->
| **Velocidad en el momentum de bola pesada** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | Desarrollo de la recurrencia en la suma $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | Valor predeterminado $\beta = 0.9$ y 1 búfer de estado adicional por parámetro |

<!--en:71cf2ec9-->
| **Tamaño de paso efectivo y ventana de memoria** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | Reduce el tamaño de los pasos de signo alternante a $\frac{\eta}{1+\beta}$. El límite de estabilidad es $\eta\lambda < 2(1+\beta)$ | Mantener $\eta \propto (1-\beta)$ al cambiar $\beta$ en presencia de ruido |

<!--en:ce449060-->
| **Amortiguamiento crítico y $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | Para $\beta \ge \beta_{\text{c}}$, las raíces tienen módulo $|z| = \sqrt{\beta}$ | En el régimen limitado por la curvatura, el número de pasos pasa de $O(\kappa)$ a $O(\sqrt{\kappa})$ |

<!--en:fc134325-->
| **Anticipación de Nesterov** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | Evalúa el gradiente en la posición prevista $\tilde{\mathbf{x}}_t$ | Suprime las oscilaciones subamortiguadas y sirve de base para Muon (§{sec_muon}) |
