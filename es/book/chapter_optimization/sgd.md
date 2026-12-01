<!--en:8fd1c5f0-->
# Descenso de gradiente estocástico y con minilotes

<!--en:f655d9b5-->
En la :numref:`sec_gd` usamos el gradiente exacto de la función objetivo en cada actualización de parámetros. Esto exige evaluar la pérdida en todo el conjunto de entrenamiento en cada paso. En aprendizaje profundo, el descenso de gradiente con lote completo (en inglés, full-batch gradient descent) tiene un costo computacional prohibitivo. Entrenar ResNet-50 con los $1.28$ millones de imágenes de ImageNet durante $90$ épocas con minilotes (en inglés, minibatch) de $256$ imágenes requiere $450{,}000$ actualizaciones :cite:`Goyal.Dollar.Girshick.ea.2017`. En cambio, dar $450{,}000$ pasos con lote completo exigiría recorrer todo el conjunto de datos $450{,}000$ veces, con un costo computacional $5{,}000$ veces mayor.

<!--en:446ef162-->
Como alternativa, el **descenso de gradiente estocástico** (en inglés, stochastic gradient descent, SGD) estima el gradiente a partir de un solo ejemplo elegido al azar o de un pequeño **minilote** de $b$ ejemplos (véase la :numref:`subsec_linear-regression-minibatch-sgd`). La estimación es insesgada y su varianza disminuye en proporción a $1/b$. Sin embargo, el ruido de muestreo cambia de manera fundamental la fase final de la optimización. Con una tasa de aprendizaje (en inglés, learning rate) constante $\eta$, los iterados fluctúan dentro de una **bola de ruido** (en inglés, noise ball) estacionaria sin converger a un punto en el que la función alcance su mínimo.

<!--en:a96a3133-->
En esta sección combinamos el ruido del gradiente (en inglés, gradient noise) con una curvatura que varía según la dirección. A partir del valle bidimensional de la :numref:`sec_optimization-intro`, deducimos la varianza estacionaria del SGD con tamaño de paso constante en cada dirección de curvatura. Comprobamos la predicción del exceso de pérdida (en inglés, excess loss) con un conjunto de datos reales para regresión. También examinamos cómo influyen el muestreo sin reemplazo y el paralelismo del hardware en la elección de los minilotes. Los resultados explican por qué conviene reducir la tasa de aprendizaje a lo largo del entrenamiento (:numref:`sec_scheduler`) y usar momentum (:numref:`sec_momentum`).

<!--en:726e1d90-->
## Descenso de gradiente estocástico

<!--en:09ceefe5-->
### Gradientes muestreados y dinámica en el valle

<!--en:70986b6a-->
Para un riesgo empírico $f(\mathbf{x}) = \frac{1}{n} \sum_{i=1}^n f_i(\mathbf{x})$ sobre $n$ ejemplos de entrenamiento, el gradiente exacto es la media de los gradientes de los ejemplos individuales:

<!--en:8670e650-->
En cada paso, el SGD con un solo ejemplo elige al azar un índice $i \in \{1, \ldots, n\}$ con probabilidad uniforme y aplica la actualización

<!--en:6acd284e-->
Como $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$, podemos descomponer el gradiente estocástico como $\nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x}) + \boldsymbol{\xi}$, donde el ruido del gradiente $\boldsymbol{\xi}$ tiene media cero.

<!--en:baf9cd19-->
Para ver cómo interactúa $\boldsymbol{\xi}$ con la curvatura, definimos primero `sgd_2d`. Esta función añade ruido gaussiano de media cero y varianza unitaria a ambas coordenadas del gradiente, de forma independiente en cada una:

<!--en:48ddbe2b-->
A continuación, ejecutamos $300$ pasos de `sgd_2d` en el valle $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ (:numref:`sec_optimization-intro`), con $\eta = 0.1$ y con punto de partida en $(-5, -2)$:

<!--en:445a78a4-->
Durante los primeros $\sim 100$ pasos, predomina el gradiente determinista y los iterados se acercan al origen. Cerca del origen, la norma $\|\nabla f(\mathbf{x})\|$ disminuye mientras la amplitud del ruido permanece constante. Por eso, los iterados fluctúan dentro de una nube alargada en la dirección del eje de menor curvatura $x_1$.

<!--en:1f96e2a1-->
### La bola de ruido

<!--en:53bc1bf4-->
Podemos calcular analíticamente las dimensiones de esta nube. Consideremos la dirección de un vector propio con curvatura $\lambda > 0$ y un ruido del gradiente $\xi_t$ independiente entre pasos, con media cero y varianza $\sigma^2$. En esa dirección, cada paso del SGD actualiza la coordenada según

<!--en:270b04d1-->
Elevamos ambos miembros al cuadrado y tomamos esperanzas. Como $\mathbb{E}[x_t \xi_t] = 0$, obtenemos la relación de recurrencia del segundo momento

<!--en:1bbcbfde-->
Para cualquier tamaño de paso estable $0 < \eta < 2/\lambda$, la media $\mathbb{E}[x_t]$ tiende a cero y el segundo momento converge a la varianza estacionaria. En ese régimen, la contracción determinista compensa la inyección de ruido. Al resolver la ecuación de equilibrio $\mathbb{E}[x_\infty^2] = (1 - \eta\lambda)^2 \mathbb{E}[x_\infty^2] + \eta^2 \sigma^2$, obtenemos:

<!--en:c8f86ee2-->
La :eqref:`eq_sgd-noise-ball` caracteriza la **bola de ruido** (en la :numref:`subsec_mdl-stochastic-gradients` deducimos la trayectoria completa en tiempo finito):

<!--en:d5b94bb6-->
1. **Se conserva el límite de estabilidad:** Cuando $\eta \to 2/\lambda$, el denominador tiende a cero, $(2 - \eta\lambda) \to 0$, y la varianza diverge.

<!--en:130b7049-->
2. **Dependencia inversa de la curvatura:** Para pasos pequeños, la varianza estacionaria es aproximadamente inversamente proporcional a la curvatura $\lambda$. En el valle, con $\eta = 0.1$ y $\sigma^2 = 1$, la varianza estacionaria es $0.1 / (0.2 \times 1.98) \approx 0.2525$ en la dirección de menor curvatura $x_1$ ($\text{std} \approx 0.50$) y $0.1 / (4 \times 1.6) \approx 0.0156$ en la de mayor curvatura $x_2$ ($\text{std} \approx 0.125$). En las direcciones más planas, la convergencia es más lenta durante la fase transitoria y las fluctuaciones son mayores en régimen estacionario.

<!--en:fc91a634-->
3. **Dependencia lineal del tamaño de paso:** Cuando $\eta\lambda \ll 1$, reducir a la mitad la tasa de aprendizaje $\eta$ reduce aproximadamente a la mitad la varianza estacionaria en cada dirección. Lo comprobamos al simular $10{,}000$ trayectorias independientes:

<!--en:0affc5da-->
### Tasas de aprendizaje decrecientes

<!--en:0ee29bdd-->
El SGD con tamaño de paso constante presenta un compromiso fundamental. Una tasa de aprendizaje $\eta$ menor estrecha la bola de ruido (para pasos pequeños, su varianza es $\propto \eta$), pero ralentiza la convergencia inicial porque disminuye la tasa de contracción por paso $\eta\lambda$. Para llevar a cero el nivel de ruido estacionario, hay que reducir la tasa de aprendizaje $\eta_t$ con el tiempo. :citet:`Robbins.Monro.1951` demostraron que, para funciones objetivo suaves y fuertemente convexas con varianza del gradiente acotada, el SGD converge al minimizador exacto si los tamaños de paso satisfacen

<!--en:8f847d8f-->
La primera condición garantiza un presupuesto de recorrido infinito, es decir, que la suma de los tamaños de paso diverja. Así, el iterado puede alcanzar el óptimo desde cualquier inicialización. La segunda garantiza que la varianza acumulada del ruido introducido, $\propto \sum_t \eta_t^2$, se mantenga finita. Los programas de decaimiento polinómico, como $\eta_t = c / (t + t_0)$ con $c > 1/(2\lambda_{\min})$, satisfacen ambas condiciones y reducen el error cuadrático esperado a un ritmo de $\mathbb{E}[\|\mathbf{x}_t - \mathbf{x}^\star\|^2] = O(1/t)$ (véanse la :numref:`subsec_mdl-step-size-decay` y el ejercicio :exref:`ex_sgd-one-over-t`). En la práctica del aprendizaje profundo, con un presupuesto fijo de $T$ pasos de entrenamiento, se sustituyen los programas asintóticos de tipo $1/t$ por programas de decaimiento cosenoidal o lineal, o por programas con calentamiento, meseta y decaimiento (:numref:`sec_scheduler`).

<!--en:a300530f-->
## Minilotes

<!--en:1232eb14-->
### Varianza del gradiente y tamaño del lote

<!--en:d3b8bee2-->
En lugar de usar un solo ejemplo, el SGD con minilotes promedia los gradientes de un subconjunto aleatorio $\mathcal{B}_t$ de $b$ ejemplos:

<!--en:179c1b29-->
Sea $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ la matriz de covarianza del gradiente por ejemplo. Su traza $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$ es la varianza total del gradiente por ejemplo. Si extraemos $b$ ejemplos de forma independiente y con reemplazo, al promediar sus gradientes se divide la covarianza por $b$:

<!--en:cddb18dc-->
Al hacer la sustitución $\sigma^2 \leftarrow \sigma^2 / b$ en la :eqref:`eq_sgd-noise-ball`, obtenemos la varianza estacionaria del SGD con minilotes en la dirección de curvatura $\lambda$:

<!--en:7feea5a7-->
En el régimen de pasos pequeños, $\eta\lambda \ll 1$, la bola de ruido estacionaria depende, en esta aproximación, de la tasa de aprendizaje y del tamaño del lote solo a través de su cociente **$\eta / b$**. Duplicar el tamaño del lote $b$ tiene el mismo efecto sobre el nivel de ruido estacionario que reducir a la mitad la tasa de aprendizaje $\eta$.

<!--en:480d07a3-->
### El exceso de pérdida en datos reales

<!--en:b3dd1a58-->
¿Cuánto elevan las fluctuaciones dentro de la bola de ruido la pérdida de entrenamiento por encima de su mínimo $f(\mathbf{x}^\star)$? Consideremos el $k$-ésimo vector propio de la hessiana $\mathbf{H}$, con valor propio $\lambda_k$ y varianza del gradiente por ejemplo $\sigma_k^2$. En esa dirección, un desplazamiento en régimen estacionario con varianza $v_k \approx \frac{\eta \sigma_k^2}{2 \lambda_k b}$ aporta $\frac{1}{2}\lambda_k v_k$ a la pérdida cuadrática esperada:

<!--en:6c3053f2-->
La curvatura $\lambda_k$ se cancela. En las direcciones más planas, las fluctuaciones tienen mayor varianza ($\propto 1/\lambda_k$), pero un desplazamiento unitario en una de esas direcciones aumenta menos la pérdida ($\propto \lambda_k$). Al sumar las contribuciones de los $d$ vectores propios ortogonales ($\sum_{k=1}^d \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$), obtenemos el **exceso de pérdida** en régimen estacionario:

<!--en:9671d8be-->
Ponemos a prueba la :eqref:`eq_sgd-excess-loss` con el conjunto de datos de regresión de la NASA sobre el ruido propio de los perfiles aerodinámicos ($n = 1{,}500$ mediciones en túnel de viento, cada una con $5$ características estandarizadas y $1$ valor objetivo estandarizado de presión sonora):

<!--en:ff97bc25-->
En la regresión lineal con pérdida cuadrática, representamos el sesgo mediante el peso que ocupa la posición $6$, asociado a una característica constante. Calculamos la hessiana exacta $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ y obtenemos el minimizador $\mathbf{w}^\star$ en forma cerrada. Calculamos también la curvatura máxima $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$ y la varianza del gradiente por ejemplo $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$:

<!--en:db43ec2e-->
Para comparar el exceso de pérdida empírico con esta predicción, `sgd_runs` simula de forma vectorizada `num_runs=400` trayectorias de SGD con minilotes y muestreo de ejemplos con reemplazo. La función `excess_loss` calcula $\frac{1}{2}(\mathbf{w} - \mathbf{w}^\star)^\top \mathbf{H} (\mathbf{w} - \mathbf{w}^\star)$:

<!--en:e0c003da-->
Partimos de $\mathbf{w}^\star$ con un tamaño del lote de $b = 10$. Promediamos los valores de `excess_loss` durante la tercera época ($150$ pasos) para cada tasa de aprendizaje $\eta \in \{0.05, 0.025\}$ y comparamos cada media con $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$:

<!--en:836db8ca-->
Con $b = 10$, los excesos de pérdida medidos (aproximadamente $0.004$ para $\eta = 0.05$ y $0.002$ para $\eta = 0.025$) concuerdan estrechamente con la predicción $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$. Consideremos ahora el **régimen de interpolación**. El modelo tiene capacidad suficiente para ajustarse exactamente a cada ejemplo de entrenamiento, de modo que $\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$. En ese límite, $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ y la bola de ruido desaparece a medida que el iterado se acerca a $\mathbf{x}^\star$. El SGD con tamaño de paso constante converge geométricamente al minimizador exacto. Los clasificadores sobreparametrizados se acercan a este régimen de interpolación cuando se entrenan durante muchas épocas. En cambio, los modelos de lenguaje de gran tamaño que se entrenan con una sola pasada por corpus enormes permanecen en el régimen limitado por el ruido, donde $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$.

<!--en:197bb3a8-->
### Muestreo sin reemplazo

<!--en:48966da6-->
En la práctica, los cargadores de datos (en inglés, data loaders) no extraen minilotes de forma independiente y con reemplazo. Al inicio de cada época, reordenan al azar los ejemplos del conjunto de datos y los dividen en minilotes disjuntos de tamaño $b$. Al extraer $b$ ejemplos distintos sin reemplazo de una población finita de tamaño $n$, los errores de los gradientes por ejemplo presentan una correlación negativa, ya que $\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$. Por tanto, la varianza del gradiente de minilote de la :eqref:`eq_sgd-variance` se multiplica por el factor de corrección por población finita (ejercicio :exref:`ex_sgd-finite-population`):

<!--en:d40c0ffd-->
Cuando $b \ll n$ ($10$ de $1{,}500$), este factor es casi igual a uno ($0.994$). Cuando $b = n$, la varianza es cero, como corresponde al descenso de gradiente con lote completo. Además, la reordenación aleatoria en cada época hace que los errores de los gradientes de minilote se cancelen a primer orden a lo largo de los $n/b$ pasos de la época. Con tasas de aprendizaje pequeñas, esto produce un error estacionario menor que el del muestreo con reemplazo :cite:`Mishchenko.Khaled.Richtarik.2020`.

<!--en:beedd71c-->
### Tamaño del lote y throughput del hardware

<!--en:9ac2de5a-->
Cuando $\eta\lambda \ll 1$ y mantenemos constante $\eta / b$, un solo paso con un minilote de tamaño $b$ y una tasa de aprendizaje $\eta$ multiplica el error esperado por $(1 - \eta\lambda)$. La bola de ruido es aproximadamente la misma que con $b$ pasos de un solo ejemplo a una tasa de aprendizaje $\eta / b$, y los factores de contracción son parecidos, ya que $(1 - \eta\lambda / b)^b \approx 1 - \eta\lambda$. Si solo contamos las evaluaciones del gradiente por ejemplo, aumentar $b$ dentro de este régimen lineal no acelera ni retrasa el aprendizaje.

<!--en:d3283d1c-->
Los minilotes son esenciales porque **reparten los costos fijos de ejecución entre los ejemplos**. En cada actualización de parámetros, el despacho de operaciones desde Python y el lanzamiento de kernels tienen un costo adicional fijo, independiente de $b$. Los procesadores vectoriales (CPU y GPU) evalúan $b$ ejemplos en paralelo y solo leen una vez de la memoria los pesos del modelo (véase el :numref:`chap_performance`). Para medir tanto el tiempo transcurrido por época como la pérdida en función del número de ejemplos procesados, usamos el conjunto de datos de perfiles aerodinámicos. La función `train_sgd` aplica SGD con minilotes al modelo de regresión lineal a partir de $\mathbf{w} = \mathbf{0}$ y devuelve la pérdida en todo el conjunto de datos después de cada actualización, junto con el tiempo en segundos por época:

<!--en:6ab9e743-->
Ejecutamos ahora `train_sgd` para $b \in \{1, 10, 100\}$ con el cociente fijo $\eta / b = 0.005$. También ejecutamos el descenso de gradiente con lote completo ($b = 1{,}500$ con $\eta = 0.9 < 2/L \approx 0.95$):

<!--en:70bea9ba-->
Para comparar la eficiencia muestral de los cuatro tamaños de lote, representamos en un mismo gráfico la pérdida de entrenamiento en función del número total de ejemplos procesados ($b \times \text{updates}$):

<!--en:3d53bde8-->
El tiempo transcurrido en una actualización con $b = 100$ ejemplos es aproximadamente el mismo que con $b = 1$. Así, con $b = 100$ se completa cada época casi $50\text{--}100\times$ más rápido, y la curva de pérdida en función del número de ejemplos procesados es casi idéntica. Veamos también dónde deja de funcionar el escalado lineal $\eta \propto b$. Al mantener fijo $\eta / b = 0.005$, la tasa de aprendizaje para $b = 100$ alcanza $\eta = 0.5$. En ese punto, $\eta L = 0.5 \times 2.10 = 1.05$ ya no es pequeño respecto a $2$, por lo que aumenta el factor $(2 - \eta\lambda)^{-1}$ de la :eqref:`eq_sgd-noise-ball`. Cualquier tamaño de lote superior a $b \approx 190$ viola el límite de estabilidad $\eta < 2/L \approx 0.95$. En la :numref:`sec_batch_size` analizamos cómo cambia la eficiencia al aumentar el tamaño del lote y cómo se determina el tamaño crítico del lote.

<!--en:30ac03ff-->
## Resumen

<!--en:73a77c60-->
El SGD con minilotes estima el gradiente a partir de $b$ ejemplos. Así reduce la varianza debida al muestreo a $\operatorname{tr}(\boldsymbol{\Sigma})/b$ (multiplicada por $(n-b)/(n-1)$ si se muestrea sin reemplazo). Los costos de despacho de operaciones y de ancho de banda de memoria de cada paso se reparten entre los ejemplos del minilote. Con una tasa de aprendizaje constante $\eta$, los iterados acaban fluctuando alrededor del óptimo en una **bola de ruido** estacionaria. En una dirección de curvatura $\lambda$, la varianza de la coordenada es $\frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$. Las fluctuaciones son más amplias en las direcciones más planas. Al sumar las contribuciones de todos los modos a la pérdida cuadrática, se cancela el factor $\lambda$. El **exceso de pérdida** esperado en régimen estacionario es $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$. En esta aproximación, el exceso se anula si y solo si se anulan los gradientes de todos los ejemplos de entrenamiento en el óptimo. Esto ocurre, en particular, cuando el modelo interpola todos los ejemplos. Cuando $\eta L \ll 1$, tanto el avance por ejemplo durante la fase transitoria como la pérdida mínima debida al ruido en régimen estacionario dependen de $\eta$ y de $b$ solo a través del cociente $\eta/b$. Al aumentar $b$ con $\eta \propto b$, la tasa se acerca al límite de estabilidad determinista que impone la curvatura, $\eta < 2/L$, y la aproximación de pasos pequeños deja de ser válida.

<!--en:2294243a-->
## Ejercicios

<!--en:62bf73a2-->
1. **El ruido como conjunto de datos aleatorio.** Demuestre que aplicar `sgd_2d` a $f(\mathbf{x}) = 0.1 x_1^2 + 2x_2^2$ con ruido gaussiano de varianza unitaria en el gradiente equivale a aplicar SGD con un ejemplo por paso a $f(\mathbf{x}, \mathbf{w}) = 0.1 (x_1 - w_1)^2 + 2 (x_2 - w_2)^2$ con $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$. Determine la matriz de covarianza $\mathbf{C}$.
   :exlabel:`ex_sgd-noise-dataset`

<!--en:7a1d1555-->
1. [code] **La constante de un programa de decaimiento $1/t$.** ● Considere una función cuadrática unidimensional de curvatura $\lambda$, con ruido del gradiente de varianza $\sigma^2$ y tasa de aprendizaje $\eta_t = c / (t + t_0)$.
   :exlabel:`ex_sgd-one-over-t`
    1. Escriba la relación de recurrencia exacta para $e_t = \mathbb{E}[x_t^2]$ y sustituya en ella la forma asintótica propuesta $e_t \approx A/t$ para demostrar que $A = c^2 \sigma^2 / (2 c \lambda - 1)$ siempre que $c > 1/(2\lambda)$. ¿Qué valor de $c$ minimiza $A$?
    1. Itere la recurrencia determinista de $e_t$ para $\lambda = 0.2, \sigma = 1$ a partir de $e_0 = 25$, con $t_0 = 20$ y $c \in \{1, 2.5, 5, 10\}$, hasta $t = 10^6$. Represente $t\,e_t$ en función de $t$ con ambos ejes en escala logarítmica. Explique por qué ningún valor de $c$ es óptimo a la vez para $\lambda_1 = 0.2$ y $\lambda_2 = 4$.

<!--en:f290484c-->
1. [code] **El factor de corrección por población finita y la reordenación aleatoria en cada época.**
    1. Sea $\mathbf{e}_i = \nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})$. A partir de $\sum_{i=1}^n \mathbf{e}_i = \mathbf{0}$, demuestre que $\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\operatorname{tr}\boldsymbol{\Sigma}/(n - 1)$ y deduzca la :eqref:`eq_sgd-finite-population`. Compruebe la fórmula empíricamente con los gradientes por ejemplo `G` del conjunto de datos de perfiles aerodinámicos para minilotes de tamaño $b \in \{10, 100, 500, 1000\}$ obtenidos mediante muestreo con y sin reemplazo.
       :exlabel:`ex_sgd-finite-population`
    1. Extraiga $n = 100$ vectores $\mathbf{w}_i$ de la distribución del ejercicio :exref:`ex_sgd-noise-dataset`. Compare, a lo largo de 20 épocas, las trayectorias del SGD con muestreo con reemplazo y las del SGD con reordenación aleatoria en cada época para $\eta \in \{0.1, 0.01\}$.
       :exlabel:`ex_sgd-reshuffling`

<!--en:2ed4333a-->
1. [code] **Varianza del gradiente durante el entrenamiento.** ●
   :exlabel:`ex_sgd-variance-training`
    1. Para el modelo lineal de los datos de perfiles aerodinámicos, compare los valores de $\operatorname{tr}\boldsymbol{\Sigma}$ en $\mathbf{w} = \mathbf{0}$ y en $\mathbf{w} = \mathbf{w}^\star$.
    1. Entrene un MLP de dos capas con activación ReLU ($64$ unidades ocultas) con los datos de perfiles aerodinámicos durante $10$ épocas ($b = 10, \eta = 0.05$). Compare los valores de $\operatorname{tr}\boldsymbol{\Sigma}$ en la inicialización y después del entrenamiento, con un desglose por grupo de parámetros (`W1`, `b1`, `W2`, `b2`).

<!--en:9477e62a-->
1. [code] **Tamaño del lote y escalado de la tasa de aprendizaje.** ● En el modelo de regresión lineal para los datos de perfiles aerodinámicos, fije $\eta = 0.05$ para $b = 10$ y pruebe los tamaños $b \in \{1, 10, 100, 1500\}$ tanto con escalado lineal ($\eta \propto b$) como con escalado por raíz cuadrada ($\eta \propto \sqrt{b}$). Use $L = 2.10$ para explicar qué configuraciones divergen. Calcule el exceso de pérdida en régimen estacionario que predice el modelo con ruido aditivo. Para ello, sume las contribuciones de los $6$ vectores propios de `H` con la expresión exacta de la :eqref:`eq_sgd-noise-ball`. Explique así por qué el exceso de pérdida estacionario es ligeramente mayor con $b = 100, \eta = 0.5$ que con $b = 10, \eta = 0.05$.
   :exlabel:`ex_sgd-batch-lr`

<!--en:4f71e3ad-->
[Discusiones](https://d2l.discourse.group/t/497)

<!--en:57b439c6-->
[Discusiones](https://d2l.discourse.group/t/1067)

<!--en:b0d9b1a2-->
Descenso de gradiente estocástico y con minilotes<br>**gradientes muestreados · bola de ruido estacionaria · decaimiento de Robbins-Monro · varianza del gradiente de minilote · exceso de pérdida · throughput del hardware**

<!--en:f7d80d4e-->
::: {.slide title="Por qué el costo del descenso de gradiente con lote completo es prohibitivo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ecfa25ed-->
- **Costo prohibitivo del lote completo:** Evaluar $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$ en ImageNet ($n = 1.28\text{M}$) durante $450{,}000$ actualizaciones exigiría $450{,}000$ pasadas completas por el conjunto de datos ($5{,}000\times$ más cálculo que entrenar durante $90$ épocas con $b = 256$).

<!--en:62baf0b6-->
- **Eficiencia del minilote ($b = 256$):** Se estima la dirección de descenso con solo $1/5{,}000$ del costo por paso del lote completo.

<!--en:bb8d9199-->
- **El compromiso fundamental:** Muestrear $b \ll n$ ejemplos introduce **ruido del gradiente**. Con una tasa de aprendizaje constante, este ruido confina los iterados a una bola de ruido estacionaria.

<!--en:4d9a9224-->
::: {.slide title="Gradientes muestreados insesgados y descomposición en señal y ruido"}

<!--en:46ec1b9c-->
[Gradientes estocásticos]{.kicker}

<!--en:b20edfdf-->
- **Estimador insesgado:** Al elegir el índice según $i \sim \text{Uniform}\{1, \ldots, n\}$, se obtiene $\mathbb{E}_i[\nabla f_i(\mathbf{x})] = \nabla f(\mathbf{x})$.

<!--en:4961d2a9-->
- **Descomposición en señal y ruido:**
  $$\nabla f_i(\mathbf{x}_t) = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathbf{x}_t] = \mathbf{0}$$

<!--en:36725e0a-->
- **Ruido persistente en $\mathbf{x}^\star$:** Incluso cuando $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, hay gradientes individuales $\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$ si los ejemplos discrepan. Con una tasa de aprendizaje constante, estos gradientes apartan repetidamente a los iterados de $\mathbf{x}^\star$.

<!--en:9e8359a3-->
::: {.slide title="SGD en el valle: descenso transitorio hasta una nube de ruido"}

<!--en:b6f5ea38-->
[Simulación en el valle]{.kicker}

<!--en:d2043201-->
- Al añadir ruido gaussiano independiente de varianza unitaria $\xi_1, \xi_2 \sim \mathcal{N}(0, 1)$ a las componentes del gradiente del valle $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4.0$), con $\eta = 0.1$ durante $300$ pasos, se distinguen dos fases:
  1. **Fase transitoria (pasos 1-100):** La magnitud del gradiente determinista $\|\nabla f(\mathbf{x})\|$ domina sobre el ruido $\boldsymbol{\xi}$ y la trayectoria avanza desde $(-5, -2)$ hacia $(0, 0)$.
  2. **Fase estacionaria (a partir del paso 100):** Cerca del origen, $\|\nabla f(\mathbf{x})\|$ disminuye hasta el nivel de ruido y la trayectoria queda confinada a una nube alargada en la dirección del eje de menor curvatura $x_1$.

<!--en:267e1984-->
::: {.slide title="Deducción de la varianza estacionaria de la bola de ruido"}

<!--en:d187213b-->
[Relación de recurrencia del segundo momento]{.kicker}

<!--en:8dfc6501-->
- **Evolución con ruido en 1D ($x_{t+1} = (1 - \eta\lambda)x_t - \eta\xi_t$):** Al elevar ambos miembros al cuadrado y tomar la esperanza ($\mathbb{E}[x_t\xi_t] = 0$), se separan las contribuciones de la contracción determinista y del ruido añadido:
  $$\mathbb{E}\big[x_{t+1}^2\big] = (1 - \eta\lambda)^2\,\mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2$$

<!--en:d0335cd1-->
- **Equilibrio estacionario ($0 < \eta < 2/\lambda$):** Al imponer $\mathbb{E}[x_{t+1}^2] = \mathbb{E}[x_t^2] = \mathbb{E}[x_\infty^2]$, se obtiene la varianza de la **bola de ruido**:
  $$\mathbb{E}\big[x_\infty^2\big] = \frac{\eta\,\sigma^2}{\lambda\,(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:0f26254b-->
::: {.slide title="Tres leyes de la bola de ruido estacionaria"}

<!--en:f3086122-->
[Interpretación geométrica]{.kicker}

<!--en:ebec19d4-->
- **1. Se conserva el límite de estabilidad:** El denominador tiende a cero, $(2 - \eta\lambda) \to 0$, cuando $\eta \to 2/\lambda$. La varianza diverge al acercarse al límite determinista (en el valle, la estabilidad exige $\eta < 0.5$).

<!--en:df1a209b-->
- **2. Dependencia inversa aproximada de la curvatura ($\propto 1/\lambda$):** En las direcciones planas, el error disminuye más despacio en la fase transitoria ($\eta\lambda$) y las fluctuaciones son mayores en régimen estacionario. En el valle, la varianza es $16\times$ mayor en la dirección de curvatura $\lambda_1 = 0.2$ que en la de curvatura $\lambda_2 = 4.0$.

<!--en:48aa7909-->
- **3. Dependencia lineal de $\eta/b$:** Para $\eta\lambda \ll 1$, la varianza estacionaria es aproximadamente $\frac{\eta\sigma^2}{2\lambda b}$. Reducir $\eta$ a la mitad o duplicar $b$ reduce aproximadamente a la mitad la varianza de la bola de ruido.

<!--en:bfa50525-->
::: {.slide title="Confirmación de la fórmula de la bola de ruido con 10 000 simulaciones"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:2c6eef42-->
- Se simulan $10{,}000$ trayectorias independientes de SGD en el valle ($\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$) durante $2{,}000$ pasos con $\eta = 0.1$ y con $\eta = 0.05$:
  - Con $\eta = 0.1$, las varianzas medidas difieren de la predicción $\frac{\eta}{\lambda(2-\eta\lambda)} = (0.2525, 0.0156)$ en un $1\%$ como máximo.
  - Con $\eta = 0.05$, la varianza en la dirección plana cae aproximadamente a la mitad, hasta $0.1256$. En la dirección de mayor curvatura se reduce en algo más de la mitad ($0.0156 \to 0.0069$) porque el denominador $2 - \eta\lambda_2$ aumenta ($1.6 \to 1.8$).

<!--en:b85b14de-->
::: {.slide title="Condiciones de Robbins-Monro para llevar a cero el nivel de ruido estacionario"}

<!--en:1ce1ae4f-->
[Tamaños de paso decrecientes]{.kicker}

<!--en:ca14110b-->
- **Condiciones de Robbins-Monro (1951)** para la convergencia exacta $\mathbf{x}_t \to \mathbf{x}^\star$ en presencia de ruido:
  $$\sum_{t=1}^{\infty} \eta_t = \infty \qquad \text{and} \qquad \sum_{t=1}^{\infty} \eta_t^2 < \infty$$

<!--en:95f182c6-->
- **Presupuesto de recorrido infinito ($\sum \eta_t = \infty$):** Permite alcanzar $\mathbf{x}^\star$ desde cualquier inicialización (el decaimiento geométrico $\eta_0\gamma^t$ incumple esta condición y el avance se detiene demasiado pronto).

<!--en:fc1a40a4-->
- **Varianza acumulada finita del ruido ($\sum \eta_t^2 < \infty$):** Junto con la primera condición, hace que la varianza tienda a cero a largo plazo. Con $\eta_t = \frac{c}{t+t_0}$ se cumplen ambas condiciones y, para una constante adecuada, el error cuadrático medio decrece a una tasa $O(1/t)$.

<!--en:f20670c4-->
::: {.slide title="Promedio de gradientes en un minilote y reducción de la varianza en proporción a 1/b"}

<!--en:9c96161c-->
[SGD con minilotes]{.kicker}

<!--en:198e994a-->
El SGD con minilotes promedia los gradientes de los $b$ ejemplos del minilote $\mathcal{B}_t$ que se extrae en el paso $t$:

<!--en:147ba75f-->
- **Covarianza del gradiente por ejemplo:** Sea $\boldsymbol{\Sigma}(\mathbf{x}) = \mathbb{E}_i\big[(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))(\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x}))^\top\big]$ la matriz de covarianza. Su traza es la varianza total $\operatorname{tr}\boldsymbol{\Sigma} = \mathbb{E}_i\|\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2$.

<!--en:9688de18-->
- **Varianza proporcional a $1/b$:** Al promediar los gradientes de $b$ extracciones independientes con reemplazo, la covarianza se divide por $b$:
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}_t)}{b}$$

<!--en:d8e155e8-->
- **Invariancia de la bola de ruido a igual cociente $\eta / b$:** Al sustituir $\sigma^2 \leftarrow \sigma^2 / b$ en la fórmula de la bola de ruido, se obtiene $\mathbb{E}[x_\infty^2] \approx \frac{\eta}{b}\cdot\frac{\sigma^2}{2\lambda}$ para $\eta\lambda \ll 1$. En esta aproximación, **duplicar $b$ tiene el mismo efecto sobre la bola de ruido estacionaria que reducir $\eta$ a la mitad**.

<!--en:87dbd50d-->
::: {.slide title="Exceso de pérdida estacionario: por qué se cancela la curvatura"}

<!--en:423e5cf1-->
[Dónde se estanca el entrenamiento]{.kicker}

<!--en:7f25f273-->
- **Varianza por coordenada frente a curvatura de la pérdida:** En la dirección del vector propio $k$ (curvatura $\lambda_k$, varianza del ruido $\sigma_k^2$), la varianza estacionaria de la coordenada del vector de parámetros es $v_k \approx \frac{\eta\sigma_k^2}{2\lambda_k b}$.

<!--en:50224b03-->
- **Cancelación exacta de $\lambda_k$:** Al multiplicar la varianza aproximada por $\frac{1}{2}\lambda_k$ en la pérdida cuadrática, se cancela $\lambda_k$ en cada modo: $\frac{1}{2}\lambda_k v_k = \frac{\eta\sigma_k^2}{4b}$.

<!--en:015bf6a1-->
- **Exceso de pérdida total independiente de la curvatura:** Al sumar las contribuciones de los $d$ modos ($\sum_k \sigma_k^2 = \operatorname{tr}\boldsymbol{\Sigma}$), se obtiene
  $$\mathbb{E}\big[f(\mathbf{x}_\infty)\big] - f(\mathbf{x}^\star) \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$$

<!--en:ffc1f205-->
::: {.slide title="Verificación del exceso de pérdida con los datos de perfiles aerodinámicos de la NASA"}

<!--en:c4757c7b-->
[Mediciones exactas a partir de los datos]{.kicker}

<!--en:c6d27dc6-->
- En el conjunto de datos estandarizados de la NASA sobre el ruido propio de los perfiles aerodinámicos ($n = 1{,}500$ mediciones en túnel de viento, $5$ características $+ 1$ sesgo $= 6$ pesos), la hessiana y el minimizador $\mathbf{w}^\star$ de la regresión lineal con pérdida cuadrática se calculan de forma exacta mediante expresiones cerradas. La hessiana es
  $$\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$$

<!--en:df5be1be-->
- El mayor valor propio es $L = \lambda_{\max}(\mathbf{H}) \approx 2.10$. Al evaluar los $1{,}500$ gradientes por ejemplo $\mathbf{g}_i = (\mathbf{x}_i^\top\mathbf{w}^\star - y_i)\mathbf{x}_i$ en $\mathbf{w}^\star$, se obtiene $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) \approx 3.24$.

<!--en:4d263c37-->
::: {.slide title="El exceso de pérdida medido en los datos concuerda con η tr Σ / (4b)"}

<!--en:1915288f-->
[Teoría frente a experimento]{.kicker}

<!--en:42cb59b7-->
- Con un tamaño del lote $b = 10$ y $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{w}^\star) = 3.24$, la fórmula predice el siguiente exceso de pérdida:
  - Para $\eta = 0.05$, $\frac{0.05 \times 3.24}{4 \times 10} \approx 0.0041$ por encima del mínimo $f(\mathbf{w}^\star) \approx 0.242$.
  - Para $\eta = 0.025$, $\frac{0.025 \times 3.24}{4 \times 10} \approx 0.0020$.

<!--en:6ae7b80d-->
- Al promediar el exceso de pérdida de $400$ ejecuciones independientes de SGD con minilotes durante la tercera época, la diferencia respecto a la predicción es como máximo de $2 \times 10^{-4}$.

<!--en:c57986b6-->
::: {.slide title="Régimen de interpolación frente al régimen limitado por el ruido"}

<!--en:e1123082-->
[¿Cuándo desaparece la bola de ruido?]{.kicker}

<!--en:85d7b249-->
La fórmula del exceso de pérdida $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ distingue dos regímenes de entrenamiento fundamentalmente distintos según coincidan o no los gradientes de los ejemplos en $\mathbf{x}^\star$:

<!--en:bf8da6ba-->
| Régimen de entrenamiento | Gradientes por ejemplo en $\mathbf{x}^\star$ | Traza de la covarianza del ruido $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Comportamiento del SGD con tasa de aprendizaje constante | Ejemplo de aprendizaje profundo |

<!--en:6dc0a6f1-->
| **Régimen subparametrizado o con ruido en las etiquetas** | Los gradientes por ejemplo difieren y algunos son distintos de cero ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$), aunque su media se anula ($\frac{1}{n}\sum_i \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) > 0$ | El exceso de pérdida se estabiliza en torno a $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$. **Para eliminarlo se requiere el decaimiento de la tasa de aprendizaje $\eta_t \to 0$** | Regresión con datos de perfiles aerodinámicos y preentrenamiento de LLM en una sola pasada por corpus de gran tamaño |

<!--en:e7b9fa1b-->
| **Régimen de interpolación** | El modelo se ajusta exactamente a cada ejemplo de entrenamiento ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$) | $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ | La bola de ruido se reduce por sí sola a medida que $\mathbf{x}_t \to \mathbf{x}^\star$. **El SGD converge geométricamente** | Clasificadores sobreparametrizados que se entrenan durante muchas épocas hasta alcanzar una pérdida nula |

<!--en:a7f174fd-->
::: {.slide title="Muestreo sin reemplazo y reordenación aleatoria en cada época"}

<!--en:dfb30e84-->
[Cargadores de datos en la práctica]{.kicker}

<!--en:ac1fa555-->
En la práctica, los cargadores de datos extraen los minilotes sin reemplazo. En cada época, reordenan al azar los $n$ ejemplos y los agrupan en minilotes disjuntos de tamaño $b$:

<!--en:e094aaa5-->
- **Corrección de la varianza por población finita:** Los $n$ errores del gradiente por ejemplo suman cero ($\sum_{i=1}^n (\nabla f_i(\mathbf{x}) - \nabla f(\mathbf{x})) = \mathbf{0}$). Por eso, los errores de dos ejemplos distintos de un minilote presentan una ligera correlación negativa ($\mathbb{E}_{i \neq j}[\mathbf{e}_i^\top \mathbf{e}_j] = -\frac{\operatorname{tr}\boldsymbol{\Sigma}}{n-1}$). La varianza se reduce según
  $$\mathbb{E}\big\|\mathbf{g}_t - \nabla f(\mathbf{x}_t)\big\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\cdot\frac{n - b}{n - 1}$$

<!--en:db5bdb52-->
- **Comprobación en casos límite:** Con $b = 10, n = 1{,}500$, el factor es $0.994 \approx 1$. Con $b = n$, la varianza se anula ($0$), como corresponde al descenso de gradiente con lote completo.

<!--en:107558b7-->
- **Cancelación en cada época:** Al reordenar los ejemplos al azar, los errores del gradiente suman cero a primer orden a lo largo de una pasada completa de $n/b$ pasos. Así, la bola de ruido estacionaria se reduce aún más cuando $\eta$ es pequeña (Mishchenko et al., 2020).

<!--en:d3382b4a-->
::: {.slide title="Amortización de costos fijos: 100 ejemplos al costo de 1"}

<!--en:c3911eda-->
[Benchmark de throughput]{.kicker}

<!--en:90a213a1-->
- Cada actualización del optimizador tiene un costo adicional fijo por el despacho de operaciones en Python, el grafo de diferenciación automática y el lanzamiento de kernels. También requiere leer los pesos de la memoria. Ambos costos son independientes de $b$.

<!--en:af3a9895-->
- En el conjunto de datos de perfiles aerodinámicos, con $1{,}500$ ejemplos y un cociente fijo $\eta / b = 0.005$:
  - Tanto con $b = 1$ ($1{,}500$ actualizaciones por época) como con $b = 100$ ($15$ actualizaciones por época) se tarda cerca de un milisegundo *por actualización*. Así, con $b = 100$ el entrenamiento es **$50\text{--}100\times$ más rápido por época**.

<!--en:7298dff2-->
::: {.slide title="Eficiencia muestral y límite del escalado lineal η ∝ b"}

<!--en:f1f4a44f-->
[Avance por ejemplo]{.kicker}

<!--en:ac28137c-->
- **Por qué se superponen las curvas con lotes pequeños:** Con el cociente fijo $\eta / b = 0.005$ y para $\eta\lambda \ll 1$, tras $b$ pasos a tasa $\eta/b$ el error esperado se multiplica por $(1 - \eta\lambda/b)^b \approx 1 - \eta\lambda$. El avance por ejemplo procesado es, por tanto, aproximadamente el mismo que con un solo paso de tamaño $\eta$ sobre el lote.

<!--en:bc88d1be-->
- **Límite del escalado cerca del umbral de estabilidad $2/L$:**
  - Con $b = 100$, la tasa $\eta = 0.5$ da $\eta L = 0.5 \times 2.10 = 1.05$. Esto aumenta el factor $(2 - \eta L)^{-1}$ de la bola de ruido y eleva ligeramente la pérdida de la última época ($0.248$ frente a $0.246$).
  - Por encima de $b_{\max} = \frac{2/L}{0.005} \approx 190$, el escalado lineal incumple la condición $\eta < 2/L \approx 0.95$ y el SGD diverge.

<!--en:de4be7ab-->
::: {.slide title="Repaso de conceptos: bola de ruido, exceso de pérdida y tamaño del lote"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:fdbfa154-->
Calcular el resultado en cada caso de SGD con minilotes:

<!--en:31577dd3-->
1. **Al cuadruplicar el tamaño del lote:** En el régimen de pasos pequeños ($\eta\lambda \ll 1$), si el tamaño del lote pasa de $b = 16$ a $b = 64$ con $\eta$ constante, ¿por qué factor se multiplica el exceso de pérdida estacionario? ¿Y si además se cuadruplica $\eta$ ($4\times$)?

<!--en:f0898de7-->
2. **Bola de ruido anisótropa frente a exceso de pérdida isótropo:** En el valle ($\lambda_1 = 0.2, \lambda_2 = 4.0$), la varianza del ruido del gradiente es la misma en ambos ejes, $\sigma_1^2 = \sigma_2^2 = 1$. ¿Cuánto vale el cociente entre las varianzas estacionarias de las coordenadas, $\mathbb{E}[x_{\infty,1}^2] / \mathbb{E}[x_{\infty,2}^2]$, para valores pequeños de $\eta$? ¿Cuál es el cociente entre sus contribuciones al exceso de pérdida?

<!--en:9fba46c1-->
3. **Límite del escalado lineal:** Si la superficie de la función de pérdida tiene curvatura máxima $L = 5.0$ y se elige $\eta = 0.02$ para $b = 8$ ($\eta/b = 0.0025$), ¿con qué tamaño del lote $b$ alcanza el escalado lineal $\eta = 0.0025\,b$ el límite de estabilidad determinista $2/L$?

<!--en:7715016c-->
::: {.slide title="Repaso de conceptos: bola de ruido, exceso de pérdida y tamaño del lote (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:3122394b-->
1. Con $\eta$ constante, el exceso de pérdida $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ queda en **una cuarta parte ($4\times$ de reducción)**. Si además se cuadruplica $\eta$ ($4\times$), el cociente $\eta / b$ permanece constante y **se obtiene el mismo exceso de pérdida**. Se alcanza ese nivel con $4\times$ menos actualizaciones.

<!--en:e619d524-->
2. Para pasos pequeños, la varianza de cada coordenada es aproximadamente proporcional a $1/\lambda$. Por tanto, el cociente de las varianzas es $\mathbb{E}[x_{\infty,1}^2]/\mathbb{E}[x_{\infty,2}^2] \approx 4.0 / 0.2 =$ **$20\times$**, con la varianza mayor en el eje $x_1$. En el exceso de pérdida $\frac{1}{2}\lambda_k \mathbb{E}[x_{\infty,k}^2] \approx \frac{\eta\sigma_k^2}{4b}$, el factor $\lambda_k$ se cancela y ambos ejes contribuyen **por igual ($1:1$)**.

<!--en:4cecfc85-->
3. El límite de estabilidad es $2/L = 2/5.0 = 0.4$. El escalado lineal lo alcanza con un lote de **$b = 0.4 / 0.0025 = 160$ ejemplos**.

<!--en:faf2dff9-->
::: {.slide title="Resumen: descenso de gradiente estocástico y con minilotes"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:65666ad7-->
| Magnitud o ley | Fórmula matemática | Relación de escala | Consecuencia práctica |

<!--en:c779ed4a-->
| **Varianza del gradiente de minilote** | $\mathbb{E}\|\mathbf{g}_t - \nabla f\|^2 = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}\frac{n-b}{n-1}$ | Varianza $\propto 1/b$ y desviación estándar $\propto 1/\sqrt{b}$ con reemplazo. Aproximación para lotes pequeños sin reemplazo | Con reemplazo, un lote $100\times$ mayor reduce $10\times$ la desviación estándar del error del gradiente |

<!--en:190a72fa-->
| **Bola de ruido estacionaria** | $\mathbb{E}[x_\infty^2] = \frac{\eta\sigma^2}{b\lambda(2 - \eta\lambda)} \approx \frac{\eta\sigma^2}{2\lambda b}$ | La varianza es aproximadamente proporcional al cociente $\eta/b$ e inversamente proporcional a la curvatura $\lambda$ | Las fluctuaciones de los parámetros tienen mayor amplitud en las direcciones más planas |

<!--en:4f616e47-->
| **Exceso de pérdida en régimen estacionario** | $\mathbb{E}[f(\mathbf{x}_\infty)] - f(\mathbf{x}^\star) \approx \frac{\eta\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)}{4b}$ | La curvatura $\lambda_k$ se cancela y el exceso de pérdida es proporcional a $\eta/b$ y a $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ | Se anula en los modelos que interpolan los datos ($\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)=0$). En los demás, eliminarlo requiere el decaimiento de la tasa de aprendizaje |

<!--en:fb727913-->
| **Condiciones de Robbins-Monro** | $\sum_t \eta_t = \infty,\; \sum_t \eta_t^2 < \infty$ | Con $\eta_t = c/(t+t_0)$ y una constante adecuada se obtiene $\mathbb{E}\|\mathbf{x}_t - \mathbf{x}^\star\|^2 = O(1/t)$ | Presupuesto de recorrido infinito y varianza acumulada del ruido finita |

<!--en:1bb7e23e-->
| **Régimen de escalado lineal** | $\eta(b) \propto b$ para $\eta L \ll 2$ | Con $\eta/b$ fijo, el avance por ejemplo y el nivel de ruido estacionario se mantienen aproximadamente constantes | El procesamiento en paralelo amortiza el costo adicional de cada paso hasta $b_{\text{crit}}$ (§{sec_batch_size}) |
