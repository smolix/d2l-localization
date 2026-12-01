<!--en:ebe0b943-->
# Paisajes de optimización y descenso de gradiente

<!--en:c74a46d7-->
Aunque difieren en el uso del momentum, el precondicionamiento adaptativo o la programación de la tasa de aprendizaje, los optimizadores habituales del aprendizaje profundo repiten una operación fundamental. Calculan el gradiente de la pérdida y lo usan para actualizar los parámetros. En el descenso de gradiente, el paso va en la dirección opuesta al gradiente. ¿Por qué ese paso permite avanzar rápido con algunas funciones objetivo y apenas avanzar con otras? ¿Por qué el método diverge de repente cuando la tasa de aprendizaje supera cierto umbral?

<!--en:8d6f7d34-->
Una red con $d$ parámetros define un riesgo empírico $f: \mathbb{R}^d \to \mathbb{R}$ en función de un vector de parámetros de dimensión $d$, denotado por $\mathbf{x}$. La generalización depende en última instancia del riesgo esperado en datos que la red no ha visto (véase la :numref:`subsec_empirical-risk-and-risk`). La tarea principal de un algoritmo de optimización es reducir el valor de la función objetivo empírica $f(\mathbf{x})$ con la mayor rapidez y fiabilidad posibles. Las exposiciones clásicas de la optimización no convexa suelen destacar el peligro de quedar atrapado en mínimos locales con pérdidas altas. Sin embargo, en las redes neuronales de alta dimensión predominan dos propiedades geométricas en la dinámica de entrenamiento. Una es el **mal condicionamiento** (en inglés, ill-conditioning), que se manifiesta en grandes diferencias de curvatura entre direcciones. La otra es la abundancia de **puntos de silla** (en inglés, saddle points).

<!--en:134ffc29-->
En esta sección analizamos primero el descenso de gradiente en un valle cuadrático bidimensional mal condicionado. Así establecemos la relación exacta entre la curvatura, el límite de estabilidad de la tasa de aprendizaje y el número de iteraciones. Luego examinamos los puntos críticos, los puntos de silla y las mesetas (en inglés, plateaus) en paisajes de la función de pérdida (en inglés, loss landscapes) en espacios de alta dimensión. Demostramos la garantía general de descenso para funciones suaves y mostramos cómo la tasa de aprendizaje selecciona los mínimos locales según su agudeza (en inglés, sharpness). Esta selección da lugar al *borde de estabilidad* (en inglés, edge of stability) durante el entrenamiento de redes neuronales. Por último, presentamos el *precondicionamiento* como remedio para el mal condicionamiento.

<!--en:c523e94a-->
## Paisajes de optimización y número de condición

<!--en:85c9be8f-->
Para aislar el efecto de las diferencias de curvatura, consideremos la función objetivo cuadrática bidimensional

<!--en:83fb3963-->
cuyo único mínimo se encuentra en el origen. La segunda derivada (la curvatura) vale $\lambda_1 = 0.2$ a lo largo del eje más plano $x_1$ y $\lambda_2 = 4$ a lo largo del eje más empinado $x_2$. Esta diferencia da lugar a curvas de nivel elípticas y alargadas que forman un valle estrecho.

<!--en:2efd081f-->
El descenso de gradiente con tasa de aprendizaje $\eta > 0$ actualiza el iterado mediante la regla $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. Como $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$, las dos coordenadas evolucionan por separado. En cada paso, cada coordenada se multiplica por su propio factor:

<!--en:4f80d4cf-->
Las dos coordenadas imponen exigencias contrapuestas al elegir $\eta$:

<!--en:d505b673-->
* **Límite de estabilidad (dirección más empinada):** La coordenada $x_2$ se contrae si y solo si $|1 - 4\eta| < 1$, lo que impone el límite estricto de estabilidad $\eta < 0.5$.

<!--en:140eeafb-->
* **Ritmo de convergencia (dirección más plana):** Para cualquier tamaño de paso estable $\eta < 0.5$, el factor de contracción en esta dirección satisface $1 - 0.2\eta > 0.9$. Por tanto, cada paso elimina menos del $10\%$ del error que queda a lo largo del eje $x_1$.

<!--en:949b3a7e-->
Guardamos en la biblioteca la función objetivo del valle `f_valley`, su gradiente `valley_grad`, la función `train_2d` que calcula la trayectoria bidimensional desde $(-5, -2)$ y la función `gd_2d` que ejecuta un paso de descenso de gradiente sin momentum. Así podremos comparar cada optimizador en las secciones siguientes sobre la misma superficie con `d2l`.

<!--en:d2765e7d-->
Con $\eta = 0.45$, justo por debajo del límite de estabilidad, el factor multiplicativo en la dirección más empinada es $1 - 4(0.45) = -0.8$. Por eso, en cada paso $x_2$ cruza el fondo del valle, cambia de signo y se reduce un $20\%$ en valor absoluto. En la dirección más plana, el factor es $1 - 0.2(0.45) = 0.91$. Así, después de $30$ pasos desde $(-5, -2)$, la coordenada correspondiente aún está cerca de $-5 \times 0.91^{30} \approx -0.3$.

<!--en:dd2480cb-->
Un barrido de valores de $\eta$ en el intervalo $(0, 0.5]$ muestra cómo depende el tiempo total de convergencia del equilibrio entre estos dos factores. Lo medimos por el número de pasos necesarios para que la distancia de cada coordenada al origen sea como máximo el $1\%$ de su distancia inicial:

<!--en:03ac74cf-->
El tamaño de paso óptimo iguala los valores absolutos de los factores multiplicativos en las direcciones más plana y más empinada. Al resolver $1 - 0.2\eta = -(1 - 4\eta)$ obtenemos $\eta^\star = 2 / 4.2 \approx 0.476$. Ambos factores tienen entonces un valor absoluto de $0.905$ y se alcanza el umbral del $1\%$ en $47$ pasos. Cerca del límite de estabilidad se aprecia una marcada asimetría. Si bajamos un poco de $\eta^\star$ a $\eta = 0.45$, solo hacen falta dos pasos más ($49$ en total). En cambio, si subimos un poco hasta $\eta = 0.49$, el número de pasos aumenta a más del doble ($113$).

<!--en:33000aa0-->
Este análisis se extiende directamente a cualquier función cuadrática definida positiva de dimensión $d$, $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$, con hessiana simétrica $\mathbf{H} \succ \mathbf{0}$. Escribimos $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ en una base ortonormal de vectores propios de $\mathbf{H}$, donde $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ y $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$. En esta base, el paso de descenso de gradiente se desacopla en las direcciones de los vectores propios:

<!--en:0f957214-->
La estabilidad exige que $|1 - \eta\lambda_i| < 1$ para todo $i$. El mayor valor propio impone la restricción más exigente:

<!--en:15c7183b-->
Si elegimos la tasa de aprendizaje constante óptima sujeta a este límite, el ritmo de avance en la dirección de menor curvatura, la del vector propio $\mathbf{v}_1$, depende solo del **número de condición**

<!--en:521a64a5-->
Multiplicar la función objetivo $f$ por una constante $c > 0$ multiplica todos los valores propios por $c$. Si dividimos la tasa de aprendizaje estable por $c$, la trayectoria se conserva. El cociente adimensional $\kappa$ expresa la dificultad geométrica intrínseca de la superficie. Al igualar las magnitudes de los factores de contracción extremos, $1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$, obtenemos la tasa de aprendizaje constante óptima $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$. Con esta tasa, el factor de contracción por paso en el peor caso es $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$ (véase la :numref:`subsec_mdl-quadratic-model`). Por tanto, para reducir el error a una fracción $\epsilon$ de su valor inicial se necesitan

<!--en:ee1ae004-->
pasos. Para el valle que estudiamos ($\kappa = 4 / 0.2 = 20$, $\epsilon = 0.01$), la fórmula predice $10 \log 100 \approx 46$ pasos, en consonancia con los $47$ pasos que observamos antes. Como $t$ crece linealmente con $\kappa$, ninguna tasa de aprendizaje escalar constante puede resolver el mal condicionamiento. Con una tasa constante, para acelerar la convergencia hay que cambiar la propia dirección de actualización.

<!--en:7515d192-->
## Puntos críticos, puntos de silla y mesetas

<!--en:47e4b056-->
A diferencia de una superficie cuadrática convexa en forma de cuenco, la superficie de la función de pérdida de una red neuronal no es convexa. Presenta muchos **puntos críticos** donde $\nabla f(\mathbf{x}) = \mathbf{0}$, así como **mesetas** donde $\|\nabla f(\mathbf{x})\|$ es casi nula. En cualquier punto crítico de una función dos veces diferenciable $f: \mathbb{R}^d \to \mathbb{R}$, los valores propios de la hessiana $\mathbf{H} = \nabla^2 f(\mathbf{x})$ permiten clasificar la geometría local:

<!--en:5c047447-->
* **Mínimo local:** Los $d$ valores propios son estrictamente positivos ($\mathbf{H} \succ \mathbf{0}$).

<!--en:10bfbbf9-->
* **Máximo local:** Los $d$ valores propios son estrictamente negativos ($\mathbf{H} \prec \mathbf{0}$).

<!--en:c852b5d9-->
* **Punto de silla:** La hessiana $\mathbf{H}$ tiene valores propios tanto positivos como negativos. La superficie se curva hacia arriba en la dirección de algunos vectores propios y hacia abajo en la de otros, como ocurre con $f(x, y) = x^2 - y^2$ en el origen (véase la :numref:`fig_mdl-opt-saddle`).

<!--en:4f246c5d-->
* **Punto crítico degenerado:** La hessiana $\mathbf{H}$ tiene algún valor propio nulo y no hay dos valores propios de signos opuestos. En este caso, las derivadas de orden superior pueden ayudar a distinguir, por ejemplo, un extremo (como en $x^4$) de un punto de inflexión (como en $x^3$).

<!--en:7b36a4b4-->
![La superficie en forma de silla $z=x^2-y^2$ tiene un mínimo en la dirección de $x$ y un máximo en la de $y$ (izquierda), como muestran los dos cortes que pasan por el origen (derecha).](../img/mdl-opt-saddle.svg)

<!--en:a7df9d17-->
En espacios de alta dimensión, los puntos de silla son mucho más numerosos que los mínimos locales. Para que un punto crítico no degenerado sea un mínimo local, cada uno de los $d$ valores propios de la hessiana debe ser positivo. Si suponemos que los signos son independientes y equiprobables, la probabilidad de que los $d$ valores propios sean positivos es $2^{-d}$. La teoría de matrices aleatorias ofrece una analogía: en el modelo de matrices aleatorias simétricas del ejercicio :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`, los valores propios se reparten por igual a ambos lados de cero en el límite. En las redes neuronales, el espectro conserva una proporción considerable de valores propios negativos hasta que el nivel de referencia de la pérdida es muy bajo. Las mediciones empíricas de la hessiana confirman que, cuando la pérdida es alta, la gran mayoría de los puntos críticos son puntos de silla con muchos valores propios negativos. La fracción de valores propios negativos solo se aproxima a cero cuando la pérdida es baja :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`.

<!--en:7a9b13c5-->
El descenso de gradiente puede escapar de los **puntos de silla estrictos** (puntos críticos con al menos un valor propio negativo $\lambda < 0$). En la dirección de un vector propio con curvatura negativa $-\mu < 0$, cada paso de gradiente multiplica el desplazamiento por un factor $(1 + \eta\mu) > 1$. Con una tasa de aprendizaje suficientemente pequeña, la variedad estable de las inicializaciones que convergen al punto de silla tiene medida cero. Por tanto, si la inicialización se extrae de una distribución con densidad, el descenso de gradiente evita converger al punto de silla con probabilidad uno :cite:`Lee.Simchowitz.Jordan.ea.2016`. Si partimos a una distancia $\delta$ de la cresta, alcanzar una distancia de $1$ en la dirección inestable requiere $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ pasos. Ese número crece de forma logarítmica al disminuir $\delta$ y, en la aproximación, es inversamente proporcional a la magnitud de la curvatura negativa $\mu$. Además, el ruido del gradiente de minilote puede apartar los iterados de la cresta incluso cuando $\delta = 0$ (véase el ejercicio :exref:`ex_optimization-intro-saddle-escape-time`).

<!--en:663c7e0f-->
![La minimización de $f(x)=\tanh x$ a partir de $x=4$ se estanca en una meseta de activación donde $f'(4) \approx 0.0013$, pese a la ausencia de puntos críticos.](../img/mdl-opt-tanh-flat.svg)

<!--en:88102d7b-->
En cambio, cuando las funciones de activación se saturan y sus derivadas se acercan a cero, aparecen **mesetas** sin ningún punto crítico. Así ocurre con $f(x) = \tanh(x)$ en $x = 4$ (véase la :numref:`fig_mdl-opt-tanh-flat`). Como $f'(4) = 1 - \tanh^2(4) \approx 0.0013$, el descenso de gradiente con $\eta = 1$ necesita $370$ pasos solo para pasar de $x = 4$ a $x = 2$. En las redes profundas, este desvanecimiento del gradiente (en inglés, vanishing gradient) se evita principalmente mediante el diseño de la arquitectura (véase la :numref:`sec_numerical_stability`). Se emplean activaciones que no se saturan (véase la :numref:`subsec_activation-functions`), capas de normalización (véase la :numref:`sec_batch_norm`) y conexiones residuales (véase la :numref:`sec_resnet`). Así, el mal condicionamiento queda como principal dificultad para el optimizador.

<!--en:756fffb4-->
La función de pérdida de una red neuronal no es convexa en todo su dominio. Por ejemplo, al permutar las $d$ unidades ocultas de una capa, se pueden obtener $d!$ vectores de parámetros distintos con la misma pérdida. Su media puede dar lugar a una red de una sola unidad oculta con una pérdida mayor (véase el ejercicio :exref:`ex_optimization-intro-permutation-symmetric-minima`). El espectro de la hessiana determina la geometría local alrededor de cada iterado. En los espectros que se miden en redes profundas, la gran mayoría de los valores propios se concentra cerca de cero. También aparecen unos pocos valores propios atípicos, positivos y grandes :cite:`Ghorbani.Krishnan.Xiao.2019`. El mayor valor propio, llamado **agudeza** $\lambda_{\max}$, fija el límite superior de la tasa de aprendizaje estable. En las numerosas direcciones de poca curvatura se avanza a un ritmo de $\eta\lambda_i \ll 1$. Así se reproduce el cuello de botella del valle estrecho en espacios de alta dimensión.

<!--en:9c9f1231-->
## Garantía de descenso y estabilidad de los mínimos

<!--en:0e58b42f-->
En una función objetivo no cuadrática, la curvatura varía de un punto a otro. ¿Por qué la regla de $2/\lambda_{\max}$ sigue determinando qué tamaños de paso son estables?

<!--en:70f552e9-->
Del desarrollo de Taylor de primer orden $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$ y de la desigualdad de Cauchy-Schwarz se deduce que el opuesto del gradiente $-\nabla f(\mathbf{x})$ señala la dirección de máximo descenso local en la norma euclidiana. Para garantizar que un paso finito $\mathbf{x} - \eta \nabla f(\mathbf{x})$ reduzca $f$, supongamos que $f$ es **suave con constante $L$**. Esto significa que su gradiente es lipschitziano con constante a lo sumo $L$ (en una variable, $|f'(y) - f'(x)| \le L|y - x|$ o, si existe la segunda derivada, $|f''(x)| \le L$). Al integrar la diferencia de pendientes a lo largo de un paso $\epsilon$, obtenemos una cota superior para $f$ dada por una parábola de curvatura $L$ tangente a la gráfica en el punto de partida:

<!--en:c89c9e7f-->
Al sustituir el paso de gradiente $\epsilon = -\eta f'(x)$ (o $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$ en $d$ dimensiones, con $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ según la :numref:`subsec_mdl-gd-smoothness`), obtenemos el **lema de descenso**:

<!--en:19f11827-->
Siempre que $0 < \eta < 2/L$, cada paso de gradiente desde un punto no crítico reduce estrictamente $f$. La mayor reducción garantizada en un solo paso es $\|\nabla f(\mathbf{x})\|^2 / (2L)$ y se obtiene con $\eta = 1/L$.

<!--en:7e01987e-->
Cambiemos ahora de perspectiva y fijemos la tasa de aprendizaje $\eta$ en una superficie de la función de pérdida con varios mínimos locales de distinta curvatura. Cerca de cualquier mínimo local $x^\star$ de curvatura $\lambda = f''(x^\star) > 0$, la aproximación lineal de un paso de gradiente multiplica un desplazamiento pequeño $x - x^\star$ por $1 - \eta\lambda$. Por tanto:

<!--en:71382c94-->
* Si $\lambda < 2/\eta$, entonces $|1 - \eta\lambda| < 1$ y el mínimo es **linealmente estable** (atrae a los iterados cercanos).

<!--en:1720bba9-->
* Si $\lambda > 2/\eta$, entonces $1 - \eta\lambda < -1$ y el mínimo es **inestable** (repele a los iterados cercanos que no coincidan exactamente con $x^\star$).

<!--en:c2b5109c-->
Por tanto, la tasa de aprendizaje $\eta$ selecciona los mínimos locales según su **agudeza**, independientemente de su profundidad. Para que un mínimo atraiga a los iterados cercanos del descenso de gradiente, su agudeza debe cumplir $\lambda_{\max} \le 2/\eta$. Podemos observar esta selección directamente en $f(x) = x\cos(0.15\pi x)$. Cerca de $x = 7.27$ hay un mínimo más profundo y más agudo ($f'' \approx 1.81$). Cerca de $x = -1.83$ hay otro menos profundo y más plano ($f'' \approx 0.98$). La :numref:`tab_gd-minima-factors` resume la comparación.

<!--en:83c657aa-->
:Curvatura local $f''$ y factor $1 - \eta f''$ que multiplica el desplazamiento en cada paso en los dos mínimos de $f(x) = x \cos(0.15\pi x)$.

<!--en:ead7e82f-->
| Mínimo | Curvatura $f''$ | Factor con $\eta = 0.5$ | Factor con $\eta = 2$ |

<!--en:3b521c87-->
| Profundo ($x = 7.27$) | $1.81$ | $0.09$ (estable) | $-2.62$ (inestable) |

<!--en:2bedc04a-->
| Poco profundo ($x = -1.83$) | $0.98$ | $0.51$ (estable) | $-0.96$ (estable) |

<!--en:e8267423-->
Primero definimos la función `gd` para ejecutar el descenso de gradiente en una dimensión y la función `show_trace` para trazar la trayectoria:

<!--en:23790a13-->
A continuación definimos $f(x) = x\cos(0.15\pi x)$ junto con su primera derivada `f_cos_grad` y su segunda derivada `f_cos_hess`:

<!--en:daa4da53-->
Evaluamos `f_cos_hess` en los dos mínimos locales y ejecutamos `gd` desde $x = 10$ con $\eta \in \{0.5, 2\}$. Así vemos cómo el límite de estabilidad $2/\eta$ para la curvatura determina cuál de los dos mínimos atrae a los iterados en cada ejecución:

<!--en:65595e50-->
Al partir de $x = 10$, la trayectoria con $\eta = 0.5$ ($2/\eta = 4 > 1.81$) converge rápidamente al mínimo profundo en $x = 7.269$. Con $\eta = 2$ ($2/\eta = 1 < 1.81$), el mínimo profundo es inestable ($1 - \eta f'' = -2.62$) y la trayectoria converge al mínimo más plano, cerca de $x = -1.83$, donde $f'' = 0.98 < 2/\eta$.

<!--en:bcc1ee4c-->
## El borde de estabilidad

<!--en:6f3a90a7-->
Durante el entrenamiento de una red neuronal, la relación entre la agudeza $\lambda_{\max}$ y el límite de estabilidad $2/\eta$ evoluciona. :citet:`Cohen.Kaur.Li.ea.2021` demostraron que, con el descenso de gradiente con lote completo, la agudeza de la hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ aumenta de forma sostenida a medida que disminuye la pérdida. Este **aumento progresivo de la agudeza** (en inglés, progressive sharpening) continúa hasta que se alcanza el umbral de estabilidad $2/\eta$. A partir de entonces, la agudeza se mantiene cerca de $2/\eta$ sin divergir durante el resto del entrenamiento. La pérdida sigue disminuyendo, aunque aumenta en algunos pasos. Este régimen se conoce como **borde de estabilidad**.

<!--en:98db8fe3-->
Podemos medir este fenómeno directamente con una red de 25 parámetros y una sola capa oculta con activación $\tanh$. Ajustamos la red a $16$ puntos de $y = \sin(3x)$ en el intervalo $[-2, 2]$. Como $d = 25$, podemos calcular la hessiana exacta de $25 \times 25$ y su mayor valor propio $\lambda_{\max}$ cada $500$ pasos. Usamos $10$ inicializaciones aleatorias tanto para $\eta = 0.4$ ($2/\eta = 5$) como para $\eta = 0.25$ ($2/\eta = 8$).

<!--en:0dbea375-->
Ejecutamos `gd_sharpness` a partir de las mismas diez inicializaciones de `P0` con $\eta = 0.4$ ($2/\eta = 5$) y con $\eta = 0.25$ ($2/\eta = 8$). La tabla muestra la agudeza inicial y final, la pérdida final y la fracción de pasos del tramo final en los que aumentó la pérdida:

<!--en:476ad81c-->
Al representar la agudeza normalizada por el umbral de estabilidad, $\lambda_{\max} / (2/\eta)$, a lo largo de los $20{,}000$ pasos, vemos que con ambas tasas de aprendizaje aumenta y se acerca al borde de estabilidad, situado en $1$:

<!--en:3e5078ba-->
Con exactamente las mismas inicializaciones, la agudeza normalizada $\lambda_{\max} / (2/\eta)$ suele subir hasta $1$ y estabilizarse allí. Con $\eta = 0.4$, la agudeza se estabiliza en $\lambda_{\max} \approx 5.0$, mientras que con $\eta = 0.25$ alcanza $\lambda_{\max} \approx 8.0$ en la mayoría de las ejecuciones. Con $\eta = 0.25$, en unas pocas ejecuciones la red se ajusta a los datos antes de que la agudeza llegue a $8$. En esos casos, la agudeza se mantiene justo por debajo del umbral y la pérdida disminuye casi sin repuntes. En las ejecuciones que alcanzan el umbral $2/\eta$, la pérdida suele aumentar en aproximadamente el $50\%$ de los pasos. Los iterados oscilan en la dirección del vector propio de mayor curvatura ($1 - \eta\lambda_{\max} \approx -1$) y siguen descendiendo en las $24$ direcciones restantes, más planas. Cada vez que $\lambda_{\max}$ supera momentáneamente $2/\eta$, la oscilación en la dirección del vector propio de mayor curvatura crece y se acopla con las derivadas de tercer orden de la pérdida. Este acoplamiento induce una deriva restauradora hacia regiones más planas que estabiliza $\lambda_{\max}$ en $2/\eta$ :cite:`Damian.Nichani.Lee.2023`. Esta autoestabilización también explica por qué aumentar poco a poco $\eta$ al inicio del entrenamiento (*calentamiento de la tasa de aprendizaje*, en inglés, learning-rate warmup, véase la :numref:`sec_scheduler`) conduce a la red a una región lo bastante plana para admitir la tasa de aprendizaje máxima :cite:`Kalra.Barkeshli.2024`.

<!--en:d08779fa-->
En este experimento usamos el descenso de gradiente con lote completo. En el resto del capítulo entrenamos con momentum, Adam y minilotes. El borde de estabilidad también aparece en los tres casos, con un umbral distinto en cada uno. El momentum de bola pesada (en inglés, heavy-ball momentum) con coeficiente $\beta$ (véase la :numref:`sec_momentum`) eleva el límite de estabilidad de $\eta\lambda_{\max} < 2$ a $\eta\lambda_{\max} < 2(1 + \beta)$. En consecuencia, la agudeza se estabiliza en $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`. Adam (véase la :numref:`sec_adam`) divide cada coordenada del paso por la escala del gradiente en esa coordenada. Por tanto, la magnitud que se estabiliza es la agudeza de la hessiana tras aplicar el mismo cambio de escala, la *agudeza precondicionada* (en inglés, preconditioned sharpness). Con el coeficiente de momentum habitual de Adam, $\beta_1 = 0.9$, el umbral es de aproximadamente $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`. Con gradientes de minilote, la agudeza deja de aumentar antes de alcanzar $2/\eta$. Cuanto menor es el lote, antes deja de aumentar. En todos los casos, una tasa de aprendizaje mayor impone un límite superior más bajo a la agudeza. Por eso, el razonamiento sobre el calentamiento también se aplica a los optimizadores que usaremos en adelante.

<!--en:e8d4eee5-->
## Método de Newton y precondicionamiento

<!--en:ec1d3e77-->
### Pasos de segundo orden y método de Newton

<!--en:f517e9d9-->
¿Por qué le cuesta avanzar al descenso de gradiente en el valle de la :eqref:`eq_opt-intro-valley`? En $(-5, -2)$, el vector opuesto al gradiente, $(1, 8)$, apunta casi de lleno en la dirección de mayor curvatura, lejos de la dirección hacia el origen $(0, 0)$. Para llegar al fondo del valle en un paso, la coordenada $x_2$, de mayor curvatura, requiere $\eta = 1/4 = 0.25$. La coordenada $x_1$, de menor curvatura, requiere $\eta = 1/0.2 = 5$.

<!--en:1e595d30-->
El **método de Newton** multiplica la componente del gradiente en cada dirección propia por el inverso de la curvatura local en esa dirección. Para ello, minimiza la aproximación de Taylor de segundo orden alrededor de $\mathbf{x}$:

<!--en:d6c8fd3b-->
Al igualar a cero el gradiente respecto a $\boldsymbol{\epsilon}$, obtenemos la actualización de Newton:

<!--en:cd95b0ad-->
Para cualquier función cuadrática definida positiva, el desarrollo de segundo orden es exacto. Un solo paso de Newton alcanza el mínimo con cualquier número de condición $\kappa$. Cerca de un mínimo local regular de una función suave, el método de Newton alcanza una *convergencia cuadrática*. El número de cifras correctas se duplica en cada paso (véase la :numref:`sec_mdl-curvature-methods`).

<!--en:3d9d55e9-->
A pesar de esta rápida convergencia local, los pasos exactos de Newton resultan poco prácticos en las redes neuronales profundas por tres razones:

<!--en:938d161e-->
1. **Costo computacional:** Con los productos hessiana-vector (véase la :numref:`subsec_mdl-hvp`) podemos evitar almacenar la hessiana de $d \times d$ ($10^{18}$ elementos para $d = 10^9$). Aun así, resolver $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ de forma iterativa requiere decenas de pasadas de retropropagación por cada actualización de parámetros.

<!--en:cde0ae3e-->
2. **Curvatura negativa:** El paso de Newton usa $\mathbf{H}$ del mismo modo en todos los puntos críticos. Los valores propios negativos invierten el sentido del paso en las direcciones correspondientes y hacen que los iterados asciendan hacia puntos de silla o máximos locales. Para evitarlo, se puede modificar el paso mediante amortiguamiento o proyecciones que usan el valor absoluto de los valores propios (véase la :numref:`subsec_mdl-why-not-newton`).

<!--en:328b7123-->
3. **Sensibilidad al ruido de minilote:** Tomar el inverso de estimaciones ruidosas de la curvatura cercanas a cero amplifica drásticamente el ruido de muestreo.

<!--en:f2476681-->
### Precondicionamiento diagonal

<!--en:7ade00dd-->
Los optimizadores que se usan en el aprendizaje profundo aprovechan la idea central de los métodos de segundo orden sin invertir la hessiana completa. Cambian la escala de cada coordenada (o de la matriz de cada capa) a partir de una estimación de su curvatura que cuesta poco calcular. En general, llamamos **descenso de gradiente precondicionado** a cualquier actualización de la forma $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$. El **precondicionador** $\mathbf{P}$ reduce el número de condición efectivo, que es el de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:024afb21-->
La opción más sencilla es el **precondicionador diagonal** $\mathbf{P} = \operatorname{diag}(\mathbf{H})$. Con él, dividimos cada componente del gradiente por la segunda derivada de la función respecto a la coordenada correspondiente:

<!--en:cecab97c-->
En el valle alineado con los ejes, donde $\operatorname{diag}(\mathbf{H}) = (0.2, 4)$, la :eqref:`eq_gd-diag-precond` multiplica ambas coordenadas por el mismo factor de contracción $1 - \eta$ en cada paso. Así, el número de condición efectivo pasa de $\kappa = 20$ a $1$. Con $\eta = 0.5$, la magnitud de cada coordenada cae por debajo del $1\%$ de su valor inicial en solo $7$ pasos ($0.5^7 \approx 0.0078$). El descenso de gradiente sin precondicionamiento necesita $47$ pasos con su tamaño de paso óptimo:

<!--en:1cc82bdf-->
En las redes profundas no disponemos directamente de $\operatorname{diag}(\mathbf{H})$ y las direcciones principales de curvatura tampoco están alineadas con los ejes de coordenadas. Al girar el valle $45^\circ$, los elementos diagonales de $\mathbf{H}$ se igualan y el precondicionamiento diagonal pierde su eficacia (véase el ejercicio :exref:`ex_gd-diagonal-preconditioning`). En secciones posteriores abordaremos ambas limitaciones. Adam (véase la :numref:`sec_adam`) estima la escala de cada coordenada durante el entrenamiento a partir de los cuadrados de las componentes del gradiente. El momentum (véase la :numref:`sec_momentum`) y Muon (véase la :numref:`sec_muon`) aceleran el avance en direcciones que no están alineadas con los ejes. En la sección siguiente veremos qué ocurre al estimar los gradientes con minilotes y qué efecto tiene el ruido de esas estimaciones (véase la :numref:`sec_sgd`).

<!--en:30ac03ff-->
## Resumen

<!--en:ec32a070-->
Para una función cuadrática definida positiva cuya hessiana tiene valores propios $\lambda_{\min} \le \cdots \le \lambda_{\max}$, el descenso de gradiente con tasa positiva converge al mínimo desde cualquier punto inicial si y solo si $\eta < 2/\lambda_{\max}$. Alcanzar un error relativo de $\epsilon$ con el tamaño de paso constante óptimo $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ requiere $t \approx (\kappa/2)\log(1/\epsilon)$ pasos, donde $\kappa = \lambda_{\max}/\lambda_{\min}$ es el número de condición. En paisajes de optimización no convexos de alta dimensión, la mayoría de los puntos críticos con pérdida elevada son puntos de silla estrictos. El descenso de gradiente escapa de ellos en las direcciones de los vectores propios asociados a valores propios negativos. Las activaciones modernas, las capas de normalización y las conexiones residuales evitan en gran medida las mesetas de activación. Para cualquier función objetivo suave con constante $L$, el lema de descenso garantiza un descenso monótono siempre que $0 < \eta < 2/L$. A la inversa, una tasa de aprendizaje fija $\eta$ desestabiliza cualquier mínimo cuya agudeza supere $2/\eta$. Durante el entrenamiento de una red neuronal con lote completo, la agudeza aumenta progresivamente hasta que $\lambda_{\max}$ se mantiene cerca de ese *borde de estabilidad* $2/\eta$. Cambiar la escala del gradiente con un precondicionador basado en la curvatura reduce el número de condición efectivo. Si las direcciones principales de curvatura están alineadas con los ejes, el precondicionamiento diagonal elimina el mal condicionamiento y usa $O(d)$ de memoria. Esta observación motiva los métodos adaptativos por coordenada de la :numref:`sec_adam`.

<!--en:2294243a-->
## Ejercicios

<!--en:66808e51-->
1. [code] **Tiempo de escape de un punto de silla.** Considere la superficie en forma de silla $f(x, y) = x^2 - \mu y^2$ con $\mu > 0$ (curvatura negativa de magnitud $2\mu$). Inicie el descenso de gradiente con tasa de aprendizaje $\eta$ en $(1, \delta)$.
    1. Demuestre que el número de pasos hasta que $|y| \geq 1$ es aproximadamente $\log(1/\delta)/(2\eta\mu)$ para valores pequeños de $\eta\mu$. Compruebe la estimación numéricamente para $\mu \in \{1, 0.01\}$ con $\delta = 10^{-2}$ y $\eta = 0.1$. Compare ese número de pasos con el que se necesita para reducir una coordenada de curvatura positiva $2\mu$ a una fracción $\delta$ de su valor inicial.
    1. Fije $\mu = 1$ y $\delta = 0$, añada ruido gaussiano de media cero y desviación estándar $\sigma \in \{10^{-3}, 10^{-1}\}$ a cada evaluación del gradiente y mida el tiempo de escape. Explique cómo concuerdan sus resultados con el hecho de que la variedad estable tiene medida cero, según la :numref:`subsec_opt-intro-saddles`.
   :exlabel:`ex_optimization-intro-saddle-escape-time`

<!--en:c64c26be-->
1. [code] **Tasa de aprendizaje y agudeza.** Una red lineal escalar de dos capas predice $ab$ para la entrada $1$. Su pérdida cuadrática es $\ell(a, b) = \frac{1}{2}(ab - 1)^2$, por lo que cada punto de la hipérbola $ab = 1$ es un minimizador global.
    1. Demuestre que, en un minimizador $(a, b)$ de la hipérbola $ab = 1$, el mayor valor propio de la hessiana es $\lambda_{\max} = a^2 + b^2$. ¿Cuáles son los minimizadores más planos?
    1. Ejecute $200$ pasos de descenso de gradiente desde $(a, b) = (4, 0.1)$ con $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ y compare la agudeza final $\lambda_{\max}$ con el umbral de estabilidad $2/\eta$.
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

<!--en:c83dc797-->
1. **Simetría de permutación de los mínimos y no convexidad.** ● Sea $\boldsymbol{\theta}^\star$ un mínimo local de un MLP con una sola capa oculta de $d \ge 2$ unidades. En ese mínimo, cada unidad oculta tiene un vector de pesos de entrada distinto.
    1. Demuestre que al permutar las unidades ocultas se obtienen $d!$ vectores de parámetros distintos con idéntica pérdida. Demuestre que, si la pérdida fuera convexa, la media de esos vectores también sería un minimizador global y definiría una red equivalente a otra con una sola unidad oculta.
    1. Para la activación $\tanh$, identifique la simetría por cambio de signo de cada unidad oculta e indique el número de mínimos equivalentes que resulta de ambas simetrías.
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

<!--en:6a1d80b4-->
1. **Valores propios de matrices aleatorias simétricas.** ● Sea $\mathbf{M}$ una matriz aleatoria simétrica de $k \times k$ cuyos elementos $M_{ij} = M_{ji}$ ($i \le j$) se extraen de forma independiente de distribuciones simétricas $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`.
    1. Demuestre que un valor propio $\lambda$ elegido uniformemente al azar entre los de $\mathbf{M}$ satisface $P(\lambda > 0) = P(\lambda < 0)$. Use la ley del semicírculo de Wigner en $[-2\sigma, 2\sigma]$ para indicar la fracción límite de valores propios negativos en una sola realización de gran tamaño de $\mathbf{M}/\sqrt{k}$.
    1. Para $k = 2$ con $M_{ii} \sim \mathcal{N}(0, 1)$ y $M_{12} \sim \mathcal{N}(0, 1/2)$, calcule la probabilidad exacta de que ambos valores propios sean positivos y compárela con la estimación $2^{-2}$ que se obtiene al modelar sus signos como lanzamientos independientes de una moneda.
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

<!--en:aa3677ed-->
1. **Garantía de descenso a lo largo de muchos pasos.** Sea $f$ una función suave con constante $L$ y acotada inferiormente por $f^\star$. Ejecute el descenso de gradiente con $\eta = 1/L$ desde $\mathbf{x}_0$.
    1. Sume la :eqref:`gd-guarantee` a lo largo de $T$ pasos para demostrar que $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$. ¿Requiere convexidad esta cota?
    1. En el valle, parta de $(-5, -2)$ y, para $T = 100$, compare esta cota superior con el cuadrado de la norma del gradiente en el iterado alcanzado.
   :exlabel:`ex_gd-guarantee-long-run`

<!--en:12e58a20-->
1. [code] **Mínimos alcanzables y entrenamiento por debajo del borde de estabilidad.**
    1. Localice los cuatro mínimos locales de $f(x) = x\cos(0.15\pi x)$ en $(-20, 30)$. Calcule $f''$ y el umbral de estabilidad $2/f''$ en cada uno. Inicie el descenso de gradiente a una distancia de $0.01$ de cada mínimo y pruebe tasas de aprendizaje de $0.9\times$ y $1.1\times$ el umbral correspondiente.
       :exlabel:`ex_gd-minima-within-reach`
    1. Para la red de 25 parámetros de la :numref:`subsec_gd-edge-of-stability`, prediga la agudeza final de `gd_sharpness(0.5, P0)` antes de ejecutar la función. A continuación, pruebe $\eta = 0.1$ durante $50{,}000$ pasos ($2/\eta = 20$). Explique por qué la pérdida disminuye de forma monótona en las ejecuciones que ajustan los datos antes de que la agudeza alcance $2/\eta$ (`rising = 0%`).
       :exlabel:`ex_gd-below-the-edge`

<!--en:aca2846c-->
1. [code] **Precondicionamiento diagonal bajo rotación y orden de convergencia del método de Newton.** ●
    1. Gire el valle un ángulo $\theta$ mediante $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$. Calcule el número de condición de la hessiana con precondicionamiento diagonal $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$ (donde $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$) en función de $\theta$. Compruebe numéricamente que, para $\theta = 45^\circ$, el precondicionamiento diagonal solo multiplica la tasa de aprendizaje por un escalar y se mantiene $\kappa = 20$.
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. Ejecute el método de Newton en una dimensión, $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, para $f(x) = \cosh(0.5x)$ desde $x_0 = 10$. Estime el orden de convergencia local $p$ en la relación $|x_{t+1}| \approx C|x_t|^p$ cerca de $0$ y deduzca $p = 3$ a partir del desarrollo de Taylor de $x - 2\tanh(0.5x)$.
       :exlabel:`ex_gd-newton-order`

<!--en:29170301-->
[Discusiones](https://d2l.discourse.group/t/351)

<!--en:4001df12-->
Paisajes de optimización y descenso de gradiente<br>**valles mal condicionados · número de condición κ · puntos de silla y mesetas · lema de descenso · borde de estabilidad · precondicionamiento**

<!--en:95a80165-->
::: {.slide title="Por qué el descenso de gradiente avanza despacio o diverge de repente"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b528e02e-->
- **Minimización del riesgo empírico:** Tres propiedades geométricas rigen la dinámica de la actualización $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ en espacios de alta dimensión ($d \gg 10^6$). Los mínimos locales desfavorables desempeñan un papel secundario:

<!--en:173f3909-->
- **1. Mal condicionamiento ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):** Un cociente elevado entre curvaturas limita los tamaños de paso estables a $\eta < 2/\lambda_{\max}$. Así, apenas se avanza en las direcciones planas.

<!--en:47e0f47f-->
- **2. Puntos de silla en espacios de alta dimensión y aumento progresivo de la agudeza:** La gran mayoría de los puntos críticos con pérdida elevada son puntos de silla. La agudeza $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ aumenta hasta estabilizarse en torno a $2/\eta$.

<!--en:79117233-->
::: {.slide title="El valle cuadrático de curvaturas 0.2 y 4.0"}

<!--en:805524a0-->
[Modelo cuadrático]{.kicker}

<!--en:0c66987e-->
Considerar el valle $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$, alineado con los ejes, con gradiente $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$ y curvaturas $\lambda_1 = 0.2, \lambda_2 = 4.0$:

<!--en:91bab1ba-->
- **Actualizaciones multiplicativas desacopladas:**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$

<!--en:35a21bd3-->
- **Límite de estabilidad ($x_2$, $\lambda_2 = 4$):** La condición de contracción $|1 - 4\eta| < 1$ exige **$\eta < 0.5$**.

<!--en:ce115c2a-->
- **Ritmo de convergencia ($x_1$, $\lambda_1 = 0.2$):** Para cualquier tasa estable $\eta < 0.5$, el factor de la dirección plana cumple $1 - 0.2\eta > 0.9$. Cada paso elimina $<10\%$ del error restante en $x_1$.

<!--en:bec8f0c0-->
::: {.slide title="Dinámica con η = 0.45: oscilación en la pared y avance lento por el fondo"}

<!--en:06892055-->
[Trayectoria en el valle]{.kicker}

<!--en:3558836f-->
- Con $\eta = 0.45$ (justo por debajo del límite de estabilidad $2/\lambda_2 = 0.5$), las dos coordenadas parten de $(-5, -2)$ y evolucionan a ritmos muy distintos:
  - **Pared empinada ($x_2$):** Con el factor $1 - 4(0.45) = -0.80$, la coordenada cruza el fondo del valle y cambia de signo en cada paso. Su magnitud disminuye un $20\%$ por paso.
  - **Fondo plano ($x_1$):** Con el factor $1 - 0.2(0.45) = 0.91$, la coordenada se acerca lentamente a cero de forma monótona, sin cambiar de signo. Tras $30$ pasos, $x_1 \approx -5 \times 0.91^{30} \approx -0.30$.

<!--en:231a1261-->
- El opuesto del gradiente, $(1, 8)$ en $(-5, -2)$, apunta casi perpendicularmente al fondo del valle y se desvía de la dirección hacia el origen.

<!--en:cddce95a-->
::: {.slide title="Equilibrio entre ambos ejes con el tamaño de paso óptimo η* = 0.476"}

<!--en:9a07be39-->
[Barrido de valores del tamaño de paso]{.kicker}

<!--en:e9e5fc20-->
- El criterio de convergencia exige que la distancia al origen en *ambas* coordenadas sea como máximo el $1\%$ de su valor inicial. El paso óptimo iguala las magnitudes de los factores de contracción:
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$

<!--en:9dcbfe02-->
- Al resolver la ecuación se obtiene $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$. Ambos factores tienen magnitud $0.905$ y las dos coordenadas alcanzan el umbral del $1\%$ en **$47$ pasos**.

<!--en:520e0613-->
- **Aumento brusco del número de pasos por encima de $\eta^\star$:** Bajar ligeramente a $\eta = 0.45$ exige solo $2$ pasos más ($49$ en total), mientras que subir ligeramente a $\eta = 0.49$ eleva el total a más del doble ($113$ pasos).

<!--en:9c5f5f8e-->
::: {.slide title="Número de condición κ de una función cuadrática"}

<!--en:369fb24d-->
[Análisis en la base de vectores propios]{.kicker}

<!--en:018a23dd-->
- **Modos propios desacoplados:** Para $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$ con valores propios $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$, la componente del error en la dirección de cada vector propio $\mathbf{v}_i$ se multiplica de forma independiente por $(1 - \eta\lambda_i)^t$.

<!--en:64bd6682-->
- **Límite de estabilidad global:** Para que todos los modos se contraigan, cada uno debe satisfacer $|1 - \eta\lambda_i| < 1$. El modo de mayor curvatura impone la restricción **$\eta < 2/\lambda_{\max}$**.

<!--en:b546660e-->
- **Número de condición $\kappa = \lambda_{\max}/\lambda_{\min}$:** Con $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$, el factor de contracción por paso en el peor caso es $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$. Por tanto, se necesitan **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** pasos.

<!--en:3ba3d9ca-->
::: {.slide title="Puntos críticos: predominio de los puntos de silla para d grande"}

<!--en:a864f85b-->
[Geometría no convexa]{.kicker}

<!--en:de5f0258-->
En cualquier punto crítico ($\nabla f(\mathbf{x}) = \mathbf{0}$), los valores propios de la hessiana $\mathbf{H} = \nabla^2 f(\mathbf{x})$ permiten clasificar la geometría local:

<!--en:7cd7cdfc-->
- **Mínimo local ($\mathbf{H} \succ \mathbf{0}$):** Los $d$ valores propios son estrictamente positivos.

<!--en:bbb81a1a-->
- **Máximo local ($\mathbf{H} \prec \mathbf{0}$):** Los $d$ valores propios son estrictamente negativos.

<!--en:99b4182e-->
- **Punto de silla:** Hay valores propios positivos y negativos (p. ej., en el origen para $z = x^2 - y^2$).

<!--en:694c6396-->
- **Rareza combinatoria de los mínimos con pérdida alta:** Si, con pérdida alta, los signos de los valores propios son aproximadamente independientes y equiprobables, la probabilidad de que los $d$ valores propios sean positivos es $\sim 2^{-d}$. Por tanto, la gran mayoría de los puntos críticos con pérdida alta son **puntos de silla**.

<!--en:7d69cbdc-->
::: {.slide title="Por qué el descenso de gradiente escapa de los puntos de silla estrictos"}

<!--en:2254ea91-->
[Escape de los puntos de silla]{.kicker}

<!--en:51809a55-->
- **Repulsión exponencial en los modos inestables:** En un punto de silla estricto con un valor propio negativo $\lambda = -\mu < 0$, cada paso de gradiente amplifica cualquier desplazamiento $c_t$ en la dirección correspondiente:
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$

<!--en:f614500b-->
- **Variedad estable de medida cero:** Con una tasa de aprendizaje suficientemente pequeña y una inicialización aleatoria con densidad, el descenso de gradiente evita converger al punto de silla con probabilidad $1$ (Lee et al., 2016).

<!--en:70cc3e66-->
- **Tiempo de escape logarítmico:** Pasar de una distancia inicial $\delta > 0$ de la cresta a una distancia $1$ requiere solo $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ pasos. El ruido de minilote puede apartar los iterados de la cresta incluso si $\delta = 0$.

<!--en:600960cb-->
::: {.slide title="Mesetas de activación frente a espectros de la hessiana con valores propios agrupados y atípicos"}

<!--en:74fc93cd-->
[Mesetas y espectros en redes neuronales]{.kicker}

<!--en:53449900-->
- **Mesetas de activación:** Las funciones no lineales que se saturan generan regiones planas extensas incluso sin puntos críticos. Para $f(x) = \tanh(x)$ en $x = 4$, la derivada es $f'(4) = 1 - \tanh^2(4) \approx 0.0013$. Por eso, el descenso de gradiente con $\eta = 1$ tarda $370$ pasos solo en pasar de $x = 4$ a $x = 2$.

<!--en:a5a6c253-->
- **Soluciones arquitectónicas:** Las redes modernas eliminan las mesetas de saturación mediante activaciones ReLU o GELU, capas de normalización como LayerNorm o BatchNorm y conexiones residuales.

<!--en:b5f2df5e-->
- **Espectro empírico de la hessiana:** Persiste un **mal condicionamiento** acusado. La gran mayoría de los valores propios se concentra cerca de cero y unos pocos valores atípicos son positivos y grandes. El mayor de ellos (la **agudeza** $\lambda_{\max}$) impone el límite de estabilidad $\eta < 2/\lambda_{\max}$.

<!--en:2567003f-->
::: {.slide title="Suavidad con constante L y lema de descenso"}

<!--en:93d69e5c-->
[Garantías para funciones no cuadráticas]{.kicker}

<!--en:b83f2c8f-->
- **Cota superior cuadrática (suavidad con constante $L$):** Si $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ en todo punto, se cumple $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$.

<!--en:47ef1e19-->
- **Lema de descenso ($\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$):**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$

<!--en:f6b484df-->
- **Descenso garantizado:** Con cualquier tasa $0 < \eta < 2/L$, cada paso desde un punto no crítico reduce estrictamente $f$. La mayor reducción garantizada en un paso es $\frac{\|\nabla f\|^2}{2L}$ y se obtiene con $\eta = 1/L$.

<!--en:086e89cd-->
::: {.slide title="Cómo selecciona la tasa de aprendizaje los mínimos según su agudeza"}

<!--en:787edb90-->
[Estabilidad lineal de los mínimos]{.kicker}

<!--en:7cc06f81-->
- **Filtro de curvatura:** Cerca de un mínimo $x^\star$ de curvatura $\lambda = f''(x^\star) > 0$, un paso multiplica aproximadamente el desplazamiento $x - x^\star$ por $1 - \eta\lambda$:
  - **Estable ($\lambda < 2/\eta$):** Como $|1 - \eta\lambda| < 1$, los iterados que parten suficientemente cerca convergen a $x^\star$.
  - **Inestable ($\lambda > 2/\eta$):** Como $1 - \eta\lambda < -1$, los iterados que parten cerca del mínimo y a cierta distancia de él se alejan hasta salir de su entorno.

<!--en:b20f8be8-->
- **Para $f(x) = x\cos(0.15\pi x)$:** Con $\eta = 0.5$ ($2/\eta = 4$), tanto el mínimo profundo y agudo ($f'' = 1.81$) como el mínimo poco profundo y plano ($f'' = 0.98$) son estables. Al aumentar la tasa a $\eta = 2.0$ ($2/\eta = 1$), el mínimo profundo se vuelve inestable (el factor local es $-2.62$) y la trayectoria del ejemplo converge al mínimo plano.

<!--en:5230d79b-->
::: {.slide title="Selección de mínimos por agudeza con η = 0.5 frente a η = 2.0"}

<!--en:acde40e1-->
[Demostración empírica]{.kicker}

<!--en:d7a6b308-->
- Desde $x_0 = 10$, al minimizar $f(x) = x\cos(0.15\pi x)$:
  - **$\eta = 0.5$ ($2/\eta = 4 > 1.81$):** La trayectoria converge rápidamente al mínimo profundo y más agudo en $x = 7.269$.
  - **$\eta = 2.0$ ($2/\eta = 1 < 1.81$):** El mínimo profundo es inestable ($1 - \eta f'' = -2.62$). La trayectoria sale bruscamente de su cuenca de atracción y converge al mínimo menos profundo y más plano, cerca de $x = -1.83$ ($f'' = 0.98 < 1$).

<!--en:998dde88-->
- **Principio clave:** Con la tasa de aprendizaje $\eta$, solo pueden atraer a los iterados cercanos los mínimos cuya **curvatura ($\lambda_{\max} \le 2/\eta$)** satisface el límite de estabilidad, independientemente de su profundidad.

<!--en:a8e66899-->
::: {.slide title="Aumento progresivo de la agudeza y borde de estabilidad"}

<!--en:da8a976d-->
[Dinámica de las redes neuronales]{.kicker}

<!--en:f98549cb-->
- En las redes neuronales que se entrenan mediante descenso de gradiente con lote completo, la agudeza de la hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ **aumenta de forma sostenida** a medida que disminuye la pérdida (**aumento progresivo de la agudeza**, Cohen et al., 2021).

<!--en:e5230551-->
- En un MLP de 25 parámetros con activación $\tanh$ que se ajusta a $y = \sin(3x)$, se calcula la hessiana exacta de $25 \times 25$ cada $500$ pasos para $10$ inicializaciones aleatorias:
  - En las ejecuciones que alcanzan el umbral, la agudeza normalizada $\frac{\lambda_{\max}}{2/\eta}$ sube hasta **$1.0$** ($\lambda_{\max} \approx 2/\eta$) y se mantiene cerca de ese valor durante el resto del entrenamiento.

<!--en:2c875903-->
::: {.slide title="Descenso no monótono en el borde de estabilidad" layout="tall-output"}

<!--en:b892d649-->
[Autoestabilización en 2/η]{.kicker}

<!--en:621b785e-->
- **Las $10$ inicializaciones aleatorias:** Con $\eta = 0.4$, la agudeza se estabiliza en $\lambda_{\max} \approx 5.0 = 2/0.4$. Con $\eta = 0.25$, en la mayoría de las ejecuciones sube más, hasta $\lambda_{\max} \approx 8.0 = 2/0.25$. En unas pocas, la red se ajusta antes a los datos y la agudeza queda justo por debajo del umbral. En esos casos, la pérdida aumenta en el $\approx 0\%$ de los pasos.

<!--en:61634499-->
- **¿Por qué no diverge la trayectoria?** Cuando $\lambda_{\max}$ supera momentáneamente $2/\eta$, crece la oscilación en la dirección del vector propio de mayor curvatura ($1 - \eta\lambda_{\max} \approx -1$) y la pérdida aumenta en el $\sim 50\%$ de los pasos. La interacción entre esa oscilación y las derivadas de tercer orden de la pérdida empuja el iterado hacia regiones más planas (Damian et al., 2023).

<!--en:f1709aa0-->
::: {.slide title="Método de Newton y límites de la inversión exacta de la hessiana"}

<!--en:f20fdef3-->
[Optimización de segundo orden]{.kicker}

<!--en:2102cae4-->
- **Paso de Newton ($\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$):** Multiplica la componente del gradiente en cada dirección propia por $1/\lambda_i$. Así, se reduce el número de condición ($\kappa \to 1$) y se alcanza el mínimo de cualquier función cuadrática definida positiva en $1$ paso.

<!--en:e2201d53-->
- **Por qué fallan los pasos exactos de Newton en el aprendizaje profundo:**
  1. **Memoria de orden $O(d^2)$ y costo de inversión de orden $O(d^3)$:** La matriz $\mathbf{H}$ tiene $10^{18}$ elementos cuando $d = 10^9$.
  2. **Atracción hacia los puntos de silla:** Los valores propios negativos $\lambda_i < 0$ invierten el signo del paso en las direcciones correspondientes y hacen que los iterados *asciendan* hacia puntos de silla o máximos.
  3. **Amplificación del ruido:** Al invertir estimaciones ruidosas de la curvatura cercanas a cero, la varianza entre minilotes aumenta drásticamente.

<!--en:6c1d068c-->
::: {.slide title="Precondicionamiento diagonal: cambio de escala de cada coordenada"}

<!--en:5e0396e7-->
[Cambio de escala de bajo costo según la curvatura]{.kicker}

<!--en:bf70c3dc-->
- El **descenso de gradiente precondicionado** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ usa una aproximación de $\mathbf{H}$ de costo $O(d)$, el precondicionador $\mathbf{P}$. Así se reduce el número de condición efectivo, que es el de $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$.

<!--en:1312c5d0-->
- **Precondicionamiento diagonal ($\mathbf{P} = \operatorname{diag}(\mathbf{H})$):**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$

<!--en:8248b32e-->
- En el valle alineado con los ejes ($\operatorname{diag}(\mathbf{H}) = (0.2, 4)$), cada coordenada se multiplica por $1 - \eta$ en cada paso y el número de condición se reduce ($\kappa = 20 \to 1$). El error relativo baja del $1\%$ en **$7$ pasos** con $\eta = 0.5$ ($0.5^7 \approx 0.0078$). Sin precondicionamiento, el tamaño de paso óptimo requiere $47$ pasos.

<!--en:e97a3476-->
::: {.slide title="Repaso de conceptos: condicionamiento, estabilidad y agudeza"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:14696181-->
Calcular la respuesta numérica exacta para cada caso:

<!--en:e48c33c7-->
1. **Número de condición y número de pasos:** Los valores propios de la hessiana de una función objetivo cuadrática van de $\lambda_{\min} = 0.05$ a $\lambda_{\max} = 10$. ¿Cuál es el límite de estabilidad de la tasa de aprendizaje $\eta_{\max}$ y cuál es el número de condición $\kappa$? Según la aproximación $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$, ¿cuántos pasos se necesitan para alcanzar un error relativo de $\epsilon = e^{-4} \approx 1.8\%$ con $\eta^\star$?

<!--en:f64231bc-->
2. **Predicción de la agudeza en el borde de estabilidad:** Si se aplica descenso de gradiente con lote completo a la red de 25 parámetros con activación $\tanh$ y tasa $\eta = 0.5$, ¿en qué valor se estabilizará la agudeza de la hessiana $\lambda_{\max}$ tras su aumento progresivo?

<!--en:351a2bed-->
3. **Dificultad del valle rotado:** Si se rota el valle $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ un ángulo de $45^\circ$, ¿cuánto valen los elementos diagonales $H_{11}, H_{22}$ de la hessiana rotada? ¿Cuál es el número de condición tras el precondicionamiento diagonal?

<!--en:557b98b6-->
**Respuestas:**

<!--en:babefb6b-->
1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**, **$\kappa = 10 / 0.05 = 200$** y **$t \approx \frac{200}{2} \times 4 = 400$ pasos**.

<!--en:03562ec1-->
2. La agudeza se estabiliza en el límite de estabilidad **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**.

<!--en:a57d0640-->
3. A $45^\circ$, los dos elementos diagonales coinciden: $H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$. Dividir por $\operatorname{diag}(\mathbf{H})$ solo multiplica $\eta$ por $1/2.1$, por lo que **$\kappa = 20$ se mantiene sin cambios**. Esta limitación motiva el uso de momentum (§{sec_momentum}) y del precondicionamiento con la matriz completa (§{sec_muon}).

<!--en:780920cf-->
::: {.slide title="Resumen: paisajes de optimización, condicionamiento y descenso de gradiente"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:75261ab7-->
| Concepto o fenómeno | Fórmula matemática | Escalado y estabilidad | Implicación práctica |

<!--en:ace98ed6-->
| **Límite de estabilidad para funciones cuadráticas** | $\eta < \frac{2}{\lambda_{\max}}$ | Si $\eta\lambda_{\max} \ge 2$, la componente en la dirección de mayor curvatura alterna de signo sin contraerse y diverge si se supera el umbral | El mayor valor propio atípico de la hessiana limita la tasa de aprendizaje global |

<!--en:74069387-->
| **Número de condición $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | Para alcanzar un error relativo de $\epsilon$ se necesitan $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ pasos con $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ | Ninguna tasa escalar $\eta$ puede acelerar el descenso más allá del ritmo que impone el mal condicionamiento del valle ($\kappa \gg 1$) |

<!--en:e241f550-->
| **Escape de un punto de silla estricto** | $c_{t+1} = (1 + \eta\mu)c_t$ ($\lambda = -\mu < 0$) | Con una inicialización aleatoria, el escape requiere $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ pasos | En dimensión alta, los puntos de silla estrictos no atrapan al descenso de gradiente |

<!--en:7fa69be4-->
| **Lema de descenso para funciones suaves con constante $L$** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | En puntos no críticos hay descenso estricto si $0 < \eta < 2/L$. El descenso garantizado es máximo con $\eta = 1/L$ | Acota el avance en un paso cuando $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ |

<!--en:8fdf881b-->
| **Borde de estabilidad** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | La agudeza se estabiliza cerca de $2/\eta$ y la pérdida desciende de forma no monótona | Una tasa de aprendizaje $\eta$ mayor selecciona cuencas de atracción más planas. El calentamiento dirige la trayectoria hacia regiones planas |

<!--en:4e0e3516-->
| **Precondicionamiento diagonal** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | En un valle alineado con los ejes, el número de condición se reduce a uno ($\kappa \to 1$) con $O(d)$ de memoria ($47 \to 7$ pasos) | Motiva el cambio de escala de cada coordenada durante el entrenamiento en AdaGrad, RMSProp y Adam |
