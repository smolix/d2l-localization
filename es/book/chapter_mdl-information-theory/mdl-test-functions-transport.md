<!--en:cf1ba284-->
# Funciones de prueba y transporte

<!--en:ba6476bb-->
Un modelo cuyas muestras no coinciden con los datos no aprende nada de una f-divergencia: sobre soportes disjuntos, todos los miembros de esa familia se reducen a una constante (:numref:`sec_mdl-f-divergences`), y una constante tiene gradiente nulo. Ese diagnóstico provino de un ejemplo extremo, dos masas puntuales. Las distribuciones reales suelen tener dispersión: dos gaussianas se solapan en todo el espacio porque sus colas nunca llegan a cero. ¿Basta un poco de solapamiento para recuperar el gradiente? Las f-divergencias también nos dejaron una carga práctica: como dependen de la razón de densidades $p/q$, que las muestras por sí solas no proporcionan, tuvimos que entrenar una red crítica solo para estimar la divergencia (:numref:`sec_mdl-f-gan-dual`). ¿Podemos comparar dos distribuciones únicamente a partir de muestras, sin ningún crítico?

<!--en:72dc0f38-->
Para responder a la primera pregunta con números, sean $P = \mathcal{N}(0, 1)$ la distribución de datos y $Q = \mathcal{N}(d, 1)$ el modelo, es decir, la misma curva de campana desplazada $d$ desviaciones estándar, donde $d$ es el único parámetro del modelo. A continuación, tras importar las bibliotecas necesarias, evaluamos las cinco comparaciones de la :numref:`tab_mdl-point-mass-table` sobre este par junto con sus pendientes respecto a $d$, que son los gradientes que recibiría el modelo durante el entrenamiento. Las fórmulas usadas en el código se deducen en la sección anterior y en esta; por ahora, centrémonos solo en los números impresos, a los que llamaremos la tabla inicial.

<!--en:5c8f20c6-->
Cuando las dos gaussianas están separadas media desviación estándar, las cinco pendientes se sitúan entre $0.1$ y $1$, de modo que cualquiera de estos objetivos entrenaría bien al modelo. Sin embargo, en $d = 8$, la divergencia de Jensen-Shannon ya se ha saturado en $0.693$ y la variación total en $1.000$ (las mismas constantes $\log 2$ y $1$ que vimos para masas puntuales disjuntas), y ambas pendientes han caído hasta aproximadamente $10^{-4}$. Las colas solapadas no las salvan. La divergencia KL conserva una pendiente robusta igual al propio $d$, pero solo porque un modelo gaussiano asigna densidad positiva a cada punto de datos; un generador implícito cuyas muestras yacen sobre una superficie de baja dimensión carece de tal densidad. Quedan así las dos distancias que seguían siendo informativas para masas puntuales. $\textrm{MMD}^2$ crece al principio, pero se estanca al llegar a $d = 8$, donde alcanza $1.155$ con una pendiente inferior a $10^{-4}$. Solo $W_1$ se mantiene lineal: es igual a $d$ y tiene pendiente $1$ para cualquier separación.

<!--en:2ac64249-->
Ni la MMD ni $W_1$ dependen de la razón de densidades $p/q$. En su lugar, la MMD compara cómo *promedian* $P$ y $Q$ una clase de funciones: los promedios se pueden estimar directamente a partir de muestras, y la elección de la clase de funciones determina cuán alejadas pueden estar dos distribuciones y seguir produciendo una señal útil. $W_1$ parte de una pregunta geométrica: ¿cuánta distancia debe recorrer la masa de probabilidad para transformar una distribución en la otra? Sorprendentemente, resulta ser también una comparación de promedios. Dos resultados estructuran el resto de esta sección. Sobre un conjunto fijo de características, la comparación de promedios admite una forma cerrada sin ninguna red auxiliar que entrenar. Por su parte, el costo mínimo de desplazar masa es igual a la mayor brecha entre promedios sobre funciones de pendiente a lo sumo uno, que es la dualidad en la que se basa la GAN de Wasserstein (:numref:`sec_gan_objectives`). En toda la sección, $P$ denota los datos y $Q$ el modelo, y trabajamos con ejemplos concretos en la recta real.

<!--en:acd77795-->
## Métricas integrales de probabilidad y MMD

<!--en:c14a36c7-->
### Clases de funciones de prueba

<!--en:58935604-->
La variación total es una métrica propiamente dicha, pero aun así se aplanó en la tabla inicial. Su forma variacional explica tanto por qué ocurrió eso como la manera de corregirlo: la variación total es la mayor discrepancia entre $P$ y $Q$ sobre la probabilidad de cualquier evento $A$ (:numref:`sec_mdl-tv-pinsker`), es decir, $\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Como la probabilidad de un evento es la esperanza de su función indicadora, la variación total es el supremo, tomado sobre una clase de funciones, de la diferencia entre dos promedios. Nada nos obliga a limitarnos a funciones indicadoras. Dada cualquier clase $\mathcal{G}$ de *funciones de prueba* $g$, la **métrica integral de probabilidad** (en inglés, integral probability metric, IPM) :cite:`Muller.1997` se define como

<!--en:9e6ee49b-->
Pensemos en $\mathcal{G}$ como un panel de auditores, cada uno de los cuales asigna una puntuación a los puntos del espacio; la IPM indica la mayor brecha en la puntuación promedio que cualquier auditor del panel pueda detectar. Todas las clases que consideramos son simétricas, es decir, $-g$ pertenece a $\mathcal{G}$ siempre que $g$ pertenezca a ella, de modo que la brecha es siempre no negativa y simétrica en $P$ y $Q$. Que la IPM se anule solo cuando $P = Q$, como promete la palabra «métrica», depende de si $\mathcal{G}$ es lo bastante rica para distinguir dos distribuciones distintas cualesquiera. El crítico de la :numref:`sec_mdl-f-gan-dual` desempeñaba un papel auditor similar, pero con una diferencia crucial: en la cota variacional $D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$, la conjugada convexa $f^*$ mantiene automáticamente bajo control a un crítico $T$ sin restricciones. En una IPM, $g$ se promedia directamente bajo $P$ y bajo $Q$, por lo que nada restringe a $g$ salvo su pertenencia a $\mathcal{G}$. Todo depende, por tanto, de elegir la clase adecuada.

<!--en:7f5ae241-->
Tres clases de funciones ocupan aquí el papel principal:

<!--en:71e2bcd7-->
- Las funciones acotadas con $|g| \leq \tfrac{1}{2}$ recuperan la variación total. Una función indicadora menos $\tfrac{1}{2}$ satisface esta cota, la constante se cancela en la diferencia de promedios y $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$ alcanza el supremo.

<!--en:47ad212c-->
- Las funciones lineales en un conjunto fijo de características dan lugar a la **discrepancia máxima de medias** (en inglés, maximum mean discrepancy, MMD) :cite:`Gretton.Borgwardt.Rasch.ea.2012`, que construimos a continuación.

<!--en:7458ca3c-->
- Las funciones con pendiente como máximo uno producen la distancia de Wasserstein, que estudiamos en detalle en la :numref:`sec_mdl-optimal-transport`.

<!--en:0a9528e8-->
¿Por qué no elegir siempre la mayor clase $\mathcal{G}$ posible? Una clase útil debe satisfacer dos requisitos contrapuestos, y hacer $\mathcal{G}$ demasiado grande rompe el primero. En primer lugar, los promedios muestrales deben seguir fielmente las esperanzas verdaderas. Aunque las muestras permiten estimar esperanzas directamente sin necesidad de una razón de densidades, un panel de auditores demasiado rico siempre encontrará brechas espurias entre muestras finitas. Por ejemplo, dos muestras independientes de $1{,}000$ puntos extraídas de la *misma* distribución continua no comparten ningún punto. La función indicadora de la primera muestra promedia $1$ en la primera muestra y $0$ en la segunda, de modo que la variación total empírica es $1$ independientemente de si $P$ y $Q$ son idénticas. Para evitarlo, $\mathcal{G}$ debe ser lo bastante pequeña o suave como para excluir funciones tan abruptas.

<!--en:3042f47c-->
En segundo lugar, la brecha debe seguir creciendo a medida que $P$ y $Q$ se alejan, lo que exige que $\mathcal{G}$ contenga funciones que crezcan con la distancia. La variación total no tiene ninguna: como sus funciones de prueba están acotadas por $\tfrac{1}{2}$, su brecha nunca puede superar $1$. La mayor discrepancia se produce en el evento $\{p > q\}$, que para las dos gaussianas de la tabla inicial es la semirrecta $x < d/2$. Al calcular la probabilidad de esa semirrecta bajo ambas gaussianas se obtiene $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, donde $\Phi$ es la función de distribución acumulada (en inglés, cumulative distribution function, CDF) normal estándar. Ese valor alcanza $0.954$ en $d = 4$ y se encuentra a menos de $10^{-4}$ de $1$ en $d = 8$. Una vez que una función escalón separa casi por completo las dos curvas de campana, alejarlas aún más apenas altera la puntuación. La variación total incumple ambos requisitos, y evaluaremos nuestras dos clases siguientes frente a ambos.

<!--en:ea07253b-->
### Características medias y núcleos

<!--en:de983e31-->
Construyamos una clase mejor desde cero, partiendo del panel de auditores más pequeño posible y probando cada paso con un único par: $P = \mathcal{N}(0, 1)$ frente a $Q = \mathcal{N}(0, 4)$, que comparten la misma media pero difieren en varianza.

<!--en:a723c7ac-->
Empecemos por la opción más sencilla: las funciones de prueba lineales $g(x) = w\, x$ con $|w| \leq 1$. Aquí $\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$, por lo que al tomar el supremo sobre $|w| \leq 1$ obtenemos $|\mathbb{E}_P X - \mathbb{E}_Q X|$, la distancia entre ambas medias. Ese panel es ciego a la varianza y en el par de prueba devuelve $0$.

<!--en:611c687f-->
Para captar tanto la dispersión como la ubicación, añadimos una segunda característica. Definimos el mapa de características $\boldsymbol{\varphi}(x) = (x, x^2)$ y tomamos combinaciones lineales $g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ con $\|\mathbf{w}\| \leq 1$. Si escribimos $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ para la *característica media* de $P$ (y análogamente $\mathbf{m}_Q$ para $Q$), la brecha entre promedios es $\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$. Por la desigualdad de Cauchy-Schwarz, el máximo de una función lineal sobre la bola unitaria es la norma euclidiana de su vector de coeficientes:

<!--en:d370aecb-->
Así, la MMD es la distancia entre los vectores de características medios de $P$ y $Q$, y el supremo ha desaparecido por completo. En el par de prueba, las características medias son $\mathbf{m}_P = (0, 1)$ y $\mathbf{m}_Q = (0, 4)$, lo que da $\textrm{MMD}^2 = 0^2 + 3^2 = 9$: ahora la comparación detecta diferencias tanto en las medias como en los segundos momentos.

<!--en:f7bcd665-->
A continuación, desarrollamos la norma al cuadrado. Como el producto de dos esperanzas es igual a la esperanza del producto sobre realizaciones independientes, podemos escribir $\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$ para $x, x' \sim P$ independientes. Al hacer lo mismo para $y, y' \sim Q$ independientes y para el término cruzado obtenemos $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle + \mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle - 2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$. Observemos que las características $\boldsymbol{\varphi}(x)$ nunca aparecen solas, sino únicamente sus productos internos. Al definir la **función núcleo** (en inglés, kernel) $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$, obtenemos

<!--en:e9f8e003-->
Esta expresión tiene una lectura geométrica inmediata: los dos primeros términos miden la similitud promedio *dentro* de $P$ y *dentro* de $Q$, mientras que el tercero mide la similitud *entre* ambas. Cuando las muestras de $P$ y $Q$ se entremezclan, las similitudes intramuestrales y entre muestras coinciden y los tres términos se cancelan; cuando se separan en clústeres distintos, dominan los términos internos. Nuestro primer paso corresponde al *núcleo lineal* $k(x, x') = x x'$, y el segundo al *núcleo cuadrático* $k(x, x') = x x' + x^2 x'^2$.

<!--en:abaae335-->
Incluso el núcleo cuadrático mantiene un punto ciego: dos distribuciones cualesquiera con la misma media y la misma varianza tienen distancia cero. Añadir $x^3$, luego $x^4$ y así sucesivamente no tendría fin. El paso decisivo consiste, por tanto, en elegir el núcleo directamente como medida de similitud, sin escribir nunca una lista finita de características. El *núcleo RBF* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ considera similares dos puntos cuando se encuentran a una distancia del orden de una *escala de longitud* (en inglés, length scale) $\ell$ o menor. Aunque lo elegimos directamente, sigue siendo un producto interno de características: al factorizarlo como $e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ y desarrollar el último factor en serie de potencias se revela un producto interno sobre infinitas características $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ para $j = 0, 1, 2, \ldots$, que son monomios amortiguados de todos los órdenes con pesos que decaen rápidamente. Nuestro panel contiene ahora infinitos auditores, pero evaluar su veredicto sigue requiriendo únicamente los tres promedios de la :eqref:`eq_mdl-mmd2`. En $\mathbb{R}^n$, basta con sustituir $(x - x')^2$ por $\|x - x'\|^2$ y nada más cambia.

<!--en:fdf78b6e-->
Con este núcleo no queda ningún punto ciego: $\textrm{MMD}(P, Q) = 0$ si y solo si $P = Q$ :cite:`Gretton.Borgwardt.Rasch.ea.2012`, lo que convierte a la MMD con núcleo RBF en una verdadera métrica. Los núcleos con esta propiedad se denominan *característicos*; los núcleos lineal y cuadrático no lo son.

<!--en:97a5dc91-->
Para distribuciones gaussianas, podemos evaluar en forma cerrada las esperanzas con núcleo RBF. Si $Z \sim \mathcal{N}(\mu, s^2)$, una integral gaussiana estándar da

<!--en:c42c8d9d-->
Como la diferencia de dos gaussianas independientes vuelve a ser gaussiana con la suma de sus varianzas, podemos leer de inmediato los tres términos de la :eqref:`eq_mdl-mmd2`. En nuestro par de prueba $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(0, 4)$ con $\ell = 1$, las diferencias $x - x'$, $y - y'$ y $x - y$ tienen todas media cero y varianzas $2$, $8$ y $5$, lo que produce $\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. Para las dos gaussianas desplazadas de la tabla inicial, la misma integral da $\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (ejercicio :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`a). Para las masas puntuales de la :numref:`tab_mdl-point-mass-table`, no hay ningún promedio que calcular y la :eqref:`eq_mdl-mmd2` da directamente $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$, lo que coincide con la cuarta fila de esa tabla. En ambos casos, solo el término cruzado depende de $d$, y decae rápidamente en cuanto $d$ supera unas pocas escalas de longitud. La brecha, por tanto, se aplana e incumple nuestro segundo requisito: un auditor RBF es suave, pero miope.

<!--en:0ee0f0d4-->
### Estimación a partir de muestras

<!--en:4a747d74-->
Donde un núcleo brilla es en nuestro primer requisito: la estimación fiable a partir de muestras. Dadas muestras finitas de $P$ y $Q$, cada esperanza de la :eqref:`eq_mdl-mmd2` se convierte en un promedio sobre pares de puntos. Para obtener un estimador insesgado :cite:`Gretton.Borgwardt.Rasch.ea.2012`, omitimos los términos diagonales que emparejan un punto consigo mismo, pues de lo contrario sesgarían al alza los promedios dentro de cada muestra. A continuación, evaluamos este estimador sobre $N = 1{,}000$ extracciones de $\mathcal{N}(0, 1)$ y $1{,}000$ extracciones de $\mathcal{N}(0, 4)$ con los núcleos lineal, cuadrático y RBF, cuyos valores poblacionales, que acabamos de calcular, son $0$, $9$ y $0.094$. Para el núcleo RBF, probamos además otros dos pares: una segunda muestra independiente de $\mathcal{N}(0, 1)$ (valor poblacional $0$) y una muestra desplazada de $\mathcal{N}(0.5, 1)$ (valor poblacional $0.047$ en la tabla inicial). El objetivo es comprobar cuán de cerca siguen las estimaciones muestrales a estos valores poblacionales.

<!--en:bcfb3752-->
El núcleo lineal devuelve un número cercano a cero porque ambas medias coinciden. En concreto, su estimación insesgada es igual al cuadrado de la diferencia entre las dos medias muestrales menos una estimación de la varianza de esa diferencia, aproximadamente $(1 + 4)/1{,}000 = 0.005$; como resultado, rara vez baja mucho por debajo de $-0.005$, mientras que aproximadamente una ejecución de cada veinte supera $+0.015$. El núcleo cuadrático se sitúa cerca de $9$, con una variación de unos $3$, porque las cuartas potencias amplifican el ruido de muestreo. Con el núcleo RBF, la estimación es de aproximadamente $0.094 \pm 0.03$ para el par con varianza distinta y de $0.047 \pm 0.02$ para el par con media desplazada, por lo que el error de muestreo puede representar una fracción apreciable de la señal. Sin embargo, entre dos muestras independientes de la *misma* distribución $\mathcal{N}(0, 1)$, la estimación RBF es notablemente ajustada y se mantiene a unas pocas milésimas de cero (aunque en ocasiones cae ligeramente por debajo) porque los errores de muestreo de primer orden de los tres promedios se cancelan entre sí. Allí donde la variación total arrojaba una brecha espuria de $1$ entre dos muestras de la misma distribución, el núcleo RBF no ve ninguna.

<!--en:ba61cbad-->
En resumen, el estimador RBF tiene un error relativamente grande al medir una brecha distinta de cero, pero una precisión extraordinaria cuando $P = Q$. Eso lo convierte en una potente *prueba de dos muestras* (en inglés, two-sample test): con $1{,}000$ puntos por muestra, un valor de $\textrm{MMD}^2$ con núcleo RBF de apenas unas pocas centésimas constituye un fuerte indicio de que las dos distribuciones difieren, obtenido sin entrenar ningún crítico ni evaluar una sola densidad.

<!--en:f9a67e01-->
### La función testigo

<!--en:df6f7e84-->
Como una IPM se define como un supremo, resulta natural preguntarse qué función de prueba alcanzó realmente la brecha máxima. En la MMD, el supremo de la :eqref:`eq_mdl-mmd-features` se alcanza en $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$. La función de prueba resultante, conocida como la **función testigo** (en inglés, witness), es $g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$, que de nuevo solo requiere evaluaciones del núcleo. Para nuestras gaussianas desplazadas $\mathcal{N}(0, 1)$ y $\mathcal{N}(0.5, 1)$, ambas densidades son simétricas respecto a $x = 0.25$, de modo que la función testigo poblacional cambia de signo justo en $0.25$. A continuación, estimamos la función testigo a partir de nuestras muestras sobre una cuadrícula y la representamos junto con las dos densidades. También imprimimos $\mathbb{E}_P g - \mathbb{E}_Q g$ para la función testigo sin escalar $g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$, que es igual a $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$, estimada aquí incluyendo los pares de cada punto consigo mismo.

<!--en:fe350ea2-->
Como era de esperar, la función testigo es positiva donde $P$ tiene mayor densidad y negativa donde $Q$ tiene mayor densidad, y cruza por cero cerca de $x = 0.25$ (con $1{,}000$ puntos por muestra, el cruce fluctúa una o dos décimas entre ejecuciones). La brecha impresa coincide con la estimación insesgada de la celda anterior con una diferencia de unos $0.001$, y esa pequeña discrepancia procede de los pares de cada punto consigo mismo.

<!--en:02706763-->
Las colas de la gráfica de la función testigo revelan algo aún más importante que el cruce por cero. Para reducir la brecha $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$, un modelo generativo debe empujar cada una de sus muestras cuesta arriba a lo largo de $g$, de modo que la pendiente de la función testigo en una muestra del modelo es la señal de gradiente que esa muestra recibe. Entre las dos curvas de campana, la función testigo es pronunciada y ejerce una fuerte atracción hacia los datos. Sin embargo, a unas pocas escalas de longitud hacia las colas, la función testigo se aplana hasta cero y deja casi sin gradiente a cualquier muestra lejana del modelo. Estamos viendo la columna de $\textrm{MMD}^2$ de la tabla inicial desde la perspectiva de una sola muestra.

<!--en:62baba5f-->
La MMD con núcleo fijo desempeña, por tanto, dos papeles distintos en la práctica: como prueba no paramétrica de dos muestras y como objetivo de entrenamiento para modelos generativos que evita la optimización adversarial :cite:`Li.Swersky.Zemel.2015`. Por ejemplo, la distancia Kernel Inception empleada para evaluar generadores de imágenes (:numref:`sec_dcgan`) es el estimador insesgado de la MMD aplicado a características profundas de imágenes con un núcleo cúbico. Elegir con cuidado la escala de longitud $\ell$ resulta esencial: con $\ell = 1$, la pendiente en $d = 8$ cayó a $7 \times 10^{-5}$ (el ejercicio :exref:`ex_mdl-divergences-distances-q-mathcaln-delta`b explora escalas mayores). En la práctica, suele fijarse $\ell$ igual a la mediana de las distancias entre pares de muestras o se suman núcleos RBF en múltiples escalas de longitud, estrategia que se emplea al entrenar un *generador* de GAN con MMD en la :numref:`sec_gan_objectives`.

<!--en:6da0e5db-->
## Transporte óptimo y distancia de Wasserstein

<!--en:df8d0bff-->
Una columna de la tabla inicial nunca se aplanó. $W_1$ mantuvo una pendiente
constante de $1$ porque incorpora la geometría del espacio subyacente, algo
que las f-divergencias ignoran y que un núcleo fijo solo percibe de forma
local. Con $W_1$, la masa puntual $\delta_{0.01}$ está cerca de $\delta_0$
porque su masa solo debe recorrer una distancia de $0.01$. La idea se remonta
a 1781, cuando Gaspard Monge se preguntó cómo trasladar un montón de tierra a
un foso de igual volumen con el menor trabajo total posible. Ese trabajo
mínimo ofrece una medida natural de cuán alejadas están dos distribuciones.

<!--en:62e979c0-->
### Planes de transporte

<!--en:e63a891a-->
Consideremos dos distribuciones discretas con soporte en los seis puntos
$0, 1, \ldots, 5$ de la recta real, con $P$ concentrada a la izquierda y $Q$
a la derecha, como muestra el panel superior izquierdo de la
:numref:`fig_mdl-ot-transport-plan`. Para transformar $P$ en $Q$, debemos
especificar cuánta masa se desplaza desde cada origen $x$ hacia cada destino
$y$. Un *plan de transporte* de este tipo es una distribución conjunta
$\gamma$ sobre pares $(x, y)$ cuyas marginales son $P$ y $Q$: la masa total
que sale de cada $x$ es igual a $P(x)$, y la masa total que llega a cada $y$
es igual a $Q(y)$. En teoría de la probabilidad, un plan de transporte también
se denomina *acoplamiento* (en inglés, coupling) de $P$ y $Q$. La
**distancia de Wasserstein-1** (también conocida como distancia del movimiento
de tierra; en inglés, earth mover's distance) es la distancia esperada mínima
recorrida sobre todos los planes válidos. Si denotamos por $\Pi(P, Q)$ el
conjunto de todos los acoplamientos de $P$ y $Q$ en $\mathbb{R}^n$ con
primeros momentos finitos,

<!--en:7ac359f7-->
El subíndice $1$ indica la primera potencia de la distancia; enseguida
veremos la versión con distancia al cuadrado, $W_2$. Entre dos masas
puntuales $\delta_0$ y $\delta_d$ solo existe un plan posible, que traslada
toda la masa de $0$ a $d$, de modo que $W_1(\delta_0, \delta_d) = |d|$, con
gradiente $\pm 1$ para $d \neq 0$. En el caso de las dos gaussianas
desplazadas de la tabla inicial, trasladar cada punto en $d$ constituye un
plan válido de costo $d$, y ningún plan puede mejorarlo porque
$\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ para todo
acoplamiento $\gamma$. En ambos casos, $W_1$ recupera la propia separación
$d$ y ofrece la señal de gradiente limpia de la que carecen las
f-divergencias.

<!--en:ea3eaca1-->
![Transporte en la recta. Arriba a la izquierda: un plan de transporte entre dos distribuciones sobre seis puntos; cada banda traslada masa desde un punto de $P$ (arriba) hasta un punto de $Q$ (abajo), con una anchura proporcional a la masa desplazada. Abajo a la izquierda: las CDF de $P$ y $Q$; el área sombreada entre ellas es $1.7$. Derecha: para dos masas puntuales separadas por $d$, la divergencia de Jensen-Shannon (en nats) permanece plana en $\log 2$, mientras que $W_1$ (en unidades de $x$) crece linealmente con $d$.](../img/mdl-it-ot-transport-plan.svg)

<!--en:56cebc27-->
### Dualidad de Kantorovich-Rubinstein

<!--en:b28f6b41-->
Como receta computacional, la :eqref:`eq_mdl-w1-primal` parece intimidante:
minimiza sobre distribuciones conjuntas $\gamma$, que resultan incómodas
incluso de parametrizar a partir de muestras. Sin embargo, en conjuntos
finitos de puntos se trata de un problema de optimización conocido: un
programa lineal. Las incógnitas son los elementos del plan, y tanto el costo
de transporte como las restricciones marginales son lineales en esos
elementos. Todo programa lineal tiene un problema *dual* que maximiza sobre
los multiplicadores de sus restricciones (véase la
:numref:`subsec_mdl-dual-problem`). En el transporte óptimo, el dual sustituye
la búsqueda sobre distribuciones conjuntas por la maximización sobre una sola
función, y esa reformulación es lo que hace que $W_1$ resulte práctica en
aprendizaje profundo.

<!--en:48bd65fc-->
**Proposición (dualidad de Kantorovich-Rubinstein).** *Para distribuciones $P$
y $Q$ en $\mathbb{R}^n$ con primeros momentos finitos,*

<!--en:fdaf3b32-->
*donde el supremo se toma sobre todas las funciones 1-Lipschitz $g$, es decir,
tales que $|g(x) - g(y)| \leq \|x - y\|$ para todo $x, y$.*

<!--en:55b965d2-->
Un ínfimo sobre acoplamientos se ha convertido en un supremo sobre una sola
función de prueba: $W_1$ es precisamente la IPM de la
:eqref:`eq_mdl-ipm-def` sobre funciones con pendiente a lo sumo $1$, la
tercera clase que anunciamos antes. Un auditor 1-Lipschitz no puede dar
saltos bruscos, así que no puede memorizar puntos individuales de la muestra
como hace una función indicadora. Al mismo tiempo, a diferencia de las
funciones acotadas o los núcleos RBF, puede crecer sin límite, lo que cumple
nuestro segundo requisito. En las dos gaussianas desplazadas de la tabla
inicial, por ejemplo, $g(x) = -x$ es 1-Lipschitz y tiene esperanza $0$ bajo
$P$ y $-d$ bajo $Q$, con lo que alcanza una brecha de $d = W_1(P, Q)$. Mejor
aún, su gradiente apunta hacia los datos con magnitud $1$ en todas partes,
sin importar cuán lejos se encuentre una muestra del modelo respecto a los
datos.

<!--en:b4d4c1bf-->
Como una red neuronal puede aproximar una función de prueba de este tipo, la
**WGAN** :cite:`Arjovsky.Chintala.Bottou.2017` entrena directamente la
función objetivo dual de la :eqref:`eq_mdl-kr-dual`, empleando en el papel
de $g$ un crítico neuronal restringido a ser aproximadamente 1-Lipschitz. La
:numref:`sec_gan_objectives` compara este objetivo con otras pérdidas
adversariales y entrena un crítico de este tipo cuya pendiente se atrae
hacia uno mediante una penalización del gradiente. La
:numref:`sec_gan_convergence` muestra por qué las variantes posteriores
centran en cambio sus penalizaciones en cero: una penalización que favorece
la pendiente unitaria sigue empujando a un generador que ya coincide con los
datos, mientras que una centrada en cero solo mantiene pequeño el gradiente
del crítico en las muestras y no impone ninguna restricción de Lipschitz.
Conviene tener presente que, cuando un crítico es solo aproximadamente
Lipschitz y se limita a una arquitectura neuronal, la puntuación que devuelve
ya no es exactamente $W_1$.

<!--en:676af8d2-->
### Transporte en la recta

<!--en:8e8faf6f-->
Demostramos la dualidad de Kantorovich-Rubinstein en una dimensión, donde el
argumento proporciona además una fórmula en forma cerrada que no requiere
optimización alguna; :citet:`Peyre.Cuturi.2019` presentan la demostración en
dimensiones superiores. La intuición consiste en contar cuánta masa cruza
cada punto $t \in \mathbb{R}$. A la izquierda de $t$ (incluido $t$), $P$
contiene una masa $F_P(t)$ y $Q$ contiene una masa $F_Q(t)$, de modo que
cualquier plan de transporte válido debe trasladar al menos
$|F_P(t) - F_Q(t)|$ de masa a través de $t$. Además, una porción desplazada
de $x$ a $y$ cruza cada punto $t$ comprendido entre $x$ y $y$, por lo que su
distancia $|x - y|$ coincide con la longitud del intervalo de puntos que
atraviesa. Al sumar sobre todas las porciones, el costo total de transporte
resulta ser la integral en $t$ de la masa total que cruza $t$.

<!--en:02e24dd9-->
**Proposición ($W_1$ en la recta).** *Para distribuciones $P$ y $Q$ en
$\mathbb{R}$ con CDF $F_P$, $F_Q$ y primeros momentos finitos,*

<!--en:fbeadf87-->
*de modo que la dualidad de Kantorovich-Rubinstein se cumple en la recta real.*

<!--en:e6036242-->
**Demostración.** *Paso 1: Todo plan cuesta al menos el área entre las CDF.*
Para $(X, Y) \sim \gamma$, escribimos
$|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$.
Como el integrando es no negativo, podemos intercambiar la esperanza y la
integración:

<!--en:7addd8a0-->
El paso clave consiste en simplificar la diferencia dentro de la última
integral. Al sumar y restar $\gamma(X \leq t, Y \leq t)$ obtenemos
$\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$,
ya que $\gamma$ tiene marginales $P$ y $Q$. Por tanto, todo plan de
transporte cuesta al menos $\int |F_P - F_Q|$.

<!--en:7ed0c138-->
*Paso 2: Un plan alcanza esta cota inferior.* Emparejamos directamente los
cuantiles: enviamos la décima parte más baja de $P$ a la décima parte más
baja de $Q$, y así sucesivamente a lo largo de la recta. Formalmente, sea $U$
una variable uniforme en $(0, 1)$ y definamos $X = F_P^{-1}(U)$ y
$Y = F_Q^{-1}(U)$, donde la función cuantil
$F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ para $\lambda \in (0, 1)$
cumple $F^{-1}(\lambda) \leq t$ si y solo si $\lambda \leq F(t)$. Esto define
un acoplamiento válido porque $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$ y
lo mismo ocurre para $Y$. Lo llamamos el *plan monótono*, ya que $X$ y $Y$
crecen a la vez. Bajo este acoplamiento,
$\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ y
$\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$. En cada $t$, al
menos una de estas dos probabilidades es cero, lo que significa que el plan
monótono nunca envía masa en ambas direcciones a través de un mismo punto. La
desigualdad del paso 1 se cumple entonces con igualdad, de modo que el costo
mínimo de transporte coincide con el área entre las CDF.

<!--en:3f1db409-->
*Paso 3: Ninguna función de prueba 1-Lipschitz supera a ningún plan.* Este
argumento de *dualidad débil* vale en cualquier dimensión. Para toda función
1-Lipschitz $g$ y todo acoplamiento $\gamma$, se cumple
$g(x) - g(y) \leq \|x - y\|$ punto a punto; al tomar la esperanza bajo
$\gamma$ obtenemos de inmediato
$\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$
(compárese con la dualidad débil de la :numref:`subsec_mdl-dual-problem`).

<!--en:6d8fa4e2-->
*Paso 4: Una función de prueba 1-Lipschitz alcanza el área.* Basta considerar
funciones de la forma $g(x) = g(0) + \int_0^x g'(t)\, dt$ con $|g'| \leq 1$:
toda función $g$ de este tipo es 1-Lipschitz, y el paso 3 ya acota a todas
las demás. La constante $g(0)$ se cancela en
$\mathbb{E}_P[g] - \mathbb{E}_Q[g]$. Si reescribimos
$\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$
e intercambiamos la esperanza y la integración (lo cual justifica el teorema
de Fubini de la :numref:`sec_mdl-integral_calculus`, dados los primeros
momentos finitos), obtenemos

<!--en:f843a4f9-->
Al elegir $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$, el segundo
miembro se convierte en $\int |F_P(t) - F_Q(t)|\, dt$. Combinando los cuatro
pasos, el supremo sobre las funciones 1-Lipschitz es al menos el área (paso
4) y como máximo el costo mínimo de un plan (paso 3), que coincide con el
área (pasos 1 y 2). $\blacksquare$

<!--en:482e27b2-->
En la recta real, pues, $W_1$ es el área entre las dos CDF y, para dos
muestras del mismo tamaño, se reduce a la diferencia absoluta media de los
valores ordenados (ejercicio
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`a). Resulta notable que
un programa lineal completo se reduzca con tanta limpieza. Comprobemos esta
reducción en el ejemplo de seis puntos de la
:numref:`fig_mdl-ot-transport-plan`. En los cinco intervalos entre átomos
adyacentes, las diferencias entre las CDF son $0.25$, $0.35$, $0.5$, $0.35$ y
$0.25$, que suman $1.7$, el área sombreada de la figura. El código siguiente
calcula $W_1$ de tres maneras: sumando las cinco diferencias de las CDF,
resolviendo el programa lineal de $36$ variables sobre matrices de transporte
de $6 \times 6$ con sumas por filas $p$ y sumas por columnas $q$, y
construyendo el plan monótono del paso 2 (donde cada ruta traslada el
solapamiento de los intervalos de cuantiles correspondientes) para evaluar su
costo. Por último, comprueba si el programa lineal devolvió el plan monótono.

<!--en:3c91e9d7-->
Los tres métodos coinciden en $W_1 = 1.7$: sumar cinco diferencias entre las
CDF da exactamente el mismo resultado que resolver un programa lineal de $36$
variables. Sin embargo, la última línea depara una pequeña sorpresa: el
programa lineal no devolvió el plan monótono. En su lugar, encontró un plan
distinto con exactamente el mismo costo, que tampoco mueve masa hacia la
izquierda.

<!--en:cd005b0d-->
Por tanto, el plan óptimo para $W_1$ no es único aquí, y el motivo salta a la
vista. Como $F_P \geq F_Q$ en toda la recta, ninguna masa necesita desplazarse
hacia la izquierda. Para *cualquier* plan que mueva masa solo hacia la derecha
($y \geq x$), se cumple $|x - y| = y - x$, de modo que su costo total es igual
a la diferencia de las dos medias, $3.35 - 1.65 = 1.7$, sin importar cómo se
crucen las rutas. El plan monótono representado en la figura es solo uno entre
muchos planes igualmente óptimos.

<!--en:8efc7206-->
Dos herramientas que aparecen en otras partes del libro sustituyen la
distancia absoluta por su cuadrado: la distancia de Fréchet Inception para
evaluar generadores de imágenes (véase la :numref:`sec_dcgan`) y el
transporte óptimo por minilotes en el flow matching, que empareja ruido con
datos minimizando la distancia al cuadrado (véase la
:numref:`sec_mdl-flow-matching-transport`). La **distancia de Wasserstein-2**
promedia la distancia al cuadrado y extrae luego la raíz cuadrada:
$W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$.
Con un costo cuadrático, cruzar dos bandas de transporte siempre cuesta
estrictamente más que descruzarlas, de modo que en la recta el plan monótono
pasa a ser el *único* óptimo (ejercicio
:exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d). Entre dos gaussianas
unidimensionales con medias $\mu_1, \mu_2$ y desviaciones estándar
$\sigma_1, \sigma_2$, adopta la forma sencilla
$W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ (ejercicio
:exref:`ex_mdl-test-functions-transport-w2-gaussians`a). La distancia de
Fréchet Inception es el equivalente multivariante de esta fórmula aplicado a
gaussianas ajustadas a características de imágenes, con matrices de covarianza
en lugar de varianzas.

<!--en:9b825899-->
### Regularización entrópica e iteraciones de Sinkhorn

<!--en:d4fd933b-->
Esta subsección se puede omitir en una primera lectura. Más allá de una
dimensión, en general no existe una fórmula en forma cerrada con las CDF, y
el programa lineal sobre $N$ puntos en cada lado tiene $N^2$ variables. La
manera habitual de lograr un transporte óptimo rápido y diferenciable es la
**regularización entrópica** :cite:`Cuturi.2013`: dadas una matriz de costos
$\mathbf{C}$ y una intensidad de regularización $\varepsilon > 0$, añadimos
$\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ al costo de
transporte $\sum_{ij} \gamma_{ij} C_{ij}$. Como todo plan válido satisface
$\sum_{ij}\gamma_{ij} = 1$, este término adicional equivale a $-\varepsilon$
por la entropía de $\gamma$ más una constante; así se penalizan los planes
que concentran toda su masa en unas pocas rutas muy marcadas. La
regularización entrópica convirtió el transporte óptimo en una función de
pérdida práctica para el aprendizaje profundo, lo que permitió entrenar
modelos generativos directamente con costos de transporte regularizados
:cite:`Genevay.Peyre.Cuturi.2018`.

<!--en:f28246a0-->
Sorprendentemente, el problema regularizado se resuelve casi en forma cerrada.
Si formamos el lagrangiano (véase la :numref:`subsec_mdl-dual-problem`) con
un multiplicador $\xi_i$ para cada restricción de suma por filas
$\sum_j \gamma_{ij} = p_i$ y un multiplicador $\zeta_j$ para cada restricción
de suma por columnas $\sum_i \gamma_{ij} = q_j$, e igualamos a cero la
derivada respecto a $\gamma_{ij}$, obtenemos
$C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, o bien
$\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$. Cada ruta
traslada una masa que decae exponencialmente según cuánto supera su costo
$C_{ij}$ a $\xi_i + \zeta_j$, en unidades de $\varepsilon$.
En forma matricial,

<!--en:4fe4f3a8-->
donde $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ y
$\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ son vectores positivos de
escala. El plan regularizado es el *núcleo de Gibbs* $\mathbf{K}$ (una matriz
de pesos positivos, sin relación con los núcleos de la MMD), reescalado fila
por fila y columna por columna. Solo falta hallar $\mathbf{a}$ y
$\mathbf{b}$, y cada conjunto de restricciones marginales determina uno de
ellos: con $\mathbf{b}$ fijo, asignar
$\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$ (elemento a elemento)
impone las sumas por filas $\mathbf{p}$; con $\mathbf{a}$ fijo, asignar
$\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ impone las sumas por
columnas $\mathbf{q}$.

<!--en:9149ad5e-->
Las **iteraciones de Sinkhorn** alternan estas dos actualizaciones, primero
$\mathbf{b}$ y luego $\mathbf{a}$, hasta que ambas marginales coinciden. Tras
actualizar $\mathbf{a}$, las sumas por filas son exactas, así que nos
detenemos en cuanto las sumas por columnas coinciden con $\mathbf{q}$ dentro
de una tolerancia de $10^{-9}$. Cada paso requiere solo dos productos
matriz-vector, lo que hace que el algoritmo sea rápido en las GPU y trivial de
diferenciar. A continuación presentamos el *costo entrópico*, es decir, el
costo de transporte $\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ del plan
regularizado (sin la penalización entrópica). Cuando $\varepsilon \to 0$, este
costo se aproxima al óptimo exacto sin regularizar, pero la convergencia se
ralentiza drásticamente :cite:`Peyre.Cuturi.2019` y los elementos de
$\mathbf{K}$ pueden sufrir subdesbordamiento; por ello, las implementaciones
de producción trabajan en espacio logarítmico sobre $\log \mathbf{a}$ y
$\log \mathbf{b}$ (ejercicio
:exref:`ex_mdl-divergences-distances-sinkhorn-divergences`b).

<!--en:cbf52298-->
Para ver cuán pequeño debe ser $\varepsilon$ y cuán costoso resulta un valor
pequeño de $\varepsilon$, aplicamos Sinkhorn al ejemplo de seis puntos con el
costo cuadrático $C_{ij} = (x_i - x_j)^2$, donde el plan monótono de la
:numref:`fig_mdl-ot-transport-plan` es el único óptimo y sus diez rutas
activas cuestan $W_2^2 = 3.5$. La celda siguiente verifica este óptimo con un
programa lineal y ejecuta Sinkhorn para tres valores de $\varepsilon$,
mostrando el número de iteraciones, el costo entrópico y la cantidad de rutas
que transportan una masa superior a $10^{-3}$.

<!--en:94d64b0f-->
El programa lineal confirma $W_2^2 = 3.5$. Con $\varepsilon = 2$, el plan
regularizado reparte la masa de cada origen entre muchos destinos ($25$ de las
$36$ rutas llevan más de $10^{-3}$), lo que eleva el costo a $4.06$. Con
$\varepsilon = 0.5$, el plan se concentra en $14$ rutas activas con un costo de
$3.57$. Para $\varepsilon = 0.1$, solo sobreviven las diez rutas del plan
monótono, y el costo alcanza $3.50002$, a menos de $2 \times 10^{-5}$ del
óptimo exacto. En los mapas de calor, una franja difusa se perfila hasta
formar una escalera nítida. La escala natural de $\varepsilon$ es la
diferencia de costo entre rutas competidoras, que es de orden $1$ en esta
cuadrícula; fijar $\varepsilon$ en una décima parte de esa escala recupera el
óptimo con precisión.

<!--en:5fddf6d5-->
El recuento de iteraciones revela el inconveniente. Sinkhorn necesitó unas
$50$ iteraciones con $\varepsilon = 2$ y unas $190$ con $\varepsilon = 0.5$,
pero aproximadamente $150{,}000$ con $\varepsilon = 0.1$. Reducir
$\varepsilon$ por un factor de cinco multiplicó el trabajo por más de $800$.
Las iteraciones de Sinkhorn solo son rápidas cuando se puede tolerar un plan
de transporte difuso (el ejercicio
:exref:`ex_mdl-test-functions-transport-sinkhorn-iterations`b analiza este
crecimiento cuantitativamente).

<!--en:29740e0e-->
## Núcleos fijos y críticos entrenados

<!--en:e1d1b7f4-->
La MMD y $W_1$ se reparten por la mitad nuestros dos requisitos. Un núcleo fijo
define una clase de funciones pequeña y suave: la MMD se reduce a tres
promedios muestrales y su error de estimación a partir de $N$ puntos decae como
$O(N^{-1/2})$ en *cualquier* dimensión :cite:`Gretton.Borgwardt.Rasch.ea.2012`.
Por desgracia, los núcleos no escapan así a la maldición de la dimensión. La
tasa de error no depende de la dimensión, pero el tamaño de la señal sí: con un
núcleo fijo, la MMD poblacional entre dos distribuciones dadas suele encogerse
a medida que crece la dimensión :cite:`Ramdas.Reddi.Poczos.ea.2015`. Por eso,
la distancia Kernel Inception y las pérdidas basadas en MMD se calculan sobre
características aprendidas y no sobre píxeles sin procesar. Además, un núcleo
fijo pierde de vista los datos más allá de unas pocas escalas de longitud. En
cambio, las funciones 1-Lipschitz proporcionan un gradiente constante a
cualquier separación, que es justo lo que necesita un modelo alejado de sus
datos. Sin embargo, aunque no pueden dar saltos como las funciones indicadoras,
la clase de todas las funciones 1-Lipschitz sigue siendo enorme en dimensiones
altas: para dos muestras en dimensión $n > 2$, el error empírico de $W_1$ solo
decae como $O(N^{-1/n})$ :cite:`Weed.Bach.2019`. En $100$ dimensiones, reducir
a la mitad ese error de estimación exigiría $2^{100}$ veces más datos. Nadie
estima $W_1$ directamente de ese modo a partir de muestras en alta dimensión.
En su lugar, un crítico de WGAN busca dentro de una clase mucho menor de redes
neuronales, mientras que las iteraciones de Sinkhorn abordan problemas
discretos de emparejamiento de menor tamaño.

<!--en:1ef58726-->
Tanto los núcleos como los críticos adversariales parten de extraer muestras del
modelo. En algunos modelos generativos, el muestreo en sí es el cuello de
botella, y la :numref:`sec_mdl-scores` plantea cómo comparar dos distribuciones
sin extraer muestras del modelo en absoluto.

<!--en:30ac03ff-->
## Resumen

<!--en:60807c25-->
Las colas solapadas no salvan a las f-divergencias: cuando dos gaussianas de
varianza unitaria están separadas por ocho desviaciones estándar, tanto la
divergencia de Jensen-Shannon como la variación total tienen pendientes
cercanas a $10^{-4}$. Las métricas integrales de probabilidad evitan las
razones de densidades al comparar cómo $P$ y $Q$ promedian una clase de
funciones de prueba, y la elección de esa clase determina tanto la eficiencia
muestral como el alcance de la métrica. Las funciones de prueba lineales en
características fijas dan lugar a la MMD, la distancia entre vectores de
características medios: se evalúa en forma cerrada como tres promedios de
núcleo sin ningún crítico que entrenar, y se estima a una tasa de
$O(N^{-1/2})$ con independencia de la dimensión, aunque la propia MMD tiende a
encogerse al aumentar la dimensión y un núcleo RBF queda ciego más allá de unas
pocas escalas de longitud. Las funciones de pendiente a lo sumo uno producen
$W_1$, el costo mínimo de masa por distancia para transportar $P$ a $Q$, que
mantiene pendiente uno a cualquier separación y sustenta al crítico de la GAN
de Wasserstein. En una dimensión, $W_1$ se reduce al área entre las dos CDF; en
dimensiones superiores, requiere un crítico entrenado o, en problemas discretos
pequeños, iteraciones de Sinkhorn con regularización entrópica.

<!--en:2294243a-->
## Ejercicios

<!--en:f1169e0a-->
1. [code] **MMD en forma cerrada.** Use la integral gaussiana de la
   :eqref:`eq_mdl-rbf-gaussian-integral` para el núcleo RBF con escala de
   longitud $\ell$, con $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(d, 1)$.
    1. Demuestre que
       $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$, y compruebe que $\ell = 1$
       da la columna $\textrm{MMD}^2$ de la tabla inicial. ¿Qué escala de
       longitud maximiza $\textrm{MMD}^2$ para desplazamientos pequeños $d$?
       ¿Qué ocurre cuando $\ell \to 0$ y cuando $\ell \to \infty$?
    1. Evalúe la pendiente respecto a $d$ en $d = 8$ para $\ell = 1$, $4$ y
       $16$. ¿Qué indican los tres valores sobre la escala de longitud para un
       modelo que parte lejos de sus datos?
   :exlabel:`ex_mdl-divergences-distances-q-mathcaln-delta`

<!--en:4ee24eea-->
1. [code] **Transporte unidimensional.** ● En la recta real, $W_1$ es el área
   entre las CDF (:eqref:`eq_mdl-w1-cdf`).
    1. Para dos distribuciones empíricas sobre muestras $x_1, \ldots, x_N$ y
       $y_1, \ldots, y_N$ de igual tamaño, use el plan monótono de la
       demostración para probar que
       $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, la media de las
       diferencias absolutas de los valores ordenados. Compruebe este
       resultado frente al programa lineal del ejemplo de seis puntos con dos
       muestras aleatorias de tamaño $7$.
    1. Calcule $W_1$ a partir de las muestras ordenadas entre `x_p` y
       `y_shift`, y entre `x_p` y `y_same` del experimento de MMD. Luego
       promédielo sobre $20$ pares de muestras independientes de tamaño $N$ de
       $\mathcal{N}(0, 1)$, para $N \in \{10^2, 10^3, 10^4\}$, y determine a
       qué tasa decrece. La estimación nunca es negativa. ¿Por qué esto
       descarta la ausencia de sesgo cuando $P = Q$?
    1. Cambie `q_w` a $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$, de modo que las
       dos CDF se crucen, y vuelva a ejecutar la celda que calcula $W_1$.
       Construya la función de prueba $g$ con $g(0) = 0$ y pendiente
       $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ entre átomos vecinos, como en
       el paso 4 de la demostración, y compruebe que
       $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ coincide con el valor del programa
       lineal. Para cada ruta $(i, j)$ que transporta masa en la solución del
       programa lineal `plan_lp`, compare $g(x_i) - g(x_j)$ con $|x_i - x_j|$.
       ¿Por qué ambas cantidades deben coincidir en cada una de esas rutas para
       cualquier plan óptimo y cualquier función de prueba óptima?
    1. *Unicidad bajo el costo cuadrático.* Suponga que un plan desplaza masa
       de $x$ a $y'$ y de $x'$ a $y$, con $x < x'$ y $y < y'$, de modo que las
       dos bandas se cruzan. Demuestre que, bajo el costo cuadrático, enviar la
       misma masa de $x$ a $y$ y de $x'$ a $y'$ ahorra $2(x' - x)(y' - y)$ por
       unidad de masa, y deduzca que el plan monótono es el único óptimo. ¿Qué
       ahorra ese mismo intercambio bajo el costo $|x - y|$ cuando los cuatro
       desplazamientos van hacia la derecha? Encuentre dos bandas que se crucen
       en `plan_lp`, el plan que devolvió el programa lineal en el ejemplo de
       seis puntos, y compruebe su respuesta con ellas.
   :exlabel:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`

<!--en:fbd0a3ed-->
1. **Críticos óptimos en la recta.** El paso 4 de la demostración de la
   :eqref:`eq_mdl-w1-cdf` muestra que una función de prueba con pendiente
   $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ alcanza $W_1$.
    1. Para $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(d, 1)$ con $d > 0$,
       demuestre que $F_P > F_Q$ en toda la recta, de modo que el paso 4
       devuelve $g(x) = -x$, el crítico que el texto halló por inspección.
    1. Para $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(0, 4)$, demuestre que
       las dos CDF se cruzan solo en $0$, que $g(x) = -|x|$ es óptimo y que
       $W_1 = \sqrt{2/\pi} \approx 0.80$. (Para
       $X \sim \mathcal{N}(0, \sigma^2)$, $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.)
       El núcleo lineal dio $0$ en este par. ¿En qué dirección mueve el crítico
       las muestras de $Q$?
    1. Sean $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ y
       $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$. Calcule $W_1(P, Q)$ y
       describa todos los críticos óptimos de la forma empleada en el paso 4.
       A continuación, demuestre en general que un crítico de esa forma es
       óptimo si y solo si $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ en
       casi todo $t$ con $F_P(t) \neq F_Q(t)$, los puntos que la masa debe
       cruzar, mientras que su pendiente en el resto es libre.
    1. Un crítico de WGAN suele entrenarse con una penalización sobre
       $(|g'(x)| - 1)^2$ en puntos $x$ situados entre los datos y las muestras
       generadas :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017`. Explique esta
       elección a partir de (c). ¿Qué críticos son óptimos cuando $P = Q$ y
       cuál de ellos prefiere la penalización? La
       :numref:`sec_gan_convergence` muestra las consecuencias para el
       entrenamiento.
   :exlabel:`ex_mdl-test-functions-transport-optimal-critics`

<!--en:c17f05cf-->
1. [code] **$W_2$ entre gaussianas y la distancia de Fréchet.** En la recta,
   el plan monótono $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ es óptimo para el
   costo cuadrático.
    1. Demuestre que, para $P = \mathcal{N}(\mu_1, \sigma_1^2)$ y
       $Q = \mathcal{N}(\mu_2, \sigma_2^2)$, el plan monótono es
       $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$, y deduzca que
       $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$. Con el
       mismo plan, recupere $W_1 = |\mu_1 - \mu_2|$ para varianzas iguales, la
       columna $W_1$ de la tabla inicial.
    1. Suponga que ambas desviaciones estándar son $\sigma$ y que las medias
       distan $d$. Entonces $W_2^2 = d^2$ para todo $\sigma$, mientras que la
       divergencia KL entre las dos gaussianas es $d^2/(2\sigma^2)$. ¿Qué
       valores dan ambas cuando $\sigma \to 0$ y las gaussianas se convierten
       en las masas puntuales de la :numref:`tab_mdl-point-mass-table`?
    1. En $\mathbb{R}^n$, el cuadrado de $W_2$ entre
       $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ y
       $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ es el cuadrado
       de la *distancia de Fréchet*
       $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$
       :cite:`Dowson.Landau.1982`. Compruebe que se reduce a (a) para $n = 1$
       y, para matrices de covarianza diagonales, a la suma de (a) sobre las
       coordenadas. Demuestre el caso diagonal directamente: el costo
       cuadrático es una suma sobre las coordenadas, de modo que ningún plan
       cuesta menos que la suma de los óptimos por coordenada, y los planes
       monótonos de cada coordenada en conjunto alcanzan ese valor.
    1. La distancia de Fréchet Inception ajusta una gaussiana a cada una de dos
       distribuciones de características y devuelve el cuadrado de la distancia
       de Fréchet entre los ajustes. Sea $P$ la mezcla
       $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ y
       $Q = \mathcal{N}(-0.8, 3.72)$, que tiene la misma media y varianza.
       ¿Cuál es la distancia de Fréchet entre ambos ajustes? Estime
       $W_2^2(P, Q)$ a partir de $10^5$ realizaciones aleatorias ordenadas de
       cada distribución (debería obtener aproximadamente $0.63$). ¿Qué
       certifica una distancia de Fréchet nula y qué no?
   :exlabel:`ex_mdl-test-functions-transport-w2-gaussians`

<!--en:f58c2eb6-->
1. [code] **Transporte entrópico y divergencias de Sinkhorn.** ●● Regularice el
   programa lineal de transporte del ejemplo de seis puntos mediante la
   divergencia respecto al plan independiente,

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   donde $\gamma$ recorre los planes con sumas de filas $p$ y sumas de columnas
   $q$.
    1. Demuestre que
       $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$
       para todo plan de este tipo, donde $H$ denota la entropía, de modo que
       `sinkhorn` devuelve el minimizador. Demuestre que
       $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$
       cuando $\varepsilon \to \infty$, y que
       $\textrm{OT}_\varepsilon(P, P) > 0$ para todo $\varepsilon > 0$ salvo
       que $P$ sea una masa puntual. Con $C_{ij} = |x_i - x_j|$, demuestre que
       las distribuciones $P$ sobre los átomos que minimizan el límite
       $\sum_{i, j} p_i q_j C_{ij}$ concentran toda su masa en medianas de
       $Q$, que para `q_w` son los átomos $3$ y $4$. ¿Qué aprendería un modelo
       entrenado con $\textrm{OT}_\varepsilon$ usando un $\varepsilon$ grande?
    1. La divergencia de Sinkhorn
       $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ elimina este sesgo
       :cite:`Genevay.Peyre.Cuturi.2018,Feydy.Sejourne.Vialard.ea.2019`.
       Calcule $S_\varepsilon(P, Q)$ para `p_w` y `q_w` con el costo absoluto
       `C` en $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$. En
       $\varepsilon = 10^{-3}$, los elementos de $\mathbf{K}$ sufren
       subdesbordamiento, así que aplique allí las actualizaciones de Sinkhorn
       sobre $\log \mathbf{a}$ y $\log \mathbf{b}$ con
       `scipy.special.logsumexp`. Compruebe que $S_\varepsilon$ tiende a $W_1$
       cuando $\varepsilon \to 0$ y a $\tfrac{1}{2} \mathcal{E}(P, Q)$ cuando
       $\varepsilon \to \infty$, donde
       $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$
       es la distancia de energía :cite:`Szekely.Rizzo.2013`, es decir, la
       expresión de la :eqref:`eq_mdl-mmd2` con $-|x - y|$ en lugar del núcleo.
       Deduzca el segundo límite a partir de (a).
   :exlabel:`ex_mdl-divergences-distances-sinkhorn-divergences`

<!--en:5c27582e-->
1. [code] **Iteraciones de Sinkhorn con $\varepsilon$ pequeño.** ● Use
   `sinkhorn`, `p_w` y `q_w` del ejemplo de seis puntos.
    1. *Parada anticipada.* Llame a `sinkhorn` con el costo cuadrático `C2` en
       $\varepsilon = 0.1$ y `max_iters=5000`, de modo que el bucle termine
       antes de que las sumas de columnas se hayan estabilizado. El costo que
       devuelve es inferior al óptimo $3.5$. Imprima las sumas de columnas de
       la matriz devuelta menos `q_w`. ¿Qué destinos reciben demasiado poco y
       por qué eso reduce el costo? ¿Por qué ninguna matriz con sumas de filas
       `p_w` y sumas de columnas `q_w` puede costar menos de $3.5$?
    1. *Número de iteraciones.* Cuente las iteraciones que necesita `sinkhorn`
       con `C2` para $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$, y
       represente el logaritmo del recuento frente a $1/\varepsilon$. ¿Qué tipo
       de crecimiento muestran los puntos para $\varepsilon$ pequeño y qué
       recuento predice para $\varepsilon = 0.05$?
    1. *Empates.* Bajo el costo absoluto `C`, todo plan que solo desplaza masa
       hacia la derecha es óptimo para `p_w` y `q_w`. Ejecute `sinkhorn` con
       `C` en $\varepsilon = 0.1$ y $0.02$. ¿Cuántas rutas transportan masa?
       Demuestre que el plan límite tiene la forma $\gamma_{ij} = a_i b_j$ para
       $j \geq i$ y $0$ en caso contrario. Sobre los planes, el regularizador
       es $-\varepsilon$ veces la entropía más una constante. Use este hecho
       para explicar por qué el límite es el plan de mayor entropía entre los
       planes óptimos.
   :exlabel:`ex_mdl-test-functions-transport-sinkhorn-iterations`

<!--en:2270e891-->
[Discusiones](https://d2l.discourse.group/t/36895)

<!--en:be67b4bd-->
Funciones de prueba y transporte óptimo<br>**métricas integrales de probabilidad · MMD con núcleo · funciones testigo · Wasserstein-1 · Kantorovich-Rubinstein · Sinkhorn**

<!--en:fca0bbb8-->
::: {.slide title="¿Salva el solapamiento de colas las pérdidas por razón de densidades?"}

<!--en:ca82c91d-->
[Motivación: el diagnóstico de gaussianas desplazadas]{.kicker}

<!--en:1e24d024-->
Comparar gaussianas desplazadas y solapadas $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(d, 1)$ separadas por $d = 8$ desviaciones estándar:

<!--en:15d54190-->
- **Las colas suaves no salvan a JS, TV ni a la MMD local:** En $d = 8$, $\textrm{JS} \approx \log 2$ y $\textrm{TV} \approx 1$ se saturan, y $\partial\textrm{JS}/\partial d$, $\partial\textrm{TV}/\partial d$ y $\partial\textrm{MMD}^2/\partial d$ ($\ell = 1$) caen a $\sim 10^{-4}$.

<!--en:f37a2010-->
- **Wasserstein-1 ($W_1$) se mantiene constante:** Conserva pendiente unitaria $\partial W_1/\partial d = 1.00$ a cualquier distancia $d$ sin necesitar una densidad explícita del modelo $q(x)$.

<!--en:7cc6d33f-->
::: {.slide title="Evaluación de valores y gradientes a separación d"}

<!--en:decb28dc-->
[Cinco comparaciones en gaussianas desplazadas]{.kicker}

<!--en:d095fa0e-->
Al evaluar las cinco comparaciones y sus derivadas por diferencia central respecto a $d$ se observa cuán rápido pierden de vista los datos lejanos las razones acotadas y los núcleos locales:

<!--en:3fd810ca-->
::: {.slide title="Métricas integrales de probabilidad: un panel de auditores"}

<!--en:f49c1bcf-->
[Unificación de comparaciones por funciones de prueba]{.kicker}

<!--en:54c2f5b1-->
Una **métrica integral de probabilidad (IPM)** compara $P$ y $Q$ sobre una clase simétrica $\mathcal{G}$ de funciones de prueba («auditores») $g$:

<!--en:8aa71ed8-->
- **Tres elecciones de $\mathcal{G}$:** Las acotadas $|g| \le \tfrac12$ dan **TV**; la bola unitaria de un RKHS $\|\mathbf{w}\|_2 \le 1$ da la **MMD** (forma cerrada); las 1-Lipschitz $\textrm{Lip}_1$ dan **Wasserstein $W_1$** (WGAN).

<!--en:fea7bb8d-->
::: {.slide title="Dos requisitos contrapuestos para la clase de prueba G"}

<!--en:2fb74b4b-->
[Eficiencia muestral frente a gradientes de largo alcance]{.kicker}

<!--en:4800670c-->
- **Fallo 1 ($\mathcal{G}$ demasiado rica o abrupta):** Con $|g(x)| \le \tfrac12$, dos muestras independientes de tamaño $N$ de $\mathcal{N}(0, 1)$ no comparten ningún punto casi seguramente, de modo que $g(x) = \mathbf{1}_{x \in \{X_i\}} - \tfrac12$ da una $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.00$ empírica incluso cuando $P = Q$.

<!--en:fc941298-->
- **Fallo 2 ($\mathcal{G}$ acotada en altura):** Cualquier clase con $|g(x)| \le M$ limita la brecha a $2M$ y se satura con gradiente nulo en modos lejanos.

<!--en:e2ae02c7-->
- **Solución 1-Lipschitz:** La pendiente acotada $|\nabla g| \le 1$ impide memorizar la muestra *y* crece linealmente con la distancia $d$.

<!--en:201f6d01-->
::: {.slide title="De características lineales y cuadráticas a mapas de medias"}

<!--en:311653e3-->
[Construcción de la discrepancia máxima de medias]{.kicker}

<!--en:688c35cf-->
Con el mapa de características $\boldsymbol{\varphi}(x)$ y el embedding medio $\mathbf{m}_P = \mathbb{E}_{x \sim P}[\boldsymbol{\varphi}(x)]$, Cauchy-Schwarz resuelve analíticamente el supremo sobre $\|\mathbf{w}\|_2 \le 1$:

<!--en:ad70793a-->
- **Riqueza de características:** La función lineal $\varphi(x) = x$ es ciega a la varianza en $\mathcal{N}(0,1)$ frente a $\mathcal{N}(0,4)$, mientras que $\boldsymbol{\varphi}(x) = (x, x^2)$ las separa ($\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = 3$) y el núcleo RBF característico incorpora todos los momentos $j = 0, \ldots, \infty$.

<!--en:8764f183-->
::: {.slide title="El truco del núcleo elimina el supremo"}

<!--en:45044519-->
[Esperanzas por pares en forma cerrada]{.kicker}

<!--en:06acf4a4-->
Desarrollar $\|\mathbf{m}_P - \mathbf{m}_Q\|_2^2$ mediante $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ produce tres esperanzas del núcleo por pares:

<!--en:51730f41-->
- **Sin crítico que entrenar:** Las similitudes internas menos el doble de la similitud cruzada se cancelan en $0$ si y solo si $P = Q$ (para núcleos característicos).

<!--en:f9e0cfdc-->
::: {.slide title="Núcleos característicos y MMD RBF en forma cerrada"}

<!--en:f95f4d1b-->
[Espacios de características de dimensión infinita]{.kicker}

<!--en:7fe823e5-->
Cualquier núcleo polinómico finito (como $k(x, x') = xx' + x^2 x'^2$) es ciego a los momentos superiores. Elegir el **núcleo RBF (gaussiano)** $k(x, x') = \exp\!\big(-\frac{\|x - x'\|^2}{2\ell^2}\big)$ con escala de longitud $\ell > 0$ compara todos los momentos simultáneamente:

<!--en:4e145042-->
- **Expansión infinita de características:** Factorizar $e^{-(x-x')^2/(2\ell^2)} = e^{-x^2/(2\ell^2)}e^{-x'^2/(2\ell^2)}\sum_{j=0}^\infty \frac{(xx'/\ell^2)^j}{j!}$ revela un producto interno sobre infinitas características de monomios amortiguados $\varphi_j(x) = \frac{x^j}{\ell^j\sqrt{j!}}e^{-x^2/(2\ell^2)}$.

<!--en:8a11cc3e-->
- **Propiedad característica:** Como estas características separan todas las distribuciones, $\textrm{MMD}(P, Q) = 0 \iff P = Q$, lo que convierte a la MMD con núcleo RBF en una verdadera métrica sobre distribuciones de probabilidad (Gretton et al., 2012).

<!--en:a6da5bbc-->
- **Forma cerrada en gaussianas ($\ell = 1$):** Con $\mathbb{E}[e^{-Z^2/(2\ell^2)}] = (1 + s^2/\ell^2)^{-1/2}e^{-\mu^2/(2(\ell^2+s^2))}$ para $Z \sim \mathcal{N}(\mu, s^2)$:
  - En $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(0, 4)$, $x - x' \sim \mathcal{N}(0, 2)$, $y - y' \sim \mathcal{N}(0, 8)$ y $x - y \sim \mathcal{N}(0, 5)$, lo que da $\textrm{MMD}^2 = \frac{1}{\sqrt{3}} + \frac{1}{\sqrt{9}} - \frac{2}{\sqrt{6}} \approx 0.0942$.
  - En gaussianas desplazadas $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(d, 1)$, $\textrm{MMD}^2 = \frac{2}{\sqrt{3}}(1 - e^{-d^2/6})$, que se satura cuando $d \gg \ell$.

<!--en:82330c4f-->
::: {.slide title="Estimación insesgada por estadístico U a partir de muestras"}

<!--en:4b32e6e7-->
[Prueba de dos muestras sin crítico]{.kicker}

<!--en:55ce74ed-->
Dadas muestras finitas $\{x_i\}_{i=1}^n \sim P$ y $\{y_j\}_{j=1}^m \sim Q$, omitir los pares diagonales ($i = j$, que sesgarían al alza las similitudes internas en $k(x_i, x_i)/n = 1/n$) produce un estimador insesgado de tipo estadístico U:

<!--en:4bf38f5e-->
::: {.slide title="La función testigo y el desvanecimiento del gradiente en las colas"}

<!--en:d7eb4770-->
[Por qué es miope la MMD de ancho de banda fijo]{.kicker}

<!--en:6ce68d3e-->
¿Qué función de prueba $g^\star \in \mathcal{G}$ alcanza la brecha máxima en $\textrm{MMD}(P, Q)$?

<!--en:575e5de5-->
- **Función testigo en forma cerrada:** Por Cauchy-Schwarz, $\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$, por lo que el auditor óptimo (la **función testigo**) es:
  $$g^\star(x) \propto \mathbb{E}_{X \sim P}[k(x, X)] - \mathbb{E}_{Y \sim Q}[k(x, Y)]$$

<!--en:2d769f81-->
- **Cambio de signo:** Positiva donde domina $P$ y negativa donde domina $Q$ (cruza por $0$ en $x = 0.25$ para $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(0.5, 1)$).

<!--en:8f0d9442-->
- **Desvanecimiento de gradientes en las colas:** Un generador empuja las muestras cuesta arriba según $\nabla g^\star(y)$, pero más allá de unas pocas escalas de longitud $\ell$ en las colas, $g^\star(x)$ se aplana hasta $0$.

<!--en:7edcacb1-->
::: {.slide title="Transporte óptimo y distancia de Wasserstein-1"}

<!--en:c4c11ecd-->
[Desplazamiento de masa de probabilidad]{.kicker}

<!--en:95ddc565-->
Para mantener un gradiente constante a *cualquier* distancia $d$, es necesario incorporar la distancia base $\|x - y\|$ del espacio. Un **plan de transporte** (o *acoplamiento*) $\gamma \in \Pi(P, Q)$ es una distribución conjunta sobre $(x, y)$ cuyas marginales son $P$ y $Q$:

<!--en:87de636d-->
- **Significado físico (Monge, 1781):** $\gamma(x, y)$ indica cuánta tierra se mueve desde el origen $x$ hasta el foso $y$; $W_1(P, Q)$ es el trabajo total mínimo de **masa $\times$ distancia** necesario para transformar $P$ en $Q$.

<!--en:ada6153d-->
- **Recuperación exacta de la distancia a cualquier separación $d$:**
  - **Masas puntuales disjuntas ($\delta_0$ frente a $\delta_d$):** El único acoplamiento concentra toda la masa en $(0, d)$, lo que da $W_1(\delta_0, \delta_d) = |d|$ con gradiente $\pm 1$.
  - **Gaussianas desplazadas ($\mathcal{N}(0, 1)$ frente a $\mathcal{N}(d, 1)$):** Trasladar $y = x + d$ cuesta $d$, y por la desigualdad de Jensen $\mathbb{E}_\gamma|x - y| \ge |\mathbb{E}_P[X] - \mathbb{E}_Q[Y]| = |d|$, de modo que $W_1 = |d|$ con pendiente constante $1$ para todo $d > 0$.

<!--en:f7f276e8-->
::: {.slide title="Visualización de planes de transporte y áreas entre CDF 1D"}

<!--en:70c5b66c-->
[Geometría de Monge-Kantorovich]{.kicker}

<!--en:80e7dc69-->
En la recta real, transformar una distribución $P$ cargada a la izquierda en una distribución $Q$ cargada a la derecha sobre los átomos $\{0, 1, 2, 3, 4, 5\}$ desplaza masa a través de intervalos cuyas brechas verticales $|F_P(t) - F_Q(t)|$ suman $W_1 = 1.7$:

<!--en:b1d55e7c-->
::: {.slide title="Dualidad de Kantorovich-Rubinstein: críticos 1-Lipschitz"}

<!--en:80bb47a7-->
[Del programa lineal primal a la IPM dual]{.kicker}

<!--en:dec3ead4-->
La dualidad fuerte de la programación lineal convierte el ínfimo primal de transporte óptimo sobre acoplamientos $\gamma \in \Pi(P, Q)$ en un supremo de IPM dual sobre **críticos 1-Lipschitz**:

<!--en:eaabee37-->
- **Dualidad débil en una línea:** Como $g(x) - g(y) \le \|x - y\|$ punto a punto para $\|g\|_{\textrm{Lip}} \le 1$, al tomar $\mathbb{E}_\gamma$ se obtiene $\mathbb{E}_P[g] - \mathbb{E}_Q[g] \le \mathbb{E}_\gamma[\|x - y\|]$.

<!--en:1b677f5b-->
::: {.slide title="Transporte óptimo exacto en 1D: área entre las CDF"}

<!--en:cf399190-->
[Demostración en cuatro pasos en la recta real]{.kicker}

<!--en:905d3628-->
En una dimensión, tanto la dualidad de Kantorovich-Rubinstein como el transporte óptimo primal se reducen al área entre las funciones de distribución acumulada $F_P(t) = \Pr(X \le t)$ y $F_Q(t) = \Pr(Y \le t)$:

<!--en:097ceeb6-->
- **Paso 1 (Cota inferior para cualquier plan):** Al escribir $|X - Y| = \int \mathbf{1}(t \text{ between } X \text{ and } Y)\,dt$ y tomar $\mathbb{E}_\gamma$ se demuestra que la masa neta que cruza $t$ es al menos $|\gamma(X \le t < Y) - \gamma(Y \le t < X)| = |F_P(t) - F_Q(t)|$.

<!--en:82c6ada4-->
- **Paso 2 (El acoplamiento monótono por cuantiles alcanza el área):** Tomar $U \sim \mathrm{Unif}(0, 1)$ y emparejar los cuantiles $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$. Como $X$ y $Y$ nunca envían masa en direcciones opuestas a través de ningún $t$, su costo es igual a $\int |F_P(t) - F_Q(t)|\,dt$.

<!--en:472e7d9a-->
- **Pasos 3 y 4 (Crítico dual 1-Lipschitz óptimo):** Por el teorema de Fubini, $\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^\infty g'(t)(F_Q(t) - F_P(t))\,dt$, que alcanza $\int |F_P(t) - F_Q(t)|\,dt$ con pendiente $g'(t) = \textrm{sign}(F_Q(t) - F_P(t)) \in \{\pm 1\}$. $\blacksquare$

<!--en:fd129a4b-->
::: {.slide title="Verificación del transporte 1D: área de CDF frente a LP de 36 variables"}

<!--en:e0b5c40b-->
[Ejemplo resuelto de seis puntos]{.kicker}

<!--en:63f816d6-->
En el benchmark de 6 puntos, sumar las cinco diferencias entre las CDF ($0.25 + 0.35 + 0.50 + 0.35 + 0.25 = 1.7$), resolver el programa lineal de 36 variables y evaluar el acoplamiento monótono de cuantiles devuelven $W_1 = 1.7000$:

<!--en:3d182dad-->
::: {.slide title="Costo cuadrático W₂ y distancia de Fréchet Inception"}

<!--en:75397cce-->
[Convexidad estricta y forma cerrada gaussiana]{.kicker}

<!--en:3d3fb126-->
Al sustituir $|x - y|$ por la distancia al cuadrado $\|x - y\|^2$ se define **Wasserstein-2 ($W_2$)**:

<!--en:f60054eb-->
- **Descruce estricto en 1D:** Para $x < x'$ y $y < y'$, descruzar ahorra $2(x' - x)(y' - y) > 0$, por lo que el acoplamiento monótono de cuantiles es estrictamente único.

<!--en:61f99f2c-->
- **Distancia de Fréchet Inception (FID):** $W_2^2$ entre gaussianas multivariantes evalúa generadores de imágenes en el espacio de características.

<!--en:d85e368b-->
::: {.slide title="Regularización entrópica y núcleo de Gibbs"}

<!--en:6a6e33c0-->
[Transporte rápido y diferenciable]{.kicker}

<!--en:e49297bd-->
En dimensiones $n \ge 2$, no existe una fórmula 1D con las CDF y resolver un programa lineal de $N^2$ variables cuesta $\mathcal{O}(N^3 \log N)$. El **transporte óptimo entrópico** (Cuturi, 2013) añade una penalización entrópica de intensidad $\varepsilon > 0$ para favorecer planes suaves:

<!--en:e2711366-->
- **Solución de escalado diagonal del lagrangiano:** Al introducir multiplicadores $\xi_i$ para las sumas por filas $\sum_j \gamma_{ij} = p_i$ y $\zeta_j$ para las sumas por columnas $\sum_i \gamma_{ij} = q_j$, e igualar $\frac{\partial \mathcal{L}}{\partial \gamma_{ij}} = C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, se obtiene:
  $$\gamma_{ij} = e^{\xi_i/\varepsilon} e^{-C_{ij}/\varepsilon} e^{\zeta_j/\varepsilon} \iff \boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\,\mathbf{K}\,\textrm{diag}(\mathbf{b}), \qquad K_{ij} = e^{-C_{ij}/\varepsilon}$$

<!--en:f571ab7c-->
- El acoplamiento regularizado óptimo es el **núcleo de Gibbs** elemento a elemento $\mathbf{K} = e^{-\mathbf{C}/\varepsilon}$, reescalado por vectores positivos de filas y columnas $\mathbf{a}, \mathbf{b} > \mathbf{0}$.

<!--en:6c6b1d37-->
::: {.slide title="Escalado matricial de Sinkhorn y el compromiso en ε"}

<!--en:598903a0-->
[Proyecciones marginales alternas]{.kicker}

<!--en:4e8d1f1f-->
Para imponer $\boldsymbol{\gamma}_\varepsilon^\top\mathbf{1} = \mathbf{q}$ y $\boldsymbol{\gamma}_\varepsilon\mathbf{1} = \mathbf{p}$ sobre $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\mathbf{K}\textrm{diag}(\mathbf{b})$, **Sinkhorn-Knopp** alterna dos divisiones matriz-vector de orden $\mathcal{O}(N^2)$:

<!--en:f6de1946-->
- **Diferenciable en GPU:** Los gradientes se retropropagan directamente a través de los pasos desenrollados de Sinkhorn.

<!--en:069fc4fc-->
- **El compromiso en $\varepsilon$:** Un $\varepsilon$ grande converge rápido pero difumina $\boldsymbol{\gamma}_\varepsilon$; un $\varepsilon \to 0$ pequeño recupera el LP exacto, pero el número de pasos crece con rapidez (más de $800\times$ al pasar de $\varepsilon = 0.5$ a $0.1$).

<!--en:a74f6faa-->
::: {.slide title="Convergencia de Sinkhorn según ε en la cuadrícula de 6 puntos"}

<!--en:45dde93b-->
[Nitidez frente a presupuesto de iteraciones]{.kicker}

<!--en:944cae14-->
Con el costo cuadrático $C_{ij} = (x_i - x_j)^2$ ($W_2^2 = 3.50000$ en $10$ rutas monótonas), reducir $\varepsilon$ de $2.0$ a $0.1$ perfila el mapa de calor hasta la escalera exacta, pero aumenta las iteraciones de $50$ a $\sim 150{,}000$:

<!--en:71d18e80-->
::: {.slide title="Núcleos fijos frente a críticos: maldición de la dimensionalidad"}

<!--en:495176f8-->
[Compromisos estadísticos y computacionales]{.kicker}

<!--en:aa94fd64-->
- **MMD con núcleo fijo:** Estadístico U en forma cerrada de orden $\mathcal{O}(N^2)$ con **error muestral independiente de la dimensión $\mathcal{O}(N^{-1/2})$** en cualquier dimensión $n$, aunque los gradientes en las colas se desvanecen para $d \gg \ell$.

<!--en:c345af60-->
- **Wasserstein-1 ($W_1$):** Gradiente unitario a toda distancia $d$, pero la $W_1$ empírica entre muestras sufre la **maldición de la dimensionalidad $\mathcal{O}(N^{-1/n})$** para $n > 2$ (lo que exige restringir el crítico neuronal en la WGAN).

<!--en:4d28ff36-->
::: {.slide title="Repaso de conceptos: TV empírica, W₁ en 1D y críticos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:143d94c2-->
Comprobación de los conceptos de IPM y transporte óptimo:

<!--en:3c981388-->
1. **Fallo de la variación total empírica:** Se extraen dos muestras independientes de $N = 1{,}000$ puntos cada una de $\mathcal{N}(0, 1)$. ¿Cuál es la distancia de variación total exacta entre las dos distribuciones empíricas $\hat{P}_N$ y $\hat{Q}_N$, y qué devuelve en cambio el estimador insesgado de $\textrm{MMD}^2$ con núcleo RBF?

<!--en:e65f8acc-->
2. **Wasserstein en 1D frente a TV bajo cambio de escala:** Para $P = (0.6, 0.3, 0.1)$ y $Q = (0.2, 0.5, 0.3)$ con soporte en los átomos $\{0, 1, 2\}$, calcular $\textrm{TV}(P, Q)$ y $W_1(P, Q)$. ¿Qué ocurre con ambas magnitudes si los átomos se estiran a $\{0, 2, 4\}$?

<!--en:e0d01c7c-->
3. **Crítico óptimo ante un cambio de varianza:** Para $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(0, 4)$, el acoplamiento monótono en 1D asigna $X \mapsto Y = 2X$. Usar este acoplamiento para calcular $W_1(P, Q)$ e identificar el crítico 1-Lipschitz óptimo $g^\star(x)$.

<!--en:7d39c680-->
::: {.slide title="Repaso de conceptos: TV empírica, W₁ en 1D y críticos (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:a4ccc99b-->
1. **TV empírica:** Como las realizaciones continuas no comparten ningún punto casi seguramente, la indicadora de la primera muestra da $\textrm{TV}(\hat{P}_N, \hat{Q}_N) = 1.0$, mientras que el estimador insesgado de $\textrm{MMD}^2$ con núcleo RBF cancela el ruido de primer orden y devuelve $\approx 0.000 \pm 0.002$.

<!--en:3b021fee-->
2. **$W_1$ en 1D sobre 3 átomos:** $\textrm{TV} = 0.4$. Las CDF son $F_P = (0.6, 0.9, 1.0)$ y $F_Q = (0.2, 0.7, 1.0)$, con diferencias $|F_P - F_Q| = (0.4, 0.2)$ en intervalos unitarios, por lo que $W_1 = 0.4(1) + 0.2(1) = 0.6$. Estirar los átomos a $\{0, 2, 4\}$ duplica la anchura de los intervalos ($\Delta x = 2$), lo que duplica $W_1 \to 1.2$ mientras que $\textrm{TV} = 0.4$ permanece invariante.

<!--en:5f61d7a1-->
3. **Cambio de varianza gaussiano:** Bajo $Y = 2X$, $|X - Y| = |X|$, por lo que $W_1 = \mathbb{E}_{X \sim \mathcal{N}(0,1)}[|X|] = \sqrt{2/\pi} \approx 0.798$. Como $F_P(t) < F_Q(t)$ para $t < 0$ y $F_P(t) > F_Q(t)$ para $t > 0$, el crítico óptimo tiene pendiente $g'(t) = -\textrm{sign}(t)$, lo que da $g^\star(x) = -|x|$ (que atrae hacia el centro las muestras más dispersas).

<!--en:156441ab-->
::: {.slide title="Resumen: métricas integrales de probabilidad y transporte"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:94793579-->
| Método / distancia | Definición matemática | Complejidad muestral / cálculo | Alcance geométrico y papel en aprendizaje profundo |

<!--en:aa94c719-->
| **Plantilla de IPM** | $\sup_{g \in \mathcal{G}}(\mathbb{E}_P[g] - \mathbb{E}_Q[g])$ | Regida por la riqueza de la clase de auditores $\mathcal{G}$ | Unifica TV ($|g|\le 1/2$), MMD (bola de RKHS) y $W_1$ ($\textrm{Lip}_1$) |

<!--en:8360916c-->
| **MMD con núcleo** | $\|\mathbf{m}_P - \mathbf{m}_Q\|_2 = (\mathbb{E}[k_{PP} + k_{QQ} - 2k_{PQ}])^{1/2}$ | $\mathcal{O}(N^{-1/2})$ en cualquier dimensión $n$; estadístico U en forma cerrada | Característica con núcleo RBF; ideal para pruebas de dos muestras, plana para $d \gg \ell$ |

<!--en:2c5aefee-->
| **Wasserstein-1 ($W_1$)** | $\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\| = \sup_{\|g\|_{\textrm{Lip}}\le 1}(\mathbb{E}_P g - \mathbb{E}_Q g)$ | 1D: $\int |F_P - F_Q|\,dt$; $n$-D: tasa empírica $\mathcal{O}(N^{-1/n})$ | Pendiente unitaria constante a toda distancia $d$; base de la WGAN |

<!--en:1defb0bb-->
| **Wasserstein-2 ($W_2$)** | $(\inf_{\gamma \in \Pi(P,Q)} \mathbb{E}_\gamma\|x-y\|^2)^{1/2}$ | Plan monótono único en 1D; distancia de Fréchet gaussiana en forma cerrada | Penaliza el cruce de caminos; base de la evaluación con FID y del OT en flow matching |

<!--en:f5f6e816-->
| **OT entrópico de Sinkhorn** | $\min_{\gamma \in \Pi(\mathbf{p},\mathbf{q})} \langle \boldsymbol{\gamma}, \mathbf{C} \rangle + \varepsilon \langle \boldsymbol{\gamma}, \log \boldsymbol{\gamma} - \mathbf{1} \rangle$ | $\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})e^{-\mathbf{C}/\varepsilon}\textrm{diag}(\mathbf{b})$; $\mathcal{O}(N^2)$ por paso | Transporte rápido y diferenciable en GPU; intercambia difuminado ($\varepsilon$) por número de iteraciones |
