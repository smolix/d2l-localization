<!--en:49cd66f0-->
# Comparaciones basadas en scores

<!--en:f73ee0d3-->
Una capa softmax convierte diez logits en probabilidades al aplicarles la función
exponencial y dividir por su suma, y nadie se detiene a pensar en esa suma.
Imaginemos ahora que una red neuronal asigna una puntuación no a diez clases,
sino a cada entrada posible. Por convención se invierte el signo: la red produce
una energía $E(\mathbf{x})$ baja para entradas plausibles (donde un logit sería
alto) y alta para entradas implausibles, lo que define una densidad proporcional
a $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. La suma sobre diez clases se
convierte en una integral sobre todas las entradas posibles,
$Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$, que en altas dimensiones resulta
completamente intratable. Un *modelo basado en energía* de este tipo puede
indicarnos lo plausible que es una entrada respecto a otra, pero no su
probabilidad real.

<!--en:8b06a213-->
Ninguna de las comparaciones de distribuciones que desarrollamos hasta ahora
puede abordar esta situación. La máxima verosimilitud requiere la densidad
normalizada $q = \tilde{q}/Z$. Los métodos basados en muestras, ya se construyan
a partir de un crítico (:numref:`sec_mdl-f-gan-dual`), de una función núcleo o de
un plan de transporte (:numref:`sec_mdl-test-functions-transport`), evitan $Z$,
pero exigen extraer muestras del modelo, y una función de energía no entrega
muestras directamente. Cada muestra debe generarse mediante un largo paseo
aleatorio compuesto por muchos pasos pequeños y ruidosos hacia energías más
bajas, en el que cada paso requiere calcular un gradiente a través de la red
(:numref:`sec_mdl-langevin-sampling`).

<!--en:cd2e061c-->
Sin embargo, calcular un solo gradiente es barato: cuesta apenas una pasada hacia
atrás y resulta ser todo lo que necesitamos. El gradiente de $\log \tilde{q}$
respecto a la entrada $\mathbf{x}$, que mide la pendiente de la log-densidad,
elimina $Z$ por completo porque una constante tiene pendiente nula. Este
gradiente se denomina *score*, y en esta sección comparamos distribuciones usando
únicamente sus scores. La diferencia cuadrática media entre dos scores proporciona
el objetivo del score matching, que sustenta los modelos de difusión
(:numref:`chap_diffusion`). No obstante, comparar pendientes conlleva un punto
ciego importante que conviene comprender al entrenar un modelo basado en scores:
como la pendiente es puramente local, no puede distinguir cómo se reparte la masa
de probabilidad entre modos muy alejados entre sí. Mediremos hasta qué punto
llega esa ceguera.

<!--en:41157235-->
Al igual que en las secciones anteriores, $P$ denota la distribución de datos,
que observamos solo a través de muestras, y $Q$ denota el modelo, que ahora
conocemos únicamente mediante su score $s_Q$. Planteamos dos preguntas centrales:
¿qué nos indica una diferencia de pendientes sobre dos distribuciones (y qué pasa
por alto)? ¿Y cómo podemos comparar pendientes cuando los datos, al ser un
conjunto finito de puntos, carecen de pendiente? La
:numref:`sec_mdl-score-matching` se apoya directamente en estas dos respuestas.
Exploramos también una tercera pregunta, cómo comprobar si una muestra proviene
de un modelo del que no podemos muestrear, que puede omitirse en una primera
lectura. Por último, reunimos todas las comparaciones de este capítulo en una
tabla de objetivos de entrenamiento junto con una guía práctica para elegir entre
ellos.

<!--en:3ff466c4-->
Nuestros ejemplos a lo largo del capítulo son gaussianas unidimensionales y
mezclas de dos gaussianas. Comenzamos con tres pequeñas funciones auxiliares:
`log_components` y `log_mix` evalúan la log-densidad de una mezcla gaussiana de
forma estable al factorizar el término mayor para que las colas no sufran
subdesbordamiento (:numref:`subsec_mdl-stable-softmax`), y `kl` calcula la
divergencia KL entre dos densidades sobre una cuadrícula en nats.

<!--en:dce25bcd-->
## El score y la divergencia de Fisher

<!--en:c442c349-->
### El score

<!--en:c7d0ebac-->
En cada punto del espacio, el score responde a una pregunta geométrica sencilla:
¿en qué dirección crece la densidad y con qué pendiente? Formalmente, para una
distribución $P$ con una densidad diferenciable $p$, el **score** es el gradiente
de la log-densidad *respecto al punto de datos*:

<!--en:1d394a27-->
Conviene no confundir esto con la estadística clásica, donde «score» se refiere
al gradiente de la log-verosimilitud respecto a los *parámetros*
(:numref:`sec_mdl-maximum_likelihood`); aquí derivamos respecto a $\mathbf{x}$.
Para una gaussiana unidimensional $\mathcal{N}(\mu, \sigma^2)$, el score es

<!--en:1573d98d-->
que actúa como un resorte que atrae $x$ hacia la media $\mu$ con rigidez
$1/\sigma^2$. Para una mezcla $p = \sum_k w_k\, p_k$, al aplicar la regla de la
cadena se obtiene $s(x) = \sum_k r_k(x)\, s_k(x)$, donde
$r_k(x) = w_k p_k(x) / p(x)$ es la probabilidad a posteriori, o
*responsabilidad*, de que $x$ provenga de la componente $k$. Así, cada punto
siente una combinación ponderada de los resortes de las componentes. Cerca de
cualquier modo, su responsabilidad es cercana a $1$, por lo que el
punto solo siente el resorte de ese modo; a lo largo del valle entre modos, las
responsabilidades transfieren suavemente el control de un atractor al siguiente,
como ilustra la :numref:`fig_mdl-score-field`. A continuación implementamos esta
fórmula directamente y calculamos las responsabilidades en el espacio logarítmico
por estabilidad numérica.

<!--en:9dfb0f56-->
![Campo de scores de una mezcla gaussiana de dos componentes. Las flechas muestran el gradiente de la log-densidad: cerca de cada modo, el campo actúa como un resorte que atrae hacia la media de ese modo, y a lo largo del valle entre modos las responsabilidades ceden el paso de un atractor a otro. Al fondo se muestran las curvas de nivel de la densidad como referencia.](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
Lo que hace que el score sea tan útil para los modelos basados en energía es que
ignora cualquier constante de normalización. Si
$q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, entonces

<!--en:b6ee908d-->
porque $Z$ no depende de $\mathbf{x}$. Por ejemplo, la densidad cuártica no
normalizada $\tilde{q}(x) = e^{-x^4/4}$ tiene como score $-x^3$, y podemos
evaluarlo en cualquier punto sin llegar a saber nunca que $Z \approx 2.56$.

<!--en:da560fc6-->
### La divergencia de Fisher

<!--en:7986d107-->
Como los scores eliminan $Z$, cualquier comparación construida a partir de ellos
se aplica directamente a modelos no normalizados. La opción más natural es la
diferencia cuadrática media entre los dos campos de scores promediada bajo los
datos, conocida como la **divergencia de Fisher**:

<!--en:7fd99530-->
Es evidente que $D_{\textrm{F}}(P\|Q) \geq 0$, y se trata de una verdadera
divergencia, nula si y solo si $P = Q$ (:numref:`sec_mdl-what-is-a-divergence`),
siempre que ambas densidades sean estrictamente positivas en la misma región
conexa. En una región conexa, la igualdad de los scores obliga a que
$\log p - \log q$ sea constante y, como ambas densidades deben integrar a $1$,
esa constante debe ser cero.

<!--en:878951da-->
Comparar dos gaussianas revela una diferencia importante entre la divergencia de
Fisher y la divergencia KL. Cuando ambas distribuciones tienen varianza
$\sigma^2$ y sus medias están separadas por una distancia $\Delta$, sus scores
difieren en la constante $\Delta/\sigma^2$ en todo $x$, de modo que

<!--en:66024ad3-->
al aplicar la fórmula de la divergencia KL entre gaussianas de la
:numref:`sec_mdl-information_theory`. Cuando $\sigma = 1$, ambos valores
coinciden. Reescalemos ahora la coordenada $x$ por un factor de $2$, con lo que
se duplican tanto $\Delta$ como $\sigma$: la divergencia KL permanece inalterada,
mientras que la divergencia de Fisher cae a la cuarta parte de su valor anterior.
A diferencia de la divergencia KL, que es adimensional (se mide en nats), la
divergencia de Fisher tiene unidades de $1/x^2$, como corresponde a una pendiente
al cuadrado. Por tanto, su valor numérico depende de la escala de los datos, de
modo que una pérdida de score matching en un conjunto de datos no puede
compararse directamente con la pérdida en otro, ni interpretarse como un
presupuesto de codificación en nats. El ejercicio
:exref:`ex_mdl-divergences-distances-fisher-stein`a desarrolla el caso de
varianzas desiguales.

<!--en:2ed2c400-->
### Pesos de mezcla de modos lejanos

<!--en:042641f7-->
La esperanza en la :eqref:`eq_mdl-fisher-div-def` promedia una diferencia de
pendientes sobre la distribución de datos $P$. Cuando los datos tienen varios
modos bien separados, estos dos ingredientes se combinan mal. Consideremos dos
mezclas construidas con exactamente las mismas componentes gaussianas, pero con
los pesos de mezcla intercambiados:

<!--en:295c480a-->
Como distribuciones, estas dos mezclas están muy alejadas. Una vez que los modos
están bien separados, su divergencia KL se aproxima a la de los vectores
discretos de pesos $(0.7, 0.3)$ y $(0.3, 0.7)$, que es
$0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nats sin importar cuán
grande sea $m$.

<!--en:d273abe4-->
Sin embargo, sus scores apenas difieren. Cerca de cualquiera de los modos, su
responsabilidad es cercana a $1$ en *ambas* mezclas, por lo que ambos
campos de scores se reducen al resorte de ese modo. De forma explícita (como se
deduce en el ejercicio :exref:`ex_mdl-divergences-distances-score-blindness`b),
el score de $P_w$ es

<!--en:a8f5547d-->
Esta expresión se comporta como el resorte $-(x + m)$ lejos a la izquierda, como
el resorte $-(x - m)$ lejos a la derecha, y pasa de uno a otro cerca de
$x = c_w/m$. Observemos que el peso de mezcla $w$ interviene *únicamente* a
través de la posición de esa transición. En $m = 5$, la transición se sitúa en
$x = 0.085$ para $w = 0.7$ y en $x = -0.085$ para $w = 0.3$, justo en medio del
valle vacío entre los dos modos, donde la densidad es
$e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$. Los datos casi nunca visitan
el único lugar donde ambos scores discrepan. Calculemos ambas divergencias por
cuadratura a medida que aumenta $m$; esperamos que la divergencia KL se mantenga
cerca de $0.339$ nats mientras la divergencia de Fisher cae aproximadamente como
$e^{-m^2/2}$.

<!--en:affe2025-->
Como esperábamos, la divergencia KL se estabiliza en $0.339$ nats, mientras que
la divergencia de Fisher se desploma más de cuatro órdenes de magnitud, desde
aproximadamente $0.1$ hasta cerca de $4 \times 10^{-6}$. En $m = 5$ es del orden
de $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$, tal como predecía el valle
casi vacío. Una pérdida construida solo a partir de scores no puede ver cómo se
reparte la masa de probabilidad entre modos lejanos. Por eso insistimos antes en
una región *conexa*: en dos regiones inconexas, scores idénticos permiten que
$\log p - \log q$ tome una constante distinta en cada región. En consecuencia, un
modelo entrenado al minimizar la divergencia de Fisher puede acertar la ubicación
y la forma de cada modo y aun así colocar un $30\%$ de su masa donde los datos
colocan un $70\%$ :cite:`Wenliang.Kanagawa.2020`.

<!--en:49f4f657-->
Por fortuna, añadir ruido llena el valle. Si sumamos ruido gaussiano
independiente de desviación estándar $2$ a ambas mezclas, la varianza de cada
componente crece de $1$ a $5$. Modos que estaban separados por diez desviaciones
estándar quedan ahora a solo $4.5$ desviaciones estándar, lo que eleva la
densidad en el valle de $1.5 \times 10^{-6}$ a aproximadamente $0.015$. Ahora los
datos sí visitan la región donde los dos scores discrepan (el ejercicio
:exref:`ex_mdl-divergences-distances-score-blindness`c cuantifica la mejora).
Esta es una razón principal por la que los modelos de difusión perturban los
datos con ruido a muchas escalas antes de ajustar los scores; la
:numref:`sec_diffusion-denoising` mide exactamente este punto ciego en redes
neuronales entrenadas.

<!--en:bff47777-->
## Identidad de Stein

<!--en:368973b1-->
La divergencia de Fisher presenta un segundo obstáculo aún más inmediato:
depende de $s_P$, el score de la distribución de datos, pero los datos solo los
observamos mediante muestras. Un conjunto finito de puntos no tiene pendiente.
Para ver dónde interviene $s_P$, desarrollemos el cuadrado en una dimensión:

<!--en:b9f2fff3-->
El tercer término es la esperanza respecto a los datos de una función que
proporciona el modelo, por lo que podemos estimarlo directamente a partir de
muestras. El primer término no depende de $Q$ en absoluto, así que resulta una
constante irrelevante al ajustar u ordenar modelos. Toda la dificultad radica en
el término cruzado central, donde el score desconocido de los datos multiplica
al score del modelo. Sorprendentemente, una sola identidad que satisface toda
densidad suave elimina por completo ese término cruzado. La enunciamos y
demostramos para una densidad unidimensional y luego la aplicamos dos veces:
primero a la distribución de datos para eliminar el término cruzado, y después a
la distribución del modelo para comprobar si una muestra proviene de $Q$.

<!--en:a09f87b1-->
**Proposición (identidad de Stein).** *Sea $p > 0$ una densidad diferenciable en
$\mathbb{R}$ con score $s = (\log p)'$, y sea $g$ una función diferenciable tal
que $g(x)\, p(x) \to 0$ cuando $x \to \pm\infty$, $\mathbb{E}_p|g'| < \infty$ y
$\mathbb{E}_p|g\, s| < \infty$. Entonces*

<!--en:6c7530d9-->
**Demostración.** Por definición, $s = p'/p$, luego $p' = s\, p$. La integración
por partes (:numref:`subsec_mdl-integration-by-parts`) da

<!--en:dc2395f0-->
donde el término de frontera se anula y ambas integrales convergen por las
hipótesis sobre $g$. $\blacksquare$

<!--en:d294f4e4-->
Para la distribución normal estándar, $s(x) = -x$, y la identidad de Stein
adopta la forma $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Si tomamos $g(x) = x$,
por ejemplo, obtenemos de inmediato $\mathbb{E}[X^2] = 1$. Este caso gaussiano
es el lema de Stein :cite:`Stein.1981`, y la forma general se debe a
:cite:`Stein.1986`. Lo que hace tan poderosa a esta identidad es que convierte
el conocimiento de una pendiente en una ecuación sobre esperanzas, y las
esperanzas son precisamente lo que se puede estimar a partir de muestras.

<!--en:22b6e53e-->
### Score matching

<!--en:918639eb-->
Supongamos que la distribución de datos $P$ tiene una densidad suave, aunque
solo observemos muestras de ella. Al aplicar la identidad de Stein a $P$ (con
$s = s_P$) y elegir el score del modelo como función de prueba ($g = s_Q$), se
obtiene $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$. Por tanto, el término cruzado de
la :eqref:`eq_mdl-fisher-expanded` pasa a ser $-\mathbb{E}_P[s_Q']$, con lo que
$s_P$ desaparece por completo:

<!--en:3aa239e1-->
La integración por partes ha trasladado la derivada desde los datos, que carecen
de ella, hasta el modelo. Como el último término $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$
es el mismo para todo modelo, minimizar la divergencia de Fisher equivale a
minimizar la primera esperanza: un promedio sobre los puntos de datos de
cantidades que aporta el propio modelo, sin necesitar ni $Z$ ni $s_P$. Este
procedimiento se denomina *score matching*; :citet:`Hyvarinen.2005` lo introdujo
expresamente para ajustar modelos no normalizados y lo demostró en parches de
imágenes naturales.

<!--en:1617dc64-->
La densidad cuártica no normalizada de la :numref:`sec_mdl-fisher-divergence`
muestra con qué claridad funciona esto en la práctica. Introducimos un parámetro
de escala $\theta > 0$ mediante $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$, lo
que da $s_Q(x) = -\theta x^3$ y $s_Q'(x) = -3\theta x^2$. Si denotamos con una
barra el promedio muestral sobre los datos, la parte dependiente del modelo en
la :eqref:`eq_mdl-score-matching-line` se estima mediante una función cuadrática
sencilla en $\theta$:

<!--en:43290b1d-->
Basta con dos momentos muestrales para ajustar el parámetro, sin llegar nunca a
integrar $e^{-\theta x^4/4}$. La máxima verosimilitud requiere $Z(\theta)$ y
conduce a un estimador distinto (ejercicio :exref:`ex_mdl-scores-unnormalized-quartic`),
aunque para un modelo gaussiano ambos estimadores coinciden (ejercicio
:exref:`ex_mdl-scores-gaussian-score-matching`).

<!--en:bbe7e83e-->
En una dimensión, $s_Q'$ es solo una derivada adicional. En $\mathbb{R}^n$, sin
embargo, se convierte en la traza de la matriz jacobiana, una suma de $n$
segundas derivadas (una por coordenada). Esto transforma la única pasada hacia
atrás que calculaba el score en $n$ pasadas hacia atrás, un costo prohibitivo
para imágenes. La :numref:`sec_mdl-score-matching` extiende el score matching a
$\mathbb{R}^n$, muestra cómo añadir ruido a los datos evita calcular estas
segundas derivadas y deduce a partir de ahí la pérdida de entrenamiento de los
modelos de difusión.

<!--en:614d41d7-->
### Una prueba para muestras

<!--en:ce40aaaa-->
La identidad de Stein también sirve en sentido contrario: para comprobar si una
muestra dada proviene de un modelo $Q$. Aplicada al propio modelo, la identidad
establece que, para toda función de prueba válida $g$, la cantidad $g' + g\, s_Q$
tiene media cero bajo $Q$. El operador lineal que lleva $g$ a $g' + g\, s_Q$ se
denomina *operador de Stein* de $Q$. Si el promedio muestral de $g' + g\, s_Q$
se aleja de cero para alguna $g$, tenemos indicios de que la muestra no se
extrajo de $Q$. Observemos qué necesita esta comprobación: solo el score del
modelo evaluado en los puntos de la muestra, sin constante de normalización $Z$
ni muestras del modelo.

<!--en:081a9594-->
¿Cuánto puede detectar una sola función de prueba? Sea el modelo
$Q = \mathcal{N}(0, 1)$, cuyo score es $-x$, de modo que el operador de Stein
lleva $g$ a $g'(x) - x\, g(x)$. Elegir $g(x) = 1$ da $-x$, lo que comprueba la
media muestral; elegir $g(x) = x$ da $1 - x^2$, lo que contrasta el segundo
momento frente a $1$. Como tercera opción sin una interpretación sencilla en
forma de momento, probemos $g(x) = \sin x$. A continuación extraemos $200{,}000$
puntos de tres fuentes: el modelo verdadero $\mathcal{N}(0, 1)$, una
distribución desplazada $\mathcal{N}(0.5, 1)$ y una distribución ensanchada
$\mathcal{N}(0, 4)$, e imprimimos cada promedio de prueba junto con su error
estándar. A partir de los dos primeros momentos únicamente, esperamos $-0.5$ y
$1 - 1.25 = -0.25$ en la muestra desplazada, y $0$ y $1 - 4 = -3$ en la
ensanchada.

<!--en:a620ead4-->
En la muestra del propio modelo, todos los promedios quedan a menos de un par de errores
estándar de cero. Las tres funciones de prueba detectan sin dificultad la
muestra desplazada, con valores cercanos a $-0.50$, $-0.25$ y $-0.15$. La
muestra ensanchada ofrece un panorama distinto: como su media sigue siendo cero,
$g = 1$ devuelve un valor próximo a cero (del orden de una centésima) y pasa por
alto por completo un error de un factor de cuatro en la varianza. Solo
$g(x) = x$ (cerca de $-3$) y $g(x) = \sin x$ (cerca de $-0.4$) delatan la
discrepancia. Cualquier función de prueba individual examina un solo aspecto de
la muestra, y una distribución incorrecta puede coincidir fácilmente con el
modelo en ese aspecto.

<!--en:ac982d5e-->
Para entender por qué $g = 1$ detecta el desplazamiento pero no la varianza,
observemos que toda distribución de datos suave $P$ satisface su propia
identidad de Stein, $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$. Al sustituir
esta relación en la esperanza de Stein del modelo se obtiene

<!--en:191998b9-->
Así, el promedio de prueba no es más que la diferencia entre ambos scores,
ponderada por $g$. En la muestra desplazada, esa diferencia de scores es la
constante $-x + (x - 0.5) = -0.5$, que $g = 1$ capta por completo. En la muestra
ensanchada, la diferencia de scores es $-x + x/4 = -\tfrac{3}{4}x$, una función
impar cuya integral respecto a cualquier densidad simétrica es cero cuando se
pondera por $g = 1$. Ninguna función de prueba individual puede estar
correlacionada con toda diferencia de scores posible.

<!--en:1e159305-->
## La discrepancia de Stein con núcleo

<!--en:c89a8cd4-->
Dado que una única función de prueba solo comprueba una propiedad, procedemos como en la :numref:`sec_mdl-ipm-mmd` para la discrepancia máxima de medias (MMD): probamos a la vez toda una familia de funciones, en concreto todas las funciones de la bola unitaria de un espacio de características de un núcleo reproductor, y tomamos el mayor incumplimiento. Sorprendentemente, este supremo sobre infinitas funciones de prueba vuelve a reducirse a una forma cerrada construida a partir de evaluaciones del núcleo sobre pares de puntos de datos.

<!--en:a463be8a-->
Sea $\mathcal{A}_Q$ el operador de Stein de $Q$, definido por $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$. La identidad de Stein establece que $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$, por lo que medimos en qué medida $P$ incumple la identidad del modelo mediante $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$.

<!--en:6511f9b5-->
Consideremos funciones de prueba de la forma $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ con mapa de características $\boldsymbol{\varphi}$ y $\|\mathbf{w}\| \leq 1$. Por linealidad, el operador de Stein actúa directamente sobre las características: $(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$, donde $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$. Por la desigualdad de Cauchy-Schwarz, el supremo de $\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ sobre la bola unitaria es $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$. Al elevar al cuadrado esta norma se obtiene $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$ para dos realizaciones aleatorias independientes $x, x' \sim P$. Al desarrollar el producto interno aparecen cuatro términos, cada uno expresado en función del núcleo $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ y sus derivadas parciales:

<!--en:ce6796b7-->
Al reunir estos cuatro términos con los pesos del score se define el **núcleo de Stein** de $Q$:

<!--en:331c1efb-->
La **discrepancia de Stein con núcleo** (en inglés, kernel Stein discrepancy, KSD) al cuadrado es entonces la esperanza del núcleo de Stein sobre dos realizaciones aleatorias independientes de los datos:

<!--en:5ff25df0-->
Como esta esperanza solo depende de $P$, una muestra $x_1, \ldots, x_N$ de $P$ proporciona el estimador insesgado

<!--en:188f3662-->
que es el mismo promedio por pares fuera de la diagonal empleado en la MMD. En estadística, un promedio de esta forma sobre tuplas distintas se denomina estadístico U (en inglés, U-statistic), de ahí el nombre de la función `ksd2_ustat` más abajo.

<!--en:c96d0938-->
Para entender qué mide en realidad la KSD, aplicamos la :eqref:`eq_mdl-stein-score-diff` a cada coordenada de $\boldsymbol{\varphi}$. Así obtenemos $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$, y al elevar la norma al cuadrado resulta

<!--en:3d84ef59-->
Así, la KSD es una variante suavizada mediante un núcleo de la divergencia de Fisher $D_{\textrm{F}}(P\|Q)$: en lugar de elevar al cuadrado la diferencia de scores en cada punto por separado, multiplica dicha diferencia entre pares de puntos de datos ponderados por $k(x, x')$. Lamentablemente, esto implica que la KSD hereda el punto ciego respecto a los pesos de los modos y lo agrava aún más. Para las mezclas separadas de la :numref:`sec_mdl-fisher-divergence`, ahora *ambos* puntos de un par deben caer en el valle vacío donde los scores difieren, por lo que $\mathrm{KSD}^2$ decae aproximadamente como $e^{-m^2}$, el cuadrado de la tasa de la divergencia de Fisher (ejercicio :exref:`ex_mdl-divergences-distances-score-blindness`e).

<!--en:34dee076-->
Cuando se conocen ambos scores, la :eqref:`eq_mdl-ksd-score-diff` permite predecir el valor poblacional exacto. Supongamos que los datos siguen $P = \mathcal{N}(0, 1)$ y comparémoslos con tres modelos candidatos. Frente al modelo verdadero $\mathcal{N}(0, 1)$, la diferencia de scores se anula y $\mathrm{KSD}^2 = 0$. Frente al modelo desplazado $\mathcal{N}(1, 1)$, la diferencia de scores es $-(x - 1) - (-x) = 1$ en todo punto, de modo que $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. Para el núcleo RBF $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ con escala de longitud $\ell$, se trata de la misma integral gaussiana que vimos en la :numref:`sec_mdl-ipm-mmd`: como $X - X' \sim \mathcal{N}(0, 2)$, la esperanza vale $(1 + 2/\ell^2)^{-1/2}$, lo que para $\ell = 1$ da $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

<!--en:f2600f95-->
El tercer candidato es la densidad cuártica no normalizada $\tilde{q}(x) = e^{-x^4/4}$ de la :numref:`sec_mdl-fisher-divergence`, cuya constante de normalización nunca necesitamos. Su score es $-x^3$, por lo que la diferencia de scores es $x - x^3$; la integral doble resultante en la :eqref:`eq_mdl-ksd-score-diff` no tiene forma cerrada elemental, así que `ksd2_population` la evalúa a continuación por cuadratura sobre una cuadrícula (algo que aquí podemos hacer solo porque conocemos la densidad real de los datos en este benchmark sintético).

<!--en:b5a7cbf1-->
Para el núcleo RBF unidimensional, las derivadas de la :eqref:`eq_mdl-stein-kernel` son $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$, $\partial_x k = -\frac{x - x'}{\ell^2}\, k$ y $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$. En el código siguiente, `dk_dy` es la derivada respecto al segundo argumento y `kappa` almacena la matriz de valores $k_Q(x_i, x_j)$. Probamos una única muestra de $2{,}000$ puntos de $\mathcal{N}(0, 1)$ frente a los tres modelos, pasando a `ksd2_ustat` únicamente la función score de cada modelo.

<!--en:a1b6bdd1-->
Frente al modelo verdadero, la estimación queda a unas pocas milésimas de cero (e incluso puede ser ligeramente negativa, como ocurre con cualquier estimador insesgado de cero). Frente al modelo desplazado, se sitúa cerca del valor predicho $1/\sqrt{3} \approx 0.58$, por lo general con una desviación de alrededor de $0.1$. Frente a la cuártica, alcanza varias décimas, claramente lejos de cero. Aquí el valor poblacional es $0.32$, aunque una sola muestra puede desviarse fácilmente en $0.1$ o más porque el score cúbico $-x^3$ crece rápidamente en las colas, de modo que unos pocos puntos extremos pueden dominar el promedio.

<!--en:2c6f510f-->
Observemos que en las tres pruebas solo cambió la función score. La muestra de datos permaneció fija, nunca muestreamos de ningún modelo y la constante de normalización $Z \approx 2.56$ de la cuártica nunca apareció en el código.

<!--en:5ecc251f-->
Con el núcleo RBF, un valor poblacional nulo es fiable: para densidades de datos suaves bajo condiciones leves de regularidad sobre los scores, $\mathrm{KSD}^2(P, Q) = 0$ si y solo si $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`. Aun así, el ejemplo de las dos mezclas sirve de advertencia: «distinto de cero en teoría» no impide que el valor sea astronómicamente pequeño para distribuciones muy alejadas entre sí.

<!--en:b6703a37-->
Extender la KSD a $\mathbb{R}^n$ solo cambia la notación: $g$ pasa a ser un campo vectorial, el operador de Stein se convierte en $s_Q^\top g + \nabla \cdot g$, los productos de escalares de la :eqref:`eq_mdl-stein-kernel` se convierten en productos internos de vectores y el último término pasa a ser $\sum_i \partial_{x_i} \partial_{x'_i} k$. En la práctica, la KSD sirve como prueba de bondad de ajuste para modelos no normalizados y como herramienta de diagnóstico para muestreadores MCMC. Aplicar el operador de Stein al propio núcleo también proporciona una dirección de actualización determinista que desplaza partículas hacia $Q$, un algoritmo conocido como descenso de gradiente variacional de Stein (en inglés, Stein variational gradient descent) :cite:`Liu.Wang.2016`. Ninguno de los objetivos de entrenamiento de este libro utiliza la KSD directamente.

<!--en:5598e5d6-->
## Objetivos de entrenamiento y sus divergencias

<!--en:0e658cf2-->
En las dos secciones anteriores construimos tres grandes familias de comparaciones entre distribuciones, y esta sección añadió dos comparaciones basadas en el score. La :numref:`fig_mdl-divergence-taxonomy` presenta las tres familias y las divergencias que comparten. Omite la divergencia de Fisher, que queda fuera de las tres familias, así como la KSD: aunque la KSD tiene la forma de una métrica integral de probabilidad (un supremo sobre funciones de prueba), su clase de funciones de prueba depende del score del modelo y, por tanto, cambia con $Q$.

<!--en:4a9da3c7-->
![Las familias basadas en razones, funciones de prueba y transporte, junto con sus miembros compartidos. Las f-divergencias promedian una función convexa de la razón de densidades, las métricas integrales de probabilidad maximizan las diferencias de medias sobre una clase de funciones de prueba y las distancias de transporte óptimo miden el costo mínimo de desplazar masa. La variación total pertenece a las dos primeras familias y Wasserstein-1, a las dos últimas. (La variación total es también un costo de transporte que asigna un costo de 1 al desplazamiento de masa a cualquier distancia distinta de cero, omitido en el diagrama por claridad.) Los nombres recuadrados son métricas; JS y la divergencia de Hellinger al cuadrado $d_{\mathrm{H}}^2$ son cuadrados de métricas.](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
La :numref:`tab_mdl-divergence-objectives` organiza los objetivos de entrenamiento construidos a partir de estas comparaciones. Para cada objetivo, la tabla indica qué requiere del modelo y de los datos, junto con la divergencia que minimiza en el límite ideal de esperanzas exactas y, para los objetivos adversariales, con un crítico óptimo (la red auxiliar entrenada para distinguir muestras reales de muestras generadas en la :numref:`sec_mdl-f-gan-dual`). La cuarta columna retoma el caso de prueba diagnóstico que abrió la :numref:`sec_mdl-divergences-distances`: datos concentrados en un único punto $P = \delta_0$ y muestras del modelo en $Q = \delta_d$ a una distancia $d$. Cualquier comparación que permanezca constante al variar $d$ deja a ese modelo sin gradiente que apunte hacia los datos.

<!--en:bd444773-->
:Objetivos de entrenamiento, ordenados según lo que necesitan, y las divergencias que minimizan cuando los promedios son exactos y el crítico es óptimo. La columna sobre masas puntuales muestra el valor para $\delta_0$ frente a $\delta_d$ con $d \neq 0$; $f(0)$ y $f'(\infty)$ son los límites de $f(u)$ en $0$ y de $f(u)/u$ en el infinito, y la fila de la MMD utiliza el núcleo RBF con escala de longitud $\ell$.

<!--en:c72b02d4-->
| Qué necesita el objetivo | Objetivo | Divergencia | Dos masas puntuales a distancia $d$ | Tratado en |

<!--en:3ea906a1-->
| densidad del modelo en los puntos de datos | máxima verosimilitud (modelos autorregresivos, flujos) | KL directa | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| muestras de ambas, mediante un crítico | GAN original | Jensen-Shannon | $\log 2$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| muestras de ambas, mediante un crítico | f-GAN | la $D_f$ elegida | $f(0) + f'(\infty)$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| muestras de ambas, sin crítico con un núcleo fijo | emparejamiento de momentos, pruebas de dos muestras | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, plana más allá de unas pocas $\ell$ | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| muestras de ambas, un crítico 1-Lipschitz | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| muestras del modelo, su densidad en ellas y la densidad objetivo sin normalizar | inferencia variacional, distribución a posteriori del VAE | KL inversa | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| score del modelo, muestras de los datos | score matching, modelos de difusión | Fisher | indefinida (una masa puntual no tiene score) | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| score del modelo, muestras de los datos | pruebas de bondad de ajuste, calidad de muestreadores | KSD | indefinida (una masa puntual no tiene score) | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
Leída de arriba abajo, la tabla sirve como guía práctica de decisión, ya que sus filas están ordenadas según lo que puede proporcionar un modelo. Siempre que se pueda evaluar la densidad normalizada del modelo y esta sea positiva allí donde puedan aparecer datos, conviene entrenar por máxima verosimilitud: la KL directa solo necesita los datos, ofrece una estimación muestral insesgada y penaliza dejar sin cubrir cualquier modo de los datos. Cuando un modelo solo puede generar muestras, existen tres opciones. Entrenar un crítico aprendido como en una GAN (:numref:`sec_basic_gan`) es la opción habitual para modelos basados únicamente en muestras sobre datos complejos como imágenes, donde no sabemos de antemano qué características distinguen las muestras reales de las generadas. Hoy en día se trata sobre todo de generadores de un solo paso destilados de modelos de difusión y de los decodificadores de autocodificadores latentes. Los inconvenientes de un crítico aprendido son que la divergencia estimada tiene sesgo a la baja y se aplana cuando el modelo está lejos de los datos (:numref:`sec_mdl-f-gan-dual`). El crítico 1-Lipschitz óptimo carece de ese tramo plano, porque $W_1$ mantiene una pendiente constante a cualquier distancia. Sin embargo, los críticos entrenados no siempre se comportan como sus versiones óptimas: en el experimento de la :numref:`subsec_gan_objectives_separated_start`, un crítico logístico entrenado aún presenta pendiente en muestras generadas lejanas, y un crítico de $W_1$ mantenido cerca de una pendiente unitaria mediante la habitual penalización bilateral del gradiente lleva al generador hasta los datos y después hace que los sobrepase. Un núcleo fijo evita por completo entrenar una segunda red y logra un error de estimación de $O(N^{-1/2})$ en cualquier dimensión (:numref:`sec_mdl-ipm-mmd`), lo que lo hace ideal para pruebas de dos muestras y evaluación de muestras. Suele aplicarse a características aprendidas, porque la MMD de un núcleo fijo se debilita a medida que crece la dimensión de los datos en bruto y su gradiente se desvanece más allá de unas pocas escalas de longitud.

<!--en:e753139e-->
Las tres últimas filas cubren los casos en los que se desconoce una constante de normalización. Cuando la densidad *objetivo* no está normalizada mientras que el *modelo* proporciona tanto muestras como una densidad tratable (como en la inferencia variacional), se aplica la KL inversa, con el riesgo de colapsar sobre un único modo. Cuando el propio modelo solo se conoce a través de su score, la divergencia de Fisher (mediante score matching) es la opción natural, siempre que añadamos ruido a múltiples escalas para no perder de vista los pesos de los modos distantes, tal como hacen los modelos de difusión (:numref:`sec_diffusion-denoising`).

<!--en:1b972753-->
Esta tabla indica *qué* comparación persigue cada objetivo, pero no con qué fiabilidad podemos estimarla a partir de datos finitos. Todo estimador basado en muestras de las tres últimas secciones (la cota del crítico, $\textrm{MMD}^2$ y $\mathrm{KSD}^2$) conlleva un error de estimación y, además, la cota del crítico tiene sesgo a la baja. Las dos secciones siguientes pasan de comparar dos distribuciones a medir la dependencia entre dos variables aleatorias: la :numref:`sec_mdl-mutual-information` utiliza la divergencia KL para definir cuánta información aporta una variable sobre otra, y la :numref:`sec_mdl-mi-estimation` analiza cuánta dependencia puede certificar en realidad una muestra de $n$ pares.

<!--en:30ac03ff-->
## Resumen

<!--en:87f9b38d-->
Incluso cuando la constante de normalización de un modelo es intratable, podemos
compararlo con los datos mediante su score, es decir, el gradiente de la
log-densidad respecto a la entrada, porque la constante desaparece al derivar. La
divergencia de Fisher promedia la diferencia al cuadrado entre los scores de los
datos y del modelo, y la identidad de Stein elimina el score desconocido de los
datos con una sola integración por partes, lo que da lugar al score matching. Sin
embargo, como los scores son puramente locales, no pueden percibir cómo se
reparte la masa de probabilidad entre modos alejados: para dos mezclas separadas
por diez desviaciones estándar, la divergencia de Fisher cae a
$4 \times 10^{-6}$, mientras que la divergencia KL se mantiene en $0.339$ nats.
Si en cambio aplicamos la identidad de Stein al modelo, obtenemos la
discrepancia de Stein con núcleo, que contrasta muestras solo a partir del score
del modelo. En última instancia, el objetivo de entrenamiento adecuado depende de
lo que el modelo pueda proporcionar: una densidad normalizada, muestras o un
score.

<!--en:2294243a-->
## Ejercicios

<!--en:78cbd4ce-->
1. **Divergencia de Fisher y momentos de Stein.** Recuerde que el score de
   $\mathcal{N}(\mu, \sigma^2)$ es $-(x - \mu)/\sigma^2$.
    1. Calcule en forma cerrada la divergencia de Fisher de la
       :eqref:`eq_mdl-fisher-div-def` entre $\mathcal{N}(\mu_1, \sigma_1^2)$ y
       $\mathcal{N}(\mu_2, \sigma_2^2)$, y verifique que se reduce a
       $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ cuando las varianzas son iguales. ¿Es
       simétrica la divergencia de Fisher?
    1. Aplique la identidad de Stein de la :eqref:`eq_mdl-stein-identity` para
       $\mathcal{N}(0, 1)$ a $g(x) = x^k$ para deducir la recurrencia
       $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$, y úsela para calcular
       $\mathbb{E}[X^4]$ y $\mathbb{E}[X^6]$. ¿Qué se obtiene con $g(x) = 1$
       para cualquier densidad que cumpla las condiciones de la identidad?
    1. Suponga que una distribución $P$ sobre $\mathbb{R}$ tiene momentos
       finitos de todos los órdenes y satisface
       $\mathbb{E}_P[g'(X) - X g(X)] = 0$ para todo polinomio $g$. A partir del
       hecho de que la distribución normal queda determinada de forma única por
       sus momentos, explique por qué $P = \mathcal{N}(0, 1)$. Considere ahora
       $P(X = 1) = P(X = -1) = \tfrac{1}{2}$ y demuestre que cumple la identidad
       para todo polinomio $g$ de grado como máximo $2$, pero falla para
       $g(x) = x^3$. ¿Qué implica esto para una prueba de bondad de ajuste que
       solo comprueba la identidad de Stein en polinomios hasta un grado fijo?
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **Ceguera del score ante los pesos de mezcla.** ● Sea
   $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$.
    1. En el texto se calculan $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ y
       $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ para $m \in \{1, 3, 5\}$. Extienda el
       cálculo a $m \in \{1, \ldots, 6\}$. Demuestre que la divergencia KL se
       aproxima a $0.4 \log\tfrac{7}{3} \approx 0.339$ y determine la tasa de
       decaimiento de la divergencia de Fisher ajustando $\log D_{\textrm{F}}$
       frente a $m^2$.
    1. Deduzca la fórmula del score $s_w(x) = -x + m \tanh(m x - c_w)$ a partir
       de las responsabilidades de las componentes. Demuestre que $s_{0.7}$ y
       $s_{0.3}$ alcanzan su mayor diferencia en $x = 0$, con un valor de
       $0.8\,m$, y sustituya $u = m x$ en la integral de la divergencia de
       Fisher para probar que escala como $C\, m\, e^{-m^2/2}$ para $m$ grande,
       donde $C$ solo depende de los pesos. Compare este resultado con la tasa
       ajustada en (a). ¿Qué implica esto para los pesos de mezcla aprendidos
       mediante score matching :cite:`Wenliang.Kanagawa.2020`?
    1. Añada ruido independiente $\mathcal{N}(0, \sigma^2)$ a muestras de ambas
       mezclas, de modo que cada componente pasa a ser
       $\mathcal{N}(\pm m, 1 + \sigma^2)$. Repita (a) en $m = 5$ para
       $\sigma \in \{0, 0.5, 1, 2\}$. ¿Cómo afecta la adición de ruido a cada
       divergencia? Un ruido intenso revela los pesos de mezcla pero difumina la
       forma de cada modo, mientras que un ruido débil produce el efecto
       contrario. ¿Por qué un modelo que ajusta los scores en varios niveles de
       ruido puede recuperar ambos aspectos :cite:`song2019generative`?
    1. Sean $P_t$ y $Q_t$ dos distribuciones obtenidas tras añadir ruido
       independiente $\mathcal{N}(0, t)$ a ambas. Para dos gaussianas de igual
       varianza $\sigma^2$ (que el ruido eleva a $\sigma^2 + t$), compruebe a
       partir de las expresiones en forma cerrada del texto que
       $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$.
       Esta identidad se cumple para cualquier par de densidades suaves.
       Confírmela mediante una diferencia finita para las dos mezclas en $m = 5$
       y $t \in \{1, 4, 9\}$, y concluya que
       $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$.
       ¿En qué nivel de ruido es mayor la divergencia de Fisher? ¿Qué indica
       esta integral sobre ajustar los scores en un único nivel de ruido frente
       a hacerlo en todos los niveles de ruido
       :cite:`Song.Durkan.Murray.ea.2021`?
    1. La discrepancia de Stein con núcleo comparte el mismo punto ciego. Evalúe
       la :eqref:`eq_mdl-ksd-score-diff` para las dos mezclas por cuadratura en
       una cuadrícula, con el núcleo RBF de $\ell = 1$ y $m \in \{1, 3, 5\}$, y
       compárela con las divergencias de Fisher del texto (en $m = 5$ debería
       obtener aproximadamente $10^{-11}$). Adapte `ksd2_population` del texto y
       sustituya $\mathcal{N}(0, 1)$ por $P_{0.7}$ como distribución de datos.
       ¿Dónde deben caer ambos puntos de un par para contribuir y qué anchura
       tiene esa región en relación con $\ell$? Concluya que $\mathrm{KSD}^2$
       decae como $e^{-m^2}$. ¿Ayudaría elegir una escala de longitud menor?
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **Score matching para un modelo gaussiano.** Sea $P$ una distribución de
   datos con media $a$ y varianza $v$, tome el modelo
   $Q = \mathcal{N}(\mu, \sigma^2)$ y denote por
   $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ la parte de la
   :eqref:`eq_mdl-score-matching-line` que depende del modelo.
    1. Demuestre que $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$ y
       compruebe que se minimiza en $\mu = a$ y $\sigma^2 = v$, con
       independencia del resto de $P$. Compare este resultado con la gaussiana
       que minimiza la divergencia KL directa (:numref:`sec_mdl-fwd-vs-rev-kl`).
    1. En el mínimo, $J = -1/(2v)$, por lo que la divergencia de Fisher de $P$ a
       su mejor aproximación gaussiana es
       $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$. Aplique la identidad
       de Stein para $P$ a $g(x) = x - a$ y después la desigualdad de
       Cauchy-Schwarz para demostrar que $\mathbb{E}_P[s_P^2] \geq 1/v$, con
       igualdad si y solo si $P$ es gaussiana. ¿Qué densidad de una varianza
       dada tiene el menor score cuadrático medio?
    1. Reparametrice el modelo como
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$.
       Demuestre que $J$ es una función cuadrática de $\boldsymbol{\theta}$, de
       modo que el score matching se reduce a resolver dos ecuaciones lineales
       en los momentos de los datos. Demuestre que ocurre lo mismo para
       cualquier modelo de la familia exponencial
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$.
       ¿Qué necesitaría calcular en cambio la máxima verosimilitud?
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **Una cuártica no normalizada.** Sea
   $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ con $\theta > 0$.
    1. Calcule el score. Aplique la identidad de Stein con $g(x) = x$ y con
       $g(x) = x^3$ para demostrar que, bajo el modelo,
       $\mathbb{E}[X^4] = 1/\theta$ y
       $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$, sin calcular la
       constante de normalización. ¿Puede la identidad de Stein con un polinomio
       $g$ determinar también $\mathbb{E}[X^2]$?
    1. En el texto se deduce el estimador de score matching
       $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$, donde la barra indica
       el promedio muestral. Demuestre que la constante de normalización escala
       como $Z(\theta) = \theta^{-1/4} Z(1)$ y que la máxima verosimilitud
       produce $\hat\theta = 1 / \overline{x^4}$. Use el apartado (a) para
       argumentar que ambos estimadores convergen al verdadero valor de $\theta$
       en una muestra grande del modelo, aunque sean funciones distintas de los
       datos.
    1. Si $U$ sigue una distribución gamma con forma $\tfrac{1}{4}$ y escala
       $1$, entonces $(4U/\theta)^{1/4}$ con signo aleatorio tiene densidad
       $\tilde{q}_\theta / Z(\theta)$. Extraiga $1{,}000$ puntos en
       $\theta = 1$, calcule ambas estimaciones y repita el procedimiento
       $2{,}000$ veces. ¿Qué estimador tiene menor desviación estándar y en qué
       factor? ¿A qué renuncia el score matching a cambio de evitar $Z$?
    1. Suponga ahora que los datos siguen una distribución normal estándar (como
       en el experimento de KSD), de modo que ningún modelo cuártico es exacto.
       En una muestra grande, los dos estimadores de (b) convergen a
       $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ y a
       $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Evalúe `ksd2_population` en los
       scores de ambos ajustes y encuentre el valor de $\theta$ que la minimiza.
       Tres criterios han seleccionado tres cuárticas distintas. ¿Por qué esto
       no supone una contradicción y bajo qué condición coincidirían los tres?
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **La escala de longitud del núcleo de Stein.** Tome como datos
   $P = \mathcal{N}(0, 1)$, como en el experimento de KSD, y use el núcleo RBF
   con escala de longitud $\ell$.
    1. Para el modelo $\mathcal{N}(\mu, 1)$, use la
       :eqref:`eq_mdl-ksd-score-diff` para demostrar que
       $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$. ¿Cuál es su límite
       cuando $\ell \to \infty$? ¿Qué única función de prueba $g$ produce ese
       mismo límite como el cuadrado de $\mathbb{E}_P[g' + g\, s_Q]$?
    1. Para el modelo $\mathcal{N}(0, 4)$, cuyo score es $-x/4$, demuestre que
       $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$.
       (Indicación: reescriba $X X'$ en función de las variables independientes
       $X + X'$ y $X - X'$). Demuestre que este valor se maximiza en $\ell = 1$,
       la desviación estándar de los datos, y tiende a cero cuando
       $\ell \to \infty$. Explique este límite a partir de su respuesta a (a).
    1. Compruebe ambas fórmulas con `ksd2_population` en
       $\ell \in \{0.25, 1, 4, 16\}$ y calcule los cuatro valores
       correspondientes para el modelo cuártico con score $-x^3$. ¿Por qué
       ninguna escala de longitud única puede ser óptima frente a todos los
       modelos incorrectos?
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[Discusiones](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
Comparaciones basadas en scores<br>**Función score de Stein · divergencia de Fisher · ceguera ante los pesos de los modos · identidad de Stein · score matching · KSD**

<!--en:a6c5f840-->
::: {.slide title="Constante de normalización intratable en modelos basados en energía"}

<!--en:3fdccfb8-->
[Motivación: densidades no normalizadas]{.kicker}

<!--en:a701fe7c-->
Un **modelo basado en energía (EBM)** define $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$ con integral de normalización $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$:

<!--en:f35d9090-->
- **Por qué fallan MLE y las GAN:** MLE necesita el término intratable $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$, mientras que las GAN, MMD y $W_1$ requieren costosas muestras MCMC de Langevin de $Q_{\boldsymbol{\theta}}$.

<!--en:dbba3c92-->
- **Salida mediante el score:** Derivar respecto a la entrada $\mathbf{x}$ elimina $\log Z(\boldsymbol{\theta})$ en una sola pasada hacia atrás.

<!--en:23e30755-->
::: {.slide title="La función score elimina la constante de normalización Z"}

<!--en:794f76ee-->
[Gradientes de la log-densidad]{.kicker}

<!--en:e6efab76-->
En cada punto $\mathbf{x} \in \mathbb{R}^n$, el **score (de Stein)** apunta en la dirección de máximo ascenso de la log-densidad:

<!--en:a8626570-->
- **Definición e invariancia respecto a $Z$:** Como $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$:
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **Resorte restaurador gaussiano:** Para $\mathcal{N}(\mu, \sigma^2)$, $s(x) = -\frac{x - \mu}{\sigma^2}$ atrae $x$ hacia $\mu$ con rigidez $1/\sigma^2$.

<!--en:7a8125e4-->
- **Relevo en mezclas:** Para $p(x) = \sum_k w_k p_k(x)$, la regla de la cadena pondera el score de cada componente por su responsabilidad a posteriori $r_k(x) = \frac{w_k p_k(x)}{p(x)}$:
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="Scores estables de mezclas en código"}

<!--en:46a9f8d2-->
[Ponderación de responsabilidades en dominio logarítmico]{.kicker}

<!--en:1a7ce87f-->
Restar la mayor log-componente $c_{\max}(x)$ evita el subdesbordamiento en las colas para la log-densidad y el score de la mezcla:

<!--en:c996815c-->
::: {.slide title="La divergencia de Fisher compara campos de scores"}

<!--en:12d20ac4-->
[Discrepancia cuadrática media de scores]{.kicker}

<!--en:cf26f38e-->
La **divergencia de Fisher** mide la distancia euclidiana al cuadrado esperada entre el score de los datos $s_P(\mathbf{x})$ y el score del modelo $s_Q(\mathbf{x})$, promediada bajo la distribución de datos $P$:

<!--en:a7ebf69b-->
- **Identidad de los indiscernibles en soportes conexos:** Es claro que $D_{\textrm{F}}(P \| Q) \ge 0$. Si $p$ y $q$ son estrictamente positivas y suaves en una región **conexa**, $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$, y $\int p = \int q = 1$ obliga a que $c = 1$ ($P = Q$).

<!--en:bcc4d779-->
- **Dependencia de la escala de coordenadas (unidades de $1/x^2$ frente a nats adimensionales):**
  Para dos gaussianas $\mathcal{N}(\mu_1, \sigma^2)$ y $\mathcal{N}(\mu_2, \sigma^2)$ separadas por $\Delta = |\mu_1 - \mu_2|$, la diferencia de scores es idénticamente $\Delta/\sigma^2$, lo que produce:
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  Duplicar la escala de coordenadas ($x \mapsto 2x$) deja $D_{\textrm{KL}}$ invariante, pero divide $D_{\textrm{F}}$ por $4$.

<!--en:5f8a096b-->
::: {.slide title="El punto ciego de los scores ante los pesos de los modos"}

<!--en:834a24eb-->
[Por qué importa el soporte conexo]{.kicker}

<!--en:64837436-->
Comparar $P_{0.7}$ y $P_{0.3}$ para $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ con separación $m = 5$:

<!--en:0fc406f6-->
- **Idénticos dentro de ambos modos:** Cerca de $x \approx \pm m$, $\tanh(\pm m^2 - c_w) \approx \pm 1$ tanto para $w = 0.7$ como para $w = 0.3$, por lo que $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$.

<!--en:b42f2d68-->
- **La discrepancia se oculta en el valle vacío:** En $x \approx 0$, $p(0) \approx 1.5 \times 10^{-6}$, lo que hace colapsar $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$.

<!--en:d18390ab-->
::: {.slide title="Medición del colapso exponencial de la divergencia de Fisher"}

<!--en:76c5b72d-->
[Demostración por cuadratura]{.kicker}

<!--en:49dbf667-->
A medida que la separación entre modos $m$ crece de $1$ a $5$, $D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ converge a la divergencia discreta de los pesos $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$, mientras que $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ cae cuatro órdenes de magnitud ($\sim e^{-m^2/2}$):

<!--en:22456f9d-->
::: {.slide title="Cómo el ruido multiescala corrige la ceguera ante los pesos de los modos"}

<!--en:49a58abf-->
[Por qué los modelos de difusión perturban los datos]{.kicker}

<!--en:f3525c67-->
- **Mezcla limpia ($\sigma_{\textrm{noise}} = 0$):** Los modos en $\pm 5$ están separados por $10\sigma$ con una densidad en el valle $p(0) = 1.5 \times 10^{-6}$, lo que vuelve a $D_{\textrm{F}}$ ciega a los pesos de mezcla $w$.

<!--en:18bb4b1b-->
- **Mezcla con ruido ($\sigma_{\textrm{noise}} = 2$):** Convolucionar con $\mathcal{N}(0, 2^2)$ amplía la varianza a $\sigma_{\textrm{tot}}^2 = 5$ (separación de $4.47\sigma$) y eleva $10{,}000\times$ la densidad en el valle, hasta $1.5 \times 10^{-2}$.

<!--en:13b3a340-->
- **Receta de difusión multiescala (Song y Ermon, 2019):** El ruido alto tiende puentes sobre los valles para aprender los pesos globales de los modos; el ruido bajo resuelve las formas locales.

<!--en:d6c0ce53-->
::: {.slide title="Desarrollo de la divergencia de Fisher: el score desconocido de los datos"}

<!--en:0e0821cd-->
[El obstáculo de la estimación a partir de muestras]{.kicker}

<!--en:1a5cf760-->
Incluso en un solo modo conexo, ¿cómo se puede minimizar $D_{\textrm{F}}(P \| Q)$ cuando los datos $P$ solo se observan como una muestra finita $\{x_i\}_{i=1}^N$ y no se dispone de una fórmula para el score de los datos $s_P(x)$?

<!--en:82924265-->
- **Desarrollo del cuadrado de la diferencia de scores en 1D:**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **Aislamiento del obstáculo:** Solo el término cruzado central $-\mathbb{E}_P[s_P(x)s_Q(x)]$ involucra tanto la pendiente desconocida de los datos $s_P(x) = p'(x)/p(x)$ como el modelo $Q$.

<!--en:551a115c-->
- **Idea clave:** Como $p(x) s_P(x) = p'(x)$, el término cruzado es la integral $-\int p'(x) s_Q(x)\,dx$, lo que invita a aplicar integración por partes.

<!--en:f9825b70-->
::: {.slide title="Identidad de Stein: integración por partes en densidades"}

<!--en:2219e63c-->
[Eliminación de derivadas desconocidas]{.kicker}

<!--en:07b9091b-->
Para toda densidad suave $p(x) > 0$ y función de prueba $g(x)$ con $g(x)p(x) \to 0$ en $\pm\infty$:

<!--en:7d133490-->
- **Demostración en una línea por integración por partes:** Como $p'(x) = p(x)s_p(x)$, $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$.

<!--en:394d3a32-->
- **Lema de Stein gaussiano ($s_p(x) = -x$):** $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$ para $X \sim \mathcal{N}(0, 1)$.

<!--en:61707000-->
::: {.slide title="Score matching de Hyvärinen mediante la identidad de Stein"}

<!--en:1e1a7ef0-->
[Entrenamiento de modelos no normalizados]{.kicker}

<!--en:eb6f7edd-->
Elegir $g(x) = s_Q(x)$ en la identidad de Stein sustituye el término cruzado desconocido $-\mathbb{E}_P[s_P s_Q]$ por $+\mathbb{E}_P[s_Q'(x)]$:

<!--en:c559df1f-->
- **Sin necesidad de $Z$ ni de $s_P$:** Minimizar $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ entrena modelos no normalizados directamente sobre muestras de datos.

<!--en:e80e6cab-->
- **Geometría de los dos términos:** $\tfrac12\|s_Q\|^2$ lleva la pendiente hacia $\mathbf{0}$ en los puntos de datos, mientras que $\textrm{tr}(\nabla s_Q) < 0$ curva la log-densidad hacia abajo para formar un pico.

<!--en:9b5709f3-->
::: {.slide title="Ejemplo resuelto: ajuste de una densidad cuártica no normalizada"}

<!--en:95382f59-->
[Score matching en forma cerrada]{.kicker}

<!--en:c8c3ab2e-->
Ajustar la densidad cuártica no normalizada $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ ($\theta > 0$) a los datos $x_1, \ldots, x_N$ sin calcular nunca $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$:

<!--en:5e4bb706-->
- **Paso 1 (Calcular el score del modelo y su derivada):**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **Paso 2 (Formar el objetivo empírico de score matching):** Con $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$:
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **Paso 3 (Resolver la ecuación cuadrática en $\theta$):** Igualar $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$ produce el estimador en forma cerrada $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$ a partir de dos momentos empíricos.
  *(Nota: En $\mathbb{R}^n$, calcular $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ requiere $n$ pasadas hacia atrás, lo que motiva el sliced score matching y el denoising score matching en el capítulo §{num:chap_diffusion} y §{sec_mdl-score-matching-diffusion-flow}.)*

<!--en:9ff97ebe-->
::: {.slide title="El operador de Stein como diagnóstico de bondad de ajuste"}

<!--en:8c16c026-->
[Prueba de muestras frente a un score]{.kicker}

<!--en:5aa9da10-->
¿Qué ocurre si se invierten los papeles y se aplica la identidad de Stein al *modelo* $Q$ en lugar de a los datos $P$? Definir el **operador de Stein** lineal $\mathcal{A}_Q$ del modelo $Q$:

<!--en:a7e7c2ac-->
- **Prueba de bondad de ajuste sin $Z$ ni muestras del modelo:** Dadas muestras de datos $x_1, \ldots, x_N \sim P$, si el promedio empírico $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ se desvía significativamente de $0$, se puede rechazar $P = Q$ usando únicamente $s_Q(x_i)$.

<!--en:88cc5aac-->
- **Qué mide en realidad $\mathbb{E}_P[\mathcal{A}_Q g]$:** Como $P$ satisface su propia identidad de Stein $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$, al sustituir en $\mathbb{E}_P[g' + s_Q g]$ se obtiene:
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  Cada función de prueba $g(x)$ sondea la proyección de la diferencia de scores $s_Q - s_P$ sobre $g$.

<!--en:19ba9dc6-->
::: {.slide title="Evaluación en código de muestras desplazadas y ensanchadas"}

<!--en:8f8ff0e8-->
[Puntos ciegos de una sola función de prueba]{.kicker}

<!--en:7cfa90f2-->
Al evaluar $Q = \mathcal{N}(0, 1)$ ($s_Q(x) = -x$, de modo que $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$) sobre $200{,}000$ realizaciones aleatorias de $\mathcal{N}(0, 1)$, $\mathcal{N}(0.5, 1)$ y $\mathcal{N}(0, 4)$ se observa por qué ninguna función de prueba $g$ basta por sí sola:

<!--en:e13f39a5-->
- Como $P = \mathcal{N}(0, 4)$ tiene una diferencia de scores impar $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$, la función par $g(x) = 1$ tiene integral $0$ y pasa por alto un error de varianza de $4\times$.

<!--en:ecb8b7ed-->
::: {.slide title="Discrepancia de Stein con núcleo (KSD) y núcleo de Stein"}

<!--en:31727af7-->
[Supremo sobre una bola de un RKHS]{.kicker}

<!--en:a525b465-->
Maximizar $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ sobre la bola unitaria del RKHS $\|\mathbf{w}\|_2 \le 1$ da la **discrepancia de Stein con núcleo**:

<!--en:33c1e85d-->
- **Núcleo de Stein $k_Q(x, x')$:** Solo usa el score del modelo $s_Q(x)$ y derivadas de $k(x, x')$, lo que permite contrastar la bondad de ajuste únicamente con muestras de datos, sin $Z$ ni muestreo de $Q$.

<!--en:db4ef684-->
::: {.slide title="Evaluación de estadísticos U insesgados de la KSD en código"}

<!--en:b8a28eb3-->
[Bondad de ajuste sin muestrear de Q]{.kicker}

<!--en:445d24dd-->
Con una única muestra de $N = 2{,}000$ puntos de datos de $P = \mathcal{N}(0, 1)$, el estadístico U fuera de la diagonal $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ separa claramente el modelo verdadero de los modelos desplazado y cuártico usando únicamente sus scores $s_Q$:

<!--en:ecd99da2-->
::: {.slide title="Taxonomía de las familias de comparación de distribuciones"}

<!--en:76d0f4d3-->
[Razón, función de prueba, transporte y score]{.kicker}

<!--en:600f94af-->
En §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores} se construyeron cuatro familias de comparaciones entre distribuciones:

<!--en:d02e6750-->
- **$f$-divergencias ($\mathbb{E}_Q[f(p/q)]$):** KL, KL inversa, $\chi^2$, Hellinger, JS, TV. Invariantes a la escala, pero se estancan en soportes disjuntos.

<!--en:d78fcfd3-->
- **Métricas integrales de probabilidad ($\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$):** TV ($|g| \le 1/2$), MMD (bola en un RKHS), $W_1$ ($\textrm{Lip}_1$). Estimables directamente a partir de muestras.

<!--en:fa74d0b8-->
- **Transporte óptimo ($\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$):** $W_1$, $W_2$ (FID), Sinkhorn. Sensible a la geometría a cualquier distancia.

<!--en:d214fa49-->
- **Basadas en el score ($D_{\textrm{F}}, \mathrm{KSD}$):** Comparan $\nabla_{\mathbf{x}} \log q$ sin la constante de normalización $Z$, pero son ciegas a los pesos de modos distantes.

<!--en:6b738290-->
::: {.slide title="Guía general de decisión: elección de una pérdida de entrenamiento"}

<!--en:6300d94a-->
[Adecuación del objetivo a las capacidades del modelo]{.kicker}

<!--en:458d902f-->
- **Densidad normalizada explícita $q_{\boldsymbol{\theta}} > 0$:** La máxima verosimilitud minimiza la **KL directa** (cubre todos los modos).

<!--en:059e8369-->
- **$q_{\boldsymbol{\theta}}$ tratable + densidad objetivo sin normalizar $\tilde{p}$:** La inferencia variacional (ELBO) minimiza la **KL inversa** (busca un solo modo).

<!--en:2c1f2751-->
- **Generador implícito de muestras o EBM:** Usar **MMD** (pruebas de dos muestras en forma cerrada), **WGAN / Sinkhorn $W_1$** (gradientes que no se anulan en las colas) o **score matching / KSD** (sin constante de normalización $Z$).

<!--en:01cfc43f-->
::: {.slide title="Repaso de conceptos: escala de Fisher, KSD y constantes de normalización"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:02ff1e8c-->
Preguntas de repaso sobre las comparaciones basadas en el score:

<!--en:5ce00f2a-->
1. **Cambio de escala de coordenadas ($D_{\textrm{F}}$ frente a $D_{\textrm{KL}}$):** Calcular $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ y $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$ para $P = \mathcal{N}(0, 1)$ frente a $Q = \mathcal{N}(1, 1)$, y luego para el par con coordenadas duplicadas $P = \mathcal{N}(0, 4)$ frente a $Q = \mathcal{N}(2, 4)$. ¿Por qué cambia una y no la otra?

<!--en:b2084bd1-->
2. **Predicción en forma cerrada de la KSD:** Con $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$, calcular el valor poblacional exacto de $\mathrm{KSD}^2$ entre los datos $P = \mathcal{N}(0, 1)$ y el modelo desplazado $Q = \mathcal{N}(1, 1)$ bajo el núcleo RBF $k(x, x') = e^{-(x-x')^2/2}$ ($\ell = 1$).

<!--en:3cf6ba6f-->
3. **Auditoría de un modelo basado en energía:** Dado un EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ con $Z$ intratable y sin muestreador MCMC, junto con un conjunto de datos $\{\mathbf{x}_i\}_{i=1}^N \sim P$, ¿cuáles entre $D_{\textrm{KL}}(P \| Q)$, $\textrm{JS}$, $\textrm{MMD}$, $W_1$, $D_{\textrm{F}}$ y $\mathrm{KSD}$ se pueden calcular u optimizar?

<!--en:d36b3183-->
::: {.slide title="Repaso de conceptos: escala de Fisher, KSD y constantes de normalización (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:b44fc459-->
1. **Cambio de escala:** En $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ ($\Delta=1, \sigma^2=1$), ambas valen $1/2$. En $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ ($\Delta=2, \sigma^2=4$), $D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ es invariante, mientras que $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ se reduce en un factor $4\times$ porque los scores tienen unidades de $1/x$.

<!--en:260a7b6c-->
2. **KSD desplazada:** Como $s_P(x) = -x$ y $s_Q(x) = -(x-1)$, la diferencia de scores es $s_Q(x) - s_P(x) = 1$ en todo punto. Así, $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$ (ya que $X - X' \sim \mathcal{N}(0, 2)$).

<!--en:bb3065ee-->
3. **Auditoría del EBM:** $\mathrm{KSD}^2(P, Q)$ se puede calcular directamente y $D_{\textrm{F}}(P \| Q)$ se puede optimizar salvo la constante de los datos $\tfrac12\mathbb{E}_P[s_P^2]$ mediante el score matching de Hyvärinen. La KL directa requiere $Z$, mientras que JS, MMD y $W_1$ requieren muestras de $Q$.

<!--en:00ef99f1-->
::: {.slide title="Resumen: comparaciones y objetivos basados en el score"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:5ced5987-->
| Concepto / método | Fórmula matemática | Propiedad clave / requisito | Papel y limitación en aprendizaje profundo |

<!--en:7e2e701f-->
| **Score de Stein** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | Elimina la constante de normalización $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | Campo vectorial de fuerzas restauradoras hacia modos de alta densidad |

<!--en:e7db5c7b-->
| **Divergencia de Fisher** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | Unidades de $1/x^2$; $0 \iff P = Q$ en soporte conexo | Decae como $\sim e^{-m^2/2}$ en modos aislados con pesos intercambiados |

<!--en:7962e9c8-->
| **Identidad de Stein** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | Integración por partes suponiendo $g(x)p(x) \to 0$ | Convierte derivadas desconocidas de la densidad en esperanzas muestrales |

<!--en:d836eaa3-->
| **Score matching** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | Igual a $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | Entrena EBM y modelos de difusión (con ruido multiescala) sin $Z$ |

<!--en:37f7cd04-->
| **Stein con núcleo (KSD)** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | Diferencia de scores suavizada por núcleo $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | Prueba no paramétrica de bondad de ajuste que solo requiere $s_Q$ y muestras de datos |
