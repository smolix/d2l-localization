<!--en:aa79663f-->
# Convergencia uniforme y generalización

<!--en:5367ada9-->
En la sección anterior vimos cómo colocar una barra de error a un promedio
calculado a partir de datos. Un clasificador evaluado en 10 000 imágenes
reservadas tiene un error verdadero a unos 1.4 puntos porcentuales de su
error de prueba, con una confianza del 95 %. Esa garantía se apoya en una
condición fácil de pasar por alto: el clasificador debe fijarse *antes* de
extraer las imágenes de prueba. En la práctica, rara vez trabajamos así.
Entrenamos muchas configuraciones, inspeccionamos sus puntuaciones de
validación y nos quedamos con la mejor. La puntuación que presentamos
pertenece a la ganadora de una competición, y esa ganadora es en parte la
configuración que tuvo más suerte en la muestra.

<!--en:e3a4c85d-->
El :numref:`chap_classification_generalization` introdujo este problema junto
con el remedio de Vapnik y Chervonenkis :cite:`Vapnik.Chervonenkis.1971`:
exigir una garantía que se cumpla simultáneamente para todas las funciones
candidatas, de modo que cubra automáticamente cualquiera que seleccione el
algoritmo de aprendizaje. Cuando la lista de candidatas es finita, la cota
solo se ensancha con el logaritmo del número de candidatas. Aquí recordamos
brevemente ese resultado para clases finitas y lo acompañamos de un
experimento concreto que muestra hasta dónde puede llegar la suerte al elegir:
lanzar 1000 monedas equilibradas 100 veces cada una y quedarse con la que
obtenga más caras. ¿Cuántas caras muestra?

<!--en:54d68adb-->
Sin embargo, el tema central de esta sección son las clases infinitas de
funciones que entrenamos en realidad. Para ellas, una idea posterior mide la
riqueza de una clase según lo bien que puede ajustar etiquetas puramente
aleatorias, como lanzamientos de moneda: su *complejidad de Rademacher*. Esta
medida explica por qué la capacidad de un modelo lineal depende de la norma
de sus pesos y no de su número de parámetros, y revela además dónde alcanza
su límite la convergencia uniforme: en modelos lo bastante flexibles como
para ajustar etiquetas aleatorias, como las redes profundas del texto
principal. En la parte final, retomamos el experimento de doble descenso de
la :numref:`subsec_double_descent` en un modelo lo bastante sencillo como
para calcular en forma cerrada cada pieza del mecanismo.

<!--en:0024ab22-->
## Convergencia uniforme

<!--en:0d42aa0c-->
Evaluar un modelo fijo en un conjunto de prueba y entrenar un algoritmo de
aprendizaje solo difieren en el orden de dos sucesos: elegir la función y
extraer la muestra. Aquí medimos cuánto distorsiona la puntuación invertir
ese orden y cuántos datos adicionales necesitamos cuando la elección depende
de la muestra.

<!--en:e2cfd7e7-->
### La mejor de muchas monedas

<!--en:60c5decf-->
Enunciemos primero la garantía para una sola función con la notación que
usaremos a lo largo de esta sección. Una muestra
$S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ consta de $n$ extracciones
independientes de una distribución desconocida, y una pérdida $\ell$ con
valores en $[0,1]$ puntúa cada predicción, por ejemplo la pérdida 0-1, que
vale $1$ ante un error y $0$ en caso contrario.

<!--en:43122124-->
El *riesgo empírico* de una función $f$ es su pérdida media en la muestra,
$\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$, mientras que su
*riesgo* es su pérdida esperada en una nueva realización aleatoria,
$R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$. (Para la pérdida 0-1, corresponden
al error empírico $\epsilon_\mathcal{S}(f)$ y al error poblacional
$\epsilon(f)$ del texto principal). Cuando $f$ se fija antes de extraer $S$,
$\hat R(f)$ es el promedio de $n$ términos independientes en $[0,1]$ con
media $R(f)$. Por tanto, la desigualdad de Hoeffding
(:numref:`sec_mdl-concentration-generalization`) acota
$P(|\hat R(f)-R(f)|\ge t)$ por $2e^{-2nt^2}$. Al igualar esta probabilidad de
fallo a $\delta=0.05$ y despejar $t$, obtenemos la semianchura
$\sqrt{\log(2/\delta)/(2n)}$, que el texto principal llama radio de
Hoeffding. Para $n=10{,}000$, esto da $0.0136$, los 1.4 puntos porcentuales
citados antes.

<!--en:650361e3-->
Un algoritmo de aprendizaje invierte el orden de los sucesos: busca en una
clase $\mathcal F$ de funciones y devuelve el predictor $\hat f$ con el menor
riesgo empírico $\hat R$ en la muestra observada. Cada $\hat R(f)$ fluctúa
alrededor de su riesgo verdadero $R(f)$, y el algoritmo elige de forma
natural una función cuya fluctuación aleatoria resultó favorable. Como
$\hat R(\hat f)$ es el mínimo de muchas cantidades fluctuantes, una
desigualdad válida para cada $f$ fija por separado deja de cubrirlo.

<!--en:431042e8-->
El experimento con monedas muestra cuán grande puede ser este efecto de
selección. Supongamos que lanzamos cada una de $k=1{,}000$ monedas
equilibradas $m=100$ veces. Para una sola moneda designada de antemano, la
desigualdad de Hoeffding con $\delta=0.05$ permite una desviación de
$\sqrt{\log 40/200}=0.136$ en la fracción de caras, de modo que esa moneda
cae entre 37 y 63 caras con probabilidad al menos del 95 % (la probabilidad
exacta es del 99.3 %). La mejor de las 1000 monedas no tiene esa garantía.
Repitamos el experimento 2000 veces para medir cuánto se aleja la moneda
ganadora y con qué frecuencia se sale de la banda de una sola moneda.

<!--en:b11c94e4-->
En un experimento típico, la mejor moneda muestra 66 caras, y en nueve de
cada diez experimentos cae entre 64 y 69. Se sale de la banda de una sola
moneda entre el 96 % y el 97 % de las ejecuciones, de modo que una garantía
válida para cualquier moneda elegida de antemano falla casi siempre para la
moneda elegida a posteriori. Ninguna moneda está sesgada: la ganadora se
desvía 16 puntos porcentuales solo porque inspeccionamos 1000 fluctuaciones
aleatorias y nos quedamos con la mayor.

<!--en:da2dd7ac-->
La :numref:`fig_mdl-gen-best-of-many` hace visible el motivo. Cualquier
moneda individual supera el límite superior de la banda con probabilidad
$0.0033$, un suceso raro por sí solo; sin embargo, entre 1000 monedas se
espera que unas $3.3$ lo hagan. Una cola que una sola moneda casi nunca
alcanza queda bien poblada en cuanto se lanzan mil monedas.

<!--en:f40b6f2c-->
![Histograma esperado de la fracción de caras para 1000 monedas equilibradas lanzadas 100 veces cada una, en escala logarítmica. Aunque la banda de Hoeffding al 95 % para una sola moneda cubre el 99 % de las monedas, se esperan unas 3.3 monedas por encima de su límite superior, y la mejor moneda suele situarse cerca de 0.66. La banda más ancha de la cota de la unión para las 1000 monedas cubre la mejor moneda.](../img/mdl-prob-gen-best-of-many.svg)

<!--en:d5b4d039-->
La selección de modelos en un conjunto de validación es exactamente el mismo
experimento con otros nombres: cada configuración es una moneda y cada
ejemplo de validación es un lanzamiento. Las configuraciones de validación
comparten los mismos ejemplos y tienen distintos errores verdaderos, a
diferencia de las monedas equilibradas independientes, pero la cota que
deduciremos a continuación no requiere ni independencia entre candidatas ni
medias iguales.

<!--en:1b67ed81-->
¿Cómo podemos obtener entonces una garantía que siga cubriendo la función
elegida? Supongamos que la mayor desviación en toda la clase,

<!--en:a8287891-->
es a lo sumo $t$. Entonces el riesgo empírico de toda función dista como
máximo $t$ de su riesgo verdadero y, en particular, ocurre lo mismo con la
función que eligió el algoritmo de aprendizaje. Las cotas sobre este supremo
se llaman cotas de *convergencia uniforme* :cite:`Vapnik.Chervonenkis.1971`.
Elegir después de ver los datos se vuelve seguro en cuanto la garantía se
cumple para todas las candidatas antes de que lleguen los datos, porque
cualquier candidata que elijamos ya queda cubierta
(:numref:`fig_mdl-gen-uniform-sup`).

<!--en:19bf688f-->
![Convergencia uniforme. El riesgo empírico $\hat R(f)$ (naranja) se mantiene a una distancia máxima de $t$ del riesgo verdadero $R(f)$ (azul) para todas las funciones de la clase a la vez. El algoritmo de aprendizaje elige el minimizador $\hat f$ del riesgo empírico, situado en una caída por debajo del riesgo verdadero. La banda cubre también esa función, por lo que $R(\hat f)\le\hat R(\hat f)+t$.](../img/mdl-prob-gen-uniform-sup.svg)

<!--en:3af55a6f-->
### Clases finitas y cota de la unión

<!--en:7ff93c45-->
El caso más sencillo es una lista finita de candidatas fijada de antemano,
como una cuadrícula preespecificada de configuraciones de hiperparámetros.
Para este caso, el texto principal ya enunció el resultado en el
:numref:`chap_classification_generalization`, y su demostración ocupa solo
dos líneas. Según la desigualdad de Hoeffding, la probabilidad de que una
sola función fija $f$ se desvíe en $t$ o más no supera $2e^{-2nt^2}$. Al
aplicar la cota de la unión (:numref:`sec_mdl-concentration-generalization`)
a las $|\mathcal F|$ candidatas, la probabilidad de que *alguna* se desvíe en
$t$ o más queda acotada por $2|\mathcal F|e^{-2nt^2}$. Igualar esta
probabilidad total de fallo a $\delta$ y despejar $t$ nos da nuestro primer
teorema de convergencia uniforme: para una pérdida con valores en $[0,1]$ y
una muestra i.i.d. de tamaño $n$, con probabilidad al menos $1-\delta$,

<!--en:77248975-->
En comparación con evaluar una sola función fija, elegir entre $|\mathcal F|$
candidatas solo añade $\log|\mathcal F|$ dentro de la raíz cuadrada y nada
más.

<!--en:c8457aa8-->
En el experimento con monedas, fijar $|\mathcal F|=1{,}000$ y $n=100$ produce
una semianchura de $\sqrt{\log(2{,}000/0.05)/200}=0.230$, de modo que con
probabilidad al menos del 95 % todas las monedas, incluida la ganadora, caen
entre 27 y 73 caras. La cota es ciertamente conservadora: la probabilidad
real de que alguna moneda quede fuera del intervalo de 27 a 73 caras es
aproximadamente del 0.17 %, muy por debajo del presupuesto del 5 %. Casi toda
esta holgura de un factor de 30 proviene de la desigualdad de Hoeffding
aplicada a una sola moneda, que sale de ese intervalo con probabilidad
$1.7\times10^{-6}$ frente al $5\times10^{-5}$ que permite Hoeffding; la cota
de la unión en sí es casi ajustada para sucesos independientes raros.
Conservadora o no, la banda es válida, mientras que la banda de una sola
moneda no lo era.

<!--en:f5523c2f-->
Para un conjunto de validación de 10 000 ejemplos, el texto principal recoge
las semianchuras: $0.014$ para una sola función y $0.030$ para un millón. Al
despejar en la :eqref:`eq_mdl-finite-class` el tamaño muestral $n$, el costo
de la búsqueda resulta más transparente:

<!--en:387316c5-->
Cada unidad adicional de $\log|\mathcal F|$ requiere $1/(2t^2)$ ejemplos más.
Con una tolerancia de $t=0.01$, duplicar el número de modelos candidatos
cuesta $\log 2/(2\cdot 10^{-4})\approx3{,}500$ ejemplos de validación
adicionales.

<!--en:c5452f15-->
Esta dependencia logarítmica es consecuencia directa de la cola exponencial
de Hoeffding. Si en su lugar usáramos la desigualdad de Chebyshev (observando
que una pérdida con valores en $[0,1]$ tiene varianza a lo sumo $\tfrac14$),
la misma cota de la unión daría $t=\sqrt{|\mathcal F|/(4n\delta)}$. Para
2000 configuraciones en 10 000 ejemplos con $\delta=0.05$, Chebyshev produce
$t=1$, que abarca todo el recorrido de la pérdida y no aporta información,
mientras que Hoeffding da $t=0.024$.

<!--en:a950a4c0-->
La demostración se apoya en una hipótesis crucial desde su primer paso: la
clase candidata $\mathcal F$ debe fijarse antes de extraer la muestra. Una
tabla de clasificación (en inglés, leaderboard) de un benchmark público viola
este supuesto cada vez que se elige un nuevo envío tras inspeccionar las
puntuaciones de prueba de envíos anteriores
:cite:`Dwork.Feldman.Hardt.ea.2015`. En cuanto las candidatas se adaptan al
conjunto reservado (en inglés, holdout set), la garantía de error se degrada
de orden $\sqrt{\log k/n}$ para $k$ candidatas fijas a orden $\sqrt{k/n}$
para un voto mayoritario adaptativo construido a partir de $k$ predictores
aleatorios (ejercicio
:exref:`ex_mdl-concentration-generalization-leaderboard-attack`).

<!--en:8376d04b-->
## Complejidad de Rademacher

<!--en:975406ed-->
Las clases de funciones que entrenamos en la práctica son infinitas. Cada vector de pesos $\mathbf w\in\mathbb{R}^d$ define un clasificador lineal distinto, y una cota de la unión sobre infinitos sucesos resulta vacua. La teoría clásica del aprendizaje sortea este obstáculo mediante dos vías: aproximar la clase con un número finito de representantes (los números de recubrimiento) o contar cuántos etiquetados distintos puede realizar sobre $n$ puntos (la dimensión VC, esbozada en el :numref:`chap_classification_generalization`). Aquí adoptamos un enfoque más directo :cite:`Bartlett.Mendelson.2002` que plantea una pregunta operativa que cualquiera puede comprobar en la práctica: ¿hasta qué punto puede la clase ajustar ruido puro?

<!--en:893148e5-->
En esta parte se encuentran los dos resultados centrales de la sección: el teorema de convergencia uniforme de la :eqref:`eq_mdl-rademacher-bound` y la cota de complejidad $Br/\sqrt n$ para modelos lineales con norma acotada, dada por la :eqref:`eq_mdl-linear-rademacher`. El único paso sutil es el argumento de simetrización en la demostración del primero.

<!--en:eebb0e93-->
### Correlación con signos aleatorios

<!--en:6db7a048-->
Si una clase de funciones es capaz de ajustar etiquetas sin ninguna señal, puede ajustar con la misma facilidad el ruido de las etiquetas reales, y su riesgo empírico apenas aporta información sobre su riesgo verdadero. Para medir la capacidad de una clase de memorizar ruido, la sometemos a etiquetas aleatorias ficticias. Sean $\varepsilon_1,\ldots,\varepsilon_n$ signos aleatorios independientes y equiprobables, cada uno de los cuales toma el valor $+1$ o $-1$ con probabilidad $\tfrac12$; se denominan *variables de Rademacher*. Para un vector de signos dado $\boldsymbol\varepsilon$, el promedio $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ mide en qué grado $f$ se correlaciona con esos signos en la muestra, y el supremo sobre $f\in\mathcal F$ mide la mejor correlación que puede alcanzar la clase.

<!--en:3d9f4acc-->
**Definición.** La *complejidad de Rademacher empírica* de una clase $\mathcal F$ de funciones con valores reales sobre los puntos de la muestra $S=(\mathbf x_1,\ldots,\mathbf x_n)$ es la mejor correlación esperada que la clase alcanza con signos aleatorios,

<!--en:7e4707d5-->
y su *complejidad de Rademacher* $\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$ es el promedio de esta cantidad sobre muestras aleatorias de tamaño $n$.

<!--en:4ae16202-->
Una clase capaz de reproducir cualquier patrón de signos alcanza una puntuación alta, mientras que una clase con poca libertad obtiene valores cercanos a cero. El techo exacto depende del recorrido de las funciones. Si toda $f\in\mathcal F$ toma valores en $[-1,1]$, entonces cualquier correlación es como máximo $1$, y la clase de *todas* las funciones con valores en $[-1,1]$ alcanza $1$ sobre puntos distintos al fijar $f(\mathbf x_i)=\varepsilon_i$ para cada patrón de signos. Para una clase que toma valores en $[0,1]$, la complejidad máxima posible es $\tfrac12$: la mejor elección fija $f(\mathbf x_i)=1$ donde $\varepsilon_i=+1$ y $0$ en el resto, con lo que obtiene la fracción de signos positivos, cuyo promedio es $\tfrac12$. Una clase no acotada, como las funciones lineales que estudiaremos enseguida, no tiene tal techo: si puede interpolar todos los patrones de signos en la muestra, su complejidad es al menos $1$, y puede ser aún mayor.

<!--en:65c2aae9-->
Para hacernos una idea de los números, consideremos la clase no trivial más sencilla: las dos funciones constantes $\{+1,-1\}$. Su mejor correlación con un vector de signos es $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, donde $\bar\varepsilon$ es el promedio muestral de los signos. Para $n=2$, los cuatro patrones equiprobables $(+,+),(+,-),(-,+),(-,-)$ dan $|\bar\varepsilon|=1,0,0,1$, de modo que $\widehat{\mathfrak R}_S=\tfrac12$. Para $n=4$, la suma de los signos vale $\pm4$ con probabilidad $\tfrac2{16}$, $\pm2$ con probabilidad $\tfrac8{16}$ y $0$ en el resto de los casos, lo que da $\widehat{\mathfrak R}_S=\tfrac38$. Para $n$ grande, $\bar\varepsilon$ es aproximadamente normal con media $0$ y varianza $1/n$, por lo que $\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$; en $n=100$, el valor exacto es $0.0796$ frente a $0.0798$ de la aproximación normal. Incluso una clase con solo dos funciones se correlaciona con el ruido a ritmo $1/\sqrt n$, ya que el promedio de $n$ signos aleatorios fluctúa a esa escala. En cambio, una clase unitaria $\{f\}$ tiene complejidad $0$: al no haber elección posible, $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$.

<!--en:f47f10d7-->
Para una clase lineal, la mejor correlación admite una interpretación geométrica clara, adelantada en la :numref:`fig_mdl-gen-rademacher`: es la longitud de una suma con signos de los vectores de entrada, dividida por $n$. Lo demostraremos enseguida en la :numref:`subsec_mdl-linear-class`.

<!--en:e954f19e-->
![Complejidad de Rademacher de una clase lineal para ocho vectores unitarios en el plano y la clase de funciones lineales de norma unitaria. (a) Para un único patrón de signos, los puntos rellenos indican $+1$ y los huecos $-1$. La mejor correlación se alcanza con el vector de pesos unitario $\mathbf w^*$ alineado con la suma con signos $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$, y vale $\|\mathbf s\|/n=0.27$. (b) Distribución exacta de la mejor correlación sobre los 256 patrones de signos. Su media, la complejidad de Rademacher empírica, es 0.316, frente a la cota $Br/\sqrt n=0.354$ demostrada en el texto.](../img/mdl-prob-gen-rademacher.svg)

<!--en:f2e9129f-->
Una clase finita con valores en $[-1,1]$ satisface el *lema de Massart*, $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (ejercicio :exref:`ex_mdl-concentration-generalization-massart-l1`), de modo que su complejidad crece solo logarítmicamente con el número de funciones. En términos más generales, la complejidad de Rademacher mide con cuánta libertad puede variar una clase sobre los puntos concretos de la muestra, con independencia de cuántos parámetros o elementos tenga.

<!--en:a2d98617-->
### El teorema de convergencia uniforme

<!--en:c0368e92-->
Ya podemos demostrar que la complejidad de Rademacher controla la mayor brecha entre el riesgo empírico y el riesgo verdadero en toda la clase. Conviene hacer antes una pequeña precisión notacional, ya que las predicciones y las pérdidas pertenecen a clases de funciones distintas. La *clase de predictores* $\mathcal F$ contiene los modelos que ajustamos, mientras que las cantidades cuyos promedios comparamos son las pérdidas. Definimos por tanto la *clase de pérdidas*

<!--en:d38e7f64-->
cuyas funciones toman valores en $[0,1]$. Si escribimos $z=(\mathbf x,y)$ para un ejemplo etiquetado, definimos $R(g)=\mathbb{E}[g(z)]$ y $\hat R_S(g)=\frac1n\sum_ig(z_i)$ para $g\in\mathcal G$. El riesgo de un predictor no es más que el riesgo de su función de pérdida correspondiente.

<!--en:6262cf92-->
**Proposición (convergencia uniforme mediante complejidad de Rademacher)** :cite:`Bartlett.Mendelson.2002`. *Sea $S=(z_1,\ldots,z_n)$ una muestra i.i.d. y sea $\mathcal G$ una clase de funciones con valores en $[0,1]$. Entonces, con probabilidad al menos $1-\delta$,*

<!--en:e1bcacc5-->
Observemos que esta cota presenta exactamente la misma estructura en tres partes que la cota para clases finitas: el riesgo empírico en la muestra de entrenamiento, un término de complejidad que mide la riqueza de la clase y un término de confianza que aparecería incluso para una sola función fija. Aquí, el término de riqueza es el doble de la capacidad de la clase para ajustar signos aleatorios.

<!--en:dc1ff9dc-->
**Demostración.** Acotamos primero la brecha esperada en el peor caso, $\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$, en tres pasos; la afirmación con alta probabilidad se sigue por concentración.

<!--en:50bc79b0-->
I. *Muestra fantasma* (en inglés, ghost sample). Introducimos una copia independiente $S'=(z'_1,\ldots,z'_n)$ de la muestra $S$, que actúa únicamente como recurso analítico dentro de la demostración. Como $R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$, y el supremo de una esperanza es siempre como máximo la esperanza del supremo, obtenemos

<!--en:e9708118-->
El riesgo poblacional desconocido ha quedado sustituido por el riesgo empírico en una muestra nueva.

<!--en:6e399da0-->
II. *Intercambio de signos.* Intercambiar $z_i$ con $z'_i$ deja intacta la distribución conjunta de $(S,S')$, ya que ambos puntos son realizaciones aleatorias independientes de la misma distribución. Sin embargo, ese intercambio cambia el signo de la diferencia $i$-ésima $g(z'_i)-g(z_i)$ para toda $g\in\mathcal G$ simultáneamente. En consecuencia, para cualquier elección fija de signos $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$, multiplicar la diferencia $i$-ésima por $\varepsilon_i$ no altera el miembro derecho de la :eqref:`eq_mdl-symmetrization`. Promediar sobre signos aleatorios tampoco lo altera:

<!--en:41b59aef-->
III. *Separación.* Como el supremo de una suma es como máximo la suma de los supremos, el miembro derecho queda acotado superiormente por

<!--en:b18ef4ec-->
ya que $-\boldsymbol\varepsilon$ tiene la misma distribución que $\boldsymbol\varepsilon$, por lo que ambas esperanzas son iguales a $\mathfrak R_n(\mathcal G)$. De esta separación proviene el factor $2$.

<!--en:c06c8e6e-->
Para pasar de la esperanza a una cota con alta probabilidad, definimos $\Phi(S)=\sup_g(R(g)-\hat R_S(g))$. Sustituir un solo punto $z_i$ de la muestra cambia cada riesgo empírico $\hat R_S(g)$ en como máximo $1/n$ (puesto que $g$ toma valores en $[0,1]$) y, por tanto, cambia el supremo $\Phi(S)$ en como máximo $1/n$. La *desigualdad de McDiarmid* :cite:`McDiarmid.1989`, que generaliza la desigualdad de Hoeffding de las sumas a cualquier función a la que ninguna entrada individual pueda desplazar demasiado, proporciona entonces $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$ (ejercicio :exref:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`). Al igualar el miembro derecho a $\delta$ y combinar el resultado con $\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ se obtiene la :eqref:`eq_mdl-rademacher-bound`. $\blacksquare$

<!--en:b40be63d-->
La intuición detrás de este argumento de *simetrización* es muy clara. La muestra fantasma hace las veces de la población. Como los puntos reales y los fantasma son intercambiables, permutar cualquier par no cambia nada en distribución, y una vez aleatorizados esos intercambios solo quedan lanzamientos de moneda: la brecha en el peor caso entre el riesgo de entrenamiento y el riesgo poblacional está determinada por la capacidad de la clase para seguir signos aleatorios.

<!--en:48dc4a70-->
Queda un detalle práctico. El teorema expresa la cota en función de la complejidad esperada $\mathfrak R_n(\mathcal G)$, mientras que en un conjunto de datos real solo podemos evaluar la complejidad empírica $\widehat{\mathfrak R}_S(\mathcal G)$ sobre la muestra disponible. Como cambiar un punto de la muestra también desplaza $\widehat{\mathfrak R}_S(\mathcal G)$ en como máximo $1/n$, una segunda aplicación de la desigualdad de McDiarmid permite usar $\widehat{\mathfrak R}_S(\mathcal G)$ en lugar de $\mathfrak R_n(\mathcal G)$ en la :eqref:`eq_mdl-rademacher-bound` a costa de ensanchar el término de confianza hasta $3\sqrt{\log(2/\delta)/(2n)}$. Las comprobaciones numéricas que siguen usan esta forma empírica.

<!--en:0615e51f-->
Siempre conviene comprobar un teorema en sus casos extremos. Para una clase unitaria, $\mathfrak R_n=0$ y la :eqref:`eq_mdl-rademacher-bound` se reduce directamente a la desigualdad de Hoeffding unilateral. Para una clase finita, el lema de Massart recupera la forma de la :eqref:`eq_mdl-finite-class`, aunque con constantes menos ajustadas: para 2000 configuraciones sobre 10 000 ejemplos, el término de complejidad por sí solo vale $2\sqrt{2\log 2000/n}=0.078$, frente a la semianchura total de $0.024$ de la cota de la unión. La complejidad de Rademacher paga una penalización de un factor constante en clases finitas a cambio de manejar clases infinitas sin dificultad. En el caso de clasificadores binarios, contar los etiquetados realizables sobre $n$ puntos acota $\mathfrak R_n$ por una constante multiplicada por $\sqrt{d_{\mathrm{VC}}\log n/n}$ :cite:`boucheron2005theory`, donde $d_{\mathrm{VC}}$ es la dimensión VC del texto principal, el mayor número de puntos sobre los que la clase puede realizar todos los etiquetados posibles.

<!--en:c8ad57b7-->
En el extremo opuesto, cualquier clase de pérdidas con valores en $[0,1]$ satisface $\mathfrak R_n(\mathcal G)\le\tfrac12$. Cuando se alcanza la igualdad, el término de complejidad $2\mathfrak R_n(\mathcal G)$ vale $1$ y la cota se vuelve vacua, pues admite cualquier riesgo hasta el 100 %. Para clasificadores binarios con valores en $\{-1,+1\}$ bajo la pérdida 0-1 $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, la complejidad de la clase de pérdidas y la de la clase de predictores guardan una relación exacta de un factor dos. Al desarrollar la correlación se obtiene $\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$. La primera suma tiene media cero y no depende de $f$, mientras que para etiquetas fijas $y_i\in\{-1,+1\}$, los productos $-\varepsilon_iy_i$ vuelven a ser signos aleatorios independientes y equiprobables. Al tomar el supremo y la esperanza se obtiene

<!--en:67c564ee-->
Por tanto, si una clase de predictores binarios puede ajustar todos los patrones de signos en la muestra, tenemos $\widehat{\mathfrak R}_S(\mathcal F)=1$, el doble de la complejidad de la clase de pérdidas vale $1$ y el teorema de convergencia uniforme no garantiza nada mejor que una tasa de error inferior al 100 %.

<!--en:5946db08-->
### La clase lineal

<!--en:9430ba2d-->
Un teorema de generalización solo resulta útil en la medida en que podamos evaluar su término de complejidad en las clases que realmente nos interesan. Para predictores lineales con norma de pesos acotada, el cálculo ocupa solo cuatro líneas y el resultado es, sorprendentemente, independiente de la dimensión de entrada.

<!--en:6afe7784-->
**Proposición (complejidad de Rademacher de una clase lineal de norma acotada).** *Sea $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle : \|\mathbf w\|_2\le B\}$ y supongamos que toda entrada de la muestra satisface $\|\mathbf x_i\|_2\le r$. Entonces*

<!--en:80a2f5f6-->
**Demostración.** El supremo interior tiene forma cerrada. Por linealidad del producto interno y la desigualdad de Cauchy-Schwarz, el máximo se alcanza con el vector de pesos $\mathbf w$ de longitud $B$ que apunta en la dirección de la suma con signos:

<!--en:179161aa-->
Al tomar la esperanza sobre $\boldsymbol\varepsilon$ se obtiene la igualdad de la proposición. Para deducir la cota superior, aplicamos la concavidad de la raíz cuadrada ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) y desarrollamos la norma al cuadrado:

<!--en:034cc58d-->
Todos los términos cruzados se anulan porque los signos independientes y equiprobables satisfacen $\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ para $i\ne j$. Al multiplicar por $B/n$ se obtiene $Br/\sqrt n$. $\blacksquare$

<!--en:213392f6-->
El panel (a) de la :numref:`fig_mdl-gen-rademacher` ilustra el primer paso de esta demostración: para cualquier patrón de signos, el vector de pesos óptimo se alinea con la suma con signos de las entradas.

<!--en:5c54286f-->
Sorprendentemente, solo un paso de esta demostración introduce holgura. Como la identidad $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$ es exacta, toda la brecha proviene de sustituir la longitud media de la suma con signos por la media cuadrática de su longitud. Esa desigualdad es ajustada siempre que la longitud varíe poco entre patrones de signos. Para los ocho puntos de la figura, la holgura es del 11 % ($0.316$ frente a $0.354$). En dos dimensiones, una suma con signos de muchos vectores unitarios bien repartidos se comporta como un vector gaussiano bidimensional, cuya longitud media es $\sqrt\pi/2\approx0.89$ veces la media cuadrática de su longitud, de modo que la holgura permanece cerca del 11 % con independencia de $n$. En veinte dimensiones, sin embargo, la longitud de la suma con signos se concentra estrechamente en torno a su media cuadrática por el fenómeno de la capa fina de la :numref:`subsec_mdl-thin-shell`, y la holgura desciende a aproximadamente el 1 %.

<!--en:97a7a577-->
Observemos qué falta en la :eqref:`eq_mdl-linear-rademacher`: la dimensión de entrada $d$ no aparece en absoluto. Solo interviene de forma indirecta a través de $B$ y $r$. En esta cota, la capacidad de un modelo lineal está determinada por el producto de la norma de sus pesos y el radio de las entradas, tanto si opera sobre diez características como sobre un millón. Esto proporciona una motivación teórica clara para el decaimiento de pesos (:numref:`sec_weight_decay`): mantener $\|\mathbf w\|$ pequeño reduce la clase de funciones que contiene el modelo entrenado. Este comportamiento independiente de la dimensión tampoco se limita a los modelos lineales: una red ReLU de dos capas cuyos pesos de salida tienen norma $\ell_1$ como máximo $B_1$ y cuyos vectores de pesos ocultos tienen norma $\ell_2$ como máximo $B_2$ tiene una complejidad de Rademacher como máximo $2B_1B_2r/\sqrt n$, con independencia de su anchura (ejercicio :exref:`ex_mdl-generalization-bounds-two-layer-norm-bound`).

<!--en:ec80e8a3-->
Quien lea con atención puede plantear una objeción natural: la proposición exige fijar el radio $B$ *antes* de ver los datos, mientras que la norma de un vector de pesos entrenado solo se conoce *después* del entrenamiento. Esa objeción es válida, y una cota de la unión sobre una escalera de radios la resuelve. Aplicamos el teorema a cada radio $B_j=2^j$ con probabilidad de fallo $\delta_j=\delta/(j(j+1))$ (que suman $\delta$), y evaluamos la cota en el menor $B_j$ que contiene el vector de pesos ajustado. Para $\|\mathbf w\|>1$, esto cuesta como máximo un factor $2$ en el término de complejidad y añade una penalización moderada de $\sqrt{\log\log\|\mathbf w\|/n}$ (ejercicio :exref:`ex_mdl-concentration-generalization-margin-bound`).

<!--en:6ea4c509-->
Queda un último eslabón antes de poder convertir la :eqref:`eq_mdl-linear-rademacher` en una cota de generalización para clasificadores lineales. El teorema de convergencia uniforme requiere la complejidad de la clase de *pérdidas* $\mathcal G$, mientras que la proposición anterior acotó la clase de *predictores* $\mathcal F$. Una pérdida lipschitziana tiende el puente entre ambas.

<!--en:35cd9970-->
**Lema (contracción)** :cite:`Boucheron.Lugosi.Massart.2013`. *Sean $\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ funciones $L$-Lipschitz. Entonces, para cualquier clase de funciones $\mathcal F$ y cualesquiera puntos $\mathbf x_1,\ldots,\mathbf x_n$,*

<!--en:41a6b654-->
En términos sencillos, componer una clase de funciones con transformaciones que estiran las distancias en un factor de como máximo $L$ puede multiplicar su complejidad de Rademacher como máximo por $L$. Permitir que cada $\phi_i$ sea distinta es exactamente lo que exige una pérdida supervisada: en el ejemplo $i$, $\phi_i$ es la aplicación $u\mapsto\ell(u,y_i)$ con la etiqueta $y_i$ fija. No se necesita ninguna condición de centrado, porque sumar una constante $c$ a $\phi_i$ desplaza la suma en $c\,\varepsilon_i$, cuya esperanza es cero. Enunciamos el lema de contracción sin demostración.

<!--en:802b4f9f-->
El teorema de convergencia uniforme también exige pérdidas acotadas en $[0,1]$. Las pérdidas de entrenamiento habituales, como la pérdida bisagra (en inglés, hinge loss) y la pérdida logística, no están acotadas: en la clase lineal de norma acotada pueden alcanzar aproximadamente $1+Br$, de modo que aplicar el teorema directamente exigiría dividir por ese máximo y acotar una pérdida reescalada. Una opción más limpia para el análisis es una pérdida acotada desde el principio: la *pérdida rampa* (en inglés, ramp loss) aplicada al margen de clasificación $u=yf(\mathbf x)$,

<!--en:699da616-->
La pérdida rampa vale $1$ en un error ($u\le0$), cae a $0$ cuando la predicción es correcta con al menos el margen $\gamma$ ($u\ge\gamma$) e interpola linealmente en el intervalo intermedio. Acota superiormente la pérdida 0-1 en todo punto y es $(1/\gamma)$-Lipschitz, como muestra la :numref:`fig_mdl-gen-ramp-margin`.

<!--en:3a4471fa-->
![Pérdida rampa $\phi_\gamma$ (azul) en función del margen $u=yf(\mathbf{x})$, junto con la pérdida 0-1 $\mathbf{1}\{u\le0\}$ (línea discontinua). Ambas coinciden salvo en $0<u<\gamma$ (zona sombreada), donde la predicción es correcta por debajo del margen y la rampa desciende con pendiente $-1/\gamma$.](../img/mdl-prob-gen-ramp-margin.svg)

<!--en:b17f9931-->
Escribamos $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$ para la pérdida rampa empírica sobre la muestra. Cuando toda entrada satisface $\|\mathbf x\|\le r$, combinar el lema de contracción con la proposición de la clase lineal acota la complejidad de la clase de pérdidas por $Br/(\gamma\sqrt n)$. Al sustituir este resultado en la :eqref:`eq_mdl-rademacher-bound` se obtiene una *cota de margen*: con probabilidad al menos $1-\delta$, simultáneamente para todo $\mathbf w$ con $\|\mathbf w\|\le B$,

<!--en:a1badb83-->
El miembro izquierdo es la tasa de error de clasificación verdadera, mientras que el miembro derecho es la pérdida rampa de entrenamiento más dos términos calculables. Para apreciar la escala de estas cifras, consideremos un escenario ilustrativo con $Br/\gamma=10$, $n=50{,}000$ y $\delta=0.05$ (eligiendo el cociente en lugar de medirlo en un conjunto de datos concreto). El término de complejidad vale $0.089$ y el término de confianza vale $0.005$, lo que suma $0.095$. Así, con $B=10\gamma/r$ fijado de antemano, cualquier clasificador lineal de la clase que separe su conjunto de entrenamiento con margen $\gamma$ tiene garantizada, con una confianza del 95 %, una tasa de error verdadera inferior a $9.5\%$. En cambio, forzar un modelo lineal a ajustar etiquetas aleatorias con margen $\gamma$ empuja $Br/\gamma$ hacia arriba: por encima de $Br/\gamma\approx10.6$ los dos términos de penalización superan $0.1$, y cerca de $Br/\gamma\approx110$ el término de complejidad por sí solo alcanza $1$, lo que vuelve vacua la cota.

<!--en:6129f6ce-->
### La complejidad de Rademacher en números

<!--en:4b2cb5ac-->
Como la :eqref:`eq_mdl-linear-rademacher` expresa la complejidad de Rademacher empírica de una clase lineal como una norma euclidiana esperada, podemos estimarla directamente promediando sobre vectores de signos aleatorios. A continuación hacemos esto para 50 puntos de norma unitaria en $d=2$, $20$ y $1{,}000$ dimensiones. El análisis de holgura predice una estimación aproximadamente un 11 % por debajo de la cota $Br/\sqrt n=1/\sqrt{50}$ en dos dimensiones, y a alrededor de un 1 % de la cota al llegar a veinte dimensiones.

<!--en:90c584b1-->
La estimación de Monte Carlo se sitúa alrededor de $0.125$ en el plano y entre $0.139$ y $0.141$ en 20 y 1000 dimensiones, pegada a la cota de $0.141$, tal como se había predicho. Multiplicar la dimensión por cincuenta, de 20 a 1000, deja la complejidad sin cambios.

<!--en:6e331220-->
En el extremo opuesto del espectro se encuentra una clase lo bastante rica como para *interpolar*, es decir, capaz de reproducir con exactitud cualquier asignación de etiquetas en la muestra de entrenamiento. Consideremos mínimos cuadrados sobre $p=2n$ características gaussianas estándar, donde la matriz de características $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ contiene como filas los vectores de características de los $n$ puntos. Con la pseudoinversa de la :numref:`subsec_mdl-pseudoinverse`, la solución $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ devuelve el interpolador de norma mínima para cada vector de signos $\boldsymbol\varepsilon$, y alcanza por construcción una correlación de $1$ en cada patrón. La proposición anterior indica cuán grande debe ser una bola de pesos para contener todos estos ajustes: toda clase que interpole todos los patrones de signos debe tener $\widehat{\mathfrak R}_S\ge1$, mientras que la :eqref:`eq_mdl-linear-rademacher` la acota por $Br/\sqrt n$, de modo que cualquier bola que contenga todos los interpoladores debe satisfacer $Br/\sqrt n\ge1$. ¿Cuánto se acercan los ajustes reales a este límite inferior? A continuación ajustamos 2000 vectores de signos aleatorios, comparamos las normas de sus pesos con la predicción teórica $\sqrt{n/(p-n-1)}$ (deducida en el ejercicio :exref:`ex_mdl-concentration-generalization-fitting-random-signs`) y evaluamos $Br/\sqrt n$ para la bola más pequeña que los engloba.

<!--en:3bee8755-->
Cada ajuste tiene una norma de pesos cercana a $1$, y las filas de $\boldsymbol\Phi$ tienen una longitud media próxima a $\sqrt p=10$, lo que sitúa un ajuste típico en $\|\mathbf w\|r/\sqrt n\approx1.4$. A lo largo de 2000 patrones de signos, la mayor norma de pesos se sitúa entre $1.3$ y $1.8$ y la fila más larga entre $11$ y $12.5$, por lo que la bola que engloba los 2000 ajustes tiene $Br/\sqrt n$ entre $2$ y $3$. Interpolar ruido puro requiere, pues, una norma de solo 1.5 a 3 veces el mínimo teórico: la cota $Br/\sqrt n$ de la clase lineal sigue siendo casi ajustada incluso en el régimen en que deja de resultar informativa.

<!--en:7b58756d-->
La misma aritmética se aplica directamente a las redes neuronales. Consideremos la clase de todos los clasificadores que puede representar una arquitectura dada. Siempre que el entrenamiento sobre signos aleatorios $\boldsymbol\varepsilon$ encuentra una función que coincide con ellos en casi todos los puntos, el supremo de la :eqref:`eq_mdl-rademacher` está próximo a $1$ para ese $\boldsymbol\varepsilon$; si esto ocurre para vectores de signos típicos, la propia complejidad de Rademacher está próxima a $1$. En la :numref:`subsec_random_labels`, un MLP ajustó etiquetas aleatorias en sus imágenes de entrenamiento con error cero, en línea con los experimentos de clasificación de imágenes de :citet:`zhang2021understanding`. (Esos experimentos probaron unos pocos etiquetados con diez clases, por lo que constituyen indicios empíricos más que una demostración formal). El doble de la complejidad de la clase de pérdidas se acerca entonces a $1$, y la :eqref:`eq_mdl-rademacher-bound` admite cualquier error de prueba. Sin embargo, esa misma red generaliza bien cuando se entrena con etiquetas reales. Lo que gobierna su error de prueba resulta, por tanto, invisible para cualquier cota de peor caso sobre toda la clase de funciones: depende de los datos, del optimizador y de la solución concreta a la que llega el entrenamiento. Para ver cómo funciona, pasamos a un modelo en el que la solución aprendida se puede analizar en forma cerrada.

<!--en:205cc8f0-->
## Interpolación y doble descenso

<!--en:9b28a140-->
En la :numref:`subsec_double_descent` hicimos un barrido de la anchura $h$ de
una red cuya capa oculta permanecía congelada en su inicialización aleatoria.
El error de prueba se disparó en $h=n$, el umbral exacto en el que la
interpolación empezó a ser posible y el menor valor singular de la
representación oculta colapsó, y luego volvió a descender a medida que $h$
siguió creciendo. Aquí recreamos esa construcción con datos sintéticos en los
que cada pieza del mecanismo se puede calcular explícitamente, y añadimos dos
ingredientes a la exposición del texto principal: una fórmula en forma cerrada
para los pesos ajustados en función de los valores singulares, y una
descomposición del error de prueba en la parte debida al valor objetivo real y
la parte debida al ruido en las etiquetas. Las características son
$\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ con una matriz
aleatoria congelada $\mathbf V$, lo que se conoce como un modelo de
*características aleatorias* (en inglés, random features)
:cite:`Rahimi.Recht.2007`, y ajustamos únicamente el cabezal lineal de salida
$\mathbf w$. En una primera lectura se puede omitir esta parte sin perder el
hilo del capítulo.

<!--en:40c58eab-->
### El interpolador de norma mínima

<!--en:311f313e-->
Para entender por qué el umbral de interpolación $p=n$ tiene un comportamiento
tan acusado, escribamos la solución en forma cerrada. Con $p$ características
y $n$ puntos de entrenamiento, apilamos los vectores de características de
entrenamiento como las filas de $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$ y
ajustamos $\mathbf w=\boldsymbol\Phi^+\mathbf y$. Por debajo de $p=n$, esto
corresponde a mínimos cuadrados ordinarios; por encima de $p=n$, es el
interpolador de menor norma euclidiana.

<!--en:47cc6269-->
El interpolador de norma mínima no es una elección arbitraria entre los muchos
interpoladores posibles: es el que encuentra el entrenamiento. El gradiente de
la pérdida cuadrática, $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$,
es una combinación de los vectores de características de entrenamiento, por lo
que el descenso de gradiente iniciado en $\mathbf w=\mathbf 0$ nunca abandona
el espacio fila de $\boldsymbol\Phi$. El único interpolador en ese espacio fila
es $\boldsymbol\Phi^+\mathbf y$, y el descenso de gradiente converge a él sin
ninguna penalización sobre la norma. Esta preferencia de un optimizador por
una solución entre muchas que ajustan los datos igual de bien se denomina su
*sesgo implícito* (en inglés, implicit bias).

<!--en:349521ab-->
La descomposición en valores singulares aclara los tres regímenes: por debajo
del umbral, en el umbral y por encima de él. Supongamos que $\boldsymbol\Phi$
tiene rango completo $q=\min(n,p)$ y descomposición en valores singulares
$\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$, con
$\sigma_1\ge\cdots\ge\sigma_q>0$. Entonces la solución por pseudoinversa es

<!--en:61f45455-->
Cada componente de $\mathbf y$ a lo largo de un vector singular izquierdo
$\mathbf u_i$ se divide por su valor singular $\sigma_i$, de modo que el menor
valor singular $\sigma_{\min}=\sigma_q$ actúa como el mayor amplificador.
Cualquier componente de $\mathbf y$ en la dirección de $\mathbf u_q$ entra en
$\mathbf w$ amplificada por un factor $1/\sigma_{\min}$, y esta amplificación
afecta tanto al ruido en las etiquetas como a la parte del valor objetivo real
que las características aproximan mal.

<!--en:31217cda-->
Cuando $p<n$, las predicciones ajustadas $\boldsymbol\Phi\mathbf w$ proyectan
$\mathbf y$ sobre el subespacio de dimensión $p$ generado por los vectores
$\mathbf u_i$, y dejan el resto como residuo de entrenamiento. En $p=n$, sin
embargo, esas $n$ direcciones abarcan todo $\mathbb{R}^n$: el ajuste se vuelve
exacto y no queda residuo para absorber la componente mal representada. Una
matriz cuadrada aleatoria de características ReLU es casi seguramente
invertible, pero rara vez está *bien* condicionada: su menor valor singular es
por lo general diminuto y, según el análisis del número de condición de la
:numref:`subsec_mdl-condition-number`, la solución se dispara a lo largo de
$\mathbf v_q$. Añadir características más allá de $p=n$ da a la matriz margen
adicional para abarcar $\mathbb{R}^n$, y $\sigma_{\min}$ vuelve a subir.

<!--en:3f81429f-->
Pasado el umbral, la norma de la solución solo puede disminuir a medida que
añadimos características, siempre que los conjuntos de características estén
anidados (el modelo de $(p+1)$ características conserva las $p$ características
anteriores y agrega una más). Esto se sigue del argumento del relleno de la
:numref:`subsec_double_descent`: asignar peso cero a la nueva característica
convierte el interpolador de norma mínima de $p$ características en un
interpolador válido de $(p+1)$ características e idéntica norma, por lo que la
nueva norma mínima no puede ser mayor. Observemos que esta monotonía depende de
la interpolación exacta. Por debajo de $p=n$, el ajuste por mínimos cuadrados
no interpola y su norma en realidad *crece* con $p$: en el barrido siguiente
pasa de aproximadamente $0.5$ en $p=2$ a casi $2$ en $p=15$.

<!--en:c33a0f68-->
Nuestra cota para la clase lineal sugiere una magnitud natural que vigilar a lo
largo del barrido: el *producto de capacidad*
$\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$, que
corresponde a $Br/\sqrt n$ para la bola más pequeña que contiene los pesos
ajustados. Lo tomamos únicamente como diagnóstico, no como una cota formal,
porque este barrido utiliza pérdida cuadrática sobre objetivos de regresión no
acotados en lugar de una pérdida de clasificación acotada. Pasado el umbral, el
radio de las características crece como $\sqrt p$ mientras que $\|\mathbf w\|$
se reduce, por lo que el comportamiento neto del producto no resulta evidente
de antemano.

<!--en:2e47432d-->
### Un barrido de doble descenso

<!--en:e42d6931-->
Veamos cómo evolucionan juntas estas magnitudes en un problema concreto.
Extraemos $n=40$ puntos de entrenamiento de un maestro lineal
$y=\langle\boldsymbol\beta,\mathbf x\rangle$ en $d=15$ dimensiones, con
$\|\boldsymbol\beta\|=1$ y ruido gaussiano en las etiquetas de desviación
estándar $0.1$. Construimos características aleatorias ReLU anidadas y
ajustamos el cabezal lineal mediante `pinv`, lo que proporciona mínimos
cuadrados por debajo de $p=40$ y el interpolador de norma mínima por encima.
Hacemos un barrido de $p$ desde $2$ hasta $400$, incluidos $p=39$, $40$ y $41$,
para resolver con nitidez el pico en el umbral. Para cada $p$, registramos el
MSE de prueba, el MSE de entrenamiento, $\|\mathbf w\|$, $\sigma_{\min}$ y el
producto de capacidad, junto con las dos componentes del error de prueba
analizadas en la :numref:`subsec_mdl-benign-overfitting`: la *parte limpia* (el
error de prueba al ajustar etiquetas sin ruido) y la *parte de ruido* (el error
de prueba adicional introducido por el ruido en las etiquetas). Tomar la
mediana de 20 ensayos independientes mantiene legibles las curvas.

<!--en:0fc6fdc4-->
La figura siguiente representa las medianas del MSE de prueba, la norma de la
solución y el producto de capacidad en ejes logarítmicos.

<!--en:8540aa71-->
La tabla siguiente muestra el desglose completo para siete recuentos
representativos de características. Sus dos últimas columnas corresponden a la
:numref:`subsec_mdl-benign-overfitting`, y la última línea presenta el modelo
de referencia clásico que ajusta mínimos cuadrados directamente sobre las
entradas originales.

<!--en:72a78b8b-->
La tabla se interpreta mejor en tres regímenes: por debajo del umbral, en el
umbral y más allá de él.

<!--en:94b8a861-->
*Por debajo del umbral*, el modelo se comporta de manera clásica, con menos
parámetros que puntos de entrenamiento. Su error de prueba desciende primero
desde aproximadamente $1$ en $p=2$ hasta situarse entre $0.65$ y $0.85$ cerca
de $p=15$, y vuelve a subir a medida que $p$ se acerca a $40$, con lo que traza
la conocida curva clásica en U. Dos matices son esenciales antes de hacer
cualquier comparación con este régimen. En primer lugar, incluso en su mejor
punto, este ajuste clásico es débil: los valores objetivo tienen varianza $1$
(el error de predecir siempre cero), por lo que el mínimo de la curva en U
elimina a lo sumo alrededor de un tercio de la varianza. En segundo lugar, existe un modelo
clásico mucho mejor. Como el maestro verdadero es lineal en las 15 entradas
originales, mínimos cuadrados ordinarios sobre esas entradas tiene un error de
prueba esperado de $0.01\cdot15/(40-15-1)\approx0.006$ (la varianza del ruido
multiplicada por $d/(n-d-1)$ para $d=15$), lo que confirma la última línea de
la salida. El modelo de características aleatorias parte en desventaja por
diseño: debe reconstruir una función lineal a partir de crestas ReLU, y
cuarenta puntos son demasiado pocos para ello.

<!--en:2a9de28e-->
*En el umbral*, tres columnas se mueven al unísono. El error de entrenamiento
se desploma desde unos pocos múltiplos de $10^{-3}$ en $p=38$ hasta
aproximadamente $10^{-28}$, una interpolación exacta salvo la precisión de
punto flotante. Al mismo tiempo, el menor valor singular cae hasta situarse
entre $0.01$ y $0.04$, varias veces menor que en $p=38$ o $p=42$. Como la
:eqref:`eq_mdl-svd-interpolant` divide por $\sigma_{\min}$, la solución
explota: $\|\mathbf w\|$ salta a valores entre $10$ y $30$, y el MSE de prueba
se dispara a valores entre $10$ y $70$, uno o dos órdenes de magnitud por
encima del mínimo de la curva en U. Esos intervalos son amplios porque el pico
es de cola pesada, igual que en una matriz gaussiana cuadrada donde
$\mathbb{E}[1/\sigma_{\min}^2]=\infty$; incluso una mediana de 20 ensayos
fluctúa de forma notable de una ejecución a otra.

<!--en:4046b56c-->
*Más allá del umbral*, todo lo que se disparó vuelve a descender. El menor
valor singular se recupera hasta aproximadamente $2.8$ en $p=400$. Como
garantiza el argumento del relleno, $\|\mathbf w\|$ disminuye de forma monótona
en cada ensayo (no solo en las medianas) y alcanza aproximadamente $0.4$. El
MSE de prueba lo acompaña en el descenso, hasta cerca de $0.2$ en $p=80$ y
entre $0.04$ y $0.07$ en $p=400$. Mientras tanto, una columna deja de aportar
información: el error de entrenamiento permanece en cero (salvo la precisión de
punto flotante) en todo punto posterior a $p=40$, de modo que ningún criterio
basado en la pérdida de entrenamiento puede distinguir $p=42$ de $p=400$,
aunque sus errores de prueba difieran en más de un orden de magnitud. La norma
de la solución, $\sigma_{\min}$ y el producto de capacidad sí los distinguen
con claridad.

<!--en:e1f9c350-->
¿Qué demuestra entonces en realidad este barrido? Menos de lo que podría
sugerir a primera vista una curva tan llamativa. Dentro de la familia anidada
de características aleatorias, el modelo más ancho supera a todos los más
estrechos, incluido el mejor modelo subparametrizado, por aproximadamente un
factor de diez, incluso mucho más allá del punto en que memoriza todo el ruido
en las etiquetas. Se trata de un fenómeno real y sorprendente. Sin embargo,
sigue perdiendo por otro factor de diez frente a mínimos cuadrados ordinarios
sobre las entradas originales. Que un modelo interpolante pueda superar a un
modelo pequeño bien especificado es una cuestión aparte, y aquí la respuesta es
negativa.

<!--en:8fd4a639-->
El producto de capacidad alcanza un máximo entre 10 y 35 en $p=40$ y vuelve a
caer hasta situarse entre $1.2$ y $1.3$ en $p=400$. Refleja la forma de la
curva de prueba, pero no debemos confundirlo con un certificado de
generalización: ningún teorema de esta sección cubre la pérdida cuadrática no
acotada, el producto no es invariante ante un cambio de escala de los valores
objetivo, y $B$ se obtuvo de la solución ajustada en lugar de fijarse antes de
ver los datos.

<!--en:206b889c-->
Por último, observemos que el ruido en las etiquetas *no* es lo que provoca el
pico. Al volver a ejecutar el barrido con `noise = 0` se produce un pico casi
de la misma altura, y la tabla muestra por qué: en $p=40$, la parte limpia del
error de prueba ya es mayor que la parte de ruido, por lo general varias veces
mayor. Como un maestro lineal no puede escribirse como una combinación finita
de características ReLU, el error de aproximación a lo largo de $\mathbf u_q$
es lo que $\sigma_{\min}$ divide. Si sustituimos el maestro por una combinación
lineal exacta de las diez primeras características y eliminamos el ruido, el
pico desaparece por completo (ejercicio
:exref:`ex_mdl-generalization-bounds-square-case`).

<!--en:fdd6b019-->
### Sobreajuste benigno

<!--en:f1bc5ab2-->
Queda un enigma por resolver. En $p=400$, el modelo interpola cada etiqueta de
entrenamiento ruidosa con residuo cero y, sin embargo, alcanza el menor error de
prueba de todo el barrido. ¿Por qué ajustar el ruido causa tan poco daño allí?

<!--en:9e2591f8-->
Podemos responder a esta pregunta dividiendo el error de prueba en dos partes
calculables. Escribamos las etiquetas de entrenamiento ruidosas como
$\mathbf y=\mathbf y_0+\boldsymbol\xi$, donde $\mathbf y_0$ son las etiquetas
sin ruido y $\boldsymbol\xi$ es ruido independiente con varianza
$\sigma_\xi^2=0.01$ en cada ejemplo. Por linealidad de la pseudoinversa,
$\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$, de
modo que las predicciones de prueba se descomponen en
$\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$.
Como $\boldsymbol\xi$ tiene media cero, el término cruzado se anula en
esperanza, lo que deja una descomposición exacta del MSE de prueba esperado
sobre $n_{\mathrm{te}}$ puntos de prueba:

<!--en:759513ff-->
Las columnas `clean` y `noise` de nuestra tabla muestran estos dos términos. En
$p=40$, la parte de ruido se sitúa aproximadamente entre $1$ y $4$ (cien veces
o más la varianza del ruido en las etiquetas de $0.01$), y la parte limpia es
todavía mayor. En $p=42$ la parte de ruido cae a unas pocas décimas, en $p=80$
a cerca de $0.02$, y en $p=400$ a poco menos de $0.01$. En ese mismo tramo, la
parte limpia cae desde un intervalo de 8 a 60 en el pico hasta cerca de $0.05$
en $p=400$, por lo que la mayor parte de la mejora pasado el umbral proviene de
aproximar mejor el valor objetivo.

<!--en:24508430-->
¿Por qué dividir por valores singulares pequeños, el mismo mecanismo que creó
el pico en $p=40$, se vuelve casi inofensivo en $p=400$? Según la
:eqref:`eq_mdl-svd-interpolant`, una componente de ruido a lo largo de
$\mathbf u_i$ entra en los pesos escalada por $1/\sigma_i$ en la dirección de
$\mathbf v_i$, y desplaza una predicción de prueba en proporción a la
componente de la característica de prueba en esa dirección $\mathbf v_i$. Con
$\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$
junto con $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$, la parte de ruido para
$p\ge n$ adopta la forma esclarecedora

<!--en:d7d7a973-->
la varianza del ruido multiplicada por el cociente promedio entre la energía
cuadrática media de las características de prueba y la de las características
de entrenamiento a lo largo de cada dirección singular derecha $\mathbf v_i$.
Un valor singular diminuto $\sigma_i$ solo causa problemas cuando las entradas
de prueba transportan una energía considerable en esa misma dirección. En
$p=n$, un $\sigma_{\min}$ diminuto es un accidente de los cuarenta puntos de
entrenamiento: a lo largo de $\mathbf v_q$, las características de prueba
suelen ser miles de veces mayores en media de los cuadrados que las
características de entrenamiento. En $p=400$, en cambio, un $\sigma_i$ pequeño
señala una dirección en la que las características son pequeñas tanto para los
puntos de entrenamiento como para los de prueba. Las dos últimas columnas de la
tabla lo confirman: `ratio_q` (a lo largo de $\mathbf v_q$) es solo de unos
$2$, y `ratio` (promediado sobre todas las direcciones) se sitúa justo por
debajo de $1$, de modo que el denominador pequeño se compensa con un numerador
pequeño. En este sentido el sobreajuste (en inglés, overfitting) se denomina
*benigno*. Conviene notar que benigno significa *acotado*, no nulo: en $p=400$,
las predicciones siguen arrastrando aproximadamente la varianza de una sola
etiqueta de entrenamiento ruidosa.

<!--en:2c3e834c-->
:citet:`Bartlett.Long.Lugosi.Tsigler.2020` precisan este fenómeno para la
regresión lineal mediante dos rangos efectivos de la matriz de covarianza de
las entradas, que el ejercicio
:exref:`ex_mdl-concentration-generalization-benign-spectra` calcula
directamente. En las redes neuronales profundas, las propias características se
aprenden y su espectro evoluciona a lo largo del entrenamiento, por lo que una
teoría desde primeros principios que prediga el error de prueba de una red
entrenada sigue fuera de alcance. Toda cota formal de esta sección cubre la
peor función de una clase elegida antes de ver los datos, mientras que el
predictor que desplegamos es la solución concreta que encuentra un optimizador.
Cerrar esa brecha, con garantías que dependan del algoritmo y de los datos en
lugar de depender solo de la clase de funciones, es la gran cuestión abierta
que deja esta sección.

<!--en:30ac03ff-->
## Resumen

<!--en:ef788a32-->
Una cota de concentración para una sola función fijada antes de observar los
datos no cubre un modelo elegido por haber obtenido la mejor puntuación en la
muestra. La convergencia uniforme cierra esa brecha al acotar simultáneamente
el error de estimación de todas las funciones de la clase. Para una clase
finita $\mathcal F$, la desigualdad de Hoeffding y la cota de la unión lo
logran con un costo de $\log|\mathcal F|/(2t^2)$ ejemplos adicionales con
tolerancia $t$. Para clases infinitas, la simetrización con una muestra
fantasma reduce la brecha en el peor caso a la correlación con signos
aleatorios y añade al riesgo empírico el doble de la complejidad de Rademacher
de la clase de pérdidas. Para modelos lineales con norma acotada
($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$), esta complejidad es como
máximo $Br/\sqrt n$, con independencia de la dimensión. La convergencia
uniforme alcanza su límite en clases lo bastante flexibles como para interpolar
patrones de signos arbitrarios, como las redes profundas que ajustan etiquetas
aleatorias, donde la cota se vuelve vacua. El barrido con características
aleatorias ilustra por qué la generalización puede seguir funcionando en ese
régimen: el error de prueba se dispara donde $\sigma_{\min}$ colapsa y
desciende a medida que se reduce el interpolador de norma mínima, propiedades
de la solución aprendida y no de toda la clase de funciones.

<!--en:2294243a-->
## Ejercicios

<!--en:a03642eb-->
1. **Desigualdad de McDiarmid.** ● La desigualdad de :citet:`McDiarmid.1989`
   extiende la de Hoeffding de las sumas a las funciones con *diferencias
   acotadas*. Suponga que cambiar únicamente el $i$-ésimo argumento de
   $g(x_1,\ldots,x_n)$ modifica su valor como máximo en $c_i$, y que
   $X_1,\ldots,X_n$ son independientes. Entonces

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   y la misma cota se cumple para la cola inferior. Acepte este enunciado sin
   demostrarlo; su demostración utiliza martingalas.
    1. Recupere a partir de ella la desigualdad de Hoeffding para un promedio
       de términos independientes $X_i\in[a_i,b_i]$.
    1. Sea $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ para una
       clase de pérdidas $\mathcal G$ con valores en $[0,1]$. Demuestre que
       $\Phi$ tiene diferencias acotadas $c_i=1/n$. Combine la desigualdad de
       McDiarmid con la cota de simetrización
       $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$ del texto y
       deduzca la :eqref:`eq_mdl-rademacher-bound`.
    1. Para datos en $[0,1]$, la media muestral tiene diferencias acotadas
       $1/n$. Construya una muestra de tamaño impar $n$ en $[0,1]$ en la que
       cambiar un solo punto desplace la mediana muestral en $1$. ¿Qué implica
       esto respecto al uso de la desigualdad de McDiarmid para colocar una
       barra de error a la estimación bootstrap de la mediana en la
       :numref:`sec_mdl-statistics`?
   :exlabel:`ex_mdl-concentration-generalization-mcdiarmid-s-inequality`

<!--en:89033090-->
1. **Lema de Massart y bolas $\ell_1$.** ● El lema de Massart para clases
   finitas y la complejidad de Rademacher de las clases lineales acotadas en
   norma $\ell_1$ se apoyan en una misma cota para el máximo esperado de
   variables subgaussianas.
    1. Sean $Z_1,\ldots,Z_N$ centradas y subgaussianas con parámetro de
       varianza $\sigma^2$, es decir,
       $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ para todo
       $\lambda$, aunque no necesariamente independientes. Demuestre que
       $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ acotando
       $e^{\lambda \mathbb{E}[\max_j Z_j]}$ por $\sum_j \mathbb{E}[e^{\lambda Z_j}]$
       y optimizando respecto a $\lambda>0$. Deduzca el lema de Massart,
       $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$,
       para una clase finita con valores en $[-1,1]$.
    1. Sean $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ y $\|\mathbf x_i\|_\infty\le r$ para todo $i$.
       Siga la demostración de la :eqref:`eq_mdl-linear-rademacher`, con la
       dualidad $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ en lugar de Cauchy-Schwarz, y demuestre
       que $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$. ¿Por
       qué interviene ahora la dimensión $d$, y por qué solo de forma
       logarítmica?
    1. Suponga que las entradas pertenecen a $\{-1,+1\}^d$ y que el vector de
       pesos objetivo tiene $k$ elementos distintos de cero, cada uno igual a
       $\pm1$. Compare la cota de (b) con la :eqref:`eq_mdl-linear-rademacher`,
       cada una con el menor radio $B$ que contenga al vector objetivo. ¿Para
       qué valores de $k$ es menor la cota $\ell_1$ cuando $d=10^4$?
   :exlabel:`ex_mdl-concentration-generalization-massart-l1`

<!--en:0eb0b0ad-->
1. **Cota de margen.** ● Sea $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ con $\|\mathbf x\|_2\le r$, sean
   las etiquetas $y\in\{-1,+1\}$ y considere la pérdida rampa
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ con un $\gamma>0$ fijo
   aplicada al margen $u=yf(\mathbf x)$.
    1. Demuestre que $\phi_\gamma(yf(\mathbf x))$ es al menos la pérdida 0-1
       $\mathbf 1\{yf(\mathbf x)\le 0\}$ y que $\phi_\gamma$ es
       $(1/\gamma)$-Lipschitz. Demuestre que multiplicar cada predicción
       $f(\mathbf x_i)$ por una etiqueta fija $y_i$ deja inalterada
       $\widehat{\mathfrak R}_S(\mathcal F)$.
    1. Combine (a), el lema de contracción (:eqref:`eq_mdl-contraction`), la
       :eqref:`eq_mdl-rademacher-bound` y la :eqref:`eq_mdl-linear-rademacher`
       para obtener la :eqref:`eq_mdl-margin-bound`. Para $n=50{,}000$ y
       $\delta=0.05$, halle la mayor razón $Br/\gamma$ para la cual la suma de
       los términos de complejidad y de confianza permanece por debajo de
       $0.1$.
    1. La cota es válida para un radio $B$ fijado antes de extraer los datos,
       mientras que la norma de un vector de pesos entrenado solo se conoce
       después. Aplique la cota con radio $B_j=2^j$ y confianza
       $\delta_j=\delta/(j(j+1))$ para todo $j\ge1$, y aplique una cota de la
       unión sobre $j$. Enuncie la cota válida para un vector de pesos con
       $\|\mathbf w\|>1$ elegido tras observar los datos. Demuestre que la
       libertad de elegir el radio cuesta como máximo un factor $2$ en el
       término de complejidad y un término adicional de orden
       $\sqrt{\log\log\|\mathbf w\|/n}$.
   :exlabel:`ex_mdl-concentration-generalization-margin-bound`

<!--en:4f5adf8b-->
1. [code] **Ajuste de signos aleatorios.** ● La segunda celda de la
   :numref:`subsec_mdl-coin-flips-code` ajusta $2{,}000$ vectores de signos
   $\boldsymbol\varepsilon\in\{-1,+1\}^n$ mediante
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ sobre $p=2n$
   características gaussianas estándar y mide las normas de los ajustes.
    1. Sea $p<n$ y suponga que $\boldsymbol\Phi$ tiene rango columna completo.
       Demuestre que la correlación
       $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$ tiene esperanza
       $p/n$ sobre los signos. La matriz $\boldsymbol\Phi\boldsymbol\Phi^+$ es
       una proyección.
    1. Sea $p>n$, sea $r$ la mayor norma de fila de $\boldsymbol\Phi$, y sea
       $B$ lo bastante grande como para que la clase $\{\|\mathbf w\|\le B\}$
       contenga un interpolador de cada vector de signos. Explique por qué
       $Br/\sqrt n$ no puede ser entonces menor que $1$. Para una matriz
       $\boldsymbol\Phi$ gaussiana estándar con $p>n+1$, se cumple
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$.
       Utilice esta identidad para predecir el valor típico de $\|\mathbf w\|$,
       así como el valor típico de $\|\mathbf w\|$ multiplicado por una norma
       de fila típica de $\boldsymbol\Phi$ y dividido por $\sqrt n$, en función
       de $p$ y $n$.
    1. Vuelva a ejecutar la celda con $n=50$ para
       $p\in\{10,25,45,55,100,400,1000\}$ (para $p<n$, imprima la correlación
       en lugar de la norma) y compare los resultados con (a) y (b). ¿Qué
       ocurre con el valor de capacidad de (b) cuando $p\to\infty$, y por qué
       la versión con la mayor norma de fila permanece por encima de $1$?
   :exlabel:`ex_mdl-concentration-generalization-fitting-random-signs`

<!--en:dbecd714-->
1. [code] **Ataque a la tabla de clasificación.** ●● Una tabla de clasificación
   informa la pérdida 0-1 de cada vector de etiquetas enviado sobre un conjunto
   reservado de $n=4{,}000$ ejemplos con etiquetas $\mathbf y\in\{0,1\}^n$. El
   *ataque de boosting* de :citet:`Blum.Hardt.2015` no utiliza ningún
   conocimiento sobre la tarea: envíe $k$ vectores de etiquetas aleatorios
   uniformes, conserve los que tengan una pérdida informada como máximo igual a
   $\tfrac12$ y envíe su voto mayoritario coordenada a coordenada. En datos
   nuevos, el voto mayoritario tiene pérdida $\tfrac12$.
    1. Implemente el ataque para un $\mathbf y$ aleatorio uniforme y
       $k\in\{10,30,100,300,1000,3000\}$, y registre la pérdida informada del
       voto mayoritario. Compare su distancia a $\tfrac12$ con la desviación
       que permite la :eqref:`eq_mdl-finite-class` para un conjunto
       prerregistrado de $k+1$ modelos con $\delta=0.05$. ¿A partir de qué $k$
       supera el ataque esa desviación, y qué hipótesis de la proposición
       incumple?
    1. :citet:`Blum.Hardt.2015` demuestran que la pérdida informada es
       $\tfrac12-\Omega(\sqrt{k/n})$, pero no dan la constante. Dedúzcala de
       forma heurística con aproximaciones gaussianas: estime el exceso
       esperado de coincidencia con $\mathbf y$ de un vector conservado y, a
       continuación, la probabilidad de que la mayoría de unos $k/2$ vectores
       de este tipo acierte en una coordenada. Compare la constante con las
       mediciones de (a).
    1. El mecanismo *Ladder* de :citet:`Blum.Hardt.2015` publica una nueva
       puntuación solo cuando un envío mejora la mejor puntuación publicada en
       más de un paso $\eta$, la redondea a un múltiplo de $\eta$ y, en caso
       contrario, repite la puntuación anterior. Frente a Ladder, el atacante
       solo puede conservar los vectores que redujeron la puntuación publicada.
       Implemente ambos para $\eta\in\{0.005,0.01\}$ y $k\in\{100,1000,3000\}$.
       ¿Cuánto logra bajar de $\tfrac12$ el voto mayoritario ahora, y cómo se
       compara con la desviación de (a)?
   :exlabel:`ex_mdl-concentration-generalization-leaderboard-attack`

<!--en:dcb17416-->
1. [code] **El caso cuadrado.** ● Utilice el barrido del experimento de doble
   descenso de la :numref:`subsec_mdl-double-descent-example`.
    1. Muestre a partir de las normas almacenadas que la monotonía por
       anidamiento falla por debajo del umbral, y explique por qué el argumento
       de relleno no se aplica allí.
    1. En $p=n$, descomponga $\mathbf w$ según la
       :eqref:`eq_mdl-svd-interpolant`. Informe, como mediana sobre los
       ensayos, el coeficiente
       $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ de la dirección
       singular más pequeña junto a $\|\mathbf w\|$. ¿Qué fracción de la norma
       concentra esta única dirección?
    1. Vuelva a ejecutar el barrido con `noise = 0`. Luego sustituya al maestro
       por un valor objetivo
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ que sea
       una combinación exacta de las diez primeras características, con
       $\|\mathbf c\|=1$ y sin ruido. Describa ambas curvas. En cada caso, ¿qué
       divide $\sigma_{\min}$? ¿Por qué el interpolador de norma mínima
       *empeora* al añadir características cuando el valor objetivo solo utiliza
       diez de ellas?
    1. Añada ruido en las etiquetas de desviación estándar $0.1$ al valor
       objetivo de (c). ¿Dónde alcanza ahora el error de prueba su máximo, cómo
       se compara el pico con la varianza del ruido y dónde alcanza el error su
       mínimo?
   :exlabel:`ex_mdl-generalization-bounds-square-case`

<!--en:149b7556-->
1. [extended] **Espectros benignos.** ●●
   :citet:`Bartlett.Long.Lugosi.Tsigler.2020` caracterizan cuándo el
   interpolador de norma mínima en regresión lineal tiene un exceso de riesgo
   pequeño, el mecanismo que la :numref:`subsec_mdl-benign-overfitting`
   describe con palabras. Sea
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ con
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ y
   $\lambda_1\ge\lambda_2\ge\cdots$, sea
   $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ con
   $\xi\sim\mathcal N(0,\sigma^2)$, apile $n<p$ entradas de entrenamiento en
   $\mathbf X\in\mathbb R^{n\times p}$, y sea
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. El exceso de riesgo es
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$.
    1. Demuestre que su esperanza sobre el ruido es la suma de un término de
       sesgo $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$, donde
       $\mathbf P=\mathbf X^+\mathbf X$, y un término de varianza
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Implemente ambos términos; no se necesita un
       conjunto de prueba.
    1. Los rangos efectivos del artículo son
       $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ y
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$. Con
       $k^*$ el menor $k$ tal que $\rho_k\ge bn$, el término de varianza es de
       orden $\sigma^2(k^*/n+n/\varrho_{k^*})$ salvo constantes; tome $b=1$.
       Use $n=100$, $\sigma=1$, cinco direcciones fuertes con $\lambda_i=1$ que
       contengan un $\boldsymbol\theta^*$ de norma unitaria, y $q$ direcciones
       débiles con $\lambda_i=1/q$ cada una, para
       $q\in\{100,300,10^3,3\cdot10^3,10^4\}$. Compare la varianza medida con
       $\sigma^2(k^*/n+n/\varrho_{k^*})$. ¿Qué ocurre en $q=100$, y por qué?
    1. Repita el experimento con espectros con ley de potencias
       $\lambda_i=i^{-\alpha}$ truncados en $p=40n$, para
       $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$ y
       $n\in\{50,100,200,400\}$. ¿Para qué espectros disminuye el exceso de
       riesgo con $n$? Para los demás, ¿falla el sesgo o la varianza, y cómo lo
       muestran $\rho_0/n$, $k^*/n$ y $n/\varrho_{k^*}$?
   :exlabel:`ex_mdl-concentration-generalization-benign-spectra`

<!--en:ff65f71d-->
1. **Normas, no anchuras: una red de dos capas.** ●● Sean
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$
   y
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$,
   sobre puntos con $\|\mathbf x_i\|\le r$.
    1. Demuestre que $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$.
    1. Demuestre que $\mathcal F_2$ está contenida en $B_1$ veces la envolvente
       convexa de $\mathcal F_1\cup(-\mathcal F_1)$, y que tomar la envolvente
       convexa de una clase no modifica su complejidad de Rademacher empírica.
       Sugerencia:
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. A partir de $0\in\mathcal F_1$, demuestre que
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$,
       y concluya que $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$.
    1. La anchura $h$ no aparece en la cota. ¿Qué indica la cota sobre el
       decaimiento de pesos en ambas capas? ¿Por qué no explica el experimento
       de etiquetas aleatorias de la :numref:`subsec_random_labels`?
   :exlabel:`ex_mdl-generalization-bounds-two-layer-norm-bound`

<!--en:05c394e3-->
[Discusiones](https://d2l.discourse.group/t/36863)

<!--en:30f784c5-->
Cotas de generalización, simetrización y complejidad de Rademacher<br>**convergencia uniforme · cota de la unión · simetrización con muestra fantasma · complejidad de Rademacher · cotas de margen · doble descenso y sobreajuste benigno**

<!--en:dcb2c367-->
::: {.slide title="La mejor de 1000 monedas equilibradas muestra 66 caras"}

<!--en:81f68873-->
[Motivación y sesgo de selección]{.kicker}

<!--en:dc098f08-->
- **Una moneda elegida de antemano ($m = 100$ lanzamientos):** Por la desigualdad de Hoeffding, una sola moneda equilibrada cae en $50 \pm 13.6$ caras ($[37, 63]$) con probabilidad al menos del $95\%$ ($99.3\%$ exacta).

<!--en:67fec8a6-->
- **Selección de la ganadora entre $k = 1{,}000$ monedas equilibradas:** Aunque cada moneda individual supera $63$ caras con probabilidad solo de $0.0033$, entre $1{,}000$ monedas se espera que unas $3.3$ crucen ese umbral.

<!--en:464dbc26-->
- **Una pura fluctuación parece señal:** La moneda ganadora suele mostrar **$66$ caras** ($[64, 69]$ en el $90\%$ de los ensayos) aunque todas las monedas sean completamente equilibradas.

<!--en:d3f8992d-->
::: {.slide title="Simulación de la maldición del ganador en la selección de modelos"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:3a274c7d-->
Repetir el experimento de $1{,}000$ monedas $2{,}000$ veces muestra que la banda de confianza del $95\%$ para una sola moneda falla casi siempre ($96\%\text{--}97\%$) cuando se aplica a la ganadora a posteriori:

<!--en:a07ccea9-->
- **Los conjuntos de validación son torneos de lanzamientos de moneda:** Cada configuración de hiperparámetros o checkpoint de entrenamiento es una moneda, y cada ejemplo de validación es un lanzamiento.

<!--en:5a42a8cb-->
- **Inversión del orden entre elección y muestreo:** Al elegir $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ *después* de ver la muestra $S$, se recoge sistemáticamente la fluctuación descendente más favorable.

<!--en:e6cfd0f2-->
::: {.slide title="De la concentración puntual a la convergencia uniforme"}

<!--en:0c02929b-->
[El supremo sobre una clase de funciones]{.kicker}

<!--en:a10bcbcd-->
- **Por qué fallan las cotas puntuales:** Como $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$ depende de $S$, elige sistemáticamente la mayor caída del riesgo empírico.

<!--en:7408f311-->
- **Remedio mediante convergencia uniforme:** Acotar el supremo sobre todas las $f \in \mathcal{F}$ certifica simultáneamente todas las candidatas, incluida $\hat{f}(S)$.

<!--en:8f014ddb-->
::: {.slide title="Clases finitas de funciones y cota de la unión"}

<!--en:31179a44-->
[Costo logarítmico de la búsqueda]{.kicker}

<!--en:ccfb2568-->
- **Penalización logarítmica por buscar:** Con la cola exponencial de Hoeffding, buscar entre $\lvert\mathcal{F}\rvert$ modelos fijos en $n = 10{,}000$ ejemplos ensancha suavemente la banda del $95\%$ de $\pm 1.36\%$ ($1$ modelo) a $\pm 2.38\%$ ($2{,}000$ modelos) y $\pm 2.96\%$ ($10^6$ modelos).

<!--en:fe5849fc-->
- **Colapso de las colas polinomiales:** Con la cola $1/n$ de Chebyshev, una cota de la unión sobre $2{,}000$ modelos produce una cota vacua de $\pm 100\%$.

<!--en:a9fd9b2e-->
::: {.slide title="Trampa: las tablas de clasificación adaptativas rompen la cota de la unión"}

<!--en:e7a166e0-->
[Consultas no adaptativas frente a adaptativas]{.kicker}

<!--en:f46833e8-->
- **Conjunto no adaptativo ($\sqrt{\log k / n}$):** Fijar las $k$ candidatas *antes* de ver las puntuaciones reservadas conserva la cota logarítmica de la unión incluso para $k = 10^6$.

<!--en:dab51e40-->
- **Ataque adaptativo de Blum-Hardt ($\sqrt{k / n}$):** Inspeccionar la tabla de clasificación tras cada consulta permite a un atacante enviar $k$ vectores aleatorios, quedarse con los que tienen error $\le 1/2$ y tomar su voto mayoritario, lo que reduce el error en el conjunto reservado a $\frac{1}{2} - \Omega(\sqrt{k/n})$ mientras el error verdadero sigue siendo del $50\%$.

<!--en:b9e878a6-->
::: {.slide title="Complejidad de Rademacher: correlación con signos aleatorios"}

<!--en:5d7ff5c0-->
[Medición de clases infinitas de funciones]{.kicker}

<!--en:2a1ad40f-->
- **Medida operativa de riqueza:** Cuantifica lo bien que $\mathcal{F}$ puede alinearse con signos aleatorios $\varepsilon_i \in \{\pm 1\}$ en las entradas observadas $S$.

<!--en:1bd004a0-->
- **Tres niveles de capacidad:** La clase unitaria $\{f\}$ tiene $\widehat{\mathfrak{R}}_S = 0$; dos constantes $\{\pm 1\}$ tienen $\mathbb{E}|\bar{\varepsilon}| \approx \sqrt{2/(\pi n)}$; una clase en $[-1, 1]$ que fragmenta la muestra tiene $\widehat{\mathfrak{R}}_S = 1.0$.

<!--en:e75129ea-->
::: {.slide title="Espectro de la complejidad de Rademacher entre clases"}

<!--en:10de9d42-->
[De clases unitarias a clases que fragmentan la muestra]{.kicker}

<!--en:38ba7ba4-->
La complejidad de Rademacher varía de forma continua desde cero para una función fija hasta $1$ para una clase que memoriza patrones de signos arbitrarios en $S = (\mathbf{x}_1, \dots, \mathbf{x}_n)$:

<!--en:b3baa3b6-->
| Clase de funciones $\mathcal{F}$ | Complejidad de Rademacher empírica $\widehat{\mathfrak{R}}_S(\mathcal{F})$ | Escalamiento con el tamaño muestral $n$ |

<!--en:a10b91ed-->
| **Clase unitaria** $\{f\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr] = 0$ | Idénticamente $0$ (sin selección) |

<!--en:c18b5387-->
| **Dos constantes** $\{+1, -1\}$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\lvert\bar{\varepsilon}\rvert\bigr] \approx \sqrt{\frac{2}{\pi n}}$ | Decrece a tasa $O(n^{-1/2})$ |

<!--en:7e9d822a-->
| **Clase finita** en $[-1, 1]$ | $\le \sqrt{\frac{2\log\lvert\mathcal{F}\rvert}{n}}$ (**lema de Massart**) | Logarítmico en $\lvert\mathcal{F}\rvert$, $O(\sqrt{\log\lvert\mathcal{F}\rvert / n})$ |

<!--en:0b0a9e1e-->
| **Clase binaria VC** en $\{-1, +1\}$ | $\le C\sqrt{\frac{d_{\mathrm{VC}}\log n}{n}}$ | Controlado por la dimensión VC $d_{\mathrm{VC}}$ |

<!--en:263b612a-->
| **Todas las funciones** en $[0, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \mathbf{1}\{\varepsilon_i = +1\}\bigr] = \frac{1}{2}$ | Constante $\frac{1}{2}$ (sin generalización) |

<!--en:98fb6b89-->
| **Todas las funciones** en $[-1, 1]$ | $\mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\frac{1}{n}\sum_i \varepsilon_i^2\bigr] = 1$ (en $\mathbf{x}_i$ distintos) | Constante $1$ (memorización completa) |

<!--en:e51ea401-->
::: {.slide title="Teorema: convergencia uniforme mediante complejidad de Rademacher"}

<!--en:c29774f2-->
[Cota de generalización para clases infinitas]{.kicker}

<!--en:84db3e25-->
Para acotar el riesgo de generalización, se aplica la complejidad de Rademacher a la **clase de pérdidas con valores en $[0, 1]$** $\mathcal{G} = \{z = (\mathbf{x}, y) \mapsto \ell(f(\mathbf{x}), y) : f \in \mathcal{F}\}$. Con probabilidad al menos $1 - \delta$ sobre una muestra i.i.d. $S$ de tamaño $n$, simultáneamente para toda $g \in \mathcal{G}$:

<!--en:7940ea2f-->
- **Forma empírica dependiente de los datos:** Aplicar una segunda vez la desigualdad de McDiarmid sustituye la media poblacional $\mathfrak{R}_n(\mathcal{G})$ por la cantidad muestral calculable $\widehat{\mathfrak{R}}_S(\mathcal{G})$, a costa de ensanchar el término de confianza a $3\sqrt{\frac{\log(2/\delta)}{2n}}$.

<!--en:aa8ec4b0-->
- **Relación exacta para clasificación binaria $0\text{--}1$:** Para predictores $f(\mathbf{x}) \in \{-1, +1\}$ y etiquetas $y \in \{-1, +1\}$, la pérdida $0\text{--}1$ es $g(\mathbf{x}, y) = \frac{1 - yf(\mathbf{x})}{2}$. Como $-\varepsilon_i y_i$ tiene exactamente la misma distribución que $\varepsilon_i$, $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F})$ y $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = \widehat{\mathfrak{R}}_S(\mathcal{F})$.

<!--en:0ac40014-->
::: {.slide title="Demostración por simetrización: muestra fantasma e intercambio de signos"}

<!--en:6e807739-->
[El argumento de simetrización en tres pasos]{.kicker}

<!--en:ad28734e-->
- **1. Muestra fantasma $S'$:** Sacar la esperanza $R(g) = \mathbb{E}_{S'}[\hat{R}_{S'}(g)]$ fuera del supremo mediante la desigualdad de Jensen.

<!--en:4535b4c8-->
- **2. Intercambios de signo por intercambiabilidad ($z_i \leftrightarrow z'_i$):** Multiplicar cada diferencia $g(z'_i) - g(z_i)$ por un signo de Rademacher independiente $\varepsilon_i \in \{\pm 1\}$ y dividir el supremo en $2\,\mathfrak{R}_n(\mathcal{G})$.

<!--en:0909e3a4-->
::: {.slide title="Geometría de la complejidad de Rademacher en modelos lineales"}

<!--en:f9f2b37f-->
[Predictores lineales de norma acotada]{.kicker}

<!--en:2977f42f-->
- **Clase lineal de norma acotada:** Considerar $\mathcal{F} = \bigl\{\mathbf{x} \mapsto \langle\mathbf{w}, \mathbf{x}\rangle : \|\mathbf{w}\|_2 \le B\bigr\}$ sobre entradas muestrales que cumplen $\|\mathbf{x}_i\|_2 \le r$.

<!--en:e25908f2-->
- **Supremo interno exacto por Cauchy-Schwarz:** Por linealidad del producto interno, $\frac{1}{n}\sum_{i=1}^n \varepsilon_i \langle\mathbf{w}, \mathbf{x}_i\rangle = \bigl\langle\mathbf{w},\, \frac{1}{n}\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\rangle$, que se maximiza cuando $\mathbf{w}^*$ apunta en la dirección de la suma vectorial con signos $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$:
  $$\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{B}{n}\,\mathbb{E}_{\boldsymbol{\varepsilon}}\Biggl[\Biggl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\Biggr\|_2\Biggr]$$

<!--en:ddb902b2-->
::: {.slide title="Complejidad de Rademacher lineal independiente de la dimensión"}

<!--en:6ec931cf-->
[Demostración de R_S(F) <= B r / sqrt(n)]{.kicker}

<!--en:8866d33b-->
Acotar la norma euclidiana esperada de $\mathbf{s} = \sum_{i=1}^n \varepsilon_i \mathbf{x}_i$ por su media cuadrática mediante la desigualdad de Jensen ($\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$) produce una cota superior en forma cerrada:

<!--en:73042baa-->
- **Ortogonalidad de signos independientes:** Todos los términos cruzados $i \neq j$ se anulan porque $\mathbb{E}[\varepsilon_i \varepsilon_j] = \mathbb{E}[\varepsilon_i]\mathbb{E}[\varepsilon_j] = 0$, mientras que $\varepsilon_i^2 = 1$.

<!--en:e1efa9d1-->
- **Ausencia total de la dimensión ambiente $d$:** Tanto si $\mathbf{x}_i$ vive en $\mathbb{R}^{10}$ como en $\mathbb{R}^{10^6}$, la complejidad depende únicamente del producto de normas $Br$, lo que justifica el **decaimiento de pesos $L_2$**.

<!--en:0434993d-->
- **Extensión a redes ReLU de dos capas:** Para $f(\mathbf{x}) = \sum_{j=1}^h w_j \mathrm{ReLU}(\langle\mathbf{v}_j, \mathbf{x}\rangle)$ con $\|\mathbf{w}\|_1 \le B_1$ y $\|\mathbf{v}_j\|_2 \le B_2$, se tiene $\widehat{\mathfrak{R}}_S \le \frac{2B_1 B_2 r}{\sqrt{n}}$, independiente de la anchura de la capa oculta $h$.

<!--en:91f775f7-->
::: {.slide title="Lema de contracción de Talagrand y cotas de margen"}

<!--en:fcd56210-->
[De puntuaciones reales al riesgo de clasificación]{.kicker}

<!--en:6b666fb0-->
- **Pérdida rampa $\phi_\gamma(u)$:** Acota superiormente la pérdida escalón $0\text{--}1$ en todo punto y es $(1/\gamma)$-Lipschitz en $[0, \gamma]$.

<!--en:d4aa5625-->
- **Contracción de Talagrand:** Multiplica la complejidad de Rademacher lineal $Br/\sqrt{n}$ por $1/\gamma$, lo que demuestra que un margen grande $\gamma / B$ certifica un error de prueba bajo en cualquier dimensión $d$.

<!--en:a7b4efd2-->
::: {.slide title="Verificación de Monte Carlo de la complejidad independiente de la dimensión"}

<!--en:fae9edc0-->
[Complejidad de Rademacher empírica en código]{.kicker}

<!--en:53cf799e-->
Promediar el supremo exacto $\frac{B}{n}\bigl\|\sum_{i=1}^n \varepsilon_i \mathbf{x}_i\bigr\|_2$ sobre $2{,}000$ vectores de signos aleatorios para $n = 50$ vectores unitarios ($B = r = 1$) en dimensiones $d \in \{2, 20, 1000\}$ confirma la teoría:

<!--en:6720488c-->
- **Por qué la cota se ajusta más en altas dimensiones:** La única desigualdad en la demostración fue la de Jensen, $\mathbb{E}\|\mathbf{s}\|_2 \le \sqrt{\mathbb{E}\|\mathbf{s}\|_2^2}$. En $d = 2$, la longitud media de una gaussiana 2D es $\frac{\sqrt{\pi}}{2} \approx 0.89$ de su longitud cuadrática media ($0.125$ frente a $0.141$); en $d \ge 20$, la concentración de la norma en la capa fina (§{sec_mdl-concentration-generalization}) hace que $\|\mathbf{s}\|_2$ sea casi constante entre patrones de signos y reduce la holgura a $< 1\%$.

<!--en:bfa308da-->
::: {.slide title="Dónde se detiene la convergencia uniforme: ajuste de etiquetas aleatorias"}

<!--en:f80ab8e6-->
[La frontera de interpolación]{.kicker}

<!--en:2b3b1b3f-->
¿Qué ocurre cuando una familia de modelos está sobreparametrizada ($p = 2n = 100$ características gaussianas estándar sobre $n = 50$ puntos) y puede interpolar todo vector de signos aleatorios $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ mediante $\mathbf{w} = \boldsymbol{\Phi}^+\boldsymbol{\varepsilon}$?

<!--en:af31ef88-->
- **Interpolar ruido obliga a $Br/\sqrt{n} \ge 1$:** Como $\boldsymbol{\Phi}\mathbf{w} = \boldsymbol{\varepsilon}$ alcanza correlación $1$ en todo patrón de signos, cualquier bola de pesos $\|\mathbf{w}\|_2 \le B$ que contenga estos interpoladores cumple $\widehat{\mathfrak{R}}_S(\mathcal{F}) \ge 1$ y $Br/\sqrt{n} \approx 2.4 > 1$.

<!--en:ed69113e-->
- **El enigma de las etiquetas aleatorias de Zhang et al. (2017):** Como las redes neuronales profundas pueden ajustar etiquetas aleatorias con error de entrenamiento cero, $2\mathfrak{R}_n(\mathcal{G}) \approx 1$ para la clase de la arquitectura sin restricciones, lo que vuelve vacuas las cotas de convergencia uniforme sobre toda la clase: la generalización depende de la solución concreta que elige el optimizador.

<!--en:1ed47356-->
::: {.slide title="Interpolación de norma mínima y el espectro SVD"}

<!--en:6ad125e8-->
[Mecanismo analítico del doble descenso]{.kicker}

<!--en:98e51cd5-->
- **Por qué $p = n$ explota:** En el umbral de interpolación $p = n$, el residuo se anula y una matriz aleatoria cuadrada tiene un valor singular diminuto $\sigma_n \ll 1$, lo que dispara $1/\sigma_n$ y $\|\mathbf{w}\|_2$.

<!--en:c4e6987a-->
- **Por qué $p \gg n$ se recupera:** Añadir características eleva $\sigma_n$ y reduce de forma monótona el interpolador de norma mínima ($\|\mathbf{w}_{p+1}\|_2 \le \|\mathbf{w}_p\|_2$).

<!--en:68684069-->
::: {.slide title="Simulación del doble descenso con características aleatorias ReLU"}

<!--en:7c26f661-->
[Los tres regímenes en código]{.kicker}

<!--en:3010b370-->
- **Configuración ($n = 40, d_{\mathrm{in}} = 15, \sigma_\xi = 0.1$):** Un barrido de $p \in [2, 400]$ características aleatorias ReLU anidadas en $20$ ensayos traza la curva completa de doble descenso.

<!--en:20253ebb-->
- **Subparametrizado ($p < 40$):** Curva clásica en U que desciende cerca de $p = 15$ ($\mathrm{MSE} \approx 0.7$) antes de subir hacia el umbral mientras $\|\mathbf{w}\|_2$ crece.

<!--en:5e3740f1-->
- **Pico de interpolación ($p = n = 40$) y segundo descenso ($p > 40$):** El MSE de prueba se dispara hasta aproximadamente $10\text{--}70$ en $p = 40$, uno o dos órdenes de magnitud por encima del mínimo de la curva en U, y luego cae de forma monótona hasta $\approx 0.06$ en $p = 400$ a medida que $\|\mathbf{w}\|_2$ se reduce a $0.4$.

<!--en:cca2c9a5-->
::: {.slide title="Análisis de la tabla del barrido de doble descenso"}

<!--en:0be10957-->
[Valores singulares, normas y modelos de referencia]{.kicker}

<!--en:f047046f-->
Al examinar los nueve diagnósticos para $p \in \{15, 38, 40, 42, 50, 80, 400\}$ surgen tres matices esenciales:

<!--en:554ca998-->
- **El error de entrenamiento es ciego pasado $p = 40$:** Para todo $p \ge 40$, el MSE de entrenamiento es cero en punto flotante ($\sim 10^{-28}$), pero el MSE de prueba cae más de $100\times$ de $p = 40$ a $400$, reflejado por $\sigma_{\min}$ ($0.02 \to 2.8$) y $\|\mathbf{w}\|_2$ ($10$-$30 \to 0.4$).

<!--en:d946dd92-->
- **La mala especificación del objetivo basta para provocar el pico:** Incluso en $p = 40$, el error sin ruido `clean` supera al error `noise` porque un maestro lineal se aproxima mal con $40$ crestas ReLU a lo largo de $\mathbf{u}_n$.

<!--en:8d50675e-->
- **Los modelos pequeños bien especificados siguen ganando:** Aunque $p = 400$ supera a cualquier modelo ReLU menor, mínimos cuadrados ordinarios directamente sobre las $15$ entradas originales alcanza $\mathrm{MSE} \approx 0.006$, todavía $10\times$ más bajo.

<!--en:a2b8ee5f-->
::: {.slide title="Descomposición sesgo-varianza de los ajustes interpolantes"}

<!--en:ea128bdb-->
[Error limpio frente a error de ruido]{.kicker}

<!--en:3fce2bad-->
- **Linealidad de $\boldsymbol{\Phi}^+$:** Escribir $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y}_0 + \boldsymbol{\Phi}^+\boldsymbol{\xi}$ separa el error de aproximación del valor objetivo sin ruido de la amplificación del ruido en las etiquetas.

<!--en:190e17de-->
- **Cociente promedio de energía:** Para $p \ge n$, el error de ruido equivale a $\sigma_\xi^2$ por el cociente promedio entre la energía de las características de prueba y la de entrenamiento a lo largo de las $n$ direcciones singulares.

<!--en:eafb138c-->
::: {.slide title="Por qué el sobreajuste se vuelve benigno a gran anchura (p >> n)"}

<!--en:607e82dc-->
[Cocientes de energía entre características de prueba y entrenamiento]{.kicker}

<!--en:49638831-->
- **Umbral $p = n = 40$ (catastrófico):** $\mathbf{v}_n$ es un estrechamiento accidental en los $40$ puntos de entrenamiento ($\sigma_{\min}^2/n \approx 10^{-5}$) mientras las entradas de prueba transportan energía $O(1)$, lo que produce un cociente de energía de $\sim 10^4\times$.

<!--en:5532095f-->
- **Límite ancho $p = 400$ (sobreajuste benigno):** El ruido en las etiquetas se absorbe en direcciones de baja varianza donde las entradas de prueba *también* tienen proyecciones pequeñas, lo que mantiene el cociente medio de energía en $\approx 0.9\times$.

<!--en:0b4839fe-->
::: {.slide title="Diagnóstico frente a certificado: límites de las cotas uniformes"}

<!--en:a201c34f-->
[Qué certifica la teoría y qué queda abierto]{.kicker}

<!--en:184dea20-->
¿Cómo conciliar la cota de margen de Rademacher $\frac{Br}{\gamma\sqrt{n}}$ con el barrido empírico de doble descenso?

<!--en:ac3e4c9f-->
- **Por qué $B$ no puede sustituirse a posteriori:** La cota lineal de Rademacher exige fijar el radio de norma $B$ *antes* de observar $S$. Para cubrir una norma dependiente de los datos $\|\hat{\mathbf{w}}\|_2$, la **minimización del riesgo estructural** aplica una cota de la unión sobre una escala geométrica de radios $B_j = 2^j$ con presupuestos de fallo $\delta_j = \frac{\delta}{j(j+1)}$ ($\sum_{j=1}^\infty \delta_j = \delta$), con un costo a lo sumo de un factor $2$ sobre $\|\hat{\mathbf{w}}\|_2$ más un término de confianza $O\bigl(\sqrt{\frac{\log\log\|\hat{\mathbf{w}}\|_2}{n}}\bigr)$.

<!--en:de987bf8-->
- **Cuándo el producto de capacidad es un diagnóstico y no una cota:** En el barrido de regresión, $\|\hat{\mathbf{w}}\|_2 r/\sqrt{n}$ sigue el pico y el descenso del MSE de prueba ($15 \to 1.2$) y explica en *qué* subclase cae el interpolador de norma mínima, aunque la pérdida cuadrática no acotada queda fuera del teorema para pérdidas en $[0, 1]$.

<!--en:1f7befbc-->
- **La frontera abierta de la teoría del aprendizaje profundo:** La convergencia uniforme acota la *peor* función de una clase preespecificada $\mathcal{F}$, mientras que el entrenamiento sobreparametrizado moderno se apoya en el **sesgo implícito del optimizador** (p. ej., norma mínima o margen máximo) para seleccionar una solución benigna dentro de una clase lo bastante grande como para ajustar ruido.

<!--en:a6fa62f5-->
::: {.slide title="Comparación de marcos de generalización"}

<!--en:c9af3aca-->
[Modelo único, conjunto finito, margen lineal, régimen interpolante]{.kicker}

<!--en:13735e1a-->
| Escenario | Medida de complejidad | Cota / escala de la brecha de generalización | Requisito o limitación clave |

<!--en:a8f3986d-->
| **Modelo único fijo** $\{f\}$ | $\mathfrak{R}_n = 0$ | $\sqrt{\frac{\log(2/\delta)}{2n}}$ | $f$ debe fijarse *antes* de extraer el conjunto de prueba $S$ |

<!--en:3da97a0d-->
| **Conjunto finito de candidatos** $\mathcal{F}$ | $\log\lvert\mathcal{F}\rvert$ | $\sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | El conjunto $\mathcal{F}$ no puede ser adaptativo (sin retroalimentación de la tabla de clasificación) |

<!--en:48726893-->
| **Clase infinita general** $\mathcal{G}$ | $2\,\mathfrak{R}_n(\mathcal{G})$ | $2\,\mathfrak{R}_n(\mathcal{G}) + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Requiere pérdidas acotadas en $[0, 1]$ y datos i.i.d. |

<!--en:8f2cadbb-->
| **Clasificador lineal con margen** | $\frac{Br}{\gamma\sqrt{n}}$ | $\hat{R}_\gamma(\mathbf{w}) + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | Independiente de la dimensión; vacua cuando $Br/\gamma \gtrsim \sqrt{n}$ |

<!--en:6bbb9297-->
| **Red ReLU de dos capas** | $\frac{2B_1 B_2 r}{\sqrt{n}}$ | Controlada por normas de camino $\ell_1 \times \ell_2$ | Independiente de la anchura, pero las normas entrenadas suelen superar $\sqrt{n}$ |

<!--en:da427d51-->
| **Interpolador de norma mínima** | $\sigma_{\min}(\boldsymbol{\Phi})$ y rangos efectivos | Error de ruido $\frac{\sigma_\xi^2}{n}\sum_i \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Dependiente del algoritmo; pico en $p = n$, benigno para $p \gg n$ |

<!--en:81c25b55-->
::: {.slide title="Repaso de conceptos: convergencia uniforme y doble descenso"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:6b1fc529-->
1. **Costo muestral de duplicar una cuadrícula de hiperparámetros:** Con la cota de la unión para clases finitas $n = \frac{\log(2/\delta) + \log\lvert\mathcal{F}\rvert}{2t^2}$, ¿cuántos ejemplos de validación adicionales se necesitan para mantener una tolerancia $t = 0.01$ cada vez que se duplica el número de modelos candidatos $\lvert\mathcal{F}\rvert$?

<!--en:68165fb2-->
2. **Complejidad de Rademacher de un clasificador interpolante:** Si una familia de clasificadores binarios $\mathcal{F} \subseteq \{\pm 1\}^{\mathcal{X}}$ puede fragmentar (ajustar cualquier patrón de signos $\boldsymbol{\varepsilon} \in \{\pm 1\}^n$ sobre) el conjunto de entrenamiento $S$, ¿cuáles son $\widehat{\mathfrak{R}}_S(\mathcal{F})$ y la cota de riesgo $0\text{--}1$ de Rademacher resultante?

<!--en:3db094a8-->
3. **Distinción entre dos ajustes con error de entrenamiento nulo:** En el barrido de características aleatorias, tanto $p = 42$ como $p = 400$ alcanzan un MSE de entrenamiento $\approx 10^{-28}$. Nombrar tres magnitudes del análisis SVD que distingan su comportamiento de generalización.

<!--en:557b98b6-->
**Respuestas:**

<!--en:58e81bc1-->
1. Duplicar $\lvert\mathcal{F}\rvert$ suma $\log 2 \approx 0.693$ a $\log\lvert\mathcal{F}\rvert$, lo que requiere $\frac{\log 2}{2(0.01)^2} \approx 3{,}466$ ejemplos de validación adicionales con independencia del tamaño actual del conjunto.

<!--en:89419820-->
2. Como $\mathcal{F}$ ajusta exactamente cada $\boldsymbol{\varepsilon}$, se tiene $\widehat{\mathfrak{R}}_S(\mathcal{F}) = 1$. Para la clase de pérdida $0\text{--}1$ dada por $\mathcal{G}$, $\widehat{\mathfrak{R}}_S(\mathcal{G}) = \frac{1}{2}\widehat{\mathfrak{R}}_S(\mathcal{F}) = \frac{1}{2}$, de modo que la penalización de complejidad $2\widehat{\mathfrak{R}}_S(\mathcal{G}) = 1.0$ ($100\%$) hace que la cota sea vacua.

<!--en:15266594-->
3. De $p = 42$ a $p = 400$: (1) la norma de la solución $\|\mathbf{w}\|_2$ cae de $\sim 5$ a $0.4$; (2) el menor valor singular $\sigma_{\min}$ sube de $\sim 0.08$ a $2.8$; y (3) el cociente de energía entre características de prueba y entrenamiento a lo largo de $\mathbf{v}_{\min}$ cae de $\sim 500$-$800$ a $\sim 2$.

<!--en:058097ff-->
::: {.slide title="Resumen: generalización y doble descenso"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f932efc8-->
| Concepto | Forma matemática | Papel en estadística y aprendizaje profundo |

<!--en:141689ba-->
| **Convergencia uniforme** | $\sup_{f \in \mathcal{F}} \lvert\hat{R}_S(f) - R(f)\rvert \le t$ | Protege la selección de modelos dependiente de los datos $\hat{f} = \operatorname{argmin}_f \hat{R}_S(f)$ |

<!--en:a9e7841d-->
| **Cota de la unión para clases finitas** | $\lvert\hat{R}_S(f) - R(f)\rvert \le \sqrt{\frac{\log(2\lvert\mathcal{F}\rvert/\delta)}{2n}}$ | Buscar entre $\lvert\mathcal{F}\rvert$ modelos fijos solo cuesta $\log\lvert\mathcal{F}\rvert$ gracias a las colas exponenciales |

<!--en:e422bab1-->
| **Complejidad de Rademacher** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\bigl[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_i \varepsilon_i f(\mathbf{x}_i)\bigr]$ | La simetrización con muestra fantasma reduce la brecha de generalización a ajustar signos aleatorios |

<!--en:574ed392-->
| **Cotas lineales y de margen** | $\widehat{\mathfrak{R}}_S(\mathcal{F}) \le \frac{Br}{\sqrt{n}}$; $R_{0\text{--}1} \le \hat{R}_\gamma + \frac{2Br}{\gamma\sqrt{n}} + \sqrt{\frac{\log(1/\delta)}{2n}}$ | La capacidad depende del producto de normas $Br/\gamma$, no de la dimensión $d$ |

<!--en:53b2afa5-->
| **Pico de interpolación SVD** | $\mathbf{w} = \boldsymbol{\Phi}^+\mathbf{y} = \sum_{i=1}^q \frac{\langle\mathbf{u}_i, \mathbf{y}\rangle}{\sigma_i}\mathbf{v}_i$ | El colapso de $\sigma_{\min}$ en $p = n$ dispara $\|\mathbf{w}\|_2$ y el error de prueba |

<!--en:829a33b5-->
| **Sobreajuste benigno** | $\text{Noise MSE} = \frac{\sigma_\xi^2}{n}\sum_{i=1}^n \frac{\|\boldsymbol{\Phi}_{\mathrm{te}}\mathbf{v}_i\|^2/n_{\mathrm{te}}}{\|\boldsymbol{\Phi}\mathbf{v}_i\|^2/n}$ | Para $p \gg n$, el ruido se absorbe en direcciones de baja energía donde las características de prueba también son pequeñas |
