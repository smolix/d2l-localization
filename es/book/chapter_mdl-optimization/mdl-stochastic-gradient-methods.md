<!--en:124938d3-->
# Métodos de gradiente estocástico

<!--en:68dc6425-->
El entrenamiento de una red neuronal casi nunca utiliza el gradiente exacto de
su pérdida. En lugar de recorrer todo el conjunto de datos en cada
actualización, cada paso calcula el gradiente sobre un minilote (en inglés,
minibatch) aleatorio de unos pocos cientos de ejemplos. En todas las secciones
anteriores supusimos gradientes exactos, donde la curvatura determina el número
de pasos y la convexidad convierte cualquier punto estacionario en un
minimizador global. Un gradiente de minilote apunta en promedio en la dirección
correcta, pero contiene ruido, y ese ruido desplaza la pregunta central de la
optimización: ya no se trata solo de cuántos pasos necesita una ejecución, sino
de cuánto puede acercarse al minimizador. En esta sección examinamos qué cuesta
el ruido del gradiente y cómo superarlo.

<!--en:106f3fd0-->
Incluso la pérdida más sencilla posible pone de manifiesto este costo.
Consideremos $f(x) = \tfrac12 x^2$, cuyo minimizador es $0$, y supongamos que
añadimos ruido independiente de varianza unitaria a cada gradiente mientras
damos pasos constantes de tamaño $\eta = 0.1$. Con gradientes exactos, cada paso
reduciría $x$ en una décima parte y acercaría el iterado a $0$ tanto como
quisiéramos. Con gradientes ruidosos, el iterado nunca se detiene: la media de
los cuadrados converge a $0.1/1.9 \approx 0.053$, de modo que oscila a una
distancia aproximada de $0.23$ del minimizador sin importar cuántos pasos demos.
Tres cantidades determinan cuánto puede descender la pérdida: la magnitud del
ruido, el tamaño de paso y el número de pasos que podemos permitirnos.

<!--en:aad476a7-->
Comenzamos cuantificando el ruido de un gradiente de minilote. Sobre una función
objetivo cuadrática, calculamos luego dónde se estanca un tamaño de paso fijo y
cuántos pasos tarda en llegar hasta allí. A continuación mostramos cómo los
tamaños de paso decrecientes eliminan ese estancamiento y qué constante requiere
una programación $1/k$, antes de acotar el error que alcanza un paso constante
ajustado a un presupuesto fijo tanto en pérdidas convexas como no convexas. Por
último, mostramos cómo cancelar el ruido en un conjunto de entrenamiento finito
mediante un gradiente guardado como instantánea. Conviene tener presentes tres
ideas a lo largo de la sección: el mínimo debido al ruido es
proporcional al tamaño de paso, una programación $1/k$ necesita una constante
suficientemente grande para alcanzar su tasa y un presupuesto fijo de $K$ pasos
exige un tamaño de paso proporcional a $1/\sqrt{K}$. La última subsección, sobre
reducción de varianza, se puede omitir en una primera lectura.

<!--en:b8c3634a-->
## Gradientes de minilote

<!--en:3bf0eee5-->
### El costo de un gradiente completo

<!--en:3712bc78-->
Una función objetivo típica de entrenamiento promedia las pérdidas de $n$
ejemplos,

<!--en:ee182e18-->
donde $f_i$ es la pérdida en el ejemplo $i$ y $\mathbf{x} \in \mathbb{R}^d$
contiene los parámetros del modelo. Como su gradiente
$\nabla f = \tfrac1n \sum_i \nabla f_i$ también es un promedio, evaluarlo
recorre los $n$ ejemplos. Cuando $n = 10^9$, un solo paso de descenso de
gradiente exige una pasada completa sobre el conjunto de datos, y este método
suele necesitar miles de pasos. Incluso en el ejemplo a lo largo del
capítulo, $\tfrac12(x_1^2 + 1000\,x_2^2)$, cuyas curvaturas difieren en un
factor de $1000$, el paso fijo óptimo requiere alrededor de $7{,}000$
iteraciones para reducir el error un millón de veces
(:numref:`sec_mdl-gradient-based-optimization`). El **descenso de gradiente
estocástico** (en inglés, stochastic gradient descent, SGD) evita este costo al
sustituir el promedio completo por el promedio sobre un **minilote** aleatorio
$\mathcal{B}$ de $b$ índices,

<!--en:74d18f65-->
Ahora cada paso examina solo $b$ ejemplos en lugar de $n$: un minilote de
$b = 256$ entre $10^9$ ejemplos es aproximadamente cuatro millones de veces más
barato que una pasada completa. A lo largo de esta sección, $k$ indexa los pasos
del optimizador y el tamaño de paso $\eta_k$ puede variar con $k$. Para el
análisis, en cada paso extraemos un minilote nuevo cuyos $b$ índices son
independientes y uniformes en $\{1, \ldots, n\}$ (muestreo con reemplazo). Los
bucles de entrenamiento reales suelen barajar el conjunto de datos y muestrear
sin reemplazo, lo que multiplica la varianza del gradiente deducida más abajo
por $(n-b)/(n-1)$, un factor cercano a uno siempre que $b \ll n$
(:numref:`sec_sgd`).

<!--en:9a7d8915-->
### Ausencia de sesgo y ley $1/b$

<!--en:479aa5c1-->
¿Hasta qué punto es preciso un gradiente de minilote? Dos magnitudes resumen su calidad:
su media, que indica si apunta en promedio en la dirección correcta, y su
distancia cuadrática media respecto al gradiente verdadero, a la que llamamos su
*potencia de ruido*. Esa potencia de ruido depende de cuánto se dispersan los
gradientes de los ejemplos individuales alrededor de su media, lo cual mide su
matriz de covarianza.

<!--en:7cd31abb-->
**Proposición (los gradientes de minilote son insesgados con potencia de ruido
$\operatorname{tr}\boldsymbol{\Sigma}/b$).** *Fijemos $\mathbf{x}$ y sea*

<!--en:d2f03285-->
*la covarianza del gradiente de un único ejemplo extraído uniformemente. Si los
$b$ índices de $\mathcal{B}$ son independientes y uniformes en
$\{1, \ldots, n\}$, entonces*

<!--en:646b3c13-->
**Demostración.** Para un único índice uniforme $i$, se cumple que
$\mathbb{E}[\nabla f_i(\mathbf{x})] = \tfrac1n \sum_i \nabla f_i(\mathbf{x}) = \nabla f(\mathbf{x})$.
Por tanto, cada término del minilote tiene media $\nabla f(\mathbf{x})$, y
también su promedio. Como los $b$ índices son independientes y cada término
tiene covarianza $\boldsymbol{\Sigma}$, la covarianza de su suma es
$b\boldsymbol{\Sigma}$, y al dividir por $b$ la covarianza se escala por
$1/b^2$, lo que da $\boldsymbol{\Sigma}/b$. Por último, el valor esperado de la
norma al cuadrado de cualquier vector aleatorio de media cero es igual a la
traza de su matriz de covarianza. $\blacksquare$

<!--en:b8659d9e-->
Durante la optimización, $\mathbf{x}$ es el iterado actual $\mathbf{x}_k$ y el
minilote se extrae de forma independiente de los pasos anteriores, por lo que
ambas identidades se cumplen de forma condicional dado $\mathbf{x}_k$.
Observemos que la ausencia de sesgo depende del muestreo uniforme: si un
muestreador extrae el ejemplo $i$ con probabilidad $p_i$, cada gradiente debe
reponderarse por $1/(np_i)$ para que el estimador siga siendo insesgado.

<!--en:c887a8a8-->
Como la potencia de ruido decae como $1/b$, su amplitud cuadrática media decae
solo como $1/\sqrt{b}$: reducir diez veces el ruido del gradiente requiere cien
veces más ejemplos por paso. Mientras tanto, la señal del gradiente verdadero
tiene norma al cuadrado $\|\nabla f\|^2$ con independencia del tamaño del lote.
La señal y el ruido alcanzan la misma potencia en el tamaño del lote
$b_{\textrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f\|^2$, que
en el texto principal se denomina *escala del ruido del gradiente* (en inglés,
gradient-noise scale) (:numref:`sec_batch_size`); en el ejercicio
:exref:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl` se deduce su
versión ponderada por la curvatura.

<!--en:2f5eeac2-->
Para comprobar la magnitud de este ruido en datos concretos, planteamos un
pequeño problema de regresión logística que reutilizaremos en el experimento de
tamaño de paso más adelante. Consta de $n = 200$ ejemplos
$\mathbf{a}_i \in \mathbb{R}^5$ con características normales estándar, etiquetas
$y_i \in \{-1, +1\}$ generadas por un modelo logístico con pesos verdaderos
$(1, -2, 1.5, 0, 2)$ y la pérdida regularizada

<!--en:dc84b34d-->
La penalización cuadrática hace que $f$ sea fuertemente convexa con
$\mu \ge 0.1$. El gradiente del ejemplo $i$ es
$\nabla f_i(\mathbf{x}) = -y_i s_i \mathbf{a}_i + 0.1\,\mathbf{x}$, donde
$s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$ es la probabilidad que el
modelo asigna a la etiqueta incorrecta. La celda siguiente genera el conjunto de
datos y define la pérdida junto con una función auxiliar vectorizada que
devuelve los $n$ gradientes por ejemplo como las filas de una matriz de
$n \times d$.

<!--en:d50682b6-->
Como la proposición es exacta, la simulación sirve principalmente como
comprobación básica y para mostrar la escala real de
$\operatorname{tr}\boldsymbol{\Sigma}$ en este problema. A continuación
evaluamos $10{,}000$ minilotes aleatorios de cada tamaño en
$\mathbf{x} = \mathbf{0}$ y comparamos el error empírico con
$\operatorname{tr}\boldsymbol{\Sigma}/b$.

<!--en:a4f13276-->
La potencia de ruido de un solo ejemplo $\operatorname{tr}\boldsymbol{\Sigma}$
es de aproximadamente $1.1$, y en los cuatro tamaños de lote el error medido
coincide con $\operatorname{tr}\boldsymbol{\Sigma}/b$ salvo un pequeño
porcentaje de fluctuación muestral. Conocido el ruido de un solo paso, podemos
preguntarnos qué efecto produce a lo largo de toda una ejecución de
optimización.

<!--en:349f11f8-->
### El mínimo debido al ruido

<!--en:f875d0eb-->
¿El ruido del gradiente se promedia al cabo de muchos pasos o se acumula? En la
:numref:`sec_sgd` medimos la nube en la que se estabiliza SGD dentro de un valle
y dedujimos su radio. Aquí resolvemos toda la trayectoria en forma cerrada, lo
que además nos indica cuántos pasos se necesitan para alcanzar esa nube. El
caso más sencillo ya contiene todo el mecanismo: una sola coordenada de una
función cuadrática, $f(x) = \tfrac12 \lambda x^2$, con curvatura $\lambda > 0$ y
minimizador $0$. Modelamos el gradiente estocástico como el gradiente verdadero
$\lambda x_k$ más un ruido aleatorio $\xi_k$ de media cero dado $x_k$ y varianza
$\sigma^2$. Aquí $\sigma^2$ desempeña el papel de un elemento diagonal de
$\boldsymbol{\Sigma}/b$, de modo que toda magnitud proporcional a $\sigma^2$
escala como $1/b$. Un paso de SGD toma la forma

<!--en:2d999506-->
En cada paso, la parte determinista acerca el iterado al minimizador en el
factor $\rho$, igual que en el descenso de gradiente exacto, mientras que la
parte estocástica aplica un impulso aleatorio $-\eta\xi_k$. Para seguir la
magnitud del iterado, analizamos su segundo momento $e_k = \mathbb{E}[x_k^2]$.
Al elevar al cuadrado la actualización y tomar esperanzas, el término cruzado
$-2\rho\eta\,\mathbb{E}[x_k \xi_k]$ se anula porque $\xi_k$ tiene media cero
condicionada a $x_k$, lo que deja

<!--en:4ee61622-->
Cada paso contrae el segundo momento en $\rho^2$ e inyecta nueva potencia de
ruido $\eta^2\sigma^2$. Casi todos los resultados de esta sección se deducen de
esta única recursión. Una recurrencia lineal con término constante se resuelve
hallando su punto fijo $V$, donde $V = \rho^2 V + \eta^2\sigma^2$. Al restar
esa ecuación de punto fijo de la recursión, el residuo $e_k - V$ se reduce en
$\rho^2$ en cada paso, lo que da

<!--en:aea47cfe-->
con el **error mínimo debido al ruido**

<!--en:d78d590b-->
Ese mínimo crece linealmente con el tamaño de paso y la varianza del ruido, y
disminuye de forma inversamente proporcional a la curvatura. Ambas fórmulas
exigen $0 < \eta < 2/\lambda$, el mismo límite de estabilidad que el descenso de
gradiente exacto en una cuadrática; por encima de él, el segundo momento diverge
incluso sin ruido.

<!--en:96613c93-->
La trayectoria se divide con claridad en dos fases. El término transitorio
$\rho^{2k}(e_0 - V)$ decae geométricamente, igual que en el descenso de
gradiente determinista, mientras que el mínimo $V$ se debe por completo al
ruido. Lejos del minimizador, domina el término transitorio y SGD se comporta de
forma muy parecida al descenso de gradiente. Cerca del minimizador, la atracción
hacia el centro $\eta\lambda x$ se debilita mientras los impulsos aleatorios
mantienen la misma varianza $\eta^2\sigma^2$, hasta que ambos se equilibran en
$e = V$. A partir de ese punto el iterado nunca converge; en cambio, su
distribución se estabiliza en una **bola de ruido** estacionaria alrededor del
minimizador cuyo radio cuadrático medio, aproximadamente
$\sqrt{\eta\sigma^2/(2\lambda)}$, escala como $\sqrt{\eta}$. La
:numref:`fig_mdl-opt-sgd-noise-ball` ilustra ambas fases en un cuenco cuadrático
bidimensional.

<!--en:b7a105de-->
![Descenso de gradiente y SGD con paso fijo sobre $\tfrac12\|\mathbf{x}\|^2$ con $\eta=0.15$ y ruido del gradiente de desviación estándar $0.6$. La trayectoria de lote completo converge al minimizador, mientras que SGD desciende como el descenso de gradiente y luego fluctúa dentro de una bola de ruido. Los círculos discontinuos marcan la bola de ruido con este tamaño de paso y con la mitad; sus radios, trazados al triple de la distancia cuadrática media por coordenada $\sqrt{\eta\sigma^2/(2\lambda)}$ para encerrar la dispersión, difieren en un factor de $\sqrt{2}$.](../img/mdl-opt-sgd-noise-ball.svg)

<!--en:8766c256-->
En la práctica nos interesa la pérdida esperada más que la distancia al
cuadrado. Como $\mathbb{E} f(x_k) = \tfrac12 \lambda e_k$, la pérdida mínima
debida al ruido es

<!--en:cbc1ce30-->
Sorprendentemente, para pasos pequeños la curvatura $\lambda$ se cancela por
completo: una dirección más plana permite que el iterado se desvíe más lejos,
justo en el mismo factor en que su poca curvatura atenúa la pérdida.

<!--en:016b8601-->
En una cuadrática de dimensión $d$, las coordenadas a lo largo de los vectores
propios de la hessiana se desacoplan en $d$ copias independientes de esta
recursión escalar, cada una con su propio valor propio $\lambda_i$ y su varianza
del ruido $\sigma_i^2$. Por tanto, la pérdida mínima esperada total debida al
ruido es la suma $\sum_i \eta\sigma_i^2/(2(2 - \eta\lambda_i))$. Como los
$\sigma_i^2$ son los elementos diagonales de $\boldsymbol{\Sigma}/b$ en la base
de vectores propios, suman $\operatorname{tr}\boldsymbol{\Sigma}/b$. Siempre que
se cumpla $\eta\lambda_i \ll 1$ en todas las coordenadas, la pérdida mínima total se
simplifica a aproximadamente $\eta\operatorname{tr}\boldsymbol{\Sigma}/(4b)$,
que depende del tamaño de paso y del tamaño del lote solo a través de su
cociente $\eta/b$. En consecuencia, reducir a la mitad el tamaño de paso y
duplicar el tamaño del lote rebajan ese mínimo en el mismo factor: este es el
acoplamiento que sustenta las reglas de tasa de aprendizaje para lotes grandes
de la :numref:`sec_batch_size`.

<!--en:86ad2857-->
¿Con qué rapidez alcanza una ejecución ese mínimo? Tomemos
$\lambda = \sigma = 1$, como en el ejemplo inicial, donde $\eta = 0.1$ produjo
$V = 0.053$. Aumentar el paso a $\eta = 0.3$ eleva el error mínimo debido al
ruido a $V = 0.176$ (algo más del triple, con una pérdida mínima debida al ruido
de $0.088$). Partiendo de $x_0 = 3$ ($e_0 = 9$), el término transitorio
$e_k - V$ cae por debajo de una décima parte de $V$ tras $36$ pasos con
$\eta = 0.1$ ($\rho^2 = 0.81$), frente a solo $9$ pasos con $\eta = 0.3$
($\rho^2 = 0.49$). Reducir el tamaño de paso a un tercio reduce el mínimo a
aproximadamente un tercio, pero exige cuatro veces más pasos para alcanzarlo.
Cada método del resto de esta sección ofrece una forma distinta de gestionar
este compromiso entre velocidad y precisión.

<!--en:639cb270-->
Volvamos ahora al ejemplo a lo largo del capítulo
$\tfrac12(x_1^2 + 1000\,x_2^2)$ y modelemos el ruido directamente añadiendo en
cada paso ruido independiente de media cero y varianza $\sigma^2 = 1$ a cada
coordenada del gradiente $(x_1, 1000\,x_2)$. Las dos coordenadas obedecen la
recursión escalar con $\lambda_1 = 1$ y $\lambda_2 = 1000$. Fijemos
$\eta = 1/L = 10^{-3}$, la mitad del límite de estabilidad $2/1000$. La
coordenada rígida tiene $\rho_2 = 0$: un solo paso elimina por completo su
término transitorio y la deja en su error mínimo $V_2 = 10^{-3}/1000 = 10^{-6}$.
La coordenada lenta tiene $\rho_1 = 0.999$ y error mínimo
$V_1 = 10^{-3}/1.999 = 5.0 \times 10^{-4}$, y su término transitorio tarda
$\log 1000/(-2\log 0.999) \approx 3{,}450$ pasos en reducirse mil veces. La
pérdida mínima total debida al ruido es de $7.5 \times 10^{-4}$, repartida entre
$2.5 \times 10^{-4}$ de la coordenada lenta y $5 \times 10^{-4}$ de la rígida.
Resulta irónico: la coordenada rígida que el descenso de gradiente elimina en un
solo paso aporta dos tercios de la pérdida mínima debida al ruido, porque con
$\eta\lambda_2 = 1$ su pérdida mínima es $\eta\sigma^2/2$, el doble del valor
$\eta\sigma^2/4$ correspondiente a pasos pequeños. El mal condicionamiento frena
la dirección plana, mientras que el ruido eleva la pérdida en ambas.

<!--en:253c1ab5-->
Nuestra fórmula cerrada para ese mínimo es exacta solo en una cuadrática con
ruido aditivo. A continuación comprobamos si la ley de escala «mínimo
proporcional a $\eta$» sigue cumpliéndose en la pérdida logística no cuadrática
y vemos cómo los tamaños de paso decrecientes permiten superar ese límite.

<!--en:86123d71-->
## Decaimiento del tamaño de paso

<!--en:27d5de3d-->
### Las condiciones de Robbins-Monro

<!--en:f15c05a1-->
Dado que el error mínimo debido al ruido escala linealmente con $\eta$,
alcanzar de verdad el minimizador exige reducir el tamaño de paso hacia cero.
Sin embargo, si disminuye demasiado rápido, el iterado se detiene antes de
llegar a la meta: con gradientes de norma unitaria, la distancia total
recorrida no puede superar $\sum_k \eta_k$. Las condiciones clásicas de
:citet:`Robbins.Monro.1951` recogen ambos requisitos a la vez:

<!--en:4e2d00f5-->
La primera condición garantiza que el iterado pueda desplazarse todo lo lejos
que haga falta desde el punto inicial, mientras que la segunda mantiene finita
la varianza acumulada que inyecta el ruido, $\sigma^2 \sum_k \eta_k^2$. La
programación $\eta_k = c/k$ satisface ambas condiciones, en tanto que
$\eta_k = c/\sqrt{k}$ y un tamaño de paso constante solo satisfacen la primera.
Junto con gradientes insesgados cuya varianza crezca como máximo de forma
cuadrática con la distancia al minimizador, estas dos condiciones garantizan
que SGD converja al minimizador de cualquier pérdida fuertemente convexa
:cite:`Robbins.Monro.1951,Bottou.Curtis.Nocedal.2018`.

<!--en:204d3a0c-->
En nuestra función cuadrática escalar, la convergencia en media cuadrática en
realidad requiere menos. Al desenrollar la recurrencia se observa que
$e_k \to 0$ siempre que $\eta_k \to 0$ y $\sum_k \eta_k = \infty$ (con
$\eta_k < 2/\lambda$); en particular, $\eta_k = c/\sqrt{k}$ produce
$e_k \approx c\sigma^2/(2\lambda\sqrt{k})$, que sigue el error mínimo
instantáneo del paso actual. La condición más fuerte de sumabilidad cuadrática
es la que exige el teorema general para garantizar la convergencia a lo largo
de casi toda trayectoria muestral individual.

<!--en:6d72e248-->
Quedan dos preguntas pendientes para una función objetivo no cuadrática:
¿sigue escalando linealmente con $\eta$ la pérdida mínima debida al ruido y
logra una programación decreciente descender por debajo de ella? Para
comprobarlo en el problema de regresión logística, primero calculamos el óptimo
de referencia $f^\star$ mediante $4{,}000$ pasos de gradiente completo y luego
definimos un bucle de SGD con minilotes que registra la brecha de suboptimidad
$f(\mathbf{x}_k) - f^\star$ en cada paso.

<!--en:4bd8e5d1-->
Si el modelo cuadrático sirve de guía fiable, reducir a la mitad un tamaño de
paso fijo debería reducir a la mitad la brecha en la que se estanca SGD.
Ejecutamos $4{,}000$ pasos con $b = 8$ usando pasos constantes $\eta = 0.8$ y
$\eta = 0.4$, junto con la programación decreciente
$\eta_k = 80/(k + 100) = 0.8/(1 + k/100)$, que comienza en $0.8$. La celda
imprime la brecha media durante los últimos $1{,}000$ pasos de cada ejecución,
muestra los cocientes entre ellas y representa medias móviles de $100$ pasos en
ejes log-log.

<!--en:b78def87-->
Ambas ejecuciones con tamaño de paso fijo se estancan. Con $\eta = 0.8$, la
brecha media en los últimos $1{,}000$ pasos se estabiliza entre $1$ y
$2 \times 10^{-2}$, y reducir a la mitad el tamaño de paso la rebaja
aproximadamente a la mitad: en ejecuciones repetidas, el cociente oscila entre
unos $1.7$ y $2.8$, centrado en el factor de $2$ que predice el modelo
cuadrático pese a que la pérdida logística no es cuadrática. Por su parte, la
programación decreciente termina entre unas $20$ y $90$ veces por debajo de la
pérdida mínima correspondiente a $\eta = 0.8$, y su curva en la gráfica log-log
sigue descendiendo a pesar de las fluctuaciones de los minilotes. Sus pasos
grandes al comienzo recorren con rapidez la distancia hasta el minimizador,
mientras que sus pasos pequeños al final encogen la bola de ruido.

<!--en:ae41e77f-->
### La constante en una programación $1/k$

<!--en:2063355a-->
La programación $\eta_k = c/(k + k_0)$ satisface ambas condiciones de
Robbins-Monro para todo $c > 0$, donde el desplazamiento $k_0$ mantiene los
pasos iniciales bien por debajo del límite de estabilidad. ¿Alcanza cualquier
elección de $c$ una tasa de $O(1/k)$? La cuadrática escalar con curvatura
$\lambda = \mu$ ofrece una respuesta exacta. Si escribimos $t = k + k_0$, la
recurrencia del segundo momento se convierte en

<!--en:13054f88-->
Aquí la contracción se debilita como $1/t$, mientras que la potencia del ruido
inyectado disminuye como $1/t^2$. Qué efecto domine depende de manera crítica
de $c$: si $c$ es demasiado pequeño, el tamaño de paso se encoge más rápido de
lo que el iterado puede contraerse hacia el minimizador, de modo que la propia
programación se convierte en el cuello de botella en lugar del ruido.

<!--en:3f79e238-->
**Proposición (la constante de una programación $1/k$).** *En el modelo escalar
con curvatura $\mu$ y tamaños de paso $\eta_k = c/(k + k_0)$, si $2c\mu > 1$,
entonces $k\, e_k \to A$, donde*

<!--en:657a49ca-->
*Si $2c\mu < 1$, entonces $e_k$ decae como $k^{-2c\mu}$, estrictamente más
despacio que $1/k$, y en la frontera $2c\mu = 1$ decae como $\log k / k$. Para
todo $c > 0$, se cumple que $e_k \to 0$.*

<!--en:3bf90d9d-->
Omitimos aquí la demostración completa; deducimos la constante $A$ igualando
los términos dominantes y esbozamos de manera informal los otros dos regímenes.
El ejercicio :exref:`ex_mdl-gradient-based-optimization-one-over-k-constant`
ofrece una demostración completa por inducción por encima del umbral y mediante
el despliegue de la recurrencia por debajo de él.

<!--en:9ad4b89a-->
**Deducción de la constante.** Probemos la forma asintótica $e_k \approx A/t$.
El lado izquierdo de la recurrencia es $A/(t+1) \approx A/t - A/t^2$. En el
lado derecho, al desarrollar $(1 - c\mu/t)^2 \approx 1 - 2c\mu/t$ obtenemos
$A/t - 2c\mu A/t^2 + c^2\sigma^2/t^2$ salvo términos de orden $t^{-3}$. Los
términos en $1/t$ coinciden automáticamente, e igualar los coeficientes de
$1/t^2$ da $-A = -2c\mu A + c^2\sigma^2$, es decir,
$A(2c\mu - 1) = c^2\sigma^2$. Observemos el término sutil del lado izquierdo:
avanzar de $t$ a $t+1$ aporta $-A/t^2$, que es del mismo orden que el término de
contracción y origina el umbral $2c\mu > 1$. Ignorar ese desplazamiento
predeciría erróneamente $A = c\sigma^2/(2\mu)$ para todo $c > 0$.

<!--en:b3e3f3b7-->
**Por debajo del umbral (de manera informal).** Cuando $2c\mu < 1$, la
contracción acumulada fija el ritmo de decaimiento tanto del error inicial como
del ruido temprano. Como $\log(1 - u) \approx -u$ y
$\sum_{j \le t} 1/j \approx \log t$, el producto de contracciones se comporta
como $\prod_{j}(1 - c\mu/(j + k_0))^2 \approx (k_0/t)^{2c\mu}$, que decae más
despacio que $1/t$. En la frontera $2c\mu = 1$, el ruido inyectado en el paso
$j$ sobrevive en el paso $t$ con un peso aproximado de $c^2\sigma^2/(jt)$, y al
sumar sobre $j$ aparece el factor adicional $\log k$.

<!--en:945084b5-->
Para ver esta sensibilidad en números, tomemos $\mu = \sigma = 1$. Fijar
$c = 1$ da $A = 1$, e iterar la recurrencia desde $e_0 = 1$ con $k_0 = 10$
produce $k\, e_k = 1.0001$ en $k = 10^6$. Duplicar el valor a $c = 2$ eleva la
constante solo de forma moderada, hasta $A = 4/3$. Caer por debajo del umbral
resulta mucho más perjudicial: $c = 0.25$ arroja una pendiente log-log de
$-0.50$ entre $k = 10^5$ y $10^6$, y $c = 0.1$ produce una pendiente de apenas
$-0.20$. Minimizar $A$ respecto a $c$ conduce a la constante óptima
$c = 1/\mu$, donde $A = \sigma^2/\mu^2$ y $e_k \approx \sigma^2/(\mu^2 k)$.
Sorprendentemente, promediar los iterados de una ejecución con paso constante
alcanza exactamente la misma constante óptima sin reducir nunca el tamaño de
paso (ejercicio :exref:`ex_mdl-stochastic-gradient-methods-iterate-averaging`).
El umbral abrupto en $c = 1/(2\mu)$ vuelve frágiles en la práctica las
programaciones $1/k$: la curvatura mínima $\mu$ rara vez se conoce, y
subestimar $c$ sacrifica la propia tasa de convergencia. Esta fragilidad es una
de las principales razones por las que las programaciones de la tasa de
aprendizaje usadas en la práctica decaen más despacio que $1/k$.

<!--en:8887ac2d-->
En el ejemplo a lo largo del capítulo $\tfrac12(x_1^2 + 1000\,x_2^2)$, el
desplazamiento $k_0$ plantea una segunda dificultad. La estabilidad en el
primer paso exige $c/k_0 < 2/L$, es decir, $k_0 > cL/2$. Elegir la constante
óptima $c = 1/\mu = 1$ para la coordenada lenta obliga por tanto a tomar
$k_0 > 500$. Con $k_0 = 1000$ y $\mathbf{x}_0 = (1, 1)$, el transitorio de la
coordenada lenta conserva todavía una fracción
$(k_0/(k + k_0))^2 \approx 0.008$ de su error inicial tras $k = 10^4$ pasos, lo
que deja la pérdida esperada en $4.2 \times 10^{-3}$, más de cinco veces peor
que la pérdida mínima de $7.5 \times 10^{-4}$ con tamaño de paso constante. Los
pasos iniciales pequeños que impone la coordenada rígida frenan el avance de la
coordenada lenta, y el número de condición reaparece dentro de $k_0$.

<!--en:e50c62a9-->
### Formas de programación bajo la recurrencia exacta

<!--en:03db2ab2-->
El entrenamiento moderno rara vez emplea decaimiento $1/k$; en su lugar, se
prefieren el decaimiento cosenoidal y la programación de
calentamiento-estable-decaimiento, que la :numref:`sec_scheduler` compara en
redes neuronales. Aunque ningún teorema general establece una ordenación entre
esas programaciones en redes profundas, el modelo cuadrático permite calcular
con exactitud la pérdida esperada de *cualquier* programación, sin muestreo ni
ruido aleatorio. Como la deducción anterior de la recurrencia del segundo
momento se mantiene paso a paso incluso cuando $\eta_k$ varía, basta escribir

<!--en:83ba5d3f-->
Iterar esta actualización calcula la curva exacta de pérdida esperada a lo
largo de un presupuesto de $K$ pasos en $K$ multiplicaciones. Comparamos cuatro
formas sobre el mismo presupuesto $K$, ilustradas en la
:numref:`fig_mdl-opt-schedule-zoo`: un paso constante $\eta_0$; la programación
$1/k$ dada por $c/(k + k_0)$ con $c = \eta_0 k_0$ para que también parta de
$\eta_0$; el **decaimiento cosenoidal** :cite:`Loshchilov.Hutter.2016`; y la
programación de **calentamiento-estable-decaimiento** (en inglés,
warmup-stable-decay, WSD) :cite:`Hu.Tu.Han.ea.2024`, que mantiene $\eta_0$
constante durante el primer $80\%$ del presupuesto y después decae linealmente
hasta cero:

<!--en:f4b96de3-->
Tanto el decaimiento cosenoidal como WSD empiezan en $\eta_0$ y terminan en
cero, pero el cosenoidal decae de forma continua durante toda la ejecución,
mientras que WSD aplaza todo el decaimiento hasta el último quinto. Omitimos la
breve rampa inicial de calentamiento (en inglés, warmup; analizada en la
:numref:`subsec_mdl-schedules-warmup`) porque el modelo cuadrático ya es
estable en $\eta_0$ desde el paso cero. WSD resulta popular en el
preentrenamiento a gran escala por un motivo operativo: cualquier checkpoint de
su meseta constante puede llevarse a decaimiento hasta el horizonte que se
elija, de modo que no hace falta comprometer de antemano el presupuesto total.
El modelo cuadrático evalúa la pérdida esperada final, no esa flexibilidad.

<!--en:f6b32a42-->
![Formas de programación a lo largo de un presupuesto $K$: constante, decaimiento $1/k$ (etiquetado como $c/k$), cosenoidal y calentamiento-estable-decaimiento (WSD), cada una precedida de un breve calentamiento lineal omitido en el cálculo siguiente. La figura muestra las secuencias de tamaños de paso; la pérdida esperada que produce cada una en el modelo cuadrático se calcula a continuación.](../img/mdl-opt-schedule-zoo.svg)

<!--en:0f81b771-->
¿Cuál de estas cuatro programaciones alcanza la pérdida final más baja? Conviene
aventurar una predicción antes de hacer los cálculos. La celda siguiente itera
la recurrencia exacta con $\lambda = \sigma = 1$, $K = 2000$, $\eta_0 = 0.3$,
$x_0 = 3$ y $k_0 = 50$ para la programación $1/k$, imprime la pérdida esperada
al $80\%$ del presupuesto y al final, y representa $\mathbb{E} f(x_k)$.

<!--en:bdf5ba8a-->
Como la recurrencia es determinista, los números son idénticos en cada
ejecución. El paso constante se sitúa a menos de una décima parte de su pérdida
mínima debida al ruido, $0.0882$, en el paso $9$ y permanece allí. WSD *es* la
ejecución de paso constante hasta que comienza su fase de decaimiento, por lo
que al $80\%$ del presupuesto se encuentra exactamente en ese mismo mínimo; sus
$400$ pasos finales reducen entonces la pérdida en un factor de $14.4$, hasta
$6.1 \times 10^{-3}$, lo que explica toda su ganancia. El decaimiento
cosenoidal y el decaimiento $1/k$ terminan muy cerca, en $1.7 \times 10^{-3}$ y
$1.9 \times 10^{-3}$, aproximadamente entre tres y cuatro veces por debajo de
WSD.

<!--en:774ed9a5-->
El valor final de la programación $1/k$ concuerda estrechamente con nuestra
proposición: aquí $c = 0.3 \cdot 50 = 15$, lo que da $A = 225/29 \approx 7.8$ y
$\mathbb{E} f(x_K) \approx \tfrac12 A/(K + k_0) = 1.9 \times 10^{-3}$. Conviene
recordar que esta ordenación es exacta para estos parámetros cuadráticos y no
tiene por qué trasladarse directamente a las redes neuronales. En la propia
cuadrática, mantener una meseta constante no mejora la pérdida final: alargar
la fase de decaimiento de WSD reduce la pérdida final de manera monótona y
alcanza $2.7 \times 10^{-3}$ con un decaimiento lineal a lo largo de toda la
ejecución.

<!--en:70947fb4-->
## Tasas para un presupuesto fijo

<!--en:0b9296e6-->
Una programación decreciente está diseñada para una ejecución indefinida. En la práctica, sin embargo, solemos conocer de antemano el presupuesto de cómputo $K$, lo que replantea la pregunta: ¿qué tamaño de paso constante debemos elegir para $K$ pasos y qué exactitud garantiza? Sin convexidad fuerte, no existe un factor de contracción geométrica ni una pérdida mínima exacta debida al ruido, por lo que demostramos cotas superiores en lugar de trayectorias exactas. Las dos cotas que siguen comparten la misma estructura de dos términos: un término transitorio que disminuye como $1/(\eta K)$ más un término de ruido que crece como $\eta$. Al equilibrar ambos términos se obtiene $\eta \propto 1/\sqrt{K}$, como muestra la :numref:`fig_mdl-opt-budget-tradeoff`.

<!--en:c3535668-->
![Cota de dos términos $D^2/(2\eta K)+\eta G^2/2$ de la :eqref:`eq_mdl-opt-convex-averaged` representada en función del tamaño de paso $\eta$ para $D=G=1$ y dos presupuestos. El término transitorio disminuye con $\eta$ mientras que la pérdida mínima debida al ruido aumenta con él; su suma alcanza el mínimo $DG/\sqrt{K}$ en $\eta^\star=D/(G\sqrt{K})$, de modo que un presupuesto $100\times$ mayor reduce tanto el paso óptimo como la cota en un factor de $10\times$.](../img/mdl-opt-budget-tradeoff.svg)

<!--en:fb89b6ef-->
### Iterados promediados en pérdidas convexas

<!--en:2242c28f-->
Nuestra primera cota no requiere nada más allá de la convexidad, aplicada mediante la desigualdad del subgradiente de la :numref:`sec_mdl-convexity`: $f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{s}^\top(\mathbf{y} - \mathbf{x})$ para todo $\mathbf{y}$ y todo subgradiente $\mathbf{s} \in \partial f(\mathbf{x})$ (que se reduce a $\nabla f(\mathbf{x})$ allí donde $f$ es diferenciable).

<!--en:f2105440-->
**Proposición (SGD en una pérdida convexa, iterado promediado).** *Sea $f$ una función convexa con un minimizador $\mathbf{x}^\star$ y valor óptimo $f^\star = f(\mathbf{x}^\star)$. Si se ejecuta $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$ desde un punto inicial que cumple $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$, donde cada gradiente estocástico satisface $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] \in \partial f(\mathbf{x}_k)$ y $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$, entonces el iterado promediado $\bar{\mathbf{x}}_K = \frac1K \sum_{k=0}^{K-1} \mathbf{x}_k$ satisface*

<!--en:eb25d4cd-->
*y al elegir $\eta = D/(G\sqrt{K})$ se obtiene $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le DG/\sqrt{K}$.*

<!--en:d5458c98-->
**Demostración.** Seguimos la distancia al cuadrado hasta el minimizador. Al desarrollar una actualización obtenemos

<!--en:9145b8b2-->
Tomamos ahora la esperanza condicional dado $\mathbf{x}_k$. Si escribimos $\mathbf{s}_k = \mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k]$, el término cruzado se convierte en $-2\eta\, \mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star)$. Por la desigualdad del subgradiente en $\mathbf{y} = \mathbf{x}^\star$, se tiene que $\mathbf{s}_k^\top(\mathbf{x}_k - \mathbf{x}^\star) \ge f(\mathbf{x}_k) - f^\star$. Todo el argumento descansa en este paso: siempre que la brecha de pérdida sea grande, el gradiente se alinea con el desplazamiento respecto a $\mathbf{x}^\star$ y acerca el iterado al minimizador. Al acotar el último término por $\eta^2 G^2$, tomar la esperanza total y definir $r_k = \mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$, obtenemos

<!--en:8ce85456-->
Al sumar sobre $k = 0, \ldots, K-1$, las distancias forman una suma telescópica y, como $r_0 - r_K \le r_0 \le D^2$, resulta $2\eta \sum_{k<K} \mathbb{E}[f(\mathbf{x}_k) - f^\star] \le D^2 + K\eta^2 G^2$. Al dividir entre $2\eta K$ y aplicar la desigualdad de Jensen a la función convexa $f$, $f(\bar{\mathbf{x}}_K) \le \frac1K \sum_{k<K} f(\mathbf{x}_k)$, se obtiene la :eqref:`eq_mdl-opt-convex-averaged`. Ambos términos coinciden en $\eta = D/(G\sqrt{K})$, donde cada uno vale $DG/(2\sqrt{K})$. $\blacksquare$

<!--en:fb34963d-->
El significado de los dos términos es transparente: $D^2/(2\eta K)$ es el costo transitorio de recorrer una distancia $D$ en $K$ pasos de tamaño $\eta$, mientras que $\eta G^2/2$ es la pérdida mínima debida al ruido inyectada en cada paso. Cabe destacar que la demostración no exige ninguna suavidad, por lo que la cota vale incluso para pérdidas no suaves con vértices, como la pérdida de bisagra (en inglés, hinge loss). Multiplicar el presupuesto por $100$ reduce tanto el tamaño de paso óptimo como el error garantizado en un factor de $10$. Esta tasa de $O(1/\sqrt{K})$ es inmejorable en el peor caso: sobre la clase de problemas de la proposición, ningún algoritmo que solo observe gradientes estocásticos insesgados con $\mathbb{E}\|\mathbf{g}\|^2 \le G^2$ puede garantizar una cota mejor que un múltiplo constante de $DG/\sqrt{K}$ :cite:`Nemirovski.Yudin.1983`.

<!--en:3cdda828-->
Añadir convexidad fuerte cambia drásticamente el escalado. En nuestra función cuadrática escalar, el paso constante óptimo para un presupuesto $K$ alcanza $e_K = \Theta(\log K / K)$, porque la convexidad fuerte reduce el término transitorio de forma geométrica como $\rho^{2K}$ en lugar de algebraica como $1/(\eta K)$.

<!--en:77f44c7c-->
Conviene señalar dos salvedades. En primer lugar, la proposición acota el iterado *promediado* $\bar{\mathbf{x}}_K$; el iterado final obedece una cota más débil y, para el iterado final con un presupuesto conocido, la programación óptima en el peor caso decae linealmente hasta cero :cite:`Defazio.Cutkosky.Mehta.ea.2023`. En segundo lugar, el supuesto $\mathbb{E}\|\mathbf{g}_k\|^2 \le G^2$ excluye pérdidas de gradiente no acotado, como una función cuadrática en todo $\mathbb{R}^d$, aunque se cumple para pérdidas Lipschitz con características acotadas (como la regresión logística sin regularizar) o siempre que los iterados permanezcan dentro de un conjunto acotado. Al tratarse de una cota del peor caso, también puede resultar conservadora en problemas benignos: en nuestra tarea de regresión logística restringida a una bola, sobrestima la brecha real en aproximadamente un orden de magnitud.

<!--en:08ae0cc9-->
### Iterados aleatorios en pérdidas no convexas

<!--en:3e6e76c0-->
Las redes neuronales nos enfrentan a pérdidas no convexas *y* gradientes ruidosos a la vez, mientras que los resultados vistos hasta ahora abordaban una dificultad por separado. Para una función $f$ cuyo gradiente es $L$-Lipschitz (una función $L$-suave), la superficie de la función de pérdida queda en todo punto por debajo de una parábola tangente de curvatura $L$:

<!--en:509f5529-->
Con gradientes exactos y $\eta = 1/L$, esta cota superior cuadrática produce $\min_{k<K}\|\nabla f(\mathbf{x}_k)\|^2 \le 2L\Delta/K$ sin ningún supuesto de convexidad, donde $f^\star$ es una cota inferior de $f$ y $\Delta = f(\mathbf{x}_0) - f^\star$ (:numref:`sec_mdl-gradient-based-optimization`). Con gradientes ruidosos en una función cuadrática, un tamaño de paso constante se estanca en una pérdida mínima debida al ruido. El teorema de :citet:`Ghadimi.Lan.2013` combina ambos ingredientes. Modelamos cada paso de SGD como $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{g}_k$, donde el gradiente estocástico satisface

<!--en:21b82625-->
En otras palabras, el gradiente estocástico es insesgado y su potencia de ruido está acotada uniformemente por $\sigma^2$. Por la :eqref:`eq_mdl-opt-variance`, un gradiente de minilote cumple ambos supuestos con $\sigma^2 = \sup_{\mathbf{x}} \operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x})/b$, siempre que ese supremo sea finito. Lo es para el modelo acotado con $\tanh$ que veremos a continuación, pero es infinito para mínimos cuadrados en todo $\mathbb{R}^d$, donde el ruido del gradiente crece con la distancia al minimizador.

<!--en:05131c66-->
**Proposición (SGD encuentra puntos estacionarios aproximados).** *Sea $f$ una función $L$-suave acotada inferiormente por $f^\star$, y sea $\Delta = f(\mathbf{x}_0) - f^\star$. Si se ejecuta SGD con gradientes estocásticos que satisfacen la :eqref:`eq_mdl-opt-sgd-oracle` y un tamaño de paso constante $\eta \le 1/L$, entonces*

<!--en:987691d9-->
*y elegir $\eta = \min\bigl(1/L,\ \sqrt{2\Delta/(L\sigma^2 K)}\bigr)$ garantiza que, para un índice $R$ extraído uniformemente de $\{0, \ldots, K-1\}$ con independencia de la ejecución,*

<!--en:1c68af5a-->
**Demostración.** Aplicamos la cota superior de $L$-suavidad al paso real $\mathbf{y} - \mathbf{x} = -\eta\, \mathbf{g}_k$:

<!--en:1835e6e4-->
Al tomar la esperanza condicional dado $\mathbf{x}_k$ se logran dos cosas a la vez: la ausencia de sesgo convierte el término central en $-\eta\,\|\nabla f(\mathbf{x}_k)\|^2$, y la descomposición de la varianza divide el término cuadrático en señal más ruido, $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] = \|\nabla f(\mathbf{x}_k)\|^2 + \mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$. Al agrupar los términos obtenemos

<!--en:e9dbe493-->
Este es el lema de descenso estándar con una penalización adicional de varianza $\tfrac12 L\eta^2\sigma^2$ por paso. Siempre que $\eta \le 1/L$, se cumple $1 - \tfrac{L\eta}{2} \ge \tfrac12$. Al tomar la esperanza total y sumar sobre $k = 0, \ldots, K-1$, las pérdidas forman una suma telescópica con $\mathbb{E}[f(\mathbf{x}_K)] - f(\mathbf{x}_0) \ge -\Delta$; dividir ambos lados entre $\eta K/2$ conduce a la :eqref:`eq_mdl-opt-ghadimi-lan`. El lado izquierdo es precisamente $\mathbb{E}[\|\nabla f(\mathbf{x}_R)\|^2]$ para un índice aleatorio uniforme $R$. Por último, para el tamaño de paso equilibrado hay dos casos. Si $\sqrt{2\Delta/(L\sigma^2 K)} \le 1/L$, los dos términos de la :eqref:`eq_mdl-opt-ghadimi-lan` son iguales y cada uno vale $\sigma\sqrt{2L\Delta/K}$. En caso contrario, $\eta = 1/L$ y $\sigma^2 < 2L\Delta/K$, de modo que la cota es $2L\Delta/K + \sigma^2 \le 2L\Delta/K + \sigma\sqrt{2L\Delta/K}$. Ambos casos quedan acotados por la :eqref:`eq_mdl-opt-ghadimi-lan-balanced`. $\blacksquare$

<!--en:29cba9ab-->
Cuando $\sigma = 0$, el segundo término desaparece y recuperamos la tasa determinista $2L\Delta/K$. Cuando hay ruido y el presupuesto es suficientemente grande como para que $K > 2L\Delta/\sigma^2$ (de modo que $\eta < 1/L$), domina el término de ruido y decae solo como $K^{-1/2}$. Con $L = \Delta = \sigma = 1$ y $K = 10^4$, por ejemplo, el paso equilibrado es $\eta \approx 0.014$ y la cota queda en $2 \times 10^{-4} + 0.028$: el término de ruido es $140$ veces mayor que el determinista. Además, esta cota controla la norma del gradiente *al cuadrado*: multiplicar el presupuesto por $100$ reduce $\mathbb{E}\|\nabla f\|^2$ en un factor de $10$, lo que implica que reducir la propia norma del gradiente en un factor de $10$ exige $10^4$ veces más pasos. Si el estimador del gradiente es sesgado, en la demostración sobrevive un producto interno adicional que añade un mínimo constante que nunca desaparece con $K$ (ejercicio :exref:`ex_mdl-stochastic-gradient-methods-biased-estimators`).

<!--en:a36a82af-->
¿Por qué devuelve el teorema un iterado *aleatorio* $\mathbf{x}_R$ en lugar del mejor? Con gradientes exactos, observamos $\|\nabla f(\mathbf{x}_k)\|$ en cada paso y basta con elegir el iterado con el gradiente más pequeño. Con gradientes estocásticos, el algoritmo desconoce la norma del gradiente real; elegir un índice $R$ de forma uniforme al azar es una regla implementable, y el promedio temporal de la :eqref:`eq_mdl-opt-ghadimi-lan` coincide exactamente con el valor esperado de su norma del gradiente al cuadrado.

<!--en:0bbf68e5-->
En comparación con el caso convexo, cambian dos cosas: acotamos la norma del gradiente al cuadrado en lugar de la brecha de pérdida, y evaluamos en un iterado aleatorio en lugar de en el promedio. Sin convexidad, un gradiente pequeño es todo lo que un método de primer orden puede certificar, ya que un punto estacionario no tiene por qué ser un minimizador global. Al igual que la cota convexa, esta tasa de $K^{-1/2}$ es óptima en el peor caso para cualquier método que solo tenga acceso a gradientes estocásticos que satisfagan la :eqref:`eq_mdl-opt-sgd-oracle` :cite:`Arjevani.Carmon.Duchi.ea.2023`.

<!--en:54e7bbe8-->
### La tasa en una sola neurona $\tanh$

<!--en:26448d82-->
Como la proposición es una cota superior, un experimento no puede demostrar que la tasa sea ajustada; solo puede comprobar cómo se comportan las ejecuciones reales respecto al techo $K^{-1/2}$. A continuación, medimos tanto la magnitud del iterado aleatorio como la del mejor iterado en un pequeño problema no convexo: ajustar una sola neurona $\tanh$ por mínimos cuadrados a $n = 64$ ejemplos ruidosos en cinco dimensiones:

<!--en:24085b56-->
Cada componente es suave y acotada, pero ninguna es convexa porque $\tanh$ se satura en mesetas planas para argumentos grandes. La celda siguiente genera los datos y define una función auxiliar vectorizada que calcula el gradiente completo exacto para un lote de vectores de parámetros, uno por cada fila de `X`.

<!--en:83c756c9-->
Ejecutamos SGD de un solo ejemplo para presupuestos $K \in \{125, 500, 2000, 8000\}$ con el escalado del teorema $\eta = 0.5/\sqrt{K}$, en $20$ ejecuciones independientes en paralelo correspondientes a las filas de `X`. Para cada presupuesto, la celda registra tanto la media de $\|\nabla f(\mathbf{x}_k)\|^2$ a lo largo de la ejecución (la métrica del iterado aleatorio) como su mínimo (el mejor iterado), imprime sus pendientes en escala log-log respecto a $K$ y representa la curva del iterado aleatorio junto a una pendiente de referencia de $-1/2$.

<!--en:c2182db9-->
Con un aumento de $64$ veces en el presupuesto, la métrica del iterado aleatorio desciende aproximadamente en un factor de $12$ (por lo general entre $9$ y $16$ según la ejecución), lo que corresponde a una pendiente log-log cercana a $-0.6$. Esto es ligeramente más pronunciado que la cota superior de $-1/2$ del teorema, como era de esperar. El mejor iterado cae mucho más rápido (con una pendiente en torno a $-1$ o más pronunciada), pero, como señalamos antes, un algoritmo que solo observa gradientes ruidosos no tiene forma de identificarlo.

<!--en:57adbd24-->
## Reducción de varianza

<!--en:50a04b06-->
### Variables de control

<!--en:44a8c81e-->
Reducir gradualmente el tamaño de paso elimina el error mínimo debido al ruido al disminuir $\eta$, pero solo a costa de ralentizar el avance a una tasa algebraica. Cuando la función objetivo es una suma *finita* sobre $n$ ejemplos, existe una segunda opción: eliminar el propio ruido del gradiente. En el minimizador $\mathbf{x}^\star$, el gradiente completo se anula, pero los gradientes individuales de cada ejemplo $\nabla f_i(\mathbf{x}^\star)$ por lo general no lo hacen; esos gradientes de las componentes distintos de cero constituyen el ruido que un tamaño de paso constante sigue inyectando.

<!--en:4502628c-->
Un régimen importante no necesita remedio alguno. Si un modelo interpola el conjunto de entrenamiento (es decir, ajusta cada ejemplo con pérdida cero), entonces todo $\nabla f_i(\mathbf{x}^\star)$ se anula en el minimizador, y el SGD con tamaño de paso constante sobre un objetivo fuertemente convexo converge linealmente sin error mínimo debido al ruido (ejercicio :exref:`ex_mdl-stochastic-gradient-methods-interpolation`). Las redes neuronales grandes suelen interpolar sus conjuntos de entrenamiento, lo que ayuda a explicar por qué el SGD con tamaño de paso constante rinde mucho mejor en ellas de lo que predice el error mínimo debido al ruido aditivo.

<!--en:ed1bdd42-->
Cuando los gradientes de las componentes no se anulan en $\mathbf{x}^\star$, debemos cancelar su varianza directamente. Un truco estándar de Monte Carlo logra esto: al estimador ruidoso $\nabla f_i(\mathbf{x})$ le restamos una variable aleatoria correlacionada cuya media exacta conocemos, y luego volvemos a sumar esa media. Una corrección de este tipo se denomina **variable de control** (en inglés, control variate); volveremos a encontrarla en el nivel de referencia de los gradientes de política (:numref:`sec_baselines`). En una suma finita, una variable de control natural es el gradiente $\nabla f_i(\tilde{\mathbf{x}})$ del mismo ejemplo evaluado en una instantánea guardada $\tilde{\mathbf{x}}$, cuyo promedio sobre todos los $i$ es el gradiente completo $\nabla f(\tilde{\mathbf{x}})$, calculado una vez por pasada sobre el conjunto de datos. Esto produce el estimador **SVRG** (gradiente estocástico con reducción de varianza; en inglés, stochastic variance-reduced gradient) :cite:`Johnson.Zhang.2013`,

<!--en:006d52a0-->
En palabras, SVRG parte del gradiente completo exacto en la instantánea y lo ajusta según cuánto haya cambiado el gradiente de un solo ejemplo entre $\tilde{\mathbf{x}}$ y $\mathbf{x}$. Para un índice $i$ extraído de manera uniforme, el estimador sigue siendo insesgado,

<!--en:f2883d79-->
mientras que su varianza tiende a cero conforme convergen el iterado y la instantánea.

<!--en:5381b9e7-->
**Proposición (la varianza de SVRG está acotada por la distancia a la instantánea).**
*Si cada componente $f_i$ tiene un gradiente $L_i$-Lipschitz y $L_{\max} = \max_i L_i$, entonces para un índice $i$ extraído de manera uniforme,*

<!--en:5a05afbe-->
**Demostración.** El lado izquierdo es la varianza del vector aleatorio $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}})$, cuya media es $\nabla f(\mathbf{x}) - \nabla f(\tilde{\mathbf{x}})$. Como la varianza de cualquier vector aleatorio es a lo sumo su segundo momento, la primera desigualdad se sigue de inmediato. Al aplicar la cota $L_i$-Lipschitz a cada término del segundo momento se obtiene la segunda desigualdad. $\blacksquare$

<!--en:7fa77dc6-->
Como la potencia del ruido está acotada por un múltiplo de $\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, se anula automáticamente a medida que tanto $\mathbf{x}$ como $\tilde{\mathbf{x}}$ se acercan a $\mathbf{x}^\star$, y elimina así el error mínimo debido al ruido incluso con un tamaño de paso constante. Intuitivamente, evaluar el mismo ejemplo en dos puntos cercanos produce gradientes que comparten un ruido casi idéntico; al tomar su diferencia se cancela ese ruido compartido mientras se conserva el pequeño cambio genuino del gradiente.

<!--en:3214065c-->
### SVRG y SAGA

<!--en:3c760daa-->
Para que la cota de la :eqref:`eq_mdl-opt-svrg-variance` siga disminuyendo, la instantánea debe alcanzar periódicamente al iterado; sin embargo, volver a calcular el gradiente completo en cada paso anularía el propósito de la optimización estocástica. SVRG resuelve esto ejecutándose por épocas. Al comienzo de cada época, guarda el iterado actual como la instantánea $\tilde{\mathbf{x}}$ y calcula su gradiente completo $\nabla f(\tilde{\mathbf{x}})$. A continuación aplica $m$ actualizaciones internas $\mathbf{x} \leftarrow \mathbf{x} - \eta\, \tilde{\mathbf{g}}_i(\mathbf{x})$ con nuevos índices aleatorios y fija el último iterado interno como la siguiente instantánea. Por tanto, una época cuesta $n + 2m$ evaluaciones de gradiente por ejemplo. :citet:`Johnson.Zhang.2013` (teorema 1) demuestran que, si cada $f_i$ es convexa con gradiente $L_{\max}$-Lipschitz, $f$ es $\mu$-fuertemente convexa, $\eta < 1/(4L_{\max})$ y $m$ es lo bastante grande como para que el factor de contracción por época quede por debajo de uno, entonces la suboptimidad esperada $\mathbb{E}[f(\tilde{\mathbf{x}})] - f^\star$ decae geométricamente con el número de épocas. (El teorema selecciona un iterado interno aleatorio como la siguiente instantánea; nuestra implementación usa el último iterado, que se comporta de forma similar en la práctica).

<!--en:6153c599-->
Probamos SVRG en la regresión ridge, una suma finita fuertemente convexa con $f_i(\mathbf{x}) = \tfrac12(\mathbf{a}_i^\top\mathbf{x} - y_i)^2 + \tfrac{0.1}{2}\|\mathbf{x}\|^2$, $n = 300$ ejemplos y $d = 12$ parámetros. Su minimizador exacto resuelve las ecuaciones normales, y el gradiente de cada componente es $L_i$-Lipschitz con $L_i = \|\mathbf{a}_i\|^2 + 0.1$. La celda siguiente genera los datos, define los gradientes de las componentes y el gradiente completo, e imprime $L_{\max}$ junto con el límite teórico del tamaño de paso $1/(4L_{\max})$.

<!--en:99ec77a2-->
En distintas realizaciones aleatorias de los datos, $L_{\max}$ suele estar entre $25$ y $40$, lo que sitúa el límite del tamaño de paso del teorema, $1/(4L_{\max})$, aproximadamente entre $0.006$ y $0.01$.

<!--en:d800ba14-->
A continuación, comparamos SVRG ($m = n$) con SGD de un solo ejemplo usando el mismo tamaño de paso constante $\eta = 0.02$ (más del doble de la cota del teorema) durante $12$ épocas, con un costo de $3n$ evaluaciones de gradiente por ejemplo en cada una. También ponemos a prueba en SGD nuestra fórmula anterior para el mínimo cuadrático: su brecha de pérdida en régimen estacionario debe igualar la suma de $\eta\sigma_i^2/(2(2 - \eta\lambda_i))$ sobre los vectores propios de la hessiana, donde $\sigma_i^2$ es la varianza de los gradientes por ejemplo en $\mathbf{x}^\star$ a lo largo del vector propio $i$.

<!--en:8c40b589-->
SGD desciende con rapidez al principio y luego se estabiliza en una meseta de unas cuantas veces $10^{-2}$, justo donde predice nuestra fórmula del mínimo. En distintas ejecuciones, la meseta medida queda aproximadamente entre un $10\%$ por debajo y un $40\%$ por encima de la predicción; más a menudo ligeramente por encima que por debajo, porque la fórmula evalúa la varianza del gradiente solo en $\mathbf{x}^\star$, mientras que los gradientes por ejemplo presentan una dispersión algo mayor lejos del minimizador. SVRG empieza por detrás y termina muy por delante. Tras su primera época (que solo da $n$ pasos internos anclados en el punto de partida), su brecha aún supera a la de SGD. Sin embargo, a partir de la época $2$, se reduce aproximadamente en un factor de ocho por época (entre cinco y trece según la ejecución) y alcanza entre $10^{-13}$ y $10^{-8}$ en la época $12$. Cabe destacar que logra esta convergencia lineal con un tamaño de paso superior al doble del límite del teorema, lo que muestra que la condición teórica sobre el paso es suficiente pero no necesaria. Tengamos en cuenta los tres supuestos detrás de esta ventaja: una suma finita, múltiples pasadas sobre ella y convexidad fuerte para obtener la tasa lineal. Con datos en flujo continuo, donde cada ejemplo se observa una sola vez, no existe una suma finita de la que tomar una instantánea.

<!--en:25b7e2e5-->
**SAGA** :cite:`Defazio.Bach.Lacoste-Julien.2014` evita por completo las pasadas completas periódicas al sustituir la instantánea por una tabla $\mathbf{t}_1, \ldots, \mathbf{t}_n$ que almacena el gradiente más reciente evaluado para cada ejemplo. En cada paso forma el estimador $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n\sum_j \mathbf{t}_j$ y luego sobrescribe $\mathbf{t}_i$ con $\nabla f_i(\mathbf{x})$. SAGA calcula solo un nuevo gradiente de ejemplo por paso, al precio de almacenar $n \times d$ números (o solo un escalar por ejemplo en el caso de los modelos lineales generalizados; véase el ejercicio :exref:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`).

<!--en:41a6b8c6-->
Por desgracia, en redes neuronales profundas ni SVRG ni SAGA han ofrecido mejoras sostenidas: la variable de control queda obsoleta con rapidez cuando el paisaje de la función de pérdida cambia rápidamente o cuando el aumento de datos perturba cada ejemplo en cada pasada. Mientras tanto, una segunda limitación nos acompaña desde el valle mal condicionado: todos los métodos de esta sección aplican un único tamaño de paso global a todas las coordenadas, lo que obliga a que la dirección más rígida de nuestro ejemplo a lo largo del capítulo limite $\eta$ a $2/1000$. En la siguiente sección eliminaremos ese cuello de botella al permitir que cada coordenada adapte su propio tamaño de paso a partir de los gradientes que ha observado.

<!--en:30ac03ff-->
## Resumen

<!--en:c8f63e5d-->
Un gradiente de minilote de tamaño $b$ es un estimador insesgado de $\nabla f$
cuya potencia de ruido es $\operatorname{tr}\boldsymbol{\Sigma}/b$. En una
función cuadrática, un tamaño de paso fijo $\eta$ lleva geométricamente el
segundo momento de cada coordenada, con razón $(1 - \eta\lambda)^2$, hasta el
error mínimo debido al ruido $\eta\sigma^2/(\lambda(2 - \eta\lambda))$, y las
pérdidas mínimas debidas al ruido por coordenada
$\eta\sigma^2/(2(2 - \eta\lambda))$ se suman en todas las dimensiones. Como ese
mínimo crece linealmente con $\eta$ mientras que el término transitorio decrece
más rápido cuanto mayor es $\eta$, ningún paso constante alcanza el minimizador,
y cada técnica de esta sección gestiona ese compromiso. Una programación de
Robbins-Monro elimina ese mínimo, y $\eta_k = c/k$ logra una tasa $O(1/k)$ solo
cuando $c > 1/(2\mu)$. Con un presupuesto fijo de $K$ pasos, un paso constante
$\eta \propto 1/\sqrt{K}$ garantiza $DG/\sqrt{K}$ para el iterado promediado en
pérdidas convexas y $O(\sigma\sqrt{L\Delta/K})$ para el valor esperado del
cuadrado del gradiente en un iterado aleatorio sobre pérdidas no convexas
suaves. Por último, en una suma finita, la variable de control de SVRG sigue
siendo insesgada con varianza como máximo
$L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$, lo que permite que un tamaño
de paso fijo converja linealmente en problemas fuertemente convexos.

<!--en:2294243a-->
## Ejercicios

<!--en:00e82327-->
1. [code] **Escala del ruido y tamaño crítico del lote.** ● ¿Cuánto reduce la
   pérdida un paso de minilote y cómo depende la ganancia de $b$? Escriba
   $\mathbf{g} = \nabla f(\mathbf{x})$ y $\mathbf{H} = \nabla^2 f(\mathbf{x})$,
   y aproxime la pérdida tras el paso $\mathbf{x} - \eta\,\hat{\mathbf{g}}_b$
   de la :eqref:`eq_mdl-opt-minibatch` mediante su desarrollo de Taylor de
   segundo orden en $\mathbf{x}$. El análisis sigue a
   :citet:`McCandlish.Kaplan.Amodei.ea.2018`.
    1. Use la covarianza $\boldsymbol{\Sigma}/b$ de $\hat{\mathbf{g}}_b$,
       establecida en la demostración de la :eqref:`eq_mdl-opt-variance`, para
       demostrar que la pérdida esperada tras el paso se minimiza con
       $\eta_{\textrm{opt}}(b) = \eta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       con una mejora esperada $\Delta_{\max} / (1 + B_{\textrm{noise}}/b)$,
       donde

       $$
       \eta_{\max} = \frac{\|\mathbf{g}\|^2}{\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       \Delta_{\max} = \frac{\|\mathbf{g}\|^4}{2\,\mathbf{g}^\top \mathbf{H} \mathbf{g}},
       \qquad
       B_{\textrm{noise}} = \frac{\operatorname{tr}(\mathbf{H} \boldsymbol{\Sigma})}{\mathbf{g}^\top \mathbf{H} \mathbf{g}}.
       $$

    1. La regla de escalado lineal de :citet:`Goyal.Dollar.Girshick.ea.2017`
       multiplica $\eta$ por el mismo factor que $b$. ¿Para qué tamaños de
       lote se sigue esta regla de $\eta_{\textrm{opt}}(b)$? ¿Qué gana por paso
       un lote más grande una vez que $b \gg B_{\textrm{noise}}$?
    1. Cuando $\mathbf{H}$ es proporcional a la identidad, $B_{\textrm{noise}}$
       se reduce a
       $B_{\textrm{simple}} = \operatorname{tr}\boldsymbol{\Sigma} / \|\mathbf{g}\|^2$,
       la escala del ruido del gradiente $b_{\textrm{noise}}$ del texto. Calcule
       $B_{\textrm{simple}}$ y $B_{\textrm{noise}}$ para el problema de
       regresión logística de esta sección en $\mathbf{x} = \mathbf{0}$ y tras
       $5$, $10$ y $20$ pasos de gradiente completo con $\eta = 0.5$, usando
       `example_grads` y la hessiana
       $\mathbf{H}(\mathbf{x}) = \frac1n \sum_i s_i(1 - s_i)\,\mathbf{a}_i \mathbf{a}_i^\top + 0.1\,\mathbf{I}$
       donde $s_i = 1/(1 + e^{y_i \mathbf{a}_i^\top \mathbf{x}})$. ¿Cómo cambia
       la escala del ruido a medida que los iterados se acercan al óptimo?
       Considere $B_{\textrm{noise}}$ como el tamaño crítico del lote que separa
       los dos regímenes de (b). ¿Cómo debería cambiar el tamaño del lote a lo
       largo de una ejecución de entrenamiento?
   :exlabel:`ex_mdl-gradient-based-optimization-use-eqref-eq-mdl`

<!--en:a4e9acd2-->
1. [code] **La constante en una programación $1/k$.** ●● En el texto se obtuvo
   la constante $A$ de la :eqref:`eq_mdl-opt-one-over-k-constant` al orden
   principal. Este ejercicio hace riguroso el resultado y lo lleva al ejemplo a
   lo largo del capítulo.
    1. Sea $t = k + k_0$ y suponga que $u_{k+1} \le (1 - a/t)\, u_k + q/t^2$
       para todo $k \ge 0$, con $a > 1$, $q > 0$, $u_k \ge 0$ y $k_0 \ge a$.
       Demuestre por inducción que $u_k \le \nu/(k + k_0)$ con
       $\nu = \max\{q/(a - 1),\ k_0 u_0\}$. (Indicación: $1 - a/t \ge 0$ y
       $1/t - 1/t^2 \le 1/(t + 1)$).
    1. Aplique el lema a la recurrencia
       $e_{k+1} = (1 - c\mu/t)^2 e_k + c^2\sigma^2/t^2$. Demuestre que
       $(1 - c\mu/t)^2 \le 1 - (2c\mu - (c\mu)^2/k_0)/t$ para $t \ge k_0$, de
       modo que cualquier $2c\mu > 1$ da $e_k = O(1/k)$ en cuanto $k_0$ sea
       suficientemente grande. Identifique $a$ y $q$, y demuestre que
       $q/(a - 1) \to A$ cuando $k_0 \to \infty$.
    1. Para $2c\mu < 1$, demuestre que $e_k = \Theta(k^{-2c\mu})$ a partir del
       producto $\prod_{j<k}(1 - c\mu/(j + k_0))^2$ y de la suma desplegada del
       ruido.
    1. Itere la recurrencia con $\mu = \sigma = 1$, $k_0 = 10$ y $e_0 = 1$
       hasta $k = 10^6$ para $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Indique la
       pendiente en escala log-log entre $k = 10^5$ y $10^6$ y el valor de
       $k\, e_k$ en $10^6$. ¿Qué resulta más costoso, una constante igual al
       doble del minimizador de $A$ o a su mitad?
    1. En el ejemplo a lo largo del capítulo $\tfrac12(x_1^2 + 1000\,x_2^2)$ con
       ruido unitario por coordenada, la estabilidad en el primer paso exige
       $c/k_0 < 2/1000$. Tome $c = 1/\mu = 1$, $k_0 = 1000$,
       $\mathbf{x}_0 = (1, 1)$ y $K = 10^4$. Calcule la pérdida esperada
       mediante la recurrencia de dos coordenadas (es aproximadamente
       $4.2 \times 10^{-3}$) y compárela con el paso constante
       $\eta = 10^{-3}$ ($7.5 \times 10^{-4}$) y con el decaimiento cosenoidal
       desde el mismo $\eta_0$ ($1.0 \times 10^{-4}$). ¿A qué coordenada priva
       de avance el decaimiento $1/k$, y por qué reaparece el número de
       condición en $k_0$?
   :exlabel:`ex_mdl-gradient-based-optimization-one-over-k-constant`

<!--en:113e341b-->
1. [code] **Bucle interno de SVRG y SAGA.** Use los datos de regresión ridge y
   las funciones `component_grad`, `full_grad_sum` y `objective` de esta
   sección con un presupuesto de $36n = 10{,}800$ evaluaciones de gradiente por
   ejemplo, el mismo presupuesto que corresponde a las $12$ épocas mostradas en la
   celda de SVRG. Mida cada ejecución por el número de evaluaciones que
   necesita para reducir la brecha por debajo de $10^{-10}$, comprobándolo una
   vez por época.
    1. Ejecute $m$ pasos en el bucle interno, de modo que una época cueste
       $n + 2m$ evaluaciones, y varíe $m \in \{10, 30, 75, 300, 1200\}$ con
       $\eta \in \{0.01, 0.02\}$. ¿Qué valor de $m$ es mejor para cada tamaño
       de paso? Explique el compromiso entre amortizar el gradiente de la
       instantánea y dejar que la variable de control quede desactualizada, y
       por qué el mejor $m$ cambia con $\eta$.
    1. Implemente SAGA: mantenga una tabla con el gradiente más reciente de
       cada ejemplo, inicializada en $\mathbf{x}_0$ con un costo de $n$
       evaluaciones, y use
       $\nabla f_i(\mathbf{x}) - \mathbf{t}_i + \tfrac1n \sum_j \mathbf{t}_j$
       como estimador, donde $\mathbf{t}_i$ es el elemento de la tabla
       correspondiente al ejemplo $i$. Compare SAGA con la mejor ejecución de
       SVRG para ambos tamaños de paso. ¿Cuántos números almacena la tabla en
       este problema, y cuántos bastarían si se guardara solo el escalar
       $\mathbf{a}_i^\top\mathbf{x} - y_i$ por ejemplo?
   :exlabel:`ex_mdl-adaptive-stochastic-methods-svrg-inner-loop`

<!--en:2fa32718-->
1. **Estimadores sesgados del gradiente.** ● Mantenga la cota de varianza de la
   :eqref:`eq_mdl-opt-sgd-oracle`, medida ahora en torno a la media condicional,
   pero sustituya la ausencia de sesgo por
   $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k$
   con $\|\boldsymbol{\delta}_k\| \le \delta$.
    1. Repita la demostración de la :eqref:`eq_mdl-opt-ghadimi-lan` para
       $\eta \le 1/L$ y demuestre

       $$\frac{1}{K} \sum_{k=0}^{K-1} \mathbb{E}\left[\|\nabla f(\mathbf{x}_k)\|^2\right] \;\le\; \frac{2\Delta}{\eta K} + L\eta\sigma^2 + \delta^2.$$

       Use $L\eta \le 1$ en el término
       $\tfrac{L\eta^2}{2}\|\nabla f(\mathbf{x}_k) + \boldsymbol{\delta}_k\|^2$
       antes de desarrollarlo.
    1. Demuestre que el término $\delta^2$ no puede eliminarse: dé una función
       unidimensional $f$ y un sesgo constante para los cuales SGD con
       $\sigma = 0$ converge a un punto donde $|f'|^2 = \delta^2$.
    1. Un único minilote extraído uniformemente sin reemplazo sigue siendo un
       estimador insesgado del gradiente completo. ¿Cuáles de los siguientes
       estimadores son sesgados en este sentido: el gradiente de un ejemplo en
       un paso de barajado aleatorio (:numref:`sec_sgd`), que visita cada
       ejemplo una vez por época en un nuevo orden aleatorio; un gradiente
       estocástico recortado a una norma máxima fija; o el gradiente evaluado
       en el iterado de $\tau$ pasos atrás, como en el entrenamiento asíncrono?
   :exlabel:`ex_mdl-stochastic-gradient-methods-biased-estimators`

<!--en:e19e5fb3-->
1. [code] **Promediado de iterados.** ● :citet:`Polyak.Juditsky.1992`
   demostraron que promediar los iterados de una ejecución con decaimiento
   lento o paso constante alcanza la mejor constante posible. Considere el
   modelo escalar con paso constante $\eta \in (0, 2/\lambda)$, iniciado en su
   distribución estacionaria.
    1. Demuestre que $\textrm{Cov}(x_j, x_k) = V\rho^{|j - k|}$.
    1. Demuestre que el promedio $\bar{x}_K = \frac1K \sum_{k<K} x_k$ satisface
       $\mathbb{E}[\bar{x}_K^2] = \frac{V}{K}\cdot\frac{1 + \rho}{1 - \rho} - O(K^{-2})$,
       y que $V(1 + \rho)/(1 - \rho) = \sigma^2/\lambda^2$ para todo $\eta$ en
       ese intervalo: al orden principal, el iterado promediado no depende del
       paso.
    1. Compruebe este resultado por simulación con $K = 2000$ y $4{,}000$
       ejecuciones para $\eta = 0.3$ y $\eta = 0.1$, con $\lambda = \sigma = 1$.
       Debería obtener $\mathbb{E}[\bar{x}_K^2] \approx 5 \times 10^{-4}$ en
       ambos casos, frente a unos mínimos debidos al ruido del último iterado
       de $0.18$ y $0.053$.
    1. Si en cambio se parte de $x_0 = 3$, el promedio conserva memoria del
       término transitorio. Demuestre que su contribución a
       $\mathbb{E}[\bar{x}_K^2]$ es aproximadamente $(x_0/(\eta\lambda K))^2$,
       y determine cuándo conviene promediar solo la segunda mitad de la
       ejecución.
    1. Compare este enfoque con la mejor programación $1/k$, cuya constante es
       $A = \sigma^2/\mu^2$. ¿Qué exige cada una de estas dos vías para
       alcanzar la tasa $\sigma^2/(\mu^2 K)$?
   :exlabel:`ex_mdl-stochastic-gradient-methods-iterate-averaging`

<!--en:7e4cfcab-->
1. [code] **Interpolación y convergencia lineal.** ●● Suponga que cada $f_i$ es
   convexa con gradiente $L_i$-Lipschitz, que $f$ es $\mu$-fuertemente
   convexa y que todas las $f_i$ se minimizan en el mismo punto
   $\mathbf{x}^\star$, como ocurre cuando un modelo ajusta con exactitud todos
   los ejemplos de entrenamiento. El análisis sigue a
   :citet:`Vaswani.Bach.Schmidt.2019`.
    1. Demuestre que
       $\mathbb{E}_i\|\nabla f_i(\mathbf{x})\|^2 \le 2L_{\max}(f(\mathbf{x}) - f^\star)$.
       (Indicación: una función convexa y $L$-suave $h$ minimizada en
       $\mathbf{x}^\star$ satisface
       $\|\nabla h(\mathbf{x})\|^2 \le 2L(h(\mathbf{x}) - h(\mathbf{x}^\star))$).
    1. Deduzca que SGD con un solo ejemplo y un paso constante
       $\eta \le 1/L_{\max}$ satisface
       $\mathbb{E}\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2 \le (1 - \eta\mu)\,\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2$:
       convergencia lineal sin mínimo debido al ruido. ¿Cuánto vale
       $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star)$ en este caso?
    1. Compruébelo en mínimos cuadrados con $n = 50$ ejemplos y $d = 100$
       parámetros, $\eta = 1/L_{\max}$ y $\mathbf{x}_0 = \mathbf{0}$. Los
       iterados permanecen en el espacio fila de $\mathbf{A}$, donde $f$ es
       fuertemente convexa, de modo que allí se aplica (b). Demuestre que la
       brecha decrece linealmente con etiquetas coherentes y también con
       etiquetas contaminadas por ruido de desviación estándar $0.5$, y
       explique por qué el ruido no importa aquí.
    1. Repita el experimento con $n = 200$ y $d = 100$. Ahora las etiquetas
       ruidosas hacen reaparecer el mínimo debido al ruido. ¿Por qué?
   :exlabel:`ex_mdl-stochastic-gradient-methods-interpolation`

<!--en:f363d5b5-->
[Discusiones](https://d2l.discourse.group/t/36859)

<!--en:a462aad3-->
Métodos de gradiente estocástico<br>**varianza de minilote · mínimo estacionario debido al ruido · decaimiento de Robbins-Monro · tasas con presupuesto fijo · reducción de varianza**

<!--en:d371db32-->
::: {.slide title="Por qué el ruido de minilote cambia la pregunta de la optimización"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ce6c5c4d-->
Al entrenar un modelo fundacional con $n = 10^9$ ejemplos nunca se evalúa el gradiente exacto $\nabla f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x})$:

<!--en:0284c14c-->
- **El costo de los gradientes exactos:** Alcanzar seis dígitos de precisión en $\tfrac12(x_1^2 + 1000\,x_2^2)$ lleva $\approx 7{,}000$ pasos de lote completo, lo que exige $7 \times 10^{12}$ evaluaciones de ejemplos.

<!--en:e6d49404-->
- **El atajo del minilote:** Promediar sobre un minilote aleatorio $\mathcal{B}$ de tamaño $b = 256$ es aprox. $4 \times 10^6$ veces más barato por paso y apunta en promedio en la dirección correcta.

<!--en:e5ddccb6-->
- **El precio del ruido del gradiente:** En $f(x) = \tfrac12 x^2$ con ruido del gradiente de varianza unitaria y paso constante $\eta = 0.1$, el iterado nunca converge a $x^\star = 0$.

<!--en:2312c6a9-->
- En cambio, la media de los cuadrados se estabiliza en $\mathbb{E}[x_k^2] \to \frac{0.1}{1.9} \approx 0.053$ y oscila indefinidamente a una distancia $\approx 0.23$ del mínimo.

<!--en:09729137-->
El ruido del gradiente desplaza la pregunta central de *cuántos pasos* necesita un optimizador a *cuánto puede acercarse al mínimo* con un tamaño de paso y un presupuesto dados.

<!--en:c40a7d86-->
::: {.slide title="Gradientes de minilote y ley de varianza 1/b"}

<!--en:6c734e16-->
[Estadística de minilotes]{.kicker}

<!--en:32a924db-->
Para $b$ gradientes de ejemplo independientes con covarianza por ejemplo $\boldsymbol{\Sigma}$, el promedio de minilote $\hat{\mathbf{g}}_b(\mathbf{x}) = \frac{1}{b}\sum_{i \in \mathcal{B}}\nabla f_i(\mathbf{x})$ es insesgado con varianza:

<!--en:73030be0-->
- **Ley de raíz cuadrada para la amplitud:** La amplitud cuadrática media del ruido cae como $1/\sqrt{b}$, por lo que reducir el ruido $10\times$ exige lotes $100\times$ mayores.

<!--en:b8f12646-->
- **Escala del ruido del gradiente:** La señal y el ruido igualan potencia en $b_{\mathrm{noise}} = \operatorname{tr}\boldsymbol{\Sigma}/\|\nabla f(\mathbf{x})\|^2$.

<!--en:742f5caa-->
::: {.slide title="Verificación empírica de la ley de ruido 1/b"}

<!--en:6c734e16-2-->
[Estadística de minilotes]{.kicker}

<!--en:5d112051-->
En regresión logística con regularización $\ell_2$ ($n = 200$ ejemplos, $d = 5$ características) evaluada en $\mathbf{x} = \mathbf{0}$, la potencia de ruido de un solo ejemplo es $\operatorname{tr}\boldsymbol{\Sigma} \approx 1.1$, y $10{,}000$ minilotes aleatorios por tamaño coinciden con $\operatorname{tr}\boldsymbol{\Sigma}/b$ en todas las escalas:

<!--en:59e01eb8-->
El muestreo sin reemplazo (barajado estándar por época) multiplica esta varianza por el factor de población finita $(n - b)/(n - 1)$, casi igual a $1$ siempre que $b \ll n$.

<!--en:7c59f2d0-->
::: {.slide title="Recursión exacta del segundo momento bajo ruido del gradiente"}

<!--en:ee17cedc-->
[El mínimo debido al ruido]{.kicker}

<!--en:93bb3ed2-->
En un modo escalar $f(x) = \tfrac12\lambda x^2$ con gradiente ruidoso $g_k = \lambda x_k + \xi_k$ ($\mathbb{E}[\xi_k \mid x_k] = 0, \mathbb{E}[\xi_k^2 \mid x_k] = \sigma^2$), el segundo momento $e_k = \mathbb{E}[x_k^2]$ obedece ($\rho = 1 - \eta\lambda$):

<!--en:e775cb25-->
- **Inyección de ruido ortogonal:** El término cruzado $\mathbb{E}[x_k\xi_k] = 0$ se anula por esperanzas iteradas.

<!--en:58698df9-->
- **Equilibrio físico:** Cada paso contrae la varianza existente en $\rho^2$ e inyecta nueva potencia de ruido $\eta^2\sigma^2$.

<!--en:895d9304-->
::: {.slide title="Trayectoria en forma cerrada y bola de ruido estacionaria"}

<!--en:ee17cedc-2-->
[El mínimo debido al ruido]{.kicker}

<!--en:2a555e82-->
Cuando $0 < \eta < 2/\lambda$ ($|\rho| < 1$), la recurrencia lineal $e_{k+1} = \rho^2 e_k + \eta^2\sigma^2$ tiene un único punto fijo estacionario $V = \rho^2 V + \eta^2\sigma^2$:

<!--en:fc29bf0b-->
- **Error mínimo estacionario debido al ruido:**
  $$V = \frac{\eta^2\sigma^2}{1 - \rho^2} = \frac{\eta\,\sigma^2}{\lambda(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{2\lambda}$$

<!--en:d55cb483-->
- **Dinámica en dos fases:** Un término transitorio determinista $\rho^{2k}(e_0 - V)$ decae geométricamente hacia una **bola de ruido** estacionaria de radio cuadrático medio $\sqrt{V} \propto \sqrt{\eta}$.

<!--en:413c96fb-->
::: {.slide title="Pérdidas mínimas aditivas y escalado lineal con el tamaño del lote"}

<!--en:ee17cedc-3-->
[El mínimo debido al ruido]{.kicker}

<!--en:dc11521d-->
En el aprendizaje profundo interesa la brecha de suboptimidad esperada $\mathbb{E}[f(\mathbf{x}_k)] - f^\star$ más que la distancia entre parámetros:

<!--en:eab309cc-->
- **Cancelación de la curvatura en la pérdida mínima debida al ruido:** Para un modo escalar $f(x) = \tfrac12\lambda x^2$, multiplicar $V$ por $\tfrac12\lambda$ cancela $\lambda$ en el régimen de pasos pequeños ($\eta\lambda \ll 1$):
  $$\mathbb{E}[f(x_\infty)] = \tfrac12\lambda V = \frac{\eta\,\sigma^2}{2(2 - \eta\lambda)} \approx \frac{\eta\,\sigma^2}{4}$$
  Las direcciones más planas permiten que el iterado se desvíe más lejos ($\propto 1/\lambda$), justo en el mismo factor en que su poca curvatura atenúa la pérdida ($\propto \lambda$).

<!--en:e409ef6b-->
- **Suma sobre $d$ modos propios:** En $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ con covarianza de minilote $\boldsymbol{\Sigma}/b$, las varianzas de los modos suman $\sum_{i=1}^d \sigma_i^2 = \operatorname{tr}\boldsymbol{\Sigma}/b$, lo que da la pérdida mínima esperada total debida al ruido:
  $$\mathbb{E}[f(\mathbf{x}_\infty)] = \sum_{i=1}^d \frac{\eta\,\sigma_i^2}{2(2 - \eta\lambda_i)} \approx \frac{\eta\,\operatorname{tr}\boldsymbol{\Sigma}}{4b}$$

<!--en:8d130fd2-->
- **Regla de escalado lineal:** Como la pérdida mínima depende de $(\eta, b)$ solo mediante $\eta/b$, duplicar el tamaño del lote $b$ y reducir a la mitad la tasa de aprendizaje $\eta$ rebajan ese mínimo exactamente en el mismo factor.

<!--en:e1e2f17c-->
::: {.slide title="Velocidad frente a precisión en el valle con κ = 1000"}

<!--en:44c0ed7b-->
[Ejemplo de referencia]{.kicker}

<!--en:e5afd9ac-->
En $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ con $\eta = 1/L = 10^{-3}$ y ruido unitario ($\sigma_1^2 = \sigma_2^2 = 1$):

<!--en:13ffae0c-->
- **Modo plano ($\lambda_1 = 1$):** Se contrae con $\rho_1 = 0.999$ y tarda $\approx 3{,}450$ pasos en reducir su término transitorio hasta la pérdida mínima $\tfrac12\lambda_1 V_1 = 2.5 \times 10^{-4}$ ($33\%$).

<!--en:0a75a11d-->
- **Modo empinado ($\lambda_2 = 1000$):** Se contrae en $1$ paso ($\rho_2 = 0$), pero como $2 - \eta\lambda_2 = 1$, aporta $\tfrac12\lambda_2 V_2 = 5.0 \times 10^{-4}$ ($67\%$ de la pérdida mínima total debida al ruido de $7.5 \times 10^{-4}$).

<!--en:97154522-->
::: {.slide title="Superar el mínimo debido al ruido: condiciones de Robbins-Monro"}

<!--en:b4e3c4d2-->
[Decaimiento del tamaño de paso]{.kicker}

<!--en:63b1de23-->
Para superar el mínimo debido al ruido del paso constante, una programación decreciente $\eta_k \to 0$ debe equilibrar dos series:

<!--en:6dfdf5d9-->
- **Alcance infinito ($\sum \eta_k = \infty$):** Garantiza que el iterado pueda alejarse arbitrariamente de $\mathbf{x}_0$ para alcanzar $\mathbf{x}^\star$.

<!--en:1fafee8b-->
- **Ruido acumulado finito ($\sum \eta_k^2 < \infty$):** Garantiza que la varianza total inyectada $\sigma^2\sum \eta_k^2$ sea finita (se cumple con $\eta_k = c/(k + k_0)$).

<!--en:8825d460-->
::: {.slide title="Pasos fijos frente a decaimiento 1/k en regresión logística"}

<!--en:b4e3c4d2-2-->
[Decaimiento del tamaño de paso]{.kicker}

<!--en:4fcddd80-->
En el benchmark de regresión logística con regularización $\ell_2$ ($n = 200, d = 5, b = 8$), se comparan los pasos constantes $\eta = 0.8$ y $\eta = 0.4$ frente a la programación decreciente $\eta_k = 0.8 / (1 + k/100)$:

<!--en:580c606e-->
- Reducir a la mitad el paso constante de $0.8$ a $0.4$ rebaja a la mitad la meseta asintótica de pérdida (lo que confirma $V \propto \eta$ en una función objetivo no cuadrática), mientras que la programación $1/k$ baja entre $20\times$ y $90\times$ más y sigue descendiendo.

<!--en:b3c76e56-->
::: {.slide title="Por qué es crítica la constante c en una programación c/k"}

<!--en:b4e3c4d2-3-->
[Decaimiento del tamaño de paso]{.kicker}

<!--en:a5256da1-->
Al sustituir $\eta_k = c/t$ ($t = k + k_0$) en la recurrencia del segundo momento se obtiene:

<!--en:042f1b7d-->
- **Umbral crítico ($2c\mu > 1$):** Igualar $e_k \approx A/t$ produce $A = \frac{c^2\sigma^2}{2c\mu - 1}$, cuyo mínimo se alcanza en $c^\star = 1/\mu$ ($e_k \approx \frac{\sigma^2}{\mu^2 k}$).

<!--en:7270ed55-->
- **Ralentización catastrófica ($2c\mu < 1$):** Los pasos se encogen más rápido de lo que se contrae el iterado, lo que degrada la tasa a $\Theta(k^{-2c\mu})$.

<!--en:2f44c245-->
::: {.slide title="Sensibilidad de las programaciones 1/k y número de condición"}

<!--en:b4e3c4d2-4-->
[Decaimiento del tamaño de paso]{.kicker}

<!--en:2632880f-->
El umbral $2c\mu > 1$ explica por qué el decaimiento $1/k$ puro es frágil en el aprendizaje profundo y por qué los pipelines modernos prefieren programaciones de decaimiento más lento o el promediado de iterados:

<!--en:c29bfdf7-->
- **Constante óptima $c^\star = 1/\mu$:** Minimizar $A(c) = \frac{c^2\sigma^2}{2c\mu - 1}$ sobre $c > \frac{1}{2\mu}$ selecciona $c^\star = \frac{1}{\mu}$ y alcanza la tasa minimax $e_k \approx \frac{\sigma^2}{\mu^2 k}$.

<!--en:565d2ec2-->
- **Sensibilidad asimétrica:** Elegir un $c$ el doble de grande ($c = 2/\mu$) eleva $A$ solo en un $33\%$ ($A = \frac{4}{3}\frac{\sigma^2}{\mu^2}$), mientras que elegir un $c$ cuatro veces más pequeño ($c = 1/(4\mu)$) degrada el exponente de $O(k^{-1})$ a $O(k^{-1/2})$.

<!--en:bb1d19ed-->
- **El mal condicionamiento reaparece mediante $k_0$:** En $\tfrac12(x_1^2 + 1000\,x_2^2)$, fijar $c = 1/\mu = 1$ para el modo plano y mantener $\eta_0 = c/k_0 < 2/L = 2/1000$ para el modo rígido obliga a tomar $k_0 > 500$, lo que frena el progreso inicial del modo plano.

<!--en:1b54064e-->
::: {.slide title="Formas modernas de programación: cosenoidal y WSD"}

<!--en:11d04aca-->
[Programaciones prácticas]{.kicker}

<!--en:1020a938-->
En un horizonte fijo de entrenamiento de $K$ pasos a partir de una tasa de aprendizaje base $\eta_0$, el preentrenamiento moderno favorece programaciones que permanecen altas al inicio y decaen suavemente hasta cero en $k = K$:

<!--en:126fc50f-->
- **Decaimiento cosenoidal:**
  $$\eta_k^{\mathrm{cos}} = \tfrac12\eta_0\left(1 + \cos\frac{\pi k}{K}\right)$$

<!--en:175ff53d-->
- **Calentamiento-estable-decaimiento (WSD):** Mantener $\eta_0$ constante durante el $80\%$ del presupuesto y decaer linealmente en el $20\%$ final, lo que permite ramificar checkpoints desde la meseta hacia cualquier horizonte $K$.

<!--en:2cfdde8d-->
::: {.slide title="Ordenación de formas de programación mediante la recurrencia exacta"}

<!--en:11d04aca-2-->
[Programaciones prácticas]{.kicker}

<!--en:8e43cead-->
Como $e_{k+1} = (1 - \eta_k\lambda)^2 e_k + \eta_k^2\sigma^2$ se cumple paso a paso para cualquier secuencia variable en el tiempo $\eta_k$, se puede calcular la curva exacta de pérdida esperada $\mathbb{E}[f(x_k)] = \tfrac12\lambda e_k$ durante $K = 2000$ pasos sin ruido de muestreo:

<!--en:99c47225-->
- WSD permanece en la pérdida mínima del paso constante ($0.0882$) durante los primeros $1{,}600$ pasos y luego desciende $14.4\times$ durante su enfriamiento lineal de $400$ pasos; el decaimiento cosenoidal y $c/(k+k_0)$ decaen de forma continua hasta alcanzar $\approx 1.8 \times 10^{-3}$.

<!--en:8216e6dd-->
::: {.slide title="Presupuestos de cómputo fijos: equilibrio entre transitorio y ruido"}

<!--en:c0824b57-->
[Tasas para un presupuesto fijo]{.kicker}

<!--en:e25f4053-->
Cuando el presupuesto de cómputo $K$ se fija de antemano y $\mu = 0$ (sin convexidad fuerte), ¿qué tasa de aprendizaje constante $\eta$ minimiza el error final?

<!--en:b3b02a38-->
- **Estructura universal de cota en dos términos:**
  $$\text{Error}(K, \eta) \le \underbrace{\frac{\text{Initial Gap}}{\eta K}}_{\text{transient progress}} + \underbrace{\eta \cdot (\text{Noise Scale})}_{\text{stationary noise floor}}$$

<!--en:f510a72e-->
- **Escalado óptimo con el presupuesto:** Igualar ambos términos contrapuestos selecciona siempre $\eta^\star \propto 1/\sqrt{K}$, lo que produce una tasa de convergencia global de $O(1/\sqrt{K})$.

<!--en:966e63b1-->
::: {.slide title="Demostración de la tasa O(1/√K) para SGD convexo"}

<!--en:071badcc-->
[Demostración convexa con presupuesto fijo]{.kicker}

<!--en:0cf0e045-->
Para una función convexa $f$ con $\|\mathbf{x}_0 - \mathbf{x}^\star\| \le D$ y $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le G^2$, sumar telescópicamente el desarrollo de la distancia y aplicar la desigualdad de Jensen a $\bar{\mathbf{x}}_K = \frac{1}{K}\sum_{k=0}^{K-1}\mathbf{x}_k$ da:

<!--en:57187788-->
- **Paso minimax para el presupuesto:** Fijar $\eta^\star = \frac{D}{G\sqrt{K}}$ iguala los dos términos y logra $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ sin requerir suavidad.

<!--en:16621c28-->
::: {.slide title="SGD no convexo: la cota de estacionariedad de Ghadimi-Lan"}

<!--en:6c18aace-->
[Demostración no convexa con presupuesto fijo]{.kicker}

<!--en:1b191a1e-->
Para redes neuronales no convexas, se supone que $f$ es $L$-suave con $\Delta = f(\mathbf{x}_0) - f^\star$, y que los gradientes estocásticos satisfacen $\mathbb{E}[\mathbf{g}_k \mid \mathbf{x}_k] = \nabla f(\mathbf{x}_k)$ y $\mathbb{E}[\|\mathbf{g}_k - \nabla f(\mathbf{x}_k)\|^2 \mid \mathbf{x}_k] \le \sigma^2$:

<!--en:ce00f77f-->
- **Paso 1: Lema de descenso estocástico:** Sustituir $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$ en la cota cuadrática de $L$-suavidad y usar $\mathbb{E}[\|\mathbf{g}_k\|^2 \mid \mathbf{x}_k] \le \|\nabla f(\mathbf{x}_k)\|^2 + \sigma^2$:
  $$\mathbb{E}\big[f(\mathbf{x}_{k+1}) \mid \mathbf{x}_k\big] \le f(\mathbf{x}_k) - \eta\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{x}_k)\|^2 + \frac{L\eta^2\sigma^2}{2}$$

<!--en:3c3d4e79-->
- **Paso 2: Suma telescópica para $\eta \le 1/L$ (de modo que $1 - L\eta/2 \ge \tfrac12$):** Al sumar sobre $k = 0, \ldots, K-1$ y dividir por $\eta K / 2$ se acota el promedio de la norma del gradiente al cuadrado:
  $$\frac{1}{K}\sum_{k=0}^{K-1}\mathbb{E}\big[\|\nabla f(\mathbf{x}_k)\|^2\big] \le \frac{2\Delta}{\eta K} + L\eta\sigma^2$$

<!--en:58446edf-->
::: {.slide title="Paso óptimo no convexo y complejidad muestral"}

<!--en:6c18aace-2-->
[Demostración no convexa con presupuesto fijo]{.kicker}

<!--en:1a805b41-->
Devolver un iterado $\mathbf{x}_R$ elegido uniformemente al azar ($R \sim \mathrm{Uniform}\{0, \ldots, K-1\}$) con $\eta^\star = \min\!\big(\frac{1}{L}, \sqrt{\frac{2\Delta}{L\sigma^2 K}}\big)$ garantiza:

<!--en:f8f93e0b-->
- **¿Por qué detenerse al azar?** SGD no puede observar el valor exacto de $\|\nabla f(\mathbf{x}_k)\|$ para elegir el mejor iterado, de modo que muestrear $R$ convierte el promedio en una esperanza.

<!--en:7f8afc9f-->
- **Complejidad muestral de $O(1/\epsilon^4)$:** Reducir $\mathbb{E}\|\nabla f\|^2$ en un factor de $100\times$ (de modo que la norma cuadrática media del gradiente disminuya $10\times$) requiere $10^4\times$ más pasos.

<!--en:fd43fb6a-->
::: {.slide title="Medición de la tasa no convexa en una neurona tanh"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:332a7917-->
El entrenamiento de un modelo de regresión no convexo de una sola neurona $f(\mathbf{x}) = \frac{1}{n}\sum_{i=1}^n \big(\tanh(\mathbf{a}_i^\top\mathbf{x}) - y_i\big)^2$ ($n = 64, d = 5$) con $\eta = 0.5/\sqrt{K}$ para presupuestos $K \in \{125, 500, 2000, 8000\}$ sigue la ley teórica $K^{-1/2}$:

<!--en:40a5f0df-->
- La métrica del iterado aleatorio $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2$ decae con una pendiente log-log $\approx -0.60$, muy próxima a la garantía de $-0.50$ del peor caso.

<!--en:0094a7b9-->
::: {.slide title="Objetivos de suma finita e interpolación frente a ruido"}

<!--en:b789c329-->
[Reducción de varianza]{.kicker}

<!--en:4a2b9b1a-->
¿Por qué el SGD con tamaño de paso constante se estanca en una pérdida mínima debida al ruido? En el minimizador global $\mathbf{x}^\star$, el gradiente medio se anula ($\nabla f(\mathbf{x}^\star) = \frac{1}{n}\sum_{i=1}^n \nabla f_i(\mathbf{x}^\star) = \mathbf{0}$), pero los gradientes de cada ejemplo $\nabla f_i(\mathbf{x}^\star)$ por lo general no:

<!--en:4fc00667-->
- **El régimen de interpolación ($\nabla f_i(\mathbf{x}^\star) = \mathbf{0}$ para todo $i$):** Cuando una red sobreparametrizada ajusta cada ejemplo de entrenamiento con pérdida cero, todos los gradientes de las componentes se anulan en $\mathbf{x}^\star$. La varianza del ruido $\operatorname{tr}\boldsymbol{\Sigma}(\mathbf{x}^\star) = 0$ desaparece automáticamente en el óptimo, y el SGD con tamaño de paso constante converge linealmente sin pérdida mínima debida al ruido.

<!--en:5b2143c3-->
- **Sumas finitas sin interpolación ($\nabla f_i(\mathbf{x}^\star) \neq \mathbf{0}$):** Cuando los ejemplos discrepan en $\mathbf{x}^\star$, se puede cancelar su varianza persistente mediante una **variable de control** de Monte Carlo: restar un gradiente correlacionado cuya media exacta sobre los $n$ ejemplos se conoce.

<!--en:5fa884bb-->
::: {.slide title="SVRG: variables de control con instantáneas para reducir la varianza"}

<!--en:b789c329-2-->
[Reducción de varianza]{.kicker}

<!--en:7552b150-->
**SVRG** guarda periódicamente una instantánea $\tilde{\mathbf{x}}$ con su gradiente completo exacto $\nabla f(\tilde{\mathbf{x}})$ y construye el estimador insesgado con variable de control:

<!--en:0a22239d-->
- **Varianza que se anula:** Por la $L_{\max}$-suavidad de cada $f_i$, $\mathbb{E}_i\|\tilde{\mathbf{g}}_i(\mathbf{x}) - \nabla f(\mathbf{x})\|^2 \le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2$.

<!--en:f30c382d-->
- **Convergencia lineal con $\eta$ fijo:** Cuando $\mathbf{x}, \tilde{\mathbf{x}} \to \mathbf{x}^\star$, el ruido del gradiente desaparece sin necesidad de hacer decaer $\eta$.

<!--en:e0d0bbd9-->
::: {.slide title="SVRG frente a SGD en regresión ridge"}

<!--en:b789c329-3-->
[Reducción de varianza]{.kicker}

<!--en:0de87909-->
Comparación entre SGD de un solo ejemplo y SVRG con el mismo paso constante $\eta = 0.02$ y el mismo presupuesto de $3n$ gradientes por ejemplo por época en regresión ridge ($n = 300, d = 12$):

<!--en:c3ea56e4-->
- **SGD** se estanca de forma permanente en la pérdida mínima teórica exacta debida al ruido $\sum_i \frac{\eta\sigma_i^2}{2(2-\eta\lambda_i)} \approx 2 \times 10^{-2}$, mientras que **SVRG** se contrae geométricamente en un factor de $\sim 8\times$ por época hasta alcanzar la precisión de máquina ($10^{-11}$).

<!--en:3f1f0a04-->
::: {.slide title="Repaso de conceptos: mínimos debidos al ruido, programaciones y presupuestos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:68138b72-->
Comprobar la comprensión de la dinámica del gradiente estocástico:

<!--en:9be41fd0-->
1. En una cuadrática escalar con $\lambda = \sigma = 1$, ¿cuál es la pérdida mínima esperada debida al ruido para $\eta = 0.3$ y en qué factor disminuye ese mínimo si se reduce $\eta$ a la mitad hasta $0.15$ y se duplica simultáneamente el tamaño del lote $b$?

<!--en:1235f100-->
2. Sea un objetivo fuertemente convexo con curvatura mínima $\mu = 0.25$. ¿Qué condición debe cumplir $c$ para que la programación $\eta_k = c/(k + k_0)$ alcance una tasa $O(1/k)$ y qué elección de $c$ minimiza la constante asintótica?

<!--en:9ea21079-->
3. Para una pérdida no convexa suave con $L = \Delta = \sigma = 1$ y presupuesto $K = 10^6$, ¿qué tamaño de paso $\eta$ y qué cota de estacionariedad prescribe el teorema de Ghadimi-Lan?

<!--en:fe1b9715-->
**Respuestas:** **(1)** Para $\eta = 0.3$, la pérdida mínima debida al ruido es $\frac{\eta\sigma^2}{2(2 - \eta\lambda)} = \frac{0.3}{3.4} \approx 0.0882$. Reducir $\eta$ a la mitad y duplicar $b$ disminuye $\eta/b$ en un factor de **$4\times$** (y algo más, $\approx 4.3\times$, porque $2 - \eta\lambda$ aumenta de $1.7$ a $1.85$). **(2)** Exigir $2c\mu > 1$ con $\mu = 0.25$ obliga a que **$c > 2$**; por debajo de $c = 2$, la convergencia se ralentiza a $O(k^{-c/2})$. La constante óptima es $c^\star = 1/\mu = \mathbf{4}$. **(3)** $\eta = \sqrt{2\Delta/(L\sigma^2 K)} = \sqrt{2} \times 10^{-3} \approx \mathbf{0.00141}$, lo que garantiza $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le 2 \times 10^{-6} + 2\sqrt{2} \times 10^{-3} \approx \mathbf{0.00283}$.

<!--en:af620c2d-->
::: {.slide title="Resumen: métodos de gradiente estocástico y tasas de convergencia"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a5f23339-->
| Régimen / Algoritmo | Tamaño de paso / Estimador | Tasa de convergencia / Mínimo | Mecanismo clave e implicación práctica |

<!--en:8cc0715e-->
| **SGD con paso constante** | $\eta \in (0, 2/L)$ fijo, minilote $b$ | Transitorio $\rho^{2k} \to$ pérdida mínima debida al ruido $\approx \frac{\eta \operatorname{tr}\boldsymbol{\Sigma}}{4b}$ | Descenso inicial rápido; se estanca en una bola de ruido $\propto \eta/b$ |

<!--en:41e774e8-->
| **Decaimiento de Robbins-Monro** | $\eta_k = \frac{c}{k + k_0}$ con $2c\mu > 1$ | $\mathbb{E}\|\mathbf{x}_k - \mathbf{x}^\star\|^2 \approx \frac{c^2\sigma^2}{(2c\mu - 1)k}$ | Rompe el error mínimo debido al ruido; se degrada a $O(k^{-2c\mu})$ si $c < \frac{1}{2\mu}$ |

<!--en:3fe24b99-->
| **Presupuesto fijo convexo** | $\eta = \frac{D}{G\sqrt{K}}$ fijo, iterado promediado $\bar{\mathbf{x}}_K$ | $\mathbb{E}[f(\bar{\mathbf{x}}_K)] - f^\star \le \frac{DG}{\sqrt{K}}$ | Óptimo minimax $O(K^{-1/2})$ sin suavidad |

<!--en:360c82e9-->
| **Presupuesto fijo no convexo** | $\eta = \sqrt{\frac{2\Delta}{L\sigma^2 K}}$ fijo, iterado aleatorio $\mathbf{x}_R$ | $\mathbb{E}\|\nabla f(\mathbf{x}_R)\|^2 \le \frac{2L\Delta}{K} + 2\sigma\sqrt{\frac{2L\Delta}{K}}$ | Certifica estacionariedad aproximada en $O(1/\epsilon^4)$ pasos |

<!--en:baf08874-->
| **SVRG / SAGA** | $\nabla f_i(\mathbf{x}) - \nabla f_i(\tilde{\mathbf{x}}) + \nabla f(\tilde{\mathbf{x}})$ | Varianza $\le L_{\max}^2\|\mathbf{x} - \tilde{\mathbf{x}}\|^2 \to 0$; tasa lineal | Elimina el error mínimo debido al ruido en sumas finitas con $\eta$ constante |
