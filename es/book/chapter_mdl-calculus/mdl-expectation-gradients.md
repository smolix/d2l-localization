<!--en:3f1a15d6-->
# Esperanzas y sus gradientes

<!--en:d285a975-->
Casi todas las pérdidas que hemos minimizado hasta ahora son promedios: sobre un
minilote de ejemplos, sobre máscaras aleatorias de dropout o sobre ruido
inyectado en una entrada. Mientras la fuente de aleatoriedad no dependa de los
parámetros del modelo, derivar un promedio de este tipo resulta sencillo. La
derivada de un promedio es igual al promedio de las derivadas, por lo que el
descenso de gradiente con minilotes la calcula directamente sin maquinaria
adicional. La dificultad aparece cuando los parámetros controlan la propia
distribución de probabilidad. Un autocodificador variacional (variational autoencoder, VAE) extrae su código latente de una distribución cuya
media y varianza produce su codificador; un agente de gradiente de política
(:numref:`sec_policygradient`) muestrea acciones de la misma política que
intenta mejorar. En ambos casos, el objetivo es una esperanza sobre muestras
cuya distribución cambia con los parámetros, pero una muestra, una vez extraída,
no es más que un número. No conserva memoria del parámetro que la generó.

<!--en:0e647f2b-->
Consideremos el problema más sencillo de este tipo. Sea $X\sim\mathcal N(\theta,1)$
una variable aleatoria normal con media $\theta$ y varianza unitaria, y tomemos
la pérdida cuadrática esperada

<!--en:70bed0aa-->
La forma cerrada se obtiene de inmediato al escribir $X=\theta+Z$ con $Z$ normal
estándar:
$\mathbb{E}[(\theta+Z)^2]=\theta^2+2\theta\,\mathbb{E}[Z]+\mathbb{E}[Z^2]$,
donde $\mathbb{E}[Z]=0$ por simetría y $\mathbb{E}[Z^2]=1$
(:numref:`subsec_mdl-integration-by-parts`). En $\theta=1.5$, la derivada exacta
es $\ell'(1.5)=3$. En la práctica, sin embargo, un modelo puede extraer muestras
de $X$, pero no puede evaluar $\ell(\theta)$ en forma cerrada. ¿Cómo podemos
estimar entonces $\ell'(\theta)$ únicamente a partir de muestras?

<!--en:b1d3ee51-->
El cálculo ofrece dos respuestas fundamentalmente distintas. Ambas expresan la
esperanza como una integral (:numref:`sec_mdl-integral_calculus`) e introducen
la derivada dentro de ella. A partir de ahí divergen: el estimador *con la función
score* deriva la densidad de probabilidad sin tocar las muestras, mientras que
el estimador *por reparametrización* (pathwise) deriva las muestras sin
tocar la densidad del ruido. Ninguno de los dos métodos domina en todos los
escenarios, y compararlos (:numref:`subsec_mdl-stochastic-gradient-estimators`)
es el objetivo central de esta sección. Primero recordamos brevemente cómo se
escriben las esperanzas en forma de integrales y establecemos cuándo es válido
introducir una derivada dentro de una integral, ya que en ese paso pueden
colarse errores sutiles.

<!--en:9338789b-->
## Esperanzas como integrales

<!--en:3b603a20-->
Antes de derivar nada, fijemos la notación para las densidades y las esperanzas.
El capítulo de probabilidad desarrolla ambas nociones en detalle
(:numref:`sec_mdl-random_variables`); aquí las reformulamos en el lenguaje
integral de la sección anterior. Una **densidad** de probabilidad sobre un
dominio $\mathcal X$ es una función no negativa cuya integral total es igual a
$1$:

<!--en:373ce6f4-->
La probabilidad de que una variable aleatoria $X$ con densidad $p$ caiga en un
intervalo $[a, b]$ es el área bajo $p$ sobre ese intervalo,
$P(a\le X\le b)=\int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`). Dado
que una densidad mide la probabilidad por unidad de longitud y no la
probabilidad en sí, su valor puede superar $1$; por ejemplo, la densidad
uniforme en $[0,\tfrac12]$ vale $2$ en todo su soporte. Nuestro principal
ejemplo a lo largo del capítulo es la distribución **normal estándar**
$\mathcal N(0,1)$, cuya densidad $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ queda normalizada
por la integral gaussiana de la :numref:`sec_mdl-integral_calculus`.

<!--en:d0ccdf79-->
Una **esperanza** calcula el promedio ponderado de $X$, o de una función $g(X)$,
en el que cada resultado se pondera por su densidad de probabilidad:

<!--en:8826562a-->
La esperanza $\mathbb{E}[g(X)]$ está bien definida siempre que la integral
converja absolutamente, $\int_{\mathcal X}|g(x)|\,p(x)\,dx<\infty$. Las
distribuciones de colas pesadas pueden incumplir esta condición; la densidad de
Cauchy del ejercicio :exref:`ex_mdl-integral-calculus-heavy-tails`, por ejemplo,
no tiene media finita.

<!--en:8228c5e8-->
En el aprendizaje profundo, las esperanzas rara vez admiten una expresión en
forma cerrada y a menudo viven en miles de dimensiones, donde la cuadratura
numérica sobre una cuadrícula resulta inviable. En su lugar, extraemos muestras
independientes $x_1,\ldots,x_n$ de $p$ y formamos el promedio muestral
$\frac1n\sum_{i=1}^n g(x_i)$, conocido como la estimación de *Monte Carlo*. Si
una sola muestra $g(X)$ tiene desviación estándar $\sigma$, el promedio de Monte
Carlo tiene una raíz del error cuadrático medio de $\sigma/\sqrt n$, con
independencia de la dimensión (:numref:`subsec_mdl-monte-carlo`). Los dos
estimadores del gradiente de esta sección son promedios de Monte Carlo de esta
forma. Como ambos son insesgados para el mismo gradiente verdadero, solo se
diferencian en la dispersión de una sola muestra, por lo que la desviación
estándar por muestra $\sigma$ es el criterio natural para compararlos.

<!--en:e20f990a-->
## Derivación bajo el signo integral

<!--en:1477f52a-->
### El intercambio

<!--en:b5602bf7-->
Nuestra pérdida de juguete $\ell(\theta)=\mathbb{E}[X^2]$ es una integral que
varía con un parámetro $\theta$. En general, un parámetro puede afectar a una
integral en dos lugares: a través de los límites de integración, caso del que se
ocupa el teorema fundamental del cálculo (:numref:`sec_mdl-integral_calculus`),
o a través del propio integrando.

<!--en:56d252b2-->
Cuando los límites de integración son fijos y solo el integrando depende de
$\theta$, para derivar basta con pasar la derivada dentro de la integral:

<!--en:fdc5a885-->
Geométricamente, la tasa de cambio del área total equivale a la integral de la
tasa de cambio puntual de la altura. Nos referiremos a esta conmutación entre
derivada e integral como el *intercambio*; ambos estimadores del gradiente dependen
de él. A primera vista la identidad parece inofensiva, pues una derivada es un
límite de cocientes de diferencias, una integral es un límite de sumas, y las
sumas y diferencias finitas siempre conmutan. Sin embargo, intercambiar dos
límites nunca es automático y exige condiciones de regularidad. En un intervalo
acotado de $x$, basta con la continuidad de $\partial_\theta f$ en ambas
variables. En un dominio no acotado, también necesitamos una función integrable
de $x$ que domine a $|\partial_\theta f(x,\theta')|$ para todo $\theta'$ cercano
a $\theta$ (consecuencia inmediata del teorema de convergencia dominada, citado
sin demostración de :cite:`Folland.1999`). En nuestro ejemplo a lo largo del
capítulo, $f(x,\theta)=x^2p_\theta(x)$ con densidad normal, siempre existe una
cota dominante de este tipo porque la cola gaussiana decae más rápido de lo que
crece cualquier polinomio.

<!--en:a40c20bc-->
### La regla de Leibniz

<!--en:e93e67ef-->
Cuando los límites de integración también se desplazan con $\theta$, el
intercambio simple resulta incompleto y da una respuesta errónea. La regla de
Leibniz aporta los términos de frontera que faltan: el cambio interior y el
barrido de los extremos se suman (:numref:`fig_mdl-leibniz-boundary`).

<!--en:fe9a187b-->
**Proposición (regla de Leibniz).** *Sean $f$ y $\partial_\theta f$ continuas
en una región que contiene a $\{(x,\theta):x\in[a(\theta),b(\theta)]\}$ para
$\theta$ en un intervalo abierto, y sean $a$ y $b$ diferenciables. Entonces*

<!--en:169bec48-->
**Demostración.** Definamos $H(\alpha,\beta,\theta)=\int_\alpha^\beta f(x,\theta)\,dx$.
Por el teorema fundamental del cálculo, $\partial_\beta H=f(\beta,\theta)$ y
$\partial_\alpha H=-f(\alpha,\theta)$, mientras que el intercambio en el
intervalo acotado $[\alpha,\beta]$ da
$\partial_\theta H=\int_\alpha^\beta\partial_\theta f\,dx$. Como las tres
derivadas parciales son continuas, la regla de la cadena en varias variables
(:numref:`sec_mdl-chain-rule-graphs`) se aplica a la composición
$\theta\mapsto H(a(\theta),b(\theta),\theta)$ y combina los tres términos
ponderados por $a'(\theta)$, $b'(\theta)$ y $1$. $\blacksquare$

<!--en:c19a50dc-->
![La regla de Leibniz para $f(x,\theta)=x/\theta$ en $[0,\theta]$, el ejemplo uniforme. Cuando $\theta$ aumenta en $d\theta$, la curva del integrando se desplaza a $f(\cdot,\theta+d\theta)$ (línea discontinua; aquí desciende, por lo que la región rayada representa área perdida), mientras que el extremo derecho se mueve hacia afuera y barre una franja de altura $f(b,\theta)$ y anchura $b'\,d\theta$.](../img/mdl-cal-leibniz-boundary.svg)

<!--en:247352ce-->
Ignorar el término de frontera no es una imprecisión menor: puede invertir el
signo de la derivada. Supongamos que $X$ es uniforme en $[0,\theta]$, con
densidad $1/\theta$ en ese intervalo. Su media es
$\mathbb{E}[X]=\int_0^\theta\frac x\theta\,dx=\frac\theta2$, cuya derivada vale
$+\tfrac12$. Si derivamos solo el integrando, obtenemos
$\int_0^\theta-\frac{x}{\theta^2}\,dx=-\tfrac12$, que tiene el signo equivocado.
Al sumar la contribución de la frontera superior
$f(\theta,\theta)\,b'(\theta)=\frac\theta\theta\cdot1=1$, recuperamos la
derivada verdadera, $-\tfrac12+1=+\tfrac12$. Siempre que el soporte de una
distribución dependa del parámetro, el intercambio simple por sí solo no es
válido (en el ejercicio :exref:`ex_mdl-integral-calculus-moving-support` se
desarrolla $\mathbb{E}[X^2]$).

<!--en:32f61b8d-->
### Log-integral-exp

<!--en:0c269f13-->
El intercambio también produce el equivalente continuo de la función
log-sum-exp. Al aplicar la regla de la cadena y la
:eqref:`eq_mdl-diff-under-integral` a $\log\int e^{\theta x}p(x)\,dx$,
obtenemos

<!--en:e600e67b-->
El miembro derecho es la media de $x$ bajo la densidad *inclinada* (tilted)
exponencialmente, proporcional a $e^{\theta x}p(x)$. Para la
densidad normal estándar, completar el cuadrado mediante
$\theta z-\tfrac12z^2=\tfrac12\theta^2-\tfrac12(z-\theta)^2$ muestra que la
densidad inclinada es $\mathcal N(\theta,1)$ y que
$\log\mathbb{E}[e^{\theta Z}]=\theta^2/2$, cuya derivada $\theta$ coincide con
la media inclinada. Así como el gradiente de log-sum-exp es el vector softmax,
el gradiente de log-integral-exp es una esperanza. Volveremos a encontrar esta
identidad como la derivada $A'(\eta)$ de la función log-partición en la
:numref:`sec_mdl-exponential-family`.

<!--en:1b3e03ee-->
## Gradientes con la función score y por reparametrización

<!--en:94ff0dca-->
Al aplicar el intercambio a una pérdida esperada se obtiene la integral
$\int g(x)\,\partial_\theta p_\theta(x)\,dx$. Por desgracia, no podemos estimar
esta integral directamente mediante muestreo de Monte Carlo:
$\partial_\theta p_\theta$ no es una densidad de probabilidad (toma valores
tanto positivos como negativos y su integral es cero), de modo que no podemos
extraer muestras de ella. Dos identidades sencillas reescriben esta integral de
nuevo como una esperanza que se puede estimar con muestras.

<!--en:19b0f589-->
### El estimador con la función score

<!--en:1dc30004-->
Sea $p_{\boldsymbol\theta}$ una densidad parametrizada por
$\boldsymbol\theta$. Al aplicar la regla de la cadena a
$\log p_{\boldsymbol\theta}(x)$ se obtiene la **identidad de la derivada
logarítmica**:

<!--en:56acc4b3-->
En palabras, el gradiente de una densidad es igual a la propia densidad
multiplicada por el gradiente de su logaritmo, un vector conocido como el
**score** $\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}$. Siempre que el
intercambio sea válido y el soporte de $p_{\boldsymbol\theta}$ no se desplace
con $\boldsymbol\theta$, el score tiene esperanza cero:
$\mathbb{E}[\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\int\nabla_{\boldsymbol\theta}p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}\int p_{\boldsymbol\theta}\,dx=\nabla_{\boldsymbol\theta}1=\mathbf 0$.
La densidad uniforme en $[0,\theta]$ muestra por qué el soporte fijo es
esencial: su score es $\partial_\theta\log(1/\theta)=-1/\theta$, cuya esperanza
es $-1/\theta\ne0$, porque al derivar $\int_0^\theta p_\theta(x)\,dx=1$ también
aparece el término de frontera $p_\theta(\theta)=1/\theta$. La propiedad de
media cero del score es además el punto de partida de la información de Fisher
(:numref:`sec_mdl-maximum_likelihood`).

<!--en:07bc2d7f-->
Si multiplicamos la :eqref:`eq_mdl-log-derivative` por una función $g(x)$ que no
depende de $\boldsymbol\theta$ e integramos, obtenemos la **identidad de la
función score**:

<!--en:4a3fd967-->
Esta identidad convierte de nuevo el gradiente de una pérdida esperada en una
esperanza bajo $p_{\boldsymbol\theta}$: la pérdida $g(x)$ de cada muestra se
pondera según cuánto aumenta $\boldsymbol\theta$ la log-probabilidad de esa
muestra. Para estimarla por Monte Carlo, extraemos muestras
$x_i\sim p_{\boldsymbol\theta}$ y promediamos
$g(x_i)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(x_i)$. En el
aprendizaje por refuerzo, este es el estimador REINFORCE de los métodos de
gradiente de política (:numref:`sec_policygradient`) :cite:`Williams.1992`. (Si
$g$ también depende directamente de $\boldsymbol\theta$, la regla del producto
añade el término
$\mathbb{E}[\nabla_{\boldsymbol\theta}g(X,\boldsymbol\theta)]$).

<!--en:20003492-->
Como el score tiene media cero, podemos restar a $g(X)$ cualquier **nivel de
referencia** (baseline) constante $b$ (independiente de $x$) sin
sesgar el estimador (:numref:`sec_baselines`):
$\mathbb{E}[(g(X)-b)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]=\mathbb{E}[g(X)\nabla_{\boldsymbol\theta}\log p_{\boldsymbol\theta}(X)]$.
Una buena elección de $b$ puede reducir considerablemente la varianza de la
estimación.

<!--en:973453ba-->
### El estimador por reparametrización

<!--en:bccdef04-->
La segunda identidad devuelve a la muestra la memoria de $\boldsymbol\theta$. A
menudo, una muestra de $p_{\boldsymbol\theta}$ se puede generar mediante una
transformación determinista $x=T_{\boldsymbol\theta}(\mathbf z)$ aplicada a una
variable de ruido auxiliar $\mathbf z\sim q$ cuya distribución no depende de
$\boldsymbol\theta$. Por ejemplo, una variable aleatoria normal
$\mathcal N(\mu,\sigma^2)$ es solo $\mu+\sigma z$ con $z\sim\mathcal N(0,1)$.
Al reescribir la esperanza como una integral sobre $\mathbf z$, se elimina por
completo $\boldsymbol\theta$ de la densidad, de modo que el intercambio produce
la **identidad de reparametrización**:

<!--en:aeefe2e5-->
En lugar de derivar la densidad, este estimador deriva directamente a través de
la muestra: la diferenciación automática sigue el camino desde
$\boldsymbol\theta$ hasta $g$ pasando por $T_{\boldsymbol\theta}$. Conocido
como el *truco de reparametrización*, es la forma en que los autocodificadores
variacionales retropropagan a través de variables latentes gaussianas
:cite:`Kingma.Welling.2014,rezende2014stochastic`. El estimador en sí es más
antiguo: la bibliografía sobre simulación ya lo empleaba con los nombres de
derivada por trayectoria y de perturbación infinitesimal
:cite:`Mohamed.Rosca.Figurnov.ea.2020`. Para aplicarlo de forma válida se
requiere que $T_{\boldsymbol\theta}$ sea diferenciable respecto a
$\boldsymbol\theta$, que $g$ sea diferenciable a lo largo de la trayectoria
(basta con que $g$ sea lipschitziana cuando $X$ tiene una densidad continua) y
que exista una cota dominante integrable para el intercambio. Observemos que
nunca aparece ningún término de frontera, aunque el soporte de $X$ se desplace
con $\boldsymbol\theta$, porque la integral se toma sobre $\mathbf z$, cuya
densidad $q$ permanece fija.

<!--en:a7c17d2f-->
El requisito de diferenciabilidad sobre $g$ no es un tecnicismo que podamos
pasar por alto. Consideremos la función escalón $g(x)=\mathbf{1}(x>0)$, que
vale $1$ para $x$ positivo y $0$ en caso contrario, con $X=\theta+z$. La
esperanza exacta $\mathbb{E}[g(X)]=P(z>-\theta)$ tiene derivada
$\varphi(\theta)=e^{-\theta^2/2}/\sqrt{2\pi}$, que vale aproximadamente $0.13$
en $\theta=1.5$. Sin embargo, la muestra por reparametrización
$\partial_\theta\mathbf{1}(\theta+z>0)$ es $0$ para todo $z$ salvo en el único
punto $z=-\theta$ (un suceso de probabilidad cero), de modo que el estimador
por reparametrización devuelve $0$ con probabilidad $1$. En cambio, la muestra con la
función score $\mathbf{1}(x>0)\,z$ tiene esperanza
$\int_{-\theta}^\infty z\,\varphi(z)\,dz=\bigl[-\varphi(z)\bigr]_{-\theta}^\infty=\varphi(\theta)$
y recupera la derivada exacta. Como el estimador con la función score nunca deriva
a través de $g$ ni del paso de muestreo, se aplica igual de bien a pérdidas
discontinuas y a distribuciones discretas como las elecciones de Bernoulli o
categóricas, donde no existe ningún camino diferenciable desde
$\boldsymbol\theta$ hasta la muestra.

<!--en:083e36f9-->
### Comparación de los dos estimadores

<!--en:1ad6927b-->
Ya disponemos de dos estimadores insesgados de la misma derivada, y nuestro
ejemplo a lo largo de la sección, $\ell(\theta)=\mathbb{E}[X^2]$ con
$X=\theta+z$, es lo bastante sencillo como para calcular la varianza de ambos a
mano. En el estimador por reparametrización, una sola muestra aporta
$\partial_\theta(\theta+z)^2 = 2X$, cuya varianza es $\textrm{Var}(2X)=4$. En
el estimador con la función score, el score de la familia normal de localización es
$\partial_\theta\log p_\theta(X)=X-\theta=z$, por lo que una muestra aporta
$X^2z$, o $(X^2-b)z$ si se usa un nivel de referencia $b$. Para hallar la
varianza de $X^2z$, utilizamos los momentos de la normal estándar
$\mathbb{E}[z^2]=1$, $\mathbb{E}[z^4]=3$ y $\mathbb{E}[z^6]=15$, todos los
cuales se deducen de la identidad de Stein
$\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$
(:numref:`subsec_mdl-integration-by-parts`). Por simetría, todas las potencias
impares de $z$ se anulan en el segundo momento:

<!--en:e07e4c80-->
Al restar el cuadrado de la media, $(2\theta)^2$, queda una varianza de
$\theta^4+14\theta^2+15$. El nivel de referencia constante que minimiza la
varianza resulta ser $b^\star=\theta^2+3$, lo que reduce la varianza a
$8\theta^2+6$ (ejercicio :exref:`ex_mdl-integral-calculus-quartic-estimators`).
En $\theta=1.5$, las tres desviaciones estándar por muestra son $2$ para el
estimador por reparametrización, $7.18$ para el estimador simple con la función score y
$4.90$ para el estimador con la función score y el nivel de referencia óptimo.
Aunque el nivel de referencia ayuda notablemente, no logra cerrar la brecha
para esta pérdida, ya que $8\theta^2+6>4$ para todo $\theta$.

<!--en:ebeef0a1-->
Pongamos a prueba las tres predicciones en forma cerrada en una sola simulación
de Monte Carlo. Como la derivada por reparametrización es solo $2x_i$, ni siquiera
necesitamos diferenciación automática aquí. Si el álgebra es correcta, las tres
desviaciones estándar muestrales deberían situarse cerca de $2$, $7.18$ y
$4.90$, y cada media muestral debería quedar a unos pocos errores estándar
$\mathrm{sd}/\sqrt n$ de la derivada exacta $3$.

<!--en:e2d6216f-->
En ejecuciones habituales, las tres medias se sitúan a un par de errores
estándar de $3$, y las desviaciones estándar empíricas coinciden con las
predicciones en forma cerrada salvo un pequeño porcentaje. Para un presupuesto
fijo de muestras, la estimación por reparametrización es unas $3.6$ veces más exacta
que la estimación simple con la función score; de forma equivalente, el estimador
simple con la función score necesita aproximadamente trece veces más muestras para
alcanzar la misma precisión.

<!--en:725435cb-->
Sin embargo, sería un error concluir que el estimador por reparametrización tiene
siempre menor varianza. Consideremos una pérdida oscilante
$g(x)=\sin(\omega x)$, para la cual la derivada exacta de la esperanza es
$\omega\cos(\omega\theta)e^{-\omega^2/2}$. La muestra por reparametrización
$\omega\cos(\omega X)$ crece con la frecuencia $\omega$ y tiene una desviación
estándar cercana a $\omega/\sqrt2$, mientras que la muestra con la función score
$\sin(\omega X)\,z$ tiene una desviación estándar de como máximo
$\sqrt{\mathbb{E}[z^2]}=1$ porque $|\sin|\le1$. Siempre que un integrando
oscile rápidamente, su derivada puede ser enorme aunque sus valores permanezcan
acotados. Comparemos ambos estimadores en $\omega=1$ y $\omega=3$ con
las muestras ya extraídas.

<!--en:c418b70d-->
Incluso en $\omega=1$, el estimador con la función score ya presenta la menor
dispersión (aproximadamente $0.5$ frente a $0.7$), y en $\omega=3$ gana por un
factor de tres (aproximadamente $0.7$ frente a $2.1$). Ambas medias muestrales
coinciden con las derivadas exactas dentro de un margen de unos pocos errores
estándar.

<!--en:c9dee437-->
Ninguno de los dos estimadores domina en todos los problemas. El estimador por
reparametrización deriva $g$, por lo que su varianza crece cuando $g'$ es grande; el
estimador con la función score multiplica $g$ por el score, por lo que su varianza
crece cuando la propia $g$ es grande. En ambos casos, la desviación estándar por
muestra $\sigma$ determina cuántas muestras se necesitan para lograr una
exactitud dada. Como $\sigma$ también depende de la distribución de la que
extraemos muestras, elegir una distribución propuesta que reduzca $\sigma$
conduce directamente al muestreo por importancia, que abordaremos en la
:numref:`sec_mdl-bayesian-computation`.

<!--en:30ac03ff-->
## Resumen

<!--en:d111d520-->
Cuando los parámetros de un modelo rigen la distribución de sus muestras, es
necesario reescribir el gradiente de una pérdida esperada como una esperanza
antes de poder estimarlo mediante muestreo de Monte Carlo. Ambas formas de
hacerlo introducen la derivada dentro de la integral, un paso que requiere una
cota dominante integrable y, siempre que los límites de integración varíen con
el parámetro, los términos de frontera de la regla de Leibniz. La identidad de
la función score deriva la log-densidad; sirve para pérdidas arbitrarias $g$ y
variables aleatorias discretas, aunque sus muestras escalan con la magnitud de
$g$ y pueden resultar ruidosas sin un buen nivel de referencia. La identidad
de reparametrización deriva a través de una muestra reparametrizada; requiere que
$g$ sea diferenciable y suele lograr, aunque no siempre, una varianza mucho
menor. Dado que ambos estimadores tienen una raíz del error cuadrático medio
igual a $\sigma/\sqrt n$ (:numref:`subsec_mdl-monte-carlo`), la desviación
estándar $\sigma$ de una sola muestra determina cuál resulta preferible para un
problema dado.

<!--en:2294243a-->
## Ejercicios

<!--en:dff04ff2-->
1. **Un soporte móvil.** Sea $X$ uniforme en $[0,\theta]$ con
   $\theta>0$, de modo que
   $\ell(\theta)=\mathbb{E}[X^2]=\int_0^\theta \tfrac{x^2}{\theta}\,dx=\tfrac{\theta^2}{3}$
   y $\ell'(\theta)=\tfrac{2\theta}{3}$.
    1. Derive $\ell$ con la regla de Leibniz de la :eqref:`eq_mdl-leibniz`.
       ¿Qué parte del resultado produce el intercambio directo de la
       :eqref:`eq_mdl-diff-under-integral` y qué parte omite?
    1. En el soporte, $\log p_\theta(x)=-\log\theta$. Calcule la
       esperanza del estimador con la función score
       $X^2\,\partial_\theta\log p_\theta(X)$
       de la :eqref:`eq_mdl-score-function-gradient`. A continuación, sea $g$
       continua en $[0,\infty)$. Demuestre que la media de
       $g(X)\,\partial_\theta\log p_\theta(X)$ es igual al intercambio directo
       de la :eqref:`eq_mdl-diff-under-integral` aplicado a
       $\mathbb{E}[g(X)]=\int_0^\theta g(x)\,p_\theta(x)\,dx$. ¿Cuál es su
       sesgo como estimación de $\frac{d}{d\theta}\mathbb{E}[g(X)]$, en función
       de $g(\theta)$ y $\theta$?
    1. Escriba $X=\theta U$ con $U$ uniforme en $[0,1]$ y calcule la
       esperanza del estimador por reparametrización
       de la :eqref:`eq_mdl-pathwise-gradient`. ¿Por qué no necesita ningún
       término de frontera, aunque el soporte de $X$ se desplace con $\theta$?
   :exlabel:`ex_mdl-integral-calculus-moving-support`

<!--en:65cfcb7c-->
1. [code] **Varianza del estimador para una función cuártica.** ● Sea
   $X\sim\mathcal N(\theta,1)$, escriba $X=\theta+z$ y sea
   $s(X)=\partial_\theta\log p_\theta(X)=z$ el score.
    1. Tome $g(X)=X^4$, de modo que
       $\frac{d}{d\theta}\mathbb{E}[X^4]=4\theta^3+12\theta$. Deduzca el
       estimador por reparametrización de una sola muestra a partir de la
       :eqref:`eq_mdl-pathwise-gradient` y el estimador con la función score de una
       sola muestra a partir de la :eqref:`eq_mdl-score-function-gradient`.
       Utilice la identidad del ejercicio
       :exref:`ex_mdl-integral-calculus-gaussian-normalizers` (b) para
       demostrar que ambos tienen media $4\theta^3+12\theta$.
    1. Para un nivel de referencia constante $b$, demuestre que la varianza de
       $(g(X)-b)\,s(X)$ se minimiza con
       $b^\star=\mathbb{E}[g(X)s(X)^2]/\mathbb{E}[s(X)^2]$. Para $g(X)=X^2$,
       demuestre que $b^\star=\theta^2+3$ y use $\mathbb{E}[z^2]=1$,
       $\mathbb{E}[z^4]=3$ y $\mathbb{E}[z^6]=15$ para deducir las tres
       varianzas $4$, $\theta^4+14\theta^2+15$ y $8\theta^2+6$ que cita el
       texto.
    1. Evalúe $b^\star$ para $g(X)=X^4$. Con $10^6$ muestras en
       $\theta\in\{0,1,2\}$, estime las desviaciones estándar del
       estimador por reparametrización, del estimador con la función score y del
       estimador con la función score y nivel de referencia. ¿Para qué $\theta$
       es mayor la mejora del nivel de referencia? ¿Llega alguna vez a cerrar
       la brecha con el estimador por reparametrización? Explique el orden obtenido a
       partir de las magnitudes de $g'$ y de $g$.
    1. Tome $g(x)=\mathbf{1}(x>0)$ en $\theta=1.5$. El texto muestra que el
       estimador por reparametrización es $0$ para casi toda muestra, mientras que el
       estimador con la función score $\mathbf{1}(x>0)\,z$ tiene la media correcta
       $\varphi(\theta)=0.1295$. Compruebe ambos resultados mediante simulación.
   :exlabel:`ex_mdl-integral-calculus-quartic-estimators`

<!--en:912fec6b-->
1. [extended] **Gradientes a través del lanzamiento de una moneda.** ●● Cuando
   $x$ es una elección discreta no existe ningún camino diferenciable de
   $\theta$ a la muestra, de modo que tampoco existe el estimador por reparametrización.
   Las relajaciones continuas como Gumbel-softmax
   :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` crean un sustituto
   diferenciable, y los estimadores straight-through
   :cite:`Bengio.Leonard.Courville.2013` utilizan la muestra discreta en la
   pasada hacia adelante y el sustituto en la pasada hacia atrás; ambos presentan
   sesgo respecto a la función objetivo original. Este problema mide ese
   sesgo. :citet:`Tucker.Mnih.Maddison.ea.2017` lo ilustran en un problema de
   juguete. Una única variable de Bernoulli $b\in\{0,1\}$ satisface
   $P(b=1)=\sigma(\theta)$ para un logit $\theta$, y la función objetivo es
   $\ell(\theta)=\mathbb{E}[(b-t)^2]$ con valor objetivo $t=0.45$. Sea $U$
   uniforme en $(0,1)$, sea $\zeta=\log U-\log(1-U)$ y, para una temperatura
   $\tau>0$, sea $z=\sigma\bigl((\theta+\zeta)/\tau\bigr)$, el caso de dos
   clases de la relajación Gumbel-softmax.
    1. Calcule $\ell(\theta)$ y $\ell'(\theta)$ en forma cerrada. ¿Qué
       probabilidad $\sigma(\theta)$ minimiza $\ell$? ¿La alcanza algún valor
       finito de $\theta$?
    1. Demuestre que $b=\mathbf{1}(z>\tfrac12)$ satisface
       $P(b=1)=\sigma(\theta)$ para todo $\tau$.
    1. Implemente tres estimadores de $\ell'(\theta)$ de una sola muestra:
       REINFORCE de la :eqref:`eq_mdl-score-function-gradient` con el nivel de
       referencia $\ell(\theta)$; el estimador relajado
       $\frac{d}{d\theta}(z-t)^2$; y el estimador straight-through
       $2(b-t)\frac{dz}{d\theta}$, que usa la muestra discreta en la pérdida y
       la muestra relajada en la derivada. Tabule la media y la desviación
       estándar de cada estimador frente a $\ell'(\theta)$ para
       $\theta\in\{-2,0,2\}$ y $\tau\in\{1,0.5,0.1\}$. ¿Cómo depende el sesgo
       de cada estimador de $\theta$ y $\tau$?
    1. Ejecute el descenso de gradiente estocástico sobre $\theta$ a partir de
       $\theta=0$, con tamaño de paso $1$ durante $5000$ pasos, con REINFORCE y
       con los estimadores relajado y straight-through para cada $\tau$,
       sustituyendo el nivel de referencia de REINFORCE por una media móvil
       exponencial de las pérdidas pasadas. Represente gráficamente
       $\ell(\theta)$ a lo largo de cada ejecución. Calcule la función objetivo
       relajada $R_\tau(\theta)=\mathbb{E}[(z-t)^2]$ mediante cuadratura sobre
       $U$, y compare su minimizador con los valores de $\theta$ en los que se
       estabilizan las ejecuciones con el estimador relajado. ¿Qué compromiso
       entre sesgo y varianza introduce reducir $\tau$ en el estimador
       relajado?
   :exlabel:`ex_mdl-integral-calculus-coin-flip`

<!--en:bc62d015-->
[Discusiones](https://d2l.discourse.group/t/36878)

<!--en:bc41bda6-->
Esperanzas y sus gradientes<br>**derivación bajo el signo integral · regla de Leibniz · función score (REINFORCE) · estimador por reparametrización · compromisos de varianza**

<!--en:7bf6c776-->
::: {.slide title="Cuando los parámetros rigen la distribución de muestreo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ddd904f1-->
- **Dónde aparece el muestreo parametrizado:** Los VAE muestrean códigos latentes $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}_{\boldsymbol{\theta}}, \operatorname{diag}(\boldsymbol{\sigma}_{\boldsymbol{\theta}}^2))$ y las políticas de RL muestrean acciones $a \sim \pi_{\boldsymbol{\theta}}(a \mid s)$.

<!--en:d5c84a15-->
- **El obstáculo de la ruptura del grafo:** Una muestra sin procesar $x_i \sim p_{\boldsymbol{\theta}}$ es solo un número sin grafo computacional que la vincule a $\boldsymbol{\theta}$.

<!--en:c2bd7d0a-->
- **Ejemplo de referencia:** Para $X \sim \mathcal{N}(\theta, 1)$ y $\ell(\theta) = \mathbb{E}[X^2] = \theta^2 + 1$, la pendiente verdadera en $\theta = 1.5$ es $\ell'(1.5) = 2\theta = 3$.

<!--en:9d932056-->
::: {.slide title="Esperanzas como integrales y error de Monte Carlo"}

<!--en:c645f0a9-->
[Fundamentos]{.kicker}

<!--en:57ff7198-->
- **Esperanza como integral:** $\mathbb{E}_{X \sim p}[g(X)] = \int_{\mathcal{X}} g(x)p(x)\,dx$, aproximada mediante $\hat{\mu}_n = \frac{1}{n}\sum_{i=1}^n g(x_i)$.

<!--en:e33e26cd-->
- **RMSE independiente de la dimensión ($\sigma/\sqrt{n}$):** La raíz del error cuadrático medio escala como $\sigma/\sqrt{n}$ con independencia de la dimensión $d$.

<!--en:b0ca989b-->
- **El criterio de comparación:** La eficiencia muestral de cualquier estimador insesgado del gradiente viene determinada por su desviación estándar por muestra $\sigma$.

<!--en:7ecd8cca-->
::: {.slide title="Derivación bajo el signo integral: el intercambio"}

<!--en:cd018cc7-->
[Intercambio de límites]{.kicker}

<!--en:cf13888c-->
- **El intercambio interior:** En un soporte fijo $\mathcal{X}$, $\frac{d}{d\theta}\int_{\mathcal{X}} f(x, \theta)\,dx = \int_{\mathcal{X}} \frac{\partial f}{\partial\theta}(x, \theta)\,dx$.

<!--en:2a64fffd-->
- **Condiciones de regularidad:** Continuidad conjunta de $\partial_\theta f$ en un intervalo acotado $[a, b]$, más una cota dominante integrable $|\partial_\theta f(x, \theta')| \le M(x)$ en el dominio no acotado $\mathbb{R}$ (que cumplen las colas gaussianas).

<!--en:a816b28d-->
::: {.slide title="Log-integral-exp e inclinación en familias exponenciales"}

<!--en:995312ec-->
[Función softmax continua]{.kicker}

<!--en:30a12eb6-->
- **Derivada de la log-partición:** Derivar $\log\int e^{\theta x}p(x)\,dx$ mediante el intercambio produce la esperanza inclinada $\mathbb{E}_{X \sim \tilde{p}_\theta}[X]$ bajo $\tilde{p}_\theta(x) \propto e^{\theta x}p(x)$.

<!--en:e84b7451-->
- **Comprobación con la normal estándar:** Para $Z \sim \mathcal{N}(0, 1)$, $\log\mathbb{E}[e^{\theta Z}] = \tfrac{1}{2}\theta^2$ tiene derivada $\theta$, que coincide con la media de $\tilde{p}_\theta = \mathcal{N}(\theta, 1)$.

<!--en:d1c13cdb-->
::: {.slide title="La regla de Leibniz: límites de integración móviles"}

<!--en:9f17d24d-->
[Soporte móvil]{.kicker}

<!--en:8e640428-->
- **Cambio interior y barrido de fronteras:** Cuando $a(\theta)$ y $b(\theta)$ se desplazan con $\theta$, el área total cambia tanto porque la curva del integrando se desplaza verticalmente ($\int_a^b \partial_\theta f\,dx$) como porque los extremos barren horizontalmente ($f(b,\theta)b' - f(a,\theta)a'$).

<!--en:1ebebf63-->
- **Demostración con la regla de la cadena en varias variables (§{sec_mdl-chain-rule-graphs}):** Definir $H(\alpha, \beta, \theta) = \int_\alpha^\beta f(x, \theta)\,dx$. Por el teorema fundamental del cálculo, $\partial_\beta H = f(\beta, \theta)$ y $\partial_\alpha H = -f(\alpha, \theta)$, mientras que el intercambio en el intervalo acotado da $\partial_\theta H = \int_\alpha^\beta \partial_\theta f\,dx$. Al evaluar $\frac{d}{d\theta}H(a(\theta), b(\theta), \theta)$ se suman los tres productos por camino.

<!--en:dc8fa72c-->
::: {.slide title="Por qué ignorar los términos de frontera invierte el signo"}

<!--en:66bdb56c-->
[Riesgo del soporte móvil]{.kicker}

<!--en:d003adf3-->
- **Media de la uniforme en $(0, \theta)$:** $\mathbb{E}[X] = \int_0^\theta \frac{x}{\theta}\,dx = \frac{\theta}{2}$ tiene derivada verdadera $+\frac{1}{2}$.

<!--en:be336091-->
- **El intercambio directo da el signo equivocado:** Derivar solo en el interior da $\int_0^\theta -\frac{x}{\theta^2}\,dx = -\frac{1}{2}$.

<!--en:31bec4da-->
- **Término de frontera de Leibniz:** Sumar el barrido del extremo superior $f(\theta, \theta)b'(\theta) = 1 \cdot 1 = +1$ restituye $-\frac{1}{2} + 1 = +\frac{1}{2}$.

<!--en:fd48abe7-->
::: {.slide title="Por qué no se puede muestrear la derivada de la densidad"}

<!--en:c0dd27ee-->
[El obstáculo de Monte Carlo]{.kicker}

<!--en:ba7c2eb4-->
- **$\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)$ no es una densidad:** En $\int g(x)\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}(x)\,dx$, $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}}$ toma valores negativos y su integral es $\mathbf{0}$.

<!--en:053f5925-->
- **Dos salidas para volver a una esperanza:**
  1. *Función score:* Multiplicar y dividir por $p_{\boldsymbol{\theta}}(x)$ ($\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$).
  2. *Por reparametrización:* Cambiar de variable a $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ con $\mathbf{z} \sim q(\mathbf{z})$.

<!--en:7e2b12f1-->
::: {.slide title="El truco de la derivada logarítmica y la función score"}

<!--en:72fb7940-->
[Identidad de la función score]{.kicker}

<!--en:7a4b0e9f-->
- **Identidad REINFORCE:** Al usar $\nabla_{\boldsymbol{\theta}}p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}}\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}$ se obtiene $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)]$.

<!--en:9189fde2-->
- **Score de media cero:** En soporte fijo, $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ (para $\mathcal{N}(\theta, 1)$, $s_\theta(X) = X - \theta = Z$).

<!--en:45f7cbbd-->
- **Generalidad:** Nunca deriva $g(x)$, por lo que funciona con acciones discretas y recompensas de caja negra.

<!--en:b6c73342-->
::: {.slide title="Reducción de varianza con niveles de referencia como variables de control"}

<!--en:f3d2f84c-->
[Sustracción de un nivel de referencia]{.kicker}

<!--en:18cf286f-->
- **Sustracción insesgada del nivel de referencia:** Como $\mathbb{E}[s_\theta(X)] = 0$, sustituir $g(X)$ por $g(X) - b$ no altera la media para ninguna constante $b$.

<!--en:25e62144-->
- **Nivel de referencia constante óptimo:** $b^\star = \frac{\mathbb{E}[g(X)s_\theta(X)^2]}{\mathbb{E}[s_\theta(X)^2]}$ ($= \theta^2 + 3$ para $g(X) = X^2$), lo que reduce la varianza de $O(\theta^4)$ a $8\theta^2 + 6 = O(\theta^2)$.

<!--en:137c921f-->
::: {.slide title="El estimador por reparametrización"}

<!--en:73f03067-->
[Derivación a través de muestras]{.kicker}

<!--en:a38b4a2f-->
- **Reparametrización ($X = T_{\boldsymbol{\theta}}(\mathbf{z})$, $\mathbf{z} \sim q$):** Cambiar de variable a un ruido $\mathbf{z}$ independiente de los parámetros da $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z} \sim q}[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))]$.

<!--en:cb4c414d-->
- **Regla de la cadena directa a través de $g$:** Para $\mathbf{x} = \boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z}$, la retropropagación deriva $g(\boldsymbol{\mu} + \boldsymbol{\sigma}\odot\mathbf{z})$ directamente con baja varianza.

<!--en:43e28602-->
::: {.slide title="Cuándo falla la reparametrización: pérdidas escalón y elecciones discretas"}

<!--en:ff8d5f64-->
[Frontera de diferenciabilidad]{.kicker}

<!--en:acea94ab-->
- **Pérdida escalón $g(x) = \mathbf{1}(x > 0)$ en $\theta = 1.5$:** La derivada verdadera de $\Phi(\theta)$ es $\varphi(1.5) \approx 0.1295$.

<!--en:be87e9a8-->
- **El estimador por reparametrización devuelve $0$ casi seguramente:** El escalón $\theta \mapsto \mathbf{1}(\theta + z > 0)$ es plano en todas partes salvo en el salto de probabilidad cero $z = -\theta$.

<!--en:9012c708-->
- **La función score acierta:** $\mathbb{E}[\mathbf{1}(\theta + Z > 0)Z] = \varphi(\theta) \approx 0.1295$.

<!--en:e220ec5d-->
::: {.slide title="Comparación analítica de varianzas en E[X²]"}

<!--en:e8a496ed-->
[Cálculo exacto de momentos]{.kicker}

<!--en:4f532f01-->
- **Varianzas exactas para $\ell(\theta) = \mathbb{E}[X^2]$ en $\theta = 1.5$:**
  - *Por reparametrización ($2X$):* $\operatorname{Var} = 4 \implies \sigma = 2.000$.
  - *Función score + nivel de referencia ($b^\star = \theta^2+3$):* $\operatorname{Var} = 8\theta^2+6 \implies \sigma = 4.899$.
  - *REINFORCE simple ($X^2 Z$):* $\operatorname{Var} = \theta^4+14\theta^2+15 \implies \sigma = 7.181$ (varianza $12.9\times$ mayor).

<!--en:86fef3fb-->
::: {.slide title="Verificación de Monte Carlo: reparametrización frente a REINFORCE"}

<!--en:a55ebaca-->
[Benchmark empírico]{.kicker}

<!--en:026d42ef-->
Extraer $n = 200{,}000$ muestras en $\theta = 1.5$ confirma que los tres estimadores son insesgados para $\ell'(1.5) = 3.0000$ y reproduce las desviaciones estándar teóricas exactas $2.000$, $7.181$ y $4.899$:

<!--en:038e4738-->
::: {.slide title="Cuando la función score supera a la reparametrización: pérdidas de oscilación rápida"}

<!--en:a0923fa5-->
[Régimen de alta frecuencia]{.kicker}

<!--en:bdacecc5-->
¿Tiene siempre el estimador por reparametrización menor varianza que el estimador con la función score? **No.** Sea la pérdida oscilante $g(x) = \sin(\omega x)$, donde $\frac{d}{d\theta}\mathbb{E}[\sin(\omega X)] = \omega\cos(\omega\theta)e^{-\omega^2/2}$:

<!--en:164bbae1-->
- **La varianza por reparametrización escala con $|g'|^2 = O(\omega^2)$:** Una muestra por reparametrización es $\omega\cos(\omega X)$, cuya desviación estándar crece linealmente con la frecuencia como $\approx \omega/\sqrt{2}$.

<!--en:6e3c9384-->
- **La varianza con la función score está acotada por $|g|^2 \le 1$:** Una muestra del score es $\sin(\omega X)\,Z$; como $|\sin(\omega X)| \le 1$, su segundo momento es como máximo $\mathbb{E}[Z^2] = 1$, sin importar cuánto crezca $\omega$.

<!--en:2376a307-->
::: {.slide title="Guía de decisión: elección de un estimador del gradiente"}

<!--en:5d233c39-->
[Compromisos de diseño]{.kicker}

<!--en:0498280d-->
| Propiedad / requisito | Función score (REINFORCE) | Por reparametrización | Relajado / straight-through (p. ej., Gumbel-Softmax) |

<!--en:e17bf90c-->
| **Fórmula principal** | $g(X)\,\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)$ | $\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))$ $= \mathbf{J}_{T}^\top \nabla_x g$ | Derivar el sustituto suave $z_\tau = \sigma((\theta+\zeta)/\tau)$ |

<!--en:f363d4a4-->
| **¿Requiere $g$ diferenciable?** | **No** (funciona con escalones y recompensas de caja negra) | **Sí** ($g$ debe ser diferenciable o lipschitziana) | **Sí** (la pérdida sustituta debe ser diferenciable) |

<!--en:7d373e79-->
| **¿Admite $X$ discreto?** | **Sí** (Bernoulli, acciones categóricas) | **No** (no hay trayectoria continua $T_{\boldsymbol{\theta}}(\mathbf{z})$) | **Sí** (aproxima la elección discreta a temperatura $\tau$) |

<!--en:3c989dd4-->
| **Sesgo** | **Insesgado** (con soporte fijo) | **Insesgado** (para $g$ suave) | **Sesgado** (el sesgo disminuye cuando $\tau \to 0$, la varianza se dispara) |

<!--en:30aea8c3-->
| **Varianza por muestra** | Escala con $\|g(X)\|^2$ (requiere nivel de referencia $b$) | Escala con $\|\nabla_x g(X)\|^2$ (baja para $g$ suave) | Controlada por la temperatura $\tau$ (compromiso entre sesgo y varianza) |

<!--en:62658bfe-->
::: {.slide title="Repaso de conceptos: derivación de esperanzas"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:02d1b095-->
Resolver estas tres preguntas sobre la regla de Leibniz y los estimadores con la función score y por reparametrización:

<!--en:14ca7ad6-->
1. **Sesgo por soporte móvil:** Para $X \sim \mathrm{Uniform}(0, \theta)$ con densidad $p_\theta(x) = 1/\theta$ en $[0, \theta]$, el score es $\partial_\theta \log(1/\theta) = -1/\theta$. ¿Qué valor da en esperanza el estimador con la función score $X^2 \partial_\theta \log p_\theta(X)$ para $\ell(\theta) = \mathbb{E}[X^2] = \theta^2/3$, y por qué no coincide con $\ell'(\theta) = 2\theta/3$?

<!--en:fae67e1c-->
2. **Reparametrización de Uniform$(0, \theta)$:** ¿Cómo se puede reparametrizar $X \sim \mathrm{Uniform}(0, \theta)$ usando $U \sim \mathrm{Uniform}(0, 1)$ para que el estimador por reparametrización dé la derivada exacta insesgada $\ell'(\theta) = 2\theta/3$ sin término de frontera?

<!--en:5999e77b-->
3. **Comparación de varianzas en alta dimensión:** Si $g(\mathbf{x}) = \|\mathbf{x}\|_2^2$ para $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \mathbf{I}_d)$, ¿cómo escalan con la dimensión $d$ las magnitudes de $g(\mathbf{X})$ (que interviene en REINFORCE) y de $\nabla_{\mathbf{x}} g(\mathbf{X}) = 2\mathbf{X}$ (que interviene en el estimador por reparametrización)?

<!--en:b908ffa6-->
::: {.slide title="Repaso de conceptos: derivación de esperanzas (cont.)"}

<!--en:b6d9a92f-2-->
[Repaso y práctica]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:9f92ab87-->
1. $\mathbb{E}[X^2(-1/\theta)] = -\frac{1}{\theta}\frac{\theta^2}{3} = -\frac{\theta}{3}$, lo que equivale al intercambio interior directo $\int_0^\theta x^2 \partial_\theta(1/\theta)\,dx$ y omite el término de frontera superior de Leibniz $f(\theta, \theta)b'(\theta) = \theta^2(1/\theta)(1) = +\theta$ ($-\frac{\theta}{3} + \theta = +\frac{2\theta}{3}$).

<!--en:06a74c08-->
2. Escribir $X = T_\theta(U) = \theta U$ sobre el soporte fijo $U \in [0, 1]$: el estimador por reparametrización es $\partial_\theta(\theta U)^2 = 2\theta U^2$, cuya esperanza es $2\theta\mathbb{E}[U^2] = 2\theta(\tfrac{1}{3}) = \frac{2\theta}{3}$.

<!--en:0bc27b7f-->
3. La pérdida escalar $g(\mathbf{X}) = \sum_{j=1}^d X_j^2 = O(d)$ multiplica las $d$ coordenadas del vector score, por lo que la varianza de REINFORCE crece como $O(d^2)$ (o $O(d)$ con un nivel de referencia), mientras que la derivada por reparametrización de la coordenada $k$ es $2X_k$, con varianza $O(1)$ independiente de $d$.

<!--en:f477f248-->
::: {.slide title="Resumen: herramientas para gradientes de esperanzas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:b61503d9-->
| Regla / estimador | Identidad matemática | Condiciones y comportamiento de la varianza |

<!--en:ed8ed366-->
| **Intercambio interior** | $\frac{d}{d\theta}\int f(x,\theta)\,dx = \int \frac{\partial f}{\partial \theta}(x,\theta)\,dx$ | Límites fijos; $\partial_\theta f$ continua y cota dominante integrable |

<!--en:03bb6f7f-->
| **Regla de frontera de Leibniz** | $\frac{d}{d\theta}\int_{a(\theta)}^{b(\theta)} f\,dx = \int_a^b \partial_\theta f\,dx + f(b,\theta)b' - f(a,\theta)a'$ | Necesaria cuando los límites de integración o el soporte se desplazan con $\theta$ |

<!--en:165e5227-->
| **Log-integral-exp** | $\frac{d}{d\theta}\log\int e^{\theta x}p(x)\,dx = \mathbb{E}_{\tilde{p}_\theta}[X]$ ($\tilde{p}_\theta \propto e^{\theta x}p$) | Equivalente continuo de $\nabla\operatorname{LSE}(\mathbf{z}) = \operatorname{softmax}(\mathbf{z})$ |

<!--en:e8962950-->
| **Función score (REINFORCE)** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{p_{\boldsymbol{\theta}}}\bigl[(g(X)-b)\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)\bigr]$ | Funciona con $g$ discontinua y $X$ discreto; la varianza escala con $\|g-b\|^2$ |

<!--en:0fd2db34-->
| **Nivel de referencia óptimo $b^\star$** | $b^\star = \mathbb{E}[g(X)s_\theta(X)^2] / \mathbb{E}[s_\theta(X)^2]$ | Insesgado porque $\mathbb{E}[\nabla_{\boldsymbol{\theta}}\log p_{\boldsymbol{\theta}}(X)] = \mathbf{0}$ con soporte fijo |

<!--en:763f7804-->
| **Por reparametrización** | $\nabla_{\boldsymbol{\theta}}\mathbb{E}_{p_{\boldsymbol{\theta}}}[g(X)] = \mathbb{E}_{\mathbf{z}\sim q}\bigl[\nabla_{\boldsymbol{\theta}}g(T_{\boldsymbol{\theta}}(\mathbf{z}))\bigr]$ | Requiere $g$ suave y $X = T_{\boldsymbol{\theta}}(\mathbf{z})$ continuo; la varianza escala con $\|\nabla g\|^2$ |
