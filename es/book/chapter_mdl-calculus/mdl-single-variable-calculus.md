<!--en:29e87049-->
# Cálculo de una variable

<!--en:0e6811d7-->
Todos los modelos de la parte de Fundamentos se entrenaron mediante descenso de gradiente. En cada paso, el optimizador evalúa la pérdida y su pendiente en los pesos actuales, desplaza ligeramente los pesos en sentido descendente y repite el proceso. Como nunca inspecciona la pérdida en ningún otro punto, cada paso descansa sobre una predicción local: se supone que la pendiente en el punto actual describe la pérdida a poca distancia. ¿Hasta qué punto es exacta esa predicción y qué tamaño de paso puede admitir con seguridad?

<!--en:18aef9f4-->
Un solo peso basta para ver qué forma tiene la respuesta. Consideremos un ejemplo de entrenamiento, un peso escalar $w$ y la pérdida logística $\ell(w)=\log(1+e^{-w})$. En $w=0$, la pérdida es $0.693147$ y su pendiente es $-\tfrac12$. Si desplazamos el peso a $w=0.1$, una recta que pase por $w=0$ con esa pendiente predice una pérdida de $0.693147-0.05=0.643147$. La pérdida real es $0.644397$, por lo que la predicción lineal solo se desvía en $0.00125$. Lo notable es que esa pequeña diferencia tiene una estructura sencilla: hasta los dígitos mostrados, es igual a $\tfrac12\cdot\tfrac14\cdot0.1^2$, donde el factor $\tfrac14$ mide con qué intensidad se curva la gráfica de $\ell$ en $w=0$. La pendiente genera la predicción, y la curvatura indica con qué rapidez se desvía esa predicción a medida que crece el paso. Deduciremos ambas constantes en breve, en cuanto dispongamos de las reglas de derivación.

<!--en:388165f1-->
En esta sección desarrollamos el modelo lineal local a partir de la primera derivada y lo extendemos, mediante la segunda derivada, a una parábola que también capta la curvatura. Tres resultados articulan el desarrollo: el teorema del valor medio, que conecta las pendientes puntuales con los cambios en intervalos; el resto de Lagrange, que acota el error tanto de la recta como de la parábola; y el lema de descenso, que convierte una cota sobre la curvatura en un tamaño de paso seguro y garantizado para el descenso de gradiente. También veremos el método de Newton y el vértice de $\mathrm{ReLU}$, donde no existe recta tangente pero la retropropagación (en inglés, backpropagation) debe devolver un número de todos modos. Aquí estudiamos todas estas ideas en una variable; su teoría de optimización multivariable corresponde al :numref:`chap_mdl-optimization`.

<!--en:983f1702-->
Anteriormente, la :numref:`sec_calculus` introdujo la derivada, enumeró las reglas de derivación y utilizó la diferenciación automática como herramienta práctica. Aquí repasamos brevemente esas reglas y nos centramos en las demostraciones, la intuición geométrica y las cotas de error. Si ya domina las reglas de derivación, puede pasar directamente a la :numref:`sec_mdl-mvt`. Una variable es el punto de partida natural porque toda pérdida multivariable la contiene: al mantener fijos todos los pesos de $\ell(w_1,\ldots,w_n)$ salvo $w_i$ se obtiene un corte unidimensional, y el cálculo de una variable es el estudio de tales cortes.

<!--en:2a77d3bc-->
A lo largo de esta sección tomaremos como ejemplo la función *softplus*, $s(x)=\log(1+e^{x})$. Es el corte de una variable $\log(e^0+e^x)$ de la función log-sum-exp que se emplea en todo este capítulo, y la pérdida logística anterior es solo $\ell(w)=s(-w)$.

<!--en:b08e5552-->
## La derivada

<!--en:5e2b1fe9-->
### El cociente de diferencias

<!--en:af2dbbe1-->
Si ampliamos lo suficiente la gráfica de una función suave $f$ cerca de un punto $x$, la curva se vuelve indistinguible de una recta (:numref:`fig_mdl-zoom-sequence`). La pendiente de esa recta es la derivada.

<!--en:5a188680-->
![La curva $\sin(x^x)$ cerca de $x_0=2$, mostrada en ventanas de semiancho $0.6$, $0.06$ y $0.006$. A medida que se reduce la ventana, la curva (trazo continuo) se vuelve indistinguible de su recta tangente (trazo discontinuo).](../img/mdl-cal-zoom-sequence.svg)

<!--en:05e03581-->
Para expresar esa pendiente de forma algebraica, seguimos la :numref:`sec_calculus` y partimos de la recta *secante* que pasa por $(x, f(x))$ y $(x+\epsilon, f(x+\epsilon))$. Su pendiente es el *cociente de diferencias* $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$. Conforme $\epsilon$ tiende a cero, la secante gira hacia la recta tangente (:numref:`fig_mdl-secant-to-tangent`).

<!--en:19e73bf2-->
![El cociente de diferencias es la pendiente de la secante que pasa por $(x, f(x))$ y $(x+\epsilon, f(x+\epsilon))$. Cuando $\epsilon \to 0$, esta pendiente se aproxima a la pendiente de la tangente $f'(x)$.](../img/mdl-cal-secant-to-tangent.svg)

<!--en:35157219-->
¿Cuán pequeño debe ser $\epsilon$ para que la pendiente de la secante sustituya de manera fiable a la de la tangente? Por desgracia, no existe un umbral universal: depende por completo de la función. Consideremos el polinomio $f(x) = x^2 + 1701(x-4)^3$, cuya pendiente verdadera en $x=4$ es $8$, y observemos con qué lentitud se estabiliza la pendiente de la secante al reducir $\epsilon$.

<!--en:46ce501a-->
En $\epsilon=0.1$, la pendiente de la secante es $25.11$, más del triple del límite verdadero, y los valores impresos solo se estabilizan cerca de $8$ cuando $\epsilon$ alcanza $0.001$. Al desarrollar $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ se ve por qué: el cociente de diferencias es igual a $8+\epsilon+1701\epsilon^2$, de modo que el término cúbico suma $17$ en $\epsilon=0.1$, pero solo $1.7\times10^{-7}$ en $\epsilon=10^{-5}$. El coeficiente elevado retrasa la aproximación al límite sin modificarlo. La diferenciación automática evita este problema por completo: nunca elige un $\epsilon$, sino que aplica directamente las reglas de derivación (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6ce719b2-->
### La derivada y la aproximación lineal

<!--en:93c5ea4e-->
La **derivada** de $f$ en $x$ es el límite de las pendientes de las secantes,

<!--en:24672212-->
siempre que este límite exista, en cuyo caso decimos que $f$ es *diferenciable* en $x$. Para el polinomio cúbico anterior, $f'(4)=8$. Escribimos $f'$ o $\frac{df}{dx}$, y $\frac{d}{dx}[\ldots]$ al derivar una expresión extensa. El límite también puede no existir, como ocurre con $|x|$ en $0$; volveremos sobre estos vértices en la :numref:`sec_mdl-tangent-fails`.

<!--en:314fa8f1-->
Resulta instructivo reordenar esta definición. Sea $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ el error de la predicción lineal; el límite de la :eqref:`eq_mdl-der_def` indica que $r(\epsilon)/\epsilon\to0$. Si denotamos por $o(\epsilon)$ cualquier cantidad $r(\epsilon)$ que cumpla $r(\epsilon)/\epsilon\to0$ cuando $\epsilon\to0$, obtenemos la **aproximación lineal**

<!--en:37f67a74-->
En términos sencillos, un pequeño paso $\epsilon$ modifica la salida en $\epsilon f'(x)$, salvo un error que se anula más rápido que $\epsilon$. También vale el recíproco: si $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$ para alguna constante $a$, entonces al dividir por $\epsilon$ y hacer que $\epsilon\to0$ se demuestra que $f$ es diferenciable en $x$ con $f'(x)=a$. Por tanto, el desarrollo de la :eqref:`eq_mdl-small_change` y el límite de la :eqref:`eq_mdl-der_def` contienen la misma información, y las demostraciones de las reglas de la suma y de la cadena se apoyarán en esta equivalencia.

<!--en:c510820e-->
Representada como función de $x+\epsilon$, la recta $f(x)+\epsilon f'(x)$ es la *tangente* a la gráfica en $x$, el límite de las secantes que giran. Esta es la recta que predijo la pérdida logística en $w=0.1$, y la diferencia de $0.00125$ fue su resto $o(\epsilon)$. Por sí solo, $o(\epsilon)$ promete muy poco: un error de orden $o(\epsilon)$ podría disminuir apenas más rápido que $\epsilon$. Aquí, sin embargo, la diferencia disminuyó como $\epsilon^2$, y como veremos en la :numref:`subsec_mdl-taylor-series`, el decaimiento cuadrático del error es la regla para toda función dos veces diferenciable.

<!--en:253cc5ce-->
## Cálculo de derivadas

<!--en:4ab56f4d-->
En la práctica, nadie calcula derivadas tomando límites. En su lugar, como en la :numref:`sec_calculus`, combinamos una breve tabla de derivadas elementales con reglas para sumas, productos y composiciones. Aquí demostramos cada regla directamente a partir de la aproximación lineal. Entre las fórmulas de la tabla, deducimos la exponencial, el logaritmo y la regla de la potencia; damos por conocidas de un primer curso de cálculo las derivadas del seno y del coseno, así como la existencia de una base cuya exponencial tiene pendiente $1$ en $0$.

<!--en:24de15c9-->
### Tabla de derivadas comunes

<!--en:d440fdad-->
Las fórmulas siguientes son válidas dondequiera que estén definidos los miembros derechos: la regla de la potencia para todo $n$ real cuando $x>0$ y para todo $n$ entero donde $x^n$ esté definida, y el logaritmo para $x>0$.

<!--en:b1b3a2e8-->
* **Derivada de constantes.** $\frac{d}{dx}c = 0$.

<!--en:fa15ae50-->
* **Derivada de funciones lineales.** $\frac{d}{dx}(ax) = a$.

<!--en:e4eb0ccb-->
* **Regla de la potencia.** $\frac{d}{dx}x^n = nx^{n-1}$.

<!--en:6755a5da-->
* **Derivada de exponenciales.** $\frac{d}{dx}e^x = e^x$.

<!--en:c10bac87-->
* **Derivada del logaritmo.** $\frac{d}{dx}\log(x) = \frac{1}{x}$.

<!--en:0e7c9f1f-->
* **Derivada del seno.** $\frac{d}{dx}\sin(x) = \cos(x)$.

<!--en:f37cb09c-->
* **Derivada del coseno.** $\frac{d}{dx}\cos(x) = -\sin(x)$.

<!--en:fb8b2403-->
La fórmula de la exponencial descansa en una observación de una sola línea que también revela qué hace especial a la base $e$. Para cualquier $a>0$, el cociente de diferencias de $a^x$ se factoriza limpiamente como

<!--en:b70945e6-->
donde el segundo factor es el cociente de diferencias en $0$. Así, si $a^x$ es diferenciable en $0$ con pendiente $c_a$, entonces $\frac{d}{dx}a^x=c_a\,a^x$ para todo $x$: la pendiente de una exponencial es siempre proporcional a su altura, con una única constante de proporcionalidad para cada base. Numéricamente, en $\epsilon=10^{-6}$ encontramos $(2^\epsilon-1)/\epsilon=0.69315$ para la base $2$ y $(10^\epsilon-1)/\epsilon=2.30259$ para la base $10$. El número $e$ se define como la única base cuya constante es $1$, lo que produce de inmediato $\frac{d}{dx}e^x=e^x$. Una vez obtenida la derivada del logaritmo, la regla de la cadena identificará $c_a$ para cualquier otra base.

<!--en:41076900-->
### Reglas para combinar derivadas

<!--en:cb555c1f-->
Una función de pérdida se construye a partir de la tabla anterior mediante sumas, productos, cocientes y composiciones. Sean $g$ y $h$ diferenciables en $x$ (para la regla de la cadena, supongamos que $h$ es diferenciable en $x$ y $g$ es diferenciable en $h(x)$). Entonces:

<!--en:33d9b5f5-->
* **Regla de la suma.** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.

<!--en:891a5a0e-->
* **Regla del producto.** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.

<!--en:2c86d27a-->
* **Regla del cociente.** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$, donde $h(x)\neq 0$.

<!--en:e1d50dcb-->
* **Regla de la cadena.** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

<!--en:5906e947-->
Las reglas de la suma y del producto son rutinarias; solo la regla de la cadena requiere verdadero cuidado, porque el argumento ingenuo divide por $h(x+\epsilon)-h(x)$, que puede anularse incluso cuando $\epsilon\neq 0$. Todas las demostraciones se apoyan en un hecho básico: **una función diferenciable en $x$ es continua en $x$**, porque $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ tiende a $0\cdot g'(x)=0$ cuando $\epsilon\to 0$.

<!--en:042af5eb-->
**Regla de la suma.** Al sumar las aproximaciones lineales de $g$ y $h$ se obtiene

<!--en:515deedf-->
ya que la suma de dos cantidades que se anulan más rápido que $\epsilon$ también se anula más rápido que $\epsilon$. Por el recíproco de la aproximación lineal, el coeficiente de $\epsilon$ es la derivada: los cambios de primer orden se suman. $\blacksquare$

<!--en:88994f30-->
**Regla del producto.** Sumar y restar $g(x+\epsilon)h(x)$ en el numerador descompone el cociente de diferencias del producto en dos cocientes ya conocidos:

<!--en:3770ad18-->
Cuando $\epsilon\to0$, la continuidad garantiza que $g(x+\epsilon)\to g(x)$, por lo que el miembro derecho converge a $g(x)h'(x)+h(x)g'(x)$. $\blacksquare$

<!--en:8806c50a-->
**Regla de la cadena.** En lugar de dividir por $h(x+\epsilon)-h(x)$, introducimos el cambio de la función interna directamente en la aproximación lineal de la función externa. Como $g$ es diferenciable en $h(x)$, la razón de error $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$ para $t\neq0$, extendida mediante $\rho(0)=0$, tiende a $0$ cuando $t\to0$. Por tanto, para todo $t$, incluido $t=0$, podemos escribir

<!--en:544fba74-->
Tomemos ahora $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$. Por continuidad de $h$, $t\to0$ cuando $\epsilon\to0$, de modo que también $\rho(t)\to0$. Al sustituir este valor de $t$ resulta

<!--en:1dac4534-->
porque todo término distinto de $g'(h(x))\,\epsilon h'(x)$ contiene un factor que se anula más rápido que $\epsilon$. Al aplicar el recíproco de la aproximación lineal concluye la demostración. $\blacksquare$

<!--en:2a9c5998-->
Las tasas de cambio se multiplican a lo largo de una composición. Aplicada capa por capa a una red neuronal, la regla de la cadena produce un producto de pendientes locales, y evaluar ese producto con eficiencia es precisamente lo que hace la retropropagación. La regla del cociente se deduce de inmediato al aplicar las reglas del producto y de la cadena a $g\cdot h^{-1}$.

<!--en:7ccbafce-->
### Funciones inversas

<!--en:656b577f-->
La regla de la cadena también permite derivar una función que deshace a otra. Una función $g$ que cumple $g(f(x))=x$ para todo $x$ cercano a un punto es una *inversa* de $f$ en esa vecindad. Supongamos que existe tal $g$ y que es diferenciable en $f(x)$; por el teorema de la función inversa :cite:`Rudin.1976`, que empleamos sin demostración, ambas condiciones se cumplen siempre que $f'$ sea continua y distinta de cero cerca de $x$. Al derivar ambos miembros de $g(f(x))=x$ con la regla de la cadena se obtiene

<!--en:65f326dc-->
En otras palabras, la pendiente de la inversa es el recíproco de la pendiente de $f$, evaluado en el punto correspondiente. Geométricamente, la gráfica de $g$ es la de $f$ reflejada respecto a la diagonal, y reflejar una recta respecto a la diagonal invierte el cociente entre el incremento vertical y el horizontal.

<!--en:ad47d45a-->
Como el logaritmo deshace a $e^x$, esta regla da $\log'(y)=1/e^{\log y}=1/y$, la quinta fórmula de la tabla. Observemos que la condición $f'(x)\neq0$ es estrictamente necesaria. Para $f(x)=x^3$ tenemos $f'(0)=0$, de modo que la fórmula falla en $y=0$; de hecho, su inversa $x^{1/3}$ no es diferenciable en $0$, porque el cociente de diferencias $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ crece sin cota y la gráfica tiene una tangente vertical en ese punto.

<!--en:3179a34a-->
Con la derivada del logaritmo ya establecida, la regla de la cadena resuelve las dos fórmulas restantes de la tabla. Al escribir $a^x=e^{x\log a}$ obtenemos $\frac{d}{dx}a^x=(\log a)\,a^x$, lo que identifica la constante $c_a=\log a$; en efecto, $\log 2=0.69315$ y $\log 10=2.30259$ son las constantes que medimos numéricamente antes. De manera análoga, escribir $x^n=e^{n\log x}$ para $x>0$ produce $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$ para todo $n$ real.

<!--en:09a05b26-->
### Las funciones softplus, sigmoide y logit

<!--en:00dfccbc-->
Ahora aplicamos estas reglas a nuestra función de ejemplo, $s(x)=\log(1+e^x)$. Con la regla de la cadena, tomando como función externa $\log$ y como función interna $1+e^x$, obtenemos

<!--en:0763d7d4-->
de modo que la derivada de softplus es la *sigmoide* $\sigma$. Al aplicar la regla de la cadena una segunda vez a $\sigma(x)=(1+e^{-x})^{-1}$, con función externa $u^{-1}$ y función interna $1+e^{-x}$ de pendiente $-e^{-x}$, resulta

<!--en:7d261c14-->
dado que $1-\sigma(x)=e^{-x}/(1+e^{-x})$. Como un producto $p(1-p)$ se maximiza en $p=\tfrac12$, la sigmoide tiene su mayor pendiente en el origen, donde $\sigma(0)=\tfrac12$ y $\sigma'(0)=\tfrac14$. La inversa de $\sigma$ es la función *logit* $\mathrm{logit}(p)=\log\frac{p}{1-p}$, y la regla de la función inversa da de inmediato $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$. En $p=\tfrac12$, esto equivale a $4=1/\tfrac14$, que coincide con el recíproco de la pendiente de la sigmoide.

<!--en:2e93abc8-->
Ahora podemos comprobar las dos constantes del ejemplo inicial de la pérdida logística. Como $\ell(w)=s(-w)$, la regla de la cadena da $\ell'(w)=-\sigma(-w)$, por lo que $\ell'(0)=-\tfrac12$. Al derivar una vez más se obtiene $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$ y, en consecuencia, $\ell''(0)=\tfrac14$, la curvatura en el origen. Comprobemos numéricamente si la diferencia entre $\ell(\epsilon)$ y su aproximación lineal $\ell(0)-\tfrac12\epsilon$ disminuye en efecto como $\epsilon^2$ con constante principal $\tfrac12\ell''(0)=\tfrac18$.

<!--en:e2bbc221-->
En efecto, la diferencia se reduce cien veces cada vez que dividimos $\epsilon$ por diez, y $\text{gap}/\epsilon^2$ se estabiliza en $0.125=\tfrac12\ell''(0)$. El error de la aproximación lineal es realmente de segundo orden, con una constante principal gobernada por la curvatura. Observemos también que la primera línea imprime $0.1249$ en lugar de $0.1250$: la diferencia no es exactamente $\epsilon^2/8$, y la :numref:`subsec_mdl-taylor-series` identificará el término de orden superior responsable de esa pequeña discrepancia.

<!--en:71a2fedb-->
Hasta ahora, todos los cálculos se han limitado a un entorno infinitesimal de un único punto. Preguntarse qué revela la pendiente sobre una función a lo largo de un intervalo completo es una cuestión de otra índole.

<!--en:72edb73a-->
## El teorema del valor medio

<!--en:c50150f1-->
En optimización, actuamos habitualmente guiados por dos intuiciones: una
pendiente positiva indica que la función crece, y un punto donde la pendiente se
anula es un candidato a mínimo. El descenso de gradiente se apoya en ambas. Sin
embargo, cada afirmación infiere el comportamiento de $f$ en un intervalo a
partir de su derivada en puntos individuales, y ninguna está contenida en la
definición de derivada. Demostramos primero la segunda afirmación, ya que es la
más sencilla.

<!--en:66f1e951-->
**Lema (Fermat).** *Si $f$ alcanza un máximo local o un mínimo local en un
punto interior $\xi$ de un intervalo y es diferenciable en $\xi$, entonces
$f'(\xi)=0$.*

<!--en:1101632f-->
**Demostración.** En un máximo local, $f(\xi + \epsilon) - f(\xi) \le 0$ para
todo $\epsilon$ suficientemente pequeño de cualquier signo. Por tanto, el
cociente de diferencias es $\le 0$ para $\epsilon > 0$ y $\ge 0$ para
$\epsilon < 0$. Como $f$ es diferenciable en $\xi$, ambos límites laterales
deben ser iguales a $f'(\xi)$, y el único número que es a la vez $\le 0$ y
$\ge 0$ es cero. El caso de un mínimo local se sigue del mismo argumento al
invertir las desigualdades. $\blacksquare$

<!--en:d2e325ce-->
La primera intuición requiere una herramienta más profunda: el teorema del
valor medio. Todas las cotas de error del resto de esta sección se obtienen al
aplicar este teorema a una función auxiliar bien elegida. Geométricamente
(:numref:`fig_mdl-mvt`), afirma que la cuerda que une los extremos de la
gráfica sobre $[a,b]$ es paralela a la recta tangente en algún punto interior.

<!--en:987cf67a-->
![En el intervalo de $a$ a $b$, la cuerda secante que pasa por los extremos tiene una pendiente igual a la tasa de cambio media; el teorema del valor medio garantiza que algún punto interior $\xi$ tiene una tangente con esa misma pendiente, paralela a la cuerda.](../img/mdl-cal-mvt.svg)

<!--en:960c50e5-->
En un ejemplo sencillo como $f(x)=x^2$ en $[0,2]$, la cuerda tiene pendiente
$(4-0)/2=2$, y la pendiente de la tangente $f'(\xi)=2\xi$ coincide con ella en
el punto medio $\xi=1$. Sin embargo, el teorema exige realmente que la función
sea diferenciable en todos los puntos interiores. El valor absoluto $|x|$ en
$[-1,1]$ cumple $f(-1)=f(1)$, de modo que su cuerda es horizontal, pero ningún
punto interior tiene pendiente $0$: la pendiente es $-1$ a la izquierda, $+1$ a
la derecha y no está definida en $0$.

<!--en:a559f814-->
**Proposición (teorema del valor medio).** *Si $f$ es continua en $[a,b]$ y
diferenciable en $(a,b)$, entonces existe un punto $\xi \in (a,b)$ tal que*

<!--en:4bbc1d15-->
**Demostración.** Consideremos primero el caso horizontal $f(a) = f(b)$,
conocido como el teorema de Rolle. Invocamos un resultado fundamental del
análisis real, el **teorema del valor extremo**: una función continua en un
intervalo cerrado alcanza tanto un máximo como un mínimo :cite:`Rudin.1976`. Si
ambos se alcanzan en los extremos del intervalo, entonces $f$ es constante y
$f' \equiv 0$ en todo el interior. En caso contrario, al menos uno de ellos se
alcanza en un punto interior $\xi$, donde $f'(\xi)=0$ por el lema de Fermat.

<!--en:c2455f66-->
Para el caso general, restamos la cuerda para nivelar los extremos. Definimos
la función inclinada $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$. Como
$\tilde f(a) = \tilde f(b) = f(a)$, el teorema de Rolle proporciona un punto
interior $\xi$ con $\tilde f'(\xi) = 0$, lo que al despejar lleva directamente
a la :eqref:`eq_mdl-mvt`. $\blacksquare$

<!--en:4ccf1fe5-->
En otras palabras, la tasa de cambio media en un intervalo coincide siempre con
la tasa de cambio instantánea en algún punto de su interior. Dos consecuencias
aparecerán repetidamente a lo largo del capítulo:

<!--en:69e0c45d-->
1. *Si $f'>0$ en un intervalo, entonces $f$ es estrictamente creciente en él.*
   Para cualesquiera $x_1<x_2$ en el intervalo, la :eqref:`eq_mdl-mvt` da
   $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$ para algún $\xi$ entre ambos. Del mismo
   modo, $f'<0$ implica que $f$ es estrictamente decreciente, y $f'=0$ implica
   que $f$ es constante.

<!--en:9db76619-->
2. *Si $f'<0$ en $(x_0-\delta,x_0)$ y $f'>0$ en $(x_0,x_0+\delta)$ para algún
   $\delta>0$, y $f$ es continua en $x_0$, entonces $x_0$ es un mínimo local
   estricto.* Al aplicar la primera consecuencia a cada lado se comprueba que
   $f$ desciende hacia $x_0$ por la izquierda y asciende desde allí hacia la
   derecha.

<!--en:c6869431-->
Si volvemos a nuestra función de ejemplo, $s'=\sigma>0$ en todo punto, por lo
que la función softplus es estrictamente creciente en todo $\mathbb R$.

<!--en:695cb818-->
## Descenso de gradiente en una variable

<!--en:6d3aae13-->
### El paso de descenso de gradiente

<!--en:614f0fa7-->
La aproximación lineal predice cómo responde $f$ ante cualquier paso pequeño
$\epsilon$: $f(x+\epsilon)\approx f(x)+\epsilon f'(x)$. Para disminuir $f$,
conviene elegir $\epsilon$ con signo opuesto al de la pendiente. Si fijamos
$\epsilon=-\eta f'(x)$ para un *tamaño de paso* positivo $\eta>0$, el modelo
lineal predice el cambio

<!--en:077e7236-->
que es estrictamente negativo siempre que $f'(x)\neq0$. Sea la pendiente
positiva o negativa, avanzar en sentido contrario a ella reduce el modelo
lineal en una cantidad proporcional al cuadrado de la pendiente
(:numref:`fig_mdl-gd-step`).

<!--en:701cb6a7-->
![Un paso de descenso de gradiente en un cuenco 1D. En $x$, la recta tangente tiene pendiente $f'(x)$; el paso $-\eta f'(x)$ avanza en sentido contrario a la pendiente y llega a $x - \eta f'(x)$, más abajo en la curva, con una caída igual a $\eta f'(x)^2$ a primer orden.](../img/mdl-cal-gd-step.svg)

<!--en:14aca6f3-->
Al iterar esta actualización se obtiene el **descenso de gradiente** unidimensional:

<!--en:f2cd3b8b-->
Cada paso avanza en contra de la pendiente local, y la iteración se detiene en
un *punto estacionario*, donde $f'(x_t)=0$. En una red neuronal, cada
coordenada de la actualización de los pesos
$w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ adopta esta forma, y todas
las coordenadas se actualizan de manera simultánea. En nuestra pérdida
logística, si partimos de $w=0$, la pendiente es $\ell'(0)=-\tfrac12$, de modo
que un paso de tamaño $\eta$ desplaza el peso en $\epsilon=\eta/2$ y predice
una caída de la pérdida de $\eta/4$.

<!--en:cd600299-->
Observemos una limitación evidente del modelo lineal: el cambio que predice,
$-\eta f'(x)^2$, es negativo para todo $\eta > 0$, por enorme que sea. En
realidad, un paso demasiado grande puede sobrepasar el mínimo y terminar más
arriba del punto de partida. La recta tangente no puede advertirnos de este
peligro porque ignora cómo se curva la gráfica. El cuenco más sencillo,
$f(x)=x^2$, ya revela dónde falla la predicción lineal.

<!--en:623fecc3-->
### El caso cuadrático

<!--en:78333258-->
Para $f(x)=x^2$, la pendiente es $f'(x)=2x$, por lo que la actualización del
descenso de gradiente se simplifica a

<!--en:46b38a21-->
Cada paso multiplica el iterado actual por el mismo factor $1-2\eta$, lo que
produce la forma cerrada $x_t=(1-2\eta)^t x_0$. Por tanto, los iterados
convergen al mínimo $x = 0$ si y solo si $|1 - 2\eta| < 1$, es decir,
$0 < \eta < 1$. Dentro de este intervalo de convergencia, con un $\eta$ pequeño
los iterados avanzan de forma monótona hacia $0$; con $\eta = \tfrac12$,
alcanzan el mínimo en un solo paso; y con $\tfrac12 < \eta < 1$, lo sobrepasan y
oscilan acercándose a él. Justo en la frontera $\eta = 1$, los iterados rebotan
indefinidamente entre $+x_0$ y $-x_0$, y para $\eta > 1$ divergen sin límite.

<!--en:86cb8db4-->
Ejecutemos diez pasos desde $x_0=1$ con cinco tamaños de paso, uno de cada
régimen, para comparar estas trayectorias.

<!--en:e6f7804e-->
Los valores impresos coinciden con las potencias en forma cerrada
$(1-2\eta)^{10}$: el paso prudente $\eta=0.05$ apenas ha descendido hasta
$0.349$, $\eta=0.9$ ha zigzagueado hasta $0.107$, $\eta=1$ vuelve exactamente a
$1$ y $\eta=1.1$ ya ha divergido hasta $6.19$. El umbral de estabilidad
$\eta=1$ es igual a $2/f''$, ya que $f''\equiv2$ para $x^2$. Como veremos en la
:numref:`subsec_mdl-descent-lemma`, esto no es coincidencia: cualquier cota $L$
sobre la curvatura proporciona el umbral de tamaño de paso seguro $2/L$ para
toda función suave.

<!--en:e257ac00-->
## Curvatura y series de Taylor

<!--en:ac0ef235-->
¿Hasta qué punto podemos confiar en la aproximación lineal y qué tamaño de paso resulta seguro? Ambas preguntas dependen de la rapidez con la que cambia la propia pendiente.

<!--en:85cfe629-->
### La segunda derivada

<!--en:64e5738d-->
Como $f'$ es a su vez una función de $x$, podemos volver a derivarla. El resultado es la *segunda derivada*, $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$, que mide la tasa de cambio de la pendiente. Al repetir este proceso $n$ veces se obtiene la derivada $n$-ésima,

<!--en:43706672-->
Geométricamente, $f''>0$ significa que la pendiente crece, de modo que la gráfica se curva hacia arriba como un cuenco; $f''<0$ significa que la pendiente decrece, por lo que la gráfica se curva hacia abajo como una cúpula. En un punto estacionario, este signo distingue un mínimo local de un máximo local.

<!--en:f6955fbe-->
**Proposición (criterio de la segunda derivada).** *Sea $f'(x_0)=0$ y supongamos que existe $f''(x_0)$. Si $f''(x_0)>0$, entonces $x_0$ es un mínimo local estricto; si $f''(x_0)<0$, es un máximo local estricto.*

<!--en:181a40a8-->
**Demostración.** Como $f'(x_0)=0$, la definición de $f''(x_0)$ se simplifica a $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$. Si este límite es positivo, el cociente $f'(x_0+\epsilon)/\epsilon$ debe ser positivo para todo $\epsilon\neq0$ suficientemente pequeño. Por tanto, $f'(x_0+\epsilon)$ tiene el mismo signo que $\epsilon$: negativo justo a la izquierda de $x_0$ y positivo justo a la derecha. Por la segunda consecuencia del teorema del valor medio, $x_0$ es un mínimo local estricto. El caso $f''(x_0)<0$ se deduce de forma idéntica al invertir todos los signos. $\blacksquare$

<!--en:a3a17861-->
Observemos dónde estuvo el verdadero peso de la demostración: convertir el comportamiento local del signo de $f'$ en un mínimo sobre un intervalo requiere el teorema del valor medio. Además, el criterio solo certifica un entorno de $x_0$, no todo el dominio. Al pasar a varias variables, los signos de los valores propios de la matriz de segundas derivadas desempeñarán este mismo papel.

<!--en:62c75d6e-->
![El criterio de la segunda derivada. Filas: $f''(0)>0$ (cuenco, mínimo), $f''(0)<0$ (cúpula, máximo) y $f''(0)=0$, donde $x^3$, $x^4$ y $-x^4$ comparten $f'(0)=f''(0)=0$, pero presentan un punto de inflexión, un mínimo y un máximo en $0$. Columnas: $f''$, $f'$, $f$.](../img/mdl-cal-second-derivative-1d.svg)

<!--en:e12571e4-->
Cuando $f''(x_0)=0$ en un punto estacionario, el criterio no es concluyente (véase la :numref:`fig_mdl-second-derivative-test`, fila inferior): $x^3$, $x^4$ y $-x^4$ cumplen $f'(0)=f''(0)=0$, pero $0$ es un punto de inflexión para la primera función, un mínimo para la segunda y un máximo para la tercera; las derivadas de orden superior deciden estos puntos estacionarios planos.

<!--en:be472720-->
### El polinomio de Taylor

<!--en:dc8cff66-->
La recta tangente coincide con el valor y la pendiente de $f$ en un punto base $x_0$. Para capturar también la curvatura, podemos ajustar una parábola. Una función cuadrática general $q(x)=ax^2+bx+c$ tiene por derivadas

<!--en:817a7b36-->
por lo que su curvatura es la constante $2a$. Igualar la curvatura de $f$ en $x_0$ fija $a=f''(x_0)/2$, e igualar el valor y la pendiente fija $b$ y $c$. Para $f(x) = \sin(x)$, donde $\sin'=\cos$ y $\sin''=-\sin$, la parábola de mejor ajuste en $x_0$ es

<!--en:9c1bdaba-->
Como esta parábola sigue la curvatura de la curva seno, se mantiene precisa en un intervalo notablemente más amplio que la recta tangente (véase la :numref:`fig_mdl-best-parabola`, trazada en un punto base donde $\sin x_0\neq0$ para que la parábola tenga curvatura distinta de cero).

<!--en:d2daa1d7-->
![La curva seno con sus dos modelos locales en $x_0$: la recta tangente coincide en valor y pendiente, mientras que la mejor parábola también coincide en curvatura y mantiene la precisión en un intervalo más amplio.](../img/mdl-cal-best-parabola.svg)

<!--en:e8260767-->
Para nuestra función de ejemplo en $x_0=0$, los valores $s(0)=\log2$, $s'(0)=\tfrac12$ y $s''(0)=\tfrac14$ producen la mejor parábola $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$. Su coeficiente cuadrático $\tfrac18$ es la constante exacta a la que convergió $\text{gap}/\epsilon^2$ para la pérdida logística $\ell(w)=s(-w)$.

<!--en:810c233e-->
La misma idea se extiende a cualquier grado $n$. El **polinomio de Taylor** de grado $n$ de $f$ en $x_0$ es

<!--en:461077b1-->
que es el único polinomio de grado como máximo $n$ cuyo valor y primeras $n$ derivadas coinciden con los de $f$ en $x_0$. Los factoriales aparecen porque derivar $(x-x_0)^i$ exactamente $i$ veces en $x_0$ produce $i!$, mientras que todos los demás términos se anulan. Con esta notación, $P_1$ es la recta tangente y $P_2$ es la mejor parábola. Para $e^x$ en $x_0=0$, donde todas las derivadas valen $1$, obtenemos $P_n(x)=\sum_{i=0}^n x^i/i!$, y cada nuevo término permite que el polinomio se ciña a la curva exponencial un poco más lejos del origen. Para saber hasta dónde podemos confiar en $P_n$ y con qué rapidez crece su error fuera de ese intervalo, necesitamos una fórmula explícita para el resto.

<!--en:3a895ef2-->
### El resto de Lagrange

<!--en:d8f641d1-->
El teorema del valor medio proporciona una fórmula exacta para el error de $P_n$, expresada en función de un único punto interior desconocido. Este es el resultado central de la sección: tanto el lema de descenso como la tasa de convergencia cuadrática del método de Newton se desprenden de su caso $n=1$.

<!--en:a737bd70-->
**Proposición (resto de Lagrange).** *Si $f$ es $(n+1)$ veces diferenciable en un intervalo abierto que contiene $x_0$ y $x$, con $x\neq x_0$, entonces*

<!--en:c8c93c52-->
*para algún $\xi$ estrictamente comprendido entre $x_0$ y $x$. Observemos que el caso $n = 0$ recupera el teorema del valor medio, $f(x) = f(x_0) + f'(\xi)(x - x_0)$.*

<!--en:0dbffda6-->
**Demostración.** El único paso ingenioso consiste en elegir la función auxiliar adecuada; todo lo demás es derivación directa. Fijemos $x$ y tratemos el punto base $t$ como variable: para $t$ entre $x_0$ y $x$, definimos

<!--en:9606649a-->
que es el error en $x$ del polinomio de Taylor centrado en $t$, menos un término con la forma que esperamos que adopte dicho error. Elegimos la constante $M$ de modo que $G(x_0)=0$. La demostración concluye ahora en tres pasos.

<!--en:96a69a50-->
En primer lugar, $G$ se anula en ambos extremos. La elección de $M$ garantiza que $G(x_0)=0$, mientras que $G(x)=0$ porque toda potencia positiva de $(x-t)$ se anula en $t=x$ y el término $k=0$ deja $f(x)-f(x)=0$. Por consiguiente, el teorema de Rolle garantiza un punto $\xi$ estrictamente entre $x_0$ y $x$ donde $G'(\xi)=0$.

<!--en:b09aec8f-->
En segundo lugar, derivamos $G(t)$ respecto a $t$. Por la regla del producto, cada sumando con $k\geq1$ aporta

<!--en:664954c3-->
a $G'(t)$, mientras que el término $k=0$ aporta $-f'(t)$. Los términos adyacentes se cancelan por pares (la suma es telescópica), de modo que solo quedan la derivada de mayor orden y la derivada del término con $M$:

<!--en:b18a25d9-->
En tercer lugar, evaluamos en $t=\xi$. Como $\xi$ está estrictamente entre $x_0$ y $x$, tenemos $(x-\xi)^n\neq0$, por lo que $G'(\xi)=0$ obliga a que $M=f^{(n+1)}(\xi)$. Al sustituir este resultado en $G(x_0)=0$ se obtiene la :eqref:`eq_mdl-lagrange`. $\blacksquare$

<!--en:0c4020b7-->
El resto tiene exactamente el mismo aspecto que el siguiente término del polinomio de Taylor, salvo que la derivada de orden $(n+1)$ se evalúa en un punto interior desconocido $\xi$ en lugar de en $x_0$. Por tanto, siempre que $f^{(n+1)}$ permanezca acotada cerca de $x_0$, el error escala como $|x-x_0|^{n+1}$: cada derivada adicional que coincide aumenta en uno el orden de precisión.

<!--en:2854117f-->
Comprobémoslo en nuestra función de ejemplo. Para la función softplus, $s'''=\sigma(1-\sigma)(1-2\sigma)$ se anula en $0$ y $s''''(0)=-\tfrac18$, lo que da el polinomio de cuarto grado

<!--en:9b5ef4e3-->
En $x=0.5$, este polinomio vale $0.974072$ frente al valor real $s(0.5)=0.974077$, un error de solo $5\times10^{-6}$. De hecho, el error es incluso menor de lo que sugeriría una estimación de orden $x^5$, porque $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ es una función par, de modo que todos los términos impares superiores se anulan y el siguiente término distinto de cero es de sexto orden. Ese término cuártico también explica por qué nuestro script anterior imprimió $0.1249$ en lugar de $0.1250$ en $\epsilon=0.1$: estábamos viendo $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$.

<!--en:76b8aaa6-->
Podemos comprobar la escala en $h^{n+1}$ directamente en código. Si el error en el peor caso de $P_n$ en la ventana $|x|\le h$ se comporta como $h^{n+1}$, reducir $h$ a la mitad debería dividir el error máximo por $2^{n+1}$: por $4$ para la recta tangente, $8$ para la parábola y $16$ para el polinomio cúbico. Verifiquemos esta predicción en $e^x$ en $x_0=0$.

<!--en:be6252a3-->
Las razones medidas se sitúan en efecto cerca de $4$, $8$ y $16$, y en la gráfica log-log las tres curvas de error aparecen como rectas con pendientes $2$, $3$ y $4$, acordes con $n+1$. Las razones superan ligeramente los valores teóricos en las ventanas más amplias porque el factor $e^{\xi}$ del resto es mayor allí.

<!--en:7aaf925c-->
El resto de Lagrange también responde cuándo la serie infinita de Taylor reproduce la propia función. Para $e^x$, toda derivada es igual a $e^x$, por lo que la :eqref:`eq_mdl-lagrange` en torno a $x_0=0$ da

<!--en:5449b527-->
Para cualquier $x$ fijo, el miembro derecho tiende a cero cuando $n\to\infty$ porque los factoriales acaban superando a las potencias. Por tanto,

<!--en:bb1df70a-->
en todo $\mathbb R$. Conviene tener cuidado, sin embargo: poseer infinitas derivadas no garantiza que una función coincida con su serie de Taylor. Para $f(x) = e^{-1/x^2}$ (extendida con $f(0) = 0$), todas y cada una de las derivadas se anulan en $0$, de modo que su serie de Taylor en el origen es idénticamente nula y coincide con $f$ solo en $x=0$ (véase la :numref:`fig_mdl-smooth-not-analytic`). Por fortuna, nada de lo que haremos después depende de series infinitas: trabajamos exclusivamente con polinomios de Taylor finitos $P_n$, cuyo error queda acotado directamente por la :eqref:`eq_mdl-lagrange`.

<!--en:4f2faf4a-->
![La función suave $f(x) = e^{-1/x^2}$ tiene todas sus derivadas iguales a cero en el origen, por lo que su serie de Taylor allí es idénticamente nula. La serie converge en todas partes pero coincide con $f$ solo en $x = 0$: ser suave no implica ser analítica.](../img/mdl-cal-smooth-not-analytic.svg)

<!--en:66f81886-->
### El lema de descenso

<!--en:e4631a26-->
¿Garantiza una cota sobre la curvatura que el descenso de gradiente reduzca cualquier función suave, tal como ocurrió con $x^2$? El resto de Lagrange con $n=1$ responde que sí. De todos los resultados de esta sección, este es el que más emplea la teoría de la optimización.

<!--en:814e3ddb-->
**Proposición (lema de descenso).** *Sea $f$ dos veces diferenciable en un intervalo abierto $I$ que contiene $x$ y $x-\eta f'(x)$, con $|f''|\le L$ en $I$. Entonces*

<!--en:32e8fa39-->
*En particular, $f$ decrece estrictamente siempre que $0 < \eta < 2/L$ y $f'(x) \neq 0$, y el descenso garantizado se maximiza en $\eta = 1/L$, donde vale $f'(x)^2/(2L)$.*

<!--en:990c587d-->
**Demostración.** Para cualquier paso $u$, el resto de Lagrange con $n=1$ da $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$. Al tomar $u=-\eta f'(x)$, el miembro derecho se convierte en $f(x)-\eta(1-L\eta/2)f'(x)^2$. El factor $1-L\eta/2$ es positivo siempre que $\eta<2/L$, y la función cuadrática $\eta(1-L\eta/2)$ alcanza su máximo en $\eta=1/L$. $\blacksquare$

<!--en:851c6b1b-->
Geométricamente, el lema sustituye la curvatura local desconocida $f''(\xi)$ por su cota en el peor caso $L$. La función cuadrática resultante $f(x)+f'(x)u+\tfrac L2u^2$ actúa como una parábola superior que toca a $f$ en $x$ y permanece por encima de ella en todo $I$. El paso $\eta=1/L$ salta directamente al minimizador exacto de esta parábola techo (véase la :numref:`fig_mdl-descent-lemma`). Esta cota es el pilar fundamental de la optimización suave :cite:`Nesterov.2018`. De hecho, ni siquiera requiere una segunda derivada: se cumple siempre que $f'$ sea *$L$-Lipschitz*, es decir, cuando las pendientes en cualesquiera dos puntos difieren como máximo en $L$ veces su distancia, $|f'(u)-f'(v)|\le L|u-v|$. Esa es la forma empleada en optimización multivariable (véase la :numref:`sec_mdl-gradient-based-optimization`), y el ejercicio :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` la demuestra en una variable.

<!--en:129d3cee-->
![Para $|f''|\le L$, $f(x) + f'(x)u + \frac{L}{2}u^2$ es una cota cuadrática superior en el paso $u$ que coincide con $f$ en el punto base. El paso de gradiente con $\eta = 1/L$ minimiza esta cota y garantiza un descenso de al menos $\frac{1}{2L}f'(x)^2$. Aquí $f(x) = \sin(2x)$ con $L = 4$, y el descenso real supera la garantía del peor caso.](../img/mdl-cal-descent-lemma.svg)

<!--en:e076e487-->
Comprobemos el lema en dos funciones conocidas. Para $x^2$, tenemos $L=2$, de modo que $2/L=1$ recupera el umbral de estabilidad exacto que obtuvimos de la forma cerrada. Para la pérdida logística, $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$ con igualdad en $w=0$, por lo que $L=\tfrac14$ y todo tamaño de paso $\eta<8$ garantiza reducir $\ell$ desde cualquier peso inicial. Partir de $w=0$ con $\eta=1$ lleva a $w_1=0.5$: la cota garantiza una pérdida de como máximo $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$, y el valor real es $\ell(0.5)=0.4741$. La cota es casi ajustada aquí porque la curvatura se mantiene próxima a su máximo $L$ durante ese paso corto. Con el paso mayor $\eta=4=1/L$, la cota promete $0.1931$ mientras la pérdida real cae hasta $\ell(2)=0.1269$: lejos del origen, la curva se aplana, por lo que desciende aún más de lo que predice el techo del peor caso.

<!--en:af725eeb-->
### El método de Newton

<!--en:9995d277-->
El lema de descenso construye su modelo cuadrático con la curvatura global en el peor caso $L$. Si en su lugar usamos la curvatura local real $f''(x_t)$ en el iterado actual, obtenemos un paso que minimiza cualquier función cuadrática en un solo salto. El modelo local en $x_t$ es el polinomio de Taylor de segundo orden $P_2$,

<!--en:8ed9abca-->
Siempre que $f''(x_t)>0$, esta parábola se abre hacia arriba y tiene un único minimizador. Al igualar $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ y despejar $x$ se obtiene la actualización del **método de Newton**:

<!--en:7326a227-->
Se trata de un paso de gradiente con un tamaño de paso local adaptativo $1/f''(x_t)$, y en cualquier parábola abierta hacia arriba alcanza el minimizador exacto en un paso. La :numref:`fig_mdl-newton-step` ilustra un paso en $f(x)=x^4/4-x$, cuyo minimizador es $x^\star=1$. En $x_t=2$, tenemos $f(2)=2$, $f'(2)=7$ y $f''(2)=12$, por lo que el minimizador de la parábola se sitúa en $x_{t+1}=2-7/12=1.4167$.

<!--en:4d0e4fda-->
![Un paso de Newton en $f(x)=x^4/4-x$ desde $x_t=2$. La parábola $q$ coincide con el valor, la pendiente y la curvatura de $f$ en $x_t$; su minimizador es el siguiente iterado $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$, más cercano al minimizador $x^\star=1$.](../img/mdl-cal-newton-step.svg)

<!--en:d72c84d8-->
Veamos con qué rapidez converge el método de Newton en $x^4/4-x$ desde $x_0=2$, y probemos también qué ocurre en una segunda función, $x\arctan x-\tfrac12\log(1+x^2)$, partiendo de $x_0=1.4$ y $x_0=1.3$. Analizaremos ese segundo ejemplo justo después de examinar los números.

<!--en:118f3835-->
En $x^4/4-x$, los errores caen en picado por $1.0$, $0.42$, $0.11$, $1.1\times10^{-2}$, $1.1\times10^{-4}$ y $1.2\times10^{-8}$: una vez cerca del mínimo, cada paso eleva al cuadrado el error anterior y duplica aproximadamente el número de dígitos correctos. En cambio, el descenso de gradiente en $x^2$ reducía el error por un factor constante $|1-2\eta|$ en cada paso, con lo que solo ganaba un número fijo de dígitos en cada iteración.

<!--en:21994308-->
El resto de Lagrange explica por qué el error se eleva al cuadrado. Sea $x^\star$ un punto estacionario y denotemos por $e_t=x_t-x^\star$ el error en el paso $t$. Al aplicar la :eqref:`eq_mdl-lagrange` con $n=1$ a $f'$ en torno al punto base $x_t$ y evaluar en $x^\star$, obtenemos $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$. Si dividimos por $f''(x_t)\neq0$ y sustituimos la actualización de Newton de la :eqref:`eq_mdl-newton`, resulta

<!--en:40852cc7-->
para algún $\xi_t$ entre $x_t$ y $x^\star$, siempre que $f$ sea tres veces diferenciable. Para $x^4/4-x$, el prefactor converge a $f'''(1)/(2f''(1))=6/(2\cdot3)=1$, y los errores impresos arrojan en efecto $e_{t+1}/e_t^2\approx0.42$, $0.64$, $0.87$ y $0.99$. El teorema multivariable general, que establece la convergencia cuadrática desde cualquier punto inicial suficientemente cercano a un minimizador con curvatura positiva, figura en la :numref:`sec_mdl-curvature-methods`.

<!--en:bdfb2ead-->
Esa precisión de «suficientemente cercano» es esencial, incluso para una función estrictamente convexa. Consideremos $f(x)=x\arctan x-\tfrac12\log(1+x^2)$, que tiene $f'(x)=\arctan x$ y $f''(x)=1/(1+x^2)>0$, de modo que es estrictamente convexa con un único mínimo global en $0$. Al partir de $x_0=1.4$, el segundo bucle anterior imprime $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$: el método de Newton diverge de forma descontrolada. Si partimos un poco más cerca, en $x_0=1.3$, converge con suavidad ($-1.16$, $0.86$, $-0.37$, $0.03$, …), con el umbral entre convergencia y divergencia situado cerca de $x_0\approx1.39$.

<!--en:bc982c8c-->
La parábola local explica qué salió mal. Lejos del origen, la curvatura $1/(1+x^2)$ se vuelve diminuta, de modo que la parábola aproximante $q$ es casi plana y sitúa su minimizador mucho más allá de $x^\star$. La solución habitual consiste en acortar el paso mediante un factor elegido para asegurar que $f$ realmente disminuya, una técnica llamada *amortiguamiento* (en inglés, damping). Desarrollamos los pasos de Newton amortiguados y examinamos el costo de calcularlos en dimensiones altas en la :numref:`subsec_mdl-why-not-newton`.

<!--en:355856d9-->
## Puntos no diferenciables

<!--en:78ec9c2c-->
Toda red $\mathrm{ReLU}$ está llena de vértices: $\mathrm{ReLU}(x)=\max(0,x)$
no tiene derivada en $0$. Aun así, la retropropagación sigue devolviendo un
número en ese punto. ¿Qué número elige y en qué sentido constituye una
pendiente válida?

<!--en:65a5eb8f-->
### Derivadas laterales

<!--en:c941889c-->
El cociente de diferencias de la :eqref:`eq_mdl-der_def` pone de manifiesto el
problema de inmediato. Para $f(x) = |x|$ en $x = 0$,

<!--en:66f0f691-->
El cociente es constante a ambos lados de $0$, pero las dos constantes no
coinciden. Al acercarnos por la derecha, la gráfica asciende con pendiente $+1$;
al acercarnos por la izquierda, desciende con pendiente $-1$. Estos límites son
las **derivadas laterales**, $f'_+(0) = +1$ y $f'_-(0) = -1$, y la derivada
ordinaria solo existe cuando ambas coinciden. El mismo cálculo para
$\mathrm{ReLU}$ en $0$ da $f'_-(0) = 0$ en el tramo plano izquierdo y
$f'_+(0) = 1$ en el derecho. En estos vértices no existe pendiente tangente,
pero un motor de diferenciación automática debe devolver igualmente un número.
Comprobemos qué devuelve en realidad la diferenciación automática.

<!--en:be3cabe4-->
Para $\mathrm{ReLU}'(0)$, la diferenciación automática devuelve $0$, la
pendiente por la izquierda. Para $\frac{d}{dx}|x|$ en $0$, devuelve un valor
fijo elegido por convención.

<!--en:f5dcc217-->
Aquí devuelve $0$, según la convención $\operatorname{sign}(0)=0$.

<!--en:58bdab3b-->
JAX devuelve $1$, la pendiente por la derecha.

<!--en:d09bfb56-->
### Subgradientes y optimalidad

<!--en:be926880-->
Aunque un vértice no tiene una única recta tangente, sí admite toda una familia
de rectas que tocan la gráfica en el vértice sin quedar nunca por encima de
ella. Para una función *convexa*, aquella cuyas cuerdas quedan todas sobre o
por encima de su gráfica (:numref:`sec_mdl-convexity`), estas rectas de soporte
ocupan el lugar de la tangente. Un número $g$ se denomina **subgradiente** de
una función convexa $f$ en $x$ si

<!--en:cda96e2a-->
lo que significa que la recta que pasa por $(x, f(x))$ con pendiente $g$ queda
en todo punto sobre o por debajo de la gráfica de $f$. El conjunto de todos los
subgradientes en $x$ es el **subdiferencial** $\partial f(x)$
:cite:`Rockafellar.1970`. En cualquier punto donde $f$ es diferenciable,
$\partial f(x)$ contiene únicamente el número $f'(x)$. En un vértice, se amplía
al intervalo cerrado entre las derivadas laterales, correspondiente al abanico
de rectas de soporte de la :numref:`fig_mdl-relu-corner`:

<!--en:134d1b8e-->
Cada valor devuelto antes por la diferenciación automática pertenece al
intervalo correspondiente.

<!--en:8049d886-->
![Dos vértices y sus subdiferenciales: el abanico de rectas de soporte por el origen de $|x|$ (izquierda) y de $\mathrm{ReLU}$ (derecha), con pendientes que recorren $\partial|x|(0)$ y $\partial\,\mathrm{ReLU}(0)$, respectivamente. Fuera de cada vértice existe una única tangente y el subdiferencial se reduce a la derivada ordinaria.](../img/mdl-cal-relu-corner.svg)

<!--en:24482ece-->
Nuestra función de ejemplo muestra intuitivamente de dónde proviene este
intervalo. La función softplus agudizada
$\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ converge a
$\mathrm{ReLU}(x)$ cuando $\beta\to\infty$, y su derivada es $\sigma(\beta x)$
(:numref:`fig_mdl-softplus-relu`). En $x=\pm0.1$, las pendientes son $0.40$ y
$0.60$ cuando $\beta=4$, y se acentúan hasta $0.17$ y $0.83$ cuando $\beta=16$.
El subdiferencial $[0,1]$ es precisamente el conjunto de pendientes a las que
se aproximan estas versiones suaves cuando $\beta\to\infty$ y $x\to0$ a la vez.

<!--en:340448b2-->
![Suavizado del vértice. Izquierda: $\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ se aproxima a $\mathrm{ReLU}$ a medida que crece $\beta$. Derecha: su pendiente $\sigma(\beta x)$ se empina hasta formar el escalón de $0$ a $1$; cerca de $x=0$, las pendientes de las aproximaciones suaves vecinas llenan el intervalo $[0,1]$, el subdiferencial de $\mathrm{ReLU}$ en el vértice.](../img/mdl-cal-softplus-relu.svg)

<!--en:ad5bda0b-->
Los subgradientes también proporcionan un criterio sencillo de optimalidad. Al
tomar $g=0$ en la :eqref:`eq_mdl-subgrad` obtenemos $f(y)\ge f(x)$ para todo
$y$, de modo que un punto $x$ es un minimizador global de una función convexa
$f$ si y solo si

<!--en:165cda7d-->
Ambos sentidos de la equivalencia son inmediatos a partir de esa sola línea.
Para $|x|$, la pertenencia $0 \in [-1,1]$ certifica que el origen es el mínimo
global aunque allí no exista derivada. Sin convexidad, en cambio, $f'(x)=0$ es
solo una condición necesaria (lema de Fermat): $x^3$ satisface $f'(0)=0$ y, sin
embargo, no tiene ningún mínimo.

<!--en:918a5c38-->
Extendemos los subgradientes a varias variables en la
:numref:`sec_mdl-convexity`, pero conviene señalar aquí una precaución: a
diferencia de un paso de gradiente verdadero, un paso de subgradiente no
garantiza el descenso. Justo en el mínimo de $|x|$, el número $g = \tfrac12$ es
un subgradiente válido, pero dar un paso hasta $x=-\eta/2$ en realidad aumenta
$|x|$. Por tanto, los métodos de subgradiente convergen reduciendo gradualmente
su tamaño de paso en lugar de garantizar un avance en cada paso
:cite:`Nesterov.2018`.

<!--en:ccdc6f82-->
### Puntos angulosos en una red

<!--en:b48aa6cb-->
Cada punto anguloso de una red neuronal proviene de un bloque convexo simple
como $|x|$, $\mathrm{ReLU}$ o la pérdida de bisagra (en inglés, hinge loss). En
ese punto, la diferenciación automática elige un elemento fijo del
subdiferencial de ese bloque (por ejemplo, $\mathrm{ReLU}'(0)=0$) y lo propaga
a través de la composición circundante mediante la regla de la cadena. Por
desgracia, encadenar subgradientes válidos de las piezas individuales puede
producir un número que ni siquiera es un subgradiente de la función compuesta.
El contraejemplo más sencillo es la función identidad escrita de manera
indirecta:

<!--en:cc1d3d46-->
Como $\varphi(x)=x$ en todo punto, su única pendiente verdadera en $0$ es $1$.
Sin embargo, al aplicar mecánicamente la regla de la cadena obtenemos
$\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$, que vale $1$ en todas
partes salvo en $x=0$, donde la convención $\mathrm{ReLU}'(0)=0$ da
$0 + 0 = 0$. Verifiquemos que la diferenciación automática hace precisamente
esto.

<!--en:f156c889-->
Como predijimos, la diferenciación automática devuelve pendiente $0$ para la
función identidad.

<!--en:83908fe4-->
Para provocar un error así es necesario que una preactivación caiga exactamente
en $0$. En aritmética real exacta, cuando los datos y los pesos iniciales se
extraen de distribuciones continuas, esto ocurre con probabilidad cero en
cualquier paso fijo. En aritmética finita de punto flotante, sin embargo, los
ceros exactos sí aparecen. :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` midieron
con qué frecuencia sucede en una pequeña red totalmente conectada. Citamos las
cifras de la fe de erratas de 2023 de los autores (la versión revisada del
artículo en arXiv), que corrige un error en los experimentos publicados e
invierte algunas de sus conclusiones. La retropropagación con
$\mathrm{ReLU}'(0)=0$ y con $\mathrm{ReLU}'(0)=1$ produjo gradientes distintos
en al menos un minilote (en inglés, minibatch) para todas las inicializaciones
en precisión de 16 bits, para algo menos de la mitad de las inicializaciones en
precisión de 32 bits y para ninguna en precisión de 64 bits.

<!--en:6a637d3a-->
Si esas discrepancias afectan al entrenamiento es una cuestión aparte, y la
respuesta resulta tranquilizadora: prácticamente en nada. En aritmética de 32
bits, solo se ven afectados unos pocos minilotes de cada millón, e incluso en
ellos los dos gradientes difieren en una magnitud relativa de apenas $10^{-3}$.
En los experimentos corregidos, cualquier elección de $\mathrm{ReLU}'(0)$ en
$[0,1]$ produce una pérdida de entrenamiento y una exactitud en prueba
prácticamente idénticas; el entrenamiento solo se degrada con elecciones
extremas como $\mathrm{ReLU}'(0)=10^4$, e incluso estas quedan controladas por
la normalización por lotes (en inglés, batch normalization) y por Adam. La
convención es, por tanto, una fuente real de pequeñas diferencias numéricas
entre ejecuciones, pero inofensiva. El ejercicio
:exref:`ex_mdl-single-variable-calculus-chained-subgradients` examina este
comportamiento a pequeña escala.

<!--en:bb2fdc59-->
Todo lo tratado en esta sección se centró en un único peso escalar. Una red
neuronal tiene millones de pesos que se mueven juntos: qué dirección conjunta
reduce la pérdida y qué significa la curvatura en muchas dimensiones son los
temas de la :numref:`sec_mdl-multivariable_calculus`.

<!--en:30ac03ff-->
## Resumen

<!--en:85f1e1aa-->
La derivada $f'(x)$ es la pendiente de la aproximación lineal
$f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$. A partir de esta aproximación
se demuestran las reglas de la suma, del producto y de la cadena, que permiten
derivar cualquier composición formada con una breve tabla de funciones
elementales, como $s'=\sigma$ para la función softplus. Para pasar de pendientes
en puntos aislados a garantías sobre intervalos, recurrimos al teorema del valor
medio y a su extensión de orden superior, el resto de Lagrange, que acota el
error del polinomio de Taylor de grado $n$ mediante un múltiplo de
$|x-x_0|^{n+1}$ siempre que $f^{(n+1)}$ esté acotada.

<!--en:967cdbf6-->
Aplicado en orden $n=1$, el resto de Lagrange proporciona el lema de descenso:
si $|f''|\le L$ en el intervalo del paso y $f'(x)\neq0$, todo paso de gradiente
con $0<\eta<2/L$ reduce estrictamente $f$. Al sustituir la cota global $L$ por
la curvatura local $f''(x_t)$ se obtiene el paso de Newton $-f'/f''$, que eleva
al cuadrado el error cerca de un minimizador con $f''>0$, pero puede divergir
lejos de él, incluso en una función estrictamente convexa. Por último, en los
vértices no diferenciables de una función convexa, el subdiferencial
$\partial f(x)$ reemplaza a la derivada y $0\in\partial f(x)$ caracteriza los
mínimos globales; la diferenciación automática selecciona un elemento en cada
punto anguloso y, aunque encadenar esas elecciones puede no producir un
verdadero subgradiente en punto flotante, el efecto sobre el entrenamiento es
despreciable.

<!--en:2294243a-->
## Ejercicios

<!--en:f54af9d8-->
1. **Suavidad de la pérdida logística.** El lema de descenso de la
   :eqref:`eq_mdl-descent` requiere una cota $L$ sobre la curvatura.
    1. Use el teorema del valor medio de la :eqref:`eq_mdl-mvt` para demostrar
       que, si $|f''| \le L$ en un intervalo, entonces $f'$ es $L$-Lipschitz en
       él. Recíprocamente, demuestre a partir de la definición de la
       :eqref:`eq_mdl-der_def` que una función $f$ dos veces diferenciable cuya
       derivada $f'$ es $L$-Lipschitz satisface $|f''| \le L$.
    1. La regresión logística con un peso $w$, entradas $a_i \in \mathbb{R}$ y
       etiquetas $y_i \in \{-1, 1\}$ minimiza

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       Exprese $\ell''$ en función de $\sigma$. Halle el menor $L$ para el cual
       $\ell'$ es $L$-Lipschitz en todo $\mathbb{R}$, así como los tamaños de
       paso para los cuales la :eqref:`eq_mdl-descent` garantiza un descenso
       desde cualquier punto inicial.
    1. Demuestre el lema de descenso cuando $f$ es solo diferenciable y $f'$ es
       $L$-Lipschitz en el intervalo del paso. Para $u=-\eta f'(x)$, sea
       $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$. Demuestre que
       $\psi(0)=0$ y $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$ para
       $t\in[0,1]$, y concluya que $\psi(1)\le0$ mediante el teorema del valor
       medio. Esta es la forma del lema que emplea la optimización para
       funciones de varias variables.
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`

<!--en:3385ce11-->
1. **Extremos de la entropía.** La entropía binaria de una moneda en la que
   sale cara con probabilidad $p$ es

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. Halle el mínimo de $f(x) = x\log x$ en $x \ge 0$, donde $f(0) = 0$ es el
       valor límite. ¿Por qué el mínimo no se encuentra en la frontera $x = 0$?
    1. Demuestre que $H'(p) = -\log\frac{p}{1-p}$, el logit negativo de $p$.
       Localice el punto estacionario de $H$ y clasifíquelo con el criterio de
       la segunda derivada.
    1. Calcule el límite de $H'(p)$ cuando $p \to 0$. Después parametrice la
       moneda mediante su logit $z$, de modo que $p = \sigma(z)$, y calcule
       $\frac{d}{dz}H(\sigma(z))$. ¿En cuál de las dos parametrizaciones es
       Lipschitz la pendiente de $H$ en todo el dominio, de modo que la
       :eqref:`eq_mdl-descent` certifique un mismo tamaño de paso de descenso de
       gradiente sobre $-H$ para todo punto inicial?

<!--en:213fb566-->
1. **Newton en mínimos degenerados.** Para $p > 1$, la función
   $f_p(x) = |x|^p/p$ es convexa y tiene su único mínimo en $x = 0$.
    1. Demuestre que $f_p$ es diferenciable en todo punto, incluido $0$, con
       $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$, y calcule $f_p''(x)$ para
       $x \neq 0$. ¿Para qué valores de $p$ existe $f_p''(0)$ y cuál es su
       valor?
    1. Demuestre que el método de Newton de la :eqref:`eq_mdl-newton` lleva
       todo $x_t \neq 0$ a $x_{t+1} = \frac{p-2}{p-1}\,x_t$. ¿Para qué valores
       de $p$ converge la iteración? ¿Con qué rapidez converge para $p = 4$?
    1. ¿Qué hipótesis del enunciado de convergencia local de la
       :numref:`subsec_mdl-newton` falla para $p = 4/3$ y cuál falla para
       $p = 4$?
    1. Para $p = 4/3$, la actualización amortiguada
       $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ acorta el paso de Newton
       en un factor $\alpha > 0$. ¿Para qué valores de $\alpha$ converge desde
       cualquier $x_0$ y a qué velocidad?

    *Adaptado de MIT 18.01SC,
    [Session 33 problems](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/),
    «Cube Root of x».*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`

<!--en:2906fcd7-->
1. [code] **Minimizadores en puntos angulosos.** Una máquina de vectores de
   soporte con un peso $x$, decaimiento de pesos $\lambda > 0$ y un único
   ejemplo de entrenamiento cuyo producto de etiqueta por entrada es igual a $1$
   minimiza

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. Calcule el subdiferencial de la pérdida de bisagra $\max(0, 1-x)$ en todo
       $x$ a partir de la :eqref:`eq_mdl-subgrad`.
    1. Dé por hecho que sumar una función convexa diferenciable $q$ a una
       función convexa $h$ suma $q'$ a cada subgradiente,
       $\partial(q + h)(x) = q'(x) + \partial h(x)$. Use la condición de
       optimalidad de la :eqref:`eq_mdl-subopt` para hallar el minimizador de
       $F$ para todo $\lambda > 0$. ¿Para qué valores de $\lambda$ se sitúa en
       el punto anguloso?
    1. Tome $\lambda = 1/2$ y ejecute el método de subgradiente
       $x_{t+1} = x_t - \eta_t g_t$ desde $x_0 = 0$ durante $10^4$ pasos, donde
       $g_t$ es el valor que devuelve la diferenciación automática para
       $F'(x_t)$ cuando la función bisagra se escribe como $\mathrm{ReLU}(1-x)$.
       Compare los pasos constantes $\eta_t = 0.1$ y $\eta_t = 0.01$ con los
       pasos decrecientes $\eta_t = 0.5/\sqrt{t+1}$. ¿Cómo depende la distancia
       final al minimizador de la programación del tamaño de paso?
    1. El punto anguloso $\{x = 1\}$ es un único punto, que una realización
       aleatoria extraída de una densidad alcanza con probabilidad cero. ¿Qué implican
       (b) y (c) para el argumento de la :numref:`subsec_mdl-nonsmooth-training`
       según el cual el entrenamiento rara vez encuentra un punto anguloso?

<!--en:b3beeda4-->
1. [code] **Subgradientes encadenados.** La diferenciación automática devuelve
   $\mathrm{ReLU}'(0) = 0$ y encadena este valor en toda expresión, como en la
   :numref:`subsec_mdl-nonsmooth-training`.
    1. Sean $f_1$ y $f_2$ funciones convexas, $g_1 \in \partial f_1(x)$,
       $g_2 \in \partial f_2(x)$ y $c_1, c_2 \ge 0$. Demuestre a partir de la
       :eqref:`eq_mdl-subgrad` que
       $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$. ¿Por qué este
       argumento no abarca $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$?
    1. Demuestre que, para todo número real $c$,

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       Prediga el valor que devuelve la diferenciación automática para $k_c'(0)$
       y compruebe la predicción para $c = 0$, $1$ y $5$. ¿Para qué valores de
       $c$ es el valor devuelto un subgradiente de $|x|$ en $0$?
    1. Ejecute el descenso de gradiente con la derivada de la diferenciación
       automática sobre $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$
       durante $10$ pasos desde $x_0 = 0.5$, una vez con $\eta = 0.125$ y otra
       con $\eta = 0.1$. ¿Qué ocurre en cada ejecución? ¿Por qué se comportan de
       forma distinta los dos tamaños de paso? ¿Qué implica esa diferencia para
       el argumento de probabilidad cero de la
       :numref:`subsec_mdl-nonsmooth-training` en aritmética de punto flotante?
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`

<!--en:9eb40e47-->
1. **Descenso cuártico.** ● El mínimo de $f(x) = x^4/4$ es plano, ya que
   $f''(0) = 0$. El descenso de gradiente de la :eqref:`eq_mdl-gd-loop` sobre
   $f$ toma la forma $x_{t+1} = x_t - \eta x_t^3$.
    1. Con ayuda del problema
       :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a, halle el
       menor $L$ para el cual $f'$ es $L$-Lipschitz en $[-R, R]$. ¿Qué puntos
       iniciales $x_0$ abarca el lema de descenso de la :eqref:`eq_mdl-descent`
       para un $\eta$ dado? ¿Por qué ningún $\eta$ fijo los abarca a todos?
    1. Demuestre que los iterados convergen a $0$ si $\eta x_0^2 < 2$ y
       divergen si $\eta x_0^2 > 2$. ¿Qué ocurre cuando $\eta x_0^2 = 2$?
       Compare este umbral con los puntos iniciales cubiertos en (a).
    1. Demuestre que $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$ y concluya que
       $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$. Compruebe la predicción para
       $\eta = 0.1$ y $x_0 = 1$ en $t = 10$, $100$ y $1000$. ¿Cómo se compara
       esta velocidad con la del descenso de gradiente sobre $x^2$ y con la del
       método de Newton sobre $x^4/4$ en el problema
       :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b?
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`

<!--en:f8c7e56a-->
1. [code] **Diferencias centrales.** ● Tanto la diferencia hacia adelante
   $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ como la diferencia central
   $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ aproximan $f'(x)$.
    1. Use el resto de Lagrange de la :eqref:`eq_mdl-lagrange` para demostrar que
       $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ y
       $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$ para algunos $\xi$,
       $\xi'$ cercanos a $x$, donde $f$ es tres veces continuamente
       diferenciable (la continuidad de $f'''$ funde dos puntos del resto en uno
       solo). Desarrolle $f(x\pm\epsilon)$ hasta el orden necesario y reste.
    1. Para $f(x)=x^2+1701(x-4)^3$ en $x=4$, demuestre que los dos errores son
       $\epsilon+1701\epsilon^2$ y $1701\epsilon^2$. En $\epsilon=0.1$ valen
       $17.11$ y $17.01$, casi iguales. La diferencia central eleva el orden del
       error, lo cual solo ayuda cuando $\epsilon$ es pequeño. ¿Para qué
       $\epsilon$ es el error central cien veces menor que el error hacia
       adelante?

   En punto flotante, el redondeo impone un límite inferior a $\epsilon$. El
   ejercicio de comprobación de gradientes de la
   :numref:`sec_mdl-chain-rule-graphs` lo equilibra con el error de truncamiento
   de (a).
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`

<!--en:149f6a72-->
1. [code] **Descenso de gradiente más allá de $2/L$.** ●● En $f(x) = x^2$, todo
   tamaño de paso $\eta > 2/L$ diverge. En otras funciones, el descenso de
   gradiente por encima de este umbral puede estabilizarse en una oscilación
   :cite:`Chen.Bruna.2023`, una versión unidimensional del borde de estabilidad
   :cite:`Cohen.Kaur.Li.ea.2021`. Sea $x^\star$ un minimizador local de una
   función $f$ cuatro veces continuamente diferenciable con $f''(x^\star) > 0$,
   y escriba $T(x) = x - \eta f'(x)$ para un paso de la :eqref:`eq_mdl-gd-loop`.
    1. Use la :eqref:`eq_mdl-mvt` para demostrar que los iterados que
       comienzan suficientemente cerca de $x^\star$ convergen a este punto si
       $\eta < 2/f''(x^\star)$. Demuestre que, si $\eta > 2/f''(x^\star)$, todo
       iterado en algún entorno de $x^\star$, distinto del propio $x^\star$,
       va seguido de otro más alejado de $x^\star$.
    1. Una órbita de periodo 2 es un par $a \neq b$ con $T(a) = b$ y $T(b) = a$.
       Demuestre que, para toda órbita de periodo 2, existe un punto $\xi$
       estrictamente entre $a$ y $b$ tal que $f''(\xi) = 2/\eta$.
    1. Sea $\eta = (1 + \delta)\,2/f''(x^\star)$ con un $\delta > 0$ pequeño.
       Desarrolle $T(T(x))$ alrededor de $x^\star$ hasta tercer orden y
       demuestre que existe una órbita de periodo 2 cerca de $x^\star$ que atrae
       a los iterados cercanos si

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       Deduzca la semianchura $|a - b|/2$ de la órbita al orden dominante en
       $\delta$.
    1. Ejecute el descenso de gradiente sobre el doble pozo
       $f(x) = \tfrac14 (x^2 - 1)^2$ desde $x_0 = 0.5$ durante $5000$ pasos para
       cada tamaño de paso $\eta \in [0.9, 1.5]$, y represente los últimos $100$
       iterados frente a $\eta$. Compare la semianchura de la órbita cerca de
       $\eta = 1$ con (c). Compare el intervalo de $\eta$ con una órbita estable
       de periodo 2 con el intervalo $1 < \eta < \sqrt{4.5} - 1$ en el que
       :citet:`Chen.Bruna.2023` demuestran la convergencia a la órbita desde casi
       todo $0 < x_0 < 1$.
    1. Prediga a partir de (c) qué hace el descenso de gradiente con
       $\eta = 2.02$ sobre $\log\cosh x$ y sobre $x^2/2 + x^4/4$, funciones que
       tienen ambas $x^\star = 0$ y $f''(x^\star) = 1$. Confirme las
       predicciones ejecutando ambos casos desde $x_0 = 0.01$ durante $500$
       pasos.

<!--en:ae90a31b-->
[Discusiones](https://d2l.discourse.group/t/412)

<!--en:9f4b9bd3-->
[Discusiones](https://d2l.discourse.group/t/1088)

<!--en:415a90a4-->
[Discusiones](https://d2l.discourse.group/t/1089)

<!--en:415a90a4-2-->
[Discusiones](https://d2l.discourse.group/t/1089)

<!--en:3787f670-->
Cálculo de una variable<br>**aproximación lineal · reglas de derivación · teorema del valor medio · resto de Taylor · lema de descenso · método de Newton · subgradientes**

<!--en:878a47c1-->
::: {.slide title="Predicción por pendiente local y desviación por curvatura"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:2fdd81d5-->
- **Pérdida logística 1D de referencia:** $\ell(w) = \log(1 + e^{-w}) = s(-w)$ en $w = 0$ tiene $\ell(0) = \log 2 \approx 0.693147$ y pendiente $\ell'(0) = -\tfrac{1}{2}$.

<!--en:f5a905ad-->
- **Predicción de primer orden:** Avanzar hasta $w = 0.1$ por la recta tangente predice $0.693147 - 0.05 = 0.643147$.

<!--en:64689552-->
- **Brecha de curvatura de segundo orden:** La pérdida real $\ell(0.1) \approx 0.644397$ difiere en $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$ ($\ell''(0) = 1/4$).

<!--en:4accdc2e-->
::: {.slide title="Al ampliar: las curvas suaves se aplanan sobre sus tangentes"}

<!--en:9914b045-->
[Intuición geométrica]{.kicker}

<!--en:db1414f0-->
- **Linealidad local:** Al ampliar la gráfica de una función suave $f(x)$ alrededor de un punto base $x_0$, la curva se aplana hasta volverse visualmente indistinguible de una recta.

<!--en:5c406c92-->
- **Reducir la ventana de visualización:** Para $f(x) = \sin(x^x)$ cerca de $x_0 = 2$, reducir el semiancho diez veces de $0.6$ a $0.06$ y luego a $0.006$ hace que la curva (trazo continuo) coincida con su recta tangente (trazo discontinuo).

<!--en:bd04062e-->
- **La cuestión central de la optimización:** La derivada es la pendiente de esta recta límite, mientras que la segunda derivada mide con qué rapidez se aparta la curva de ella al ensanchar la ventana.

<!--en:56712c14-->
::: {.slide title="De los cocientes de diferencias de la secante a la tangente"}

<!--en:a8bb29fe-->
[La derivada]{.kicker}

<!--en:3f749b9b-->
- **Pendiente de la secante (cociente de diferencias):** La recta que une $(x, f(x))$ y $(x+\epsilon, f(x+\epsilon))$ tiene pendiente:
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$

<!--en:5ae918a8-->
- **Paso al límite:** Cuando $\epsilon \to 0$, la recta secante gira hacia la recta tangente, y su pendiente límite define la **derivada** $f'(x) = \frac{df}{dx}(x)$.

<!--en:06a32e4d-->
- **Cuando existe el límite:** Se dice que $f$ es *diferenciable* en $x$; si los límites de la secante por la izquierda y por la derecha discrepan (como en $|x|$ en $x = 0$), no existe recta tangente.

<!--en:dbc0a3e5-->
::: {.slide title="Por qué son frágiles los tamaños de paso en diferencias finitas"}

<!--en:a6dc8563-->
[Riesgos numéricos]{.kicker}

<!--en:61f07584-->
¿Cuán pequeño debe ser $\epsilon$ para que una diferencia finita $(f(x+\epsilon)-f(x))/\epsilon$ estime $f'(x)$ con exactitud? No existe un umbral universal porque los términos de orden superior pueden dominar con tamaños de paso moderados:

<!--en:9e03d052-->
- **Un polinomio de alta curvatura:** Tomar $f(x) = x^2 + 1701(x-4)^3$ en $x = 4$, donde la derivada verdadera es $f'(4) = 2(4) = 8$.

<!--en:b598fc10-->
- **Cociente de diferencias exacto:** Al desarrollar $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$ se obtiene la pendiente de la secante $8 + \epsilon + 1701\epsilon^2$.

<!--en:79ecf355-->
- **Convergencia retrasada:** En $\epsilon = 0.1$, el término cúbico suma $17.01$ y produce $25.11$ (más de $3\times$ la pendiente verdadera). La diferenciación automática evita elegir $\epsilon$ por completo al propagar reglas exactas de derivación.

<!--en:a075bd49-->
::: {.slide title="Aproximación lineal y resto o pequeña"}

<!--en:d7ff38ac-->
[Modelo de primer orden]{.kicker}

<!--en:84bed6ed-->
- **Equivalencia de la aproximación lineal:** $f$ es diferenciable en $x$ con derivada $f'(x)$ si y solo si $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$, donde $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$.

<!--en:dfbcc6ff-->
- **Demostración:** Dividir $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ por $\epsilon$ muestra que $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$.

<!--en:ca911025-->
- **Continuidad:** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$.

<!--en:de0f7cad-->
::: {.slide title="Derivadas elementales y por qué la base e es especial"}

<!--en:e1f0e5a2-->
[Reglas de derivación]{.kicker}

<!--en:fe3a86b1-->
- **Funciones elementales en forma cerrada:** La diferenciación automática descompone toda pérdida en constantes, potencias ($nx^{n-1}$), exponenciales ($e^x$), logaritmos ($1/x$) y funciones trigonométricas.

<!--en:9afb68f7-->
- **Por qué la base $e$ es única:** Factorizar $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$ muestra que $e$ es la única base con pendiente unitaria en $x = 0$.

<!--en:9f72001b-->
::: {.slide title="Demostración local de las reglas de suma, producto y cadena"}

<!--en:ec9e5f24-->
[Álgebra de derivadas]{.kicker}

<!--en:38416a1c-->
- **Regla de la suma $(g+h)' = g' + h'$:** Sumar modelos lineales combina dos restos $o(\epsilon)$ en $o(\epsilon)$.

<!--en:5e9e1d6c-->
- **Regla del producto $(gh)' = gh' + g'h$:** Multiplicar modelos lineales hace que el término cruzado $\epsilon^2 g'h' = o(\epsilon)$ se anule.

<!--en:e3076e2b-->
- **Regla de la cadena $(g \circ h)'(x) = g'(h(x))h'(x)$:** La composición multiplica las pendientes locales: $\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$.

<!--en:e51900fc-->
::: {.slide title="Funciones inversas, softplus, sigmoide y logit"}

<!--en:1e178678-->
[Ejemplo a lo largo de la sección]{.kicker}

<!--en:c203bec8-->
- **Softplus $\to$ sigmoide:** Derivar $s(x) = \log(1 + e^x)$ da $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$.

<!--en:d0be923e-->
- **Curvatura de la sigmoide:** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$ (con máximo en $x = 0$).

<!--en:2631420d-->
- **Inversa logit ($\sigma^{-1}(p) = \log\frac{p}{1-p}$):** Por $g'(y) = 1/f'(g(y))$, $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$ ($= 4$ en $p = 1/2$).

<!--en:9ff52901-->
::: {.slide title="Verificación numérica del decaimiento cuadrático del error"}

<!--en:7484a6ca-->
[Comprobación empírica]{.kicker}

<!--en:c72ef711-->
Para la pérdida logística $\ell(w) = s(-w) = \log(1+e^{-w})$, la regla de la cadena da $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$ y curvatura $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$. Reducir $\epsilon$ diez veces reduce cien veces la diferencia del modelo lineal:

<!--en:f96fca0b-->
El cociente $\text{gap}/\epsilon^2$ converge a $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$. La ligera discrepancia $0.1249$ en $\epsilon = 0.1$ proviene del término de Taylor de cuarto orden $-\epsilon^4/192$.

<!--en:0b82647a-->
::: {.slide title="El lema de Fermat y el teorema del valor medio"}

<!--en:28b4e129-->
[De puntos a intervalos]{.kicker}

<!--en:09901f36-->
Para inferir el comportamiento de una función en todo un intervalo $[a, b]$ a partir de derivadas puntuales, el cálculo se apoya en el lema de Fermat y el teorema del valor medio:

<!--en:3997496a-->
- **Lema de Fermat:** Si $f$ alcanza un extremo local interior en $\xi$ y es diferenciable allí, los cocientes de diferencias por la izquierda y por la derecha tienen signos opuestos, lo que obliga a que $f'(\xi) = 0$.

<!--en:59f447b2-->
- **Teorema del valor medio:** Si $f$ es continua en $[a,b]$ y diferenciable en $(a,b)$, restar la cuerda secante y aplicar el teorema de Rolle proporciona un punto interior $\xi \in (a,b)$ donde la tangente es paralela a la cuerda:
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$

<!--en:bcea6079-->
- **La diferenciabilidad en todo el interior es esencial:** En $[-1,1]$, $|x|$ tiene una cuerda horizontal ($|-1|=|1|$), pero ningún punto tiene pendiente $0$.

<!--en:698c4c59-->
::: {.slide title="Consecuencias del teorema del valor medio y descenso de gradiente 1D"}

<!--en:106df48d-->
[Optimización de primer orden]{.kicker}

<!--en:dfc583bd-->
- **Garantías en intervalos del teorema del valor medio:** Como $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$, $f' > 0$ en un intervalo implica que $f$ es estrictamente creciente, $f' < 0$ implica que es estrictamente decreciente, y un cambio de signo de $f'$ de $-$ a $+$ al pasar por $x_0$ certifica un mínimo local estricto.

<!--en:6efd2909-->
- **Actualización del descenso de gradiente 1D:** Avanzar en sentido contrario a la pendiente un paso $\epsilon = -\eta f'(x_t)$ con tasa de aprendizaje $\eta > 0$ da:
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$

<!--en:1ce7d571-->
- **Descenso de primer orden frente a sobrepaso:** El modelo lineal predice $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$, pero como una recta ignora la curvatura, un $\eta$ demasiado grande sobrepasa el valle.

<!--en:a4371cea-->
::: {.slide title="Cinco regímenes de tamaño de paso en un cuenco cuadrático"}

<!--en:1e95c4dc-->
[Umbral de estabilidad]{.kicker}

<!--en:4fc2dcc6-->
En $f(x) = x^2$, donde $f'(x) = 2x$ y la curvatura es $f''(x) \equiv 2$, el descenso de gradiente sigue la recurrencia exacta $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$ y converge si y solo si $|1 - 2\eta| < 1$ ($0 < \eta < 1 = 2/f''$):

<!--en:02cd92ed-->
- **$0 < \eta < \tfrac{1}{2}$ (monótono prudente):** Con $\eta = 0.05$, los iterados descienden lentamente por un lado del cuenco ($x_{10} = 0.349$).

<!--en:fc0c0d59-->
- **$\eta = \tfrac{1}{2} = 1/f''$ (exacto en un paso):** Llega de inmediato a $x_1 = 0$.

<!--en:83fea6e5-->
- **$\tfrac{1}{2} < \eta < 1$ (oscilación amortiguada):** Con $\eta = 0.9$, los iterados saltan al otro lado del valle y decaen ($x_{10} = 0.107$).

<!--en:8a4cd993-->
- **$\eta = 1 = 2/f''$ frente a $\eta > 1$:** Con $\eta = 1$, los iterados rebotan indefinidamente entre $\pm x_0$; con $\eta = 1.1$, divergen explosivamente ($x_{10} = +6.19$).

<!--en:fb24896d-->
::: {.slide title="Curvatura y criterio de la segunda derivada"}

<!--en:5dac73e9-->
[Geometría de segundo orden]{.kicker}

<!--en:fddd8c7b-->
- **Segunda derivada $f'' = \frac{d^2 f}{dx^2}$:** Mide la tasa de cambio de la pendiente $f'$.

<!--en:6d99243a-->
- **Mínimo local estricto ($f'(x_0)=0, f''(x_0)>0$):** Como $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$, la pendiente $f'$ es negativa justo a la izquierda de $x_0$ y positiva justo a la derecha; por el teorema del valor medio, $f$ desciende hacia $x_0$ y luego asciende (fila superior: cuenco).

<!--en:49723cd0-->
- **Máximo local estricto ($f'(x_0)=0, f''(x_0)<0$):** La pendiente $f'$ pasa de $+$ a $-$ (fila central: cúpula).

<!--en:ede60566-->
- **Caso plano no concluyente ($f''(x_0)=0$):** En $x_0 = 0$, $x^3$ (inflexión), $x^4$ (mínimo) y $-x^4$ (máximo) cumplen todos $f'(0) = f''(0) = 0$ (fila inferior).

<!--en:7f381acd-->
::: {.slide title="Modelos locales de orden superior: polinomios de Taylor"}

<!--en:ae4c2bd3-->
[Desarrollo de Taylor]{.kicker}

<!--en:1d818021-->
- **Ajuste de $n$ derivadas en $x_0$:** El único polinomio de grado $n$ cuyo valor y primeras $n$ derivadas coinciden con los de $f$ en $x_0$ es el **polinomio de Taylor**:
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$

<!--en:154621db-->
- **Recta tangente ($P_1$) frente a mejor parábola ($P_2$):** Para $\sin x$, $P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ sigue la curvatura en una ventana mucho más amplia que $P_1$.

<!--en:778b4bd4-->
- **Softplus en $x_0 = 0$:** Como $s'''(0) = 0$ y $s^{(4)}(0) = -\tfrac{1}{8}$, $P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$ y aproxima $s(0.5)$ con un error de $5 \times 10^{-6}$.

<!--en:56c1305b-->
::: {.slide title="Resto de Lagrange: error exacto mediante el teorema de Rolle"}

<!--en:58d604fe-->
[Cotas de error]{.kicker}

<!--en:df3257e9-->
- **Resto exacto de Lagrange:** Si $f$ es $(n+1)$ veces diferenciable, $f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$ para algún $\xi$ estrictamente entre $x_0$ y $x$.

<!--en:ca3d749c-->
- **Demostración telescópica:** Al variar el punto base $t$ en $G(t)$ y aplicar el teorema de Rolle ($G'(\xi) = 0$), los términos adyacentes se cancelan por la regla del producto.

<!--en:9d0498fa-->
- **Casos particulares clave:** $n = 0$ es el teorema del valor medio; $n = 1$ da $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$.

<!--en:d5f338b8-->
::: {.slide title="Verificación de la escala del resto de Taylor en ejes log-log"}

<!--en:078a4810-->
[Orden de precisión]{.kicker}

<!--en:875989cc-->
Cuando $|f^{(n+1)}|$ está acotada cerca de $x_0$, el error en el peor caso de $P_n$ en $|x - x_0| \le h$ escala como $O(h^{n+1})$, de modo que reducir a la mitad la ventana $h$ divide el error por $2^{n+1}$ ($4$ para $P_1$, $8$ para $P_2$ y $16$ para $P_3$):

<!--en:b33fd3b7-->
- **Prueba de $e^x$ en torno a $x_0 = 0$:** Aquí $P_n(x) = \sum_{k=0}^n x^k/k!$ y $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$.

<!--en:ba7a84bb-->
- **Razones de reducción sucesiva a la mitad:** En las ventanas $h \in \{0.4, 0.2, 0.1, 0.05\}$, las razones consecutivas de error se aproximan a $2^{n+1} = 4, 8, 16$.

<!--en:8067869d-->
- **Pendientes log-log:** En ejes log-log, $\log(\text{error}) \approx (n+1)\log h + c$ da lugar a rectas de pendientes $2$, $3$ y $4$.

<!--en:1e1bb12e-->
::: {.slide title="Funciones analíticas frente a funciones suaves: cuándo fallan las series"}

<!--en:f57e5ef5-->
[Trampa de la analiticidad]{.kicker}

<!--en:449271c6-->
- **Cuándo converge la serie infinita a $f$:** Para $e^x$, $|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$ cuando $n \to \infty$ para todo $x \in \mathbb{R}$ porque los factoriales superan a las potencias, lo que demuestra que $e^x = \sum_{n=0}^\infty x^n/n!$.

<!--en:0c75fe6a-->
- **Suave ($C^\infty$) no implica analítica:** La función de valle plano $f(x) = e^{-1/x^2}$ (con $f(0) = 0$) es infinitamente diferenciable en todas partes, pero $f^{(n)}(0) = 0$ para todo $n \ge 0$.

<!--en:50400f0f-->
- **Por qué la optimización usa $P_n$ finitos:** Su serie de Taylor en $0$ es idénticamente $0$ y coincide con $f$ solo en $x = 0$. Por ello, todas las demostraciones de optimización usan $P_1$ o $P_2$ finitos con el resto exacto de Lagrange $R_n$.

<!--en:50ab973e-->
::: {.slide title="El lema de descenso y los tamaños de paso seguros"}

<!--en:5f0f884a-->
[Garantía de optimización]{.kicker}

<!--en:6bddbf95-->
Al aplicar el resto de Lagrange con $n = 1$, una cota $L$ sobre la curvatura ($|f''| \le L$, o gradiente $L$-Lipschitz $|f'(u)-f'(v)| \le L|u-v|$) se convierte en un tamaño de paso seguro garantizado para el descenso de gradiente:

<!--en:5eaf58c5-->
- **Techo cuadrático superior:** Como $f''(\xi) \le L$, cualquier paso $u$ cumple $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$.

<!--en:b30ad441-->
- **Sustitución de $u = -\eta f'(x)$:**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$

<!--en:e691d3e9-->
- **Intervalo seguro y paso óptimo:** La pérdida decrece estrictamente siempre que $0 < \eta < 2/L$ y $f'(x) \ne 0$. El descenso garantizado se maximiza en $\eta = 1/L$ (el vértice de la parábola techo), con una reducción de al menos $f'(x)^2/(2L)$.

<!--en:2380a225-->
- **Comprobación con la pérdida logística:** Como $\ell''(w) \le \tfrac{1}{4} = L$, todo $\eta < 8$ es globalmente seguro y $\eta = 1/L = 4$ es óptimo.

<!--en:8dabf973-->
::: {.slide title="Método de Newton: salto al mínimo de la parábola"}

<!--en:f20fdef3-->
[Optimización de segundo orden]{.kicker}

<!--en:794223b4-->
- **Uso de la curvatura local $f''(x_t)$ en lugar de $L$ global:** Ajustar la parábola local de Taylor $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$.

<!--en:e9803d8e-->
- **Minimización de $q(x)$ cuando $f''(x_t) > 0$:** Igualar $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$ produce la **actualización de Newton**:
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$

<!--en:48fabfc6-->
- **Convergencia cuadrática cerca de $x^\star$:** Desarrollar $0 = f'(x^\star)$ en torno a $x_t$ a primer orden con el resto de Lagrange da la recurrencia del error $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$, que eleva al cuadrado el error en cada paso.

<!--en:5ca578e5-->
::: {.slide title="Convergencia cuadrática de Newton frente a divergencia lejos del mínimo"}

<!--en:09c20191-->
[Cuenca de atracción]{.kicker}

<!--en:ad81c0e9-->
Cerca de un minimizador con $f''(x^\star) > 0$, el método de Newton duplica el número de dígitos correctos en cada paso; sin embargo, lejos de $x^\star$, la pequeña curvatura local vuelve casi plana la parábola y lanza los iterados fuera de la cuenca de atracción:

<!--en:eb3b5d8a-->
En la función estrictamente convexa $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$, donde $f'(x)=\arctan x$ y $f''(x)=1/(1+x^2)$, Newton converge desde $x_0 = 1.3$, pero diverge de forma descontrolada desde $x_0 = 1.4$ ($|x_0| \gtrsim 1.39$) salvo que el paso esté **amortiguado**.

<!--en:5b2be2af-->
::: {.slide title="Vértices no diferenciables y subdiferenciales"}

<!--en:5be85ade-->
[Cálculo no suave]{.kicker}

<!--en:850c7493-->
- **Pendientes laterales discrepantes:** En $x = 0$, $|x|$ tiene $f'_-(0) = -1$ y $f'_+(0) = +1$, mientras que $\mathrm{ReLU}(x) = \max(0, x)$ tiene $f'_-(0) = 0$ y $f'_+(0) = +1$.

<!--en:2ae52d58-->
- **Subgradientes convexos:** Una pendiente $g$ es un **subgradiente** de una función convexa $f$ en $x$ si su recta sirve de soporte inferior a la gráfica para todo $y$:
  $$f(y) \ge f(x) + g\,(y - x)$$

<!--en:b82f3a28-->
- **El subdiferencial $\partial f(x)$:** En un vértice, las pendientes de soporte forman el intervalo $[f'_-(x), f'_+(x)]$, por lo que $\partial |x|(0) = [-1, 1]$ y $\partial\,\mathrm{ReLU}(0) = [0, 1]$.

<!--en:090f45e8-->
- **Optimalidad convexa:** Un punto $x^\star$ es un mínimo global de una función convexa $f$ si y solo si $0 \in \partial f(x^\star)$.

<!--en:a573186c-->
::: {.slide title="El suavizado de ReLU explica el intervalo subdiferencial"}

<!--en:e8c42aee-->
[Pendientes límite]{.kicker}

<!--en:ce1f4a5d-->
- **Aproximación con softplus agudizada:** La función suave $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ converge uniformemente a $\mathrm{ReLU}(x)$ cuando $\beta \to \infty$.

<!--en:e90169fc-->
- **Las pendientes llenan $[0, 1]$ cerca del punto anguloso:** Su derivada es $\sigma(\beta x)$, que pasa suavemente de $0$ a $1$ en una ventana de anchura $O(1/\beta)$ alrededor del origen.

<!--en:f1699632-->
- **Convención de los frameworks en $x = 0$:** En el vértice exacto $x = 0$, los frameworks devuelven un valor fijo de $\partial f(0)$ por convención:

<!--en:d674449a-->
::: {.slide title="Peculiaridades de los subgradientes encadenados en punto flotante"}

<!--en:e757f247-->
[Diferenciación automática en puntos angulosos]{.kicker}

<!--en:5b545aba-->
Encadenar convenciones fijas de subgradiente a lo largo de un grafo compuesto puede producir un número que no es un subgradiente válido de la función compuesta:

<!--en:b319c840-->
- **La función identidad escrita con dos puntos angulosos:** Para $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$, la derivada verdadera es $1$ en todo punto; sin embargo, en $x = 0$ el encadenamiento mecánico con $\mathrm{ReLU}'(0) = 0$ devuelve $0 + 0 = 0$:

<!--en:3adad43a-->
**Por qué el entrenamiento con SGD no se ve afectado (Bertoin et al., 2021, según su fe de erratas de 2023):** Para que aparezca esta discrepancia es necesario que una preactivación caiga exactamente en $0.0$. En aritmética `float32` de 32 bits, cambiar $\mathrm{ReLU}'(0)$ dentro de $[0, 1]$ solo altera los gradientes en unos pocos minilotes de cada millón en $\sim 10^{-3}$, lo que da una exactitud idéntica en entrenamiento y prueba.

<!--en:4f9b1c6d-->
::: {.slide title="Repaso de conceptos: cálculo de una variable"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:8ea0808f-->
Resolver estas tres preguntas con el resto de Taylor, el lema de descenso y la definición de subdiferencial:

<!--en:64d55e76-->
1. **Escala del error de Taylor:** Para una función suave con cuarta derivada acotada, ¿en qué factor se reduce el error en el peor caso del polinomio cúbico de Taylor $P_3(x)$ en $|x - x_0| \le h$ al dividir $h$ entre $3$?

<!--en:db97c316-->
2. **Tasa de aprendizaje segura:** Sea una pérdida $\ell(w)$ que satisface $|\ell''(w)| \le L = 10$ en todo punto. ¿Qué tamaños de paso $\eta$ garantizan la disminución de $\ell$ según el lema de descenso y qué $\eta$ maximiza la reducción garantizada en un paso?

<!--en:d5a5683c-->
3. **Optimalidad por subgradiente:** Para $F(x) = |x| + \frac{1}{2}(x - 1)^2$, utilizar $\partial F(0) = \partial|x|(0) + (0 - 1)$ para comprobar si $x = 0$ es el minimizador global.

<!--en:557b98b6-->
**Respuestas:**

<!--en:472ef86f-->
1. Por el resto de Lagrange, $|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$, de modo que dividir $h$ entre $3$ reduce la cota de error en un factor de $3^4 = 81$.

<!--en:a747b200-->
2. Todo tamaño de paso $0 < \eta < 2/L = 0.2$ garantiza que $\ell$ disminuya, y $\eta^\star = 1/L = 0.1$ maximiza la reducción garantizada $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$.

<!--en:8bc001c2-->
3. En $x = 0$, $\partial F(0) = [-1, 1] - 1 = [-2, 0]$. Como $0 \in [-2, 0]$, se cumple la condición de optimalidad $0 \in \partial F(0)$ y $x = 0$ es el único minimizador global.

<!--en:4f4afb25-->
::: {.slide title="Resumen: herramientas de cálculo de una variable"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:9554c097-->
| Concepto / Teorema | Formulación matemática | Papel en el aprendizaje profundo y la optimización |

<!--en:f7a7c904-->
| **Aproximación lineal** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | Modelo local de pendiente; demuestra las reglas de la suma, el producto y la cadena |

<!--en:c5d14e95-->
| **Softplus y sigmoide** | $s(x)=\log(1+e^x)$, $s'=\sigma$, $s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | Equivalente suave de $\mathrm{ReLU}$; curvatura de la pérdida logística binaria |

<!--en:4ada72eb-->
| **Teorema del valor medio** | $f'(\xi) = \frac{f(b)-f(a)}{b-a}$ para algún $\xi \in (a,b)$ | Conecta las derivadas puntuales con la monotonía en un intervalo |

<!--en:ee9929c2-->
| **Taylor y resto de Lagrange $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | Cuantifica el error de truncamiento $O(h^{n+1})$ de los modelos locales de grado $n$ |

<!--en:270489d6-->
| **Lema de descenso** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | Certifica tasas de aprendizaje seguras $0 < \eta < 2/L$ y la óptima $\eta = 1/L$ |

<!--en:1157889c-->
| **Método de Newton** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$, $e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | Minimiza la parábola local $P_2$; convergencia local cuadrática |

<!--en:3cde1152-->
| **Subdiferencial** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | Trata los puntos angulosos de $\mathrm{ReLU}$ y $\|x\|$; mínimo global si y solo si $0 \in \partial f(x)$ |
