<!--en:59be8661-->
# Variables aleatorias

<!--en:8312be12-->
En la :numref:`sec_prob` construimos la probabilidad mediante el conteo. Un dado tiene seis caras, una etiqueta pertenece a una de diez clases y la probabilidad de un suceso es la suma de las probabilidades de sus resultados. La mayoría de los números con los que trabaja una red neuronal no son así. La intensidad de un píxel, un peso extraído en la inicialización o el ruido gaussiano que un modelo de difusión añade a una imagen pueden tomar cualquier valor dentro de un intervalo, y hay demasiados valores para enumerarlos uno por uno. ¿Cuál es, entonces, la probabilidad de uno solo de ellos?

<!--en:30c68742-->
Pensemos en un dardo lanzado a un tablero redondo con tan poco cuidado que tiene la misma probabilidad de caer en cualquier punto, y supongamos que se clava a la mitad del radio desde el centro. Si nos preguntaran cuán probable era eso, redondearíamos la distancia (por ejemplo, entre $0.45$ y $0.55$ radios), lo cual ocurre aproximadamente una de cada diez veces. Pedir un dígito más de precisión hace que la probabilidad sea diez veces menor, y otro dígito la reduce de nuevo diez veces. Con infinitos dígitos la probabilidad es cero y, sin embargo, el dardo cayó claramente en algún lugar.

<!--en:a104fe7b-->
La salida consiste en dejar de preguntar por la probabilidad de un punto aislado y preguntar, en cambio, con qué rapidez se acumula la probabilidad cerca de él. Cada vez que estrechamos el intervalo diez veces, su probabilidad se reduce diez veces, de modo que el cociente entre probabilidad y anchura permanece constante. Esta probabilidad por unidad de longitud es la *densidad*. Con ella, todas las herramientas de la probabilidad discreta se extienden a magnitudes que varían de forma continua al sustituir las sumas por integrales.

<!--en:80bd6322-->
Parte de lo que sigue retoma la :numref:`sec_prob`, ahora extendida a variables continuas y respaldada por demostraciones: allí ya motivamos la media y la varianza, así que pasamos directamente a sus formas continuas y a su álgebra. Junto con ellas, introducimos la propia densidad, un método general para extraer muestras a partir de la función de distribución acumulada, las cotas de cola de Markov y Chebyshev, y una densidad con forma de campana cuyas colas son tan pesadas que ambas cotas fallan. Si solo conserva dos resultados de esta sección, que sean la relación entre la densidad y la función de distribución acumulada (:eqref:`eq_mdl-cdf_deriv`) y la desigualdad de Markov (:eqref:`eq_mdl-markov`), de la cual se derivan las demás cotas de cola de este capítulo. Seguiremos el ejemplo del dardo a lo largo de toda la sección, centrándonos en un solo número, su distancia al centro, y dejaremos sus dos coordenadas y las transformaciones de densidades para la :numref:`sec_mdl-joint-distributions`.

<!--en:dda2e5ce-->
## Densidades

<!--en:57cc73a4-->
Desarrollamos la idea de densidad en tres pasos: primero en un solo punto, como límite de intervalos cada vez más estrechos; después sobre un intervalo, como el área bajo una curva; y, por último, mediante la función que acumula esa área, la cual además proporciona una forma práctica de extraer muestras aleatorias.

<!--en:6498ae3d-->
### De los intervalos a la densidad

<!--en:103b29bd-->
Para precisar qué significa «probabilidad por unidad de longitud», necesitamos primero la probabilidad de que el dardo caiga dentro de un cierto intervalo de distancias. Sea $R$ la distancia del dardo al centro de un tablero de radio $1$. El dardo cae a una distancia de a lo sumo $r$ del centro siempre que acierta en el disco de radio $r$. Como todas las zonas del tablero son igualmente probables, esta probabilidad es la fracción del área del tablero que ocupa ese disco:

<!--en:508cb5eb-->
La mitad del radio concentra solo una cuarta parte de la probabilidad, porque contiene solo una cuarta parte del área. Por tanto, un intervalo de anchura $\epsilon$ centrado en $0.5$ tiene probabilidad $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$, lo que produce los valores del ejemplo inicial:

<!--en:9d99c0bd-->
| intervalo | anchura $\epsilon$ | probabilidad | probabilidad $/\ \epsilon$ |

<!--en:7a713eb4-->
Cada estrechamiento en un factor de diez divide la probabilidad por diez y deja el cociente inalterado. Ese cociente límite es la magnitud que queremos nombrar. La *densidad de probabilidad* de una variable aleatoria $X$ en $x$ es la probabilidad por unidad de longitud cerca de $x$,

<!--en:016cbcc1-->
siempre que este límite exista. De forma equivalente, para un intervalo corto, la probabilidad es aproximadamente su longitud multiplicada por la densidad,

<!--en:f8774122-->
con un error que decrece más rápido que $\epsilon$. Esto describe la densidad punto por punto, que es todo lo que necesitamos por ahora; en la subsección siguiente daremos la definición formal mediante intervalos. Para nuestro dardo a cualquier distancia $r$ en $(0,1)$, el intervalo $[r,r+\epsilon)$ tiene probabilidad $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$. Al dividir por la anchura $\epsilon$ obtenemos $2r+\epsilon$, y al hacer tender $\epsilon\to 0$ resulta

<!--en:d89b4852-->
La densidad crece linealmente desde el centro hasta el borde, en correspondencia con la longitud de la circunferencia de radio $r$: cuanto más lejos del centro, mayor es la superficie del tablero. En $r=0.5$ la densidad es igual a $1$, lo que coincide con el cociente de la tabla anterior.

<!--en:728a9fed-->
Observemos que una densidad no es una probabilidad. En $r=0.9$, la densidad del dardo es $1.8$, y una variable con igual probabilidad de caer en cualquier punto de $[0,0.1]$ tiene densidad $10$ en ese intervalo, ya que concentra una probabilidad total de $1$ en una longitud de $0.1$. Una densidad puede tomar cualquier valor no negativo, aunque solo puede superar $10$ en un conjunto de longitud total menor que $1/10$, pues de lo contrario la probabilidad de ese conjunto excedería $1$. Conviene pensar en la densidad como una tasa, igual que la velocidad. La velocidad de un automóvil indica con qué rapidez se acumula la distancia, no cuánto ha recorrido. Del mismo modo, una densidad de $1.8$ en $r=0.9$ indica con qué rapidez se acumula la probabilidad cuando $r$ supera $0.9$, no cuánta probabilidad corresponde al punto $0.9$ en sí.

<!--en:accf86e3-->
Como un punto aislado tiene longitud cero, también tiene probabilidad cero. Para todo $\epsilon>0$, el punto $x$ está contenido en $[x,x+\epsilon)$, de modo que $P(X=x)$ es como máximo aproximadamente $\epsilon\,p(x)$, cantidad que se anula cuando $\epsilon$ tiende a cero. Así, para cualquier variable aleatoria con densidad,

<!--en:e2863b97-->
Esto resuelve el dilema inicial: el dardo cae a distancia $0.5$ con probabilidad cero, igual que a cualquier otra distancia exacta, y sin embargo tiene que caer en algún lugar. En probabilidad continua, un suceso de probabilidad cero no es imposible.

<!--en:e96f051d-->
Un punto aislado que sí tiene probabilidad positiva se denomina *átomo*. Una variable con densidad no tiene átomos, mientras que una variable discreta, como el lanzamiento de un dado, está formada por completo por átomos. Algunas variables combinan ambas cosas. Por ejemplo, la salida de una unidad ReLU con entrada normal estándar vale $0$ con probabilidad $\tfrac12$ (un átomo) y reparte la mitad restante de su probabilidad sobre $(0,\infty)$ mediante una densidad (el ejercicio :exref:`ex_mdl-random-variables-rectified-gaussian` desarrolla los detalles).

<!--en:7de9bcf5-->
La tabla anterior procede de una fórmula exacta de área, pero una simulación no necesita ninguna fórmula. Para lanzar dardos uniformemente sobre el tablero circular, una computadora puede lanzarlos de forma uniforme sobre el cuadrado circunscrito $[-1,1]^2$ y conservar solo los que caen dentro del círculo, lo que hace que todas las zonas del tablero sean igualmente probables. A continuación calculamos la fracción de dardos que cae en cada uno de los tres intervalos y la dividimos por la anchura del intervalo.

<!--en:e4425d73-->
Como cabía esperar, cada estrechamiento en un factor de diez reduce la fracción diez veces y mantiene el cociente cerca de $1=p(0.5)$. Sin embargo, lo que la tabla exacta ocultaba es cuánto ruido introduce en la práctica un intervalo muy estrecho. De los cuatro millones de dardos, aproximadamente $3.1$ millones caen en el tablero, y solo unos $3{,}000$ de ellos caen en el intervalo de anchura $0.001$, por lo que el cociente final fluctúa unos pocos puntos porcentuales de una ejecución a otra.

<!--en:3400f33b-->
### La probabilidad como área

<!--en:f94348e3-->
Hasta aquí hemos obtenido la densidad a partir de las probabilidades de intervalos diminutos. Invirtamos ahora el sentido: dada una densidad, ¿cómo hallamos la probabilidad de un intervalo completo? Dividamos la recta real en intervalos $[\epsilon i,\epsilon(i+1))$ de anchura $\epsilon$. Por la :eqref:`eq_mdl-pdf_def`, cada intervalo tiene una probabilidad aproximada de $\epsilon\,p(\epsilon i)$ y, como los intervalos son disjuntos, sus probabilidades se suman. Sumar anchuras por alturas forma una suma de Riemann, que se aproxima al área bajo la curva, es decir, a la integral (:numref:`sec_mdl-integral_calculus`), conforme $\epsilon$ tiende a cero. Como $X$ debe tomar algún valor real, todos los intervalos juntos tienen probabilidad uno:

<!--en:7b9ae1b7-->
Sumar solo los intervalos comprendidos entre $a$ y $b$ sugiere que la probabilidad de un intervalo es el área bajo la densidad sobre ese intervalo. En sentido estricto, este argumento es una motivación más que una demostración: hay alrededor de $1/\epsilon$ intervalos, y sus errores individuales, aunque pequeños frente a $\epsilon$, suman un total despreciable solo si decrecen de manera uniforme en $x$. Para apoyarnos en una base sólida, convertimos esta fórmula de área en nuestra definición formal.

<!--en:24c47a5d-->
**Definición.** Una variable aleatoria $X$ *tiene densidad* $p$ cuando $p\ge0$ y, para todo $a<b$,

<!--en:90a800ba-->
Hacer tender $a\to-\infty$ y $b\to\infty$ confirma que el área total bajo cualquier densidad es $1$. De hecho, estas dos condiciones, la no negatividad ($p\ge 0$) y el área total unitaria, son todo lo que necesita una función para ser una densidad válida. La :numref:`fig_mdl-prob-pdf-area` ilustra esta definición para una densidad con dos picos. Nuestro dardo también supera la prueba: para $0\le a<b\le 1$, la integral $\int_a^b 2r\,dr=b^2-a^2$ recupera la probabilidad por áreas $P(a<R\le b)$, lo que confirma que $2r$ es efectivamente su densidad. En particular, la probabilidad de caer en la mitad exterior del radio es $\int_{0.5}^1 2r\,dr=1-0.25=0.75$: tres cuartas partes del tablero se encuentran a más de medio radio del centro.

<!--en:de85b065-->
![Densidad de probabilidad $p(x)$. El área total bajo la curva es $1$; la probabilidad de que $X$ caiga en el intervalo de $a$ a $b$ es el área de la franja sombreada sobre él, $\int_a^b p(x)\,dx$. La densidad en sí no es una probabilidad (puede superar $1$); solo lo es su integral sobre un intervalo.](../img/mdl-prob-pdf-area.svg)

<!--en:b8e5444e-->
### La función de distribución acumulada

<!--en:079a7c09-->
A menudo conviene trabajar con una función cuyos valores sean verdaderas probabilidades y que sirva por igual para variables discretas y continuas. La *función de distribución acumulada* (cumulative distribution function, c.d.f.) de $X$ da la probabilidad de que $X$ tome un valor menor o igual que $x$. Cuando $X$ tiene densidad, esto es el área bajo la densidad a la izquierda de $x$:

<!--en:d09f4650-->
En otras palabras, $F$ recorre la recta real de izquierda a derecha acumulando probabilidad a su paso. Empieza en $0$ cuando $x\to-\infty$ y asciende hasta $1$ cuando $x\to\infty$. Nunca puede decrecer, porque la densidad no negativa $p$ solo añade área, y siempre que $X$ tiene densidad, $F$ es continua. Para nuestro dardo la calculamos desde el principio: $F(r)=0$ para $r<0$, $F(r)=r^2$ para $0\le r\le 1$ y $F(r)=1$ para $r>1$. De esa función partimos, y la densidad $2r$ salió directamente de ella.

<!--en:26458abf-->
A diferencia de la densidad, la c.d.f. está definida para toda variable aleatoria. Una moneda equilibrada que devuelve $0$ o $1$ tiene

<!--en:73d6689d-->
que es una *función escalonada* que salta hacia arriba según la probabilidad de cada átomo. Como $F(x)=P(X\le x)$ incluye cualquier átomo situado exactamente en $x$, la función toma el valor superior en cada salto. En general, toda c.d.f. es *continua por la derecha*, es decir, $\lim_{y\downarrow x}F(y)=F(x)$. Una variable mixta combina ambos comportamientos: la salida de la ReLU mencionada antes tiene una c.d.f. igual a $0$ para $x<0$, salta a $\tfrac12$ en $x=0$ y luego asciende suavemente hacia $1$. Una sola función unifica así las variables aleatorias discretas, continuas y mixtas; la :numref:`fig_mdl-prob-cdf-types` muestra un ejemplo de cada tipo.

<!--en:76d489a4-->
![Tres funciones de distribución acumulada. (a) Distancia del dardo al centro: $F(r)=r^2$ asciende de forma continua de $0$ a $1$. (b) Moneda equilibrada con valores $0$ o $1$: una función escalonada que salta $\tfrac12$ en cada átomo y toma allí el valor superior (puntos rellenos). (c) ReLU de una gaussiana estándar: $F$ vale $0$ para $x<0$, salta a $\tfrac12$ en $x=0$ y a partir de ahí sigue la c.d.f. gaussiana $\Phi(x)$.](../img/mdl-prob-cdf-types.svg)

<!--en:c2867aa6-->
Cuando existe una densidad, la c.d.f. y la densidad contienen la misma información: integrar $p$ produce $F$, y derivar $F$ recupera $p$. Esto nos devuelve al límite inicial de intervalos cada vez más estrechos, ahora establecido como teorema.

<!--en:8c227fd5-->
**Proposición (la densidad es la derivada de la c.d.f.).** *Si $X$ tiene una densidad $p$ continua en $x$, entonces $F$ es derivable en $x$ y*

<!--en:3fa09c75-->
*En particular, la probabilidad por unidad de longitud $P(x\le X<x+\epsilon)/\epsilon$ tiende a $p(x)$ cuando $\epsilon\downarrow0$.*

<!--en:33f7c6ac-->
**Demostración.** Por la :eqref:`eq_mdl-cdf_def`, $F$ es la función de área acumulada de $p$. El teorema fundamental del cálculo establece que la derivada de una función de área acumulada es el integrando en todo punto donde este es continuo (:numref:`sec_mdl-integral_calculus`). Para la segunda afirmación, el punto aislado $x$ tiene probabilidad como máximo $\int_{x-\delta}^{x}p(t)\,dt$ para todo $\delta>0$, y estas integrales tienden a cero con $\delta$. Incluir o excluir un extremo no cambia nada, de modo que $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$, y el cociente es un cociente de diferencias de $F$. $\blacksquare$

<!--en:e20d9020-->
Para el dardo, $F'(r)=2r$ en $(0,1)$, lo que recupera la densidad que hallamos mediante intervalos. La :numref:`fig_mdl-prob-pdf-cdf` muestra ambas funciones una junto a la otra: el área sombreada $\int_a^b p$ a la izquierda es igual al incremento vertical $F(b)-F(a)$ a la derecha.

<!--en:d589375f-->
![Izquierda: una densidad $p$ con el área sombreada sobre el intervalo de $a$ a $b$. Derecha: la c.d.f. correspondiente $F(x)=\int_{-\infty}^x p$, una curva creciente de $0$ a $1$; el incremento $F(b)-F(a)$ es igual al área sombreada de la izquierda. La densidad es la pendiente de la c.d.f. $\left(F'=p\right)$ y la c.d.f. es el área acumulada bajo la densidad.](../img/mdl-prob-pdf-cdf.svg)

<!--en:046ae7f7-->
### Cuantiles y muestreo por transformada inversa

<!--en:183dd68d-->
Las computadoras nos ofrecen acceso inmediato a números aleatorios que pueden caer con igual probabilidad en cualquier punto entre $0$ y $1$. Para simular el dardo, o cualquier otra distribución continua, necesitamos una forma de transformar esas realizaciones aleatorias uniformes en muestras de la distribución objetivo.

<!--en:c6f80010-->
Nuestro bloque básico es la densidad más sencilla de todas. Una variable aleatoria $U$ es *uniforme en $[0,1]$* si su densidad es $1$ en $[0,1]$ y $0$ fuera de él. Todo subintervalo de $[0,1]$ tiene entonces probabilidad igual a su longitud, y la c.d.f. es $F_U(u)=u$ para $0\le u\le 1$.

<!--en:20552630-->
La c.d.f. lleva un valor $x$ a un nivel de probabilidad $u$. Invertir esa aplicación, es decir, preguntar por el valor por debajo del cual se encuentra una fracción $u$ de la probabilidad, produce la *función cuantil*. Siempre que $F$ sea continua y estrictamente creciente en el intervalo $I$ donde $0<F<1$, aplica $I$ de forma biyectiva sobre $(0,1)$, y su inversa $F^{-1}:(0,1)\to I$ es la función cuantil. Sus valores en $u=0.25, 0.5, 0.75$ son los *cuartiles*, y el cuartil central $F^{-1}(0.5)$ se llama *mediana*. Para nuestro dardo, $F(r)=r^2$ se invierte en $F^{-1}(u)=\sqrt{u}$, lo que da los cuartiles $0.5$, $0.707$ y $0.866$. Observemos que la mediana del dardo cae en $0.707$, muy por encima de la mitad del radio, porque tres cuartas partes del tablero quedan más allá de $0.5$.

<!--en:e3299ad4-->
Resulta notable que la función cuantil sea también un muestreador universal.

<!--en:5b0bf111-->
**Proposición (muestreo por transformada inversa).** *Sea $F$ una c.d.f. continua y estrictamente creciente en el intervalo $I$ donde $0<F<1$, y sea $U$ uniforme en $[0,1]$. Entonces $X=F^{-1}(U)$ tiene c.d.f. $F$.*

<!--en:a501ce81-->
**Demostración.** Con probabilidad uno, $U$ pertenece a $(0,1)$, de modo que $X$ está bien definida y pertenece a $I$. Para $x$ en $I$, los sucesos $F^{-1}(U)\le x$ y $U\le F(x)$ coinciden, porque $F$ es creciente en $I$. Como $U$ es uniforme en $[0,1]$, el segundo suceso tiene probabilidad igual a la longitud de $[0,F(x)]$:

<!--en:a93a3515-->
Para $x$ a la izquierda de $I$, $F(x)=0$ y siempre $X>x$; para $x$ a la derecha de $I$, $F(x)=1$ y siempre $X\le x$. $\blacksquare$

<!--en:2cea06af-->
Observemos que esta hipótesis permite que $F$ sea constante fuera de un intervalo, tal como ocurre con la c.d.f. del dardo ($F=0$ para $r<0$ y $F=1$ para $r>1$). Sustituir $F^{-1}$ por la *inversa generalizada* $F^{-}(u)=\min\{x:F(x)\ge u\}$ elimina la hipótesis por completo y permite muestrear también a partir de c.d.f. escalonadas.

<!--en:4b30b511-->
Para el dardo, el muestreo por transformada inversa da $R=\sqrt{U}$. Resulta tentador tomar el atajo $R=U$, y podemos ver de inmediato por qué falla sin ejecutar una sola línea de código: $R=U$ coloca la mitad de los dardos en $r<0.5$, donde solo corresponde una cuarta parte. La :numref:`fig_mdl-prob-inverse-transform` muestra la geometría de esta construcción sobre nuestra densidad de dos picos. Donde la densidad es alta, la c.d.f. crece con gran pendiente, de modo que un conjunto de niveles uniformemente espaciados en el eje vertical se comprime en un grupo denso de muestras en el eje horizontal.

<!--en:75343d2a-->
![Muestreo por transformada inversa. Los niveles uniformes $U$ del eje vertical (izquierda) se reflejan a través de la c.d.f. $F$ hacia los valores $x=F^{-1}(U)$ del eje horizontal. Donde $F$ es empinada, es decir, donde la densidad $p=F'$ es grande, una distribución uniforme de niveles se comprime en un grupo denso de muestras, de modo que el histograma de los puntos reflejados reproduce $p$.](../img/mdl-prob-inverse-transform.svg)

<!--en:cb474090-->
Disponemos ahora de dos formas completamente distintas de generar la distancia del dardo: lanzar dardos sobre el cuadrado y conservar los que caen en el tablero, o calcular $\sqrt{U}$. La celda siguiente compara ambos métodos junto con el atajo ingenuo $R=U$.

<!--en:5fc29ee2-->
Los dos métodos válidos coinciden. Ambos sitúan una cuarta parte de las distancias por debajo de $0.5$ y tienen una distancia media cercana a $0.667$, valor que deduciremos en la subsección siguiente. El atajo ingenuo $U$ coloca la mitad de sus muestras por debajo de $0.5$ porque reparte las distancias uniformemente en $[0,1]$, sin tener en cuenta que el tablero tiene mucha más área cerca del borde que cerca del centro.

<!--en:bab057e7-->
## Media y varianza

<!--en:c06c4294-->
Una densidad especifica toda una distribución, pero dos números de resumen suelen
bastar para conocer lo esencial: dónde está centrada la distribución y cuánto se
dispersa. La :numref:`sec_prob` introdujo ambos conceptos para variables
discretas y motivó su uso; aquí los extendemos a las densidades y demostramos
las reglas algebraicas en las que nos apoyamos.

<!--en:a7abf451-->
### La media

<!--en:16abd423-->
La media promedia los valores de $X$ ponderando cada uno por su probabilidad.
En una variable con densidad, al dividir la recta real en intervalos de anchura
$\epsilon$ como antes, el intervalo en $\epsilon i$ aporta su valor $\epsilon i$
multiplicado por su probabilidad, aproximadamente $\epsilon\,p(\epsilon i)$, y la
suma resultante tiende a una integral. Por tanto, la *media*, o *esperanza*, de
$X$ es

<!--en:0cacd263-->
Al igual que en el caso discreto, la media actúa como punto de equilibrio: una
varilla delgada con densidad de masa $p$ a lo largo de su longitud se equilibra
en $\mu_X$. Para que esta definición tenga sentido, exigimos
$\sum_i|x_i|\,p_i<\infty$ en el caso discreto e $\int|x|\,p(x)\,dx<\infty$ para
una densidad. Cuando esta condición no se cumple, la media no existe, y pronto
encontraremos una densidad concreta en la que ocurre esto. Con estos mismos
pesos de probabilidad podemos promediar directamente cualquier función $g(X)$,

<!--en:4a3aceff-->
de nuevo siempre que la suma o la integral de $|g|$ sea finita. Observemos lo
práctico que resulta esto: ponderamos los valores de $g$ por las probabilidades
de $X$, sin tener que calcular primero la distribución de la variable
transformada $g(X)$. Esta regla recibe el célebre nombre de *ley del
estadístico inconsciente*, porque su aplicación es tan natural que se olvida
con facilidad que es un teorema y no la definición de $\mathbb{E}[g(X)]$.
Conviene recordar que $\mathbb{E}[g(X)]$ difiere en general de
$g(\mathbb{E}[X])$; cuando $g$ es convexa, la desigualdad de Jensen
(:numref:`subsec_mdl-jensen`) indica cuál de las dos cantidades es mayor.

<!--en:9cc3fe99-->
Para el dardo,

<!--en:89da6252-->
La distancia media es $0.667$, y no $0.5$, de nuevo porque el tablero tiene más
área cerca del borde que cerca del centro. Además, la media queda ligeramente
por debajo de la mediana $0.707$: los relativamente pocos dardos que caen cerca
del centro tiran del promedio hacia abajo más de lo que desplazan el valor
central.

<!--en:c55e32f7-->
La propiedad de la esperanza que usamos con más frecuencia es la linealidad. Nos
apoyamos en ella en la :numref:`sec_prob`; aquí la demostramos.

<!--en:1d547a72-->
**Proposición (linealidad de la esperanza).** *Para variables aleatorias $X,Y$
cuyas medias existan y constantes $c,d$,*

<!--en:5db89b9c-->
**Demostración.** Ambas identidades se siguen de la linealidad de la suma (o de
la integral) que define la media. Para la primera,
$\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$, puesto que $\sum_i p_i=1$. Para la segunda, sea $p_{ij}$
la probabilidad de que $(X,Y)=(x_i,y_j)$, es decir, la distribución conjunta
del par como en la :numref:`sec_prob`. Al separar la suma y reconocer las
marginales $\sum_j p_{ij}=P(X=x_i)$ y $\sum_i p_{ij}=P(Y=y_j)$ se obtiene

<!--en:fdc7f154-->
Para las densidades, el mismo cálculo se aplica con integrales sobre una
densidad conjunta, el análogo continuo de $p_{ij}$, definida en la
:numref:`sec_mdl-joint-distributions`. $\blacksquare$

<!--en:1c6c0f78-->
Un punto crucial es que la segunda identidad no requiere independencia alguna:
la media de una suma es igual a la suma de las medias sin importar cuán
estrechamente dependan $X$ e $Y$ entre sí. Cada vez que expresamos la pérdida
esperada como un promedio sobre un conjunto de datos, nos apoyamos en este
hecho.

<!--en:8c574509-->
### Varianza y desviación estándar

<!--en:ef9bf0db-->
La media indica dónde se sitúa una distribución, pero no cuánto se concentra
alrededor de ese punto. Como en la :numref:`sec_prob`, medimos la dispersión
mediante la distancia cuadrática media respecto a la media, denominada
*varianza*,

<!--en:9ee94c83-->
que está definida siempre que $\mathbb{E}[X^2]<\infty$. Al desarrollar el
cuadrado y aplicar la linealidad (:eqref:`eq_mdl-exp_linear`), tratando $\mu_X$
como una constante, obtenemos una forma que suele ser mucho más fácil de
calcular: la media del cuadrado menos el cuadrado de la media,

<!--en:272c24ec-->
Para una variable con densidad, la media y la varianza vienen dadas por las dos
integrales

<!--en:f1c89a4e-->
Para el dardo, $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$, por lo que
$\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$. Para la variable
uniforme $U$ en $[0,1]$, $\mu_U=\int_0^1 u\,du=\tfrac12$ y
$\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$.

<!--en:3587c835-->
El cambio de escala de unidades y el centrado de datos son transformaciones
afines. Bajo una aplicación afín $cX+d$, el desplazamiento $d$ desaparece de la
varianza, mientras que el factor de escala $c$ sale elevado al cuadrado. En
efecto, la linealidad da $\mu_{cX+d}=c\mu_X+d$, de modo que la desviación
respecto a la media es $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$; al elevar al cuadrado y
tomar la esperanza se obtiene

<!--en:c21c3ea8-->
Conviene tener presentes otras dos propiedades. En primer lugar, la varianza
nunca es negativa, y es igual a cero si y solo si $X$ es constante con
probabilidad uno, ya que la esperanza de la cantidad no negativa $(X-\mu_X)^2$
solo puede anularse cuando esa cantidad es cero con probabilidad uno. En
segundo lugar, las varianzas de variables aleatorias independientes se suman
(:numref:`sec_prob`); lo demostraremos en la :numref:`subsec_mdl-covariance`,
junto con el término de covarianza que sustituye a la independencia cuando las
variables interactúan.

<!--en:c8a2d823-->
Como la varianza eleva al cuadrado las desviaciones, tiene unidades
cuadráticas, como dólares al cuadrado para una ganancia medida en dólares. Al
tomar su raíz cuadrada se recuperan las unidades originales y se obtiene la
*desviación estándar*,

<!--en:b7e50e42-->
que cambia de escala linealmente bajo aplicaciones afines como
$\sigma_{cX+d}=|c|\,\sigma_X$. Para el dardo, $\sigma_R=\sqrt{1/18}\approx
0.236$, medida en unidades del radio del tablero.

<!--en:c4214046-->
## Colas

<!--en:a6c8665f-->
La desviación estándar fija una escala natural para las fluctuaciones
habituales alrededor de la media. La pregunta siguiente surge de inmediato:
¿cuánta probabilidad puede acumularse lejos en las colas cuando solo conocemos
la media, o la media y la varianza? Dos desigualdades clásicas responden a esto
para todas las distribuciones a la vez. Ambas cotas son bastante burdas, pero
sorprendentemente son las más ajustadas posibles sin supuestos adicionales,
como demostrará una sencilla distribución en tres puntos. A continuación
estudiaremos una densidad en forma de campana que no tiene ni media ni
varianza, lo que muestra de qué nos protegían esos dos supuestos.

<!--en:659653f3-->
### Desigualdades de Markov y de Chebyshev

<!--en:c8117ae8-->
La primera cota solo utiliza la media y se aplica a cualquier variable aleatoria
no negativa. Su demostración ocupa una sola línea, pero casi todas las cotas de
cola de este capítulo surgen de aplicarla a una función bien elegida de la
variable.

<!--en:e0cf3c31-->
**Proposición (desigualdad de Markov).** *Si $X\ge 0$ tiene media y $t>0$,
entonces*

<!--en:c8e723be-->
**Demostración.** Sea $\mathbf{1}_{X\ge t}$ la variable indicadora que vale $1$
cuando $X\ge t$ y $0$ en caso contrario. Entonces $X \ge t\,\mathbf{1}_{X\ge t}$
para todo resultado: cuando $X\ge t$, el lado derecho es $t\le X$, y en caso
contrario es $0\le X$. Al tomar esperanzas en ambos lados y aplicar
$\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$ se obtiene
$\mathbb{E}[X]\ge t\,P(X\ge t)$. $\blacksquare$

<!--en:593c4649-->
Geométricamente, en $[0,\infty)$ la función escalón que vale $0$ por debajo de
$t$ y $t$ a partir de $t$ queda por debajo de la recta $y=x$
(:numref:`fig_mdl-prob-markov-step`), de modo que su valor promedio
$t\,P(X\ge t)$ debe quedar por debajo del valor promedio de $X$. Fijar $t$ en
diez veces la media da una regla práctica inmediata: a lo sumo una décima parte
de cualquier población no negativa puede superar diez veces su promedio, ya se
trate de ingresos, tamaños de archivo o normas del gradiente.

<!--en:5aebaa75-->
![Geometría de la desigualdad de Markov. Para $x\ge0$, la función escalón $t\,\mathbf{1}\{x\geq t\}$ (naranja) queda por debajo de la recta $y=x$ (azul), por lo que su promedio $t\,P(X\geq t)$ no puede superar $\mathbb{E}[X]$. La región sombreada representa el margen que cede la cota.](../img/mdl-prob-markov-step.svg)

<!--en:a2875b30-->
Dado que la desigualdad de Markov solo emplea la media, es necesariamente
burda. Aplicarla a la desviación cuadrática $(X-\mu_X)^2$, cuya media es la
varianza, acota ambas colas a la vez. Este resultado se debe a Bienaymé y
Chebyshev :cite:`Chebyshev.1867`.

<!--en:b340c2ab-->
**Proposición (desigualdad de Chebyshev).** *Para cualquier $X$ con varianza
finita y distinta de cero y cualquier $\alpha>0$,*

<!--en:522deabc-->
**Demostración.** La variable $Z=(X-\mu_X)^2$ es no negativa con media
$\textrm{Var}(X)=\sigma_X^2$, y el suceso $|X-\mu_X|\ge\alpha\sigma_X$ es
idéntico al suceso $Z\ge\alpha^2\sigma_X^2$. Como $\sigma_X>0$, el umbral
$t=\alpha^2\sigma_X^2$ es positivo, por lo que la desigualdad de Markov
(:eqref:`eq_mdl-markov`) da
$P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$.
$\blacksquare$

<!--en:a52c13e5-->
En particular, a lo sumo un $1\%$ de cualquier distribución puede situarse a
diez o más desviaciones estándar de su media. Repetir la misma demostración con
un umbral absoluto $\epsilon>0$ en lugar de $\alpha\sigma_X$ produce una forma
equivalente que solo exige varianza finita y cubre también el caso degenerado
$\sigma_X=0$:

<!--en:d1130cdf-->
Para el dardo, $\mu_R=0.667$ y $\sigma_R=0.236$. Dos desviaciones estándar por
debajo de la media corresponden a $0.195$, mientras que dos por encima quedan
por completo fuera del tablero, de modo que
$P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$, mucho menor que
la cota de Chebyshev de $\tfrac14$.

<!--en:cf583159-->
Dado lo holgada que resulta la cota $\tfrac14$ para el dardo, ¿se puede afinar
una cota válida para toda distribución? No sin supuestos adicionales, y una
distribución concentrada en solo tres puntos lo demuestra. Sea $X$ la variable
que toma los valores $a-2$ y $a+2$ con probabilidad $q$ cada uno, y $a$ con la
probabilidad restante $1-2q$, donde $0<q\le\tfrac12$. Llamamos a esto el
*ejemplo de los tres átomos*. Por simetría, su media es $a$ y su varianza es
$\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$, de modo que
$\sigma_X=2\sqrt{2q}$. Tomemos $\alpha=2$. A medida que $q$ disminuye, el
umbral $2\sigma_X=4\sqrt{2q}$ disminuye con él, mientras que los dos átomos
exteriores permanecen fijos a distancia $2$ de $a$. La
:numref:`fig_mdl-prob-chebyshev` muestra los tres regímenes resultantes. Cuando
$q>\tfrac18$, el umbral supera $2$, por lo que ningún átomo exterior cae en la
cola y la probabilidad es $0$. En $q=\tfrac18$, el umbral cae justo en $2$, lo
que da $\sigma_X=1$ y sitúa $a\pm 2$ a dos desviaciones estándar de la media;
ahora cuentan ambos átomos exteriores, su probabilidad total es $2q=\tfrac14$ y
la desigualdad de Chebyshev se cumple con igualdad. Cuando $q<\tfrac18$, ambos
átomos exteriores siguen más allá del umbral, y su masa combinada $2q$ queda por
debajo de $\tfrac14$.

<!--en:91842d93-->
![Cota de Chebyshev en el ejemplo de los tres átomos: masas $q$, $1-2q$, $q$ representadas como barras verticales en $a-2$, $a$, $a+2$, con la distancia umbral $\alpha\sigma_X=4\sqrt{2q}$ para $\alpha=2$ marcada como una llave horizontal de $a-\alpha\sigma_X$ a $a+\alpha\sigma_X$. Los tres paneles muestran los regímenes $q>1/8$, $q=1/8$ (donde la cota se alcanza con igualdad) y $q<1/8$. Los átomos naranjas se encuentran en el umbral o más allá de él y cuentan para el suceso $|X-a|\ge\alpha\sigma_X$.](../img/mdl-prob-chebyshev.svg)

<!--en:0d2d9b5d-->
La misma construcción resuelve todo $\alpha\ge 1$. Al elegir
$q=1/(2\alpha^2)$, que es como máximo $\tfrac12$, se obtiene
$\sigma_X=2\sqrt{2q}=2/\alpha$, de modo que el umbral $\alpha\sigma_X=2$ cae
exactamente sobre los átomos exteriores y
$P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$. Se cumple la igualdad, lo que
demuestra que ninguna constante menor que $1/\alpha^2$ puede funcionar para
todas las distribuciones. (Para $\alpha<1$, la cota supera $1$ y no aporta
información.)

<!--en:f94bedc0-->
Por consiguiente, la desigualdad de Chebyshev recoge el peor caso entre todas
las distribuciones con una varianza dada. Para las distribuciones que solemos
encontrar, resulta bastante holgada. Una gaussiana con media $\mu$ y desviación
estándar $\sigma$, la curva en campana con densidad
$e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ estudiada en detalle en la
:numref:`subsec_mdl-gaussian-clt`, concentra mucha menos probabilidad más allá
de dos y tres desviaciones estándar de lo que permite Chebyshev:

<!--en:6e1398d3-->
| distancia a la media | cota de Chebyshev | gaussiana |

<!--en:a6897de4-->
| $2\sigma$ o más | $25\%$ | $4.6\%$ |

<!--en:7ab0f230-->
| $3\sigma$ o más | $11\%$ | $0.27\%$ |

<!--en:b267edee-->
La distribución del peor caso concentra toda su masa de cola a una única
distancia, igual que el ejemplo de los tres átomos. Las distribuciones
habituales extienden sus colas y las adelgazan con rapidez.

<!--en:4f273728-->
### Colas pesadas

<!--en:697471b1-->
La desigualdad de Chebyshev exige una varianza finita, y la propia media exige
$\int|x|\,p(x)\,dx<\infty$. Sorprendentemente, ambas condiciones pueden fallar
para una curva en campana suave y de aspecto inofensivo. La *distribución de
Cauchy* tiene la densidad

<!--en:77b55ecc-->
Esta es una densidad válida, ya que
$\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan x]_{-\infty}^{\infty}=\pi$. A
diferencia de una gaussiana, cuyas colas caen abruptamente como $e^{-x^2/2}$,
las colas de Cauchy decaen solo algebraicamente, como $1/(\pi x^2)$. El segundo
momento falla primero. Al integrar sobre $[-L,L]$ se obtiene

<!--en:593d6236-->
que toma los valores $5.43$, $62.7$ y $636$ en $L=10$, $100$ y $1000$, y crece
sin límite porque el integrando $x^2/(\pi(1+x^2))$ se aproxima a la constante
no nula $1/\pi$. Por tanto, $\mathbb{E}[X^2]=\infty$ y la distribución de
Cauchy carece de varianza finita.

<!--en:8e29a61c-->
La media falla de un modo más sutil. Como el integrando $x\,p(x)$ es impar,
resulta tentador declarar que la media es $0$ por simetría, y en efecto
$\int_{-L}^{L}x\,p(x)\,dx=0$ para todo $L$. Sin embargo, la definición de
esperanza exige convergencia absoluta, y

<!--en:87e97c99-->
crece sin límite cuando $L\to\infty$. En consecuencia, la media de Cauchy no
existe. Sin convergencia absoluta, el valor de la integral depende de cómo se
tomen los límites: sobre el intervalo asimétrico $[-L,2L]$, por ejemplo,

<!--en:b3a9ebff-->
Sin una media hacia la cual estabilizarse, ¿qué ocurre al promediar
realizaciones aleatorias independientes de Cauchy? Aún cabría esperar que el
promedio de $1000$ realizaciones quede más cerca de $0$ que una sola
realización, que cae fuera de $[-1,1]$ con probabilidad
$P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$. La celda siguiente representa la
media acumulada de $10^5$ realizaciones de Cauchy junto con la de $10^5$
realizaciones gaussianas estándar, y luego cuenta cuántos de $1000$ promedios
independientes (cada uno sobre $1000$ realizaciones de Cauchy) siguen
situándose a una distancia mayor que $1$ de $0$.

<!--en:b8b55e4d-->
La media acumulada gaussiana se estabiliza suavemente hacia $0$. La media
acumulada de Cauchy nunca se estabiliza: da bandazos con saltos bruscos, cada
uno provocado por una sola realización extrema, y un salto de orden uno puede
aparecer en cualquier $n$. Promediar no aporta mejora alguna. Aproximadamente
la mitad de los promedios de $1000$ realizaciones siguen a una distancia mayor
que $1$ de $0$, la misma proporción que para una sola realización. De hecho,
como enunciamos sin demostración, el promedio de $n$ variables independientes
de Cauchy estándar tiene la misma distribución que una sola variable de Cauchy
estándar.

<!--en:a8fb5974-->
Una distribución se denomina *de colas pesadas* cuando sus colas decaen más
lentamente que cualquier exponencial $e^{-\lambda t}$ con $\lambda>0$. Las
colas de ley de potencias, en las que $P(|X|>t)$ decae como $t^{-\alpha}$, son
el ejemplo canónico: obligan a que todo momento $\mathbb{E}[|X|^k]$ con
$k\ge\alpha$ sea infinito, y la distribución de Cauchy corresponde a $\alpha=1$.
Sin embargo, las colas pesadas no implican automáticamente momentos infinitos;
la distribución log-normal, que deducimos en la
:numref:`subsec_mdl-change-of-variables`, es de colas pesadas y, no obstante,
tiene todos sus momentos finitos. Las colas pesadas importan en el aprendizaje
profundo porque los promedios muestrales sobre ellas convergen lentamente o no
convergen en absoluto. Por ejemplo, se ha argumentado que el ruido del
gradiente de minilote tiene colas pesadas
:cite:`Simsekli.Sagun.Gurbuzbalaban.2019`, una hipótesis que puede comprobarse
en el ejercicio :exref:`ex_mdl-random-variables-heavy-tail-averages`.

<!--en:ff82de90-->
Todo en esta sección trató un número a la vez, mientras que el dardo cae en un
plano y tiene dos coordenadas. Esas dos coordenadas resultan no estar
correlacionadas, pero distan mucho de ser independientes, y comprenderlo
requiere densidades sobre el plano, que abordamos en la
:numref:`sec_mdl-joint-distributions`.

<!--en:30ac03ff-->
## Resumen

<!--en:91e569fc-->
Una variable aleatoria continua asigna probabilidad cero a cada valor
individual, por lo que describimos su distribución mediante una densidad, es
decir, la probabilidad por unidad de longitud. Integrar la densidad sobre un
intervalo da la probabilidad de ese intervalo; la función de distribución
acumulada recoge esta área de izquierda a derecha con $F'=p$, e invertirla
convierte ruido uniforme en muestras de la distribución. Las desigualdades de
Markov y de Chebyshev acotan las colas de cualquier distribución usando solo su
media o su varianza; la cota de Chebyshev es ajustada en el peor caso, pero
holgada para distribuciones habituales. Las distribuciones de colas pesadas,
como la de Cauchy, no tienen ni media ni varianza, y promediar sus
realizaciones aleatorias no reduce en absoluto su dispersión. Por encima de
todo, conviene tener presente la desigualdad de Markov: todas las cotas de cola
de la :numref:`sec_mdl-concentration-generalization` se derivan de ella.

<!--en:2294243a-->
## Ejercicios

<!--en:798da330-->
1. **Cola de ley de potencias.** Suponga que $X$ tiene la densidad
   $p(x) = 1/x^2$ para $x \ge 1$ y $p(x) = 0$ en caso contrario.
    1. Compruebe que $p$ es una densidad y calcule $P(X > 2)$ y la función de
       distribución acumulada $F(x)$ para todo $x$ real.
    1. Halle la función cuantil $F^{-1}(u)$ para $u \in (0, 1)$, la mediana y
       los otros dos cuartiles. Escriba el muestreador por transformada
       inversa $X = F^{-1}(U)$ de la :numref:`fig_mdl-prob-inverse-transform`
       para esta distribución.
    1. Demuestre que $\mathbb{E}[X] = \infty$. Recortar $X$ en un nivel
       $c > 1$, como hace el recorte de gradientes con la norma del gradiente,
       produce $\min(X, c)$. Calcule $\mathbb{E}[\min(X, c)]$ y describa cómo
       crece con $c$.
    1. Para la densidad de Cauchy $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$, deduzca
       los valores de $\int_{-L}^{L} x\,p_C(x)\,dx$ y
       $\int_{-L}^{2L} x\,p_C(x)\,dx$ citados en el texto, así como sus límites
       cuando $L \to \infty$. ¿Qué indican ambos límites sobre la media de la
       distribución de Cauchy? ¿Por qué no puede surgir una ambigüedad
       semejante para la media de la variable no negativa $X$ del apartado (a)?
   :exlabel:`ex_mdl-random-variables-power-law-tail`

<!--en:fed4817c-->
1. **Gaussiana rectificada.** Sea $X \sim \mathcal{N}(0, 1)$ con la densidad
   gaussiana estándar $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ y la función
   de distribución acumulada $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$, y sea
   $Y = \max(0, X)$. Esta es la salida de una unidad ReLU con una preactivación
   normal estándar, un modelo habitual de una unidad en la inicialización.
    1. Exprese la función de distribución acumulada $F_Y$ en función de $\Phi$
       y bosqueje su gráfica. ¿Dónde tiene un átomo $Y$ y cuál es su masa? ¿Es
       $Y$ discreta, tiene densidad o es mixta?
    1. Explique por qué $Y$ no tiene densidad. Para una transformación
       $Y = g(X)$ estrictamente monótona y con derivada continua, la regla del
       cambio de variables de la :numref:`subsec_mdl-change-of-variables` da la
       densidad $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$. ¿Cuál de sus
       hipótesis falla en el caso de la ReLU?
    1. Recortar al intervalo $[-c, c]$ con un umbral $c > 0$, como hace la
       activación hard-tanh para $c = 1$, produce
       $C = \min(\max(X, -c), c)$. Escriba la función de distribución acumulada
       de $C$ y halle el umbral $c$ para el cual los átomos de $C$ concentran
       en conjunto el $10\%$ de la probabilidad. La ecuación no tiene solución
       en forma cerrada; use valores tabulados de $\Phi$, o `math.erf` con
       $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$.
    1. Demuestre que $\mathbb{E}[Y^2] = \tfrac12$ y
       $\mathbb{E}[Y] = 1/\sqrt{2\pi}$. *Sugerencia:* escriba
       $X^2 = Y^2 + \min(0, X)^2$ y utilice la simetría de $X$. La
       inicialización de He de la :numref:`subsec_he_init` multiplica la
       varianza de los pesos por $2$; ¿cuál de estos dos momentos compensa ese
       factor?
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

<!--en:b9f4c76a-->
1. [code] **Distribución logística y calibración.** La distribución logística
   tiene la función de distribución acumulada
   $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$.
    1. Halle su densidad mediante la :eqref:`eq_mdl-cdf_deriv` y su función
       cuantil. ¿Cuáles son sus cuartiles?
    1. Sea $X$ una variable aleatoria con una función de distribución acumulada
       $F$ continua y estrictamente creciente. Demuestre que $F(X)$ es uniforme
       en $[0, 1]$. Este es el recíproco del muestreo por transformada
       inversa.
    1. Un modelo de regresión probabilístico predice, para cada entrada $i$,
       una distribución logística para el valor objetivo $y_i$, centrada en la
       posición correcta $\mu_i$ pero con escala $s$, es decir, la función de
       distribución acumulada
       $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$. Los errores reales
       $y_i - \mu_i$ siguen la distribución logística estándar. Extraiga $10^4$
       errores con la función cuantil del apartado (a), calcule
       $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ para
       $s \in \{0.5, 1, 2\}$ y represente los tres histogramas de los valores
       $u_i$. ¿Qué forma revela distribuciones predichas demasiado estrechas y
       cuál revela distribuciones demasiado anchas? Estos histogramas son una
       comprobación estándar de la calibración de los pronósticos
       probabilísticos :cite:`Gneiting.Balabdaoui.Raftery.2007`.
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

<!--en:a640d4b3-->
1. **Desigualdad de Chebyshev unilateral.** ● La desigualdad
   de Chebyshev (:eqref:`eq_mdl-chebyshev`) acota ambas colas a la vez. La desigualdad de
   Cantelli acota una sola cola: para $X$ con media $\mu$ y varianza
   $\sigma^2$, y para todo $t > 0$,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. Para todo $u \ge 0$, aplique la desigualdad
       de Markov (:eqref:`eq_mdl-markov`) a $(X - \mu + u)^2$ para demostrar que
       $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$. Elija $u$ para
       demostrar la desigualdad de Cantelli.
    1. Escriba la cota para $t = \alpha\sigma$ y compárela con la
       :eqref:`eq_mdl-chebyshev` en $\alpha = 1$ y $\alpha = 2$.
    1. Dados $\mu$, $\sigma$ y $t$, halle una distribución sobre dos puntos con
       media $\mu$ y varianza $\sigma^2$ que alcance la cota.
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

<!--en:31eae73b-->
1. [extended] **Promedios con colas pesadas.** ●●
   :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` argumentaron que el ruido del
   gradiente de SGD en redes profundas tiene colas pesadas y se describe mejor
   mediante una distribución $\alpha$-estable, cuya varianza es infinita para
   $\alpha < 2$, que mediante una gaussiana. Este proyecto mide cómo se
   comporta un promedio de Monte Carlo en ese régimen y luego comprueba la
   premisa en un modelo pequeño. La densidad de Pareto
   $p(x) = \alpha x^{-\alpha-1}$ en $x \ge 1$, con $\alpha > 0$, contiene la
   densidad del problema :exref:`ex_mdl-random-variables-power-law-tail` como
   caso particular $\alpha = 1$.
    1. Generalice los apartados :exref:`ex_mdl-random-variables-power-law-tail`b
       y c a esta familia: demuestre que $\mathbb{E}[X^k] < \infty$ exactamente
       cuando $k < \alpha$, calcule la media $\mu$ para $\alpha > 1$ y escriba
       un muestreador por transformada inversa.
    1. Sea $1 < \alpha < 2$, de modo que la media es finita pero la varianza no
       lo es. Demuestre que la mayor de $n$ realizaciones aleatorias
       independientes supera $t$ con una probabilidad cercana a $n t^{-\alpha}$
       cuando $n t^{-\alpha}$ es pequeño, y halle la escala $t_n$ que suele
       alcanzar la mayor realización. Argumente heurísticamente que el error
       $|\bar X_n - \mu|$ de la media muestral es de orden $n^{1/\alpha - 1}$
       en lugar de $n^{-1/2}$. El teorema del límite central generalizado que
       invocan Simsekli et al. hace preciso este argumento.
    1. Para $\alpha \in \{1.5, 2.5, 3\}$ y
       $n \in \{10, 10^2, \ldots, 10^5\}$, estime la mediana de
       $|\bar X_n - \mu|$ en $400$ repeticiones y ajuste la pendiente del
       logaritmo del error mediano frente a $\log n$. Compare la pendiente en
       $\alpha = 1.5$ con la tasa $n^{1/\alpha - 1}$ del apartado (b). Compare
       las pendientes en $\alpha = 2.5$ y $\alpha = 3$ con la tasa $n^{-1/2}$
       que rige cuando la varianza es finita.
    1. En cada repetición, forme el intervalo
       $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$, donde $\hat\sigma_n$ es la
       desviación estándar muestral; para promedios gaussianos cubre $\mu$ con
       una probabilidad cercana al $95\%$. Registre con qué frecuencia cubre
       $\mu$. Explique la cobertura en $\alpha = 1.5$ y $n = 10^5$, dado que
       $\hat\sigma_n$ es finita en cada ejecución. ¿Qué implica esto para las
       barras de error calculadas a partir de muestras de colas pesadas, como
       los gradientes de minilote?
    1. El estimador de Hill :cite:`Hill.1975` estima el índice de cola a partir
       de las $k$ mayores de $m$ realizaciones aleatorias positivas
       $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ como

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Compruébelo en $10^5$ realizaciones aleatorias de Pareto para
       $\alpha \in \{1.5, 3\}$ y $k \in \{10^2, 10^3, 10^4\}$. A continuación,
       entrene la regresión softmax de la :numref:`sec_softmax_concise`. En los
       parámetros entrenados, recoja las coordenadas de la diferencia entre el
       gradiente de minilote y el gradiente del lote completo a lo largo de
       $1000$ minilotes, para tamaños de lote $32$ y $256$. Represente
       $\hat\alpha_k$ de sus valores absolutos frente a $k$ para ambos tamaños
       de lote. ¿Queda la estimación por debajo de $2$? ¿Cuánto depende la
       conclusión de $k$?
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

<!--en:6f6c53fb-->
[Discusiones](https://d2l.discourse.group/t/415)

<!--en:de036e57-->
[Discusiones](https://d2l.discourse.group/t/1094)

<!--en:ca58de08-->
[Discusiones](https://d2l.discourse.group/t/1095)

<!--en:ca58de08-2-->
[Discusiones](https://d2l.discourse.group/t/1095)

<!--en:386e2003-->
Variables aleatorias: densidades, distribuciones acumuladas, momentos y cotas de cola<br>**densidad de probabilidad $p(x)$ · CDF $F'(x) = p(x)$ · muestreo por transformada inversa · esperanza y varianza · Markov y Chebyshev · colas pesadas**

<!--en:29590a0b-->
::: {.slide title="Un dardo cae a distancia 0.5: ¿cuál era la probabilidad?"}

<!--en:d07bc3d4-->
[La paradoja del continuo]{.kicker}

<!--en:20710cfc-->
- **Resultados continuos:** Un dardo que cae uniformemente en un disco unitario tiene distancia radial $R \in [0, 1]$ con fracción de área $P(R \le r) = r^2$.

<!--en:6f4a8802-->
- **Intervalos decrecientes en torno a $r = 0.5$:** Al reducirse la anchura $\epsilon$ de $0.1 \to 0.01 \to 0.001$, la probabilidad $P(R \in \text{bin})$ disminuye en la misma proporción mientras el cociente $P/\epsilon = 1$ permanece constante.

<!--en:1a03e21c-->
- **Probabilidad cero $\ne$ imposibilidad:** Todo punto aislado cumple $P(R = r) = 0$ porque tiene anchura cero, pero la probabilidad se acumula a una tasa local finita.

<!--en:618c581d-->
::: {.slide title="La densidad de probabilidad es probabilidad por unidad de longitud"}

<!--en:ca85bb87-->
[Tasa local de acumulación]{.kicker}

<!--en:72115f0b-->
- **Cálculo de la densidad del dardo:** Al dividir $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ por $\epsilon$ se obtiene $p(r) = 2r$ en $[0, 1]$.

<!--en:a76ecdd4-->
- **Significado geométrico:** La densidad crece linealmente con $r$ porque la circunferencia $2\pi r$ es mayor cerca del borde exterior.

<!--en:e0b74497-->
- **Tasa, no probabilidad:** Una densidad puede superar $1$ (p. ej., $p(0.9) = 1.8$, o $p(x) = 10$ en $[0, 0.1]$).

<!--en:aa1f2679-->
::: {.slide title="La probabilidad como área bajo la curva de densidad"}

<!--en:43a05416-->
[Definición integral formal]{.kicker}

<!--en:5c37f10c-->
- Dividir $(a, b]$ en intervalos de anchura $\epsilon$ y sumar sus probabilidades $\sum_i \epsilon\,p(\epsilon i)$ forma una suma de Riemann que converge a la integral definida:
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$

<!--en:e4382b80-->
- **Dos condiciones definen toda densidad válida:**
  1. **No negatividad:** $p(x) \ge 0$ para todo $x \in \mathbb{R}$.
  2. **Área total unitaria:** $\int_{-\infty}^{\infty} p(x)\,dx = 1$.

<!--en:ed85b3f9-->
- **Anillo exterior del dardo:** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$: tres cuartas partes del tablero están más allá de la mitad del radio.

<!--en:41f4b958-->
::: {.slide title="Simulación del tablero: de los intervalos a los cocientes"}

<!--en:7213e337-->
[Verificación por Monte Carlo]{.kicker}

<!--en:f6835ce7-->
Para lanzar dardos uniformemente sobre el disco unitario sin fórmulas, se muestrea de forma uniforme en el cuadrado circunscrito $[-1, 1]^2$, se conservan los puntos con $x^2 + y^2 \le 1$ y se dividen las frecuencias de los intervalos centrados en $r = 0.5$ por la anchura $\epsilon$:

<!--en:edb95232-->
**Ruido por muestra finita:** Reducir $\epsilon$ diez veces divide el recuento de impactos por diez (solo $\sim 3{,}100$ de $3.14 \times 10^6$ dardos caen en el intervalo de $\epsilon = 0.001$), lo que hace fluctuar el cociente empírico unos pocos puntos porcentuales alrededor de $p(0.5) = 1$.

<!--en:fface902-->
::: {.slide title="Átomos, densidades y variables mixtas en aprendizaje profundo"}

<!--en:b62ed923-->
[Discretas, continuas y mixtas]{.kicker}

<!--en:fc154e13-->
- **Átomos frente a densidades:** Un punto $x$ con $P(X = x) > 0$ es un **átomo** (etiquetas de clase discretas $Y \in \{1,\dots,K\}$), mientras que los pesos puramente continuos $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ no tienen átomos.

<!--en:0bf19e72-->
- **Distribuciones mixtas (gaussiana rectificada / ReLU):** Pasar $X \sim \mathcal{N}(0, 1)$ por $Y = \max(0, X)$ concentra todas las entradas negativas en un **átomo $P(Y = 0) = 1/2$**.

<!--en:e6d57d82-->
- **Semirrecta positiva:** El $50\%$ restante de la probabilidad se reparte de forma continua sobre $(0, \infty)$ con densidad gaussiana $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$.

<!--en:e002d1e8-->
::: {.slide title="La función de distribución acumulada (CDF)"}

<!--en:11cf4499-->
[Unificación de variables discretas, continuas y mixtas]{.kicker}

<!--en:4f4fca8b-->
- **Propiedades universales:** Toda CDF es monótona no decreciente, continua por la derecha ($\lim_{y \downarrow x} F(y) = F(x)$) y va de $F(-\infty) = 0$ a $F(+\infty) = 1$.

<!--en:c502767a-->
- **Forma característica:** Curvas suaves para densidades continuas ($F(r) = r^2$), funciones escalonadas para átomos discretos y saltos seguidos de ascensos suaves para salidas mixtas de ReLU.

<!--en:9f22c2ab-->
::: {.slide title="La densidad es la derivada de la CDF"}

<!--en:6233b93e-->
[Teorema fundamental del cálculo]{.kicker}

<!--en:2f199925-->
- **Proposición:** Si $X$ tiene una densidad $p$ continua en $x$, entonces $F$ es derivable en $x$ y
  $$F'(x) = p(x)$$

<!--en:8061002b-->
- **Idea de la demostración:** Como $F(x) = \int_{-\infty}^x p(t)\,dt$ es la función de área acumulada, el teorema fundamental del cálculo da $F'(x) = p(x)$. Como los puntos aislados tienen masa nula,
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$

<!--en:32b91030-->
- **Dualidad área-pendiente:** El área sombreada $\int_a^b p(x)\,dx$ a la izquierda es igual al incremento vertical $F(b) - F(a)$ a la derecha.

<!--en:7aea7e7f-->
::: {.slide title="Cuantiles, cuartiles y muestreo por transformada inversa"}

<!--en:c835ea75-->
[De ruido uniforme a muestras de la distribución objetivo]{.kicker}

<!--en:f4964554-->
- **Función cuantil $F^{-1}(u)$:** Mientras $F$ lleva un valor $x$ a un nivel de probabilidad $u \in (0, 1)$, su inversa $F^{-1}(u)$ devuelve el umbral por debajo del cual queda una fracción $u$ de la distribución.
  - Dardo ($F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$): los cuartiles son $0.50$, **mediana $\sqrt{0.5} \approx 0.707$** y $0.866$.

<!--en:086537d9-->
- **Proposición (muestreo por transformada inversa):** Si $U \sim \mathrm{Unif}(0, 1)$, entonces $X = F^{-1}(U)$ tiene CDF $F$:
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$

<!--en:d886314f-->
- Donde $p = F'$ es grande, $F$ crece con gran pendiente y comprime niveles verticales uniformes en muestras horizontales densas.

<!--en:91607942-->
::: {.slide title="Por qué falla el atajo ingenuo R = U en el disco"}

<!--en:da5fba20-->
[Escollo de muestreo y verificación]{.kicker}

<!--en:70c6bb89-->
Comparación de $10^6$ realizaciones aleatorias por transformada inversa $R = \sqrt{U}$ frente a dardos con muestreo por rechazo 2D y el atajo ingenuo $R = U$:

<!--en:d8ec70e6-->
**Distorsión geométrica de $R = U$:** Tomar $R = U$ reparte las distancias radiales uniformemente en $[0, 1]$, coloca el $50\%$ de los dardos en $r < 0.5$ en lugar del $25\%$ y subestima el radio medio ($0.500$ frente a $0.667$).

<!--en:a62f8cb1-->
::: {.slide title="Esperanza: el centro de masa de una distribución"}

<!--en:b9dd6c54-->
[Primer momento y ley del estadístico inconsciente]{.kicker}

<!--en:015272e4-->
- **Media frente a mediana del dardo:** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$, ligeramente por debajo de la mediana $\sqrt{0.5} \approx 0.707$ porque la cola izquierda larga desplaza el centro de masa hacia dentro.

<!--en:93729bed-->
- **Ley del estadístico inconsciente y existencia:** Cualquier función $g(X)$ se promedia directamente respecto a $p(x)$ sin deducir $p_{g(X)}$, siempre que $\int |g(x)|\,p(x)\,dx < \infty$.

<!--en:ce7fc577-->
::: {.slide title="La linealidad de la esperanza no requiere independencia"}

<!--en:f337c0f6-->
[Álgebra de la media]{.kicker}

<!--en:617a9e42-->
**Proposición (linealidad de la esperanza):** Para cualesquiera variables aleatorias $X, Y$ con medias finitas y constantes $c, d \in \mathbb{R}$,

<!--en:f89e5627-->
- **Demostración de la aditividad:** Al ponderar $x_i + y_j$ por la distribución conjunta $p_{ij} = P(X=x_i, Y=y_j)$ y marginalizar cada suma por separado se obtiene
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$

<!--en:c1415628-->
- **Por qué importa en aprendizaje profundo:**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ se cumple **incluso cuando $X$ e $Y$ son fuertemente dependientes**.
  - La pérdida promedio esperada sobre un minilote correlacionado o una secuencia de tokens siempre coincide con el promedio de las pérdidas esperadas individuales.

<!--en:46148c86-->
::: {.slide title="Varianza y desviación estándar"}

<!--en:8269df49-->
[Segundo momento central]{.kicker}

<!--en:700c48d8-->
- **Regla de transformación afín:** Desplazar en $d$ no cambia la dispersión, mientras que escalar por $c$ eleva al cuadrado la varianza ($\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ y $\sigma_{cX + d} = |c|\,\sigma_X$).

<!--en:c086bfda-->
- **Ejemplos calculados:** El radio del dardo $R$ cumple $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$ ($\sigma_R \approx 0.236$); la uniforme $U(0, 1)$ tiene $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$.

<!--en:644c7896-->
::: {.slide title="Desigualdad de Markov: cotas de cola solo con la media"}

<!--en:4fdee0af-->
[El origen de todas las cotas de concentración]{.kicker}

<!--en:51a57a8b-->
- **Demostración en una línea:** Como $X \ge t\,\mathbf{1}_{X \ge t}$ se cumple punto a punto para todo resultado $X \ge 0$, al tomar esperanzas se obtiene $\mathbb{E}[X] \ge t\,P(X \ge t)$.

<!--en:51b99297-->
- **Regla práctica y descendencia:** Como máximo el $10\%$ de cualquier población no negativa supera $10\times$ su media; aplicar Markov a $(X-\mu)^2$ da Chebyshev, y a $e^{\lambda X}$ da Chernoff/Hoeffding.

<!--en:3455cb52-->
::: {.slide title="Desigualdad de Chebyshev y su ajuste exacto con tres átomos"}

<!--en:8a5d2a6b-->
[Cota bilateral mediante la varianza]{.kicker}

<!--en:996deb64-->
- **Proposición (desigualdad de Chebyshev):** Para cualquier $X$ con varianza finita $\sigma_X^2 > 0$ y todo $\alpha > 0$,
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$

<!--en:425ccea2-->
- **Demostración:** Aplicar la desigualdad de Markov a la variable no negativa $Z = (X - \mu_X)^2$ (de media $\sigma_X^2$) con el umbral $t = \alpha^2\sigma_X^2$.

<!--en:9b9cf5a2-->
- **Por qué $1/\alpha^2$ no se puede mejorar:** Una distribución de tres átomos en $a - 2, a, a + 2$ con probabilidades $q, 1-2q, q$ tiene $\sigma_X = 2\sqrt{2q}$. Elegir $q = \frac{1}{2\alpha^2}$ sitúa los átomos exteriores exactamente en $\alpha\sigma_X = 2$ y alcanza la igualdad exacta $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$.

<!--en:e5bdbc43-->
::: {.slide title="Colas del peor caso frente a colas habituales"}

<!--en:9428249a-->
[Chebyshev frente a distribuciones suaves]{.kicker}

<!--en:14c0f8d1-->
La desigualdad de Chebyshev debe cubrir la distribución del peor caso, que concentra toda la masa de la cola justo en el umbral $\pm \alpha\sigma$. Las distribuciones suaves decaen mucho más rápido:

<!--en:bb5bbe6d-->
| Distancia a la media $|X - \mu|$ | Cota superior de Chebyshev ($1/\alpha^2$) | Distancia del dardo $R$ ($p(r)=2r$) | Gaussiana $\mathcal{N}(\mu, \sigma^2)$ |

<!--en:cf42b50a-->
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$ (fuera de $[0,1]$) | $0.27\%$ |

<!--en:91d272de-->
**Valor de las cotas independientes de la distribución:** Aunque $1/\alpha^2$ es holgada para una sola gaussiana, aplicarla a una media muestral $\bar{X}_n$ (cuya varianza es $\sigma^2/n$) basta para demostrar la ley débil de los grandes números para *cualquier* distribución con varianza finita.

<!--en:de1f58d9-->
::: {.slide title="Colas pesadas y la distribución de Cauchy"}

<!--en:c273b1d7-->
[Cuando los momentos no existen]{.kicker}

<!--en:221a93f8-->
- **Segundo momento infinito ($\mathbb{E}[X^2] = \infty$):** Como la cola decae algebraicamente como $1/(\pi x^2)$, $\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$.

<!--en:91dcc427-->
- **Media indefinida ($\mathbb{E}[|X|] = \infty$):** Dado que $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$, los límites asimétricos $[-L, 2L]$ desplazan $\int x\,p(x)\,dx \to \frac{\log 2}{\pi} \approx 0.221$.

<!--en:d1d0b38f-->
::: {.slide title="Cuando promediar falla: realizaciones gaussianas frente a Cauchy"}

<!--en:f53a25b4-->
[Fallo de la ley de los grandes números]{.kicker}

<!--en:e545dc7a-->
- **Saltos catastróficos:** Al crecer $n$ hasta $10^5$, la media acumulada gaussiana se estabiliza suavemente en $0$ a tasa $1/\sqrt{n}$, mientras que la media acumulada de Cauchy sufre saltos bruscos de orden $O(1)$ cada vez que llega una sola realización extrema de la cola.

<!--en:f8cf5308-->
- **Invariancia de escala de los promedios de Cauchy:** El promedio de $n$ realizaciones independientes de Cauchy estándar tiene *exactamente la misma distribución* que una sola realización de Cauchy ($P(|\bar{X}_{1000}| > 1) = 0.50$, idéntica a $P(|X_1| > 1) = 0.50$).

<!--en:f6f22062-->
- **Impacto en el aprendizaje profundo:** Cuando el ruido del gradiente de SGD con minilotes presenta colas pesadas de ley de potencias ($P(|X| > t) \sim t^{-\alpha}$ con $\alpha < 2$), el promedio directo falla y se requiere recorte de gradientes.

<!--en:d3b10bd0-->
::: {.slide title="Repaso de conceptos: densidades, cuantiles y cotas de cola"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:294413a6-->
Tres cálculos fundamentales de esta sección para poner a prueba la intuición:

<!--en:f8ca750e-->
1. **Muestreador de ley de potencias y recorte:** Sea $p(x) = 1/x^2$ para $x \ge 1$ ($0$ en caso contrario). ¿Cuál es su CDF $F(x)$, su muestreador por transformada inversa $X = F^{-1}(U)$ y su valor esperado $\mathbb{E}[X]$?

<!--en:95f93e65-->
2. **Varianza afín y Chebyshev:** Si $\mathrm{Var}(X) = 2$, ¿cuánto vale $\mathrm{Var}(3X - 7)$? Para cualquier variable aleatoria con $\sigma_X > 0$, ¿cuál es la probabilidad máxima posible de que $|X - \mu_X| \ge 4\sigma_X$?

<!--en:1e52ac85-->
3. **Inicialización de He y gaussiana rectificada:** Para una salida ReLU $Y = \max(0, X)$ con $X \sim \mathcal{N}(0, 1)$, usar la simetría ($X^2 = Y^2 + \min(0, X)^2$) para hallar $\mathbb{E}[Y^2]$. ¿Por qué la inicialización de He multiplica la varianza de los pesos por $2$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:caf5621d-->
1. $F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$ para $x \ge 1$. Al despejar $1 - 1/x = U$ se obtiene el muestreador **$X = 1/(1 - U)$** (mediana $= 2$). Su media $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$ (recortar en $c$ da una media finita $1 + \log c$).

<!--en:656b584f-->
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$ (el desplazamiento desaparece, la escala se eleva al cuadrado). Por Chebyshev, $P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$.

<!--en:2f250402-->
3. Como $\mathbb{E}[X^2] = 1$ e $Y^2$ tiene la misma distribución que $\min(0, X)^2$ con $Y \cdot \min(0, X) = 0$, se obtiene $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$. La inicialización de He multiplica la varianza de los pesos por $2$ para restaurar el segundo momento unitario de las activaciones a lo largo de las capas.

<!--en:a0938641-->
::: {.slide title="Resumen: variables aleatorias, momentos y colas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:b4bb6742-->
| Concepto | Definición / regla matemática | Referencia del dardo ($R$ en el disco unitario) | Papel en el aprendizaje profundo |

<!--en:4714054b-->
| **Densidad de probabilidad $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$, $p \ge 0$, $\int p = 1$ | $p(r) = 2r$ en $[0, 1]$ ($P(R = r) = 0$) | Representaciones continuas, pesos y ruido |

<!--en:591d6529-->
| **CDF y derivada** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$, $F'(x) = p(x)$ | $F(r) = r^2$, $P(R > 0.5) = 1 - 0.5^2 = 0.75$ | Unifica variables continuas, discretas y mixtas (ReLU) |

<!--en:a8bfa667-->
| **Muestreador por transformada inversa** | $X = F^{-1}(U)$ para $U \sim \mathrm{Unif}(0, 1)$ tiene CDF $F$ | $R = \sqrt{U}$ (mediana $F^{-1}(0.5) \approx 0.707$) | Muestreo de distribuciones 1D arbitrarias y calibración |

<!--en:511f91d9-->
| **Esperanza y linealidad** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$; $\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | Riesgo empírico y gradientes de SGD insesgados |

<!--en:579e8d8c-->
| **Varianza y cambio de escala afín** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$; $\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | Control de escala de activaciones y normalización por capas |

<!--en:2a4eacc5-->
| **Cotas de Markov y Chebyshev** | $P(X \ge t) \le \mathbb{E}[X]/t$; $P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | Cola exacta de $2\sigma$: $3.8\% \le 25\%$ de cota | Garantías de cola y de convergencia sin supuestos de distribución |

<!--en:82b9d9ab-->
| **Colas pesadas (Cauchy)** | Decaimiento algebraico $p(x) \sim x^{-(\alpha+1)}$ ($\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$) | Cauchy ($\alpha=1$): sin media/var., $\bar{X}_n \stackrel{d}{=} X_1$ | Recorte de gradientes ante ruido de SGD con colas pesadas |
