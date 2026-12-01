<!--en:55ea9050-->
# Desigualdades de concentración

<!--en:007949ca-->
Cada vez que informamos de la exactitud de prueba de un modelo, comunicamos una
medición hecha sobre una muestra finita. En la :numref:`sec_mdl-statistics`
añadimos una barra de error a esa medición, $\pm1.96\,\hat\sigma/\sqrt n$,
invocando el teorema del límite central. Esa aproximación gaussiana resulta
cómoda y suele ser precisa, pero solo es exacta en el límite $n\to\infty$ y
depende de reemplazar la desviación estándar por una estimación $\hat\sigma$. Antes, en la
:numref:`sec_mdl-random_variables`, vimos una cota válida sin aproximaciones
para todo $n$ finito, la desigualdad de Chebyshev, que sin embargo resultó
extremadamente débil. Esto plantea una pregunta natural: ¿cuánto puede alejarse
del valor real el error en el conjunto de prueba si queremos una garantía que se
cumpla para el tamaño muestral que tenemos realmente y que siga siendo útil
incluso cuando exigimos que casi nunca falle?

<!--en:f30d535d-->
Para concretar esta brecha, consideremos un clasificador que comete 830 errores
en 10 000 imágenes de prueba, lo que da una tasa de error observada del 8.3 %.
La desigualdad de Chebyshev acota por $\sigma^2/(nt^2)$ la probabilidad de que
el promedio de $n$ realizaciones aleatorias independientes se desvíe de su media
en $t$ o más. Como un resultado 0/1 tiene varianza como máximo
$\sigma^2\leq\tfrac14$, Chebyshev garantiza que el error real está a menos de
$\pm2.2\%$ del 8.3 % con un 95 % de confianza. Ese intervalo ya es más ancho que
el gaussiano y, peor aún, se desploma al exigir alta fiabilidad: si pedimos una
garantía que falle solo una vez entre un millón, Chebyshev responde $\pm500\%$, lo
que no aporta información alguna. Sin embargo, la probabilidad real de que un
promedio de resultados 0/1 se aleje mucho de su media decae *exponencialmente*
en $n$, no como $1/n$. Una cota que capture este decaimiento exponencial
responde $\pm1.4\%$ con un 95 % de confianza y $\pm2.7\%$ con un fallo entre un
millón.

<!--en:5d0fd0fb-->
El recurso clave detrás de estas cotas más ajustadas es sorprendentemente
sencillo: aplicar la desigualdad de Markov no al promedio en sí, sino a su
exponencial, lo que convierte una suma de términos independientes en un
producto. Sergei Bernstein desarrolló cotas de este tipo en la década de 1920,
Herman Chernoff empleó el método en 1952 para medir cuán rápido se vuelven
fiables las pruebas estadísticas y Wassily Hoeffding dio en 1963 la forma limpia
que se usa en todo el aprendizaje automático :cite:`Hoeffding.1963`.

<!--en:032028a3-->
¿Por qué pediría alguien una garantía que falle solo una vez entre un millón? En la
práctica rara vez evaluamos un único modelo: un algoritmo de aprendizaje compara
muchos candidatos y se queda con el mejor. Garantizar que *ninguno* de ellos
parezca bueno por azar exige una probabilidad de fallo diminuta para cada uno, y
solo una cola que se reduzca exponencialmente hace esto asequible con un tamaño
muestral realista, tema que desarrollaremos a fondo en la
:numref:`sec_mdl-generalization-bounds`. En esta sección usamos primero cotas de
cola exponenciales para dimensionar un conjunto de prueba con la precisión
deseada. Después aplicamos exactamente la misma maquinaria a las coordenadas de
un vector aleatorio en $\mathbb{R}^d$, lo que revela dos hechos geométricos
llamativos: un vector gaussiano estándar en $\mathbb{R}^{784}$ casi siempre
tiene una longitud a un pequeño porcentaje de 28, y dos direcciones aleatorias
independientes son casi ortogonales. Ambos hechos sustentan la inicialización de
redes neuronales y los embeddings en alta dimensión.

<!--en:a6ba4e13-->
Conviene recordar tres resultados de esta sección: el método de Chernoff
(:eqref:`eq_mdl-chernoff`), el intervalo de confianza de Hoeffding
(:eqref:`eq_mdl-hoeffding-interval`) y la concentración de la norma euclidiana
(:eqref:`eq_mdl-norm-concentration`).

<!--en:b33a5b84-->
## Cotas de cola exponenciales

<!--en:807af3c1-->
El intervalo de confianza gaussiano es estrecho porque las colas gaussianas
decaen como $e^{-z^2/2}$, una tasa heredada del teorema del límite central y,
por tanto, garantizada solo en el límite de $n$ grande. Buscamos ese mismo
decaimiento rápido combinado con una garantía válida para todo tamaño muestral
finito. Antes de construir una cota así, veamos cuán lejos de la realidad queda
la desigualdad de Chebyshev.

<!--en:7e9d791b-->
### La tasa de Chebyshev

<!--en:5218419a-->
La cota de Chebyshev es la desigualdad de Markov
(:numref:`sec_mdl-random_variables`) aplicada a una desviación al cuadrado.
Consideremos la media muestral $\bar X$ de $n$ realizaciones aleatorias
independientes, cada una con media $\mu$ y varianza finita $\sigma^2$. Como el
valor esperado de la desviación al cuadrado es
$\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar X)=\sigma^2/n$, la desigualdad de
Markov produce

<!--en:cf6871db-->
Aquí la probabilidad de error se reduce solo como $1/n$. Para bajar la
probabilidad de fallo de $1$ a $10^{-6}$ con una desviación $t$ fija, debemos
multiplicar el tamaño muestral por un millón.

<!--en:fa242b33-->
¿Cuán pequeña es la probabilidad real de desviación? El caso más sencillo donde
podemos calcularla exactamente es una moneda equilibrada. Sea $\hat p$ la
proporción de caras en $n$ lanzamientos independientes, y busquemos la
probabilidad de que $\hat p$ se aleje de $\tfrac12$ en $t=0.1$ o más. Cada
lanzamiento tiene varianza $\tfrac14$, por lo que la cota de Chebyshev es
$0.25/(0.01\,n)=25/n$. La probabilidad exacta es una suma de probabilidades
binomiales, que evaluamos en espacio logarítmico para que $n=5{,}000$ no sufra
subdesbordamiento a cero.

<!--en:92f4ff83-->
Con $n=1{,}000$, Chebyshev admite una desviación así en uno de cada cuarenta
experimentos. Antes de leer la tabla, intente estimar con qué frecuencia ocurre
realmente una desviación así.

<!--en:8384497e-->
Para $n=10$, la cola exacta vale $0.75$, mientras que la cota, $2.5$, es trivial.
Para $n=100$, la cota baja a $0.25$, aproximadamente cuatro veces el valor exacto
de $0.057$. A partir de ahí, ambas curvas se separan drásticamente. Para
$n=1{,}000$, la cola exacta es $2.7\times10^{-10}$ mientras que Chebyshev aún
permite $0.025$, ocho órdenes de magnitud mayor; para $n=5{,}000$, la brecha
alcanza cuarenta y dos órdenes de magnitud. Cada vez que $n$ se multiplica por
diez, la cota de Chebyshev solo se divide entre diez, mientras que la cola
exacta pierde un número fijo de decimales cada cien lanzamientos: en escala
logarítmica desciende en línea recta.

<!--en:6a2cf2c9-->
Por desgracia, la cota de Chebyshev no se puede ajustar más sin suponer algo
adicional sobre la distribución. Como vimos en la
:numref:`sec_mdl-random_variables`, se cumple con igualdad para una distribución
con soporte en tres puntos, así que ninguna cota que dependa solo de la media y
la varianza puede mejorarla en general. Un lanzamiento de moneda, sin embargo,
tiene mucha más estructura que dos momentos finitos: sus valores están acotados,
lo que también mantiene pequeños todos sus momentos de orden superior. Para
aprovechar todos los momentos a la vez, recurrimos a la función generadora de
momentos.

<!--en:964149b6-->
### El método de Chernoff

<!--en:759d4665-->
Para ver cómo aprovechar los momentos superiores, fijémonos en lo que tienen en
común las desigualdades de Markov y de Chebyshev. Supongamos que una función $g$
queda en todas partes por encima de la indicadora $\mathbf 1\{x\geq t\}$, es
decir, es un *mayorante* (en inglés, majorant) de la indicadora. Al tomar
esperanzas obtenemos de inmediato
$P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$. La
desigualdad de Markov elige el mayorante lineal $g(x)=x/t$ para una $X$ no
negativa, mientras que la de Chebyshev elige el cuadrático $g(x)=(x/t)^2$
(aplicado a la desviación centrada $X-\mu$). Observemos ahora que, para todo
$\lambda>0$, la exponencial $e^{\lambda(x-t)}$ también queda por encima de la
indicadora en toda la recta real. El panel (a) de la
:numref:`fig_mdl-conc-majorants` compara los tres mayorantes para una $X$ no
negativa. Como la cota es el promedio de $g(X)$, lo que determina su ajuste es
cuán pequeña se mantiene $g$ en la región donde se concentra realmente la masa de
probabilidad de $X$.

<!--en:187c8f2f-->
![Una cota de cola es la esperanza de una función situada por encima de la indicadora. (a) Para un umbral $t=2$, la indicadora $\mathbf{1}\{x\geq t\}$ (en negro) y tres funciones por encima de ella: $x/t$ de Markov, $(x/t)^2$ de Chebyshev y $e^{\lambda(x-t)}$ de Chernoff con $\lambda=1.5$. La zona sombreada señala dónde se encuentra la masa de $X$; cada cota es el promedio de su función bajo esa masa, y aumentar $\lambda$ hace pequeña la exponencial en esa región. (b) El exponente de Chernoff $-\lambda nt+n\lambda^2/8$ para la media de $n=100$ monedas equilibradas con $t=0.1$. Todo $\lambda>0$ da una cota válida; la mejor, en el mínimo $\lambda=4t$ de la parábola, es $e^{-2}$.](../img/mdl-prob-conc-majorants.svg)

<!--en:f86ac4d1-->
La esperanza de esta exponencial tiene un nombre estándar. La *función
generadora de momentos* (en inglés, moment generating function, MGF) de $X$ es
$\mathbb{E}[e^{\lambda X}]$, considerada como función de $\lambda$ donde la
esperanza sea finita. Para una moneda equilibrada centrada en cero,
$Z\in\{-\tfrac12,\tfrac12\}$, vale
$\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$. La MGF es finita para
todo $\lambda$ siempre que $X$ esté acotada, pero es infinita para todo
$\lambda>0$ cuando la cola derecha decae solo polinomialmente, como en una
variable $t$ de Student; para tales variables de cola pesada no se aplica el
método exponencial que sigue.

<!--en:d407409d-->
Al aplicar la desigualdad de Markov a la variable aleatoria no negativa
$e^{\lambda X}$ obtenemos la cota en una sola línea. Como $x\mapsto e^{\lambda x}$
es estrictamente creciente para $\lambda>0$, el suceso $\{X\geq t\}$ coincide con
$\{e^{\lambda X}\geq e^{\lambda t}\}$, de modo que

<!--en:ac5d0580-->
Cada elección de $\lambda>0$ produce una cota superior válida; al tomar el
ínfimo conservamos la más ajustada. Esta receta en dos pasos es el *método de
Chernoff*.

<!--en:e8e3cfd0-->
Existe una segunda razón, igual de decisiva, por la que la exponencial es el
mayorante adecuado. Cuando $S=X_1+\cdots+X_n$ es una suma de variables
aleatorias independientes, $e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ se
convierte en un producto de factores independientes, y la esperanza de un
producto de variables independientes es el producto de sus esperanzas:

<!--en:fe91d47f-->
Así, la función generadora de momentos de una suma se factoriza en el producto
de las MGF de sus términos, por lo que el logaritmo de la cota de Chernoff se
descompone en una suma de $n$ piezas y crece linealmente con $n$. Ningún
mayorante polinomial posee esta propiedad: $\mathbb{E}[S^4]$ no se factoriza en
un producto de cuartos momentos. Solo queda acotar la MGF de un único sumando.

<!--en:f7e3524a-->
### La moneda equilibrada

<!--en:a275b2d1-->
Desarrollemos el caso de la moneda equilibrada hasta el final, ya que este caso
elemental ya contiene todos los pasos de la demostración general. Un lanzamiento
centrado $Z=X-\tfrac12$ toma los valores $\pm\tfrac12$ con igual probabilidad,
así que su MGF es $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$. Al comparar
término a término las series de Taylor de $\cosh u$ y $e^{u^2/2}$ se obtiene

<!--en:0f0b4527-->
porque $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$: los factores pares de $(2k)!$ ya
producen por sí solos $2^kk!$, y cada factor impar es al menos $1$. Tomando
$u=\lambda/2$, vemos que un único lanzamiento centrado satisface
$\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ para todo $\lambda$. En
comparación, una gaussiana $\mathcal N(0,\sigma^2)$ tiene
$\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ (obtenido al completar el
cuadrado en la integral), de modo que la MGF de una moneda centrada nunca supera
la de una gaussiana con desviación estándar $\tfrac12$.

<!--en:45ee01a3-->
Consideremos ahora $n$ lanzamientos independientes. El suceso
$\hat p-\tfrac12\geq t$ equivale a $\sum_{i=1}^n Z_i\geq nt$, por lo que el
método de Chernoff y la regla del producto dan

<!--en:11afdb44-->
El exponente es una parábola sencilla en $\lambda$. El panel (b) de la
:numref:`fig_mdl-conc-majorants` la representa para $n=100$ y $t=0.1$, donde
vale $-10\lambda+12.5\lambda^2$. Cualquier $\lambda>0$ produce una cota válida,
por ejemplo $e^{-0.875}\approx0.42$ en $\lambda=0.1$. La cota más ajustada se
alcanza en el vértice de la parábola, $\lambda=4t$, donde el exponente se
simplifica a $-4nt^2+2nt^2=-2nt^2$. Por simetría, la cola inferior obedece la
misma cota, y al sumar ambas colas obtenemos

<!--en:c3a2cba4-->
La probabilidad de desviarse en $t$ decae ahora exponencialmente en $nt^2$. Para
$n=100$ y $t=0.1$, esto da $2e^{-2}\approx0.27$, y para $n=1{,}000$ cae a
$2e^{-20}\approx4.1\times10^{-9}$, una mejora espectacular frente al $0.025$ de
Chebyshev.

<!--en:85d63a19-->
¿Por qué funciona tan bien el mayorante exponencial? En el umbral $S=nt$, la
función $e^{\lambda(S-nt)}$ vale $1$, mientras que en la media $S=0$, donde se
concentra casi toda la masa de probabilidad, se reduce a $e^{-\lambda nt}$,
exponencialmente pequeño en $n$. Lo que impide llevar $\lambda$ a infinito es
que la función crece con gran pendiente para $S>0$, de modo que las
fluctuaciones al alza tienen un peso desproporcionado. El producto de las MGF,
acotado por $e^{n\lambda^2/8}$, mide esa penalización, y el valor óptimo
$\lambda=4t$ logra el equilibrio exacto entre ambos efectos.

<!--en:e45ea395-->
Observemos que toda la deducción dependió de una sola propiedad de la moneda: la
MGF de un lanzamiento centrado está acotada por $e^{\lambda^2/8}$, la MGF de una
gaussiana con desviación estándar $\tfrac12$, es decir, la mitad del intervalo
de valores de la moneda. El lema de Hoeffding generaliza este único paso y
demuestra que *toda* variable aleatoria confinada a un intervalo $[a,b]$ obedece
la misma cota con $(b-a)/2$ en lugar de $\tfrac12$.

<!--en:a77781d1-->
### El lema de Hoeffding y la desigualdad de Hoeffding

<!--en:3e396575-->
La pérdida en un conjunto de prueba rara vez se comporta como una moneda
equilibrada. Una tasa de error del 8.3 % equivale a una moneda muy sesgada, y
una pérdida recortada toma un continuo de valores en lugar de solo $0$ y $1$.
Queremos que la cota exponencial de la moneda equilibrada se cumpla para
*cualquier* variable aleatoria acotada. El lema que proporciona este resultado es
el paso técnico principal de la sección, y su demostración descansa en un hecho
elemental sobre las varianzas.

<!--en:fe825fae-->
**Proposición (varianza de una variable acotada).** *Si $Y$ toma valores en
$[a,b]$, entonces $\textrm{Var}(Y)\leq(b-a)^2/4$, con igualdad cuando $Y$ toma
los valores $a$ y $b$ con probabilidad $\tfrac12$ cada uno.*

<!--en:63211349-->
**Demostración.** La media minimiza el valor esperado de la desviación al
cuadrado, ya que $\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ para
toda elección del centro $c$. Tomando $c=(a+b)/2$, cada punto de $[a,b]$ dista a
lo sumo $(b-a)/2$ del punto medio, por lo que

<!--en:5a17d374-->
Ambas desigualdades se convierten en igualdades cuando $Y$ concentra igual masa
en los dos extremos $a$ y $b$. $\blacksquare$

<!--en:a7424577-->
La moneda equilibrada en $[0,1]$ es precisamente este caso extremo, con varianza
$\tfrac14$. Con esta cota para la varianza, ya podemos demostrar el lema de
Hoeffding.

<!--en:ccf753de-->
**Proposición (lema de Hoeffding).** *Sea $X$ una variable aleatoria con
$\mathbb{E}[X]=0$ que toma valores en $[a,b]$. Entonces, para todo
$\lambda\in\mathbb{R}$,*

<!--en:7fcdc6ac-->
**Demostración.** Queremos demostrar que la log-MGF
$\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ no crece más rápido que la
parábola $\lambda^2(b-a)^2/8$. Como $X$ está acotada, $\psi$ es finita y suave
en todo punto, lo que permite derivar bajo la esperanza. En $\lambda=0$ tenemos
$\psi(0)=\log 1=0$ y

<!--en:acfe3fa8-->
Al igual que en la función log-partición de una familia exponencial
(:numref:`sec_mdl-exponential-family`), la segunda derivada de $\psi$ es una
varianza. Definamos la distribución *inclinada* (en inglés, tilted) $q_\lambda$
reponderando la distribución de $X$ por $e^{\lambda x}$ y normalizándola. Bajo
$q_\lambda$, $\psi'(\lambda)$ es la media de $X$, y al derivar una vez más se
obtiene

<!--en:9158a2ab-->
De forma crucial, la inclinación exponencial solo repondera los puntos y nunca
desplaza masa fuera de $[a,b]$. Por tanto, la cota de varianza se cumple para
$q_\lambda$ para todo $\lambda$, lo que da $\psi''(\lambda)\leq(b-a)^2/4$. El
teorema de Taylor con resto de Lagrange concluye la demostración: para algún
$\xi$ entre $0$ y $\lambda$,

<!--en:469c63e6-->
y al aplicar la exponencial a ambos miembros se obtiene la
:eqref:`eq_mdl-hoeffding-lemma`. $\blacksquare$

<!--en:f9b74ef7-->
En otras palabras, cualquier variable aleatoria acotada y centrada tiene una
función generadora de momentos no mayor que la de una gaussiana con desviación
estándar $(b-a)/2$. Para una moneda centrada, $b-a=1$, por lo que el lema
recupera de inmediato la cota $\cosh(\lambda/2)\leq e^{\lambda^2/8}$ que
demostramos con series de Taylor. Con este único ingrediente, la demostración de
la moneda se traslada literalmente a cualquier promedio de variables acotadas
independientes.

<!--en:7be4ebfc-->
**Proposición (desigualdad de Hoeffding).** *Sean $X_1,\ldots,X_n$ variables
aleatorias independientes con $X_i\in[a,b]$, y sea $\bar X = \frac1n\sum_i X_i$.
Entonces, para todo $t>0$,*

<!--en:1b9f371f-->
**Demostración.** Sea $Z_i = X_i - \mathbb{E}[X_i]$. Cada $Z_i$ tiene media cero
y pertenece a un intervalo de longitud $b-a$, así que el lema de Hoeffding se
aplica a cada término. Para cualquier $\lambda>0$, el método de Chernoff
(:eqref:`eq_mdl-chernoff`) y la regla del producto dan

<!--en:e2d7d4bc-->
Esta es la misma parábola que minimizamos para la moneda, con $(b-a)^2$ en lugar
de $1$. Su mínimo se alcanza en $\lambda = 4t/(b-a)^2$, donde el exponente vale
$-2nt^2/(b-a)^2$. Al aplicar el mismo argumento a $-Z_i$ acotamos la cola
inferior por la misma cantidad, y al sumar ambas colas aparece el factor $2$.
$\blacksquare$

<!--en:50cf3031-->
Así, la media muestral de $n$ variables acotadas independientes se desvía de su
esperanza en $t$ con una probabilidad que decae exponencialmente en $nt^2$,
midiendo $t$ en unidades de la amplitud $b-a$. Fijémonos en lo que la cota *no*
exige: ni gaussianidad, ni estimación de la varianza, ni límite asintótico. Solo
pide acotación e independencia, y vale para todo $n$ finito. La independencia,
sin embargo, es un requisito genuino: la cota no se aplica a las muestras
correlacionadas de una cadena de Markov.

<!--en:75e82ffc-->
Si revisamos la demostración, comprobamos que en realidad nunca fue necesario
que todos los intervalos tuvieran la misma longitud. Si las variables
independientes centradas satisfacen $Y_i\in[a_i,b_i]$, el producto de las cotas
del lema de Hoeffding sustituye $n(b-a)^2$ por $\sum_i(b_i-a_i)^2$, y la misma
minimización cuadrática produce

<!--en:c2053c1e-->
Usaremos en breve esta versión con intervalos desiguales al analizar direcciones
aleatorias en alta dimensión.

<!--en:4443fb29-->
Traduzcamos la desigualdad de Hoeffding a un tamaño práctico del conjunto de
prueba. Para pérdidas en $[0,1]$, tenemos $b-a=1$, de modo que la probabilidad
de fallo es como máximo $\delta$ en cuanto $n\geq\log(2/\delta)/(2t^2)$. Para
estimar una tasa de error con margen $t=0.01$ y probabilidad de fallo
$\delta=0.05$, necesitamos $n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, es decir,
$18{,}445$ ejemplos de prueba. Esta es la cifra citada en el
:numref:`chap_classification_generalization`, aproximadamente el doble de los
9604 ejemplos que sugiere la aproximación gaussiana asintótica.

<!--en:0ef32e6d-->
De forma equivalente, al igualar a $\delta$ el segundo miembro de la
:eqref:`eq_mdl-hoeffding` y despejar $t$, obtenemos la forma de intervalo de
confianza empleada en la práctica: con probabilidad al menos $1-\delta$,

<!--en:4feee026-->
Al igual que en el intervalo gaussiano $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$, la
semianchura disminuye a ritmo $1/\sqrt n$, pero aquí cuenta con una garantía
estricta para muestras finitas.

<!--en:2398c3e5-->
Volviendo al clasificador con 830 errores en 10 000 imágenes para $\delta=0.05$,
Hoeffding da $\pm1.36\%$, frente al intervalo gaussiano
$\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$. Ambos difieren solo en sus
constantes: Hoeffding sustituye la desviación estándar empírica
$\hat\sigma=0.28$ por su valor en el peor caso $(b-a)/2=0.5$, y reemplaza el
cuantil gaussiano $1.96$ por $\sqrt{2\log(2/\delta)}=2.72$, lo que hace el
intervalo $2.5$ veces más ancho. Siempre que la dispersión real de los datos sea
mucho menor que su intervalo de valores, Hoeffding resulta inevitablemente
conservador; la desigualdad de Bernstein cerrará esta brecha a continuación.

<!--en:7e5e4b8f-->
Cabe preguntarse si la constante $\tfrac18$ del lema de Hoeffding puede
mejorarse. No es posible: una variable que asigna probabilidad $\tfrac12$ a cada
extremo de $[a,b]$ alcanza $\tfrac18$ hasta segundo orden en $\lambda$
(ejercicio :exref:`ex_mdl-concentration-generalization-random-signs`).

<!--en:58aa8009-->
### La moneda equilibrada en cifras

<!--en:489840b6-->
Veamos cuánto se acerca la cota de Hoeffding $2e^{-2nt^2}$ a la cola exacta de
la moneda equilibrada para $t=0.1$. Imprimimos ambas junto con su cociente y las
representamos con la cota de Chebyshev frente a $n$ en escala logarítmica.

<!--en:0cd3e47c-->
Para $n=10$, ambas cotas superan $1$ y no aportan información. Para $n=100$, el
$0.25$ de Chebyshev resulta incluso ligeramente más ajustado que el $0.27$ de
Hoeffding: con muestras pequeñas deciden las constantes iniciales, y Chebyshev
aprovecha que conoce la varianza exacta $\tfrac14$. Sin embargo, en cuanto $n$
crece, la tasa exponencial domina por completo. Hoeffding se mantiene a menos de
un factor de 15 de la cola exacta para $n=1{,}000$ y a menos de un factor de 57
para $n=5{,}000$.

<!--en:43ff527d-->
En la gráfica logarítmica, la cola exacta y la cota de Hoeffding trazan rectas
casi paralelas. El logaritmo de la cota de Hoeffding desciende $2t^2=0.02$ por
lanzamiento, mientras que la cola exacta desciende aproximadamente $0.0201$ por
lanzamiento. Esa pendiente algo más pronunciada es la divergencia de
Kullback-Leibler $D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ entre una
moneda sesgada con probabilidad $0.6$ y una moneda equilibrada
(:numref:`sec_mdl-divergences-distances`). Al aplicar el método de Chernoff con
la MGF exacta de una variable de Bernoulli se recupera exactamente esta tasa
(ejercicio :exref:`ex_mdl-concentration-generalization-chernoff-coins`).

<!--en:c23553ef-->
Por supuesto, cuando $n$ es muy pequeño, ninguna desigualdad puede fabricar
indicios que no existen. Recordemos la moneda de la introducción del capítulo
que salió cara 9 veces en 13 lanzamientos, una desviación de $t=2.5/13$ respecto
a $\tfrac12$. La cota de Hoeffding para esa desviación es
$2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$, que no descarta nada.
Incluso la probabilidad binomial bilateral exacta es $0.27$: trece lanzamientos
no bastan para descartar una moneda equilibrada.

<!--en:d65dbf46-->
### Variables subgaussianas y subexponenciales

<!--en:d20055f8-->
El intervalo de Hoeffding para el clasificador con un 8.3 % de error fue 2.5
veces más ancho que el intervalo gaussiano porque solo conoce el intervalo de
valores de una pérdida 0/1 e ignora su pequeña varianza. La *desigualdad de
Bernstein* incorpora ambos aspectos.

<!--en:475564f9-->
**Proposición (desigualdad de Bernstein).** *Sean $X_1,\ldots,X_n$ variables
independientes con $\textrm{Var}(X_i)\leq\sigma^2$ y
$|X_i-\mathbb{E}[X_i]|\leq M$. Entonces, para todo $t>0$,*

<!--en:0946fa8b-->
De nuevo, la demostración se apoya en el método de Chernoff
:cite:`Boucheron.Lugosi.Massart.2013`, combinado con una cota de la MGF que
tiene en cuenta tanto la varianza como la amplitud (desarrollada en el ejercicio
:exref:`ex_mdl-concentration-generalization-bernstein`). Fijémonos en los dos
regímenes del denominador. Cuando $t$ es pequeño, $\sigma^2$ domina sobre $Mt/3$
y la cota se comporta como una cola gaussiana con la varianza *real* $\sigma^2$.
Cuando $t$ es grande, el término lineal $Mt/3$ toma el control y la cola decae
solo exponencialmente en $t$, en lugar de como una gaussiana en $t^2$.

<!--en:c8dd9145-->
¿Cuánto ayuda en la práctica tener en cuenta la varianza? Consideremos un
clasificador con una tasa de error del 2 % en $n=10{,}000$ ejemplos de prueba:
cada pérdida 0/1 tiene varianza $\sigma^2=0.02\cdot0.98$, mientras que su
desviación centrada satisface $M=1$. Igualar a $\delta$ el segundo miembro de la
:eqref:`eq_mdl-bernstein` produce una ecuación cuadrática en $t$, a saber,
$nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$. A continuación resolvemos esta ecuación
para $\delta=0.05$ en las tasas de error del 8.3 % y del 2 %, junto con
Hoeffding y el intervalo gaussiano, calculando tanto la estimación por
sustitución (que emplea la tasa observada en la varianza) como una versión
totalmente garantizada que explicamos justo después de la salida.

<!--en:7e040978-->
Al evaluar `half_widths(p, 10000)` en las tasas de error del $8.3\%$ y del
$2.0\%$, comparamos las semianchuras resultantes al 95 % de confianza en los
cuatro métodos:

<!--en:743b7a97-->
Con una tasa de error del 2 %, la semianchura de Bernstein por sustitución se
reduce a $\pm0.39\%$, frente al $\pm1.36\%$ de Hoeffding: unas tres veces y
media más estrecha y a un factor de $1.4$ del $\pm0.27\%$ gaussiano asintótico.
Con un 8.3 % de error la mejora es menor, pero sigue siendo considerable, ya que
reduce $\pm1.36\%$ a $\pm0.76\%$.

<!--en:8f5269f3-->
En sentido estricto, esas dos cifras por sustitución ($\pm0.39\%$ y
$\pm0.76\%$) no son todavía verdaderas garantías de muestra finita. El código
sustituyó la tasa observada $\hat p$ en la varianza $p(1-p)$, mientras que la
desigualdad de Bernstein requiere una cota superior de la varianza *real*,
exactamente la misma objeción que planteamos al intervalo gaussiano. Por
fortuna, corregir esto cuesta muy poco. Siempre que se cumpla la cota, la tasa
de error real es como máximo $\hat p+t$, así que basta con resolver la misma
ecuación usando la varianza en el peor caso $(\hat p+t)(1-\hat p-t)$. Iterar
esta ecuación de punto fijo (como hace la celda) desplaza las semianchuras solo
un poco, hasta los valores plenamente garantizados de $\pm0.43\%$ y
$\pm0.79\%$. Esto ofrece una respuesta precisa a nuestra pregunta inicial: para
el clasificador con 830 errores en 10 000 imágenes, la tasa de error real está a
unos $0.8\%$ del 8.3 % con un 95 % de confianza. Como los modelos prácticos
suelen operar con tasas de error de unos pocos puntos porcentuales, las cotas
sensibles a la varianza marcan una diferencia real.

<!--en:56216725-->
Visto con perspectiva, la demostración de Hoeffding se apoyó en una sola
propiedad de los sumandos: sus funciones generadoras de momentos estaban
acotadas por la de una gaussiana. Dar nombre a esta propiedad permite extender
la misma demostración a variables aleatorias no acotadas y aclara dónde deja de
funcionar. Una variable aleatoria $X$ es **subgaussiana** con *proxy de
varianza* (en inglés, variance proxy) $\sigma^2$ si su MGF centrada nunca supera
la de $\mathcal N(0,\sigma^2)$:

<!--en:6a7264a1-->
Toda variable subgaussiana tiene colas al menos tan ligeras como una gaussiana:
aplicar el método de Chernoff con $\lambda=t/\sigma^2$ produce
$P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$. Conviene tener presente
que aquí $\sigma^2$ es un *proxy*, no necesariamente la varianza real. Al
comparar ambos miembros de la :eqref:`eq_mdl-subgaussian` hasta segundo orden en
$\lambda$ se comprueba que el proxy nunca es menor que $\textrm{Var}(X)$ y puede
ser mucho mayor: un resultado 0/1 con un 2 % de error tiene varianza $0.0196$,
pero el lema de Hoeffding suministra el proxy $\tfrac14$, motivo exacto por el
que el intervalo de Hoeffding resultaba tan ancho.

<!--en:7780d7b9-->
Tres familias estándar son subgaussianas. Una gaussiana
$\mathcal N(\mu,\sigma^2)$ tiene proxy $\sigma^2$ con igualdad; cualquier
variable en $[a,b]$ tiene proxy $(b-a)^2/4$ por el lema de Hoeffding; y un signo
aleatorio uniforme $\xi\in\{-1,+1\}$ tiene proxy $1$, pues
$\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$ según nuestra
comparación de series anterior. Lo mejor es que la subgaussianidad se conserva
al promediar: si $X_1,\ldots,X_n$ son independientes con proxy $\sigma^2$, la
regla del producto asigna a $\bar X$ el proxy $\sigma^2/n$, y por tanto
$P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$.

<!--en:32024fd7-->
Sin embargo, no toda variable aleatoria bien comportada es subgaussiana, y la
siguiente magnitud que necesitamos no lo es. La longitud al cuadrado de un
vector gaussiano es una suma de cuadrados de variables gaussianas estándar, y
para una sola gaussiana estándar $x$, al completar el cuadrado obtenemos

<!--en:ca5e4aed-->
mientras que la esperanza diverge a infinito para todo $\lambda\geq\tfrac12$.
Como la MGF explota en $\lambda=\tfrac12$, la :eqref:`eq_mdl-subgaussian` no
puede cumplirse para $x^2$ con ningún proxy de varianza: su cola derecha decae
como $e^{-t/2}$, demasiado lento para una cota gaussiana.

<!--en:b49dc61b-->
Aun así, *sí* se cumple una cota de la MGF de forma gaussiana en una ventana
restringida alrededor de $\lambda=0$. Decimos que una variable aleatoria $X$ es
**subexponencial** con parámetros $(\nu,\alpha)$ si

<!--en:549b8bcd-->
Aquí $\nu^2$ actúa como un proxy local de varianza cerca de $\lambda=0$,
mientras que $1/\alpha$ fija la semianchura de la ventana admisible y limita
cuán grande puede elegir $\lambda$ el método de Chernoff. En la
:numref:`subsec_mdl-thin-shell` veremos que $x^2$ es subexponencial con $\nu=2$
y $\alpha=4$. Cuando aplicamos el método de Chernoff a un promedio de variables
subexponenciales, la optimización se divide de forma natural en la frontera de
esta ventana. Puede omitir la demostración en una primera lectura; la subsección
siguiente utiliza solo el enunciado.

<!--en:95c2ab41-->
**Proposición (cota de cola subexponencial).** *Sean $X_1,\ldots,X_n$ variables
independientes y $(\nu,\alpha)$-subexponenciales. Entonces, para todo $t>0$,*

<!--en:a1ee5b0e-->
**Demostración.** Para todo $0<\lambda\leq1/\alpha$, el método de Chernoff y la
regla del producto acotan $P(\bar X-\mathbb{E}[\bar X]\geq t)$ por
$\exp(-\lambda nt+n\lambda^2\nu^2/2)$. Cuando $t\leq\nu^2/\alpha$, el
minimizador sin restricciones $\lambda=t/\nu^2$ cae dentro de la ventana y
produce $e^{-nt^2/(2\nu^2)}$. Cuando $t>\nu^2/\alpha$, ese minimizador queda
fuera de la ventana, así que recortamos $\lambda$ al mayor valor admisible,
$\lambda=1/\alpha$. El exponente pasa a ser $-nt/\alpha+n\nu^2/(2\alpha^2)$, que
es a lo sumo $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ porque $\nu^2/\alpha<t$. Al
combinar ambos regímenes se obtiene un exponente de como máximo
$-\tfrac n2\min(t^2/\nu^2,t/\alpha)$. La cola inferior se deduce de manera
idéntica con $\lambda\in[-1/\alpha,0)$. $\blacksquare$

<!--en:f699a82d-->
El contraste con los promedios subgaussianos queda así completamente claro. Los
promedios de variables acotadas o subgaussianas disfrutan de colas de tipo
gaussiano $e^{-ct^2}$ en todas las escalas. Un promedio subexponencial presenta
esa misma cola gaussiana para desviaciones moderadas por debajo de
$\nu^2/\alpha$, y después pasa a una cola exponencial más lenta
$e^{-nt/(2\alpha)}$ más allá de ese umbral.

<!--en:45577ad9-->
## Probabilidad en altas dimensiones

<!--en:b22ac90a-->
Hasta ahora, las cotas han controlado un único promedio muestral. Consideremos
ahora un vector aleatorio en $\mathbb{R}^d$ con $d$ coordenadas independientes:
tanto su longitud al cuadrado como sus productos internos con otros vectores son
sumas sobre esas $d$ coordenadas. Por tanto, las desigualdades de concentración
gobiernan la geometría del espacio de altas dimensiones. Si empieza a leer aquí,
solo necesita dos resultados de la primera mitad de la sección: la cota de cola
subexponencial (:eqref:`eq_mdl-subexponential-tail`) para las longitudes al
cuadrado y la cota de Hoeffding con intervalos desiguales
(:eqref:`eq_mdl-hoeffding-unequal`) para los productos internos.

<!--en:f7630263-->
### El cascarón delgado

<!--en:1b2538e2-->
Extraigamos un vector gaussiano estándar $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$, que tiene tantas coordenadas como una imagen de $28\times28$. Su
densidad de probabilidad alcanza el máximo en el origen. Sin embargo, de forma
sorprendente, la probabilidad de que $\mathbf x$ caiga a una distancia menor o
igual que 14 del origen (la mitad de su longitud típica) es de aproximadamente
$10^{-110}$, la probabilidad de que la suma de 784 variables gaussianas estándar
al cuadrado sea como máximo 196. Ninguna muestra que podamos extraer en una
computadora contendrá un punto cercano a la moda. En cambio, una realización
típica tiene norma $28.0\pm0.7$.

<!--en:99ae31b5-->
La explicación es que $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ es una suma de $d$
términos independientes, cada uno con media $1$, de modo que $\|\mathbf x\|^2/d$
es solo una media muestral. Como $x_i^2$ no está acotada, la desigualdad de
Hoeffding no se aplica, pero la cota subexponencial resuelve el problema sin
dificultad.

<!--en:256dd178-->
**Proposición (concentración de la norma).** *Sea
$\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$. Para todo
$0<\varepsilon\leq 1$,*

<!--en:18b98dc0-->
**Demostración.** El argumento consta de tres pasos breves. Primero, una
comparación de series de potencias (ejercicio
:exref:`ex_mdl-concentration-generalization-chi-square-tail`) muestra que la MGF
de un cuadrado centrado, $e^{-\lambda}/\sqrt{1-2\lambda}$, satisface

<!--en:99c1f53d-->
En la terminología de la :eqref:`eq_mdl-subexponential`, $x_i^2$ es
subexponencial con $\nu=2$ y $\alpha=4$. Segundo, al aplicar la cota de cola
subexponencial de la :eqref:`eq_mdl-subexponential-tail` con $n=d$ y
$t=\varepsilon$ obtenemos

<!--en:96f5249c-->
Tercero, pasamos de la norma al cuadrado a la norma misma. Sea
$z=\|\mathbf x\|/\sqrt d\geq0$. Siempre que $|z-1|\geq\varepsilon$, también se
cumple $|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$, ya que $z+1\geq1$. Así, el suceso
correspondiente a la norma está contenido en el de la norma al cuadrado y hereda
su cota superior. $\blacksquare$

<!--en:cd78359b-->
En resumen, la probabilidad de que la longitud de un vector gaussiano estándar
se desvíe de $\sqrt d$ en una fracción fija decae exponencialmente con la
dimensión $d$. La restricción $\varepsilon\leq1$ es un artefacto de acotar la
norma *al cuadrado*, cuya cola superior más allá de $\varepsilon=1$ decae solo
exponencialmente como $e^{-d\varepsilon/8}$ (ejercicio
:exref:`ex_mdl-concentration-generalization-chi-square-tail`). La norma en sí
conserva una cola gaussiana en todas las escalas: superar $(1+\varepsilon)\sqrt d$
obliga a que la norma al cuadrado supere $(1+2\varepsilon+\varepsilon^2)d$, cuya
probabilidad es como máximo $e^{-d\min(s,s^2)/8}$ con
$s=2\varepsilon+\varepsilon^2$; como $s\geq\varepsilon^2$ y
$s^2\geq4\varepsilon^2$, esta probabilidad es como máximo
$e^{-d\varepsilon^2/8}$.

<!--en:977f9d39-->
¿Qué grosor tiene este cascarón de normas típicas? Como $\mathbb{E}[x^4]=3$,
cada coordenada al cuadrado tiene $\textrm{Var}(x^2)=3-1=2$, lo que da
$\textrm{Var}(\|\mathbf x\|^2)=2d$. Al linealizar la raíz cuadrada en torno a
$d$ obtenemos $\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$, por
lo que la desviación estándar de $\|\mathbf x\|$ es aproximadamente
$\sqrt{2d}/(2\sqrt d)=1/\sqrt2 \approx0.71$, independiente de la dimensión. De
forma notable, una distribución gaussiana estándar en $\mathbb{R}^d$ se concentra
en un cascarón delgado de radio $\sqrt d$ cuyo grosor permanece de orden uno por
grande que sea $d$.

<!--en:6576a568-->
¿Por qué se concentra toda la masa de probabilidad tan lejos de la moda? La
densidad conjunta $(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ depende de $\mathbf x$
solo a través de su radio $r=\|\mathbf x\|$, mientras que el área superficial de
una esfera de radio $r$ crece como $r^{d-1}$. Al multiplicar la densidad por el
área superficial, la distribución del radio $\|\mathbf x\|$ resulta proporcional
a $r^{d-1}e^{-r^2/2}$. Conforme crece $r$, el factor de volumen $r^{d-1}$ se
dispara mientras la densidad $e^{-r^2/2}$ se desploma; su producto alcanza el
máximo donde se anula la derivada de $(d-1)\log r-r^2/2$, es decir, en
$r=\sqrt{d-1}$. El panel (a) de la :numref:`fig_mdl-conc-shell` ilustra esta
competencia entre volumen y densidad para $d=20$.

<!--en:9152077f-->
En un punto típico de norma $\sqrt d$, la densidad puntual es $e^{-d/2}$ veces
su valor en el origen (un diminuto $10^{-170}$ cuando $d=784$), pero hay tanta
más área superficial en el radio $\sqrt d$ que prácticamente toda la masa reside
allí. El panel (b) muestra la densidad exacta de $\|\mathbf x\|$ desde $d=2$
hasta $d=512$: los picos se desplazan hacia fuera como $\sqrt d$ mientras sus
anchuras permanecen fijas cerca de $1/\sqrt2$.

<!--en:1fa91c78-->
![El cascarón delgado. (a) Para $d=20$, la densidad gaussiana $e^{-r^2/2}$ decae con el radio $r$, el volumen $r^{d-1}$ del cascarón de radio $r$ crece y su producto, la densidad de $\|\mathbf{x}\|$, alcanza el máximo en $\sqrt{d-1}$, lejos del origen donde la densidad es mayor; cada curva está escalada a un máximo de 1. (b) Densidad exacta de $\|\mathbf{x}\|$ para $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ y $d=2,8,32,128,512$. Los centros se desplazan hacia fuera como $\sqrt{d}$; las anchuras se mantienen cerca de $1/\sqrt{2}$.](../img/mdl-prob-conc-shell.svg)

<!--en:214c2c2a-->
Observemos que la cota captura el escalado exponencial en $d$, aunque no el
valor numérico exacto. Una norma inferior a 14 en $d=784$ corresponde a
$\varepsilon=\tfrac12$, para el cual la :eqref:`eq_mdl-norm-concentration` da
$2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$, frente al valor exacto de
$10^{-110}$. La constante $8$ del denominador es holgada, pero la conclusión
cualitativa, el decaimiento exponencial en $d$, da en el blanco.

<!--en:1aa17ceb-->
### Casi ortogonalidad de direcciones aleatorias

<!--en:eb86ec4c-->
En la :numref:`sec_mdl-geometry-linear-algebraic-ops` vimos que el coseno del
ángulo entre un vector unitario fijo y una dirección aleatoria en $\mathbb{R}^d$
tiene varianza $1/d$. Combinado con la desigualdad de Chebyshev, esto produjo
una cola débil de orden $1/(d\varepsilon^2)$. La concentración afina este
resultado hasta una cola exponencial, lo que a su vez permite contar cuántas
direcciones aleatorias pueden ser simultáneamente casi ortogonales.

<!--en:fb502286-->
Los vectores de signos aleatorios ofrecen el cálculo más limpio. Fijemos
cualquier vector unitario $\mathbf u$ y extraigamos signos uniformes
independientes $x_i\in\{-1,+1\}$. Cada término $u_ix_i$ del producto interno
$\langle\mathbf x,\mathbf u\rangle$ tiene media cero y pertenece a
$[-|u_i|,|u_i|]$, un intervalo de longitud $2|u_i|$. Al sustituir estos
intervalos en la cota de Hoeffding con intervalos desiguales
(:eqref:`eq_mdl-hoeffding-unequal`), el denominador se convierte en
$4\sum_i u_i^2=4$, lo que deja

<!--en:04f2e2e3-->
El producto interno de un vector de signos aleatorios con cualquier vector
unitario fijo permanece de orden uno con una cola gaussiana, porque las
contribuciones $\pm|u_i|$ se cancelan en gran medida. Mientras tanto, la norma
de $\mathbf x$ es $\sqrt d$. Al tomar $s=\varepsilon\sqrt d$ se obtiene de
inmediato
$P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$. Para
un vector gaussiano estándar $\mathbf x$ se da el mismo comportamiento: el
producto interno $\langle\mathbf x,\mathbf u\rangle$ es en sí mismo una variable
gaussiana estándar para todo vector unitario $\mathbf u$, por lo que obedece
exactamente la misma cola $2e^{-s^2/2}$, y el cascarón delgado mantiene
$\|\mathbf x\|$ a un pequeño porcentaje de $\sqrt d$.

<!--en:db8defef-->
Gracias a esta cola exponencial, podemos controlar *muchos* pares a la vez
mediante una herramienta adicional: la *cota de la unión* (en inglés, union
bound), que establece que la probabilidad de que ocurra al menos uno de varios
sucesos es como máximo la suma de sus probabilidades individuales, sean o no
independientes esos sucesos. Tomemos $m$ vectores independientes de signos
aleatorios. Forman $m(m-1)/2<m^2/2$ pares distintos, y cada par cumple
$|\cos|\geq\varepsilon$ con probabilidad como máximo $2e^{-d\varepsilon^2/2}$.
Por la cota de la unión, la probabilidad de que *algún* par supere $\varepsilon$
es como máximo $m^2e^{-d\varepsilon^2/2}$. En consecuencia, con probabilidad al
menos $1-\delta$, todos los cosenos entre pares permanecen por debajo de
$\varepsilon$ siempre que $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$. En altas
dimensiones, cabe en $\mathbb{R}^d$ un número *exponencial* de vectores casi
ortogonales.

<!--en:86b3fd8e-->
Sustituyamos $d=784$ y $\delta=0.05$. Incluso esta cota holgada garantiza unas
570 direcciones con todos los $|\cos|<0.2$ entre pares, y alrededor de $10^7$
direcciones con todos los $|\cos|<0.3$ entre pares. Además, esas son garantías
en el peor caso sobre todos los pares; un par típico tiene un valor de $|\cos|$
mucho menor, en torno a $\sqrt{2/(\pi d)}\approx0.028$, que es la media del
valor absoluto de una variable gaussiana con desviación estándar $1/\sqrt d$.

<!--en:bd75c022-->
Por supuesto, los embeddings aprendidos por una red neuronal no son vectores
aleatorios independientes, y precisamente por eso resulta útil este cálculo. En
$d=784$, una similitud coseno de $0.3$ se sitúa más de ocho desviaciones
estándar ($1/\sqrt{784}=0.036$) por encima de lo que producen direcciones
aleatorias independientes. Las direcciones aleatorias sirven así como modelo nulo
frente al cual se mide la estructura geométrica real de los embeddings
entrenados.

<!--en:09fdcf78-->
### El cascarón delgado en cifras

<!--en:d9c8a1a5-->
Como las cotas teóricas tienen constantes holgadas, midamos directamente los
valores reales. El argumento de la recta tangente predice que la desviación
estándar de $\|\mathbf x\|$ se mantiene cerca de $1/\sqrt2\approx0.71$ en toda
dimensión $d$, mientras que la aproximación gaussiana predice una media de
$|\cos|$ igual a $\sqrt{2/(\pi d)}$. A continuación, extraemos 10 000 pares de
vectores gaussianos estándar para $d=2,20,200,2000$ para poner a prueba ambas
predicciones; observemos que una fila no coincidirá.

<!--en:5b86333e-->
Como se predijo, la desviación estándar de la norma se sitúa cerca de $0.65$
para $d=2$ y se estabiliza en torno a $0.7$ a partir de ahí, incluso cuando la
propia norma sube de aproximadamente 1.3 a 45. La única fila que no coincide
con la fórmula asintótica es $d=2$, donde la media de $|\cos|$ es de unos
$0.64$: en el plano, el ángulo entre dos vectores isótropos es uniforme, lo
que da $\mathbb{E}|\cos\theta|=2/\pi$, mientras que $\sqrt{2/(\pi d)}$ es una
aproximación de altas dimensiones. A partir de $d=20$, los valores medidos (en
torno a $0.18$, $0.057$ y $0.018$) concuerdan con la fórmula con un margen de un
pequeño porcentaje.

<!--en:688000f7-->
Dos preguntas adicionales hacen aún más vívida esta geometría. Primero, ¿qué
fracción de la masa de probabilidad se encuentra dentro de un 10 % de la norma
típica, en el cascarón $(1\pm0.1)\sqrt d$? Segundo, ¿siguen las distancias
euclidianas separando los puntos cercanos de los lejanos? Para medir esta
separación, calculamos el *contraste* de un punto de consulta,
$(d_{\max}-d_{\min})/d_{\min}$, a partir de sus distancias a 200 puntos
aleatorios, e informamos de la mediana del contraste sobre 100 consultas.

<!--en:951b702a-->
En $d=2$, el cascarón del 10 % captura solo alrededor del 15 % de la masa; en
$d=20$ captura aproximadamente el 47 %, y en $d=200$, cerca del 95 %. Ese 95 %
coincide con nuestra estimación de la recta tangente: en $d=200$, el cociente
$\|\mathbf x\|/\sqrt d$ tiene desviación estándar $1/\sqrt{2d}=0.05$, de modo
que $\pm0.1$ abarca dos desviaciones estándar a cada lado de la media. En
$d=2000$, las 10 000 realizaciones caen dentro del cascarón. Mientras tanto, la
mediana del contraste de distancias se desploma desde alrededor de 30 en $d=2$
(con fluctuaciones entre unos 25 y 40 de una ejecución a otra) hasta cerca de
1.2, 0.27 y, por último, 0.08. En $d=2000$, para una consulta típica, el más
lejano de 200 puntos aleatorios está menos de un 10 % más lejos que el más
cercano.

<!--en:01e0df53-->
### Consecuencias para el aprendizaje profundo

<!--en:a56aa009-->
Tres prácticas habituales del aprendizaje profundo se apoyan directamente en
esta geometría de altas dimensiones.

<!--en:abe06a5f-->
**Inicialización.** La inicialización de LeCun :cite:`LeCun.Bottou.Orr.ea.1998`
muestrea de forma independiente los elementos de una matriz de pesos de
$d\times d$ con varianza $1/d$, y la inicialización de He
:cite:`He.Zhang.Ren.ea.2015` usa varianza $2/d$ para redes ReLU
(:numref:`sec_numerical_stability`). La deducción clásica de estas escalas
trabaja en esperanza sobre todas las realizaciones aleatorias de los pesos: con
la escala de LeCun, cada preactivación $\langle\mathbf w,\mathbf x\rangle$ tiene
varianza $\|\mathbf x\|^2/d$, que la concentración de la norma mantiene cerca de
$1$ para entradas con coordenadas de varianza unitaria. En la práctica, sin
embargo, inicializamos y entrenamos una *sola* red, no un promedio sobre
infinitas redes. La concentración indica cuándo esa esperanza describe de verdad
nuestra única realización.

<!--en:02bebd24-->
Para una sola capa ReLU de anchura $d$ con inicialización de He, el cociente
$\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ entre las normas al cuadrado de
las activaciones tiene media $1$ y varianza $5/d$ (ejercicio
:exref:`ex_mdl-concentration-generalization-depth-norms`), por lo que una capa
perturba la norma al cuadrado en aproximadamente $\sqrt{5/d}$, es decir,
alrededor de un 10 % para $d=512$. A lo largo de $K$ capas, estas fluctuaciones
multiplicativas se suman en escala logarítmica, de modo que
$\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ adquiere una varianza cercana a
$5K/d$. Por tanto, la heurística de la varianza esperada solo describe una red
típica mientras $K\ll d$. Con $K=50$ y $d=512$, la varianza logarítmica alcanza
cerca de $0.5$, lo que significa que la norma al cuadrado de una red
inicializada típica ya se desvía en un factor de dos en cualquiera de los dos
sentidos.

<!--en:a0a3b17d-->
**Distancias y vecinos más cercanos.** Para dos realizaciones gaussianas
estándar independientes, la diferencia cumple
$\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$, por lo que la
concentración de la norma se aplica directamente a $(\mathbf x-\mathbf y)/\sqrt2$:
cada distancia entre pares cae en $(1\pm\varepsilon)\sqrt{2d}$ salvo con
probabilidad $2e^{-d\varepsilon^2/8}$. Al aplicar la misma cota de la unión que
usamos para las direcciones, *todas* las distancias entre pares de $n$ puntos
quedan dentro de esa banda estrecha de forma simultánea en cuanto
$d\geq(8/\varepsilon^2)\log(n^2/\delta)$, un umbral que solo crece
logarítmicamente con $n$. Cuando todas las distancias son casi iguales, los
vecinos más cercanos y los más lejanos solo difieren en un pequeño margen
relativo, tal como mostró nuestro experimento de contraste. Los embeddings
aprendidos sobre datos reales conservan un contraste de distancias apreciable
únicamente porque los datos reales se sitúan cerca de una estructura de
dimensión mucho menor. Por otro lado, este mismo cálculo proporciona una
herramienta poderosa: una proyección aleatoria a $k$ dimensiones preserva todas
las distancias entre pares de $n$ puntos en cuanto $k$ es de orden $\log n$, con
independencia de la dimensión del espacio ambiente (ejercicio
:exref:`ex_mdl-concentration-generalization-johnson-lindenstrauss`).

<!--en:95b9cd1a-->
**Códigos latentes.** Un decodificador generativo entrenado con códigos latentes
$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ ve casi exclusivamente entradas
cuya norma está cerca de $\sqrt d$. Tanto la media de la distribución a priori
(norma $0$) como el punto medio de la cuerda recta que une dos códigos
independientes (norma cercana a $\sqrt{d/2}$) quedan muy dentro del interior
vacío donde el decodificador nunca se entrenó. Por esta razón, en la práctica se
suele interpolar entre códigos latentes a lo largo de un arco esférico en lugar
de una línea recta, como ilustra la :numref:`fig_mdl-conc-slerp-vs-lerp`
(ejercicio :exref:`ex_mdl-concentration-generalization-latent-interpolation`).

<!--en:1812a590-->
![Dos formas de interpolar entre códigos latentes $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$. (a) Ambos códigos se encuentran en el cascarón delgado de radio $\sqrt d$ (sombreado) y son casi ortogonales. La cuerda recta (lerp) atraviesa el interior y su punto medio tiene norma cercana a $\sqrt{d/2}$; el arco esférico (slerp) permanece en el cascarón. (b) La norma a lo largo de cada camino, dividida por $\sqrt d$, para un par aleatorio en $d=512$.](../img/mdl-prob-conc-slerp-vs-lerp.svg)

<!--en:e1c7a56c-->
Queda una limitación fundamental. Todas las cotas de esta sección protegen una
única cantidad fijada *antes* de extraer los datos. Un algoritmo de aprendizaje,
en cambio, inspecciona los datos y elige el mejor modelo entre muchos candidatos
*a posteriori*, y la mejor de muchas monedas equilibradas siempre parecerá
sesgada. En la :numref:`sec_mdl-generalization-bounds` mostramos cómo extender
las desigualdades de concentración para tener en cuenta esa selección.

<!--en:30ac03ff-->
## Resumen

<!--en:3b512fe2-->
¿Cuánto puede alejarse de su esperanza la media de $n$ términos independientes
con un tamaño muestral finito $n$? La desigualdad de Chebyshev ofrece una
probabilidad de cola que decae solo como $1/n$, demasiado despacio cuando
necesitamos una garantía que casi nunca falle. El método de Chernoff aplica la
desigualdad de Markov a $e^{\lambda X}$, lo que convierte la función generadora
de momentos de una suma de términos independientes en un producto, y después
optimiza respecto a $\lambda$. Combinado con el lema de Hoeffding, produce la
cola exponencial $2e^{-2nt^2}$ para pérdidas en $[0,1]$ y un intervalo de
confianza de muestra finita de semianchura $\sqrt{\log(2/\delta)/(2n)}$; la
desigualdad de Bernstein estrecha notablemente este intervalo siempre que la
varianza sea pequeña en comparación con la amplitud del intervalo. Aplicadas a
las $d$ coordenadas de un vector aleatorio, las mismas ideas muestran que una
gaussiana estándar se concentra en un cascarón delgado de radio $\sqrt d$ y
grosor cercano a $1/\sqrt2$, y que existe un número exponencial de direcciones
aleatorias casi ortogonales dos a dos. En conjunto, estos resultados muestran
cómo dimensionar conjuntos de prueba, cuándo resultan válidas las heurísticas de
inicialización para una única red entrenada y cómo interpretar similitudes
coseno y distancias en embeddings de alta dimensión.

<!--en:2294243a-->
## Ejercicios

<!--en:227e3d82-->
1. **Signos aleatorios subgaussianos.** Un signo aleatorio $\xi$ toma los
   valores $-1$ y $+1$ con probabilidad $\tfrac12$ cada uno, de modo que
   $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$.
    1. Concluya mediante el método de Chernoff (:eqref:`eq_mdl-chernoff`) que la
       media $\bar\xi$ de $n$ signos aleatorios independientes satisface
       $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$.
    1. El lema de Hoeffding (:eqref:`eq_mdl-hoeffding-lemma`) con $[a,b]=[-1,1]$
       también proporciona un proxy de varianza para $\xi$. Compárelo con la
       cota $\cosh\lambda\leq e^{\lambda^2/2}$. Desarrolle
       $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ alrededor de
       $\lambda=0$ y explique por qué ninguna constante menor que $\tfrac18$
       puede sustituir a $\tfrac18$ en la :eqref:`eq_mdl-hoeffding-lemma` para
       todas las variables acotadas.
   :exlabel:`ex_mdl-concentration-generalization-random-signs`

<!--en:125e54b9-->
1. **Interpolación latente.** Un modelo generativo decodifica códigos latentes
   $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ con $d=512$. Sean
   $\mathbf z_1,\mathbf z_2$ dos códigos independientes y
   $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ para
   $\gamma\in[0,1]$ su interpolación lineal.
    1. Halle la distribución de $\mathbf z(\gamma)$ y el valor aproximado de
       $\|\mathbf z(\gamma)\|$. ¿Para qué $\gamma$ es mínima la norma?
    1. Use la :eqref:`eq_mdl-norm-concentration` para acotar la probabilidad de
       que el punto medio $\mathbf z(\tfrac12)$ tenga norma al menos
       $0.9\sqrt d$, es decir, alcance el cascarón $(1\pm 0.1)\sqrt d$ donde se
       sitúan los códigos típicos. Luego calcule la probabilidad exacta, que es
       $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ para una variable chi-cuadrado
       con 512 grados de libertad (`scipy.stats.chi2.sf`). ¿En cuántos órdenes
       de magnitud resulta holgada la cota?
    1. La interpolación esférica :cite:`White.2016` sustituye la cuerda por el
       arco

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       donde $\theta$ es el ángulo entre $\mathbf z_1$ y $\mathbf z_2$. Demuestre
       que $\|\tilde{\mathbf z}(\gamma)\|=r$ para todo $\gamma$ cuando
       $\|\mathbf z_1\|=\|\mathbf z_2\|=r$. ¿Qué valor toma $\theta$
       aproximadamente para $d=512$ y por qué?
   :exlabel:`ex_mdl-concentration-generalization-latent-interpolation`

<!--en:bc8f83f3-->
1. [code] **Cota de Chernoff para monedas.** ● Sea $\hat p$ la proporción de
   caras en $n$ lanzamientos independientes de una moneda con sesgo $p$, y sea
   $a>p$.
    1. Aplique el método de Chernoff (:eqref:`eq_mdl-chernoff`) a $n\hat p$,
       cuya función generadora de momentos es $(1-p+pe^\lambda)^n$. Optimice
       respecto a $\lambda$ y demuestre que
       $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$, donde
       $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$.
    1. Demuestre que $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ mediante la segunda
       derivada respecto a $a$, de modo que la cota de (a) nunca es más débil
       que un lado de la cota de Hoeffding. Evalúe ambos exponentes para
       $p=\tfrac12$ y $a=0.6$.
    1. Añada la cota bilateral $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ como una
       columna en la tabla de la :numref:`subsec_mdl-tail-bounds-numerical` para
       $n\in\{10,100,1000,5000\}$. El cociente entre la cola exacta y esta cota
       sigue disminuyendo con $n$. ¿Cómo escala con $n$ y qué indica ese
       escalado sobre el factor que pierde el método de Chernoff?
   :exlabel:`ex_mdl-concentration-generalization-chernoff-coins`

<!--en:4a53418c-->
1. **Cola chi-cuadrado.** ● La demostración de la
   :eqref:`eq_mdl-norm-concentration` se apoya en la cota de la
   :eqref:`eq_mdl-chi2-mgf` para $x^2-1$ con $x\sim\mathcal N(0,1)$, enunciada
   sin deducción.
    1. Demuestre que
       $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$ para
       $\lambda<\tfrac12$ al completar el cuadrado en la integral gaussiana.
    1. Desarrolle $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ en serie de potencias de
       $2\lambda$ y demuestre la :eqref:`eq_mdl-chi2-mgf`. La serie comienza en
       el término cuadrático.
    1. La demostración de la :eqref:`eq_mdl-norm-concentration` toma
       $\lambda=\varepsilon/4$, lo que solo es admisible para $\varepsilon\leq 1$.
       Para $\varepsilon>1$, fije $\lambda=\tfrac14$ y acote
       $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$. ¿Decae el resultado como
       $e^{-c\varepsilon^2}$ o como $e^{-c\varepsilon}$ en $\varepsilon$, y a
       qué régimen de la :eqref:`eq_mdl-subexponential-tail` pertenece?
   :exlabel:`ex_mdl-concentration-generalization-chi-square-tail`

<!--en:38ab07cc-->
1. [code] **Normas de las activaciones con la profundidad.** ● Considere una red
   ReLU de anchura $d$ y profundidad $K$ sin sesgos,
   $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$, cuyos pesos son
   realizaciones aleatorias independientes de $\mathcal N(0,2/d)$
   (inicialización de He, :numref:`sec_numerical_stability`). Sea
   $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$. :citet:`Hanin.Nica.2020`
   analizaron cómo fluctúan estas normas con la profundidad y la anchura.
    1. Demuestre que, dado $\mathbf h_{k-1}\ne\mathbf 0$, el cociente $\rho_k$
       se distribuye como $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ con
       $g_j\sim\mathcal N(0,1)$ independientes, sea cual sea la dirección de
       $\mathbf h_{k-1}$. Concluya que $\mathbb{E}[\rho_k]=1$ y
       $\textrm{Var}(\rho_k)=5/d$ a partir de $\mathbb{E}[g^2]=1$ y
       $\mathbb{E}[g^4]=3$.
    1. Escriba $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ como una suma de $K$
       términos independientes ($\rho_k=0$ tiene probabilidad $2^{-d}$ por capa;
       ignórelo). Desarrolle $\log\rho$ hasta segundo orden alrededor de $1$ y
       prediga la media y la varianza de esta suma en función de $K/d$.
    1. Simule $1{,}000$ redes para cada anchura $d\in\{32,128\}$ y profundidad
       $K\in\{1,10,50\}$, cada una con una nueva entrada gaussiana estándar.
       Compare la media y la varianza de
       $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ con (b) e indique la media y
       la mediana del propio cociente $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$. El
       cálculo de varianza de la :numref:`sec_numerical_stability` da
       $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ en toda profundidad.
       Repita varias veces la ejecución con $K=50$ y $d=32$. ¿Por qué se
       dispersa tanto alrededor de $1$ la media muestral sobre $1{,}000$ redes?
       ¿Por qué la esperanza no describe en ese caso una red típica?
   :exlabel:`ex_mdl-concentration-generalization-depth-norms`

<!--en:2c6ee064-->
1. [code] **Las proyecciones aleatorias conservan las distancias.** ● Sea
   $\mathbf A\in\mathbb{R}^{k\times d}$ una matriz con elementos independientes
   de distribución $\mathcal N(0,1/k)$.
    1. Demuestre que, para un $\mathbf v\neq\mathbf 0$ fijo, el cociente
       $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ tiene la distribución de
       $\|\mathbf g\|^2/k$ con $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$,
       de modo que, por la :eqref:`eq_mdl-norm-concentration`,
       $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$. Pista: rote de forma que $\mathbf v$ quede sobre
       el primer eje.
    1. Para $n$ puntos, aplique (a) a las $n(n-1)/2$ diferencias junto con una
       cota de la unión. Demuestre que todas las distancias por pares se
       conservan dentro de un factor $1\pm\varepsilon$ con probabilidad al menos
       $1-\delta$ en cuanto $k\geq(8/\varepsilon^2)\log(n^2/\delta)$, una cota
       que no depende de $d$. Este es el lema de Johnson-Lindenstrauss. Evalúelo
       para $n=1{,}000$, $\varepsilon=0.3$ y $\delta=0.05$.
    1. Verifíquelo con $1{,}000$ puntos gaussianos estándar en $d=2{,}000$.
       Proyecte a $k\in\{50,200,800\}$ e indique la mayor distorsión
       $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$
       sobre todos los pares, junto con la fluctuación típica $1/\sqrt{2k}$.
       Calcule las distancias por pares a partir de la matriz de Gram,
       $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$, y no mediante broadcasting de un array de
       $1{,}000\times1{,}000\times2{,}000$. Explique el cociente entre ambos
       valores a partir del número de pares. Ya con $k=200$ la mayor distorsión
       queda por debajo de $\varepsilon=0.3$, mientras que (b) exigía un $k$
       mucho mayor. ¿Qué parte de la cota resulta holgada: la constante 8 o
       $\log n$?
   :exlabel:`ex_mdl-concentration-generalization-johnson-lindenstrauss`

<!--en:75b62b2d-->
1. **Desigualdad de Bernstein.** ● Sea $X$ una variable centrada con $|X|\leq M$
   y $\textrm{Var}(X)=\sigma^2$.
    1. Demuestre que $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ para $k\geq2$ y, por
       tanto, que
       $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$
       para $\lambda>0$.
    1. Demuestre que $e^u-1-u\leq u^2/(2(1-u/3))$ para $0\leq u<3$ al comparar
       $u^k/k!$ con $(u^2/2)(u/3)^{k-2}$, es decir, mediante
       $k!\geq2\cdot3^{k-2}$. Concluya con $1+y\leq e^y$ que
       $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$
       para $0<\lambda<3/M$.
    1. Aplique el método de Chernoff a la media de $n$ variables de este tipo
       con $\lambda=t/c$, donde $c=\sigma^2+Mt/3$. Compruebe que $\lambda<3/M$ y
       que $1-\lambda M/3=\sigma^2/c$, y concluya que el exponente es
       exactamente $-nt^2/(2c)$, lo que demuestra la :eqref:`eq_mdl-bernstein`.
    1. Demuestre que (b) hace que $X$ sea subexponencial en el sentido de la
       :eqref:`eq_mdl-subexponential` con $\nu^2=2\sigma^2$ y $\alpha=2M/3$.
    1. Con $n=10{,}000$ y $\delta=0.05$, demuestre que la cota de Bernstein es
       más débil que la de Hoeffding para la varianza del peor caso
       $\sigma^2=\tfrac14$ de un resultado 0/1. ¿Por debajo de qué varianza
       resulta mejor y a qué tasas de error corresponde?
   :exlabel:`ex_mdl-concentration-generalization-bernstein`

<!--en:f64ec8df-->
[Discusiones](https://d2l.discourse.group/t/36834)

<!--en:7d99d695-->
Desigualdades de concentración y medida en alta dimensión<br>**Método de Chernoff · cotas de Hoeffding y Bernstein · colas subgaussianas y subexponenciales · cascarón gaussiano delgado · casi ortogonalidad**

<!--en:06612cd9-->
::: {.slide title="830 errores en 10 000 imágenes: ¿es fiable el promedio?"}

<!--en:25d9aa8a-->
[Motivación y problema central]{.kicker}

<!--en:dab830e9-->
- **CLT asintótico ($\pm 0.54\%$ al $95\%$):** Estrecho, pero exacto solo cuando $n \to \infty$ y dependiente de $\hat{\sigma}$ por sustitución.

<!--en:c93660e1-->
- **Cola polinomial de Chebyshev ($\sigma^2 / nt^2 \le \delta$):** Da $\pm 2.24\%$ con $\delta = 0.05$ y explota a un inútil **$\pm 500\%$** con $\delta = 10^{-6}$.

<!--en:ee74bb73-->
- **Concentración exponencial (Hoeffding y Bernstein):** Certifica **$\pm 1.36\%$** con $\delta = 0.05$ y **$\pm 2.69\%$** con $\delta = 10^{-6}$ (ajustado por Bernstein sensible a la varianza a **$\pm 0.79\%$** y **$\pm 1.66\%$**).

<!--en:043e3df1-->
::: {.slide title="Por qué se queda corta la cola polinomial de Chebyshev"}

<!--en:ef71b7c8-->
[Decaimiento polinomial frente a exponencial]{.kicker}

<!--en:4d7da2fb-->
Al aplicar la desigualdad de Markov a la desviación al cuadrado $(\bar{X} - \mu)^2$ se obtiene la desigualdad de Chebyshev $P(\lvert\bar{X} - \mu\rvert \ge t) \le \frac{\sigma^2}{nt^2}$, que decae solo como $1/n$. Comparar $25/n$ de Chebyshev con la cola binomial exacta $P(\lvert\hat{p} - 0.5\rvert \ge 0.1)$ en $n$ lanzamientos de una moneda equilibrada revela la brecha:

<!--en:c56bfa83-->
- **Ocho órdenes de magnitud de holgura en $n = 1{,}000$:** La cola exacta es $2.7 \times 10^{-10}$ mientras que Chebyshev permite $2.5 \times 10^{-2}$; en $n = 5{,}000$, la brecha alcanza $42$ órdenes de magnitud.

<!--en:0c067d13-->
- **Por qué dos momentos no bastan:** Chebyshev es ajustada para distribuciones discretas de tres puntos; superar $1/n$ requiere aprovechar *todos* los momentos superiores a la vez mediante la función generadora de momentos.

<!--en:d4f3ac01-->
::: {.slide title="El método de Chernoff: mayorantes exponenciales"}

<!--en:4493de6f-->
[Aprovechar todos los momentos a la vez]{.kicker}

<!--en:dc12ae90-->
- **Mayoración de la indicadora escalón:** Toda función no negativa $g(x) \ge \mathbf{1}\{x \ge t\}$ cumple $P(X \ge t) \le \mathbb{E}[g(X)]$. Markov usa $x/t$, Chebyshev usa $(x/t)^2$ y Chernoff usa $e^{\lambda(x-t)}$ para $\lambda > 0$:
  $$P(X \ge t) = P\bigl(e^{\lambda X} \ge e^{\lambda t}\bigr) \le \inf_{\lambda > 0}\, e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr]$$

<!--en:9de8a3fa-->
- **Las sumas independientes se factorizan en productos:** Para $X_1, \dots, X_n$ independientes con $S = \sum_{i=1}^n X_i$, $\mathbb{E}[e^{\lambda S}] = \prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$, lo que convierte el exponente en una suma de $n$ términos.

<!--en:342228b7-->
::: {.slide title="Deducción completa: cola exponencial de la moneda equilibrada"}

<!--en:b20cf19b-->
[Chernoff sobre lanzamientos centrados]{.kicker}

<!--en:7d72fb04-->
- **1. Cota de la MGF de un lanzamiento:** Para $Z_i \in \{-\frac{1}{2}, +\frac{1}{2}\}$, $\mathbb{E}[e^{\lambda Z_i}] = \cosh(\lambda/2) \le e^{\lambda^2/8}$ porque $(2k)! \ge 2^k k!$.

<!--en:8ec68eeb-->
- **2. Factorizar y optimizar:** Chernoff sobre $\sum_{i=1}^n Z_i \ge nt$ da $\exp(-\lambda nt + n\lambda^2/8)$, cuyo mínimo en el vértice $\lambda^* = 4t$ produce $e^{-2nt^2}$.

<!--en:6eb220c6-->
::: {.slide title="Lema de Hoeffding para variables acotadas generales"}

<!--en:fa12bedd-->
[Acotación de la función generadora de cumulantes]{.kicker}

<!--en:5b9d4717-->
- **Varianza máxima en $[a, b]$:** Toda distribución en $[a, b]$ cumple $\operatorname{Var}(Y) \le (b-a)^2/4$.

<!--en:0b1ddfec-->
- **Cota de curvatura bajo inclinación:** La log-MGF $\psi(\lambda) = \log \mathbb{E}[e^{\lambda X}]$ cumple $\psi(0) = \psi'(0) = 0$ y tiene segunda derivada $\psi''(\lambda) = \operatorname{Var}_{q_\lambda}(X) \le (b-a)^2/4$, por lo que el teorema de Taylor da $\psi(\lambda) \le \lambda^2(b-a)^2/8$.

<!--en:e9f994a0-->
::: {.slide title="Desigualdad de Hoeffding para sumas independientes acotadas"}

<!--en:d72cf239-->
[Garantía de cola para muestras finitas]{.kicker}

<!--en:1fa03902-->
Aplicar el método de Chernoff con el lema de Hoeffding a variables aleatorias independientes $X_1, \dots, X_n \in [a, b]$ y minimizar $-\lambda nt + \frac{n\lambda^2(b-a)^2}{8}$ en $\lambda^* = \frac{4t}{(b-a)^2}$ establece la **desigualdad de Hoeffding**:

<!--en:dc57133f-->
- **Sin supuestos distribucionales más allá de acotación e independencia:** Vale para todo tamaño muestral finito $n$ sin conocer la varianza real ni invocar el teorema del límite central.

<!--en:b67b4fff-->
- **Extensión a intervalos desiguales:** Cuando variables independientes centradas cumplen $Y_i \in [a_i, b_i]$, el producto de las cotas individuales de la MGF sustituye $n(b-a)^2$ por $\sum_{i=1}^n (b_i - a_i)^2$:
  $$P\Biggl(\Biggl\lvert\sum_{i=1}^n Y_i\Biggr\rvert \ge s\Biggr) \le 2\exp\!\left(-\frac{2s^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

<!--en:6a149c06-->
::: {.slide title="Dimensionamiento del conjunto de prueba con Hoeffding"}

<!--en:a4984420-->
[Complejidad muestral de la evaluación]{.kicker}

<!--en:d3343867-->
Igualar la probabilidad de fallo $2\exp\bigl(-\frac{2nt^2}{(b-a)^2}\bigr) = \delta$ y despejar la semianchura $t$ o el tamaño muestral $n$ proporciona una garantía estricta de muestra finita con probabilidad al menos $1 - \delta$:

<!--en:e3f67938-->
- **Dimensionamiento del conjunto de prueba de referencia ($[a,b] = [0,1]$):** Certificar una tasa de error con margen $t = \pm 0.01$ ($1\%$) al $95\%$ de confianza ($\delta = 0.05$) exige $n = \frac{\log 40}{2 \cdot 10^{-4}} = 18{,}445$ ejemplos de prueba (aprox. el doble de los $9{,}604$ del cálculo gaussiano asintótico).

<!--en:8f711513-->
- **Costo logarítmico de la confianza extrema:** Elevar la fiabilidad de $\delta = 0.05$ a $\delta = 10^{-6}$ aumenta $\log(2/\delta)$ en menos de $4\times$ ($n = 72{,}544$ ejemplos), mientras que la escala $1/\delta$ de Chebyshev exigiría $2.5 \times 10^9$ ejemplos.

<!--en:75c18040-->
::: {.slide title="Carrera de colas en código: binomial exacta frente a Hoeffding"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:c461ed69-->
- **Decaimiento exponencial paralelo:** En un eje logarítmico, la cota de Hoeffding $2e^{-2nt^2}$ y la cola binomial exacta trazan rectas casi paralelas.

<!--en:2fc78b09-->
- **Tasa de decaimiento por lanzamiento:** Hoeffding baja $2t^2 = 0.0200$ nats por lanzamiento, a menos de un $1\%$ de la tasa KL exacta de Cramér-Chernoff $D_{\mathrm{KL}}(0.6 \,\|\, 0.5) = 0.0201$ nats por lanzamiento.

<!--en:7a92d8e3-->
- **Régimen de $n$ pequeño ($n \le 13$):** Con $9$ caras en $13$ lanzamientos ($t = 2.5/13$), Hoeffding da $0.77$ y la cola exacta es $0.27$: ninguna desigualdad puede fabricar indicios a partir de $13$ lanzamientos.

<!--en:dae5ad76-->
::: {.slide title="Variables aleatorias subgaussianas y proxies de varianza"}

<!--en:0478e0c1-->
[Generalización más allá del soporte acotado]{.kicker}

<!--en:ca128365-->
La demostración de Hoeffding solo exigió que la MGF centrada estuviera acotada por una MGF gaussiana. Una variable aleatoria $X$ es **subgaussiana** con *proxy de varianza* $\sigma^2$ si:

<!--en:c631f2bb-->
- **Familias subgaussianas canónicas:** (1) $\mathcal{N}(\mu, \sigma^2)$ tiene proxy $\sigma^2$ con igualdad; (2) toda variable acotada $X \in [a,b]$ tiene proxy $\sigma^2 = (b-a)^2/4$ por el lema de Hoeffding; (3) un signo de Rademacher $\xi \in \{-1, +1\}$ tiene proxy $\sigma^2 = 1$.

<!--en:26d0b8e1-->
- **Conservación al promediar:** Si $X_1, \dots, X_n$ son independientes y $\sigma^2$-subgaussianas, entonces $\bar{X}$ es $(\sigma^2/n)$-subgaussiana y cumple $P(\lvert\bar{X} - \mathbb{E}[\bar{X}]\rvert \ge t) \le 2e^{-nt^2/(2\sigma^2)}$.

<!--en:af786b82-->
- **Por qué $\sigma^2$ es un proxy:** Desarrollar ambos miembros hasta $O(\lambda^2)$ muestra que $\operatorname{Var}(X) \le \sigma^2$; para una pérdida $0/1$ con $2\%$ de error, $\operatorname{Var}(X) = 0.0196$ es $12.7\times$ menor que el proxy de peor caso $1/4$ de Hoeffding.

<!--en:0aab8484-->
::: {.slide title="Por qué los cuadrados de gaussianas solo son subexponenciales"}

<!--en:0142611c-->
[Cotas de la MGF con dos regímenes]{.kicker}

<!--en:19a017c3-->
- **Polo de la MGF en $\lambda = 1/2$:** Para $x_i \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = e^{-\lambda}/\sqrt{1 - 2\lambda}$ diverge en $\lambda \ge 1/2$, por lo que queda acotada por $e^{\lambda^2\nu^2/2}$ solo en $|\lambda| \le 1/\alpha$.

<!--en:37ac7479-->
- **Dos regímenes de cola:** Cola gaussiana sin restricciones $e^{-nt^2/(2\nu^2)}$ para $t \le \nu^2/\alpha$ pequeño; cola exponencial con recorte en la frontera $e^{-nt/(2\alpha)}$ para $t > \nu^2/\alpha$ grande.

<!--en:297be539-->
::: {.slide title="Desigualdad de Bernstein: aprovechar la varianza pequeña"}

<!--en:3e831985-->
[Concentración sensible a la varianza]{.kicker}

<!--en:b1253bc2-->
Cuando variables acotadas $\lvert X_i - \mathbb{E}[X_i]\rvert \le M$ tienen además varianza pequeña $\operatorname{Var}(X_i) \le \sigma^2 \ll M^2$, la **desigualdad de Bernstein** incorpora ambos momentos y enlaza los regímenes subgaussiano y subexponencial:

<!--en:f1a42811-->
- **Acercamiento al CLT:** Con una tasa de error del $2\%$ en $n = 10{,}000$ imágenes, resolver la ecuación de punto fijo con la varianza real de peor caso $(\hat{p}+t)(1-\hat{p}-t)$ da una semianchura estrictamente garantizada de **$\pm 0.43\%$**, más de $3\times$ más estrecha que el $\pm 1.36\%$ de Hoeffding.

<!--en:41b499c0-->
::: {.slide title="Paradoja en alta dimensión: la moda vacía de una gaussiana"}

<!--en:8f65deb7-->
[Concentración de medida en R^d]{.kicker}

<!--en:1ecc0192-->
- **¿Dónde vive $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{784})$?** Aunque la densidad $(2\pi)^{-d/2}e^{-\|\mathbf{x}\|^2/2}$ alcanza su máximo en el origen $\mathbf{0}$, la probabilidad de caer a distancia menor que $14$ del origen es $\approx 10^{-110}$.

<!--en:28b6c3fe-->
- **Densidad frente a volumen esférico:** Integrar sobre cascarones esféricos de radio $r = \|\mathbf{x}\|$ multiplica la densidad decreciente $e^{-r^2/2}$ por el área superficial creciente $\propto r^{d-1}$:
  $$p(r) \propto r^{d-1}e^{-r^2/2}$$

<!--en:6e4a417a-->
- **El cascarón delgado:** La densidad radial alcanza su máximo en $r_{\mathrm{mode}} = \sqrt{d - 1} \approx \sqrt{d}$. En $d = 784$, casi toda la masa de probabilidad se sitúa en un cascarón delgado de radio $\sqrt{784} = 28.0 \pm 0.7$.

<!--en:a6f048e8-->
::: {.slide title="Teorema: concentración de la norma euclidiana"}

<!--en:6fd8061f-->
[La cota del cascarón delgado]{.kicker}

<!--en:36ddef04-->
Considerar $\frac{1}{d}\|\mathbf{x}\|^2 = \frac{1}{d}\sum_{i=1}^d x_i^2$ como un promedio muestral de $d$ cuadrados de gaussianas independientes convierte la geometría en alta dimensión en una desigualdad de concentración:

<!--en:5f353713-->
1. **Coordenadas subexponenciales:** El desarrollo en serie de potencias muestra que $\mathbb{E}[e^{\lambda(x_i^2 - 1)}] = \frac{e^{-\lambda}}{\sqrt{1-2\lambda}} \le e^{2\lambda^2}$ para $\lvert\lambda\rvert \le \frac{1}{4}$, por lo que cada $x_i^2$ es $(\nu = 2, \alpha = 4)$-subexponencial.

<!--en:088875f2-->
2. **Concentración de la norma al cuadrado:** Aplicar la cota de cola subexponencial con $n = d$ y $t = \varepsilon \le 1$ da $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|^2}{d} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2\exp\bigl(-\frac{d}{2}\min(\frac{\varepsilon^2}{4}, \frac{\varepsilon}{4})\bigr) = 2e^{-d\varepsilon^2/8}$.

<!--en:fce6c448-->
3. **De la norma al cuadrado a la norma:** Al escribir $z = \|\mathbf{x}\|/\sqrt{d} \ge 0$, siempre que $\lvert z - 1\rvert \ge \varepsilon$ se cumple $\lvert z^2 - 1\rvert = \lvert z - 1\rvert(z + 1) \ge \varepsilon$, pues $z + 1 \ge 1$.

<!--en:1a7c2330-->
::: {.slide title="Grosor constante del cascarón en todas las dimensiones"}

<!--en:4c33ac31-->
[Anchura O(1) en radio sqrt(d)]{.kicker}

<!--en:adabf65b-->
¿Qué grosor tiene el cascarón alrededor del radio $\sqrt{d}$? Como $\mathbb{E}[x_i^4] = 3$, cada coordenada al cuadrado tiene varianza $\operatorname{Var}(x_i^2) = 3 - 1 = 2$, por lo que $\operatorname{Var}(\|\mathbf{x}\|^2) = 2d$. Al linealizar la raíz cuadrada en torno a $d$ se ve que el grosor del cascarón es independiente de la dimensión:

<!--en:2e9293c4-->
::: {.slide title="Casi ortogonalidad de vectores aleatorios en altas dimensiones"}

<!--en:9c71e6d5-->
[Ángulos en altas dimensiones]{.kicker}

<!--en:d40c5224-->
- **Hoeffding de intervalos desiguales:** Para un vector unitario $\mathbf{u}$ y signos aleatorios $\mathbf{x} \in \{\pm 1\}^d$, $Y_i = u_i x_i \in [-|u_i|, |u_i|]$ cumple $\sum (2|u_i|)^2 = 4$, lo que mantiene $\langle\mathbf{x}, \mathbf{u}\rangle = O(1)$ mientras $\|\mathbf{x}\| = \sqrt{d}$.

<!--en:14e713ce-->
- **Nivel de referencia para embeddings ($d = 784$):** Los vectores aleatorios tienen $\mathrm{sd}(\cos) = 1/\sqrt{784} = 0.036$ ($90^\circ \pm 2.1^\circ$), por lo que $\cos = 0.30$ es una señal de $>8\sigma$.

<!--en:3a081a62-->
::: {.slide title="Empaquetado exponencial de vectores cuasiortogonales"}

<!--en:080ca3c6-->
[La cota de la unión en R^d]{.kicker}

<!--en:6122c253-->
- **Capacidad ortogonal estricta frente a cuasiortogonal:** La ortogonalidad estricta ($\cos = 0$) admite como máximo $m = d$ vectores en $\mathbb{R}^d$.

<!--en:0be357c1-->
- **Espacio exponencial en $\mathbb{R}^{784}$:** Al permitir $|\cos| < \varepsilon$ caben $m \approx 570$ vectores con $\varepsilon = 0.2$ y **$m \approx 10^7$ vectores** con $\varepsilon = 0.3$ ($\delta = 0.05$).

<!--en:0a1541d6-->
::: {.slide title="Colapso del contraste de distancias euclidianas entre pares"}

<!--en:c7cd27e8-->
[Maldición de la dimensionalidad en vecinos más cercanos]{.kicker}

<!--en:0e182179-->
Para dos vectores gaussianos independientes $\mathbf{x}, \mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, su diferencia sigue $\mathbf{x} - \mathbf{y} \sim \mathcal{N}(\mathbf{0}, 2\mathbf{I}_d)$, por lo que $\|\mathbf{x} - \mathbf{y}\| / \sqrt{2d}$ se concentra en torno a $1$ con cola $2e^{-d\varepsilon^2/8}$:

<!--en:23e97b6c-->
- **Todos los puntos aleatorios se vuelven equidistantes:** Por una cota de la unión sobre $\binom{n}{2}$ pares, todas las distancias entre pares de $n$ puntos aleatorios quedan dentro de $(1 \pm \varepsilon)\sqrt{2d}$ en cuanto $d \ge \frac{8}{\varepsilon^2}\log(n^2/\delta)$. En $d = 2000$, el más lejano de $200$ vecinos aleatorios está solo un $8\%$ más lejos que el más cercano.

<!--en:a21608bc-->
::: {.slide title="Consecuencia 1: inicialización de pesos con la profundidad"}

<!--en:d2b593aa-->
[Fluctuaciones en la inicialización de LeCun y He]{.kicker}

<!--en:73ae2fbd-->
- **Fluctuación en una capa:** Con inicialización de He ($W_{ij} \sim \mathcal{N}(0, 2/d)$), una capa ReLU de anchura $d$ fluctúa en $\operatorname{sd}(\rho_k) = \sqrt{5/d} \approx 10\%$ para $d = 512$.

<!--en:94c20c94-->
- **Relación de aspecto $K/d$:** A lo largo de una profundidad $K$, $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$, lo que exige $K \ll d$ (o LayerNorm y conexiones residuales) para evitar la desviación de la norma.

<!--en:3c004577-->
::: {.slide title="Johnson-Lindenstrauss y arcos latentes esféricos"}

<!--en:3a8e1700-->
[Proyecciones aleatorias e interpolación generativa]{.kicker}

<!--en:dabb05d0-->
- **Proyecciones de Johnson-Lindenstrauss:** Una matriz aleatoria $\mathbf{A} \in \mathbb{R}^{k \times d}$ con elementos $\mathcal{N}(0, 1/k)$ preserva todas las distancias entre pares de $n$ puntos dentro de $1 \pm \varepsilon$ en cuanto $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ (independiente de $d$).

<!--en:8d89c60e-->
- **Interpolación esférica (Slerp) frente a Lerp:** Como $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ tienen norma $\approx \sqrt{d}$ y ángulo $\theta \approx 90^\circ$, su punto medio lineal tiene norma $\sqrt{d/2} \approx 0.71\sqrt{d}$ (y cae en el interior vacío), mientras que Slerp permanece en el cascarón de entrenamiento de radio $\sqrt{d}$.

<!--en:7defc6e1-->
::: {.slide title="Trampa: las cotas para un promedio fallan tras la selección"}

<!--en:112320e6-->
[Puente hacia la convergencia uniforme]{.kicker}

<!--en:e7b1ad81-->
Todas las desigualdades de concentración de esta sección (Hoeffding, Bernstein y cotas subexponenciales de la norma) dependen de una hipótesis fundamental:

<!--en:364316d4-->
**Hipótesis de variable fija:** La variable aleatoria que se promedia (el clasificador $f$ en un conjunto de prueba o el vector $\mathbf{v}$ que se proyecta) debe elegirse y fijarse **antes** de extraer la muestra aleatoria $S$.

<!--en:52e80efc-->
- **¿Qué ocurre durante el entrenamiento y la selección de modelos?** Un algoritmo de aprendizaje inspecciona el conjunto de datos $S$, evalúa miles o infinitas funciones candidatas $f \in \mathcal{F}$ y selecciona la ganadora empírica $\hat{f} = \operatorname{argmin}_{f \in \mathcal{F}} \hat{R}_S(f)$.

<!--en:6309428f-->
- **Sesgo de selección del mínimo:** Incluso si cada candidato tiene riesgo verdadero $R(f) = 0.5$, el mejor de $1{,}000$ promedios empíricos en $n = 100$ ejemplos cae sistemáticamente cerca de $0.34$. Certificar una elección $\hat{f}$ dependiente de los datos exige **convergencia uniforme** sobre toda la clase $\mathcal{F}$ (§{sec_mdl-generalization-bounds}).

<!--en:6b26f071-->
::: {.slide title="Comparación de cotas de cola de concentración"}

<!--en:c231a18c-->
[Markov, Chebyshev, Hoeffding, Bernstein, subexponencial]{.kicker}

<!--en:09ad8349-->
- **Polinomiales frente a exponenciales:** Markov ($1/\delta$) y Chebyshev ($1/(\delta t^2)$) solo usan uno o dos momentos y se disparan para $\delta$ pequeño.

<!--en:2eca162f-->
- **Colas exponenciales mediante la MGF:** Las cotas subexponenciales, de Hoeffding y de Bernstein aprovechan todos los momentos mediante $e^{\lambda X}$, lo que hace que el tamaño muestral escale logarítmicamente como $\log(2/\delta)$.

<!--en:ad068ac1-->
- **Sensibilidad a la varianza:** Bernstein sustituye el intervalo del peor caso $(b-a)^2$ de Hoeffding por la varianza verdadera $\sigma^2$.

<!--en:650b2a69-->
::: {.slide title="Repaso de conceptos: concentración y altas dimensiones"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9fe435dd-->
1. **Tamaño del conjunto de prueba para un $99\%$ de confianza:** Con la desigualdad de Hoeffding para una pérdida de clasificación $0/1$, ¿cuántos ejemplos de prueba reservados se necesitan para garantizar que la exactitud empírica esté a $\pm 1\%$ ($t = 0.01$) de la exactitud verdadera con un $99\%$ de confianza ($\delta = 0.01$)?

<!--en:2ccf0686-->
2. **Punto medio de la cuerda latente frente al cascarón:** Se promedian linealmente dos vectores latentes independientes $\mathbf{z}_1, \mathbf{z}_2 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{512})$ para formar el punto medio $\mathbf{z}_{\mathrm{mid}} = \frac{1}{2}(\mathbf{z}_1 + \mathbf{z}_2)$. ¿Cuáles son las normas euclidianas típicas de $\mathbf{z}_1$, $\mathbf{z}_2$ y $\mathbf{z}_{\mathrm{mid}}$?

<!--en:2c616021-->
3. **Por qué Bernstein supera a Hoeffding con tasas de error bajas:** Para un clasificador con una tasa de error del $1\%$ en $n = 10{,}000$ imágenes, ¿por qué el intervalo de confianza de Hoeffding es más de $3\times$ más ancho que el de Bernstein?

<!--en:557b98b6-->
**Respuestas:**

<!--en:9f10097e-->
1. $n \ge \frac{\log(2/\delta)}{2t^2} = \frac{\log(200)}{2 \times 10^{-4}} \approx \frac{5.2983}{0.0002} = 26{,}492$ ejemplos de prueba.

<!--en:32922eda-->
2. Las realizaciones típicas tienen $\|\mathbf{z}_1\| \approx \|\mathbf{z}_2\| \approx \sqrt{512} \approx 22.6 \pm 0.7$, mientras que $\mathbf{z}_{\mathrm{mid}} \sim \mathcal{N}(\mathbf{0}, \frac{1}{2}\mathbf{I}_{512})$ tiene norma típica $\sqrt{256} = 16.0 \pm 0.5$, más de $9$ desviaciones estándar por debajo del cascarón de entrenamiento.

<!--en:6e025eb4-->
3. Hoeffding acota cualquier variable en $[0,1]$ mediante el proxy de varianza del peor caso $\sigma^2 = 1/4 = 0.25$ (alcanzado solo en $p = 0.5$), mientras que Bernstein usa la varianza verdadera de Bernoulli $\sigma^2 = 0.01 \times 0.99 \approx 0.01$, que es $25\times$ menor.

<!--en:9a38c6d0-->
::: {.slide title="Resumen: concentración y geometría de altas dimensiones"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f932efc8-->
| Concepto | Forma matemática | Papel en estadística y aprendizaje profundo |

<!--en:dd3c7004-->
| **Método de Chernoff** | $P(S \ge nt) \le \inf_{\lambda > 0} e^{-\lambda nt}\prod_{i=1}^n \mathbb{E}[e^{\lambda X_i}]$ | Convierte sumas independientes en productos de MGF para lograr decaimiento exponencial |

<!--en:067ca1ef-->
| **Desigualdad de Hoeffding** | $\lvert\bar{X} - \mu\rvert \le (b-a)\sqrt{\frac{\log(2/\delta)}{2n}}$ con prob. $\ge 1-\delta$ | Barra de error para muestras finitas sin supuestos de distribución; $\log(1/\delta)$ permite cotas de la unión |

<!--en:1858ddd2-->
| **Desigualdad de Bernstein** | $P(\lvert\bar{X} - \mu\rvert \ge t) \le 2\exp\!\left(-\frac{nt^2}{2(\sigma^2 + Mt/3)}\right)$ | Estrecha los intervalos de confianza cuando la varianza del error cumple $\sigma^2 \ll (b-a)^2/4$ |

<!--en:c29b407a-->
| **Cascarón delgado gaussiano** | $P\bigl(\bigl\lvert\frac{\|\mathbf{x}\|}{\sqrt{d}} - 1\bigr\rvert \ge \varepsilon\bigr) \le 2e^{-d\varepsilon^2/8}$; $\operatorname{sd}(\|\mathbf{x}\|) \approx \frac{1}{\sqrt{2}}$ | $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ reside en un cascarón de radio $\sqrt{d}$ y grosor $O(1)$; requiere Slerp |

<!--en:ec227f4e-->
| **Casi ortogonalidad** | $P(\lvert\cos(\mathbf{x}, \mathbf{u})\rvert \ge \varepsilon) \le 2e^{-d\varepsilon^2/2}$ | En $\mathbb{R}^d$ cabe un número exponencial ($e^{d\varepsilon^2/4}$) de direcciones cuasiortogonales |

<!--en:e2b04a0d-->
| **Profundidad y proyecciones aleatorias** | $\operatorname{Var}\bigl(\log\frac{\|\mathbf{h}_K\|^2}{\|\mathbf{h}_0\|^2}\bigr) \approx \frac{5K}{d}$; JL $k \ge \frac{8}{\varepsilon^2}\log\frac{n^2}{\delta}$ | Explica por qué la inicialización de He exige $K \ll d$ y por qué $O(\log n)$ proyecciones preservan distancias |
