<!--en:347eb5bd-->
# Distribuciones

<!--en:9c57a222-->
En la :numref:`sec_mdl-random_variables` y la :numref:`sec_mdl-joint-distributions`,
desarrollamos un lenguaje general para las magnitudes aleatorias: funciones de masa
de probabilidad, densidades, esperanzas y varianzas. Todo modelo predictivo en
aprendizaje profundo habla este lenguaje, lo declare de forma explícita o no. Un
clasificador binario produce un único número, la probabilidad de que la etiqueta sea 1.
Un modelo de lenguaje produce una probabilidad para cada token de su vocabulario,
con la restricción de que sumen uno. Una red de regresión predice un número real y se
entrena minimizando el error cuadrático. En cada caso, el modelo elige implícitamente
una distribución de probabilidad para sus etiquetas, y esa elección fija la
función de pérdida que minimiza. ¿Cuáles son estas distribuciones, de dónde surgen
y cómo calculamos sus medias y varianzas?

<!--en:24211856-->
Sorprendentemente, un solo lanzamiento de moneda nos bastará para construir casi toda
la respuesta. Supongamos que una moneda cae en cara 9 veces en 13 lanzamientos. Si la
moneda es equilibrada, ¿hasta qué punto es inusual ese resultado? Responder esta pregunta requiere
la distribución del número de caras en lanzamientos repetidos, que resulta ser exactamente
la misma distribución que rige cuántos ejemplos de prueba acierta un clasificador. Como
veremos enseguida, la probabilidad de obtener 9 caras es de aproximadamente un 9 %.

<!--en:c4e90364-->
La idea central de esta sección es que un puñado de distribuciones fundamentales
nacen todas de ese único lanzamiento de moneda. Contar caras en un número fijo de
lanzamientos da la distribución binomial. Considerar muchos lanzamientos en los que
cada uno rara vez cae en cara conduce a la distribución de Poisson, y el tiempo de espera
hasta el siguiente suceso raro da la distribución exponencial. Sumar muchos lanzamientos
ordinarios y aplicarles un cambio de escala produce la distribución gaussiana. Como cada
distribución se construye a partir de piezas más simples, su media y su varianza se deducen
directamente de la construcción, cada vez mediante un argumento breve y revelador.

<!--en:2ce2354e-->
Elegir la distribución adecuada no es una mera cuestión de notación. Un modelo de
recuento cuya varianza sea demasiado pequeña, por ejemplo, hará que cada barra de error
calculada a partir de él sea engañosamente estrecha. Tres resultados de esta sección
tienen importancia mucho más allá de ella: el límite de Poisson y sus tiempos de espera,
el teorema del límite central y la fórmula de condicionamiento para vectores gaussianos.
En cambio, las distribuciones uniforme discreta, gamma y de Laplace pueden recorrerse por
encima en una primera lectura.

<!--en:da4f12a7-->
La :numref:`fig_mdl-prob-family-tree` muestra cómo se construyen unas a partir de otras
las distribuciones que estudiaremos.

<!--en:3f030837-->
![Todas las distribuciones de esta sección nacen de un único lanzamiento de moneda. Las flechas continuas construyen una nueva distribución (mediante una suma, un tiempo de espera, un signo aleatorio, un vector de coordenadas o probabilidades iguales), mientras que las flechas discontinuas toman un límite cuando crece el número de ensayos o de puntos. Las distribuciones de Poisson y exponencial describen el mismo flujo de sucesos, contados en ventanas y cronometrados entre llegadas.](../img/mdl-prob-family-tree.svg)

<!--en:3ff3f687-->
## Distribuciones discretas

<!--en:c3ea68ea-->
Una variable aleatoria discreta toma valores en un conjunto numerable, como $\{0,1\}$
o $\{0,1,2,\dots\}$. Su distribución queda especificada por una función de masa de
probabilidad (PMF) $P(X=k)\ge0$ que satisface $\sum_k P(X=k)=1$. Su media es
$\mathbb{E}[X]=\sum_k k\,P(X=k)$ y su varianza es
$\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$.
La :numref:`fig_mdl-prob-discrete-pmfs` adelanta las distribuciones discretas que
veremos en esta parte, evaluadas en nuestros ejemplos a lo largo del capítulo.

<!--en:9b48a888-->
![Cuatro funciones de masa de probabilidad en los ejemplos a lo largo del capítulo. Bernoulli$(9/13)$: un solo lanzamiento de una moneda que coincide con la frecuencia observada de caras. Binomial$(13,\frac{1}{2})$: el número de caras en 13 lanzamientos de una moneda equilibrada, con el segmento vertical naranja destacando $P(X=9)=715/8192\approx0.087$. Poisson$(4)$: peticiones a un servidor por minuto a una tasa media de cuatro. Una distribución categórica sobre cuatro clases producida por los logits $(2, 1, 0.1, -1)$, mostrada frente a la probabilidad uniforme $1/4$. Las distribuciones binomial y de Poisson alcanzan su máximo cerca de sus medias ($6.5$ y $4$) y comparten escala vertical; los dos paneles con menos resultados comparten otra.](../img/mdl-prob-discrete-pmfs.svg)

<!--en:0c1a3cab-->
### Bernoulli

<!--en:ed5d7b19-->
La magnitud aleatoria más simple tiene solo dos resultados: una moneda cae en cara o
en cruz, una persona hace clic en un anuncio o lo ignora, un clasificador acierta o
falla un ejemplo. Un único número describe este experimento por completo: la probabilidad
$p$ del resultado que etiquetamos como $1$.

<!--en:c658080b-->
Una variable aleatoria de *Bernoulli* $X\sim\mathrm{Bernoulli}(p)$ toma el valor $1$
con probabilidad $p$ y $0$ con probabilidad $1-p$, donde $0\le p\le1$. Ambos
casos se combinan con elegancia en una sola fórmula:

<!--en:7ae0cbce-->
Aquí el exponente actúa como un interruptor: cuando $x=1$ la fórmula se reduce a $p$, y
cuando $x=0$ se reduce a $1-p$.

<!--en:26c8eb14-->
Los momentos son fáciles de calcular (como en la :numref:`sec_prob`). La media es
$\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$. Como $X$ solo toma los valores $0$
y $1$, se cumple $X^2=X$, de modo que también $\mathbb{E}[X^2]=p$. La varianza es,
por tanto, $\textrm{Var}(X)=p-p^2=p(1-p)$, el producto de las probabilidades de ambos
resultados. Se anula cuando el resultado es seguro ($p=0$ o $p=1$) y alcanza su
máximo de $\tfrac14$ para una moneda equilibrada ($p=\tfrac12$).

<!--en:ea17f015-->
En aprendizaje profundo, un clasificador binario produce una estimación $\hat p$ de la
probabilidad de que la etiqueta $y$ sea igual a $1$. Por la :eqref:`eq_mdl-bernoulli_pmf`,
la log-probabilidad negativa que asigna a la etiqueta observada es
$-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$, que es la pérdida de *entropía
cruzada binaria*. Entrenar un clasificador con entropía cruzada binaria equivale,
por consiguiente, a ajustar una distribución de Bernoulli a cada etiqueta.

<!--en:4ae3db6c-->
En lo que sigue aparecerán dos monedas distintas, y conviene no confundirlas. Nuestra
pregunta inicial se refiere a una moneda equilibrada, con $p=\tfrac12$. En cambio, la moneda
cuya probabilidad coincide con los datos observados tiene $p=9/13\approx0.69$, y un
solo lanzamiento suyo tiene varianza $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$.

<!--en:1a7a39c2-->
### Binomial

<!--en:203c61d6-->
Volviendo a nuestro problema inicial, queremos conocer la distribución del número
de caras en 13 lanzamientos de una moneda equilibrada y, en particular, cuál es la probabilidad de obtener 9.

<!--en:328d2b8d-->
Empecemos por el caso no trivial más pequeño: dos lanzamientos. Los cuatro resultados
posibles son cruz-cruz, cara-cruz, cruz-cara y cara-cara, lo que da

<!--en:deeb9016-->
El factor $2$ en $P(X=1)$ cuenta las dos formas de ordenar una cara y una cruz,
y por el desarrollo del binomio las tres probabilidades suman $(p+1-p)^2=1$.

<!--en:6f945cdb-->
En general, el número de caras en $n$ lanzamientos es la suma de $n$ variables
indicadoras, una por lanzamiento. Si los lanzamientos $X_1,\dots,X_n$ son independientes
y cada uno sigue $\mathrm{Bernoulli}(p)$ con el mismo $p$, su suma sigue la distribución
*binomial*:

<!--en:cf7207ee-->
Hay $\binom nk$ formas de elegir cuáles $k$ de los $n$ lanzamientos caen en cara y,
por independencia, cada ordenación concreta tiene probabilidad $p^k(1-p)^{n-k}$.
Al multiplicar el número de ordenaciones por la probabilidad de una ordenación cualquiera
se obtiene la PMF binomial:

<!--en:f6b93e74-->
Para $n=2$, esto reproduce las tres probabilidades anteriores. En nuestra moneda equilibrada,
9 caras en 13 lanzamientos pueden darse en $\binom{13}{9}=715$ ordenaciones distintas,
cada una con probabilidad $2^{-13}=1/8192$, así que

<!--en:4b907eb7-->
La probabilidad de obtener 9 caras *o más* es
$(715+286+78+13+1)/8192$, que equivale a $1093/8192\approx0.133$. Si una probabilidad de cola
de $13.3\%$ es motivo suficiente para dudar de que la moneda sea equilibrada es una cuestión
estadística que dejaremos aparte por ahora.

<!--en:c6670502-->
**Media y varianza.** Calcular $\sum_k k\,P(X=k)$ directamente a partir de la PMF sería
tedioso. En su lugar, la representación como suma de la :eqref:`eq_mdl-binomial_sum`
proporciona ambos momentos en una línea. Como la esperanza es lineal para cualquier
colección de variables aleatorias, sean dependientes o no,

<!--en:fac42b00-->
Para la varianza, recordemos de la :numref:`sec_mdl-joint-distributions` que las variables
independientes tienen covarianza nula, de modo que la varianza de una suma de variables
*independientes* es la suma de sus varianzas:

<!--en:13817f08-->
Así, $n$ lanzamientos independientes tienen $n$ veces la media y $n$ veces la varianza
de un solo lanzamiento. Para 13 lanzamientos de una moneda equilibrada, la media es $6.5$, la varianza es $3.25$
y la desviación estándar es $\sqrt{3.25}\approx1.80$. Obtener 9 caras nos sitúa
$(9-6.5)/1.80\approx1.4$ desviaciones estándar por encima de la media.

<!--en:ecfa16d2-->
Observemos que las dos fórmulas de los momentos se apoyan en supuestos distintos, una
distinción fácil de pasar por alto. La media $np$ se cumple incluso si los lanzamientos son
dependientes, y si el lanzamiento $i$ tiene su propia probabilidad $p_i$, la media pasa a
ser $\sum_i p_i$. La fórmula de la varianza, en cambio, exige de manera esencial la
independencia. Si nuestros 13 «lanzamientos» fueran en realidad un único lanzamiento de una moneda equilibrada
copiado 13 veces, $X$ solo tomaría los valores $0$ o $13$, y su varianza sería
$13^2\cdot\tfrac14=42.25$, trece veces mayor que $np(1-p)$.

<!--en:69f88e04-->
**El cociente sucesivo.** Evaluar la :eqref:`eq_mdl-binomial_pmf` directamente
requiere factoriales, que provocan desbordamiento con rapidez cuando $n$ es grande.
Por fortuna, podemos calcular toda la PMF sin un solo factorial examinando el cociente
de probabilidades consecutivas, donde todos los factoriales se cancelan:

<!--en:c71fa8df-->
Este cociente tiene un significado combinatorio directo. Partiendo de un conjunto de $k$
caras, podemos elegir cualquiera de las $n-k$ cruces restantes y cambiarla a cara;
a cada conjunto resultante de $k+1$ caras se llega de $k+1$ maneras, y el factor
$p/(1-p)$ sustituye la probabilidad de una cruz por la de una cara. Partir de
$P(X=0)=(1-p)^n$ y multiplicar de forma repetida por este cociente genera toda la
PMF. Además, el cociente supera $1$ mientras $k+1<(n+1)p$ y cae por debajo de $1$
a partir de ahí, lo que demuestra que la PMF binomial asciende suavemente hasta un único
máximo cerca de su media y después desciende.

<!--en:f6012660-->
La recurrencia ocupa solo tres líneas de Python. La empaquetamos como una función
reutilizable, ya que más adelante compararemos con ella tanto el límite de Poisson como
la campana gaussiana.

<!--en:96648dab-->
Como era de esperar, la recurrencia por cocientes reproduce $715/8192\approx0.0873$ y la
probabilidad de cola $0.1334$.

<!--en:151ade6a-->
### Poisson

<!--en:86ed125c-->
Muchos recuentos del mundo real carecen de un límite superior natural $n$. Supongamos que
un servidor web recibe peticiones a una tasa media de $\lambda=4$ por minuto, sin un tope
fijo sobre cuántas pueden llegar. ¿Qué probabilidad hay de observar un minuto completamente
en silencio o una ráfaga repentina de 10 o más peticiones?

<!--en:aea28694-->
Para conectar esto con nuestra maquinaria de lanzamientos de moneda, imaginemos que
dividimos el minuto en $n$ subintervalos diminutos. El modelo parte de dos supuestos
simplificadores: cada subintervalo es lo bastante corto como para que nunca lleguen dos
peticiones en el mismo subintervalo, y estos actúan como ensayos independientes con igual
probabilidad de llegada $4/n$. Bajo estos supuestos, el recuento total en un minuto sigue
$\mathrm{Binomial}(n,4/n)$. Su media es $n\cdot\tfrac4n=4$ para todo $n$, y su varianza
$4(1-\tfrac4n)$ se acerca progresivamente a $4$. La probabilidad de un minuto sin
peticiones es $(1-\tfrac4n)^n$, que vale $0.0115$ para $n=20$, $0.0169$ para $n=100$ y
$0.0182$ para $n=1000$, y converge a $e^{-4}\approx0.0183$. Las probabilidades se
estabilizan a medida que los subintervalos se hacen más finos, lo que apunta a una
distribución límite limpia.

<!--en:74adbe0e-->
**Deducción del límite.** Consideremos $\mathrm{Binomial}(n,\lambda/n)$ para un
recuento fijo $k$ cuando $n\to\infty$. Al reescribir la PMF binomial aparecen cuatro
factores, tres de los cuales tienen límites elementales:

<!--en:2231b7a7-->
El primer factor es un producto de $k$ fracciones que tienden cada una a $1$; el tercero
es el límite clásico $(1-\lambda/n)^n\to e^{-\lambda}$ que define la función exponencial;
y el último tiende a $1$ porque $k$ se mantiene fijo. El mismo argumento sirve para cualquier
sucesión de probabilidades de éxito $p_n$ con $np_n\to\lambda$, ya que sigue cumpliéndose
$(1-p_n)^n\to e^{-\lambda}$. Este resultado se conoce como la *ley de los sucesos raros*,
y los factores que sobreviven dan la PMF de *Poisson* con tasa $\lambda>0$:

<!--en:c042841d-->
Escribimos $X\sim\mathrm{Poisson}(\lambda)$. Siempre que un recuento surge de muchas
oportunidades independientes, cada una improbable por separado, con un total esperado
fijo $\lambda$, aparece la distribución de Poisson. Sus probabilidades suman uno de
inmediato a partir de la serie de Taylor $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$.

<!--en:6e361b0a-->
**Media y varianza.** Podemos leer ambos momentos directamente de la PMF. En la suma
para $\mathbb{E}[X]$, el término $k=0$ se anula, el factor $k$ se cancela con $k!$ y
desplazar el índice a $j=k-1$ deja la probabilidad total de una variable de Poisson:

<!--en:41a10812-->
Aplicar exactamente el mismo recurso a $k(k-1)$ produce $\mathbb{E}[X(X-1)]=\lambda^2$,
de donde se deduce la varianza:

<!--en:fb21a712-->
Un rasgo distintivo de la distribución de Poisson es que su media y su varianza son
iguales. Para nuestro servidor web, $P(X=0)=e^{-4}\approx0.018$,
$P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$ y $P(X\ge10)\approx0.008$: un minuto en
silencio ocurre aproximadamente una vez por hora, y una ráfaga de diez o más peticiones,
más o menos una vez cada dos horas. Esta igualdad entre media y varianza también sirve como
un diagnóstico muy preciso. Si los recuentos de peticiones observados a lo largo de muchos
minutos muestran una varianza varias veces mayor que su media, al menos uno de los supuestos
del modelo ha fallado (quizá el tráfico fluctúa a lo largo de la hora o unas peticiones
desencadenan otras en cascada), y las barras de error de un modelo de Poisson resultarán
peligrosamente estrechas. La solución habitual, que consiste en dejar que la propia tasa de
Poisson sea aleatoria, se explora en el ejercicio
:exref:`ex_mdl-distributions-gamma-poisson-mixture`.

<!--en:4798a581-->
**El proceso de Poisson.** Extender esta partición en subintervalos a toda la línea
temporal con tasa $\lambda$ por unidad de tiempo proporciona un modelo de sucesos que
llegan en tiempo continuo. Cualquier ventana de longitud $t$ contiene $nt$ subintervalos,
por lo que su recuento de sucesos es $\mathrm{Binomial}(nt,\lambda/n)$, que converge a
$\mathrm{Poisson}(\lambda t)$. Las ventanas que no se solapan corresponden a subintervalos
disjuntos, por lo que sus recuentos son independientes. Este flujo de sucesos en tiempo
continuo es el *proceso de Poisson* con tasa $\lambda$. En la siguiente parte veremos que
los tiempos de espera entre sus sucesos siguen la distribución exponencial.

<!--en:c30b6d84-->
Al igual que la binomial, la PMF de Poisson obedece un cociente sucesivo sencillo:
$P(X=k+1)/P(X=k)=\lambda/(k+1)$. Usémoslo para calcular las probabilidades de nuestro
servidor y comprobar los momentos frente a $100{,}000$ minutos simulados.

<!--en:17082123-->
Los recuentos simulados tienen tanto la media como la varianza muy cerca de $4$.

<!--en:a2115e8a-->
**El límite de la binomial a la de Poisson.** ¿Con qué rapidez converge
$\mathrm{Binomial}(n,4/n)$ a $\mathrm{Poisson}(4)$? Superpongamos sus PMF y midamos la
discrepancia con la *distancia de variación total*,
$\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$, que iguala la mayor
diferencia entre las probabilidades que ambas distribuciones asignan a cualquier suceso.

<!--en:05ec967c-->
Para $n=5$, la binomial no puede superar cinco peticiones y su máximo queda visiblemente
demasiado alto. Para $n=100$, las dos PMF son visualmente indistinguibles. La distancia
de variación total cae de $0.056$ en $n=20$ a $0.010$ en $n=100$ y a $0.001$ en $n=1000$,
reduciéndose aproximadamente en proporción a $1/n$.

<!--en:eac65fb9-->
### Categórica y multinomial

<!--en:9d7d123a-->
Un clasificador con $K$ clases, o un modelo de lenguaje que predice el siguiente token
de un vocabulario, elige entre más de dos resultados. La distribución categórica no es más
que una moneda de $K$ caras.

<!--en:b7e518eb-->
Una variable aleatoria *categórica* toma valores en $\{1,\dots,K\}$ con probabilidades
especificadas por un vector $\mathbf p=(p_1,\dots,p_K)$, donde $p_k\ge0$ y $\sum_k p_k=1$:

<!--en:d36501a7-->
Cuando $K=2$, esto se reduce a la distribución de Bernoulli. En las redes neuronales,
rara vez predecimos probabilidades directamente; en su lugar, la red produce puntuaciones
reales sin restricciones $z_1,\dots,z_K$ llamadas *logits*, y las convierte en una
distribución categórica mediante la función *softmax*:

<!--en:4eca3589-->
Aplicar la exponencial garantiza que cada elemento sea positivo, y dividir por la suma
asegura que sumen uno. Por ejemplo, los logits $\mathbf z=(2,1,0.1,-1)$ producen
$\mathbf p\approx(0.638,0.235,0.095,0.032)$. Si escribimos la clase verdadera como un
vector one-hot $\mathbf y$, la log-probabilidad negativa asignada a la etiqueta observada
es $-\log p_y=-\sum_k y_k\log p_k$, que es la pérdida de *entropía cruzada softmax* de
la :numref:`subsec_softmax-regression-loss-func`. Así como la entropía cruzada binaria
ajusta una distribución de Bernoulli, la entropía cruzada softmax ajusta una distribución
categórica a cada etiqueta.

<!--en:ce7e4082-->
**La uniforme discreta.** La distribución categórica más simple asigna a cada resultado
la misma probabilidad. Sobre $\{1,\dots,n\}$ con $p_k=1/n$, esta es la distribución
*uniforme discreta* $\mathrm{Unif}\{1,\dots,n\}$: un dado equilibrado o un índice elegido al
azar de forma uniforme. Su media y su varianza se obtienen de las sumas conocidas
$\sum_{i=1}^n i=\tfrac{n(n+1)}2$ y $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$:

<!--en:bbd3a0a9-->
La media queda justo en el punto medio, mientras que la varianza crece como $n^2$
porque los resultados abarcan un intervalo de longitud $n-1$. Para un dado equilibrado de seis
caras, la media es $3.5$ y la varianza es $35/12\approx2.92$.

<!--en:cbd92dc5-->
**La multinomial.** Así como repetir $n$ veces un ensayo de Bernoulli produce la
binomial, extraer $n$ muestras independientes de una distribución categórica y contar
cuántas veces aparece cada clase produce la distribución *multinomial*. El vector de
recuentos $\mathbf x=(x_1,\dots,x_K)$, sujeto a $\sum_k x_k=n$, tiene PMF

<!--en:c66d664d-->
Como en la binomial, el coeficiente multinomial inicial cuenta el número de ordenaciones
de $n$ realizaciones aleatorias que producen los recuentos $\mathbf x$, y el producto da
la probabilidad de una ordenación concreta. Para $K=2$, el coeficiente se reduce a
$\binom{n}{x_1}$ y recuperamos la binomial ($13!/(9!\,4!)=715$). Si observamos una sola
clase $k$ de forma aislada, cada realización cae en la clase $k$ o no, por lo que
$x_k\sim\mathrm{Binomial}(n,p_k)$ con $\mathbb{E}[x_k]=np_k$ y
$\textrm{Var}(x_k)=np_k(1-p_k)$. Considerando todas las clases en conjunto, el vector de
recuentos tiene media $n\mathbf p$ y matriz de covarianza
$n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$, que se deduce en
el ejercicio :exref:`ex_mdl-distributions-multinomial-covariance`. Observemos que todos los
elementos fuera de la diagonal son negativos: como el número total de realizaciones $n$
es fijo, un aumento en el recuento de una clase se produce a costa de las demás. Cuando
$n=1$, el vector de recuentos es la codificación one-hot de una única realización
categórica.

<!--en:f155a755-->
Calculemos las probabilidades softmax para los logits de ejemplo y extraigamos
$10{,}000$ muestras de la distribución categórica resultante para comprobar las
frecuencias empíricas.

<!--en:e54bf8b7-->
Las frecuencias empíricas coinciden con $\mathbf p$ con un margen de alrededor de un punto
porcentual.

<!--en:3369f693-->
## Distribuciones continuas

<!--en:6b46beb6-->
Una variable aleatoria continua se describe mediante una función de densidad de probabilidad $p(x)\ge0$ que satisface $\int p(x)\,dx=1$. Las probabilidades son áreas bajo la curva de densidad, y las esperanzas y varianzas son integrales, como en la :numref:`sec_mdl-random_variables`. Comenzamos con la distribución exponencial, porque el proceso de Poisson ya nos la proporciona directamente.

<!--en:339bd65f-->
### Exponencial

<!--en:bddaf459-->
Volvamos a nuestro servidor web. La distribución de Poisson indica cuántas peticiones llegan en un minuto. Quien configura un tiempo de espera límite se plantea una pregunta estrechamente relacionada sobre el mismo flujo de tráfico: ¿cuánto tiempo esperaremos hasta que llegue la siguiente petición?

<!--en:141a480d-->
Sorprendentemente, ambas preguntas comparten respuesta. Esperar más de un minuto a que llegue la siguiente petición es exactamente el mismo suceso que observar cero peticiones durante ese minuto, de modo que $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, la probabilidad de Poisson que ya calculamos. La :numref:`fig_mdl-prob-poisson-timeline` ilustra cómo ambas distribuciones describen un mismo flujo de sucesos.

<!--en:d04011d2-->
![Un mismo flujo de peticiones que llegan a una tasa media de cuatro por minuto, visto de dos maneras. (a) Instantes de llegada a lo largo de tres minutos: las ventanas unitarias contienen $N = 4$, $2$ y $5$ peticiones, mientras que $T_1$, $T_2$ y $T_3$ son los tres primeros tiempos de espera. (b) El número de peticiones en un minuto sigue una distribución Poisson$(4)$, de modo que un minuto sin peticiones tiene probabilidad $e^{-4}\approx0.018$. (c) La probabilidad de que una espera supere los $t$ minutos es $e^{-4t}$, una línea recta en un eje logarítmico; esperar más de un minuto y observar un minuto sin peticiones son el mismo suceso.](../img/mdl-prob-poisson-timeline.svg)

<!--en:7944805a-->
Exactamente el mismo razonamiento se aplica a cualquier duración $t\ge0$. En un proceso de Poisson con tasa $\lambda$, el tiempo de espera $T$ desde el instante $0$ hasta el primer suceso supera $t$ si y solo si el intervalo $[0,t]$ contiene cero sucesos. Dado que el recuento en $[0,t]$ sigue $\mathrm{Poisson}(\lambda t)$, obtenemos

<!--en:8d6f9c1f-->
La función de distribución acumulada es, por tanto, $F(t)=1-e^{-\lambda t}$, y al derivarla obtenemos la densidad de la distribución *exponencial* con tasa $\lambda>0$:

<!--en:38bd3834-->
En otras palabras, la densidad mide la rapidez con la que decae la probabilidad de una ventana vacía. Dado que los subintervalos futuros de un proceso de Poisson tras cualquier llegada son nuevos ensayos independientes, el tiempo de espera después de cada suceso tiene la misma distribución: los intervalos entre llegadas consecutivas son variables aleatorias independientes con distribución $\mathrm{Exp}(\lambda)$.

<!--en:7aca24db-->
**Media y varianza.** Dos integraciones por partes rápidas proporcionan los momentos. Con $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ y $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$, la sustitución $u=\lambda t$ da

<!--en:633c9d9a-->
Como dicta la intuición, una mayor tasa de llegadas implica esperas más cortas. A cuatro peticiones por minuto, la espera media es de $\tfrac14$ de minuto, es decir, 15 segundos. La mediana $m$ resuelve $F(m)=\tfrac12$, lo que da $m=\log2/\lambda\approx10.4$ segundos: la mitad de las esperas duran menos de unos 10 segundos aunque la media sea 15. Como la densidad alcanza su máximo en $t=0$ y se prolonga en una larga cola derecha, la media queda desplazada muy por encima de la mediana.

<!--en:d12c6d2a-->
**Ausencia de memoria.** Supongamos que ya hemos esperado $s$ minutos sin recibir ninguna petición. ¿Cuál es la probabilidad de tener que esperar al menos $t$ minutos más?

<!--en:aa7da7dc-->
El tiempo que ya se ha esperado no aporta ninguna información sobre la espera restante. Entre todas las distribuciones continuas en $(0,\infty)$, la exponencial es la única con esta propiedad de *ausencia de memoria* (memoryless), como demuestra el ejercicio :exref:`ex_mdl-distributions-memoryless-converse`. La ausencia de memoria también marca el límite de aplicabilidad del modelo. Una bombilla cuyo filamento se desgasta con el uso tiene más probabilidades de fallar en la siguiente hora cuanto más tiempo lleva encendida, por lo que su vida útil no es exponencial.

<!--en:fe468cfb-->
**La distribución gamma.** ¿Qué ocurre si preguntamos por el tiempo $T_k$ hasta que llega la $k$-ésima petición? Como $T_k$ es la suma de $k$ esperas exponenciales independientes, la linealidad de la esperanza y la independencia dan de inmediato su media $k/\lambda$ y su varianza $k/\lambda^2$. Su densidad también se obtiene directamente del proceso de Poisson: la $k$-ésima llegada ocurre después del instante $t$ si y solo si en $[0,t]$ se producen a lo sumo $k-1$ sucesos, por lo que

<!--en:f9766818-->
Al derivar el $j$-ésimo término respecto a $t$, la regla del producto produce $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$. Observemos cómo la segunda parte cancela la primera del término anterior. Toda la suma es telescópica y deja únicamente la primera parte del último término ($j=k-1$):

<!--en:0826f835-->
Para $k=1$, recuperamos la densidad exponencial. Para extender esta familia más allá de valores enteros de $k$, sustituimos $(k-1)!$ por la *función gamma* $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ para $z>0$. La integración por partes muestra que $\Gamma(z+1)=z\,\Gamma(z)$ y, dado que $\Gamma(1)=1$, tenemos $\Gamma(n+1)=n!$ para todo entero no negativo $n$. Esto define la *distribución gamma* con parámetro de forma $\alpha>0$ y tasa $\beta>0$:

<!--en:e67e4696-->
La sustitución $u=\beta t$ reduce la integral de $p(t)$ a $\Gamma(\alpha)/\Gamma(\alpha)=1$, y la misma sustitución da $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ y $\textrm{Var}(T)=\alpha/\beta^2$. Cuando $\alpha=k$ y $\beta=\lambda$, coinciden con los momentos del $k$-ésimo tiempo de espera. En nuestro servidor web, la cuarta petición llega tras un promedio de $1$ minuto con desviación estándar de $0.5$ minutos, y $P(T_4>1)=P(N(1)\le3)\approx0.43$: en el 43 % de los minutos llegan menos de cuatro peticiones, aunque cuatro sea el promedio.

<!--en:03edf881-->
**Muestreo.** Recordemos de la :numref:`sec_mdl-random_variables` que el método de la transformada inversa convierte una muestra uniforme $U$ en una muestra de cualquier distribución continua con función de distribución acumulada invertible $F$ mediante el cálculo de $X=F^{-1}(U)$. Para la distribución exponencial, $F^{-1}(q)=-\log(1-q)/\lambda$, de modo que $T=-\log(1-U)/\lambda$. Aunque $1-U$ y $U$ tienen la misma distribución, escribir $1-U$ importa en la práctica: los generadores de números aleatorios devuelven valores en $[0,1)$, donde puede aparecer $U=0$ y $-\log U$ produciría un desbordamiento hacia infinito.

<!--en:e6984394-->
Si la conexión entre el proceso de Poisson y la distribución exponencial es sólida, deberíamos poder recorrer la construcción en sentido inverso: generar intervalos exponenciales independientes, acumularlos en instantes de llegada y recuperar los recuentos de Poisson por minuto. Probémoslo con $60{,}000$ intervalos a tasa $4$ e inspeccionemos los primeros $10{,}000$ minutos.

<!--en:996cf679-->
Los recuentos simulados tienen, en efecto, una media y una varianza cercanas a $4$. Tanto la fracción de minutos sin peticiones como la de esperas superiores a un minuto se sitúan alrededor de $e^{-4}$, y la fracción de minutos con a lo sumo tres peticiones coincide con la predicción gamma $P(T_4>1)\approx0.43$. Generar intervalos exponenciales reproduce los recuentos de Poisson.

<!--en:e561bed1-->
### Uniforme

<!--en:6293004f-->
Todos los muestreadores de esta sección parten de la misma materia prima: un número extraído de manera uniforme al azar en $[0,1)$. Esa distribución, generalizada a cualquier intervalo finito, es la distribución uniforme continua.

<!--en:33e14e21-->
La distribución *uniforme* $U(a,b)$ en un intervalo $[a,b]$ con $a<b$ tiene una densidad constante, fijada por el requisito de que su integral sea uno:

<!--en:caa618a5-->
Cada subintervalo de igual longitud recibe la misma probabilidad, a saber, su longitud dividida por $b-a$. Ambos momentos se obtienen por integración directa. Para la varianza, resulta más limpio centrar el intervalo en su punto medio, de modo que vaya de $-c$ a $c$ con $c=\tfrac{b-a}2$:

<!--en:c84e2989-->
En particular, $U(0,1)$ tiene media $\tfrac12$ y varianza $\tfrac1{12}$, mientras que $U(-\sqrt3,\sqrt3)$ tiene varianza $(2\sqrt3)^2/12=1$. Observemos que esta fórmula es el límite continuo de la uniforme discreta: $n$ puntos equiprobables separados por una distancia $h$ tienen varianza $h^2(n^2-1)/12$, que converge a $(b-a)^2/12$ cuando los puntos llenan $[a,b]$ con $nh=b-a$. Mediante la transformada inversa, $U(0,1)$ se puede transformar en cualquier distribución continua, como acabamos de hacer con la exponencial. Visualmente, la uniforme tiene una densidad plana, bordes abruptos y carece por completo de colas, por lo que no se parece en nada a una gaussiana. Eso la convierte en el caso de prueba ideal cuando veamos más adelante cómo el teorema del límite central convierte sumas de uniformes en una curva de campana.

<!--en:a7504b76-->
### Gaussiana

<!--en:3cc7b822-->
El cociente sucesivo calcula cualquier probabilidad binomial con gran precisión, pero no muestra qué aspecto tiene la distribución en conjunto. ¿Existe una expresión sencilla en forma cerrada para su perfil cerca del máximo? Sorprendentemente, sí, y en ella solo intervienen la media y la varianza de la moneda. Esto nos lleva a la distribución más importante en probabilidad y aprendizaje automático.

<!--en:9cbe033c-->
**El logaritmo del cociente cerca de la media.** Sea $q=1-p$, y midamos el recuento por su distancia $x$ respecto a la media, de modo que $k=np+x$. Al sustituir esto en el cociente sucesivo de la binomial se obtiene

<!--en:ccc7fa91-->
Cuando $x$ es del orden de la desviación estándar $\sqrt{npq}$ y $n$ es grande, tanto $x/(nq)$ como $(x+1)/(np)$ son pequeños. Al tomar el logaritmo y aplicar la aproximación lineal $\log(1+\epsilon)\approx\epsilon$ resulta

<!--en:573db108-->
donde combinamos las fracciones mediante $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$. En el orden dominante, cada paso de $\log P(X=k)$ a $\log P(X=k+1)$ varía linealmente con la distancia $x$ a la media, con pendiente $-1/(npq)$. ¿Qué tipo de función tiene un incremento que cambia linealmente? Una parábola. En efecto, la parábola $-x^2/(2npq)$ cambia en

<!--en:1dcb8fb5-->
cuando $x$ aumenta en $1$. Esto coincide con el incremento de $\log P$ salvo una constante diminuta $(p-q)/(2npq)$, que se anula por completo en una moneda equilibrada y en general solo acumula $O(1/\sqrt n)$ a lo largo de los $\sqrt{npq}$ pasos alrededor del máximo. Concluimos que

<!--en:5c45b19f-->
para alguna constante $C$, en todo recuento $k=np+x$ a pocas desviaciones estándar de la media, con independencia de si $np$ es entero (para nuestros 13 lanzamientos, $np=6.5$). Al exponenciar ambos lados, vemos que cerca del máximo la binomial adopta la forma de una curva de campana, $e^{C}e^{-x^2/(2npq)}$, centrada en la media y con anchura determinada por su desviación estándar $\sqrt{npq}$. Como descartamos los restos de orden superior de manera informal, esto constituye un esbozo de deducción más que una demostración rigurosa; la versión rigurosa es el *teorema de De Moivre-Laplace*, la forma más temprana del teorema del límite central.

<!--en:9ec62950-->
**La constante de normalización.** Para determinar la constante $C$, usamos el hecho de que las probabilidades deben sumar uno. Dado que los recuentos enteros están espaciados en $1$, la suma de la campana sobre todos los $k$ se aproxima muy bien mediante la integral $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$. Todo se reduce, por tanto, a evaluar $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$. A primera vista esta integral parece intratable, porque $e^{-x^2/2}$ no tiene primitiva elemental. El truco clásico consiste en calcular $I^2$: como integral doble sobre el plano, pasar a coordenadas polares $x=r\cos\theta$, $y=r\sin\theta$ con elemento de área $dx\,dy=r\,dr\,d\theta$ vuelve elemental el integrando:

<!--en:2e3a9f10-->
Por tanto, $I=\sqrt{2\pi}$. El factor adicional $r$ del determinante de la matriz jacobiana en coordenadas polares otorga a $r\,e^{-r^2/2}$ la primitiva elemental $-e^{-r^2/2}$, de la que carece $e^{-x^2/2}$ por sí solo. Un cambio de variables mediante $x=\sqrt{npq}\,u$ da entonces $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$, lo que fija $e^C=1/\sqrt{2\pi npq}$ y deja

<!--en:54780370-->
Probémoslo con nuestros 13 lanzamientos de una moneda equilibrada, donde $npq=3.25$ y $k=9$ corresponde a $x=2.5$: la campana da $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$, sorprendentemente cerca del valor exacto $0.0873$ incluso para un $n$ tan pequeño. A continuación medimos con qué rapidez se afina la aproximación de campana al crecer $n$.

<!--en:115dce97-->
En $n=13$ y $k=9$, la campana queda solo alrededor de un 3 % por debajo, y su error relativo en el máximo cae de $1.7\%$ en $n=13$ a $0.25\%$ en $n=100$ y a $0.03\%$ en $n=1000$, con una reducción aproximada de orden $1/n$.

<!--en:495b5557-->
**La gaussiana estándar.** El exponente parabólico sugiere un cambio de escala natural. El recuento estandarizado $Y^{(n)}=(X-np)/\sqrt{npq}$ tiene media $0$ y varianza $1$ para todo $n$, y sus valores posibles están separados por $1/\sqrt{npq}$. En estas unidades, la aproximación de campana se escribe $P(X=k)\approx\phi(y)/\sqrt{npq}$ en $y=(k-np)/\sqrt{npq}$: una densidad suave $\phi(y)$ multiplicada por el espaciado de la cuadrícula, donde

<!--en:bc197bfd-->
Esta es la densidad de la *gaussiana estándar* $\mathcal N(0,1)$, la distribución límite de la binomial estandarizada. Su integral es uno porque $I=\sqrt{2\pi}$, y su media es $0$ por simetría respecto al origen. Para la varianza, la integración por partes con $u=x$ y $dv=x\,e^{-x^2/2}\,dx$ da

<!--en:c94327ba-->
Así pues, la gaussiana estándar tiene varianza $1$. Desplazar $Y$ en $\mu$ y escalarla por $\sigma>0$ produce $X=\mu+\sigma Y$. Según la fórmula del cambio de variables de la :numref:`sec_mdl-joint-distributions`, su densidad es $\phi((x-\mu)/\sigma)/\sigma$, lo que define la distribución *gaussiana* (o normal) general:

<!--en:0b1941d5-->
Como $X=\mu+\sigma Y$, su media es $\mu$ y su varianza es $\sigma^2$: los dos parámetros son directamente los dos primeros momentos, y $\sigma$ controla la anchura de la campana.

<!--en:d5dab0ec-->
**El teorema del límite central.** Al repasar nuestra deducción, sorprende lo poco que intervino sobre los lanzamientos de moneda en la forma final más allá de su media y varianza. De hecho, el teorema general no necesita nada más. Sean $X_1,X_2,\dots$ variables aleatorias independientes e idénticamente distribuidas con media $\mu$ y varianza finita $0<\sigma^2<\infty$, y sea $S_n=\sum_{i=1}^n X_i$. Entonces, para todo número real $y$,

<!--en:38d99fba-->
En palabras, la suma estandarizada de muchas copias independientes de *cualquier* distribución con varianza finita converge a la gaussiana estándar. Para sumandos de Bernoulli, este es el teorema de De Moivre-Laplace; para la demostración general, véase :cite:`Wasserman.2013`. En el límite solo sobreviven la media y la varianza de los sumandos individuales, razón por la cual las magnitudes formadas por muchos pequeños efectos independientes, como el ruido de sensores o de medición, presentan de forma tan fiable un aspecto gaussiano.

<!--en:f342f020-->
**Sumas de uniformes.** El teorema del límite central resulta aún más llamativo cuando se observa en acción. Partamos de $U(0,1)$, que es completamente plana, con bordes abruptos y sin colas, sumemos $n$ muestras independientes, estandaricemos con la media $n/2$ y la desviación estándar $\sqrt{n/12}$, y comparemos los histogramas resultantes con $\phi$.

<!--en:c7f9cecc-->
En $n=1$ vemos la meseta plana de la uniforme, y en $n=2$ un triángulo pronunciado. Ya en $n=8$, el histograma sigue de cerca la campana gaussiana, y en $n=32$ ambas curvas son indistinguibles a la resolución del gráfico.

<!--en:90e00c2f-->
Sin embargo, el supuesto de varianza finita no puede suprimirse. Como vimos en la :numref:`sec_mdl-random_variables`, los promedios de muestras de Cauchy nunca se estabilizan por muchas muestras que promediemos, mientras que el promedio de $n$ gaussianas estándar sigue $\mathcal N(0,1/n)$ y se concentra estrechamente alrededor de cero.

<!--en:1d98deb6-->
**Ruido gaussiano y error cuadrático.** Cuando una red de regresión predice $\hat y$ y modela la etiqueta observada como $y\sim\mathcal N(\hat y,\sigma^2)$, la log-probabilidad negativa que asigna a $y$ es $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$. Salvo un factor de escala positivo y una constante aditiva, esta es la pérdida de error cuadrático (:numref:`subsec_normal_distribution_and_squared_loss`).

<!--en:6c4a1f43-->
### Laplace

<!--en:84a4d796-->
Como el error cuadrático crece de forma cuadrática, un residuo de $10$ recibe una penalización cien veces mayor que un residuo de $1$, lo que permite que un puñado de valores atípicos (outliers) desvíe notablemente el ajuste. Una pérdida que crece solo linealmente, el error absoluto, corresponde a una distribución de ruido con colas más pesadas (:numref:`subsec_linreg-loss-menu`).

<!--en:ec329098-->
Para construirla, tomemos un signo aleatorio equiprobable $S$ con $P(S=1)=P(S=-1)=\tfrac12$, junto con una variable exponencial independiente $E$ de media $b>0$ (tasa $1/b$), y definamos $X=\mu+SE$. Cuando $S=1$, $X$ queda por encima de $\mu$ con $X-\mu=E$, de modo que para $x>\mu$ la densidad es $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$. Por simetría, la misma expresión vale por debajo de $\mu$ si sustituimos $x-\mu$ por $|x-\mu|$. Esto da la distribución de *Laplace*:

<!--en:740a4a1a-->
Cada mitad de la distribución contiene la mitad de la masa de una exponencial. La densidad es simétrica en torno a $\mu$, forma un pico agudo en ese punto y decae exponencialmente a ambos lados.

<!--en:ccc86d24-->
**Media y varianza.** Ambos momentos se deducen de inmediato de $X=\mu+SE$. Por independencia, $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$, luego $\mathbb{E}[X]=\mu$. Y como $S^2=1$ siempre, la varianza es el segundo momento de la exponencial, $2/\lambda^2$ con $\lambda=1/b$:

<!--en:80fc47d2-->
**Ruido de Laplace y error absoluto.** Si una red de regresión modela la etiqueta como $y\sim\mathrm{Laplace}(\hat y,b)$, su log-probabilidad negativa es $-\log p(y)=|y-\hat y|/b+\log 2b$, que coincide con el error absoluto salvo un cambio de escala y una constante. Usada como distribución a priori sobre los pesos del modelo, la densidad de Laplace produce la penalización $\ell_1$ dada por $\|\mathbf w\|_1$ de Lasso :cite:`Tibshirani.1996`. Además, al ajustar un parámetro de localización $\mu$ a los datos $x_1,\dots,x_m$, maximizar la probabilidad de Laplace equivale a minimizar $\sum_i|x_i-\mu|$, mínimo que se alcanza en la mediana muestral. Mientras que un solo punto corrupto puede arrastrar la media muestral arbitrariamente lejos, desplaza la mediana a lo sumo una posición en el orden.

<!--en:7a17b1b5-->
**Colas.** La :numref:`fig_mdl-prob-continuous-pdfs` compara las densidades uniforme, gaussiana y de Laplace escaladas para tener la misma varianza. A igual varianza $\sigma^2=2b^2$, la probabilidad de que una variable de Laplace caiga a más de tres desviaciones estándar de su centro es $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$, frente a $0.0027$ para la gaussiana: aproximadamente cinco veces más masa en las colas.

<!--en:129b7ccf-->
![Tres densidades con varianza unitaria: la uniforme en $[-\sqrt{3},\sqrt{3}]$, la gaussiana estándar y la de Laplace con $b=1/\sqrt{2}$. (a) Densidades en escala lineal. (b) Las mismas densidades en escala logarítmica, donde la gaussiana es una parábola, la de Laplace forma dos rectas y la uniforme es una meseta plana que termina en $\pm\sqrt{3}$. Más allá de tres desviaciones estándar, la de Laplace concentra aproximadamente cinco veces la probabilidad de cola de la gaussiana.](../img/mdl-prob-continuous-pdfs.svg)

<!--en:708bcbc5-->
Verifiquemos esta comparación de colas directamente muestreando la distribución de Laplace a partir de su construcción (un signo aleatorio multiplicado por una exponencial) y contando con qué frecuencia las muestras superan las tres desviaciones estándar.

<!--en:09370717-->
Ambas varianzas muestrales se sitúan alrededor de $2$, mientras que las fracciones de cola más allá de tres desviaciones estándar resultan cercanas a $0.014$ y $0.003$.

<!--en:bfa39425-->
## La gaussiana multivariante

<!--en:33e12480-->
En el aprendizaje profundo, las magnitudes aleatorias rara vez son escalares: el ruido de una imagen, las representaciones latentes de un modelo generativo y las predicciones sobre un lote de entradas son todos vectores cuyas coordenadas interactúan entre sí. La gaussiana multivariante es la única distribución sobre vectores correlacionados que sigue siendo analíticamente tratable bajo casi cualquier operación de interés. Como ejemplo de referencia en esta sección, consideremos un par de coordenadas con varianza $2$ cada una y covarianza $1$:

<!--en:b03c987a-->
### Contornos y vectores propios

<!--en:8bfba234-->
La *gaussiana multivariante* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ sobre $\mathbb R^d$ se parametriza mediante un vector de medias $\boldsymbol\mu$ y una matriz de covarianza simétrica definida positiva $\boldsymbol\Sigma$. Su densidad es

<!--en:407dc20e-->
donde $|\boldsymbol\Sigma|$ denota el determinante de $\boldsymbol\Sigma$. Cuando $d=1$, esta expresión se reduce a la :eqref:`eq_mdl-gaussian_pdf`. Como $\mathbf x$ interviene en la densidad únicamente a través de la forma cuadrática del exponente, la densidad es constante sobre los conjuntos de nivel en los que esa forma cuadrática es constante. ¿Qué geometría tienen estos contornos?

<!--en:38b5c1ec-->
**El ejemplo de referencia a mano.** Tomemos $\boldsymbol\mu=\mathbf 0$ y rotemos los ejes de coordenadas $45^\circ$ hacia las coordenadas de suma y diferencia $u=(x_1+x_2)/\sqrt2$ y $w=(x_1-x_2)/\sqrt2$. Sus varianzas y su covarianza se obtienen directamente a partir de los elementos de $\boldsymbol\Sigma$:

<!--en:0f5e8c9f-->
En estas coordenadas rotadas, la matriz de covarianza es diagonal. Los nuevos ejes son precisamente los vectores propios $\mathbf v_1=(1,1)/\sqrt2$ y $\mathbf v_2=(1,-1)/\sqrt2$ de $\boldsymbol\Sigma$, con valores propios $\gamma_1=3$ y $\gamma_2=1$ (en efecto, $\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$).

<!--en:be61d7e7-->
**El caso general.** Por el teorema espectral, toda matriz simétrica admite una base ortonormal de vectores propios, $\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$ con $\mathbf V^\top\mathbf V=\mathbf I$, y el hecho de ser definida positiva garantiza que todo valor propio cumpla $\gamma_i>0$. Al pasar a las coordenadas propias $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$, la forma cuadrática se convierte en una sencilla suma ponderada de cuadrados:

<!--en:1b62ed1d-->
El conjunto de nivel donde esta suma vale $r^2$ es un elipsoide alineado con los vectores propios $\mathbf v_i$, cuyos semiejes tienen longitudes $r\sqrt{\gamma_i}$. Así, los contornos de cualquier gaussiana multivariante son elipsoides cuyos ejes principales son los vectores propios de $\boldsymbol\Sigma$, estirados en proporción a las desviaciones estándar $\sqrt{\gamma_i}$. En nuestro ejemplo de referencia, son elipses inclinadas $45^\circ$ con una relación de ejes $\sqrt3:1$ (:numref:`fig_mdl-prob-mvn-contours`, izquierda). Como $|\boldsymbol\Sigma|=\prod_i\gamma_i$, la densidad en $\mathbf u$ también se factoriza en un producto de $d$ gaussianas unidimensionales: a lo largo de las direcciones de los vectores propios, las coordenadas son independientes con varianzas $\gamma_i$. En el caso particular $\boldsymbol\Sigma=\sigma^2\mathbf I$, los contornos son esferas y las coordenadas originales ya son independientes.

<!--en:a32775dc-->
![La gaussiana bivariada de referencia con matriz de covarianza $\boldsymbol{\Sigma}$ de filas $(2, 1)$ y $(1, 2)$. (a) 400 muestras y tres contornos de densidad en los que la forma cuadrática del exponente vale $1$, $4$ y $9$. Los ejes de las elipses siguen los vectores propios de $\boldsymbol{\Sigma}$ con semiejes proporcionales a $\sqrt{\gamma_1} = \sqrt{3}$ y $\sqrt{\gamma_2} = 1$; las flechas $\mathbf{v}_1$ y $\mathbf{v}_2$ llegan hasta el contorno intermedio. (b) Al observar $x_2 = 2$ se corta la densidad a lo largo de la recta discontinua, lo que produce la densidad condicional $\mathcal{N}(1, \frac{3}{2})$ para $x_1$. En todos los cortes, las medias condicionales se alinean sobre $x_1 = x_2/2$ y la varianza condicional permanece fija en $3/2$.](../img/mdl-prob-mvn-contours.svg)

<!--en:42d5e5ab-->
Conviene advertir una salvedad desde el principio. En altas dimensiones, la intuición de baja dimensión de una campana concentrada cerca de la media puede resultar engañosa: un vector gaussiano estándar en $\mathbb R^d$ casi siempre tiene una norma cercana a $\sqrt d$, y dos realizaciones aleatorias independientes son casi ortogonales. Demostraremos ambos hechos en la :numref:`sec_mdl-concentration-generalization`.

<!--en:1913697b-->
### Transformaciones lineales y muestreo

<!--en:8502b00e-->
En la práctica, construimos con frecuencia nuevos vectores gaussianos a partir de otros ya existentes mezclando coordenadas o proyectando sobre un subespacio. Ambas operaciones son transformaciones lineales, y una razón clave de la gran comodidad de las gaussianas es que las transformaciones lineales preservan la gaussianidad. Primero lo demostramos para matrices cuadradas invertibles, que es todo lo que necesitamos para el muestreo; las proyecciones rectangulares vendrán en la subsección siguiente, una vez que demostremos que todo subvector de una gaussiana es también gaussiano.

<!--en:6e87cd8e-->
**Proposición (transformaciones lineales invertibles).** Sea $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ en $\mathbb R^d$, sea $\mathbf A$ una matriz invertible de $d\times d$ y sea $\mathbf b\in\mathbb R^d$. Entonces

<!--en:b647e172-->
**Demostración.** Por linealidad de la esperanza, la media y la covarianza indicadas se cumplen para cualquier distribución con segundos momentos finitos: $\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$ es igual a $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$. Solo falta comprobar que la densidad transformada es gaussiana. Por la fórmula de cambio de variables de la :numref:`sec_mdl-joint-distributions`, la densidad de $\mathbf y=\mathbf A\mathbf x+\mathbf b$ es $p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$. Al definir $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$, el exponente se reescribe como $-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$, mientras que el factor de normalización satisface $|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$. Por tanto, $p_{\mathbf y}$ es la densidad gaussiana con la media y la covarianza afirmadas. $\blacksquare$

<!--en:15c0f788-->
La invertibilidad es necesaria aquí. Si $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$, las dos coordenadas de salida son siempre idénticas y $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ es singular. El vector aleatorio resultante vive por completo sobre la recta $y_1=y_2$ y carece de densidad bidimensional en el plano.

<!--en:886ec9f6-->
**Muestreo mediante un factor matricial.** ¿Cómo extraemos muestras de $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ cuando el generador de números aleatorios solo produce normales estándar independientes? Apilamos $d$ realizaciones aleatorias independientes en $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$, cuya densidad conjunta es el producto de $d$ copias de $\phi$. Para cualquier matriz cuadrada $\mathbf L$ que cumpla $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$, la matriz $\mathbf L$ es necesariamente invertible (ya que $\boldsymbol\Sigma$ es definida positiva), y nuestra proposición garantiza que $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ es gaussiano con media $\boldsymbol\mu$ y covarianza $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$.

<!--en:5a35df12-->
En resumen, multiplicar por un factor matricial convierte ruido independiente en ruido correlacionado. Como $\mathbf x$ es una función suave y diferenciable de $\boldsymbol\mu$ y $\mathbf L$ para una realización aleatoria fija $\mathbf z$, esta misma construcción constituye el *truco de reparametrización* que permite a los autocodificadores variacionales retropropagar a través de capas estocásticas (:numref:`subsec_mdl-stochastic-gradient-estimators`). El factor más rápido de calcular es el *factor de Cholesky*: toda matriz simétrica definida positiva admite una única descomposición $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ donde $\mathbf L$ es triangular inferior con elementos diagonales positivos. En nuestro ejemplo de referencia, al igualar uno a uno los elementos de $\mathbf L\mathbf L^\top$ con los de $\boldsymbol\Sigma$ obtenemos $L_{11}=\sqrt2$, luego $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$ y, por último, $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$; en efecto, $L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$.

<!--en:dd2f97a5-->
Cualquier otro factor raíz cuadrada funciona igual de bien, como el factor propio $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$. Como muestra el ejercicio :exref:`ex_mdl-distributions-two-factors`, dos factores cualesquiera de una misma $\boldsymbol\Sigma$ solo difieren en una matriz ortogonal. En la práctica, los muestreadores de las bibliotecas difieren: muchos emplean el factor de Cholesky, mientras que `multivariate_normal` de NumPy utiliza por defecto un factor obtenido mediante la descomposición en valores singulares.

<!--en:a358c28c-->
En lugar de llamar a un muestreador de una biblioteca, implementemos directamente la receta de Cholesky para ver el mecanismo en acción y comprobar tanto la covarianza muestral como sus valores propios.

<!--en:d232ac58-->
El factor de Cholesky coincide con nuestro cálculo a mano, la covarianza empírica concuerda con $\boldsymbol\Sigma$ con un margen de aproximadamente $0.01$ y sus valores propios se sitúan cerca de $1$ y $3$.

<!--en:7ebbadcc-->
### Condicionamiento

<!--en:b71a714d-->
Con frecuencia observamos algunas coordenadas de un vector gaussiano y queremos inferir el resto. En nuestro ejemplo de referencia, si observamos $x_2=2$, ¿dónde deberíamos esperar que se sitúe $x_1$? Dividamos el vector en dos bloques $\mathbf x=(\mathbf x_1,\mathbf x_2)$ y particionemos su media y su covarianza de forma acorde:

<!--en:3cb47ec4-->
El truco detrás del condicionamiento gaussiano es geométrico y limpio: restar a $\mathbf x_1$ la predicción lineal de $\mathbf x_1$ a partir de $\mathbf x_2$. Lo que queda es un residuo que no aporta información alguna sobre $\mathbf x_2$.

<!--en:3d445012-->
**Proposición (residuo y marginal).** Sea $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Entonces el residuo $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ es independiente de $\mathbf x_2$, y la distribución marginal del segundo bloque es $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$.

<!--en:ff0701ca-->
**Demostración.** Como $\boldsymbol\Sigma_{22}$ es un bloque diagonal principal de una matriz definida positiva, es definida positiva y, por tanto, invertible. Por construcción, el residuo no está correlacionado con $\mathbf x_2$: $\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$. La transformación lineal $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ corresponde a la matriz cuadrada por bloques $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$, cuyo determinante es $1$, de modo que $(\mathbf r,\mathbf x_2)$ es conjuntamente gaussiano por nuestra proposición sobre transformaciones lineales invertibles. Como sus bloques de covarianza fuera de la diagonal se anulan ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), su matriz de covarianza es diagonal por bloques. En consecuencia, la covarianza inversa también es diagonal por bloques, la forma cuadrática del exponente se separa limpiamente en una función de $\mathbf r$ más una función de $\mathbf x_2$, y el determinante se factoriza como el producto de los determinantes de los dos bloques. Así pues, la densidad conjunta se factoriza en una densidad gaussiana en $\mathbf r$ multiplicada por una densidad gaussiana en $\mathbf x_2$: ambos bloques son independientes, y $\mathbf x_2$ tiene media $\boldsymbol\mu_2$ y covarianza $\boldsymbol\Sigma_{22}$. $\blacksquare$

<!--en:076fa17e-->
Toda la demostración se apoya en elegir $\mathbf B$ para que el residuo no esté correlacionado con $\mathbf x_2$. Como ventaja adicional, la segunda afirmación demuestra que cualquier subvector marginal de un vector gaussiano es a su vez gaussiano (para el primer bloque basta con intercambiar el orden de los bloques, lo cual es una transformación lineal invertible). Esto resuelve de inmediato el caso de las transformaciones lineales rectangulares que pospusimos antes.

<!--en:03dcaa03-->
**Corolario (matrices anchas).** Si $\mathbf A$ es una matriz de $m\times d$ con rango completo por filas $m\le d$ y $\mathbf b\in\mathbb R^m$, entonces $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$. En efecto, podemos ampliar $\mathbf A$ con $d-m$ filas adicionales para formar una matriz invertible de $d\times d$; su imagen de $\mathbf x$ es gaussiana, y $\mathbf A\mathbf x+\mathbf b$ es solo el primer bloque de esa imagen.

<!--en:3707674d-->
Condicionar en $\mathbf x_2$ resulta ahora inmediato. Como $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ y $\mathbf r$ es independiente de $\mathbf x_2$, fijar $\mathbf x_2$ solo desplaza la variable gaussiana $\mathbf r$ según el vector conocido $\mathbf B\mathbf x_2$. El residuo tiene media $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ y covarianza $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$, que es igual a $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$, de modo que $\mathbf x_1\mid\mathbf x_2$ es gaussiano con parámetros

<!--en:d0445f9f-->
Dos propiedades de la :eqref:`eq_mdl-mvn_conditional` llaman la atención: la media condicional es una función afín del bloque observado $\mathbf x_2$, y la covarianza condicional no depende en absoluto del valor observado. En nuestro ejemplo de referencia, $\mathbf B=\tfrac12$, de modo que observar $x_2=2$ produce una media condicional de $\tfrac12\cdot2=1$ y una varianza condicional de $2-1\cdot\tfrac12\cdot1=\tfrac32$. Así, $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$, lo que coincide con el corte horizontal en $x_2=2$ que muestra la :numref:`fig_mdl-prob-mvn-contours` (derecha).

<!--en:9e0349ad-->
Observemos que $\mathbf B$ es la matriz de regresión lineal que predice $\mathbf x_1$ a partir de $\mathbf x_2$: el múltiplo de $\mathbf x_2$ cuya resta deja una correlación nula. En una gaussiana multivariante, la esperanza condicional *es* regresión lineal leída directamente en la matriz de covarianza. Por su parte, la covarianza condicional, conocida en álgebra lineal como el *complemento de Schur* de $\boldsymbol\Sigma_{22}$ (:numref:`subsec_mdl-block-matrices`), nunca supera a $\boldsymbol\Sigma_{11}$, porque el término que se resta, $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$, es semidefinido positivo. Observar $x_2$ reduce la incertidumbre sobre $x_1$ de una varianza de $2$ a $\tfrac32$. Cuando $\mathbf x_2$ representa valores observados de una función desconocida y $\mathbf x_1$ sus valores en nuevas entradas de prueba, esta fórmula se convierte en la regresión por procesos gaussianos (:numref:`chap_gp`).

<!--en:84a0008c-->
Quien lea con atención puede objetar que una covarianza nula no implica en general independencia. Es cierto, y nuestra demostración se apoyó en algo más fuerte: que $(\mathbf r,\mathbf x_2)$ es *conjuntamente* gaussiano. Sin gaussianidad conjunta, la conclusión falla. Por ejemplo, sea $Z\sim\mathcal N(0,1)$ y sea $S$ un signo aleatorio equiprobable independiente. Entonces $SZ$ también es marginalmente $\mathcal N(0,1)$ y satisface $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$; sin embargo, $|SZ|=|Z|$, por lo que ambas variables son fuertemente dependientes.

<!--en:11eb9907-->
También podemos comprobar el condicionamiento gaussiano directamente sobre las muestras de Cholesky, sin usar ninguna fórmula matricial: basta con conservar las muestras cuyo $x_2$ quede a menos de $0.05$ de $2$, examinar la distribución de sus valores de $x_1$ y comprobar el residuo $r=x_1-\tfrac12x_2$.

<!--en:a57c03c8-->
Como predice la teoría, el residuo tiene una covarianza cercana a $0$ con $x_2$ y una varianza próxima a $\tfrac32$. Unas cuatro mil muestras caen dentro del corte, y sus valores de $x_1$ tienen una media cercana a $1$ y una varianza próxima a $\tfrac32$, en concordancia con $\mathcal N(1,\tfrac32)$.

<!--en:e7515d36-->
Quedan abiertas dos preguntas naturales. Primero, casi todas las distribuciones que vimos comparten una misma plantilla algebraica, que la :numref:`sec_mdl-exponential-family` aprovecha para unificar sus pérdidas, gradientes y actualizaciones conjugadas. Segundo, nuestro cálculo inicial de $715/8192$ supuso que la moneda era equilibrada; inferir un sesgo desconocido a partir de 13 lanzamientos y cuantificar la incertidumbre al respecto es el tema de la :numref:`sec_mdl-statistics`.

<!--en:30ac03ff-->
## Resumen

<!--en:ddb20b16-->
La tabla siguiente recoge las distribuciones introducidas en esta sección, en el
orden en que aparecieron. En las filas de la categórica y la multinomial, cada
realización aleatoria se representa como un vector one-hot, en correspondencia
con la forma en que la pérdida de entropía cruzada codifica las etiquetas de
clase.

<!--en:e75a183b-->
| Distribución | PMF o PDF | Media | Varianza | Supuesto del modelo |

<!--en:6fb87587-->
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | un resultado de sí/no |

<!--en:7a7423dc-->
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ ensayos independientes fijos, una sola $p$ |

<!--en:c7062a16-->
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | muchas oportunidades raras e independientes; la media iguala la varianza |

<!--en:1ab0176b-->
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | uno de $K$ resultados |

<!--en:908eb515-->
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ realizaciones aleatorias independientes fijas |

<!--en:32999ceb-->
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | valores equiprobables |

<!--en:75b73820-->
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | tasa constante de sucesos (sin envejecimiento) |

<!--en:31131b41-->
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | tiempo del $\alpha$-ésimo suceso ($\alpha$ entero) |

<!--en:0f1b0873-->
| $U(a,b)$ | $1/(b-a)$ en $[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ | intervalos de igual longitud equiprobables |

<!--en:46d836a1-->
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | suma de muchos pequeños efectos independientes, varianza finita |

<!--en:bb63a554-->
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | simétrica, colas exponenciales |

<!--en:b3814baf-->
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | coordenadas conjuntamente gaussianas |

<!--en:02c88fab-->
Otras distribuciones importantes aparecen en otros lugares de este capítulo: la
de Cauchy en la :numref:`sec_mdl-random_variables`, la log-normal en la
:numref:`sec_mdl-joint-distributions`, la beta y la de Dirichlet en la
:numref:`sec_mdl-exponential-family`, y la binomial negativa, la geométrica y la
$t$ de Student en los ejercicios
:exref:`ex_mdl-distributions-gamma-poisson-mixture`,
:exref:`ex_mdl-distributions-memoryless-converse` y
:exref:`ex_mdl-distributions-student-t`.

<!--en:a38d50f7-->
Una familia compacta de distribuciones modela las etiquetas y el ruido de la
mayoría de los sistemas de aprendizaje automático, y la log-probabilidad
negativa de cada distribución produce una pérdida de entrenamiento estándar.
Todas ellas surgen de un único lanzamiento de moneda mediante sumas, límites,
tiempos de espera, signos aleatorios o vectores correlacionados. Estas
construcciones proporcionan en pocas líneas la media, la varianza y el algoritmo
de muestreo de cada distribución. El teorema del límite central explica por qué
emerge la gaussiana siempre que se suman muchos pequeños efectos independientes
con varianza finita. Por último, las gaussianas multivariantes son cerradas bajo
transformaciones lineales y condicionamiento, donde condicionar un bloque
respecto a otro se reduce directamente a una regresión lineal.

<!--en:2294243a-->
## Ejercicios

<!--en:8c32e9de-->
1. **Mezcla gamma-Poisson.** Suponga que la propia tasa de Poisson es aleatoria,
   $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ con la densidad
   de la :eqref:`eq_mdl-gamma_pdf`, y que $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$.
    1. Use la ley de la esperanza total
       $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ y la ley
       de la varianza total

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       para calcular $\mathbb{E}[X]$ y $\textrm{Var}(X)$. Exprese la varianza en
       función de la media $m=\alpha/\beta$ y del parámetro de forma $\alpha$.
       ¿En qué límite de $\alpha$ y $\beta$ reaparece la distribución de
       Poisson?
    1. Demuestre que $X$ tiene la PMF *binomial negativa*

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       integrando respecto a $\lambda$ con ayuda de la constante de
       normalización gamma.
    1. Un conjunto de datos de recuentos tiene media muestral $2$ y varianza
       muestral $6$. Elija $\alpha$ y $\beta$ de modo que el modelo coincida con
       ambas. ¿Qué distribución con nombre propio resulta?
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

<!--en:d754c2e4-->
1. **Recíproco de la ausencia de memoria.** ● La distribución exponencial carece de
   memoria. Este problema demuestra el recíproco.
    1. Sea $X>0$ una variable aleatoria continua cuya función de supervivencia
       $G(t)=P(X>t)$ satisface $G(s+t)=G(s)\,G(t)$ para todos $s,t\ge0$.
       Demuestre que $G(t)=e^{-\lambda t}$ para algún $\lambda>0$. Comience por
       $G(1)$, extienda la fórmula a $t$ racional y luego use el hecho de que
       $G$ es no creciente. ¿Por qué $G(1)$ no puede ser ni $0$ ni $1$?
    1. Sea $X$ una variable con valores en $\{1,2,\dots\}$ que satisface
       $P(X>s+t\mid X>s)=P(X>t)$ para todos los enteros $s,t\ge0$. Demuestre que
       $X$ es geométrica, $P(X>t)=(1-p)^t$ para algún $p\in(0,1]$.
   :exlabel:`ex_mdl-distributions-memoryless-converse`

<!--en:df3f37e2-->
1. [extended] **Aparición en ráfagas de los recuentos de palabras.** ●●
   :citet:`Church.Gale.1995` observaron que los recuentos de palabras en un texto
   varían entre documentos más de lo que permite un modelo de Poisson, y que las
   mezclas de Poisson como la binomial negativa se ajustan mejor a ellos.
   Reproduzca este resultado a pequeña escala
   con *The Time Machine* (:numref:`sec_text-sequence`). Descargue el texto con
   `d2l.download(d2l.DATA_URL + 'timemachine.txt')`, conserve solo las letras
   como hace `d2l.TimeMachine._preprocess`, divídalo en palabras y corte la
   secuencia de palabras en fragmentos consecutivos de $L=500$ palabras, que
   harán las veces de documentos.
    1. Para cada una de las palabras «the», «and», «of», «time», «traveller»,
       «weena» y «morlocks», cuente sus apariciones en cada fragmento y calcule
       la razón entre la varianza muestral y la media muestral de los recuentos.
       ¿Qué razón predice un modelo de Poisson? ¿Qué palabras se desvían más de
       ella?
    1. Ajuste un modelo de Poisson y un modelo binomial negativo (problema
       :exref:`ex_mdl-distributions-gamma-poisson-mixture`b) a los recuentos de
       cada palabra por máxima verosimilitud, y compare las log-verosimilitudes
       maximizadas. Parametrice la binomial negativa mediante su media $m$ y su
       forma $\alpha$. El estimador de máxima verosimilitud de $m$ es la media
       muestral, por lo que solo $\alpha$ requiere una búsqueda unidimensional,
       por ejemplo, sobre una cuadrícula logarítmica.
    1. Para cada palabra, compare la fracción empírica de fragmentos que no
       contienen la palabra y la *adaptación* empírica $P(X\ge2\mid X\ge1)$ con
       las predicciones de ambos modelos ajustados. ¿Qué mide la adaptación y
       por qué un modelo de Poisson la subestima para un nombre como
       «traveller»?
    1. Repita (a) para longitudes de fragmento $L\in\{100,250,500,2000\}$.
       Suponga que la tasa de una palabra en un fragmento es $L$ veces una tasa
       por palabra extraída de una distribución gamma con forma fija. Use el
       problema :exref:`ex_mdl-distributions-gamma-poisson-mixture`a para
       predecir cómo crece con $L$ la razón entre varianza y media, y compare la
       predicción con sus mediciones.
   :exlabel:`ex_mdl-distributions-word-burstiness`

<!--en:b7d74877-->
1. **La distribución $t$ de Student como mezcla de escala gamma.** ● Una
   gaussiana cuya precisión (inversa de la varianza) es a su vez aleatoria tiene
   colas más pesadas que cualquier gaussiana. El resultado es la distribución
   $t$ de Student, que la :numref:`sec_mdl-statistics` emplea para la media de
   una muestra pequeña. Sea $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ con la
   densidad de la :eqref:`eq_mdl-gamma_pdf` (tanto la forma como la tasa iguales
   a $\nu/2$, para algún $\nu>0$), y sea $X\mid\tau\sim\mathcal N(\mu,1/\tau)$.
    1. Integre respecto a $\tau$ para demostrar que $X$ tiene la densidad

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       la *distribución $t$ de Student* con $\nu$ grados de libertad.
       *Sugerencia:* $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$
       para $a,c>0$.
    1. Demuestre que $p(x)$ decae como $|x|^{-(\nu+1)}$, de modo que
       $\mathbb{E}|X-\mu|^k$ es finito solo para $k<\nu$. ¿Qué distribución de
       la :numref:`sec_mdl-random_variables` corresponde al caso $\nu=1$?
    1. Demuestre que $\textrm{Var}(X)=\nu/(\nu-2)$ para $\nu>2$ mediante la ley
       de la varianza total,

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] Extraiga $10^5$ muestras para $\nu=3$ y $\mu=0$ mediante la receta
       de mezcla (primero $\tau$, luego $X$) y compare la fracción con $|X|>3$
       frente al valor $0.0027$ de la gaussiana. Después extraiga $10^4$ medias
       muestrales de 20 realizaciones aleatorias cada una y compare su
       desviación estándar con $\sqrt{3/20}$.
   :exlabel:`ex_mdl-distributions-student-t`

<!--en:7be2d800-->
1. **Dos factores de una misma covarianza.** ● Sea
   $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$.
    1. Calcule a mano el factor de Cholesky $\mathbf L$ y el factor propio
       $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$
       a partir de los vectores propios y valores propios hallados en el texto.
       Verifique que $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$.
    1. Demuestre que cualesquiera dos factores invertibles con
       $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ satisfacen
       $\mathbf M_2=\mathbf M_1\mathbf Q$ con $\mathbf Q$ ortogonal (*sugerencia:*
       defina $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$). ¿Cuál es la distribución
       de $\mathbf Q\mathbf z$ para $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$?
       Concluya que $\boldsymbol\mu+\mathbf M_1\mathbf z$ y
       $\boldsymbol\mu+\mathbf M_2\mathbf z$ tienen la misma distribución.
    1. *Blanqueamiento.* Demuestre que $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$
       tiene covarianza $\mathbf I$ cuando
       $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$. Explique por
       qué calcular $\mathbf z$ para un vector $\mathbf x$ requiere unas $d^2$
       operaciones una vez conocida $\mathbf L$, frente a unas $d^3/3$ para
       calcular $\mathbf L$.
    1. [code] Muestree $10{,}000$ puntos con cada factor, imprima ambas
       covarianzas empíricas, blanquee las muestras de Cholesky mediante la
       resolución de un sistema triangular e imprima la covarianza del resultado.
   :exlabel:`ex_mdl-distributions-two-factors`

<!--en:a7502904-->
1. **Superposición, adelgazamiento y orden de las llegadas.** ● A un servidor
   llegan peticiones desde dos fuentes independientes, que son procesos de
   Poisson con tasas $\lambda_1$ y $\lambda_2$.
    1. Demuestre que el flujo combinado es un proceso de Poisson con tasa
       $\lambda_1+\lambda_2$. Use el enfoque de partición en subintervalos o
       demuestre mediante el teorema del binomio que la suma de recuentos
       independientes $\mathrm{Poisson}(\lambda_1)$ y
       $\mathrm{Poisson}(\lambda_2)$ sigue una distribución
       $\mathrm{Poisson}(\lambda_1+\lambda_2)$.
    1. Cada petición de un proceso de tasa $\lambda$ se registra de forma
       independiente con probabilidad $q$. Demuestre que las peticiones
       registradas forman un proceso de Poisson con tasa $q\lambda$: condicione
       respecto al número de peticiones y sume una binomial sobre una Poisson.
       Con $\lambda=4$ por minuto y $q=\tfrac14$, ¿cuál es la probabilidad de
       que en un minuto no se registre nada?
    1. Dado que cayeron exactamente $n$ sucesos en $[0,t]$, demuestre que sus
       instantes tienen la distribución de $n$ realizaciones aleatorias
       independientes de $U(0,t)$, ordenadas. Use la partición en
       subintervalos: cada subintervalo tiene la misma probabilidad de contener un
       suceso.
    1. [code] Simule un proceso de tasa $4$ durante $1{,}000$ minutos mediante
       intervalos exponenciales, aplíquele adelgazamiento con $q=\tfrac14$ y
       compruebe que los recuentos adelgazados por minuto tienen media y
       varianza cercanas a $1$. Recoja las posiciones dentro del minuto de los
       sucesos ocurridos en minutos con exactamente tres sucesos y compruebe que
       su histograma es plano.
   :exlabel:`ex_mdl-distributions-poisson-process`

<!--en:d9980e62-->
1. **Covarianza de la multinomial.** ● Escriba el vector de recuentos
   multinomial como $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$, una suma de $n$
   vectores one-hot independientes con $P(Y_i=k)=p_k$.
    1. Demuestre que $\mathbb{E}[\mathbf e_Y]=\mathbf p$ y
       $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$,
       y por tanto que $\mathbb{E}[\mathbf x]=n\mathbf p$ y
       $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$.
       Deduzca $\textrm{Var}(x_k)=np_k(1-p_k)$ y
       $\textrm{Cov}(x_j,x_k)=-np_jp_k$ para $j\ne k$. ¿Por qué son negativas
       todas las covarianzas?
    1. Demuestre que $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$, y explíquelo
       a partir de la restricción $\sum_kx_k=n$.
    1. Para 12 lanzamientos de un dado equilibrado, calcule $\textrm{Var}(x_k)$,
       $\textrm{Cov}(x_j,x_k)$ y la correlación entre dos recuentos.
    1. Demuestre que $x_k$ por sí solo sigue una distribución
       $\mathrm{Binomial}(n,p_k)$ agrupando las otras $K-1$ clases en una sola.
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

<!--en:8086baee-->
[Discusiones](https://d2l.discourse.group/t/417)

<!--en:b338af67-->
[Discusiones](https://d2l.discourse.group/t/1098)

<!--en:be82cb5b-->
[Discusiones](https://d2l.discourse.group/t/1099)

<!--en:be82cb5b-2-->
[Discusiones](https://d2l.discourse.group/t/1099)

<!--en:2f695721-->
Distribuciones de probabilidad habituales: de un lanzamiento de moneda a la gaussiana multivariante<br>**Bernoulli y binomial · Poisson y exponencial · categórica y softmax · gaussiana y CLT · Laplace · gaussiana multivariante y condicionamiento**

<!--en:9b8b90e5-->
::: {.slide title="Cada pérdida de entrenamiento es una distribución de probabilidad"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:be0e89da-->
- **Pérdida = log-verosimilitud negativa:** Toda red predictiva elige implícitamente una distribución $p(y \mid \hat{y})$ para sus valores objetivo y minimiza $-\log p(y \mid \hat{y})$.

<!--en:a8f5d9d7-->
- **Cuatro parejas canónicas:** Bernoulli $\to$ entropía cruzada binaria; categórica $\to$ entropía cruzada multiclase; gaussiana $\to$ error cuadrático ($L_2$); Laplace $\to$ error absoluto ($L_1$).

<!--en:a83a377c-->
- **Más allá de las predicciones puntuales:** Especificar mal la varianza (p. ej., Poisson en recuentos con ráfagas) vuelve peligrosamente estrechos los intervalos de confianza.

<!--en:9ffb2dc0-->
::: {.slide title="Un lanzamiento de moneda genera todo el árbol familiar"}

<!--en:fd45406e-->
[Linaje generativo]{.kicker}

<!--en:a7d556f8-->
- Cada distribución de esta sección se construye a partir de un único lanzamiento $\mathrm{Bernoulli}(p)$:
  - **Suma finita de $n$ lanzamientos:** $\mathrm{Binomial}(n, p)$.
  - **Límite de sucesos raros ($n \to \infty, np \to \lambda$):** $\mathrm{Poisson}(\lambda)$.
  - **Tiempo de espera en un flujo de Poisson:** $\mathrm{Exp}(\lambda)$ (llegada $1$) y $\mathrm{Gamma}(k, \lambda)$ ($k$-ésima llegada).
  - **Signo aleatorio $\times$ exponencial:** $\mathrm{Laplace}(\mu, b)$.
  - **Suma estandarizada ($n \to \infty$):** $\mathcal{N}(\mu, \sigma^2)$ (CLT) y vector correlacionado $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$.

<!--en:cba8f502-->
::: {.slide title="Cuatro distribuciones discretas en los ejemplos del capítulo"}

<!--en:b03fd427-->
[Funciones de masa de probabilidad discretas]{.kicker}

<!--en:1a809f7e-->
- Una PMF discreta asigna masa $P(X = k) \ge 0$ a resultados numerables con $\sum_k P(X = k) = 1$:
  1. **$\mathrm{Bernoulli}(9/13)$:** Un lanzamiento acorde con la frecuencia empírica de la moneda ($0.692$ frente a $0.308$).
  2. **$\mathrm{Binomial}(13, 1/2)$:** Número de caras en $13$ lanzamientos equilibrados, con máximo en $6$ y $7$ ($\mu = 6.5$).
  3. **$\mathrm{Poisson}(4)$:** Peticiones a un servidor web por minuto a tasa $\lambda = 4$, sin cota superior en $\{0, 1, 2, \dots\}$.
  4. **$\mathrm{Categorical}(\mathbf{p})$:** Distribución softmax de cuatro clases a partir de los logits $\mathbf{z} = (2, 1, 0.1, -1)$.

<!--en:cae9762b-->
::: {.slide title="Distribución de Bernoulli: un ensayo binario"}

<!--en:de672da8-->
[Resultado único 0/1]{.kicker}

<!--en:8c815701-->
- **Momentos mediante $X^2 = X$:** $\mathbb{E}[X] = p$ y $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$.

<!--en:a3f3d9ce-->
- **Parábola de la varianza:** $\mathrm{Var}(X) = p(1-p)$ se anula en $p \in \{0, 1\}$ y alcanza el máximo en **$1/4 = 0.25$** para una moneda equilibrada ($p = 1/2$), frente a $0.213$ en $p = 9/13$.

<!--en:2abed7fc-->
::: {.slide title="Distribución binomial: recuento de caras en n lanzamientos"}

<!--en:bfc2813e-->
[Suma de ensayos de Bernoulli independientes]{.kicker}

<!--en:6c7af69d-->
- **Estructura combinatoria:** $\binom{n}{k}$ ordenaciones distintas de $k$ caras y $n-k$ cruces, cada una con probabilidad $p^k(1-p)^{n-k}$.

<!--en:10f63352-->
- **Momentos a partir de $X = \sum_{i=1}^n X_i$:** $\mathbb{E}[X] = np$ y, por independencia, $\mathrm{Var}(X) = np(1 - p)$ (si los $13$ lanzamientos copiaran un solo lanzamiento equilibrado, la varianza aumentaría $13\times$, de $3.25$ a $42.25$).

<!--en:ea1cb172-->
::: {.slide title="Evaluación binomial sin factoriales mediante cocientes"}

<!--en:bca767b1-->
[Estabilidad numérica y unimodalidad]{.kicker}

<!--en:ff27ced0-->
Evaluar $n!$ provoca desbordamiento en punto flotante de 64 bits para $n > 170$. Tomar el cociente de probabilidades consecutivas cancela todos los factoriales:

<!--en:f88bc5b9-->
- **Significado combinatorio y máximo:** A partir de $k$ caras, cualquiera de las $n - k$ cruces puede pasar a cara de $k + 1$ formas equivalentes; el cociente supera $1$ si y solo si $k + 1 < (n + 1)p$, lo que demuestra que la binomial asciende hasta un único máximo cerca de $np$.

<!--en:5b7de97d-->
::: {.slide title="Evaluación binomial sin factoriales mediante cocientes (cont.)"}

<!--en:bca767b1-2-->
[Estabilidad numérica y unimodalidad]{.kicker}

<!--en:11435805-->
::: {.slide title="Ley de los sucesos raros: de la binomial a la de Poisson"}

<!--en:3d389bf4-->
[Recuentos sin cota en tiempo continuo]{.kicker}

<!--en:695c476e-->
- **Partición del tiempo continuo:** Dividir un minuto en $n$ subintervalos diminutos con probabilidad de llegada $p_n = \lambda/n$; cuando $n \to \infty$, $(1 - \lambda/n)^n \to e^{-\lambda}$ y $\binom{n}{k}n^{-k} \to 1/k!$.

<!--en:8b94319b-->
- **Media igual a varianza:** Para $X \sim \mathrm{Poisson}(\lambda)$, $\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$.

<!--en:cb872ee5-->
::: {.slide title="Convergencia al límite de Poisson y sobredispersión"}

<!--en:557274fa-->
[Velocidad de aproximación y diagnóstico del modelo]{.kicker}

<!--en:c4d45977-->
- **Velocidad de convergencia:** La distancia de variación total $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ disminuye como $O(1/n)$ ($0.056$ en $n=20$ $\to$ $0.010$ en $n=100$ $\to$ $0.001$ en $n=1000$).

<!--en:781a7b13-->
- **Tráfico del servidor a $\lambda = 4\text{ req/min}$:**
  - Minuto en silencio: $P(X = 0) = e^{-4} \approx 0.0183$.
  - Recuento máximo: $P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$.
  - Ráfaga ($\ge 10$): $P(X \ge 10) \approx 0.008$.

<!--en:45b7e73b-->
- **Diagnóstico de sobredispersión:** Si la varianza empírica de los recuentos supera la media ($\mathrm{Var} \gg \mathbb{E}$), las tasas de llegada fluctúan o se agrupan (usar en su lugar una mezcla gamma-Poisson o binomial negativa).

<!--en:3e8061e0-->
::: {.slide title="Distribuciones categórica, softmax y multinomial"}

<!--en:3b9f66dc-->
[Etiquetas multiclase y recuentos de tokens]{.kicker}

<!--en:475605e7-->
Un clasificador de $K$ clases o un modelo de lenguaje generaliza la moneda de Bernoulli a $K$ resultados:

<!--en:a13991bc-->
- **Categórica y softmax ($n = 1$ realización aleatoria):** Transforma logits sin restricciones $\mathbf{z} \in \mathbb{R}^K$ en probabilidades $P(X = k) = p_k$:
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$

<!--en:7b1f2f5f-->
- **Uniforme discreta ($\mathrm{Unif}\{1, \dots, n\}$):** $p_k = 1/n$ tiene media $\frac{n+1}{2}$ y varianza $\frac{n^2 - 1}{12}$ ($3.5$ y $\frac{35}{12}$ para un dado).

<!--en:9ac16832-->
- **Multinomial ($n$ realizaciones aleatorias independientes):** El vector de recuentos $\mathbf{x} = (x_1, \dots, x_K)$ con $\sum_k x_k = n$ tiene PMF $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$, media $n\mathbf{p}$ y covarianza $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ (elementos fuera de la diagonal $-np_j p_k < 0$).

<!--en:b6cea9aa-->
Evaluación de la función softmax en los logits $\mathbf{z} = (2, 1, 0.1, -1)$ y comprobación de las frecuencias en $10{,}000$ realizaciones aleatorias:

<!--en:fa812af6-->
::: {.slide title="Proceso de Poisson y tiempos de espera exponenciales"}

<!--en:750d1371-->
[Recuentos en ventanas frente a intervalos entre llegadas]{.kicker}

<!--en:a9f0bcf8-->
- En un **proceso de Poisson** en tiempo continuo de tasa $\lambda$, el recuento en cualquier ventana de longitud $t$ es $N(t) \sim \mathrm{Poisson}(\lambda t)$.

<!--en:5d6b5cb8-->
- **Dualidad fundamental:** El tiempo de espera $T$ hasta la primera petición supera $t$ *si y solo si* llegan cero peticiones en $[0, t]$:
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$

<!--en:bfa4e218-->
- Al derivar $F(t) = 1 - e^{-\lambda t}$ se obtiene la **distribución exponencial** $T \sim \mathrm{Exp}(\lambda)$:
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$

<!--en:d5e3c356-->
- Con $\lambda = 4\text{/min}$: la espera media es $15\text{ s}$, mientras que la espera mediana $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ es $10.4\text{ s}$.

<!--en:1ac8de18-->
::: {.slide title="Ausencia de memoria, esperas gamma y muestreo"}

<!--en:cf2d394f-->
[Verificación de flujos en tiempo continuo]{.kicker}

<!--en:456df775-->
- **Ausencia de memoria:** El tiempo ya esperado $s$ no aporta información sobre la espera restante $t$:
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$

<!--en:16ff41d5-->
- **Instante de la $k$-ésima llegada ($T_k \sim \mathrm{Gamma}(k, \lambda)$):** Como $T_k > t \iff N(t) \le k - 1$, derivar $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ produce una suma telescópica que da la **densidad gamma** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ con media $\frac{\alpha}{\beta}$ y varianza $\frac{\alpha}{\beta^2}$.

<!--en:b7421a70-->
- **Muestreo por transformada inversa ($T = -\log(1 - U)/\lambda$):** Escribir $1 - U$ en lugar de $U \in [0, 1)$ evita $-\log(0) = \infty$:

<!--en:19f004aa-->
::: {.slide title="La distribución uniforme continua"}

<!--en:27d66424-->
[Densidad constante y momentos]{.kicker}

<!--en:25a1fdc5-->
- **Varianza por centrado:** Trasladar $[a, b]$ a $[-c, c]$ con $c = (b-a)/2$ da $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$.

<!--en:45814418-->
- **Casos de referencia:** $U(0, 1)$ tiene varianza $1/12$; $U(-\sqrt{3}, \sqrt{3})$ tiene media $0$ y varianza unitaria $1$.

<!--en:29240674-->
::: {.slide title="Del cociente binomial a la parábola gaussiana"}

<!--en:6de538bf-->
[Deducción de De Moivre-Laplace]{.kicker}

<!--en:74154de4-->
¿Qué forma adopta $\mathrm{Binomial}(n, p)$ cerca de su media $np$? Fijar $q = 1 - p$, medir el recuento $k = np + x$ por su desplazamiento $x$ respecto a la media y tomar el logaritmo del cociente sucesivo con $\log(1 + \epsilon) \approx \epsilon$:

<!--en:35623e71-->
- **Pendiente lineal $\implies$ log-probabilidad parabólica:** Como cada paso unitario en $x$ cambia $\log P$ en $-\frac{x}{npq}$, sumar los pasos integra a la parábola $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$, es decir, $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$:

<!--en:a23c295f-->
::: {.slide title="Normalización, momentos y pérdida cuadrática de la gaussiana"}

<!--en:3f337f25-->
[El truco de la integral en coordenadas polares]{.kicker}

<!--en:8e47c401-->
Para normalizar la densidad gaussiana estándar $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$, se evalúa $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$ elevándola al cuadrado en una integral 2D y pasando a coordenadas polares $(x, y) = (r\cos\theta, r\sin\theta)$ con $dx\,dy = r\,dr\,d\theta$:

<!--en:44758ccc-->
- **Varianza unitaria por partes ($u = x, dv = xe^{-x^2/2}dx$):**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$

<!--en:35df7c38-->
- **Gaussiana general $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$:** El cambio de variables da $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$, cuya log-verosimilitud negativa $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ es la **pérdida de error cuadrático**.

<!--en:2b65336f-->
::: {.slide title="El teorema del límite central en acción"}

<!--en:bc50bf4c-->
[Convergencia universal de sumas estandarizadas]{.kicker}

<!--en:fe29a608-->
- **Teorema del límite central (CLT):** Para *cualquier* sucesión i.i.d. $X_1, X_2, \dots$ con media $\mu$ y varianza finita $0 < \sigma^2 < \infty$, la suma estandarizada $S_n = \sum_{i=1}^n X_i$ converge en distribución a $\mathcal{N}(0, 1)$:
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$

<!--en:cd32a8f3-->
- **Uniformes convertidas en gaussianas:** Una sola $U(0, 1)$ ($n=1$) es una caja plana; $n=2$ es un triángulo; en $n=8$ y $n=32$, la suma estandarizada resulta visualmente indistinguible de $\phi(y)$.

<!--en:5fb95017-->
- **Por qué la varianza finita es indispensable:** Las muestras de Cauchy ($\sigma^2 = \infty$) nunca convergen al promediarlas.

<!--en:8d930244-->
::: {.slide title="Distribución de Laplace, pérdida L1 y colas pesadas"}

<!--en:c946b0c7-->
[Un signo aleatorio por una exponencial]{.kicker}

<!--en:4cce817e-->
- **Construcción:** Multiplicar un signo equiprobable independiente $S \in \{\pm 1\}$ por una exponencial $E \sim \mathrm{Exp}(1/b)$ y desplazar en $\mu$ para obtener $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$:
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$

<!--en:ec09f75f-->
- **Momentos a partir de $X = \mu + SE$:** Como $S^2 = 1$ y $\mathbb{E}[S] = 0$, se obtiene $\mathbb{E}[X] = \mu$ y $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$.

<!--en:f5c419c5-->
- **Papel en el aprendizaje profundo:**
  - La log-densidad negativa es la **pérdida $L_1$ / MAE** $|y - \hat{y}|/b$ (minimizada por la mediana muestral, robusta ante valores atípicos).
  - Como distribución a priori sobre los pesos, produce la **regularización $\ell_1$ de Lasso** $\|\mathbf{w}\|_1$.

<!--en:9c7f896b-->
::: {.slide title="Simulación de la masa de cola: Laplace frente a gaussiana"}

<!--en:a7c77eb4-->
[Cinco veces más probabilidad más allá de 3σ]{.kicker}

<!--en:bfbc0379-->
A igual varianza $\sigma^2 = 2b^2$, la cola de Laplace decae como $e^{-|x|/\sigma \cdot \sqrt{2}}$ en lugar de $e^{-x^2/(2\sigma^2)}$, y concentra $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ más allá de $3\sigma$ frente a $0.27\%$ en una gaussiana ($5.3\times$ más pesada):

<!--en:9164cba8-->
**Por qué la pérdida cuadrática es sensible a los valores atípicos:** En un valor atípico a $10\sigma$, la NLL gaussiana impone una penalización de $\frac{1}{2}(10)^2 = 50$, mientras que la NLL de Laplace impone $10\sqrt{2} \approx 14.1$ con un gradiente constante y acotado $\pm 1/b$.

<!--en:44c3b3bf-->
::: {.slide title="La gaussiana multivariante y sus elipsoides propios"}

<!--en:ecbd6f93-->
[Geometría de vectores aleatorios correlacionados]{.kicker}

<!--en:be38eb99-->
- Un vector $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ en $\mathbb{R}^d$ con covarianza simétrica definida positiva $\boldsymbol{\Sigma} \succ \mathbf{0}$ tiene densidad:
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$

<!--en:b106d2f5-->
- **Diagonalización espectral:** Escribir $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ y rotar a $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$ desacopla el exponente en gaussianas 1D independientes:
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$

<!--en:32141a56-->
- **Ejemplo de referencia $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$:** Los vectores propios $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ tienen valores propios $\gamma_1 = 3, \gamma_2 = 1$ (elipse a $45^\circ$ con semiejes $\propto \sqrt{3} : 1$).

<!--en:a6967033-->
::: {.slide title="Transformaciones lineales y reparametrización de Cholesky"}

<!--en:35e909a0-->
[Cierre afín y muestreo de vectores correlacionados]{.kicker}

<!--en:8194fac0-->
**Proposición (cierre afín):** Si $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ en $\mathbb{R}^d$ y $\mathbf{A} \in \mathbb{R}^{m \times d}$ tiene rango completo por filas $m \le d$, entonces

<!--en:b9c84239-->
- **Muestreo mediante factorización de Cholesky ($\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$):** Extraer ruido normal estándar $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ y definir $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$, donde $\mathbf{L}$ es triangular inferior ($\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$). Para $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$.

<!--en:b91e9ff2-->
- **Truco de reparametrización en los VAE:** Como $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ es diferenciable respecto a $\boldsymbol{\mu}$ y $\mathbf{L}$ para un $\mathbf{z}$ fijo, los gradientes se retropropagan de forma limpia a través de capas gaussianas estocásticas.

<!--en:5ee5b552-->
::: {.slide title="Condicionar una gaussiana es regresión lineal"}

<!--en:119817a3-->
[Truco del residuo ortogonal y complemento de Schur]{.kicker}

<!--en:c90005d8-->
Particionar $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ con media $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$ y covarianza por bloques $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$. Elegir la matriz de regresión $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$ para que el residuo $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ no esté correlacionado con $\mathbf{x}_2$:

<!--en:c7847108-->
- Como $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ y $\mathbf{r} \perp \mathbf{x}_2$, condicionar en $\mathbf{x}_2$ solo desplaza $\mathbf{r}$ en $\mathbf{B}\mathbf{x}_2$, lo que da $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$:
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$

<!--en:672eaee2-->
- **Ejemplo de referencia ($x_2 = 2$, $B = 1/2$):** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$:

<!--en:2af70ca3-->
::: {.slide title="Repaso de conceptos: esperas de Poisson, CLT y condicionamiento"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:10d327ba-->
Poner a prueba la intuición con tres cálculos del catálogo de distribuciones:

<!--en:7d8a7109-->
1. **Recuentos de Poisson frente a esperas exponenciales:** Las peticiones llegan con una tasa de Poisson de $\lambda = 4$ por minuto. ¿Cuál es la probabilidad de un minuto sin peticiones ($0$ peticiones) y cuál es la probabilidad de esperar más de $30$ segundos ($t = 0.5\text{ min}$) por la siguiente petición?

<!--en:77c42351-->
2. **Condicionamiento de una gaussiana bivariada:** Sea $(X_1, X_2)$ conjuntamente gaussiano con media $\mathbf{0}$, varianzas unitarias $\Sigma_{11} = \Sigma_{22} = 1$ y correlación $\rho \in (-1, 1)$. ¿Cuál es la distribución condicional $X_1 \mid X_2 = x_2$?

<!--en:cb72c487-->
3. **Por qué importa la gaussianidad conjunta:** Si $Z \sim \mathcal{N}(0, 1)$ y $S \in \{\pm 1\}$ es un signo aleatorio equiprobable, tanto $Z$ como $Y = SZ$ son marginalmente $\mathcal{N}(0, 1)$ con $\mathrm{Cov}(Y, Z) = 0$. ¿Por qué $Y \mid Z = 2$ no sigue una distribución $\mathcal{N}(0, 1)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:276a51a7-->
1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$. Esperar más de $t = 0.5\text{ min}$ equivale al suceso $N(0.5) = 0$, cuya probabilidad es $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$.

<!--en:396a46e8-->
2. Aquí $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$, de modo que **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**. La varianza condicional $1 - \rho^2$ nunca depende del valor observado $x_2$.

<!--en:2ab5d2ab-->
3. $(Y, Z)$ **no es conjuntamente gaussiano** (toda la masa recae sobre las dos rectas $y = \pm z$). Dado $Z = 2$, $Y$ solo puede tomar los valores $+2$ o $-2$, cada uno con probabilidad $1/2$.

<!--en:67b33aaf-->
::: {.slide title="Resumen: distribuciones de probabilidad discretas"}

<!--en:ef6e3502-->
[Ideas clave (parte I)]{.kicker}

<!--en:943ea4fc-->
| Distribución | Función de masa $P(X = k)$ | Media $\mathbb{E}[X]$ | Varianza $\mathrm{Var}(X)$ | Papel en el aprendizaje profundo y el modelado |

<!--en:b9c61cb7-->
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$, $x \in \{0,1\}$ | $p$ | $p(1-p)$ | Clasificación binaria y entropía cruzada binaria |

<!--en:48830141-->
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | Predicciones correctas en un conjunto de prueba de $n$ ejemplos |

<!--en:336d67b6-->
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$, $k \ge 0$ | $\lambda$ | $\lambda$ | Recuentos de llegadas de sucesos raros y regresión de recuentos |

<!--en:fd11187a-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$ (one-hot) | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Softmax multiclase y predicción de tokens en los LLM |

<!--en:6ef7d960-->
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | Histogramas de bolsa de palabras y recuentos por clase |

<!--en:6786601f-->
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | Indexación aleatoria y barajado de minilotes |

<!--en:57f100db-->
::: {.slide title="Resumen: distribuciones de probabilidad continuas"}

<!--en:5327d7c2-->
[Ideas clave (parte II)]{.kicker}

<!--en:3025ad6c-->
| Distribución | Densidad $p(x)$ | Media $\mathbb{E}[X]$ | Varianza $\mathrm{Var}(X)$ | Papel en el aprendizaje profundo y el modelado |

<!--en:2e59a659-->
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$ ($t \ge 0$) | $1/\lambda$ | $1/\lambda^2$ | Tiempos de espera sin memoria entre llegadas |

<!--en:812c730e-->
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$ ($t > 0$) | $\alpha/\beta$ | $\alpha/\beta^2$ | Suma de $\alpha$ esperas; distribución a priori conjugada para tasas |

<!--en:3a1d254b-->
| **$\mathrm{Unif}(a, b)$** | $\frac{1}{b-a}$ en $[a, b]$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | Base del generador de números aleatorios para el muestreo por transformada inversa |

<!--en:64f79db8-->
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | Límite del teorema del límite central, pérdida de error cuadrático e inicialización de pesos |

<!--en:b5df4e2b-->
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | Pérdida robusta $L_1$ / MAE y dispersidad $\ell_1$ de Lasso |

<!--en:b93e8bfa-->
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | Reparametrización de Cholesky en los VAE y condicionamiento de procesos gaussianos |
