<!--en:56381601-->
# Distribuciones conjuntas y transformaciones

<!--en:2474da82-->
En la :numref:`sec_mdl-random_variables` redujimos nuestro dardo en un tablero de radio $1$ a un solo número: su distancia $R$ al centro, que tiene densidad $2r$. Sin embargo, un dardo cae en realidad en un punto, con una coordenada horizontal $X$ y una coordenada vertical $Y$. La mayoría de las magnitudes que modelamos en aprendizaje automático se presentan en grupos así. Una imagen consta de miles de píxeles cuyos valores dependen entre sí, y todo problema de aprendizaje supervisado empareja una entrada con un valor objetivo. Conocer la densidad de cada variable por separado no basta, porque las densidades individuales no dicen nada sobre cómo varían juntas.

<!--en:15bbcff8-->
Dos preguntas nos guían en esta sección. La primera es qué información aporta una variable sobre otra. Si el dardo cae cerca de la parte superior del tablero, en $Y=0.9$, entonces $X$ debe situarse a una distancia de como máximo $0.44$ de la línea central, de modo que observar $Y$ sin duda aporta información sobre $X$. Sin embargo, por sorprendente que parezca, veremos que la mejor estimación puntual para $X$ sigue siendo $0$ sea cual sea $Y$, y que la covarianza entre ambas coordenadas es cero. Dependencia, predictibilidad y correlación son tres ideas distintas, y necesitamos la densidad conjunta del par para distinguirlas. La segunda pregunta es qué le ocurre a una densidad cuando transformamos una variable aleatoria, como cuando una capa de una red neuronal actúa sobre su entrada o un muestreador moldea ruido uniforme. Ya vimos que la distancia del dardo puede generarse como $R=\sqrt U$ a partir de una variable uniforme $U$, y extraer la raíz cuadrada convierte una densidad plana en la densidad lineal $2r$. Queda claro que una transformación hace con una densidad mucho más que reetiquetar su eje.

<!--en:b591a8fe-->
Tres resultados de esta sección tendrán el mayor peso más adelante en el libro: la ley de la varianza total (:eqref:`eq_mdl-tower`), la media condicional como el mejor predictor de error cuadrático (:eqref:`eq_mdl-best_predictor`) y la fórmula de cambio de variables (:eqref:`eq_mdl-cov_density`). La matriz de covarianza y la observación geométrica de que una correlación es un coseno pueden omitirse sin problema en una primera lectura.

<!--en:e6724ecb-->
## Densidades conjuntas y condicionales

<!--en:a253ea56-->
Todo lo que podríamos querer saber sobre un par de variables aleatorias continuas queda recogido en una sola función de dos argumentos. Definamos esa función y veamos después cómo extraer de ella tres cantidades esenciales: la distribución de una coordenada por sí sola, la distribución de una coordenada una vez observada la otra y la media de una dada la otra, que es lo que estima un modelo de regresión.

<!--en:1debf484-->
### Densidades conjuntas y marginales

<!--en:fcbb61a4-->
Así como una densidad unidimensional mide la probabilidad por unidad de longitud en intervalos cortos, su equivalente bidimensional mide la probabilidad por unidad de área en cuadrados pequeños. La *densidad conjunta* (en inglés, joint density) $p_{X,Y}$ de un par $(X,Y)$ da la probabilidad de caer en un cuadrado pequeño de lado $\epsilon$ en $(x,y)$ aproximadamente como el producto de su área por la densidad,

<!--en:cd5b1892-->
Como en una dimensión, cubrir una región $\mathcal D$ del plano con tales cuadrados conduce a la propiedad que tomamos como definición formal: $p_{X,Y}\ge0$ y $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$, de modo que el volumen total bajo la densidad conjunta sobre todo el plano es igual a $1$. Para $n$ variables, la misma definición se cumple con cajas de dimensión $n$ e integrales múltiples de orden $n$.

<!--en:ef023486-->
Para nuestro dardo, todas las partes del disco unitario son igualmente probables y el tablero tiene área $\pi$, por lo que la densidad conjunta es $p_{X,Y}(x,y)=1/\pi$ dentro del disco y $0$ fuera. Observemos que, aunque esta densidad es plana sobre el disco, no se puede escribir como una función de $x$ por una función de $y$: el borde circular del tablero vincula ambas coordenadas.

<!--en:00669453-->
A menudo conocemos una densidad conjunta, pero solo nos interesa la distribución de una coordenada por sí sola, llamada su *distribución marginal*. Una franja vertical delgada $X\in[x,x+\epsilon]$ tiene una probabilidad de aproximadamente $\epsilon\,p_X(x)$. Al dividir esa franja en cuadrados pequeños a lo largo de $y$ y sumar sus probabilidades obtenemos

<!--en:7811ed48-->
Al cancelar un factor de $\epsilon$ y reconocer la suma restante como una suma de Riemann en $y$, obtenemos

<!--en:07fa231a-->
En palabras, la densidad marginal en $x$ es la densidad conjunta integrada a lo largo de la franja vertical en $x$, como ilustra la :numref:`fig_mdl-prob-marginal`: basta con *eliminar integrando* la variable que no necesitamos. Para el dardo, la franja vertical en $x$ cruza el tablero desde $-\sqrt{1-x^2}$ hasta $\sqrt{1-x^2}$, lo que da

<!--en:04bde322-->
que traza un semicírculo. Como comprobación rápida, $\int_{-1}^1\sqrt{1-x^2}\,dx$ es el área de la mitad del disco unitario, $\pi/2$, de modo que $p_X$ en efecto integra $1$. Aunque la densidad conjunta es plana, la densidad marginal es curva: una franja vertical por el centro del tablero es más larga que una cerca del borde.

<!--en:73138f70-->
![Densidad conjunta continua $p_{X,Y}(x,y)$ representada por sus curvas de nivel, con una franja vertical resaltada en $x$. Integrar la densidad conjunta a lo largo de esa franja, sobre todo $y$, da la altura de la densidad marginal $p_X(x)$ trazada sobre el eje $\mathit{x}$ inferior. Al barrer la franja a lo largo de $x$ se traza toda la marginal.](../img/mdl-prob-marginal.svg)

<!--en:7a29a033-->
### Densidades condicionales e independencia

<!--en:72fa3869-->
Una vez que observamos que $Y=y$, ¿cómo debe cambiar la densidad de $X$? Para variables discretas, la respuesta es $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$. Con densidades continuas, sin embargo, esa fórmula divide cero entre cero porque $P(Y=y)=0$. La salida es el mismo argumento de límite que permitió definir la densidad originalmente: condicionamos a una franja horizontal delgada $Y\in[y,y+\epsilon]$, que tiene probabilidad positiva, y luego dejamos que la franja se encoja. Al aplicar la aproximación por cuadrados al numerador y la regla de una variable al denominador obtenemos

<!--en:91106c9f-->
Dentro de la franja, la probabilidad de un intervalo corto en $x$ es su longitud $\epsilon$ multiplicada por $p_{X,Y}(x,y)/p_Y(y)$. Ese cociente es la probabilidad por unidad de longitud de $X$ dado $Y=y$, por lo que definimos la *densidad condicional* como

<!--en:87c8fc54-->
Para todo $y$ fijo con $p_Y(y)>0$, esta es una densidad válida en $x$: es no negativa y, por la regla marginal (:eqref:`eq_mdl-marginal`), integra $p_Y(y)/p_Y(y)=1$. Geométricamente, cortamos la densidad conjunta a lo largo de la recta horizontal $Y=y$ y reescalamos esa sección transversal para que tenga área unitaria. Para el dardo, la recta horizontal $Y=y$ atraviesa el tablero a lo largo de la cuerda $[-\sqrt{1-y^2},\sqrt{1-y^2}]$, de modo que

<!--en:2d9b9396-->
Dado $Y=y$, la posición horizontal $X$ es uniforme a lo largo de la cuerda a altura $y$. Como esa cuerda se acorta a medida que crece $|y|$, observar $Y$ cambia la distribución de $X$.

<!--en:edaa42ce-->
Al reordenar la :eqref:`eq_mdl-cond_density` obtenemos la *regla de la cadena* $p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$. Si escribimos la densidad conjunta de ambas formas, $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$, y despejamos $p_{X\mid Y}$, obtenemos el *teorema de Bayes para densidades*,

<!--en:123add04-->
Al igual que el teorema de Bayes para variables discretas en la :numref:`sec_prob`, esta identidad convierte un modelo de cómo se genera $Y$ a partir de $X$ en una distribución sobre $X$ tras observar $Y$.

<!--en:ba1fbb35-->
En el caso especial en que observar $Y$ no aporta nada nuevo sobre $X$, de modo que $p_{X\mid Y}(x\mid y)=p_X(x)$ siempre que $p_Y(y)>0$, llamamos *independientes* a las dos variables y escribimos $X\perp Y$. Por la regla de la cadena, la independencia equivale a que la densidad conjunta factorice, $p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ (salvo en conjuntos de probabilidad cero): basta con multiplicar por $p_Y(y)$ en un sentido y dividir por ese factor en el otro.

<!--en:f9d096af-->
Intuitivamente, la independencia significa que la densidad condicional de $X$ es la misma función de $x$, con la misma ubicación y la misma forma, a cualquier altura $y$. Consideremos la densidad conjunta $p_{X,Y}(x,y)=4xy$ en el cuadrado unitario $[0,1]^2$. Su marginal es $p_Y(y)=\int_0^1 4xy\,dx=2y$, lo que da $p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ con independencia de $y$, por lo que $X\perp Y$. El dardo es el caso opuesto: su densidad condicional es uniforme para todo $y$, pero está definida sobre una cuerda cuya longitud depende de $y$.

<!--en:7ed1524b-->
Como muestra la :numref:`fig_mdl-prob-conditional-slice`, tener la misma forma no basta para la independencia. En un par correlacionado, las densidades condicionales a tres alturas comparten la misma forma pero tienen centros desplazados, por lo que el par es dependiente; solo cuando la densidad conjunta factoriza coinciden los tres cortes.

<!--en:58117802-->
![El condicionamiento como corte. Izquierda: una densidad conjunta con tres cortes horizontales en $y_0=-1,0,1$. Derecha: cada corte renormalizado a área unitaria es la densidad condicional $p(x\mid y_0)$. Arriba: un par correlacionado; las tres condicionales tienen la misma forma pero centros desplazados, de modo que la condicional depende de $y_0$ y el par es dependiente. Abajo: un par cuya conjunta factoriza; las tres condicionales coinciden, lo que corresponde a independencia.](../img/mdl-prob-conditional-slice.svg)

<!--en:3f2fe5b1-->
La independencia también da una fórmula limpia para la densidad de una suma. Cuando $X\perp Y$, el par $(X,X+Y)$ tiene densidad conjunta $p_X(x)\,p_Y(s-x)$ en $(x,s)$, y al eliminar $x$ integrando mediante la :eqref:`eq_mdl-marginal` queda la *convolución* $p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$.

<!--en:10cd18d3-->
### Esperanza condicional

<!--en:582e3abf-->
Un modelo de regresión predice un valor objetivo a partir de una entrada. Para mantener la coherencia con la subsección anterior, conservamos $X$ como valor objetivo y $Y$ como entrada observada (mientras que el texto principal escribe el par en orden inverso). El entrenamiento con pérdida cuadrática busca una función $h$ que haga $\mathbb{E}[(X-h(Y))^2]$ lo más pequeño posible. ¿Qué función es la mejor? Dentro de cualquier franja delgada $Y\approx y$, el modelo debe predecir un único número para todo un abanico de valores objetivo posibles. Para cualquier variable aleatoria $X$, la constante $c$ más cercana en distancia cuadrática media es su media $\mu_X$, ya que al desarrollar el cuadrado en torno a $\mu_X$ se obtiene $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$. Esto sugiere predecir la media de $X$ dentro de cada franja. En consecuencia, la *esperanza condicional* de $X$ dado $Y=y$ es la media de la densidad condicional,

<!--en:5a4ecc3d-->
Es la media de $X$ entre todos los resultados con $Y=y$. A medida que varía $y$, $\mathbb{E}[X\mid Y{=}y]$ describe una función de $y$; al evaluarla en la variable aleatoria $Y$, se convierte en una variable aleatoria $\mathbb{E}[X\mid Y]$ que depende solo de $Y$. El mismo promedio sobre la franja define $\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ para cualquier función $g$. Como un factor $h(Y)$ es constante dentro de cada franja, sale directamente de la esperanza condicional:

<!--en:2859c454-->
De modo similar, la dispersión de $X$ dentro de una franja es la *varianza condicional* $\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$, que es la identidad computacional de la varianza de la :numref:`sec_mdl-random_variables` aplicada dentro de cada franja.

<!--en:f7bad574-->
Intuitivamente, promediar las medias de las franjas debería recuperar la media global, y la varianza global debería descomponerse en la dispersión dentro de las franjas más la dispersión entre ellas. Ambas afirmaciones se cumplen, y la segunda resulta especialmente útil.

<!--en:9035992c-->
**Proposición (leyes de la esperanza total y de la varianza total).** *Sean $X,Y$ variables con densidad conjunta, y supongamos que $X$ tiene varianza finita (para pares discretos se cumplen las mismas identidades sustituyendo las integrales por sumas). Entonces*

<!--en:5037c2b1-->
**Demostración.** Para la primera identidad, conocida como la *propiedad de la torre* (en inglés, tower property), desarrollamos la esperanza interior y aplicamos la regla de la cadena $p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ para reconstruir la densidad conjunta a partir de las franjas:

<!--en:957b0169-->
Los valores de $y$ con $p_Y(y)=0$, donde la densidad condicional no está definida, no contribuyen a ninguno de los dos lados porque $Y$ cae allí con probabilidad cero. El mismo cálculo con $g(x,y)$ en lugar de $x$ da $\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$. Para la segunda identidad, desarrollamos ambos términos del lado derecho. Al aplicar la propiedad de la torre a $X^2$ obtenemos

<!--en:a167c9e7-->
Al aplicar $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ (:numref:`sec_mdl-random_variables`) a la variable aleatoria $\mathbb{E}[X\mid Y]$, cuya media es $\mathbb{E}[X]$ por la propiedad de la torre, obtenemos

<!--en:486712b7-->
Al sumar ambas líneas, el término intermedio $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$ se cancela y queda $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$. $\blacksquare$

<!--en:8c199b27-->
La segunda identidad suele llamarse *ley de Eve*, por el patrón E, V, V, E en su miembro derecho. Descompone la varianza total de $X$ en dos partes: la varianza media dentro de cada franja, que conocer $Y$ nunca puede eliminar, y la varianza de las propias medias de las franjas, que es la porción explicada por $Y$. En estadística esta descomposición se usa para atribuir la variación de los datos a distintos grupos con el nombre de análisis de la varianza. Como mostramos a continuación, la misma descomposición resuelve también nuestra pregunta sobre regresión.

<!--en:1ef63c3b-->
**Proposición (la media condicional es el mejor predictor de error cuadrático).** *Supongamos que $X$ tiene varianza finita, y sea $h$ cualquier función con $\mathbb{E}[h(Y)^2]<\infty$. Entonces*

<!--en:5a6743c0-->
**Demostración.** Escribimos $m(Y)=\mathbb{E}[X\mid Y]$ y dividimos el error de predicción en dos partes, $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$. Al elevar al cuadrado aparecen dos términos cuadráticos y un término cruzado, y solo el término cruzado requiere cuidado. La esperanza del primer cuadrado es $\mathbb{E}[\textrm{Var}(X\mid Y)]$ por la propiedad de la torre. El término cruzado $2(X-m(Y))(m(Y)-h(Y))$ tiene media condicional cero: el factor $m(Y)-h(Y)$ depende solo de $Y$ y sale del promedio de la franja, lo que deja $\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$. Por la propiedad de la torre, su media global también es cero. $\blacksquare$

<!--en:90709fae-->
Observemos los dos términos del lado derecho. El primero no depende en absoluto de $h$, mientras que el segundo es no negativo y se anula cuando $h(Y)=\mathbb{E}[X\mid Y]$. Así pues, la media condicional es el predictor óptimo bajo error cuadrático, y ningún predictor puede lograr un error cuadrático esperado menor que la varianza media dentro de cada franja. Por tanto, una red entrenada con pérdida cuadrática estima $\mathbb{E}[\textrm{target}\mid\textrm{input}]$, que es como la :numref:`sec_linear_regression` interpreta su modelo (escrito allí como $\mathbb{E}[y\mid\mathbf x]$).

<!--en:07ca21b7-->
Dos ejemplos concretan esta descomposición. Primero, volvamos al dardo e intentemos predecir $X$ a partir de $Y$. Dado $Y=y$, la coordenada horizontal $X$ es uniforme en una cuerda simétrica respecto a $0$, de modo que $\mathbb{E}[X\mid Y=y]=0$. Una variable uniforme en un intervalo de semianchura $w$ tiene varianza $w^2/3$, lo que da $\textrm{Var}(X\mid Y=y)=(1-y^2)/3$. Por simetría, $\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$, por lo que la ley de Eve da

<!--en:13234ce1-->
Toda la varianza permanece en el término no explicado. Conocer $Y$ estrecha el intervalo de $X$ sin desplazar nunca su centro, de modo que el mejor predictor de error cuadrático de $X$ a partir de $Y$ es la constante $0$, aunque $X$ y $Y$ sean dependientes.

<!--en:0dc9e2c4-->
Como segundo ejemplo, extraigamos una etiqueta binaria $Z$ que vale $1$ con probabilidad $0.2$ y $0$ con probabilidad $0.8$. Dado $Z=1$, extraemos $X$ de la distribución normal $\mathcal N(3,1)$ con media $3$ y varianza $1$; dado $Z=0$, extraemos $X$ de $\mathcal N(-1,1)$. Esta mezcla produce la densidad con dos picos de la :numref:`fig_mdl-prob-pdf-area`. Su media global es $0.2\cdot3+0.8\cdot(-1)=-0.2$. Dentro de cada componente la varianza es $1$, de modo que $\mathbb{E}[\textrm{Var}(X\mid Z)]=1$. Entre las componentes, $\mathbb{E}[X\mid
Z]$ toma los valores $3$ y $-1$, cuya varianza es $0.2\cdot0.8\cdot(3-(-1))^2=2.56$. La varianza total es, por tanto, $3.56$, y la etiqueta $Z$ explica el $2.56/3.56=72\%$ de ella. En una muestra de un millón de realizaciones, los términos empíricos dentro de cada componente y entre componentes quedarán cerca de $1$ y $2.56$. Antes de ejecutar el código, pregúntese: ¿coincidirá su suma con la varianza muestral solo de forma aproximada o de forma exacta?

<!--en:a52a0cbd-->
De forma exacta. Cada parte queda cerca de su valor teórico ($1$ y $2.56$), con ruido de muestreo en el tercer decimal, pero su suma iguala a la varianza muestral en cada ejecución salvo el redondeo en el último dígito impreso. La ley de Eve es una identidad exacta para la propia muestra, donde las proporciones empíricas de grupo y las varianzas de grupo desempeñan el papel de las probabilidades y las varianzas condicionales.

<!--en:ff696632-->
## Covarianza y correlación

<!--en:2a06d896-->
La media condicional describe cómo varía el promedio de $X$ con $Y$, por lo que
es una función completa. A menudo preferimos un único número que resuma la
relación: ¿tienden $X$ y $Y$ a ser grandes a la vez, o una tiende a ser grande
cuando la otra es pequeña? Ese número es la covarianza. Tiene dos limitaciones
que el resto de esta sección aborda o pone de manifiesto: conserva las unidades
de ambas variables, algo que la correlación elimina, y solo detecta tendencias
en línea recta, lo que ningún cambio de escala puede corregir.

<!--en:a98ec867-->
### Covarianza

<!--en:726f2b3e-->
En la :numref:`sec_prob` se definió la *covarianza* como la esperanza del
producto de las dos desviaciones respecto a sus medias. Para variables discretas
$X,Y$ que toman el valor $(x_i,y_j)$ con probabilidad $p_{ij}$, viene dada por

<!--en:84c48a11-->
donde la segunda expresión se obtiene al desarrollar el producto, igual que en
la forma computacional de la varianza. En particular,
$\textrm{Cov}(X,X)=\textrm{Var}(X)$. A lo largo de esta sección suponemos que
ambas varianzas son finitas; como $|xy|\le(x^2+y^2)/2$, se garantiza entonces
que la esperanza de $XY$ existe.

<!--en:7c52a5eb-->
Como ejemplo concreto, sean $X\in\{1,3\}$ y $Y\in\{-1,3\}$ con probabilidades
conjuntas

<!--en:2b28a8d8-->
para un parámetro $\theta\in[0,1]$. Nos referiremos a este caso como el
*ejemplo de las cuatro celdas*. Cada variable toma sus dos valores con
probabilidad $\tfrac12$, de modo que $\mu_X=2$ y $\mu_Y=1$. La esperanza del
producto es

<!--en:bc3285a4-->
lo que da $\textrm{Cov}(X,Y)=4\theta-2$: vale $+2$ en $\theta=1$, $-2$ en
$\theta=0$ y $0$ en $\theta=\tfrac12$.

<!--en:eb468ba1-->
Para variables continuas con densidad conjunta, la suma se convierte en una
integral doble,

<!--en:2c8bb2ea-->
que promedia el producto de las desviaciones sobre la densidad conjunta. En el
ejemplo del dardo, ambas coordenadas tienen media $0$, y
$\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$,
porque el integrando es impar en $x$ mientras que el disco es simétrico. Sin
embargo, $X$ y $Y$ son dependientes, como mostraron las cuerdas que se acortan.
La covarianza solo busca una tendencia lineal y la dependencia circular del
dardo no tiene ninguna, por lo que una covarianza nula no implica independencia
(en la :numref:`sec_prob` se ofrece un ejemplo discreto, $Y=X^2$). La
:numref:`fig_mdl-prob-dart-three-questions` ilustra ambos hechos sobre el disco.

<!--en:28d5f140-->
![Las coordenadas del dardo son dependientes, pero impredecibles en media y no correlacionadas. (a) La cuerda a altura $Y=0.9$ restringe $X$ a $|X|\le0.44$, mientras que una cuerda cerca del centro es mucho más larga, por lo que $X$ depende de $Y$. Todas las cuerdas están centradas en $x=0$ (puntos verdes), así que $\mathbb{E}[X\mid Y]=0$. (b) El producto $xy$ es positivo en dos cuadrantes y negativo en los otros dos, todos de igual área, de modo que $\mathrm{Cov}(X,Y)=0$.](../img/mdl-prob-dart-three-questions.svg)

<!--en:e772bdfc-->
La covarianza también conserva las unidades de ambas variables. En la
:numref:`fig_mdl-prob-covariance`, la fila inferior representa exactamente las
mismas realizaciones aleatorias que la fila superior, pero con $Y$ expresada en
centavos en lugar de dólares. Cada covarianza muestral aumenta en un factor de
$100$, aunque ninguna de las nubes de puntos cambia de forma. Sin las unidades,
solo el signo de una covarianza tiene significado; el coeficiente de correlación
que introducimos a continuación elimina las unidades por completo.

<!--en:816b821d-->
![Fila superior: nubes de dispersión de pares $(X,Y)$ con covarianza ajustada a negativa, nula y positiva (de izquierda a derecha), con $Y$ en dólares; la covarianza negativa inclina la nube hacia abajo y a la derecha, la nula la deja circular y la positiva la inclina hacia arriba y a la derecha. Fila inferior: las mismas realizaciones aleatorias con $Y$ expresada en centavos. Cada covarianza muestral se multiplica por $100$, mientras que la correlación $\rho$ de cada panel (en su esquina superior) no cambia: la magnitud de la covarianza depende de las unidades y solo su signo es independiente de la escala.](../img/mdl-prob-covariance.svg)

<!--en:750af7e0-->
La covarianza es lineal en cada argumento. Sumar una constante desplaza tanto la
variable como su media en la misma cantidad, de modo que los desplazamientos se
cancelan en las desviaciones, mientras que los factores multiplicativos salen
directamente: $\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. Del mismo
modo, la desviación de una suma es la suma de las desviaciones, por lo que
$\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ por linealidad de la
esperanza, y las mismas reglas se cumplen en el segundo argumento. Además, las
variables independientes siempre tienen covarianza nula: cuando la densidad
conjunta se factoriza, la integral doble de $\mathbb{E}[XY]$ se separa en
$\mathbb{E}[X]\,\mathbb{E}[Y]$.

<!--en:313a8bc3-->
La covarianza también completa la regla de la varianza de una suma. Escribamos
$\tilde X=X-\mu_X$ y $\tilde Y=Y-\mu_Y$. Por linealidad, $X+Y$ tiene media
$\mu_X+\mu_Y$ y, por tanto, desviación $\tilde X+\tilde Y$. Al desarrollar
$\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$
se obtiene

<!--en:e96298d3-->
Cuando $X$ y $Y$ son independientes, la covarianza se anula y las varianzas se
suman directamente.

<!--en:b629c7a5-->
La consecuencia más importante de esta regla aparece cuando promediamos muchas
realizaciones aleatorias. Al desarrollar del mismo modo el cuadrado de una suma
de $n$ desviaciones se obtiene
$\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$. Supongamos que
$X_1,\ldots,X_n$ son independientes con varianza común $\sigma^2$. Todos los
términos cruzados se anulan, de modo que la suma tiene varianza $n\sigma^2$, y
el cambio de escala por $c=1/n$ divide esa varianza por $n^2$. Por tanto, el
promedio $\bar X_n=\frac1n\sum_{i=1}^n X_i$ tiene varianza

<!--en:863fd8b9-->
Promediar $n$ realizaciones aleatorias independientes divide la varianza por $n$
y la desviación estándar por $\sqrt n$: para reducir el error típico a la mitad,
se necesitan cuatro veces más realizaciones. Esta ley de escala $\sigma/\sqrt n$
sustenta toda estimación de *Monte Carlo*, en la que el promedio de muestras
simuladas aproxima una esperanza (:numref:`subsec_mdl-monte-carlo`). En el
ejemplo del dardo, la distancia promedio de $n$ lanzamientos independientes
tiene varianza $1/(18n)$, de modo que bastan $556$ dardos para reducir su
desviación estándar a $0.01$. Observemos que la tasa $\sigma/\sqrt n$ requiere
una varianza finita. La propia *ley de los grandes números*, que establece que
$\bar X_n$ converge a la media, solo requiere una media finita
(:numref:`sec_mdl-statistics`). La distribución de Cauchy no tiene ni una ni
otra, y los promedios de sus realizaciones nunca se estabilizan por grande que
sea $n$.

<!--en:41986c8e-->
### Correlación

<!--en:e20db842-->
Que la covarianza $4\theta-2$ en nuestro ejemplo de las cuatro celdas resulte
grande depende de las unidades de $X$ y $Y$. Para eliminar las unidades,
dividimos por las dos desviaciones estándar, que tienen exactamente las mismas
unidades. El *coeficiente de correlación* es

<!--en:ede3a592-->
En la :numref:`sec_prob` se enunció que $\rho$ se encuentra siempre entre $-1$ y
$1$. Demostremos esa cota y veamos exactamente cuándo se alcanza la igualdad.

<!--en:f64523fb-->
**Proposición (cota de correlación).** *Para cualesquiera $X,Y$ con varianzas
finitas y no nulas, $-1\le\rho(X,Y)\le 1$. La igualdad se cumple si y solo si
$Y=cX+d$ con probabilidad uno para ciertas constantes $c\ne0$ y $d$, con
$\rho=1$ cuando $c>0$ y $\rho=-1$ cuando $c<0$.*

<!--en:a6e1aa68-->
**Demostración.** Una varianza nunca es negativa, por lo que
$\textrm{Var}(tX+Y)\ge 0$ para todo $t$ real. Al aplicar la regla de la varianza
de una suma y la regla del cambio de escala afín se obtiene un polinomio
cuadrático en $t$,

<!--en:b48674cd-->
Un polinomio cuadrático con coeficiente principal positivo que nunca toma
valores negativos puede tener a lo sumo una raíz real, de modo que su
discriminante debe ser no positivo:

<!--en:537f55d7-->
Al dividir ambos lados por $\sigma_X^2\sigma_Y^2$ se obtiene $\rho^2\le 1$. Si
$\rho^2=1$, el discriminante se anula y el polinomio cuadrático tiene una raíz
doble $t^\star$ que satisface $\textrm{Var}(t^\star X+Y)=0$. Una variable
aleatoria con varianza nula es constante con probabilidad uno, por lo que
$Y=-t^\star X+d$ con probabilidad uno, y $t^\star\ne0$ porque
$\textrm{Var}(Y)>0$. Recíprocamente, si $Y=cX+d$ con $c\ne0$, entonces
$\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ y $\sigma_Y=|c|\sigma_X$, lo que da
$\rho=c/|c|=\pm1$. $\blacksquare$

<!--en:527cc035-->
La correlación mide cuán estrechamente se ajustan $X$ y $Y$ a una recta, junto
con el signo de la pendiente de esa recta, pero ignora la magnitud de la
pendiente: tanto $Y=0.5X$ como $Y=2X$ tienen $\rho=1$. En el ejemplo de las
cuatro celdas, $\sigma_X=1$ y $\sigma_Y=2$, por lo que
$\rho=(4\theta-2)/2=2\theta-1$, que va de $-1$ a $1$ conforme $\theta$
varía de $0$ a $1$. La :numref:`fig_mdl-prob-correlation` muestra dos puntos
ciegos de $\rho$: dos nubes de puntos con la misma correlación pero distinta
pendiente, y una nube situada sobre una parábola cuya correlación es nula.

<!--en:e110444f-->
![La correlación mide el grado de ajuste y el signo de una relación lineal, no su pendiente: (a) y (b) tienen la misma $\rho\approx0.9$ con pendientes $0.5$ y $2$. También pasa por alto una relación no lineal: en (c) $Y$ es una función de $X$ y $\rho\approx0$.](../img/mdl-prob-correlation.svg)

<!--en:0a865223-->
Observemos que la demostración anterior es la demostración clásica de la
desigualdad de Cauchy-Schwarz
$|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$, y no es casualidad:
la correlación es literalmente un coseno. En el espacio de las variables
aleatorias de media cero y varianza finita, la esperanza del producto actúa como
un producto interno (si se consideran idénticas dos variables que coinciden con
probabilidad uno). Para las variables centradas $\tilde X$ y $\tilde Y$, este
producto interno es
$\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$,
la longitud inducida es la desviación estándar
$\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$ y la correlación es el
coseno $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$.
Geométricamente, las variables no correlacionadas son ortogonales, y
$\rho=\pm1$ significa que son paralelas.

<!--en:886db974-->
### La matriz de covarianza

<!--en:b0501049-->
Cuando analizamos $n$ variables a la vez, existe una covarianza para cada par, y
la forma natural de organizarlas es en una matriz. Para un vector aleatorio
$\mathbf X=(X_1,\ldots,X_n)^\top$ con media $\boldsymbol\mu$, la *matriz de
covarianza* es el producto exterior esperado de la desviación consigo misma,

<!--en:36a0bb8b-->
Su diagonal contiene las varianzas individuales, mientras que los elementos
fuera de la diagonal contienen las covarianzas por pares. Como
$\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$, la matriz es simétrica. También
es semidefinida positiva: para cualquier vector fijo $\mathbf a$, la proyección
escalar $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ tiene desviación
$\mathbf a^\top(\mathbf X-\boldsymbol\mu)$, por lo que

<!--en:3eb12e1b-->
En palabras, la forma cuadrática $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ es
la varianza de los datos proyectados en la dirección $\mathbf a$, y una varianza
nunca puede ser negativa. En el caso del dardo,
$\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$: sus coordenadas no
están correlacionadas y tienen la misma dispersión. Más adelante en este libro,
los vectores propios de $\boldsymbol\Sigma$ aparecerán como las direcciones del
análisis de componentes principales (:numref:`sec_mdl-svd-low-rank`) y como los
ejes de las curvas de nivel elípticas de la gaussiana multivariante
(:numref:`sec_mdl-distributions`).

<!--en:e6e593f6-->
## Transformaciones de variables aleatorias

<!--en:9f747979-->
El aprendizaje automático transforma variables aleatorias constantemente: una
función de activación actúa sobre una preactivación, un muestreador moldea ruido
uniforme y un flujo normalizante deforma una distribución gaussiana sencilla
hasta convertirla en una distribución de datos compleja. Si $X$ tiene una
densidad conocida y definimos $Y=g(X)$, ¿cuál es la densidad de $Y$?

<!--en:f2fd984e-->
### La regla unidimensional

<!--en:70961cd6-->
La primera conjetura que cabría probar, $p_Y(y)=p_X(g^{-1}(y))$, es incorrecta,
y el dardo ya muestra por qué. Su distancia se puede generar como $R=\sqrt U$
con $U$ uniforme en $[0,1]$, pero esta aplicación convierte la densidad plana de
$U$ en la densidad inclinada $2r$. La razón es que bajo una transformación se
conserva la masa de probabilidad, no la altura de la densidad. Un intervalo
estrecho de anchura $\Delta x$ alrededor de $x$ contiene una probabilidad
aproximada de $p_X(x)\,\Delta x$, y $g$ lo lleva a un intervalo de anchura
aproximada $\Delta y=|g'(x)|\,\Delta x$ alrededor de $y=g(x)$, que debe contener
la misma probabilidad:

<!--en:2737084e-->
Allí donde $g$ estira la recta, la misma probabilidad se reparte sobre un
intervalo más ancho, de modo que la densidad debe reducirse en el factor de
estiramiento $|g'(x)|$; donde $g$ comprime la recta, la densidad debe aumentar.
La :numref:`fig_mdl-prob-change-of-variables` ilustra estas dos franjas de igual
área para $Y=e^X$.

<!--en:179dff8f-->
![Cambio de variables. La función $g$ lleva un intervalo de anchura $\Delta x$ bajo $p_X$ (abajo) a un intervalo de anchura $\Delta y=g'(x)\,\Delta x$ bajo $p_Y$ (izquierda). Las dos áreas sombreadas representan la misma probabilidad, por lo que donde $g$ estira ($\Delta y>\Delta x$) la densidad $p_Y$ debe ser menor en el factor $|g'(x)|$. Aquí $X\sim\mathcal N(0,1)$ y $Y=e^X$.](../img/mdl-prob-change-of-variables.svg)

<!--en:08601335-->
**Proposición (cambio de variables en una dimensión).** *Sea $X$ una variable
aleatoria con densidad $p_X$ continua en un intervalo abierto $I$ tal que
$P(X\in I)=1$, y sea $g:I\to\mathbb{R}$ continuamente diferenciable con
$g'\ne0$ en $I$, de modo que $g$ es estrictamente monótona e inyectiva. Entonces
$Y=g(X)$ tiene densidad*

<!--en:c5c32fc8-->
*en el intervalo $g(I)$, y $0$ fuera de él.*

<!--en:bdb7ea7b-->
**Demostración.** Supongamos primero que $g$ es creciente. Entonces $g(X)\le y$
se cumple precisamente cuando $X\le g^{-1}(y)$, por lo que las funciones de
distribución acumulada satisfacen $F_Y(y)=F_X(g^{-1}(y))$ para $y\in g(I)$. Al
derivar con la regla de la cadena y $F_X' = p_X$
(:numref:`sec_mdl-random_variables`), se obtiene
$p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$. Si en cambio $g$ es decreciente,
entonces $g(X)\le y$ se cumple cuando $X\ge g^{-1}(y)$, de modo que
$F_Y(y)=1-F_X(g^{-1}(y))$. Su derivada introduce un signo menos que cancela el
signo negativo de $dg^{-1}/dy$; tomar el valor absoluto abarca ambos casos a la
vez. En cualquiera de los dos casos, $F_Y$ es continuamente diferenciable en
$g(I)$, donde se concentra toda la probabilidad, por lo que, por el teorema
fundamental del cálculo, su derivada es una densidad de $Y$. $\blacksquare$

<!--en:93dc33ff-->
Dicho en palabras, la nueva densidad en $y$ es la densidad original evaluada en
el punto que se transforma en $y$, multiplicada por el factor local de compresión
de la aplicación inversa. Como $dg^{-1}/dy=1/g'(x)$ en $x=g^{-1}(y)$, se trata
exactamente del mismo factor $1/|g'(x)|$ que obtuvimos con el argumento del
estiramiento.

<!--en:8eecd991-->
El muestreo por transformada inversa es un cambio de variables, y la regla
recupera de inmediato la densidad de la distancia del dardo a partir de su
muestreador. Tomemos $X=U$ uniforme en $I=(0,1)$ y $g(u)=\sqrt u$, de modo que
$g^{-1}(r)=r^2$ y $|dg^{-1}/dr|=2r$. La :eqref:`eq_mdl-cov_density_1d` da
$p_R(r)=1\cdot 2r$, la densidad de la distancia del dardo.

<!--en:0c493b73-->
Cuando $g$ no es inyectiva, varios puntos de entrada pueden corresponder a la
misma salida $y$, y sus contribuciones de probabilidad se suman:

<!--en:a4578f88-->
para valores de $y$ con un número finito de preimágenes, cada una de las cuales
cumple $g'(x)\ne0$. Para $Y=X^2$ y $y>0$, las dos preimágenes $\pm\sqrt y$
tienen $|g'|=2\sqrt y$, por lo que
$p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. La hipótesis $g'\ne0$ es
realmente importante. La activación ReLU tiene $g'=0$ en toda la semirrecta
negativa $(-\infty,0)$, por lo que colapsa toda esa masa sobre el único punto
$0$ y produce un átomo puntual en lugar de una densidad pura (ejercicio
:exref:`ex_mdl-random-variables-rectified-gaussian`).

<!--en:de8b3d37-->
Como ejemplo resuelto, sea $X\sim\mathcal N(0,1)$ con densidad normal estándar
$p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$, y definamos $Y=e^X$. Aquí $g^{-1}(y)=\log y$ y
$|dg^{-1}/dy|=1/y$ para $y>0$, de modo que la regla de cambio de variables
produce la densidad *log-normal*

<!--en:d034beba-->
El factor inicial $1/y$ es la corrección del cambio de variables. Al igualar a
cero la derivada de $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ se
obtiene $\log y=-1$, por lo que la verdadera densidad alcanza su pico en
$y=e^{-1}\approx0.368$. En cambio, la conjetura ingenua $p_X(\log y)$ alcanza su
pico en $y=1$ y ni siquiera es una densidad válida: al sustituir $y=e^x$, su
área total es $\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ (al
completar el cuadrado se obtiene $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$).

<!--en:c2636c59-->
El mismo cálculo proporciona todos los momentos
$\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$, todos ellos finitos. Aun así, la
cola superior $P(Y>t)=P(X>\log t)$ decae más despacio que cualquier exponencial
en $t$. La distribución log-normal es, por tanto, de cola pesada, pero a
diferencia de la distribución de Cauchy tiene momentos finitos de todos los
órdenes.

<!--en:1320db2a-->
Representemos un histograma de $10^5$ muestras de $e^X$ junto con ambas curvas
candidatas. Ya sabemos que la curva ingenua encierra un exceso de área de
$0.65$; antes de mirar la figura, intente adivinar dónde se concentra ese
exceso.

<!--en:329a728b-->
El histograma sigue de cerca a la densidad log-normal salvo por el ruido de
muestreo, con su pico muy a la izquierda de $y=1$, cerca de $e^{-1}$. La curva
ingenua sitúa el pico en el lugar equivocado: como es igual a la densidad real
multiplicada por $y$, queda por debajo de los datos para $y<1$ y por encima para
$y>1$, en un factor que sigue creciendo hacia la cola.

<!--en:79b80949-->
### La regla multivariante

<!--en:81674f5d-->
En varias dimensiones, una transformación estira áreas y volúmenes en lugar de
longitudes, de modo que el factor de estiramiento se convierte en un
determinante. Empecemos por el caso más sencillo, una transformación lineal
$\mathbf Y=\mathbf A\mathbf X$ con $\mathbf A=\operatorname{diag}(2,3)$. Esta
transformación convierte un cuadrado unitario en un rectángulo de $2\times3$ de
área $6=\det\mathbf A$. Como el rectángulo debe contener la misma probabilidad
que el cuadrado original, la densidad de $\mathbf Y$ debe ser la sexta parte de
la densidad de $\mathbf X$ en el punto correspondiente:
$p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

<!--en:38bbf485-->
Para una aplicación no lineal, el estiramiento local varía de un punto a otro, y
el teorema del cambio de variables para integrales múltiples lo tiene en cuenta
(:numref:`sec_mdl-integral_calculus`). Sea $g$ una biyección continuamente
diferenciable entre dos regiones de $\mathbb{R}^n$ con inversa continuamente
diferenciable, y denotemos por $J_{g^{-1}}$ la matriz jacobiana de derivadas
parciales de la inversa. Localmente, $g^{-1}$ escala el volumen por un factor
$|\det J_{g^{-1}}|$, de modo que al sustituir $\mathbf x=g^{-1}(\mathbf y)$ en
una integral sobre la preimagen de una región $\mathcal D$ se obtiene

<!--en:01b39b8d-->
Sea ahora $\mathbf Y=g(\mathbf X)$. El evento $\mathbf Y\in\mathcal D$ es el
mismo que el evento $\mathbf X\in g^{-1}(\mathcal D)$, de modo que al aplicar el
teorema con $f=p_{\mathbf X}$ se obtiene

<!--en:922bb96c-->
El integrando de la derecha es, por tanto, la densidad de $\mathbf Y$:

<!--en:72f6d9cf-->
La segunda línea utiliza $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$. Al pasar
una muestra por $g$, se resta el logaritmo del estiramiento local de volumen a
su log-densidad. Como
$\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$, una composición de
aplicaciones resta la suma de sus log-determinantes. Este es exactamente el
mecanismo mediante el cual los *flujos normalizantes* (en inglés, normalizing
flows) calculan verosimilitudes exactas: apilan capas invertibles cuyos
log-determinantes son baratos de evaluar :cite:`rezende2015variational`, y en la
:numref:`sec_mdl-continuous-normalizing-flows` se construye uno cuyas capas son
los pasos de una ecuación diferencial. En el ejercicio
:exref:`ex_mdl-random-variables-affine-coupling` se implementa una capa de
acoplamiento desde cero.

<!--en:7014b062-->
El dardo ofrece una última ilustración. Describamos su posición en coordenadas
polares, mediante la distancia $R$ y el ángulo $\Theta$, con
$(x,y)=(r\cos\theta,r\sin\theta)$. El determinante jacobiano de esta aplicación
de $(r,\theta)$ a $(x,y)$ es
$\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$, por lo que la regla
multivariante produce

<!--en:592f35e2-->
La densidad conjunta se factoriza limpiamente. El ángulo $\Theta$ es uniforme en
$[0,2\pi)$, la distancia $R$ recupera una vez más la densidad $2r$ (ahora
directamente a partir de una matriz jacobiana) y las dos variables son
independientes. En coordenadas cartesianas, $X$ y $Y$ eran dependientes; en el
sistema de coordenadas adecuado, exactamente el mismo dardo queda descrito por
dos variables independientes.

<!--en:94f299eb-->
Esta sección deja abierta una pregunta central sobre los promedios. Ahora
sabemos que el promedio de $n$ realizaciones aleatorias independientes tiene
varianza $\sigma^2/n$ (:eqref:`eq_mdl-var_mean`), pero todavía no conocemos su
distribución. La desigualdad de Chebyshev (:numref:`sec_mdl-random_variables`)
convierte esa varianza en una cota de $\sigma^2/(n\epsilon^2)$ sobre la
probabilidad de que el promedio se desvíe en $\epsilon$ o más, pero para
realizaciones aleatorias acotadas o gaussianas esa cota es demasiado pesimista:
la verdadera probabilidad de error disminuye de forma exponencial en $n$. En la
:numref:`subsec_mdl-gaussian-clt` determinaremos a qué distribución se aproxima
un promedio, y en la :numref:`sec_mdl-concentration-generalization`
estableceremos la tasa de decaimiento exponencial. Sin embargo, antes de abordar
cualquiera de las dos cuestiones, necesitamos un catálogo de distribuciones más
rico que el dardo por sí solo.

<!--en:30ac03ff-->
## Resumen

<!--en:7fb01995-->
Las densidades marginales se obtienen al integrar respecto a las variables que
no se necesitan, y las densidades condicionales resultan de cortar la densidad
conjunta a lo largo de una franja delgada y renormalizarla. La media condicional
es el predictor óptimo bajo error cuadrático, y la ley de la varianza total
divide la varianza de una variable en la parte que explica la variable
condicionante y la parte que esta no puede explicar. La covarianza y la
correlación miden la asociación lineal más que la dependencia general, y
promediar $n$ realizaciones aleatorias independientes con varianza finita
reduce la varianza a $\sigma^2/n$. Bajo una aplicación suave e invertible, una
densidad se divide por el estiramiento local de volumen, dado por el valor
absoluto del determinante jacobiano. El dardo reúne todas estas ideas: sus
coordenadas cartesianas son dependientes pero no correlacionadas, mientras que
en coordenadas polares se convierten en dos variables independientes.

<!--en:2294243a-->
## Ejercicios

<!--en:6d404002-->
1. **No correlacionadas pero dependientes.** El blanqueamiento, por ejemplo
   mediante las componentes principales de la :numref:`sec_mdl-svd-low-rank`,
   hace que las coordenadas no estén correlacionadas. El siguiente par tiene
   coordenadas gaussianas y covarianza nula. Sea $X \sim \mathcal{N}(0, 1)$,
   sea $S$ un signo aleatorio independiente de $X$ con
   $P(S = 1) = P(S = -1) = \tfrac12$, y sea $Y = SX$.
    1. Demuestre que $Y \sim \mathcal{N}(0, 1)$ calculando su función de
       distribución acumulada, y que $\textrm{Cov}(X, Y) = 0$.
    1. Compare $P(|X| \le 1, |Y| \le 1)$ con
       $P(|X| \le 1)\,P(|Y| \le 1)$. ¿Son independientes $X$ y $Y$?
    1. Demuestre que $X + Y$ tiene un átomo en $0$, de modo que $X + Y$ no es
       gaussiana. Con probabilidad uno, el punto $(X, Y)$ se encuentra sobre
       una de las dos rectas $y = \pm x$, y una integral doble sobre una recta
       es cero porque una recta no tiene área. Concluya que el par $(X, Y)$ no
       tiene densidad conjunta, aunque cada coordenada sí tenga una.
   :exlabel:`ex_mdl-random-variables-uncorrelated-dependent`

<!--en:75527cf1-->
1. **Promedio de estimaciones correlacionadas.** En el texto se deduce
   $\textrm{Var}(\bar X_n) = \sigma^2/n$ para realizaciones aleatorias
   independientes. Los promedios de estimaciones dependientes se comportan de
   otro modo.
    1. Sean $Y_1, \ldots, Y_n$ variables con varianza $\sigma^2$ cada una y
       correlación $\rho$ entre cualquier par, como podría ocurrir con las
       predicciones de $n$ miembros de un ensamble entrenados con los mismos
       datos. Demuestre que

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       ¿Qué se logra al promediar cuando $n \to \infty$?
    1. Aplique $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ a la
       matriz de covarianza $\boldsymbol\Sigma$ de $Y_1, \ldots, Y_n$ para
       demostrar que $\rho \ge -1/(n-1)$. Indique variables que alcancen esta
       cota.
   :exlabel:`ex_mdl-random-variables-using-textrmvar-x-y`

<!--en:82ac0693-->
1. [code] **Sigmoide de una gaussiana.** Sea $X \sim \mathcal{N}(0, s^2)$ la
   preactivación de una unidad sigmoide, y sea
   $Y = \operatorname{sigmoid}(X)$, cuya inversa es
   $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$.
    1. Use la :eqref:`eq_mdl-cov_density_1d` para hallar la densidad $p_Y$ en
       $(0, 1)$.
    1. ¿Para qué valores de $s$ es $y = \tfrac12$ un mínimo local de $p_Y$?
       Escribir $\log p_Y$ en función de $z = \operatorname{logit}(y)$
       simplifica el cálculo.
    1. Modifique la celda `#random-variables-change-of-variables` para
       comparar un histograma de $Y$ con $p_Y$ para
       $s \in \{1, \sqrt{2}, 3\}$. ¿Qué implica el histograma en $s = 3$ para
       la derivada $\operatorname{sigmoid}'(X) = Y(1 - Y)$, a través de la
       cual la retropropagación transmite el gradiente de estas unidades?
   :exlabel:`ex_mdl-random-variables-sigmoid-gaussian`

<!--en:bcd94d31-->
1. **Varianza explicada.** ● Un modelo de regresión $h$ predice un valor
   objetivo $X$ a partir de una entrada $Y$. La fracción de la varianza que
   explica es
   $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$.
    1. Use la :eqref:`eq_mdl-best_predictor` y la ley de la varianza total
       (:eqref:`eq_mdl-tower`) para demostrar que todo predictor cumple
       $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$.
       Evalúe este límite superior para la mezcla de dos componentes del
       texto, al predecir $X$ a partir de la etiqueta $Z$, y para el dardo, al
       predecir $X$ a partir de $Y$.
    1. Dada la entrada, el valor objetivo es $-1$ o $+1$, cada uno con
       probabilidad $\tfrac12$. ¿Qué predicción minimiza el error cuadrático
       esperado y con qué frecuencia la alcanza el valor objetivo? ¿Qué
       predicciones minimizan el error absoluto esperado
       $\mathbb{E}\bigl[|X - h(Y)|\bigr]$?
   :exlabel:`ex_mdl-random-variables-best-predictor`

<!--en:c4dd321f-->
1. [code] **Capa de acoplamiento afín y Box-Muller.** ● Los flujos
   normalizantes apilan aplicaciones invertibles cuyos logaritmos del
   determinante en la :eqref:`eq_mdl-cov_density` son baratos de calcular. La
   capa de acoplamiento afín de RealNVP :cite:`dinh2017density` transforma
   $\mathbf{x} \in \mathbb{R}^2$ en

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   donde $s$ y $t$ son funciones arbitrarias, por ejemplo redes neuronales
   pequeñas.
    1. Escriba la aplicación inversa y la matriz jacobiana $J_g(\mathbf{x})$.
       Demuestre que $\log|\det J_g(\mathbf{x})| = s(x_1)$, por muy
       complicadas que sean $s$ y $t$.
    1. Sean $X_1$ y $X_2$ variables normales estándar independientes, y tome
       $s(x_1) = \tanh(x_1)$ y $t(x_1) = x_1^2/2$. Use la
       :eqref:`eq_mdl-cov_density` para escribir
       $\log p_{\mathbf{Y}}(\mathbf{y})$ en forma cerrada. Con NumPy, evalúe
       $p_{\mathbf{Y}}$ en una cuadrícula sobre $[-6, 6] \times [-12, 24]$
       con espaciado $0.02$ y compruebe que su suma de Riemann se aproxima a
       $1$. Contraste el logaritmo del determinante con el determinante de una
       matriz jacobiana por diferencias finitas en algunos puntos aleatorios.
    1. La primera coordenada atraviesa la capa sin cambios. ¿Cuál es la
       distribución de $Y_1$, sean cuales sean $s$ y $t$? ¿Cómo debe
       disponerse una segunda capa de acoplamiento para que la composición
       pueda modificar ambas marginales, y cuál es el logaritmo del
       determinante de la composición?
    1. Los flujos también pueden transformar ruido uniforme en variables
       gaussianas. Sean $U_1, U_2$ independientes y uniformes en $(0, 1)$, y
       defina $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$ y
       $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$. Halle la densidad de $R$ con
       la regla unidimensional, luego la densidad conjunta de $(R, \Theta)$, y
       cambie a coordenadas cartesianas con la matriz jacobiana polar del
       texto para demostrar que $Z_1$ y $Z_2$ son variables normales estándar
       independientes. Este es el método de Box-Muller. Compruebe con $10^5$
       muestras que la matriz de covarianza muestral de $(Z_1, Z_2)$ se
       aproxima a la identidad.
   :exlabel:`ex_mdl-random-variables-affine-coupling`

<!--en:b526d670-->
[Discusiones](https://d2l.discourse.group/t/36880)

<!--en:15cc7cd3-->
Distribuciones conjuntas y transformaciones: condicionamiento, covarianza y jacobianos<br>**densidades conjuntas y marginales · corte condicional · ley de Eve · predictor óptimo de MSE · covarianza y correlación · cambio de variables jacobiano**

<!--en:b0049432-->
::: {.slide title="Dependencia, predictibilidad y correlación son distintas"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4338afb3-->
- **Dependientes ($p_{X,Y} \ne p_X p_Y$):** En el disco unitario, observar $Y = 0.9$ restringe $|X| \le \sqrt{1 - 0.9^2} \approx 0.44$.

<!--en:fcc63a7c-->
- **Impredecibles en media ($\mathbb{E}[X \mid Y = y] = 0$):** Toda cuerda horizontal es simétrica respecto a $0$, de modo que conocer $Y$ estrecha el intervalo de $X$ sin desplazar su centro.

<!--en:3d6cf199-->
- **Incorrelacionadas ($\mathrm{Cov}(X, Y) = 0$):** La independencia implica $\mathbb{E}[X \mid Y] = \mathbb{E}[X]$, que a su vez implica $\mathrm{Cov}(X, Y) = 0$, pero **ninguna flecha se invierte**.

<!--en:4e7f515e-->
::: {.slide title="Densidades conjuntas: probabilidad por unidad de área"}

<!--en:4bdfe6fd-->
[Densidades multivariantes]{.kicker}

<!--en:4e19c66b-->
- **Densidad conjunta del dardo:** Constante $p_{X,Y}(x, y) = 1/\pi$ dentro del disco unitario $x^2 + y^2 \le 1$ (área $\pi$) y $0$ fuera.

<!--en:6ad82b1b-->
- **Por qué plana $\ne$ factorizada:** Aunque $1/\pi$ es constante dentro del disco, la indicadora del soporte circular $\mathbf{1}_{x^2 + y^2 \le 1}$ no puede factorizar como $a(x)\,b(y)$.

<!--en:ce9d4ca6-->
::: {.slide title="Densidades marginales: integración de variables"}

<!--en:ba44c9fe-->
[Regla de la suma para densidades continuas]{.kicker}

<!--en:b927876b-->
- Para recuperar la densidad de $X$ por sí sola, sumar las probabilidades de cuadrados pequeños $\epsilon^2 p_{X,Y}(x, \epsilon i)$ a lo largo de la franja vertical en $x$ y cancelar $\epsilon$:
  $$p_X(x) = \int_{-\infty}^{\infty} p_{X,Y}(x, y)\,dy$$

<!--en:b2ccc0a9-->
- **La marginal del dardo es un semicírculo:** En la posición horizontal $x \in [-1, 1]$, la franja vertical cruza el disco desde $y = -\sqrt{1-x^2}$ hasta $+\sqrt{1-x^2}$:
  $$p_X(x) = \int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}} \frac{1}{\pi}\,dy = \frac{2}{\pi}\sqrt{1 - x^2}$$

<!--en:e232389e-->
- Una densidad conjunta plana produce una marginal curva porque las cuerdas que pasan por el centro son más largas que las cercanas al borde.

<!--en:dffbbf46-->
::: {.slide title="Densidades condicionales: corte y renormalización"}

<!--en:fa630499-->
[Condicionamiento a eventos de probabilidad cero]{.kicker}

<!--en:98d4d46c-->
- Como $P(Y = y) = 0$, la fórmula discreta $P(X, Y)/P(Y)$ divide cero entre cero. Condicionar a una franja delgada $Y \in [y, y+\epsilon]$ y hacer $\epsilon \downarrow 0$ da la **densidad condicional**:
  $$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)} \quad \text{for } p_Y(y) > 0$$

<!--en:78b7673a-->
- **Imagen geométrica:** Cortar la superficie conjunta $p_{X,Y}$ a lo largo de la recta horizontal $Y = y$ y dividir entre el área del corte $p_Y(y)$ para que el perfil integre $1$.

<!--en:fe1228dc-->
- **Condicional del dardo:** Dado $Y = y$, $X$ es uniforme a lo largo de la cuerda $[-\sqrt{1-y^2}, \sqrt{1-y^2}]$ con densidad $\frac{1}{2\sqrt{1-y^2}}$.

<!--en:4856a900-->
::: {.slide title="Regla de la cadena, teorema de Bayes e independencia"}

<!--en:8597ed3e-->
[Factorización y suma de variables independientes]{.kicker}

<!--en:6610dcf4-->
- **Independencia ($X \perp Y$):** Se cumple si y solo si $p_{X,Y}(x, y) = p_X(x)\,p_Y(y)$ (p. ej., $4xy = (2x)(2y)$ en $[0, 1]^2$, a diferencia de $1/\pi$ en el disco).

<!--en:54e15681-->
- **Convolución de una suma:** Cuando $X \perp Y$, marginalizar $(X, X+Y)$ da $p_{X+Y}(s) = \int_{-\infty}^\infty p_X(x)\,p_Y(s - x)\,dx$.

<!--en:bbc37509-->
::: {.slide title="Esperanza condicional y propiedad de la torre"}

<!--en:1f4270a2-->
[Promediado dentro de las franjas]{.kicker}

<!--en:e491b297-->
La **esperanza condicional** $\mathbb{E}[X \mid Y = y]$ es el centro de masa de la densidad condicional en el corte $Y = y$:

<!--en:1e05aa85-->
- **Extracción de factores conocidos:** Dentro de la franja $Y = y$, toda función $h(Y)$ se comporta como una constante:
  $$\mathbb{E}\bigl[h(Y)\,g(X, Y) \mid Y\bigr] = h(Y)\,\mathbb{E}\bigl[g(X, Y) \mid Y\bigr]$$

<!--en:458ec80f-->
- **Ley de la esperanza total (propiedad de la torre):** Promediar las medias de las franjas recupera la media global:
  $$\mathbb{E}\bigl[\mathbb{E}[X \mid Y]\bigr] = \int \left(\int x\,p_{X \mid Y}(x \mid y)\,dx\right) p_Y(y)\,dy = \iint x\,p_{X,Y}(x, y)\,dx\,dy = \mathbb{E}[X]$$

<!--en:e9c045fd-->
::: {.slide title="Ley de la varianza total (ley de Eve)"}

<!--en:453d5f49-->
[Descomposición de la varianza dentro de cada franja y entre franjas]{.kicker}

<!--en:0b61eb6a-->
- **No explicada (dentro de cada franja):** $\mathbb{E}[\mathrm{Var}(X \mid Y)] = \mathbb{E}[X^2] - \mathbb{E}[(\mathbb{E}[X \mid Y])^2]$ mide la dispersión media restante dentro de cada corte $Y = y$.

<!--en:08cb816c-->
- **Explicada (entre franjas):** $\mathrm{Var}(\mathbb{E}[X \mid Y]) = \mathbb{E}[(\mathbb{E}[X \mid Y])^2] - (\mathbb{E}[X])^2$ mide cuánto se desplazan los centros de los cortes al variar $Y$.

<!--en:1c3ad360-->
::: {.slide title="La media condicional optimiza el error cuadrático"}

<!--en:4c5f8b1e-->
[Fundamento teórico de la regresión]{.kicker}

<!--en:97614d92-->
- **Descomposición ortogonal:** Al escribir $X - h(Y) = (X - m(Y)) + (m(Y) - h(Y))$ con $m(Y) = \mathbb{E}[X \mid Y]$, el término cruzado se anula en cada franja $Y = y$.

<!--en:93be25d7-->
- **Minimizador único de MSE y techo de $R^2$:** Tomar $h(Y) = \mathbb{E}[X \mid Y]$ elimina el segundo término y explica como máximo la fracción $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$ de $\mathrm{Var}(X)$.

<!--en:9c4674c5-->
::: {.slide title="La ley de Eve en acción: el dardo frente a la mezcla gaussiana"}

<!--en:45d13783-->
[Descomposición analítica y empírica de la varianza]{.kicker}

<!--en:5516c273-->
- **Dardo en el disco ($0\%$ explicado):** Cada cuerda a altura $y$ es simétrica ($\mathbb{E}[X \mid Y=y] = 0$) con varianza uniforme $(1 - y^2)/3$. Como $\mathbb{E}[Y^2] = \frac{1}{2}\mathbb{E}[R^2] = \frac{1}{4}$:
  $$\mathrm{Var}(X) = \frac{1 - 1/4}{3} + \mathrm{Var}(0) = \frac{1}{4} + 0$$

<!--en:c4671428-->
- **Mezcla de dos componentes ($72\%$ explicado):** La etiqueta $Z \sim \mathrm{Bernoulli}(0.2)$ selecciona $\mathcal{N}(3, 1)$ frente a $\mathcal{N}(-1, 1)$. La varianza dentro de cada grupo es $1$; la varianza entre grupos es $0.2(0.8)(3 - (-1))^2 = 2.56$ (total $3.56$).

<!--en:3ea5825c-->
Simular $10^6$ realizaciones de la mezcla confirma que la ley de Eve se cumple *exactamente* para la propia muestra empírica:

<!--en:ca632152-->
::: {.slide title="Covarianza: medición de la covariación lineal"}

<!--en:e1f22bb2-->
[Segundo momento bivariante]{.kicker}

<!--en:65852c40-->
- La **covarianza** promedia el producto de las desviaciones respecto a ambas medias:
  $$\sigma_{XY} = \mathrm{Cov}(X, Y) = \mathbb{E}\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = \mathbb{E}[XY] - \mu_X\mu_Y$$

<!--en:fa987398-->
- **Bilinealidad e invariancia ante desplazamientos:**
  - $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$
  - $\mathrm{Cov}(cX + d, Y) = c\,\mathrm{Cov}(X, Y)$
  - $\mathrm{Cov}(X + Z, Y) = \mathrm{Cov}(X, Y) + \mathrm{Cov}(Z, Y)$

<!--en:58f9b227-->
- **Sensibilidad a la escala:** Convertir $Y$ de dólares a centavos multiplica $\mathrm{Cov}(X, Y)$ por $100$ sin cambiar la forma de la nube de puntos.

<!--en:834f2d65-->
::: {.slide title="Varianza de una suma y tasa de Monte Carlo 1/√n"}

<!--en:53d6e699-->
[Por qué promediar reduce el ruido]{.kicker}

<!--en:75c2caf3-->
- **Realizaciones independientes ($\mathrm{Cov} = 0$):** $\mathrm{Var}(\bar{X}_n) = \sigma^2/n \implies \sigma_{\bar{X}_n} = \sigma/\sqrt{n}$ (reducir el error a la mitad requiere $4\times$ más muestras).

<!--en:03b7789d-->
- **Ensamble correlacionado ($\mathrm{Corr} = \rho$):** $\mathrm{Var}(\bar{Y}_n) = \sigma^2\bigl(\rho + \frac{1-\rho}{n}\bigr) \to \rho\sigma^2$, lo que deja un límite inferior irreducible de correlación.

<!--en:ed0e8d0b-->
::: {.slide title="Coeficiente de correlación y geometría del coseno"}

<!--en:40a17cbd-->
[Asociación lineal sin escala]{.kicker}

<!--en:b755e695-->
- Dividir entre ambas desviaciones estándar elimina las unidades físicas y define el **coeficiente de correlación**:
  $$\rho(X, Y) = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

<!--en:1baac071-->
- **Demostración de $|\rho| \le 1$ (Cauchy-Schwarz):** Para todo $t \in \mathbb{R}$,
  $$\mathrm{Var}(tX + Y) = \sigma_X^2 t^2 + 2\,\mathrm{Cov}(X, Y)t + \sigma_Y^2 \ge 0$$
  Una cuadrática no negativa tiene discriminante $\Delta \le 0$, de donde $\mathrm{Cov}(X,Y)^2 \le \sigma_X^2\sigma_Y^2$, con $\rho = \pm 1 \iff Y = cX + d$.

<!--en:00325cd2-->
- **Perspectiva de espacio de Hilbert:** Bajo el producto interno $\langle \tilde{X}, \tilde{Y} \rangle = \mathbb{E}[\tilde{X}\tilde{Y}]$, la correlación es literalmente $\cos\angle(\tilde{X}, \tilde{Y})$.

<!--en:9b59911a-->
::: {.slide title="Error común: incorrelación no implica independencia"}

<!--en:2ee40c19-->
[Tres contraejemplos clásicos]{.kicker}

<!--en:c41a5a9e-->
- **Por qué $\mathrm{Cov}(X, Y) = 0$ es más débil que $X \perp Y$:** La covarianza nula solo descarta una pendiente *lineal*; un acoplamiento no lineal simétrico deja intacta la igualdad $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$.

<!--en:2b5376b4-->
- **Tres contraejemplos:** Disco circular ($x^2+y^2 \le 1$), parábola ($Y = X^2$) y gaussiana con signo aleatorio ($Y = SX$ con $|Y| = |X|$).

<!--en:e3bdfde7-->
- **Conclusión para el aprendizaje de representaciones:** El blanqueamiento lineal por PCA ($\boldsymbol{\Sigma} = \mathbf{I}$) elimina la correlación lineal, pero no hace independientes las características a menos que sean *conjuntamente* gaussianas.

<!--en:3f7d28dc-->
::: {.slide title="Matriz de covarianza y varianza direccional"}

<!--en:54563a61-->
[Segundos momentos de vectores aleatorios]{.kicker}

<!--en:ce4fdf05-->
Para un vector aleatorio $\mathbf{X} = (X_1, \dots, X_n)^\top$ con vector de medias $\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}]$, la **matriz de covarianza** de $n \times n$ reúne todas las varianzas en su diagonal y las covarianzas por pares fuera de ella:

<!--en:d68df033-->
- **Simetría:** $\boldsymbol{\Sigma}^\top = \boldsymbol{\Sigma}$ porque $\mathrm{Cov}(X_i, X_j) = \mathrm{Cov}(X_j, X_i)$.

<!--en:4af6ccf7-->
- **Semidefinición positiva ($\boldsymbol{\Sigma} \succeq \mathbf{0}$):** Proyectar $\mathbf{X}$ sobre cualquier vector de dirección fijo $\mathbf{a} \in \mathbb{R}^n$ produce una variable aleatoria escalar $\mathbf{a}^\top \mathbf{X}$ cuya varianza es la forma cuadrática:
  $$\mathrm{Var}(\mathbf{a}^\top \mathbf{X}) = \mathbb{E}\bigl[\mathbf{a}^\top (\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top \mathbf{a}\bigr] = \mathbf{a}^\top \boldsymbol{\Sigma}\mathbf{a} \ge 0$$

<!--en:e1903941-->
- **Interpretación espectral:** Los vectores propios de $\boldsymbol{\Sigma}$ apuntan a lo largo de los ejes principales de varianza (PCA), mientras que para el dardo simétrico en el disco unitario, $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$.

<!--en:db475f56-->
::: {.slide title="Cambio de variables 1D: conservación de la probabilidad"}

<!--en:f55ac4bd-->
[Cómo remodelan una densidad las transformaciones]{.kicker}

<!--en:01f8d489-->
- Si $X$ tiene densidad $p_X$ y $Y = g(X)$ para una aplicación suave y estrictamente monótona $g$, ¿por qué $p_Y(y) \ne p_X(g^{-1}(y))$?

<!--en:048de1b2-->
- **Se conserva la masa de probabilidad, no la altura de la densidad:** Un intervalo de anchura $\Delta x$ concentra una probabilidad $p_X(x)\Delta x$ y se estira hasta una anchura $\Delta y \approx |g'(x)|\Delta x$:
  $$p_Y(y)\,\Delta y \approx p_X(x)\,\Delta x \implies p_Y(y) = \frac{p_X(x)}{|g'(x)|}$$

<!--en:f12fc474-->
- **Regla formal en 1D:** En el intervalo imagen $g(I)$,
  $$p_Y(y) = p_X\bigl(g^{-1}(y)\bigr)\left|\frac{dg^{-1}}{dy}(y)\right|$$

<!--en:999ea26a-->
::: {.slide title="Ejemplo resuelto: log-normal frente a sustitución ingenua"}

<!--en:98f6229e-->
[Por qué el factor jacobiano 1/y desplaza el pico]{.kicker}

<!--en:42b21652-->
- Sea $X \sim \mathcal{N}(0, 1)$ y $Y = e^X > 0$. Aquí $g^{-1}(y) = \log y$ y $\left|\frac{dg^{-1}}{dy}\right| = \frac{1}{y}$, lo que produce la densidad **log-normal**:
  $$p_Y(y) = \frac{1}{y\sqrt{2\pi}}\exp\!\left(-\frac{(\log y)^2}{2}\right), \quad y > 0$$

<!--en:1cc2b201-->
- **Desplazamiento del pico:** Al derivar $\log p_Y(y) = -\log y - \frac{1}{2}(\log y)^2 + C$ se obtiene la moda **$y = e^{-1} \approx 0.368$**.

<!--en:6c8d3b92-->
- **Fallo de la expresión ingenua $p_X(\log y)$:** Omitir $1/y$ sitúa el pico en $y = 1$ y encierra un área total $\int p_X(x)e^x\,dx = \mathbb{E}[e^X] = e^{1/2} \approx 1.65 \ne 1$.

<!--en:4921b61c-->
::: {.slide title="Cambio de variables multivariante y flujos normalizantes"}

<!--en:bf9e1d7d-->
[Determinantes jacobianos en modelos generativos profundos]{.kicker}

<!--en:93b71244-->
- **Estiramiento local del volumen:** Una aplicación invertible $\mathbf{y} = g(\mathbf{x})$ expande el volumen en un factor $|\det J_g(\mathbf{x})|$, por lo que apilar $L$ capas de flujo resta $\sum_{\ell=1}^L \log|\det J_{g_\ell}|$.

<!--en:6aec98ee-->
- **Acoplamiento afín triangular (RealNVP):** Al definir $y_1 = x_1$ y $y_2 = x_2 e^{s(x_1)} + t(x_1)$, la matriz $J_g$ resulta triangular inferior con un cálculo en $O(1)$ del log-determinante $s(x_1)$.

<!--en:33f16e0f-->
::: {.slide title="Elección de coordenadas: el dardo en coordenadas polares"}

<!--en:0ba0afbc-->
[Deshacer la dependencia mediante una matriz jacobiana]{.kicker}

<!--en:cbf6bb36-->
Expresar la posición cartesiana $(x, y)$ del dardo en coordenadas polares $(r, \theta)$ mediante $(x, y) = (r\cos\theta, r\sin\theta)$:

<!--en:7fa24fdb-->
- **Aplicación de la regla de cambio de variables multivariante** de $(x, y)$ (donde $p_{X,Y} = 1/\pi$) a $(r, \theta) \in [0, 1] \times [0, 2\pi)$:
  $$p_{R,\Theta}(r, \theta) = p_{X,Y}(r\cos\theta, r\sin\theta)\,\bigl|\det J_g(r, \theta)\bigr| = \frac{1}{\pi}\cdot r = \underbrace{2r}_{p_R(r)} \cdot \underbrace{\frac{1}{2\pi}}_{p_\Theta(\theta)}$$

<!--en:41aa91ae-->
- **Factorización en coordenadas independientes:** En coordenadas cartesianas, $X$ y $Y$ quedaban acopladas por el borde circular; en coordenadas polares, la densidad conjunta se factoriza limpiamente en $R \perp \Theta$ con $p_R(r) = 2r$ y $\Theta \sim \mathrm{Unif}[0, 2\pi)$.

<!--en:962322f8-->
::: {.slide title="Repaso de conceptos: condicionamiento, varianza y matrices jacobianas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:6486c975-->
Comprobar la comprensión de las distribuciones conjuntas y las transformaciones de densidades con tres problemas:

<!--en:7fa350b5-->
1. **Techo de varianza explicada ($R^2$):** Con la ley de Eve y la descomposición del predictor óptimo, ¿cuál es el valor máximo de $R^2 = 1 - \frac{\mathbb{E}[(X - h(Y))^2]}{\mathrm{Var}(X)}$ que puede alcanzar cualquier modelo $h(Y)$ al predecir la coordenada $X$ del dardo a partir de $Y$?

<!--en:0032e632-->
2. **Correlación mínima de $n$ variables intercambiables:** Si $Y_1, \dots, Y_n$ tienen cada una varianza $\sigma^2$ y correlación por pares $\rho$, usar $\mathrm{Var}(\sum_{i=1}^n Y_i) \ge 0$ para hallar la menor correlación negativa posible $\rho$.

<!--en:9256bd60-->
3. **Densidad transformada no acotada:** Si $U \sim \mathrm{Unif}(0, 1)$, ¿cuál es la densidad $p_Y(y)$ de $Y = U^2$ en $(0, 1)$? ¿Por qué diverge cerca de $y = 0$ y, sin embargo, sigue integrando $1$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e7bfca7d-->
1. $R^2 \le \frac{\mathrm{Var}(\mathbb{E}[X \mid Y])}{\mathrm{Var}(X)}$. Para el dardo, $\mathbb{E}[X \mid Y] = 0$ es constante, por lo que $\mathrm{Var}(\mathbb{E}[X \mid Y]) = 0$ y el techo es **$R^2 = 0$** para *todo* predictor $h(Y)$.

<!--en:9713c9b2-->
2. $\mathrm{Var}(\sum_{i=1}^n Y_i) = n\sigma^2(1 + (n-1)\rho) \ge 0 \implies \boldsymbol{\rho \ge -\frac{1}{n-1}}$ (se alcanza cuando $\sum_{i=1}^n Y_i = 0$, p. ej., $Y_2 = -Y_1$ da $\rho = -1$ para $n=2$).

<!--en:4bc2abf6-->
3. $g^{-1}(y) = \sqrt{y}$ tiene derivada $\frac{1}{2\sqrt{y}}$, por lo que **$p_Y(y) = \frac{1}{2\sqrt{y}}$** en $(0, 1)$. Elevar al cuadrado comprime fuertemente los intervalos cercanos a $0$ y acumula la densidad de probabilidad hasta $\infty$ cuando $y \downarrow 0$, aunque $\int_0^1 \frac{1}{2\sqrt{y}}\,dy = [\sqrt{y}]_0^1 = 1$.

<!--en:c9d5841f-->
::: {.slide title="Resumen: distribuciones conjuntas y transformaciones"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ec071c21-->
| Operación / Teorema | Fórmula matemática | Dardo / Ejemplo de referencia | Papel en el aprendizaje profundo |

<!--en:bf9dc3dc-->
| **Marginalización** | $p_X(x) = \int_{-\infty}^\infty p_{X,Y}(x, y)\,dy$ | Disco plano $1/\pi \to$ semicírculo $\frac{2}{\pi}\sqrt{1-x^2}$ | Integrar variables latentes |

<!--en:b21f57ff-->
| **Condicionamiento e independencia** | $p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}$; $X \perp Y \iff p_{X,Y} = p_X p_Y$ | Uniforme en la cuerda $\|x\| \le \sqrt{1-y^2}$ (dependientes) | Modelos discriminativos y autorregresivos |

<!--en:fd457a2f-->
| **Predictor óptimo de error cuadrático medio** | $\mathbb{E}[(X-h(Y))^2] = \mathbb{E}[\mathrm{Var}(X\mid Y)] + \mathbb{E}[(\mathbb{E}[X\mid Y]-h(Y))^2]$ | Mejor predictor $h^\star(Y) = \mathbb{E}[X \mid Y]$ | Redes neuronales entrenadas con pérdida $L_2$ |

<!--en:cca8909e-->
::: {.slide title="Resumen: distribuciones conjuntas y transformaciones (cont.)"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:ec071c21-2-->
| Operación / Teorema | Fórmula matemática | Dardo / Ejemplo de referencia | Papel en el aprendizaje profundo |

<!--en:43b91bb6-->
| **Ley de la varianza total** | $\mathrm{Var}(X) = \mathbb{E}[\mathrm{Var}(X \mid Y)] + \mathrm{Var}(\mathbb{E}[X \mid Y])$ | Mezcla: $1.00\text{ (within)} + 2.56\text{ (between)} = 3.56$ | ANOVA, techo de $R^2$ y descomposición del ruido |

<!--en:67f30abd-->
| **Covarianza y varianza de una suma** | $\mathrm{Cov}(X,Y) = \mathbb{E}[XY]-\mu_X\mu_Y$; $\mathrm{Var}(\bar{X}_n) = \sigma^2/n$ | $\mathrm{Cov}(X,Y)=0$ en el disco pese a la dependencia | Monte Carlo $\sigma/\sqrt{n}$ y diversidad de ensambles |

<!--en:d9aba8ea-->
| **Matriz de covarianza $\boldsymbol{\Sigma}$** | $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top]$; $\mathrm{Var}(\mathbf{a}^\top\mathbf{X}) = \mathbf{a}^\top\boldsymbol{\Sigma}\mathbf{a} \ge 0$ | Disco $\boldsymbol{\Sigma} = \mathrm{diag}(1/4, 1/4)$ | PCA, blanqueamiento de características y métricas de Mahalanobis |

<!--en:2997e9d5-->
| **Regla de densidad jacobiana** | $\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\|\det J_g(\mathbf{x})\|$ | Pico log-normal $e^{-1}$; polares $p_{R,\Theta} = 2r \cdot \frac{1}{2\pi}$ | Flujos normalizantes y densidades reparametrizadas |
