<!--en:7b3eabfb-->
# Estadística

<!--en:3e4889cc-->
Todo modelo de este libro acaba evaluándose mediante un número calculado sobre
datos reservados (en inglés, held-out data): una exactitud de prueba, una
pérdida de validación o una puntuación en un benchmark. Solemos tratar ese
número como una propiedad intrínseca del modelo, aunque también refleja los
ejemplos concretos que cayeron en el conjunto de prueba. Supongamos que un
clasificador responde correctamente 912 de 1000 preguntas de prueba, lo que da
una exactitud del 91.2 %. En otro conjunto de 1000 preguntas procedentes de la
misma fuente obtendría una puntuación algo mayor o algo menor, de modo que ese
91.2 % es en realidad una realización de una variable aleatoria. Supongamos
ahora que un segundo modelo acierta 921 de esas mismas preguntas. ¿Es realmente
mejor, o este lote concreto de preguntas lo favoreció por casualidad?

<!--en:b700e944-->
La estadística responde a preguntas como esta examinando cuánto fluctuaría una
estimación a lo largo de todas las muestras alternativas que nunca extrajimos.
Esas fluctuaciones siguen una distribución, la *distribución muestral* de la
estimación, y todas las herramientas de esta sección están diseñadas para
describirla o razonar a partir de ella. Su centro y su dispersión indican si
una estimación se desvía sistemáticamente del valor verdadero y cuánto varía.
Un contraste de hipótesis comprueba si una diferencia observada
encaja con holgura dentro de la dispersión que produciría el azar por sí solo.
Un intervalo de confianza reúne todos los valores del parámetro que los datos
no pueden descartar. Y cuando ninguna fórmula cerrada describe la
distribución muestral, el bootstrap la simula directamente a partir de los
datos disponibles.

<!--en:44be3e11-->
En el aprendizaje profundo, estas herramientas son fundamentales porque casi
toda decisión de ingeniería se apoya en comparar cifras con ruido: qué modelo
desplegar, qué hiperparámetro resulta ganador o si una idea nueva sirvió de
ayuda. Actuar ante una diferencia menor que su propio ruido no es mejor que
lanzar una moneda al aire. Mientras que las secciones anteriores de este
capítulo describían cómo se comportan los datos cuando se conoce la
distribución subyacente, esta sección recorre el camino inverso y convierte los
datos observados en estimaciones con barras de error honestas. Los datos ni
siquiera tienen por qué provenir del mundo exterior. Cuando aproximamos una
esperanza promediando muestras generadas en una computadora (una estimación de
Monte Carlo), el resultado es una media muestral más, de modo que la misma
teoría proporciona su barra de error (:numref:`subsec_mdl-monte-carlo`). Del
mismo modo, la exactitud de prueba se comporta como una moneda lanzada una vez
por pregunta, por lo que la moneda de secciones anteriores (9 caras en 13
lanzamientos) reaparecerá a lo largo del camino como comprobación básica.

<!--en:9d7c5d8a-->
Si solo recuerda tres ideas de esta sección, que sean estas: el error
cuadrático medio se descompone limpiamente en sesgo al cuadrado más varianza;
un valor $p$ sigue una distribución uniforme cuando la hipótesis nula es
verdadera; y un intervalo de confianza es el conjunto de valores del parámetro
que un contraste de hipótesis no rechaza. En una primera lectura, puede revisar
por encima el análisis de la consistencia y el método delta. Tenga presente una
salvedad en todo momento: cada garantía expuesta a continuación supone que el
estimador o el contraste se eligió *antes* de observar los datos. Al final de
la sección veremos con qué facilidad se rompen esas garantías cuando no es así.

<!--en:9627cba8-->
## Los estimadores y su distribución muestral

<!--en:43ee10e4-->
Antes de decidir cuánto confiar en esa exactitud del 91.2 %, necesitamos un
nombre preciso para la regla que la produjo y un modelo probabilístico sencillo
de cómo se obtuvieron las preguntas de prueba.

<!--en:14eb52b4-->
### Estimadores y proporción muestral

<!--en:c27cf192-->
Un *estimador* es cualquier regla que transforma una muestra $x_1,\ldots,x_n$
en un número $\hat\theta_n$ destinado a aproximar un parámetro desconocido
$\theta$. La media muestral, la mediana muestral y la fracción de respuestas
correctas en un conjunto de prueba son todos estimadores. Como los datos son
aleatorios, $\hat\theta_n$ también lo es, y su distribución a lo largo de
muestras repetidas de tamaño $n$ es su *distribución muestral*.

<!--en:fe018916-->
Para modelar la exactitud de prueba del clasificador, sea $x_i=1$ si el modelo
responde correctamente a la pregunta $i$ y $x_i=0$ en caso contrario. Si
suponemos que las preguntas de prueba se extraen de forma independiente de un
gran banco en el que la exactitud verdadera del clasificador es $\theta$, los
indicadores $x_i$ son variables aleatorias de Bernoulli independientes e
idénticamente distribuidas (i.i.d.) con media $\theta$. La estimación es la
proporción muestral $\hat\theta$ de respuestas correctas entre las $n$
preguntas. Por linealidad de la esperanza, $\mathbb{E}[\hat\theta]=\theta$, y
como en la :numref:`sec_prob`, su varianza es
$\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$. En otras palabras, la proporción
muestral está centrada justo en la exactitud verdadera y su error típico se
reduce a un ritmo de $1/\sqrt n$. Al sustituir $\theta=0.912$ y $n=1{,}000$ se
obtiene una desviación estándar de
$\sqrt{0.912\cdot0.088/1000}\approx0.0090$, es decir, alrededor de 0.9 puntos
porcentuales. Por el teorema del límite central, la distribución muestral se
aproxima muy bien mediante una gaussiana, de modo que aproximadamente el 95 %
de los conjuntos de prueba arrojan una exactitud a menos de $\pm1.8$ puntos
porcentuales de $\theta$.

<!--en:2374dd4c-->
En lugar de depender solo de fórmulas, podemos observar esta distribución
muestral directamente. Simulemos 10 000 conjuntos de prueba independientes de
1000 preguntas para un clasificador cuya exactitud verdadera es $0.912$ y
comprobemos la media y la dispersión de las exactitudes resultantes.

<!--en:3cf80c7f-->
Tal como predijo la fórmula, las exactitudes simuladas se agrupan en torno a
$0.912$ con una desviación estándar de $0.0090$. Esa nube de 10 000 números,
que representa exactitudes en conjuntos de prueba hipotéticos que nunca
extrajimos, es el objeto sobre el que razona cada herramienta de esta sección.

<!--en:4793216c-->
Volvamos ahora al segundo modelo, que respondió correctamente 921 preguntas. Si
su puntuación se hubiera medido en un conjunto de prueba independiente de 1000
preguntas, la diferencia observada de $0.009$ entre ambas exactitudes tendría
una desviación estándar de $\sqrt{0.0090^2+0.0085^2}\approx0.012$, donde
$0.0085$ resulta de evaluar la misma fórmula en $0.921$. Una diferencia de
$0.009$ equivale apenas a unas 0.7 veces su propio error estándar, muy lejos de
bastar para distinguir ambos modelos. Aquí, sin embargo, los dos modelos se
evaluaron sobre las *mismas* 1000 preguntas. En la
:numref:`subsec_mdl-paired-comparisons` veremos cuánto más precisa se vuelve la
comparación al aprovechar ese conjunto de prueba compartido.

<!--en:78261cde-->
### Sesgo y varianza

<!--en:1ce619a2-->
Un estimador puede fallar respecto al valor verdadero de dos maneras distintas:
apuntar fuera del centro en promedio o dispersarse mucho alrededor de su propio
promedio. El *sesgo* (en inglés, bias) de $\hat\theta_n$ mide el primer tipo de
error, la desviación sistemática entre el valor medio del estimador y el
parámetro verdadero,

<!--en:f0deca55-->
donde la esperanza se toma sobre la extracción aleatoria de la muestra. Cuando
el sesgo es cero para todo valor posible de $\theta$, decimos que el estimador
es *insesgado* (en inglés, unbiased). La *varianza* mide el segundo tipo de
error, cuánto fluctúa $\hat\theta_n$ alrededor de su propio centro, y su raíz
cuadrada es el *error estándar*,

<!--en:ee3ce9a8-->
En pocas palabras, el sesgo indica dónde caen las estimaciones en promedio,
mientras que el error estándar indica a qué distancia de ese promedio cae una
extracción típica. En el ejemplo de exactitud, la proporción muestral tiene
sesgo $0$ y error estándar $0.009$. Observemos que la varianza se mide en torno
a la propia media del estimador, no en torno a $\theta$: una regla obstinada
que ignora los datos por completo y devuelve siempre $0.5$ tiene varianza cero,
por lo que todo su error proviene del sesgo.

<!--en:3a027d2c-->
### La varianza muestral

<!--en:93d6d93e-->
La proporción muestral es insesgada, lo que podría hacer pensar que la ausencia
de sesgo es algo automático. Sin embargo, aparece un estimador sesgado en
cuanto intentamos calcular un error estándar a partir de los datos. El error
estándar de una media muestral depende de la varianza poblacional $\sigma^2$,
que casi nunca se conoce y debe estimarse a partir de la misma muestra. La
elección más natural es la *varianza de sustitución* (en inglés, plug-in
variance), el promedio de las desviaciones al cuadrado respecto a la media
muestral $\bar x$,

<!--en:0b64bdaa-->
Sorprendentemente, $s_0^2$ resulta sistemáticamente demasiado pequeña. ¿Por
qué? Porque $\bar x$ es el único punto que minimiza la suma de desviaciones al
cuadrado para *esta* muestra concreta. Medir las desviaciones respecto a la
media verdadera $\mu$, que es un punto distinto, produce siempre una suma
mayor, de modo que sustituir $\mu$ por $\bar x$ encoge el numerador.

<!--en:082a5c5c-->
La muestra no trivial más pequeña, $n=2$, hace evidente la magnitud de esta
contracción. Aquí la media muestral es el punto medio entre $x_1$ y $x_2$, por
lo que ambas desviaciones son iguales a $\pm(x_1-x_2)/2$, lo que da

<!--en:f07e6b6e-->
Como $x_1$ y $x_2$ son independientes con media $\mu$ y varianza $\sigma^2$, su
diferencia $x_1-x_2$ tiene media $0$ y varianza $2\sigma^2$. Por tanto, el
miembro derecho tiene esperanza $\sigma^2$. Si dividimos por $n=2$, obtenemos
$\sigma^2/2$ en promedio, solo la mitad de la varianza verdadera. Si en su
lugar dividimos por $n-1=1$, recuperamos $\sigma^2$ en promedio.
Lo notable es que exactamente la misma corrección por $n-1$ elimina el sesgo
para todo tamaño muestral $n$.

<!--en:64e20ec2-->
**Proposición (varianza muestral insesgada).** *Sean $x_1,\ldots,x_n$ i.i.d.
con media $\mu$ y varianza finita $\sigma^2$, y sea $n\ge2$. Entonces*

<!--en:44a6ea0b-->
**Demostración.** Para comparar las desviaciones alrededor de $\bar x$ con las
que se miden alrededor de $\mu$, escribimos
$x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ y desarrollamos el cuadrado. Al usar
$\sum_i(x_i-\mu)=n(\bar x-\mu)$ para simplificar el término cruzado, obtenemos

<!--en:7ad3f523-->
El término cruzado es el doble del último término con signo opuesto, de modo
que centrar en $\bar x$ en vez de en $\mu$ resta $n(\bar x-\mu)^2$ a la suma de
cuadrados. Tomamos ahora esperanzas en ambos lados. Cada término
$\mathbb{E}[(x_i-\mu)^2]$ vale $\sigma^2$, por lo que la primera suma tiene
esperanza $n\sigma^2$. Por su parte, la media muestral tiene varianza
$\sigma^2/n$, de donde $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$. La suma de
desviaciones al cuadrado tiene, por tanto, esperanza $(n-1)\sigma^2$, y al
dividir por $n-1$ resulta $\mathbb{E}[s^2]=\sigma^2$. $\blacksquare$

<!--en:d4f11f51-->
Una forma útil de recordar este factor es mediante los *grados de libertad*.
Las $n$ desviaciones $x_i-\bar x$ están obligadas a sumar cero, de modo que
solo $n-1$ de ellas pueden variar libremente: estimar $\bar x$ a partir de los
datos consume un grado de libertad. La varianza de sustitución $s_0^2$ tiene
sesgo $\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$, lo cual importa cuando $n$
es pequeño y desaparece a medida que la muestra crece.

<!--en:8eb90549-->
Conviene tener en cuenta una salvedad: la ausencia de sesgo no sobrevive a las
transformaciones no lineales. Por la desigualdad de Jensen aplicada a la
función raíz cuadrada, que es cóncava,
$\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, con desigualdad estricta
siempre que $s$ no sea constante. Para datos gaussianos con $n=2$, la
desviación estándar muestral es $s=|x_1-x_2|/\sqrt2$, cuya esperanza vale
$\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$. Así pues, tomar la raíz
cuadrada de una estimación insesgada de la varianza sigue subestimando la
desviación estándar en un 20 % en promedio.

<!--en:b9cc5622-->
En las bibliotecas numéricas, la elección entre estos dos denominadores se
indica con una opción de «delta de grados de libertad» (en inglés, delta
degrees of freedom): `np.var(x, ddof=0)` divide por $n$, mientras que
`np.var(x, ddof=1)` divide por $n-1$.

<!--en:76077a21-->
### La descomposición en sesgo y varianza

<!--en:3b8be72c-->
Para ver cómo interactúan el sesgo y la varianza, construyamos un estimador que
intercambia deliberadamente uno por la otra. Supongamos que observamos $n=30$
mediciones ruidosas $x_i\sim\mathcal N(\theta,\sigma^2)$ con $\theta=1$ y
$\sigma=4$. La media muestral ordinaria $\bar x$ es insesgada, con varianza
$\sigma^2/n=16/30\approx0.533$ (error estándar $0.73$). Consideremos ahora la
*media contraída* (en inglés, shrunk mean) $c\,\bar x$ para un factor $0<c<1$,
que acerca la media muestral a $0$. Acercarla a cero introduce un sesgo de
$c\theta-\theta=(c-1)\theta$, pero también comprime la varianza a
$c^2\sigma^2/n$. Con $c=0.65$, el sesgo es $-0.35$, mientras que el error
estándar cae bruscamente de $0.73$ a $0.47$. La
:numref:`fig_mdl-sampling-distribution` muestra ambas distribuciones muestrales
una junto a la otra.

<!--en:a261a77d-->
![Distribuciones muestrales de dos estimadores de $\theta=1$ a partir de 30 extracciones de $\mathcal N(1,16)$. Izquierda: la media muestral $\bar x$, con sesgo 0 y error estándar 0.73. Derecha: la media contraída $0.65\,\bar x$, con sesgo $-0.35$ y error estándar 0.47. El sesgo es el desplazamiento del centro respecto a $\theta$; el error estándar es la anchura.](../img/mdl-prob-sampling-distribution.svg)

<!--en:e5f6cee1-->
¿Qué estimador es realmente mejor? La media contraída está sistemáticamente
desviada del objetivo, pero como se dispersa mucho menos, una realización
individual suele caer más cerca de $\theta$ que $\bar x$. Para zanjar la
comparación, necesitamos una única medida que tenga en cuenta ambos errores a
la vez. El *error cuadrático medio* (en inglés, mean squared error, MSE) es la
distancia cuadrática promedio del estimador al parámetro verdadero,

<!--en:583bd0ff-->
Afortunadamente, el MSE se descompone limpiamente en las dos cantidades que
acabamos de definir.

<!--en:d7c15436-->
**Proposición (descomposición en sesgo y varianza).** *Si $\hat\theta_n$ tiene
varianza finita, entonces*

<!--en:17beb657-->
**Demostración.** Sea $m=\mathbb{E}[\hat\theta_n]$ el centro del estimador, y
sumemos y restemos $m$ dentro del cuadrado:

<!--en:53116c37-->
Tomamos ahora esperanzas término a término. El primer término da
$\textrm{Var}(\hat\theta_n)$ y el tercero es la constante
$\textrm{Bias}(\hat\theta_n)^2$. El término cruzado se anula porque $m-\theta$
es una constante y $\mathbb{E}[\hat\theta_n-m]=0$ por definición de $m$.
$\blacksquare$

<!--en:52a64ccb-->
Hay una forma geométrica muy clara de imaginar esta identidad: es el teorema de
Pitágoras disfrazado. Si tratamos las variables aleatorias como vectores
dotados del producto interno $\langle U,V\rangle=\mathbb{E}[UV]$, entonces la
fluctuación de media cero $\hat\theta_n-m$ es ortogonal a toda constante $a$,
ya que $\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$.
Escribir el error total $\hat\theta_n-\theta$ como la suma de esta fluctuación
y del sesgo constante $m-\theta$ lo descompone, por tanto, en dos catetos
perpendiculares de longitudes $\textrm{se}$ y $|\textrm{Bias}|$, cuyos
cuadrados suman el cuadrado de la hipotenusa $\textrm{MSE}$. Desde este punto
de vista, $\mathbb{E}[X]$ es la proyección ortogonal de $X$ sobre el subespacio
de las constantes, la misma proyección que vimos en la
:numref:`sec_mdl-geometry-linear-algebraic-ops`, donde la esperanza desempeña
el papel del producto escalar. La :numref:`fig_mdl-stat-mse-triangle` ilustra
este triángulo rectángulo.

<!--en:9fec67e3-->
![La descomposición en sesgo y varianza como teorema de Pitágoras para estimadores de $\theta=1$ a partir de 30 extracciones de $\mathcal N(1,16)$. Cada estimador se sitúa en la coordenada horizontal $|\textrm{bias}|$ y la coordenada vertical $\textrm{se}$, de modo que su distancia al origen es $\sqrt{\textrm{MSE}}$. Contraer $\bar x$ a $0.65\,\bar x$ añade un cateto horizontal de 0.35 pero reduce el cateto vertical de 0.73 a 0.47, lo que acorta la hipotenusa a 0.59 y sitúa al estimador dentro de la circunferencia discontinua de los estimadores tan exactos como $\bar x$. La mediana muestral es insesgada, pero queda fuera de la circunferencia.](../img/mdl-prob-stat-mse-triangle.svg)

<!--en:4cc01fb7-->
Con esta descomposición podemos ordenar cuantitativamente los estimadores. En
el problema de 30 observaciones, la fórmula predice un MSE de $0.533$ para la
media muestral (todo varianza) y de $0.123+0.225=0.348$ para la media contraída
$0.65\,\bar x$. ¿Qué ocurre con la mediana muestral? Por simetría de la
gaussiana es insesgada, aunque todavía no tenemos una fórmula para su varianza.
Simulemos 10 000 conjuntos de datos de tamaño 30 y comparemos empíricamente los
tres estimadores.

<!--en:c57421f9-->
Para cada estimador en `estimates`, calculamos ahora su sesgo al cuadrado
empírico, su varianza y su MSE total en los 10 000 conjuntos de datos simulados
y comparamos la suma $\textrm{Bias}^2 + \textrm{Var}$ con las predicciones
analíticas:

<!--en:e1edcad2-->
La simulación confirma las fórmulas: la media muestral presenta un MSE cercano
a $0.53$, mientras que la media contraída se queda en $0.12+0.23=0.35$. La
mediana muestral queda rezagada alrededor de $0.80$; aunque es insesgada, su
varianza es aproximadamente una vez y media la de $\bar x$. La conclusión es
clara: un estimador sesgado puede superar con creces a uno insesgado, y la
ausencia de sesgo no garantiza exactitud.

<!--en:8bbb1b7c-->
### La media contraída y el compromiso

<!--en:8071f20b-->
Esta comparación plantea enseguida una pregunta práctica: ¿cuánto sesgo
conviene aceptar a cambio de una menor varianza? Para la media contraída
$c\,\bar x$, podemos resolver este compromiso en forma cerrada. Al sustituir su
sesgo y su varianza en la :eqref:`eq_mdl-bias-variance`, obtenemos

<!--en:7a17c401-->
Al contraer $c$ hacia cero, el sesgo al cuadrado crece mientras la varianza
disminuye. Derivar respecto a $c$ e igualar
$-2(1-c)\theta^2+2c\,\sigma^2/n=0$ da el factor de contracción óptimo y su
error mínimo,

<!--en:5918f931-->
La contracción óptima supera siempre a la media muestral sin contraer, y ayuda
especialmente cuando el ruido $\sigma^2/n$ es grande respecto a la señal
$\theta^2$. Para los valores de nuestro ejemplo ($\theta=1$, $\sigma=4$,
$n=30$), la fórmula da $c^\star=1/1.533\approx0.65$, el factor que elegimos
antes, y reduce el MSE de $0.533$ a $0.348$. La
:numref:`fig_mdl-bias-variance-u-curve` representa ambas componentes del error
y su suma en función de $c$. Aquí la clásica curva en forma de U es exacta, ya
que resulta de sumar una parábola decreciente y otra creciente.

<!--en:7d91e984-->
![Sesgo al cuadrado y varianza de la media contraída $c\,\bar x$ en función de $c$, para $\theta=1$, $\sigma=4$ y $n=30$. Su suma, el MSE, alcanza el mínimo en $c^\star\approx0.65$, donde baja a 0.35 frente a 0.53 para la media muestral sin contraer en $c=1$.](../img/mdl-prob-bias-variance-u-curve.svg)

<!--en:d95323c6-->
Por supuesto, hay un inconveniente: $c^\star$ depende del parámetro desconocido
$\theta$, así que no podemos calcularlo directamente a partir de los datos.
Peor aún, elegir un factor de contracción fijo sin conocer $\theta$ puede salir
muy mal. Si la media verdadera fuera $\theta=10$, usar el mismo $c=0.65$
produciría un sesgo de $-3.5$ y un MSE de $12.25+0.23\approx12.5$, más de
veinte veces peor que el $0.533$ de $\bar x$. Contraer hacia $0$ solo ayuda
cuando el valor verdadero está realmente cerca de $0$. El ejercicio
:exref:`ex_mdl-statistics-shrinking-mean` analiza qué ocurre cuando sustituimos
una estimación de $\theta$ en $c^\star$, y el ejercicio
:exref:`ex_mdl-statistics-stein` revela una sorpresa célebre: en tres o más
dimensiones, una contracción similar guiada por los datos supera a la media
muestral para *todo* valor de $\theta$.

<!--en:f6ac78f2-->
Este mismo compromiso entre sesgo y varianza rige la predicción supervisada. En
cualquier entrada fija $x$, la predicción $\hat f(x)$ de un modelo entrenado
con un conjunto de datos aleatorio es un estimador de la función de regresión
verdadera $f^*(x)$. Su error cuadrático esperado en una etiqueta nueva es igual
al MSE de ese estimador más la varianza irreducible del ruido en las etiquetas
(:numref:`sec_generalization_basics`). En muchas familias de modelos, añadir
flexibilidad reduce el sesgo a costa de aumentar la varianza, y la
regularización actúa de manera muy parecida al factor de contracción $c$
:cite:`Geman.Bienenstock.Doursat.1992`. Conviene recordar, no obstante, que el
error de prueba en los modelos sobreparametrizados modernos no siempre traza
una simple forma de U: más allá del umbral de interpolación, donde un modelo
ajusta exactamente sus datos de entrenamiento, el error de prueba puede
descender por segunda vez (:numref:`subsec_mdl-double-descent-example`).

<!--en:5f5d149f-->
### Consistencia y eficiencia

<!--en:8807af35-->
El sesgo y la varianza evalúan un estimador para un tamaño muestral $n$ fijo.
Una cuestión distinta es qué ocurre a medida que reunimos más y más datos:
¿acaba la estimación estabilizándose en el valor verdadero? Decimos que un estimador
$\hat\theta_n$ es *consistente* si *converge en probabilidad* a $\theta$, es
decir,

<!--en:26b82330-->
lo que escribimos $\hat\theta_n\xrightarrow{P}\theta$. Intuitivamente, para
cualquier tolerancia $\varepsilon>0$, la probabilidad de alejarse de $\theta$
en más de $\varepsilon$ tiende a cero conforme crece la muestra.

<!--en:53908f02-->
La descomposición en sesgo y varianza ofrece una vía rápida para comprobar la
consistencia. Aplicar la desigualdad de Markov
(:numref:`sec_mdl-random_variables`) a la variable aleatoria no negativa
$(\hat\theta_n-\theta)^2$ con umbral $\varepsilon^2$ acota la probabilidad de
un error grande directamente mediante el MSE:

<!--en:13ec8c50-->
En consecuencia, si tanto el sesgo como la varianza tienden a cero cuando
$n\to\infty$, el estimador es necesariamente consistente. Ninguna de las dos
condiciones basta por sí sola. Conservar únicamente la primera observación,
$\hat\theta_n=x_1$, es insesgado para todo $n$, pero su varianza permanece
estancada en $\sigma^2$, por lo que nunca converge. A la inversa, $\bar x+1$
tiene varianza $\sigma^2/n\to0$, pero converge al valor equivocado. La varianza
de sustitución $s_0^2$ ilustra el punto medio afortunado: aunque está sesgada
para todo $n$ finito, tanto su sesgo $-\sigma^2/n$ como su varianza (suponiendo
un cuarto momento finito) tienden a cero al crecer $n$, de modo que es
consistente.

<!--en:4c98a95a-->
Aplicar esta cota a la media muestral produce el resultado fundamental que hace
que promediar funcione.

<!--en:2822b65a-->
**Proposición (ley débil de los grandes números).** *Si $x_1,\ldots,x_n$ son
i.i.d. con media $\mu$ y varianza finita $\sigma^2$, entonces la media muestral
$\bar x_n=\frac1n\sum_{i=1}^n x_i$ satisface*

<!--en:f36d634f-->
**Demostración.** Por linealidad de la esperanza, $\mathbb{E}[\bar x_n]=\mu$,
luego el sesgo es cero. Como las variables son independientes, la varianza de
su suma es la suma de sus varianzas, lo que da
$\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$. Al sustituir
$\textrm{MSE}=\sigma^2/n$ en la cota de Markov anterior se obtiene la
desigualdad, cuyo miembro derecho tiende a cero cuando $n\to\infty$.
$\blacksquare$

<!--en:708e6d6f-->
De hecho, la ley se cumple bajo el supuesto más débil de media finita
$\mathbb{E}|x_1|<\infty$, aunque la demostración es más larga
:cite:`Wasserman.2013`. Este sencillo teorema sustenta gran parte del
aprendizaje automático: explica por qué converge una estimación de Monte Carlo
de una integral, por qué la exactitud en un conjunto de prueba grande refleja
la exactitud verdadera y por qué la pérdida de entrenamiento promedio sigue de
cerca a la pérdida esperada. Dicho esto, la cota en sí es bastante holgada.
Para nuestro clasificador con una exactitud del 91.2 % sobre 1000 preguntas,
solo garantiza que la exactitud de prueba se desvíe de $\theta$ en más de 3
puntos porcentuales con probabilidad como máximo
$0.0803/(1000\cdot0.03^2)\approx0.09$, mientras que la aproximación gaussiana
sitúa esa probabilidad cerca de $0.001$. Su verdadera fuerza es la generalidad:
no supone nada más allá de una varianza finita. En la
:numref:`sec_mdl-concentration-generalization` deduciremos cotas mucho más
ajustadas cuando se cumplen supuestos más fuertes sobre las colas.

<!--en:b667d19f-->
La consistencia es solo un punto de partida; no distingue entre dos estimadores
consistentes. Entre estimadores insesgados, el de menor varianza es más
*eficiente*, lo que significa que logra la misma precisión con menos muestras.
Para datos gaussianos, tanto la media muestral como la mediana muestral son
insesgadas para $\mu$, pero para $n$ grande la varianza de la mediana es
aproximadamente $\frac{\pi}{2}\,\sigma^2/n$ (ejercicio
:exref:`ex_mdl-statistics-median-se`). Por tanto, la mediana necesita alrededor
de $\pi/2\approx1.57$ veces más datos para igualar el error estándar de la
media, lo que le da una eficiencia de $2/\pi\approx64\%$. La simulación con
$n=30$ ya apuntaba a esta razón: $0.80$ frente a $0.53$. En cambio, la
proporción muestral alcanza la menor varianza posible entre todos los
estimadores insesgados de un parámetro de Bernoulli, un límite inferior
fundamental conocido como la cota de Cramér-Rao
(:numref:`subsec_mdl-cramer-rao`).

<!--en:855dbc7b-->
### Estimación de Monte Carlo

<!--en:3fc181ac-->
Hasta ahora, nuestras muestras procedían de datos externos: preguntas de
prueba, mediciones ruidosas o ejecuciones de entrenamiento. Sin embargo, a la
ley de los grandes números no le importa de dónde provienen las muestras, lo
que convierte la media muestral en una poderosa herramienta computacional. La
mayoría de las esperanzas que aparecen en el aprendizaje profundo (una pérdida
esperada, una constante de normalización o el gradiente de cualquiera de ellas)
son integrales sin forma cerrada, a menudo en miles de dimensiones donde las
cuadrículas numéricas resultan prohibitivamente costosas. Incluso cuando no
podemos construir una cuadrícula, normalmente sí podemos extraer muestras. La
idea se remonta a las primeras computadoras electrónicas
:cite:`Metropolis.Ulam.1949`: para aproximar $\mathbb{E}[g(X)]$ para una
variable aleatoria $X$ con densidad $p$, extraemos muestras independientes
$x_1,\dots,x_n$ de $p$ y promediamos los valores de la función,

<!--en:791ea291-->
Podemos concebir una estimación de **Monte Carlo** como una suma de Riemann
cuyos puntos de evaluación se eligen al azar con el mismo peso $1/n$, lo que
concentra automáticamente más puntos allí donde la densidad $p$ es alta. Por
la ley de los grandes números (:eqref:`eq_mdl-lln`), este promedio es insesgado
y converge a $\mathbb{E}[g(X)]$ cuando $n\to\infty$. Su tasa de convergencia
viene regida por su varianza: si $X_1,\dots,X_n$ son i.i.d. con densidad $p$ y
$\sigma^2=\textrm{Var}(g(X))$ es finita, entonces

<!--en:9a72057b-->
No hay nada matemáticamente nuevo aquí: es la misma varianza $\sigma^2/n$ de
una media muestral de la ley de los grandes números, con $g(X_i)$ en el papel
de $x_i$ (:numref:`sec_mdl-joint-distributions`). Lo notable es la
consecuencia. La raíz del error cuadrático medio disminuye como
$\sigma/\sqrt n$. A primera vista es lento: ganar una cifra decimal adicional
de precisión requiere 100 veces más muestras. Sin embargo, la dimensión de $x$
nunca aparece en el exponente, y esa independencia respecto a la dimensión es
precisamente la razón por la que el muestreo funciona en altas dimensiones. El
único requisito esencial es que la varianza sea finita; como vimos en la
:numref:`sec_mdl-random_variables`, las colas pesadas pueden arruinar un
promedio (véase el ejercicio
:exref:`ex_mdl-random-variables-heavy-tail-averages`).

<!--en:bd13e2ba-->
Comparemos esto con una cuadrícula determinista. Alcanzar un espaciado
$\epsilon$ en $d$ dimensiones requiere $N=\epsilon^{-d}$ puntos de evaluación.
La regla del extremo izquierdo de la :numref:`sec_mdl-integral_calculus` tiene
un error proporcional a $\epsilon=N^{-1/d}$, y una regla de segundo orden como
la *regla del punto medio* (evaluar cada celda en su centro) mejora esto a
$\epsilon^2=N^{-2/d}$. Monte Carlo, en cambio, conserva su tasa $N^{-1/2}$ en
cualquier dimensión. En una dimensión, la cuadrícula del punto medio gana con
facilidad; en $d=4$, los exponentes empatan; en $d=10$, la cuadrícula se
ralentiza a $N^{-1/5}$ mientras Monte Carlo sigue convergiendo a $N^{-1/2}$.
Aunque el numerador $\sigma$ todavía puede crecer con $d$, el exponente nunca
se degrada (ejercicio :exref:`ex_mdl-integral-calculus-grids-monte-carlo`).

<!--en:fc6c3a9c-->
Veamos esta tasa $1/\sqrt n$ en acción sobre una integral concreta:
$\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$ para $U$ uniforme en $[0,1]$. Su
valor exacto es $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$. A
continuación seguimos el promedio acumulado a lo largo de potencias de diez y
comparamos el error real con la escala predicha $\sigma/\sqrt n$, donde
$\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$ se estima a partir de las muestras.

<!--en:1e476f83-->
Los errores observados siguen de cerca la escala predicha $\sigma/\sqrt n$,
aunque cada fila sigue siendo una sola realización aleatoria: un error
individual rara vez supera $\sigma/\sqrt n$ en más de un factor de dos o tres,
y en ocasiones cae muy por debajo. Para ver cómo se comporta el error de forma
continua a lo largo de los tamaños muestrales, representemos un promedio
acumulado en 200 valores de $n$ espaciados logarítmicamente junto con la raíz
del error cuadrático medio sobre 200 ejecuciones independientes, que es la
magnitud exacta que predice la :eqref:`eq_mdl-mc-variance`.

<!--en:1bb9ef08-->
Observemos la diferencia entre ambas curvas. Un único promedio acumulado oscila
por encima y por debajo de la recta teórica porque sus valores en $n$ cercanos
comparten casi las mismas muestras, y cae en picado cada vez que el error cruza
el cero. En cambio, la raíz del error cuadrático medio promediada sobre 200
ejecuciones independientes se mantiene dentro de un margen de aproximadamente
un 20 % respecto a $\sigma/\sqrt n$ para todo $n$ y desciende de manera
constante con pendiente $-\tfrac12$ a lo largo de los cuatro órdenes de
magnitud.

<!--en:3eb1c7e2-->
## Contraste de hipótesis

<!--en:ae38a93e-->
Una barra de error indica cuánta incertidumbre rodea a una sola estimación, pero la mayoría de las decisiones en aprendizaje automático comparan dos: ¿una nueva arquitectura, un nuevo optimizador o una técnica de regularización realmente superó al modelo de referencia (en inglés, baseline)? En esta subsección, primero construiremos desde cero una prueba de comparación mediante simulación, luego deduciremos su equivalente en forma cerrada y, por último, analizaremos cuántos datos necesita un experimento para detectar de forma fiable una mejora real.

<!--en:5b2aff34-->
### Comparación de dos modelos

<!--en:65471322-->
El entrenamiento de una red neuronal es intrínsecamente aleatorio: la inicialización de pesos, el barajado de los datos y las máscaras de dropout varían con la semilla aleatoria, por lo que ejecutar exactamente el mismo script de entrenamiento dos veces produce exactitudes de prueba ligeramente distintas. Supongamos que entrenamos el modelo A y el modelo B con 20 semillas cada uno y registramos sus exactitudes en el conjunto de prueba. Imaginemos que el ruido entre semillas desplaza una ejecución individual en torno a un punto porcentual, mientras que el modelo B es realmente mejor por 0.8 puntos porcentuales. Con solo esos 40 números, ¿podemos saber si B es mejor? El resumen natural es la diferencia entre las dos exactitudes medias, que servirá como *estadístico de contraste* (en inglés, test statistic).

<!--en:920bacf2-->
Todo contraste de hipótesis comienza formulando la afirmación escéptica que intenta refutar. Aquí, la *hipótesis nula* $H_0$ afirma que ambas listas de exactitudes provienen de la misma distribución, por lo que ambos modelos rinden igual en promedio. La *hipótesis alternativa* $H_A$ afirma que sus distribuciones difieren. A continuación nos preguntamos: si $H_0$ fuera cierta, ¿cuán sorprendente sería observar una diferencia al menos tan grande como la obtenida? Si esa diferencia resultara muy improbable solo por azar, *rechazamos* $H_0$; de lo contrario, *no la rechazamos*. Esta redacción asimétrica es deliberada: no rechazar $H_0$ no demuestra que los modelos sean iguales, del mismo modo que un veredicto de «no culpable» en un juicio no demuestra la inocencia.

<!--en:1f4c3ada-->
### La prueba de permutación

<!--en:21d68828-->
Para juzgar si una diferencia observada resulta sorprendente bajo $H_0$, necesitamos conocer su distribución cuando $H_0$ se cumple, llamada *distribución nula*. De forma notable, podemos construir esta distribución directamente a partir de los datos sin suponer gaussianidad ni ninguna otra forma paramétrica, mediante una *prueba de permutación* :cite:`Fisher.1935`. La lógica es sencilla: si ambas listas provinieran realmente de la misma distribución, las etiquetas «A» y «B» no aportarían ninguna información. Cualquier reasignación de los 40 números en dos grupos de 20 habría sido igual de probable que la partición observada. Al barajar las etiquetas, volver a calcular la diferencia de medias y repetir el proceso $R$ veces, trazamos el intervalo de diferencias que produce el puro azar. La función auxiliar siguiente vectoriza los $R$ barajados a la vez y cuenta con qué frecuencia una diferencia barajada es al menos tan grande en magnitud como la observada.

<!--en:8dc0739c-->
Al incluir el etiquetado observado como uno de los $R+1$ barajados se obtiene el *valor $p$*,

<!--en:36c7221a-->
que estima la probabilidad, bajo $H_0$, de observar una diferencia al menos tan extrema como la que vimos en realidad. Un valor $p$ diminuto indica que una diferencia tan grande rara vez ocurriría si las etiquetas carecieran de significado. Observemos que este valor $p$ es *bilateral*: las diferencias grandes en cualquiera de los dos sentidos cuentan en contra de $H_0$. (Si solo nos preguntáramos si B supera a A, una prueba unilateral contaría únicamente las diferencias barajadas al menos tan grandes como la diferencia positiva observada).

<!--en:882d0c79-->
Antes de mirar los datos, fijamos un *nivel de significación* $\alpha$, convencionalmente $\alpha=0.05$, y acordamos rechazar $H_0$ siempre que $p\le\alpha$. Ejecutemos un experimento simulado con los números anteriores para ver la prueba en acción.

<!--en:ee82cc90-->
Como cada experimento utiliza semillas nuevas, la diferencia observada fluctúa alrededor del valor verdadero $0.008$ de una ejecución a otra. En la mayoría de las ejecuciones, $p$ cae por debajo de $0.05$ y la prueba rechaza $H_0$, pero en una minoría apreciable no la rechaza, como puede suceder aquí. Con un punto porcentual completo de ruido entre semillas, 20 semillas por modelo no siempre bastan para detectar una ganancia de 0.8 puntos. En breve mediremos con precisión con qué frecuencia ocurre esto y veremos que refleja el tamaño muestral del experimento más que un defecto de la prueba.

<!--en:e0791c8d-->
Representar un histograma de las diferencias barajadas junto con la diferencia observada (y su reflejo negativo) permite visualizar la distribución nula.

<!--en:4cc8a21b-->
Aunque la prueba de permutación no supuso nada sobre la forma de los datos, las diferencias barajadas se acomodan en una curva acampanada bien definida centrada en cero, mientras que la diferencia observada suele caer en una de las colas. Lo mejor es que exactamente el mismo procedimiento sirve para *cualquier* estadístico resumen de dos grupos: una diferencia de medianas, de tasas de error o de pérdidas de validación. (Cuando se comparan medias en forma cerrada, su equivalente clásico es la prueba $t$ de Welch). Todo contraste de hipótesis sigue la misma disciplina: formular $H_0$ y $H_A$, fijar $\alpha$ y elegir un tamaño muestral suficiente para detectar un efecto relevante, y solo entonces recopilar los datos, calcular el valor $p$ y rechazar $H_0$ si $p\le\alpha$.

<!--en:2ade0f15-->
### La prueba $z$

<!--en:951e309a-->
Mientras que el barajado construye la distribución nula de forma empírica, suponer datos gaussianos con varianza conocida proporciona fórmulas cerradas tanto para el valor $p$ como para la tasa de detección. Supongamos que $x_1,\ldots,x_n$ son i.i.d. $\mathcal N(\mu,\sigma^2)$ con $\sigma$ conocida, y deseamos contrastar $H_0\!:\mu=0$. Estandarizamos la media muestral dividiéndola por su error estándar para formar el estadístico de contraste

<!--en:cca82d0e-->
Bajo $H_0$, $\bar x\sim\mathcal N(0,\sigma^2/n)$, por lo que $T$ sigue una distribución normal estándar. Denotemos por $\Phi$ la función de distribución acumulada de la normal estándar y por $z_q$ su cuantil $q$, definido por $\Phi(z_q)=q$ (por ejemplo, $z_{0.975}\approx1.96$). El valor $p$ bilateral es $2(1-\Phi(|T|))$, de modo que la condición $p\le\alpha$ equivale a $|T|\ge z_{1-\alpha/2}$. Con $\alpha=0.05$, rechazamos $H_0$ siempre que la media muestral se sitúe a más de $1.96$ errores estándar de $0$. La :numref:`fig_mdl-statistical_significance` resalta estas dos colas de rechazo.

<!--en:922bf473-->
![Región de rechazo de la prueba $z$ bilateral con $\alpha=0.05$. Bajo $H_0$, el estadístico estandarizado sigue una distribución normal estándar: la región central concentra una probabilidad de $1-\alpha=0.95$, mientras que las dos colas más allá de $\pm1.96$ suman $\alpha$. Observar un estadístico en cualquiera de las colas sería poco frecuente bajo $H_0$, por lo que se rechaza $H_0$.](../img/mdl-prob-significance.svg)

<!--en:4d7732eb-->
Nuestra comparación de dos modelos tiene una versión directa de dos muestras de esta prueba. Con $k$ semillas independientes por modelo y una desviación estándar por semilla $\sigma$, la diferencia de medias $\bar x_B-\bar x_A$ tiene varianza $2\sigma^2/k$, de modo que $T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ sigue una normal estándar bajo $H_0$. Al sustituir $\sigma=0.01$ y $k=20$ obtenemos un error estándar de $0.0032$ para la diferencia. Una mejora real de $0.008$ se sitúa por tanto $2.5$ errores estándar por encima de cero, más allá del umbral $1.96$, aunque sin un margen holgado.

<!--en:827424d9-->
### Dos tipos de error y potencia

<!--en:becf5cb2-->
Todo contraste de hipótesis puede fallar de dos maneras, y un buen diseño experimental mantiene ambas bajo control. Un *error de tipo I* (o falso positivo) ocurre cuando rechazamos una $H_0$ verdadera y afirmamos una mejora inexistente. Un *error de tipo II* (o falso negativo) ocurre cuando no rechazamos una $H_0$ falsa y pasamos por alto una mejora real. Sus probabilidades son

<!--en:27e11e54-->
donde $\beta$ se evalúa en una alternativa concreta, como una diferencia real de 0.8 puntos porcentuales. El complemento $1-\beta$ se denomina *potencia* de la prueba: la probabilidad de que el experimento detecte realmente ese efecto. La :numref:`fig_mdl-type-i-ii-matrix` resume los cuatro resultados posibles.

<!--en:abc13f8b-->
![Matriz de decisión de $2\times 2$ de un contraste de hipótesis, que muestra las decisiones correctas en la diagonal, el error de tipo I (tasa $\alpha$) y el error de tipo II (tasa $\beta$) fuera de la diagonal, y la potencia estadística ($1-\beta$) en la celda de rechazo correcto.](../img/mdl-prob-type-i-ii-matrix.svg)

<!--en:ad311da2-->
¿Por qué la sencilla regla «rechazar cuando $p\le\alpha$» garantiza una tasa de error de tipo I exactamente igual a $\alpha$? Porque bajo $H_0$, el valor $p$ se distribuye uniformemente en $[0,1]$. Conviene demostrar este hecho: no solo explica qué significa un nivel de significación, sino que también es clave para entender las pruebas múltiples más adelante.

<!--en:1c5acfb3-->
**Proposición (los valores $p$ son uniformes bajo la hipótesis nula).** *Sea $T$ un estadístico de contraste con función de distribución acumulada continua $F$ bajo $H_0$, y sea $p=1-F(T)$ (unilateral) o $p=2\min\{F(T),1-F(T)\}$ (bilateral). Entonces $P_{H_0}(p\le\alpha)=\alpha$ para todo $\alpha\in[0,1]$.*

<!--en:1e71fea8-->
**Demostración.** Primero mostramos que $U=F(T)$ es uniforme en $[0,1]$. Para cualquier $u\in(0,1)$, sea $t_u$ el mayor valor de $t$ que satisface $F(t)=u$; tal valor existe porque $F$ es continua y va de $0$ a $1$. Como $F$ es no decreciente, $F(T)\le u$ se cumple si y solo si $T\le t_u$, de modo que $P(U\le u)=F(t_u)=u$. Para el valor $p$ unilateral, se sigue de inmediato que $P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$. Para el valor $p$ bilateral, el suceso $2\min\{U,1-U\}\le\alpha$ significa que $U\le\alpha/2$ o bien $U\ge1-\alpha/2$; estos dos sucesos disjuntos tienen cada uno probabilidad $\alpha/2$, por lo que su unión tiene probabilidad $\alpha$. $\blacksquare$

<!--en:adbccce2-->
Para el valor $p$ de permutación, un argumento de conteo aún más sencillo ofrece la misma garantía. Bajo $H_0$, el etiquetado observado y los $R$ barajados aleatorios son completamente intercambiables, por lo que la diferencia observada tiene la misma probabilidad de ocupar cualquiera de las $R+1$ posiciones. En consecuencia, $p\le\alpha$ ocurre solo cuando la diferencia observada se sitúa entre las $\lfloor\alpha(R+1)\rfloor$ mayores en magnitud, lo que produce $P_{H_0}(p\le\alpha)\le\alpha$ (los empates solo pueden aumentar $p$). Por eso importa el $+1$ en el numerador y el denominador: garantiza que una prueba de nivel $\alpha$ rechace una hipótesis nula verdadera como máximo una fracción $\alpha$ de las veces.

<!--en:7ac76fb0-->
¿Qué ocurre con la distribución de los valores $p$ cuando $H_0$ es falsa? Para ver el contraste, simulemos 2000 pruebas $z$ de dos muestras con 20 semillas por modelo, primero sin diferencia real y después con nuestra diferencia real de $0.008$, y agrupemos los valores $p$ resultantes en un histograma de diez intervalos iguales.

<!--en:aa79aa03-->
Cuando $H_0$ se cumple (diferencia $0.000$), el histograma es plano: aproximadamente una décima parte de los valores $p$ cae en cada intervalo y cerca del 5 % se sitúa en $0.05$ o por debajo. Cuando hay una diferencia real de $0.008$, los valores $p$ se acumulan marcadamente cerca de cero: alrededor del 80 % cae por debajo de $0.1$, y entre el 70 % y el 74 % se sitúa en $0.05$ o por debajo. Esa fracción de rechazos es la potencia de la prueba, que la siguiente fórmula cerrada predice en $0.72$.

<!--en:38e047ed-->
Antes de deducir esa fórmula, conviene prevenir dos interpretaciones erróneas clásicas del valor $p$ :cite:`Wasserstein.Lazar.2016`. En primer lugar, un valor $p$ es la probabilidad de observar datos al menos igual de extremos *suponiendo que $H_0$ es cierta*; *no* es la probabilidad de que $H_0$ sea cierta (eso requeriría una distribución a priori y el teorema de Bayes). En segundo lugar, un valor $p$ grande no demuestra que $H_0$ se cumpla; solo indica que el experimento no logró detectar un efecto, quizá por falta de potencia.

<!--en:5380804c-->
Calculemos esa potencia de forma explícita para la prueba $z$ de una muestra. Cuando la media verdadera es $\mu\ne0$, el estadístico $T$ es normal con media $\sqrt n\,\mu/\sigma$ y varianza 1. Si definimos el *efecto estandarizado* $\delta=|\mu|/\sigma$ (el tamaño del efecto medido en unidades del ruido), la prueba rechaza siempre que $|T|\ge z_{1-\alpha/2}$, lo cual ocurre con probabilidad

<!--en:35d69eea-->
tras descartar la cola opuesta despreciable $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$. Así, la potencia aumenta con el tamaño del efecto $\delta$ y con $\sqrt n$. Para un efecto grande $\delta=1$, incluso $n=8$ observaciones dan una potencia de $\Phi(2.83-1.96)\approx0.81$.

<!--en:9cdad69b-->
En nuestra comparación de modelos con dos muestras, el estadístico tiene media $\delta\sqrt{k/2}$ con $\delta=0.008/0.010=0.8$, por lo que la potencia de la prueba $z$ con $k$ semillas por modelo es $\Phi(0.8\sqrt{k/2}-1.96)$: alrededor de $0.72$ con 20 semillas, y solo $0.24$ con 5 semillas. Como esa fórmula supone que conocemos $\sigma$ de antemano, comprobemos cómo se comporta la prueba de permutación, que no estima nada previamente, en 400 experimentos simulados independientes para cada presupuesto de semillas.

<!--en:93e44433-->
En las 400 ejecuciones, la prueba de permutación rechaza en alrededor del 70 % de los experimentos con 20 semillas y solo en torno al 20 % con 5 semillas (cada tasa fluctúa unos dos puntos porcentuales de una ejecución a otra). Ambos valores quedan ligeramente por debajo de la fórmula de la prueba $z$ porque la prueba de permutación estima en la práctica el ruido a partir de los datos, lo que resta algo de potencia. Así, incluso con 20 semillas, el experimento pasa por alto una ganancia real de 0.8 puntos aproximadamente tres de cada diez veces; con solo 5 semillas, la pasa por alto cuatro de cada cinco. No rechazar con una potencia de $0.2$ aporta muy poca información. En la práctica, suele buscarse una potencia de al menos $0.8$.

<!--en:f53d258d-->
### Tamaño muestral

<!--en:68ce6eb1-->
En lugar de descubrir a posteriori que un experimento tenía poca potencia, podemos planificar el tamaño muestral de antemano. Igualar la fórmula de la potencia a $1-\beta$ da $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$, y despejar $n$ proporciona el tamaño muestral necesario para detectar un efecto estandarizado $\delta$ con nivel de significación $\alpha$ y potencia $1-\beta$:

<!--en:1df798ad-->
Observemos el pronunciado escalado $1/\delta^2$: reducir a la mitad el tamaño del efecto objetivo exige cuatro veces más datos. Para la referencia habitual de $\alpha=0.05$ y potencia $0.8$, tenemos $z_{0.975}\approx1.960$ y $z_{0.8}\approx0.842$, lo que se simplifica en la regla práctica $n\approx7.85/\delta^2$. La :numref:`fig_mdl-power` representa las curvas de potencia resultantes para distintos tamaños del efecto.

<!--en:3554721a-->
![Potencia de la prueba $z$ bilateral con $\alpha=0.05$ en función del tamaño muestral $n$, con una curva por cada efecto estandarizado $\delta$. Cada curva parte cerca de $\alpha$ (línea punteada), donde la prueba rechaza solo por azar, y asciende hacia $1$. La línea discontinua marca el objetivo de potencia de $0.8$, que se alcanza en $n\propto 1/\delta^2$: unas 8 observaciones para $\delta=1$, hasta unas 78 500 para $\delta=0.01$.](../img/mdl-prob-power.svg)

<!--en:cf257f58-->
Al comparar dos grupos independientes de $k$ observaciones cada uno con desviación estándar común $\sigma$, la varianza de la diferencia se duplica a $\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$. En consecuencia, el tamaño muestral requerido por grupo también se duplica:

<!--en:07f3e8f8-->
Para nuestra comparación de modelos con $\delta=0.8$, alcanzar una potencia del 80 % exige $k=2\cdot7.85/0.64\approx25$ semillas por modelo, lo que explica por qué 20 semillas se quedaron ligeramente cortas.

<!--en:1f74badb-->
### Comparaciones pareadas

<!--en:e6d5e44d-->
Volvamos ahora a nuestro problema inicial: dos clasificadores que obtuvieron 912 y 921 aciertos sobre 1000. Antes observamos que tratar sus puntuaciones como independientes dejaba la diferencia enterrada en el ruido. Sin embargo, lo crucial es que ambos modelos respondieron las *mismas* 1000 preguntas. Algunas preguntas son fáciles para ambos modelos y otras son difíciles para los dos, y un análisis no pareado mezcla toda esa dificultad compartida en el ruido.

<!--en:863ae1d5-->
Una comparación *pareada* elimina esa variación compartida trabajando directamente con las diferencias por pregunta $d_i\in\{-1,0,1\}$, definidas como el acierto del modelo B menos el del modelo A en la pregunta $i$. Siempre que ambos modelos coinciden, $d_i=0$. Supongamos que discrepan en 41 preguntas: solo el modelo B acierta en 25 y solo el modelo A acierta en 16, lo que da una ventaja neta de $+9$ (0.9 puntos porcentuales). Bajo la hipótesis nula de que ambos modelos son intercambiables, cada discrepancia equivale al lanzamiento de una moneda equilibrada, con igual probabilidad de favorecer a A o a B. Por tanto, la simulación nula adecuada cambia al azar el signo de cada $d_i$ distinto de cero, un procedimiento conocido como *prueba de permutación con cambio de signo*. Ejecutémosla sobre estas 41 discrepancias.

<!--en:744450f8-->
La prueba de cambio de signo devuelve $p\approx0.21$ (sustituir los cambios de signo aleatorios por la probabilidad binomial exacta da la prueba de McNemar). Comparemos esto con un análisis no pareado de exactamente los mismos recuentos, que arroja una diferencia de solo $0.7$ errores estándar y $p\approx0.47$. El emparejamiento reduce a la mitad el error estándar de la diferencia, de $0.012$ a $\sqrt{41}/1000\approx0.006$, porque las 959 preguntas en las que coinciden los modelos dejan de introducir ruido. Aun así, un reparto de 25 a 16 entre 41 discrepancias sigue siendo demasiado pequeño para resultar convincente: un margen de nueve preguntas en una prueba de 1000 preguntas no demuestra que el modelo B sea mejor.

<!--en:022490bf-->
El emparejamiento cobra especial importancia al diseñar una evaluación desde cero. Supongamos que dos modelos tienen exactitudes reales del 90 % y el 91 % y discrepan en el 4 % de las preguntas (solo B acierta en el 2.5 % y solo A en el 1.5 %). Entonces $d_i$ tiene media $0.01$ y varianza $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$, lo que produce un efecto estandarizado de $\delta=0.01/\sqrt{0.0399}\approx0.050$. Según la :eqref:`eq_mdl-power-sample-size`, una prueba pareada alcanza una potencia del 80 % con unas $7.85\cdot0.0399/0.01^2\approx3{,}100$ preguntas. En cambio, evaluar ambos modelos en conjuntos de prueba separados e independientes deja una varianza no pareada de $0.9\cdot0.1+0.91\cdot0.09=0.1719$ por par de preguntas, lo que exige unas $7.85\cdot0.1719/0.01^2\approx13{,}500$ preguntas *por modelo*.

<!--en:95a533fa-->
En este ejemplo, el emparejamiento reduce cada conjunto de prueba en más de un factor de cuatro y recorta el esfuerzo total de etiquetado en casi un factor de nueve, y el ahorro crece aún más cuando ambos modelos coinciden con mayor frecuencia. La regla práctica es clara: evaluar siempre los modelos en competencia sobre el mismo conjunto de prueba y analizar las diferencias por pregunta. El mismo principio se aplica a las semillas aleatorias: cuando dos modelos comparten las mismas semillas de entrenamiento, se cambian los signos de las diferencias por semilla (ejercicio :exref:`ex_mdl-statistics-paired-comparisons`).

<!--en:450378e3-->
### Pruebas múltiples

<!--en:e3c7ede7-->
Todas las garantías de significación vistas hasta ahora, $P(\textrm{reject}\mid H_0)=\alpha$, suponen que ejecutamos una *sola* prueba elegida de antemano. Sin embargo, en aprendizaje automático los barridos de hiperparámetros suelen ejecutar decenas de comparaciones a la vez. Supongamos que comparamos 20 configuraciones nuevas con un modelo de referencia cuando ninguna es realmente mejor, evaluando cada una con $\alpha=0.05$. Si las pruebas son independientes, la probabilidad de que al menos una configuración parezca falsamente significativa es $1-0.95^{20}\approx0.64$. Seleccionar solo las ganadoras o ajustar repetidamente un análisis hasta lograr $p\le\alpha$ (*$p$-hacking*) convierte con fiabilidad el puro ruido en mejoras con aspecto publicable.

<!--en:4a4db39f-->
La salvaguarda más sencilla es la *corrección de Bonferroni* :cite:`Bonferroni.1936`: al ejecutar $m$ pruebas, se reduce cada umbral individual a $\alpha/m$. Si denotamos por $A_j$ el suceso de que la prueba $j$ rechace falsamente una hipótesis nula verdadera, la cota de la unión da

<!--en:01e5ef4b-->
Observemos cuán general es esta cota: limita la probabilidad de cometer *cualquier* falso descubrimiento a $\alpha$ sin suponer nada sobre cómo se correlacionan las $m$ pruebas. Para 20 pruebas independientes ejecutadas con $0.05/20$, la probabilidad de obtener al menos un falso positivo baja de $0.64$ a $1-(1-0.0025)^{20}\approx0.049$.

<!--en:397c9b86-->
Por desgracia, cuando $m$ alcanza los cientos o miles, dividir por $m$ vuelve el umbral de Bonferroni tan estricto que los descubrimientos genuinos quedan ocultos. En cribados a gran escala, la estadística controla en su lugar la *tasa de falsos descubrimientos* (en inglés, false discovery rate, FDR), es decir, la fracción esperada de falsos positivos entre las hipótesis que rechazamos. El procedimiento de Benjamini-Hochberg :cite:`Benjamini.Hochberg.1995` mantiene esta tasa en $\alpha$ o por debajo siempre que los valores $p$ sean independientes o tengan dependencia positiva; el ejercicio :exref:`ex_mdl-statistics-multiple-comparisons` introduce la regla y la evalúa mediante simulación.

<!--en:b5917577-->
## Intervalos de confianza

<!--en:8d83ce42-->
Un valor $p$ responde a una pregunta binaria sobre un único valor candidato del parámetro. En la práctica, solemos querer más: todo el intervalo de valores del parámetro acordes con los datos, expresado directamente como una barra de error alrededor de la estimación.

<!--en:6bbade3f-->
### Definición e interpretación

<!--en:6fdf365e-->
Un *intervalo de confianza* se obtiene mediante una regla que garantiza capturar el parámetro fijo y desconocido en una fracción especificada de experimentos repetidos :cite:`Neyman.1937`. Formalmente, un intervalo de confianza de nivel $1-\alpha$ es un intervalo aleatorio $C_n$, calculado a partir de los datos, que satisface

<!--en:4365ef00-->
Escribimos deliberadamente $C_n\ni\theta$ en lugar de $\theta\in C_n$ para subrayar dónde reside la aleatoriedad: $\theta$ es un número fijo, mientras que el intervalo $C_n$ cambia de un conjunto de datos a otro. La probabilidad $1-\alpha$ es una propiedad del *procedimiento*. A lo largo de muchos experimentos independientes, al menos el 95 % de los intervalos de confianza del 95 % resultantes cubrirán $\theta$. Cualquier intervalo concreto que se calcule o bien contiene $\theta$ o bien no lo contiene, y el propio intervalo no da ningún indicio de cuál de los dos casos ocurrió. La :numref:`fig_mdl-prob-coverage` ilustra esto con 100 intervalos obtenidos a partir de 100 muestras independientes. Muchos intervalos usados en la práctica solo cumplen esta garantía en el límite de muestras grandes: un intervalo *asintótico* de nivel $1-\alpha$ satisface $\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ para todo $\theta$.

<!--en:80e741db-->
![Cien intervalos de confianza del 95 %, cada uno construido a partir de su propia muestra independiente, representados frente a la media verdadera fija (línea discontinua). La mayoría de los intervalos cubren el valor verdadero, mientras que los de color naranja no lo hacen. La garantía del 95 % describe la tasa de aciertos a largo plazo del procedimiento; un intervalo individual no da ninguna señal de si acertó.](../img/mdl-prob-coverage.svg)

<!--en:b06b64ac-->
### El intervalo gaussiano

<!--en:a089bb5c-->
Empecemos por el caso más limpio, en el que cada paso es exacto. Supongamos que $x_1,\ldots,x_n$ son i.i.d. con distribución $\mathcal N(\mu,\sigma^2)$ y $\sigma$ conocida. Como $\bar x\sim\mathcal N(\mu,\sigma^2/n)$, fijar la semianchura en $h=z_{1-\alpha/2}\,\sigma/\sqrt n$ garantiza que $\bar x$ quede a una distancia máxima de $h$ respecto a $\mu$ con probabilidad $1-\alpha$. Ahora invirtamos esa desigualdad para leerla como una afirmación sobre $\mu$:

<!--en:b3e94417-->
Por tanto, $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ para todo $\mu$. Esa sencilla inversión algebraica encierra toda la idea de un intervalo de confianza. Con $\alpha=0.05$, el intervalo es $\bar x\pm1.96\,\sigma/\sqrt n$.

<!--en:fe74aa78-->
En problemas reales rara vez conocemos $\sigma$, así que la sustituimos por la desviación estándar muestral $s$ de la :eqref:`eq_mdl-unbiased-var`. Una vez que $s$ se estima a partir de los datos, el estadístico estudentizado $T=(\bar x-\mu)/(s/\sqrt n)$ deja de ser normal. Para datos gaussianos, sigue una distribución $t$ de Student con $n-1$ grados de libertad :cite:`Student.1908`, que tiene colas más pesadas que la distribución normal para reflejar la aleatoriedad adicional de $s$. (Aquí aceptamos esta distribución sin demostrarla; en el ejercicio :exref:`ex_mdl-distributions-student-t` se deduce como una gaussiana con precisión aleatoria). Al sustituir $z_{1-\alpha/2}$ por el cuantil $t$ correspondiente, $t_{n-1,1-\alpha/2}$, obtenemos

<!--en:3c86f07e-->
que alcanza una cobertura $1-\alpha$ para datos gaussianos con todo $n\ge2$. Con tamaños de muestra pequeños, esta diferencia importa enormemente: $t_{n-1,0.975}$ vale $12.71$ para $n=2$, $2.776$ para $n=5$ y $1.984$ para $n=100$, y converge a $1.96$ a medida que $n$ crece. El intervalo habitual en el trabajo aplicado sustituye el cuantil por su límite para muestras grandes,

<!--en:d304f64c-->
un intervalo asintótico del 95 % que resulta ligeramente demasiado estrecho para todo $n$ finito. Para datos gaussianos, su cobertura real es $P(|t_{n-1}|\le1.96)$, un valor cercano al nominal en $n=100$ ($0.947$), pero que cae a $0.878$ en $n=5$.

<!--en:d35d7447-->
¿Y si los datos no son gaussianos? Por el teorema del límite central (:numref:`subsec_mdl-gaussian-clt`), $\sqrt n(\bar x-\mu)/\sigma$ converge a una distribución normal estándar siempre que la varianza sea finita, y $s$ converge a $\sigma$ por la ley de los grandes números. Por consiguiente, la :eqref:`eq_mdl-gauss_confidence` sigue siendo un intervalo asintótico del 95 % para la media de *cualquier* distribución con varianza finita. Cuán grande debe ser $n$ depende de la forma de los datos: las distribuciones asimétricas requieren más muestras (ejercicio :exref:`ex_mdl-statistics-coverage-small-n`), y las exactitudes cercanas al 100 % requieren muchas más, ya que numerosos conjuntos de prueba producen una puntuación perfecta con varianza muestral nula (ejercicio :exref:`ex_mdl-statistics-delta-boundary`). En todos los casos, la semianchura escala como $1/\sqrt n$, de modo que reducir a la mitad una barra de error exige cuatro veces más datos.

<!--en:70b1e2c5-->
Como la exactitud de prueba es la media de indicadores 0/1 con $s^2\approx\hat\theta(1-\hat\theta)$, la misma fórmula da $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$, conocido como el *intervalo de Wald*. Evaluémoslo para el clasificador de 1000 preguntas y para el ejemplo recurrente de la moneda (9 caras en 13 lanzamientos).

<!--en:54ee8e6e-->
Para el clasificador obtenemos $91.2\%\pm1.8$ puntos porcentuales. Para la moneda, el intervalo $(0.44,0.94)$ incluye cómodamente $\tfrac12$, lo que confirma que 13 lanzamientos son demasiado pocos para concluir que la moneda está sesgada. Acotar su sesgo a $\pm0.05$ requeriría aproximadamente $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ lanzamientos.

<!--en:9626b63a-->
Resulta esclarecedor contrastar esto con un *intervalo de credibilidad* bayesiano para la misma moneda. Un análisis bayesiano trata $\theta$ como una cantidad aleatoria, le asigna una distribución a priori y devuelve un intervalo que contiene una probabilidad a posteriori $1-\alpha$ dados los lanzamientos observados. Con una distribución a priori uniforme, la distribución a posteriori es $\mathrm{Beta}(10,5)$ (:numref:`sec_mdl-exponential-family`), cuyo intervalo de credibilidad central del 95 % (entre los cuantiles a posteriori de orden 2.5 % y 97.5 %) es $(0.42,0.87)$. Aunque aquí los números parecen similares, ambos intervalos hacen afirmaciones fundamentalmente distintas. El intervalo de credibilidad afirma que, bajo la distribución a priori elegida, $\theta$ se encuentra en $(0.42,0.87)$ con probabilidad $0.95$. El intervalo de confianza afirma que su procedimiento de construcción captura el valor verdadero fijo $\theta$ en al menos el 95 % de los experimentos repetidos, sea cual sea $\theta$. Recordemos también que el intervalo de Wald cumple su garantía solo de forma asintótica: con 13 lanzamientos, su cobertura real ronda el 91 % en $\theta=\frac12$ y cae por debajo del 50 % en $\theta=0.05$.

<!--en:7439411d-->
Como la cobertura es una frecuencia a lo largo de experimentos repetidos, podemos comprobarla directamente mediante simulación. Generemos 1000 conjuntos de datos independientes de $n=100$ observaciones de una distribución normal estándar, calculemos el intervalo asintótico de la :eqref:`eq_mdl-gauss_confidence` en cada uno y contemos cuántos cubren la media verdadera $0$.

<!--en:67357641-->
El primer intervalo cubre $0$ en aproximadamente el 95 % de las ejecuciones, y el recuento total de aciertos se centra alrededor de 947 (por lo general dentro de $\pm14$) en lugar de 950. Ese déficit de tres aciertos no es ruido aleatorio. Para $n=100$, el cuantil $t$ exacto es $t_{99,0.975}=1.984$ en vez de $1.96$, de modo que la cobertura verdadera del intervalo con 1.96 es $P(|t_{99}|\le1.96)=0.947$. La dispersión de $\pm14$ alrededor de 947 corresponde a dos desviaciones estándar binomiales, $2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. Esta misma receta proporciona la barra de error para una exactitud media a lo largo de $k$ semillas de entrenamiento: basta con dividir la desviación estándar entre semillas por $\sqrt k$ y multiplicar por el cuantil adecuado.

<!--en:fb282910-->
### Pruebas e intervalos

<!--en:8b92aac1-->
Tal vez haya observado que el número $1.96$ acaba de aparecer dos veces: primero como umbral de rechazo de la prueba $z$ y luego como factor multiplicativo en el intervalo de confianza gaussiano. No es casualidad; las pruebas de hipótesis y los intervalos de confianza son las dos caras de la misma moneda.

<!--en:398dd4a9-->
Consideremos datos gaussianos con $\sigma$ conocida. Una prueba $z$ bilateral de $H_0\!:\mu=\mu_0$ no rechaza $H_0$ precisamente cuando $|T|\le z_{1-\alpha/2}$, donde $T=\sqrt n(\bar x-\mu_0)/\sigma$. Al reordenar esa desigualdad obtenemos $|\bar x-\mu_0|\le h$ con $h=z_{1-\alpha/2}\,\sigma/\sqrt n$, lo cual equivale a $\mu_0\in[\bar x-h,\,\bar x+h]$. En resumen, *un intervalo de confianza del 95 % es el conjunto de valores nulos que conserva una prueba de hipótesis al 5 %*. Su garantía de cobertura se deduce de inmediato de la tasa de error de tipo I de la prueba: para todo $\mu$, $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

<!--en:5b739877-->
Lo que hace tan útil esta dualidad es que funciona para *cualquier* familia de pruebas de hipótesis. Si para cada candidato $\theta_0$ disponemos de una prueba de nivel $\alpha$ para $H_0\!:\theta=\theta_0$, entonces reunir todos los valores $\theta_0$ que la prueba no rechaza forma automáticamente un conjunto de confianza de nivel $1-\alpha$ por el mismo argumento de una línea. Siempre que una fórmula explícita falle o se comporte mal, podemos invertir una prueba en su lugar. Por ejemplo, si un modelo responde correctamente a 29 de 30 preguntas, el intervalo de Wald se extiende de forma absurda más allá de una exactitud de $1$, mientras que invertir una prueba binomial exacta produce un intervalo válido dentro de $[0,1]$ (ejercicio :exref:`ex_mdl-statistics-delta-boundary`).

<!--en:5f7258e1-->
Esta dualidad sugiere también una mejor práctica al comparar dos modelos: informar un intervalo de confianza para la diferencia, como $\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ a lo largo de $k$ semillas. Este intervalo excluye $0$ si y solo si la prueba de hipótesis rechaza la hipótesis nula, y muestra además cuán grande podría ser en realidad la mejora.

<!--en:f0ab668e-->
### El método delta

<!--en:ad317554-->
A menudo no nos interesa $\hat\theta$ en sí mismo, sino una función suave $g(\hat\theta)$: el logaritmo del cociente de probabilidades (en inglés, log-odds) de una exactitud, el cociente de dos pérdidas o una reducción relativa del error. ¿Cómo propagamos la barra de error a través de $g$? Cuando $g$ es diferenciable en $\theta$, un desarrollo de Taylor de primer orden da

<!--en:8daad20d-->
Localmente alrededor de $\theta$, la función $g$ reescala las desviaciones pequeñas por su pendiente $|g'(\theta)|$. Al tomar desviaciones estándar y sustituir la $\theta$ desconocida por $\hat\theta$ en $g'$, obtenemos el *método delta* :cite:`Wasserman.2013`:

<!--en:1e68caed-->
Probémoslo con un ejemplo numérico concreto. Una exactitud de $\hat\theta=0.90$ en $n=1{,}000$ preguntas tiene un error estándar $\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$. Su logaritmo del cociente de probabilidades $g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ tiene derivada $g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$, por lo que el error estándar del logaritmo del cociente de probabilidades es aproximadamente $11.1\cdot0.0095\approx0.105$.

<!--en:ecf0dc88-->
La misma linealización se extiende directamente a un vector de estimaciones $\hat{\boldsymbol\theta}$ con matriz de covarianza $\boldsymbol\Sigma$, lo que produce $\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$. Observemos que las covarianzas fuera de la diagonal de $\boldsymbol\Sigma$ importan: al tomar el cociente de dos pérdidas medidas en el mismo conjunto de prueba, el numerador y el denominador fluctúan juntos.

<!--en:ef525813-->
Como toda aproximación lineal, el método delta tiene límites claros. En primer lugar, requiere $g'(\theta)\ne0$: en un punto estacionario como $g(\theta)=(\theta-\frac12)^2$ evaluado en $\theta=\frac12$, el término lineal se anula y $g(\hat\theta)$ fluctúa a la tasa más rápida $1/n$ en lugar de $1/\sqrt n$. En segundo lugar, $\hat\theta$ debe permanecer dentro de una región donde $g$ sea casi lineal, condición que falla para una exactitud muy cercana al 100 % (ejercicio :exref:`ex_mdl-statistics-delta-boundary`). Y cuando un estadístico ni siquiera tiene una derivada manejable, necesitamos un enfoque completamente distinto: el remuestreo.

<!--en:43400867-->
## El bootstrap

<!--en:9fdf1c09-->
Todos los errores estándar que calculamos hasta ahora procedían de una fórmula
analítica. Sin embargo, muchas magnitudes de interés en la práctica, como una
mediana muestral, un AUC o una puntuación BLEU, fluctúan de un conjunto de
prueba a otro igual que la exactitud, sin ofrecer una fórmula sencilla para su
varianza. El bootstrap resuelve este problema al simular la distribución
muestral directamente a partir de los datos. A continuación, verificamos primero
el método en un caso cuya respuesta conocemos, luego lo aplicamos donde no
existe una fórmula sencilla y, por último, examinamos dos formas instructivas
en que puede fallar.

<!--en:573bedc0-->
### El principio de sustitución

<!--en:3956cf74-->
Si conociéramos la verdadera distribución generadora de los datos $F$, hallar
la distribución muestral de *cualquier* estadístico sería inmediato: bastaría
con extraer miles de conjuntos de datos nuevos de $F$ y volver a calcular el
estadístico en cada uno. Por supuesto, no conocemos $F$. El *bootstrap*
:cite:`Efron.1979` propone una sustitución audaz: reemplaza la distribución
desconocida $F$ por la *distribución empírica* $\hat F_n$, que asigna
probabilidad $1/n$ a cada uno de los $n$ puntos de datos observados. Extraer
una nueva muestra de tamaño $n$ de $\hat F_n$ equivale a muestrear $n$ puntos
de los datos *con reemplazo*. El algoritmo completo consta de tres pasos:

<!--en:1baebcb1-->
1. Extraer $n$ puntos de la muestra observada con reemplazo para crear una
   *remuestra bootstrap* (algunos puntos originales aparecen varias veces y
   otros ninguna).

<!--en:36ea29fa-->
2. Recalcular el estadístico $\hat\theta^*$ en esa remuestra.

<!--en:62fb47b1-->
3. Repetir el proceso $R$ veces para reunir las réplicas
   $\hat\theta^*_1,\ldots,\hat\theta^*_R$.

<!--en:3f250d62-->
La desviación estándar de esas $R$ réplicas estima $\textrm{se}(\hat\theta)$, y
sus cuantiles de orden $\alpha/2$ y $1-\alpha/2$ forman el *intervalo de
confianza por percentiles*. La :numref:`fig_mdl-bootstrap` ilustra este
procedimiento. Detrás de su sencillez hay dos supuestos fundamentales: las
observaciones son i.i.d. y el estadístico varía suavemente ante pequeñas
perturbaciones de los datos.

<!--en:5f64c7ae-->
![El bootstrap ordinario. A partir de una muestra observada (arriba a la izquierda), se extraen muchas remuestras del mismo tamaño con reemplazo (abajo a la izquierda, donde la altura de cada marca indica cuántas veces se seleccionó cada observación) y se recalcula el estadístico, en este caso la mediana. El histograma de las réplicas (derecha) aproxima la distribución muestral en torno a $\hat\theta$ (línea discontinua): su desviación estándar estima el error estándar y sus cuantiles centrales forman un intervalo por percentiles. El histograma presenta un aspecto dentado porque la mediana de cualquier remuestra debe coincidir con uno de unos pocos valores observados; esta ligera irregularidad se convierte en un fallo total en el caso del máximo.](../img/mdl-prob-bootstrap.svg)

<!--en:22c5f655-->
### Errores estándar mediante bootstrap

<!--en:872c5b08-->
Antes de confiar en el bootstrap para un estadístico difícil, comprobémoslo con
una fórmula que ya conocemos. El conjunto de prueba inicial tenía 912 respuestas
correctas y 88 incorrectas, con un error estándar teórico de $0.0090$.
Extraigamos 5000 remuestras de esos 1000 indicadores binarios y veamos si el
bootstrap recupera el mismo valor.

<!--en:77f544fe-->
Las dos estimaciones coinciden con una diferencia de solo un pequeño
porcentaje. Pasemos ahora a un estadístico sin una fórmula cerrada práctica
para su error estándar: la mediana de 200 realizaciones aleatorias de la
distribución exponencial de media 1, una distribución asimétrica hacia la
derecha cuya mediana verdadera $\log2\approx0.69$ se sitúa por debajo de su
media. Existe una fórmula asintótica para el error estándar de la mediana, a
saber, $1/(2f(m)\sqrt n)$, donde $f(m)$ es la densidad evaluada en la mediana
$m$ (ejercicio :exref:`ex_mdl-statistics-median-se`), pero en la práctica no
conocemos $f(m)$. En este experimento sintético *sí* lo conocemos,
$f(m)=e^{-\log2}=\frac12$, lo que proporciona una referencia teórica de
$1/\sqrt{200}\approx0.071$ con la que evaluar el bootstrap.

<!--en:9d070250-->
Sin conocer la densidad en ningún momento, el bootstrap suele situarse cerca de
$0.07$. Entre distintos conjuntos de datos, la mediana muestral fluctúa en
torno a $\log2$ (por lo general a menos de $0.15$), y el propio error estándar
del bootstrap varía aproximadamente entre $0.05$ y $0.11$. ¿Por qué tanta
variación? Porque la mediana de cualquier remuestra debe coincidir con uno de
los pocos puntos de datos originales cercanos al centro de la muestra, lo que
vuelve irregular la distribución bootstrap y la hace sensible a los huecos
aleatorios entre esos puntos. En consecuencia, el intervalo por percentiles
resulta algo tosco y en ocasiones cubre $\log2$ por muy poco. Aun así, la
mediana es lo bastante suave para que el bootstrap siga siendo válido, ya que
la densidad subyacente en la mediana es estrictamente positiva.

<!--en:76da25c7-->
### Fallos del bootstrap

<!--en:f592ff93-->
Resulta igual de importante saber cuándo falla el bootstrap. Sus dos supuestos
centrales, la suavidad y la independencia, pueden dejar de cumplirse en la
práctica.

<!--en:7cd7f950-->
En primer lugar, el bootstrap falla cuando un estadístico depende de forma
demasiado brusca de puntos de datos extremos. El contraejemplo clásico es el
máximo muestral. Sean $x_1,\ldots,x_n$ variables i.i.d. uniformes en
$[0,\theta]$, con estimador $\hat\theta=\max_i x_i$. Cualquier remuestra
bootstrap alcanza exactamente el mismo máximo $\hat\theta$, salvo que las $n$
extracciones omitan la observación más grande, lo que da

<!--en:8a81c505-->
Así, la distribución bootstrap acumula el 63 % de su masa de probabilidad en un
solo punto, aunque la verdadera distribución muestral de $\hat\theta$ es
continua. Peor aún, ninguna remuestra puede superar $\hat\theta$, que es
estrictamente menor que $\theta$, por lo que el intervalo por percentiles tiene
probabilidad nula de contener $\theta$.

<!--en:c0815b8f-->
En segundo lugar, el bootstrap falla cuando se remuestrean unidades que no son
independientes, una trampa habitual en los benchmarks modernos de NLP y visión.
Consideremos un benchmark de comprensión lectora con $G$ pasajes y $m$
preguntas por pasaje. Si un modelo interpreta mal un pasaje, tiende a fallar
varias de sus preguntas a la vez. Supongamos que los indicadores de acierto de
dos preguntas de un mismo pasaje tienen correlación $\rho$, mientras que
pasajes distintos son independientes. Entonces la exactitud global tiene
varianza

<!--en:f54447ef-->
que aumenta en un factor de $1+(m-1)\rho$ respecto a $Gm$ preguntas
independientes. Un bootstrap ingenuo que remuestrea preguntas individuales
ignora esta correlación dentro de cada pasaje y subestima el error estándar en
un factor de $\sqrt{1+(m-1)\rho}$. Incluso con $m=20$ y una correlación modesta
de $\rho=0.1$, esto subestima la barra de error en un factor de
$\sqrt{2.9}\approx1.7$ :cite:`Miller.2024`. La solución es sencilla:
remuestrear pasajes completos en lugar de preguntas individuales (ejercicio
:exref:`ex_mdl-statistics-clustered`).

<!--en:dbb196a0-->
Cerramos esta sección con dos preguntas importantes abiertas. En primer lugar,
estudiamos cómo evaluar un estimador dado y asignarle barras de error, pero aún
no nos hemos preguntado cómo *construir* un buen estimador desde el principio
ni con qué precisión puede un estimador acotar un parámetro; la
:numref:`sec_mdl-maximum_likelihood` responde a ambas preguntas mediante la
función de verosimilitud y su curvatura. En segundo lugar, todas las garantías
de esta sección suponían un único estimador o una única prueba de hipótesis
fijados *antes* de ver los datos. Un modelo elegido por haber obtenido la
puntuación más alta en un conjunto de validación no cumple ese supuesto:
seleccionar al ganador entre muchos candidatos no es más que una forma
encubierta de pruebas múltiples. En la :numref:`sec_mdl-generalization-bounds`
preguntaremos qué tamaño de muestra hace falta para que nuestras garantías se
cumplan simultáneamente en toda una familia de modelos.

<!--en:30ac03ff-->
## Resumen

<!--en:e854554b-->
Cualquier número calculado a partir de datos aleatorios es, a su vez, una
variable aleatoria, y su distribución muestral a lo largo de conjuntos de datos
alternativos hipotéticos determina hasta qué punto podemos confiar en él. Como
el error cuadrático medio se descompone en sesgo al cuadrado más varianza, un
estimador sesgado como la media contraída puede superar a la media muestral
insesgada. Interpretar una integral como una esperanza convierte la media
muestral en estimación de Monte Carlo, cuya tasa de error de $\sigma/\sqrt n$
nunca se degrada con la dimensión, a diferencia de las cuadrículas
deterministas. Una prueba de hipótesis rechaza la hipótesis nula cuando una
diferencia observada sería muy poco probable por puro azar; como un valor $p$
es uniforme bajo la hipótesis nula, rechazar cuando $p\le\alpha$ controla la
tasa de falsos positivos en $\alpha$, mientras que la potencia estadística crece
con el efecto estandarizado multiplicado por $\sqrt n$ y aumenta de forma
notable cuando los modelos rivales se evalúan de forma pareada en las mismas
preguntas. Un intervalo de confianza es el conjunto de valores del parámetro
que una prueba de hipótesis no rechaza. Por último, cuando no existe una
fórmula analítica para el error estándar, el bootstrap simula la distribución
muestral mediante remuestreo de los datos: funciona bien para estadísticos
suaves de observaciones independientes, pero falla con extremos como el máximo
y con conjuntos de prueba agrupados en clústeres.

<!--en:2294243a-->
## Ejercicios

<!--en:bdbee143-->
1. [code] **Contracción de la media muestral.** En el texto vimos que la media
   contraída $c\,\bar x$ de variables $x_1,\ldots,x_n$ i.i.d. con distribución
   $\mathcal N(\theta,\sigma^2)$ alcanza el menor MSE en
   $c^\star=\theta^2/(\theta^2+\sigma^2/n)$.
    1. Extienda la simulación del texto sobre la media muestral, la media
       contraída y la mediana a una cuadrícula de factores $c\in[0,1]$ con
       $\theta=1$, $\sigma=4$ y $n=30$. Represente el sesgo al cuadrado, la
       varianza y el MSE en función de $c$ con `d2l.plot`, y compare el
       minimizador empírico con $c^\star$.
    1. Contraiga la media hacia un punto $a$ en lugar de $0$, con el estimador
       $a+c(\bar x-a)$. Calcule su MSE y su factor óptimo. ¿Qué $a$ elegiría y
       qué indica la respuesta sobre la elección de $0$ en el texto?
    1. $c^\star$ no es un estimador, porque contiene $\theta$. Introduzca
       $\bar x$ en lugar de $\theta$ y $s^2$ en lugar de $\sigma^2$, lo que da
       $\hat c=\bar x^2/(\bar x^2+s^2/n)$, y mida por simulación el MSE de
       $\hat c\,\bar x$ para $\theta\in\{0,1,3,10\}$. ¿Dónde supera a $\bar x$
       y dónde sale perdiendo? El ejercicio :exref:`ex_mdl-statistics-stein`
       muestra que en tres o más dimensiones una sustitución similar vence para
       todo $\theta$.

   *Pista para (c):* en $\theta=0$ el factor obtenido por sustitución también
   presenta ruido; observe su distribución.
   :exlabel:`ex_mdl-statistics-shrinking-mean`

<!--en:ecfe9faf-->
1. [code] **Comparaciones múltiples.** Un barrido de hiperparámetros compara
   muchas configuraciones con un modelo de referencia, por lo que ejecuta
   muchas pruebas a la vez.
    1. Veinte modelos, ninguno de ellos mejor que el modelo de referencia, se
       comparan con este mediante pruebas independientes a nivel $\alpha=0.05$.
       Calcule la probabilidad de que al menos una comparación resulte
       significativa, y la misma probabilidad con el umbral de Bonferroni
       $\alpha/20$. Demuestre que la corrección de Bonferroni mantiene la
       probabilidad de obtener al menos un falso positivo en $\alpha$ o por
       debajo, incluso cuando las pruebas son dependientes.
    1. El procedimiento de Benjamini-Hochberg :cite:`Benjamini.Hochberg.1995`
       ordena los $m$ valores $p$, $p_{(1)}\le\cdots\le p_{(m)}$, busca el
       mayor $k$ tal que $p_{(k)}\le k\alpha/m$ y rechaza las $k$ hipótesis
       con los valores $p$ más pequeños. Simule un barrido de $m=200$
       configuraciones, de las cuales $m_0=180$ no tienen efecto. Extraiga los
       estadísticos $z$ de $\mathcal N(0,1)$ para estas y de $\mathcal N(3,1)$
       para las otras $20$, y calcule los valores $p$ bilaterales con
       `2 * norm.sf(np.abs(z))`. A lo largo de $1{,}000$ repeticiones, indique
       el número medio de descubrimientos verdaderos y falsos, así como la
       proporción media de falsos descubrimientos (la fracción de rechazos que
       son falsos, o $0$ si no hay rechazos) para el umbral sin corrección de
       $0.05$, para Bonferroni y para Benjamini-Hochberg. En pruebas
       independientes, Benjamini-Hochberg garantiza una proporción esperada de
       falsos descubrimientos de a lo sumo $\alpha m_0/m$. ¿Coincide la
       simulación?
   :exlabel:`ex_mdl-statistics-multiple-comparisons`

<!--en:152aca4a-->
1. [code] **Cobertura para $n$ pequeño.** El intervalo de la
   :eqref:`eq_mdl-gauss_confidence` usa el cuantil gaussiano $1.96$ en lugar
   del cuantil $t$, y supone medias muestrales aproximadamente gaussianas.
    1. Ejecute la simulación de cobertura del texto (1000 intervalos a partir
       de conjuntos de datos con distribución normal estándar) con
       $n\in\{2,5,10,30,100\}$ y $100{,}000$ ensayos, y registre la cobertura
       del intervalo. Después sustituya $1.96$ por el cuantil de orden
       $97.5\%$ de la distribución $t$ con $n-1$ grados de libertad, que vale
       $12.71$, $2.776$, $2.262$, $2.045$ y $1.984$ para estos valores de $n$,
       y vuelva a registrar la cobertura.
    1. Fije $n=2$ y sustituya $1.96$ por $1.0$, el cuantil de orden $75\%$ de
       la distribución $t$ con un grado de libertad, de modo que el intervalo
       tenga una cobertura del $50\%$. Calcule por separado la cobertura de
       los intervalos más cortos y más largos que la anchura mediana.
       ¿Contradice esta diferencia la :eqref:`eq_mdl-confidence`? ¿Interpretaría
       un intervalo corto como señal de una estimación precisa?
    1. Extraiga los datos de la distribución exponencial de media $1$ con
       $n=10$ y conserve el cuantil $t$ de $2.262$. Mida la cobertura y cuente
       por separado los intervalos que quedan por completo por debajo y por
       completo por encima de la media verdadera. Explique la asimetría a
       partir de la forma de la distribución.
   :exlabel:`ex_mdl-statistics-coverage-small-n`

<!--en:9c3b232b-->
1. [code] **Método delta cerca de una frontera.** Según la
   :eqref:`eq_mdl-delta-method`, una exactitud $\hat\theta=0.90$ medida en
   $n=1{,}000$ ejemplos de prueba tiene un logaritmo del cociente de
   probabilidades $\log\frac{\hat\theta}{1-\hat\theta}$ con un error estándar
   de aproximadamente $0.105$.
    1. Simule $100{,}000$ conjuntos de prueba extrayendo el número de
       predicciones correctas de la distribución binomial con $n=1{,}000$ y
       $\theta=0.9$. Compare la desviación estándar del logaritmo del cociente
       de probabilidades con el valor del método delta.
    1. Repita el experimento con $\theta=0.999$. Estime la fracción de
       conjuntos de prueba con $\hat\theta=1$, compárela con su valor exacto e
       indique cuál es el logaritmo del cociente de probabilidades de un
       conjunto de prueba así.
    1. ¿Qué supuesto del desarrollo de primer orden falla en $\theta=0.999$?
       Calcule el número esperado de respuestas incorrectas, $n(1-\theta)$,
       para ambos valores de $\theta$, y explique por qué este recuento, y no
       $n$ por sí solo, determina si puede confiarse en el método delta y en el
       intervalo de Wald.
    1. Un benchmark consta de 30 preguntas y un modelo responde correctamente
       a 29 de ellas. Calcule el intervalo de Wald
       $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ y observe dónde
       termina. Después invierta una prueba: para cada $\theta_0$ de una
       cuadrícula fina en $[0.5,1]$, calcule el valor $p$ bilateral exacto de
       $H_0\!:\theta=\theta_0$,
       $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ con
       $K\sim\mathrm{Binomial}(30,\theta_0)$, y reúna los valores $\theta_0$
       que la prueba no rechaza a nivel $\alpha=0.05$. Compare ambos intervalos
       y su cobertura en $\theta=0.95$ a lo largo de $100{,}000$ benchmarks
       simulados.
   :exlabel:`ex_mdl-statistics-delta-boundary`

<!--en:9447cb74-->
1. [code] **Comparaciones pareadas.** ● Dos modelos evaluados en los mismos
   ejemplos de prueba o con las mismas semillas comparten parte de su ruido, y
   una prueba pareada lo elimina.
    1. En el texto, los dos modelos discrepan en 41 preguntas, 25 a 16. Bajo
       $H_0$, el número de preguntas que solo acierta B sigue una distribución
       $\mathrm{Binomial}(41,\tfrac12)$. Calcule el valor $p$ bilateral exacto
       y compárelo con el valor de Monte Carlo de la celda de cambio de signo
       en la :numref:`subsec_mdl-paired-comparisons`. Después fije la diferencia
       neta en 9 y varíe el número de discrepancias: calcule $p$ para 9 a 0,
       17 a 8, 25 a 16 y 55 a 46. ¿Qué decide el veredicto: la diferencia neta
       o el número de discrepancias?
    1. Modele las exactitudes por semilla con un efecto de semilla compartido
       por ambos modelos: para la semilla $s$, las exactitudes son
       $0.850+u_s+e_{A,s}$ y $0.858+u_s+e_{B,s}$, donde
       $u_s\sim\mathcal N(0,0.01^2)$ y
       $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ son independientes.
       Implemente la prueba de cambio de signo sobre las diferencias por
       semilla como una prueba exacta: con $k$ semillas, enumere los $2^k$
       patrones de signos en lugar de extraerlos al azar. A lo largo de
       $1{,}000$ experimentos con $10$ semillas, compare su potencia con la de
       la prueba de permutación no pareada `perm_p`.
    1. Repita el experimento con $5$ semillas. ¿Cuál es el menor valor $p$
       bilateral que puede devolver la prueba exacta de cambio de signo, y qué
       implica esto a nivel $\alpha=0.05$? Una versión de Monte Carlo que
       extrae $999$ patrones de signos aleatorios, tal como `perm_p` extrae
       barajados aleatorios, rechaza en un pequeño porcentaje de estos
       experimentos. ¿Por qué?
   :exlabel:`ex_mdl-statistics-paired-comparisons`

<!--en:96b6c1d2-->
1. **Error estándar de la mediana.** ● Sean $x_1,\ldots,x_n$ i.i.d. con función
   de distribución acumulada $F$, mediana $m$ y densidad $f(m)>0$ en la
   mediana. La mediana muestral $\hat m$ es a lo sumo $m+t$ exactamente cuando
   al menos la mitad de las observaciones son menores o iguales que $m+t$.
    1. La función de distribución acumulada empírica $\hat F_n(m+t)$ tiene
       media $F(m+t)$ y varianza $F(m+t)\bigl(1-F(m+t)\bigr)/n$. Use el teorema
       del límite central para demostrar que
       $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ para $t$
       pequeño, y concluya que
       $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$. Relacione el
       factor $1/f(m)$ con la pendiente $g'$ de la
       :eqref:`eq_mdl-delta-method`.
    1. Evalúe la aproximación para la distribución exponencial de media $1$ con
       $n=200$, y compárela con el error estándar por bootstrap que imprime su
       ejecución del bootstrap de la mediana del texto. Vuelva a ejecutar la
       celda varias veces: el valor impreso oscila aproximadamente entre $0.05$
       y $0.11$. ¿Por qué varía tanto de un conjunto de datos a otro la
       estimación por bootstrap del error estándar de una mediana, mientras que
       no ocurre lo mismo con el error estándar de una media?
    1. Calcule el cociente $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ para $n$
       grande en datos gaussianos y en datos de Laplace. ¿Qué estimador de
       localización elegiría para datos de colas pesadas?

   *Pista para (b):* la mediana de una remuestra es uno de los pocos valores
   observados cercanos a $\hat m$, y la separación entre esos valores es
   aleatoria.
   :exlabel:`ex_mdl-statistics-median-se`

<!--en:519fcf6b-->
1. [code] **Cuadrículas frente a Monte Carlo.** ● La
   :numref:`subsec_mdl-monte-carlo` compara exponentes: con $N$ evaluaciones en
   $d$ dimensiones, una cuadrícula de segundo orden tiene un error de orden
   $N^{-2/d}$ y Monte Carlo de orden $N^{-1/2}$. Pruebe esta comparación en
   $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ sobre $[0,1]^d$, cuya integral es
   $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ por la regla del
   producto de Fubini (véase la :numref:`sec_mdl-integral_calculus`).
    1. Implemente la regla del punto medio en la cuadrícula completa de $m^d$
       cubos y el promedio de Monte Carlo de la :eqref:`eq_mdl-monte-carlo`
       sobre $N=m^d$ muestras uniformes. Para $d\in\{1,2,4,5,6\}$ y $N$ hasta
       aproximadamente $10^6$, represente el error relativo frente a $N$ en
       ejes doblemente logarítmicos, con la raíz del error cuadrático medio
       sobre $20$ repeticiones para Monte Carlo. ¿Coinciden las pendientes con
       los exponentes predichos?
    1. En $d=4$ los exponentes empatan. ¿Qué método es más exacto en ese caso?
       ¿Qué determina la constante que precede a cada tasa y cómo cambia cada
       constante con $d$?
    1. Ambos errores pueden predecirse. La suma del punto medio de $f$ es un
       producto de sumas del punto medio unidimensionales. La raíz del error
       cuadrático medio de Monte Carlo es
       $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ según la
       :eqref:`eq_mdl-mc-variance`, para $\mathbf U$ uniforme en $[0,1]^d$, y
       la regla del producto factoriza $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$
       en integrales unidimensionales. Calcule ambos errores relativos
       predichos para $d\in\{4,5,6\}$ en $N\approx 10^5$ y compárelos con sus
       mediciones. ¿En qué valor de $d$ se igualan ambos métodos? ¿Con qué
       fiabilidad deciden la comparación $20$ repeticiones en ese $d$?
   :exlabel:`ex_mdl-integral-calculus-grids-monte-carlo`

<!--en:ab324b88-->
1. [code] **Conjuntos de prueba agrupados en clústeres.** ● Los conjuntos de
   evaluación suelen constar de clústeres de elementos relacionados, como
   varias preguntas sobre un mismo pasaje, y en ese caso el bootstrap i.i.d.
   subestima el error estándar :cite:`Miller.2024`. Un conjunto de prueba tiene
   $G$ clústeres de $m$ elementos cada uno, su exactitud esperada es $\theta$,
   los indicadores de acierto de dos elementos del mismo clúster tienen
   correlación $\rho$ y los elementos de clústeres distintos son
   independientes.
    1. Demuestre que el promedio de $m$ variables con varianza común $v$ y
       correlación por pares $\rho$ tiene varianza
       $v\bigl(1+(m-1)\rho\bigr)/m$, y concluya que la exactitud $\hat\theta$
       en el conjunto de prueba tiene varianza
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Simule $G=100$ y $m=20$: extraiga una exactitud de clúster
       $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ para cada clúster y elementos
       condicionalmente independientes dado $\theta_g$. Estas elecciones dan
       $\theta=0.7$ y $\rho=1/(6.3+2.7+1)=0.1$. A lo largo de $300$ conjuntos
       de prueba, compare la desviación estándar de $\hat\theta$ con el error
       estándar medio del bootstrap i.i.d. (que remuestrea elementos como en el
       bootstrap de la exactitud del texto) y con el error estándar medio del
       bootstrap por clústeres (que remuestrea clústeres completos), con
       $R=1{,}000$ remuestras en cada caso. ¿En qué factor subestima el error
       estándar el bootstrap i.i.d.? Compare ese factor con la predicción de
       (a).
   :exlabel:`ex_mdl-statistics-clustered`

<!--en:abd24a90-->
1. [code] **Paradoja de Stein.** ●● Considere $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ y evalúe un estimador mediante su riesgo
   $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$, es decir, el
   MSE con los cuadrados sustituidos por normas al cuadrado. El estimador
   $\mathbf x$ tiene riesgo $d$ para todo $\boldsymbol\theta$.
   :citet:`James.Stein.1961` demostraron que, para $d\ge3$, el estimador
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   tiene un riesgo menor para todo $\boldsymbol\theta$.
    1. Demuestre el lema de Stein :cite:`Stein.1981`: si
       $z\sim\mathcal N(\theta,1)$ y $h$ es diferenciable con
       $\mathbb{E}|h'(z)|<\infty$, entonces
       $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$. Integre por partes.
    1. Para un estimador $\mathbf x+\mathbf g(\mathbf x)$ con $\mathbf g$
       débilmente diferenciable (aquí, diferenciable fuera del origen y con
       $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$), demuestre que su riesgo
       es
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Use esta identidad para demostrar que
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$ tiene riesgo
       $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$. ¿Dónde necesita
       el argumento que $d\ge3$?
    1. Simule los riesgos de $\mathbf x$, de
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$ y del estimador de parte
       positiva $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ para
       $d=10$ y $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$, y represéntelos en
       función de $\|\boldsymbol\theta\|$.
    1. Escriba el factor óptimo $c^\star$ para $c\,\mathbf x$ en $d$
       dimensiones, análogo al $c^\star$ del texto. ¿Qué función de los datos
       sustituye a la cantidad desconocida en
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$, y por qué esta sustitución se
       vuelve más exacta a medida que crece $d$? Compare el resultado con el
       ejercicio :exref:`ex_mdl-statistics-shrinking-mean`c.
   :exlabel:`ex_mdl-statistics-stein`

<!--en:6818aac5-->
1. [extended] **Inspección anticipada de una prueba en curso.** ●● Con
   frecuencia se vigila una prueba A/B, o una evaluación durante el
   entrenamiento, mientras llegan los datos, y se detiene en cuanto el
   resultado parece significativo :cite:`Johari.Koomen.Pekelis.ea.2017`. Sean
   $x_1,x_2,\ldots$ i.i.d. con distribución $\mathcal N(\mu,1)$, sea
   $H_0\!:\mu=0$ y sea $S_n=\sum_{i\le n}x_i$. La prueba $z$ en el instante $n$
   rechaza cuando $|S_n|/\sqrt n\ge1.96$.
    1. Simule $4{,}000$ ejecuciones de longitud $N=10{,}000$ bajo $H_0$. Estime
       la probabilidad de que la prueba rechace en al menos una de $K$
       inspecciones equiespaciadas, para $K\in\{1,2,5,10,100,1000,10000\}$. La ley del
       logaritmo iterado implica que esta probabilidad tiende a uno si el
       seguimiento continúa indefinidamente. ¿Con qué rapidez crece en su
       tabla?
    1. Asigne la distribución a priori $\mathcal N(0,\tau^2)$ a $\mu$ y defina
       la razón de verosimilitudes de mezcla
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       Demuestre que
       $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$
       y que bajo $H_0$ es una martingala:
       $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$.
    1. La desigualdad de Ville, que aceptaremos sin demostración, establece que
       una martingala no negativa con $\Lambda_0=1$ satisface
       $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$. Concluya que rechazar en el
       primer $n$ con $\Lambda_n\ge1/\alpha$ tiene un error de tipo I de como
       máximo $\alpha$, sin importar cuántas veces se inspeccionen los datos.
       Deduzca la frontera de rechazo para $|S_n|$ y compare su crecimiento en
       $n$ con el de la frontera fija $1.96\sqrt n$.
    1. Compruebe mediante simulación el error de tipo I de la prueba secuencial
       para $\tau^2\in\{0.01,0.1,1\}$. Después fije $\mu=0.2$ y tome como
       referencia la prueba $z$ de muestra fija cuyo $n$ se obtiene de la
       :eqref:`eq_mdl-power-sample-size` para una potencia de $0.8$. Para cada
       uno de los tres valores de $\tau^2$, indique la potencia de la prueba
       secuencial hasta ese $n$, su tiempo de parada mediano y su potencia
       hasta $N$. ¿Cómo afecta la elección de $\tau^2$ a estos valores? ¿Qué
       sacrifica y qué gana una prueba que es válida en cada inspección?
   :exlabel:`ex_mdl-statistics-peeking`

<!--en:512137e9-->
[Discusiones](https://d2l.discourse.group/t/419)

<!--en:b6902b17-->
[Discusiones](https://d2l.discourse.group/t/1102)

<!--en:faa63821-->
[Discusiones](https://d2l.discourse.group/t/1103)

<!--en:faa63821-2-->
[Discusiones](https://d2l.discourse.group/t/1103)

<!--en:3c3e83e3-->
Estimación puntual, contraste de hipótesis, intervalos de confianza y bootstrap<br>**distribuciones muestrales · triángulo de sesgo y varianza · Monte Carlo · contrastes de permutación y $z$ · potencia estadística · intervalos de confianza · bootstrap**

<!--en:4e407765-->
::: {.slide title="¿Es 921/1000 realmente mejor que 912/1000?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:03707427-->
- **Conjunto de prueba de 1000 preguntas:** El clasificador A obtiene $912/1000$ ($91.2\%$) y el clasificador B obtiene $921/1000$ ($92.1\%$), con un error estándar individual $\mathrm{se} \approx 0.90\%$.

<!--en:bf7bada8-->
- **Comparación no pareada frente a pareada:** En dos conjuntos de prueba independientes, la diferencia de $+0.9\%$ queda oculta en $\mathrm{se} = 1.24\%$; emparejar en las *mismas* preguntas cancela la dificultad compartida y, para un par de $90\%$ frente a $91\%$ que discrepa en el $4\%$ de las preguntas, reduce las etiquetas necesarias unas $9\times$.

<!--en:0c5840a3-->
::: {.slide title="Los estimadores y su distribución muestral"}

<!--en:a14ea64e-->
[Fluctuaciones en conjuntos de datos hipotéticos]{.kicker}

<!--en:2d463b78-->
Un **estimador** $\hat{\theta}_n = T(x_1, \dots, x_n)$ es cualquier regla que asigna una estimación del parámetro a una muestra aleatoria de tamaño $n$. Su distribución en extracciones repetidas de todo el conjunto de datos es su **distribución muestral**:

<!--en:8ae3f390-->
- **Exactitud de prueba como proporción muestral:** Sea $x_i \in \{0, 1\}$ el indicador de acierto en la pregunta $i$ ($x_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(\theta)$). La exactitud muestral $\hat{\theta}_n = \frac{1}{n}\sum_{i=1}^n x_i$ tiene momentos exactos:
  $$\mathbb{E}[\hat{\theta}_n] = \theta, \qquad \mathrm{Var}(\hat{\theta}_n) = \frac{\theta(1 - \theta)}{n}, \qquad \mathrm{se}(\hat{\theta}_n) = \sqrt{\frac{\theta(1 - \theta)}{n}}$$

<!--en:97971079-->
- Simulación de $10{,}000$ conjuntos de prueba independientes de tamaño $n = 1{,}000$ con exactitud verdadera $\theta = 0.912$:

<!--en:ade687ea-->
**Modelo mental fundamental de la estadística frecuentista:** En realidad solo se observa *un* conjunto de prueba, pero la fiabilidad de la regla se evalúa analizando cómo se dispersa en los $10{,}000$ conjuntos de prueba hipotéticos que no se extrajeron.

<!--en:53c9e663-->
::: {.slide title="Sesgo y error estándar: desplazamiento frente a dispersión"}

<!--en:2e47a789-->
[Dos modos distintos del error de estimación]{.kicker}

<!--en:85e72173-->
- **Sesgo (desplazamiento sistemático del centro respecto a $\theta$):**
  $$\mathrm{Bias}(\hat{\theta}_n) = \mathbb{E}[\hat{\theta}_n] - \theta \quad (\text{unbiased if } \mathrm{Bias} = 0\ \forall\theta)$$

<!--en:62407025-->
- **Varianza y error estándar (anchura en torno a $\mathbb{E}[\hat{\theta}_n]$):**
  $$\mathrm{Var}(\hat{\theta}_n) = \mathbb{E}\Bigl[\bigl(\hat{\theta}_n - \mathbb{E}[\hat{\theta}_n]\bigr)^2\Bigr], \quad \mathrm{se}(\hat{\theta}_n) = \sqrt{\mathrm{Var}(\hat{\theta}_n)}$$

<!--en:871aa989-->
- **Ejemplo de referencia ($n = 30$ extracciones de $\mathcal{N}(1, 16)$):**
  - Media muestral $\bar{x}$: $\mathrm{Bias} = 0$, $\mathrm{se} = 4/\sqrt{30} \approx 0.73$.
  - Media contraída $0.65\,\bar{x}$: $\mathrm{Bias} = -0.35$, $\mathrm{se} = 0.65(0.73) \approx 0.47$.

<!--en:a8cde197-->
::: {.slide title="Por qué dividir por n subestima la varianza"}

<!--en:18a0dfca-->
[Corrección n − 1 de Bessel y grados de libertad]{.kicker}

<!--en:991fcaac-->
- **Por qué $\bar{x}$ encoge los residuos:** La media muestral $\bar{x}$ minimiza $\sum_i (x_i - c)^2$ para la muestra disponible, lo que hace que $\sum_i (x_i - \bar{x})^2$ sea menor que $\sum_i (x_i - \mu)^2$ en exactamente $n(\bar{x} - \mu)^2$.

<!--en:60bef330-->
- **Corrección de Bessel (`ddof=1`):** Dividir por $n - 1$ grados de libertad hace insesgada a $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ ($\mathbb{E}[s^2] = \sigma^2$).

<!--en:3c20f7f4-->
::: {.slide title="La descomposición en sesgo y varianza como Pitágoras"}

<!--en:216f68fa-->
[Descomposición ortogonal del error]{.kicker}

<!--en:886b3925-->
- El **error cuadrático medio (MSE)** mide la distancia cuadrática total al valor verdadero $\theta$:
  $$\mathrm{MSE}(\hat{\theta}_n) = \mathbb{E}\bigl[(\hat{\theta}_n - \theta)^2\bigr] = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$$

<!--en:41825d2d-->
- **Demostración y geometría:** Fijar $m = \mathbb{E}[\hat{\theta}_n]$ y descomponer $\hat{\theta}_n - \theta = (\hat{\theta}_n - m) + (m - \theta)$. Con el producto interno $\langle U, V \rangle = \mathbb{E}[UV]$, la fluctuación de media cero $\hat{\theta}_n - m$ es ortogonal al sesgo constante $m - \theta$:
  $$\mathbb{E}\bigl[(\hat{\theta}_n - m)(m - \theta)\bigr] = (m - \theta)\,\underbrace{\mathbb{E}[\hat{\theta}_n - m]}_{0} = 0$$

<!--en:3ee89434-->
- **Hipotenusa pitagórica:** $\sqrt{\mathrm{MSE}} = \sqrt{\mathrm{Bias}^2 + \mathrm{se}^2}$ ($0.65\bar{x}$ tiene hipotenusa $0.59 < 0.73$).

<!--en:bc59e313-->
::: {.slide title="Clasificación empírica: la contracción sesgada supera a los insesgados"}

<!--en:ae909843-->
[Insesgado no equivale a exacto]{.kicker}

<!--en:d8a3761e-->
Comparación entre la media muestral $\bar{x}$, la media contraída $0.65\,\bar{x}$ y la mediana muestral en $10{,}000$ conjuntos de datos de $n = 30$ extracciones de $\mathcal{N}(1, 16)$:

<!--en:49ec8272-->
**Eficiencia relativa de la mediana frente a la media:** Para datos gaussianos, la mediana muestral es insesgada por simetría, pero su varianza asintótica es $\frac{\pi}{2}\frac{\sigma^2}{n} \approx 1.57\frac{\sigma^2}{n}$ ($0.80$ frente a $0.53$ en $n=30$), lo que le da una eficiencia de $2/\pi \approx 64\%$.

<!--en:9faca0a6-->
::: {.slide title="Contracción óptima y compromiso entre sesgo y varianza"}

<!--en:73bce54c-->
[Regularización en miniatura]{.kicker}

<!--en:267298d2-->
- Para el estimador contraído $c\,\bar{x}$ ($0 < c < 1$), el MSE es la suma de dos parábolas en $c$:
  $$\mathrm{MSE}(c) = (1 - c)^2\theta^2 + c^2\frac{\sigma^2}{n}$$

<!--en:8504d7fd-->
- Al igualar $\frac{d}{dc}\mathrm{MSE}(c) = 0$ se obtiene la contracción óptima:
  $$c^\star = \frac{\theta^2}{\theta^2 + \sigma^2/n} < 1, \quad \mathrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2 + \sigma^2/n} < \frac{\sigma^2}{n}$$

<!--en:0c23623d-->
- **El inconveniente:** $c^\star$ depende del valor desconocido $\theta$ (con $\theta=1$, $c^\star \approx 0.65$ da $\mathrm{MSE} = 0.35$; si $\theta=10$, $c=0.65$ da $\mathrm{MSE} = 12.5 \gg 0.53$). En $d \ge 3$ dimensiones, la **contracción de James-Stein** guiada por los datos $\left(1 - \frac{d-2}{\|\mathbf{x}\|^2}\right)\mathbf{x}$ supera a $\mathbf{x}$ para *todo* $\boldsymbol{\theta}$.

<!--en:c315a078-->
::: {.slide title="Consistencia y ley débil de los grandes números"}

<!--en:67c2f1b9-->
[Convergencia asintótica cuando n → ∞]{.kicker}

<!--en:b4cfcd7b-->
Un estimador $\hat{\theta}_n$ es **consistente** ($\hat{\theta}_n \xrightarrow{P} \theta$) si $P(|\hat{\theta}_n - \theta| > \varepsilon) \to 0$ cuando $n \to \infty$ para toda tolerancia $\varepsilon > 0$. Aplicar la desigualdad de Markov a $(\hat{\theta}_n - \theta)^2 > \varepsilon^2$ vincula la consistencia directamente con el MSE:

<!--en:0f2f0896-->
- **Condición suficiente de consistencia:** Si $\mathrm{Bias}(\hat{\theta}_n) \to 0$ y $\mathrm{Var}(\hat{\theta}_n) \to 0$ cuando $n \to \infty$, entonces $\hat{\theta}_n \xrightarrow{P} \theta$.
  - *Consistente pese al sesgo para $n$ finito:* La varianza de sustitución $s_0^2 = \frac{n-1}{n}s^2$ tiene sesgo $-\sigma^2/n \to 0$ y varianza $O(1/n) \to 0$.
  - *Inconsistente pese al sesgo nulo:* La primera observación $\hat{\theta}_n = x_1$ tiene $\mathrm{Bias} = 0$, pero $\mathrm{Var} = \sigma^2 \not\to 0$.

<!--en:1b51fa4d-->
- **Proposición (ley débil de los grandes números):** Para $x_1, \dots, x_n$ i.i.d. con media $\mu$ y varianza $\sigma^2 < \infty$, $\bar{x}_n$ tiene $\mathrm{Bias} = 0$ y $\mathrm{Var}(\bar{x}_n) = \sigma^2/n$, por lo que
  $$P\bigl(|\bar{x}_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2} \xrightarrow{n \to \infty} 0 \implies \bar{x}_n \xrightarrow{P} \mu$$

<!--en:172de98a-->
::: {.slide title="Estimación de Monte Carlo frente a cuadrículas deterministas"}

<!--en:af920fdf-->
[Cómo vencer la maldición de la dimensionalidad]{.kicker}

<!--en:66ac4047-->
- **Maldición de la dimensionalidad en cuadrículas:** Una cuadrícula del punto medio de segundo orden con $N = \epsilon^{-d}$ puntos tiene error $O(\epsilon^2) = O(N^{-2/d})$ y colapsa en altas dimensiones.

<!--en:098e702a-->
- **Monte Carlo independiente de la dimensión:** Promediar $N$ extracciones i.i.d. converge a ritmo $\sigma N^{-1/2}$ en *cualquier* dimensión $d$: empata con las cuadrículas del punto medio en $d = 4$ y gana para todo $d > 4$.

<!--en:1372cfdd-->
::: {.slide title="Convergencia de Monte Carlo: una ejecución frente a la raíz del error cuadrático medio"}

<!--en:45fe54f7-->
[Comprobación empírica de σ / √n]{.kicker}

<!--en:4fdeeb8a-->
- Estimación de $\int_0^1 e^{-x^2}\,dx = \mathbb{E}[e^{-U^2}] = \frac{\sqrt{\pi}}{2}\mathrm{erf}(1) \approx 0.746824$ con $U \sim \mathrm{Unif}(0, 1)$ ($\sigma = \mathrm{sd}(e^{-U^2}) \approx 0.201$):
  - $n = 10^2$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-2}$
  - $n = 10^4$: $\sigma/\sqrt{n} \approx 2.0 \times 10^{-3}$

<!--en:b61b3946-->
- **Una ejecución frente a la raíz del MSE del conjunto:** Un único promedio acumulado oscila y cae bruscamente cada vez que su error cruza el cero, mientras que la raíz del error cuadrático medio sobre $200$ ejecuciones independientes se ciñe a la recta teórica $\sigma/\sqrt{n}$ de pendiente $-1/2$ a lo largo de cuatro órdenes de magnitud.

<!--en:9955a31a-->
::: {.slide title="Contraste de hipótesis: distribución nula y valores p"}

<!--en:333a1bde-->
[Comparación de modelos entre semillas aleatorias]{.kicker}

<!--en:94acf86c-->
Al entrenar el modelo A y el modelo B con $k = 20$ semillas aleatorias cada uno (desviación estándar entre semillas $\sigma = 1.0\%$, mejora real $\mu_B - \mu_A = +0.8\%$), ¿se puede determinar a partir de los $40$ números si el modelo B es mejor?

<!--en:d44556dc-->
- **Hipótesis nula ($H_0$):** Ambos conjuntos de exactitudes provienen de la misma distribución ($\mu_A = \mu_B$).

<!--en:e35bf283-->
- **Hipótesis alternativa ($H_A$):** Las distribuciones difieren ($\mu_A \ne \mu_B$).

<!--en:fc1bc442-->
- **Prueba de permutación (Fisher, 1935):** Bajo $H_0$, las etiquetas de grupo `"A"` y `"B"` carecen de significado. Reunir las $40$ puntuaciones, barajarlas en dos grupos de $20$ a lo largo de $R$ permutaciones y calcular el **valor $p$** bilateral:
  $$p = \frac{1 + \#\bigl\{r : |\text{gap}_r| \ge |\text{gap}_{\text{obs}}|\bigr\}}{R + 1}$$

<!--en:99939037-->
::: {.slide title="Prueba de permutación vectorizada en código"}

<!--en:cc438e6c-->
[Comparación de modelos sin supuestos de distribución]{.kicker}

<!--en:076ccef5-->
Vectorización de $R$ reetiquetados aleatorios de las exactitudes reunidas y prueba con $k = 20$ semillas por modelo:

<!--en:e0cb3965-->
**Por qué importa el $+1$ en el numerador y el denominador:** Tratar el etiquetado observado como uno de los $R + 1$ ordenamientos intercambiables bajo $H_0$ asegura que la posición de la diferencia observada sea uniforme en $\{1, \dots, R+1\}$, lo que garantiza $P_{H_0}(p \le \alpha) \le \alpha$.

<!--en:b55a8d4c-->
::: {.slide title="La prueba z paramétrica y regiones de rechazo"}

<!--en:8abd4abf-->
[Contraste de hipótesis en forma cerrada]{.kicker}

<!--en:94085212-->
- Para $x_1, \dots, x_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$ con $\sigma$ conocida, contrastar $H_0 : \mu = 0$ emplea el estadístico estandarizado:
  $$T = \frac{\bar{x}}{\sigma / \sqrt{n}} = \frac{\sqrt{n}\,\bar{x}}{\sigma} \;\underset{H_0}{\sim}\; \mathcal{N}(0, 1)$$

<!--en:fa9d8187-->
- **Valor $p$ bilateral y umbral crítico:**
  $$p = 2\bigl(1 - \Phi(|T|)\bigr) \le \alpha \iff |T| \ge z_{1 - \alpha/2}$$
  Con $\alpha = 0.05$, $z_{0.975} \approx 1.96$: se rechaza $H_0$ siempre que $\bar{x}$ se sitúe a más de $1.96$ errores estándar de $0$.

<!--en:4d3824c5-->
- **Comparación de semillas con dos muestras:** $T = \frac{\bar{x}_B - \bar{x}_A}{\sigma\sqrt{2/k}}$ tiene $\mathrm{se} = 0.01\sqrt{2/20} \approx 0.00316$ ($+0.008$ equivale a $2.53\,\mathrm{se}$).

<!--en:11339572-->
::: {.slide title="Error de tipo I, error de tipo II y potencia estadística"}

<!--en:9f2cee16-->
[La matriz de decisión de 2×2 de un experimento]{.kicker}

<!--en:31fea5d0-->
- **Error de tipo I (falso positivo, tasa $\alpha$):** Rechazar $H_0$ cuando $H_0$ es cierta (afirmar una mejora inexistente).

<!--en:4d11b122-->
- **Error de tipo II (falso negativo, tasa $\beta$):** No rechazar $H_0$ cuando $H_A$ es cierta (pasar por alto una mejora real).

<!--en:f45785af-->
- **Potencia estadística ($1 - \beta$):** Probabilidad de detectar un efecto real de tamaño $\delta$:
  $$1 - \beta = P(\text{reject } H_0 \mid H_A \text{ true})$$

<!--en:8b685596-->
- **Dos falacias clásicas sobre el valor $p$ que deben evitarse:**
  1. $p$ es $P(\text{data this extreme} \mid H_0)$, **no** $P(H_0 \mid \text{data})$.
  2. $p > 0.05$ **no** demuestra que $H_0$ sea cierta: una prueba con poca potencia ($k = 5$ semillas) suele pasar por alto mejoras reales.

<!--en:72953427-->
::: {.slide title="Por qué los valores p son uniformes bajo la hipótesis nula"}

<!--en:6c412572-->
[Calibración exacta de la tasa de falsos positivos]{.kicker}

<!--en:077187ae-->
**Proposición:** Si $T$ tiene una función de distribución acumulada continua $F$ bajo $H_0$, entonces el valor $p$ unilateral $p = 1 - F(T)$ y el valor $p$ bilateral $p = 2\min\{F(T), 1 - F(T)\}$ siguen ambos $\mathrm{Unif}(0, 1)$ bajo $H_0$, de modo que $P_{H_0}(p \le \alpha) = \alpha$.

<!--en:aa54b46a-->
- **Demostración:** Por el recíproco del muestreo por transformada inversa, $U = F(T)$ satisface $P(U \le u) = P(T \le F^{-1}(u)) = F(F^{-1}(u)) = u$, por lo que $U \sim \mathrm{Unif}(0, 1)$. Así, $P(2\min\{U, 1-U\} \le \alpha) = P(U \le \alpha/2) + P(U \ge 1 - \alpha/2) = \alpha/2 + \alpha/2 = \alpha$. $\blacksquare$

<!--en:7d49a341-->
::: {.slide title="Análisis de potencia y planificación del tamaño muestral"}

<!--en:36bf7723-->
[Por qué 5 semillas pierden mejoras reales y la ley de escalado 1/δ²]{.kicker}

<!--en:c32c6ba3-->
- Bajo $H_A$ con efecto estandarizado $\delta = |\mu|/\sigma$, $T \sim \mathcal{N}(\delta\sqrt{n}, 1)$ rechaza cuando $T \ge z_{1-\alpha/2}$, lo que da la potencia:
  $$1 - \beta \approx \Phi\bigl(\delta\sqrt{n} - z_{1-\alpha/2}\bigr)$$

<!--en:78eda780-->
- **Tamaño muestral para una potencia objetivo $1 - \beta$ ($\alpha = 0.05$, potencia $0.80$ $\implies$ $z_{0.975} + z_{0.80} = 1.96 + 0.842 = 2.802$):**
  $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2} \approx \frac{7.85}{\delta^2}$$
  (El doble, $k \approx \frac{15.7}{\delta^2}$ por grupo, para una prueba de dos muestras).

<!--en:69baef28-->
- Con $\delta = 0.8$, una potencia del $80\%$ requiere $k = 25$ semillas por modelo ($k = 20$ da una potencia del $72\%$; $k = 5$ da solo el $24\%$).

<!--en:89656cdb-->
::: {.slide title="Comparaciones pareadas: eliminación del ruido compartido"}

<!--en:a3709aea-->
[Por qué los modelos en competencia deben compartir el conjunto de prueba]{.kicker}

<!--en:2a41f6e1-->
Evaluar el clasificador A ($912/1000$) y el clasificador B ($921/1000$) sobre las *mismas* $1{,}000$ preguntas permite analizar la diferencia por pregunta $d_i = x_{B,i} - x_{A,i} \in \{-1, 0, +1\}$. Cuando $959$ coincidencias tienen $d_i = 0$ y solo $41$ preguntas discrepan ($25$ para B, $16$ para A), la **prueba de permutación con cambio de signo** invierte los signos en las $41$ discrepancias:

<!--en:40544343-->
- **Gran ahorro de tamaño muestral ($9\times$ menos etiquetas):** Como $\mathrm{Var}(X_B - X_A) = \mathrm{Var}(X_B) + \mathrm{Var}(X_A) - 2\,\mathrm{Cov}(X_B, X_A)$, la correlación positiva entre preguntas compartidas reduce drásticamente el ruido. Detectar una exactitud del $91\%$ frente al $90\%$ cuando los modelos discrepan en el $4\%$ de las preguntas ($\mathrm{Var}(d_i) \approx 0.0399$) requiere **$n \approx 3{,}100$ preguntas pareadas** frente a **$13{,}500$ preguntas no pareadas por modelo** ($27{,}000$ en total).

<!--en:1b840b79-->
::: {.slide title="Pruebas múltiples, p-hacking y Bonferroni"}

<!--en:a78a65f4-->
[Control de falsos descubrimientos en barridos de hiperparámetros]{.kicker}

<!--en:1897ab91-->
- **Inflación de falsos positivos:** Probar $m = 20$ modelos nulos con $\alpha = 0.05$ produce al menos un falso descubrimiento con probabilidad $1 - 0.95^{20} \approx \mathbf{64.2\%}$.

<!--en:ad5d1cd0-->
- **Corrección de Bonferroni ($\alpha/m$):** Rechazar solo cuando $p_j \le \alpha/m$ garantiza $\mathrm{FWER} \le m(\alpha/m) = \alpha$ mediante la cota de la unión, incluso con pruebas correlacionadas.

<!--en:d9df1a6f-->
- **Benjamini-Hochberg (FDR $\le \alpha$):** Ordenar $p_{(1)} \le \dots \le p_{(m)}$ y buscar el mayor $k$ con $p_{(k)} \le \frac{k}{m}\alpha$ preserva la potencia en barridos grandes ($m \gg 100$).

<!--en:33745637-->
::: {.slide title="Intervalos de confianza: tasa de acierto del procedimiento frente a la verdad"}

<!--en:77603ac8-->
[Garantía frecuentista de cobertura]{.kicker}

<!--en:3e646292-->
- Un **intervalo de confianza de nivel $1 - \alpha$** es un intervalo aleatorio $C_n = [L(x_{1:n}), U(x_{1:n})]$ cuyo procedimiento de construcción contiene el parámetro fijo $\theta$ con probabilidad de al menos $1 - \alpha$:
  $$P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \text{for every } \theta$$

<!--en:19560925-->
- **Dónde reside la aleatoriedad:** $\theta$ es fijo; el intervalo $C_n$ cambia de una muestra a otra. De $100$ experimentos independientes, $\sim 95$ intervalos cubren $\theta$ y $\sim 5$ fallan.

<!--en:4fd4e704-->
- **Confianza frente a credibilidad (moneda $9/13$):**
  - *Intervalo de confianza frecuentista de Wald del $95\%$ $(0.44, 0.94)$:* El procedimiento busca una cobertura del $95\%$ del parámetro fijo $\theta$ en experimentos repetidos, pero solo de forma asintótica: con $13$ lanzamientos cubre alrededor del $91\%$ de las veces en $\theta = 1/2$.
  - *Intervalo de credibilidad bayesiano del $95\%$ $(0.42, 0.87)$:* Bajo una distribución a priori $\mathrm{Beta}(1,1)$, $P(\theta \in (0.42, 0.87) \mid x=9) = 0.95$.

<!--en:77b75a6a-->
::: {.slide title="Intervalos de confianza gaussiano, t de Student y de Wald"}

<!--en:8cf243c6-->
[Inversión de la distribución muestral]{.kicker}

<!--en:d4036fae-->
Invertir la desigualdad probabilística $|\bar{x} - \mu| \le h \iff \mu \in [\bar{x} - h, \bar{x} + h]$ produce el intervalo de confianza:

<!--en:23a83e45-->
- **$\sigma$ conocida frente a $s$ estimada:** Con $\sigma$ conocida, $h = z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$ ($1.96\frac{\sigma}{\sqrt{n}}$ al $95\%$). Sustituir $\sigma$ por la desviación estándar muestral $s$ introduce ruido adicional en el denominador, por lo que $(\bar{x} - \mu)/(s/\sqrt{n}) \sim t_{n-1}$ requiere el **cuantil $t$ de Student** de colas más pesadas $t_{n-1, 0.975}$ ($12.71$ en $n=2$; $2.776$ en $n=5$; $1.984$ en $n=100 \to 1.96$).

<!--en:851910d2-->
- **Intervalo de Wald para la exactitud ($\hat{\theta} \pm 1.96\sqrt{\hat{\theta}(1-\hat{\theta})/n}$)** y cobertura empírica en $1{,}000$ ensayos con $n = 100$:

<!--en:86b8f981-->
::: {.slide title="Dualidad entre pruebas e intervalos y método delta"}

<!--en:a42d5c2f-->
[Inversión de pruebas y propagación de barras de error a través de funciones]{.kicker}

<!--en:ae8faeec-->
**1. Dualidad entre pruebas y conjuntos de confianza**

<!--en:61bf988c-->
- Una prueba bilateral de nivel $\alpha$ para $H_0 : \mu = \mu_0$ no rechaza $H_0$ si y solo si $|\bar{x} - \mu_0| \le 1.96\frac{\sigma}{\sqrt{n}} \iff \mu_0 \in [\bar{x} - h, \bar{x} + h]$.

<!--en:be52aa5a-->
- **Teorema universal de inversión:** Para *cualquier* prueba de nivel $\alpha$ de $H_0 : \theta = \theta_0$, reunir todos los valores no rechazados del parámetro
  $$C_n = \bigl\{\theta_0 : \text{test of } H_0:\theta=\theta_0 \text{ does not reject}\bigr\}$$
  forma automáticamente un conjunto de confianza exacto de nivel $1 - \alpha$.

<!--en:8390ec66-->
- **Corrección del desbordamiento en la frontera ($29/30$ aciertos):** El intervalo de Wald $(0.90, 1.03)$ supera $1.0$, mientras que invertir la prueba binomial exacta mantiene $(0.83, 0.999) \subset [0, 1]$.

<!--en:a5cd39ba-->
**2. El método delta para funciones suaves $g(\hat{\theta})$**

<!--en:5a846553-->
- ¿Cómo se propaga la incertidumbre de $\hat{\theta}$ a $g(\hat{\theta})$ (p. ej., el logaritmo del cociente de probabilidades)? Linealizar $g(\hat{\theta}) \approx g(\theta) + g'(\theta)(\hat{\theta} - \theta)$ reescala el error estándar por la pendiente local:
  $$\mathrm{se}\bigl(g(\hat{\theta})\bigr) \approx \bigl|g'(\hat{\theta})\bigr|\,\mathrm{se}(\hat{\theta})$$
  (o $\mathrm{Var}(g(\hat{\boldsymbol{\theta}})) \approx \nabla g^\top \boldsymbol{\Sigma}\nabla g$ para vectores).

<!--en:893def4d-->
- **Logaritmo del cociente de probabilidades de $\hat{\theta} = 0.90$ ($n = 1{,}000$, $\mathrm{se} = 0.0095$):**
  Como $g(\theta) = \log\frac{\theta}{1-\theta}$ tiene derivada $g'(0.9) = \frac{1}{0.9 \times 0.1} \approx 11.11$, $\mathrm{se}(\text{log-odds}) \approx 11.11 \times 0.0095 \approx \mathbf{0.105}$.

<!--en:d87e18b0-->
::: {.slide title="Bootstrap no paramétrico: remuestreo por sustitución"}

<!--en:5f86a0c6-->
[Barras de error sin fórmula cerrada]{.kicker}

<!--en:86640d5a-->
- **Principio de sustitución de Efron (1979):** Sustituir la distribución verdadera desconocida $F$ por la distribución empírica $\hat{F}_n$ (masa $1/n$ en cada punto observado $x_i$).

<!--en:df620a7e-->
- **Algoritmo en tres pasos:**
  1. Extraer $n$ puntos de $\{x_1, \dots, x_n\}$ **con reemplazo**.
  2. Recalcular el estadístico $\hat{\theta}^*_r$ en la remuestra $r$.
  3. Repetir $R$ veces; usar $\mathrm{sd}(\hat{\theta}^*_{1:R})$ como $\mathrm{se}(\hat{\theta})$ y los cuantiles de orden $2.5\%$ y $97.5\%$ como intervalo de confianza por percentiles del $95\%$.

<!--en:d584aebf-->
- Funciona automáticamente para métricas complejas (mediana, AUC, F1, BLEU) cuando las observaciones son i.i.d. y el funcional es suave.

<!--en:80abbed3-->
::: {.slide title="Verificación del bootstrap y dos fallos clásicos"}

<!--en:917df73b-->
[Cuándo funciona el remuestreo y cuándo falla]{.kicker}

<!--en:fe6fe719-->
- **Éxito en estadísticos suaves:** Recupera el error estándar exacto de $0.0090$ para la exactitud y estima el error estándar de la mediana de $\mathrm{Exp}(1)$ ($\approx 0.071$) sin conocer la densidad $f(m)$:

<!--en:34938505-->
- **Fallo 1: Extremos no suaves ($\hat{\theta} = \max_i x_i$ en $U(0, \theta)$):** Toda remuestra cumple $\hat{\theta}^* \le \hat{\theta} < \theta$ (cobertura del $0\%$ para el intervalo de confianza) y acumula masa en el máximo muestral:
  $$P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \xrightarrow{n \to \infty} 1 - \frac{1}{e} \approx 0.632$$

<!--en:e923e480-->
- **Fallo 2: Benchmarks agrupados ($G$ pasajes $\times$ $m$ preguntas, correlación $\rho$ dentro de cada pasaje):**
  $$\mathrm{Var}(\hat{\theta}) = \frac{\theta(1 - \theta)}{Gm}\bigl(1 + (m - 1)\rho\bigr)$$
  Con $m = 20, \rho = 0.1$, remuestrear preguntas individuales subestima $\mathrm{se}$ en un factor de $\sqrt{2.9} \approx \mathbf{1.7\times}$. **Solución:** Aplicar bootstrap por clústeres a pasajes completos.

<!--en:48d8fa51-->
::: {.slide title="Repaso de conceptos: corrección de Bessel, potencia y bootstrap"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:36bf4d3d-->
Tres problemas prácticos de diseño estadístico para poner a prueba lo aprendido:

<!--en:bc9846f7-->
1. **Tamaño de muestra para un efecto objetivo:** Con $n \approx 7.85/\delta^2$ ($\alpha = 0.05$, potencia del $80\%$), ¿cuántas observaciones independientes se necesitan para detectar un efecto estandarizado de $\delta = 0.5$? ¿Cuántas si $\delta$ se reduce cinco veces hasta $\delta = 0.1$?

<!--en:35d602e6-->
2. **Barras de error en benchmarks agrupados:** Un benchmark de visión consta de $G = 200$ videos con $m = 16$ fotogramas por video. Las predicciones de fotogramas de un mismo video tienen correlación $\rho = 0.2$. ¿En qué factor subestima el error estándar verdadero un bootstrap ingenuo por fotogramas?

<!--en:502d61aa-->
3. **Por qué un mismo máximo muestral se repite en el $63.2\%$ de las remuestras:** En una muestra de $n$ puntos distintos, ¿cuál es la probabilidad de que una observación concreta $x_i$ no se seleccione *nunca* en una remuestra bootstrap de tamaño $n$ cuando $n \to \infty$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:c0df709d-->
1. Con $\delta = 0.5$, se necesitan $n \approx 7.85 / 0.25 \approx \mathbf{32}$ observaciones. Reducir $\delta$ en un factor de $5\times$ hasta $0.1$ exige $5^2 = 25\times$ más datos: $n \approx 7.85 / 0.01 = \mathbf{785}$ observaciones.

<!--en:8771e334-->
2. El factor de inflación de la varianza es $1 + (m - 1)\rho = 1 + 15(0.2) = 4.0$, por lo que el bootstrap ingenuo por fotogramas subestima el error estándar verdadero en un factor de **$\sqrt{4.0} = 2.0\times$**.

<!--en:7aa09c20-->
3. Cada una de las $n$ extracciones omite $x_i$ con probabilidad $1 - 1/n$, de modo que las $n$ extracciones omiten $x_i$ con probabilidad **$(1 - 1/n)^n \to e^{-1} \approx 36.8\%$** (es decir, cada remuestra incluye $\approx 63.2\%$ de los puntos originales distintos).

<!--en:b2b06a82-->
::: {.slide title="Resumen: estimación y pruebas estadísticas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f1bb0327-->
| Herramienta estadística | Fórmula o regla matemática | Valor de referencia en §{sec_mdl-statistics} | Papel en ingeniería de aprendizaje profundo |

<!--en:76fe15f8-->
| **Proporción muestral $\hat{\theta}_n$** | $\mathbb{E}[\hat{\theta}_n] = \theta$, $\mathrm{se}(\hat{\theta}_n) = \sqrt{\theta(1-\theta)/n}$ | $912/1000 \implies 91.2\% \pm 0.90\%$ ($\mathrm{se}$) | Barras de error en la exactitud de prueba en clasificación |

<!--en:2abfd26e-->
| **Varianza insesgada $s^2$** | $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ (`ddof=1`) | Dividir por $n$ tiene sesgo $-\sigma^2/n$ | Estimación de la varianza entre semillas con $k$ pequeño |

<!--en:249b9232-->
| **Triángulo de sesgo y varianza** | $\mathrm{MSE}(\hat{\theta}_n) = \mathrm{Bias}(\hat{\theta}_n)^2 + \mathrm{Var}(\hat{\theta}_n)$ | La media contraída $0.65\bar{x}$ ($0.35$) supera a $\bar{x}$ ($0.53$) | Regularización, contracción y complejidad del modelo |

<!--en:ade237bc-->
| **Integración de Monte Carlo** | $\mathrm{RMSE}(\frac{1}{N}\sum_{i=1}^N g(\mathbf{x}_i)) = \sigma / \sqrt{N}$ | Supera a las cuadrículas de orden $2$ ($N^{-2/d}$) para $d > 4$ | Estimación de pérdida, ELBO y gradientes en dimensión $d$ alta |

<!--en:1d8dcdce-->
| **Pruebas de permutación y pareadas** | $p = \frac{1 + \#\{\|\text{gap}_r\| \ge \|\text{gap}_{\text{obs}}\|\}}{R+1}$; $P_{H_0}(p \le \alpha) \le \alpha$ | El emparejamiento reduce el presupuesto de $90\%\text{ vs. }91\%$ en $9\times$ | Comparación de modelos en conjuntos de prueba o semillas compartidos |

<!--en:f5df41be-->
| **Potencia y tamaño de muestra** | $1 - \beta \approx \Phi(\delta\sqrt{n} - z_{1-\alpha/2})$; $n \approx 7.85/\delta^2$ | $\delta = 0.8$: $k=25$ semillas ($80\%$), $k=5$ ($24\%$) | Dimensionamiento de presupuestos de ablación y Bonferroni ($\alpha/m$) |

<!--en:7d364e7e-->
| **Intervalos de confianza y bootstrap** | $P_\theta(C_n \ni \theta) \ge 1-\alpha$; remuestrear $n$ con reemplazo | $\bar{x} \pm t_{n-1, 0.975}s/\sqrt{n}$; remuestrear clústeres completos | Incertidumbre válida para exactitud, logaritmo del cociente de probabilidades y F1/BLEU |
