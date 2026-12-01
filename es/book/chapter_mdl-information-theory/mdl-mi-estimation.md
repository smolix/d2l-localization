<!--en:b9c1626a-->
# Estimación de la información mutua

<!--en:0ace983f-->
Toda la información mutua que hemos calculado hasta ahora procedía de una
densidad conjunta en forma cerrada. En la práctica, los datos nunca vienen
acompañados de una densidad. En su lugar, disponemos de un conjunto de pares,
como frases habladas con sus transcripciones o consultas de búsqueda con los
documentos que las respondieron, y solo a partir de esas muestras queremos
cuantificar cuánto revela un elemento del par sobre el otro. El aprendizaje de
representaciones lleva esta idea un paso más allá: entrena modelos para que esa
información compartida sea grande y convierte la propia estimación en una
función objetivo de entrenamiento.

<!--en:a1a90e6b-->
Una pérdida contrastiva bien conocida concreta el desafío. Sistemas como SimCLR
y CLIP se entrenan con *vistas* emparejadas de un mismo ejemplo, como dos
recortes aleatorios de una fotografía o una imagen junto con su pie de foto.
Dada una vista, el modelo aprende a identificar su pareja verdadera entre un
lote (en inglés, batch) de candidatos, por ejemplo $128$, al minimizar una
pérdida de entropía cruzada conocida como pérdida InfoNCE. En los artículos
es frecuente restar esta pérdida de $\ln 128 = 4.85$ y presentar la diferencia
como la información mutua entre ambas vistas. Sin embargo, esa diferencia nunca
puede superar $4.85$ nats, por mucha información que compartan en realidad las
vistas: un modelo que acierta siempre la pareja correcta solo ha demostrado que
puede distinguir $128$ candidatos. Como entrenamos modelos con estas magnitudes y
a la vez las interpretamos como mediciones, necesitamos distinguir una medición
genuina de una cota inferior, y separar la holgura (en inglés, slack) de una
cota del error de un modelo aprendido.

<!--en:6779c040-->
Existen dos enfoques principales para estimar la información mutua a partir de
muestras. El enfoque directo cuenta muestras, ya sea dentro de los intervalos de
un histograma o en regiones de vecinos más cercanos (en inglés, nearest
neighbors); funciona bien para cantidades pequeñas de información entre
variables de baja dimensión, pero fracasa con vectores. El segundo enfoque
reemplaza las densidades desconocidas por un modelo aprendido diseñado de modo
que la esperanza resultante sea una cota inferior de $I(X; Y)$, y luego
maximiza esa cota. Dos resultados articulan el resto de esta sección: el límite
fundamental sobre lo que cualquier estimador puede garantizar sin supuestos
sobre la distribución (:numref:`subsec_mdl-mi-distribution-free`) y la cota
variacional detrás de la pérdida InfoNCE junto con su techo logarítmico
(:numref:`sec_mdl-infonce`).

<!--en:c6e8ed9c-->
## Un par con información conocida

<!--en:4c163f0c-->
Para evaluar un estimador con rigor, necesitamos un benchmark cuya información
mutua exacta ya conozcamos. A lo largo de esta sección empleamos el par
gaussiano bivariado estándar de la :numref:`subsec_mdl-mi-gaussian` con
correlación $\rho$, que comparte

<!--en:e6dcafb0-->
nats: $0.83$ nats en $\rho = 0.9$ y $1.96$ nats en $\rho = 0.99$. Todos los
logaritmos de esta sección son naturales.

<!--en:77ddf4be-->
Las cotas variacionales que deduciremos se apoyan en la *información mutua
puntual* (:numref:`subsec_mdl-pmi`),
$\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$, que mide cuánto más
probable es un par concreto $(x, y)$ bajo la distribución conjunta que bajo
independencia. Para el par gaussiano estándar, la información mutua puntual es
una función cuadrática sencilla:

<!--en:8d2cdde1-->
De esta definición se siguen de inmediato dos identidades. En primer lugar,
promediar $\textrm{pmi}(x, y)$ sobre pares extraídos de la distribución conjunta
da $I(X; Y)$. En segundo lugar, promediar su exponencial $e^{\textrm{pmi}(x, y)}$
sobre realizaciones *independientes* de $x$ e $y$ da $1$, porque
$p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ integra a $1$. Verifiquemos ambas
identidades con muestras. Para la segunda identidad, rompemos la dependencia
emparejando cada $x$ con el valor $y$ de la siguiente muestra del array.
Los llamamos *pares desemparejados* (en inglés, mismatched pairs); cada uno es
una muestra independiente de $P_X \otimes P_Y$, y reutilizaremos este recurso
sencillo cada vez que una cota requiera pares independientes.

<!--en:c80783c2-->
Ambos promedios muestrales coinciden con sus valores teóricos con un margen de
aproximadamente $0.01$. Todas las cotas variacionales de esta sección se basan
en estas dos identidades, y es la segunda la que originará casi todos los
problemas estadísticos. En $\rho = 0.9$, $e^{\textrm{pmi}}$ tiene un buen
comportamiento: su varianza sobre pares independientes es $e^{2I} - 1$
(ejercicio :exref:`ex_mdl-mi-estimation-heavy-tails`), que aquí es solo de
$4.3$. Sin embargo, en $I = 6$ esa varianza se dispara hasta $160{,}000$, lo que
deja al mismo promedio de $200{,}000$ muestras con una incertidumbre cercana a
$0.9$.

<!--en:aa1c96a6-->
## Estimación no paramétrica

<!--en:111673c8-->
La forma más directa de estimar una distribución de probabilidad a partir de los
datos consiste en contar cuántas muestras caen en cada región del espacio. La
decisión de diseño clave es cómo definir esas regiones. Comenzamos con la opción
más sencilla: una cuadrícula fija.

<!--en:0ffd3d7a-->
### Histogramas

<!--en:77f76b15-->
El estimador de histograma divide el intervalo de cada variable en $b$
subintervalos de igual anchura, cuenta cuántas muestras caen en cada una de las
$b \times b$ celdas y sustituye las frecuencias empíricas resultantes en la
fórmula discreta de la información mutua. A pesar de su sencillez, este
estimador padece dos sesgos contrapuestos que empujan en direcciones opuestas.

<!--en:ef3cbfa1-->
El primer sesgo empuja la estimación *hacia abajo*. Reemplazar un valor continuo
por el índice de su intervalo aplica una función determinista a $X$, y por la
desigualdad de procesamiento de datos (:numref:`subsec_mdl-dpi`) cualquier
función de $X$ comparte con $Y$ a lo sumo tanta información como la propia $X$.
Por tanto, agrupar en intervalos solo puede destruir información, y la pérdida
es grave siempre que la dependencia sea más estrecha que un intervalo. En
$\rho = 0.99$, por ejemplo, la desviación estándar condicional de $y$ dado $x$
es $\sqrt{1 - \rho^2} = 0.14$. Dividir una muestra que abarca aproximadamente
$[-4.5, 4.5]$ en $10$ intervalos produce celdas de anchura $0.9$, más de seis
veces más anchas que la dispersión condicional.

<!--en:f061c66c-->
El segundo sesgo empuja la estimación *hacia arriba*. La estimación por
sustitución (en inglés, plug-in) es la divergencia KL entre la tabla conjunta
empírica y el producto de sus marginales por filas y por columnas. Por tanto, es
siempre no negativa y solo vale cero si la tabla se factoriza de manera exacta.
Incluso cuando $X$ e $Y$ son completamente independientes, las fluctuaciones
aleatorias del muestreo impiden la factorización exacta, de modo que el ruido se
disfraza de dependencia. Cuantas menos muestras contenga cada celda, peor se
vuelve este sesgo al alza.

<!--en:4f6eff78-->
Además de estos dos errores, un histograma tiene un techo estricto. Su
estimación no puede superar la entropía de $X$ agrupada en intervalos, y $b$
intervalos pueden transportar como máximo $\log b$ nats: apenas $2.30$ nats con
diez intervalos, por muy estrecha que sea la relación entre $X$ e $Y$.
Encontraremos una versión de este techo en todos los estimadores de esta
sección: ningún método puede devolver más información que el logaritmo del
número de estados que es capaz de distinguir.

<!--en:d168df66-->
Implementemos este estimador como `binned_mi` y probémoslo en $200{,}000$
muestras de cuatro distribuciones con $b = 10$, $40$ y $160$: un par
independiente, el par gaussiano con $\rho = 0.9$ y $\rho = 0.99$, y el par
parabólico $Y = X^2 + 0.3\,\epsilon$ de la
:numref:`sec_mdl-mi-nonlinear-correlation`, que tiene correlación lineal nula
pero comparte $1.141$ nats.

<!--en:f1c6851c-->
Ambos sesgos se aprecian con claridad en la tabla. Con $b = 10$, todos los pares
dependientes quedan por debajo: alrededor de $0.6$ en lugar de $0.83$ nats en
$\rho = 0.9$, y solo cerca de la mitad del valor verdadero en $\rho = 0.99$ y en
la parábola. Con $b = 160$, al par independiente se le atribuyen unas centésimas
de nat, y el par en $\rho = 0.9$ llega a sobrepasar su valor verdadero, algo que
el agrupamiento grueso por sí solo nunca podría provocar. En $\rho = 0.99$ con
$b = 160$, la estimación se sitúa a cerca de $0.01$ del valor real, pero solo por
una cancelación afortunada de errores opuestos; la fila inmediatamente superior
muestra cómo la misma cuadrícula sobreestima el valor. Cuando se desconoce el
valor verdadero, nada en la tabla indica en qué columna confiar.

<!--en:5b2eec4f-->
Una tercera debilidad es la sensibilidad a las coordenadas. Aplicar una
transformación invertible a cualquiera de las variables deja inalterada la
información mutua (:numref:`sec_mdl-mi-nonlinear-correlation`), pero distorsiona
una cuadrícula de anchura fija. Supongamos que reemplazamos $x$ por $x^3$ en el
par gaussiano con $\rho = 0.9$. El mayor valor entre $200{,}000$ muestras de una
distribución normal estándar ronda $\pm 4.5$, de modo que $x^3$ abarca
aproximadamente $\pm 90$. Cada uno de los $40$ intervalos de igual anchura mide
entonces alrededor de $4.5$, lo que concentra cerca de nueve de cada diez muestras en
los dos o tres intervalos en torno al cero. Una solución limpia consiste en
agrupar los *rangos*, es decir, la posición de cada valor en la muestra
ordenada. Toda función estrictamente creciente conserva los rangos, y cada
intervalo de rangos contiene automáticamente el mismo número de muestras.

<!--en:e15191d0-->
Aunque la información mutua verdadera sigue siendo de $0.830$ nats, elevar $x$
al cubo reduce la correlación lineal de $0.90$ a cerca de $0.7$ y desploma la
estimación del histograma directo hasta situarla entre $0.3$ y $0.5$ nats (el
valor exacto depende de las pocas muestras extremas que fijan la amplitud de los
intervalos). Agrupar los rangos, en cambio, produce exactamente la misma
estimación para $x$ y $x^3$, dígito a dígito, y se mantiene a menos de $0.02$
nats del valor verdadero.

<!--en:34cd3a71-->
Los rangos resuelven el problema de las coordenadas, pero nada salva a los
histogramas en alta dimensión. Un par de vectores de cinco dimensiones exige una
cuadrícula de diez dimensiones; colocar solo diez intervalos a lo largo de cada
eje crea $10^{10}$ celdas, casi todas vacías para cualquier tamaño muestral
realista. Para trabajar con vectores, un estimador debe dejar que los propios
datos fijen la resolución, empleando regiones pequeñas donde las muestras son
densas y regiones mayores donde son dispersas.

<!--en:c4a1534a-->
### El estimador KSG

<!--en:8408982f-->
El estimador de :citet:`Kraskov.Stogbauer.Grassberger.2004`, conocido como KSG,
reemplaza las celdas fijas del histograma por regiones adaptativas de vecinos
más cercanos alrededor de cada punto de datos. Es la herramienta no paramétrica
estándar para pares de variables de baja dimensión. (Esta subsección y la
siguiente se pueden omitir en una primera lectura).

<!--en:1c50fbb2-->
KSG mide distancias mediante la mayor diferencia entre coordenadas (la distancia
de Chebyshev o $\ell_\infty$), de modo que una bola de radio $r$ es un cuadrado
en dos dimensiones y un hipercubo en dimensiones superiores. Alrededor de cada
punto muestral $i$, trazamos la caja más pequeña en el espacio conjunto $(x, y)$
que alcanza a su $m$-ésimo vecino más cercano, y denotamos por $r_i$ la
semianchura de esa caja. Por construcción, esta caja contiene una fracción $m/n$
de las $n$ muestras, lo que proporciona una estimación local de la masa de
probabilidad conjunta cerca de $(x_i, y_i)$.

<!--en:2b1e5db2-->
A continuación medimos las dos probabilidades marginales exactamente a la misma
escala $r_i$. Sea $n_x^{(i)}$ el número de otras muestras que caen estrictamente
dentro de la franja vertical $|x - x_i| < r_i$, y sea $n_y^{(i)}$ el número de
las que caen estrictamente dentro de la franja horizontal $|y - y_i| < r_i$.
Compartir la semianchura $r_i$ es lo que permite que los recuentos brutos hagan
las veces de densidades de probabilidad: si las densidades son aproximadamente
constantes en toda la caja, esta alberga una masa de probabilidad cercana a
$p(x_i, y_i)\,(2r_i)^2$, mientras que las dos franjas albergan aproximadamente
$p(x_i)\,2r_i$ y $p(y_i)\,2r_i$. Al dividir la fracción de la caja por el
producto de las fracciones de ambas franjas, los factores geométricos $2r_i$ se
cancelan. Tomar el logaritmo produce una estimación local de la información
mutua puntual calculada únicamente mediante recuentos. La
:numref:`fig_mdl-ksg-box` ilustra estos tres recuentos en un solo punto.

<!--en:f3bf2455-->
![Recuento KSG en un punto muestral $i$ (la estrella), con $m = 3$. La caja de semianchura $r_i$ alcanza al tercer vecino más cercano en el plano conjunto (el anillo en su borde izquierdo, que pertenece a la franja horizontal y solo cuenta para $n_y^{(i)}$), mientras que dos vecinos quedan estrictamente en el interior. La franja vertical de la misma semianchura contiene otras $n_x^{(i)}$ muestras y la franja horizontal contiene $n_y^{(i)}$ (los puntos azules y verdes pertenecen a una sola franja). Cada sumando del estimador es aproximadamente $\log\frac{m/n}{(n_x/n)(n_y/n)}$, una información mutua puntual calculada a partir de recuentos.](../img/mdl-it-ksg-box.svg)

<!--en:2c7c3f99-->
Promediar estos cocientes logarítmicos locales sobre los $n$ puntos estima
$I(X; Y)$, con una corrección para muestras finitas. Tomar el logaritmo de un
recuento pequeño da una estimación sesgada de una log-probabilidad: para la caja
que alcanza al $m$-ésimo de $n - 1$ vecinos, el valor esperado del logaritmo de
la masa de probabilidad es $\mathbb{E}[\log p] = \psi(m) - \psi(n)$ en lugar de
$\log(m/n)$, donde $\psi = (\log \Gamma)'$ es la función digamma (omitimos la
deducción). Reemplazar los logaritmos por $\psi$ da el estimador KSG:

<!--en:9cf5b418-->
Como $\psi(j) \approx \log j$ para $j$ grande, cada sumando es aproximadamente
$\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$, en consonancia con el logaritmo del
cociente local entre la fracción de la caja y el producto de las fracciones de
las franjas. El $+1$ dentro de los términos de las franjas los alinea con la
caja: $\psi(m)$ corresponde a una caja cuya frontera pasa por su $m$-ésimo
vecino, por lo que una franja que contiene $n_x^{(i)}$ puntos estrictamente en
su interior se trata como si su frontera pasara por el punto
$(n_x^{(i)} + 1)$-ésimo. Ambos recuentos de franjas emplean desigualdades
estrictas y excluyen el propio punto $i$, de modo que un vecino situado justo
sobre la frontera de una franja no se cuenta. Como cada radio $r_i$ se adapta
automáticamente a la densidad local de la muestra, no hay ninguna anchura de
intervalo ni ancho de banda de núcleo que ajustar.

<!--en:01189a36-->
Podemos calcular todos los recuentos de vecinos de una vez a partir de las
matrices de $n \times n$ de distancias de Chebyshev en $x$ e $y$ con `cdist`,
tomando su máximo elemento a elemento como distancia conjunta.

<!--en:8cec3862-->
Como cada sumando de la :eqref:`eq_mdl-ksg` depende únicamente de recuentos de
vecinos, el propio recuento impone un techo estricto a lo que KSG puede
devolver.

<!--en:33689d70-->
**Proposición (techo de tamaño muestral de KSG).** *Para cualquier muestra de
$n$ puntos en la que no haya dos distancias conjuntas iguales desde un mismo
punto,*

<!--en:fbaff4ae-->
*con igualdad cuando $Y = X$.*

<!--en:3d497165-->
**Demostración.** Sin empates en las distancias, exactamente $m - 1$ muestras se
encuentran estrictamente más cerca del punto $i$ que su $m$-ésimo vecino. Dado
que la distancia conjunta de Chebyshev es el mayor de los dos valores de
distancia por coordenada, cada uno de estos $m - 1$ puntos cumple tanto
$|x_j - x_i| < r_i$ como $|y_j - y_i| < r_i$, por lo que pertenece a ambas
franjas: $n_x^{(i)} \geq m - 1$ y $n_y^{(i)} \geq m - 1$. Como $\psi$ es
estrictamente creciente, cada sumando es como máximo
$\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. Cuando $Y = X$, las
distancias conjuntas y marginales coinciden, de modo que ambas franjas contienen
solo los $m - 1$ puntos estrictamente interiores a la caja y cada sumando
alcanza la cota. $\blacksquare$

<!--en:89f60418-->
Para $n = 2{,}000$ y $m = 5$, este techo es $\psi(2000) - \psi(5) = 6.09$ nats,
cerca de $\log(n/m) = 5.99$. Incluso para $Y = X$ con $X$ continua, donde la
información mutua verdadera es infinita, KSG devuelve $6.1$ nats, y duplicar el
tamaño muestral eleva ese techo en solo alrededor de $\log 2$. Reaparece aquí el techo
$\log b$ del histograma, con vecindarios adaptativos en lugar de intervalos: un
estimador basado en el recuento de vecinos puede devolver como máximo el
logaritmo del número de vecindarios distintos que permite la muestra,
aproximadamente $n/m$.

<!--en:d60936b0-->
### KSG en alta dimensión

<!--en:93054143-->
Por desgracia, en dimensiones mayores KSG falla muy por debajo de su techo de
tamaño muestral, y por un motivo geométrico. Consideremos $d$ copias
independientes del par gaussiano, cada una con $\rho = 0.9$, de modo que $X$ e
$Y$ son vectores de dimensión $d$. Como el logaritmo de la razón de densidades
se descompone en una suma de $d$ términos independientes, la información mutua
es aditiva entre coordenadas independientes, por lo que el valor verdadero es
$d \times 0.83$ nats.

<!--en:cbeebe65-->
KSG supone que las densidades conjunta y marginales son casi constantes dentro
de cada caja de vecinos, un supuesto que se derrumba al crecer la dimensión. Con
$n = 2{,}000$ y $m = 5$, cada caja captura una fracción $m/n = 0.0025$ de la
muestra. Si los puntos se distribuyeran uniformemente en $2d$ dimensiones, una
caja así abarcaría una fracción $(m/n)^{1/(2d)}$ de la amplitud de los datos a
lo largo de cada eje: $0.05$ en $d = 1$, cifra que salta a $0.47$ en $d = 4$ y a $0.83$
en $d = 16$. Sin embargo, la dependencia reside en una banda estrecha en torno a
$y = \rho x$: dado $x$, cada coordenada de $y$ tiene desviación estándar
$\sqrt{1 - \rho^2} = 0.44$, alrededor de $0.07$ de la amplitud total (de unos
$-3.3$ a $3.3$) de la muestra. Una caja muchas veces más ancha que esa banda
difumina la dependencia igual que un intervalo demasiado grueso en un
histograma. Ejecutemos KSG sobre $2{,}000$ muestras para $d = 1, 2, 4, 8, 16$,
registrando tanto la estimación como el recuento medio de las franjas, junto con
el caso $Y = X$ que alcanza el techo.

<!--en:ab61d4da-->
En una y dos dimensiones, KSG se mantiene a alrededor de $0.1$ nats del valor verdadero.
En $d = 4$, cae a aproximadamente $2.5$ nats frente a un valor real de $3.3$,
casi un nat entero por debajo. A partir de ahí se estanca: tanto en $d = 8$ como
en $d = 16$, KSG devuelve poco menos de $3$ nats aunque la información mutua
verdadera se duplique de $6.6$ a $13.3$. Observemos que aquí no lo detiene el
techo de tamaño muestral, ya que $3$ nats es menos de la mitad del techo de
$6.1$ nats mostrado para $Y = X$.

<!--en:f70f0c6d-->
Los recuentos medios de las franjas ponen de manifiesto por qué se estanca la
estimación. Cada sumando es aproximadamente $\log\frac{m\,n}{n_x n_y}$, por lo
que la estimación solo puede subir si las franjas marginales se vacían. Estos
recuentos bajan de unos $70$ puntos en $d = 1$ a unos $31$ en $d = 4$, y luego
se estabilizan cerca de $26$. Para mantener cajas igual de locales en $d = 16$
que en $d = 1$, necesitaríamos $m/n = 0.05^{32}$, lo que exigiría una muestra de
aproximadamente $10^{42}$ puntos. El tamaño muestral necesario para conservar
vecindarios locales crece exponencialmente con la dimensión.

<!--en:6409dd96-->
### Límites de la estimación independiente de la distribución

<!--en:847d5a74-->
Quizá un estimador más ingenioso podría sortear este cuello de botella. Para
poner a prueba esa esperanza, pidamos algo más débil que una medición exacta:
una *cota inferior*. En concreto, buscamos una función $B$ de $n$ muestras tal
que $B \leq I(X; Y)$ con probabilidad al menos $0.95$ *para toda distribución*
del par $(X, Y)$. (Cualquier nivel de confianza superior a $1/2$ serviría igual
de bien). Las cotas inferiores son también lo que busca el aprendizaje de
representaciones, pues queremos tener la certeza de que dos vistas comparten una
gran cantidad de información.

<!--en:abefb29f-->
El caso más sencillo posible ya revela la barrera fundamental. Fijemos $Y = X$
para una variable discreta $X$, de modo que $I(X; Y) = H(X)$. Si un estimador
trata los símbolos discretos como etiquetas arbitrarias sin métrica ni orden
integrados, no puede aprovechar *qué* símbolos aparecieron. Lo único que puede
inspeccionar es el patrón de repeticiones: cuántos valores distintos aparecieron
una vez, cuántos aparecieron dos veces, y así sucesivamente. Este resumen se
denomina el *tipo* de la muestra, y suponemos que $B$ depende solo de él. Cuatro
pasos breves establecen el límite, y el tercero es el que aporta el argumento
decisivo:

<!--en:c712b58c-->
1. Sea $X$ uniforme sobre $M$ símbolos y extraigamos $n$ muestras. Cualquier par
   dado de realizaciones coincide con probabilidad $1/M$, por lo que, mediante
   la cota de la unión (en inglés, union bound), la probabilidad de que *algún*
   par entre los $n(n-1)/2$ posibles coincida es como máximo $n(n-1)/(2M)$.

<!--en:874ebf9a-->
1. Apliquemos la garantía de $0.95$ a la distribución uniforme sobre $M = n^2$
   símbolos, cuya entropía es $2 \log n$: en una muestra extraída de *esta*
   distribución, $B \leq 2 \log n$ con probabilidad al menos $0.95$.

<!--en:f6b84371-->
1. Por el primer paso, una muestra de tamaño $n$ procedente de $M = n^2$
   símbolos consta de $n$ valores distintos con probabilidad mayor que
   $\tfrac{1}{2}$. Como dos sucesos cuyas probabilidades suman más de $1$ deben
   solaparse, existe al menos una muestra con todos los valores distintos en la
   que $B \leq 2 \log n$.

<!--en:8dce8dad-->
1. Toda muestra de $n$ valores distintos tiene exactamente el mismo tipo, por lo
   que $B$ debe devolver el mismo valor (como máximo $2 \log n$) en *cualquier*
   muestra sin repeticiones, independientemente de qué distribución la haya
   generado.

<!--en:a4b70352-->
Probemos ahora esta cota en una distribución uniforme sobre $M = 2^{256}$
símbolos, cuya entropía es $256 \ln 2 = 177$ nats. Con $n = 10^6$ muestras,
todas las realizaciones son distintas con probabilidad al menos
$1 - 4.3 \times 10^{-66}$, y en esa muestra $B$ puede certificar como máximo
$2 \log 10^6 = 27.6$ nats. Un millón de muestras no basta para garantizar $177$
nats; de hecho, ni siquiera garantiza $30$. El ejercicio
:exref:`ex_mdl-mutual-information-entropy-bounds-samples` afina la constante y
pregunta cuántas muestras harían falta.

<!--en:a2269804-->
:citet:`McAllester.Stratos.2020` demostraron el teorema general sin restringir
el estimador a depender únicamente del tipo de la muestra:

<!--en:ef794072-->
> **Teorema (McAllester-Stratos, informal).** Toda cota inferior independiente de la
> distribución para $I(X; Y)$ que se cumpla con confianza fija a partir de $n$
> muestras es $O(\log n)$.

<!--en:cf8b4c36-->
La invariancia de la información mutua está detrás de esta barrera. Como
cualquier reetiquetado invertible de $X$ o de $Y$ deja inalterada $I(X; Y)$
(:numref:`sec_mdl-mi-nonlinear-correlation`), un estimador que no haga supuestos
sobre las coordenadas debe comportarse de manera coherente ante todo
reetiquetado posible, lo que deja únicamente el patrón de repeticiones como
información disponible. Para superar $O(\log n)$, un estimador debe suponer algo
sobre los datos. KSG supone que las distancias entre coordenadas tienen sentido
y que las densidades son suaves, lo que produce una estimación sin garantía para
muestras finitas. Las cotas variacionales de la
:numref:`sec_mdl-mi-variational-bounds` pueden devolver valores mayores que
$\log n$, y en la :numref:`subsec_mdl-exact-critics` veremos hasta qué punto
podemos confiar realmente en ellas cuando lo hacen.

<!--en:94492634-->
### El debate sobre la fase de compresión

<!--en:b5fd2fab-->
Las dos limitaciones que acabamos de ver, los histogramas dependientes de las
coordenadas y el techo muestral logarítmico, aclaran un célebre debate en el
aprendizaje profundo. :citet:`Shwartz-Ziv.Tishby.2017` entrenaron un clasificador
pequeño sobre los $4{,}096$ patrones binarios de $12$ bits, agruparon en
intervalos las activaciones de cada capa oculta $Z$ a lo largo del entrenamiento
y representaron estimaciones de $I(X; Z)$ e $I(Y; Z)$ para la entrada $X$ y la
etiqueta $Y$. Observaron una breve fase de *ajuste* en la que ambas magnitudes
crecían, seguida de una larga fase de *compresión* en la que $I(X; Z)$ descendía
mientras $I(Y; Z)$ permanecía alta, y propusieron que esa compresión explica por
qué generalizan las redes profundas. Más tarde,
:citet:`Saxe.Bansal.Dapello.ea.2018` demostraron que esta fase de compresión
aparece con activaciones saturantes como $\tanh$, pero desaparece con
activaciones ReLU, pese a que las redes con ReLU generalizan igual de bien.

<!--en:4c37c980-->
¿Qué medía en realidad el histograma? En una red determinista, la activación
agrupada en intervalos $Z_{\textrm{bin}}$ es una función determinista de la
entrada $X$. En consecuencia, $H(Z_{\textrm{bin}} \mid X) = 0$, y la estimación
agrupada se reduce a $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$, es decir,
la entropía de las activaciones discretizadas. Esa magnitud nunca puede superar
el logaritmo del número de entradas, $\ln 4096 = 8.3$ nats, y disminuye siempre
que entradas distintas colapsan en la misma celda del histograma, exactamente lo
que ocurre cuando el entrenamiento empuja las unidades saturantes $\tanh$ hacia
los dos intervalos extremos cercanos a $\pm 1$. La información mutua verdadera
$I(X; Z)$ no cambia en absoluto: mientras entradas distintas produzcan
activaciones distintas, $I(X; Z) = H(X)$ para un conjunto finito de entradas, y
para entradas continuas $I(X; Z)$ es infinita
(:numref:`subsec_mdl-mi-gaussian`). Las curvas trazadas reflejan cómo se agrupan
las activaciones en intervalos fijos, una propiedad del estimador y no de la
información mutua real de la red (ejercicio
:exref:`ex_mdl-mutual-information-compression-phase`).

<!--en:428685aa-->
## Cotas inferiores variacionales

<!--en:a3930210-->
Como el recuento no puede medir una información mutua grande en dimensiones altas,
los métodos variacionales cambian de objetivo. En lugar de estimar directamente
las densidades desconocidas en $\log\frac{p(x, y)}{p(x)\,p(y)}$, introducimos un
modelo auxiliar diseñado de modo que su puntuación esperada quede garantizada
como una *cota inferior* de $I(X; Y)$, por imperfecto que sea el modelo.
Entrenar el modelo para maximizar esa esperanza estrecha la cota sin rebasar
nunca $I(X; Y)$. La estimación se convierte así en optimización. Su salida
conlleva dos fuentes distintas de error: el error de aproximación del modelo
auxiliar, que puede quedarse por debajo del óptimo, y el error de muestreo,
porque debemos sustituir las esperanzas poblacionales por promedios en lotes
finitos.

<!--en:7f574edb-->
Examinamos a continuación cuatro cotas variacionales, unificadas en un único
marco por :citet:`Poole.Oord.Alemi.ea.2019`. La primera utiliza un decodificador
normalizado (Barber-Agakov). Las dos siguientes emplean una función de
puntuación sin normalizar, con la que se obtienen la cota de Donsker-Varadhan
(DV) y la de Nguyen, Wainwright y Jordan (NWJ). La cuarta, InfoNCE, tiene
suficiente importancia como para merecer su propia sección. Todas las
demostraciones se apoyan en una sola herramienta, la desigualdad de Gibbs
(:numref:`sec_mdl-information_theory`): una divergencia KL es siempre no
negativa.

<!--en:add03a2d-->
### La cota de Barber-Agakov

<!--en:1f196e36-->
La cota variacional más sencilla sustituye la distribución a posteriori
desconocida $p(x \mid y)$ por un modelo tratable $q(x \mid y)$.

<!--en:b175d34a-->
**Proposición (cota de Barber-Agakov).** *Para cualquier densidad condicional
$q(x \mid y)$,*

<!--en:5e9dca84-->
*con igualdad si y solo si $q(x \mid y) = p(x \mid y)$. Cuando $X$ es una
variable continua, la entropía diferencial $h(X)$ sustituye a $H(X)$.*

<!--en:70e5b252-->
**Demostración.** A partir de $I(X; Y) = H(X) - H(X \mid Y)$, restamos el
miembro derecho de la :eqref:`eq_mdl-ba_bound`:

<!--en:4442bf1c-->
La desigualdad se sigue de aplicar la desigualdad de Gibbs para cada $y$ y
promediar sobre $P_Y$. La igualdad se cumple si y solo si la divergencia KL se
anula para todo $y$, es decir, $q(x \mid y) = p(x \mid y)$. $\blacksquare$

<!--en:19a47021-->
La cota de Barber-Agakov :cite:`Barber.Agakov.2003` ofrece una lectura desde la
teoría de la información de un codificador-decodificador: si un decodificador
$q(x \mid y)$ reconstruye $X$ a partir de $Y$ con una entropía cruzada baja,
entonces $X$ e $Y$ deben compartir una gran cantidad de información. Su
limitación práctica es el término $H(X)$, que suele ser desconocido. Por
fortuna, $H(X)$ no depende de $q$, de modo que *maximizar* la cota respecto a
$q$ nunca exige conocerlo. Al escribir $H(X) = -\mathbb{E}[\log p(x)]$ se
obtiene la forma equivalente en cociente
$I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, que
será el paso clave para demostrar la cota de InfoNCE.

<!--en:97f2d977-->
A lo largo de esta sección, decimos que un modelo *certifica* el valor de su
cota. Tengamos presente que esta certificación rige en el ámbito de las
esperanzas poblacionales; un promedio sobre un lote finito solo estima el valor
certificado y puede fluctuar por encima o por debajo de él.

<!--en:e4dd48ee-->
Un clasificador estándar constituye un caso particular conocido. Por la simetría
de la información mutua, podemos intercambiar $X$ e $Y$ y tratar un clasificador
$q(y \mid x)$ como un decodificador de la etiqueta. Así se recupera el
certificado de pérdida de la :numref:`subsec_mdl-loss-certificate`: para $k$
clases equilibradas y una entropía cruzada $L$ en datos de evaluación,
$I(X; Y) \geq \log k - L$. Como $L \geq 0$, un clasificador de $10$ clases nunca
puede certificar más de $\ln 10 = 2.30$ nats. InfoNCE adoptará exactamente la
misma forma.

<!--en:d131eb52-->
El par gaussiano ilustra cuánto puede perder un decodificador mal especificado.
Entrenar un predictor únicamente mediante error cuadrático equivale a usar un
decodificador gaussiano de varianza unitaria
$q(x \mid y) = \mathcal{N}(x; a y, 1)$. Como $h(X) = \tfrac{1}{2}\log(2\pi e)$,
la cota de Barber-Agakov resulta igual a
$\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$,
que alcanza su máximo en $a = \rho$ con el valor $\rho^2/2$. Para $\rho = 0.9$,
este decodificador certifica solo $0.41$ nats de los $0.83$ reales y, por mucho
que $\rho$ se acerque a $1$, nunca puede certificar más de $\tfrac{1}{2}$ nat.
La información faltante es la penalización por fijar en $1$ la varianza del
decodificador en lugar de igualar la varianza condicional real $1 - \rho^2$
(ejercicio :exref:`ex_mdl-mutual-information-ba-gaussian-decoder`).

<!--en:fb24f022-->
### La cota de Donsker-Varadhan

<!--en:7abcc768-->
La segunda cota elimina ambos requisitos de la de Barber-Agakov: no necesita ni
$H(X)$ ni una densidad normalizada $q$. Como la información mutua es la
divergencia KL de la distribución conjunta al producto de sus marginales
(:numref:`sec_mdl-mutual-information`), cualquier cota inferior de la
divergencia KL acota de inmediato $I(X; Y)$. La cota de Donsker-Varadhan lo
logra mediante una función de puntuación arbitraria $T$, llamada *crítico* (como
en la :numref:`sec_mdl-f-gan-dual`), sin restricción alguna de normalización.

<!--en:84d548f5-->
**Proposición (cota de Donsker-Varadhan).** *Para distribuciones $P$ y $Q$ y
cualquier función $T$ tal que $\mathbb{E}_P[T]$ esté definida y
$\mathbb{E}_Q[e^T] < \infty$,*

<!--en:b82e0765-->
*con igualdad si y solo si $T = \log \frac{dP}{dQ} + c$ para alguna constante
$c$. Cuando $P \ll Q$ y la divergencia es finita, el supremo sobre $T$ alcanza
$D_{\textrm{KL}}(P \| Q)$, lo que da la representación de Donsker-Varadhan de la
divergencia KL* :cite:`Donsker.Varadhan.1983`.

<!--en:d0bcebbb-->
**Demostración.** Si $P$ no es absolutamente continua respecto a $Q$, el miembro
izquierdo es infinito y la desigualdad es trivial. En caso contrario, usamos el
crítico para reponderar $Q$: definimos la *distribución inclinada* (en inglés,
tilted distribution) $\tilde{Q}$ con densidad $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$,
donde $Z = \mathbb{E}_Q[e^T]$ es la constante de normalización. Entonces

<!--en:47a0418a-->
por la desigualdad de Gibbs. La igualdad se cumple si y solo si $P = \tilde{Q}$,
lo que significa $p/q = e^{T}/Z$ o, de forma equivalente,
$T = \log(p/q) + \log Z$. $\blacksquare$

<!--en:3b8f10b6-->
La holgura de la cota es $D_{\textrm{KL}}(P \| \tilde{Q})$, por lo que un
crítico resulta preciso justamente cuando inclinar $Q$ mediante $e^T$ reproduce
$P$. Observemos además que desplazar $T$ en cualquier constante $c$ se cancela
entre los dos términos. Al tomar $P = P_{X,Y}$ y $Q = P_X \otimes P_Y$ se
obtiene una cota inferior de la información mutua para cualquier crítico
$T(x, y)$:

<!--en:b36b5b54-->
cuyo crítico óptimo es $\textrm{pmi}(x, y)$ salvo una constante aditiva
arbitraria. En la práctica, estimamos la primera esperanza promediando $T$ sobre
los pares observados y la segunda promediando $e^T$ sobre los pares
desemparejados del mismo minilote. Al parametrizar $T$ con una red neuronal se
obtiene *MINE* (estimación neuronal de la información mutua; en inglés, mutual
information neural estimation) :cite:`Belghazi.Baratin.Rajeshwar.ea.2018`.

<!--en:76a55418-->
### La cota de NWJ

<!--en:3434f65c-->
Aunque la cota de Donsker-Varadhan es ajustada en esperanza, el logaritmo fuera
de $\mathbb{E}_Q[e^T]$ introduce un sesgo sutil en los minilotes. Como $\log$ es
cóncava, la desigualdad de Jensen implica que el logaritmo del promedio de un
lote es, en promedio, menor que el logaritmo de la esperanza verdadera. Restar
un número menor desplaza la estimación del lote
$\overline{T} - \log \overline{e^T}$ *hacia arriba* en promedio, una propiedad
indeseable para el estimador de una cota inferior.

<!--en:0bf96af9-->
Podemos eliminar el logaritmo mediante la desigualdad elemental de la tangente
$\log z \leq z/e$, válida para todo $z > 0$ con igualdad en $z = e$. Al
aplicarla a $Z = \mathbb{E}_Q[e^T]$ en la :eqref:`eq_mdl-dv_bound` se obtiene,
para todo crítico $T$,

<!--en:29a65e98-->
Esta es la *cota de NWJ* :cite:`Nguyen.Wainwright.Jordan.2010`. Para cualquier
crítico fijo $T$, la cota de NWJ nunca supera a la de DV, y solo coincide con
ella cuando $Z = e$. Es ajustada en $T^* = 1 + \textrm{pmi}$: mientras que DV es
invariante ante la suma de una constante al crítico, NWJ fija esa constante en
$1$. Al escribir $e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ se ve que
NWJ es la cota dual general para f-divergencias de la
:numref:`sec_mdl-f-gan-dual` particularizada a la divergencia KL,
$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$, que allí
se dedujo a partir de la conjugada convexa de $u \log u$. Para la divergencia
KL, Donsker-Varadhan mejora estrictamente esa cota general.

<!--en:4199ee47-->
Como ningún logaritmo envuelve a la segunda esperanza, evaluar la
:eqref:`eq_mdl-nwj_bound` en un minilote produce una estimación *insesgada* de la
cota inferior. Sin embargo, ser insesgada no equivale a ser fiable. En el
crítico óptimo, $e^{T^*-1} = e^{\textrm{pmi}}$ es la razón de densidades
$p(x,y)/(p(x)p(y))$. Su esperanza sobre pares independientes vale $1$, pero
cuando $X$ e $Y$ tienen una dependencia fuerte, esa esperanza queda dominada por
una fracción diminuta de valores enormes mezclados entre muchos valores cercanos
a cero. Cualquier lote en el que no aparezcan esos picos poco frecuentes
subestima gravemente el segundo término y, por tanto, rebasa la cota.
Cuantificaremos y mediremos este comportamiento en la
:numref:`subsec_mdl-exact-critics`.

<!--en:e42a6222-->
## InfoNCE

<!--en:3cf9d5d7-->
### La pérdida contrastiva

<!--en:99929156-->
Como el término exponencial $e^T$ de las cotas DV y NWJ no está normalizado, un solo par extremo puede dominar todo un lote. InfoNCE evita esta inestabilidad al normalizar *dentro* del lote, lo que obliga a los candidatos a competir entre sí. En concreto, extraemos un par *positivo* $(x, y^+) \sim P_{X,Y}$, donde llamamos *ancla* (en inglés, anchor) a $x$, junto con $N - 1$ *negativos* $y_2, \ldots, y_N$ extraídos de forma independiente de la marginal $P_Y$. Puntuamos los $N$ candidatos con un crítico $T(x, y)$ y pasamos las puntuaciones por una función softmax para predecir qué candidato es la pareja verdadera. La *pérdida InfoNCE* :cite:`Oord.Li.Vinyals.2018` es la entropía cruzada resultante:

<!--en:fedf1620-->
donde la esperanza se toma tanto sobre el par positivo como sobre los $N - 1$ negativos. La estimación correspondiente de la información mutua resta esta pérdida de $\log N$:

<!--en:7be06814-->
Algunos artículos escriben el denominador como un promedio $\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$, en cuyo caso la razón logarítmica esperada coincide directamente con $\hat{I}_{\textrm{NCE}}$. Conceptualmente, $\mathcal{L}_{\textrm{NCE}}$ es una entropía cruzada de $N$ clases cuyas clases son los demás ejemplos del lote en lugar de etiquetas fijas. Este es el objetivo de entrenamiento de CPC, SimCLR y CLIP :cite:`Oord.Li.Vinyals.2018,Chen.Kornblith.Norouzi.ea.2020,radford2021learning`, donde $x$ e $y$ son dos vistas o dos modalidades del mismo ejemplo y los demás ejemplos del lote actúan como negativos.

<!--en:983c9e5c-->
![La tarea de InfoNCE. Izquierda: el crítico puntúa un ancla $x$ frente a su pareja positiva $y^+$, extraída de forma conjunta, y frente a $N-1$ negativos extraídos de forma independiente de la marginal; los rayos muestran las puntuaciones $T(x, y_j)$. Derecha: una función softmax sobre las $N$ puntuaciones debe identificar el positivo. La entropía cruzada resultante certifica $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$, una cota que nunca puede superar $\log N$.](../img/mdl-it-infonce-pos-neg.svg)

<!--en:24110e1d-->
La :numref:`fig_mdl-infonce-pos-neg` ilustra esta configuración. En el caso no trivial más pequeño, $N = 2$, el modelo se enfrenta a un solo negativo y la pérdida se reduce a la entropía cruzada binaria: distinguir la pareja verdadera de un distractor. Incluso un modelo perfecto solo puede demostrar que eligió la opción correcta entre dos, de modo que la estimación queda acotada por $\ln 2 = 0.69$ nats.

<!--en:897a201e-->
### La cota de InfoNCE

<!--en:42b91ade-->
La proposición siguiente confirma que minimizar la pérdida InfoNCE certifica una cota inferior de la información mutua y muestra de dónde proviene el techo $\log N$ :cite:`Poole.Oord.Alemi.ea.2019`.

<!--en:14fcad0d-->
**Proposición (cota de InfoNCE).** *Para cualquier crítico medible $T$ y cualquier $N \geq 1$,*

<!--en:9a253bce-->
*Además, el lado derecho es como máximo $\log N$.*

<!--en:39f46a17-->
**Demostración.** Etiquetemos los candidatos $y_1 = y^+, y_2, \ldots, y_N$ y reunámoslos en una única bolsa aleatoria $V = (Y_1, \ldots, Y_N)$, donde los negativos $Y_{2:N}$ son independientes de $(X, Y_1)$. La estrategia consiste en sustituir $Y$ por la bolsa $V$, construir una distribución condicional normalizada sobre bolsas dado $X$ y aplicar la cota de Barber-Agakov.

<!--en:c8aa1ae5-->
*Paso 1: los negativos independientes no aportan información.* Por la regla de la cadena para la información mutua (:numref:`sec_mdl-mutual-information`), $I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$. Como $Y_{2:N}$ es independiente de $(X, Y_1)$, sigue siendo independiente de $X$ dado $Y_1$. Por tanto, el segundo término es $0$, lo que da $I(X; V) = I(X; Y)$.

<!--en:74a797fb-->
*Paso 2: la razón softmax define un modelo normalizado.* Este es el cálculo clave. Definamos la puntuación softmax reescalada

<!--en:13f02a28-->
que toma valores en $(0, N]$. Sea $p(v)$ la distribución de una bolsa de $N$ extracciones independientes de $P_Y$, incluida la primera posición. Como los $N$ elementos son i.i.d., permutarlos no altera $p(v)$. En consecuencia, las $N$ razones $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ tienen la misma esperanza bajo $p(v)$, y para cada $x$ fijo se cumple

<!--en:39e308f0-->
Así pues, $q(v \mid x) = p(v)\, \gamma(x, v)$ es una distribución de probabilidad condicional válida sobre bolsas.

<!--en:0463ecd4-->
*Paso 3: aplicar Barber-Agakov a la bolsa.* Como $Y_1$ tiene distribución marginal $P_Y$ y es independiente de $Y_{2:N}$, la distribución marginal de $V$ también es $p(v)$. Al aplicar la forma de razón de la :eqref:`eq_mdl-ba_bound` a $(X, V)$ intercambiando los papeles de las dos variables (por la simetría de $I$), obtenemos

<!--en:e469f5b6-->
La última igualdad se cumple porque $\log \gamma$ es igual a $\log N$ más el logaritmo de la probabilidad softmax asignada al positivo. Al combinar esto con el paso 1 queda demostrada la cota. Por último, como la probabilidad softmax del positivo no puede superar $1$, se tiene $\mathcal{L}_{\textrm{NCE}} \geq 0$ y, por tanto, el lado derecho es como máximo $\log N$. $\blacksquare$

<!--en:51344a5a-->
Intuitivamente, elegir la pareja verdadera entre $N$ candidatos, incluso sin error alguno, demuestra a lo sumo $\log N$ nats: la información contenida en una sola elección entre $N$ alternativas. Ningún crítico puede extraer más información de esa tarea, del mismo modo que un clasificador de $10$ clases nunca podría certificar más de $\ln 10$ nats. Aumentar $N$ eleva el techo, lo cual suele aducirse como uno de los motivos de los lotes grandes en métodos contrastivos como CPC, SimCLR y CLIP. Sin embargo, esto no es toda la historia: como veremos al final de la sección, una cota más ajustada no es lo que hace buena a una representación. La pérdida se minimiza con cualquier crítico de la forma $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$, donde $c(x)$ es una función arbitraria que solo depende del ancla (ejercicio :exref:`ex_mdl-mutual-information-optimal-critic`).

<!--en:094579b7-->
### El techo con un crítico exacto

<!--en:8185c195-->
Cabría esperar que, con el crítico exacto $T = \textrm{pmi}$, $\hat{I}_{\textrm{NCE}}$ siguiera al verdadero $I(X; Y)$ hasta $\log N$ y luego se aplanara formando un codo brusco. Al sustituir $T = \textrm{pmi}$ en la :eqref:`eq_mdl-infonce_est`, aparece un comportamiento más suave y menos alentador:

<!--en:c0c6758f-->
La estimación es igual a la información mutua verdadera menos un término de holgura, que es no negativo según la proposición. Podemos estimar la magnitud de esta holgura con un cálculo aproximado rápido. Dentro del logaritmo figura un promedio de $N$ términos: los $N - 1$ negativos son independientes de $x$, por lo que cada uno tiene media $1$ (la segunda identidad que comprobamos al principio de la sección) y aporta aproximadamente $1$ al promedio; mientras tanto, el positivo aporta $e^{\textrm{pmi}(x, y^+)}/N$, que es aproximadamente $e^I / N$ para un par típico. Al sustituir el promedio aleatorio por este valor típico se obtiene

<!--en:f30197db-->
El lado derecho es un mínimo suave de $I$ y $\log N$. Sigue de cerca a $I$ cuando $e^I \ll N$, se aproxima a $\log N$ cuando $e^I \gg N$ y se curva muy por debajo de ambos en la región de transición: justo en $I = \log N$ toma el valor $\log N - \log 2$ y queda $0.69$ nats por debajo. Nuestra suposición inicial olvidaba que el positivo figura en su propio denominador junto con negativos cuyo promedio es $1$; el positivo solo domina el denominador cuando $e^I$ supera ampliamente a $N$.

<!--en:f3caa92d-->
Como sustituir un promedio de colas pesadas por su media es una heurística aproximada, conviene comprobar la :eqref:`eq_mdl-infonce-smooth-min` empíricamente. Para $N = 128$ e $I = 4$, predice $3.6$ nats aunque el techo $\ln 128 = 4.85$ todavía parezca lejos. A continuación puntuamos a la vez los $N \times N$ pares de un lote: la fila $i$ empareja el ancla $x_i$ con cada $y_j$, de modo que su elemento diagonal es el positivo y los $N - 1$ elementos fuera de la diagonal son sus negativos. Aunque las filas comparten candidatos, la cota sigue siendo válida (ejercicio :exref:`ex_mdl-mi-estimation-in-batch-negatives`). Hagamos un barrido de $I(X; Y)$ para $N = 16$, $128$ y $1024$ (techos de $2.77$, $4.85$ y $6.93$ nats) y comparemos las estimaciones empíricas con el valor verdadero.

<!--en:9c31c223-->
Ninguna de las curvas presenta un codo brusco. Cada una se separa pronto de la diagonal y se curva suavemente hacia su techo, con los nueve valores impresos a menos de $0.1$ nats de la :eqref:`eq_mdl-infonce-smooth-min`. En $I = 1$, todos los tamaños de lote quedan a alrededor de $0.1$ nats del valor verdadero. En $I = 4$, un lote de $128$ solo devuelve $3.7$ nats, e incluso $N = 1024$ empieza a quedarse ligeramente atrás. En $I = 7$, apenas por encima de su techo de $6.93$, $N = 1024$ solo devuelve $6.3$.

<!--en:98750ce8-->
Dos hechos exactos explican por qué ocurre esto. Primero, el promedio dentro del logaritmo es al menos el propio término del positivo $e^{\textrm{pmi}(x, y^+)}/N$, por lo que la holgura es al menos $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$, lo que recupera el techo $\log N$. Segundo, la holgura solo desaparece en el límite $N \to \infty$ (ejercicio :exref:`ex_mdl-mutual-information-optimal-critic`). El techo estricto $\log N$ no es más que el síntoma más evidente de esta holgura de lote finito.

<!--en:0457c836-->
Esta compresión suave también dificulta invertir la estimación. Con $N = 128$, una lectura de $3.7$ corresponde a $4$ nats y una lectura cercana a $4.75$ corresponde a $7$ nats, lo que comprime todos los valores verdaderos desde $4$ nats hasta infinito en los $1.2$ nats superiores de la escala.

<!--en:057c7acd-->
La clasificación de imágenes pone estas cifras en perspectiva. Supongamos que dos vistas de una imagen determinan cada una su clase entre $1{,}000$ categorías equilibradas. Como la etiqueta es una función de cualquiera de las dos vistas, la desigualdad de procesamiento de datos (:numref:`subsec_mdl-dpi`) implica que ambas vistas comparten al menos la entropía de la etiqueta, $\ln 1000 = 6.91$ nats. Una pérdida InfoNCE con $N = 128$ candidatos nunca puede certificar nada cercano a eso, e incluso con $N = 1024$ la estimación solo marca $6.3$ cuando la información compartida real es $7$. No es posible deducir de una cifra así si dos vistas conservan suficiente información para una clasificación detallada.

<!--en:e2d82e61-->
### Comparación de críticos exactos

<!--en:537cb5ba-->
Ahora podemos comparar DV, NWJ e InfoNCE en igualdad de condiciones: tamaño del lote $N = 128$, todos con el crítico óptimo exacto $T^* = 1 + \textrm{pmi}$ (sumar una constante no altera InfoNCE). DV y NWJ obtienen sus pares independientes de los $N$ pares desemparejados del lote, y el comportamiento de colas pesadas que señalamos antes permite predecir lo que ocurrirá antes de ejecutar una sola línea de código.

<!--en:dfa2561c-->
Un par conjunto típico tiene una pmi cercana a $I$. Bajo la distribución producto $P_X \otimes P_Y$, un par así ocurre con probabilidad aproximada de $e^{-I}$, ya que $p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$. En otras palabras, aproximadamente uno de cada $e^I$ pares desemparejados parece lo bastante verosímil como para pasar por un par genuino. Cada uno de estos *pares raros* lleva un peso enorme $e^{\textrm{pmi}} \approx e^I$, y entre todos explican la totalidad de la esperanza $\mathbb{E}[e^{\textrm{pmi}}] = 1$. Un lote de tamaño $N$ contiene en promedio alrededor de $N e^{-I}$ pares de este tipo: unos seis en $I = 3$, dos en $I = 4$ y solo $0.3$ en $I = 6$.

<!--en:19a0e6c5-->
Mientras un lote contenga varios pares raros, su media muestral de $e^{\textrm{pmi}}$ se mantiene cerca de $1$ y las tres cotas deberían coincidir. Cuando el recuento esperado $N e^{-I}$ cae por debajo de $1$, la mayoría de los lotes no contiene ningún par raro. Llamemos *desabastecido* (en inglés, starved) a un lote así. En un lote desabastecido, el promedio de $e^{\textrm{pmi}}$ es cercano a cero: NWJ devuelve entonces la media del lote de $T^*$ menos casi nada (alrededor de $I + 1$, un nat por encima), mientras que DV resta el logaritmo de un número diminuto y sobreestima el valor en muchos nats.

<!--en:94d14f76-->
Como NWJ es insesgado, algo debe compensar esos lotes desabastecidos. Ese contrapeso es un lote *con acierto* (en inglés, hit), es decir, uno que por azar contiene un par desemparejado con $e^{\textrm{pmi}} \geq N$. Un solo par así suma al menos $1$ a la media de $e^{\textrm{pmi}}$ en el lote y arrastra NWJ hacia abajo al menos un nat, dejándolo cerca de $I$ o, en ocasiones, muy por debajo. En $I = 6$, un par raro tiene $e^{\textrm{pmi}} \approx e^6 = 403 > N$, de modo que todo lote que contenga uno es un lote con acierto. Con un promedio de $0.3$ pares raros por lote, aproximadamente uno de cada cuatro lotes debería registrar un acierto, mientras que la mayoría de los restantes queda desabastecida.

<!--en:2b5330df-->
InfoNCE se comporta de una manera por completo distinta. Al normalizar dentro del lote, un negativo convincente afecta como máximo a una fila de la función softmax. Debería mantenerse estable justo donde predice la :eqref:`eq_mdl-infonce-smooth-min`, alrededor de $4.6$ nats en $I = 6$. Observemos que la transición $N e^{-I} \approx 1$ se produce en $I \approx \ln N$. El logaritmo del tamaño del lote limita a DV y NWJ tanto como a InfoNCE; DV y NWJ solo ocultan ese límite tras una varianza explosiva en lugar de un techo visible.

<!--en:774b2ff0-->
Comprobemos estas predicciones con $200$ lotes extraídos en cada nivel de $I$. Como las distribuciones de colas pesadas distorsionan las medias muestrales y las desviaciones estándar, presentamos la mediana y el rango intercuartílico de cada cota, junto con la media muestral de NWJ. Las dos últimas columnas registran la fracción de lotes desabastecidos (media de $e^{\textrm{pmi}} < 0.1$) y la fracción de lotes con acierto ($\max e^{\textrm{pmi}} \geq N$), y la gráfica compara las tres medianas.

<!--en:02bcc338-->
Hasta $I = 3$, las tres medianas permanecen a alrededor de $0.2$ nats del valor verdadero, casi ningún lote queda desabastecido ni registra aciertos, e InfoNCE muestra la menor dispersión. A partir de ahí, los lotes desabastecidos aparecen justo según lo previsto: como máximo alrededor de uno de cada diez en $I = 4$, cerca de un tercio en $I = 5$ y más de la mitad en $I = 6$.

<!--en:a3da71dd-->
En la fila de $I = 6$, la mediana de NWJ sube hasta alrededor de $7 = I + 1$ con el cuartil superior justo encima, lo que significa que la mitad de los lotes sobreestima el valor en aproximadamente un nat completo. Esa cuarta parte aproximada de lotes con acierto devuelve la media muestral a cerca de medio nat de $6$. DV sale aún peor parado: su mediana se sitúa varios nats por encima del valor verdadero y su cuartil superior alcanza las decenas, lo que saca su curva por la parte superior de la gráfica. InfoNCE, en cambio, marca unos $4.6$ nats totalmente estables, con un rango intercuartílico inferior a $0.1$.

<!--en:bac98070-->
También podemos calcular analíticamente la dispersión de NWJ. Su término de pares desemparejados es el promedio en el lote de $e^{\textrm{pmi}}$, cuya varianza es $(e^{2I} - 1)/N$. Para $I = 6$ y $N = 128$, eso equivale a una desviación estándar de $36$ nats, impulsada por lotes con acierto extremos tan infrecuentes que rara vez aparece alguno en $200$ lotes (ejercicio :exref:`ex_mdl-mi-estimation-heavy-tails`).

<!--en:a1f9bc96-->
Nada de esto contradice las desigualdades variacionales, que se cumplen para esperanzas poblacionales. Más bien muestra cómo las cotas variacionales se concilian con el límite independiente de la distribución de la :numref:`subsec_mdl-mi-distribution-free`. InfoNCE no puede superar $\log N$ (donde $N$ es como máximo el tamaño de la muestra), así que obedece el límite logarítmico por construcción. DV y NWJ pueden arrojar valores mayores, pero siempre que lo hacen, sus estimaciones por lote dejan de ser cotas inferiores fiables.

<!--en:4105d2a8-->
### Entrenamiento de un crítico

<!--en:30099ef7-->
En aplicaciones reales desconocemos la pmi verdadera, por lo que el crítico debe aprenderse a partir de los datos. Cuando una pérdida contrastiva devuelve menos que la información mutua verdadera, ¿cómo sabemos si el déficit proviene de un crítico imperfecto o de la holgura de la propia cota? Para responder a esto, entrenemos un crítico de doble codificador con exactamente la misma forma que emplean CLIP y SimCLR: dos redes pequeñas $g, h : \mathbb{R} \to \mathbb{R}^{16}$ generan los embeddings de $x$ e $y$, y el crítico es su producto interno $T(x, y) = g(x)^\top h(y)$. Calcular las $N \times N$ puntuaciones de un lote requiere entonces una sola multiplicación de matrices entre las dos matrices de embeddings, lo que reduce $N^2$ evaluaciones de la red a $2N$. Generamos dos conjuntos disjuntos de $4{,}096$ pares con $\rho = 0.99$ (información verdadera de $1.96$ nats), uno para entrenamiento y otro para evaluación.

<!--en:b4a0664f-->
Cada codificador es un perceptrón multicapa con dos capas ocultas de $64$ unidades ReLU e inicialización uniforme de Glorot. Sobre la matriz de puntuaciones de $N \times N$ resultante, la pérdida InfoNCE es la entropía cruzada multiclase estándar donde la clase objetivo de la fila $i$ es $i$, el índice de su par positivo en la diagonal.

<!--en:816d31e6-->
Entrenamos durante $1{,}000$ pasos de Adam con una tasa de aprendizaje de $10^{-3}$ sobre minilotes de $N = 128$ pares muestreados del conjunto de entrenamiento, y después envolvemos el modelo entrenado en `critic_np` para que acepte arrays de NumPy igual que `exact_scores`.

<!--en:ed28a5ed-->
Para separar con claridad el error del crítico de la holgura de la cota, evaluamos tanto el crítico aprendido como el crítico exacto en los *mismos* lotes reservados para evaluación. A continuación dividimos el conjunto de evaluación en lotes disjuntos de tamaño $N \in \{2, 8, 32, 128\}$ y promediamos la cota de InfoNCE sobre ellos. Observemos que un crítico entrenado con $N = 128$ puede evaluarse con cualquier otro tamaño del lote, porque el crítico óptimo $\textrm{pmi}(x, y) + c(x)$ no depende de $N$.

<!--en:d2097037-->
Para todos los tamaños del lote, el crítico aprendido coincide con el crítico exacto con una diferencia de pocas centésimas de nat. La brecha restante hasta los $1.96$ nats verdaderos corresponde por completo a la cota y se cierra gradualmente al aumentar $N$ hasta que ambos críticos alcanzan alrededor de $1.9$ nats en $N = 128$. Fijémonos en $N = 8$: el techo $\ln 8 = 2.08$ ya está por encima del valor verdadero de $1.96$, de modo que el déficit de aproximadamente $0.55$ nats no se debe a haber alcanzado el techo. Se trata de la holgura del mínimo suave de la cota, que la :eqref:`eq_mdl-infonce-smooth-min` predice en torno a $0.6$ nats. Por supuesto, un par gaussiano escalar plantea una tarea sencilla al crítico; en alta dimensión, el error de aproximación del crítico deja de ser despreciable y, sin una verdad de referencia conocida, ambas fuentes de error no se pueden separar.

<!--en:83445408-->
Los sistemas contrastivos como SimCLR modifican ligeramente el crítico: normalizan los embeddings $z_x$ y $z_y$ a longitud unitaria y dividen su similitud coseno entre una *temperatura* $\tau$, de modo que $T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ :cite:`Chen.Kornblith.Norouzi.ea.2020`. La temperatura controla con cuánta nitidez separa a los candidatos la función softmax e introduce un segundo techo propio. Como la similitud coseno está en $[-1, 1]$, dos puntuaciones nunca pueden diferir en más de $2/\tau$, de modo que un crítico de coseno jamás puede certificar $2/\tau$ nats o más por grande que sea $N$ (ejercicio :exref:`ex_mdl-mutual-information-temperature`): esto limita la cota por debajo de $4$ nats para $\tau = 0.5$ y por debajo de $20$ nats para $\tau = 0.1$. Por tanto, una temperatura grande puede frenar la cota mucho antes de que lo haga el tamaño del lote.

<!--en:25dc3d95-->
En la práctica, ¿qué estimador conviene elegir? Para un par de variables unidimensionales o bidimensionales que comparten a lo sumo unos pocos nats, el recuento de vecinos más cercanos es la herramienta adecuada: KSG se situó a alrededor de $0.1$ nats del valor verdadero en ese régimen. Para vectores de alta dimensión, ninguno de los estimadores de esta sección puede medir con exactitud una información mutua grande, así que la pregunta pasa de *cuánta* información comparten dos vistas a *al menos cuánta*. InfoNCE responde a esa pregunta con fiabilidad: basta con entrenarlo con tantos negativos como permita la memoria e interpretar $\log N - \mathcal{L}_{\textrm{NCE}}$ estrictamente como una cota inferior. Una lectura a más o menos un nat de $\log N$ solo indica que las vistas comparten al menos esa cantidad, mientras que una lectura baja podría reflejar únicamente un crítico débil. En cuanto a DV y NWJ, no tienen ningún régimen propio en el que destaquen: varios nats por debajo de $\log N$, donde sus estimaciones por lote siguen siendo fiables, InfoNCE es casi igual de exacto y mucho más estable; más arriba, su minilote típico sobreestima el valor.

<!--en:f5dd1714-->
Por último, una cota inferior más ajustada no produce automáticamente una mejor representación. :citet:`Tschannen.Djolonga.Rubenstein.ea.2020` mostraron que el rendimiento en tareas posteriores se correlaciona mal con lo ajustada que esté la cota de información mutua que se maximiza: las cotas más holgadas a menudo producen mejores representaciones, y las decisiones de arquitectura del codificador y del crítico importan al menos tanto como la información estimada. Quedan así dos preguntas fundamentales abiertas: cómo estimar con fiabilidad una información mutua grande en alta dimensión, y por qué maximizar cotas variacionales holgadas sigue produciendo representaciones tan eficaces.

<!--en:30ac03ff-->
## Resumen

<!--en:b126196d-->
A partir únicamente de muestras finitas, la información mutua solo se puede
medir directamente cuando las variables tienen baja dimensión y la información
compartida es moderada. Más allá de ese régimen, todo estimador queda limitado
por el logaritmo del número de resultados que puede distinguir: $\log b$ para
un histograma con $b$ intervalos, aproximadamente $\log(n/m)$ para los recuentos
de vecinos más cercanos de KSG (que se saturan muy por debajo incluso de ese
techo en dimensiones altas) y $O(\log n)$ para cualquier cota inferior independiente de la
distribución. Los métodos variacionales eluden la estimación de densidades al
maximizar una cota inferior parametrizada por un decodificador o un crítico.
InfoNCE, el objetivo de entropía cruzada del aprendizaje contrastivo, presenta
baja varianza y un buen comportamiento: con un crítico exacto produce
aproximadamente $-\log(e^{-I} + 1/N)$ y nunca supera $\log N$ para $N$
candidatos. Donsker-Varadhan y NWJ no tienen un techo estricto, pero sus
estimaciones por minilotes solo siguen siendo fiables un par de nats por debajo
de $\log N$. En el benchmark gaussiano, un crítico de doble codificador
aprendido igualó al crítico exacto de pmi con una diferencia de apenas unas
centésimas de nat, lo que confirmó que la brecha observada pertenecía a la
propia cota. Aun así, lo ajustada que sea una cota de información no predice por sí
sola la calidad de una representación aprendida.

<!--en:2294243a-->
## Ejercicios

<!--en:11b8af35-->
1. **Colas pesadas de la exponencial de la pmi.** ● Sea $(X, Y)$ el par
   gaussiano con correlación $\rho$, $I = -\tfrac{1}{2}\log(1 - \rho^2)$ y
   $Q = P_X \otimes P_Y$. Bajo $Q$, la media de $e^{\textrm{pmi}}$ es $1$ para
   todo $\rho$, aunque un par independiente típico tiene $e^{\textrm{pmi}}$
   cercano a $0$ cuando $\rho$ se aproxima a $1$.
    1. Demuestre que
       $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$,
       de modo que $e^{\textrm{pmi}}$ tiene varianza $e^{2I} - 1$ bajo $Q$.
       *Sugerencia:* el integrando es proporcional a una densidad gaussiana con
       matriz de precisión $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, donde
       $\boldsymbol{\Sigma}$ es la covarianza del par, y
       $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. Una permutación aleatoria de un lote deja en promedio un $y$ emparejado
       con su propio $x$. Demuestre que un punto fijo así añade
       $e^{\textrm{pmi}}/N$ a la media de $e^{\textrm{pmi}}$ del lote sobre los
       pares permutados, con esperanza $e^{2I}/N$: $0.43$, $23$ y $1270$ en
       $I = 2, 4, 6$ con $N = 128$. ¿Por qué `np.roll` evita esto?
    1. Para el crítico de NWJ $T^* = 1 + \textrm{pmi}$, demuestre que la
       estimación del lote tiene media $I$ cuando los pares desemparejados son
       realizaciones aleatorias independientes, y que su término de pares
       desemparejados tiene entonces varianza $(e^{2I} - 1)/N$: desviaciones
       estándar de $0.65$, $4.8$ y $36$ nats en $I = 2, 4, 6$ con $N = 128$.
       Demuestre que los pares desplazados $(x_j, y_{j+1})$ de la celda dan la
       misma varianza para $N \geq 3$, aunque los términos contiguos compartan
       una variable. *Sugerencia:* condicione respecto al par compartido.
   :exlabel:`ex_mdl-mi-estimation-heavy-tails`

<!--en:2fb71156-->
1. **Barber-Agakov con un decodificador gaussiano.** Tome el par gaussiano
   bivariado estándar con correlación $\rho$, cuya información es
   $-\tfrac{1}{2}\log(1 - \rho^2)$, y los decodificadores
   $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ con parámetros $a \in \mathbb{R}$ y
   $s^2 > 0$. En la cota de la :eqref:`eq_mdl-ba_bound`, use la entropía
   diferencial $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Evalúe el segundo miembro de la :eqref:`eq_mdl-ba_bound` en función de
       $a$ y $s^2$. Maximícelo respecto a ambos parámetros y demuestre que el
       máximo coincide con la información verdadera.
    1. El texto fija $s^2 = 1$, que equivale a entrenar únicamente con el error
       cuadrático, y obtiene la mejor cota $\rho^2/2$. Demuestre que su brecha
       respecto a la información verdadera es
       $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$,
       tal como establece la demostración de la proposición. ¿Cómo se comporta
       esa brecha cuando $\rho \to 1$?
    1. Sea $\hat{x}(y)$ cualquier predictor de $X$ con error cuadrático medio
       $D$. Use el decodificador $\mathcal{N}(x; \hat{x}(y), D)$ para demostrar
       que $I(X; Y) \geq -\tfrac{1}{2}\log D$. ¿Cuál es la cota correspondiente
       cuando $X \sim \mathcal{N}(0, v)$? Compárela con la función de
       tasa-distorsión gaussiana $R(D) = \tfrac{1}{2}\log(v/D)$ para $D < v$ de
       la :numref:`subsec_mdl-rate-distortion`, que representa la mínima
       información necesaria en cualquier descripción de $X$ para alcanzar un
       error cuadrático $D$.
   :exlabel:`ex_mdl-mutual-information-ba-gaussian-decoder`

<!--en:5e54e335-->
1. **Temperatura de un crítico de coseno.** Los sistemas del tipo de SimCLR
   puntúan los candidatos con $T(x, y) = s(x, y)/\tau$, donde
   $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ es una similitud coseno y
   $\tau > 0$ es la temperatura. Para un ancla $x$, escriba $s_j = s(x, y_j)$,
   donde $y_1 = y^+$ es el positivo, y sea $\ell$ la pérdida dentro de la
   esperanza de la :eqref:`eq_mdl-infonce_def`.
    1. Demuestre que
       $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$ y,
       por tanto, $\hat{I}_{\textrm{NCE}} < 2/\tau$ para todo $N$. Evalúe el
       techo $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ para $N = 4096$ y
       $\tau \in \{1, 0.5, 0.1\}$ (debería obtener aproximadamente $2.0$, $4.0$
       y $8.3$ nats). ¿Cuándo limita la cota la temperatura en lugar del tamaño
       del lote?
    1. Demuestre que $\partial \ell / \partial s_j = p_j/\tau$ para cada
       negativo $j \geq 2$, donde $p_j$ es la probabilidad softmax del
       candidato $j$. Exprese $\partial \ell / \partial s_1$ en función de los
       $p_j$.
    1. Demuestre que $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$
       cuando $\tau \to 0$, y que

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       ¿Qué negativos dominan el gradiente en cada límite
       :cite:`Wang.Liu.2021`?
   :exlabel:`ex_mdl-mutual-information-temperature`

<!--en:87a2d7d2-->
1. **Cotas de entropía a partir de muestras.** ● La
   :numref:`subsec_mdl-mi-distribution-free` enuncia de forma informal el
   teorema de :citet:`McAllester.Stratos.2020` y demuestra una versión para la
   entropía; este ejercicio afina y aplica esa demostración. Extraiga una
   muestra $S$ de $n$ valores i.i.d. de una distribución discreta $p$. El *tipo*
   de $S$ registra, para cada $i \geq 1$, cuántos valores distintos aparecen
   exactamente $i$ veces en $S$, sin conservar qué valores son. Sea $B$ una
   función del tipo que constituye una cota inferior de confianza para toda
   distribución discreta: $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ para
   todo $p$. Sea $\mathcal{T}_0$ el tipo de una muestra de $n$ valores
   distintos.
    1. El texto aplica la garantía a la distribución uniforme sobre $n^2$
       valores. Demuestre que cualquier entero $M \geq n^2/1.9$ sirve
       igualmente, de modo que $B(\mathcal{T}_0) \leq \log M$. ¿En cuánto
       mejora esto a $2 \log n$?
    1. Sea $p$ uniforme sobre $M = 2^{256}$ valores. ¿Qué tamaño debe tener $n$
       para que $2 \log n$ alcance $H(p)$? ¿Qué indica esto sobre medir la
       entropía de una clave criptográfica a partir de muestras?
   :exlabel:`ex_mdl-mutual-information-entropy-bounds-samples`

<!--en:f351d130-->
1. **Crítico óptimo de InfoNCE.** ● Para un ancla $x$ y una bolsa
   $v = (y_1, \ldots, y_N)$ con $y_1 = y^+$, escriba
   $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$,
   de modo que $\mathcal{L}_{\textrm{NCE}}$ de la :eqref:`eq_mdl-infonce_def`
   es su esperanza.
    1. Demuestre que sustituir $T(x, y)$ por $T(x, y) + c(x)$, para cualquier
       función $c$, deja inalterada a $\mathcal{L}_{\textrm{NCE}}$.
    1. Baraje la bolsa de modo que el positivo quede en una posición $J$
       elegida uniformemente al azar y las otras $N - 1$ posiciones contengan
       los negativos. Demuestre que

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Use la desigualdad de Gibbs para concluir que todo crítico
       $T(x, y) = \textrm{pmi}(x, y) + c(x)$ minimiza
       $\mathcal{L}_{\textrm{NCE}}$.
    1. Para este crítico, demuestre que

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       Use la ley de los grandes números para argumentar que la corrección
       tiende a cero cuando $N \to \infty$ si $I(X;Y)$ es finita. Evalúe la
       corrección mediante Monte Carlo en $\rho = 0.99$ y $N = 8$, y compárela
       con la brecha entre el valor del crítico exacto (aproximadamente $1.4$)
       y el valor verdadero ($1.96$) en la
       :numref:`subsec_mdl-infonce-learned-critic`.
    1. La aproximación de la :eqref:`eq_mdl-infonce-smooth-min` sustituye la
       contribución de los negativos en el promedio por $1$ y
       $\textrm{pmi}(x, y^+)$ por $I$. Use la desigualdad de Jensen para
       demostrar que la primera sustitución reduce la estimación y la segunda
       la aumenta. ¿Cuál de las dos predomina en la tabla de la
       :numref:`subsec_mdl-infonce-ceiling`?
   :exlabel:`ex_mdl-mutual-information-optimal-critic`

<!--en:3a1672b5-->
1. **Negativos dentro del lote y la pérdida simétrica.** Las celdas de la
   :numref:`subsec_mdl-infonce-learned-critic` puntúan todos los $N \times N$
   pares de un lote de $N$ pares independientes $(x_i, y_i)$ y usan los
   elementos fuera de la diagonal de la fila $i$ como negativos del ancla
   $x_i$.
    1. Demuestre que cada fila satisface las hipótesis de la proposición de
       InfoNCE: sus candidatos $y_j$, $j \neq i$, son realizaciones aleatorias
       de $P_Y$ independientes de $(x_i, y_i)$. Concluya que la pérdida media
       por fila $\mathcal{L}$ certifica $I(X; Y) \geq \log N - \mathcal{L}$ en
       esperanza.
    1. Las filas comparten candidatos, de modo que sus pérdidas son
       dependientes. ¿Afecta esto a la validez de la cota, a la esperanza de la
       pérdida media por fila o a su varianza?
    1. CLIP usa la pérdida simétrica, la media de las entropías cruzadas por
       filas y por columnas. Demuestre que acota $I(X; Y)$ de la misma manera,
       con el mismo techo $\log N$.
    1. Un crítico conjunto $T(x, y)$, es decir, una red aplicada al par
       concatenado, necesita $N^2$ evaluaciones de la red para calcular las
       puntuaciones de un lote, mientras que el crítico separable
       $g(x)^\top h(y)$ necesita $2N$. Evalúe ambos recuentos para los lotes de
       CLIP de $N = 32{,}768$. Un crítico separable no puede representar toda
       función del par. Demuestre que la pmi del par gaussiano es separable con
       embeddings de tres dimensiones y que bastan dos para InfoNCE.
   :exlabel:`ex_mdl-mi-estimation-in-batch-negatives`

<!--en:708fe972-->
1. **Muestreo negativo como PMI desplazada.** ● Skip-gram con muestreo
   negativo, el método de entrenamiento de word2vec, puntúa una palabra central
   $w$ y una palabra de contexto $o$ mediante el producto interno
   $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ de sus vectores. Aprende a
   distinguir los pares que aparecen en un corpus de aquellos cuya palabra de
   contexto es una de las $K$ palabras de ruido extraídas de una distribución
   $P$. Sea $p(w, o)$ la frecuencia del par entre todos los pares (palabra
   central, palabra de contexto) del corpus, con marginales $p(w)$ y $p(o)$.
   Promediada sobre el corpus, la pérdida es

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   donde $\sigma(s) = 1/(1 + e^{-s})$ es la sigmoide. Suponga que los
   embeddings tienen suficientes dimensiones para que cada puntuación $s(w, o)$
   se pueda elegir de forma independiente.
    1. Demuestre que $\ell$ se minimiza en
       $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$, que coincide
       con $\textrm{pmi}(w, o) - \log K$ cuando $P$ es la distribución de
       unigramas $p(o)$ :cite:`Levy.Goldberg.2014`.
    1. word2vec extrae las palabras de ruido con probabilidad proporcional a su
       recuento elevado a la potencia $0.75$. Demuestre que $s^*$ difiere
       entonces de $\textrm{pmi}(w, o) - \log K$ en un término que solo depende
       de $o$. ¿Para qué palabras de contexto es negativo este término? ¿Cómo
       actúa sobre pares de palabras poco frecuentes, como «sri lanka» en el
       ejercicio :exref:`ex_mdl-mutual-information-rare-pairs` de la
       :numref:`sec_mdl-mutual-information`?
    1. Compare $s^*$ con el crítico óptimo de InfoNCE del ejercicio
       :exref:`ex_mdl-mutual-information-optimal-critic`b. ¿Por qué la
       clasificación binaria del muestreo negativo fija el término aditivo que
       InfoNCE deja libre?
   :exlabel:`ex_mdl-mutual-information-negative-sampling-pmi`

<!--en:472046d9-->
1. [extended] **Fase de compresión a pequeña escala.** ●●
   :citet:`Shwartz-Ziv.Tishby.2017` estudiaron redes totalmente conectadas con
   activación tanh y anchuras 12-10-7-5-4-3-2 sobre los $4096$ patrones
   binarios de entrada de $12$ bits. Para cada capa oculta $Z$, discretizaron
   la activación de cada unidad en $30$ intervalos iguales de $[-1, 1]$ y
   calcularon $I(X;Z)$ e $I(Y;Z)$ a partir de los valores discretizados. La
   :numref:`subsec_mdl-compression-debate` describe el debate sobre la fase de
   compresión que observaron.
    1. Sea $X$ uniforme sobre los $4096$ patrones y sea $Z_{\textrm{bin}}$ la
       capa discretizada de una red determinista. Demuestre que la estimación
       discretizada de $I(X;Z)$ es igual a $H(Z_{\textrm{bin}})$ y nunca supera
       $\ln 4096 \approx 8.32$ nats. ¿Cuándo disminuye durante el
       entrenamiento?
    1. Fije un vector aleatorio $\mathbf{w} \in \mathbb{R}^{12}$ y haga $Y = 1$
       cuando $\mathbf{w}^\top \mathbf{x}$ supere su mediana sobre los $4096$
       patrones. Entrene la red tanh, con una función softmax sobre sus dos
       unidades de salida, mediante SGD con la pérdida de entropía cruzada
       sobre un $85\%$ aleatorio de los patrones. Represente la trayectoria de
       cada capa oculta en el plano de la información $\big(I(X;Z), I(Y;Z)\big)$
       a lo largo del entrenamiento.
    1. Repita (b) con unidades ocultas ReLU, discretizando cada unidad en $30$
       intervalos iguales entre $0$ y su activación máxima durante la
       ejecución.
    1. Registre la fracción de unidades tanh con $|z| > 0.99$ durante el
       entrenamiento. ¿Sigue la disminución de la $I(X;Z)$ discretizada en (b)
       a esta fracción? ¿Qué conclusiones sobre la compresión sobreviven al
       cambio de activación en (c) :cite:`Saxe.Bansal.Dapello.ea.2018`?
   :exlabel:`ex_mdl-mutual-information-compression-phase`

<!--en:3b56af0e-->
[Discusiones](https://d2l.discourse.group/t/36866)

<!--en:b7ba163b-->
Estimación de la información mutua a partir de muestras<br>**histogramas y rangos · vecinos más cercanos KSG · techo de McAllester-Stratos · cotas DV y NWJ · InfoNCE**

<!--en:1e4be2f8-->
::: {.slide title="Por qué InfoNCE devuelve como máximo ln N nats"}

<!--en:d7d72c48-->
[Motivación: aprendizaje contrastivo frente a medición]{.kicker}

<!--en:9b42ab25-->
En el aprendizaje contrastivo autosupervisado (SimCLR, CLIP, CPC), una red puntúa una vista ancla $x$ frente a su pareja positiva $y^+$ y $N - 1$ distractores negativos mediante la pérdida de entropía cruzada de $N$ clases $\mathcal{L}_{\textrm{NCE}} \ge 0$:

<!--en:60a85fc3-->
- **El techo $\log N$ del tamaño del lote:** Con $N = 128$ candidatos, $\hat{I}_{\textrm{NCE}}$ nunca puede superar $\ln 128 = 4.85\text{ nats}$, aunque ambas vistas compartan $50\text{ nats}$ de información: identificar $1$ pareja entre $128$ candidatos demuestra como máximo $\ln 128\text{ nats}$.

<!--en:585bff34-->
- **Dos paradigmas distintos para estimar la información mutua a partir de muestras:**
  1. **Recuento no paramétrico directo (histogramas y KSG):** Cuenta puntos en intervalos o cajas adaptativas de vecinos; preciso en $1\text{--}2$ dimensiones para $I$ pequeño, pero fracasa en alta dimensión.
  2. **Cotas inferiores variacionales (Barber-Agakov, DV, NWJ, InfoNCE):** Entrena un decodificador o crítico auxiliar $T(x, y)$ para maximizar una cota inferior poblacional garantizada de $I(X; Y)$.

<!--en:978dc099-->
::: {.slide title="Benchmark: el par gaussiano y las colas de exp(pmi)"}

<!--en:b5925f69-->
[Verdad de referencia y razones de colas pesadas]{.kicker}

<!--en:4f724dbc-->
Para probar estimadores frente a una verdad de referencia exacta, se utiliza el par gaussiano bivariado estándar $(X, Y)$ con correlación $\rho$, donde $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ y la información mutua puntual es cuadrática:

<!--en:2b0aa803-->
- **Dos identidades fundamentales:** Bajo muestras conjuntas $(x, y) \sim P_{X,Y}$, $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}(x, y)] = I(X; Y)$. Bajo muestras independientes $(x, y) \sim P_X \otimes P_Y$ (formadas desplazando $y$ una posición), $\mathbb{E}_{P_X \otimes P_Y}[e^{\textrm{pmi}(x, y)}] = 1$, pero su varianza $\textrm{Var}_{P_X \otimes P_Y}(e^{\textrm{pmi}}) = e^{2I} - 1$ se dispara con $I$.

<!--en:47280868-->
::: {.slide title="Histogramas por sustitución: dos sesgos contrapuestos"}

<!--en:0671d19d-->
[Agrupamiento grueso frente a ruido de muestra finita]{.kicker}

<!--en:437422dc-->
Dividir cada eje en $b$ intervalos de igual anchura y aplicar la información mutua discreta a la tabla de frecuencias empíricas de $b \times b$ produce dos errores opuestos y un techo estricto de $\log b$:

<!--en:f5e72409-->
- **Sesgo a la baja por procesamiento de datos (intervalos gruesos):** Por la desigualdad de procesamiento de datos, $I(X_{\textrm{bin}}; Y_{\textrm{bin}}) \le I(X; Y)$. Cuando la anchura del intervalo ($\approx 9/b$) supera la dispersión condicional $\sqrt{1 - \rho^2}$ ($0.14$ en $\rho = 0.99$), el agrupamiento destruye la dependencia fina.

<!--en:615253a7-->
- **Sesgo al alza por muestra finita (intervalos finos):** Las frecuencias empíricas de las celdas fluctúan al azar en torno a la independencia y, como $D_{\textrm{KL}} \ge 0$, el ruido de muestreo siempre se disfraza de información mutua positiva.

<!--en:5f65dd5e-->
::: {.slide title="Sensibilidad a las coordenadas y agrupamiento por rangos"}

<!--en:4c1d16b8-->
[Corrección de la distorsión de cuadrícula en 1D]{.kicker}

<!--en:7b325718-->
Aunque la $I(X; Y)$ verdadera es invariante ante cualquier biyección $X \mapsto \phi(X)$, elevar al cubo $X \mapsto X^3$ estira el intervalo muestral hasta $\pm 90$ y concentra el $90\%$ de los puntos en 2-3 intervalos de igual anchura. Agrupar los **rangos** ordenados restablece la invariancia exacta bajo aplicaciones monótonas:

<!--en:99514537-->
**Por qué los histogramas se detienen en $d = 2$:** Para dos vectores de dimensión $d$ con $b = 10$ intervalos por eje, la cuadrícula conjunta tiene $b^{2d} = 10^{2d}$ celdas ($10^{10}$ celdas en $d = 5$), lo que deja casi todas las celdas vacías.

<!--en:c9b0ec59-->
::: {.slide title="El estimador adaptativo KSG de vecinos más cercanos"}

<!--en:aed88951-->
[Cajas y franjas locales de Chebyshev]{.kicker}

<!--en:3bb72e94-->
El estimador de **Kraskov-Stögbauer-Grassberger (KSG)** reemplaza las cuadrículas fijas por cajas locales adaptadas a la densidad muestral:

<!--en:290afaf8-->
- **Caja conjunta de Chebyshev ($\ell_\infty$):** Alrededor del punto $i$, calcular la distancia $r_i$ hasta su $m$-ésimo vecino más cercano bajo $\max(\|x - x_i\|_\infty, \|y - y_i\|_\infty)$, que encierra una fracción $\approx m/n$ de la masa conjunta.

<!--en:3f2ed7be-->
- **Franjas marginales con el mismo radio $r_i$:** Contar los puntos $n_x^{(i)}$ con $\|x_j - x_i\|_\infty < r_i$ y $n_y^{(i)}$ con $\|y_j - y_i\|_\infty < r_i$. Las longitudes de lado $(2r_i)$ se cancelan en el cociente $\frac{m/n}{(n_x/n)(n_y/n)}$.

<!--en:e1539f2e-->
- **Corrección de sesgo digamma ($\psi = \Gamma'/\Gamma$):**
  $$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \overline{\psi(n_x + 1) + \psi(n_y + 1)}$$

<!--en:ee13d3f0-->
::: {.slide title="Implementación de KSG y demostración de su techo muestral"}

<!--en:300be232-->
[Cota superior digamma exacta]{.kicker}

<!--en:55b636e2-->
Como todo punto estrictamente interior a la caja conjunta $\ell_\infty$ de semianchura $r_i$ cumple tanto $\|x_j - x_i\|_\infty < r_i$ como $\|y_j - y_i\|_\infty < r_i$, ambas franjas marginales contienen al menos $m - 1$ puntos ($n_x^{(i)}, n_y^{(i)} \ge m - 1$). Dado que $\psi$ es creciente:

<!--en:fbdc1711-->
::: {.slide title="Por qué KSG falla en dimensiones mayores"}

<!--en:faecdb0d-->
[La maldición de la dimensionalidad]{.kicker}

<!--en:c118d7e9-->
En $d$ copias independientes del par gaussiano con $\rho = 0.9$ (valor verdadero $I = 0.830\,d\text{ nats}$), KSG ($n = 2{,}000, m = 5$) es preciso para $d \le 2$, pero se estanca por debajo de $3\text{ nats}$ para $d \ge 8$, muy por debajo de su techo muestral de $6.09$ nats:

<!--en:12cab317-->
- **Fallo geométrico de la constancia local:** Capturar una fracción $m/n = 0.0025$ de muestras en $2d$ dimensiones exige una caja que abarque $(m/n)^{1/(2d)}$ de cada eje ($5\%$ en $d = 1$ y hasta $83\%$ en $d = 16$), lo que difumina la banda condicional de anchura $7\%$.

<!--en:356ffa82-->
::: {.slide title="El límite independiente de la distribución de McAllester-Stratos"}

<!--en:14a43fd0-->
[Demostración de colisiones en cuatro pasos]{.kicker}

<!--en:689079ad-->
- **Teorema (McAllester y Stratos, 2020):** Todo estimador independiente de la distribución $B(S_n)$ que cumpla $\Pr(B(S_n) \le I(X; Y)) \ge 0.95$ para todas las distribuciones está acotado por $\mathcal{O}(\log n)$ ($\approx 2\log n$).

<!--en:79f1042f-->
- **Demostración por colisiones de cumpleaños:** Sobre $M = n^2$ símbolos uniformes ($H = 2\log n$), las $n$ muestras son distintas con probabilidad $> 1/2$, lo que obliga a cualquier cota invariante a las etiquetas a devolver $\le 2\log n$ en *toda* muestra sin colisiones.

<!--en:5d05a658-->
::: {.slide title="Resolución del debate sobre la compresión en redes profundas"}

<!--en:020fa673-->
[Qué miden en realidad las activaciones agrupadas en intervalos]{.kicker}

<!--en:937cfdc7-->
En una red determinista, las activaciones agrupadas $Z_{\textrm{bin}} = f_{\textrm{bin}}(X)$ cumplen $H(Z_{\textrm{bin}} \mid X) = 0$, por lo que:

<!--en:15f5eaac-->
- **Saturación frente a información mutua real:** Al crecer los pesos, $\tanh(z)$ se satura cerca de $\pm 1$, lo que colapsa entradas en los dos intervalos extremos del histograma y reduce $H(Z_{\textrm{bin}})$, mientras que ReLU no se satura y la $I(X; Z)$ verdadera sin agrupar nunca desciende.

<!--en:01a363c9-->
::: {.slide title="Cotas inferiores variacionales: estimación como optimización"}

<!--en:6c9fd280-->
[Marco unificado de Poole et al.]{.kicker}

<!--en:71c5bb24-->
- **Barber-Agakov (BA):** Emplea un decodificador normalizado $q(x \mid y)$ para certificar $I(X; Y) \ge H(X) + \mathbb{E}[\log q(x \mid y)]$.

<!--en:50c3fec2-->
- **Donsker-Varadhan (DV / MINE) y NWJ:** Emplean un crítico escalar sin restricciones $T(x, y)$ ($T^* = \textrm{pmi} + c$), pero sufren $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:954b9516-->
- **InfoNCE (contrastiva):** Normaliza $e^{T(x,y)}$ entre $N$ candidatos del lote y obtiene una varianza baja a cambio de un techo suave de $\log N$.

<!--en:bd6925d3-->
::: {.slide title="La cota variacional con decodificador de Barber-Agakov"}

<!--en:b5b5ead6-->
[La reconstrucción certifica información]{.kicker}

<!--en:1285afb2-->
Sustituir la distribución a posteriori verdadera desconocida $p(x \mid y)$ en $I(X; Y) = H(X) - H(X \mid Y) = H(X) + \mathbb{E}[\log p(x \mid y)]$ por cualquier decodificador manejable $q(x \mid y)$ produce la **cota de Barber-Agakov** (2003):

<!--en:87f96f56-->
- **Holgura exacta:** Restar la cota de $I(X; Y)$ deja $\mathbb{E}_{y \sim P_Y}\big[D_{\textrm{KL}}(p(\cdot \mid y) \,\|\, q(\cdot \mid y))\big] \ge 0$, que se anula si y solo si $q(x \mid y) = p(x \mid y)$.

<!--en:8f9bf1c3-->
- **Penalización de un decodificador MSE de varianza fija:** En el par gaussiano de varianza unitaria ($h(X) = \tfrac12\log(2\pi e)$), un decodificador gaussiano de varianza fija $q(x \mid y) = \mathcal{N}(x; ay, 1)$ certifica $\tfrac12 - \tfrac12\mathbb{E}[(X - aY)^2] = \rho^2/2$ en $a^* = \rho$; captura solo $0.405$ de $0.830\text{ nats}$ en $\rho = 0.9$ y nunca supera $0.5\text{ nats}$ cuando $\rho \to 1$.

<!--en:79749cb0-->
::: {.slide title="La cota con crítico de Donsker-Varadhan (DV) y MINE"}

<!--en:d9005362-->
[Inclinación exponencial sin H(X)]{.kicker}

<!--en:081c4f12-->
Con la densidad inclinada $\tilde{q}(x) = q(x)e^{T(x)} / Z$ ($Z = \mathbb{E}_Q[e^T]$), la brecha de DV equivale a $D_{\textrm{KL}}(P \| \tilde{Q}) \ge 0$:

<!--en:6d44a99d-->
- **Especialización MINE:** Tomar $P = P_{X,Y}$ y $Q = P_X \otimes P_Y$ alcanza $I(X; Y)$ en $T^*(x, y) = \textrm{pmi}(x, y) + c$.

<!--en:a920a910-->
- **Linealización NWJ:** Aplicar $\log Z \le Z/e$ da $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ (insesgada en minilotes, ajustada en $T^* = 1 + \textrm{pmi}$).

<!--en:8019bfb7-->
::: {.slide title="La cota NWJ: estimaciones insesgadas por lote"}

<!--en:c65e3e4e-->
[Linealización del logaritmo]{.kicker}

<!--en:32e320ee-->
En Donsker-Varadhan, el logaritmo exterior de $-\log \mathbb{E}_Q[e^T]$ hace que las estimaciones por minilote $\overline{T} - \log \overline{e^T}$ estén **sesgadas al alza** (por la desigualdad de Jensen, $\mathbb{E}[\log \overline{e^T}] < \log \mathbb{E}[e^T]$). Aplicar la desigualdad de la tangente $\log Z \le Z/e$ (ajustada en $Z = e$) linealiza el segundo término en la **cota NWJ** (Nguyen, Wainwright y Jordan, 2010):

<!--en:6cec4214-->
- **Conexión con la dualidad $f$-GAN de §{sec_mdl-divergences-distances}:** Escribir $e^{-1}\mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ muestra que NWJ es exactamente la cota con crítico de Fenchel-Young $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ para $f(u) = u\log u$ ($f^*(t) = e^{t-1}$).

<!--en:94f2410a-->
- **Constante aditiva fijada:** A diferencia de DV, desplazar $T$ altera $\log Z - Z/e$; NWJ alcanza la igualdad $I(X; Y)$ únicamente en $T^*(x, y) = 1 + \textrm{pmi}(x, y)$ (donde $Z = \mathbb{E}_Q[e^{1+\textrm{pmi}}] = e$).

<!--en:9098c598-->
- **Insesgada pero de colas pesadas:** Como ningún $\log$ envuelve la esperanza, los promedios por minilote de NWJ son estrictamente insesgados, pero sufren la varianza explosiva $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I} - 1$.

<!--en:b9391a22-->
::: {.slide title="InfoNCE: recuperación contrastiva como cota de información mutua"}

<!--en:1f2858b1-->
[Clasificación softmax dentro del lote]{.kicker}

<!--en:d678f137-->
En lugar de promediar una exponencial sin normalizar $e^{T(x, y)}$, **InfoNCE** (van den Oord et al., 2018) normaliza $e^{T}$ *dentro* de una bolsa de $N$ candidatos: una pareja positiva $y_1 = y^+$ extraída de $p(y \mid x)$ y $N - 1$ negativos $y_{2:N}$ extraídos de forma i.i.d. de $P_Y$:

<!--en:1a3b8aba-->
- **Pérdida contrastiva de entropía cruzada:**
  $$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\!\left[\log\frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^N e^{T(x, y_j)}}\right]$$

<!--en:794ad171-->
- **Cota inferior de la información mutua:**
  $$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}} \le I(X; Y)$$

<!--en:af61d567-->
- La función softmax autonormalizada mantiene cada término del lote en $\log N$ como máximo (el cociente $\gamma$ pertenece a $(0, N]$).

<!--en:db2612d9-->
::: {.slide title="Demostración en tres pasos de la cota inferior InfoNCE"}

<!--en:a7e0578e-->
[Barber-Agakov sobre una bolsa de N candidatos]{.kicker}

<!--en:9fc3e11d-->
Para una bolsa $V = (Y_1, \ldots, Y_N)$ con $Y_1 = Y^+$ e $Y_{2:N} \sim P_Y^{\otimes(N-1)}$:

<!--en:c209660c-->
- **Por qué funciona:** Los negativos independientes no añaden información mutua ($I(X; V) = I(X; Y_1)$) y, por simetría de permutación de $p(v) = \prod_j p_Y(y_j)$, $q(v \mid x) = p(v)\frac{N e^{T(x,y_1)}}{\sum_j e^{T(x,y_j)}}$ integra a $1$.

<!--en:f0e73911-->
::: {.slide title="Por qué InfoNCE se curva suavemente bajo su techo ln N"}

<!--en:d921038d-->
[Análisis de la holgura con crítico exacto]{.kicker}

<!--en:143db7f7-->
InfoNCE se minimiza con cualquier crítico $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$. Sustituir $T = \textrm{pmi}$ en $\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}$ revela su holgura poblacional exacta:

<!--en:2d9cb14c-->
- **Aproximación del mínimo suave:** En el promedio del denominador, cada uno de los $N - 1$ negativos independientes tiene esperanza $\mathbb{E}[e^{\textrm{pmi}(x, y_j)}] = 1$, mientras que un par positivo típico aporta $\frac{1}{N}e^{\textrm{pmi}(x, y^+)} \approx \frac{e^I}{N}$:
  $$\hat{I}_{\textrm{NCE}} \approx I - \log\!\left(1 + \frac{e^I}{N}\right) = -\log\!\left(e^{-I} + \frac{1}{N}\right)$$

<!--en:fdc89362-->
- **Por qué InfoNCE se curva pronto:** Justo en $I = \log N$ (donde $e^I/N = 1$), el positivo y los $N-1$ negativos contribuyen por igual al denominador, por lo que $\hat{I}_{\textrm{NCE}} \approx \log N - \ln 2$ (a $0.69\text{ nats}$ por debajo del techo).

<!--en:aa01da40-->
::: {.slide title="Simulación del techo suave de InfoNCE según N"}

<!--en:4e179240-->
[Tamaños del lote N = 16, 128, 1024]{.kicker}

<!--en:e3975872-->
Al variar el valor verdadero $I(X; Y) \in [0.25, 7]$ con el crítico exacto $T^* = \textrm{pmi}$ para $N \in \{16, 128, 1024\}$, se confirma que cada curva sigue el mínimo suave $-\log(e^{-I} + 1/N)$ con una diferencia menor de $0.1\text{ nat}$:

<!--en:a2e2ab40-->
::: {.slide title="Lotes desabastecidos frente a lotes con acierto en DV y NWJ"}

<!--en:2e4ca39f-->
[Por qué los críticos sin normalizar se disparan por encima de ln N]{.kicker}

<!--en:183fb29f-->
- **Lotería de pares raros bajo $P_X \otimes P_Y$:** Un par verosímil ($\textrm{pmi} \approx I$, peso $e^I$) aparece por azar con probabilidad $\sim e^{-I}$, por lo que un lote de $N$ negativos registra $N e^{-I}$ aciertos en promedio.

<!--en:44682e3d-->
- **Lotes desabastecidos frente a lotes con acierto ($I > \log N \implies N e^{-I} < 1$):** La mayoría de los lotes queda *desabastecida* ($\overline{e^{\textrm{pmi}}} \ll 1$), lo que hace que DV y NWJ sobreestimen $I$ enormemente, mientras que los escasos lotes *con acierto* se disparan con desviación estándar $\sqrt{(e^{2I}-1)/N}$.

<!--en:ac57db4d-->
::: {.slide title="Comparación de DV, NWJ e InfoNCE con críticos exactos"}

<!--en:acdaadf7-->
[Experimento de cuartiles con 200 lotes]{.kicker}

<!--en:fb8067ed-->
Al evaluar $200$ lotes de tamaño $N = 128$ con críticos exactos, DV y NWJ se desestabilizan a partir de $I > 3$, mientras que InfoNCE mantiene un rango intercuartílico inferior a $0.1\text{ nat}$:

<!--en:eef09ce0-->
::: {.slide title="Comparación de DV, NWJ e InfoNCE con críticos exactos (cont.)"}

<!--en:acdaadf7-2-->
[Experimento de cuartiles con 200 lotes]{.kicker}

<!--en:d4e3693a-->
Medianas y rangos intercuartílicos detrás de la gráfica; las dos últimas columnas indican la proporción de lotes cuyos pares desemparejados tienen media $e^{\textrm{pmi}} < 0.1$, y la proporción que contiene un par desemparejado con $e^{\textrm{pmi}} \ge N$:

<!--en:1b9f5953-->
::: {.slide title="Entrenamiento de un crítico contrastivo de doble codificador"}

<!--en:1fab1f24-->
[Arquitectura separable de producto interno]{.kicker}

<!--en:cdae6b2b-->
En la práctica se desconoce $\textrm{pmi}(x, y)$. Sistemas como SimCLR y CLIP entrenan un **crítico separable de doble codificador** $T(x, y) = g(x)^\top h(y)$ con embeddings $g, h : \mathcal{X} \to \mathbb{R}^d$ y calculan las $N \times N$ puntuaciones del lote mediante un único producto matricial ($2N$ pasadas por el codificador en lugar de $N^2$):

<!--en:2dee848c-->
::: {.slide title="Entrenamiento de un crítico contrastivo de doble codificador (cont.)"}

<!--en:1fab1f24-2-->
[Arquitectura separable de producto interno]{.kicker}

<!--en:aa1701de-->
::: {.slide title="Entrenamiento del crítico de doble codificador con InfoNCE"}

<!--en:1fab1f24-3-->
[Arquitectura separable de producto interno]{.kicker}

<!--en:7093700e-->
::: {.slide title="Separación entre el error del crítico y la holgura de la cota"}

<!--en:2fd8f035-->
[Crítico aprendido frente a exacto según el tamaño del lote]{.kicker}

<!--en:25e9cd56-->
Evaluar el crítico de doble codificador entrenado junto con el crítico exacto $\textrm{pmi}$ en lotes reservados con $\rho = 0.99$ ($I = 1.96\text{ nats}$) separa el error de aproximación de la red de la holgura de la cota:

<!--en:3be28ea1-->
- **Holgura de la cota frente a techo de temperatura:** El crítico aprendido coincide con el exacto con una diferencia inferior a $0.02\text{ nats}$ para cada $N$, lo que demuestra que la lectura de $\approx 1.4\text{ nat}$ en $N = 8$ ($\ln 8 = 2.08 > 1.96$) es pura holgura del mínimo suave. Además, con similitud coseno $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau \in [-1/\tau, 1/\tau]$, la diferencia entre puntuaciones es como máximo $2/\tau$, lo que impone un segundo techo $\hat{I}_{\textrm{NCE}} < 2/\tau$.

<!--en:70827540-->
::: {.slide title="Criterios prácticos para estimar y aprender la información mutua"}

<!--en:d0ed0cf6-->
[Cuándo contar y cuándo acotar]{.kicker}

<!--en:71d4d3a1-->
¿Cómo elegir e interpretar un estimador de información mutua en investigación e ingeniería?

<!--en:f3a9c78a-->
- **Baja dimensión ($d \le 2$) y dependencia moderada ($I \lesssim 4\text{ nats}$):** Usar **vecinos más cercanos KSG** (o histogramas de rangos en 1D) para una medición no paramétrica directa y sin ajuste de hiperparámetros con error de $\sim 0.1\text{ nat}$.

<!--en:cd60349d-->
- **Representaciones de alta dimensión ($d \gg 2$):** La estimación directa resulta imposible por la barrera $\mathcal{O}(\log n)$ de McAllester-Stratos y el crecimiento exponencial de las cajas. Usar **InfoNCE** con grandes conjuntos de negativos $N$ e interpretar $\log N - \mathcal{L}_{\textrm{NCE}}$ estrictamente como una cota inferior certificada.

<!--en:254624b7-->
- **Evitar críticos exponenciales sin normalizar (DV / NWJ) cuando $I \gtrsim \log N - 2$:** Su aparente capacidad para devolver valores superiores a $\log N$ en minilotes es un artefacto del sesgo al alza de los lotes desabastecidos y de una desviación estándar $\mathcal{O}(e^I/\sqrt{N})$.

<!--en:e33d50bc-->
- **Más información mutua no implica siempre una mejor representación (Tschannen et al., 2020):** La exactitud de la sonda lineal en tareas posteriores depende en gran medida de los sesgos inductivos del codificador y de la temperatura $\tau$ del crítico, y a menudo alcanza su máximo con cotas de información mutua más holgadas.

<!--en:1b461429-->
::: {.slide title="Repaso de conceptos: KSG, temperatura y holgura de la cota"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:75b69e39-->
Preguntas sobre estimación de la información mutua y cotas contrastivas:

<!--en:27ccffbc-->
1. **KSG en copias deterministas:** Se ejecuta KSG con $m = 5$ vecinos sobre $n = 2{,}000$ muestras de un par continuo donde $Y = X \sim \mathcal{N}(0, 1)$ ($I(X; Y) = \infty$ real). ¿Qué valor numérico devuelve KSG y por qué?

<!--en:cbcd1e13-->
2. **Techo de temperatura de coseno:** En SimCLR con tamaño del lote $N = 256$ y crítico de coseno $T(x, y) = \mathrm{sim}(z_x, z_y)/\tau$ donde $\mathrm{sim} \in [-1, 1]$, ¿cuál es el máximo $\hat{I}_{\textrm{NCE}}$ posible con un crítico sin restricciones frente a una temperatura $\tau = 0.5$?

<!--en:929db1fa-->
3. **Diagnóstico de un déficit contrastivo:** En un conjunto de datos donde el valor verdadero es $I(X; Y) = 1.96\text{ nats}$, un crítico InfoNCE entrenado con $N = 8$ ($\ln 8 = 2.08\text{ nats}$) devuelve $\hat{I}_{\textrm{NCE}} = 1.40\text{ nats}$. ¿Por qué queda $0.56\text{ nats}$ por debajo aunque $\ln 8 > 1.96$?

<!--en:bcce5d29-->
::: {.slide title="Repaso de conceptos: KSG, temperatura y holgura de la cota (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:87a3618e-->
1. **Techo de KSG:** Cuando $Y = X$, la distancia conjunta de Chebyshev coincide con la distancia marginal, por lo que cada franja marginal contiene solo los $m - 1 = 4$ puntos dentro de la caja, y se obtiene $\psi(2000) - \psi(5) = 6.09\text{ nats} \approx \ln(400)$.

<!--en:b6c0abeb-->
2. **Techo de temperatura frente a tamaño del lote:** Un crítico sin restricciones queda acotado por $\ln 256 = 5.55\text{ nats}$. Con $\mathrm{sim} \in [-1, 1]$ y $\tau = 0.5$, las puntuaciones difieren a lo sumo en $2/\tau = 4$, así que $\mathcal{L}_{\textrm{NCE}} \ge \ln(1 + 255 e^{-4}) = 1.74$ y $\hat{I}_{\textrm{NCE}} \le 5.55 - 1.74 = 3.81 < 2/\tau = 4\text{ nats}$ (la temperatura limita antes que el tamaño del lote).

<!--en:0c20f6ff-->
3. **Holgura del mínimo suave:** Incluso con el crítico exacto $T^* = \textrm{pmi}$, el positivo aparece en su propio denominador junto a $N-1$ negativos con media $1$, lo que da $-\ln(e^{-1.96} + 1/8) = 1.33\text{ nats}$: el déficit es holgura intrínseca de la cota, no un fallo del crítico.

<!--en:a6666aae-->
::: {.slide title="Resumen: estimadores y cotas de la información mutua"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:309ab664-->
| Estimador / Cota | Fórmula matemática | Techo / Escala de varianza | Mejor régimen y limitación principal |

<!--en:5b7ce624-->
| **Histograma / Rangos** | $\sum_{i,j} \hat{p}_{ij}\log\frac{\hat{p}_{ij}}{\hat{p}_i\hat{p}_j}$ en cuadrícula de $b \times b$ | $\le \log b$; $b^{2d}$ celdas en $\mathbb{R}^{2d}$ | Los histogramas de rangos 1D son invariantes a coordenadas; fallan para $d > 2$ |

<!--en:cb0a793c-->
| **Vecinos KSG** | $\psi(m) + \psi(n) - \overline{\psi(n_x+1) + \psi(n_y+1)}$ | $\le \psi(n) - \psi(m) \approx \log(n/m)$ | Referencia estándar para $d \le 2$; las cajas abarcan $(m/n)^{1/(2d)}$ y fallan para $d$ grande |

<!--en:57adffc5-->
| **McAllester-Stratos** | Cualquier cota inferior al 95 % independiente de la distribución $B(S_n)$ | $B(S_n) \le \mathcal{O}(\log n)$ ($\approx 2\log n$) | Demuestra que certificar $I$ grande es imposible sin supuestos sobre el modelo |

<!--en:b34f0b35-->
| **Barber-Agakov** | $H(X) + \mathbb{E}_{P_{X,Y}}[\log q(x \mid y)]$ | Holgura $\mathbb{E}_y[D_{\textrm{KL}}(p(\cdot\mid y) \| q(\cdot\mid y))]$ | Certifica $I \ge \log k - L$ en clasificadores; requiere conocer $H(X)$ |

<!--en:7ca6d38b-->
| **DV (MINE) y NWJ** | $\mathbb{E}_P[T] - \log \mathbb{E}_Q[e^T]$; $\mathbb{E}_P[T] - e^{-1}\mathbb{E}_Q[e^T]$ | Sin techo, pero $\textrm{Var}_Q(e^{\textrm{pmi}}) = e^{2I}-1$ | Los minilotes desabastecidos sobreestiman enormemente cuando $I \gtrsim \log N$ |

<!--en:13837ea8-->
| **InfoNCE** | $\log N + \mathbb{E}\big[\log\frac{e^{T(x,y^+)}}{\sum_{j=1}^N e^{T(x,y_j)}}\big]$ | $\le \min(\log N, 2/\tau)$; $\approx -\log(e^{-I}+1/N)$ | Base de baja varianza de SimCLR/CLIP; se satura suavemente en $\log N$ |
