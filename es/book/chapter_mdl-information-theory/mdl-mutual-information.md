<!--en:101c63b8-->
# Información mutua

<!--en:e42daee2-->
En las secciones anteriores comparamos dos distribuciones sobre una misma
variable, como una distribución de datos y un modelo. En aprendizaje profundo,
sin embargo, muchas preguntas conciernen a un par de variables: una imagen y su
pie de foto, dos recortes de la misma fotografía o una oración y su traducción.
¿Cuánto nos dice una variable sobre la otra?

<!--en:0443e33a-->
La medida estándar de dependencia, el coeficiente de correlación, solo detecta
relaciones lineales. Consideremos $X\sim\mathcal N(0,1)$ y sea
$Y=X^2+0.3\,\epsilon$, donde $\epsilon\sim\mathcal N(0,1)$ es ruido
independiente. Como $X^3$ es simétrico en torno a cero,
$\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$, por lo que la correlación entre $X$ y $Y$
es nula. Sin embargo, $X$ determina casi por completo a $Y$: una vez conocido
$X$, $Y$ solo varía debido a un ruido de desviación estándar $0.3$, mientras que
por sí solo $Y$ se extiende aproximadamente de $0$ a $9$. La magnitud que
definimos en esta sección capta esta dependencia sin dificultad; de hecho,
atribuye a este par más información compartida que a una gaussiana bivariada con
correlación $0.9$.

<!--en:c98899c8-->
Buscamos una medida que sea igual a cero si y solo si las dos variables son
independientes, que crezca al fortalecerse su dependencia y que permanezca
inalterada al reexpresar cualquiera de las variables en otras coordenadas. Ya
disponemos de la herramienta exacta para construirla: la divergencia KL
$D_{\textrm{KL}}(P\|Q)$ de la :numref:`sec_mdl-information_theory`, que por la
desigualdad de Gibbs es siempre no negativa y se anula solo cuando $P=Q$. Si
tomamos $P$ como la distribución conjunta verdadera del par y $Q$ como la
distribución producto que seguiría el par si sus componentes fueran
independientes, obtenemos la *información mutua* $I(X;Y)$.

<!--en:3d10eb95-->
Definir la información mutua es sencillo; su verdadero valor reside en sus
consecuencias. Estableceremos tres resultados fundamentales. Primero, procesar
una variable no puede aumentar su información mutua con ninguna otra, de modo
que ninguna capa de una red neuronal contiene más información sobre la entrada
que la capa anterior. Segundo, un clasificador no puede alcanzar una tasa de
error dada a menos que su entrada contenga una cantidad mínima de información
sobre la etiqueta. Tercero, la pérdida de prueba de cualquier modelo
probabilístico certifica directamente una cota inferior sobre esa información.
Después abordaremos las dos preguntas fundacionales de Shannon (cuánta
información puede transmitir un canal ruidoso y cuán poca debe conservar un
compresor con pérdida) y una tercera pregunta nacida de la compresión: ¿qué debe
conservar una representación aprendida? A lo largo de esta sección suponemos que
las distribuciones subyacentes son conocidas; estimar la información mutua solo
a partir de muestras es un problema más difícil que trataremos en la
:numref:`sec_mdl-mi-estimation`.

<!--en:b2cdb548-->
Como antes, trabajamos en nats, donde $1$ bit $=\ln 2\approx0.693$ nats. Todos
los logaritmos son naturales; escribimos $\log$ en fórmulas generales y $\ln$ al
evaluar valores numéricos. Denotamos la entropía binaria por
$H_b(p)=-p\log p-(1-p)\log(1-p)$.

<!--en:fe0861fb-->
## Medidas de dependencia

<!--en:5668d440-->
Para concretar cada definición, la evaluamos primero en una misma tabla de
probabilidades de $2 \times 2$, que reaparecerá como ejemplo a lo largo de la
sección.

<!--en:5c4e12c1-->
### Entropía conjunta y entropía condicional

<!--en:eeb1e15c-->
Sea $X$ un bit equiprobable y sea $Y$ una copia de $X$ que se invierte con
probabilidad $\delta=0.1$. Podemos interpretar $X$ como un bit enviado por una
línea ruidosa y $Y$ como el bit recibido, o bien $Y$ como una etiqueta binaria y
$X$ como una característica ruidosa que coincide con ella el $90\%$ de las
veces. Como la tabla es simétrica, nada de lo que sigue depende de la
interpretación elegida. Con las filas indexadas por $x\in\{0,1\}$ y las columnas
por $y\in\{0,1\}$, la distribución conjunta es

<!--en:984850c3-->
y al sumar filas y columnas se obtienen las marginales
$p_X=p_Y=(\tfrac12,\tfrac12)$. Llamamos a este par el *bit invertido*. En toda
la sección, los subíndices nombran las variables de una distribución y los
omitimos cuando los argumentos ya la dejan clara, como en la condicional
$p(y\mid x)$.

<!--en:09415ac1-->
Además de las entropías individuales $H(X)$ y $H(Y)$, un par de variables
aleatorias tiene dos entropías naturales, ambas presentadas en la
:numref:`subsec_mdl-joint-conditional-entropy`. La *entropía conjunta* es la
entropía del par visto como una sola variable aleatoria (en este caso, con
cuatro resultados posibles):

<!--en:a08f5161-->
Para esta tabla, $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nats. Este valor
es mayor que los $0.693$ nats de un solo bit equiprobable, pero menor que los
$1.386$ nats de dos bits equiprobables independientes.

<!--en:b22fd943-->
La *entropía condicional* mide la sorpresa que queda en $Y$ una vez conocido
$X$. Es la entropía media de las filas condicionales
$p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$:

<!--en:6e1c3fb8-->
Para el bit invertido, las dos filas son $(0.9,0.1)$ y $(0.1,0.9)$, cada una con
entropía $H_b(0.1)=0.325$ nats, por lo que $H(Y\mid X)=0.325$ nats. Incluso
después de observar $X$, $Y$ conserva todavía $0.325$ de sus $0.693$ nats
originales de sorpresa.

<!--en:cd05760f-->
Observemos que los tres números satisfacen $1.018=0.693+0.325$. Esta es la regla
de la cadena $H(X,Y)=H(X)+H(Y\mid X)$ de la
:numref:`subsec_mdl-joint-conditional-entropy`: la sorpresa del par es igual a
la sorpresa de $X$ más la sorpresa adicional de $Y$ una vez conocido $X$.

<!--en:7dc55780-->
### Información mutua

<!--en:6b7f5b0a-->
La entropía condicional recoge la parte de la sorpresa de $Y$ que $X$ no puede
explicar. Ahora nos interesa la parte que comparten ambas variables. Si $X$ y $Y$
fueran independientes, su distribución conjunta sería el producto de sus
marginales, $P_X \otimes P_Y$, que asigna $p_X(x)\,p_Y(y)$ a cada celda. La
*información mutua* es la divergencia KL desde la distribución conjunta real
hasta ese producto independiente:

<!--en:e68b25e0-->
Para el bit invertido, el producto de las marginales coloca $0.25$ en cada
celda. El cociente entre la probabilidad conjunta y el producto independiente es
entonces $0.45/0.25=1.8$ en la diagonal, donde $X$ y $Y$ coinciden, y
$0.05/0.25=0.2$ fuera de la diagonal, donde discrepan. Al promediar los
logaritmos de estos cocientes bajo la distribución conjunta se obtiene

<!--en:245c58e4-->
Las coincidencias ocurren $1.8$ veces más a menudo de lo que predice la
independencia, y las discrepancias, una quinta parte de las veces; la
información mutua es el logaritmo esperado de este factor. Como una divergencia
KL también mide la longitud del código adicional que supone usar un modelo
incorrecto (:numref:`sec_mdl-coding-compression`), $I(X;Y)$ es el número de nats
por par que desperdicia un código que trata $X$ y $Y$ como independientes. Esta
misma penalización aparece en la :numref:`sec_diffusion-discrete`, cuando una
red predice dos tokens enmascarados de forma independiente.

<!--en:98c5546c-->
También podemos leer la :eqref:`eq_mdl-mut_ent_def` fila por fila de la tabla.
Al dividir el numerador y el denominador por $p_X(x)$, el cociente se convierte
en $p(y\mid x)/p_Y(y)$, lo que reescribe la esperanza sobre pares como un
promedio sobre $x$ de la divergencia KL entre la distribución condicional y la
distribución marginal de $Y$:

<!--en:e9d68ba3-->
Expresada así, la información mutua mide cuánto se desplaza en promedio la
distribución de $Y$ respecto a su marginal al observar $x$. Para el bit invertido, cada
fila condicional, $(0.9,0.1)$ o $(0.1,0.9)$, dista $0.9\ln1.8+0.1\ln0.2=0.368$
nats de la marginal $(0.5,0.5)$. Esta perspectiva asimétrica resulta
especialmente natural cuando las dos variables desempeñan papeles distintos,
como una entrada y la salida de un codificador ruidoso, y volveremos sobre ella
en la :numref:`sec_mdl-information-bottleneck`.

<!--en:48512817-->
**Proposición (propiedades de la información mutua).** *Para cualquier par
$(X,Y)$, $I(X;Y)=I(Y;X)\ge0$, con igualdad si y solo si $X$ y $Y$ son
independientes. Cuando las entropías involucradas son finitas,*

<!--en:b650beb7-->
**Demostración.** Intercambiar $X$ y $Y$ deja inalterado el cociente de la
:eqref:`eq_mdl-mut_ent_def`, lo que demuestra la simetría. La no negatividad y
la condición de igualdad se siguen inmediatamente de aplicar la desigualdad de
Gibbs a $P_{X,Y}$ y $P_X \otimes P_Y$: la divergencia KL es no negativa y se
anula si y solo si $p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ en todo punto, que es la
definición de independencia. Para obtener las identidades de entropía,
descomponemos el logaritmo del cociente en tres términos y tomamos esperanzas:

<!--en:cebdd00f-->
Al sustituir la regla de la cadena en sus dos órdenes,
$H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$, se obtienen las dos formas
restantes. $\blacksquare$

<!--en:40bc1030-->
Así, $X$ dice exactamente tanto sobre $Y$ como $Y$ sobre $X$. La última
identidad interpreta la información mutua como una reducción de la
incertidumbre: observar $X$ reduce la sorpresa de $Y$ de $H(Y)$ a $H(Y\mid X)$
(en el bit invertido, de $0.693$ a $0.325$ nats). La no negatividad también
implica la cota de subaditividad $H(X,Y)\le H(X)+H(Y)$, con igualdad solo en
caso de independencia: un par nunca contiene más sorpresa que sus componentes
por separado. La :numref:`fig_mdl-mi-overlap` ilustra visualmente estas
relaciones; cada identidad de la proposición corresponde a una manera distinta
de leer el área de solapamiento.

<!--en:23273e6a-->
![La información mutua $I(X;Y)$ como el solapamiento de las entropías $H(X)$ y $H(Y)$: las medias lunas representan las entropías condicionales $H(X\mid Y)$ y $H(Y\mid X)$, la unión es la entropía conjunta $H(X,Y)$ y las tres expresiones equivalentes de $I(X;Y)$ se obtienen al leer las áreas.](../img/mdl-it-mi-overlap.svg)

<!--en:59ef5d84-->
La función `mutual_information` siguiente implementa la forma de divergencia
para cualquier tabla conjunta discreta, y la reutilizaremos a lo largo de la
sección. La celda también comprueba la identidad $I(X;Y) = H(Y) - H(Y\mid X)$
promediando las entropías de las filas.

<!--en:28d26b1e-->
Ambas expresiones devuelven $0.3681$ nats, es decir, $0.531$ bits: una copia que
se invierte una de cada diez veces aún transmite algo más de medio bit sobre el
original.

<!--en:1e69c8a0-->
### El par gaussiano

<!--en:5e9063de-->
Hasta ahora hemos trabajado con tablas discretas, mientras que la mayoría de las
variables en aprendizaje profundo (activaciones, gradientes y embeddings) son
continuas. Hay un caso continuo que se puede calcular por completo a mano: la
gaussiana bivariada. Servirá como nuestro segundo ejemplo a lo largo de la
sección y constituirá la base tanto de la curva de tasa-distorsión como del
cuello de botella de información (information bottleneck) más
adelante. Para densidades continuas, las entropías discretas se sustituyen por
las entropías diferenciales $h$ de la :numref:`subsec_mdl-differential-entropy`,
que pueden ser negativas y dependen de las unidades de medida. La definición KL
de la información mutua no sufre ninguno de estos dos inconvenientes. Como el
álgebra de la regla de la cadena nunca dependió de la naturaleza discreta, se
cumple $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ siempre que estas magnitudes
sean finitas, donde $h(Y\mid X)$ denota la entropía diferencial de la densidad
condicional $p(y\mid x)$, promediada sobre $x$.

<!--en:e8e3b1c9-->
**Proposición (información mutua gaussiana).** *Si $(X, Y)$ sigue una
distribución gaussiana bivariada con varianzas $\sigma_X^2,\sigma_Y^2>0$ y
coeficiente de correlación $\rho$, con $\rho^2<1$, entonces*

<!--en:66c57ba9-->
**Demostración.** Usamos $I(X;Y)=h(Y)-h(Y\mid X)$. Una variable gaussiana con
varianza $\sigma^2$ tiene entropía diferencial $\tfrac12\log(2\pi e\sigma^2)$
(:numref:`subsec_mdl-gaussian-max-entropy`), por lo que
$h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$. Condicionada a $X=x$, $Y$ sigue siendo
gaussiana con varianza $\sigma_Y^2(1-\rho^2)$, independientemente de $x$. Esta
es la varianza del residuo que queda al restar la mejor predicción lineal de $Y$
a partir de $X$, y para una gaussiana bivariada ese residuo es independiente de
$X$ (:numref:`subsec_mdl-mvn-conditioning`). Por tanto,
$h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$, y al restar se
obtiene $-\tfrac12\log(1-\rho^2)$. $\blacksquare$

<!--en:dcab4b28-->
El resultado depende únicamente de $1-\rho^2$, la fracción de la varianza de $Y$
que $X$ deja sin explicar. Observemos que las unidades de $Y$ se han cancelado:
este es un primer indicio de la invariancia frente a cambios de coordenadas que
demostraremos en la :numref:`sec_mdl-mi-nonlinear-correlation`.

<!--en:0c118726-->
Cuando $\rho = 0$, las variables son independientes y $I(X;Y) = 0$. Cuando
$\rho \to \pm 1$, la densidad conjunta colapsa sobre una recta y
$I(X;Y) \to \infty$. Entre ambos extremos, $\rho = 0.5$ da $0.144$ nats,
$\rho = 0.9$ da $0.830$ nats y $\rho = 0.99$ da $1.959$ nats. La gaussiana
bivariada con marginales normales estándar y $\rho=0.9$ reaparecerá a lo largo
de esta sección; nos referiremos a ella como el *par gaussiano con $\rho=0.9$*.

<!--en:4b21b2dd-->
Como muestra el límite $\rho \to \pm 1$, la información mutua puede ser
infinita. Este fenómeno reaparecerá dos veces más adelante: en las capas
deterministas de una red neuronal y en el codificador del cuello de botella de
información. Si $Y=X$ para una variable aleatoria continua $X$, conocer $X$ fija
$Y$ con infinitas cifras decimales, y lo mismo ocurre siempre que $Y$ es una
función determinista de $X$ que no toma ningún valor concreto con probabilidad
positiva. En cambio, la información mutua infinita es imposible cuando $Y$ es
discreta con entropía finita: entonces $I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ sea cual
sea $X$, donde $H(Y\mid X)$ promedia la entropía de $p(\cdot\mid x)$ sobre $x$.
Por ejemplo, para una variable normal estándar $X$, el signo de $X$ aporta
exactamente $\ln 2$ nats. Este mismo techo acota la divergencia de
Jensen-Shannon de la :numref:`sec_basic_gan` en $\ln 2$: como se demostró allí,
equivale a la información mutua entre una muestra y la etiqueta binaria que
identifica su procedencia.

<!--en:b4dc2f6a-->
### Información mutua puntual

<!--en:5f9e5e7b-->
La información mutua promedia sobre todos los pares de resultados, lo que oculta
qué pares concretos impulsan la dependencia. A menudo nos interesa un único par:
¿ver la palabra *new* hace que la siguiente palabra, *york*, sea mucho más
probable de lo esperado por azar? El sumando dentro de la
:eqref:`eq_mdl-mut_ent_def` responde directamente a esta pregunta. Se trata de la
*información mutua puntual*,

<!--en:197f55d6-->
que compara con qué frecuencia aparece el par concreto $(x, y)$ frente a la
frecuencia con que aparecería si $X$ y $Y$ fueran independientes. Una pmi
positiva indica que ambos resultados se atraen (coocurren más a menudo de lo que
predice el azar), una pmi negativa indica que se repelen, y
$I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ es su atracción
media. Para el bit invertido, la pmi es $\ln1.8=+0.588$ en las dos celdas donde
coinciden y $\ln0.2=-1.609$ en las dos donde discrepan, exactamente los
logaritmos que promediamos antes.

<!--en:cf3a3aaf-->
La información mutua puntual es una herramienta clásica en el procesamiento del
lenguaje natural :cite:`Church.Hanks.1990`, donde separa las *colocaciones*
(pares de palabras que forman expresiones habituales) de las palabras que
coocurren solo porque ambas son frecuentes. Supongamos que contamos pares de
palabras consecutivas (bigramas) en un pequeño corpus y registramos cuántas
veces cada una de las palabras *new*, *machine* y *the* va seguida de *york*,
*learning* o *day*:

<!--en:79e8a1bc-->
| recuento | york | learning | day |

<!--en:800fba53-->
| **new** | 38 | 3 | 9 |

<!--en:b25b4118-->
| **machine** | 1 | 46 | 3 |

<!--en:cc61eb68-->
| **the** | 11 | 21 | 168 |

<!--en:6333785b-->
Los recuentos brutos resultan engañosos aquí. «The day» es, con diferencia, el
par más frecuente ($168$ apariciones frente a $38$ de «new york») solo porque
tanto *the* como *day* son palabras muy frecuentes. El código siguiente divide
cada frecuencia conjunta por el producto de sus dos frecuencias marginales,
imprime la pmi resultante para cuatro pares y muestra la información mutua de la
tabla completa.

<!--en:caa3d330-->
Una vez que corregimos por las marginales, las verdaderas colocaciones pasan a
encabezar la lista: «new york» alcanza $1.52$ nats y «machine learning» llega a
$1.37$, mientras que el par frecuente «the day» solo alcanza $0.34$. Por su
parte, «the york» es negativo, con $-1.11$ nats, ya que aparece unas tres veces
menos de lo que predeciría la independencia. La información mutua de la tabla,
$0.41$ nats, resume con qué fuerza restringe en promedio la primera palabra a la
segunda. Esta misma corrección marginal reaparece en los embeddings de palabras
aprendidos ([:numref:`sec_word2vec`]{.content-hidden when-profile="staging"}[:numref:`sec_lm_word_embeddings`]{.content-visible when-profile="staging"}): al entrenar un modelo skip-gram
para distinguir los pares observados de palabras vecinas frente a $K$ pares aleatorios,
factorizamos implícitamente la matriz de informaciones mutuas puntuales
desplazadas, $\textrm{pmi}(x,y)-\log K$ :cite:`Levy.Goldberg.2014`, como se
deduce en el ejercicio :exref:`ex_mdl-mutual-information-negative-sampling-pmi`
de la :numref:`sec_mdl-mi-estimation`.

<!--en:84bb4f3c-->
### Información mutua y correlación

<!--en:0e5d3d2c-->
El coeficiente de correlación $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$
de la :numref:`sec_mdl-joint-distributions` solo detecta dependencia lineal: que
$\rho(X,Y)=0$ no implica independencia. La información mutua, en cambio, se
anula si y solo si las variables son independientes. Volver al ejemplo inicial
hace concreta esta diferencia.

<!--en:a3b51e4e-->
Sean $X \sim \mathcal{N}(0, 1)$ y $Y = X^2 + 0.3\,\epsilon$ con ruido
independiente $\epsilon \sim \mathcal{N}(0,1)$, un par cuya correlación es
$\rho=0$. Escribir $I(X;Y)=h(Y)-h(Y\mid X)$ permite evaluar la información mutua
mediante integrales unidimensionales. Condicionada a $X=x$, la única
aleatoriedad que queda en $Y$ es el ruido aditivo, y desplazar una distribución
en la constante conocida $x^2$ no altera la entropía diferencial, de modo que
$h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nats. Antes de
calcular $h(Y)$ numéricamente, podemos acotarla de forma analítica: $Y$ tiene
varianza $\textrm{Var}(X^2)+0.09=2.09$, y entre todas las densidades con una
varianza dada, la gaussiana maximiza la entropía diferencial
(:numref:`subsec_mdl-gaussian-max-entropy`), lo que da
$h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nats y, por tanto,
$I(X;Y)\le1.79-0.215=1.57$ nats. Como la densidad marginal de $Y$ es una mezcla
continua sobre $x$, $p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$,
sin forma cerrada, la integramos numéricamente para obtener $h(Y)$.

<!--en:52ac87e2-->
El par comparte $1.141$ nats. Este valor queda muy por debajo de la cota
superior gaussiana de $1.57$ nats porque la densidad de $Y$ (concentrada cerca
de cero y con una cola derecha larga) dista mucho de ser gaussiana. Al mismo
tiempo, supera los $0.830$ nats del par gaussiano con $\rho=0.9$, aunque su
correlación lineal sea cero. La :numref:`fig_mdl-mi-corr-vs-mi` compara los tres
casos lado a lado.

<!--en:a69280fc-->
![Comparación de tres pares según su correlación y su información mutua. (a) Un par gaussiano con correlación $0.9$. (b) $Y=X^2+0.3\epsilon$, cuya correlación se anula por simetría aunque $X$ determina casi por completo a $Y$; obsérvese la escala vertical distinta en (b). (c) Un par independiente. La correlación no distingue (b) de (c), mientras que la información mutua sitúa (b) por encima de (a).](../img/mdl-it-mi-corr-vs-mi.svg)

<!--en:190ed4d7-->
La correlación y la información mutua difieren en un segundo aspecto
fundamental: su comportamiento ante cambios de coordenadas. Medir la temperatura
en grados Fahrenheit en lugar de Celsius, o registrar un precio en escala
logarítmica, no cambia en nada la información que aporta esa variable sobre
cualquier otra, por lo que una medida bien fundada de dependencia debe
permanecer invariante.

<!--en:c93a9b4c-->
**Proposición (invariancia por reparametrización).** *Sean $\phi$ y $\psi$
aplicaciones invertibles de los valores de $X$ y de $Y$. Entonces
$I(\phi(X);\psi(Y))=I(X;Y)$.*

<!--en:23df772b-->
**Demostración.** Para variables discretas, las aplicaciones invertibles solo
reetiquetan los resultados: la distribución conjunta de $(\phi(X), \psi(Y))$
asigna las mismas probabilidades que la de $(X, Y)$ a los resultados
reetiquetados, lo que deja inalterada la suma de la :eqref:`eq_mdl-mut_ent_def`.
Para variables continuas, demostramos aquí el caso suave para mostrar el
mecanismo; la :numref:`subsec_mdl-dpi` elimina el supuesto de suavidad.
Supongamos que $\phi$ y $\psi$ son continuamente diferenciables con inversas
continuamente diferenciables, y cambiemos de variables mediante
$(x, y) \mapsto (\phi(x), \psi(y))$. La densidad conjunta del par transformado
en $(\phi(x),\psi(y))$ es
$p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, mientras que las dos
densidades marginales incorporan los factores $|\det D\phi(x)|^{-1}$ y
$|\det D\psi(y)|^{-1}$. Esos factores jacobianos se cancelan en la razón de
densidades, de modo que el integrando de la :eqref:`eq_mdl-mut_ent_def` toma el
mismo valor en los puntos correspondientes y su esperanza no cambia. Un conjunto
de puntos excepcionales de probabilidad cero, como el origen para $x\mapsto x^3$,
no afecta a la integral. $\blacksquare$

<!--en:94da0b0b-->
La entropía diferencial carece de esta invariancia porque su factor jacobiano no
tiene con qué cancelarse, razón por la cual $h$ depende de las unidades. La
correlación solo se conserva bajo transformaciones afines (salvo el signo). Al
aplicar la transformación invertible $x\mapsto x^3$ a la primera coordenada del par
gaussiano con $\rho=0.9$, por ejemplo, la información mutua permanece fija en
$0.830$ nats, mientras que la correlación cae de $0.9$ a
$3\rho/\sqrt{15}=0.697$ (ya que $\mathbb{E}[X^3Y]=3\rho$ y
$\textrm{Var}(X^3)=15$ para una normal estándar $X$). La información mutua
pregunta si dos variables aportan información la una sobre la otra en *cualquier*
sistema de coordenadas, no si se alinean sobre una recta.

<!--en:49768418-->
## Procesamiento y predicción

<!--en:c38ba4fc-->
Establecemos ahora los tres resultados prometidos en la introducción. Los dos
primeros son límites fundamentales: procesar datos no puede crear información,
y predecir con exactitud requiere una cantidad mínima de esta. Ambos se deducen
de una sola identidad: la regla de la cadena para la información mutua. El
tercer resultado convierte la pérdida de entropía cruzada de cualquier modelo
probabilístico en una cota inferior directa sobre la información que contiene
su entrada.

<!--en:f53934d2-->
### Información mutua condicional y regla de la cadena

<!--en:5397a8eb-->
Extendamos el bit invertido un paso más. Supongamos que $Z$ se obtiene
invirtiendo $Y$ una vez más, de forma independiente, con probabilidad $0.2$: un
bit equiprobable enviado por dos líneas ruidosas en serie, o una etiqueta
seguida de una característica ruidosa y una copia ruidosa de esa característica
(:numref:`fig_mdl-it-bsc-chain`). Dos inversiones en serie actúan como una sola
inversión: el bit llega invertido si y solo si exactamente una de las dos
líneas lo invierte, lo cual ocurre con probabilidad
$0.1\cdot0.8+0.9\cdot0.2=0.26$. El par $(X,Z)$ es, por tanto, un bit invertido
con $\delta=0.26$, lo que da $I(X;Z)=\ln2-H_b(0.26)=0.120$ nats. La segunda
línea ruidosa ha eliminado dos tercios de los $0.368$ nats que contenía $Y$.

<!--en:22e280fd-->
![Dos inversiones en serie: un bit equiprobable $X$ se invierte con probabilidad $0.1$ para producir $Y$, y $Y$ se invierte con probabilidad $0.2$ para producir $Z$; las dos inversiones se combinan en una sola inversión con probabilidad $0.26$. La segunda inversión elimina dos tercios de la información, e $I(X;Z\mid Y)=0$ expresa que $Z$ no sabe nada sobre $X$ que $Y$ no sepa ya.](../img/mdl-it-bsc-chain.svg)

<!--en:d1a95bb9-->
Con tres variables surge una nueva pregunta: ¿cuánta información comparten $X$ y
$Y$ una vez que ya se conoce $Z$? Así como la entropía tiene una versión
condicional, también la tiene la información mutua:

<!--en:873d43c4-->
donde $H(X\mid Y,Z)$ es la entropía condicional de $X$ dado el par $(Y,Z)$. Al
escribir cada entropía condicional como una esperanza y combinar los logaritmos
obtenemos la forma de divergencia
$I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$,
que equivale a la información mutua ordinaria promediada sobre las
distribuciones condicionales para cada valor de $z$. Al ser una esperanza de
divergencias KL, $I(X; Y \mid Z)$ es siempre no negativa, y vale cero si y solo
si $X$ y $Y$ son condicionalmente independientes dado $Z$.

<!--en:852dd854-->
Esta definición permite dividir en dos partes la información que el par $(Y,Z)$
contiene sobre $X$. Al restar y sumar $H(X\mid Z)$ dentro de
$I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ obtenemos

<!--en:4e9e1e79-->
Esta identidad es la *regla de la cadena para la información mutua*, y se cumple
con total generalidad cuando cada término se expresa en forma KL. En palabras,
lo que $(Y,Z)$ revela sobre $X$ equivale a lo que aporta $Z$ más lo que añade
$Y$ una vez que se conoce $Z$. También podemos condicionar primero a $Y$. En
nuestras dos inversiones en serie, ambos órdenes descomponen el mismo total de
dos maneras. Como $Z$ se genera a partir de $Y$ y ruido independiente, una vez
que se conoce $Y$, $Z$ no añade nada más sobre $X$: $I(X;Z\mid Y)=0$, de modo
que poner $Y$ primero da $I(X;Y,Z)=I(X;Y)+0=0.368$ nats. Poner $Z$ primero
divide esos mismos $0.368$ nats en
$I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$, lo que deja $I(X;Y\mid Z)=0.248$ nats.
Aquí condicionar a $Z$ redujo lo que $Y$ revela sobre $X$, porque $Z$ ya
contiene parte de esa información. Sin embargo, como veremos en la siguiente
subsección, condicionar también puede *aumentar* la información mutua.

<!--en:d2282988-->
### La desigualdad de procesamiento de datos

<!--en:3f8a6e7a-->
En una red neuronal, cada capa oculta se calcula a partir de la capa anterior,
que a su vez se calcula a partir de la entrada. ¿Puede este procesamiento crear
información sobre la entrada que la capa anterior no contuviera ya? Para las dos
líneas ruidosas la respuesta fue negativa, y el motivo no tiene nada que ver con
los bits en particular.

<!--en:c14ceaab-->
Tres variables aleatorias $X, Y, Z$ forman una *cadena de Markov*, denotada
$X \to Y \to Z$, cuando $Z$ depende de $(X, Y)$ únicamente a través de $Y$, es
decir, $p(z \mid x, y) = p(z \mid y)$. Esto refleja exactamente la estructura
del procesamiento secuencial: $Y$ se produce a partir de $X$ (una medición, un
mapa de características o una capa oculta) y $Z$ se calcula después solo a
partir de $Y$, posiblemente con nueva aleatoriedad. De forma equivalente, $X$ y
$Z$ son condicionalmente independientes dado $Y$, por lo que
$I(X; Z \mid Y) = 0$.

<!--en:0280bcdf-->
**Proposición (desigualdad de procesamiento de datos).** *Si $X \to Y \to Z$ es
una cadena de Markov y las entropías involucradas son finitas, entonces*

<!--en:62d792b6-->
*con igualdad si y solo si $I(X; Y \mid Z) = 0$, es decir, si y solo si
$X \to Z \to Y$ es también una cadena de Markov* :cite:`Cover.Thomas.1999`.

<!--en:29c52487-->
**Demostración.** Desarrollamos $I(X; Y, Z)$ mediante la regla de la cadena en
ambos órdenes:

<!--en:cbde2c4e-->
Por la propiedad de Markov, el último término se anula, lo que deja
$I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$, ya que la información mutua
condicional es no negativa. La igualdad se cumple si y solo si
$I(X; Y \mid Z) = 0$. $\blacksquare$

<!--en:77a85d9d-->
Ningún procesamiento de $Y$, ya sea determinista o aleatorizado, puede aumentar
la información que contiene sobre $X$. En nuestras dos inversiones en serie, la
desigualdad se reduce a $0.120 \le 0.368$.

<!--en:16d0730e-->
Observemos que esta desigualdad depende estrictamente de la estructura de cadena
de Markov, no del condicionamiento en general: fuera de una cadena de Markov,
condicionar puede crear dependencia donde no la había. Supongamos que $X$ y $Y$
son bits equiprobables independientes y $Z = X \oplus Y$ es su disyunción
exclusiva. Marginalmente, $X$ y $Y$ no comparten ninguna información; sin
embargo, una vez que se revela $Z$, $Y$ determina a $X$ por completo. El código
siguiente calcula las informaciones mutuas tanto para las dos inversiones en
serie como para esta terna XOR.

<!--en:c543dbf4-->
Para las dos inversiones, $I(X; Z \mid Y) = 0$ confirma numéricamente la
propiedad de Markov, y ambas descomposiciones de $I(X; Y, Z)$ mediante la regla
de la cadena arrojan $0.3681$ nats. Para la disyunción exclusiva, condicionar a
$Z$ eleva la información mutua entre $X$ y $Y$ de $0$ a los $\ln2=0.693$ nats
completos de un bit.

<!--en:e556ae03-->
¿Cuándo no pierde ninguna información el procesamiento? Según la proposición, la
igualdad se cumple si y solo si $X\to Z\to Y$ es también una cadena de Markov,
lo que significa que $Z$ conserva todo lo que $Y$ revela sobre $X$. Una
transformación invertible $Z=g(Y)$ logra esto sin duda, ya que $Y$ se puede
recuperar a partir de $Z$. Sin embargo, una aplicación también puede descartar
parte de $Y$ sin perder información sobre $X$, siempre que lo descartado no
guarde relación con $X$. Por ejemplo, el número total de caras en una secuencia
de lanzamientos de moneda conserva todo lo que la secuencia indica sobre el
sesgo de la moneda, porque el orden de los lanzamientos no aporta información
sobre ese sesgo. Cualquier resumen $T(Y)$ con esta propiedad (de modo que
$p(x \mid y)$ dependa de $y$ solo a través de $T(y)$ y, por tanto,
$I(X;T(Y))=I(X;Y)$) se denomina *estadístico suficiente*. Los estadísticos
suficientes de una familia exponencial (:numref:`sec_mdl-exponential-family`)
son precisamente resúmenes de este tipo, donde $Y$ representa los datos y $X$ el
parámetro $\theta$ (dotado de una distribución a priori para que $I(\theta;Y)$
esté bien definida).

<!--en:68b7cba0-->
La desigualdad de procesamiento de datos no requiere en sí misma entropías
finitas ni densidades. Como la información mutua es una divergencia KL, y
ninguna aplicación sobre los datos, aleatoria o determinista, puede aumentar una
divergencia KL (la :numref:`subsec_mdl-f-div-data-processing` lo demuestra para
conjuntos numerables, y se cumple con total generalidad), el ejercicio
:exref:`ex_mdl-mutual-information-dpi-from-f-divergence` convierte este hecho en
una demostración general de la desigualdad. Al aplicar la desigualdad una vez a
una transformación invertible y otra a su inversa también se obtiene la invariancia
por reparametrización de la :numref:`sec_mdl-mi-nonlinear-correlation` sin
necesidad de suavidad.

<!--en:2e54e127-->
Al aplicarla a redes profundas, la desigualdad de procesamiento de datos se
presta fácilmente a malinterpretaciones. Las capas de una red forman una cadena
de Markov $X \to Z_1 \to Z_2 \to \cdots$, por lo que $I(X; Z_\ell)$ no puede
aumentar con la profundidad $\ell$. De aquí al final de esta parte, denotemos
con $Y$ una etiqueta de predicción en lugar de la variable intermedia de una
cadena. Todo lo que una red sabe sobre la etiqueta debe pasar por la entrada,
así que $Y \to X \to Z_1 \to Z_2 \to \cdots$ es también una cadena de Markov, e
$I(Y; Z_\ell)$ tampoco puede aumentar con $\ell$. Ninguna arquitectura puede
generar información sobre la etiqueta que no estuviera en la entrada, y ninguna
capa posterior puede recuperar información que una capa anterior haya
descartado.

<!--en:d40c7a80-->
Esto *no* significa que la profundidad sea inútil. Las capas ocultas no añaden
información sobre la etiqueta; más bien, reorganizan la información existente
para que una capa final sencilla pueda extraerla. Supongamos que la etiqueta $Y$
es un bit equiprobable y que la entrada $X \in \mathbb{R}^2$ se distribuye
uniformemente sobre la circunferencia de radio $1$ cuando $Y=0$ y sobre la
circunferencia de radio $2$ cuando $Y=1$. La entrada determina la etiqueta con
exactitud, por lo que $I(Y;X)=\ln2$; sin embargo, ninguna recta separa dos
circunferencias concéntricas. El mejor clasificador lineal sitúa su frontera de
decisión tangente a la circunferencia interior: clasifica correctamente toda la
circunferencia interior junto con el tercio de la circunferencia exterior que
queda más allá de la recta, y alcanza una exactitud de $2/3$. Apliquemos ahora
una sola característica no lineal $Z=\|X\|^2$, que solo toma los valores $1$ y
$4$. Un umbral sencillo entre ambos clasifica cada punto a la perfección, aunque
$I(Y;Z)=\ln2$ no es mayor que $I(Y;X)$. La transformación no añadió información,
pero la volvió completamente legible de forma lineal. El ejercicio
:exref:`ex_mdl-mutual-information-usable-information` formaliza una noción de
información utilizable que cuenta únicamente lo que puede extraer una familia
restringida de clasificadores.

<!--en:1ad93300-->
Conviene añadir una última advertencia sobre la cadena de entrada
$X \to Z_1 \to Z_2 \to \cdots$. Para una capa determinista, $H(Z_\ell\mid X)=0$.
Si la representación es discreta o cuantizada, $I(X;Z_\ell)$ se reduce a la
entropía $H(Z_\ell)$; si es continua, $I(X;Z_\ell)$ suele ser infinita
(:numref:`subsec_mdl-mi-gaussian`). Por consiguiente, como medida de cuánto
conserva una capa sobre su entrada, $I(X;Z_\ell)$ solo tiene sentido cuando la
capa inyecta ruido o produce una salida discreta.

<!--en:4968dd42-->
### La desigualdad de Fano

<!--en:91fffbba-->
Predecir con exactitud exige información mutua. Un clasificador que alcanza un
$5\%$ de error en $1{,}000$ clases debe recibir una entrada que contenga la
mayor parte de la entropía de la etiqueta, y la desigualdad de Fano indica
exactamente cuánta.

<!--en:cefdef4c-->
**Proposición (desigualdad de Fano).** *Sea $Y$ una variable que toma valores en
un conjunto de $k$ elementos, sea $\hat Y=g(X)$ cualquier estimación de $Y$
calculada a partir de $X$ que tome valores en el mismo conjunto, y sea
$P_e=P(\hat Y\ne Y)$ su probabilidad de error. Entonces*

<!--en:37450ab4-->
El lado izquierdo admite una interpretación clara en codificación como el costo
de corregir la estimación $\hat Y$: se necesitan $H_b(P_e)$ nats para indicar si
$\hat Y$ es errónea y, siempre que lo sea (con probabilidad $P_e$), a lo sumo
$\log(k-1)$ nats para especificar cuál de las $k-1$ etiquetas restantes es la
correcta. Quien dispone tanto de la estimación como de la corrección conoce $Y$
con exactitud, por lo que el costo de la corrección no puede ser menor que la
incertidumbre sobre $Y$ que deja $\hat Y$, la cual, por procesamiento de datos,
es al menos la incertidumbre que deja $X$.

<!--en:2448cdd3-->
La demostración convierte esta intuición en una cota exacta mediante un único
recurso: una variable indicadora de si se produjo un error. El resto se deduce
de la regla de la cadena.

<!--en:116d0fb8-->
**Demostración.** Sea $W = \mathbf{1}\{\hat Y \neq Y\}$ el indicador de error.
Desarrollamos $H(W, Y \mid \hat Y)$, la incertidumbre restante tanto sobre el
error como sobre la etiqueta verdadera dada la estimación, de dos maneras. En
primer lugar, $W$ queda completamente determinado por $(Y,\hat Y)$ y, por tanto,
no añade entropía, de modo que $H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$. En
segundo lugar, la regla de la cadena da
$H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$, y acotamos cada
término por separado:

<!--en:a03058b1-->
* Condicionar no puede aumentar la entropía, ya que
  $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$. Por tanto,
  $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$.

<!--en:b4727a8a-->
* Cuando $W=0$, la etiqueta coincide con $\hat Y$ y tiene incertidumbre nula.
  Cuando $W=1$ (lo que ocurre con probabilidad $P_e$), la etiqueta debe ser uno
  de los $k-1$ valores distintos de $\hat Y$, por lo que su entropía es como
  máximo $\log(k-1)$. Al promediar sobre $W$ se obtiene
  $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$.

<!--en:87d032b9-->
Al combinar ambas cotas obtenemos $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$.
Por último, como $\hat Y$ se calcula únicamente a partir de $X$, la terna
$Y \to X \to \hat Y$ forma una cadena de Markov, y la desigualdad de
procesamiento de datos da $I(Y; \hat Y) \leq I(Y; X)$ o, de forma equivalente,
$H(Y \mid \hat Y) \geq H(Y \mid X)$. $\blacksquare$

<!--en:f278d399-->
Observemos que el recuento de $k-1$ etiquetas restantes en el segundo paso
depende de que $\hat Y$ tome valores dentro del mismo conjunto de etiquetas. Si
al clasificador se le permite responder «abstenerse», entonces $\log k$ debe
sustituir a $\log(k-1)$ y la desigualdad enunciada deja de cumplirse: para un
bit equiprobable $Y$ independiente de $X$ y un clasificador que siempre se
abstiene, $P_e=1$ y el lado izquierdo pasa a ser $H_b(1)+\ln1=0$, valor inferior
a $H(Y\mid X)=\ln2$.

<!--en:9b230c79-->
En el caso más sencillo, la cota de Fano es exacta. Para el bit invertido con la
estimación $\hat Y=X$, tenemos $P_e=0.1$ y $k=2$, por lo que el lado izquierdo
vale $H_b(0.1)+0.1\ln1=0.325$, que coincide exactamente con $H(Y\mid X)$.

<!--en:1b828271-->
Ningún clasificador, sea cual sea su arquitectura o procedimiento de
entrenamiento, puede superar la cota de Fano. Para $1{,}000$ clases
equilibradas, $H(Y)=\ln1000=6.91$ nats; reordenar la :eqref:`eq_mdl-fano` para
despejar $I(X;Y)$ muestra la información mutua mínima necesaria para alcanzar
cada tasa de error objetivo.

<!--en:a594b16d-->
Alcanzar un $5\%$ de error requiere al menos $6.36$ de los $6.91$ nats de
entropía de la etiqueta (un $92\%$ del total), e incluso un clasificador que se
equivoca la mitad de las veces necesita $2.76$ nats, es decir, dos quintos del
total.

<!--en:eee66f95-->
### El certificado de pérdida

<!--en:44130fe4-->
La desigualdad de Fano convierte una tasa de error de clasificación en una cota
inferior sobre la información mutua. Un modelo de lenguaje, sin embargo, no se
evalúa mediante una tasa de error discreta; como casi todo modelo entrenado por
máxima verosimilitud, presenta en cambio una pérdida de entropía cruzada. Esa
pérdida también proporciona una cota inferior sobre la información mutua, y la
demostración ocupa solo tres líneas.

<!--en:e01c2f93-->
**Proposición (una pérdida certifica información).** *Sea $q(y\mid x)$ cualquier
modelo de la etiqueta dada la entrada, con pérdida de entropía cruzada
$L=\mathbb{E}[-\log q(Y\mid X)]$ bajo $P_{X,Y}$. Entonces*

<!--en:00387ed3-->
*y, para $k$ clases equilibradas, $I(X;Y)\ge\log k-L$.*

<!--en:7d2fe50e-->
**Demostración.** Por definición, $I(X;Y)=H(Y)-H(Y\mid X)$. Para cada $x$, la
entropía cruzada de $q(\cdot\mid x)$ bajo $p(\cdot\mid x)$ supera a la entropía
condicional verdadera de $p(\cdot\mid x)$ en
$D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$
(:numref:`sec_mdl-information_theory`). Al promediar sobre $x$ se obtiene
$H(Y\mid X)\le L$, y restar de $H(Y)$ completa la demostración. $\blacksquare$

<!--en:407f8237-->
Como la pérdida de prueba en datos reservados estima $L$, la pérdida de prueba
de cualquier clasificador o modelo de lenguaje certifica directamente una cota
inferior sobre la información que contiene su entrada. Por ejemplo, un
clasificador de $10$ clases con etiquetas equilibradas y una pérdida de prueba
de $0.3$ nats certifica que su entrada contiene al menos $\ln10-0.3=2.0$ de los
$2.30$ nats de la etiqueta. La cota se cumple incluso si el modelo está mal
calibrado o mal entrenado; un modelo más débil solo certifica una cota inferior
menor. Se trata de la cota variacional de :citet:`Barber.Agakov.2003` con un
clasificador que actúa como decodificador, y la
:numref:`sec_mdl-mi-variational-bounds` la desarrolla en una familia más amplia
de estimadores de la información mutua.

<!--en:fddc9ba5-->
El certificado es ajustado si y solo si $q(y\mid x)$ coincide con la
distribución condicional verdadera $p(y\mid x)$. En el bit invertido, un modelo
que predice $\hat Y=X$ con confianza $c$ tiene una pérdida esperada
$L=-0.9\log c-0.1\log(1-c)$, que evaluamos a continuación en cuatro niveles de
confianza.

<!--en:b5bf877e-->
Solo el modelo calibrado ($c=0.9$) certifica los $0.368$ nats completos. Un
modelo con exceso de confianza ($c=0.99$) paga una penalización elevada cada vez
que se equivoca y certifica solo $0.22$ nats, mientras que uno con falta de
confianza ($c=0.6$) certifica $0.14$ nats. Sin embargo, los cuatro modelos
producen predicciones discretas idénticas y se equivocan el $10\%$ de las veces,
de modo que la desigualdad de Fano, que solo observa la tasa de error, certifica
los $0.368$ nats completos para todos ellos. La pérdida de entropía cruzada
también tiene en cuenta las probabilidades predichas y penaliza el desajuste de
calibración. Ambos resultados acotan superiormente la misma entropía condicional
$H(Y\mid X)$ (Fano mediante una tasa de error y el certificado mediante una
pérdida) y convierten cada cota superior en una cota inferior sobre $I(X;Y)$. De
hecho, ambos están aún más estrechamente relacionados de lo que parece: el
ejercicio :exref:`ex_mdl-mutual-information-certificate-and-fano` muestra que la
cota de Fano es en sí misma el certificado de pérdida de un modelo concreto, y
que un clasificador bien calibrado que sabe cuándo tiene incertidumbre puede
certificar estrictamente más.

<!--en:a19060e9-->
## Comunicación y compresión

<!--en:dfe25c75-->
Shannon planteó dos preguntas fundamentales de ingeniería cuyas respuestas
resultan ser un máximo y un mínimo de la información mutua: cuánta información
puede transmitir de forma fiable un canal ruidoso y cuán poca información debe
conservar un compresor con pérdida. Quienes se centren en el aprendizaje de
representaciones pueden ojear la capacidad del canal en una primera
lectura, mientras que la teoría de tasa-distorsión resulta esencial porque la
parte final de esta sección se apoya directamente en ella.

<!--en:0efd7e03-->
### Capacidad del canal

<!--en:8a9e12e9-->
¿Cuánta información puede sobrevivir a una línea de comunicación que invierte
cada bit de forma independiente con probabilidad $\delta$? Un *canal* sin
memoria se especifica mediante una distribución condicional $p(y\mid x)$ que se
aplica de forma independiente a cada símbolo de entrada, y cada símbolo
transmitido cuenta como un uso del canal. Nuestro bit invertido es exactamente
un canal de este tipo, con entrada $X$ y salida $Y$. Aunque el ruido del canal
es fijo, el emisor puede elegir libremente la distribución de entrada $p(x)$. La
*capacidad* del canal es la información mutua máxima alcanzable entre todas las
elecciones posibles de la distribución de entrada, medida en nats por uso:

<!--en:56bb54e2-->
Un emisor que transmite principalmente ceros desaprovecha el canal, ya que una
entrada así tiene poca entropía de partida. El teorema de codificación de canal
de Shannon da a esta magnitud su significado operativo. Si definimos la *tasa*
de un código como el número de nats de mensaje que entrega por uso del canal,
Shannon demostró que, al codificar bloques largos de símbolos, se puede
transmitir de forma fiable (con una probabilidad de error tan pequeña como se
desee) a cualquier tasa inferior a $C$, mientras que la comunicación fiable es
imposible a cualquier tasa superior a $C$
:cite:`Shannon.1948,Cover.Thomas.1999`. Enunciamos este teorema sin
demostración.

<!--en:6cbd7c60-->
Para el canal que invierte bits, conocido como *canal binario simétrico*,
calcular la capacidad lleva una sola línea. Escribimos
$I(X;Y)=H(Y)-H(Y\mid X)$. Cada fila de $p(y\mid x)$ es $(1-\delta,\delta)$
salvo el orden, de modo que $H(Y\mid X)=H_b(\delta)$ con independencia de la
distribución de entrada. Por otro lado, $H(Y)\le\ln2$, con igualdad si y solo
si $Y$ es uniforme. Como $P(Y=1)=\delta+P(X=1)(1-2\delta)$, siempre que
$\delta\ne\tfrac12$ la salida es uniforme si y solo si la entrada es uniforme.
Por tanto,

<!--en:1625d486-->
que se alcanza con la entrada uniforme. Para $\delta=0.1$, esto recupera los
$0.368$ nats de nuestro bit invertido (cuya entrada ya era uniforme); para las
dos líneas en serie ($\delta=0.26$), la capacidad cae a $0.120$ nats. Cuando
$\delta=\tfrac12$, la salida es independiente de la entrada y la capacidad se
anula. En $\delta=1$, la capacidad vuelve a alcanzar los $\ln2$ nats completos,
ya que un receptor que sabe que todos los bits llegan invertidos solo tiene que
volver a invertirlos: el ruido destruye información únicamente en la medida en
que el receptor no puede predecirlo. El código siguiente recorre primero la
distribución de entrada para el canal con $\delta=0.1$ y después la probabilidad
de inversión $\delta$ con una entrada uniforme.

<!--en:fd72b7d0-->
Una entrada que envía un $1$ solo el $10\%$ de las veces dispone únicamente de
$H_b(0.1)=0.325$ nats y logra transmitir $0.146$ de ellos, dos quintas partes de
lo que alcanza la entrada uniforme. El panel izquierdo de la
:numref:`fig_mdl-it-capacity-rd` representa la capacidad en función de $\delta$.
Las redes neuronales contienen sus propios canales: el dropout borra una
característica con probabilidad $\alpha$ y la deja pasar en caso contrario, y el
ejercicio :exref:`ex_mdl-information-theory-binary-channels` demuestra que una
característica binaria puede transmitir como máximo $(1-\alpha)\ln2$ nats a
través de él.

<!--en:f3270016-->
![Las dos curvas operativas de Shannon, en nats. Izquierda: capacidad $C=\ln2-H_b(\delta)$ del canal binario simétrico, con el bit invertido ($\delta=0.1$) y las dos inversiones en serie ($\delta=0.26$) marcados; un canal que invierte con probabilidad $1/2$ no transmite nada, mientras que uno que invierte siempre transmite los $\ln2$ completos. Derecha: función de tasa-distorsión gaussiana para una fuente de varianza $\sigma_X^2=1$; la tasa diverge cuando $D\to0$ y llega a cero en cuanto $D$ alcanza la varianza de la fuente.](../img/mdl-it-capacity-rd.svg)

<!--en:f485ea58-->
### Tasa-distorsión

<!--en:e0a42511-->
La compresión sin pérdida requiere $H(X)$ nats por símbolo
(:numref:`sec_mdl-coding-compression`), lo que implica que un código exacto sin
pérdida para una fuente continua necesitaría infinitos nats. En la práctica,
suele bastar con una reconstrucción aproximada: un códec de imagen puede
perturbar ligeramente los píxeles y una representación aprendida puede descartar
deliberadamente detalles irrelevantes. Supongamos que elegimos una medida de
*distorsión* no negativa $d(x,\hat x)\ge0$ que evalúa cuán bien $\hat x$
reconstruye a $x$, y admitimos una distorsión media de como máximo $D$.
¿Cuántos nats por muestra se necesitan como mínimo? La *función de
tasa-distorsión* responde a esta pregunta como la información mutua mínima que
debe conservar un codificador $p(\hat x\mid x)$ para mantenerse dentro del
límite de distorsión:

<!--en:7d71cff4-->
Un límite de distorsión más estricto exige más información. El teorema de
tasa-distorsión de Shannon es paralelo al teorema de codificación de canal,
aunque ahora la tasa mide los nats que un código emplea por muestra de la
fuente: los códigos de bloque que operan a cualquier tasa superior a $R(D)$
pueden alcanzar una distorsión media $D$, mientras que ningún código por debajo
de $R(D)$ puede lograrlo :cite:`Shannon.1959`.

<!--en:ebfc90b1-->
En la práctica, suele ser más fácil sustituir la restricción estricta de
distorsión por una penalización y minimizar
$I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ sobre todos los codificadores
para un multiplicador $\lambda>0$. Cada codificador corresponde a un punto del
plano distorsión-tasa situado sobre la curva $R(D)$ o por encima de ella, y la
función objetivo penalizada es constante a lo largo de las rectas de pendiente
$-\lambda$. Como $R(D)$ es convexa, el mínimo se alcanza donde una recta de
pendiente $-\lambda$ toca la curva por debajo: un valor mayor de $\lambda$
selecciona una distorsión menor a costa de una tasa más alta. El cuello de
botella de información de la :numref:`sec_mdl-information-bottleneck` se formula
exactamente en esta forma lagrangiana.

<!--en:db6dcac7-->
**Proposición (tasa-distorsión gaussiana).** *Para una fuente
$X\sim\mathcal N(0,\sigma_X^2)$ bajo el error cuadrático
$d(x,\hat x)=(x-\hat x)^2$,*

<!--en:32b03cfb-->
Al invertir esta fórmula para despejar la distorsión se obtiene
$D=\sigma_X^2 e^{-2R}$: cada bit adicional de tasa ($\ln2$ nats) reduce el error
cuadrático en un factor de cuatro.

<!--en:babea475-->
**Demostración.** La cota inferior es el paso principal y se apoya en un único
hecho de la :numref:`subsec_mdl-gaussian-max-entropy`: entre todas las
densidades con varianza $s^2$, la gaussiana maximiza la entropía diferencial en
$\tfrac12\log(2\pi e s^2)$, valor que crece con $s^2$. Tomemos cualquier
codificador que satisfaga $\mathbb{E}[(X-\hat X)^2]\le D$. Entonces

<!--en:3fa9d5f6-->
La segunda igualdad se cumple porque restar el valor conocido $\hat X$ solo
desplaza la densidad condicional sin alterar su entropía. La primera desigualdad
utiliza el hecho de que condicionar no puede aumentar la entropía, y la segunda
aplica la cota de entropía máxima gaussiana, ya que el error de reconstrucción
$X-\hat X$ tiene una varianza de como máximo $\mathbb{E}[(X-\hat X)^2]\le D$.
Cuando $D\ge\sigma_X^2$, un codificador constante que no transmite nada y
devuelve siempre la media $0$ ya cumple el límite, de modo que $R(D)=0$.

<!--en:54a2851c-->
Queda por construir un codificador que alcance esta cota para $D<\sigma_X^2$.
Fijemos $\sigma_X^2=1$ y añadamos ruido gaussiano independiente:
$Z=X+\sigma\epsilon$ con $\epsilon\sim\mathcal N(0,1)$ y $\sigma>0$. Entonces
$\textrm{Cov}(X,Z)=1$ y $\textrm{Var}(Z)=1+\sigma^2$, lo que da una
correlación al cuadrado $\rho_{XZ}^2=1/(1+\sigma^2)$. Al aplicar la
:eqref:`eq_mdl-gaussian_mi` obtenemos la información mutua que conserva este
codificador:

<!--en:930c035d-->
Reconstruyamos ahora $X$ mediante la media condicional
$\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$, que es la regresión lineal óptima
de $X$ sobre $Z$ con pendiente $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$. Su error
cuadrático medio es la varianza condicional
$D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$, que recorre todo el intervalo
$(0,1)$ al variar $\sigma$. Como $\hat X$ es un cambio de escala invertible de
$Z$, tenemos $I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$. Para
una varianza general $\sigma_X^2$, basta con cambiar la escala de $X$ y
$\hat X$. $\blacksquare$

<!--en:b7a7aa6a-->
El codificador utilizado en esta demostración (una señal corrompida por ruido
gaussiano independiente) se conoce como *canal gaussiano* con relación
señal-ruido $\sigma^{-2}$, y la :eqref:`eq_mdl-gaussian-channel` es su capacidad
(ejercicio :exref:`ex_mdl-mutual-information-gaussian-channel`). El proceso
directo de adición de ruido de un modelo de difusión (:numref:`chap_diffusion`)
es precisamente un canal de este tipo: con independencia de la distribución de
datos, una coordenada degradada con ruido hasta una relación señal-ruido $s$
conserva como máximo $\tfrac12\log(1+s)$ nats sobre su valor limpio. El código
siguiente simula este codificador sobre un millón de muestras para
$\sigma^2=1/9$, $1$ y $3$ (que corresponden a $D=0.1$, $0.5$ y $0.75$) y
verifica su error cuadrático.

<!--en:e0c725cf-->
Los errores cuadráticos empíricos coinciden con $D$ con una diferencia de pocas
milésimas: una distorsión de $D=0.1$ cuesta $1.15$ nats por muestra, $D=0.5$
cuesta $0.35$ nats (medio bit) y $D=0.75$ cuesta $0.14$ nats.

<!--en:5defefa6-->
Recordemos que este codificador ruidoso alcanza $R(D)$ como información mutua,
todavía no como un tamaño real de archivo. Un código práctico debe asignar a las
muestras cadenas discretas de bits, y solo se aproxima a la curva de
tasa-distorsión al codificar conjuntamente bloques largos de muestras. Cualquier
código escalar que cuantice una muestra a la vez queda estrictamente por encima
de la curva. El ejemplo más sencillo conserva solo el signo de $X$: emplea
$\ln2=0.693$ nats y reconstruye $\pm\sqrt{2/\pi}$ (la media de $|X|$), con un
error cuadrático de $1-2/\pi=0.363$, mientras que la curva de tasa-distorsión
solo exige $0.506$ nats para esa distorsión.

<!--en:2bc2a9e3-->
El panel derecho de la :numref:`fig_mdl-it-capacity-rd` muestra la curva
completa. Cuando $D\to0$, la tasa requerida crece sin límite (lo que refleja la
información infinita de una copia exacta de una variable continua) y cae a $0$
en cuanto $D$ alcanza $\sigma_X^2$. Ese ascenso pronunciado cerca de $D=0$
explica por qué los generadores de imágenes modernos comprimen las imágenes
antes de modelarlas: los detalles más finos y casi imperceptibles de los píxeles
consumen la gran mayoría de los bits, por lo que la
:numref:`sec_diffusion-latent` los delega en un autocodificador.

<!--en:e756e257-->
## El cuello de botella de información

<!--en:2a9ea7e5-->
Una buena representación debe conservar lo que predice la etiqueta y descartar el resto. A primera vista, descartar cualquier dato podría parecer contraproducente, ya que la desigualdad de procesamiento de datos establece que desechar información nunca mejora el predictor óptimo de Bayes. En la práctica, sin embargo, los detalles irrelevantes tienen un costo real. Una fotografía de un perro también codifica la iluminación, el césped y el lugar del encuadre donde aparece el animal. Almacenar todos esos matices consume nats adicionales, y un clasificador entrenado con un número finito de imágenes puede confundirlos fácilmente con indicios reales de la etiqueta. El cuello de botella de información formaliza este compromiso mediante dos cantidades de información mutua: se trata de un problema de tasa-distorsión en el que la propia etiqueta define la distorsión.

<!--en:d301883b-->
### El objetivo del cuello de botella

<!--en:edcfbabd-->
Sea $Z$ una representación de una entrada $X$ generada por un codificador estocástico $p(z\mid x)$, y sea $Y$ la etiqueta objetivo. Cuando $Z$ es continua, el codificador debe ser estocástico, ya que una aplicación determinista produciría por lo general $I(X;Z)=\infty$ (:numref:`subsec_mdl-mi-gaussian`). El *cuello de botella de información* :cite:`Tishby.Pereira.Bialek.1999` busca una representación $Z$ que retenga lo menos posible de $X$ y conserve al mismo tiempo la mayor cantidad de información posible sobre $Y$:

<!--en:0b1b220c-->
Aquí $I(X;Z)$ es la tasa (la cantidad de información que la representación conserva sobre la entrada), mientras que $I(Y;Z)$, ponderada por $\beta>0$, es la información que conserva sobre la etiqueta. Como el codificador solo observa $X$, las variables forman una cadena de Markov $Y\to X\to Z$, y la desigualdad de procesamiento de datos impone que $I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$. Una representación nunca puede contener más información sobre la etiqueta que la propia entrada, ni puede predecir bien sin conservar información de la entrada.

<!--en:634e091e-->
El multiplicador $\beta$ regula este compromiso, y sus dos extremos son fáciles de entender. Siempre que $\beta\le1$, lo óptimo es no conservar nada: por la desigualdad anterior, $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$, y un codificador constante que ignora $X$ por completo alcanza $I(X;Z)=I(Y;Z)=0$. Cuando el codificador constante es óptimo, decimos que el cuello de botella *colapsa*. A la inversa, a medida que $\beta$ crece, domina el término de la etiqueta y el codificador conserva todo lo que ayuda a predecir $Y$. En ese límite, $I(Y;Z)$ se aproxima a su techo $I(X;Y)$ y la representación tiende a un *estadístico suficiente minimal*: el resumen más grueso de $X$ que sigue prediciendo $Y$ tan bien como el propio $X$. Por supuesto, cuando el codificador se restringe a una familia paramétrica, como ocurre con toda red neuronal, puede quedarse por debajo de ese techo.

<!--en:b183f06e-->
**Proposición (el cuello de botella como problema de tasa-distorsión).** *Si $Y\to X\to Z$ es una cadena de Markov, entonces*

<!--en:7ed4580c-->
**Demostración.** Expandimos $I(Y;X,Z)$ mediante la regla de la cadena en ambos órdenes: $I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. La propiedad de Markov da $I(Y;Z\mid X)=0$. Al escribir la información mutua condicional restante en forma de divergencia KL, se obtiene $I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$, y la propiedad de Markov simplifica $p(y\mid x,z)$ a $p(y\mid x)$. $\blacksquare$

<!--en:0870d5ca-->
Al sustituir la :eqref:`eq_mdl-ib-as-rd` en el objetivo, la :eqref:`eq_mdl-ib_lagrangian` se transforma en $I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$, con distorsión $d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$. Como el último término $\beta I(X;Y)$ no depende del codificador, el cuello de botella de información es precisamente la forma lagrangiana de un problema de tasa-distorsión. En lugar de exigir que alguien diseñe a mano una métrica de distorsión, la propia etiqueta la proporciona de forma automática: un código $z$ representa fielmente a $x$ siempre que prediga $Y$ con la misma exactitud que $x$. Sin embargo, a diferencia de la teoría de tasa-distorsión ordinaria, esta distorsión depende del propio codificador a través de $p(y\mid z)$, lo que dificulta considerablemente la optimización.

<!--en:208ec15c-->
### El cuello de botella de información gaussiano

<!--en:246ec7e3-->
En un caso especial, todas las cantidades del cuello de botella de información pueden resolverse en forma cerrada :cite:`Chechik.Globerson.Tishby.ea.2005`. Tomemos como $(X, Y)$ el par gaussiano con $\rho = 0.9$, para el cual $I(X; Y) = 0.830$ nats, y utilicemos el codificador con ruido aditivo de la :numref:`subsec_mdl-rate-distortion`:

<!--en:65f444da-->
parametrizado únicamente por la escala de ruido $\sigma$. La tasa $I(X;Z)$ ya viene dada por la :eqref:`eq_mdl-gaussian-channel`. Para la etiqueta, $\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ y $\textrm{Var}(Z)=1+\sigma^2$, por lo que $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$. Al aplicar la :eqref:`eq_mdl-gaussian_mi`, obtenemos ambas informaciones mutuas:

<!--en:0e917b0d-->
A medida que $\sigma$ disminuye de $\infty$ a $0$, la representación pasa de forma continua de no contener información sobre $X$ a conocer $X$ con exactitud, y su información sobre la etiqueta aumenta desde $0$ hasta el techo de procesamiento de datos de $0.830$ nats.

<!--en:0e17b955-->
Para visualizar este compromiso de forma directa, escribimos $u=I(X;Z)$ para la tasa (reservando $R$ para la función de tasa-distorsión $R(D)$). Al invertir la :eqref:`eq_mdl-gaussian-ib-info` se obtiene $\sigma^{-2}=e^{2u}-1$ y, por tanto, $1/(1+\sigma^2)=1-e^{-2u}$, lo que expresa la información sobre la etiqueta directamente en función de la tasa:

<!--en:dec7cfba-->
La derivada decrece de forma monótona desde $\rho^2$ en $u=0$ hacia $0$, por lo que la curva es estrictamente cóncava. Como parte del origen con pendiente $\rho^2=0.81$, el primer nat de información de entrada aporta a lo sumo $0.81$ nats de información sobre la etiqueta, y cada nat adicional produce rendimientos decrecientes a medida que $I(Y;Z)$ se acerca a $I(X;Y)$. :citet:`Chechik.Globerson.Tishby.ea.2005` demostraron que, para un par gaussiano, ningún codificador —ni lineal ni no lineal— puede superar esta curva, por lo que constituye la frontera óptima exacta; utilizaremos este resultado sin demostración. Para cualquier $\beta$ elegido, el minimizador del lagrangiano selecciona un único *punto de operación* sobre esta frontera.

<!--en:4390507e-->
**Proposición (punto de operación y colapso).** *En el cuello de botella gaussiano con $\rho^2<1$, el lagrangiano $u-\beta\,I(Y;Z)$ es convexo en $u$, con derivada $1-\beta\rho^2$ en $u=0$. Para $\beta\le1/\rho^2$, su mínimo es $u=0$, el codificador constante. Para $\beta>1/\rho^2$, el minimizador y su información sobre la etiqueta son*

<!--en:bb9b312d-->
**Demostración.** Como $I(Y;Z)$ es cóncava en $u$, el lagrangiano $u-\beta I(Y;Z)$ es convexo, con derivada $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$. En $u=0$, esta derivada vale $1-\beta\rho^2$. Siempre que $\beta\rho^2\le1$, la derivada es no negativa en $u=0$ y estrictamente creciente, por lo que el mínimo en $u\ge0$ se alcanza en $u=0$. En caso contrario, al igualar la derivada a cero se obtiene $\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$, es decir, $e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$. Al sustituir $\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ en $I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ se obtiene la segunda expresión. $\blacksquare$

<!--en:1ba7e94f-->
Antes, el argumento general de procesamiento de datos garantizaba el colapso para $\beta\le1$. En el par gaussiano con $\rho=0.9$, el colapso se extiende en realidad hasta $\beta\le1/\rho^2=1.235$. Por debajo de ese umbral, cada nat de tasa suma $1$ al objetivo mientras lo reduce a lo sumo en $\beta\rho^2\le1$, porque la pendiente de la frontera nunca supera su valor inicial $\rho^2$. Por encima del umbral, aumentar $\beta$ desplaza el punto de operación a lo largo de la frontera hacia el techo: $\beta=2$ da $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nats de tasa y $0.484$ nats de información sobre la etiqueta, mientras que $\beta=16$ alcanza $2.079$ y $0.798$ nats. La :numref:`fig_mdl-ib-tradeoff` representa esta frontera y sus puntos de operación en el *plano de información*, con la tasa $I(X;Z)$ en el eje horizontal y la información sobre la etiqueta $I(Y;Z)$ en el eje vertical.

<!--en:1dd2c63d-->
![Plano de información del cuello de botella gaussiano con $\rho = 0.9$. La frontera cóncava traza el mayor valor alcanzable de $I(Y;Z)$ para cada tasa $I(X;Z)$; la región sombreada por encima es infactible, y el techo discontinuo es el límite de procesamiento de datos $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nats. La frontera parte del origen con pendiente $\rho^2$, y el multiplicador selecciona el punto donde la pendiente es igual a $1/\beta$; para $\beta\le1/\rho^2\approx1.23$, ese punto colapsa al origen.](../img/mdl-it-ib-tradeoff.svg)

<!--en:f205f04a-->
Vale la pena comprobar numéricamente una transición de fase tan brusca: la proposición predice que el codificador óptimo no conserva nada en $\beta=1.2$, pero ya retiene información en $\beta=1.25$. A continuación, minimizamos el lagrangiano directamente sobre una cuadrícula de $4{,}001$ escalas de ruido sin recurrir a la solución en forma cerrada.

<!--en:2d026be7-->
La búsqueda en cuadrícula y la solución en forma cerrada coinciden hasta la milésima de nat y confirman el umbral de colapso justo donde predice la proposición: en $\beta=1.2$ el codificador constante es óptimo, mientras que en $\beta=1.25$ el codificador ya retiene $0.032$ nats. Observemos que este mismo codificador con escala de ruido $\sigma$ también alcanza la curva de tasa-distorsión $R(D)$ para el error cuadrático en $D=\sigma^2/(1+\sigma^2)$. La teoría de tasa-distorsión evalúa el codificador según lo bien que reconstruye $X$, mientras que el cuello de botella de información lo evalúa según lo bien que predice $Y$.

<!--en:d8c7a5d0-->
### El cuello de botella de información variacional

<!--en:0bfdcea0-->
Para un par gaussiano pudimos calcular analíticamente las dos informaciones mutuas del objetivo del cuello de botella. Con datos reales no podemos calcular ninguna de las dos, porque se desconoce la verdadera distribución conjunta: solo observamos muestras $(x,y)$ acompañadas de un codificador $p(z\mid x)$ que elegimos. El *cuello de botella de información variacional* :cite:`Alemi.Fischer.Dillon.ea.2017` permite entrenar este objetivo al sustituir cada información mutua por una cota tratable que se puede estimar a partir de muestras.

<!--en:c3497264-->
Para el término de la etiqueta ya disponemos de la cota necesaria. Introducimos un decodificador $q(y\mid z)$ (un clasificador que predice la etiqueta a partir de la representación) con pérdida de entropía cruzada $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$. Al aplicar el certificado de pérdida de la :eqref:`eq_mdl-info-certificate` al par $(Z,Y)$, se obtiene de inmediato $I(Y;Z)\ge H(Y)-L_Z$.

<!--en:48219d90-->
Como queremos *minimizar* la tasa $I(X;Z)$, necesitamos en su lugar una cota superior. Escribimos la tasa en la forma condicional de la :eqref:`eq_mdl-mi-conditional-form`, $I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$. Aunque el codificador $p(z\mid x)$ es conocido, la marginal agregada $p(z)$ no lo es, ya que promedia $p(z\mid x)$ sobre la distribución de datos desconocida. Sustituimos $p(z)$ por cualquier densidad a priori fija $r(z)$ de nuestra elección, como una distribución normal estándar. Con la identidad $\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$ y al tomar esperanzas sobre $x$ y $z$, se obtiene

<!--en:3b2c638d-->
Cualquier discrepancia entre la distribución a priori elegida $r$ y la marginal verdadera $p(z)$ solo puede inflar la cota de la tasa; el ejercicio :exref:`ex_mdl-mutual-information-vae-rate` calcula esta brecha explícitamente para un codificador gaussiano. Al combinar ambas cotas se comprueba que el término KL del miembro izquierdo de la :eqref:`eq_mdl-vib-rate-bound` más $\beta L_Z$ acota superiormente el objetivo del cuello de botella de la :eqref:`eq_mdl-ib_lagrangian` salvo la constante $\beta H(Y)$. Como ambos términos son esperanzas sencillas sobre los ejemplos de entrenamiento, una red neuronal puede minimizar esta cota directamente mediante descenso de gradiente estocástico.

<!--en:17f259a8-->
Quien haya entrenado un autocodificador variacional reconocerá de inmediato el miembro izquierdo de la :eqref:`eq_mdl-vib-rate-bound`. Un autocodificador variacional (:numref:`sec_diffusion-latent`) es precisamente esta misma construcción con la entrada como su propia etiqueta: un codificador $p(z\mid x)$, una distribución a priori fija $r(z)$ y un decodificador que reconstruye $x$ a partir de $z$ en lugar de predecir una etiqueta de clase aparte. Su pérdida de entrenamiento es el error de reconstrucción más una penalización KL ponderada. Desde esta perspectiva, dicha penalización KL es una cota superior de la tasa y limita cuántos nats puede almacenar el código latente sobre la entrada, mientras que el error de reconstrucción desempeña el papel de la distorsión. Solo difiere dónde se coloca el peso del compromiso: la :eqref:`eq_mdl-ib_lagrangian` multiplica por $\beta$ la información conservada, mientras que un autocodificador variacional coloca el peso en el término KL de la tasa, de modo que un peso KL grande allí corresponde a un $\beta$ pequeño aquí.

<!--en:951b1d19-->
La pérdida de entropía cruzada del decodificador y la divergencia KL respecto a una distribución a priori son las únicas cantidades de esta sección que pueden evaluarse únicamente a partir de muestras, lo que proporciona una cota inferior para una información mutua y una cota superior para otra. Todos los demás valores que calculamos dependían de conocer la distribución conjunta, algo de lo que nunca disponemos para imágenes o textos reales. En la :numref:`sec_mdl-mi-estimation` nos preguntamos cuánto se puede estimar sobre la información mutua únicamente a partir de muestras.

<!--en:30ac03ff-->
## Resumen

<!--en:4fd3ebe5-->
La información mutua es la divergencia KL entre una distribución conjunta y el
producto de sus marginales,
$I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$; se anula si y solo si
$X$ y $Y$ son independientes y es invariante frente a reparametrizaciones
invertibles de cualquiera de las dos variables. A diferencia de la correlación
lineal, detecta dependencias no lineales: asigna $1.14$ nats a $X$ y
$Y=X^2+0.3\epsilon$ aunque su correlación sea cero. Por la desigualdad de
procesamiento de datos, el procesamiento secuencial no puede crear información,
aunque las capas de una red neuronal pueden reorganizar la información
existente para que resulte más fácil de leer a un clasificador. La desigualdad
de Fano convierte cualquier tasa de error objetivo en un requisito mínimo de
información mutua, y la pérdida de entropía cruzada $L$ de cualquier modelo
probabilístico certifica $I(X;Y)\ge H(Y)-L$. La capacidad del canal y la
función de tasa-distorsión de Shannon surgen como el máximo de la información
mutua sobre las entradas y su mínimo sobre los codificadores con pérdida. Por
último, el cuello de botella de información $\min I(X;Z)-\beta I(Y;Z)$ plantea
el aprendizaje de representaciones como un problema de tasa-distorsión cuya
distorsión viene dada por la etiqueta: para un par gaussiano colapsa hasta que
$\beta$ supera $1/\rho^2$, y en su forma variacional la penalización de tasa se
convierte en el conocido regularizador KL de un autocodificador variacional.

<!--en:2294243a-->
## Ejercicios

<!--en:b9514c15-->
1. [code] **Pares raros y PMI.** La información mutua puntual de la
   :eqref:`eq_mdl-pmi_def` corrige los recuentos de coocurrencia según las
   frecuencias de ambas palabras (:numref:`subsec_mdl-pmi`).
    1. Demuestre que
       $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$. ¿Cuándo
       se alcanza cada una de las dos cotas?
    1. Amplíe `counts` con una cuarta primera palabra *sri* y una cuarta
       segunda palabra *lanka* que aparezcan solo en el bigrama «sri lanka»,
       con recuento $2$. Vuelva a calcular el valor de pmi de «new york»,
       «machine learning», «the day» y «sri lanka», y repita el cálculo con
       recuento $1$. Los recuentos nulos producen $\textrm{pmi} = -\infty$ y
       hacen que `(p * pmi).sum()` devuelva `nan`, así que restrinja las sumas
       a las celdas no nulas, como hace `mutual_information`.
    1. Compare las contribuciones $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ de «new
       york» y «sri lanka» a $I(X;Y)$. A continuación, sume $1$ a cada
       recuento y vuelva a calcular ambos valores de pmi. ¿Cuál de estas
       puntuaciones usaría para ordenar colocaciones, y por qué?
   :exlabel:`ex_mdl-mutual-information-rare-pairs`

<!--en:967370ca-->
1. **Información frente a información utilizable.** Una etiqueta $Y$ es un bit
   equiprobable. Dado $Y = 0$, la entrada $X \in \mathbb{R}^2$ es uniforme
   sobre la circunferencia de radio $1$, y dado $Y = 1$, es uniforme sobre la
   circunferencia de radio $2$. Una representación calcula $Z = \|X\|^2$.
    1. Demuestre que $I(Y;Z) = I(Y;X) = \ln 2$, aunque $x \mapsto \|x\|^2$ no
       es invertible. ¿Qué condición de igualdad de la desigualdad de
       procesamiento de datos de la :numref:`subsec_mdl-dpi` se cumple?
    1. Demuestre que ningún clasificador lineal
       $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ clasifica
       correctamente todas las entradas, mientras que un umbral sobre $Z$ sí lo
       hace.
    1. Las capas de una red forman una cadena de Markov
       $X \to Z_1 \to Z_2 \to \cdots$. Demuestre que el error del mejor
       clasificador de cualquier tipo que lea $Z_\ell$ no puede disminuir a
       medida que crece $\ell$. Aun así, la exactitud de un clasificador lineal
       ajustado sobre $Z_\ell$ suele aumentar con $\ell$. ¿Por qué no hay
       contradicción?
    1. :citet:`Xu.Zhao.Song.ea.2020` miden la información que puede extraer una
       familia $\mathcal{V}$ de predictores $q(y \mid x)$. Sea
       $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$,
       y sea $H_{\mathcal{V}}(Y)$ el mismo ínfimo sobre los predictores de
       $\mathcal{V}$ que ignoran la entrada. La *información utilizable* es

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       Sea $\mathcal{V}$ la regresión logística sobre la entrada dada.
       Demuestre que $I_{\mathcal{V}}(X \to Y) = 0$ y
       $I_{\mathcal{V}}(Z \to Y) = \ln 2$. Para $X$, utilice que la pérdida
       logística esperada es convexa en $(\mathbf{w}, b)$ e invariante al rotar
       $\mathbf{w}$. ¿Qué desigualdad de la :numref:`subsec_mdl-dpi` incumple
       $I_{\mathcal{V}}$?
   :exlabel:`ex_mdl-mutual-information-usable-information`

<!--en:d6f095fe-->
1. **Sinergia y el diagrama de Venn.** Sean $X$ y $Y$ bits equiprobables
   independientes y $Z = X \oplus Y$ su disyunción exclusiva, para los cuales
   en esta sección calculamos $I(X;Y) = 0$ e $I(X;Y \mid Z) = \ln 2$.
    1. ¿Cuáles de las cadenas de Markov $X \to Z \to Y$, $X \to Y \to Z$ y
       $Y \to X \to Z$ se cumplen? Por tanto, ¿qué dice la desigualdad de
       procesamiento de datos sobre esta terna?
    1. En una versión de tres variables de la :numref:`fig_mdl-mi-overlap`, el
       área común a los tres discos sería la *información de interacción*
       $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$. Demuestre que
       $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$ y
       concluya que $I(X;Y;Z)$ es simétrica en sus tres argumentos.
    1. Evalúe $I(X;Y;Z)$ para la terna de (a) y para tres copias $X = Y = Z$ de
       un mismo bit equiprobable. ¿Qué implican ambos valores para un diagrama
       de entropías de tres discos?

   *Adaptado de Thomas M. Cover y Joy A. Thomas,
   [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959),
   ejercicio 2.25, y David J. C. MacKay,
   [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf),
   ejercicio 8.8.*
   :exlabel:`ex_mdl-mutual-information-synergy-conditioning-can-create`

<!--en:da4042cd-->
1. [code] **Procesamiento de datos a partir de $f$-divergencias.** Para
   cualquier canal $\kappa$ que lleva una entrada a una salida aleatoria y
   cualesquiera dos distribuciones $P$ y $Q$ de la entrada, las distribuciones
   de salida satisfacen $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ para toda
   $f$-divergencia (:numref:`subsec_mdl-f-div-data-processing`). La divergencia
   KL y $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ son dos de ellas.
    1. Sea $X\to Y\to Z$ una cadena de Markov. Tome $P=P_{X,Y}$,
       $Q=P_X\otimes P_Y$ y el canal $\kappa$ que lleva $(x,y)$ a $(x,z)$ con
       $z\sim p(z\mid y)$. Demuestre que $P\kappa=P_{X,Z}$ y
       $Q\kappa=P_X\otimes P_Z$, y concluya que $I(X;Z)\le I(X;Y)$.
    1. ¿Qué parte de la proposición de procesamiento de datos de la sección no
       proporciona este camino?
    1. Para las dos inversiones en serie, con probabilidades $0.1$ y $0.2$,
       calcule la divergencia KL y la divergencia $\chi^2$ de cada tabla
       conjunta respecto al producto de sus marginales, antes y después de la
       segunda inversión.
    1. Demuestre que, para una entrada equiprobable a través del canal de
       inversión con probabilidad $\delta$, se cumple
       $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$, y compruebe los
       valores obtenidos en (c). Concluya que una inversión adicional con
       probabilidad $\delta'$ multiplica esta divergencia por
       $(1-2\delta')^2$, aquí por $0.36$. ¿Coincide el cociente
       $I(X;Z)/I(X;Y)$ de (c) con el mismo factor?
   :exlabel:`ex_mdl-mutual-information-dpi-from-f-divergence`

<!--en:6c786c14-->
1. **Fano y un recíproco.** ● La desigualdad de Fano (:eqref:`eq_mdl-fano`)
   acota inferiormente el error de cualquier estimación $\hat Y = g(X)$ de una
   etiqueta $Y$ con $k$ valores.
    1. Sea $\hat Y(x) = \arg\max_y p(y \mid x)$ la etiqueta más probable.
       Demuestre que su error satisface $P_e \leq 1 - e^{-H(Y \mid X)}$. Acote
       inferiormente $\max_y p(y \mid x)$ por
       $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$ y luego aplique
       una vez la desigualdad de Jensen a
       $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$.
    1. Una observación $X$ contiene $I(X;Y) = 9$ nats sobre una etiqueta $Y$ de
       $10{,}000$ clases equilibradas. Use la :eqref:`eq_mdl-fano` y (a) para
       acotar por ambos lados el error del mejor clasificador. La
       :eqref:`eq_mdl-fano` no tiene solución en forma cerrada para $P_e$, así
       que resuélvala numéricamente. ¿Qué indica la amplitud de este intervalo
       sobre predecir la tasa de error final a partir de una información mutua?
   :exlabel:`ex_mdl-mutual-information-fano-converse`

<!--en:e39471f2-->
1. **El certificado de pérdida y Fano.** Un clasificador de $k=10$ clases
   equilibradas tiene un error de prueba $P_e=0.08$ y una pérdida de prueba
   $L=0.30$ nats.
    1. ¿Cuántos nats de $I(X;Y)$ certifica la desigualdad de Fano
       (:eqref:`eq_mdl-fano`), y cuántos el certificado de pérdida
       (:eqref:`eq_mdl-info-certificate`)?
    1. Para cualquier estimación $\hat Y=g(X)$ con probabilidad de error $P_e$,
       considere el modelo $q(y\mid x)$ que asigna probabilidad $1-P_e$ a
       $y=g(x)$ y reparte $P_e$ de manera uniforme entre las otras $k-1$
       etiquetas. Demuestre que su pérdida de entropía cruzada es
       $H_b(P_e)+P_e\log(k-1)$ y concluya que la desigualdad de Fano es el
       certificado de pérdida de este modelo. ¿Cuál de los cuatro modelos
       evaluados en la :numref:`subsec_mdl-loss-certificate` es?
    1. El clasificador de (a) presenta una pérdida menor que el modelo que (b)
       construye a partir de sus decisiones. ¿Cómo deben comportarse sus
       confianzas para que eso ocurra? Dé un par $(X,Y)$ con etiqueta binaria y
       un modelo con tasa de error $P_e$ que certifique más que la desigualdad
       de Fano.
   :exlabel:`ex_mdl-mutual-information-certificate-and-fano`

<!--en:814ffd62-->
1. **Canales binarios.** ● Trabaje en nats con la entropía binaria $H_b$.
    1. Un *canal Z* deja pasar un $0$ sin cambios y convierte un $1$ en un $0$
       con probabilidad $\tfrac12$. Calcule $I(X;Y)=H(Y)-H(Y\mid X)$ en función
       de $a=P(X=1)$ y demuestre que alcanza su máximo en $a=\tfrac25$, donde
       vale $\ln\tfrac54$ nats. ¿Por qué la entrada óptima envía el símbolo
       poco fiable menos de la mitad de las veces, y por qué no deja de
       enviarlo por completo?
    1. Una característica toma los valores $\pm 1$ y pasa por dropout con tasa
       $\alpha$, que la sustituye por $0$ con probabilidad $\alpha$ y la
       reescala en caso contrario. Demuestre que este *canal binario de
       borrado* tiene capacidad $(1 - \alpha)\ln2$ nats.
    1. Halle la probabilidad de inversión $\delta$ para la cual el canal
       binario simétrico tiene la misma capacidad que el dropout con
       $\alpha = 0.5$. ¿Por qué un bit invertido cuesta más capacidad que un
       bit borrado?
   :exlabel:`ex_mdl-information-theory-binary-channels`

<!--en:2eb79670-->
1. **El canal gaussiano.** Sea $Y=X+N$ con ruido
   $N\sim\mathcal N(0,\sigma_N^2)$ independiente de $X$, y suponga que la
   entrada cumple la restricción de potencia $\mathbb{E}[X^2]\le P$.
    1. Demuestre que $I(X;Y)=h(Y)-h(N)$ para cualquier entrada con densidad.
    1. Entre las densidades con varianza $s^2$, la gaussiana tiene la mayor
       entropía diferencial, $\tfrac12\log(2\pi e s^2)$. Utilice esto para
       demostrar que $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$, y
       concluya que la capacidad es $C=\tfrac12\log(1+P/\sigma_N^2)$,
       alcanzada por una entrada gaussiana.
    1. Evalúe $C$ para las relaciones señal-ruido $P/\sigma_N^2=1,10,100$, en
       nats y en bits. Demuestre que, con una relación señal-ruido alta, cada
       duplicación de $P$ añade aproximadamente $\tfrac12\ln2$ nats, es decir,
       medio bit.
    1. Un modelo de difusión sustituye una coordenada $X$ de los datos,
       escalada de modo que $\mathbb{E}[X^2]=1$, por
       $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ con $0<a<1$ y
       $\epsilon\sim\mathcal N(0,1)$ independiente. Demuestre que la coordenada
       con ruido contiene como máximo $\tfrac12\log\frac{1}{1-a}$ nats sobre
       $X$, sea cual sea la distribución de $X$, y evalúe la cota en $a=0.5$ y
       $a=0.01$. ¿Para qué datos se alcanza?
   :exlabel:`ex_mdl-mutual-information-gaussian-channel`

<!--en:5157012c-->
1. **La cota de tasa de un autocodificador variacional.** Sea
   $X\sim\mathcal N(0,1)$, sea el codificador $Z=X+\sigma\epsilon$ como en la
   :numref:`subsec_mdl-gaussian-bottleneck`, de modo que
   $p(z\mid x)=\mathcal N(z;x,\sigma^2)$, y sea la distribución a priori
   $r=\mathcal N(0,1)$. Utilice
   $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$.
    1. Calcule los tres términos de la :eqref:`eq_mdl-vib-rate-bound` y
       compruebe la identidad. ¿En cuántos nats sobreestima la tasa la
       penalización KL cuando $\sigma=1$?
    1. Reescale el código a $Z'=Z/\sqrt{1+\sigma^2}$. Demuestre que
       $I(X;Z')=I(X;Z)$ y que la cota pasa a ser una igualdad.
    1. La tasa no depende de las unidades del código, pero la cota sí. ¿Qué
       distribución a priori $r$ convierte la cota en una igualdad para un
       codificador dado? Por tanto, ¿qué efecto tiene sobre el código minimizar la
       penalización KL, además de reducir su tasa?
   :exlabel:`ex_mdl-mutual-information-vae-rate`

<!--en:d2e9212f-->
[Discusiones](https://d2l.discourse.group/t/36836)

<!--en:95fa049a-->
Información mutua y el cuello de botella de información<br>**dependencia · PMI · procesamiento de datos · desigualdad de Fano · capacidad del canal · tasa-distorsión · IB**

<!--en:7beee3f5-->
::: {.slide title="Por qué la correlación no capta la dependencia no lineal"}

<!--en:acee9d16-->
[Motivación: correlación nula, alta información]{.kicker}

<!--en:c2c68ba5-->
La correlación lineal $\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$ solo detecta relaciones en línea recta. Sea $X \sim \mathcal{N}(0, 1)$ y la parábola con ruido $Y = X^2 + 0.3\epsilon$, con $\epsilon \sim \mathcal{N}(0, 1)$:

<!--en:473fc21f-->
- Como $X^3$ es simétrico en torno a cero, $\textrm{Cov}(X, Y) = \mathbb{E}[X^3] = 0$ $\implies$ $\rho(X, Y) = 0$, pero conocer $X$ fija $Y$ con desviación estándar $0.3$ y comparte **$1.14\text{ nats}$**, más que la gaussiana bivariada con $\rho = 0.9$ ($0.83\text{ nats}$).

<!--en:d33e01db-->
::: {.slide title="Entropía conjunta y condicional en el bit invertido"}

<!--en:7b67a4e4-->
[Ejemplo de referencia: canal binario simétrico]{.kicker}

<!--en:cd2d76cd-->
Sea $X \in \{0, 1\}$ un bit equiprobable ($H(X) = \ln 2 \approx 0.693\text{ nats}$) que se invierte con probabilidad $\delta = 0.1$ para producir $Y$:

<!--en:502e9476-->
- **Entropía condicional y conjunta:** Cada fila tiene $H(Y \mid X = x) = H_b(0.1) = 0.325\text{ nats}$, por lo que $H(X, Y) = 0.693 + 0.325 = 1.018\text{ nats}$ y $I(X; Y) = 0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:acb783c7-->
::: {.slide title="Información mutua: divergencia KL respecto a la independencia"}

<!--en:55623f5d-->
[Definición central]{.kicker}

<!--en:3c47a1ee-->
Si $X$ y $Y$ fueran independientes, su distribución conjunta sería el producto de sus marginales $P_X \otimes P_Y$. La **información mutua** es la divergencia KL desde la distribución conjunta real hasta el producto independiente:

<!--en:0275e927-->
- **Cálculo en el bit invertido ($\delta = 0.1$):** El producto independiente coloca $0.25$ en cada celda, de modo que $p_{X,Y}/(p_X p_Y)$ vale $0.45/0.25 = 1.8$ en la diagonal de coincidencias (peso $0.9$) y $0.05/0.25 = 0.2$ fuera de ella (peso $0.1$):
  $$I(X; Y) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.529 - 0.161 = 0.368\text{ nats} \approx 0.531\text{ bits}$$

<!--en:c24932c4-->
- **Vista KL condicional (fila por fila):** Como $\frac{p_{X,Y}(x, y)}{p_X(x)p_Y(y)} = \frac{p(y \mid x)}{p_Y(y)}$, $I(X; Y) = \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(p(y \mid x) \,\|\, p_Y(y))\big]$ mide cuánto se desplaza la distribución de $Y$ respecto a su marginal $p_Y$ al observar $x$.

<!--en:1af8dd7c-->
::: {.slide title="Simetría, no negatividad y solapamiento de entropías"}

<!--en:f311954a-->
[Identidades fundamentales]{.kicker}

<!--en:874ca09c-->
¿Cómo se relaciona la información mutua con las entropías individuales, conjunta y condicionales?

<!--en:8b315f4f-->
- **No negatividad e independencia:** Por la desigualdad de Gibbs, $I(X; Y) = I(Y; X) \ge 0$, y $I(X; Y) = 0 \iff P_{X,Y} = P_X \otimes P_Y$ ($X$ y $Y$ son independientes).

<!--en:4e8dc7c7-->
- **Tres descomposiciones equivalentes de entropía:** Al desarrollar $\log\frac{p(x,y)}{p(x)p(y)}$ se obtiene:
  $$I(X; Y) = H(X) + H(Y) - H(X, Y)$$
  $$I(X; Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X)$$

<!--en:78aafe80-->
- **Reducción de incertidumbre:** En el bit invertido, observar $X$ reduce la incertidumbre de $Y$ en $0.693 - 0.325 = 0.368\text{ nats}$.

<!--en:d7544852-->
::: {.slide title="Verificación en código de la información mutua discreta"}

<!--en:da8d42f3-->
[Forma KL frente a reducción de entropía]{.kicker}

<!--en:e344bb1e-->
Evaluar tanto la fórmula de divergencia KL como la reducción de entropía condicional $H(Y) - H(Y \mid X)$ en la tabla de $2 \times 2$ del bit invertido confirma $I(X; Y) = 0.3681\text{ nats}$ ($0.531\text{ bits}$):

<!--en:25395426-->
::: {.slide title="Verificación en código de la información mutua discreta (cont.)"}

<!--en:da8d42f3-2-->
[Forma KL frente a reducción de entropía]{.kicker}

<!--en:6c5248e1-->
Con la tabla conjunta y ambas funciones auxiliares definidas, las marginales dan $H(Y \mid X)$ y las dos vías hacia $I(X; Y)$ coinciden:

<!--en:29ba9d06-->
::: {.slide title="Información mutua de un par gaussiano bivariado"}

<!--en:4b8bedf4-->
[Forma cerrada exacta en el espacio continuo]{.kicker}

<!--en:689b667d-->
Para un par gaussiano bivariado $(X, Y)$ con correlación $\rho \in (-1, 1)$, condicionar a $X$ reduce la varianza de $Y$ de $\sigma_Y^2$ a $\sigma_Y^2(1 - \rho^2)$:

<!--en:57ef379b-->
- **Ley de la varianza no explicada:** Depende únicamente de $1 - \rho^2$ ($0$ nats para $\rho = 0$, $0.830$ nats para $\rho = 0.9$, $1.959$ nats para $\rho = 0.99$ y $\infty$ cuando $\rho \to \pm 1$).

<!--en:198eacca-->
::: {.slide title="Información mutua puntual y colocaciones"}

<!--en:bbafe2a7-->
[Atracción frente a repulsión local]{.kicker}

<!--en:1a59ea52-->
Mientras que $I(X; Y)$ promedia sobre todos los pares de resultados, el logaritmo del cociente para un único par $(x, y)$ es la **información mutua puntual**:

<!--en:3affe2db-->
- Dividir por las frecuencias marginales $p_X(x)p_Y(y)$ separa las colocaciones reales (*new york*, *machine learning*) de las palabras que coocurren solo porque ambas son frecuentes (*the day*):

<!--en:7d465a73-->
::: {.slide title="Evaluación de la información mutua no lineal en la parábola con ruido"}

<!--en:f19f3738-->
[Cuadratura 1D frente a cota superior gaussiana]{.kicker}

<!--en:f5909264-->
Para $X \sim \mathcal{N}(0, 1)$ y $Y = X^2 + 0.3\epsilon$ ($\rho = 0$), condicionar a $X = x$ deja solo el ruido gaussiano aditivo $0.3\epsilon$, por lo que $h(Y \mid X) = \tfrac12\ln(2\pi e \cdot 0.09) = 0.215\text{ nats}$, mientras que la cuadratura numérica 1D de $p_Y(y)$ da $h(Y) = 1.356\text{ nats}$ y $I(X; Y) = 1.141\text{ nats}$:

<!--en:dd051826-->
::: {.slide title="Invariancia por reparametrización bajo biyecciones"}

<!--en:d70da6fe-->
[Independencia de coordenadas]{.kicker}

<!--en:c80c449c-->
A diferencia de la entropía diferencial $h(X)$ (que cambia con las unidades) o la correlación lineal $\rho(X, Y)$ (que varía bajo estiramientos no lineales), la información mutua es invariante frente a cualquier transformación invertible de las variables:

<!--en:f3dc5902-->
- **Por qué se cancelan los jacobianos:** Para biyecciones suaves $\tilde{x} = \phi(x)$ y $\tilde{y} = \psi(y)$, la densidad conjunta se transforma como $p_{\tilde{X},\tilde{Y}}(\tilde{x}, \tilde{y}) = p_{X,Y}(x, y)|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, y el producto de marginales $p_{\tilde{X}}(\tilde{x})p_{\tilde{Y}}(\tilde{y})$ incorpora los mismos dos factores jacobianos, que se cancelan en el cociente $\frac{p_{\tilde{X},\tilde{Y}}}{p_{\tilde{X}}p_{\tilde{Y}}}$.

<!--en:94cb1038-->
- **Demostración concreta en el par gaussiano con $\rho = 0.9$:** Aplicar la biyección cúbica $X \mapsto X^3$ deja $I(X^3; Y) = I(X; Y) = 0.830\text{ nats}$ completamente inalterada, mientras que la correlación lineal cae de $\rho = 0.900$ a $\frac{\mathbb{E}[X^3 Y]}{\sqrt{\textrm{Var}(X^3)\textrm{Var}(Y)}} = \frac{3\rho}{\sqrt{15}} = 0.697$.

<!--en:8b20a5b6-->
::: {.slide title="Información mutua condicional y regla de la cadena"}

<!--en:000b53ac-->
[Descomposiciones con tres variables]{.kicker}

<!--en:606a4192-->
¿Cuánta información comparten $X$ y $Y$ una vez que se observa una tercera variable $Z$?

<!--en:a9802757-->
- **Información mutua condicional:**
  $$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) \ge 0$$
  que equivale a $\mathbb{E}_z[D_{\textrm{KL}}(P_{X,Y\mid z} \| P_{X\mid z}\otimes P_{Y\mid z})]$ y se anula si y solo si $X \perp Y \mid Z$.

<!--en:59e2e25b-->
- **Regla de la cadena para la información mutua:**
  $$I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y)$$

<!--en:9400d48e-->
- **Dos inversiones en serie ($\delta_1 = 0.1, \delta_2 = 0.2 \implies \delta = 0.26$):** $I(X; Y, Z) = 0.368 = 0.120 + 0.248\text{ nats}$.

<!--en:8f4cb2a6-->
::: {.slide title="La desigualdad de procesamiento de datos (DPI)"}

<!--en:16ea4e4a-->
[El procesamiento secuencial no puede crear información]{.kicker}

<!--en:c11f3f68-->
Tres variables forman una **cadena de Markov** $X \to Y \to Z$ si $Z$ depende de $(X, Y)$ únicamente a través de $Y$ ($p(z \mid x, y) = p(z \mid y)$, o de forma equivalente $I(X; Z \mid Y) = 0$).

<!--en:82a7d2dc-->
**Teorema (desigualdad de procesamiento de datos):** Si $X \to Y \to Z$ es una cadena de Markov, entonces
$$I(X; Z) \le I(X; Y)$$
con igualdad si y solo si $I(X; Y \mid Z) = 0$ (es decir, $X \to Z \to Y$ también es una cadena de Markov).

<!--en:d7df146b-->
- **Demostración en dos líneas con la regla de la cadena:** Expandir $I(X; Y, Z)$ en ambos órdenes:
  $$\begin{aligned} I(X; Z) + I(X; Y \mid Z) &= I(X; Y, Z) = I(X; Y) + \underbrace{I(X; Z \mid Y)}_{= 0 \text{ (Markov)}} \\ \implies I(X; Z) &= I(X; Y) - \underbrace{I(X; Y \mid Z)}_{\ge 0} \le I(X; Y) \quad \blacksquare \end{aligned}$$

<!--en:53c747b4-->
- **Estadísticos suficientes:** La igualdad $I(X; T(Y)) = I(X; Y)$ se cumple si y solo si $T(Y)$ conserva todo lo que $Y$ revela sobre $X$ ($p(x \mid y) = p(x \mid T(y))$, p. ej., el número total de caras para el sesgo de una moneda).

<!--en:1c9ffe2f-->
::: {.slide title="Condicionar no es procesar: la sinergia XOR"}

<!--en:af0f3f9e-->
[Cuándo condicionar aumenta la información mutua]{.kicker}

<!--en:8905644d-->
La desigualdad $I(X; Y \mid Z) \le I(X; Y)$ se cumple en una cadena de Markov $X \to Y \to Z$, pero *no* en general. Si $X, Y$ son bits equiprobables independientes y $Z = X \oplus Y$, observar $Z$ eleva su información compartida de $0$ a $\ln 2 = 0.693\text{ nats}$:

<!--en:fefa4e5b-->
::: {.slide title="Qué hacen las capas de una red profunda: información utilizable"}

<!--en:478ba0ba-->
[Interpretación de la DPI en aprendizaje profundo]{.kicker}

<!--en:cc3a9c8e-->
A lo largo de una red prealimentada $Y \to X \to Z_1 \to Z_2 \to \cdots$, la desigualdad de procesamiento de datos garantiza:

<!--en:7c81ec36-->
- **Por qué ayuda la profundidad:** Las capas ocultas no pueden crear nueva información de Shannon, pero desenredan variedades concéntricas (p. ej., $Z_1 = \|X\|_2^2 \in \{1, 4\}$) para que una lectura lineal restringida $\mathcal{V}$ pueda extraer los $\ln 2$ nats completos (**información utilizable**).

<!--en:40185af0-->
::: {.slide title="Desigualdad de Fano: predecir requiere información"}

<!--en:bdb5f4d8-->
[Cota inferior del error de clasificación]{.kicker}

<!--en:a3abf1c7-->
¿Cuánta información mutua $I(X; Y)$ debe contener una entrada $X$ sobre una etiqueta $Y$ de $k$ clases para que *cualquier* clasificador $\hat{Y} = g(X) \in \{1, \ldots, k\}$ alcance una probabilidad de error $P_e = \Pr(\hat{Y} \neq Y)$?

<!--en:d5cf21ad-->
**Teorema (desigualdad de Fano):** Para cualquier valor objetivo $Y$ de $k$ clases y cualquier estimador $\hat{Y} = g(X) \in \{1, \ldots, k\}$ con tasa de error $P_e = \Pr(\hat{Y} \neq Y)$,
$$H_b(P_e) + P_e \log(k - 1) \ge H(Y \mid X) = H(Y) - I(X; Y)$$

<!--en:f6fe6a32-->
- **Intuición de codificación (corregir $\hat{Y}$):** Para reconstruir $Y$ a partir de $\hat{Y}$, se envían $H_b(P_e)$ nats para indicar si $\hat{Y}$ falló, más a lo sumo $\log(k-1)$ nats para señalar cuál de las otras $k-1$ clases ocurrió cuando falló (probabilidad $P_e$).

<!--en:8942ac01-->
::: {.slide title="Demostración en tres pasos de la desigualdad de Fano"}

<!--en:b5050e3a-->
[Indicador de error y regla de la cadena]{.kicker}

<!--en:a5cd4e08-->
Sea $W = \mathbf{1}\{\hat{Y} \neq Y\} \in \{0, 1\}$ el indicador binario de error ($P(W = 1) = P_e$). Desarrollar la entropía condicional $H(W, Y \mid \hat{Y})$ en dos órdenes:

<!--en:72f63103-->
- **Paso 1 ($W$ es una función determinista de $Y$ y $\hat{Y}$):**
  $$H(W, Y \mid \hat{Y}) = H(Y \mid \hat{Y}) + \underbrace{H(W \mid Y, \hat{Y})}_{= 0} = H(Y \mid \hat{Y})$$

<!--en:f3a8d82e-->
- **Paso 2 (desarrollar primero con $W$ y acotar ambos términos):**
  $$H(W, Y \mid \hat{Y}) = \underbrace{H(W \mid \hat{Y})}_{\le H(W) = H_b(P_e)} + \underbrace{H(Y \mid W, \hat{Y})}_{= (1-P_e)\cdot 0 + P_e H(Y \mid W=1, \hat{Y}) \le P_e \log(k-1)}$$

<!--en:1d01ebcc-->
- **Paso 3 (aplicar procesamiento de datos a $Y \to X \to \hat{Y}$):** Como $I(Y; \hat{Y}) \le I(Y; X)$, se tiene $H(Y \mid X) \le H(Y \mid \hat{Y}) \le H_b(P_e) + P_e \log(k - 1)$. $\blacksquare$

<!--en:1adb090d-->
::: {.slide title="Certificado de pérdida de prueba: I(X; Y) ≥ H(Y) − L"}

<!--en:8ea1d6d6-->
[Certificado variacional de Barber-Agakov]{.kicker}

<!--en:9a1ac2c9-->
Mientras que la desigualdad de Fano usa la tasa de error discreta $P_e$, cualquier predictor probabilístico $q(y \mid x)$ con pérdida de entropía cruzada en datos reservados $L = \mathbb{E}_{(x,y) \sim P_{X,Y}}[-\log q(y \mid x)]$ certifica directamente una cota inferior sobre $I(X; Y)$:

<!--en:2e08dc2e-->
::: {.slide title="Las dos curvas de Shannon: capacidad y tasa-distorsión"}

<!--en:ca5d986f-->
[Extremos de la información mutua]{.kicker}

<!--en:3200c44b-->
Los dos límites operativos fundamentales de Shannon para la comunicación y la compresión con pérdida son problemas duales de extremos sobre la información mutua:

<!--en:dbde9b07-->
- **Capacidad del canal (izquierda):** Fijar el canal ruidoso $p(y \mid x)$ y *maximizar* sobre la distribución de entrada del emisor: $C = \max_{p(x)} I(X; Y)$.

<!--en:6371804c-->
- **Tasa-distorsión (derecha):** Fijar la fuente $p(x)$ y *minimizar* sobre el codificador con pérdida $p(\hat{x} \mid x)$ sujeto a un presupuesto de distorsión $D$: $R(D) = \inf_{p(\hat{x} \mid x): \mathbb{E}[d(X, \hat{X})] \le D} I(X; \hat{X})$.

<!--en:59c37705-->
::: {.slide title="Capacidad del canal binario simétrico"}

<!--en:bdc88c69-->
[Maximización sobre distribuciones de entrada]{.kicker}

<!--en:4417ed13-->
En un canal binario simétrico que invierte cada bit transmitido de forma independiente con probabilidad $\delta \in [0, 1]$, cada fila de $p(y \mid x)$ tiene entropía $H_b(\delta)$, por lo que $I(X; Y) = H(Y) - H_b(\delta)$ se maximiza cuando $Y$ (y por tanto $X$) es uniforme ($\tfrac12, \tfrac12$):

<!--en:3e0b5023-->
::: {.slide title="Tasa-distorsión gaussiana: 1 bit reduce a la mitad el error RMS"}

<!--en:ff022d96-->
[Minimización sobre codificadores con pérdida]{.kicker}

<!--en:8a735c16-->
Para una fuente gaussiana $X \sim \mathcal{N}(0, \sigma_X^2)$ con distorsión por error cuadrático $\mathbb{E}[(X - \hat{X})^2] \le D < \sigma_X^2$, la función de tasa-distorsión es:

<!--en:a6b4c083-->
- **Demostración de la cota inferior:**
  $$\begin{aligned} I(X; \hat{X}) &= h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \\ &\ge \tfrac12\log(2\pi e\sigma_X^2) - \tfrac12\log(2\pi e D) = \tfrac12\log(\sigma_X^2/D). \end{aligned}$$

<!--en:dacee9a1-->
- **Cota alcanzada mediante el canal gaussiano aditivo:** Codificar $Z = X + \sigma\epsilon$ y reconstruir la media a posteriori $\hat{X} = \mathbb{E}[X \mid Z] = \frac{\sigma_X^2}{\sigma_X^2 + \sigma^2}Z$:

<!--en:25032209-->
::: {.slide title="El cuello de botella de información como tasa-distorsión"}

<!--en:7785b855-->
[Aprendizaje de representaciones relevantes para la tarea]{.kicker}

<!--en:775cbdfe-->
A lo largo de $Y \to X \to Z$, el **cuello de botella de información** (Tishby et al., 1999) equilibra la tasa de compresión y la información conservada sobre la etiqueta:

<!--en:fe9e26ce-->
- **Identidad de tasa-distorsión:** $I(Y; Z) = I(X; Y) - \mathbb{E}[D_{\textrm{KL}}(p(y \mid x) \| p(y \mid z))]$, y el codificador siempre colapsa ($I(X; Z) = 0$) cuando $\beta \le 1$.

<!--en:18d47a00-->
::: {.slide title="Solución en forma cerrada del cuello de botella gaussiano"}

<!--en:f3999d7e-->
[Frontera cóncava y transición de fase]{.kicker}

<!--en:58bd9e8f-->
Para el par gaussiano bivariado $(X, Y)$ con correlación $\rho = 0.9$ ($I(X; Y) = 0.830\text{ nats}$) y codificador aditivo $Z = X + \sigma\epsilon$, al escribir la tasa $u = I(X; Z) = \tfrac12\log(1 + \sigma^{-2})$ se obtiene la frontera óptima exacta:

<!--en:d5cf71e6-->
- **Curva cóncava en el plano de información:**
  $$I(Y; Z) = -\frac{1}{2}\log\Big(1 - \rho^2\big(1 - e^{-2u}\big)\Big)$$

<!--en:eaafdacf-->
- **Transición de fase en $\beta_c = 1/\rho^2$:** La frontera sale de $(0, 0)$ con pendiente $\frac{dI(Y;Z)}{du}\big|_{u=0} = \rho^2 = 0.81$. Para todo $\beta \le 1/\rho^2 \approx 1.235$, el codificador óptimo **colapsa** ($u^* = 0$).

<!--en:da41a32d-->
- **Punto de operación para $\beta > 1/\rho^2$:**
  $$u^* = \frac{1}{2}\log\frac{\rho^2(\beta - 1)}{1 - \rho^2}$$

<!--en:a5abeba0-->
::: {.slide title="Verificación de la transición de fase del cuello de botella y VIB"}

<!--en:bb361bb0-->
[Búsqueda en cuadrícula y autocodificadores variacionales]{.kicker}

<!--en:3a09721b-->
La búsqueda en cuadrícula sobre $4{,}001$ escalas de ruido $\sigma$ confirma el colapso en $\beta = 1.20$ y la activación en $\beta = 1.25$:

<!--en:a03ce4b3-->
- **Cuello de botella de información variacional (VIB) y los VAE:** Cuando se desconoce $p(z)$, sustituirla por una distribución a priori $r(z) = \mathcal{N}(0, I)$ acota superiormente la tasa mediante $\mathbb{E}_x[D_{\textrm{KL}}(p(z \mid x) \| r(z))] = I(X; Z) + D_{\textrm{KL}}(p(z) \| r(z)) \ge I(X; Z)$, exactamente el regularizador KL de un autocodificador variacional.

<!--en:ec8af6e0-->
::: {.slide title="Repaso de conceptos: canales en cascada, capacidad y cuello de botella"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e140a4fa-->
Resolver estos tres problemas:

<!--en:90ca82e6-->
1. **Dos líneas ruidosas en serie:** Un bit equiprobable $X$ atraviesa un canal de inversión con $\delta_1 = 0.1$ para producir $Y$, y luego $Y$ atraviesa un canal de inversión independiente con $\delta_2 = 0.2$ para producir $Z$. ¿Cuánto valen $I(X; Y)$, $I(X; Z)$, $I(X; Z \mid Y)$ e $I(X; Y \mid Z)$?

<!--en:10a664c4-->
2. **Capacidad del canal binario simétrico:** ¿Por qué un canal binario simétrico (BSC) con probabilidad de inversión $\delta = 1.0$ tiene la misma capacidad ($\ln 2\text{ nats}$) que un canal sin ruido ($\delta = 0$), mientras que con $\delta = 0.5$ la capacidad es $0$?

<!--en:82db2a1b-->
3. **Punto de operación del cuello de botella gaussiano:** Para el par gaussiano con $\rho = 0.9$ ($\rho^2 = 0.81$), calcular la tasa óptima $u^* = I(X; Z)^*$ y la información sobre la etiqueta conservada $I(Y; Z)^*$ con multiplicador de compromiso $\beta = 2$.

<!--en:29b5f4fc-->
::: {.slide title="Repaso de conceptos: canales en cascada, capacidad y cuello de botella (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:61ccedf4-->
1. **Inversiones en cascada:** $I(X; Y) = \ln 2 - H_b(0.1) = 0.368\text{ nats}$. La probabilidad compuesta de inversión es $0.1(0.8) + 0.9(0.2) = 0.26$, por lo que $I(X; Z) = \ln 2 - H_b(0.26) = 0.120\text{ nats}$. Por la cadena de Markov $X \to Y \to Z$, $I(X; Z \mid Y) = 0$, y la regla de la cadena da $I(X; Y \mid Z) = 0.368 - 0.120 = 0.248\text{ nats}$.

<!--en:1c996b23-->
2. **Capacidad del BSC:** $C(\delta) = \ln 2 - H_b(\delta)$. En $\delta = 1$, cada bit se invierte de forma determinista ($H_b(1) = 0$) y al receptor le basta con volver a invertirlo; en $\delta = 0.5$, la salida es una moneda equilibrada independiente de la entrada ($H_b(0.5) = \ln 2 \implies C = 0$).

<!--en:7fa4c5a5-->
3. **Cuello de botella gaussiano en $\beta = 2$:** Como $\beta = 2 > 1/0.81 = 1.235$, se tiene $u^* = \tfrac12\ln\frac{0.81(1)}{0.19} = 0.725\text{ nats}$ e $I(Y; Z)^* = \tfrac12\ln\frac{1}{2(0.19)} = 0.484\text{ nats}$.

<!--en:58236a55-->
::: {.slide title="Resumen: información mutua y cuellos de botella"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:aa4f0aae-->
| Concepto / Teorema | Fórmula matemática | Invariancia / Cota clave | Papel en el aprendizaje profundo |

<!--en:ee62a718-->
| **Información mutua** | $I(X; Y) = D_{\textrm{KL}}(P_{X,Y} \| P_X \otimes P_Y)$ | $I(\phi(X); \psi(Y)) = I(X; Y)$ para biyecciones | Mide dependencias no lineales arbitrarias en nats |

<!--en:b2b0f861-->
| **Información mutua gaussiana** | $I(X; Y) = -\tfrac12\log(1 - \rho^2)$ | Solo depende de la varianza no explicada $1-\rho^2$ | Referencia exacta; diverge cuando $\rho \to \pm 1$ ($Y = X$) |

<!--en:a02b1212-->
| **Información mutua puntual (PMI)** | $\textrm{pmi}(x, y) = \log\frac{p(x,y)}{p(x)p(y)}$ | $\mathbb{E}_{P_{X,Y}}[\textrm{pmi}] = I(X; Y)$; $\mathbb{E}_{P_X\otimes P_Y}[e^{\textrm{pmi}}] = 1$ | Ordenación de colocaciones en NLP; crítico óptimo de Word2Vec e InfoNCE |

<!--en:ee010d62-->
| **Procesamiento de datos (DPI)** | $X \to Y \to Z \implies I(X; Z) \le I(X; Y)$ | La brecha es $I(X; Y \mid Z) \ge 0$ (0 si y solo si es estadístico suficiente) | Las capas no crean información sobre la etiqueta; la hacen linealmente legible |

<!--en:25ba3240-->
| **Fano y certificado de pérdida** | $H_b(P_e) + P_e\log(k-1) \ge H(Y \mid X)$; $I \ge H(Y) - L$ | Válido para cualquier clasificador $\hat{Y} = g(X)$ o modelo $q(y \mid x)$ | Certifica la información mínima de la entrada a partir de la exactitud de prueba o la NLL |

<!--en:b457bcb6-->
| **Capacidad y tasa-distorsión** | $C = \max_{p(x)} I(X; Y)$; $R(D) = \min_{\mathbb{E}d \le D} I(X; \hat{X})$ | BSC: $\ln 2 - H_b(\delta)$; tasa-distorsión gaussiana: $\tfrac12\log(\sigma_X^2/D)$ | Límites fundamentales de canales ruidosos y autocodificadores con pérdida |

<!--en:d145d996-->
| **Cuello de botella de información** | $\min_{p(z\mid x)} I(X; Z) - \beta I(Y; Z)$ | Colapso gaussiano para $\beta \le 1/\rho^2$; tasa VIB $\le \mathbb{E}[D_{\textrm{KL}}(p \| r)]$ | Compresión específica de la tarea; explica el regularizador KL de los VAE |
