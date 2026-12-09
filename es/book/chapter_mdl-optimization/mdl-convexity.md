<!--en:75c07670-->
# Convexidad

<!--en:ff8ee6bf-->
Cuando termina una ejecución de entrenamiento, por lo general solo sabemos una
cosa sobre el punto donde se detuvo: allí la pérdida ya no disminuye. El
descenso de gradiente con un tamaño de paso seguro alcanza de forma fiable un
punto así, donde el gradiente es casi cero
(:numref:`sec_mdl-gradient-based-optimization`), y el método de Newton llega aún
más rápido, incluso cuando el punto estacionario resulta ser un punto de silla
(:numref:`sec_mdl-curvature-methods`). Sin embargo, ninguna de estas dos
garantías indica si existe un punto mucho mejor en algún otro lugar. En esta
sección nos preguntamos cuándo un punto estacionario es en realidad el mejor
punto disponible y con qué rapidez converge a él el descenso de gradiente.

<!--en:3c25e1d1-->
Un sencillo experimento unidimensional muestra que no se trata de una pregunta
ociosa. Supongamos que ejecutamos exactamente el mismo bucle de descenso de
gradiente desde $500$ puntos iniciales aleatorios, primero sobre el cuenco
$f(x) = (x - \tfrac12)^2$ y después sobre el doble pozo inclinado
$\phi(x) = (x^2 - 1)^2 + x/2$. En el cuenco, todas las ejecuciones llegan al
mismo minimizador. En el doble pozo, casi la mitad quedan atrapadas en un valle
menos profundo cuya pérdida se sitúa casi una unidad completa por encima del
mínimo global. Esas ejecuciones atrapadas siguen teniendo gradiente nulo (que es
todo lo que promete una garantía de estacionariedad) y observar solo el
gradiente no da ningún indicio de que exista un valle más profundo cerca.

<!--en:2e54a59c-->
La diferencia entre ambas funciones se reduce a una única propiedad geométrica.
Toda cuerda trazada entre dos puntos del cuenco queda por encima de su gráfica,
mientras que el doble pozo tiene cuerdas que cortan por debajo de la curva. Las
funciones cuyas cuerdas quedan siempre sobre su gráfica o por encima de ella se
denominan *convexas*, y para ellas nuestra pregunta inicial tiene la respuesta
más clara posible: todo mínimo local es un mínimo global. La demostración ocupa
solo tres líneas (:numref:`subsec_mdl-local-global`). Detrás de este resultado
hay un hecho aún más útil: cualquier recta tangente a una función convexa
permanece por debajo de la gráfica en todo el dominio, de modo que la
información local en un solo punto acota la función en todas partes. Al sumar
esta cota tangente a lo largo de los iterados del descenso de gradiente se
obtienen tasas de convergencia válidas desde cualquier punto inicial. Al
promediarla sobre una variable aleatoria se obtiene la desigualdad de Jensen,
una herramienta fundamental en los capítulos de probabilidad y teoría de la
información.

<!--en:7a9de611-->
Aquí abarcamos bastante terreno y no todos los resultados tienen el mismo peso.
Conviene tener muy presentes tres ideas: la cota inferior tangente, el hecho de
que los mínimos locales son globales y la tasa de convergencia lineal del
descenso de gradiente, cuya demostración se apoya en una única desigualdad que
se mantiene incluso cuando falla la convexidad. Empezamos con los conjuntos
convexos y tres criterios equivalentes para las funciones convexas, deducimos
sus principales consecuencias y reunimos un breve cálculo para reconocer
pérdidas convexas. Como las pérdidas de las redes profundas no son convexas,
cerramos preguntándonos qué partes de la teoría siguen aplicándose a ellas. Si
tiene prisa, puede leer las condiciones de la cuerda y de la tangente en la
:numref:`subsec_mdl-three-lenses` y pasar directamente a la
:numref:`subsec_mdl-why-convexity-matters`. Dos ejemplos nos acompañarán a lo
largo de toda la sección: la función cuadrática recurrente del capítulo,
$\tfrac12(x_1^2 + 1000\,x_2^2)$, para medir tasas de convergencia, y el doble
pozo $\phi$, que incumple todos los criterios de convexidad que le aplicamos.

<!--en:3896d366-->
## Conjuntos convexos

<!--en:b850c450-->
Como las funciones convexas se definen a lo largo de segmentos de recta entre
puntos de su dominio, empezamos por los conjuntos a los que pertenecen esos
puntos. El dominio de una pérdida, la región factible de un problema con
restricciones y el conjunto de todos los minimizadores son conjuntos. Por
fortuna, solo necesitamos unas pocas herramientas: una definición, tres familias
estándar de ejemplos y una regla para construir nuevos conjuntos convexos a
partir de otros ya conocidos.

<!--en:21ba3fb9-->
### Definición y ejemplos

<!--en:89f8bc2d-->
Geométricamente, un conjunto es convexo si el segmento de recta que une dos
cualesquiera de sus puntos permanece por completo dentro del conjunto.
Formalmente, un conjunto $C \subseteq \mathbb{R}^d$ de puntos de dimensión $d$
es **convexo** si

<!--en:274230d2-->
A medida que $\theta$ recorre los valores de $1$ a $0$, la combinación
$\theta\mathbf{x} + (1-\theta)\mathbf{y}$ traza el segmento de recta que va de
$\mathbf{x}$ a $\mathbf{y}$. La :numref:`fig_mdl-opt-convex-vs-nonconvex-set`
contrasta un conjunto convexo con una media luna no convexa e ilustra los dos
conjuntos convexos que aparecen con mayor frecuencia en el aprendizaje profundo:
el símplex de probabilidad y un semiespacio.

<!--en:eb0bdfd1-->
![Conjuntos convexos frente a no convexos. Izquierda: un conjunto convexo, donde el segmento entre dos puntos cualesquiera permanece en su interior. Centro: una media luna no convexa, donde una cuerda entre dos de sus puntos sale del conjunto. Derecha: el símplex de probabilidad $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ y un semiespacio $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$, ambos convexos.](../img/mdl-opt-convex-vs-nonconvex-set.svg)

<!--en:f2f3f9c0-->
Para ver qué descarta la definición, consideremos la corona circular
$\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$. Contiene tanto a $(\tfrac32, 0)$
como a $(-\tfrac32, 0)$, pero su punto medio es el origen, que cae en el hueco
central. Un solo punto medio ausente basta para incumplir la
:eqref:`eq_mdl-opt-convex-set`.

<!--en:4fa3d563-->
Tres familias de conjuntos convexos abarcan casi todo lo que encontramos en este
capítulo. En primer lugar, todo hiperplano
$\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ y todo semiespacio
$\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ son convexos porque
$\mathbf{a}^\top\mathbf{x}$ es lineal: un promedio ponderado de dos números
iguales a $b$ (o como máximo iguales a $b$) vuelve a ser igual a $b$ (o como
máximo igual a $b$). En segundo lugar, toda bola de norma
$\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ es convexa por la desigualdad triangular
y la homogeneidad,
$\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$.
Esta única comprobación cubre tanto las bolas $\ell_2$ del decaimiento de pesos
y del recorte de gradientes como las bolas $\ell_1$ de la regularización que
induce dispersidad. En tercer lugar está el símplex de probabilidad
$\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$,
donde $\mathbf{p} \succeq 0$ significa que todos sus elementos son no negativos.
Los pesos de atención, las probabilidades de clase y los pesos de mezcla
pertenecen a $\Delta$, y su convexidad se deduce de inmediato de nuestra
siguiente regla.

<!--en:3df53121-->
### Nuevos conjuntos convexos a partir de otros

<!--en:e068cc9e-->
La intersección de cualquier colección de conjuntos convexos, finita o infinita,
es siempre convexa. Si dos puntos pertenecen a la intersección, pertenecen a
cada conjunto de la colección, por lo que el segmento que los une permanece
dentro de cada conjunto y, en consecuencia, dentro de la intersección.
Intuitivamente, un conjunto convexo no tiene hendiduras, y recortar un conjunto
sin hendiduras con otro conjunto sin hendiduras no puede crear ninguna. Las
uniones, en cambio, no ofrecen esa garantía: $[0,1] \cup [2,3]$ es la unión de
dos intervalos convexos, pero el segmento de $1$ a $2$ sale del conjunto.

<!--en:f6a475ab-->
Esta única regla de intersección certifica de golpe dos conjuntos fundamentales.
El símplex de probabilidad es la intersección de un hiperplano
($\mathbf{1}^\top\mathbf{p} = 1$) con $d$ semiespacios ($-p_i \le 0$), de modo
que es convexo. Del mismo modo, el conjunto de las matrices simétricas
semidefinidas positivas (PSD) es convexo porque es la intersección de infinitos
semiespacios: para cada vector fijo $\mathbf{z}$, la restricción
$\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ es una única desigualdad lineal en
los elementos de $\mathbf{A}$.

<!--en:44646dcb-->
También podemos construir un conjunto convexo desde dentro hacia fuera. La
**envolvente convexa** (convex hull) de un conjunto $S$ es la
colección de todos los promedios ponderados $\sum_i \theta_i \mathbf{x}_i$ de
puntos $\mathbf{x}_i \in S$ con $\theta_i \ge 0$ y $\sum_i \theta_i = 1$. Es un
conjunto convexo y, de hecho, el menor conjunto convexo que contiene a $S$
(ejercicio :exref:`ex_mdl-convexity-prove-jensen-s-finite`). Visto así, el
símplex de probabilidad no es más que la envolvente convexa de los vectores de
la base canónica $\mathbf{e}_1, \ldots, \mathbf{e}_d$: toda distribución de
probabilidad es un promedio ponderado de certezas.

<!--en:533dffd2-->
## Funciones convexas

<!--en:f9e4bff9-->
Así como un conjunto convexo no tiene hendiduras, una función convexa tiene una
gráfica que se curva hacia arriba sin hundirse nunca en un segundo valle.
Desarrollamos ahora tres criterios equivalentes de convexidad (que requieren
cero, una y dos derivadas, respectivamente), seguidos de dos refinamientos: la
convexidad fuerte, que rige la rapidez con la que converge el descenso de
gradiente, y los subgradientes, que permiten tratar pérdidas con vértices. Si
recuerda solo uno de los tres criterios, quédese con el segundo: la cota
inferior tangente es el motor detrás de casi todas las demostraciones de esta
sección.

<!--en:8ef3421c-->
### La condición de la cuerda

<!--en:e91f5187-->
El primer criterio no necesita derivadas, por lo que se aplica con la misma
facilidad al valor absoluto y a la pérdida de bisagra (hinge loss)
que a objetivos suaves. Una función $f : C \to \mathbb{R}$ definida en un
dominio convexo $C$ es **convexa** si su gráfica queda sobre o por debajo de
toda cuerda que une dos de sus puntos:

<!--en:9857a3e8-->
Aquí el lado izquierdo evalúa $f$ en un punto del segmento entre $\mathbf{x}$ y
$\mathbf{y}$, mientras que el lado derecho da la altura de la cuerda recta que
une $(\mathbf{x}, f(\mathbf{x}))$ con $(\mathbf{y}, f(\mathbf{y}))$
directamente encima de ese punto. Comprobemos un caso concreto: para
$f(x) = x^2$ con $x = 0$, $y = 2$ y $\theta = \tfrac12$, la gráfica se sitúa en
$f(1) = 1$, mientras que la cuerda está en
$\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$, y en efecto $1 \le 2$. Para valores
arbitrarios de $x$, $y$ y $\theta$, al desarrollar los cuadrados se ve que la
diferencia de altura entre la cuerda y la gráfica es

<!--en:6fdc76d6-->
Así, $x^2$ es convexa, con una brecha que crece cuadráticamente con la
separación entre los dos puntos. Volveremos a encontrar exactamente esta
expresión en breve como la varianza en la desigualdad de Jensen.

<!--en:ba992571-->
Conviene nombrar de inmediato dos nociones cercanas. Si la desigualdad
(:eqref:`eq_mdl-opt-chord`) es estricta siempre que $\mathbf{x} \neq \mathbf{y}$
y $\theta \in (0, 1)$, decimos que $f$ es **estrictamente convexa**; si $-f$ es
convexa, decimos que $f$ es **cóncava**. Observemos que una función lineal
$f(x) = x$ es convexa (y cóncava), pero no estrictamente convexa, porque toda
cuerda coincide con su gráfica. Observemos también por qué el dominio $C$ debe
ser convexo: sin ese requisito, el punto intermedio
$\theta\mathbf{x} + (1-\theta)\mathbf{y}$ podría ni siquiera pertenecer al
dominio donde está definida $f$.

<!--en:6cff0c2c-->
Las funciones convexas y los conjuntos convexos son dos caras de la misma moneda
geométrica. El **epígrafo** de $f$ es la región sobre y por encima de su
gráfica, $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$. Una función $f$ es convexa
si y solo si su epígrafo es un conjunto convexo, porque una cuerda entre dos
puntos del epígrafo permanece por encima de la gráfica precisamente cuando se
cumple la :eqref:`eq_mdl-opt-chord`. La convexidad también pasa de las funciones
a los conjuntos mediante sus **conjuntos de subnivel**
$\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$: si $f(\mathbf{x}) \le c$ y
$f(\mathbf{y}) \le c$, la desigualdad de la cuerda da de inmediato
$f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$.
Por eso toda restricción de desigualdad $g(\mathbf{x}) \le 0$ con $g$ convexa
delimita automáticamente una región factible convexa. La
:numref:`fig_mdl-opt-epigraph-sublevel`(a) muestra ambos conjuntos para una
parábola.

<!--en:51ced664-->
![Epígrafos y conjuntos de subnivel. (a) El epígrafo de la función convexa $f(x) = \tfrac12 x^2 + \tfrac14$ (sombreado y extendido hacia arriba sin cota) es un conjunto convexo, de modo que la cuerda entre dos cualesquiera de sus puntos permanece en su interior. Al cortar el epígrafo a la altura $c$ y proyectar sobre el eje $x$ se obtiene el conjunto de subnivel $\{f \le c\}$. (b) Todo conjunto de subnivel de $f(x) = \sqrt{|x|}$ es un intervalo, pero el epígrafo no es convexo: el punto medio de la cuerda queda por debajo de la gráfica.](../img/mdl-opt-epigraph-sublevel.svg)

<!--en:cfa27d6b-->
Sin embargo, conviene tener cuidado: el recíproco no se cumple. Todo conjunto de
subnivel de $f(x) = \sqrt{|x|}$ es un intervalo convexo $\{|x| \le c^2\}$, pero
la propia función $f$ no es convexa. En $x = 0$, $y = 1$ y $\theta = \tfrac12$,
la gráfica se sitúa en $\sqrt{1/2} \approx 0.71$, mientras que la cuerda queda
por debajo, en $0.5$ (:numref:`fig_mdl-opt-epigraph-sublevel`(b)).

<!--en:2a5e20d5-->
### Los mínimos locales son globales

<!--en:11cd2ece-->
Sorprendentemente, la condición de la cuerda por sí sola basta para responder a
la pregunta planteada al comienzo. La :numref:`fig_mdl-opt-local-equals-global`
contrasta los dos paisajes: una única cuenca en un objetivo convexo frente a dos
cuencas en competencia en el doble pozo.

<!--en:4d0516ac-->
![(a) En un objetivo convexo, el descenso de gradiente con un paso fijo pequeño alcanza el minimizador global desde cualquiera de los puntos iniciales. (b) En un doble pozo, la misma actualización desde distintos puntos iniciales alcanza mínimos distintos; las cuencas se encuentran en el máximo local.](../img/mdl-opt-local-equals-global.svg)

<!--en:14171149-->
**Proposición (los mínimos locales son globales).** *Si $f$ es convexa en un
conjunto convexo $C$, todo minimizador local de $f$ en $C$ es un minimizador
global.*

<!--en:14a5c097-->
**Demostración.** Sea $\mathbf{x}^\star$ un minimizador local y sea
$\mathbf{y} \in C$ cualquier otro punto. Para $\theta > 0$ suficientemente
pequeño, el punto
$\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ sobre el
segmento hacia $\mathbf{y}$ cae dentro del entorno donde $\mathbf{x}^\star$ es
mínimo. Al combinar la minimalidad local con la desigualdad de la cuerda se
obtiene

<!--en:b27b891b-->
Restamos $(1-\theta)f(\mathbf{x}^\star)$ de ambos lados y dividimos por
$\theta > 0$ para obtener $f(\mathbf{x}^\star) \le f(\mathbf{y})$. $\blacksquare$

<!--en:6c1143fe-->
La imagen geométrica es igual de nítida: si existiera algún punto $\mathbf{y}$
estrictamente mejor en cualquier lugar de $C$, la cuerda desde
$\mathbf{x}^\star$ hacia $\mathbf{y}$ descendería de inmediato, lo que obligaría
a la gráfica a situarse por debajo de $f(\mathbf{x}^\star)$ arbitrariamente
cerca de $\mathbf{x}^\star$, en contradicción con la minimalidad local.

<!--en:f62d9851-->
Ejecutemos ahora el experimento del comienzo para ver cómo se manifiesta
numéricamente la proposición. Aplicamos el mismo bucle de descenso de gradiente
(tamaño de paso $0.05$, $600$ pasos) tanto al cuenco $(x - \tfrac12)^2$ como al
doble pozo $\phi$, a partir de los mismos $500$ puntos muestreados de forma
uniforme en $[-1.5, 1.5]$. Como el paso es pequeño, cada iterado desciende sin
saltar sobre la cresta central, de modo que una ejecución en $\phi$ debería caer
en el pozo situado en su propio lado del máximo local. Calculamos ese máximo
local como una raíz de $\phi'(x) = 4x^3 - 4x + \tfrac12$ y comprobamos si la
fracción de puntos iniciales a su derecha coincide con la fracción de
ejecuciones que terminan en el pozo derecho, menos profundo.

<!--en:46aa4227-->
En el cuenco, las $500$ ejecuciones convergen a $x = 0.5$ salvo redondeo
numérico. En el doble pozo, las ejecuciones se dividen limpiamente en dos
grupos: uno en $x \approx -1.0575$ con $\phi \approx -0.515$, y otro en
$x \approx 0.9304$ con $\phi \approx 0.483$, casi una unidad completa peor. El
máximo local que separa las dos cuencas se sitúa en $x \approx 0.127$, por lo
que una fracción $(1.5 - 0.127)/3 \approx 0.458$ de los puntos iniciales
uniformes cae a su derecha. En distintas realizaciones aleatorias, la proporción
observada oscila a unos pocos puntos porcentuales de $46\%$, en concordancia con
la predicción salvo el ruido de muestreo de $500$ puntos iniciales.

<!--en:8ec25432-->
Ambos experimentos ejecutaron exactamente el mismo optimizador; solo cambió el
objetivo. La convexidad elimina la segunda cuenca, aunque por sí sola no
garantiza que el descenso de gradiente alcance el minimizador: para ello siguen
haciendo falta la suavidad y un tamaño de paso seguro, como en la
:numref:`subsec_mdl-gd-smoothness`.

<!--en:a849caf9-->
### La condición de primer orden

<!--en:65c97375-->
La condición de la cuerda tiene la virtud de no necesitar derivadas, pero las
demostraciones de optimización se construyen con gradientes. Cuando $f$ es
diferenciable, la convexidad adopta una forma equivalente de primer orden: el
hiperplano tangente en cualquier punto es un *subestimador global* de la
función,

<!--en:84f06534-->
Comprobémoslo en $f(x) = x^2$ para $x = 1$: la recta tangente es
$1 + 2(y - 1) = 2y - 1$, y la diferencia vertical entre la gráfica y la tangente
es $y^2 - (2y - 1) = (y - 1)^2 \ge 0$ para todo $y$. Detengámonos a apreciar lo
fuerte que es la :eqref:`eq_mdl-opt-first-order`: un único gradiente, calculado
en un solo punto $\mathbf{x}$, acota $f$ por debajo en cualquier otro punto del
dominio. Casi todas las demostraciones del resto de esta sección se apoyan en
esta sola desigualdad. La :numref:`fig_mdl-opt-chord-above-graph` coloca los dos
primeros criterios lado a lado: las cuerdas quedan por encima de la gráfica,
mientras que las tangentes quedan por debajo.

<!--en:992465aa-->
![Dos condiciones equivalentes. (a) La cuerda que une dos puntos de la gráfica queda por encima de esta: $f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$. (b) La tangente en cualquier punto queda por debajo de la gráfica: $f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$.](../img/mdl-opt-chord-above-graph.svg)

<!--en:995af2b5-->
### La condición de segundo orden

<!--en:237024ae-->
Para objetivos suaves, la forma más rápida de verificar la convexidad suele ser
un criterio matricial. Cuando $f$ es dos veces diferenciable en un dominio
convexo **abierto** $C$, $f$ es convexa si y solo si su hessiana es semidefinida
positiva en todo punto:

<!--en:767c0037-->
En una dimensión esto se reduce a la conocida regla del cálculo $f''(x) \ge 0$:
la curva se dobla hacia arriba. En $d$ dimensiones indica que todo corte
unidimensional que pasa por $\mathbf{x}$ se curva hacia arriba, ya que
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ es la segunda derivada
de $f$ a lo largo de la recta en la dirección $\mathbf{v}$
(:numref:`sec_mdl-multivariable_calculus`).

<!--en:11f5ca83-->
Este criterio matricial resuelve de inmediato tres ejemplos fundamentales. En
primer lugar, una función cuadrática
$\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$
con $\mathbf{A}$ simétrica tiene hessiana constante $\mathbf{A}$, por lo que es
convexa si y solo si $\mathbf{A} \succeq 0$. En segundo lugar, la pérdida de
mínimos cuadrados $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ para una
matriz de diseño $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ ejemplos, $d$
pesos) tiene hessiana $\mathbf{X}^\top \mathbf{X}$; dado que
$\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$
para todo $\mathbf{v}$, los mínimos cuadrados son siempre convexos
(:numref:`subsec_mdl-psd`). En tercer lugar, las funciones escalares $e^x$,
$-\log x$ y $x \log x$ son todas convexas en sus dominios, ya que sus segundas
derivadas $e^x$, $1/x^2$ y $1/x$ son positivas en todo punto.

<!--en:16be4dec-->
¿Por qué insistimos en que el dominio $C$ sea abierto? En un dominio de menor
dimensión, solo importan las direcciones que permanecen dentro de $C$: por
ejemplo, $x^2 - y^2$ es convexa al restringirla a la recta $y = 0$, aunque su
hessiana bidimensional completa sea indefinida.

<!--en:cd477d12-->
Comprobamos ahora que los tres criterios caracterizan exactamente la misma clase
de funciones. La demostración consta de cuatro partes breves, y la segunda es la
que conviene recordar: al aplicar la cota tangente en el punto *intermedio* de
una cuerda los términos de gradiente se cancelan, el mismo truco que usaremos
para demostrar la desigualdad de Jensen.

<!--en:986a4d51-->
**Proposición (las tres caracterizaciones coinciden).** *Sea $f$ diferenciable
en un dominio convexo abierto $C$. Entonces la condición de la cuerda
(:eqref:`eq_mdl-opt-chord`) y la condición de primer orden
(:eqref:`eq_mdl-opt-first-order`) son equivalentes. Si $f$ es dos veces
diferenciable, ambas equivalen a $\nabla^2 f(\mathbf{x}) \succeq 0$ en $C$.*

<!--en:e4bcfe29-->
**Demostración.** *(Cuerda $\Rightarrow$ primer orden.)* Fijamos
$\mathbf{x}, \mathbf{y} \in C$ y $\theta \in (0, 1]$. Aplicamos la desigualdad
de la cuerda en el punto intermedio
$\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$, restamos $f(\mathbf{x})$ de
ambos lados y dividimos por $\theta$:

<!--en:d53a5641-->
Al hacer tender $\theta \downarrow 0$, el lado izquierdo converge a la derivada
direccional $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$, con lo que se
obtiene la :eqref:`eq_mdl-opt-first-order`.

<!--en:e0c7e4fb-->
*(Primer orden $\Rightarrow$ cuerda.)* Tomamos
$\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ y aplicamos la cota
inferior tangente en $\mathbf{z}$ dos veces, una hacia cada extremo:

<!--en:82d30ac3-->
Multiplicamos la primera desigualdad por $\theta$ y la segunda por $1 - \theta$,
y las sumamos. Los términos lineales se combinan en
$\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$,
lo que da la :eqref:`eq_mdl-opt-chord`.

<!--en:477e3ca3-->
*(Segundo orden $\Rightarrow$ primer orden.)* Restringimos $f$ al segmento entre
$\mathbf{x}$ y $\mathbf{y}$ mediante
$g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$. Su segunda derivada es
$g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$.
Por el teorema de Taylor con resto de Lagrange
(:numref:`sec_mdl-single_variable_calculus`),
$g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$ para algún $\tau \in (0, 1)$. Al
descartar el resto no negativo se obtiene la :eqref:`eq_mdl-opt-first-order`.

<!--en:9e1372f8-->
*(Primer orden $\Rightarrow$ segundo orden.)* Supongamos por contradicción que
$\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$ para algún
$\mathbf{x} \in C$ y alguna dirección $\mathbf{v}$. Al desarrollar $f$ a lo
largo de $\mathbf{v}$ obtenemos

<!--en:27160f2f-->
Para $t > 0$ suficientemente pequeño, el término cuadrático negativo domina al
resto $o(t^2)$, de modo que $f(\mathbf{x} + t\mathbf{v})$ cae estrictamente por
debajo del valor tangente $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$,
en contradicción con la :eqref:`eq_mdl-opt-first-order`. $\blacksquare$

<!--en:ef309e68-->
### Comprobación numérica de los tres criterios

<!--en:1d016cbd-->
Pongamos a prueba numéricamente los tres criterios en dos pérdidas: el objetivo
de mínimos cuadrados $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$
con $n = 20$ ejemplos aleatorios y $d = 2$ pesos, y el doble pozo $\phi$ del
experimento inicial. Para los mínimos cuadrados ya conocemos las fórmulas
exactas de las violaciones: al desarrollar los cuadrados como hicimos para $x^2$,
la brecha de la cuerda (gráfica menos cuerda) es
$-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$ y la brecha
de la tangente (tangente menos gráfica) es
$-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$, ambas no positivas. Para
cada pérdida, el siguiente código muestrea $1{,}000$ cuerdas y tangentes
aleatorias en $[-1.5, 1.5]^d$, informa de la mayor violación de cada tipo y
comprueba el menor valor propio de la hessiana entre los puntos muestreados.

<!--en:8db38376-->
En los mínimos cuadrados, ninguna cuerda muestreada cae por debajo de la gráfica,
ninguna tangente sube por encima de ella y los valores propios de la hessiana
permanecen positivos, tal como predijo el álgebra. El doble pozo falla las tres
comprobaciones: su peor cuerda pasa casi una unidad por debajo de la gráfica
entre puntos de los dos valles, sus tangentes atraviesan la curva y su segunda
derivada desciende cerca de $-4$ en la cresta central, donde $\phi''(0) = -4$.
Observemos, sin embargo, una asimetría entre los criterios. El muestreo
aleatorio puede *refutar* la convexidad (una sola cuerda que viole la condición
es un contraejemplo completo para $\phi$), pero nunca puede *demostrarla*; para
los mínimos cuadrados solo dejó de encontrar violaciones. Lo que demuestra la
convexidad en mínimos cuadrados es el criterio de la hessiana, porque
$\mathbf{X}^\top \mathbf{X}$ es la misma matriz PSD en todo $\mathbf{w}$.

<!--en:f2f22fcf-->
### Convexidad estricta y convexidad fuerte

<!--en:a6b7b66f-->
La convexidad simple aún permite tramos arbitrariamente planos, y en un tramo
plano el descenso de gradiente puede avanzar con lentitud arbitraria. Para
garantizar una convergencia rápida, necesitamos una curvatura acotada por encima
de cero en todo punto. Tres funciones sencillas ilustran la jerarquía, que
muestra la :numref:`fig_mdl-opt-convexity-hierarchy`(a). La recta $f(x) = x$ es
convexa pero no estrictamente convexa, porque sus cuerdas coinciden con su
gráfica. La función cuártica $x^4$ es estrictamente convexa (su segunda derivada
$12x^2$ solo se anula en $0$, por lo que su pendiente crece estrictamente en
todo punto), pero $f''(0) = 0$ la deja completamente plana en el minimizador. La
cuadrática $x^2$, en cambio, tiene curvatura constante $f''(x) = 2$ en todo
punto.

<!--en:ffcfe37f-->
La convexidad fuerte convierte esta observación en una cota cuantitativa. Para
$\mu > 0$, una función $f$ es **$\mu$-fuertemente convexa** si al restarle una
cuadrática de curvatura $\mu$ queda una función convexa; es decir, si
$h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ es convexa.
Cuando $f$ es diferenciable, aplicar la condición de primer orden a $h$ (cuyo
gradiente es $\nabla f(\mathbf{x}) - \mu\mathbf{x}$) y usar la identidad
$\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$
produce la desigualdad equivalente

<!--en:a585a5b1-->
Geométricamente, la gráfica de $f$ no solo debe quedar por encima de su recta
tangente en $\mathbf{x}$, sino por encima de una parábola de curvatura $\mu$
tangente a ella en ese punto. Aplicar la condición de segundo orden a $h$ da el
criterio matricial: una función $f$ dos veces diferenciable es
$\mu$-fuertemente convexa si y solo si $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$
en todo punto, donde $\mathbf{I}$ es la matriz identidad. Así, $x^2$ es
$2$-fuertemente convexa, mientras que $x^4$ no es fuertemente convexa en ningún
entorno de $0$ porque $f''(0) = 0 < \mu$ para todo $\mu > 0$. Observemos también
una ventaja práctica: añadir la penalización ridge
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a cualquier pérdida convexa hace que la
suma sea de inmediato $\lambda$-fuertemente convexa, porque al restar
$\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ se recupera la pérdida convexa original. El
decaimiento de pesos no solo reduce los parámetros; también garantiza la
convexidad fuerte.

<!--en:93c9238c-->
![(a) Convexa, estrictamente convexa y fuertemente convexa: $x$ tiene cuerdas sobre su gráfica, $x^4$ es plana en el origen y $x^2$ se curva en todo punto. (b) Una función $\mu$-fuertemente convexa y $L$-suave, aquí $f(x)=\tfrac12x^2+3\log\cosh x$, queda entre dos parábolas tangentes en $x_0=1$, con curvaturas $\mu=1$ y $L=4$; su cociente es $\kappa$.](../img/mdl-opt-convexity-hierarchy.svg)

<!--en:d5ffa2c7-->
La convexidad fuerte es la contrapartida natural de la suavidad. Recordemos de
la :numref:`subsec_mdl-gd-smoothness` que $f$ es **$L$-suave** cuando su
gradiente es $L$-Lipschitz,
$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$;
para una función convexa dos veces diferenciable, esto significa
$\nabla^2 f \preceq L\mathbf{I}$. La suavidad coloca un techo cuadrático por
encima de la gráfica,
$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$,
mientras que la convexidad fuerte coloca un suelo cuadrático
(:eqref:`eq_mdl-opt-strong-convexity`) por debajo. Juntas encierran a $f$ entre
dos parábolas tangentes de curvaturas $\mu$ y $L$, como ilustra la
:numref:`fig_mdl-opt-convexity-hierarchy`(b) para
$f(x) = \tfrac12 x^2 + 3\log\cosh x$, cuya segunda derivada
$f''(x) = 1 + 3/\cosh^2 x$ varía entre $\mu = 1$ y $L = 4$.

<!--en:fed5d6cb-->
El cociente $\kappa = L/\mu$ es el **número de condición**, que generaliza el
cociente de valores propios que vimos para las cuadráticas en la
:numref:`subsec_mdl-quadratic-model`. En nuestra cuadrática de referencia
$\tfrac12(x_1^2 + 1000\,x_2^2)$, las curvaturas extremas son $\mu = 1$ y
$L = 1000$, lo que da $\kappa = 10^3$.

<!--en:c8455b4b-->
### Subgradientes

<!--en:69d13674-->
Pérdidas importantes como la norma $\ell_1$ $\|\mathbf{x}\|_1$ y la pérdida de
bisagra $\max(0, 1 - z)$ tienen vértices agudos donde no existe gradiente y la
:eqref:`eq_mdl-opt-first-order` no puede escribirse tal cual. En lugar de
renunciar a la cota tangente, conservamos la *función* que cumplía el gradiente
(proporcionar un subestimador lineal global) y la convertimos en una definición.
Un vector $\mathbf{g}$ es un **subgradiente** de $f$ en $\mathbf{x}$ si

<!--en:46e4a657-->
El conjunto de todos los subgradientes en $\mathbf{x}$ se denomina
**subdiferencial** y se denota $\partial f(\mathbf{x})$. Allí donde una función
convexa $f$ es diferenciable, el subdiferencial se reduce a un único vector,
$\{\nabla f(\mathbf{x})\}$. En un vértice, sin embargo, se abre en abanico en
todo un conjunto de pendientes de soporte (:numref:`fig_mdl-opt-subgradient-fan`).
Para $f(x) = |x|$ en $x = 0$, toda pendiente $g \in [-1, 1]$ satisface
$|y| \ge g y$ para todo $y$, por lo que $\partial f(0) = [-1, 1]$; de manera
análoga, para la pérdida de bisagra $\max(0, 1 - z)$ en el punto anguloso
$z = 1$, obtenemos $\partial f(1) = [-1, 0]$.

<!--en:1c09a385-->
![En el punto anguloso de $f(x) = |x|$ el gradiente no existe, pero el subdiferencial es un conjunto: cada pendiente $g \in \left(-1, 1\right)$ define una recta de soporte por debajo de la V, y las dos pendientes extremas $\pm 1$ coinciden con las propias ramas, de modo que $\partial f(0)$ es todo el intervalo de $-1$ a $1$. El elemento de pendiente cero (en naranja) es el certificado de optimalidad $0 \in \partial f(0)$: el vértice es un mínimo certificado sin diferenciabilidad.](../img/mdl-opt-subgradient-fan.svg)

<!--en:656c7b8d-->
Esto proporciona de inmediato un criterio de optimalidad sin derivadas:
$\mathbf{x}^\star$ minimiza $f$ si y solo si
$\mathbf{0} \in \partial f(\mathbf{x}^\star)$. La demostración es una tautología
de una sola línea: al poner $\mathbf{g} = \mathbf{0}$ en la
:eqref:`eq_mdl-opt-subgradient` se obtiene
$f(\mathbf{y}) \ge f(\mathbf{x}^\star)$ para todo $\mathbf{y}$, que es
literalmente la definición de un minimizador global.

<!--en:e58b5bd5-->
¿Posee siempre una función convexa un subgradiente? En todo punto interior de su
dominio, sí, un hecho en el que nos apoyaremos para demostrar la desigualdad de
Jensen. En una dimensión el motivo es elemental. Para tres puntos cualesquiera
$a < b < c$ en un intervalo abierto donde $f$ es convexa, reordenar la
desigualdad de la cuerda en $b$ da

<!--en:c948b032-->
lo que significa que las pendientes de las cuerdas son no decrecientes de
izquierda a derecha. En consecuencia, el cociente de diferencias
$q(x) = (f(x) - f(x_0))/(x - x_0)$ en cualquier punto interior $x_0$ es no
decreciente en $x$, de modo que sus límites laterales (las derivadas por la
izquierda y por la derecha $f'_-(x_0) \le f'_+(x_0)$) existen y son finitos.
Toda pendiente $g \in [f'_-(x_0), f'_+(x_0)]$ es un subgradiente: para $y > x_0$
tenemos $q(y) \ge f'_+(x_0) \ge g$, que se reescribe como
$f(y) \ge f(x_0) + g(y - x_0)$, y el caso $y < x_0$ es simétrico.

<!--en:4db7a88a-->
La misma garantía se extiende a $d$ dimensiones: en todo punto interior de su
dominio, una función convexa tiene al menos un subgradiente, de modo que siempre
cabe un hiperplano de soporte por debajo de su gráfica
(:citet:`Rockafellar.1970`; :citet:`Boyd.Vandenberghe.2004`, sección 2.5).
Usaremos este resultado sin demostración. Conviene tener presente, no obstante,
que como dirección de búsqueda un subgradiente es mucho más débil que un
gradiente verdadero: avanzar a lo largo de $-\mathbf{g}$ no tiene por qué
reducir $f$ (en el mínimo $x = 0$ de $|x|$, el subgradiente válido $g = \tfrac12$
lleva el punto a $-\eta/2$ y aumenta la pérdida). Por esa razón, el método de
subgradiente requiere tamaños de paso decrecientes y converge lentamente, con un
error que solo disminuye como $1/\sqrt{k}$.

<!--en:06502333-->
## Consecuencias de la convexidad

<!--en:e1c57cd9-->
El resto de este libro se apoya en tres consecuencias fundamentales de la convexidad, y las tres brotan de una misma fuente geométrica: una recta o un hiperplano de soporte que acota la función por debajo en todo su dominio. Al promediar esa cota sobre una variable aleatoria se obtiene la desigualdad de Jensen. Al evaluarla en un punto estacionario se certifica la optimalidad global, lo que refuerza lo que dedujimos en la :numref:`subsec_mdl-local-global` solo a partir de la condición de la cuerda. Al sumarla a lo largo de los pasos del descenso de gradiente, transforma el progreso local en tasas de convergencia globales. La desigualdad de Jensen es independiente, de modo que si lee este capítulo únicamente por la optimización, puede pasar directamente a la subsección siguiente.

<!--en:89da2f99-->
### Desigualdad de Jensen

<!--en:7cef0fc3-->
Las pérdidas esperadas, las log-verosimilitudes promedio y las divergencias KL plantean la misma pregunta básica: ¿cómo se compara una función de un promedio con el promedio de la función? El ejemplo más sencillo de dos puntos muestra en qué sentido apunta la desigualdad. Sea $Z$ una variable aleatoria que toma los valores $0$ y $2$ con probabilidad $\tfrac12$ cada uno, y sea $f(x) = x^2$. Al evaluar $f$ en la media se obtiene $f(\mathbb{E}[Z]) = f(1) = 1$, mientras que al promediar $f$ sobre los resultados se obtiene $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$. La diferencia de $1$ es la varianza de $Z$; de hecho, para $f(x) = x^2$, la diferencia $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ es siempre la varianza. Volvamos a la :numref:`fig_mdl-opt-chord-above-graph`(a): la desigualdad de la cuerda hace exactamente esta comparación para una distribución de dos puntos con pesos $\theta$ y $1 - \theta$, y la brecha $\theta(1-\theta)(x - y)^2$ que calculamos antes para $x^2$ es la varianza de esa distribución.

<!--en:865080bc-->
Nada en este argumento se limita a dos puntos. Al aplicar la :eqref:`eq_mdl-opt-chord` por inducción (ejercicio :exref:`ex_mdl-convexity-prove-jensen-s-finite`) se obtiene la forma finita

<!--en:1c0a0085-->
Como los pesos no negativos que suman uno definen una distribución de probabilidad discreta sobre los puntos $\mathbf{x}_i$, la generalización natural sustituye el promedio finito por una esperanza arbitraria.

<!--en:ec16afbb-->
**Proposición (desigualdad de Jensen).** *Sea $f$ convexa en un conjunto convexo $C \subseteq \mathbb{R}^d$, y sea $\mathbf{Z}$ un vector aleatorio con valores en $C$, tal que $\mathbb{E}\|\mathbf{Z}\| < \infty$ y su media $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ pertenece al interior de $C$. Entonces*

<!--en:3485b54c-->
*Si $f$ es estrictamente convexa, la igualdad se cumple si y solo si $\mathbf{Z} = \mathbf{m}$ con probabilidad uno.*

<!--en:4cb30ec0-->
**Demostración.** Como $\mathbf{m}$ pertenece al interior de $C$, $f$ tiene al menos un subgradiente $\mathbf{g} \in \partial f(\mathbf{m})$. El hiperplano de soporte en $\mathbf{m}$ acota $f$ para todos los resultados a la vez: por la :eqref:`eq_mdl-opt-subgradient`,

<!--en:7ff0f251-->
Tomemos ahora la esperanza en ambos lados. Como $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$, el término lineal se anula y queda $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$. Cuando $f$ es estrictamente convexa, este hiperplano de soporte toca la gráfica *únicamente* en $\mathbf{m}$: si también la tocara en algún $\mathbf{x} \neq \mathbf{m}$, la convexidad estricta obligaría a que $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$, lo que situaría la gráfica estrictamente por debajo del hiperplano de soporte en el punto medio, una contradicción. Por consiguiente, la desigualdad puntual es estricta siempre que $\mathbf{Z} \neq \mathbf{m}$, de modo que la igualdad en esperanza obliga a que $\mathbf{Z} = \mathbf{m}$ con probabilidad uno. $\blacksquare$

<!--en:8ec1afc7-->
Como ventaja adicional, la misma cota puntual muestra que $f(\mathbf{Z})$ está acotada inferiormente por una variable aleatoria integrable, por lo que $\mathbb{E}[f(\mathbf{Z})]$ está siempre bien definida (posiblemente $+\infty$, caso en el cual la desigualdad se cumple trivialmente). En términos sencillos, dispersar una variable aleatoria sin cambiar su media solo puede aumentar el valor esperado de una función convexa. Para una función cóncava $f$, la desigualdad se invierte: $\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$.

<!--en:12ebdb6d-->
En el aprendizaje automático, la aplicación más frecuente de la desigualdad de Jensen consiste en demostrar que la divergencia KL nunca es negativa; en la :numref:`sec_mdl-information_theory` este mismo resultado aparece como la desigualdad de Gibbs.

<!--en:9f86bada-->
**Corolario (no negatividad de la divergencia KL).** *Para distribuciones de probabilidad $p$ y $q$ sobre un mismo alfabeto finito, con $q(x) > 0$ siempre que $p(x) > 0$,*

<!--en:3dbf6202-->
*con igualdad si y solo si $p = q$.*

<!--en:5e9dad9b-->
**Demostración.** Extraigamos $Z \sim p$ y apliquemos la desigualdad de Jensen a la función estrictamente convexa $-\log$ y a la variable aleatoria positiva $R = q(Z)/p(Z)$:

<!--en:3c3d5ca9-->
donde el último paso utiliza $\sum_{x : p(x) > 0} q(x) \le 1$. Por la condición de igualdad de la desigualdad de Jensen, la igualdad se cumple si y solo si $R$ es constante con probabilidad uno y $q$ no asigna masa fuera del soporte de $p$; es decir, $q = c\,p$ con $c = 1$. $\blacksquare$

<!--en:b001c2ef-->
Al aplicar la misma idea a la función cóncava $\log$ se obtiene la clásica **desigualdad entre la media aritmética y la geométrica**: para cualesquiera números positivos $x_1, \ldots, x_N$, la concavidad da $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$, y al aplicar la exponencial a ambos lados se obtiene

<!--en:7a07b059-->
con igualdad si y solo si todos los $x_i$ son iguales, ya que $\log$ es estrictamente cóncava. Del mismo modo, la cota inferior de la evidencia (ELBO) de la :numref:`sec_mdl-latent-em-elbo`, que acota inferiormente el logaritmo de una esperanza, es otra aplicación directa de la desigualdad de Jensen a $\log$.

<!--en:5f110595-->
Comprobemos numéricamente tanto la brecha de Jensen como el caso de igualdad de la divergencia KL. Primero, para $Z \sim \mathcal{N}(0, 1)$ y $f(x) = e^x$, podemos calcular ambos lados en forma cerrada ($\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ frente a $e^{\mathbb{E}[Z]} = 1$) y ver hasta qué punto se aproximan las estimaciones de Monte Carlo. Segundo, al mezclar $q$ con $p$ mediante $(1 - \varepsilon)p + \varepsilon q$, ¿con qué rapidez se anula la divergencia KL: linealmente en $\varepsilon$ o más deprisa?

<!--en:1ca47878-->
Los promedios de Monte Carlo se sitúan en torno a $1.65$ frente a $1.00$; extraer más muestras reduce el ruido de estimación, pero la brecha estructural de Jensen permanece fija. En el experimento de KL, la divergencia se anula mucho más rápido que $\varepsilon$: cada reducción de $\varepsilon$ en un factor de diez divide la mediana de la divergencia aproximadamente por cien. El desarrollo del logaritmo explica por qué: $D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$ una vez que $\varepsilon\,q(x)/p(x)$ es pequeño para todo $x$. (Los pares en los que $p$ asigna una probabilidad diminuta a algún símbolo son los últimos en entrar en este régimen cuadrático; por eso mostramos la mediana en lugar del máximo.) La convergencia hacia la igualdad es cuadrática, y la igualdad solo se alcanza en el límite $q \to p$.

<!--en:5a805be6-->
### Mínimos locales y globales

<!--en:ef4ab970-->
Ya demostramos que todo mínimo local de una función convexa es global (:numref:`subsec_mdl-local-global`). Tres propiedades complementarias se deducen con la misma facilidad, cada una en una sola línea. Primero, el conjunto de todos los minimizadores globales es convexo: si tanto $\mathbf{x}$ como $\mathbf{y}$ alcanzan el valor mínimo $f^\star$, la desigualdad de la cuerda obliga a que todo punto entre ambos tenga un valor menor o igual que $f^\star$. Segundo, para una función convexa diferenciable $f$ en un conjunto abierto, $\nabla f(\mathbf{x}) = \mathbf{0}$ implica de inmediato que $f(\mathbf{x}) = f^\star$, pues la condición de primer orden con gradiente nulo establece $f(\mathbf{y}) \ge f(\mathbf{x})$ para todo $\mathbf{y}$. Tercero, un gradiente pequeño garantiza una brecha de suboptimidad pequeña: al evaluar la condición de primer orden en un minimizador $\mathbf{x}^\star$ se obtiene $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$. Así, el resultado de estacionariedad de la :numref:`subsec_mdl-gd-smoothness` (que el descenso de gradiente con $\eta = 1/L$ lleva a cero la menor norma del gradiente) se convierte, para objetivos convexos, en una garantía sobre el propio *valor de la pérdida*, siempre que los iterados permanezcan a una distancia acotada de $\mathbf{x}^\star$. En la :numref:`subsec_mdl-convergence-rates` demostraremos que así ocurre y determinaremos la tasa exacta.

<!--en:d8e6b35a-->
Conviene tener presentes dos aspectos que la convexidad simple *no* garantiza: el minimizador no tiene por qué ser único (una función convexa puede ser plana a lo largo de todo un segmento) y ni siquiera tiene por qué existir ($e^x$ tiende a $0$ cuando $x \to -\infty$ sin alcanzarlo nunca). La convexidad estricta descarta los minimizadores múltiples, y la convexidad fuerte garantiza tanto la existencia como la unicidad.

<!--en:f07bf119-->
**Proposición (unicidad).** *Una función $f$ estrictamente convexa tiene a lo sumo un minimizador. Una función $f$ continua y $\mu$-fuertemente convexa en un conjunto convexo cerrado no vacío $C$ con interior no vacío tiene exactamente uno.*

<!--en:10ba11d5-->
**Demostración.** Supongamos que $\mathbf{x} \neq \mathbf{y}$ fueran ambos minimizadores globales con valor $f^\star$. Por la desigualdad estricta de la cuerda en $\theta = \tfrac12$, su punto medio cumpliría $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$, una contradicción. Como la convexidad fuerte implica la convexidad estricta, solo queda demostrar la existencia. Lo hacemos para una función diferenciable $f$ en $C = \mathbb{R}^d$, que cubre las pérdidas sin restricciones de este libro; el caso general sigue los mismos pasos con un subgradiente de $f - \tfrac{\mu}{2}\|\cdot\|^2$ en un punto interior de $C$. Fijemos cualquier punto inicial $\mathbf{x}_0$. En la :eqref:`eq_mdl-opt-strong-convexity`, el término lineal es al menos $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$, de modo que $f(\mathbf{y}) > f(\mathbf{x}_0)$ siempre que $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$. Por tanto, el conjunto de subnivel $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ está acotado, y la continuidad de $f$ asegura que es cerrado. Toda función continua en un conjunto no vacío, cerrado y acotado alcanza su mínimo, y el mínimo en este conjunto de subnivel es automáticamente el mínimo global en $\mathbb{R}^d$. $\blacksquare$

<!--en:53e948e4-->
Las hipótesis técnicas sobre $C$ y la continuidad solo excluyen funciones patológicas que dan un salto hacia arriba en la frontera de su dominio, algo que nunca ocurre en las pérdidas de este libro. En cambio, la inexistencia de minimizador de $e^x$ sí aparece en el aprendizaje automático real: el ejercicio :exref:`ex_mdl-convexity-minimizer-existence` la relaciona directamente con la regresión logística sobre datos linealmente separables.

<!--en:268ca032-->
### Tasas de convergencia

<!--en:ff0caaf1-->
La convexidad indica *dónde* se detiene el descenso de gradiente, pero no *con qué rapidez* llega allí; y en cuanto a velocidad, la convexidad simple promete sorprendentemente poco. Comparemos $f(x) = x^2$ y $f(x) = x^4$: ambas son estrictamente convexas con minimizador único $0$, pero solo $x^2$ es fuertemente convexa. Ejecutemos exactamente el mismo bucle de descenso de gradiente ($\eta = \tfrac18$, desde $x_0 = 1$) sobre ambas funciones durante $10^4$ pasos y observemos lo distinto que se comportan.

<!--en:b0ddb527-->
El contraste es llamativo. En $x^2$, cada paso multiplica el iterado por un factor constante $1 - 2\eta = 0.75$, lo que lo lleva por debajo de $10^{-6}$ en apenas $49$ pasos; la pérdida cae fuera del borde inferior de la gráfica casi de inmediato. En $x^4$, en cambio, cada paso multiplica $x_k$ por $1 - 4\eta x_k^2$, un factor de contracción que se acerca cada vez más a $1$ a medida que el iterado se aproxima al valle plano en $0$. Los productos impresos $x_k\sqrt{k}$ se estabilizan cerca de $1$, lo que muestra que $x_k$ decrece solo como $1/\sqrt{k}$ y sigue en $0.01$ después de $10{,}000$ pasos. En una gráfica log-log, la brecha de pérdida $x_k^4$ traza por tanto una recta de pendiente $-2$. La convexidad estricta descarta los minimizadores múltiples, pero no puede garantizar una convergencia rápida; una tasa geométrica exige $\mu > 0$.

<!--en:ccc25186-->
Las dos proposiciones siguientes dan a este contraste un alcance completamente general: toda función suave y fuertemente convexa converge geométricamente como $x^2$, mientras que sin $\mu > 0$ solo podemos garantizar un decrecimiento $O(1/k)$. Ambas demostraciones parten del **lema de descenso** de la :numref:`subsec_mdl-gd-smoothness`: para una función $L$-suave $f$ y el paso de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$,

<!--en:cd59d500-->
Cada paso reduce el objetivo al menos en $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$. En una función no convexa general, eso solo demuestra que el gradiente tiende a cero. La convexidad aporta el vínculo que faltaba entre el gradiente y la brecha de suboptimidad: siempre que $f(\mathbf{x}_k) - f^\star$ siga siendo grande, el gradiente debe ser lo bastante grande para seguir avanzando, de modo que los iterados no pueden estancarse lejos del óptimo.

<!--en:acabd28d-->
**Proposición (descenso de gradiente en funciones convexas suaves).** *Sea $f$ convexa y $L$-suave con un minimizador $\mathbf{x}^\star$. El descenso de gradiente con $\eta = 1/L$ satisface, para todo $k \ge 1$,*

<!--en:c746bd44-->
Así, la brecha de pérdida decrece al menos tan rápido como $1/k$, escalada por la constante de suavidad y la distancia inicial al cuadrado hasta el minimizador. Para ponerle cifras, si $L = 1$ y $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$, la cota es $50/k$, lo que garantiza una brecha inferior a $10^{-2}$ en $5{,}000$ pasos.

<!--en:ede5f310-->
**Demostración.** Combinemos el lema de descenso con la condición de primer orden (:eqref:`eq_mdl-opt-first-order`) evaluada en $\mathbf{x}_k$ hacia el óptimo, $f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$:

<!--en:1bda333e-->
Ahora viene el paso ingenioso: completar el cuadrado para que el lado derecho se convierta en una diferencia de dos distancias al cuadrado a $\mathbf{x}^\star$,

<!--en:357c2142-->
Observemos que la segunda norma es $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$. Al sumar sobre $j = 0, \ldots, k - 1$, el lado derecho forma una suma telescópica limpia:

<!--en:7528e2f5-->
Como el lema de descenso asegura que $f(\mathbf{x}_j)$ nunca aumenta, el último término $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ es el menor de la suma, por lo que $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ queda acotado por la suma total. Al dividir por $k$ se obtiene la :eqref:`eq_mdl-opt-rate-convex`. $\blacksquare$

<!--en:c6a596ad-->
Conviene destacar dos rasgos de esta demostración. Primero, la dimensión $d$ no aparece en ningún momento: un modelo con mil millones de pesos y los mismos valores de $L$ y de distancia inicial disfruta exactamente de la misma garantía en el peor caso. Segundo, antes de sumar, la desigualdad por paso tiene un lado izquierdo no negativo, $f(\mathbf{x}_{k+1}) - f^\star \ge 0$, lo que obliga a que $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$: cada paso se acerca de manera monótona a todo minimizador.

<!--en:1cab575b-->
Añadir convexidad fuerte transforma este decrecimiento $1/k$ en una tasa geométrica.

<!--en:0dbd6b5d-->
**Proposición (tasa lineal bajo convexidad fuerte).** *Sea $f$ una función $\mu$-fuertemente convexa y $L$-suave, con minimizador $\mathbf{x}^\star$. El descenso de gradiente con $\eta = 1/L$ satisface*

<!--en:01106eb8-->
En palabras, cada iteración recorta al menos una fracción $\mu/L = 1/\kappa$ de la brecha de pérdida restante.

<!--en:3e2f2a65-->
**Demostración.** La demostración se divide en dos pasos breves. Primero, la convexidad fuerte acota inferiormente la norma del gradiente al cuadrado en función de la brecha de suboptimidad. Minimicemos ambos lados de la :eqref:`eq_mdl-opt-strong-convexity` respecto a $\mathbf{y}$: el lado izquierdo alcanza su mínimo $f(\mathbf{x}^\star)$, mientras que el lado derecho es una cuadrática sencilla en $\mathbf{y}$ cuyo mínimo se alcanza en $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$, donde vale $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$. Al reordenar se obtiene

<!--en:98fe0429-->
Segundo, sustituyamos la :eqref:`eq_mdl-opt-pl` directamente en el lema de descenso:

<!--en:99bbb3a5-->
Al aplicar esta contracción $k$ veces queda completada la demostración. $\blacksquare$

<!--en:d5ce0f53-->
Observemos con atención la segunda mitad de esa demostración: en ningún momento invoca la convexidad, sino únicamente la desigualdad (:eqref:`eq_mdl-opt-pl`). Volveremos sobre este hecho sorprendente en la :numref:`subsec_mdl-beyond-convexity`. Destaca también la enorme aceleración respecto al caso sin convexidad fuerte: alcanzar una exactitud relativa $\epsilon$ requiere ahora aproximadamente $\kappa \log(1/\epsilon)$ pasos en lugar de $O(1/\epsilon)$. En nuestra cuadrática de referencia con $\kappa = 10^3$, ganar seis dígitos de exactitud, $(1 - 10^{-3})^k \le 10^{-6}$, requiere alrededor de $13{,}800$ pasos según esta cota.

<!--en:b382bfd5-->
¿Hasta qué punto es ajustada la :eqref:`eq_mdl-opt-rate-strong` en la práctica? Midámosla en un problema de mínimos cuadrados cuya hessiana $\mathbf{X}^\top\mathbf{X}$ tiene valores propios $1$ y $10$ por construcción ($\mu = 1$, $L = 10$, $\kappa = 10$). Ejecutamos el descenso de gradiente con $\eta = 1/L$ y registramos la razón real por paso entre brechas de pérdida sucesivas, $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$.

<!--en:5bc5eb4b-->
Nuestra cota promete un factor de contracción de $0.9$ por paso, pero a partir del segundo paso la razón medida es $0.81$, es decir, $(1 - \mu/L)^2$. (La primera razón depende de la dirección inicial aleatoria y varía de una ejecución a otra.) Observar la actualización en las coordenadas de los vectores propios de $\mathbf{X}^\top\mathbf{X}$ explica lo ocurrido. Con $\eta = 1/L$, el primer paso multiplica la componente propia rígida de $\mathbf{w} - \mathbf{w}^\star$ por $1 - L/L = 0$ y la elimina por completo. En dos dimensiones solo queda la componente lenta; su distancia a $\mathbf{w}^\star$ se contrae en un factor $1 - \mu/L$ en cada paso, de modo que la brecha de pérdida (que es cuadrática en esa distancia) se contrae en $(1 - \mu/L)^2$. En dimensiones superiores, la razón asciende hacia $(1 - \mu/L)^2$ a medida que decaen las componentes propias más rápidas.

<!--en:98c55b1d-->
Nuestra breve demostración cedió un cuadrado en el factor de contracción. Un análisis más fino muestra que el descenso de gradiente con $\eta = 1/L$ contrae en realidad $f - f^\star$ en un factor $(1 - \mu/L)^2$ por paso en *toda* función $L$-suave y $\mu$-fuertemente convexa :cite:`Taylor.Hendrickx.Glineur.2018`, y las cuadráticas alcanzan la igualdad; el ejercicio :exref:`ex_mdl-convexity-distance-contraction` demuestra la cota estrechamente relacionada $\kappa(1 - \mu/L)^{2k}$. Si volvemos a nuestra cuadrática de referencia con $\kappa = 10^3$, lograr seis dígitos de exactitud en la brecha de pérdida (tres dígitos en la distancia al minimizador) cuesta aproximadamente $13{,}800$ pasos según nuestra cota sencilla, unos $6{,}900$ pasos a la tasa real $(1 - \mu/L)^2$ y la mitad, $3{,}454$ pasos, con el tamaño de paso fijo óptimo $\eta = 2/(\mu + L)$. Esto es la mitad de los $6{,}908$ pasos que se contaron en la :numref:`sec_mdl-gradient-based-optimization` con ese mismo paso para seis dígitos en la distancia. Un factor de dos proviene de la holgura de nuestra demostración, y el segundo, de duplicar el tamaño de paso.

<!--en:f4bde6c4-->
## Reconocimiento de la convexidad

<!--en:83281031-->
La optimalidad global y las tasas de convergencia claras solo son útiles si, en primer lugar, podemos saber si una función de pérdida dada es convexa. Calcular hessianas a mano resulta tedioso enseguida (y fracasa por completo en los puntos angulosos), por lo que en la práctica rara vez comprobamos la convexidad desde cero. En su lugar, reconocemos los objetivos convexos al ensamblarlos a partir de bloques convexos sencillos.

<!--en:3cd93f17-->
### Un cálculo de funciones convexas

<!--en:28eb4318-->
Cuatro operaciones elementales preservan la convexidad, y casi todas las pérdidas convexas del aprendizaje automático se construyen a partir de átomos convexos básicos con solo estas cuatro reglas.

<!--en:332dc3eb-->
1. **Sumas ponderadas no negativas.** Si $f_1, \ldots, f_m$ son convexas y
   $w_i \ge 0$, entonces $\sum_i w_i f_i$ es convexa: basta con multiplicar la
   desigualdad de la cuerda de cada $f_i$ por $w_i$ y sumar. En particular,
   promediar una pérdida convexa por ejemplo sobre un conjunto de entrenamiento
   produce siempre un objetivo convexo.

<!--en:892140b2-->
2. **Precomposición afín.** Si $f$ es convexa, también lo es
   $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$: una aplicación
   afín lleva el segmento entre $\mathbf{x}$ y $\mathbf{y}$ al segmento entre
   sus imágenes con exactamente el mismo peso $\theta$, de modo que la
   desigualdad de la cuerda se traslada directamente. En consecuencia, toda
   pérdida que sea convexa respecto a las *predicciones* de un modelo es
   automáticamente convexa respecto a los *pesos de un modelo lineal* que
   produce esas predicciones.

<!--en:d752cea1-->
3. **Máximo y supremo puntuales.** Si cada $f_i$ es convexa, también lo es
   $\max_i f_i$. La demostración más rápida utiliza los epígrafos: el epígrafo
   de un máximo puntual es la intersección de los epígrafos individuales, y las
   intersecciones de conjuntos convexos son convexas. Por consiguiente, la
   envolvente superior de cualquier colección de funciones afines es convexa,
   sin importar cuán grande sea la colección.

<!--en:f0dfff30-->
4. **Composición monótona.** Si $g$ es convexa y $h$ es convexa *y no
   decreciente*, entonces la composición $h \circ g$ es convexa. Dos líneas
   bastan para demostrarlo:

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   donde la primera desigualdad utiliza la convexidad de $g$ junto con la
   monotonía de $h$, y la segunda utiliza la convexidad de $h$. No olvidemos el
   requisito de monotonía sobre $h$: $h(t) = t^2$ es convexa pero no es no
   decreciente, y componerla con la función convexa $g(x) = x^2 - 1$ produce el
   doble pozo no convexo $(x^2 - 1)^2$ (que se convierte en $\phi$ al sumar
   $x/2$).

<!--en:90e53495-->
Estas cuatro reglas certifican casi todas las pérdidas convexas estándar de una sola vez. La pérdida de bisagra $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ es el máximo de dos funciones afines de $\mathbf{w}$ (reglas 3 y 2). La norma $\ell_1$, $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$, es una suma de máximos de funciones afines (reglas 1, 3 y 2). La pérdida logística $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ parte de la función escalar $t \mapsto \log(1 + e^t)$ (convexa porque su segunda derivada $e^t/(1 + e^t)^2$ es estrictamente positiva), precompuesta con una aplicación afín (regla 2) y sumada sobre los ejemplos de entrenamiento (regla 1). Sumar la penalización ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a cualquiera de ellas produce un objetivo fuertemente convexo. Observemos, sin embargo, que la convexidad no asciende automáticamente a convexidad fuerte con la regla 3: $\max(x^2, 1 - x)$ es convexa, pero coincide con la recta afín plana $1 - x$ en todo el intervalo $(-1.618, 0.618)$ entre las dos raíces de $x^2 = 1 - x$, por lo que no es fuertemente convexa.

<!--en:08fc6ea5-->
Hay una ausencia notable en la lista: la composición con una aplicación interna que no es ni afín ni convexa. Una red neuronal de dos capas $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ es precisamente una composición de ese tipo en sus pesos, y es justo ahí donde se pierde la convexidad (:numref:`subsec_mdl-beyond-convexity`).

<!--en:1c77ea07-->
### Log-sum-exp y la covarianza de softmax

<!--en:97aa70eb-->
Una pérdida fundamental queda justo fuera de las cuatro reglas anteriores: la función log-sum-exp $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$, que está en la base de toda pérdida de entropía cruzada con softmax. Geométricamente, $\mathrm{lse}(\mathbf{x})$ es una aproximación superior suave de $\max_i x_i$ que nunca la supera en más de $\log d$. En lugar de forzarla a encajar en las reglas de composición, podemos certificar su convexidad directamente mediante su hessiana, que resulta tener una interpretación probabilística notablemente clara.

<!--en:433510e8-->
**Proposición (log-sum-exp es convexa).** *La hessiana de $\mathrm{lse}$ en $\mathbf{x}$ es*

<!--en:b75a86fd-->
*que es la matriz de covarianza de la codificación one-hot de una clase extraída de $\mathbf{s}$. Como toda matriz de covarianza es PSD, $\mathrm{lse}$ es convexa.*

<!--en:b7f541a3-->
**Demostración.** Al derivar una vez se obtiene $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$, de modo que el gradiente de $\mathrm{lse}$ es el vector softmax $\mathbf{s}$. Al derivar $s_i = e^{x_i}/\sum_k e^{x_k}$ por segunda vez mediante la regla del cociente se obtiene

<!--en:ec5af53f-->
que es el elemento $(i, j)$ de $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ (la misma matriz jacobiana de softmax deducida en la :numref:`sec_mdl-matrix-calculus`). Sea ahora $Y$ un índice de clase aleatorio extraído con probabilidades $P(Y = i) = s_i$, y sea $\mathbf{e}_Y$ su vector one-hot. Entonces $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ y $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$, por lo que la hessiana es literalmente $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$. Toda matriz de covarianza es PSD; explícitamente, para cualquier dirección $\mathbf{v}$,

<!--en:ec06593b-->
En otras palabras, la curvatura de log-sum-exp a lo largo de una dirección $\mathbf{v}$ no es más que la varianza de la coordenada $v_Y$ bajo la distribución softmax.

<!--en:5658f425-->
De esta fórmula se desprenden de inmediato tres consecuencias prácticas. En primer lugar, la pérdida de entropía cruzada en función de los logits, $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$ para la clase verdadera $y$, es log-sum-exp menos un término lineal, por lo que es convexa. En segundo lugar, la regresión softmax (:numref:`sec_softmax`) introduce logits afines $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ en $\ell(\mathbf{z})$, de modo que por la regla 2 la pérdida es convexa respecto a los pesos: entrenar un clasificador lineal sobre características fijas es siempre un problema convexo. En tercer lugar, la fórmula de la varianza predice de inmediato un valor propio *nulo* a lo largo del vector de unos $\mathbf{1}$, porque $\textrm{Var}(v_Y) = 0$ siempre que todos los elementos $v_i$ sean iguales. Esa dirección plana refleja la invariancia ante desplazamientos $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$ que hace posible la función softmax numéricamente estable. Esa misma matriz jacobiana $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ rige también la pasada hacia atrás de cada cabeza de atención, cuyos pesos de atención son la función softmax aplicada a las puntuaciones entre consultas y claves (:numref:`sec_attention-scoring-functions`).

<!--en:c0f7d4e9-->
¿Cuán grande puede llegar a ser la curvatura de log-sum-exp? Como demuestra el ejercicio :exref:`ex_mdl-convexity-smoothing-maximum`, ningún valor propio de su hessiana supera jamás $\tfrac12$, con independencia de los logits, por lo que $\tfrac12$ es una constante global de suavidad. ¿Dónde se aproxima a ese techo y qué curvatura tiene la pérdida en logits típicos? A continuación, extraemos $10{,}000$ vectores aleatorios de logits de seis clases, los reescalamos por un factor multiplicativo de temperatura $c$ e informamos tanto del mayor valor propio de la hessiana en todas las realizaciones como de la mediana.

<!--en:bd729257-->
Según lo previsto, el mayor valor propio nunca supera $\tfrac12$, lo que confirma que la entropía cruzada con softmax es $\tfrac12$-suave en los logits para cualquier temperatura. Cuando los logits son pequeños ($c = 0.1$), la distribución softmax es casi uniforme entre las seis clases y la curvatura ronda ligeramente por encima de $\tfrac16$. A escalas moderadas, la curvatura típica alcanza su máximo con una mediana cercana a $0.3$. Sin embargo, al aumentar $c$ surge una brecha: una realización aleatoria típica se vuelve muy segura (casi one-hot), de modo que su curvatura mediana se desploma hacia cero; la pérdida es casi completamente plana en torno a una predicción segura. Mientras tanto, el *máximo* sobre las $10{,}000$ realizaciones asciende hacia $\tfrac12$, procedente de las escasas realizaciones en las que los dos logits mayores casi empatan y la función softmax reparte su probabilidad por igual entre dos clases.

<!--en:b5b089fc-->
## Más allá de la convexidad

<!--en:d7a42409-->
El paisaje de la función de pérdida de las redes neuronales profundas no es
convexo. En esta última subsección mostramos por qué con solo dos pesos
escalares, identificamos la condición más débil que conserva la tasa de
convergencia lineal del descenso de gradiente sin convexidad y nos preguntamos
cómo elige un optimizador una sola solución cuando existen infinitos
minimizadores globales.

<!--en:c66d598f-->
### Redes no convexas

<!--en:6a58ade7-->
Consideremos $f(a, b) = (ab - 1)^2$: un modelo lineal con dos pesos escalares
apilados en secuencia bajo una pérdida cuadrática, la red «profunda» más
sencilla posible. Como muestra la :numref:`fig_mdl-opt-factored-model`, sus
minimizadores globales forman la hipérbola $\{ab = 1\}$. En la
:numref:`subsec_mdl-why-convexity-matters` demostramos que el conjunto de
minimizadores de cualquier función convexa debe ser convexo, pero una hipérbola
manifiestamente no lo es: el punto medio entre los dos minimizadores $(1, 1)$ y
$(-1, -1)$ es el origen $(0, 0)$, donde $f(0, 0) = 1$ queda muy por encima del
valor mínimo $0$. El origen es un punto estacionario, no un mínimo: su hessiana
$\nabla^2 f(0, 0)$ tiene valores propios $\pm 2$, por lo que es un punto de
silla.

<!--en:e46f10de-->
![El modelo de dos pesos $(ab-1)^2$. Sus minimizadores forman la hipérbola $ab=1$, que no es convexa: el punto medio entre $(1,1)$ y $(-1,-1)$ es el origen, donde $f=1$ y la hessiana tiene valores propios $\pm2$.](../img/mdl-opt-factored-model.svg)

<!--en:90b1a8e7-->
Las redes neuronales reales pierden la convexidad por una razón estructural muy
parecida. Permutar las unidades ocultas de cualquier capa, junto con sus pesos
de entrada y de salida, deja intacta la función de entrada-salida de la red, de
modo que cada minimizador viene acompañado automáticamente de una enorme
cantidad de copias simétricas repartidas por el espacio de parámetros. Por lo
general estas copias son distintas, y promediar dos de ellas altera la función y
aumenta la pérdida, igual que promediar $(1, 1)$ y $(-1, -1)$ llevó al punto de
silla en el origen. Un conjunto de minimizadores que contiene puntos distintos
sin incluir sus puntos medios no puede corresponder a un objetivo convexo.

<!--en:d0bed95d-->
Incluso una red diminuta con dos unidades ReLU presenta ya este fallo. El vector
de parámetros $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ en
$v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ calcula $|x|$, e
intercambiar las dos unidades calcula exactamente el mismo $|x|$. Sin embargo,
promediar ambos vectores de parámetros anula los pesos de entrada y colapsa la
red a la función nula.

<!--en:5593b62f-->
### La condición de Polyak-Łojasiewicz

<!--en:7fdb4db3-->
¿Recordamos cómo funcionaba la demostración de la tasa de convergencia lineal
bajo convexidad fuerte? Usaba la convexidad *solo* en el primer paso, para
deducir la :eqref:`eq_mdl-opt-pl`; el segundo paso ni siquiera recurría a ella.
Esa desigualdad intermedia tiene nombre propio. Una función $f$ con ínfimo
$f^\star$ satisface la **desigualdad de Polyak-Łojasiewicz (PL)** con constante
$\mu > 0$ si
$\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$ para
todo $\mathbf{x}$, condición introducida de forma independiente por Polyak y
Łojasiewicz en 1963 :cite:`Polyak.1963,Lojasiewicz.1963`. Intuitivamente, indica
que el gradiente solo puede ser pequeño donde la pérdida ya está cerca del
óptimo.

<!--en:de626095-->
**Proposición (tasa lineal bajo PL).** *Sea $f$ una función $L$-suave, acotada
inferiormente con $f^\star = \inf f$, que satisface la desigualdad PL con
constante $\mu$. Entonces el descenso de gradiente con $\eta = 1/L$ cumple
$f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$.*

<!--en:a470dc02-->
**Demostración.** Repetimos al pie de la letra la segunda mitad de la
demostración de convexidad fuerte: al combinar el lema de descenso con la
desigualdad PL se obtiene
$f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$
:cite:`Karimi.Nutini.Schmidt.2016`, e iterar $k$ veces completa la
demostración. $\blacksquare$

<!--en:48619841-->
Lo que hace tan atractiva la condición PL es cuánta no convexidad tolera. Una
función PL puede tener múltiples minimizadores, variedades planas de
minimizadores y regiones de curvatura negativa. Sin embargo, hay dos requisitos
innegociables: todo punto estacionario debe ser un minimizador global (ya que
$\nabla f(\mathbf{x}) = \mathbf{0}$ obliga a que $f(\mathbf{x}) = f^\star$) *y*
$f - f^\star$ debe crecer al menos cuadráticamente al alejarse del conjunto de
minimizadores. La función cuártica $x^4$ muestra por qué importa el segundo
requisito: tiene un único punto estacionario, su mínimo global, pero no cumple
PL porque $\tfrac12 f'(x)^2 = 8x^6$ no puede mantenerse por encima de $\mu x^4$
cuando $x \to 0$ para ningún $\mu > 0$. Precisamente por eso el descenso de
gradiente avanzaba con tanta lentitud en $x^4$ en la
:numref:`subsec_mdl-convergence-rates`. En resumen, la convexidad fuerte
implica PL (como demostramos antes), pero el recíproco es falso.

<!--en:6c7efbd6-->
El ejemplo clásico de una función PL no convexa es $f(x) = x^2 + 3\sin^2 x$,
cuya segunda derivada $2 + 6\cos 2x$ desciende hasta $-4$ y alcanza un máximo
de $L = 8$. Estimemos su constante PL numéricamente en $[-5, 5]$ y ejecutemos
el descenso de gradiente desde $x_0 = 4.5$ con tamaño de paso
$\eta = \tfrac1{16} = 1/(2L)$. (Elegimos $1/(2L)$ en lugar de $1/L$ porque con
$\eta = 1/L$ el factor de contracción local $1 - f''(0)\,\eta$ se anula en el
origen, lo que oculta la tasa asintótica.) Con $\eta = 1/(2L)$, el techo
cuadrático garantiza un descenso por paso de $\tfrac{3}{8L} f'(x_k)^2$, que la
desigualdad PL convierte en el factor de contracción $1 - \tfrac{3\mu}{4L}$.

<!--en:efad8e5b-->
La constante PL en $[-5, 5]$ es $\mu \approx 0.1755$, y el mínimo de $f''$ es
$-4$: la función no es convexa, pero sí cumple PL. Esta ventana basta, ya que
fuera de ella el cociente $\tfrac12 f'(x)^2 / f(x)$ se mantiene muy por encima
de ese valor y tiende a $2$ cuando $|x| \to \infty$; la cota se demuestra en el
ejercicio :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz`.

<!--en:cb1e8a8a-->
Con este valor de $\mu$, el factor garantizado es de aproximadamente $0.98$ por
paso. El mayor cociente medido, de alrededor de $0.978$, se da en
$x \approx 2.2$, donde $\tfrac12 f'(x)^2/f(x)$ alcanza su mínimo $\mu$, de modo
que allí la cota es casi ajustada. Cerca del minimizador el cociente se
estabiliza en $0.25$. Ese límite proviene de la aproximación cuadrática local:
cerca de $0$, $f \approx \tfrac12 f''(0)\,x^2$ con $f''(0) = 8$, cada paso
multiplica $x$ por $1 - 8/16 = \tfrac12$ y la brecha, cuadrática en $x$, por
$\tfrac14$.

<!--en:a3c12568-->
La condición PL también puede cumplirse solo en una parte del espacio. Para
$(ab - 1)^2$, el gradiente satisface $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$,
de modo que PL se cumple con constante $2r^2$ en la región
$\{a^2 + b^2 \ge r^2\}$ y sin constante alguna cerca del punto de silla en el
origen. Los análisis de redes anchas establecen desigualdades PL locales de
este tipo cerca de las soluciones interpolantes :cite:`Liu.Zhu.Belkin.2022`, lo
que proporciona una tasa de convergencia para la pérdida de entrenamiento sin
decir nada sobre la generalización.

<!--en:f10c4872-->
### Sesgo implícito

<!--en:df0273ff-->
Cuando una pérdida tiene muchos minimizadores globales, sea convexa o no, el
optimizador decide a cuál llega: posee un **sesgo implícito** (implicit bias). En el aprendizaje profundo esto no es una mera curiosidad. Una
red con más pesos que ejemplos de entrenamiento puede ajustar los datos de
muchas maneras, todas con la misma pérdida de entrenamiento pero con
predicciones distintas fuera de ellos, de modo que la elección entre ellas
determina cómo generaliza el modelo. El caso más sencillo es el de mínimos
cuadrados subdeterminados, con menos ejemplos que pesos y con $\mathbf{X}$ de
rango fila completo. Todo gradiente
$\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ pertenece al espacio fila
de $\mathbf{X}$, por lo que los iterados iniciados en
$\mathbf{w}_0 = \mathbf{0}$ nunca salen de él. El límite es, por tanto, el único
interpolador contenido en el espacio fila, el interpolador *de norma mínima*
que calcula la pseudoinversa (ejercicio
:exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` de la
:numref:`sec_mdl-svd-low-rank`). En la regresión logística con datos separables
la pérdida ni siquiera tiene minimizador, pero la dirección de los iterados
converge al separador de margen máximo, la solución de la máquina de vectores
de soporte de margen duro :cite:`Soudry.Hoffer.Nacson.ea.2018` (ejercicio
:exref:`ex_mdl-convexity-max-margin-bias`). Qué minimizador se selecciona
depende del modelo, la pérdida, el punto de partida y la regla de
actualización. Un precondicionador diagonal fijo $\mathbf{D}$, por ejemplo,
conduce al interpolador que minimiza $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$
en lugar de $\|\mathbf{w}\|^2$ (ejercicio
:exref:`ex_mdl-convexity-implicit-bias-verified`), por lo que los pasos por
coordenada de Adam (:numref:`sec_adam`) no tienen por qué elegir la misma
solución que el descenso de gradiente.

<!--en:4557e09f-->
Todos los resultados de esta sección suponen el gradiente exacto y pesos libres
para recorrer todo $\mathbb{R}^d$. El entrenamiento emplea gradientes de
minilote que solo son exactos en promedio
(:numref:`sec_mdl-stochastic-gradient-methods`), y un vector de pesos confinado
a una bola, un símplex o un semiespacio requiere las proyecciones y los
multiplicadores de la :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:30ac03ff-->
## Resumen

<!--en:3b1d6e3c-->
Una función convexa queda por debajo de sus cuerdas. Para funciones diferenciables esto equivale a quedar por encima de toda tangente, y para funciones dos veces diferenciables, a tener una hessiana semidefinida positiva; en un punto anguloso, un subgradiente ocupa el lugar del gradiente. Como un solo gradiente acota la función en todo el dominio, todo punto estacionario es un minimizador global y el lema de descenso se traduce en tasas globales para el descenso de gradiente: $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$ para una función $f$ convexa y suave, y un factor $1 - \mu/L$ por paso con convexidad fuerte, es decir, unos $\kappa\log(1/\epsilon)$ pasos. La desigualdad de Jensen es la desigualdad de la cuerda para esperanzas y da $D_{\textrm{KL}} \ge 0$. Cuatro reglas de clausura certifican la pérdida de bisagra, la pérdida $\ell_1$ y la pérdida logística; log-sum-exp, y con ella la entropía cruzada con softmax, es convexa porque su hessiana es una covarianza. Las pérdidas de las redes son genéricamente no convexas. Donde se cumple una desigualdad PL, la tasa lineal sobrevive sin convexidad, y entre muchos minimizadores, la dinámica del optimizador elige uno.

<!--en:2294243a-->
## Ejercicios

<!--en:f452c86c-->
1. **Subdiferenciales de normas y máximos.** Calcule cada subdiferencial a
   partir de la definición en la :eqref:`eq_mdl-opt-subgradient`.
    1. Calcule $\partial \|\mathbf{x}\|_2$ en todo
       $\mathbf{x} \in \mathbb{R}^d$, incluido $\mathbf{x} = \mathbf{0}$.
    1. Sea $f(\mathbf{x}) = \max_i x_i$ y sea
       $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ su conjunto de
       coordenadas activas. Demuestre que $\partial f(\mathbf{x})$ es la
       envolvente convexa de $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$.
       La retropropagación a través de max pooling transmite el gradiente
       entrante a una sola entrada máxima, por lo que utiliza un vértice
       $\mathbf{e}_i$ de esta envolvente. Suponga que empatan dos o más
       entradas. Demuestre que un paso pequeño en la dirección $-\mathbf{e}_i$
       no reduce $f$. ¿Para qué $\mathbf{g} \in \partial f(\mathbf{x})$ es
       $-\mathbf{g}$ una dirección de descenso? ¿Cuál de ellos hace más
       negativa la derivada direccional de $f$ en la dirección
       $-\mathbf{g}/\|\mathbf{g}\|$?
    1. Use (a) y el criterio de optimalidad $\mathbf{0} \in \partial(\cdot)$
       para minimizar
       $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$ sobre
       $\mathbf{w} \in \mathbb{R}^d$, lo que da el operador proximal de
       $\lambda\|\cdot\|_2$. Compare el patrón de ceros de la solución con el
       de la umbralización suave coordenada a coordenada,
       $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$. ¿Qué efecto tiene
       esta penalización cuando $\mathbf{w}$ reúne los pesos de salida de una
       unidad oculta?
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

<!--en:ea60ac33-->
1. **Combinaciones convexas y desigualdad de Jensen.** Escriba
   $\sum_{i=1}^N \theta_i \mathbf{x}_i$ con $\theta_i \ge 0$ y
   $\sum_i \theta_i = 1$ para una combinación convexa de $N$ puntos.
    1. Demuestre por inducción sobre $N$ que un conjunto convexo $C$ contiene
       toda combinación convexa de puntos de $C$. Esta es la inclusión que
       completa la descripción de la envolvente
       convexa en la :numref:`subsec_mdl-convex-sets`.
    1. Aplique (a) al epígrafo de una función convexa $f$ para deducir la forma
       finita de la desigualdad de Jensen (:eqref:`eq_mdl-opt-jensen-finite`).
    1. Sea $f$ dos veces diferenciable con $\alpha \le f'' \le \beta$ en un
       intervalo que contiene los valores de una variable aleatoria $Z$ con
       media $m$ y varianza $s^2$. Demuestre que la brecha de Jensen
       $\mathbb{E}[f(Z)] - f(m)$ se encuentra entre $\alpha s^2/2$ y
       $\beta s^2/2$. Compruebe las cotas en el ejemplo de dos puntos del texto,
       $Z \in \{0, 2\}$ con $f(x) = x^2$, donde $\alpha = \beta = 2$. Luego
       aplique el resultado a $f = -\log$ para acotar
       $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$ para $Z$ con valores en
       $[a, b] \subset (0, \infty)$.
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

<!--en:79416eb2-->
1. **Existencia de minimizadores.** Sea
   $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$
   la pérdida logística para etiquetas $y_i \in \{\pm 1\}$, y sea $\mathbf{X}$
   la matriz cuyas filas son $\mathbf{x}_i^\top$. La proposición de unicidad de
   la :numref:`subsec_mdl-why-convexity-matters` establece que una función
   estrictamente convexa tiene a lo sumo un minimizador, y que una función
   continua y fuertemente convexa sobre un conjunto convexo cerrado no vacío con
   interior no vacío tiene exactamente uno.
    1. Suponga que algún $\mathbf{w}$ cumple
       $y_i \mathbf{w}^\top \mathbf{x}_i > 0$ para todo $i$, es decir, los datos
       son linealmente separables mediante un hiperplano que pasa por el origen.
       Demuestre que $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$ y que $\ell$ no
       tiene ningún minimizador.
    1. Demuestre que $\ell$ es estrictamente convexa siempre que $\mathbf{X}$
       tenga rango columna completo. ¿Por qué no contradice esto a (a)?
    1. Demuestre que $\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$
       tiene exactamente un minimizador para todo $\lambda > 0$ y todo conjunto
       de datos. ¿Qué hipótesis de la proposición de unicidad aporta la
       penalización?
   :exlabel:`ex_mdl-convexity-minimizer-existence`

<!--en:bedbd322-->
1. **La condición PL más allá de la convexidad.** La celda que estudia
   $f(x) = x^2 + 3\sin^2 x$ mide su constante PL $\mu \approx 0.1755$ en la
   ventana $[-5, 5]$.
    1. Acote $|f'(x)|$ por debajo y $f(x)$ por arriba para $|x| \ge 5$.
       Concluya que la desigualdad PL (:eqref:`eq_mdl-opt-pl`) se cumple en
       todo $\mathbb{R}$ con la constante medida en la ventana.
    1. Sea $\mathbf{X} \in \mathbb{R}^{n \times d}$ con $n < d$ de rango fila
       completo, y sea
       $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$.
       Demuestre que $f$ no es fuertemente convexa y tiene infinitos
       minimizadores, pero cumple la desigualdad PL con
       $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$, el menor valor propio
       de $\mathbf{X}\mathbf{X}^\top$. ¿Qué tasa lineal alcanza entonces el
       descenso de gradiente con $\eta = 1/L$ y cómo se relaciona $L$ con
       $\mathbf{X}\mathbf{X}^\top$?
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

<!--en:f2de82c9-->
1. [code] **Contracción de la distancia.** ● La tasa de la
   :eqref:`eq_mdl-opt-rate-strong` garantiza el factor $1 - \mu/L$ por paso
   para $f - f^\star$, pero la celda de comprobación de la tasa mide
   $(1 - \mu/L)^2$. Sea $f$ dos veces continuamente diferenciable con
   $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$, y sea
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$. Se utilizan
   dos resultados de la :numref:`sec_mdl-gradient-based-optimization`: el techo
   cuadrático
   $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$
   y el paso $\eta^\star = 2/(\mu + L)$, el mejor paso fijo para una función
   cuadrática.
    1. Escriba
       $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$
       con
       $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$.
       Demuestre que

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. Tome $\eta = 1/L$ y $\kappa = L/\mu$. Combine (a) con la
       cota inferior (:eqref:`eq_mdl-opt-strong-convexity`) y el techo cuadrático, ambos
       evaluados en $\mathbf{x}^\star$, para demostrar que
       $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$.
       ¿A partir de qué $k$ es esta cota más fuerte que la
       :eqref:`eq_mdl-opt-rate-strong`?
    1. Prediga la contracción por paso de $f - f^\star$ en el diseño con
       $\kappa = 10$ de la celda de comprobación de la tasa para
       $\eta^\star = 2/11$ (indicación: ambas componentes propias se multiplican por
       números de valor absoluto $9/11$). Verifique la predicción cambiando el
       paso en esa celda y explique por qué, a diferencia de lo que ocurre con
       $\eta = 1/L$, la primera razón deja de ser especial.
   :exlabel:`ex_mdl-convexity-distance-contraction`

<!--en:dd06d228-->
1. **Suavizado del máximo.** ● Un máximo de funciones afines, la forma de los
   objetivos de tipo bisagra y de peor caso, presenta un punto anguloso donde
   empatan dos de sus piezas. Para una temperatura $\tau > 0$, sea
   $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$ para
   $\mathbf{z} \in \mathbb{R}^m$. Esta técnica de suavizado se debe a
   :citet:`Nesterov.2005`.
    1. Demuestre que
       $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$ y
       concluya que
       $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$.
    1. Use la :eqref:`eq_mdl-opt-lse-hessian` para demostrar que el mayor valor
       propio de $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ es a lo sumo
       $1/(2\tau)$, acotando $\textrm{Var}(v_Y)$ por $\mathbb{E}[(v_Y - c)^2]$
       para una constante $c$ bien elegida. ¿Se alcanza la cota?
    1. Sean $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ y
       $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$,
       y suponga que $F_\tau$ tiene un minimizador a distancia a lo sumo $R$ de
       $\mathbf{w}_0$. Demuestre con (b) que $F_\tau$ es $L$-suave para
       $L = \|\mathbf{A}\|_2^2/(2\tau)$ y que $k$ pasos de descenso de
       gradiente sobre $F_\tau$ con $\eta = 1/L$ producen

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       Elija $\tau$ para minimizar esta cota e indique el número de pasos que
       garantiza una exactitud $\epsilon$. ¿Cómo cambia este recuento cuando un
       método acelerado con error $O(LR^2/k^2)$ sustituye al descenso de
       gradiente?
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

<!--en:6f2dfe68-->
1. [code] **Sesgo implícito y el optimizador.** ● El ejercicio
   :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` de la
   :numref:`sec_mdl-svd-low-rank` demuestra sobre el papel que el descenso de
   gradiente sobre $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, para
   $\mathbf{X} \in \mathbb{R}^{n \times d}$ con $n < d$ y rango fila completo,
   iniciado en $\mathbf{w}_0 = \mathbf{0}$, permanece en el espacio fila de
   $\mathbf{X}$ y converge al interpolador de norma mínima
   $\mathbf{X}^+\mathbf{y}$. Aquí el punto inicial sigue siendo
   $\mathbf{w}_0 = \mathbf{0}$ y lo que cambia es el algoritmo. Tome un sistema
   aleatorio de $4 \times 10$ y compare el límite de cada método y su norma con
   `np.linalg.pinv(X) @ y`.
    1. Ejecute el descenso de gradiente con
       $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ y registre la norma
       de la componente de $\mathbf{w}_k$ ortogonal al espacio fila, calculada
       con el proyector $\mathbf{I} - \mathbf{X}^+\mathbf{X}$.
    1. El momentum de bola pesada actualiza mediante
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$.
       Demuestre que sus iterados permanecen en el espacio fila y prediga su
       límite. Verifique la predicción con el paso de (a) y $\beta = 0.9$.
    1. Sustituya la actualización por el paso con precondicionamiento diagonal
       $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$,
       donde $\mathbf{D}$ es una matriz diagonal fija con elementos extraídos
       uniformemente de $[0.1, 10]$ y
       $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$.
       Use el cambio de variable $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ para
       hallar el límite en forma cerrada y verifíquelo numéricamente. ¿Sigue
       siendo el límite el interpolador de norma mínima? ¿Qué sugiere esto sobre
       el sesgo implícito de métodos adaptativos como
       Adam (:numref:`sec_adam`), cuyos tamaños de paso por coordenada actúan como
       $\mathbf{D}$?
    1. Ejecute el descenso por coordenadas cíclico exacto durante 1000 barridos,
       con $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$,
       $\mathbf{b} = \mathbf{X}^\top \mathbf{y}$ y la actualización
       $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$ para
       $j = 1, \ldots, d$ por turnos. Compruebe que el límite interpola los
       datos. ¿Es el interpolador de norma mínima? ¿Qué paso del argumento del
       espacio fila falla? Repita la ejecución tres veces eligiendo las
       coordenadas uniformemente al azar. ¿Depende el límite de la realización
       aleatoria?
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

<!--en:e208cbb4-->
1. [extended] **Sesgo de margen máximo del descenso de gradiente.** ●● Con datos
   separados por un hiperplano que pasa por el origen, la pérdida logística no
   tiene minimizador (apartado (a) del ejercicio
   :exref:`ex_mdl-convexity-minimizer-existence`).
   :citet:`Soudry.Hoffer.Nacson.ea.2018` demuestran que, aun así, el descenso de
   gradiente sobre ella diverge en una dirección definida: los iterados cumplen
   $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$, con
   $\boldsymbol{\rho}_k$ acotado para casi todo conjunto de datos, donde

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   es la solución de la SVM de margen duro, con margen
   $\gamma = 1/\|\hat{\mathbf{w}}\|$. El vector $\hat{\mathbf{w}}$ queda
   caracterizado por $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ con
   $\alpha_i \ge 0$, donde $\alpha_i = 0$ salvo cuando
   $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$; los puntos donde se da la
   igualdad son los vectores de soporte.
    1. Deduzca la dirección de forma heurística. Sustituya la pérdida logística
       por su cola $e^{-q}$ en el margen $q = y_i \mathbf{w}^\top \mathbf{x}_i$
       y suponga que $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$ con
       $\|\mathbf{u}\| = 1$ y $g(k) \to \infty$. Demuestre que el gradiente
       negativo es asintóticamente una combinación no negativa de los puntos
       $y_i\mathbf{x}_i$ de menor margen $y_i \mathbf{u}^\top \mathbf{x}_i$.
       Concluya que $\mathbf{u}$ es proporcional a $\hat{\mathbf{w}}$.
    1. Deduzca la tasa de crecimiento. Conserve solo los vectores de soporte en
       el flujo de gradiente $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$,
       demuestre que $\dot g \approx c\, e^{-\gamma g}$ para una constante
       $c > 0$ y concluya que
       $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$.
    1. Tome los vectores de soporte $\mathbf{x}_1 = (0.5, 1.5)$ y
       $\mathbf{x}_2 = (1.5, 0.5)$ con etiqueta $+1$, sus opuestos con etiqueta
       $-1$ y 12 puntos aleatorios, 6 por clase, con
       $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$ para
       $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$. Sea $\mathbf{X}$ la matriz de
       $16 \times 2$ cuyas filas son $\mathbf{x}_i^\top$. Ejecute el descenso de
       gradiente sobre la pérdida logística sumada desde
       $\mathbf{w}_0 = \mathbf{0}$ con $\eta = 1/\|\mathbf{X}\|_2^2$ durante
       $10^6$ pasos, lo cual tarda unos segundos en NumPy vectorizado.
       Represente gráficamente, frente a $k$ en escala logarítmica, la norma
       $\|\mathbf{w}_k\|$, la pérdida de entrenamiento, el ángulo entre
       $\mathbf{w}_k$ y $\hat{\mathbf{w}}$ y la brecha de margen
       $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$.
       Compare la pendiente de $\|\mathbf{w}_k\|$ frente a $\log k$ con (b).
    1. El error de entrenamiento llega a cero en los primeros pasos. ¿En qué
       factor cambian la brecha de margen y la pérdida de entrenamiento entre
       $k = 10^3$ y $k = 10^6$? ¿Qué implica esta comparación sobre detener el
       entrenamiento en cuanto el error de entrenamiento llega a cero?
   :exlabel:`ex_mdl-convexity-max-margin-bias`

<!--en:aee20456-->
1. **Convexidad de la función log-partición.** Este ejercicio generaliza la
   proposición sobre log-sum-exp a las funciones log-partición en las que se
   basa la :numref:`sec_mdl-exponential-family`. Para un conjunto finito
   $\mathcal{X}$, pesos $h(x) > 0$, estadísticos
   $\mathbf{T}(x) \in \mathbb{R}^p$ y parámetros naturales
   $\boldsymbol{\eta} \in \mathbb{R}^p$ (aquí no representa un tamaño de paso),
   sean
   $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$
   y $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$.
    1. Demuestre que
       $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$
       y $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$,
       con la esperanza y la covarianza bajo $p_{\boldsymbol{\eta}}$.
    1. Concluya que $A$ es convexa y que es estrictamente convexa si y solo si
       ningún $\mathbf{v}$ no nulo hace que $\mathbf{v}^\top\mathbf{T}(x)$ sea
       constante en $\mathcal{X}$.
    1. Recupere la :eqref:`eq_mdl-opt-lse-hessian` con
       $\mathcal{X} = \{1, \ldots, d\}$, $\mathbf{T}(x) = \mathbf{e}_x$ y
       $h \equiv 1$, e indique la dirección en la que $A$ es plana.
    1. Para observaciones $x_1, \ldots, x_n$ con estadístico promedio
       $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$, demuestre que la
       log-verosimilitud negativa promedio
       $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$
       es convexa en $\boldsymbol{\eta}$ y que todo minimizador cumple
       $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$
       (igualación de momentos). En el caso softmax de (c), ¿por qué no existe
       ningún minimizador cuando una clase nunca se observa?
   :exlabel:`ex_mdl-convexity-log-partition`

<!--en:0773990d-->
[Discusiones](https://d2l.discourse.group/t/36830)

<!--en:80446db9-->
Convexidad<br>**conjuntos convexos · cuerdas, tangentes y hessianas · subgradientes · desigualdad de Jensen · tasas de convergencia · condición PL**

<!--en:9cd731ab-->
::: {.slide title="¿Cuándo es globalmente óptimo un punto estacionario?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:fff4d3fb-->
El descenso de gradiente con $\eta = 1/L$ alcanza de forma fiable un punto donde $\nabla f(\mathbf{x}) \approx \mathbf{0}$, y el método de Newton llega aún más rápido. Sin embargo, la estacionariedad local por sí sola no indica si existe un valle mucho más profundo en otro lugar:

<!--en:b07e8d6b-->
- **Experimento ($500$ inicios aleatorios en $[-1.5, 1.5]$):** Ejecutar el mismo descenso de gradiente ($600$ pasos, $\eta = 0.05$) sobre dos funciones unidimensionales:
  - **Cuenco cuadrático** $f(x) = (x - \tfrac12)^2$: todas las ejecuciones convergen al único mínimo global $x^\star = 0.5$.
  - **Doble pozo inclinado** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$: aproximadamente el $46\%$ de las ejecuciones quedan atrapadas en $x \approx 0.93$ ($\phi \approx 0.48$), casi una unidad completa peor que el mínimo global en $x \approx -1.06$ ($\phi \approx -0.52$).

<!--en:3f48f90c-->
- **La diferencia geométrica:** Toda cuerda trazada entre dos puntos del cuenco queda por encima de su gráfica, mientras que las cuerdas que cruzan la cresta central del doble pozo cortan por debajo de la curva.

<!--en:ad64379f-->
- **Qué aporta la convexidad:** En una función convexa, todo hiperplano tangente subestima el objetivo de forma global, lo que convierte $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ en un certificado infalible de optimalidad global.

<!--en:b195e95c-->
::: {.slide title="Conjuntos convexos: los segmentos permanecen dentro del conjunto"}

<!--en:a8826c43-->
[Conjuntos convexos]{.kicker}

<!--en:f0dd9e3b-->
Un conjunto $C \subseteq \mathbb{R}^d$ es **convexo** si el segmento de recta que une dos puntos cualesquiera $\mathbf{x}, \mathbf{y} \in C$ permanece por completo dentro de $C$ para todo $\theta \in [0, 1]$:

<!--en:ddf9d996-->
- **Contraejemplo no convexo:** La corona circular $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ contiene $(\pm\tfrac32, 0)$, pero su punto medio $\mathbf{0}$ cae en el hueco central.

<!--en:33ed726c-->
- **Tres familias fundamentales:**
  1. **Hiperplanos y semiespacios:** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ y $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ (por linealidad).
  2. **Bolas de norma:** $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ para cualquier norma (por la desigualdad triangular y la homogeneidad).
  3. **Símplex de probabilidad:** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$.

<!--en:916d6604-->
::: {.slide title="Intersecciones y envolventes convexas generan nuevos conjuntos"}

<!--en:a8826c43-2-->
[Conjuntos convexos]{.kicker}

<!--en:b13e7b3f-->
- **Las intersecciones arbitrarias preservan la convexidad:** Si cada $C_i$ es convexo, entonces $\bigcap_{i \in \mathcal{I}} C_i$ es convexo (p. ej., el símplex $\Delta$ y el cono PSD $\mathbb{S}_+^d$).

<!--en:e99a2684-->
- **Envolvente convexa (desde dentro hacia fuera):** El menor conjunto convexo que contiene a $S$ es el conjunto de todas las combinaciones convexas:
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$

<!--en:e2ff44f4-->
::: {.slide title="Criterio de orden cero: las cuerdas quedan sobre la gráfica"}

<!--en:4015f8bd-->
[Funciones convexas]{.kicker}

<!--en:f2ee8071-->
Una función $f : C \to \mathbb{R}$ sobre un conjunto convexo $C$ es **convexa** si toda cuerda queda sobre su gráfica o por encima de ella ($\theta \in [0, 1]$):

<!--en:d8437643-->
- **Epígrafos:** $f$ es convexa si y solo si $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ es un conjunto convexo.

<!--en:02ecbaff-->
- **Conjuntos de subnivel:** Todo conjunto de subnivel $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ de una función convexa es convexo (aunque el recíproco falla para $\sqrt{|x|}$).

<!--en:3fa07f14-->
::: {.slide title="Todo mínimo local de una función convexa es global"}

<!--en:b100cd5e-->
[Optimalidad global]{.kicker}

<!--en:4ac05efc-->
La desigualdad de la cuerda de orden cero descarta de inmediato los mínimos locales espurios:

<!--en:b06df74f-->
- **Teorema:** Si $f$ es convexa en un conjunto convexo $C$, todo minimizador local $\mathbf{x}^\star$ de $f$ en $C$ es un minimizador global.

<!--en:d36cceac-->
- **Demostración en tres líneas:** Para cualquier $\mathbf{y} \in C$ y $\theta > 0$ suficientemente pequeño, el punto $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ cae dentro del entorno local donde $\mathbf{x}^\star$ es mínimo:
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$

<!--en:84c3b383-->
- Al restar $(1-\theta)f(\mathbf{x}^\star)$ y dividir por $\theta > 0$ se obtiene $f(\mathbf{x}^\star) \le f(\mathbf{y})$ para todo $\mathbf{y} \in C$.

<!--en:20076d86-->
::: {.slide title="Cuencas en competencia en el doble pozo inclinado"}

<!--en:b100cd5e-2-->
[Optimalidad global]{.kicker}

<!--en:f32d4238-->
Al ejecutar $600$ pasos de descenso de gradiente ($\eta = 0.05$) desde $500$ inicializaciones aleatorias uniformes en $[-1.5, 1.5]$, se contrasta la única cuenca de $(x - \tfrac12)^2$ con las dos cuencas de $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$:

<!--en:40b9f993-->
- El máximo local que separa las dos cuencas de $\phi$ es la raíz intermedia de $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ en $x_{\max} \approx 0.127$, por lo que una fracción $(1.5 - 0.127)/3 \approx 45.8\%$ de los inicios cae en el pozo derecho subóptimo.

<!--en:4a1cec23-->
::: {.slide title="Criterio de primer orden: las tangentes subestiman f"}

<!--en:4015f8bd-2-->
[Funciones convexas]{.kicker}

<!--en:76b2b73b-->
Cuando $f$ es diferenciable en un conjunto convexo $C$, la convexidad equivale a que el hiperplano tangente en cualquier punto $\mathbf{x} \in C$ sea un **subestimador global** de $f$ para todo $\mathbf{y} \in C$:

<!--en:9744116a-->
- **Por qué sustenta las demostraciones de optimización:** Un *único* gradiente evaluado en $\mathbf{x}$ acota $f(\mathbf{y})$ por debajo en todo el dominio.

<!--en:53dacb90-->
- **Certificado inmediato de optimalidad:** Si $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, entonces $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$ para todo $\mathbf{y} \in C$.

<!--en:20ee7bd0-->
::: {.slide title="Criterio de segundo orden: hessiana semidefinida positiva"}

<!--en:4015f8bd-3-->
[Funciones convexas]{.kicker}

<!--en:e89c6ac0-->
Cuando $f$ es dos veces diferenciable en un conjunto convexo *abierto* $C$, $f$ es convexa si y solo si su matriz hessiana es semidefinida positiva en todo punto:

<!--en:0f766e7c-->
- **Interpretación geométrica:** Todo corte unidimensional $g(t) = f(\mathbf{x} + t\mathbf{v})$ tiene segunda derivada no negativa $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$, de modo que la superficie se curva hacia arriba en toda dirección.

<!--en:01ffc71f-->
- **Ejemplos fundamentales certificados en una línea:**
  - *Cuadráticas:* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ tiene $\nabla^2 f(\mathbf{x}) = \mathbf{A}$, por lo que es convexa $\iff \mathbf{A} \succeq \mathbf{0}$.
  - *Mínimos cuadrados lineales:* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ tiene $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$, y $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$ para todo $\mathbf{v}$.
  - *Funciones escalares elementales:* $e^x$ ($f'' = e^x > 0$), $-\log x$ en $x > 0$ ($f'' = 1/x^2 > 0$) y $x\log x$ en $x > 0$ ($f'' = 1/x > 0$).

<!--en:10f50a00-->
::: {.slide title="Cómo se demuestran entre sí las tres caracterizaciones"}

<!--en:7a33f583-->
[Demostración de equivalencia]{.kicker}

<!--en:12728b35-->
Los tres criterios definen exactamente la misma clase de funciones suaves:

<!--en:23c30b95-->
- **Orden 0 $\Rightarrow$ primer orden:** Dividir la desigualdad de la cuerda en $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ por $\theta$ y hacer tender $\theta \downarrow 0$.

<!--en:26d83a91-->
- **Primer orden $\Rightarrow$ orden 0:** Aplicar la cota tangente en $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ hacia $\mathbf{x}$ y $\mathbf{y}$, y luego formar su suma ponderada.

<!--en:c5b90c0c-->
- **Primer orden $\iff$ segundo orden:** Mediante el desarrollo de Taylor unidimensional a lo largo de $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$, la brecha por encima de la tangente es $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$.

<!--en:559519a0-->
::: {.slide title="Comprobación de cuerdas, tangentes y hessianas en código"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:b3fb47aa-->
Al muestrear $1{,}000$ pares aleatorios de puntos en $[-1.5, 1.5]^d$, se comprueban las tres condiciones en mínimos cuadrados $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ frente al doble pozo $\phi(x)$:

<!--en:ea5f41fe-->
**Asimetría de la comprobación numérica:** Una sola brecha positiva de cuerda o tangente es un contraejemplo completo que *refuta* la convexidad en el doble pozo ($\phi''(0) = -4 < 0$), mientras que demostrar la convexidad en mínimos cuadrados requiere la demostración analítica $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$.

<!--en:f4e8803e-->
::: {.slide title="Convexidad estricta frente a fuerte y suelo cuadrático"}

<!--en:4ee0f87f-->
[Convexidad fuerte]{.kicker}

<!--en:87a72c3c-->
La convexidad simple e incluso la estricta permiten regiones arbitrariamente planas donde el descenso de gradiente avanza con lentitud (como $f(x) = x^4$ cerca de $x = 0$, donde $f''(0) = 0$). La **$\mu$-convexidad fuerte** ($\mu > 0$) exige que $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ sea convexa:

<!--en:cd37f07f-->
- **Caracterización matricial:** Para $f$ dos veces diferenciable, la $\mu$-convexidad fuerte se cumple si y solo si $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ en todo punto (cada valor propio de la hessiana es al menos $\mu$).

<!--en:ec5e6b50-->
- **Existencia y unicidad:** Toda función continua $\mu$-fuertemente convexa en un conjunto convexo cerrado tiene conjuntos de subnivel acotados y, por tanto, posee un *único* minimizador global $\mathbf{x}^\star$.

<!--en:f78a8d75-->
- **Por qué ayuda el decaimiento de pesos a la optimización:** Añadir $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ a cualquier pérdida convexa hace de inmediato que el objetivo sea $\lambda$-fuertemente convexo.

<!--en:16d3105b-->
::: {.slide title="Acotación de la curvatura y número de condición"}

<!--en:4ee0f87f-2-->
[Convexidad fuerte]{.kicker}

<!--en:f1ca05d7-->
Combinar la $\mu$-convexidad fuerte con la $L$-suavidad ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$) encierra $f(\mathbf{y})$ entre dos parábolas tangentes en cada punto $\mathbf{x}$:

<!--en:92cbef3c-->
- **Suelo cuadrático ($\mu$):**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:8dd0cb9b-->
- **Techo cuadrático ($L$):**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$

<!--en:16168754-->
- **Número de condición general:** $\kappa = L/\mu \ge 1$ ($\mu = 1, L = 4 \implies \kappa = 4$ para $\tfrac12 x^2 + 3\log\cosh x$, a la derecha).

<!--en:0f324e80-->
::: {.slide title="Subgradientes: hiperplanos de soporte en vértices"}

<!--en:50f1e4aa-->
[Convexidad no suave]{.kicker}

<!--en:0e1c0b7d-->
Las pérdidas convexas no suaves como $\|\mathbf{x}\|_1$ y la pérdida de bisagra $\max(0, 1 - z)$ tienen puntos angulosos donde no existe gradiente. Un vector $\mathbf{g} \in \mathbb{R}^d$ es un **subgradiente** de $f$ en $\mathbf{x}$ si define un hiperplano de soporte global para todo $\mathbf{y}$:

<!--en:a940a468-->
- **Subdiferencial $\partial f(\mathbf{x})$:** El conjunto de todos los subgradientes en $\mathbf{x}$ (p. ej., $\partial|x|(0) = [-1, 1]$).

<!--en:509d0cb4-->
- **Regla universal de optimalidad:** $\mathbf{x}^\star$ es un minimizador global de $f$ si y solo si $\mathbf{0} \in \partial f(\mathbf{x}^\star)$.

<!--en:d7b945fa-->
::: {.slide title="Desigualdad de Jensen: esperanzas de funciones convexas"}

<!--en:fcd9e0bd-->
[Consecuencias de la convexidad]{.kicker}

<!--en:f0f71b66-->
Para toda función convexa $f : C \to \mathbb{R}$ y todo vector aleatorio $\mathbf{Z} \in C$ con media $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$:

<!--en:0e181874-->
- **Demostración en tres líneas:** Elegir un subgradiente $\mathbf{g} \in \partial f(\mathbf{m})$ tal que $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$; al tomar esperanzas se anula el término lineal $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$.

<!--en:239bfef5-->
- **Certificado de igualdad estricta:** Para $f$ estrictamente convexa, la igualdad se cumple si y solo si $\mathbf{Z} = \mathbf{m}$ casi seguramente.

<!--en:a7b455d2-->
::: {.slide title="La desigualdad de Jensen demuestra que la divergencia KL ≥ 0"}

<!--en:e3be9381-->
[Teoría de la información]{.kicker}

<!--en:51b32d5b-->
La desigualdad de Jensen es la herramienta fundamental detrás de desigualdades clave en probabilidad, estadística e inferencia variacional:

<!--en:284e65a3-->
- **No negatividad de la divergencia KL (desigualdad de Gibbs):** Para distribuciones $p, q$ con $R = q(Z)/p(Z)$ donde $Z \sim p$, aplicar la desigualdad de Jensen a la función estrictamente convexa $-\log$:
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  La convexidad estricta de $-\log$ garantiza que $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ casi seguramente $\iff p = q$.

<!--en:3bf2bb19-->
- **Desigualdad AM-GM:** Aplicar Jensen a la función cóncava $\log$ da $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$ para $x_i > 0$.

<!--en:582a684b-->
- **Cota inferior de la evidencia (ELBO):** Acotar $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$ sustenta los autocodificadores variacionales y el algoritmo EM.

<!--en:96f818c0-->
::: {.slide title="Verificación por Monte Carlo de Jensen y la escala de KL"}

<!--en:e3be9381-2-->
[Teoría de la información]{.kicker}

<!--en:d1fb8799-->
Extraer $10^6$ muestras de la normal estándar $Z \sim \mathcal{N}(0, 1)$ confirma la brecha estructural fija de Jensen para $f(x) = e^x$, mientras que mezclar $q$ con $p$ muestra una convergencia cuadrática $O(\varepsilon^2)$ de la divergencia KL:

<!--en:a21b110e-->
- Para $Z \sim \mathcal{N}(0, 1)$, $\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$.

<!--en:542a5403-->
- Cada reducción de $10\times$ en $\varepsilon$ disminuye $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ en un factor de $100\times$.

<!--en:780a0661-->
::: {.slide title="Por qué la convexidad simple puede ser lenta: x² frente a x⁴"}

<!--en:9050d033-->
[Tasas de convergencia]{.kicker}

<!--en:e3c6fb43-->
Tanto $f(x) = x^2$ como $f(x) = x^4$ son suaves y estrictamente convexas con minimizador global único $x^\star = 0$, pero solo $x^2$ es fuertemente convexa. Ejecutar el descenso de gradiente ($\eta = 1/8$, $x_0 = 1$) revela una gran diferencia de velocidad:

<!--en:2796c0b6-->
- En $x^2$ ($\mu = 2$), $x_k = (0.75)^k$ cae por debajo de $10^{-6}$ en $49$ pasos; en $x^4$ ($f''(0) = 0$), el factor de contracción $1 - 4\eta x_k^2 \to 1$ y $x_k \sim 1/\sqrt{k}$ ($f(x_k) \sim 1/k^2$).

<!--en:165fdd8a-->
::: {.slide title="Demostración de la tasa O(1/k) en funciones convexas suaves"}

<!--en:92320639-->
[Demostración de convergencia]{.kicker}

<!--en:81d7acc1-->
Para toda función convexa y $L$-suave $f$ con minimizador $\mathbf{x}^\star$, el descenso de gradiente con $\eta = 1/L$ satisface:

<!--en:d162cd14-->
- **Paso 1: Combinar el lema de descenso y la cota inferior tangente:** Como $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$,
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$

<!--en:34ed45c4-->
- **Paso 2: Completar el cuadrado en una reducción de distancia:**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$

<!--en:bb5f595e-->
- **Paso 3: Sumar telescópicamente para $j = 0, \ldots, k-1$:** Como $f(\mathbf{x}_j)$ no crece, $k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$, independientemente de la dimensión $d$.

<!--en:52dd19f1-->
::: {.slide title="Demostración de la tasa lineal bajo convexidad fuerte"}

<!--en:92320639-2-->
[Demostración de convergencia]{.kicker}

<!--en:73099295-->
Añadir $\mu$-convexidad fuerte eleva la tasa sublineal $O(1/k)$ a una convergencia geométrica (lineal):

<!--en:ea749ebe-->
- **Paso 1: Acotar inferiormente la norma del gradiente por la brecha de suboptimidad:** Minimizar ambos lados de la cota inferior cuadrática $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ respecto a $\mathbf{y}$ (el lado derecho se minimiza en $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$):
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$

<!--en:2526f1eb-->
- **Paso 2: Sustituir en el lema de descenso con $\eta = 1/L$:**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$

<!--en:582851f3-->
- **Contracción geométrica:** Al iterar $k$ pasos se obtiene $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$, lo que alcanza una exactitud relativa $\epsilon$ en $O(\kappa \log(1/\epsilon))$ iteraciones.

<!--en:4d93f125-->
::: {.slide title="Medición del factor de contracción real en cuadráticas"}

<!--en:63718f6d-2-->
[Verificación empírica]{.kicker}

<!--en:2f4003d3-->
Probar el descenso de gradiente con $\eta = 1/L$ en un problema de mínimos cuadrados con valores propios $\mu = 1$ y $L = 10$ ($\kappa = 10$) muestra que la brecha de pérdida real se contrae en $(1 - \mu/L)^2 = 0.81$ y no en $1 - \mu/L = 0.90$:

<!--en:3928dd22-->
- **Por qué el factor queda al cuadrado:** Con $\eta = 1/L$, el primer paso multiplica el error del vector propio rígido por $1 - L/L = 0$; la distancia lenta restante se contrae en $1 - \mu/L = 0.9$ por paso, por lo que la brecha de pérdida cuadrática se contrae en $(1 - \mu/L)^2 = 0.81$.

<!--en:0c6ba39e-->
::: {.slide title="Cuatro reglas de clausura para reconocer pérdidas convexas"}

<!--en:1f29e515-->
[Cálculo convexo]{.kicker}

<!--en:8afceaec-->
- **Sumas no negativas y entradas afines:** $\sum_{i=1}^m w_i f_i(\mathbf{x})$ ($w_i \ge 0$) y $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ conservan la convexidad.

<!--en:18639ae6-->
- **Máximo puntual:** $\max_i f_i(\mathbf{x})$ es convexa porque $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$ (certifica la pérdida de bisagra y $\|\mathbf{w}\|_1$).

<!--en:b03d5ac7-->
- **Composición monótona:** $h(g(\mathbf{x}))$ es convexa cuando $g$ es convexa y $h$ es convexa *y no decreciente* (sin monotonía se obtiene el doble pozo no convexo $(x^2 - 1)^2$).

<!--en:8d7280ca-->
::: {.slide title="Log-sum-exp y la hessiana de covarianza softmax"}

<!--en:1f29e515-2-->
[Cálculo convexo]{.kicker}

<!--en:d9ebe4a6-->
En la entropía cruzada multiclase, $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ tiene gradiente $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$ y una hessiana igual a la covarianza de un vector de clase one-hot $\mathbf{e}_Y$ extraído con $Y \sim \mathbf{s}$:

<!--en:94281aa2-->
- Como $v_Y$ está acotada, $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$ en todo punto ($\tfrac12$-suave), con curvatura nula a lo largo de $\mathbf{1}$ (invariancia ante desplazamientos) y curvatura casi nula cuando las predicciones son seguras.

<!--en:d6629923-->
::: {.slide title="Por qué las redes neuronales profundas no son convexas"}

<!--en:c74a1608-->
[Más allá de la convexidad]{.kicker}

<!--en:ad1e3d46-->
Incluso una red escalar de dos pesos $f(a, b) = (ab - 1)^2$ rompe la convexidad porque la composición con una capa interna no afín infringe las reglas de clausura:

<!--en:5befc1c4-->
- **Conjunto de minimizadores no convexo:** Los minimizadores globales forman la hipérbola $\{ab = 1\}$. El punto medio entre $(1, 1)$ y $(-1, -1)$ es el origen $(0, 0)$, que es un punto de silla con $f(0, 0) = 1$ y valores propios de la hessiana $\pm 2$.

<!--en:4dfbf226-->
- **Simetría de permutación en redes profundas:** Permutar las $m$ unidades ocultas de una capa produce $m!$ vectores de parámetros distintos con idéntica pérdida, cuyos puntos medios colapsan las características ocultas y aumentan la pérdida.

<!--en:7339282e-->
::: {.slide title="La condición de Polyak-Łojasiewicz y el sesgo implícito"}

<!--en:c74a1608-2-->
[Más allá de la convexidad]{.kicker}

<!--en:65b591a7-->
En la demostración de convexidad fuerte, la convexidad se usó *solo* para establecer la **desigualdad de Polyak-Łojasiewicz (PL)**:

<!--en:48dedfb4-->
- **Paisajes PL no convexos:** $f(x) = x^2 + 3\sin^2 x$ tiene $f''(x) \in [-4, 8]$ (no convexa), pero cumple PL con $\mu \approx 0.1755$ y converge linealmente. Las redes anchas sobreparametrizadas cumplen condiciones PL locales en torno a variedades de minimizadores interpolantes, donde el **sesgo implícito** del optimizador selecciona una solución concreta (p. ej., norma $\ell_2$ mínima o margen máximo).

<!--en:c812d48e-->
::: {.slide title="Repaso de conceptos: convexidad, tasas y subgradientes"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:a36280b3-->
Comprobar el dominio de las pruebas de convexidad, los subgradientes y las tasas de convergencia:

<!--en:180ee966-->
1. Se considera $f(x) = x\log x$ en $x > 0$. ¿Es $f$ convexa en $(0, \infty)$? ¿Es $\mu$-fuertemente convexa en $(0, 1]$? ¿Es $\mu$-fuertemente convexa en $(0, \infty)$?

<!--en:ee1df048-->
2. ¿Cuál es el subdiferencial $\partial f(z)$ de la pérdida de bisagra $f(z) = \max(0, 1 - z)$ en el punto anguloso $z = 1$?

<!--en:5a73af4e-->
3. En $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ con $\eta = 1/L = 10^{-3}$, ¿cuántos pasos se necesitan para reducir $f(\mathbf{x}_k) - f^\star$ en un factor de $10^{-6}$ según la cota general $(1 - \mu/L)^k$ frente a la tasa cuadrática exacta $(1 - \mu/L)^{2k}$?

<!--en:ca5ab381-->
**Respuestas:** **(1)** Como $f''(x) = 1/x > 0$, $f$ es estrictamente convexa en $(0, \infty)$. En $(0, 1]$, $f''(x) \ge 1$, así que es $1$-fuertemente convexa. En $(0, \infty)$, $f''(x) = 1/x \to 0$ cuando $x \to \infty$, por lo que ningún $\mu > 0$ puede acotar inferiormente $f''(x)$ de forma global. **(2)** La derivada por la izquierda es $f'_-(1) = -1$ y la derivada por la derecha es $f'_+(1) = 0$, luego $\partial f(1) = [-1, 0]$. **(3)** La cota general de la clase $(1 - 10^{-3})^k \le 10^{-6}$ da $k \approx 13{,}815$ pasos; la contracción cuadrática exacta $(1 - 10^{-3})^{2k}$ la reduce a la mitad, a $\approx 6{,}908$ pasos (y el paso óptimo $\eta^\star = 2/(\mu+L)$ la reduce de nuevo a la mitad, a $3{,}454$).

<!--en:cb6f66c4-->
::: {.slide title="Resumen: convexidad y garantías de optimización"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:66c27d60-->
| Clase de funciones | Condición matemática definitoria | Propiedades del minimizador | Tasa de GD ($\eta = 1/L$) | Ejemplos canónicos |

<!--en:ce0bffd7-->
| **Convexa ($L$-suave)** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$ ($\nabla^2 f \succeq \mathbf{0}$) | Local = global; conjunto de minimizadores convexo | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | Mínimos cuadrados, entropía cruzada logística y softmax |

<!--en:6c5c2cde-->
| **Estrictamente convexa** | Desigualdad estricta de cuerda/tangente para $\mathbf{x} \neq \mathbf{y}$ | Como máximo un minimizador global | Sublineal si $f''(\mathbf{x}^\star) = 0$ (p. ej., $x^4 \sim 1/k^2$) | $x^4$, $e^x$, divergencia KL $D_{\mathrm{KL}}(p \,\|\, q)$ |

<!--en:36cf1f76-->
| **$\mu$-fuertemente convexa** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$ ($\kappa = L/\mu$) | Siempre existe un único minimizador global $\mathbf{x}^\star$ | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | Cualquier pérdida convexa + decaimiento de pesos ridge $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:9812987c-->
| **Convexa no suave** | Hiperplano de soporte $\mathbf{g} \in \partial f(\mathbf{x})$ | $\mathbf{x}^\star$ óptimo $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | $O(1/\sqrt{k})$ con pasos de subgradiente decrecientes | Penalización $\ell_1$ $\|\mathbf{w}\|_1$, pérdida de bisagra de SVM |

<!--en:90b66439-->
| **PL no convexa** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | Todo punto estacionario es un mínimo global | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$; redes anchas interpolantes localmente |
