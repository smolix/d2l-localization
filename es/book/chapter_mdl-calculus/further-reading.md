<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:d2ffd1d7-->
A lo largo de este capítulo demostramos los resultados principales bajo
supuestos limpios que la práctica del aprendizaje profundo suele forzar: una red
ReLU está llena de puntos angulosos, una cinta de modo inverso puede desbordar con facilidad la memoria de la GPU y una
integral de mil dimensiones no cabe en una cuadrícula. Las breves notas
siguientes resumen qué ocurre cuando esos supuestos dejan de cumplirse, seguidas
de una selección de libros de texto, cursos y tutoriales sobre el contenido
central del capítulo. Dos temas inciden directamente en el entrenamiento
cotidiano y conviene leerlos primero: los campos conservativos, que explican en
qué sentido la retropropagación a través de puntos angulosos sigue siendo
válida, y el guardado recursivo de puntos de control, que mantiene la memoria dentro
de límites manejables en cálculos largos. Ninguna otra parte del libro depende
de esta sección.

<!--en:6b973d86-->
## Derivadas en puntos angulosos

<!--en:aff6a25c-->
### Campos conservativos

<!--en:358b97f6-->
Como ilustra la :numref:`sec_mdl-single_variable_calculus`, adoptar la
convención estándar $\mathrm{ReLU}'(0)=0$ conduce a una curiosa anomalía: si
escribimos la función identidad como $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$, la
retropropagación devuelve pendiente $0$ en $x=0$, un número que no es ni la
derivada verdadera ni siquiera un subgradiente válido de $x$. Los
subdiferenciales clásicos no explican este comportamiento, porque sus reglas de
la suma y de la cadena solo valen como inclusiones de conjuntos en cuanto las
funciones que intervienen dejan de ser convexas. Para cerrar esta brecha,
:citet:`Bolte.Pauwels.2021` introducen los *campos conservativos*,
generalizaciones de la derivada con valores en conjuntos que obedecen la regla
de la cadena por construcción y coinciden con el gradiente ordinario fuera de un
conjunto de medida cero. La retropropagación, con cualquier elección fija de
pendiente en cada punto anguloso, devuelve siempre un elemento de uno de estos
campos. ¿Y por qué el conjunto excepcional de puntos angulosos es tan pequeño
que resulta inofensivo? Por el teorema de Rademacher :cite:`Rademacher.1919`,
toda función lipschitziana en $\mathbb R^n$ es diferenciable en casi todo punto,
de modo que los puntos angulosos de la pérdida de una red ReLU ocupan un
conjunto de medida cero.

<!--en:303b85df-->
Ese mismo trabajo resuelve la cuestión práctica de si el descenso de gradiente
estocástico guiado por estos valores de retropropagación sigue convergiendo.
Para pérdidas construidas con capas estándar de redes neuronales, bajo la hipótesis de
iterados acotados y las condiciones habituales sobre los tamaños de paso y el
ruido del gradiente, los iterados convergen al conjunto de puntos críticos donde
el campo conservativo contiene el cero. Esta garantía rige en aritmética exacta,
mientras que en punto flotante de precisión finita los iterados caen de hecho
sobre puntos angulosos. La :numref:`sec_mdl-single_variable_calculus` recoge con
qué frecuencia ocurre esto en tres precisiones numéricas, según las mediciones
de :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` (corregidas en su fe de erratas
de 2023), y muestra lo poco que acaba afectando al entrenamiento la elección de
$\mathrm{ReLU}'(0)$.

<!--en:6e481674-->
### Métodos de subgradiente

<!--en:862dfc2d-->
La optimización suave se apoya en el lema de descenso, que garantiza que un paso
pequeño en sentido opuesto al gradiente reduce el objetivo. Las funciones no
suaves rompen esa garantía: en el mínimo de $|x|$, el subgradiente válido
$\tfrac12$ apunta en realidad cuesta arriba, como se muestra en la
:numref:`sec_mdl-single_variable_calculus`. Aun así, el método de subgradiente
converge, porque su análisis sigue la distancia euclidiana a un minimizador en
lugar del valor del objetivo en sí. Con tamaños de paso decrecientes que cumplen
$\sum_t\eta_t=\infty$ y $\sum_t\eta_t^2<\infty$, el mejor valor del objetivo
observado hasta el momento converge al mínimo. Obtener la tasa de convergencia
óptima exige otro esquema: para una función convexa cuyos subgradientes tienen
norma como máximo $G$, partiendo a distancia $R$ de un minimizador, un tamaño de
paso constante $R/(G\sqrt T)$ sitúa al mejor de $T$ iterados a lo sumo a
$RG/\sqrt T$ del mínimo. Cuando la dimensión supera $T$, ningún método basado
únicamente en subgradientes puede mejorar esta tasa en más de un factor
constante :cite:`Nesterov.2018`. Para un desarrollo sistemático del cálculo
subdiferencial, incluidas las condiciones exactas en que la regla de la suma se
cumple con igualdad, véase :citet:`Rockafellar.1970`.

<!--en:44bd0467-->
## Derivadas de aplicaciones vectoriales y matriciales

<!--en:f29c7da0-->
### El teorema del valor medio para aplicaciones con valores vectoriales

<!--en:4a2725c0-->
En una dimensión, el teorema del valor medio de la
:numref:`sec_mdl-single_variable_calculus` garantiza la existencia de un punto
intermedio $\xi$ tal que $f(b)-f(a)=f'(\xi)(b-a)$. Resulta tentador suponer que
la misma igualdad vale para curvas con valores vectoriales
$\boldsymbol\gamma:\mathbb R\to\mathbb R^n$, pero falla por completo.
Consideremos la circunferencia unitaria $\boldsymbol\gamma(t)=(\cos t,\sin t)$:
tras una vuelta completa en $t=2\pi$, la curva vuelve a su punto de partida, de
modo que $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$, pero la
velocidad $\boldsymbol\gamma'(\xi)$ tiene longitud unitaria y nunca vale
$\mathbf 0$ para ningún $\xi$. Lo único que sobrevive en dimensiones superiores
es la *desigualdad del valor medio*,
$\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$
(teorema 5.19 de :citet:`Rudin.1976`). Por fortuna, las cotas de Taylor de la
:numref:`sec_mdl-multivariable_calculus` nunca necesitan una versión vectorial
del teorema, porque restringen una pérdida escalar a un segmento de recta, donde
se aplica directamente el teorema ordinario de una variable.

<!--en:9d2f8415-->
### Matrices jacobianas de aplicaciones con valores matriciales

<!--en:792c9e0f-->
En la :numref:`sec_mdl-matrix-calculus` diferenciamos pérdidas escalares, de
modo que cada gradiente tiene convenientemente la misma forma que su variable
matricial. Sin embargo, al diferenciar una función con valores matriciales
respecto a una entrada matricial, la derivada completa se convierte en un array
de cuatro índices. Una forma habitual de mantener un álgebra lineal y familiar
consiste en aplanar ambas matrices con el operador de apilamiento por columnas
$\operatorname{vec}$, lo que transforma el tensor de cuatro índices en una
matriz jacobiana ordinaria. Con este aplanamiento, una diferencial matricial
$d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ pasa a ser
$d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$,
y la regla de la cadena se reduce a multiplicar productos de Kronecker.
:citet:`Giles.2008b` ofrece un útil catálogo de reglas de diferenciación directa
e inversa para productos de matrices, inversas, determinantes y descomposiciones
matriciales estándar.

<!--en:0a27cc09-->
## Diferenciación automática

<!--en:e876fc98-->
### Acumulación óptima de matrices jacobianas

<!--en:e9f3b586-->
Como muestra la :numref:`sec_mdl-matrix-calculus`, cambiar el orden en que
multiplicamos una cadena de matrices jacobianas puede alterar el costo
computacional en un factor del orden de la anchura de la capa. Para una cadena
lineal de $K$ factores, hallar la parentización más barata es el problema
clásico de la multiplicación encadenada de matrices, que la programación
dinámica resuelve en tiempo $O(K^3)$. Un grafo computacional general con ramas y
conexiones de salto abre un espacio mucho mayor de órdenes de eliminación: cada
nodo intermedio se puede eliminar multiplicando las derivadas parciales de sus
aristas entrantes y salientes, en cualquier secuencia. Encontrar el orden de
eliminación con el menor número de multiplicaciones resulta ser NP-completo
:cite:`Naumann.2008`. Por tanto, los frameworks de aprendizaje profundo no
intentan una optimización global del orden de eliminación; en su lugar, ofrecen
el modo directo, el modo inverso y sus composiciones, y dejan la elección del
modo en manos de quien los usa. :citet:`Griewank.Walther.2008` desarrollan la
eliminación de vértices, aristas y caras en toda su generalidad y repasan las
heurísticas empleadas por los compiladores de derivadas.

<!--en:a06624e4-->
### Guardado recursivo de puntos de control

<!--en:094675ad-->
El esquema de guardado selectivo de un nivel de la
:numref:`sec_mdl-matrix-calculus-autodiff` reduce el pico de memoria de
activaciones a $T/s+s$ estados almacenados y alcanza $2\sqrt T$ con el tamaño de
bloque óptimo $s$, a costa de una pasada hacia adelante adicional
:cite:`Chen.Xu.Zhang.ea.2016`. En secuencias muy largas o en solucionadores
iterativos desenrollados, incluso una memoria $O(\sqrt T)$ puede resultar
excesiva. Al aplicar la misma idea de forma recursiva dentro de cada segmento
recalculado, la memoria desciende hasta $O(\log T)$ con un recálculo de
$O(T\log T)$ :cite:`Griewank.1992`. Cuando cada paso tiene el mismo costo, el
esquema binomial de puntos de control de Griewank es demostrablemente
óptimo para cualquier presupuesto fijo de memoria :cite:`Griewank.Walther.2008`.
En la práctica, las utilidades de guardado selectivo implementan un nivel
por cada bloque marcado.

<!--en:17f669c1-->
PyTorch ofrece `torch.utils.checkpoint`.

<!--en:27148441-->
TensorFlow ofrece `tf.recompute_grad`.

<!--en:9ff8db7f-->
JAX ofrece `jax.checkpoint`; al anidar esos bloques se puede construir
manualmente un esquema recursivo.

<!--en:ddd1af4b-->
### Modo de Taylor

<!--en:73310c4e-->
Calcular una $k$-ésima derivada direccional mediante $k$ anidamientos de la
diferenciación automática en modo directo resulta ineficiente, porque cada
anidamiento duplica el estado y arrastra $2^k$ componentes por valor. El *modo
de Taylor* evita esta explosión exponencial al sustituir los números duales por
series de potencias truncadas $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$
sujetas a $\varepsilon^{k+1}=0$. Cada operación elemental propaga los $k+1$
coeficientes en una sola pasada: la multiplicación convoluciona las dos
secuencias de coeficientes en $O(k^2)$ operaciones, y las funciones
trascendentes como $\exp$, $\log$ y $\sin$ se obtienen mediante recurrencias del
mismo costo $O(k^2)$ :cite:`Griewank.Walther.2008`. El ejercicio sobre el
cálculo de segundas derivadas en una sola pasada hacia adelante de la
:numref:`sec_mdl-matrix-calculus-autodiff` corresponde al caso $k=2$.

<!--en:1ffe76e6-->
`jax.experimental.jet` implementa el modo de Taylor para un orden $k$
arbitrario.

<!--en:d48bdc26-->
### Gradientes directos

<!--en:40b1e987-->
La diferenciación en modo inverso exige almacenar una cinta de valores
intermedios, mientras que el modo directo prescinde de la cinta, pero requiere
una pasada por cada parámetro de entrada.
:citet:`Baydin.Pearlmutter.Syme.ea.2022` sortean ambos costos con una sola
pasada hacia adelante a lo largo de una tangente gaussiana aleatoria
$\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$, de la que toman
$(\nabla\ell^\top\mathbf v)\,\mathbf v$ como estimación estocástica del
gradiente. Como $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$, la estimación
es insesgada y, para $n$ parámetros, su error cuadrático medio es
$(n+1)\|\nabla\ell\|^2$. La cinta de memoria desaparece por completo, pero la
contrapartida es severa: el error de estimación típico es aproximadamente
$\sqrt n$ veces la norma del gradiente verdadero, algo manejable en modelos
pequeños, pero prohibitivo a la escala de las redes neuronales modernas.

<!--en:3484711e-->
## Integración

<!--en:76ccb530-->
### La integral de Lebesgue

<!--en:3afd9d00-->
La integral de Riemann divide el dominio en intervalos, una estrategia que falla
en funciones muy discontinuas: como se muestra en la
:numref:`sec_mdl-integral_calculus`, la función indicadora de los números
racionales tiene sumas etiquetadas que nunca se estabilizan, e incluso un límite
puntual de funciones integrables en el sentido de Riemann no tiene por qué
seguir siéndolo. La idea de Lebesgue consiste en dividir el recorrido en lugar
del dominio: medir el tamaño del conjunto donde $f$ supera cada nivel de altura
y sumar esas medidas. Los conjuntos de medida cero, como los números racionales
o la semirrecta $\theta=0$ en coordenadas polares, no aportan nada, de modo que
la función indicadora de los racionales tiene integral igual a $0$. Tanto la
:numref:`sec_mdl-integral_calculus` como la
:numref:`sec_mdl-expectation-gradients` invocan sin demostración tres teoremas
fundamentales de esta teoría: el de Fubini-Tonelli, el cambio de variables en
$n$ dimensiones y la derivación bajo el signo integral en un dominio infinito.
Los tres se apoyan en los teoremas de convergencia monótona y convergencia
dominada, que precisan cuándo se puede intercambiar un límite con una integral:
si $f_k\to f$ puntualmente y $|f_k|\le g$ para una única función integrable $g$,
entonces $\int f_k\to\int f$ :cite:`Folland.1999`.

<!--en:aa9afb07-->
### Cuasi-Monte Carlo

<!--en:380436fc-->
En la :numref:`subsec_mdl-monte-carlo` comparamos una cuadrícula de segundo
orden, cuyo error decae como $N^{-2/d}$, con la integración de Monte Carlo,
cuyo error decae como $N^{-1/2}$ con independencia de la dimensión. Sin embargo,
las muestras aleatorias puras dejan inevitablemente agrupaciones
accidentales y huecos vacíos. Los conjuntos de puntos de *baja discrepancia*
(como las sucesiones de Sobol, las sucesiones de Halton y las reglas de
retículo) se construyen para cubrir el cubo unitario de forma mucho más
uniforme, y alcanzan un error de $O(N^{-1}(\log N)^d)$ para integrandos de
variación acotada (en el sentido de Hardy y Krause). Tomada únicamente como
garantía en el peor caso, esta cota resulta aleccionadora: si se ignoran las
constantes, solo cae por debajo de $N^{-1/2}$ a partir de varios miles de puntos
para $d=2$ y a partir de $10^{15}$ puntos para $d=5$. En la práctica, el método
cuasi-Monte Carlo suele superar al de Monte Carlo ordinario incluso en
dimensiones altas, por lo general porque los integrandos reales dependen
principalmente de un número reducido de coordenadas efectivas a la vez. Como un
conjunto determinista de puntos no ofrece una barra de error integrada, el
*cuasi-Monte Carlo aleatorizado* desplaza o permuta aleatoriamente los puntos
para que las réplicas independientes proporcionen una estimación insesgada de la
varianza. :citet:`Owen.2013` trata tanto los métodos deterministas como los
aleatorizados en los capítulos 15 a 17.

<!--en:26a4906a-->
### Estimadores del gradiente más allá de la función score y la reparametrización

<!--en:aca1b809-->
En la :numref:`sec_mdl-expectation-gradients` dedujimos los estimadores con la
función score y por reparametrización, y redujimos la varianza del estimador con la
función score con un nivel de referencia constante. Las variables de control más
sofisticadas aprovechan la estructura del propio modelo: REBAR
:cite:`Tucker.Mnih.Maddison.ea.2017` resta el gradiente por reparametrización de una
relajación continua al estimador con la función score y vuelve a sumar su esperanza
analítica, lo que reduce la varianza y mantiene insesgado el estimador para
variables aleatorias discretas. Las propias relajaciones continuas, como
Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` y los
estimadores straight-through :cite:`Bengio.Leonard.Courville.2013`, ofrecen una varianza baja a costa de
introducir sesgo respecto al objetivo discreto original. Un tercer enfoque, las
*derivadas con valores de medida*, expresa la derivada de una densidad de
probabilidad como una diferencia escalada de dos densidades y estima el
gradiente mediante el muestreo de ambas. :citet:`Mohamed.Rosca.Figurnov.ea.2020`
unifican las tres familias en un mismo marco y detallan las condiciones en las
que se aplica cada una.

<!--en:5fd245f8-->
## Libros, cursos y tutoriales

<!--en:f3e47eb0-->
**Libros**

<!--en:68dc8bfa-->
- [Mathematics for Machine Learning](https://mml-book.github.io/), de Deisenroth, Faisal y Ong: el capítulo 5 («Vector Calculus») trata los gradientes, las matrices jacobianas y la regla de la cadena para el aprendizaje automático (:numref:`sec_mdl-single_variable_calculus` y :numref:`sec_mdl-multivariable_calculus`).

<!--en:22f58cb0-->
- [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/), de Gilbert Strang (MIT OpenCourseWare): un libro de texto gratuito cuyos capítulos sobre integrales, el teorema fundamental y las integrales múltiples acompañan a la :numref:`sec_mdl-integral_calculus`.

<!--en:04840500-->
- [The Matrix Cookbook](https://archive.org/details/imm3274), de Petersen y Pedersen: una tabla de referencia de identidades de derivadas matriciales útil para comprobar resultados obtenidos con el método diferencial (:numref:`sec_mdl-matrix-calculus`).

<!--en:b4291163-->
- [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761), de Griewank y Walther, y [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078), de Naumann: las monografías de referencia sobre el modo directo y el modo inverso, los VJP y los JVP, el guardado de puntos de control y los compiladores de derivadas (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:6eeb657c-->
**Cursos y tutoriales**

<!--en:0fa7dd2a-->
- [Essence of Calculus](https://www.3blue1brown.com/topics/calculus), de 3Blue1Brown, [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) y [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/) en MIT OpenCourseWare.

<!--en:fc48b701-->
- [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/), de Edelman y Johnson (MIT OCW), [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/), de Parr y Howard, y [matrixcalculus.org](https://www.matrixcalculus.org/), de Laue, Mitterreiter y Giesen.

<!--en:8c4697b5-->
- [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/), de Christopher Olah, [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf), de Baydin et al., [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) y [Autodidax](https://docs.jax.dev/en/latest/autodidax.html) en la documentación de JAX (:numref:`sec_mdl-matrix-calculus-autodiff`), y [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html), de Mohamed et al., sobre el estimador con la función score (REINFORCE), el estimador por reparametrización y la reducción de varianza con variables de control (:numref:`sec_mdl-expectation-gradients`).

<!--en:9b6632a7-->
[Discusiones](https://d2l.discourse.group/t/36858)
