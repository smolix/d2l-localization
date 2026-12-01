<!--en:9c9d630d-->
# Vectores, ángulos y proyecciones

<!--en:5bc50d68-->
A lo largo de los capítulos de Fundamentos, representamos cada entrada como un
vector: una imagen pasó a ser una lista de valores de píxeles y una palabra se
convirtió en un embedding. En esencia, los modelos de aprendizaje automático
aplican tres operaciones geométricas a estos vectores. Los *comparan*, como
cuando medimos si dos embeddings son similares; los *ajustan*, como cuando
buscamos la combinación de características que mejor se aproxima a un conjunto
de valores objetivo; y los *separan*, como cuando un clasificador decide a qué
lado de una frontera cae una entrada. En el plano bidimensional, cada una de
estas operaciones corresponde a una imagen familiar de longitudes, ángulos y
sombras. Sin embargo, las entradas reales viven en espacios de cientos o miles
de dimensiones que nadie puede dibujar. ¿Siguen teniendo sentido allí esas
imágenes geométricas?

<!--en:7ee4d288-->
Distinguir camisetas de pantalones ofrece una prueba concreta. Cada imagen de
Fashion-MNIST de $28 \times 28$ (:numref:`sec_fashion_mnist`) es una lista de
$784$ intensidades de píxel, por lo que es un punto en $\mathbb{R}^{784}$.
Consideremos la regla más sencilla imaginable: calcular la media de las
camisetas y la media de los pantalones, y asignar cada imagen nueva a la media
que quede más cerca. En el plano, «más cerca» es algo que podemos comprobar a
simple vista; en $\mathbb{R}^{784}$, se convierte en un cálculo que solo
requiere un producto escalar por imagen. En las $2{,}000$ imágenes de prueba de
estas dos clases, esta regla acierta alrededor del $92\%$ de las veces. El
hecho de que una regla tan sencilla funcione tan bien muestra que las dos nubes
de puntos están bien separadas y que nociones geométricas como la distancia
conservan su sentido incluso donde no podemos verlas.

<!--en:cbcdeee9-->
Lo que traslada la geometría del plano a dimensiones arbitrarias es el producto
escalar. Las longitudes son raíces cuadradas de productos escalares, la sombra
de un vector sobre otro es un cociente de productos escalares y el ángulo entre
dos vectores se define directamente a partir de ellos. Desarrollamos esta
geometría en tres etapas. En primer lugar, estudiamos un par de vectores: la proyección
sobre una recta, el ángulo entre ellos y la desigualdad de Cauchy-Schwarz, que
demostramos algebraicamente en la :numref:`sec_linear-algebra` y que volvemos a
demostrar aquí a partir de un triángulo rectángulo. En segundo lugar,
introducimos el lenguaje de los subespacios (espacio generado, independencia,
base y dimensión), en el que se apoya el resto del capítulo, y resolvemos el
problema de mínimos cuadrados como una proyección, con la factorización QR como
herramienta de cálculo. En tercer lugar, llevamos estas ideas a imágenes de
alta dimensión, nos preguntamos cuán similares son los vectores no relacionados
en $\mathbb{R}^d$ e interpretamos un clasificador lineal como un hiperplano.

<!--en:0182e39c-->
Tres resultados destacan sobre el resto: el residuo de una proyección es
ortogonal a la recta o al subespacio sobre el que proyectamos, lo que convierte
a la proyección en el punto más cercano; la desigualdad de Cauchy-Schwarz, que
garantiza que los ángulos sigan estando bien definidos en cualquier dimensión;
y la escala típica $1/\sqrt{d}$ del coseno entre direcciones aleatorias en
$\mathbb{R}^d$. Salvo la carga del conjunto de datos, todo el código de esta
sección utiliza únicamente NumPy y se ejecuta de forma idéntica en todos los
frameworks.

<!--en:43823348-->
## Los vectores y su geometría

<!--en:d7802703-->
### Puntos y direcciones

<!--en:cb61033d-->
Podemos imaginar un vector de dos maneras complementarias. Visto como un
*punto*, $\mathbf{v} = (3, 2)$ señala la posición situada $3$ unidades a la
derecha del *origen* y $2$ unidades hacia arriba. Este punto de vista
transforma un conjunto de datos entero en una nube de puntos y convierte una
tarea de clasificación, como distinguir camisetas de pantalones, en el problema
geométrico de separar dos nubes. Visto como una *dirección* (o desplazamiento),
el mismo vector indica avanzar $3$ pasos hacia la derecha y $2$ pasos hacia
arriba. Como un desplazamiento puede empezar en cualquier lugar, todas las
flechas paralelas de la :numref:`fig_mdl-la-vectors` representan el mismo
vector.

<!--en:95cb6fca-->
![Dos maneras de interpretar un vector: como un *punto* con coordenadas $(x, y)$ (izquierda) o como una *dirección*, una flecha que puede empezar en cualquier lugar, de modo que todas las flechas mostradas representan el mismo vector $(3, 2)$ (derecha).](../img/mdl-la-vectors.svg)

<!--en:6427ec43-->
El enfoque de dirección hace que la suma de vectores sea inmediata: se sigue la
primera flecha y, desde su punta, se sigue la segunda, como muestra la
:numref:`fig_mdl-la-vector-add`.

<!--en:32984767-->
![Suma de vectores visualizada extremo con origen: se sigue la primera flecha y luego la segunda desde donde termina la primera.](../img/mdl-la-vector-add.svg)

<!--en:5e069ed1-->
La resta funciona del mismo modo. Como
$\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$, la diferencia
$\mathbf{u}-\mathbf{v}$ es la flecha de desplazamiento que nos lleva del punto
$\mathbf{v}$ al punto $\mathbf{u}$.

<!--en:63536ed4-->
Todo lo demás en esta sección surge de una sola operación, el *producto
escalar* introducido en la :numref:`sec_linear-algebra`. Dados dos vectores
$\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, multiplica sus elementos
correspondientes y suma los resultados:

<!--en:d4c9e49e-->
Como el producto escalar es simétrico,
$\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$, a menudo lo
escribimos como $\mathbf{u}\cdot\mathbf{v}$: empleamos el punto cuando
imaginamos dos flechas y la transpuesta cuando el producto aparece dentro de
una expresión matricial. Para $\mathbf{u} = (1, 3)$ y $\mathbf{v} = (2, 1)$,
tenemos $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$, y la longitud al cuadrado de
$\mathbf{u}$ es $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$.

<!--en:4f07e707-->
### Proyección sobre una recta

<!--en:fb98743b-->
¿Qué parte de un vector $\mathbf{v}$ apunta en la dirección de otro vector
$\mathbf{w}$? Dicho de otro modo, ¿qué múltiplo escalar $t\mathbf{w}$ es el más
cercano a $\mathbf{v}$? Este es el problema de ajuste más sencillo del álgebra
lineal: aproximamos $\mathbf{v}$ con una sola dirección y buscamos el mejor
coeficiente $t$.

<!--en:7fb2c9c3-->
Probemos esto con nuestro par $\mathbf{v} = (1, 3)$ y $\mathbf{w} = (2, 1)$
evaluando algunos valores de $t$. Para $t = 1$, el error
$\mathbf{v} - t\mathbf{w} = (-1, 2)$ tiene longitud al cuadrado $5$. Para
$t = 0.5$, el error es $(0, 2.5)$ con longitud al cuadrado $6.25$; para
$t = 1.5$, es $(-2, 1.5)$, de nuevo con longitud al cuadrado $6.25$. El mínimo
se alcanza en $t = 1$ y proporciona el punto más cercano, $(2, 1)$. Llamamos
*residuo* al error restante. Aquí el residuo es $\mathbf{r} = (-1, 2)$;
observemos su producto escalar con $\mathbf{w}$:
$\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. El error más corto forma un ángulo recto con la recta.
Mejor aún, las longitudes al cuadrado cumplen una relación de
triángulo rectángulo: $\|\mathbf{v}\|^2 = 10$, el punto más cercano tiene
longitud al cuadrado $5$, el residuo tiene longitud al cuadrado $5$ y
$10 = 5 + 5$.

<!--en:78ef8837-->
Este patrón se cumple en cualquier dimensión.

<!--en:f11f6e46-->
**Proposición (proyección ortogonal).** *Sea $\mathbf{w} \neq \mathbf{0}$. El
múltiplo de $\mathbf{w}$ más cercano a $\mathbf{v}$ es*

<!--en:b4cb8a0e-->
*y el residuo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$
cumple $\mathbf{r}\cdot\mathbf{w} = 0$.*

<!--en:7392742b-->
**Demostración.** Minimizamos el error cuadrático en función de $t$. Al
desarrollar el producto escalar de $\mathbf{v} - t\mathbf{w}$ consigo mismo
obtenemos una función cuadrática de $t$,

<!--en:ad464355-->
Como su coeficiente principal $\|\mathbf{w}\|^2$ es positivo, $q(t)$ tiene un
único mínimo donde se anula su derivada
$q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$, es decir, en
$t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$. Al
sustituir $t^\star$ obtenemos la :eqref:`eq_mdl-projection`. Al comprobar el
residuo, encontramos
$\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$.
$\blacksquare$

<!--en:64f6be81-->
En nuestro ejemplo, $q(t) = 5t^2 - 10t + 10$, que alcanza su valor mínimo de
$5$ en $t^\star = 5/5 = 1$, lo que confirma los valores que probamos. Llamamos
a $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ la *proyección*, o *sombra*, de
$\mathbf{v}$ sobre $\mathbf{w}$. La proyección recoge la parte de $\mathbf{v}$
alineada con $\mathbf{w}$, mientras que el residuo recoge la parte
perpendicular a él. Observemos por qué exigimos $\mathbf{w} \neq \mathbf{0}$:
el vector cero no define ninguna dirección y tomar $\mathbf{w} = \mathbf{0}$
obligaría a dividir entre cero.

<!--en:3c8c7e7e-->
Ese ángulo recto es la razón por la que las longitudes al cuadrado se suman con
tanta limpieza. Dos vectores $\mathbf{a}$ y $\mathbf{b}$ son *ortogonales*
siempre que $\mathbf{a}\cdot\mathbf{b} = 0$. Al desarrollar la longitud al
cuadrado de su suma obtenemos el *teorema de Pitágoras*,

<!--en:17fcc80b-->
En cualquier dimensión, las componentes ortogonales suman sus longitudes al
cuadrado sin término cruzado. Al aplicar esto a la descomposición
$\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$
obtenemos
$\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$,
que en nuestro ejemplo es $10 = 5 + 5$.

<!--en:6bd8ab0a-->
También necesitaremos la longitud de la sombra junto con un signo que indique
si apunta en el mismo sentido que $\mathbf{w}$ o en el sentido opuesto. Al
multiplicar el coeficiente $t^\star$ por $\|\mathbf{w}\|$ obtenemos esta
*longitud con signo*:

<!--en:e2b6348d-->
En nuestro ejemplo es igual a $5/\sqrt{5} = \sqrt{5}$, la longitud de $(2, 1)$.
Esta longitud con signo reaparecerá al final de la sección como la distancia
con signo de un punto a un hiperplano. La :numref:`fig_mdl-la-projection`
ilustra toda esta geometría.

<!--en:68c6ab69-->
![(a) La proyección (sombra) de $\mathbf{v}=(1, 3)$ sobre $\mathbf{w}=(2, 1)$ es $(2, 1)$; el residuo $(-1, 2)$ forma un ángulo recto con $\mathbf{w}$, de modo que $\|\mathbf{v}\|^2 = 10 = 5 + 5$. (b) El caso de igualdad de Cauchy-Schwarz: $\mathbf{v}$ es colineal con $\mathbf{w}$ y el residuo se anula.](../img/mdl-la-projection.svg)

<!--en:5157fe18-->
### Cauchy-Schwarz y el ángulo

<!--en:5034ed7d-->
En $784$ dimensiones no existe ningún transportador de ángulos. ¿Puede seguir
teniendo sentido «el ángulo entre dos imágenes»? Sorprendentemente, la
respuesta proviene de una pregunta mucho más sencilla: ¿puede la sombra de un
vector ser más larga que el propio vector? El panel (a) de la
:numref:`fig_mdl-la-projection` indica que no, porque la sombra es un cateto de
un triángulo rectángulo cuya hipotenusa es $\mathbf{v}$. El teorema de
Pitágoras convierte esa imagen en una demostración válida en cualquier
dimensión.

<!--en:20fd32c9-->
**Proposición (Cauchy-Schwarz).** *Para todos los vectores $\mathbf{v}, \mathbf{w}$,*

<!--en:c2873e0f-->
*y la igualdad se cumple si y solo si $\mathbf{v}$ y $\mathbf{w}$ son
colineales (uno es un múltiplo escalar del otro).*

<!--en:9c1f295e-->
**Demostración.** Si $\mathbf{w} = \mathbf{0}$, ambos miembros se anulan y los
vectores son colineales. En caso contrario, descomponemos $\mathbf{v}$ en su
proyección sobre $\mathbf{w}$ y su residuo ortogonal $\mathbf{r}$. Por el
teorema de Pitágoras (:eqref:`eq_mdl-pythagoras`),

<!--en:cd096625-->
Al multiplicar ambos miembros por $\|\mathbf{w}\|^2$ y tomar raíces cuadradas
obtenemos la desigualdad. La igualdad se cumple exactamente cuando
$\mathbf{r} = \mathbf{0}$, es decir, $\mathbf{v} = t^\star\mathbf{w}$.
Recíprocamente, si $\mathbf{v} = t\mathbf{w}$, entonces
$|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$.
$\blacksquare$

<!--en:fa7a1120-->
En términos sencillos, la sombra de un vector nunca es más larga que el propio
vector y solo iguala su longitud cuando no queda nada en el residuo. Mientras
que en la :numref:`sec_linear-algebra` demostramos Cauchy-Schwarz de forma
algebraica, aquí se deduce directamente del panel (a) de la
:numref:`fig_mdl-la-projection`, y el panel (b) muestra el caso de igualdad.

<!--en:ad1703e5-->
Ahora podemos definir ángulos en cualquier dimensión. En el plano, el teorema
del coseno da $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$
(:numref:`sec_linear-algebra`). En $\mathbb{R}^d$ no tenemos ningún triángulo
físico que medir, así que convertimos esta identidad en una definición. Para
dos vectores no nulos $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, el *ángulo*
entre ellos es

<!--en:6d39c8db-->
Como $\arccos$ solo está definida en $[-1, 1]$, esta fórmula tiene sentido solo
si el cociente pertenece a ese intervalo, y la desigualdad de Cauchy-Schwarz
garantiza que siempre ocurre así. Por tanto, el ángulo queda bien definido en
cualquier dimensión y la fórmula del producto escalar del plano se cumple ahora
en todo espacio como consecuencia inmediata:

<!--en:e027dd9b-->
Los dos casos de igualdad de Cauchy-Schwarz corresponden a $\theta = 0$
(vectores que apuntan en el mismo sentido) y $\theta = \pi$ (vectores que
apuntan en sentidos opuestos).

<!--en:fd46839c-->
Surge una objeción natural: ¿coincide esta definición algebraica con el ángulo
que mediría realmente un transportador? Sí. Dos vectores cualesquiera están
contenidos en un mismo plano (o en una recta, si son colineales), y en ese
plano rige la geometría ordinaria. La proyección nos da coordenadas
rectangulares en ese plano: definimos $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$
y, siempre que $\mathbf{r} \neq \mathbf{0}$,
$\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$. Estos dos vectores tienen longitud
unitaria y son ortogonales, de modo que los productos escalares de sus
combinaciones se comportan igual que los productos escalares en $\mathbb{R}^2$.
En este sistema de coordenadas, $\mathbf{w} = (\|\mathbf{w}\|, 0)$ y
$\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$.
El ángulo que mide un transportador entre estas dos flechas del plano tiene
coseno $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$, lo que
coincide con la :eqref:`eq_mdl-angle_formula`. Para nuestro par de ejemplo
$\mathbf{v} = (1, 3)$ y $\mathbf{w} = (2, 1)$, obtenemos
$\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, por lo que
$\theta = 45^\circ$.

<!--en:c37d00ee-->
Para vectores no nulos, la ortogonalidad significa $\theta = \pi/2$. Definir la
ortogonalidad mediante $\mathbf{v}\cdot\mathbf{w} = 0$ tiene la ventaja
adicional de incluir también al vector cero: es ortogonal a todo vector, aunque
no haya ningún ángulo definido para él.

<!--en:5ee71a04-->
Traducir la :eqref:`eq_mdl-angle_formula` a código solo requiere dos líneas,
con una precaución práctica que conviene señalar. Probémosla con nuestro par de
ejemplo y con un par colineal deliberadamente delicado,
$\mathbf{v} = (10^8 + 1, 3, 7)$ y $3\mathbf{v}$, cuyo coseno exacto es $1$ y
cuyo ángulo exacto es $0$. Para el par colineal, también imprimimos el coseno
directo menos $1$ y el `arccos` sin recortar.

<!--en:3f9251d9-->
El primer número es $0.785 = \pi/4$, que corresponde al ángulo de $45^\circ$ de
nuestro par de ejemplo. Los otros tres valores muestran por qué `np.clip` es
imprescindible. En aritmética exacta, Cauchy-Schwarz mantiene el cociente
dentro de $[-1, 1]$. En aritmética de punto flotante, el redondeo puede
llevarlo más allá del límite en una unidad en el último lugar: aquí el par
colineal produce $1 + 2.2 \times 10^{-16}$, lo que hace que `np.arccos`
devuelva `nan`. Recortar al intervalo $[-1, 1]$ restituye la respuesta
correcta, $0$.

<!--en:7e89e81d-->
Cauchy-Schwarz también demuestra que la longitud de una suma nunca supera la
suma de las longitudes. Al desarrollar $\|\mathbf{v} + \mathbf{w}\|^2$ y acotar
el término cruzado $2\,\mathbf{v}\cdot\mathbf{w}$ por
$2\,\|\mathbf{v}\|\|\mathbf{w}\|$ mediante la :eqref:`eq_mdl-cauchy-schwarz`,
obtenemos la *desigualdad triangular*,
$\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$, tal como en
la :numref:`sec_linear-algebra`.

<!--en:1b1046c8-->
## Subespacios y mínimos cuadrados

<!--en:d3495f0e-->
### Espacio generado, bases y subespacios

<!--en:419d5f9e-->
Supongamos que medimos una magnitud tres veces, en $t = 0, 1, 2$, y queremos
ajustar la mejor recta $C + Dt$ a los datos. Apilamos las mediciones en un
vector $\mathbf{y} \in \mathbb{R}^3$, reunimos los instantes en
$\mathbf{t} = (0, 1, 2)$ y definimos $\mathbf{1} = (1, 1, 1)$. Al evaluar la
recta en los tres instantes obtenemos el vector $C\mathbf{1} + D\mathbf{t}$.
Encontrar la mejor recta equivale, por tanto, a hallar el vector de la forma
$C\mathbf{1} + D\mathbf{t}$ más cercano a $\mathbf{y}$. A medida que $C$ y $D$
recorren todos los números reales, estos vectores candidatos describen un plano
que pasa por el origen en $\mathbb{R}^3$. La proyección sobre una recta abordaba
una sola dirección; para tratar planos y sus análogos en dimensiones superiores,
necesitamos un pequeño conjunto de términos estándar. Quienes ya dominen los
conceptos de espacio generado, bases y subespacios pueden pasar directamente a
la siguiente subsección, donde completamos el ajuste de la recta.

<!--en:bef40482-->
Una suma ponderada $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ se denomina
*combinación lineal* de $\mathbf{v}_1, \ldots, \mathbf{v}_k$. El conjunto de
todas estas combinaciones es su *espacio generado* (en inglés, span),

<!--en:a9e21417-->
En $\mathbb{R}^2$ (:numref:`fig_mdl-la-span`), el espacio generado por un único
vector no nulo es la recta que pasa por el origen en su dirección, mientras que
el espacio generado por dos vectores que no están sobre una misma recta que pasa
por el origen es todo el plano. En nuestro problema de ajuste de una recta, el
conjunto de todos los ajustes candidatos es
$\operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:e12cb16d-->
![Izquierda: el espacio generado por un único vector no nulo $\mathbf{v}$ es el conjunto de todos sus múltiplos escalares, que forma una recta que pasa por el origen y, por tanto, un subespacio de dimensión uno. Derecha: dos vectores que no están sobre una misma recta que pasa por el origen generan todo el plano; el paralelogramo de línea discontinua descompone $\mathbf{x}$ como $2\mathbf{u} + \mathbf{w}$, con coordenadas únicas porque $\mathbf{u}$ y $\mathbf{w}$ son linealmente independientes.](../img/mdl-la-span.svg)

<!--en:b5eefee7-->
Observemos que un espacio generado es siempre cerrado bajo la suma y la
multiplicación por escalares: sumar dos combinaciones lineales, o multiplicar
una por un número real, produce otra combinación lineal. Cualquier conjunto no
vacío de vectores con estas dos propiedades de cerradura se denomina
*subespacio*. Todo subespacio debe contener el vector nulo $\mathbf{0}$ (basta
con multiplicar cualquier elemento por $0$), por lo que una recta o un plano que
no pase por el origen no es un subespacio. En $\mathbb{R}^2$, los únicos
subespacios son el origen por sí solo, las rectas que pasan por el origen y el
propio $\mathbb{R}^2$; en $\mathbb{R}^3$, se suman a la lista los planos que
pasan por el origen.

<!--en:db1a9cbc-->
Una lista de vectores que genera un subespacio puede contener redundancias.
Siempre que un vector ya pertenezca al espacio generado por los demás, podemos
descartarlo sin reducir dicho espacio generado. Una lista de vectores es
*linealmente independiente* cuando no existe tal redundancia, es decir, cuando
la única combinación lineal $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ igual a
$\mathbf{0}$ es la trivial, con todos los $a_i = 0$. Los vectores $\mathbf{1}$ y
$\mathbf{t}$ son linealmente independientes:
$a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ se anula solo
cuando $a_1 = a_2 = 0$.

<!--en:67c38f91-->
Una *base* de un subespacio es una lista de vectores linealmente independientes
que lo genera. Los conocidos vectores $\mathbf{e}_1 = (1, 0)$ y
$\mathbf{e}_2 = (0, 1)$ forman la *base canónica* de $\mathbb{R}^2$, aunque el
par inclinado de la :numref:`fig_mdl-la-span` constituye una base igual de
válida. Un teorema fundamental del álgebra lineal (que usaremos sin
demostración) establece que toda base de un subespacio dado tiene el mismo
número de vectores; ese número común es la *dimensión* del subespacio. Esto da
un significado preciso a la $d$ en «espacio de dimensión $d$»: $\mathbb{R}^d$
tiene dimensión $d$ porque $\mathbf{e}_1, \ldots, \mathbf{e}_d$ forman una base.
Del mismo modo, nuestros ajustes candidatos de recta forman un subespacio
bidimensional de $\mathbb{R}^3$.

<!--en:317ca8f8-->
La independencia lineal es lo que otorga coordenadas únicas a cada punto de un
subespacio. Si $\mathbf{v}_1, \ldots, \mathbf{v}_k$ es una base de un subespacio
$S$, entonces todo $\mathbf{x} \in S$ se puede escribir como
$\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ de una única manera.
Existe al menos una representación porque la base genera $S$. Si existieran dos
representaciones con coeficientes $a_i$ y $b_i$, al restarlas se obtendría
$\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$, y la independencia obliga a que
$a_i = b_i$ para todo $i$.

<!--en:ad2b1e90-->
Una vez fijada una base, un subespacio de dimensión $k$ se comporta exactamente
como $\mathbb{R}^k$: cada punto queda identificado de forma única por su tupla
de coeficientes $(a_1, \ldots, a_k)$. En nuestro ajuste de recta, esas
coordenadas son el intercepto $C$ y la pendiente $D$.

<!--en:629b53ef-->
### Proyección sobre un subespacio

<!--en:381ab7b6-->
Volvamos al ajuste de la recta con mediciones concretas
$\mathbf{y} = (6, 0, 0)$. Buscamos el punto $C\mathbf{1} + D\mathbf{t}$ del plano
$\operatorname{span}(\mathbf{1}, \mathbf{t})$ más cercano a $\mathbf{y}$. Cuando
proyectamos sobre una sola recta, el punto más cercano dejó un residuo ortogonal
a esa recta. Proyectar sobre un plano debería dejar un residuo ortogonal a todo
el plano y, por tanto, ortogonal tanto a $\mathbf{1}$ como a $\mathbf{t}$ (hecho
que demostraremos en breve). Al igualar ambos productos escalares a cero
obtenemos dos ecuaciones lineales con dos incógnitas:

<!--en:223d0bdd-->
Al restar la primera ecuación de la segunda se obtiene $2D = -6$, de modo que
$D = -3$ y $C = 5$. La recta que mejor se ajusta es $5 - 3t$. Sus valores
predichos en $t = 0, 1, 2$ son $(5, 2, -1)$, lo que deja el residuo
$\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$. Ambas comprobaciones de
ortogonalidad se cumplen: $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ y
$\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. El teorema de Pitágoras vuelve a
descomponer limpiamente la longitud al cuadrado de $\mathbf{y}$: $36 = 30 + 6$.
En comparación, proyectar $\mathbf{y}$ solo sobre $\mathbf{1}$ produce el ajuste
constante $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ (la media
muestral), cuyo residuo $(4, -2, -2)$ tiene longitud al cuadrado $24$. Permitir
una pendiente a lo largo de $\mathbf{t}$ reduce el error cuadrático de $24$ a
$6$. La :numref:`fig_mdl-la-least-squares` muestra esta proyección en
$\mathbb{R}^3$.

<!--en:5881c1fd-->
![Mínimos cuadrados como proyección: las mediciones $\mathbf{y}=(6, 0, 0)$ quedan fuera del plano de rectas candidatas $C\mathbf{1}+D\mathbf{t}$; el punto más cercano en el plano es $(5, 2, -1)$ (la recta $5-3t$), y el residuo $(1, -2, 1)$ es perpendicular tanto a $\mathbf{1}$ como a $\mathbf{t}$.](../img/mdl-la-least-squares.svg)

<!--en:806b6db2-->
Para enunciar y demostrar el resultado general con claridad, conviene elegir una
base cuyos vectores sean mutuamente ortogonales y de longitud unitaria. Una base
$\mathbf{q}_1, \ldots, \mathbf{q}_k$ de un subespacio $S \subseteq \mathbb{R}^n$
es *ortonormal* cuando cada vector cumple $\|\mathbf{q}_i\| = 1$ y los vectores
distintos cumplen $\mathbf{q}_i\cdot\mathbf{q}_j = 0$. Toda lista finita
generadora admite una base de este tipo: en la
:numref:`subsec_mdl-gram-schmidt` construimos una usando únicamente la
proyección sobre una recta. Si colocamos estos vectores de base como las
columnas de una matriz $\mathbf{Q}$ de $n \times k$, la ortonormalidad adopta la
forma compacta $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$, ya que el elemento
$(i, j)$ de $\mathbf{Q}^\top\mathbf{Q}$ es $\mathbf{q}_i\cdot\mathbf{q}_j$. A lo
largo de este capítulo, reservamos la letra $\mathbf{Q}$ para una matriz con
columnas ortonormales. La siguiente proposición es el resultado fundamental en el
que más se apoya el resto del capítulo.

<!--en:1065ae07-->
**Proposición (proyección sobre un subespacio).** *Sea $\mathbf{Q}$ una matriz
con columnas ortonormales que generan $S$, y definamos $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$. Entonces, para todo $\mathbf{x} \in \mathbb{R}^n$:*
(i) *$\mathbf{P}\mathbf{x} \in S$, y el residuo $\mathbf{x} -
\mathbf{P}\mathbf{x}$ es ortogonal a todo vector de $S$;*
(ii) *$\mathbf{P}\mathbf{x}$ es el único punto de $S$ más cercano a
$\mathbf{x}$;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ y $\mathbf{P}^\top = \mathbf{P}$.*

<!--en:ac543032-->
**Demostración.** Para (i),
$\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ es una
combinación lineal de las columnas de $\mathbf{Q}$, por lo que pertenece a $S$.
Al multiplicar el residuo por la izquierda por $\mathbf{Q}^\top$ se obtiene

<!--en:0d321c20-->
por lo que el residuo es ortogonal a cada columna $\mathbf{q}_i$ y, en
consecuencia, a toda combinación lineal de ellas. Para (ii), tomemos cualquier
$\mathbf{s} \in S$ y escribamos
$\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$.
Como $\mathbf{P}\mathbf{x} - \mathbf{s}$ pertenece a $S$ mientras que
$\mathbf{x} - \mathbf{P}\mathbf{x}$ es ortogonal a $S$, el teorema de Pitágoras
(:eqref:`eq_mdl-pythagoras`) da

<!--en:70de726d-->
con igualdad solo cuando $\mathbf{s} = \mathbf{P}\mathbf{x}$. Para (iii),
$\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$, y
$\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$.
$\blacksquare$

<!--en:bbf24b27-->
Recíprocamente, la condición de ortogonalidad de (i) identifica de forma única
el punto más cercano. Si algún $\mathbf{s} \in S$ deja un residuo
$\mathbf{x} - \mathbf{s}$ ortogonal a $S$, entonces la diferencia
$\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$
pertenece a $S$ y es a la vez ortogonal a $S$, por lo que es ortogonal a sí
misma; esto obliga a que $\mathbf{s} = \mathbf{P}\mathbf{x}$. Por eso, resolver
las dos ecuaciones de ortogonalidad en nuestro ajuste de recta garantizaba
obtener el punto más cercano.

<!--en:6b0a66d2-->
Cada mitad de la propiedad (iii) tiene un significado geométrico claro. La
identidad $\mathbf{P}^2 = \mathbf{P}$ indica que proyectar una segunda vez no
cambia nada, ya que la primera proyección ya cayó en $S$. La simetría,
$\mathbf{P}^\top = \mathbf{P}$, es lo que hace que la proyección sea
*ortogonal*. Una matriz que cumple $\mathbf{P}^2 = \mathbf{P}$ sin ser simétrica
es un proyector *oblicuo*: lleva vectores a su espacio columna a lo largo de
una dirección inclinada y, por lo general, no alcanza el punto más cercano
(:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`). En el caso
unidimensional $k = 1$, al tomar la única columna unitaria
$\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$, $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$
se reduce directamente a la proyección sobre una recta de la
:eqref:`eq_mdl-projection`.

<!--en:b116e9c4-->
Nuestro ajuste de recta es un ejemplo de *mínimos cuadrados*, el problema de
optimización en el corazón de la regresión lineal. Sea $\mathbf{A}$ una matriz
de datos cuyas filas son ejemplos y cuyas columnas son características, y sea
$\mathbf{y}$ el vector de valores objetivo. El método de mínimos cuadrados busca
el vector de coeficientes $\mathbf{x}$ que minimiza el error cuadrático:

<!--en:2ea316d1-->
A medida que $\mathbf{x}$ recorre todos los vectores de coeficientes,
$\mathbf{A}\mathbf{x}$ describe el espacio generado por las columnas de
$\mathbf{A}$, conocido como su *espacio columna* $\operatorname{col}(\mathbf{A})$.
Por tanto, mínimos cuadrados busca el punto de $\operatorname{col}(\mathbf{A})$
más cercano a $\mathbf{y}$. Por nuestra proposición de proyección, ese punto es
aquel cuyo residuo $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ es ortogonal a cada
columna de $\mathbf{A}$. Al escribir esta condición de ortogonalidad como
$\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$ se
obtienen las *ecuaciones normales*,

<!--en:24a0a268-->
Estas constituyen la forma matricial del sistema de $2 \times 2$ que resolvimos
a mano: para el ajuste de la recta, $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ da
$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$
y $\mathbf{A}^\top\mathbf{y} = (6, 0)$. Siempre que las columnas de $\mathbf{A}$
sean linealmente independientes, $\mathbf{A}^\top\mathbf{A}$ es invertible y los
coeficientes óptimos $\hat{\mathbf{x}}$ son únicos. Incluso cuando las columnas
son dependientes, el vector ajustado $\mathbf{A}\hat{\mathbf{x}}$ sigue siendo
único porque continúa siendo el punto más cercano en
$\operatorname{col}(\mathbf{A})$, aunque más de un vector de coeficientes
$\hat{\mathbf{x}}$ pueda producirlo.

<!--en:e863250c-->
En código, disponemos por tanto de dos formas de calcular el ajuste $5 - 3t$:
resolver directamente las ecuaciones normales o proyectar mediante
$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$. Para obtener $\mathbf{Q}$, llamamos a
`np.linalg.qr`, que construye una base ortonormal para el espacio columna de una
matriz con columnas independientes (construiremos una a mano en la siguiente
subsección).

<!--en:9b7ccddf-->
Ambas vías recuperan nuestro cálculo a mano: los coeficientes $C = 5$ y
$D = -3$, los valores proyectados $(5, 2, -1)$ y el residuo $(1, -2, 1)$. Las
dos normas de comprobación de la segunda línea se anulan salvo el redondeo en
punto flotante, lo que confirma $\mathbf{P}^2 = \mathbf{P}$ y
$\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$.

<!--en:f30c7218-->
En un problema diminuto y bien comportado como este, ambos métodos coinciden por
completo. Sin embargo, cuando las columnas de $\mathbf{A}$ son casi
dependientes, formar $\mathbf{A}^\top\mathbf{A}$ eleva al cuadrado el número de
condición del problema, es decir, su sensibilidad a los errores de redondeo
(como mostraremos en la :numref:`subsec_mdl-condition-number`). Por ese motivo,
los solucionadores de mínimos cuadrados en producción evitan las ecuaciones
normales y trabajan en su lugar con una base ortonormal del espacio columna.

<!--en:1e921c1c-->
### Gram-Schmidt y QR

<!--en:96f1ccae-->
¿Cómo construimos en la práctica una base ortonormal? Mediante proyecciones
sucesivas. Dados dos vectores linealmente independientes, conservamos la
dirección del primero y restamos al segundo su sombra a lo largo del primero.
Por nuestra proposición de proyección, lo que queda es ortogonal al primer
vector.

<!--en:792335e2-->
Apliquemos este procedimiento a $\mathbf{a}_1 = (3, 4)$ y
$\mathbf{a}_2 = (1, 0)$. Al normalizar $\mathbf{a}_1$ obtenemos
$\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$. La sombra de $\mathbf{a}_2$ sobre
$\mathbf{q}_1$ es
$(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$.
Al restarla queda $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$, un vector de longitud
$0.8$ que es en efecto ortogonal a $\mathbf{q}_1$ ($0.384 - 0.384 = 0$).
Normalizar este resto produce $\mathbf{q}_2 = (0.8, -0.6)$. Si leemos los pasos
en sentido inverso, expresamos cada vector original en función de la nueva base
ortonormal:

<!--en:c1400eeb-->
En notación matricial, esto es $\mathbf{A} = \mathbf{Q}\mathbf{R}$, donde
$\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$,
$\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$ y
$\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$
recoge los productos escalares $\mathbf{q}_i\cdot\mathbf{a}_j$. Observemos por
qué $\mathbf{R}$ es triangular superior: por construcción, cada $\mathbf{a}_j$
depende solo de $\mathbf{q}_1, \ldots, \mathbf{q}_j$.

<!--en:bf691021-->
Al extender esta idea a cualquier lista linealmente independiente
$\mathbf{a}_1, \ldots, \mathbf{a}_k$ se obtiene el *proceso de Gram-Schmidt*.
Procesamos los vectores en orden: para cada $\mathbf{a}_j$, restamos sus
proyecciones (:eqref:`eq_mdl-projection`) sobre los vectores unitarios
$\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ ya construidos y normalizamos el resto
para obtener $\mathbf{q}_j$. El resultado es a la vez una base ortonormal para
$\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ y la *factorización
QR* $\mathbf{A} = \mathbf{Q}\mathbf{R}$, donde $\mathbf{Q}$ tiene columnas
ortonormales y $\mathbf{R}$ es triangular superior con elementos diagonales
positivos. La independencia lineal es esencial para la factorización, ya que un
vector que ya pertenece al espacio generado por sus predecesores deja un resto
nulo que no se puede normalizar. Si solo queremos una base ortonormal para el
espacio generado, basta con omitir cualquier vector cuyo resto sea nulo y
continuar. Toda lista finita generadora produce, por tanto, una base ortonormal,
lo que justifica la afirmación de existencia en la que nos apoyamos antes.

<!--en:9979f561-->
Las bibliotecas numéricas calculan la factorización QR mediante un algoritmo
distinto basado en reflexiones, que se comporta mucho mejor en aritmética de
punto flotante. Su salida coincide con Gram-Schmidt solo salvo los signos:
cambiar el signo de una columna de $\mathbf{Q}$ junto con la fila
correspondiente de $\mathbf{R}$ deja intacto el producto $\mathbf{Q}\mathbf{R}$.
Cuando $\mathbf{A}$ tiene columnas independientes, esos cambios de signo son la
única ambigüedad. Comparemos nuestro cálculo de Gram-Schmidt en dos pasos con
`np.linalg.qr` y comprobemos que producen las mismas columnas salvo el signo.

<!--en:78f737a8-->
Gram-Schmidt produce $(0.6, 0.8)$ y $(0.8, -0.6)$, mientras que `np.linalg.qr`
devuelve los opuestos de ambas columnas junto con los elementos diagonales $-5$
y $-0.8$ en $\mathbf{R}$: la misma base y, salvo el signo, los mismos productos
escalares $5$, $0.6$ y $0.8$ que hallamos a mano. En punto flotante, también importa el orden en que restamos. Con columnas casi
dependientes, la formulación anterior, conocida como Gram-Schmidt *clásico*,
pierde gradualmente la ortogonalidad
(:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`).

<!--en:fb799edf-->
## Similitud en altas dimensiones

<!--en:3e11721f-->
Hasta este punto, cada resultado venía acompañado de una figura en $\mathbb{R}^2$ o
$\mathbb{R}^3$. Ahora pasamos a espacios que no se pueden dibujar para preguntarnos
hasta qué punto se parecen dos imágenes reales y qué similitud cabe esperar por puro
azar entre vectores no relacionados. Cargamos el conjunto de datos Fashion-MNIST
(:numref:`sec_fashion_mnist`) mediante `d2l.FashionMNIST` como arrays de NumPy y
aplanamos cada imagen en una fila de $784$ píxeles escalada a $[0, 1]$.

<!--en:9a18cdc3-->
Cada una de estas $70{,}000$ imágenes es ahora un punto en $\mathbb{R}^{784}$.

<!--en:cdacda60-->
### Similitud coseno

<!--en:baaf30d4-->
El cociente dentro de la :eqref:`eq_mdl-angle_formula` es la *similitud coseno*
(:numref:`sec_linear-algebra`),

<!--en:dd159002-->
La similitud coseno compara direcciones e ignora las longitudes: una imagen y una
copia suya atenuada al $10\%$ de brillo quedan muy separadas en distancia euclidiana,
pero su similitud coseno sigue siendo $1$.

<!--en:f92b2d05-->
Esa invariancia de escala convierte a la similitud coseno en la métrica estándar para
la recuperación de vecinos más cercanos sobre embeddings y para los objetivos de
aprendizaje contrastivo como SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`, que alinean
las direcciones de los embeddings producidos a partir de dos vistas de la misma imagen.
La capa de atención del Transformer original adopta una decisión distinta: utiliza el
producto escalar *no normalizado* escalado por $1/\sqrt{d}$ (por motivos que
deduciremos en breve), de modo que allí las longitudes de los vectores siguen
aportando información. Muchos modelos posteriores normalizan primero las consultas y
las claves (:numref:`subsec_qk-norm`), lo que vuelve a convertir la puntuación en un
coseno escalado.

<!--en:1aa17ceb-->
### Casi ortogonalidad de direcciones aleatorias

<!--en:301e8003-->
Supongamos que elegimos dos imágenes o dos embeddings no relacionados. ¿Qué similitud
coseno cabe esperar entre ellos por puro azar? Sin un nivel de referencia, no podemos
juzgar si un coseno observado es realmente grande. El nivel de referencia más limpio
proviene de una dirección elegida uniformemente al azar sobre la esfera unitaria, sin
preferencia por ninguna región del espacio.

<!--en:3b1a9ff9-->
**Proposición (casi ortogonalidad).** *Fijemos un vector unitario $\mathbf{u} \in
\mathbb{R}^d$ y sea $\mathbf{v}$ un vector extraído uniformemente de la esfera
unitaria en $\mathbb{R}^d$. Entonces $\cos\theta = \mathbf{u}\cdot\mathbf{v}$
satisface*

<!--en:fe1ec783-->
**Demostración.** Como la distribución uniforme sobre la esfera es invariante frente a
rotaciones, podemos rotar las coordenadas de modo que $\mathbf{u} = \mathbf{e}_1$;
entonces $\cos\theta = v_1$. La distribución tampoco cambia al invertir el signo
$\mathbf{v} \mapsto -\mathbf{v}$, por lo que $\mathbb{E}[v_1] = 0$. Por simetría,
todas las coordenadas tienen el mismo segundo momento $\mathbb{E}[v_i^2]$. Dado que
$\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$, al tomar esperanzas se obtiene
$d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$ y, por tanto,
$\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$. La cota de cola se sigue de
inmediato de la desigualdad de Chebyshev,
$\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$
(:numref:`sec_prob`).
$\blacksquare$

<!--en:caf824ff-->
El coseno típico entre dos direcciones aleatorias es, por tanto, del orden de
$1/\sqrt{d}$. En $d = 784$, la desviación estándar es $1/28 \approx 0.036$, lo que
significa que dos direcciones aleatorias en el espacio de imágenes quedan casi siempre
a pocos grados de la ortogonalidad. La desigualdad de Chebyshev acota la probabilidad
de observar $|\cos\theta| \ge 0.1$ por $1/(784 \cdot 0.01) \approx 0.13$, mientras que
la probabilidad real es inferior a $0.01$. La cota de Chebyshev es holgada porque solo
utiliza la varianza; en la :numref:`sec_mdl-concentration-generalization` aparecen
cotas exponenciales más ajustadas.

<!--en:9f0ccbbb-->
Las dimensiones bajas tienen un aspecto completamente distinto
(:numref:`fig_mdl-la-cosine-highd`). En el plano ($d = 2$), el ángulo entre una
dirección fija y una aleatoria es uniforme en $[0, \pi]$, de modo que caer a menos de
$0.1$ radianes de la ortogonalidad es tan probable como caer a menos de $0.1$ radianes
de la colinealidad (alrededor del $6\%$ en cada caso). Sin embargo, el *coseno* se
acumula cerca de $\pm 1$ porque $\cos\theta$ se aplana cerca de $\theta = 0$ y
$\theta = \pi$: la probabilidad de que $|\cos\theta| > 0.9$ es de aproximadamente
$0.29$, frente a solo $0.06$ para $|\cos\theta| < 0.1$. En $d = 3$, el coseno es
uniforme en $[-1, 1]$, un resultado clásico conocido por Arquímedes. A partir de
$d = 4$, la densidad alcanza su máximo en $0$; en $d = 10$ forma una campana de
anchura $1/\sqrt{10} \approx 0.32$, y en $d = 1000$ se estrecha hasta convertirse en
un pico agudo de anchura aproximada $0.03$.

<!--en:bacff0e4-->
![Histogramas del coseno entre vectores unitarios aleatorios independientes en dimensiones $d = 2$, $10$ y $1000$. En $d = 2$, el coseno se acumula cerca de $\pm 1$ aunque el ángulo sea uniforme. En $d = 10$ forma una campana alrededor de $0$, y en $d = 1000$ se concentra en un pico estrecho de anchura $\approx 1/\sqrt{d}$, en consonancia con la proposición.](../img/mdl-la-cosine-highd.svg)

<!--en:3d0eff3b-->
Comprobemos este nivel de referencia isotrópico en $d = 784$ mediante una simulación.
Como la distribución de un vector gaussiano estándar es invariante frente a rotaciones,
normalizarlo produce un vector unitario uniformemente aleatorio. En la misma celda
estimamos también una varianza que necesitaremos en un momento para la atención: la
varianza de $\mathbf{q}\cdot\mathbf{k}$ para vectores normales estándar independientes
en $64$ dimensiones.

<!--en:d5b6876d-->
La desviación estándar empírica coincide con $1/\sqrt{784} \approx 0.036$, y la
varianza del producto escalar no normalizado se acerca a $64$, la dimensión.

<!--en:a55c9d3d-->
Los datos reales, sin embargo, rara vez parecen isotrópicos. ¿Se comportan dos
imágenes no relacionadas de Fashion-MNIST como vectores casi ortogonales? Muestreemos
$5{,}000$ pares aleatorios de imágenes de prueba y midamos sus cosenos, primero sobre
los píxeles sin procesar y después tras restar la imagen media de entrenamiento.

<!--en:bdc7c618-->
Ni de lejos. Las imágenes sin procesar tienen un coseno medio en torno a $0.6$, con
una desviación estándar de aproximadamente $0.18$, muy lejos de $0 \pm 0.036$. El
motivo es sencillo: las intensidades de los píxeles son no negativas, así que todas
las imágenes residen en el mismo ortante positivo de $\mathbb{R}^{784}$, lo que hace
imposibles los productos escalares negativos. Restar la imagen media centra los
cosenos en $0$, pero su desviación estándar, cercana a $0.34$, sigue siendo casi diez
veces el valor isotrópico. Según nuestra proposición, una dispersión de $0.34$
corresponde a direcciones aleatorias en solo ocho o nueve dimensiones ($1/0.34^2$ está
entre $8$ y $9$). A juzgar por sus cosenos, las imágenes centradas se comportan como
una nube que vive en menos de diez dimensiones en lugar de $784$, un primer atisbo de
la estructura de bajo rango que estudiaremos en la :numref:`sec_mdl-svd-low-rank`. En
la práctica, esto significa que un coseno solo resulta grande cuando sobresale por
encima de la dispersión de pares no relacionados del *mismo* conjunto de datos;
entrenar un modelo de embeddings es lo que eleva los pares relacionados por encima de
ese fondo.

<!--en:c078f0e2-->
### La escala de las puntuaciones de atención

<!--en:aa1c0d22-->
La atención por producto escalar (:numref:`sec_attention-scoring-functions`) puntúa
una consulta $\mathbf{q} \in \mathbb{R}^d$ frente a las claves
$\mathbf{k}_1, \mathbf{k}_2, \ldots$ mediante $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ y
pasa esas puntuaciones por una función softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`.
Un breve cálculo de varianza explica de dónde procede el factor $\sqrt{d}$. Supongamos
que los $2d$ elementos de $\mathbf{q}$ y $\mathbf{k}$ son mutuamente independientes,
con media $0$ y varianza $1$. Cada producto $q_i k_i$ tiene entonces media $0$ y
varianza $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, y los términos distintos no están
correlacionados porque
$\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$
para $i \neq j$. Por tanto, las varianzas de los $d$ términos se suman:

<!--en:b15a3f27-->
Así, los productos escalares sin escalar tienen desviación estándar $\sqrt{d}$, que
crece con la dimensión de la cabeza; dividir entre $\sqrt{d}$ restablece la varianza
unitaria. Sin ese escalado, la función softmax se satura y produce pesos casi one-hot.
Para $d = 64$, las puntuaciones sin escalar tienen desviación estándar $8$, y dos
puntuaciones separadas por $8$ reciben pesos softmax de $0.9997$ y $0.0003$; dividir
entre $\sqrt{d} = 8$ devuelve los pesos a unos valores saludables de $0.73$ y $0.27$.
La geometría produce exactamente el mismo escalado: cada vector tiene longitud
aproximada $\sqrt{d}$, mientras que el coseno entre direcciones no relacionadas es
aproximadamente $1/\sqrt{d}$, por lo que su producto escalar tiene magnitud típica
$\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$.

<!--en:4e03ff86-->
Sin embargo, la casi ortogonalidad no vuelve inofensivas a las claves no relacionadas
cuando hay muchas. Aunque cualquier coseno individual no relacionado tiene escala
$1/\sqrt{d}$, el *mayor* coseno entre $n$ claves independientes crece, a orden
dominante, como $\sqrt{2\ln n / d}$. En un índice de recuperación grande, esa
coincidencia de fondo en el peor caso es varias veces mayor que $1/\sqrt{d}$, de modo
que una clave relevante debe superar un umbral mucho más alto, que es precisamente lo
que consigue el entrenamiento (el :exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`
pone cifras concretas a este efecto).

<!--en:f9f996c7-->
## Hiperplanos y fronteras de decisión

<!--en:09326fa0-->
Un clasificador lineal plantea dos preguntas geométricas sobre una entrada $\mathbf{x}$:
¿de qué lado de la frontera de decisión cae y a qué distancia se encuentra de ella?
A lo largo de esta sección escribimos la frontera como
$\mathbf{w}\cdot\mathbf{x} + b = 0$.

<!--en:267a7007-->
### Hiperplanos y distancia con signo

<!--en:ded15950-->
En el plano, esta ecuación define una recta, y un breve ejemplo muestra el papel
de $\mathbf{w}$ y de $b$. Tomemos $\mathbf{w} = (2, 1)$ y $b = -1$. Los puntos
que satisfacen $2x + y - 1 = 0$ forman la recta $y = 1 - 2x$. Todo punto
$\mathbf{x}$ de esta recta cumple $\mathbf{w}\cdot\mathbf{x} = -b$, por lo que
su sombra sobre $\mathbf{w}$ tiene siempre la misma longitud con signo
(:eqref:`eq_mdl-signed-length`):

<!--en:de579ee2-->
Geométricamente, la recta es perpendicular a $\mathbf{w}$ y la cruza en la
posición con signo $-b/\|\mathbf{w}\|$, a una distancia
$|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$ del origen.

<!--en:5b710d5e-->
En dimensiones superiores no cambia nada. Un *hiperplano* en $\mathbb{R}^d$ es
un conjunto $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ con
$\mathbf{w} \neq \mathbf{0}$; llamamos a $\mathbf{w}$ su vector *normal* y a $b$
su *término constante* (en inglés, offset). Es solo una copia desplazada del
subespacio $\mathbf{w}\cdot\mathbf{x} = 0$, que tiene dimensión $d - 1$
(:numref:`subsec_mdl-rank`): una recta en $\mathbb{R}^2$, un plano en
$\mathbb{R}^3$ y una lámina plana de dimensión $783$ dentro del espacio de
imágenes. El hiperplano divide $\mathbb{R}^d$ en dos *semiespacios*,
$\mathbf{w}\cdot\mathbf{x} + b > 0$ y $\mathbf{w}\cdot\mathbf{x} + b < 0$. Al
ajustar $b$, el hiperplano se traslada paralelo a sí mismo a lo largo de
$\mathbf{w}$ sin inclinarse.

<!--en:b183d8d7-->
¿A qué distancia se encuentra un punto arbitrario $\mathbf{x}$ del hiperplano?
Elijamos cualquier punto $\mathbf{x}_0$ perteneciente al hiperplano, de modo que
$\mathbf{w}\cdot\mathbf{x}_0 = -b$. La distancia de $\mathbf{x}$ al hiperplano
es la longitud con signo de la sombra del desplazamiento
$\mathbf{x} - \mathbf{x}_0$ sobre la normal $\mathbf{w}$, lo que da la
*distancia con signo*

<!--en:6df46c96-->
Observemos que $\mathbf{x}_0$ desaparece por completo: la distancia con signo
solo depende de $\mathbf{x}$, $\mathbf{w}$ y $b$. Es positiva en el lado hacia
el que apunta $\mathbf{w}$, negativa en el lado opuesto y cero sobre el propio
hiperplano. En el ejemplo del plano, el origen está a una distancia con signo de
$-1/\sqrt{5}$, mientras que el punto $(1, 1)$ tiene una puntuación
$\mathbf{w}\cdot\mathbf{x} + b = 2$, lo que lo sitúa a una distancia con signo
de $+2/\sqrt{5} \approx 0.89$ en el lado positivo; su punto más cercano sobre la
recta es $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$. El punto $(0, 1)$ obtiene una
puntuación de $0$ y se encuentra directamente sobre la recta
(:numref:`fig_mdl-la-hyperplane`).

<!--en:9318899b-->
![El hiperplano $\mathbf{w}\cdot\mathbf{x}+b=0$ con normal $\mathbf{w}$. Izquierda: para $\mathbf{w}=(2, 1)$ y $b=-1$, el hiperplano es la recta $2x+y=1$ a distancia $1/\sqrt{5}$ del origen; el punto $(1, 1)$ está a distancia con signo $2/\sqrt{5}$ en el lado hacia el que apunta $\mathbf{w}$, y el semiplano sombreado corresponde a $\mathbf{w}\cdot\mathbf{x}+b>0$. Derecha: en tres dimensiones la misma ecuación define un plano.](../img/mdl-la-hyperplane.svg)

<!--en:07751cce-->
Para un ejemplo etiquetado $(\mathbf{x}, y)$ con $y \in \{-1, +1\}$, también
queremos saber si cae en el lado *correcto*. Al multiplicar la distancia con
signo por la etiqueta se define el *margen*,
$y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$, que es positivo cuando la
clasificación es acertada y crece cuanto más adentro se encuentra el punto en su
propio semiespacio. Un cambio de escala $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$
para cualquier $c > 0$ deja inalterados tanto el hiperplano como el margen, pero
multiplica por $c$ la puntuación sin escalar $\mathbf{w}\cdot\mathbf{x} + b$.
Por tanto, cualquier objetivo de aprendizaje que maximice la puntuación sin
escalar debe restringir la escala de $\mathbf{w}$.

<!--en:18cd2177-->
### El clasificador de media más cercana

<!--en:894b69eb-->
¿Qué hiperplano debemos elegir para separar dos clases? La regla más sencilla no
requiere ningún entrenamiento iterativo: asignar $\mathbf{x}$ a la clase cuya
media esté más cerca. Sorprendentemente, esta regla es en sí misma un único
hiperplano. Sean $\bar{\mathbf{x}}_0$ y $\bar{\mathbf{x}}_1$ las dos medias de
las clases. Al desarrollar ambas distancias al cuadrado, el término cuadrático
$\|\mathbf{x}\|^2$ se cancela en ambos lados:

<!--en:9317fa38-->
Con la identidad
$\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$,
la desigualdad final se convierte en $\mathbf{w}\cdot\mathbf{x} + b > 0$, donde

<!--en:3f565447-->
Así pues, la regla de «media más cercana» no es más que el hiperplano bisector
perpendicular: su normal apunta de una media a la otra y pasa exactamente por su
punto medio. No hay ningún umbral que ajustar a mano y la regla es invariante
frente a un cambio de escala uniforme de los píxeles: multiplicar cada píxel por
$c > 0$ transforma $\mathbf{w} \to c\mathbf{w}$ y $b \to c^2 b$, lo que escala
todas las puntuaciones por $c^2$ sin alterar una sola predicción (el
:exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` extiende esta
invariancia a rotaciones y traslaciones y construye un cambio de escala píxel a
píxel que *sí* cambia las predicciones).

<!--en:bed05b0b-->
Antes de probar este clasificador con camisetas y pantalones, inspeccionemos las
dos medias de las clases y calculemos el ángulo entre ellas.

<!--en:caaa38a9-->
Ambas imágenes medias son borrosas, pero se reconocen al instante. Están
separadas por apenas unos $33^\circ$ (un coseno de $0.84$), muy lejos de ser
ortogonales, porque ambas prendas ocupan el centro brillante del encuadre. Ver
las dos medias tan próximas en ángulo podría hacernos pesimistas, pero el
clasificador de media más cercana no requiere medias ortogonales; solo depende
de su *diferencia*. Evaluémoslo sobre las $2{,}000$ imágenes de prueba de
camisetas y pantalones.

<!--en:25abcf77-->
La regla clasifica correctamente alrededor del $92\%$ de las imágenes de prueba
y solo coloca $169$ de las $2{,}000$ en el lado equivocado. Lo único que hicimos
fue promediar cada clase y comprobar de qué lado de un único hiperplano cae cada
imagen de prueba.

<!--en:302a4735-->
Para entender de dónde provienen los errores restantes, comprimimos cada imagen
de prueba a un único número, su distancia con signo a la frontera
(:eqref:`eq_mdl-signed-distance`), y representamos el histograma de cada clase.

<!--en:ede3ffaa-->
Las dos clases forman modas bien diferenciadas cuyas colas cruzan la frontera.
Las camisetas forman una protuberancia ancha centrada en torno a $-4$, mientras
que los pantalones forman un pico más estrecho cerca de $+4$ con una cola larga
que se extiende hacia cero. En promedio, cada clase se sitúa cerca de la
distancia con signo de su media de entrenamiento,
$\mp\|\mathbf{w}\|/2 \approx \mp 3.2$. Cuantifiquemos esta imagen calculando la
desviación estándar de cada clase a lo largo de $\mathbf{w}$ y contando cuántos
ejemplos caen en el lado equivocado.

<!--en:f7018da8-->
A lo largo de $\mathbf{w}$, las camisetas tienen una desviación estándar de unos
$2.4$ y los pantalones de unos $1.7$, con $101$ camisetas y $68$ pantalones mal
clasificados. Como el centro de cada clase está a menos de dos desviaciones
estándar de la frontera, es completamente esperable una tasa de error de varios
puntos porcentuales. Aquí se aprecia la limitación inherente de la regla del
punto medio: solo atiende a las dos medias de las clases y no puede
tener en cuenta el tamaño ni la forma de cada nube. ¿Qué ocurre cuando la
aplicamos a pares más difíciles que se parecen mucho más, como camisetas frente
a camisas o suéteres frente a abrigos?

<!--en:12d45569-->
La exactitud cae bruscamente: en camisetas frente a camisas baja a alrededor del
$79\%$, y en suéteres frente a abrigos a alrededor del $72\%$. Las columnas
restantes explican por qué. Cada media de entrenamiento se sitúa a una distancia
$\|\mathbf{w}\|/2$ de la frontera, y lo que gobierna el solapamiento es esa
distancia medida en unidades de la desviación estándar de cada clase a lo largo
de $\mathbf{w}$. Para camisetas y pantalones, la separación es de $1.4$ a $1.9$
desviaciones estándar. Para los dos pares más difíciles, se reduce a solo entre
$0.6$ y $1.0$ desviaciones estándar, de modo que una frontera situada en el
punto medio atraviesa directamente el grueso de ambas clases. La solución
consiste en inclinar $\mathbf{w}$ para alejarlo de las direcciones en las que
las clases varían mucho, que es la idea del discriminante lineal de Fisher
(:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`). La regresión
softmax da un paso más al aprender directamente de los datos tanto la
inclinación como el término constante, mientras que una red profunda transforma
las propias entradas en una representación en la que las clases resultan casi
separables mediante un único hiperplano.

<!--en:9e773092-->
### Las capas como hiperplanos apilados

<!--en:dba2c88b-->
Una capa lineal de una red neuronal ejecuta muchas pruebas de hiperplano en
paralelo. El elemento $i$ del producto matriz-vector $\mathbf{A}\mathbf{x}$ es
el producto escalar de la fila $i$ de $\mathbf{A}$ con $\mathbf{x}$, es decir,
una puntuación $\mathbf{a}_i\cdot\mathbf{x}$ respecto a la normal
$\mathbf{a}_i$; al sumar un vector de sesgo, cada elemento se convierte en la
puntuación de un hiperplano. Por ejemplo, la capa softmax de diez clases de la
:numref:`sec_softmax` en Fashion-MNIST almacena diez normales
$\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ y diez términos constantes. Como predice
la clase con mayor puntuación, la frontera de decisión que separa las clases $i$
y $j$ es el hiperplano
$(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ donde ambas
puntuaciones empatan.

<!--en:f52205a0-->
Para verlo de forma concreta, tomemos la matriz recurrente del capítulo
$\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ y la
entrada $\mathbf{x} = (2, -1)$. La primera fila produce
$1\cdot 2 + 2\cdot(-1) = 0$, lo que significa que $\mathbf{x}$ se encuentra
directamente sobre el hiperplano que pasa por el origen con normal $(1, 2)$. La
segunda fila produce $-2 - 3 = -5$, lo que sitúa a $\mathbf{x}$ en el lado
negativo del hiperplano con normal $(-1, 3)$ a una distancia con signo de
$-5/\sqrt{10} \approx -1.58$. Al apilar ambos resultados se obtiene
$\mathbf{A}\mathbf{x} = (0, -5)$.

<!--en:18123cee-->
Leer $\mathbf{A}\mathbf{x}$ fila por fila muestra una capa lineal como una pila
de pruebas de hiperplano, pero deja dos preguntas esenciales sin respuesta: ¿qué
entradas colapsa a cero la transformación y cuándo se puede invertir su acción?
Leer exactamente el mismo producto columna por columna responde a ambas
preguntas en la :numref:`sec_mdl-linear-maps`.

<!--en:30ac03ff-->
## Resumen

<!--en:95f216a3-->
El producto escalar extiende longitudes, ángulos y proyecciones del plano a
cualquier dimensión mediante exactamente las mismas fórmulas. Al proyectar sobre
una recta o un subespacio se obtiene el único punto más cercano, caracterizado
por un residuo ortogonal al espacio destino; de este único hecho geométrico se
siguen la desigualdad de Cauchy-Schwarz (que garantiza que los ángulos en altas
dimensiones estén bien definidos) y las ecuaciones normales de mínimos
cuadrados. El proceso de Gram-Schmidt convierte cualquier lista generadora en
una base ortonormal y produce el factor $\mathbf{Q}$ de la factorización QR.
Aunque las direcciones aleatorias en $\mathbb{R}^d$ son casi ortogonales, con
cosenos típicos del orden de $1/\sqrt{d}$, los conjuntos de datos de imágenes
reales distan mucho de ser isotrópicos, de modo que un coseno observado solo cobra
sentido en relación con pares no relacionados de la misma distribución. Por
último, el clasificador de media más cercana define un único hiperplano que
biseca el segmento entre las dos medias de clase: alcanza una exactitud cercana
al $92\%$ al distinguir camisetas frente a pantalones, pero desciende a entre el
$72\%$ y el $79\%$ en pares visualmente similares, donde importa la dispersión de
cada clase a lo largo de la normal de la frontera.

<!--en:2294243a-->
## Ejercicios

<!--en:2f3f25a5-->
1. [code] **Cosenos entre vectores aleatorios.**
    1. Muestree $1{,}000$ pares de vectores unitarios aleatorios independientes
       en $d = 10{,}000$ dimensiones a partir de vectores gaussianos estándar
       normalizados y calcule el coseno de cada par. Compare la desviación
       estándar empírica con la predicción $1/\sqrt{d} = 0.01$ de la proposición
       de casi ortogonalidad e indique el mayor $|\cos\theta|$ observado.
    1. Un sistema de recuperación compara una consulta con $n$ claves y devuelve
       la clave con el mayor coseno. Modele la consulta y las claves como
       vectores unitarios aleatorios independientes en $d = 256$ dimensiones.
       Calcule el máximo de los $n$ cosenos para $n = 10$, $10^3$ y $10^5$, y
       compárelo con $\sqrt{2\ln n / d}$, la estimación de orden principal para
       el máximo de $n$ realizaciones aleatorias gaussianas independientes de
       varianza $1/d$. ¿Qué valor alcanza el coseno de una clave no relacionada
       que resulta ser la mejor coincidencia entre $10^5$ claves? ¿Cómo debería
       escalar con $n$ y $d$ un umbral para declarar que dos embeddings están
       relacionados?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

<!--en:ea01aada-->
1. **Medias más cercanas e invariancia.** La regla de la media más cercana
   asigna $\mathbf{x}$ a la clase $1$ cuando $\mathbf{w}\cdot\mathbf{x} + b > 0$,
   donde $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ y
   $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$.
    1. Suponga que todas las imágenes de entrenamiento y de prueba se someten a
       la misma transformación
       $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, donde $c > 0$,
       $\mathbf{Q}$ es una matriz cuadrada con
       $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ y $\mathbf{z}$ es un vector
       fijo, y que se recalculan las medias de clase y $b$. Demuestre que
       ninguna predicción cambia y relacione este resultado con el cambio de
       escala $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ analizado en el texto.
    1. Estandarizar cada píxel a varianza unitaria sustituye $\mathbf{x}$ por
       $\mathbf{D}\mathbf{x}$ para una matriz diagonal positiva $\mathbf{D}$.
       Construya dos medias de clase y un punto de prueba en $\mathbb{R}^2$ cuya
       clase predicha se invierta bajo una matriz $\mathbf{D}$ de este tipo.
    1. Con $q$ clases bajo la regla de la media más cercana, demuestre que la
       región asignada a la clase $i$ es la intersección de los $q - 1$
       semiespacios
       $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$
       para $j \neq i$, y halle $b_{ij}$. Compare esto con las fronteras por
       pares $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ de
       una capa softmax: ¿qué elección de pesos y sesgos hace que una capa
       softmax reproduzca el clasificador de media más cercana?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

<!--en:21bae1e5-->
1. **Proyectores ortogonales y oblicuos.**
    1. Sea $\mathbf{P}$ una matriz tal que $\mathbf{P}^2 = \mathbf{P}$ y
       $\mathbf{P}^\top = \mathbf{P}$. Demuestre que, para todo $\mathbf{x}$,
       $\mathbf{P}\mathbf{x}$ pertenece al espacio columna de $\mathbf{P}$ y
       $\mathbf{x} - \mathbf{P}\mathbf{x}$ es ortogonal a dicho espacio. Deduzca
       mediante el teorema de Pitágoras que $\mathbf{P}\mathbf{x}$ es el punto
       más cercano en el espacio columna, sin recurrir a una base ortonormal.
    1. La matriz $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$
       satisface $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$, pero no
       es simétrica. Para $\mathbf{x} = (1, 1)$, calcule
       $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ y la proyección ortogonal de
       $\mathbf{x}$ sobre el mismo espacio columna (el primer eje de
       coordenadas), junto con la distancia de cada uno a $\mathbf{x}$. ¿A lo
       largo de qué dirección proyecta puntos $\mathbf{P}_{\mathrm{o}}$?
    1. Demuestre que cualquier matriz $\mathbf{P}$ con
       $\mathbf{P}^2 = \mathbf{P}$ descompone todo $\mathbf{x}$ como
       $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, con el
       primer término en el espacio columna de $\mathbf{P}$ y el segundo en su
       espacio nulo $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$.
       Demuestre que estos dos subespacios son ortogonales si y solo si
       $\mathbf{P}^\top = \mathbf{P}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

<!--en:eef7d563-->
1. [code] **Inclinación de la frontera.** ● La normal dada por la diferencia de
   medias $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ ignora
   cómo se dispersan las imágenes de cada clase alrededor de su media. Sea
   $\mathbf{C}$ el promedio de las dos matrices de covarianza intraclase en el
   conjunto de entrenamiento. El discriminante lineal de Fisher
   :cite:`Fisher.1936` selecciona la normal $\mathbf{w}$ que maximiza

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   es decir, el cuadrado de la separación entre las medias de clase proyectadas
   dividido entre la varianza intraclase de las proyecciones. Cuando
   $\mathbf{C}$ es definida positiva ($\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$
   para todo $\mathbf{v} \neq \mathbf{0}$), existe su inversa $\mathbf{C}^{-1}$
   y el maximizador es $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$.
   (Este problema utiliza la inversa de una matriz de la
   :numref:`subsec_mdl-inverses`, el carácter definido positivo de la
   :numref:`subsec_mdl-psd` y el número de condición de la
   :numref:`subsec_mdl-condition-number`.)
    1. Demuestre que $J(c\mathbf{w}) = J(\mathbf{w})$ para todo $c \neq 0$.
       Cuando $\mathbf{C} = s^2\mathbf{I}$, aplique la desigualdad de
       Cauchy-Schwarz para demostrar que $\boldsymbol{\Delta}$ maximiza $J$.
    1. Con los arrays `X0` y `X1` de camisetas y pantalones del texto, calcule
       $\mathbf{C}$ y sea $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ la
       varianza media por píxel. Para estas imágenes, $\mathbf{C}$ tiene un
       número de condición cercano a $10^9$ porque algunos píxeles del borde de
       la imagen son casi constantes. Para
       $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$, forme la normal
       regularizada
       $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$,
       sitúe la frontera en el punto medio de las dos medias y evalúe tanto la
       exactitud de entrenamiento como la de prueba. A continuación, reserve
       $1{,}000$ imágenes de entrenamiento por clase, recalcule $\mathbf{C}$ y
       las medias de clase con las imágenes restantes, seleccione $\gamma$ según
       la exactitud de validación en el conjunto reservado y vuelva a
       representar el histograma de distancias con signo con esa normal
       $\mathbf{w}_\gamma$.
    1. ¿Por qué se alinea $\mathbf{w}_\gamma$ con $\boldsymbol{\Delta}$ cuando
       $\gamma \to \infty$? ¿Por qué se escala el regularizador por $\bar s^2$
       en lugar de sumar un múltiplo fijo de $\mathbf{I}$?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

<!--en:a770551a-->
1. [code] **Gram-Schmidt en punto flotante.** ● El proceso de Gram-Schmidt se
   puede ejecutar en dos órdenes algebraicamente equivalentes. El método de
   Gram-Schmidt clásico (CGS) calcula $\mathbf{q}_j$ al normalizar
   $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$,
   como en el ejemplo de dos vectores. El método de Gram-Schmidt modificado
   (MGS) inicializa $\mathbf{v} = \mathbf{a}_j$, actualiza
   $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$
   de forma secuencial para $i = 1, \ldots, j-1$ y luego normaliza $\mathbf{v}$.
    1. Demuestre que CGS y MGS producen vectores idénticos en aritmética exacta.
    1. Implemente ambos algoritmos y ejecútelos sobre las matrices de Hilbert
       $\mathbf{H}_n$ con elementos $1/(i + j - 1)$ para $n = 4, 6, 8, 10, 12$,
       cuyas columnas son casi linealmente dependientes. Represente la norma de
       Frobenius $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ en función de
       $n$ para CGS, MGS y `np.linalg.qr`. Para cada método, ¿a partir de qué
       $n$ deja $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ de comportarse como un
       proyector, según la medida $\|\mathbf{P}^2 - \mathbf{P}\|_F$?
    1. Aplique dos veces el paso de resta de CGS a cada columna, de modo que la
       segunda pasada opere sobre el vector resultante de la primera. ¿Cuán
       cerca de ser ortonormales quedan las columnas resultantes en comparación
       con una sola pasada de CGS y con MGS? Explique la mejora comparando el
       tamaño de las componentes a lo largo de
       $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ que entran en la primera pasada
       frente a las que entran en la segunda.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

<!--en:582ab067-->
1. [extended] **Empaquetamiento de direcciones casi ortogonales.** ●● Aunque
   $\mathbb{R}^d$ admite como máximo $d$ direcciones mutuamente ortogonales,
   puede empaquetar muchas más direcciones cuyos cosenos por pares permanezcan
   pequeños. :citet:`Elhage.Hume.Olsson.ea.2022` utilizan esta geometría para
   explicar cómo una capa de anchura $d$ puede representar más de $d$
   características en *superposición* como direcciones casi ortogonales. Sus
   características son *dispersas*: cada una se activa solo en una pequeña
   fracción de las entradas, por lo que basta con leer unas pocas a la vez. Sean
   $\mathbf{u}_1, \ldots, \mathbf{u}_n$ vectores unitarios en $\mathbb{R}^d$,
   apilados como las filas de $\mathbf{U} \in \mathbb{R}^{n \times d}$, y denote
   $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ su mayor interferencia
   por pares.
    1. Desarrolle $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ en coordenadas y
       demuestre que es igual a $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$,
       la suma de los cuadrados de los elementos de la matriz
       $\mathbf{U}^\top\mathbf{U}$ de $d \times d$. Acote inferiormente esta
       suma mediante sus $d$ términos diagonales junto con la desigualdad de
       Cauchy-Schwarz en la forma
       $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$, teniendo en cuenta
       que $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$. Acote superiormente la
       suma original por $n + n(n-1)\mu^2$ para deducir la *cota de Welch*
       :cite:`Welch.1974`:

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Evalúe esta cota para $d = 32$ con $n = 64$ y $n = 512$.
    1. Una cota de la unión sobre todos los pares muestra que las direcciones
       aleatorias independientes mantienen $\mu \le \varepsilon$ para valores de
       $n$ del orden de $e^{d\varepsilon^2/4}$
       (:numref:`sec_mdl-concentration-generalization`). Para $d = 32$ y
       $n \in \{64, 128, 256, 512\}$, calcule $\mu$ para vectores unitarios
       aleatorios y compárelo con la cota de Welch.
    1. Reduzca $\mu$ directamente mediante optimización: minimice
       $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ para una potencia
       par como $p = 10$ con pasos de gradiente sobre $\mathbf{U}$, y
       renormalice cada fila tras cada paso. Para $d \in \{16, 32, 48, 64\}$ y
       $n \in \{d, 2d, 4d, 8d, 16d\}$, represente $\mu$ en función de $n$ para
       vectores aleatorios, vectores optimizados y la cota de Welch.
    1. Utilice estas curvas para estimar, para cada $d$, el mayor $n$ para el
       cual las direcciones optimizadas mantienen $\mu \le 0.2$. ¿Cómo crece
       esta capacidad con $d$ en comparación con la tasa de direcciones
       aleatorias $e^{d\varepsilon^2/4}$? ¿Cómo cambiarían sus conclusiones si
       algunas características fueran más importantes que otras o si muchas se
       activaran simultáneamente?
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

<!--en:95b92a21-->
[Discusiones](https://d2l.discourse.group/t/410)

<!--en:c42dea04-->
[Discusiones](https://d2l.discourse.group/t/1084)

<!--en:b4721c01-->
[Discusiones](https://d2l.discourse.group/t/1085)

<!--en:b4721c01-2-->
[Discusiones](https://d2l.discourse.group/t/1085)

<!--en:15467fc6-->
Vectores, ángulos y proyecciones<br>**productos escalares · sombras ortogonales · Cauchy-Schwarz · subespacios y QR · cosenos en alta dimensión · hiperplanos**

<!--en:a9c1ec6a-->
::: {.slide title="Un producto escalar clasifica el 92 % de las imágenes de prueba"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:47056570-->
- **Tres operaciones geométricas en ML:** Los modelos *comparan* representaciones (similitud), *ajustan* valores objetivo (proyección por mínimos cuadrados) y *separan* clases (fronteras de hiperplano).

<!--en:fa0bc20e-->
- **Una prueba concreta en $\mathbb{R}^{784}$:** Cada imagen de Fashion-MNIST de $28 \times 28$ es un punto en un espacio de dimensión $784$ que no se puede dibujar.

<!--en:415ac22a-->
- **El clasificador más sencillo:** Promediar todas las camisetas y todos los pantalones de entrenamiento, y asignar cada imagen de prueba a la media de la clase más cercana: una regla que se reduce a un único producto escalar y alcanza **$92\%$ de exactitud en prueba**.

<!--en:cd796efe-->
::: {.slide title="Vectores como puntos y como desplazamientos"}

<!--en:bbf06bea-->
[Geometría vectorial]{.kicker}

<!--en:4b544592-->
- **Enfoque de punto:** Un vector $\mathbf{v} = (3, 2)$ señala una posición fija de coordenadas respecto al origen $\mathbf{0}$, lo que convierte un conjunto de datos de $n$ ejemplos en una nube de $n$ puntos en $\mathbb{R}^d$.

<!--en:c0b51f40-->
- **Enfoque de dirección:** El mismo vector representa un desplazamiento ($3$ pasos a la derecha, $2$ pasos arriba) que puede empezar en cualquier lugar; todas las flechas paralelas de igual longitud representan el mismo vector.

<!--en:ec195854-->
- **El motor del producto escalar:** Toda magnitud geométrica en $\mathbb{R}^d$ surge de una única operación simétrica ($|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$):
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$

<!--en:6a5e329f-->
::: {.slide title="Suma extremo con origen y desplazamiento relativo"}

<!--en:bbf06bea-2-->
[Geometría vectorial]{.kicker}

<!--en:721efa3d-->
- **Suma de vectores ($\mathbf{u} + \mathbf{v}$):** Desde el punto de vista de desplazamiento, sumar dos vectores consiste en seguir la flecha $\mathbf{u}$ y después seguir la flecha $\mathbf{v}$ desde su punta.

<!--en:8ee882f2-->
- **Resta de vectores ($\mathbf{u} - \mathbf{v}$):** Como $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$, la diferencia $\mathbf{u} - \mathbf{v}$ es exactamente la flecha de desplazamiento que lleva del punto $\mathbf{v}$ al punto $\mathbf{u}$.

<!--en:be628cf2-->
- **Distancia euclidiana:** La distancia entre dos puntos de datos $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ es la longitud de su flecha diferencia, $\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$.

<!--en:99d89c25-->
::: {.slide title="Proyección sobre una recta: múltiplo más cercano"}

<!--en:0b4c6a7e-->
[Proyección ortogonal]{.kicker}

<!--en:51eb74eb-->
- **Problema de ajuste 1D:** Dados $\mathbf{v} = (1, 3)$ y una dirección $\mathbf{w} = (2, 1)$, ¿qué múltiplo escalar $t\mathbf{w}$ está más cerca de $\mathbf{v}$?

<!--en:7481d346-->
- **Curva de error cuadrático:** Al desarrollar el error cuadrático se obtiene una parábola convexa en $t$:
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$

<!--en:eb149cb2-->
- **Mínimo único ($q'(t^\star) = 0$):** Igualar $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$ da $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$. Para este par, $t^\star = 5/5 = 1$, lo que da la sombra $(2, 1)$ y el residuo $\mathbf{r} = (-1, 2)$.

<!--en:aa1da602-->
::: {.slide title="Ortogonalidad y Pitágoras en cualquier dimensión"}

<!--en:0b4c6a7e-2-->
[Proyección ortogonal]{.kicker}

<!--en:32adf452-->
- **Fórmula de la proyección ortogonal:** El múltiplo de $\mathbf{w} \neq \mathbf{0}$ más cercano a $\mathbf{v}$ es $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$, con residuo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$.

<!--en:75c44c55-->
- **Teorema de Pitágoras ($\mathbf{a}\cdot\mathbf{b} = 0$):** Los términos cruzados se anulan, por lo que $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$ ($10 = 5 + 5$).

<!--en:dd179828-->
- **Longitud con signo de la sombra:** Al multiplicar $t^\star$ por $\|\mathbf{w}\|$ se obtiene $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$.

<!--en:e74383dd-->
::: {.slide title="Cauchy-Schwarz a partir de un triángulo rectángulo"}

<!--en:3dda3eba-->
[Ángulos en altas dimensiones]{.kicker}

<!--en:735768a9-->
- **Desigualdad de Cauchy-Schwarz:** Para todo $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$, con igualdad si y solo si $\mathbf{v}$ y $\mathbf{w}$ son colineales.

<!--en:c9875454-->
- **Demostración en una línea:** Al suprimir $\|\mathbf{r}\|^2 \ge 0$ en Pitágoras se obtiene $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$.

<!--en:56b84b5e-->
- **Desigualdad triangular:** Acotar $2\mathbf{v}\cdot\mathbf{w} \le 2\|\mathbf{v}\|\|\mathbf{w}\|$ demuestra $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$.

<!--en:0ad26fec-->
::: {.slide title="Definición de ángulos y protección contra el redondeo"}

<!--en:3dda3eba-2-->
[Ángulos en altas dimensiones]{.kicker}

<!--en:b9cf4381-->
- **Ángulo en altas dimensiones:** Cauchy-Schwarz mantiene el cociente del coseno en $[-1, 1]$ y define $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$.

<!--en:468639e4-->
- **Protección en punto flotante:** Los vectores colineales pueden redondearse a $1 + 2.2\times 10^{-16}$; recortar siempre el cociente con `np.clip(cos, -1, 1)`.

<!--en:964e9d13-->
::: {.slide title="Espacio generado, independencia lineal, base y dimensión"}

<!--en:7ad73785-->
[Subespacios]{.kicker}

<!--en:9fdf5347-->
- **Espacio generado y subespacios:** El conjunto de todas las combinaciones lineales $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ es cerrado bajo suma y cambio de escala, y forma un *subespacio* que pasa por el origen $\mathbf{0}$.

<!--en:0d82d0cf-->
- **Independencia lineal:** Los vectores $\mathbf{v}_1, \ldots, \mathbf{v}_k$ son independientes cuando ninguno es redundante: la única combinación que da $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ es $a_1 = \cdots = a_k = 0$.

<!--en:72814f4c-->
- **Base y coordenadas únicas:** Una base de un subespacio $S$ es un conjunto generador independiente; su recuento de vectores es la *dimensión* $\dim S$, y todo $\mathbf{x} \in S$ tiene coordenadas únicas $(a_1, \ldots, a_k)$.

<!--en:6a09de9d-->
::: {.slide title="Ajustar una recta es proyectar sobre un plano"}

<!--en:9d5ad7d6-->
[Mínimos cuadrados]{.kicker}

<!--en:acc27e82-->
- **Subespacio candidato en $\mathbb{R}^3$:** Ajustar $C + Dt$ a $\mathbf{y} = (6, 0, 0)$ en los instantes $\mathbf{t} = (0, 1, 2)$ busca el vector $C\mathbf{1} + D\mathbf{t}$ más cercano en el plano 2D $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$.

<!--en:a3266051-->
- **Ecuaciones de ortogonalidad:** El residuo $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ debe ser perpendicular a todo el plano $S$ y, por tanto, a ambos vectores de base ($\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ y $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$):
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$

<!--en:331334c2-->
- **Solución y descomposición del error:** La mejor recta $5 - 3t$ produce el vector predicho $(5, 2, -1)$ y el residuo $\mathbf{r} = (1, -2, 1)$, con $\|\mathbf{y}\|^2 = 36 = 30 + 6$.

<!--en:a60abbaa-->
::: {.slide title="Matriz de proyección sobre un subespacio P = QQᵀ"}

<!--en:9d5ad7d6-2-->
[Mínimos cuadrados]{.kicker}

<!--en:37ced6b3-->
- **Matriz de base ortonormal $\mathbf{Q} \in \mathbb{R}^{n \times k}$:** Las columnas $\mathbf{q}_1, \ldots, \mathbf{q}_k$ generan $S$ con $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$.

<!--en:642e838f-->
- **Punto más cercano único:** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ proyecta sobre $S$ con $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$ y minimiza $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$.

<!--en:cac1d6b3-->
- **Álgebra del proyector:** Idempotente ($\mathbf{P}^2 = \mathbf{P}$) y simétrico ($\mathbf{P}^\top = \mathbf{P}$).

<!--en:e0ac8e4d-->
::: {.slide title="Ecuaciones normales frente a proyección ortonormal"}

<!--en:9d5ad7d6-3-->
[Mínimos cuadrados]{.kicker}

<!--en:7568ce8f-->
- **Ecuaciones normales:** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$.

<!--en:8bc4ca03-->
- **Por qué los algoritmos prefieren QR:** Formar $\mathbf{A}^\top\mathbf{A}$ eleva al cuadrado $\kappa(\mathbf{A})$, mientras que $\mathbf{A} = \mathbf{Q}\mathbf{R}$ conserva el condicionamiento.

<!--en:ff4ca9b1-->
::: {.slide title="Gram-Schmidt y la factorización QR"}

<!--en:3c63ed48-->
[Ortonormalización]{.kicker}

<!--en:7a6282f0-->
- **Proyección secuencial:** Restar las proyecciones sobre $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ y normalizar: $\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$, $\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$.

<!--en:daa4d4fb-->
- **Par resuelto de $2 \times 2$:** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$; $\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$.

<!--en:6da00f6f-->
- **$\mathbf{A} = \mathbf{Q}\mathbf{R}$ triangular superior:** Invertir los pasos da $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$ ($i \le j$).

<!--en:286e457d-->
::: {.slide title="Gram-Schmidt a mano frente a QR de Householder"}

<!--en:3c63ed48-2-->
[Ortonormalización]{.kicker}

<!--en:7b10f373-->
Al comparar la ortogonalización de Gram-Schmidt en dos pasos con `np.linalg.qr` se confirma que ambas construyen la misma base ortonormal salvo cambios de signo en las columnas:

<!--en:b997392c-->
**Reflexiones en punto flotante:** Las bibliotecas numéricas calculan $\mathbf{A} = \mathbf{Q}\mathbf{R}$ con reflexiones de Householder en lugar de las restas de Gram-Schmidt clásico, lo que preserva la ortogonalidad con precisión de máquina incluso cuando las columnas son casi colineales.

<!--en:dad93edf-->
::: {.slide title="Similitud coseno en espacios de alta dimensión"}

<!--en:2c8c006e-->
[Geometría en altas dimensiones]{.kicker}

<!--en:fcad341a-->
- **Métrica de dirección invariante a la escala:** La similitud coseno $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ mide la alineación direccional pura.

<!--en:58e0fc94-->
- **Invariancia al brillo:** Atenuar una imagen al $10\%$ cambia la distancia euclidiana, pero mantiene $\cos\theta = 1$.

<!--en:bbc6f58c-->
- **Recuperación frente a atención:** El aprendizaje contrastivo (SimCLR, CLIP) normaliza los vectores, mientras que la atención utiliza $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$.

<!--en:f448c7b3-->
::: {.slide title="Las direcciones aleatorias en ℝᵈ son casi ortogonales"}

<!--en:b61e1bca-->
[Concentración de la medida]{.kicker}

<!--en:4ad33aaa-->
- **Nivel de referencia isotrópico:** Fijar un vector unitario $\mathbf{u} \in \mathbb{R}^d$ y extraer $\mathbf{v}$ uniformemente de la esfera unitaria. Por invariancia rotacional, tomar $\mathbf{u} = \mathbf{e}_1$ para que $\cos\theta = v_1$.

<!--en:6c0b2989-->
- **Media y varianza:** La simetría de signo da $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$, y la simetría entre coordenadas sobre $\sum_{i=1}^d v_i^2 = 1$ impone $d\,\mathbb{E}[v_1^2] = 1$:
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$

<!--en:f6f01709-->
- **Pico de concentración:** Los cosenos aleatorios habituales escalan como $1/\sqrt{d}$ ($\approx 0.036$ en $\mathbb{R}^{784}$) y se concentran en un pico estrecho alrededor de $0$ ($90^\circ$).

<!--en:da8845d5-->
::: {.slide title="Simulación de cosenos: vectores aleatorios frente a imágenes reales"}

<!--en:b61e1bca-2-->
[Concentración de la medida]{.kicker}

<!--en:9e0232b9-->
Al normalizar vectores gaussianos estándar se confirma la dispersión $1/\sqrt{784} \approx 0.036$, mientras que las imágenes reales de prueba de Fashion-MNIST se comportan de forma muy distinta:

<!--en:0b9f0e27-->
::: {.slide title="Simulación de cosenos: vectores aleatorios frente a imágenes reales (cont.)"}

<!--en:b61e1bca-3-->
[Concentración de la medida]{.kicker}

<!--en:afc91a62-->
::: {.slide title="Por qué los datos reales se apartan del nivel de referencia isotrópico"}

<!--en:dd90cc28-->
[Geometría de los datos]{.kicker}

<!--en:e90f7b36-->
- **Desplazamiento al ortante positivo ($\approx 0.60 \pm 0.18$):** Los píxeles sin procesar en $[0, 1]^{784}$ se encuentran en el ortante no negativo, donde los productos escalares nunca son negativos.

<!--en:ec842e69-->
- **Baja dimensión efectiva tras el centrado ($\approx 0.00 \pm 0.34$):** Restar la imagen media centra los cosenos en $0$, pero la dispersión de $0.34$ corresponde a $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ dimensiones.

<!--en:d4d1d8aa-->
- **Regla de evaluación en recuperación:** Comparar siempre los cosenos con pares aleatorios de la *misma* distribución de datos.

<!--en:7afc305b-->
::: {.slide title="Por qué la atención por producto escalar divide por √d"}

<!--en:ab6d2e14-->
[Geometría de los Transformers]{.kicker}

<!--en:eab1533c-->
- **Crecimiento de la varianza ($\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$):** Con elementos independientes de varianza unitaria, $d$ productos no correlacionados $q_i k_i$ suman una desviación estándar de $\sqrt{d}$.

<!--en:1120da0b-->
- **Prevención de la saturación de la función softmax:** Con $d = 64$, las puntuaciones sin escalar tienen $\sigma = 8$, lo que lleva una brecha de $1\sigma$ a $(0.9997, 0.0003)$; dividir por $\sqrt{d} = 8$ restablece $(0.73, 0.27)$.

<!--en:6e319573-->
- **Umbral de recuperación entre $n$ claves:** El coseno máximo de fondo entre $n$ claves aleatorias escala como $\sqrt{2\ln n / d}$.

<!--en:eb0e7757-->
::: {.slide title="Hiperplanos y distancia con signo a la frontera"}

<!--en:a376ac07-->
[Fronteras de decisión lineales]{.kicker}

<!--en:2e7febb2-->
- **Ecuación del hiperplano:** En $\mathbb{R}^d$, $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ con normal $\mathbf{w} \neq \mathbf{0}$ y término constante $b$ es una lámina plana de dimensión $(d-1)$ que divide el espacio en dos semiespacios ($\gtrless 0$).

<!--en:c2267dda-->
- **Fórmula de la distancia con signo:** Al elegir cualquier $\mathbf{x}_0$ sobre el hiperplano ($\mathbf{w}\cdot\mathbf{x}_0 = -b$) y proyectar $\mathbf{x} - \mathbf{x}_0$ sobre $\mathbf{w}$ se obtiene:
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$

<!--en:09a59ef3-->
- **Margen geométrico:** Para la etiqueta $y \in \{-1, +1\}$, el margen $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ es positivo si la clasificación es correcta e invariante a la escala bajo $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$.

<!--en:82739b85-->
::: {.slide title="La clasificación de media más cercana es un único hiperplano"}

<!--en:61e48d66-->
[Clasificadores lineales]{.kicker}

<!--en:8dbf045f-->
- **Cancelación cuadrática:** En $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$, $\|\mathbf{x}\|^2$ se cancela en ambos lados.

<!--en:5eb1a43a-->
- **Bisector perpendicular:** La normal $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ y el término constante del punto medio $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ alcanzan $92\%$ de exactitud en camisetas frente a pantalones.

<!--en:5470f574-->
::: {.slide title="Histograma de distancia con signo y solapamiento de clases"}

<!--en:445e312d-->
[Análisis de errores]{.kicker}

<!--en:c26972f0-->
- **Proyección 1D a lo largo de $\mathbf{w}$:** Proyectar las $2{,}000$ imágenes de prueba sobre la normal $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ comprime cada imagen de $784$ píxeles a su distancia con signo $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ a la frontera.

<!--en:981006e8-->
- **Medias de las clases en $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$ (picos cerca de $\mp 4$):** Las camisetas forman una protuberancia ancha ($\sigma \approx 2.4$) en el lado negativo y los pantalones forman un pico más estrecho ($\sigma \approx 1.7$) en el lado positivo.

<!--en:5ac9a725-->
- **Solapamiento de colas ($169$ errores):** Como la frontera se sitúa entre $1.4\sigma$ y $1.9\sigma$ del centro de cada clase, las colas cruzan cero ($101$ camisetas y $68$ pantalones mal clasificados).

<!--en:2e2673f0-->
::: {.slide title="Por qué la media más cercana falla en pares de alta varianza"}

<!--en:fecb6f23-->
[Limitaciones del clasificador]{.kicker}

<!--en:6621ae01-->
- **Relación señal-dispersión:** La regla del punto medio solo atiende a los centroides de las clases $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$ e ignora cuánto se extiende cada nube a lo largo de $\mathbf{w}$:

<!--en:36b1ca05-->
- **Del $92\%$ al $72\%$:** En prendas visualmente similares (camiseta frente a camisa, suéter frente a abrigo), la semidistancia $\|\mathbf{w}\|/2$ se reduce a $0.6\sigma$-$1.0\sigma$ y corta ambas nubes.

<!--en:f189fd46-->
- **Capas como hiperplanos apilados:** Una capa lineal $\mathbf{A}\mathbf{x} + \mathbf{b}$ evalúa $m$ puntuaciones de hiperplano en paralelo (una por fila), y el aprendizaje mediante discriminante de Fisher, regresión softmax o representaciones profundas inclina las normales para alejarlas de las direcciones de alta varianza.

<!--en:7ed1e7fb-->
::: {.slide title="Repaso de conceptos: proyecciones, cosenos e hiperplanos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:6bb59b70-->
1. **Proyección y Pitágoras:** Proyectar $\mathbf{v} = (3, 2)$ sobre $\mathbf{w} = (2, 1)$, hallar el residuo $\mathbf{r}$ y comprobar que $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$.

<!--en:327acaa2-->
2. **Escalado de la atención:** En una cabeza de Transformer de dimensión $d = 100$ con elementos de consulta y clave de varianza unitaria, ¿cuál es la desviación estándar de los productos escalares sin escalar $\mathbf{q}\cdot\mathbf{k}$?

<!--en:fc0cdb87-->
3. **Hiperplanos por filas:** Para $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ y $\mathbf{x} = (2, -1)$, ¿qué distancias con signo tiene $\mathbf{x}$ a los dos hiperplanos por el origen definidos por las filas de $\mathbf{A}$?

<!--en:c334d885-->
**Respuestas:**
**1.** $t^\star = \frac{8}{5} = 1.6$, por lo que $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$ y $\mathbf{r} = (-0.2, 0.4)$, con $\mathbf{r}\cdot\mathbf{w} = 0$ y $13 = 12.8 + 0.2$.
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$, motivo por el cual la atención divide las puntuaciones por $\sqrt{100} = 10$.
**3.** La fila 1 da $\mathbf{a}_1\cdot\mathbf{x} = 0$ (está directamente sobre el hiperplano 1); la fila 2 da $\mathbf{a}_2\cdot\mathbf{x} = -5$, por lo que la distancia con signo es $-5/\sqrt{10} \approx -1.58$.

<!--en:a1a0ae70-->
::: {.slide title="Resumen: vectores, ángulos y proyecciones"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f51ab8b6-->
| Concepto | Fórmula matemática | Propiedad clave / Papel en el aprendizaje profundo |

<!--en:c3d67178-->
| **Proyección sobre una recta** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | Residuo $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$; Pitágoras $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |

<!--en:f162a735-->
| **Cauchy-Schwarz y ángulo** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | Mantiene el coseno en $[-1, 1]$ en cualquier dimensión; recortar a $[-1, 1]$ en aritmética de punto flotante |

<!--en:8937a78b-->
| **Proyector sobre un subespacio** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$) | Punto más cercano único en $S$; idempotente ($\mathbf{P}^2 = \mathbf{P}$) y simétrico ($\mathbf{P}^\top = \mathbf{P}$) |

<!--en:e358e2c3-->
| **Mínimos cuadrados y QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Gram-Schmidt / QR de Householder evita elevar al cuadrado $\kappa(\mathbf{A})$ en las ecuaciones normales |

<!--en:70268dc5-->
| **Cosenos aleatorios en $\mathbb{R}^d$** | $\mathbb{E}[\cos\theta] = 0$, $\operatorname{Var}(\cos\theta) = 1/d$ | Las direcciones aleatorias están a $\pm 1/\sqrt{d}$ de la ortogonalidad; la atención escala por $1/\sqrt{d}$ |

<!--en:fc4fcee6-->
| **Hiperplano y media más cercana** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$, $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | El bisector del punto medio alcanza $92\%$ en camisetas frente a pantalones; las capas lineales apilan $m$ hiperplanos |
