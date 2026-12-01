<!--en:ec9b42f4-->
# Las matrices como transformaciones lineales

<!--en:8d05172a-->
En la :numref:`sec_mdl-geometry-linear-algebraic-ops` leímos un producto
matriz-vector $\mathbf{A}\mathbf{x}$ fila a fila: el elemento $i$ es el producto
escalar de la fila $i$ por $\mathbf{x}$, una única prueba de hiperplano. Esa
vista por filas indica qué calcula una matriz para un vector de entrada, pero
oculta qué le hace al espacio de entrada entero a la vez. En particular, no
indica si la transformación conserva la información o la descarta, ni si su
efecto puede deshacerse.

<!--en:7ea5b28d-->
Esta pregunta surge en cuanto una capa de una red neuronal es más estrecha que
su entrada. Una capa totalmente conectada que lleva los 784 píxeles de una
imagen de Fashion-MNIST a 256 características ocultas es una matriz de
$256 \times 784$. Como su salida contiene menos números que su entrada, tiene
que colapsar el espacio: según un recuento que precisaremos enseguida, al menos
$784 - 256 = 528$ direcciones independientes de entrada van a parar a cero, de
modo que imágenes distintas pueden producir características idénticas antes
incluso de que intervenga ninguna no linealidad.

<!--en:bc99ff47-->
Incluso una matriz cuadrada puede perder información. Consideremos la matriz de
ejemplo de este capítulo,
$\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$.
Envía $(2, -1)$ a $(0, -5)$, y existe otra matriz que devuelve $(0, -5)$
exactamente a $(2, -1)$. De hecho, esa segunda matriz deshace $\mathbf{A}$ en
toda entrada, así que $\mathbf{A}$ no pierde nada. Contrastemos esto con
$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$,
que envía tanto $(1, 1)$ como $(0, 3)$ a $(3, 6)$. Si solo conocemos la salida
$(3, 6)$, no hay forma de saber qué entrada la produjo, por lo que ninguna
matriz puede revertir $\mathbf{B}$.

<!--en:bdcd5eb9-->
Que una transformación lineal pueda deshacerse determina si una capa descarta
información, si un sistema lineal tiene solución única y cómo cambia de escala
una densidad de probabilidad bajo un cambio de variables
(:numref:`subsec_mdl-change-of-variables`). Para responder a esta pregunta con
claridad, pasamos de las filas a las columnas. La columna $j$ de una matriz
indica adónde envía el $j$-ésimo eje de coordenadas, y esas imágenes bastan para
fijar toda la transformación. Contar cuántas columnas son linealmente
independientes indica cuántas dimensiones de entrada sobreviven a la
transformación, mientras que medir el volumen con signo del cubo unitario
transformado proporciona un único número que detecta si se ha perdido alguna
dimensión. Desarrollamos ambas ideas primero en dos dimensiones, donde cada
afirmación es un dibujo, y después las extendemos a $n$ dimensiones.

<!--en:7ed4149e-->
Tres resultados estructuran la sección: el equilibrio entre dimensiones que
sobreviven y dimensiones colapsadas, las condiciones exactas para que una matriz
cuadrada tenga inversa y la regla que rige el escalado del volumen al componer
dos transformaciones. La construcción general del determinante en $n$
dimensiones (:numref:`subsec_mdl-determinant-general`) es la parte más técnica y
puede leerse por encima en una primera lectura.

<!--en:0aa5f6f0-->
## Transformaciones lineales

<!--en:d7834f5d-->
### Las columnas como imágenes de los ejes

<!--en:2c4655a8-->
Una matriz actúa sobre infinitos vectores de entrada, pero se almacena como una
tabla finita de números. ¿Cómo pueden solo cuatro números fijar la salida para
todo vector del plano? Tomemos una matriz $\mathbf{A}$ de $2 \times 2$ con
elementos $p, q, r, s$ y apliquémosla a $\mathbf{x} = (x, y)$. Al agrupar los
términos que multiplican a $x$ y los que multiplican a $y$, obtenemos

<!--en:4c9c261d-->
Por tanto, $\mathbf{A}\mathbf{x}$ es una suma ponderada de las dos columnas de
$\mathbf{A}$, con las coordenadas de $\mathbf{x}$ como pesos. Como
$\mathbf{A}\mathbf{e}_1 = (p, r)$ y $\mathbf{A}\mathbf{e}_2 = (q, s)$, las
columnas son las imágenes de los vectores de la base canónica
$\mathbf{e}_1 = (1, 0)$ y $\mathbf{e}_2 = (0, 1)$. Una vez que sabemos adónde
van esos dos ejes, la imagen de cualquier otro vector del plano queda
completamente determinada.

<!--en:9a5dd830-->
Para nuestra matriz de ejemplo ($p = 1$, $q = 2$, $r = -1$, $s = 3$), los dos
ejes pasan a $\mathbf{A}\mathbf{e}_1 = (1, -1)$ y
$\mathbf{A}\mathbf{e}_2 = (2, 3)$. Como la entrada $\mathbf{v} = (2, -1)$ es
$2\mathbf{e}_1 - \mathbf{e}_2$, su imagen es exactamente la misma combinación de
las columnas:

<!--en:de1ab8bb-->
La comprobación por filas confirma el resultado: $(1, 2)\cdot(2, -1) = 0$ y
$(-1, 3)\cdot(2, -1) = -5$. Ambas vistas calculan el mismo producto, pero la
vista por columnas permite ver qué hace $\mathbf{A}$ al plano entero a la vez.
La :numref:`fig_mdl-la-linear-map` ilustra esta geometría: el cuadrado unitario
generado por $\mathbf{e}_1$ y $\mathbf{e}_2$ se transforma en el paralelogramo
generado por las dos columnas, y el punto $\mathbf{v}$ de la cuadrícula cae en
el punto correspondiente $\mathbf{A}\mathbf{v}$ de la cuadrícula transformada.

<!--en:b98fd90b-->
![La matriz de ejemplo $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ actuando sobre el plano. (a) La cuadrícula de entrada, el cuadrado unitario sombreado, los vectores de base y la entrada $\mathbf{v} = (2, -1)$. (b) Su imagen: $\mathbf{e}_1$ pasa a $(1, -1)$, $\mathbf{e}_2$ a $(2, 3)$ y $\mathbf{v}$ a $(0, -5)$. Las rectas siguen siendo rectas, el origen permanece fijo y los puntos equiespaciados siguen equiespaciados. El cuadrado sombreado se transforma en el paralelogramo sombreado, cuya área conduce al determinante. El panel (b) está dibujado a un tercio de la escala de (a).](../img/mdl-la-linear-map.svg)

<!--en:77bad75b-->
La misma imagen por columnas vale en cualquier dimensión. Una matriz de
$m \times n$ lleva vectores de $\mathbb{R}^n$ a vectores de $\mathbb{R}^m$, y es
*lineal*:

<!--en:9256b810-->
En palabras, la imagen de una suma ponderada es la misma suma ponderada de las
imágenes. Al escribir cualquier entrada como
$\mathbf{x} = \sum_j x_j \mathbf{e}_j$, resulta
$\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$, donde multiplicar
por $\mathbf{e}_j$ selecciona la columna $j$. Recíprocamente, toda aplicación
$f : \mathbb{R}^n \to \mathbb{R}^m$ que satisface esta regla de linealidad puede
escribirse como una matriz cuya $j$-ésima columna es $f(\mathbf{e}_j)$, ya que
$f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$. Las
transformaciones lineales de $\mathbb{R}^n$ en $\mathbb{R}^m$ y las matrices de
$m \times n$ son, por tanto, dos maneras de describir el mismo objeto.

<!--en:9027c71d-->
La linealidad es también lo que hace que la cuadrícula de la
:numref:`fig_mdl-la-linear-map` siga pareciendo una cuadrícula. Toda recta
$\mathbf{p} + t\mathbf{u}$ se transforma en
$\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$, que vuelve a ser una recta (o
un único punto si $\mathbf{A}\mathbf{u} = \mathbf{0}$), y el origen nunca se
mueve: $\mathbf{A}\mathbf{0} = \mathbf{0}$.

<!--en:07b295aa-->
Nada de esto exige que la matriz sea cuadrada. Una matriz de $2 \times 3$ lleva
$\mathbb{R}^3$ al espacio generado por sus tres columnas en $\mathbb{R}^2$, y
llena todo el plano de salida siempre que al menos dos columnas sean linealmente
independientes. En sentido contrario, una matriz de $3 \times 2$ lleva el plano
a $\mathbb{R}^3$, donde sus salidas forman un plano que pasa por el origen, una
recta o solo el origen, según sus dos columnas. Cada capa totalmente conectada
de una red neuronal es una transformación rectangular de este tipo, seguida de
un desplazamiento por el sesgo (en inglés, bias) y una no linealidad.

<!--en:29ed95bc-->
Para construir intuición visual, la :numref:`fig_mdl-la-map-gallery` muestra
seis matrices de $2 \times 2$ mediante su efecto sobre el cuadrado unitario. Una
rotación de $90^\circ$ en sentido antihorario envía $\mathbf{e}_1$ a
$\mathbf{e}_2$ y $\mathbf{e}_2$ a $-\mathbf{e}_1$, por lo que sus columnas son
$(0, 1)$ y $(-1, 0)$. Un cizallamiento (en inglés, shear) horizontal deja
intacto $\mathbf{e}_1$ e inclina $\mathbf{e}_2$ hasta $(1, 1)$, desplazando
lateralmente cada recta horizontal en proporción a su altura. Los dos últimos
paneles son cualitativamente distintos: pierden una dimensión y aplanan todo el
cuadrado, y con él el plano entero, sobre una única recta.

<!--en:670bef09-->
![Seis formas en que una matriz de $2 \times 2$ puede transformar el cuadrado unitario (línea discontinua). En cada panel, las flechas muestran las columnas, que son las imágenes de $\mathbf{e}_1$ (azul) y $\mathbf{e}_2$ (naranja), y la región sombreada es la imagen del cuadrado. Los paneles (e) y (f) colapsan el plano sobre una recta; en (f), ambas columnas son $(1, 1)$.](../img/mdl-la-map-gallery.svg)

<!--en:66696db6-->
En esta galería falta de forma notable una operación conocida: la traslación
$\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ con $\mathbf{c} \neq \mathbf{0}$.
Como desplaza el origen, no es lineal. Por tanto, una capa afín
$\mathbf{W}\mathbf{x} + \mathbf{b}$ de una red neuronal es una transformación
lineal seguida de una traslación.

<!--en:1ff253c3-->
### Composición

<!--en:e33bdbbe-->
Dos capas lineales colocadas una tras otra, sin ninguna no linealidad entre
ellas, se reducen a una única transformación lineal. ¿Qué matriz representa esa
transformación combinada? Comprobémoslo con dos transformaciones concretas de la
:numref:`fig_mdl-la-map-gallery`: la rotación $\mathbf{R}_{90}$ de $90^\circ$ y
el cizallamiento $\mathbf{T}$ (nombrado así por cómo inclina el eje vertical),

<!--en:8c001347-->
Ambas matrices volverán a aparecer a lo largo del capítulo. Veamos adónde van
los vectores de la base canónica en cada orden. Si aplicamos primero el
cizallamiento, $\mathbf{e}_1$ permanece en $(1, 0)$ y la rotación lo envía a
$(0, 1)$; mientras tanto, $\mathbf{e}_2$ pasa por el cizallamiento a $(1, 1)$ y
la rotación lo lleva a $(-1, 1)$. Así, «cizallar y luego rotar» tiene por
columnas $(0, 1)$ y $(-1, 1)$. En el orden opuesto, rotar envía $\mathbf{e}_1$ a
$(0, 1)$, que el cizallamiento desplaza a $(1, 1)$, y envía $\mathbf{e}_2$ a
$(-1, 0)$, que el cizallamiento deja intacto. Las dos composiciones son, por
tanto,

<!--en:f81e810c-->
No son la misma transformación, como muestra claramente la
:numref:`fig_mdl-la-composition`.

<!--en:f255d43c-->
![El orden de composición importa. (a) Aplicar el cizallamiento $\mathbf{T}$ (contorno punteado) seguido de la rotación $\mathbf{R}_{90}$ produce $\mathbf{R}_{90}\mathbf{T}$. (b) Aplicar la rotación (contorno punteado) seguida del cizallamiento produce $\mathbf{T}\mathbf{R}_{90}$. Las etiquetas muestran las imágenes finales de $\mathbf{e}_1$ (azul) y $\mathbf{e}_2$ (naranja). Los productos de matrices se leen siempre de derecha a izquierda.](../img/mdl-la-composition.svg)

<!--en:55b4de63-->
La multiplicación de matrices es la regla algebraica que calcula estas
composiciones. Para dos matrices cualesquiera $\mathbf{A}$ y $\mathbf{B}$ de
dimensiones compatibles, apliquemos $\mathbf{B}$ a $\mathbf{v}$, después
$\mathbf{A}$ al resultado y examinemos el elemento $i$:

<!--en:5d2f384c-->
Aplicar las dos transformaciones en secuencia equivale a aplicar la única matriz
$\mathbf{A}\mathbf{B}$, cuyo elemento $(i, k)$ es el producto escalar de la fila
$i$ de $\mathbf{A}$ por la columna $k$ de $\mathbf{B}$. Observemos el orden: el
producto $\mathbf{A}\mathbf{B}$ significa «aplicar primero $\mathbf{B}$ y
después $\mathbf{A}$», leído de derecha a izquierda igual que la composición de
funciones $f(g(x))$. Al sustituir $\mathbf{v} = \mathbf{e}_j$ en la
:eqref:`eq_mdl-composition`, obtenemos además una útil regla por columnas: la
columna $j$ de $\mathbf{A}\mathbf{B}$ es $\mathbf{A}\mathbf{b}_j$, la imagen
bajo $\mathbf{A}$ de la columna $j$ de $\mathbf{B}$. Nos apoyaremos en este
hecho al estudiar el determinante.

<!--en:e63e4e3e-->
Entender la multiplicación como composición explica su definición aparentemente
extraña. La fórmula de fila por columna no es una convención arbitraria, sino
justo lo que produce componer dos transformaciones lineales. Además, vuelve
inmediatas sus propiedades algebraicas. La multiplicación de matrices es
asociativa,
$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, porque
la composición de funciones es asociativa: ambos lados aplican $\mathbf{C}$,
luego $\mathbf{B}$ y luego $\mathbf{A}$. Y en general no es conmutativa, porque
ejecutar dos operaciones geométricas en órdenes opuestos suele llevar a
resultados distintos. En NumPy, la multiplicación de matrices usa el operador
`@`. Comprobemos que reproduce ambas composiciones de la rotación y el
cizallamiento (almacenados como `R90` y `S` a continuación).

<!--en:38117d12-->
Por supuesto, algunos pares de matrices sí conmutan. Dos rotaciones en el plano
conmutan, ya que rotar un ángulo $\phi$ y luego $\psi$ produce una rotación de
$\phi + \psi$ en cualquier orden. Dos matrices diagonales también conmutan, pues
cada una escala los ejes de coordenadas de forma independiente. El ejercicio
:exref:`ex_mdl-linear-maps-commute-rotation` caracteriza toda matriz de
$2 \times 2$ que conmuta con $\mathbf{R}_{90}$.

<!--en:3972634c-->
### Matrices ortogonales

<!--en:de43d63c-->
Algunas transformaciones lineales mueven el espacio de forma rígida, sin alterar
ninguna longitud ni ningún ángulo. ¿Qué matrices tienen esta propiedad?
Consideremos una rotación de ángulo $\phi$ en sentido antihorario en el plano.
Envía $\mathbf{e}_1$ a $(\cos\phi, \sin\phi)$ y $\mathbf{e}_2$ a
$(-\sin\phi, \cos\phi)$, por lo que su matriz es

<!--en:298911c8-->
Sus columnas tienen longitud unitaria, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, y
producto escalar nulo, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. Son
ortonormales, condición que escribimos en la
:numref:`sec_mdl-geometry-linear-algebraic-ops` como
$\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$. Con $\phi = 90^\circ$
recuperamos $\mathbf{R}_{90}$, que envía $(3, 2)$ a $(-2, 3)$; ambos vectores
tienen longitud $\sqrt{13}$. La reflexión $\operatorname{diag}(1, -1)$ respecto
al eje $x$ también tiene columnas ortonormales.

<!--en:9bea61dc-->
En cualquier dimensión, una matriz cuadrada $\mathbf{Q}$ se llama *ortogonal*
cuando sus columnas son ortonormales, es decir,

<!--en:479c4f8d-->
Conviene señalar dos sutilezas de esta definición. Primero, no basta con que las
columnas sean perpendiculares: $\operatorname{diag}(1, 10)$ tiene columnas
perpendiculares de longitudes $1$ y $10$, pero deforma el ángulo de $90^\circ$
entre $(1, 1)$ y $(1, -1)$ hasta $\arccos(-99/101) \approx 169^\circ$
(:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`). Segundo, el
nombre «ortogonal» se reserva para matrices cuadradas. Una matriz alta de
$n \times k$ con $k < n$ columnas ortonormales sigue conservando las longitudes,
pero incrusta $\mathbb{R}^k$ en un espacio mayor $\mathbb{R}^n$ y, por tanto, no
tiene inversa bilateral (:numref:`subsec_mdl-inverses`).

<!--en:9cf2615b-->
Una transformación ortogonal conserva todos los productos escalares:

<!--en:cb5fdbe3-->
Al tomar $\mathbf{y} = \mathbf{x}$, resulta
$\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$, así que las longitudes no cambian;
y como los ángulos solo dependen de productos escalares y longitudes, los
ángulos tampoco cambian. Si rotamos un conjunto entero de vectores de embedding
con la misma matriz ortogonal, todas las similitudes coseno por pares permanecen
idénticas.

<!--en:b044b8c2-->
La ecuación definitoria $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ indica que
aplicar $\mathbf{Q}^\top$ *después* de $\mathbf{Q}$ deshace su efecto. Para una
matriz cuadrada $\mathbf{Q}$, resulta que $\mathbf{Q}^\top$ también deshace
$\mathbf{Q}$ cuando se aplica *antes*, $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$,
lo que significa que las filas de $\mathbf{Q}$ también son ortonormales y
$\mathbf{Q}^{-1} = \mathbf{Q}^\top$. Esto no es evidente solo a partir de la
definición; se deduce de un teorema general sobre matrices cuadradas que
demostramos en la :numref:`subsec_mdl-inverses`.

<!--en:95304685-->
En dos dimensiones, las rotaciones y las reflexiones son las únicas matrices
ortogonales. La primera columna debe ser un vector unitario
$(\cos\phi, \sin\phi)$, lo que deja solo dos vectores unitarios perpendiculares
a ella para la segunda columna: $\pm(-\sin\phi, \cos\phi)$. El signo más produce
la rotación $\mathbf{R}_\phi$. El signo menos produce
$\mathbf{R}_\phi\operatorname{diag}(1, -1)$, una reflexión respecto al eje $x$
seguida de una rotación, que a su vez es una reflexión respecto a una recta que
pasa por el origen. Más adelante, el signo del determinante separará de un
vistazo las rotaciones de las reflexiones (:numref:`subsec_mdl-multiplicativity`).

<!--en:41701e97-->
### Tensores y sumación de Einstein

<!--en:e42e6072-->
En un Transformer, la autoatención compara cada consulta con cada clave en todas
las cabezas de atención y todas las secuencias de un lote (en inglés, batch). Si
etiquetamos el lote con $b$, la cabeza con $h$, la posición de la consulta con
$i$, la posición de la clave con $t$ y la dimensión de características dentro de
una cabeza con $j$, las puntuaciones de atención son

<!--en:7728644c-->
donde $q_{bhij}$ y $k_{bhtj}$ son elementos de los tensores de consultas y
claves de cuatro ejes (:numref:`sec_ndarray`). Cada puntuación es un producto
escalar a lo largo del eje de características $j$, evaluado para cada
combinación de los otros cuatro índices. La notación matricial estándar no tiene
una forma limpia de escribir esta contracción de cuatro índices; llamarla «una
multiplicación de matrices por lotes con una transpuesta en los dos últimos
ejes» oscurece qué eje se está sumando en realidad.

<!--en:245002e0-->
Si tomamos perspectiva, observamos que todos los productos vistos hasta ahora
siguen exactamente el mismo patrón. El producto escalar, el producto
matriz-vector, el producto de matrices y la *traza*
$\operatorname{tr}(\mathbf{A})$ (la suma de los elementos diagonales de una
matriz cuadrada) se escriben todos como

<!--en:6ab0e659-->
La traza es nueva aquí y volverá en la :numref:`sec_mdl-eigendecompositions`
como la suma de los valores propios de una matriz. Cada una de estas cuatro
fórmulas multiplica elementos entre sí y suma sobre un índice que aparece dos
veces. La *notación de Einstein* convierte ese patrón en una convención: se
omite el signo de suma y se suma automáticamente sobre todo índice
repetido. Bajo esta regla, $\mathbf{v}\cdot\mathbf{w} = v_i w_i$ y
$(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$.

<!--en:35c936fa-->
Las puntuaciones de atención revelan dónde se queda corta la convención clásica:
los índices de lote y cabeza $b$ y $h$ aparecen en ambos factores, pero queremos
conservarlos en lugar de sumarlos. Las bibliotecas numéricas resuelven esto en
`einsum` pidiendo que se nombren explícitamente los índices que se conservan. Se
pasa una cadena con los índices de entrada, una flecha `->` y los índices de
salida; todo índice omitido en el lado derecho se suma. Expresemos así nuestros
cuatro productos básicos y comprobémoslos con nuestras matrices de ejemplo.

<!--en:5dac6180-->
Todas las salidas coinciden con nuestros cálculos a mano de antes, incluida
$\operatorname{tr}\mathbf{A} = 1 + 3 = 4$. Las puntuaciones de atención ocupan
una sola línea en la misma notación. A continuación las calculamos con `einsum`,
verificamos que coinciden con una multiplicación de matrices por lotes con las
claves transpuestas y contamos el número total de operaciones de multiplicación
y suma.

<!--en:7d187bba-->
La salida tiene forma $(2, 3, 4, 5)$, lo que da una tabla de puntuaciones de
$4 \times 5$ por secuencia y cabeza. Ambas expresiones coinciden, y la
contracción requiere $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ operaciones de
multiplicación y suma, que es el producto de los tamaños de los cinco índices.

<!--en:1e54b0a7-->
Más allá del código, la notación de índices permite demostraciones directas en
una sola línea. Para cualesquiera $\mathbf{A} \in \mathbb{R}^{m \times n}$ y
$\mathbf{B} \in \mathbb{R}^{n \times m}$, tanto $\mathbf{A}\mathbf{B}$ como
$\mathbf{B}\mathbf{A}$ son cuadradas, y sus trazas satisfacen

<!--en:bd2c4877-->
El paso intermedio solo intercambia dos números escalares sin tocar los índices.
Sorprendentemente, la traza de un producto no depende del orden de los dos
factores, ni siquiera cuando $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$ o
cuando ambos productos tienen dimensiones distintas. Una consecuencia inmediata
importará cuando estudiemos los valores propios: si $\mathbf{V}$ tiene inversa
$\mathbf{V}^{-1}$ (:numref:`subsec_mdl-inverses`), entonces
$\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$. Como $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$
representa la misma transformación lineal $\mathbf{A}$ escrita en otro sistema
de coordenadas, la traza es una propiedad intrínseca de la transformación y no
un artefacto de las coordenadas elegidas. El determinante compartirá esta
invariancia (:numref:`subsec_mdl-multiplicativity`).

<!--en:33c60a7f-->
Una advertencia práctica: cuando una expresión de `einsum` combina tres o más
tensores, la cadena especifica el resultado matemático, pero no el orden en que
se ejecutan las contracciones por pares, y ese orden puede suponer una enorme
diferencia de velocidad. Para matrices de $n \times n$, calcular
$(\mathbf{A}\mathbf{B})\mathbf{v}$ requiere aproximadamente $n^3$ operaciones de
multiplicación y suma, mientras que calcular $\mathbf{A}(\mathbf{B}\mathbf{v})$
requiere solo $2n^2$.

<!--en:b62cae67-->
## Rango e invertibilidad

<!--en:81442481-->
### Espacio columna y espacio nulo

<!--en:6520a88f-->
¿Qué salidas puede producir realmente una matriz y qué entradas borra?
Para ver ambas cosas a la vez, examinemos nuestro ejemplo singular

<!--en:8ddfbd47-->
Sus columnas son $\mathbf{b}_1 = (2, 4)$ y $\mathbf{b}_2 = (1, 2)$, por lo que una
es el doble de la otra: $\mathbf{b}_1 = 2\mathbf{b}_2$. Como toda
salida de $\mathbf{B}$ es una suma ponderada de sus columnas, cada salida
colapsa a un múltiplo escalar de $\mathbf{b}_2$:

<!--en:dfd3a224-->
Así, $\mathbf{B}$ envía todo el plano bidimensional a la única recta
$y = 2x$ que pasa por $(1, 2)$. Inevitablemente, entradas distintas coinciden en esa recta:
tanto $(1, 1)$ como $(0, 3)$ llegan a $(3, 6)$. Por linealidad, su diferencia
$(1, -2)$ debe ir a la diferencia de sus salidas,
$\mathbf{B}(1, -2) = \mathbf{0}$. La vista por filas ofrece una segunda forma de ver por qué:
ambas filas de $\mathbf{B}$, $(2, 1)$ y $(4, 2)$, son perpendiculares a
$(1, -2)$, por lo que las dos pruebas de hiperplano devuelven cero.
La :numref:`fig_mdl-la-null-collapse` muestra ambas rectas una junto a la otra.

<!--en:cffb5146-->
![La matriz $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ al colapsar el plano. (a) En el plano de entrada, la recta discontinua del espacio nulo que pasa por $(1, -2)$ es perpendicular a la dirección de las filas $(2, 1)$; se marcan tres entradas: $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$ y $\mathbf{x}_3 = (1, -2)$ sobre la recta del espacio nulo. (b) En el plano de salida (a la misma escala), toda salida cae en el espacio columna, la recta $y = 2x$ generada por $\mathbf{b}_1$ y $\mathbf{b}_2$; tanto $\mathbf{x}_1$ como $\mathbf{x}_2$ van a $(3, 6)$, mientras que $\mathbf{x}_3$ colapsa al origen. Como entradas distintas comparten la misma imagen, no puede existir ninguna inversa.](../img/mdl-la-null-collapse.svg)

<!--en:b18cd841-->
Este ejemplo ilustra dos subespacios fundamentales asociados a toda
matriz $\mathbf{A}$ de $m \times n$. El *espacio columna*, denotado por
$\operatorname{col}\mathbf{A}$, es el espacio generado por las columnas de $\mathbf{A}$.
Como $\mathbf{A}\mathbf{x}$ es una combinación ponderada de las columnas con
pesos $x_1, \ldots, x_n$, el espacio columna es precisamente el conjunto de todas
las salidas alcanzables. El *espacio nulo*, también llamado *núcleo* y denotado por
$\ker\mathbf{A}$, es el conjunto de todas las entradas que $\mathbf{A}$ envía a cero:

<!--en:8e1d0ad9-->
Es un subespacio de $\mathbb{R}^n$: si
$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, entonces
$\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. Para $\mathbf{B}$, el espacio columna es
la recta $y = 2x$ en el plano de salida, y el espacio nulo es la recta que pasa por
$(1, -2)$ en el plano de entrada. (Que ambos vivan en $\mathbb{R}^2$ se debe solo
a que $\mathbf{B}$ es cuadrada; en general, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ y $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$).

<!--en:b1f0e692-->
Tres hechos generales se extienden directamente desde este ejemplo:

<!--en:66a70d10-->
1. *El espacio nulo consta de todas las entradas perpendiculares a cada fila.* En la
   vista por filas, $(\mathbf{A}\mathbf{x})_i$ es el producto escalar de la fila $i$ con
   $\mathbf{x}$, de modo que todos los elementos de $\mathbf{A}\mathbf{x}$ se anulan si y solo
   si $\mathbf{x}$ es ortogonal a todas las filas.

<!--en:1dd63d5f-->
2. *Las columnas son linealmente dependientes si y solo si el espacio nulo contiene
   un vector no nulo.* Una dependencia no trivial
   $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ entre las columnas $\mathbf{a}_j$
   indica que $\mathbf{A}\mathbf{x} = \mathbf{0}$ para un vector no nulo
   $\mathbf{x}$, y leer la ecuación en sentido inverso da el recíproco. Para
   $\mathbf{B}$, la relación $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$
   produce el vector del espacio nulo $(1, -2)$.

<!--en:26344982-->
3. *Dos entradas producen la misma salida si y solo si difieren en un vector
   del espacio nulo.* En efecto, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ equivale
   a $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$. El conjunto
   de todas las entradas que $\mathbf{B}$ lleva a $(3, 6)$ es la recta trasladada
   $(1, 1) + t(1, -2)$, que pasa por $(0, 3)$ en $t = -1$. Siempre que
   $\ker\mathbf{A}$ contenga un vector no nulo, entradas distintas coinciden y no
   puede existir ninguna inversa.

<!--en:95d5b50a-->
### Rango

<!--en:d2570392-->
¿Cuántas dimensiones de entrada sobreviven a una transformación lineal? El *rango* de una matriz es la
dimensión de su espacio columna o, de manera equivalente, el número máximo de columnas
linealmente independientes:

<!--en:af8230d1-->
La matriz $\mathbf{B}$ tiene rango $1$: sus dos columnas son dependientes y
ninguna es nula. Para un ejemplo más rico, consideremos la matriz de $4 \times 5$

<!--en:83f02ff8-->
que tiene rango $2$: sus dos primeras columnas son linealmente independientes, pero cada
una de las $\binom{5}{3} = 10$ ternas de columnas es linealmente dependiente.

<!--en:6ba10b7a-->
Resulta notable que el número de dimensiones que sobreviven a la transformación y el número de
dimensiones reducidas a cero sumen siempre la dimensión del espacio de entrada.

<!--en:dba456de-->
**Proposición (rango-nulidad).** *Para una matriz $\mathbf{A}$ de $m \times n$,*

<!--en:8a3871ca-->
**Demostración.** Elijamos una base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de
$\ker\mathbf{A}$ y ampliémosla a una base $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ de $\mathbb{R}^n$.
(Que toda lista linealmente independiente pueda ampliarse a una base, y que todas
las bases de un subespacio tengan el mismo tamaño, son hechos estándar que usamos sin
demostración). Las imágenes $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ generan $\operatorname{col}\mathbf{A}$, porque cualquier
entrada $\mathbf{x} \in \mathbb{R}^n$ es combinación de la base completa y
los vectores $\mathbf{w}_j$ se anulan bajo $\mathbf{A}$. Además, son linealmente
independientes: si $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$, entonces
$\sum_i c_i \mathbf{u}_i$ pertenece a $\ker\mathbf{A}$ y puede
escribirse como combinación de $\mathbf{w}_1, \ldots, \mathbf{w}_k$. En una
base, eso es imposible salvo que todos los $c_i = 0$. Por consiguiente,
$\operatorname{col}\mathbf{A}$ tiene dimensión $n - k$. $\blacksquare$

<!--en:62aaeace-->
La :numref:`fig_mdl-la-rank-nullity` muestra la base que construye la demostración. Cada
uno de sus $n$ vectores o bien se anula bajo $\mathbf{A}$ o bien aporta una
dimensión al espacio columna, y ningún vector hace ambas cosas.

<!--en:b3dd1291-->
![La base en la demostración del teorema de rango-nulidad. Los $k$ vectores $\mathbf{w}_1, \ldots, \mathbf{w}_k$ generan $\ker\mathbf{A}$ y se envían a $\mathbf{0}$. Los $n-k$ vectores $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ los completan hasta formar una base de $\mathbb{R}^n$, y sus imágenes forman una base de $\operatorname{col}\mathbf{A}$.](../img/mdl-la-rank-nullity.svg)

<!--en:dbe21616-->
Comprobemos esta conservación de dimensiones en nuestros ejemplos. Para $\mathbf{B}$
obtenemos $1 + 1 = 2$. Para la capa de $256 \times 784$ de Fashion-MNIST del
inicio, el rango no puede superar las $256$ coordenadas de salida, por lo que el espacio
nulo debe tener dimensión al menos $784 - 256 = 528$. Para $\mathbf{C}$, el
espacio nulo debe tener dimensión $5 - 2 = 3$, de modo que cualesquiera tres vectores
linealmente independientes del espacio nulo forman una base de $\ker\mathbf{C}$. A continuación verificamos
que $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$ y $(0, 0, 1, 0, 1)$ se envían todos a
cero bajo $\mathbf{C}$ y comprobamos el rango de la matriz `Z` que los contiene como
columnas.

<!--en:fd672a89-->
Los rangos de $\mathbf{B}$ y $\mathbf{C}$ resultan ser $1$ y $2$, el
elemento máximo de $|\mathbf{C}\mathbf{Z}|$ es cero y las tres columnas de
`Z` tienen rango $3$, lo que confirma $2 + 3 = 5$.

<!--en:f24b82e8-->
¿Qué ocurre si leemos una matriz por filas en lugar de por columnas? Su *rango por filas*, el
número máximo de filas linealmente independientes, cuenta cuántas pruebas de hiperplano
independientes aplica la matriz. En $\mathbf{C}$, la fila 3 es la fila 1 más
la fila 2 y la fila 4 es la fila 1 menos la fila 2, así que el rango por filas es $2$, igual que el
rango por columnas. Esta coincidencia es universal.

<!--en:4459dcaf-->
**Proposición (el rango por filas es igual al rango por columnas).** *Para toda matriz
$\mathbf{A}$, el mayor número de filas linealmente independientes es igual al
mayor número de columnas linealmente independientes.*

<!--en:bb6e9dc3-->
**Demostración.** Sea $r = \operatorname{rank}\mathbf{A}$, y coloquemos una base de
$\operatorname{col}\mathbf{A}$ en las columnas de una matriz $\mathbf{G}$ de $m \times r$.
Como cada columna de $\mathbf{A}$ es una combinación lineal de
las columnas de $\mathbf{G}$, al guardar los coeficientes de la columna $j$ de
$\mathbf{A}$ en la columna $j$ de una matriz $\mathbf{H}$ de $r \times n$ obtenemos la
factorización

<!--en:06c0e30f-->
Leamos ahora el mismo producto por filas. La fila $i$ de $\mathbf{A}$ es
$\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$, por lo que cada fila de
$\mathbf{A}$ pertenece al espacio generado por las $r$ filas de $\mathbf{H}$. Así, el rango
por filas de $\mathbf{A}$ es como máximo $r$. Repetir el argumento para
$\mathbf{A}^\top$, cuyas columnas son las filas de $\mathbf{A}$, muestra que el
rango por columnas es a lo sumo el rango por filas, de modo que ambos deben ser iguales. $\blacksquare$

<!--en:a38c1a44-->
La factorización $\mathbf{A} = \mathbf{G}\mathbf{H}$ es más que un recurso de
demostración. Revela que toda matriz de rango $r$ hace pasar su entrada por un
cuello de botella (en inglés, bottleneck) de anchura $r$: $\mathbf{H}$ comprime $\mathbf{x} \in \mathbb{R}^n$
en $r$ números, y $\mathbf{G}$ vuelve a expandir esos $r$ números a
$\mathbb{R}^m$. Cuando $r$ es mucho menor que $m$ y $n$, almacenar
$\mathbf{G}$ y $\mathbf{H}$ solo requiere $r(m + n)$ parámetros en lugar de
$mn$, lo que constituye la idea central de las actualizaciones de bajo rango de
la :numref:`subsec_mdl-low-rank-updates`.

<!--en:1e9b5d6d-->
En la práctica, hallar el rango probando subconjuntos de columnas llevaría un
tiempo exponencial. A mano se utiliza la eliminación gaussiana (que este capítulo
no cubre). Las bibliotecas numéricas como `np.linalg.matrix_rank` cuentan en cambio
cuántos *valores singulares* (:numref:`sec_mdl-svd-low-rank`) superan una
pequeña tolerancia. Esta tolerancia es inevitable porque el rango no es una función
continua de los elementos de la matriz: una perturbación diminuta puede hacer que el rango pase de
deficiente a completo (:numref:`subsec_mdl-det-limits`).

<!--en:ac9be38f-->
### Inversas

<!--en:4a94a451-->
Dada una salida $\mathbf{A}\mathbf{x}$, ¿cuándo podemos recuperar con fiabilidad la entrada
$\mathbf{x}$? Una *inversa* de una matriz cuadrada $\mathbf{A}$ es una matriz
$\mathbf{A}^{-1}$ que deshace $\mathbf{A}$ por ambos lados:

<!--en:15deea9f-->
de modo que $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ para toda entrada
$\mathbf{x}$. Para una matriz de $2 \times 2$ con elementos $p, q, r, s$ que satisfacen
$ps - qr \neq 0$, existe una fórmula explícita:

<!--en:cd540cf2-->
Una multiplicación rápida lo confirma: multiplicar
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ por
$\mathbf{A}$ en cualquier orden da $(ps - qr)\,\mathbf{I}$, y al dividir por
$ps - qr$ queda $\mathbf{I}$. La condición $ps - qr \neq 0$ no puede
omitirse. Si $ps - qr = 0$, ese producto es la matriz nula; multiplicar ambos
lados por una hipotética inversa $\mathbf{A}^{-1}$ obligaría a que
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$, y por tanto $\mathbf{A} = \mathbf{0}$, que evidentemente no tiene
inversa. Volveremos a encontrar la cantidad $ps - qr$ como un área con signo en
la :numref:`subsec_mdl-parallelogram-area`. Para nuestra matriz de ejemplo,
$ps - qr = 3 + 2 = 5$, por lo que

<!--en:dae5ae27-->
En efecto, $\mathbf{A}^{-1}$ invierte el ejemplo resuelto de
la :numref:`subsec_mdl-column-view`.

<!--en:6affe084-->
Siempre que existe una inversa, es única. Más aún, cualquier inversa por la izquierda y
cualquier inversa por la derecha de la misma matriz deben coincidir: si
$\mathbf{L}\mathbf{A} = \mathbf{I}$ y $\mathbf{A}\mathbf{X} = \mathbf{I}$,
entonces, por asociatividad,

<!--en:5f4903b1-->
¿Cuándo existe una inversa en general? Para una matriz cuadrada, la respuesta
solo requiere el espacio nulo y el teorema de rango-nulidad, y el resto de este capítulo
se apoya en este resultado más que en ningún otro de esta sección.

<!--en:4dbfadfc-->
**Proposición (matrices invertibles).** *Para una matriz $\mathbf{A}$ de $n \times n$,
las siguientes afirmaciones son equivalentes:*
(i) *$\mathbf{A}$ es invertible;*
(ii) *las columnas de $\mathbf{A}$ son linealmente independientes;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

<!--en:080621ee-->
**Demostración.** Las afirmaciones (ii) y (iii) son equivalentes por el hecho 2 de
la :numref:`subsec_mdl-column-null-space`, y (iii) y (iv) son equivalentes por
el teorema de rango-nulidad. Si $\mathbf{A}$ es invertible y $\mathbf{A}\mathbf{x} =
\mathbf{0}$, al multiplicar por la izquierda por $\mathbf{A}^{-1}$ obtenemos
$\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, por lo que (i)
implica (iii).

<!--en:57fd92da-->
El recíproco requiere más trabajo porque debemos construir efectivamente la inversa.
Por (iv), el espacio columna es un subespacio de dimensión $n$ en $\mathbb{R}^n$,
que debe coincidir con todo $\mathbb{R}^n$: añadir cualquier vector exterior a una
base de $\operatorname{col}\mathbf{A}$ produciría $n + 1$ vectores linealmente
independientes en $\mathbb{R}^n$, lo cual es imposible. Así se alcanza todo vector
de llegada en $\mathbb{R}^n$. Por (iii) y el hecho 3, ningún par de entradas distintas va
a la misma salida. Podemos definir entonces la columna $j$ de una matriz
$\mathbf{X}$ como la única solución de $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$. Por construcción, $\mathbf{A}\mathbf{X} = \mathbf{I}$. Para ver
que $\mathbf{X}$ también funciona por la izquierda, tomemos cualquier $\mathbf{x} \in
\mathbb{R}^n$: como
$\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ y dos entradas distintas
no pueden coincidir, necesariamente $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$.
Por tanto, también $\mathbf{X}\mathbf{A} = \mathbf{I}$, y $\mathbf{X} =
\mathbf{A}^{-1}$. $\blacksquare$

<!--en:1a3131cd-->
Esto resuelve de inmediato la afirmación que quedó pendiente en
la :numref:`subsec_mdl-orthogonal-matrices`. Para una matriz ortogonal cuadrada
$\mathbf{Q}$ (que cumple $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$), si
$\mathbf{Q}\mathbf{c} = \mathbf{0}$, entonces
$\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$, luego
$\ker\mathbf{Q} = \{\mathbf{0}\}$. Por la proposición, $\mathbf{Q}$ es
invertible, su inversa por la izquierda $\mathbf{Q}^\top$ debe coincidir con $\mathbf{Q}^{-1}$,
y por consiguiente $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

<!--en:80f54214-->
Una matriz cuadrada que no tiene inversa se denomina *singular*; $\mathbf{B}$ es nuestro
ejemplo habitual. Las matrices rectangulares nunca tienen una inversa bilateral.
El rango de una matriz de $m \times n$ es como máximo $\min(m, n)$. Cuando $m > n$, el
espacio columna tiene dimensión a lo sumo $n < m$, por lo que la aplicación no es *sobreyectiva*: algunos
vectores de $\mathbb{R}^m$ nunca pueden alcanzarse. Cuando $n > m$, el teorema de rango-nulidad
impone un espacio nulo de dimensión al menos $n - m > 0$, por lo que la aplicación no es
*inyectiva*: entradas distintas coinciden. Invertir una aplicación exige ambas
propiedades, y la belleza de la proposición anterior es que, para una matriz
cuadrada, cualquiera de ellas garantiza la otra.

<!--en:80ba2e75-->
### Resolución de sistemas lineales en la práctica

<!--en:93ac79a0-->
La matriz inversa es una herramienta indispensable en álgebra y demostraciones, pero en
el cálculo numérico casi nunca la construimos de forma explícita. Cuando necesite
resolver $\mathbf{A}\mathbf{x} = \mathbf{b}$, use `np.linalg.solve(A, b)` en lugar
de `np.linalg.inv(A) @ b`.

<!--en:afc834f5-->
Dos razones principales lo justifican: velocidad y exactitud. En primer lugar, `solve` factoriza
$\mathbf{A}$ una sola vez en matrices triangulares (una *factorización LU*, con un costo de
aproximadamente $n^3/3$ operaciones de multiplicación y suma) y resuelve dos sistemas triangulares rápidos. Formar
$\mathbf{A}^{-1}$ explícitamente cuesta alrededor de $n^3$ operaciones de multiplicación y suma, el triple
de trabajo, incluso antes de multiplicar por $\mathbf{b}$. En segundo lugar, `solve` es
*estable hacia atrás* (en inglés, backward stable): la solución calculada es la solución exacta de un sistema ligeramente
perturbado cuyos elementos difieren de $\mathbf{A}$ y $\mathbf{b}$ solo
en la escala del redondeo de punto flotante. En consecuencia, su residuo
$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ se mantiene del orden de la precisión de
máquina multiplicada por $\|\mathbf{A}\|\,\|\mathbf{x}\|$ (con la norma espectral de
la :numref:`subsec_lin-algebra-norms`). Calcular `inv(A) @ b` no ofrece esa
garantía; su residuo puede ser mayor hasta por un factor igual al *número de condición*
$\kappa(\mathbf{A})$, que mide cuán cerca está $\mathbf{A}$ de ser
singular (:numref:`subsec_mdl-condition-number`).

<!--en:e22b1ab1-->
La cercanía de una matriz a la singularidad es una propiedad del problema en sí,
no del algoritmo. En precisión doble (unos dieciséis dígitos decimales),
ambos métodos pueden perder hasta aproximadamente $\log_{10}\kappa(\mathbf{A})$ dígitos de
exactitud en la solución $\mathbf{x}$. Se trata de una cota en el peor caso y no
de una predicción exacta para un término independiente concreto, así que veamos cuánto se acerca
a ella un ejemplo célebre. La *matriz de Hilbert*, con elementos
$h_{ij} = 1/(i + j - 1)$, es un caso clásico de matriz casi singular.
Tomamos $\mathbf{x}_{\textrm{true}} = \mathbf{1}$, formamos
$\mathbf{b} = \mathbf{H}\mathbf{1}$ para la matriz de Hilbert $\mathbf{H}$ de $10 \times 10$,
e intentamos recuperar $\mathbf{x}$ por ambas vías.

<!--en:38fe2c05-->
El número de condición es $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$,
lo que advierte de que pueden perderse hasta trece dígitos. Como era de esperar, `solve` mantiene
su residuo cerca de la precisión de máquina, mientras que `inv` sufre un residuo aproximadamente
once órdenes de magnitud mayor, en consonancia con el factor $\kappa$.
Sin embargo, un residuo diminuto no garantiza una solución
exacta. Ambas vías pierden doce o más de los dieciséis dígitos y se acercan a
la cota del peor caso, pero `inv` sigue siendo peor en más de un orden de
magnitud.

<!--en:54f467c6-->
Las matrices dispersas añaden una tercera razón decisiva para no invertir nunca. Una matriz
de un millón por un millón con solo cinco millones de elementos no nulos cabe cómodamente en memoria,
mientras que su inversa suele ser completamente densa y exige alrededor de $10^{12}$
elementos.

<!--en:9bb07281-->
## El determinante

<!--en:5ebbc395-->
### Área de un paralelogramo

<!--en:f15aecbb-->
¿Por qué factor escala las áreas una matriz? Volvamos a la
:numref:`fig_mdl-la-linear-map`: nuestra matriz de ejemplo $\mathbf{A}$ lleva el
cuadrado unitario (de lados $\mathbf{e}_1$ y $\mathbf{e}_2$, y área $1$) al
paralelogramo de lados $\mathbf{a}_1 = (1, -1)$ y $\mathbf{a}_2 = (2, 3)$, con
vértices $(0, 0)$, $(1, -1)$, $(3, 2)$ y $(2, 3)$. Ese paralelogramo encaja
exactamente dentro del cuadro delimitador (en inglés, bounding box)
$[0, 3] \times [-1, 3]$, de área $12$. La parte sobrante del rectángulo consta
de cuatro triángulos rectángulos de catetos $1$ y $1$, $2$ y $3$, $1$ y $1$, y
$2$ y $3$, cuyas áreas suman $\tfrac12 + 3 + \tfrac12 + 3 = 7$. Al restarlas
queda un área de $12 - 7 = 5$ (:numref:`fig_mdl-la-parallelogram-area`,
panel (a)). Así, la matriz $\mathbf{A}$ multiplica el área del cuadrado
unitario por $5$.

<!--en:129271ae-->
![La imagen del cuadrado unitario bajo $\mathbf{A}$ tiene área $5$. (a) Método del cuadro delimitador: el rectángulo $[0, 3] \times [-1, 3]$ de área $12$ menos cuatro triángulos rectángulos de área total $7$. (b) Base por altura: la base $\mathbf{a}_1 = (1, -1)$ tiene longitud $\sqrt{2}$, la normal unitaria $\mathbf{n} = (1, 1)/\sqrt{2}$ es perpendicular a ella, y la altura de $\mathbf{a}_2 = (2, 3)$ sobre la recta base es $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$.](../img/mdl-la-parallelogram-area.svg)

<!--en:c6b28fb4-->
Recortar triángulos funciona para un dibujo concreto, pero cada nueva
disposición de los vértices exigiría un diagrama distinto. La fórmula de base
por altura resuelve todos los casos de una sola vez. Consideremos un
paralelogramo de lados $\mathbf{u} = (p, r)$ y $\mathbf{w} = (q, s)$, las dos
columnas de una matriz general de $2 \times 2$. Su base tiene longitud
$\|\mathbf{u}\|$. Al rotar $\mathbf{u}$ un ángulo de $90^\circ$ en sentido
antihorario obtenemos $\mathbf{R}_{90}\mathbf{u} = (-r, p)$, por lo que

<!--en:a641a54d-->
es un vector unitario perpendicular a la base. Por la
:numref:`sec_mdl-geometry-linear-algebraic-ops`, la componente con signo de
$\mathbf{w}$ a lo largo de un vector unitario $\mathbf{n}$ es el producto
escalar $\mathbf{w}\cdot\mathbf{n}$. Geométricamente, se trata de la altura del
paralelogramo sobre su base, provista de signo: positiva cuando $\mathbf{w}$ se
encuentra en el lado antihorario respecto a $\mathbf{u}$, y negativa cuando se
encuentra en el lado horario. Al multiplicar la base por la altura con signo
obtenemos

<!--en:1922899e-->
Por suerte, las longitudes $\|\mathbf{u}\|$ se cancelan y dejan un polinomio
limpio en los cuatro elementos de la matriz, sin necesidad de separar casos por
signo. Para nuestra matriz de ejemplo, $\|\mathbf{u}\| = \sqrt{2}$,
$\mathbf{n} = (1, 1)/\sqrt{2}$ y $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, lo
que da un área con signo de $5$ (panel (b)), positiva porque $\mathbf{a}_2$
queda en sentido antihorario respecto a $\mathbf{a}_1$.

<!--en:de3a2cca-->
Definimos el *determinante* de una matriz de $2 \times 2$ como esta área con
signo de la imagen del cuadrado unitario:

<!--en:0d456609-->
Su magnitud $|\det\mathbf{A}|$ es el factor por el que la transformación escala
el área, y su signo indica si las imágenes de $\mathbf{e}_1$ y $\mathbf{e}_2$
conservan su orientación antihoraria. Para $\mathbf{A}$ obtenemos
$1 \cdot 3 - 2 \cdot (-1) = 5$. Si intercambiamos las dos columnas de
$\mathbf{A}$, resulta $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$,
que genera exactamente el mismo paralelogramo con sus lados en orden inverso, y
su determinante cambia de signo a $-2 - 3 = -5$. Para la matriz singular
$\mathbf{B}$ obtenemos $2 \cdot 2 - 1 \cdot 4 = 0$: el cuadrado unitario se
aplana sobre el segmento de recta que va de $\mathbf{0}$ a $(3, 6)$, cuya área
es cero.

<!--en:848ef966-->
La :numref:`fig_mdl-la-determinant` contrasta los tres casos: un determinante
positivo conserva la orientación, uno negativo la invierte y uno nulo colapsa
el cuadrado.

<!--en:4a9f4d35-->
![El determinante como área con signo para nuestros tres ejemplos de $2 \times 2$. El cuadrado unitario (en línea discontinua) se transforma en la región generada por las columnas. (a) $\mathbf{A}$, con determinante $5$: las columnas conservan el orden antihorario (flecha curva). (b) $\mathbf{A}$ con sus columnas intercambiadas, determinante $-5$: el mismo paralelogramo con orientación invertida. (c) $\mathbf{B}$, determinante $0$: el cuadrado colapsa sobre un segmento de la recta $y = 2x$. El panel (c) está dibujado a la mitad de la escala de (a) y (b).](../img/mdl-la-determinant.svg)

<!--en:17e36f2d-->
La fórmula de base por altura resuelve el caso del plano. Para pasar a $n$
dimensiones necesitamos el volumen con signo de una caja de dimensión $n$.

<!--en:19deaac8-->
### El determinante en general

<!--en:50bf9252-->
¿Cómo definimos el volumen con signo de la caja generada por $n$ columnas en
$\mathbb{R}^n$? En lugar de intentar calcular volúmenes en dimensiones altas
descomponiendo figuras, seguimos un camino más limpio: enunciamos las tres
propiedades geométricas que todo volumen con signo debe cumplir y dejamos que
determinen de manera única la fórmula. Visto como función de las columnas
$\mathbf{a}_1, \ldots, \mathbf{a}_n$ de una matriz de $n \times n$, el
determinante es:

<!--en:01dbaee4-->
1. **Multilineal**: lineal en cada columna por separado cuando las demás se
   mantienen fijas. (Escalar una arista de una caja escala su volumen por el
   mismo factor; expresar una arista como suma divide el volumen en
   consecuencia).

<!--en:e03a4d28-->
2. **Alternante**: igual a cero siempre que dos columnas sean idénticas.
   (Cuando dos aristas coinciden, la caja colapsa en una lámina de dimensión
   menor con volumen nulo).

<!--en:956b805b-->
3. **Normalizado**: $\det \mathbf{I} = 1$. (El cubo unitario tiene volumen $1$).

<!--en:b6e0b864-->
Comprobemos que nuestra fórmula de $2 \times 2$, $ps - qr$, cumple las tres
propiedades: es lineal en $(p, r)$ y en $(q, s)$, se anula siempre que
$(p, r) = (q, s)$ y vale $1$ en $\mathbf{I}$. De estos tres axiomas por sí
solos se siguen de inmediato dos consecuencias poderosas: una regla para
intercambiar columnas y una fórmula explícita que demuestra que existe a lo
sumo una función que los satisface todos.

<!--en:e81896dc-->
Primero, **intercambiar dos columnas cualesquiera cambia el signo del
determinante**. Para verlo, coloquemos $\mathbf{u} + \mathbf{w}$ en dos
posiciones de columna y desarrollemos por multilinealidad:

<!--en:fb1d0fad-->
El lado izquierdo, el primer término y el último tienen dos columnas idénticas,
por lo que se anulan por la propiedad alternante. Queda entonces

<!--en:1985a9c6-->
Intercambiar dos aristas de la caja invierte su orientación, tal como vimos en
el panel (b) de la :numref:`fig_mdl-la-determinant`.

<!--en:d0745cfc-->
Segundo, las tres propiedades determinan por completo una fórmula. Expresemos
cada columna en la base canónica como
$\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$ y apliquemos la multilinealidad
columna por columna. Esto convierte $\det\mathbf{A}$ en una gran suma de
términos
$a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, uno por cada elección de un índice de fila $i_j$ en cada
columna $j$. Siempre que dos índices de fila elegidos coincidan, el término se
anula por la propiedad alternante. Cuando los $n$ índices de fila son
distintos, la lista $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ es una
reordenación de las columnas de $\mathbf{I}$, de modo que sucesivos
intercambios de columnas reducen
$\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ a $\pm 1$.

<!--en:5410d3d0-->
En el caso de $2 \times 2$, con columnas $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ y $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$, el
desarrollo tiene cuatro términos. Los dos que repiten un vector de base se
anulan y dejan

<!--en:6c7fa41c-->
con lo que recuperamos el área con signo deducida a mano. En general,
$\det\mathbf{A}$ es una suma con signo sobre todas las formas de elegir un
elemento de cada fila y cada columna. Si denotamos por $\sigma(j)$ la fila
elegida en la columna $j$, obtenemos la *fórmula de permutaciones*:

<!--en:b9681263-->
donde $\sigma$ recorre todas las $n!$ permutaciones de $\{1, \ldots, n\}$, y
$\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ vale $+1$ si $\sigma$ requiere un número par de
intercambios y $-1$ si requiere un número impar. Como toda función que cumple
los tres axiomas debe coincidir con esta fórmula, existe a lo sumo un
determinante.

<!--en:51ea03c0-->
Aquí no demostramos la existencia por completo. El punto sutil es que
$\operatorname{sgn}(\sigma)$ está bien definido (ninguna permutación puede
construirse tanto con un número par como con un número impar de intercambios),
un resultado estándar que tomamos de :cite:`Horn.Johnson.2012`. Con ese hecho
de paridad establecido, la fórmula satisface los tres axiomas: cada término
contiene un elemento de cada columna (lo que da la multilinealidad), para
$\mathbf{I}$ solo sobrevive la permutación identidad (lo que da la
normalización) y la propiedad alternante se deduce del mismo argumento de
paridad (que omitimos).

<!--en:2a8a6a19-->
Observemos que la normalización solo intervino al final de la deducción. Esta
observación nos proporciona una herramienta más fina que usaremos en la
subsección siguiente: si $f$ es *cualquier* función multilineal y alternante de
las columnas, se aplican la misma regla de intercambio y el mismo desarrollo,
de modo que cada factor
$f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ se convierte en
$\operatorname{sgn}(\sigma)\,f(\mathbf{I})$. Por consiguiente,

<!--en:4377af8b-->
En resumen, toda función multilineal alternante de las columnas es un múltiplo
escalar del determinante.

<!--en:17f8019e-->
Para cálculos pequeños a mano, agrupar los términos de la
:eqref:`eq_mdl-det-permutation` según la fila elegida en la columna $1$ produce
el *desarrollo por cofactores*: cada elemento $a_{i1}$ multiplica el
determinante de la submatriz de $(n-1) \times (n-1)$ obtenida al eliminar la
fila $i$ y la columna $1$, ponderado por el signo alternante $(-1)^{i+1}$. Para
la matriz de $3 \times 3$

<!--en:651fa5cf-->
el desarrollo a lo largo de la primera columna da

<!--en:4d867e72-->
Por tanto, $\mathbf{M}$ lleva el cubo unitario de $\mathbb{R}^3$ a una caja de
volumen $8$.

<!--en:438e7575-->
Para una matriz triangular, el determinante se simplifica drásticamente: es el
producto de los elementos de la diagonal. De todas las reglas para calcular
determinantes, esta es la que conviene recordar. Supongamos que $\mathbf{U}$ es
triangular superior, de modo que $u_{ij} = 0$ siempre que $i > j$. En la
fórmula de permutaciones, un término no nulo debe elegir un elemento de cada
columna, todos en filas distintas. En la columna $1$, el único elemento no nulo
está en la fila $1$. En la columna $2$, la fila $1$ ya está ocupada y las filas
$3, \ldots, n$ son cero, lo que nos obliga a elegir la fila $2$. Al continuar
por las columnas, solo sobrevive la permutación diagonal, que requiere cero
intercambios, por lo que

<!--en:bffb2d81-->
Aplicar el mismo argumento en sentido inverso desde la columna $n$ cubre las
matrices triangulares inferiores. Mejor aún, el resultado se extiende a
bloques. Consideremos una matriz *triangular superior por bloques*
$\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$, cuyos bloques diagonales cuadrados
$\mathbf{D}_1$ y $\mathbf{D}_2$ no tienen por qué ser triangulares. Cualquier
término no nulo de la permutación debe elegir sus elementos en las columnas de
$\mathbf{D}_1$ a partir de las filas de $\mathbf{D}_1$, porque todo lo que hay
debajo es cero. Eso agota todas las filas de $\mathbf{D}_1$ y obliga a que las
columnas restantes elijan entre las filas de $\mathbf{D}_2$; el bloque fuera de
la diagonal $*$ nunca contribuye. Cada permutación superviviente se divide en
un par de permutaciones independientes sobre ambos bloques, sus signos se
multiplican y la suma se factoriza con limpieza:

<!--en:3f8d92cb-->
La :numref:`fig_mdl-la-triangular-det` señala los elementos que sobreviven en
cada caso.

<!--en:b0f5f31c-->
![Elementos que intervienen en el determinante. (a) En una matriz triangular superior, los ceros debajo de la diagonal descartan todas las permutaciones salvo la diagonal, de modo que el determinante es el producto de los elementos diagonales. (b) En una matriz triangular superior por bloques, el bloque nulo confina toda permutación superviviente a los bloques diagonales $\mathbf{D}_1$ y $\mathbf{D}_2$. Los elementos marcados con $*$ nunca intervienen.](../img/mdl-la-triangular-det.svg)

<!--en:fb686b2e-->
Estas dos reglas son esenciales en el aprendizaje automático moderno, no solo
en los cálculos a mano. Un flujo normalizante (en inglés, normalizing flow)
transforma una variable aleatoria sencilla mediante una red neuronal invertible
y debe evaluar en cada paso el log-determinante de la matriz jacobiana de la
red, ya que un cambio de variables divide la densidad de probabilidad por el
factor local de escalado de volumen (:numref:`subsec_mdl-change-of-variables`).
Por eso los flujos se diseñan para que cada capa tenga una matriz jacobiana
triangular o triangular por bloques: el log-determinante se reduce así a una
suma de $n$ logaritmos escalares y evita las aproximadamente $n^3/3$
operaciones de multiplicación y suma que exige una matriz general.

<!--en:35df33fe-->
Otra simetría útil es que la transposición no altera el determinante:
$\det\mathbf{A}^\top = \det\mathbf{A}$. En la fórmula de permutaciones para
$\mathbf{A}^\top$, cada término es
$\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Al sustituir
$j = \sigma^{-1}(i)$, el producto se reescribe como
$\prod_i a_{\sigma^{-1}(i)\, i}$, que es el término de $\mathbf{A}$
correspondiente a la permutación inversa $\sigma^{-1}$. Como deshacer una
secuencia de intercambios requiere exactamente el mismo número de intercambios,
$\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$. Ambas sumas
contienen por tanto exactamente los mismos términos, lo que significa que toda
afirmación sobre las columnas de un determinante vale también para las filas.

<!--en:d9c2034b-->
Con $n!$ términos, la fórmula de permutaciones es una herramienta estrictamente
teórica y nunca se usa numéricamente más allá de matrices diminutas. Las
bibliotecas calculan los determinantes factorizando la matriz en factores
triangulares (como en `solve`) y multiplicando sus elementos diagonales, con el
ajuste de signo correspondiente a los intercambios de filas, a un costo de
aproximadamente $n^3/3$ operaciones de multiplicación y suma.

<!--en:7bcbc3b1-->
### Multiplicatividad

<!--en:baa6705a-->
Si $\mathbf{B}$ escala las áreas por $\det\mathbf{B}$ y $\mathbf{A}$ las escala
por $\det\mathbf{A}$, entonces aplicar $\mathbf{B}$ seguida de $\mathbf{A}$
debería escalar las áreas por el producto de ambos factores. Comprobemos dos
ejemplos. Para nuestra matriz de ejemplo, $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$, que tiene
$\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. Para la composición de la
:numref:`subsec_mdl-composition`, $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, lo que coincide con
$\det\mathbf{R}_{90} \cdot \det\mathbf{T} = 1 \cdot 1$.

<!--en:b1af69b0-->
Una imagen sencilla de teselación explica por qué esto debe cumplirse en
general. Cubramos cualquier región plana con una cuadrícula fina de cuadrados
diminutos. Como una transformación lineal actúa de manera uniforme en todo el
espacio, lleva cada cuadrado a un paralelogramo cuya área es
$|\det\mathbf{A}|$ veces la del cuadrado original. En consecuencia, una
transformación lineal escala el área de *cualquier* figura por
$|\det\mathbf{A}|$. Aplicar $\mathbf{B}$ a una región de área $V$ produce un
área $|\det\mathbf{B}|\,V$, y aplicar $\mathbf{A}$ a continuación la escala a
$|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$. Como la composición
$\mathbf{A}\mathbf{B}$ es en sí misma una transformación lineal, su factor de
escala debe ser ese producto. Con la caracterización de la
:numref:`subsec_mdl-determinant-general` podemos convertir esa intuición en una
demostración de tres líneas que incluye también los signos.

<!--en:d7840a6a-->
**Proposición (multiplicatividad del determinante).** *Para matrices cuadradas
$\mathbf{A}$ y $\mathbf{B}$ del mismo tamaño,*

<!--en:4f47ae0f-->
**Demostración.** Fijemos $\mathbf{A}$ y consideremos
$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ como función de las columnas de
$\mathbf{B}$. Por la :numref:`subsec_mdl-composition`, la columna $j$ de
$\mathbf{A}\mathbf{B}$ es $\mathbf{A}\mathbf{b}_j$. Como $\mathbf{A}$ es lineal
y $\det$ es multilineal, $D$ es multilineal en las columnas de $\mathbf{B}$. Si
dos columnas de $\mathbf{B}$ coinciden, también coinciden las columnas
correspondientes de $\mathbf{A}\mathbf{B}$, de modo que $D(\mathbf{B}) = 0$ y
$D$ es alternante. Toda función multilineal alternante de las columnas es un
múltiplo escalar del determinante (:numref:`subsec_mdl-determinant-general`),
lo que da

<!--en:1260df23-->
Cuatro consecuencias de la :eqref:`eq_mdl-det-multiplicative` reaparecen una y
otra vez en el resto de este capítulo:

<!--en:7f4c4709-->
1. *Los determinantes conmutan incluso cuando las matrices no lo hacen.* Como
   los determinantes son escalares ordinarios, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$. Para nuestra rotación y nuestro cizallamiento,
   $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$, pero ambos
   productos tienen determinante $1$.

<!--en:9a085680-->
2. *Invariancia por semejanza.* Para cualquier matriz invertible $\mathbf{V}$,
   al aplicar la consecuencia 1 a los factores $\mathbf{V}\mathbf{A}$ y
   $\mathbf{V}^{-1}$ obtenemos $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$. La matriz
   $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ representa la misma transformación
   $\mathbf{A}$ escrita en el sistema de coordenadas cuyos ejes son las
   columnas de $\mathbf{V}^{-1}$, y cambiar de coordenadas no puede alterar el
   factor de escalado de volumen.

<!--en:b785ed27-->
3. *Inversas.* Si $\mathbf{A}$ es invertible, tomar $\mathbf{B} =
   \mathbf{A}^{-1}$ produce $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$. Por tanto, toda matriz invertible cumple
   $\det\mathbf{A} \neq 0$ y $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ (para
   nuestra matriz de ejemplo, $1/5 = 0.2$).

<!--en:e90cc334-->
4. *Matrices ortogonales.* Al combinar la multiplicatividad con
   $\det\mathbf{Q}^\top = \det\mathbf{Q}$ en $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ obtenemos

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   por lo que $\det\mathbf{Q} = \pm 1$. Los movimientos rígidos nunca cambian
   el volumen, y el signo distingue en el plano las rotaciones que conservan la
   orientación ($\det = +1$) de las reflexiones que la invierten ($\det = -1$)
   (:numref:`subsec_mdl-orthogonal-matrices`).

<!--en:12aa97d1-->
### Invertibilidad y determinante

<!--en:d5dc1dea-->
El determinante añade una quinta condición equivalente al teorema de
invertibilidad de la :numref:`subsec_mdl-inverses`, y es la única que se
expresa con un solo número. En dos dimensiones la equivalencia es inmediata: el
área con signo $ps - qr$ se anula si y solo si ambas columnas yacen sobre la
misma recta que pasa por el origen (o una de ellas es $\mathbf{0}$), es decir,
si y solo si las columnas son linealmente dependientes. Lo mismo ocurre en
cualquier dimensión.

<!--en:e980c79b-->
**Proposición (invertibilidad y determinante).** *Una matriz $\mathbf{A}$ de
$n \times n$ es invertible si y solo si $\det\mathbf{A} \neq 0$. De manera
equivalente, $\det\mathbf{A} = 0$ si y solo si las columnas de $\mathbf{A}$ son
linealmente dependientes.*

<!--en:b77b5779-->
**Demostración.** Si $\mathbf{A}$ es invertible, entonces
$\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ por la consecuencia 3 de la
multiplicatividad, por lo que $\det\mathbf{A} \neq 0$. Recíprocamente,
supongamos que $\mathbf{A}$ no es invertible. Por la proposición de la
:numref:`subsec_mdl-inverses`, sus columnas son linealmente dependientes, de
modo que alguna columna es combinación de las demás:
$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. Al desarrollar la columna $j$
por multilinealidad obtenemos
$\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$,
donde $\mathbf{a}_i$ aparece ahora tanto en la posición $i$ como en la
posición $j$. Cada término tiene dos columnas idénticas y se anula por la
propiedad alternante. $\blacksquare$

<!--en:b934f937-->
Para nuestra matriz de ejemplo, $\det\mathbf{A} = 5 \neq 0$ certifica la
invertibilidad; para $\mathbf{B}$, $\det\mathbf{B} = 0$ confirma la
singularidad. Conviene recordar, sin embargo, lo que este teorema *no* promete:
un determinante distinto de cero garantiza que $\mathbf{A}^{-1}$ existe
matemáticamente, no que sea seguro calcularla de forma numérica
(:numref:`subsec_mdl-det-limits`).

<!--en:66d12e21-->
### Matrices por bloques y actualizaciones de bajo rango

<!--en:b05022a0-->
A menudo ya conocemos la inversa de una parte de una matriz: de un bloque, o de
la matriz antes de un pequeño cambio. ¿Podemos reutilizarla? La respuesta surge
de un único paso de eliminación, aplicado sobre bloques en lugar de números.
Dividamos una matriz cuadrada $\mathbf{M}$ en cuatro bloques $\mathbf{M}_{11}$,
$\mathbf{M}_{12}$, $\mathbf{M}_{21}$ y $\mathbf{M}_{22}$, con $\mathbf{M}_{11}$
cuadrado e invertible. Restar a la segunda fila de bloques
$\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ veces la primera anula el bloque inferior
izquierdo, y el mismo paso sobre las columnas anula el bloque superior derecho.
Escrito como producto, resulta

<!--en:bdd5a9e5-->
como se comprueba al multiplicar los tres factores. La matriz $\mathbf{S}$ es
el *complemento de Schur* de $\mathbf{M}_{11}$: es lo que queda de
$\mathbf{M}_{22}$ una vez eliminado el primer bloque. Para nuestra matriz de
ejemplo con bloques de $1 \times 1$,
$\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2 = 5$.

<!--en:8ef1edc6-->
Ambos factores exteriores son triangulares con unos en la diagonal, por lo que
cada uno tiene determinante $1$. La multiplicatividad y la regla por bloques
dan entonces $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$ (en el
ejemplo, $1 \cdot 5$), y $\mathbf{M}$ es invertible si y solo si lo es
$\mathbf{S}$. Un factor exterior se invierte cambiando el signo de su bloque
fuera de la diagonal. Al invertir los tres factores en orden inverso se obtiene

<!--en:a6773a5a-->
El bloque inferior derecho de $\mathbf{M}^{-1}$ es $\mathbf{S}^{-1}$, y el
bloque superior izquierdo es $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$.
Sin embargo, nada nos obliga a empezar por la esquina superior izquierda.
Eliminar primero $\mathbf{M}_{22}$ intercambia los papeles de los bloques, y el
bloque superior izquierdo de $\mathbf{M}^{-1}$ aparece entonces como la inversa
del otro complemento de Schur, $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$. Esa matriz reaparecerá
como la covarianza condicional de una distribución gaussiana en la
:numref:`subsec_mdl-mvn-conditioning`.

<!--en:6a979864-->
Ambas expresiones para el bloque superior izquierdo deben coincidir, y esto
resulta sorprendentemente útil. Supongamos que conocemos $\mathbf{A}^{-1}$ para
una matriz $\mathbf{A}$ de $n \times n$, y que luego $\mathbf{A}$ cambia en una
matriz de rango $k$, que escribimos como $\mathbf{U}\mathbf{W}^\top$ con
$\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$. Elijamos los bloques
$\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$,
$\mathbf{M}_{21} = \mathbf{W}^\top$ y $\mathbf{M}_{22} = \mathbf{I}_k$. Un
complemento de Schur es entonces $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$, y el
otro es la matriz $\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$ de
$k \times k$. Al igualar los dos bloques superiores izquierdos obtenemos la
*identidad de Woodbury*:

<!--en:adcadb91-->
Un cambio de rango $k$ en una matriz modifica su inversa en una matriz de rango
como máximo $k$, y hallar ese cambio solo requiere una inversa de $k \times k$.
Con $\mathbf{A}^{-1}$ ya disponible, la actualización cuesta del orden de
$n^2k$ operaciones de multiplicación y suma en lugar de las $n^3$ de una
inversión desde cero. Cuando $\mathbf{A}$ es diagonal, resolver un sistema con
$\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ cuesta solo del orden de $nk^2$. Las
dos eliminaciones también dan dos expresiones para $\det\mathbf{M}$, de donde
$\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top) = \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$. Para $k = 1$ la inversa interior es
una división, y la identidad se conoce como la *fórmula de Sherman-Morrison*:

<!--en:303f7d9e-->
Esta fórmula explica por qué un ajuste por mínimos cuadrados puede incorporar o
descartar un ejemplo a la vez: cada ejemplo modifica $\mathbf{X}^\top\mathbf{X}$
en un término de rango uno. El ejercicio
:exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` aplica tanto
el determinante como la inversa a un flujo normalizante.

<!--en:0d8038f6-->
### Límites del determinante

<!--en:2e9891f6-->
Saber que $\det\mathbf{A} \neq 0$ nos indica que una matriz se puede invertir,
pero no dice nada sobre cuán *cerca* está de colapsar el espacio ni en qué
direcciones. Dos ejemplos contundentes lo muestran desde extremos opuestos. En
primer lugar, la identidad escalada $0.1\,\mathbf{I}_{400}$ tiene un
comportamiento inmejorable, con inversa $10\,\mathbf{I}_{400}$, pero su
determinante $10^{-400}$ es tan diminuto que sufre subdesbordamiento (en
inglés, underflow) por debajo del menor número positivo de punto flotante en
precisión doble. En segundo lugar, el cizallamiento extremo
$\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ tiene
determinante $1$, pero cambiar su elemento inferior izquierdo en solo $10^{-8}$
lo vuelve singular (:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`).

<!--en:ee7d19fe-->
A continuación calculamos ambos determinantes (con `slogdet` para el primero, a
fin de obtener de forma segura su signo y el logaritmo de su magnitud) junto
con los valores singulares del cizallamiento. Antes de ejecutar la celda, trate
de adivinar qué rango devolverá NumPy para el cizallamiento *sin modificar*.

<!--en:7f5e9e4c-->
Como cabía esperar, `det` aplicado a $0.1\,\mathbf{I}_{400}$ sufre
subdesbordamiento hasta `0.0`, mientras que `slogdet` calcula
$400 \ln 0.1 \approx -921.03$ sin esfuerzo. El cizallamiento sin modificar
tiene determinante $1$ y el cizallamiento perturbado tiene determinante $0$
salvo redondeo, pero `matrix_rank` informa rango $1$ para *ambos*. En
aritmética exacta el cizallamiento sin modificar tiene rango $2$, pero sus dos
valores singulares son aproximadamente $10^8$ y $10^{-8}$. NumPy trata como
cero todo valor singular que quede por debajo del mayor valor singular
multiplicado por el tamaño de la matriz y por la precisión de máquina, aquí
$10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot 10^{-8}$. Aunque los
elementos del cizallamiento se almacenan de forma exacta, la aritmética de
punto flotante con números del orden de $10^8$ introduce errores de redondeo
cercanos a $10^{-8}$, de modo que numéricamente el cizallamiento resulta
indistinguible de una matriz singular.

<!--en:9b1a240e-->
Un solo número no puede captar cómo estira y comprime el espacio una matriz en
distintas direcciones. Para ver esas direcciones necesitamos los valores propios
y los valores singulares. Para nuestra matriz de ejemplo $\mathbf{A}$, los
valores propios son $2 \pm i$, cuyo producto es $5 = \det\mathbf{A}$
(:numref:`sec_mdl-eigendecompositions`), y los valores singulares son
aproximadamente $3.618$ y $1.382$, cuyo producto es $5 = |\det\mathbf{A}|$
(:numref:`sec_mdl-svd-low-rank`). De hecho, para toda matriz cuadrada, el
determinante es el producto de sus valores propios (contados con multiplicidad,
incluidos los pares complejos), y $|\det\mathbf{A}|$ es el producto de sus
valores singulares. Es el *cociente* entre el mayor y el menor valor singular,
y no el determinante, lo que mide cuán cerca está una matriz de colapsar el
espacio; hallar esos factores direccionales será nuestra próxima tarea.

<!--en:30ac03ff-->
## Resumen

<!--en:fe527adf-->
Una matriz es una transformación lineal determinada por completo por sus columnas, que registran adónde van los ejes de coordenadas estándar; la multiplicación de matrices es la composición de transformaciones lineales leída de derecha a izquierda. La notación de Einstein y `einsum` unifican los productos escalares, los productos de matrices, las trazas y las contracciones de tensores de varios ejes, como la atención de los Transformers, bajo una única regla de índices.

<!--en:65a75cea-->
Toda matriz de $m \times n$ define un espacio columna de salidas alcanzables y un espacio nulo de entradas enviadas a cero, vinculados por el teorema de rango-nulidad $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$: una capa de $256 \times 784$ borra necesariamente al menos $528$ dimensiones de entrada. Para una matriz cuadrada, son equivalentes tener columnas independientes, un espacio nulo trivial, rango completo, un determinante distinto de cero y una inversa. El determinante mide el factor con signo por el que una transformación escala el volumen; se multiplica bajo la composición y coincide con el producto de los elementos de la diagonal para cualquier matriz triangular. Un paso de eliminación por bloques produce el complemento de Schur, que proporciona el determinante y la inversa de una matriz por bloques y, mediante la identidad de Woodbury, la inversa de una matriz tras un cambio de bajo rango. Sin embargo, aunque un determinante distinto de cero garantiza la existencia de una inversa, no indica cuán cerca está una matriz de ser singular, una cuestión que conduce directamente a los valores propios y a los valores singulares.

<!--en:2294243a-->
## Ejercicios

<!--en:ef3b01db-->
1. **Transformaciones que conservan los ángulos.** Rotar cada vector de embedding mediante la misma matriz ortogonal deja inalteradas todas las similitudes coseno. En este problema se determinan todas las transformaciones lineales con esa propiedad.
    1. Encuentre la condición sobre las columnas de una matriz cuadrada $\mathbf{A}$ bajo la cual $\mathbf{A}\mathbf{e}_1$ y $\mathbf{A}\mathbf{e}_2$ son ortogonales. Demuestre que $\mathbf{A} = \operatorname{diag}(1, 10)$ la satisface, pero cambia el ángulo entre $(1, 1)$ y $(1, -1)$.
    1. Suponga que una matriz invertible $\mathbf{A}$ conserva el ángulo entre todo par de vectores no nulos. Aplique esto a los pares $\mathbf{e}_i, \mathbf{e}_j$ y $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ con $i \neq j$ para demostrar que $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ para algún $c > 0$, de modo que $\mathbf{A} = c\mathbf{Q}$ con $\mathbf{Q}$ ortogonal. Recíprocamente, demuestre que toda matriz de esta forma conserva todas las similitudes coseno.
    1. Suponga, en cambio, que $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ para todo $\mathbf{x}$. Desarrolle $\|\mathbf{x} + \mathbf{y}\|^2$ y $\|\mathbf{x} - \mathbf{y}\|^2$ para demostrar que $\mathbf{A}$ conserva todo producto escalar, y concluya que $\mathbf{A}$ es ortogonal.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

<!--en:a04e760e-->
1. **Rango de un producto.** Un autocodificador lineal hace pasar una entrada de dimensión $d$ por una capa oculta de anchura $k < d$, $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$, con $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ y $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Sean $\mathbf{A}$ una matriz de $m \times n$ y $\mathbf{B}$ una matriz de $n \times p$. Demuestre que el espacio columna de $\mathbf{A}\mathbf{B}$ está contenido en el espacio columna de $\mathbf{A}$, y que el espacio nulo de $\mathbf{B}$ está contenido en el espacio nulo de $\mathbf{A}\mathbf{B}$. Use el primer resultado, y el teorema de rango-nulidad junto con el segundo, para demostrar que $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$.
    1. Concluya que $\mathbf{W}_2\mathbf{W}_1$ tiene rango como máximo $k$. ¿Cuál es la menor dimensión posible de su espacio nulo? ¿Cuál es la mayor dimensión de un subespacio en el que el autocodificador reconstruye exactamente cada entrada?
    1. Construya una matriz de $2 \times 3$ y una matriz de $3 \times 2$, ambas de rango dos, cuyo producto de $2 \times 2$ tenga rango uno.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

<!--en:7cb82b50-->
1. **Matrices que conmutan con una rotación.** Los productos de matrices no conmutan en general. En este problema se determinan las excepciones para $\mathbf{R}_{90}$.
    1. Encuentre todas las matrices $\mathbf{X}$ de $2 \times 2$ tales que $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$, y demuestre que tienen la forma $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right) = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. Con $\mathbf{R}_{90}^2 = -\mathbf{I}$, demuestre que $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) = (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$, de modo que estas matrices se multiplican como los números complejos $p + qi$.
    1. Para $(p, q) \neq (0, 0)$, demuestre que $p\mathbf{I} + q\mathbf{R}_{90} = \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$ para el ángulo $\phi$ con $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$, es decir, una rotación escalada. Calcule su determinante y concluya que es invertible salvo que $p = q = 0$.
    1. ¿Conmuta la matriz de ejemplo $\mathbf{A}$ con $\mathbf{R}_{90}$? Calcule ambos productos.
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

<!--en:05419465-->
1. **Reflexiones de Householder.** Sea $\mathbf{u}$ un vector unitario en $\mathbb{R}^n$ y sea $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$.
    1. Demuestre que $\mathbf{H}$ es simétrica y ortogonal, que $\mathbf{H}\mathbf{u} = -\mathbf{u}$ y que $\mathbf{H}\mathbf{x} = \mathbf{x}$ para todo $\mathbf{x}$ perpendicular a $\mathbf{u}$, de modo que $\mathbf{H}$ refleja respecto al hiperplano con normal $\mathbf{u}$.
    1. Escriba $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ con $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$ y explique la fórmula mediante la proyección sobre $\mathbf{u}$ de la :numref:`sec_mdl-geometry-linear-algebraic-ops`: ¿qué hace $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ con la componente de $\mathbf{x}$ a lo largo de $\mathbf{u}$?
    1. Demuestre que $\det\mathbf{H} = -1$. Extienda $\mathbf{u}$ a una base ortonormal, formada por las columnas de una matriz ortogonal $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$, calcule $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$ y utilice la multiplicatividad.
    1. Encuentre el vector unitario $\mathbf{u}$ cuya reflexión lleva $(3, 4)$ a $(5, 0)$ (pista: $\mathbf{u}$ es paralelo a $(3, 4) - (5, 0)$), escriba $\mathbf{H}$ y compruebe que $\det\mathbf{H} = -1$. Mediante reflexiones de este tipo, aplicadas columna por columna, las bibliotecas factorizan una matriz en un factor ortogonal y otro triangular.
   :exlabel:`ex_mdl-linear-maps-householder`

<!--en:c1a671fe-->
1. [code] **Determinante y cuasisingularidad.** Una matriz cuadrada es invertible si y solo si su determinante es distinto de cero. ¿En qué medida el tamaño del determinante mide cuán cerca está una matriz de ser singular?
    1. Use la multilinealidad para demostrar que $\det(c\mathbf{A}) = c^n\det\mathbf{A}$ para una matriz $\mathbf{A}$ de $n \times n$ y un escalar $c$, y compruebe la identidad en código para la matriz $\mathbf{M}$ de la :eqref:`eq_mdl-det-3x3` con $c = 2$.
    1. Genere una matriz triangular inferior de $n \times n$ con elementos gaussianos estándar independientes en la diagonal y por debajo de ella, para $n = 20$, $100$ y $1000$. Compare el logaritmo que devuelve `np.linalg.slogdet` con la suma de los logaritmos de los valores absolutos de los elementos diagonales, que la regla triangular hace exacta salvo por el redondeo. ¿A partir de qué $n$ discrepan ambos resultados, y en cuánto lo hacen para $n = 1000$? Calcule `np.linalg.cond` para $n = 20$ y $n = 100$, y explique el fallo. (La rutina no sabe que la matriz es triangular; la factoriza con intercambios de filas, como cualquier otra matriz).
    1. El texto afirma que un cambio de $10^{-8}$ en el elemento inferior izquierdo hace singular a la matriz de cizallamiento $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$. Compruébelo y demuestre que ningún cambio menor de un solo elemento lo logra.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

<!--en:054f5081-->
1. **Determinante de una actualización de rango uno.** ● Un *flujo planar* :cite:`rezende2015variational` transforma $\mathbf{z} \in \mathbb{R}^d$ mediante $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$ para vectores $\mathbf{u}, \mathbf{w}$, un escalar $b$ y una no linealidad escalar $h$. Calcular la densidad de $f(\mathbf{z})$ requiere el determinante de la matriz jacobiana $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$.
    1. Use la multilinealidad y la propiedad alternante para demostrar que $\det(\mathbf{u}\mathbf{w}^\top) = 0$ para matrices de $n \times n$ con $n \ge 2$.
    1. Verifique las dos factorizaciones
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       Use la fórmula de permutaciones (:eqref:`eq_mdl-det-permutation`) para demostrar que una matriz cuya última columna es $\mathbf{e}_{n+1}$ tiene el mismo determinante que su bloque superior izquierdo de $n \times n$. Deduzca $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$ a partir de la :eqref:`eq_mdl-det-multiplicative` y de la regla triangular.
    1. Escriba el logaritmo del valor absoluto del determinante jacobiano de un flujo planar y compare el costo de evaluarlo con el costo de un determinante general de $d \times d$. Para $h = \tanh$, ¿qué valores de $\mathbf{u}\cdot\mathbf{w}$ mantienen invertible la matriz jacobiana en todo $\mathbf{z}$?
    1. Use la fórmula de Sherman-Morrison (:eqref:`eq_mdl-sherman-morrison`) para escribir la inversa de la matriz jacobiana $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$, donde $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$. Compruebe que la fórmula falla exactamente en los mismos valores de $c$ en los que se anula el determinante, y cuente las operaciones de multiplicación y suma necesarias para aplicar la inversa a un vector. La matriz jacobiana inversa no invierte a $f$ en sí: demuestre que recuperar $\mathbf{z}$ a partir de $f(\mathbf{z})$ se reduce a resolver una única ecuación escalar para $\mathbf{w}\cdot\mathbf{z}$.
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

<!--en:55a1533f-->
1. [code] **Sumación de Einstein para la atención.** Suponga que los tensores de consultas, claves y valores tienen formas $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ y $(n_b, n_h, n_k, d_h)$.
    1. Escriba las cadenas de `einsum` para las puntuaciones $s_{bhit} = \sum_j q_{bhij}k_{bhtj}$ y para la suma ponderada de valores $o_{bhij} = \sum_t p_{bhit}\,v_{bhtj}$, donde $p_{bhit}$ son los pesos de atención, y compruébelas frente a `@` con `swapaxes`.
    1. Cuente las operaciones de multiplicación y suma de cada contracción como un producto de los tamaños. Compárelas con las operaciones de multiplicación y suma de aplicar una transformación lineal de $d_h \times d_h$ a cada consulta y encuentre el número de claves $n_k$ a partir del cual las puntuaciones cuestan más.
    1. Escriba $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$, $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ y $\sum_{ij} a_{ij}^2$ como un `einsum` cada una para una matriz aleatoria de $3 \times 5$, y compruebe que coinciden. ¿Cuál de las dos igualdades es un caso particular de la :eqref:`eq_mdl-trace-cyclic` y por qué se cumple la otra?
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

<!--en:883f609c-->
[Discusiones](https://d2l.discourse.group/t/36855)

<!--en:3a462572-->
Las matrices como transformaciones lineales<br>**geometría de columnas · composición y einsum · rango-nulidad · invertibilidad · determinantes y escalado de volumen**

<!--en:2ccd0091-->
::: {.slide title="¿Cuándo destruye información una capa lineal?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:a4515305-->
- **De filas a columnas:** Leer $\mathbf{A}\mathbf{x}$ por filas muestra $m$ pruebas de hiperplano; leerlo por columnas muestra adónde van los ejes de coordenadas de entrada.

<!--en:7dd06f83-->
- **Cuellos de botella dimensionales:** Una capa de $256 \times 784$ para Fashion-MNIST produce menos números de los que recibe y colapsa al menos $784 - 256 = 528$ direcciones a cero.

<!--en:f88f65a6-->
- **Invertible frente a singular:** La matriz de ejemplo $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ es reversible, mientras que $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ funde $(1, 1)$ y $(0, 3)$ en $(3, 6)$.

<!--en:7a50eed7-->
::: {.slide title="Las columnas son las imágenes de los ejes de coordenadas"}

<!--en:7378b465-->
[Geometría de columnas]{.kicker}

<!--en:c95d81c5-->
- **Acción sobre vectores de base:** Al escribir $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$, se ve que $\mathbf{A}\mathbf{x}$ es una combinación ponderada de las columnas de $\mathbf{A}$:
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$

<!--en:5c606fcd-->
- **Matriz de ejemplo $\mathbf{A}$:** La columna 1 es $\mathbf{A}\mathbf{e}_1 = (1, -1)$ y la columna 2 es $\mathbf{A}\mathbf{e}_2 = (2, 3)$, por lo que $\mathbf{v} = (2, -1)$ pasa a $2(1, -1) - (2, 3) = (0, -5)$.

<!--en:f7483625-->
- **Conservación de la cuadrícula:** Como $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$, las rectas siguen siendo rectas, el origen permanece fijo ($\mathbf{A}\mathbf{0} = \mathbf{0}$) y el cuadrado unitario se transforma en un paralelogramo.

<!--en:6856f3c0-->
::: {.slide title="Seis acciones geométricas sobre el cuadrado unitario"}

<!--en:0dc7da6f-->
[Galería de transformaciones lineales]{.kicker}

<!--en:0e50d297-->
- **Rango completo frente a rango deficiente:** El escalado, la rotación $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$, el cizallamiento $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ y la reflexión transforman el cuadrado unitario en un paralelogramo 2D, mientras que la proyección (e) y las columnas dependientes (f) aplastan todo el plano sobre una recta 1D.

<!--en:cde0f5df-->
- **Capas afines ($\mathbf{W}\mathbf{x} + \mathbf{b}$):** Una traslación por un sesgo no nulo desplaza el origen ($\mathbf{0} \mapsto \mathbf{b}$), de modo que una capa afín es una transformación lineal seguida de un desplazamiento.

<!--en:92d5d6a9-->
::: {.slide title="La multiplicación de matrices es composición de transformaciones"}

<!--en:bfe139b3-->
[Composición]{.kicker}

<!--en:997c5c2b-->
- **Composición de derecha a izquierda:** Aplicar primero $\mathbf{B}$ y después $\mathbf{A}$ a $\mathbf{v}$ equivale a aplicar el producto $\mathbf{A}\mathbf{B}$, cuya $j$-ésima columna es $\mathbf{A}\mathbf{b}_j$:
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$

<!--en:1c505a47-->
- **El orden importa ($\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$):** Cizallar y luego rotar envía $\mathbf{e}_1 \mapsto (0, 1)$, mientras que rotar y luego cizallar envía $\mathbf{e}_1 \mapsto (1, 1)$.

<!--en:3dc4cd27-->
- **Asociatividad:** $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ se cumple automáticamente porque la composición de funciones es asociativa.

<!--en:de1a609b-->
::: {.slide title="Las matrices ortogonales conservan longitudes y ángulos"}

<!--en:06b2e4b5-->
[Movimientos rígidos]{.kicker}

<!--en:a4cbebd2-->
- **Columnas ortonormales ($\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$):** Una matriz cuadrada $\mathbf{Q}$ conserva los productos escalares $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$, las longitudes y los ángulos.

<!--en:a02cd1ee-->
- **Inversa bilateral ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$):** En $\mathbb{R}^2$, solo las rotaciones $\mathbf{R}_\phi$ y las reflexiones son ortogonales.

<!--en:d8d9bdc3-->
- **Las longitudes iguales son esenciales:** $\operatorname{diag}(1, 10)$ tiene columnas perpendiculares, pero deforma $90^\circ$ en $169^\circ$.

<!--en:ce3a1bc9-->
::: {.slide title="La sumación de Einstein unifica las contracciones de tensores"}

<!--en:a85bae55-->
[Notación de índices]{.kicker}

<!--en:c58ab825-->
- **Una regla para cada producto:** Multiplicar los elementos y sumar sobre los índices omitidos después de `->`.

<!--en:ceabed54-->
- **Invariancia cíclica de la traza:** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$, por lo que $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$.

<!--en:303d5503-->
::: {.slide title="Contracciones de atención multicabeza con einsum"}

<!--en:1a9930ea-->
[Notación de índices en la práctica]{.kicker}

<!--en:5bfc4938-->
- **Ejes conservados frente a ejes sumados:** `'bhij,bhtj->bhit'` conserva el lote $b$, la cabeza $h$, la consulta $i$ y la clave $t$, y suma sobre la anchura de características $j$.

<!--en:a865184c-->
- **Trampa del orden de contracción:** Evaluar $\mathbf{A}(\mathbf{B}\mathbf{v})$ requiere $2n^2$ operaciones frente a $n^3$ para $(\mathbf{A}\mathbf{B})\mathbf{v}$.

<!--en:9fa0b371-->
::: {.slide title="Espacio columna y espacio nulo de una matriz"}

<!--en:43a8f470-->
[Subespacios fundamentales]{.kicker}

<!--en:5dac562f-->
- **Espacio columna ($\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$):** El espacio generado por las columnas de $\mathbf{A}$, que es el conjunto exacto de salidas alcanzables $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$.

<!--en:fffa38c6-->
- **Espacio nulo / núcleo ($\ker\mathbf{A} \subseteq \mathbb{R}^n$):** El subespacio de entradas colapsadas a cero, $\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$, formado por todos los vectores ortogonales a cada fila de $\mathbf{A}$.

<!--en:9562901d-->
- **Ejemplo singular $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$:** Como $\mathbf{b}_1 = 2\mathbf{b}_2$, $\operatorname{col}\mathbf{B}$ es la recta $y = 2x$ y $\ker\mathbf{B}$ es la recta que pasa por $(1, -2)$: las entradas $(1, 1)$ y $(0, 3)$ difieren en $(1, -2)$ y coinciden en $(3, 6)$.

<!--en:4f686ff0-->
::: {.slide title="Teorema de rango-nulidad: conservación de la dimensión"}

<!--en:dcd9166e-->
[Rango y dimensión]{.kicker}

<!--en:510fc8af-->
- **Conservación de la dimensión:** Para toda $\mathbf{A} \in \mathbb{R}^{m \times n}$, $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$.

<!--en:0daece81-->
- **Demostración por extensión de base:** Extender una base $\mathbf{w}_1, \ldots, \mathbf{w}_k$ de $\ker\mathbf{A}$ con $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ produce imágenes independientes $\mathbf{A}\mathbf{u}_i$ que generan $\operatorname{col}\mathbf{A}$.

<!--en:0fe5068b-->
- **Capas de cuello de botella:** Una capa de $256 \times 784$ tiene $\operatorname{rank}\mathbf{A} \le 256$, lo que obliga a que $\dim\ker\mathbf{A} \ge 528$.

<!--en:feed87e7-->
::: {.slide title="Rango por filas igual al de columnas y cuello de botella"}

<!--en:68730bc0-->
[Rango y cuellos de botella]{.kicker}

<!--en:666c3ae6-->
- **Factorización de rango $r$ ($\mathbf{A} = \mathbf{G}\mathbf{H}$):** $\mathbf{G} \in \mathbb{R}^{m \times r}$ contiene una base del espacio columna y $\mathbf{H} \in \mathbb{R}^{r \times n}$ contiene los coeficientes de una base del espacio fila, lo que demuestra que el rango por filas es igual al rango por columnas.

<!--en:da617ab1-->
- **Almacenamiento de bajo rango:** $\mathbf{G}\mathbf{H}$ almacena $r(m+n)$ números en lugar de $mn$.

<!--en:a677fb01-->
::: {.slide title="Inversas matriciales y fórmula explícita de 2×2"}

<!--en:f61c5022-->
[Invertibilidad]{.kicker}

<!--en:2a2425ac-->
- **Inversa bilateral ($\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$):** Recupera de forma única cada entrada mediante $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$.

<!--en:3803a2fc-->
- **Regla explícita de $2 \times 2$:** Cuando $ps - qr \neq 0$, $\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$.

<!--en:2273acbd-->
- **Matriz de ejemplo $\mathbf{A}$:** $ps - qr = 5$ da $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$, que lleva $(0, -5) \mapsto (2, -1)$.

<!--en:c0c943b4-->
::: {.slide title="Teorema de la matriz invertible para aplicaciones cuadradas"}

<!--en:f61c5022-2-->
[Invertibilidad]{.kicker}

<!--en:67096cfd-->
Para una matriz cuadrada $\mathbf{A}$ de $n \times n$, ser inyectiva y ser sobreyectiva sobre $\mathbb{R}^n$ son equivalentes, lo que enlaza las condiciones sobre subespacios:

<!--en:41657c37-->
**Proposición (matrices invertibles).** Para una matriz $\mathbf{A}$ de $n \times n$, son equivalentes:
(i) $\mathbf{A}$ es invertible; (ii) las columnas de $\mathbf{A}$ son linealmente independientes; (iii) $\ker\mathbf{A} = \{\mathbf{0}\}$; (iv) $\operatorname{rank}\mathbf{A} = n$.

<!--en:b4af9dcc-->
- **Construcción de $\mathbf{A}^{-1}$ columna a columna:** Cuando $\operatorname{rank}\mathbf{A} = n$, se cumple $\operatorname{col}\mathbf{A} = \mathbb{R}^n$ y $\ker\mathbf{A} = \{\mathbf{0}\}$, de modo que $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ tiene solución única $\mathbf{x}_j$ para cada eje; al formar $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ resulta $\mathbf{A}\mathbf{X} = \mathbf{I}$ y $\mathbf{X}\mathbf{A} = \mathbf{I}$.

<!--en:75e16ae6-->
- **Por qué las matrices rectangulares carecen de inversa bilateral:** Si $m > n$ (alta), $\operatorname{rank}\mathbf{A} \le n < m$ y la aplicación nunca es sobreyectiva; si $n > m$ (ancha), $\dim\ker\mathbf{A} \ge n - m > 0$ y entradas distintas siempre coinciden.

<!--en:f6ba87ed-->
::: {.slide title="Regla numérica: resolver sistemas lineales, no invertir"}

<!--en:23e7d6f0-->
[Álgebra lineal numérica]{.kicker}

<!--en:6014bc63-->
- **Velocidad y estabilidad hacia atrás:** `np.linalg.solve(A, b)` factoriza $\mathbf{A}$ mediante LU en $\sim n^3/3$ operaciones y garantiza un residuo del orden de la precisión de máquina $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$, mientras que `np.linalg.inv(A) @ b` cuesta $\sim n^3$ operaciones y amplifica el residuo hasta por $\kappa(\mathbf{A})$:

<!--en:bf2bbb4a-->
**Condicionamiento frente a estabilidad:** En la matriz de Hilbert de $10 \times 10$ mal condicionada ($\kappa \approx 1.6 \times 10^{13}$), `solve` logra un residuo de $10^{-16}$ mientras que `inv` deja un residuo de $10^{-5}$; además, en matrices dispersas, `inv` destruye la dispersidad al llenar la memoria de elementos densos.

<!--en:ba3adce1-->
::: {.slide title="El determinante 2×2 como área con signo de un paralelogramo"}

<!--en:a2f35155-->
[El determinante]{.kicker}

<!--en:f86ef4d2-->
- **Base por altura con signo:** Para las columnas $\mathbf{u} = (p, r)$ y $\mathbf{w} = (q, s)$, rotar $\mathbf{u}$ un ángulo de $+90^\circ$ da la normal unitaria $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$.

<!--en:4928f5e1-->
- **Cancelación de longitudes:** Proyectar $\mathbf{w}$ sobre $\mathbf{n}$ da la altura con signo, por lo que el área es:
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$

<!--en:1410ea70-->
- **Matriz de ejemplo ($\det\mathbf{A} = 5$):** El cuadro delimitador de área $12$ menos los triángulos rectángulos exteriores de área $7$ da $5$, igual que $1(3) - 2(-1) = 5$.

<!--en:d63303c8-->
::: {.slide title="Signo de la orientación y colapso del volumen"}

<!--en:fd5c72fe-->
[Regímenes geométricos]{.kicker}

<!--en:5e7fd4a8-->
- **Tres regímenes geométricos:** $|\det\mathbf{A}|$ es el factor de escala del área: $\det > 0$ conserva la orientación antihoraria (a), $\det < 0$ invierte la orientación al intercambiar columnas (b) y $\det = 0$ colapsa el cuadrado en un segmento de área nula (c).

<!--en:fd5eae36-->
::: {.slide title="Tres axiomas definen el determinante en dimensión n"}

<!--en:ca855df1-->
[Determinante general]{.kicker}

<!--en:db49ba99-->
- **1. Multilineal en cada columna:** Escalar o sumar en la columna $j$ escala o suma el volumen con signo.

<!--en:8598049d-->
- **2. Alternante ($\det = 0$ con columnas iguales):** Las columnas coincidentes aplanan la caja; intercambiar dos columnas invierte el signo.

<!--en:b22da505-->
- **3. Normalizado ($\det\mathbf{I} = 1$):** Determina de forma única la suma sobre $n!$ permutaciones $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$.

<!--en:da3abd08-->
::: {.slide title="Matrices triangulares, reglas por bloques y cofactores"}

<!--en:7b3213d5-->
[Cálculo de determinantes]{.kicker}

<!--en:21a305e5-->
- **Atajo triangular:** Solo $\sigma(j) = j$ evita ceros, así que $\det\mathbf{U} = \prod_i u_{ii}$ y $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$.

<!--en:41328772-->
- **Simetría de la transpuesta:** $\det\mathbf{A}^\top = \det\mathbf{A}$.

<!--en:70de0145-->
- **Flujos normalizantes:** Las matrices jacobianas triangulares reducen $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ a una suma de orden $O(d)$ en lugar de $O(d^3)$.

<!--en:3f46eb86-->
::: {.slide title="Multiplicatividad: cambio de escala del volumen al componer"}

<!--en:17bc2979-->
[Multiplicatividad]{.kicker}

<!--en:b86c4527-->
- **Multiplicatividad ($\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$):** $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ es multilineal y alternante en las columnas de $\mathbf{B}$, por lo que $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$.

<!--en:453372a8-->
- **Corolarios clave:** Conmutatividad escalar $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$, invariancia por semejanza $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$, $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ y $\det\mathbf{Q} = \pm 1$.

<!--en:c27bee65-->
::: {.slide title="Criterio de invertibilidad: det A ≠ 0"}

<!--en:49dee9dc-->
[Invertibilidad y volumen]{.kicker}

<!--en:2639c398-->
**Proposición (invertibilidad mediante el determinante).** Una matriz $\mathbf{A}$ de $n \times n$ es invertible si y solo si $\det\mathbf{A} \neq 0$. De manera equivalente, $\det\mathbf{A} = 0$ si y solo si las columnas de $\mathbf{A}$ son linealmente dependientes.

<!--en:70050730-->
- **Demostración (en ambos sentidos):**
  - Si $\mathbf{A}$ es invertible, $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$, lo que hace imposible $\det\mathbf{A} = 0$.
  - Si $\mathbf{A}$ no es invertible, alguna columna es combinación lineal de las demás, $\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$; al desarrollar la columna $j$ por multilinealidad resulta una suma de determinantes con dos columnas idénticas $\mathbf{a}_i$, por lo que todos se anulan.

<!--en:74baa303-->
- **Cinco equivalencias unificadas para matrices de $n \times n$:** Invertible $\iff$ columnas independientes $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$.

<!--en:3db4b4b5-->
::: {.slide title="Por qué el tamaño del determinante no mide el condicionamiento"}

<!--en:a6dc8563-->
[Trampas numéricas]{.kicker}

<!--en:4503e8cf-->
- **Dos modos de fallo opuestos:** Un determinante diminuto no implica una matriz casi singular, y $\det = 1$ no implica una matriz bien condicionada:

<!--en:53e7fd3c-->
- **Subdesbordamiento frente a mal condicionamiento:** $0.1\,\mathbf{I}_{400}$ está perfectamente condicionada ($\kappa = 1$, inversa $10\,\mathbf{I}_{400}$), pero `det` sufre subdesbordamiento hasta `0.0` ($10^{-400}$, lo que exige `slogdet`), mientras que el cizallamiento extremo $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ tiene $\det = 1$ pero valores singulares $10^8$ y $10^{-8}$, a solo $10^{-8}$ de la singularidad.

<!--en:281d13cb-->
::: {.slide title="Anticipo: valores propios frente a valores singulares"}

<!--en:84a4f31e-->
[Mirada hacia adelante]{.kicker}

<!--en:bd5b86d1-->
- **Por qué un solo escalar no basta:** El determinante multiplica los estiramientos direccionales de las $n$ dimensiones en un único producto y oculta si una matriz estira todos los ejes por igual o aplasta uno mientras amplifica otro.

<!--en:6919740e-->
- **Matriz de ejemplo $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:**
  - Sus valores propios son $\lambda_{1,2} = 2 \pm i$, cuyo producto es $(2+i)(2-i) = 5 = \det\mathbf{A}$ (§{sec_mdl-eigendecompositions}).
  - Sus valores singulares son $\sigma_1 \approx 3.618$ y $\sigma_2 \approx 1.382$, cuyo producto es $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$ (§{sec_mdl-svd-low-rank}).

<!--en:d5ad3b48-->
- **Verdadera cercanía a la singularidad:** El cociente $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$, y no $\det\mathbf{A}$, mide cuán cerca está una matriz de colapsar el espacio.

<!--en:bb2516b3-->
::: {.slide title="Repaso de conceptos: transformaciones lineales, rango y determinantes"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:104562fe-->
1. **Comprobación de conmutatividad:** ¿Conmutan $\mathbf{D} = \operatorname{diag}(2, 1)$ y la rotación de $90^\circ$, $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$? Probar ambos productos sobre $\mathbf{e}_1 = (1, 0)$.

<!--en:1dff751f-->
2. **Rango y nulidad en acción:** Para $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$, ¿cuáles son su espacio columna, un vector de base de su espacio nulo, su rango y su determinante?

<!--en:099cff9e-->
3. **Cuello de botella de un autocodificador:** Un autocodificador lineal $\mathbf{W}_2\mathbf{W}_1$ aplica $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$. ¿Cuál es la dimensión mínima posible de $\ker(\mathbf{W}_2\mathbf{W}_1)$?

<!--en:7cbf5152-->
**Respuestas:**
**1.** No: $\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$, mientras que $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$.
**2.** Ambas columnas son $(1, 2)$, por lo que $\operatorname{col}\mathbf{M}$ es la recta $y = 2x$, $\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$, $\operatorname{rank}\mathbf{M} = 1$ y $\det\mathbf{M} = 2 - 2 = 0$.
**3.** El espacio intermedio tiene dimensión $16$, así que $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$ y $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$.

<!--en:1d9ec1c6-->
::: {.slide title="Resumen: las matrices como transformaciones lineales"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:af6f9890-->
| Concepto | Regla matemática | Significado geométrico y papel en aprendizaje profundo |

<!--en:629cc03b-->
| **Vista por columnas** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$, $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | Las columnas son imágenes de los ejes de coordenadas; fija la acción sobre toda la cuadrícula de entrada |

<!--en:8bfd1242-->
| **Composición y `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | Aplica $\mathbf{B}$ y luego $\mathbf{A}$; `einsum` generaliza las contracciones a tensores de atención 4D |

<!--en:2e0f8046-->
| **Matriz ortogonal** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | Rotación o reflexión rígida que conserva productos escalares, normas euclidianas y ángulos |

<!--en:b3423e44-->
| **Teorema de rango-nulidad** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | Las dimensiones que sobreviven ($\operatorname{col}\mathbf{A}$) más las eliminadas ($\ker\mathbf{A}$) igualan la anchura de entrada $n$ |

<!--en:43c9ccb4-->
| **Invertibilidad y `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | La transformación cuadrada es inyectiva y sobreyectiva; usar siempre `solve(A, b)` ($n^3/3$), nunca `inv(A)` |

<!--en:291b4b39-->
| **Volumen y determinante** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$, $\det\mathbf{U} = \prod_i u_{ii}$ | Factor de escalado del volumen con signo; matrices jacobianas triangulares dan `slogdet` en $O(n)$ en flujos |
