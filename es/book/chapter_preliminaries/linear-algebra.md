<!--en:5a7d784a-->
# Álgebra lineal

<!--en:a2ee5897-->
Al dividir un minilote (en inglés, minibatch) de imágenes por $255$, cambiamos la escala de cada píxel por separado. En cambio, un modelo predictivo debe combinar cientos o miles de características de entrada para tomar una decisión. El *álgebra lineal* es el lenguaje matemático de estas combinaciones ponderadas. Con una sola ecuación compacta podemos expresar la pasada hacia adelante (en inglés, forward pass) de toda una capa para un minilote y deducir de antemano tanto la forma de la salida como el costo en operaciones de punto flotante.

<!--en:461edbe0-->
Consideremos un clasificador lineal de imágenes que distingue $10$ categorías de prendas de vestir a partir de imágenes en escala de grises de $28 \times 28$ píxeles (:numref:`chap_classification`). Al aplanar cada fotografía, obtenemos un vector de $28 \times 28 = 784$ píxeles. Apilamos las imágenes aplanadas de un minilote de $256$ imágenes como filas de la matriz de datos $\mathbf{X} \in \mathbb{R}^{256 \times 784}$. Colocamos los $784$ pesos de cada una de las $10$ categorías en la columna correspondiente de $\mathbf{W} \in \mathbb{R}^{784 \times 10}$. Reunimos los $10$ términos de sesgo en $\mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ parámetros en total). Obtenemos así las $256 \times 10 = 2{,}560$ puntuaciones, una por cada par de imagen y categoría, mediante la ecuación

<!--en:81a6ff34-->
donde $\mathbf{b}$ se suma a cada fila mediante broadcasting (:numref:`fig_la_matmul`).

<!--en:937a7676-->
![Puntuaciones de un clasificador lineal para un minilote de 256 imágenes y 10 categorías. La fila $i$ de $\mathbf{X}$ contiene la imagen $i$ y la columna $j$ de $\mathbf{W}$ contiene los pesos de la categoría $j$. Ambas se combinan para obtener la puntuación $o_{ij}$.](../img/linear-algebra-matmul.svg)

<!--en:d4361331-->
En esta sección llegaremos a $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ a partir de escalares, vectores, matrices y tensores. Para ello estudiaremos las reducciones, los productos escalares (en inglés, dot products) y los productos de matrices. Concluiremos con las *normas* y los *valores propios* (en inglés, eigenvalues). Para consultar las convenciones de notación, véase el resumen correspondiente (:numref:`chap_notation`).

<!--en:2a9f53fc-->
## Escalares, vectores, matrices y tensores

<!--en:c7b8c99c-->
Ya creamos arrays de órdenes $0^\textrm{th}$, $1^\textrm{st}$, $2^\textrm{nd}$ y $4^\textrm{th}$ y cambiamos su forma en la :numref:`sec_ndarray`. Aquí asociamos cada orden (`ndim` en el código) con su nombre y su notación habituales en matemáticas.

<!--en:3899e623-->
### Escalares

<!--en:3968eed2-->
Llamamos *escalares* a los números individuales y los representamos con letras minúsculas en cursiva, sin negrita ($x, y, z$). Al escribir $x \in \mathbb{R}$, indicamos que $x$ es un número real. En el código, un escalar es un tensor de orden $0^\textrm{th}$ con forma vacía `()`:

<!--en:c5566523-->
### Vectores

<!--en:051856e6-->
Un *vector* es un array 1D de longitud fija cuyos *elementos* o *componentes* son escalares. Lo representamos con una letra minúscula en negrita ($\mathbf{x}, \mathbf{y}, \mathbf{w}$). Escribimos $\mathbf{x} \in \mathbb{R}^n$ para indicar que se trata de un vector real de dimensión $n$. Por defecto, lo tratamos como un *vector columna*:

<!--en:51083aca-->
o, en una sola línea, escribimos $\mathbf{x} = (x_1, \ldots, x_n)$. En el código, un vector es un tensor de orden $1^\textrm{st}$:

<!--en:ccce12fe-->
En la notación matemática, los índices comienzan en 1 ($x_1, \ldots, x_n$), mientras que en Python comienzan en 0. Por tanto, accedemos a la tercera componente $x_3$ mediante `x[2]`:

<!--en:4a1cb6f9-->
La *dimensionalidad* $n$ de un vector es su número de componentes. En Python, la obtenemos con la función integrada `len(x)` o como único elemento de la tupla de longitud 1 que indica su forma, `x.shape`:

<!--en:4d0ee512-->
Para evitar la confusión que puede causar el uso informal de «dimensión», reservamos *orden* (`ndim`) para el número de ejes de un tensor y *dimensionalidad* para el número de componentes de un vector.

<!--en:ffb9bb37-->
### Matrices

<!--en:12b176ce-->
Las *matrices* son tensores de orden $2^\textrm{nd}$ y se denotan con letras mayúsculas en negrita ($\mathbf{A}, \mathbf{X}, \mathbf{W}$). La notación $\mathbf{A} \in \mathbb{R}^{m \times n}$ indica que la matriz tiene $m$ filas y $n$ columnas. Cuando $m = n$, $\mathbf{A}$ es *cuadrada*. El elemento $a_{ij}$ ocupa la fila $i$ y la columna $j$:

<!--en:5c7f3f90-->
Tanto para datos tabulares como para ejemplos aplanados, la matriz $\mathbf{X} \in \mathbb{R}^{n \times d}$ de un minilote contiene un ejemplo por fila y una característica por columna. A continuación, construimos la matriz `A` de $2 \times 3$:

<!--en:fd02dfe6-->
Al intercambiar las filas y las columnas de una matriz, obtenemos su *transpuesta* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$, cuyos elementos cumplen $[\mathbf{A}^\top]_{ij} = a_{ji}$. En el código, accedemos a la transpuesta con `.T`:

<!--en:ca183af4-->
En TensorFlow, use `tf.transpose(A)`.

<!--en:1907be66-->
Una matriz cuadrada es *simétrica* si $\mathbf{S} = \mathbf{S}^\top$ ($s_{ij} = s_{ji}$ para todo par de índices $i, j$):

<!--en:643e0fff-->
### Tensores de orden superior

<!--en:0a1e06b5-->
Los tensores con tres o más ejes se denotan con letras mayúsculas sin remates ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$). A continuación, generamos un minilote 4D de imágenes sintéticas, `images`, de forma $(256, 1, 28, 28)$ y con elementos en $[0, 1]$. Aplanamos cada imagen para formar la matriz 2D $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:

<!--en:0311aff7-->
## Operaciones elemento a elemento y reducciones

<!--en:0c83abb3-->
### Operaciones elemento a elemento y producto de Hadamard

<!--en:cff3b51a-->
El producto elemento a elemento de dos matrices $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ de la misma forma es su *producto de Hadamard* $\mathbf{A} \odot \mathbf{B}$. Cada elemento satisface la igualdad $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$. En el código, calculamos este producto con `*`:

<!--en:73c269a9-->
### Reducciones a lo largo de los ejes

<!--en:6efc58b8-->
Al pasar `axis=0` a `.sum()`, sumamos a lo largo de las filas y obtenemos un vector con una suma por columna ($\sum_{i=1}^m a_{ij}$). En cambio, con `axis=1` sumamos a lo largo de las columnas y obtenemos un vector con una suma por fila ($\sum_{j=1}^n a_{ij}$). Si omitimos `axis`, se suman todos los elementos (:numref:`fig_la_reduce`):

<!--en:acbfb0a9-->
![Reducciones de una matriz de $2 \times 3$. Al sumar a lo largo del eje 0 se obtiene una suma por columna, y al sumar a lo largo del eje 1 se obtiene una suma por fila. El eje reducido desaparece de la forma del resultado. Con `keepdims=True`, las sumas por fila conservan la forma $(2, 1)$. Así, el broadcasting extiende cada suma a las tres columnas y la división `A / sum_A` reescala cada fila para que sus elementos sumen 1.](../img/linear-algebra-reduce-axes.svg)

<!--en:474bb3c2-->
### Conservación del eje reducido para el broadcasting

<!--en:0e6ab631-->
Para normalizar cada fila de `A` (de forma `(2, 3)`), dividimos sus elementos por la suma de la fila. Sin embargo, el resultado de `A.sum(axis=1)` (de forma `(2,)`) es incompatible con la forma `(2, 3)` para el broadcasting porque las dimensiones finales $2$ y $3$ no coinciden. Al pasar `keepdims=True`, conservamos el eje reducido con longitud $1$, de modo que `sum_A` tiene forma `(2, 1)`:

<!--en:8140f768-->
PyTorch admite tanto `dim`/`keepdim` como los alias de NumPy `axis`/`keepdims`.

<!--en:7ffcb41b-->
Los tensores de TensorFlow carecen de los métodos `.sum` y `.mean`. En su lugar, use `tf.reduce_sum(A, axis=1)` y `tf.reduce_mean(X, axis=1)`.

<!--en:5519a55b-->
Como `sum_A` tiene forma `(2, 1)`, la división `A / sum_A` aplica broadcasting a la suma de cada fila para usarla como divisor en las tres columnas. Así, cada fila de la matriz resultante de $2 \times 3$ suma $1$:

<!--en:0e6774b4-->
En el minilote $\mathbf{X}$ de $256 \times 784$, podemos restar directamente mediante broadcasting las medias de las columnas, una por píxel (`axis=0`, forma `(784,)`). En cambio, para restar las medias de las filas, una por imagen (`axis=1`), necesitamos `keepdims=True` (forma `(256, 1)`):

<!--en:f4df3712-->
Tenga cuidado. Si $\mathbf{X}$ resulta ser cuadrada ($784 \times 784$) y se omite `keepdims=True` en `X - X.mean(axis=1)`, la operación se ejecuta sin error y resta, sin aviso, la media de la imagen $j$ al valor de la columna $j$ de cada imagen (ejercicio :exref:`ex_linear-algebra-shape-prediction`).

<!--en:a7d9b6e0-->
## Productos

<!--en:e3d2789e-->
### Productos escalares

<!--en:7ffcd610-->
Dados dos vectores $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, su *producto escalar* (o *producto interno*) $\mathbf{x}^\top \mathbf{y}$, que también se escribe $\langle \mathbf{x}, \mathbf{y} \rangle$, es la suma de los productos de los elementos correspondientes:

<!--en:d52c7195-->
En el código, calculamos el producto escalar de los vectores 1D `x` e `y` directamente con la función `dot` del framework:

<!--en:c060483d-->
TensorFlow lo calcula con `tf.tensordot(x, y, axes=1)`.

<!--en:0c4b0fe5-->
También podemos obtener el mismo resultado si multiplicamos elemento a elemento con `x * y` y sumamos los productos con `sum` (el resultado es $\sum_i x_i = 0 + 1 + 2 = 3$ cuando $\mathbf{y} = \mathbf{1}$):

<!--en:ca72f865-->
### Productos de matrices por vectores

<!--en:d2aaa11d-->
Descompongamos la matriz $\mathbf{A} \in \mathbb{R}^{m \times n}$ en sus $m$ vectores fila $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$. El *producto de una matriz por un vector* $\mathbf{A}\mathbf{x}$, con $\mathbf{x} \in \mathbb{R}^n$, es un vector de $m$ componentes. Cada componente es el producto escalar de la fila correspondiente por el vector de entrada (:numref:`fig_la_matvec`):

<!--en:b9b0d86b-->
![El producto de una matriz por un vector $\mathbf{A}\mathbf{x}$ requiere un producto escalar por cada fila de $\mathbf{A}$. Por tanto, una matriz de $2\times3$ transforma un vector de longitud 3 en otro de longitud 2. La primera fila da $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$.](../img/linear-algebra-matvec.svg)

<!--en:6932d4c5-->
En Python, el operador infijo `@` calcula tanto productos de matrices por vectores como productos de matrices:

<!--en:eae97a09-->
En TensorFlow, `@` requiere operandos con al menos dos ejes, por lo que usamos `tf.linalg.matvec(A, x)` para multiplicar una matriz por un vector:

<!--en:4376ef49-->
Si consideramos las columnas por separado, el producto $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ es una combinación lineal de las columnas de $\mathbf{A}$. La columna $j^\textrm{th}$, $\mathbf{A}\mathbf{e}_j$, es la imagen del vector $j^\textrm{th}$ de la base canónica, $\mathbf{e}_j$. En $\mathbb{R}^2$, una matriz de $2 \times 2$ transforma el cuadrado unitario que determinan $\mathbf{e}_1, \mathbf{e}_2$ en el paralelogramo que determinan sus columnas (:numref:`fig_la_maps`).

<!--en:329f7bbe-->
![Una matriz de $2 \times 2$ transforma el cuadrado unitario (en línea discontinua) en el paralelogramo que determinan sus columnas $\mathbf{A}\mathbf{e}_1$ y $\mathbf{A}\mathbf{e}_2$. De izquierda a derecha se muestran una rotación de $90^\circ$, un cambio de escala con factor 2 en la dirección de $\mathbf{e}_1$ y factor $1/2$ en la de $\mathbf{e}_2$, y un cizallamiento.](../img/mdl-prelim-linear-maps.svg)

<!--en:0ecd0b86-->
### Productos de matrices

<!--en:9c0abb6f-->
Dadas las matrices $\mathbf{A} \in \mathbb{R}^{m \times k}$ y $\mathbf{B} \in \mathbb{R}^{k \times n}$, su producto es la matriz $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$. El elemento $(i, j)$ es el producto escalar de la fila $i$ de $\mathbf{A}$ con la columna $j$ de $\mathbf{B}$:

<!--en:32fdda9b-->
Ya podemos evaluar el clasificador lineal de 10 clases $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ en el minilote `X` de $256 \times 784$ y elegir la categoría de mayor puntuación para cada imagen con `argmax` a lo largo del eje $1$:

<!--en:38effaa7-->
Para multiplicar una matriz de $m \times k$ por otra de $k \times n$, calculamos $mn$ productos escalares de longitud $k$, con un costo de $\approx 2mkn$ operaciones de punto flotante (FLOP). Esto supone $2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOP para `X @ W`, o $2n^3$ FLOP frente a solo $3n^2$ elementos en memoria para dos matrices de $n \times n$ (véase el :numref:`chap_performance`). Dos matrices cuadradas especiales aparecen con frecuencia en álgebra lineal. La *matriz identidad* $\mathbf{I} \in \mathbb{R}^{n \times n}$ tiene $1$ en cada posición de la diagonal principal y $0$ en las demás, y deja intacto cualquier vector ($\mathbf{I}\mathbf{x} = \mathbf{x}$). La *inversa* $\mathbf{A}^{-1}$ de una matriz invertible $\mathbf{A}$ se define por la igualdad $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ (:numref:`subsec_mdl-inverses`).

<!--en:7e144df5-->
Los modelos que veremos más adelante multiplican a la vez toda una pila de matrices, una por cada ejemplo del minilote. El operador `@` lo hace sin bucle. En tensores con más de dos ejes, multiplica a lo largo de los dos últimos y aplica broadcasting en los ejes anteriores (:numref:`subsec_broadcasting`). Cuando `@` no sirve para la operación, con `einsum` podemos escribir la suma de la :eqref:`eq_matmul` índice por índice. La cadena `'bil,lj->bij'` identifica los ejes de cada factor y los del resultado. Si un índice no aparece en el resultado, como ocurre aquí con `l`, se suma sobre ese índice. Apilamos tres múltiplos de `A` y los multiplicamos todos por `B`:

<!--en:de5eb4a1-->
El resultado contiene tres productos de $2 \times 4$, uno por cada matriz de la pila. `einsum` y `@` dan el mismo valor en cada elemento.

<!--en:5c071cc4-->
## Normas

<!--en:9cdebe33-->
Las *normas* miden la magnitud de un vector o de una matriz. En aprendizaje automático se usan como *funciones de pérdida* para medir el error de predicción $\hat{\mathbf{y}} - \mathbf{y}$ y como *penalizaciones de regularización* para limitar la magnitud de los pesos.

<!--en:5343bea0-->
### Longitud euclidiana y ángulo

<!--en:b17eba08-->
La *norma $\ell_2$* (o *norma euclidiana*) de $\mathbf{x} \in \mathbb{R}^n$ es

<!--en:fc956649-->
y suele abreviarse como $\|\mathbf{x}\|$. Consideremos dos vectores $\mathbf{x}, \mathbf{y}$ del plano que forman un ángulo $\theta$. Al igualar la expresión de la ley de los cosenos $\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ con el desarrollo bilineal $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$, obtenemos (:numref:`fig_la_dot`)

<!--en:9894b2b0-->
En un espacio de dimensión arbitraria $d$, despejamos el coseno en la :eqref:`eq_dot_cos` para definir la *similitud coseno* entre vectores no nulos:

<!--en:a0f8c0a5-->
que depende solo de la orientación de los vectores y va de $+1$ (mismo sentido) a $0$ (ortogonales) y de ahí a $-1$ (sentidos opuestos) (:numref:`fig_la_cosine`).

<!--en:86550ed3-->
![El producto escalar $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$ es la longitud de $\mathbf{x}$ multiplicada por la longitud con signo $\|\mathbf{y}\|\cos\theta$ de la proyección de $\mathbf{y}$ sobre la recta que pasa por el origen y por $\mathbf{x}$.](../img/linear-algebra-dot.svg)

<!--en:c8ee7197-->
![Dos vectores unitarios forman un ángulo $\theta$. Su producto escalar es igual a $\cos\theta$ y va de $1$ (mismo sentido) a $0$ (perpendiculares) y de ahí a $-1$ (sentidos opuestos).](../img/mdl-prelim-cosine.svg)

<!--en:d016a4b3-->
La *desigualdad de Cauchy-Schwarz* garantiza que $|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$ y, por tanto, que $\cos\theta \in [-1, 1]$. Para los vectores unitarios $\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$ y $\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$, el desarrollo $0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ da $|\mathbf{u}^\top\mathbf{v}| \leq 1$.

<!--en:b97a9d32-->
### Normas $\ell_1$, $\ell_p$ y de Frobenius

<!--en:9ffe2932-->
La *norma $\ell_1$* (o *distancia de Manhattan* al origen) es la suma de los valores absolutos de las componentes (:numref:`fig_la_norms`):

<!--en:1f37d52b-->
![La norma $\ell_2$ de $\mathbf{x}$ es la longitud del trayecto en línea recta desde el origen hasta $\mathbf{x}$. La norma $\ell_1$ es la longitud del trayecto que sigue las líneas de la cuadrícula.](../img/linear-algebra-norms.svg)

<!--en:626727cd-->
La norma $\ell_2$ eleva las componentes al cuadrado, mientras que la norma $\ell_1$ toma sus valores absolutos. Por eso, la pérdida $\ell_1$ es más robusta frente a los errores grandes que producen los valores atípicos. La penalización $\ell_1$ de los pesos favorece que algunos valgan exactamente cero (dispersidad, en inglés, sparsity). Ambas normas pertenecen a la familia de las *normas $\ell_p$*, $\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$), cuyo límite es $\|\mathbf{x}\|_\infty = \max_i |x_i|$ cuando $p \to \infty$. Toda norma satisface (i) la homogeneidad absoluta, $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, (ii) la desigualdad triangular, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$, y (iii) la condición de ser definida positiva ($\|\mathbf{x}\| > 0$ para $\mathbf{x} \neq \mathbf{0}$).

<!--en:2913f1cb-->
Para una matriz $\mathbf{A}$ de $m \times n$, la *norma de Frobenius* es la norma $\ell_2$ de sus $mn$ elementos:

<!--en:3f7ac19a-->
PyTorch distingue entre `torch.linalg.vector_norm` y `torch.linalg.matrix_norm`. Esta última función trata un tensor 3D como un lote de matrices 2D.

<!--en:6149495a-->
## Vectores propios y valores propios

<!--en:d5e0b636-->
¿Qué ocurre cuando una red de 50 capas multiplica repetidamente un vector de entrada $\mathbf{x}$ por matrices? Un vector no nulo $\mathbf{v} \neq \mathbf{0}$ es un *vector propio* (en inglés, eigenvector) de la matriz $\mathbf{A} \in \mathbb{R}^{n \times n}$ si existe un escalar, su *valor propio* (en inglés, eigenvalue) $\lambda$, tal que multiplicar por $\mathbf{A}$ equivale, para ese vector, a multiplicar $\mathbf{v}$ por dicho escalar:

<!--en:e072f8c3-->
Para la matriz simétrica $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$, el vector $(1, 1)$ es un vector propio con $\lambda = 3$ y el vector $(-1, 1)$ es un vector propio con $\lambda = 1$ (:numref:`fig_la_eigen`).

<!--en:248b1828-->
![A la izquierda, $\mathbf{S}$ transforma la circunferencia unitaria (en línea discontinua) en una elipse. Sus semiejes tienen las direcciones de los vectores propios y longitudes iguales a los respectivos valores propios, $\lambda = 3$ y $\lambda = 1$. El vector $\mathbf{e}_1$ cambia de dirección y se transforma en $\mathbf{S}\mathbf{e}_1 = (2, 1)$. A la derecha, las direcciones de $\mathbf{S}^k\mathbf{e}_1$ para $k = 0, \ldots, 4$ se acercan a la del vector propio $(1, 1)$ correspondiente al mayor valor propio.](../img/mdl-prelim-eigen.svg)

<!--en:d62cfc4f-->
Calculamos los valores propios y los vectores propios unitarios de una matriz simétrica real con `linalg.eigh`:

<!--en:ef21e9f5-->
Por el *teorema espectral* (:numref:`sec_mdl-eigendecompositions`), toda matriz simétrica real $\mathbf{A}$ de $n \times n$ tiene $n$ valores propios reales y una base ortonormal completa de vectores propios $\mathbf{v}_1, \ldots, \mathbf{v}_n$. Al expresar un vector cualquiera en esta base como $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ (con $c_i = \mathbf{v}_i^\top \mathbf{x}$), obtenemos

<!--en:9921cce4-->
A medida que aumenta $k$, domina el término con mayor $|\lambda_i|$, siempre que ese máximo sea único y el coeficiente correspondiente sea distinto de cero. El vector $\mathbf{A}^k\mathbf{x}$ tiende a alinearse con el vector propio dominante y el factor por el que cambia su norma en cada paso tiende a $\max_i |\lambda_i|$ (*iteración de la potencia*, en inglés, power iteration). Para una matriz simétrica, este factor es también el máximo factor de estiramiento de un vector y coincide con la *norma espectral* $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$.

<!--en:3abbe95e-->
Volvamos al experimento mental con la red de 50 capas. Los valores propios de la matriz $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$, $\lambda_1 = 1.1$ y $\lambda_2 = 0.9$, difieren de $1$ en solo un $10\%$. Si multiplicamos cada uno de sus dos vectores propios unitarios por $\mathbf{M}$ $50$ veces, la longitud del primero aumenta por un factor de $1.1^{50} \approx 117.4$ y la del segundo se reduce a $0.9^{50} \approx 0.0052$:

<!--en:dd011050-->
En general, las matrices de pesos de una red no son simétricas y la mayoría ni siquiera son cuadradas. ¿Podemos saber por los valores propios cuánto estira un vector una matriz así? No. Los dos valores propios de $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$ son $0$ y se cumple que $\mathbf{A}^2 = \mathbf{0}$. Sin embargo, $\mathbf{A}$ transforma $\mathbf{e}_2$ en $2\mathbf{e}_1$ y, por tanto, duplica su longitud. Como $\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$, la matriz simétrica $\mathbf{A}^\top\mathbf{A}$ determina el estiramiento. Las raíces cuadradas de sus valores propios, $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, son los *valores singulares* de $\mathbf{A}$. Toda matriz tiene valores singulares, sea o no cuadrada. Los calculamos para $\mathbf{S}$ y para $\mathbf{A}$:

<!--en:01e9fe22-->
Para la matriz simétrica $\mathbf{S}$, los valores singulares son $3$ y $1$, salvo errores de redondeo. En toda matriz simétrica, los valores singulares coinciden con los valores absolutos de los valores propios. Para $\mathbf{A}$, los valores singulares son $2$ y $0$. Las raíces cuadradas de los valores propios de $\mathbf{A}^\top\mathbf{A}$ dan esos mismos números en orden ascendente. El mayor valor singular de cualquier matriz es su norma espectral. El número de valores singulares no nulos es su *rango* (en inglés, rank), es decir, el número de direcciones independientes que se conservan tras la multiplicación. Para $\mathbf{A}$, el rango es uno. Ambas propiedades se deducen de la descomposición en valores singulares (:numref:`sec_mdl-svd-low-rank`).

<!--en:4f7d783d-->
Si la matriz de pesos de cada capa no mantiene, en promedio, un factor de cambio de longitud de los vectores cercano a $1$, las activaciones y los gradientes *explotan* o *se desvanecen* exponencialmente al aumentar la profundidad (:numref:`sec_numerical_stability`).

<!--en:30ac03ff-->
## Resumen

<!--en:2339a129-->
El álgebra lineal permite expresar de forma compacta los modelos que procesan un minilote completo. Al apilar $256$ imágenes aplanadas en la matriz $\mathbf{X} \in \mathbb{R}^{256 \times 784}$, calculamos las $2{,}560$ puntuaciones de las categorías mediante $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. Las reducciones combinan elementos a lo largo de los ejes especificados (`keepdims=True` conserva el eje con longitud $1$ para el broadcasting). Con los productos escalares $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ se calculan los productos de matrices por vectores $\mathbf{A}\mathbf{x}$ y los productos de matrices $\mathbf{A}\mathbf{B}$ (estos últimos tienen un costo de $\approx 2mkn$ FLOP). Las normas ($\ell_2$, $\ell_1$, $\ell_p$, de Frobenius y espectral) miden la magnitud de vectores y matrices. Los productos escalares normalizados dan la similitud coseno $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$. Los vectores propios ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) explican por qué, al multiplicar repetidamente por la misma matriz, cada componente en una dirección propia cambia por un factor de $\lambda^k$. Para una matriz que no es simétrica, los valores singulares miden el estiramiento y el mayor de ellos es la norma espectral.

<!--en:2294243a-->
## Ejercicios

<!--en:e403b4d6-->
1. **Transpuestas y productos de matrices.** Demuestre las siguientes identidades algebraicas.
    1. Demuestre que al transponer un producto de matrices se invierte el orden de los factores, es decir, que $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ siempre que el producto $\mathbf{A}\mathbf{B}$ esté definido. Para ello, escriba el elemento $(i, j)$ de cada miembro de la igualdad con ayuda de la :eqref:`eq_matmul`.
    1. Demuestre que, para *cualquier* matriz rectangular $\mathbf{X} \in \mathbb{R}^{m \times n}$, el producto $\mathbf{X}\mathbf{X}^\top$ es una matriz cuadrada y simétrica, al igual que $\mathbf{X}^\top\mathbf{X}$. Para la matriz $\mathbf{X}$ de $256 \times 784$ que representa el minilote de imágenes, ¿qué forma tiene $\mathbf{X}\mathbf{X}^\top$? ¿Qué mide su elemento $(i, j)$?

<!--en:6a7bcb2e-->
2. [code] **Predicción de formas en reducciones y broadcasting.** Sin ejecutar código, prediga la forma del resultado de cada expresión (o el error que se producirá) si `images` tiene forma $(256, 1, 28, 28)$ y `X` tiene forma $(256, 784)$. Después, compruebe sus respuestas con código.
    1. ¿Qué devuelve `len(images)`? ¿Qué forma tiene el resultado de `images.sum(axis=(2, 3))` con `keepdims=False` y qué forma tiene con `keepdims=True`? ¿Por cuál de los dos resultados se puede dividir `images` directamente mediante broadcasting? ¿Qué calcula `images / images.sum(axis=(2, 3), keepdims=True)`?
    1. ¿Qué ocurre al evaluar `X - X.mean(axis=1)` en la matriz `X` de $256 \times 784$? ¿Cómo resuelve el problema `keepdims=True`?
    1. Suponga ahora que el minilote contiene $n = 784$ imágenes, de modo que `X` es una matriz cuadrada de $784 \times 784$. Muestre que `X - X.mean(axis=1)` se ejecuta *sin lanzar ninguna excepción*. Exprese el valor que se obtiene para el elemento $(i, j)$ de `X - X.mean(axis=1)` en función de los elementos de `X`. Explique por qué un error silencioso de broadcasting en una matriz cuadrada es mucho más peligroso que un error de forma.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:16b2fba5-->
2. [code] **Predicción de formas en reducciones y broadcasting.** Sin ejecutar código, prediga la forma del resultado de cada expresión (o el error que se producirá) si `images` tiene forma $(256, 1, 28, 28)$ (tras convertirlo al tipo `float32`) y `X` tiene forma $(256, 784)$. Después, compruebe sus respuestas con código.
    1. ¿Qué devuelve `len(images)`? ¿Qué forma tiene el resultado de `tf.reduce_sum(images, axis=(2, 3))` con `keepdims=False` y qué forma tiene con `keepdims=True`? ¿Por cuál de los dos resultados se puede dividir `images` directamente mediante broadcasting? ¿Qué calcula `images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)`?
    1. ¿Qué ocurre al evaluar `X - tf.reduce_mean(X, axis=1)` en la matriz `X` de $256 \times 784$? ¿Cómo resuelve el problema `keepdims=True`?
    1. Suponga ahora que el minilote contiene $n = 784$ imágenes, de modo que `X` es una matriz cuadrada de $784 \times 784$. Muestre que `X - tf.reduce_mean(X, axis=1)` se ejecuta *sin lanzar ninguna excepción*. Exprese el valor que se obtiene para el elemento $(i, j)$ de `X - tf.reduce_mean(X, axis=1)` en función de los elementos de `X`. Explique por qué un error silencioso de broadcasting en una matriz cuadrada es mucho más peligroso que un error de forma.
   :exlabel:`ex_linear-algebra-shape-prediction`

<!--en:ea2255e8-->
3. **¿Hasta qué punto pueden ser obtusos a la vez los ángulos entre pares de vectores?** Las siguientes preguntas exploran hasta qué punto pueden ser negativos a la vez los productos escalares de todos los pares de un conjunto de $k$ vectores.
    1. ¿Pueden tres vectores del plano $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ satisfacer a la vez $\mathbf{u}^\top\mathbf{v} < 0$, $\mathbf{v}^\top\mathbf{w} < 0$ y $\mathbf{u}^\top\mathbf{w} < 0$? Dé un ejemplo numérico concreto o demuestre que no existe ninguno.
    1. Suponga que $k \geq 2$ vectores unitarios $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) se disponen simétricamente, de modo que el producto escalar es exactamente el mismo para cada par de vectores distintos, es decir, $\mathbf{u}_i^\top\mathbf{u}_j = c$ para todo $i \neq j$. Desarrolle el cuadrado en $0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$ y demuestre que $c \geq -\frac{1}{k - 1}$. ¿Qué implica esta cota para la similitud coseno entre pares de plantillas si las $10$ plantillas de clase de un clasificador de 10 clases tienen longitud unitaria y los ángulos entre las $10$ plantillas son todos iguales?

    *Adaptado de MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), sección 1.2, problema 28.*

<!--en:24c49717-->
1. [code] **Normas de varios tensores de parámetros.** Las funciones para calcular normas vectoriales que presentamos en esta sección también se pueden aplicar a tensores de orden superior.
    1. Calcule la norma vectorial de un tensor 3D de forma $(2, 3, 4)$ con los argumentos predeterminados de la función. Describa con palabras la fórmula matemática que evalúa. Para comprobar su respuesta, eleve cada elemento al cuadrado, sume los cuadrados y tome la raíz cuadrada de la suma, todo a mano.
    1. Una red neuronal profunda almacena sus parámetros entrenables en una lista de tensores de pesos y sesgos de distintos órdenes y formas. Al supervisar el entrenamiento o recortar los gradientes (:numref:`sec_rnn-scratch`), a menudo necesitamos una única norma $\ell_2$ global, la del gran vector que resulta de concatenar todos los parámetros. Exprese esta norma $\ell_2$ global en función de la norma de cada tensor, sin aplanar ni concatenar los tensores. Compruebe la fórmula con código para tres tensores de formas $(3, 4)$, $(4,)$ y $(2, 3, 5)$.

<!--en:d06354fd-->
1. **Asociatividad de la multiplicación de matrices y costo computacional.** La multiplicación de matrices es asociativa, es decir, $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$. Sin embargo, el costo computacional de una cadena de productos de matrices puede variar en varios órdenes de magnitud según cómo se agrupen los factores entre paréntesis. Dadas las matrices $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$ y $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$, calcule el número total de FLOP y el número de elementos de la matriz intermedia tanto para $(\mathbf{A}\mathbf{B})\mathbf{C}$ como para $\mathbf{A}(\mathbf{B}\mathbf{C})$. Al comparar los dos órdenes de evaluación, ¿por qué factor cambia el número de operaciones aritméticas y por qué factor cambia la memoria necesaria para el producto intermedio?

<!--en:561876fb-->
1. [code] **Matriz de distancias euclidianas entre todos los pares sin bucles.** ● Se tienen dos colecciones de $50$ vectores en $\mathbb{R}^8$. Los vectores de cada colección se apilan como filas de las matrices $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ y $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$, respectivamente. Queremos calcular sin bucles de Python la matriz $\mathbf{D}$ de $50 \times 50$ que contiene las distancias euclidianas al cuadrado $D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$.
    1. Calcule primero $\mathbf{D}$ mediante broadcasting en 3D. Cambie la forma de $\mathbf{X}$ a $(50, 1, 8)$ y la de $\mathbf{Y}$ a $(1, 50, 8)$, reste los tensores, eleve cada diferencia al cuadrado y sume a lo largo del último eje. Calcule después $\mathbf{D}$ mediante el desarrollo cuadrático $\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$. Este método solo requiere reducciones para calcular las normas por fila, broadcasting en 2D y una sola multiplicación de matrices $\mathbf{X}\mathbf{Y}^\top$. Compruebe que ambos resultados coinciden dentro de la precisión de punto flotante.
    1. Si $\mathbf{X}$ y $\mathbf{Y}$ contienen cada una $10{,}000$ vectores en $\mathbb{R}^{128}$, ¿para cuántos números intermedios de punto flotante se debe reservar memoria con el método de broadcasting en 3D y para cuántos con el método del producto de matrices? ¿Qué método conviene usar a gran escala?
    1. Explique por qué el redondeo de punto flotante en $\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ puede producir a veces números negativos muy próximos a cero (como $-10^{-7}$) cuando $\mathbf{x}_i = \mathbf{y}_j$. Muestre cómo imponer un límite inferior a la salida antes de tomar la raíz cuadrada.

    *Adaptado de Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) (distancias a los $k$ vecinos más cercanos), y de fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), lección 8.*

<!--en:ffed3a72-->
1. [code] **Iteración de la potencia y tasa de convergencia.** ● Implemente la iteración de la potencia normalizada con la regla de actualización $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$. Parta de un vector unitario aleatorio $\mathbf{v}_0$ y actualícelo repetidamente con la siguiente matriz simétrica de $3 \times 3$:

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Registre la primera iteración $k$ en la que el valor absoluto de la similitud coseno $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ entre dos vectores consecutivos supera $0.999$. Compare el vector $\mathbf{v}_k$ obtenido al converger con el vector propio dominante que devuelve `eigh(A)`. Explique por qué al comparar ambos vectores puede aparecer un factor global de $\pm 1$.
    1. En cada paso, mida el seno del ángulo entre $\mathbf{v}_k$ y el vector propio dominante exacto $\mathbf{u}_{\max}$ mediante la fórmula $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$. Calcule el factor de contracción por paso $\sin\theta_{k+1} / \sin\theta_k$. Exprese el valor asintótico de este cociente en función de los valores propios de $\mathbf{A}$ con ayuda de la :eqref:`eq_matrix_power`. Úselo para explicar por qué la iteración de la potencia convergió en tan pocos pasos.
    1. Ejecute ahora la iteración de la potencia con la matriz desplazada $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$. ¿Con qué vector propio de $\mathbf{A}$ tienden a alinearse los vectores obtenidos y a qué valor propio corresponde? ¿Qué ocurre con el signo global al pasar de $\mathbf{v}_k$ a $\mathbf{v}_{k+1}$ y por qué?

    *Adaptado de MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), sección 2.1, problemas 29 y 30.*

<!--en:1743a7e9-->
[Discusiones](https://d2l.discourse.group/t/30)

<!--en:d3a8635e-->
[Discusiones](https://d2l.discourse.group/t/31)

<!--en:a8812ecb-->
[Discusiones](https://d2l.discourse.group/t/196)

<!--en:cf6c98e6-->
[Discusiones](https://d2l.discourse.group/t/17968)

<!--en:375e7c9a-->
El álgebra lineal como motor de cálculo del aprendizaje profundo<br>**tensores y simetría · reducciones por ejes · proyecciones y productos de matrices · normas · dinámica espectral**

<!--en:e3ca9289-->
::: {.slide title="Por qué el álgebra lineal impulsa el aprendizaje profundo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:17e9bb10-->
- **Alternancia de aplicaciones afines y no lineales:** En las redes con capas densas, convolucionales o de atención se combinan **transformaciones afines** ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$) y **activaciones no lineales**.

<!--en:4d810f12-->
- **De vectores individuales al cálculo por lotes en la GPU:** Al apilar $256$ imágenes aplanadas de Fashion-MNIST en $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ y $10$ plantillas de clase en $\mathbf{W} \in \mathbb{R}^{784 \times 10}$, se ejecutan $256$ evaluaciones con **un solo producto de matrices** en los Tensor Core de la GPU.

<!--en:3eae8dd3-->
- **Formas y costo predecibles:** La forma de la salida $(256, 10)$ y el número de operaciones ($2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$) se conocen antes de la ejecución.

<!--en:5ee600cb-->
::: {.slide title="Escalares y vectores: dimensionalidad del vector frente a orden del tensor"}

<!--en:b47479c8-->
[Elementos básicos]{.kicker}

<!--en:3cca4604-->
- **Escalares ($x \in \mathbb{R}$):** Tensores de orden $0^\textrm{th}$ con forma vacía `()` (p. ej., la pérdida $\mathcal{L}$ o la tasa de aprendizaje $\eta$)

<!--en:a2ecb13e-->
- **Vectores ($\mathbf{x} \in \mathbb{R}^d$):** Tensores de orden $1^\textrm{st}$ y forma `(d,)` que en notación matemática se representan como vectores columna $\mathbf{x} = [x_1, \ldots, x_d]^\top$

<!--en:e6868c4a-->
- **Dos términos que suelen confundirse:** La **dimensionalidad** $d$ de un vector es su longitud en el eje 0 (`len(x)`). El **orden (rango)** de un tensor es su número de ejes (`ndim`). Un vector de dimensión $784$ es un tensor de orden $1^\textrm{st}$.

<!--en:b2da0c9f-->
::: {.slide title="Matrices, transposición y simetría"}

<!--en:a1481f02-->
[Representaciones 2D]{.kicker}

<!--en:1815c456-->
- **Matrices de diseño ($\mathbf{X} \in \mathbb{R}^{n \times d}$):** Cada fila $i$ contiene un ejemplo y cada columna $j$, una característica.

<!--en:889ecfb2-->
- **Transpuesta ($[\mathbf{A}^\top]_{ij} = a_{ji}$):** Los elementos se reflejan respecto a la diagonal principal y la forma cambia según $(m, n) \to (n, m)$.

<!--en:daf1a779-->
- **Matrices simétricas ($\mathbf{S} = \mathbf{S}^\top$):** Matrices de covarianza $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ para datos centrados y hessianas $\nabla^2 \mathcal{L}$

<!--en:36dfe6ca-->
::: {.slide title="Tensores de orden superior y aritmética elemento a elemento (Hadamard)"}

<!--en:8b9aed76-->
[Tensores y producto de Hadamard]{.kicker}

<!--en:52cb22fd-->
- **Tensores de orden superior:** Un lote de secuencias de tokens tiene forma `(B, T, d)` (3D) y un lote de imágenes como el del ejemplo tiene forma `(256, 1, 28, 28)` (4D). Ambos se pueden aplanar en matrices 2D con una fila por ejemplo. Para las imágenes se usa `reshape(256, -1)`.

<!--en:d579cab2-->
- **Producto de Hadamard ($\mathbf{A} \odot \mathbf{B}$, `A * B`):** Multiplica los elementos correspondientes según $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$. Se usa en las compuertas de las LSTM y de SwiGLU. El producto de matrices se calcula con `A @ B`.

<!--en:57b5e3d0-->
::: {.slide title="Reducciones por eje y eliminación de dimensiones"}

<!--en:412006fb-->
[Reducciones]{.kicker}

<!--en:5350aca3-->
- Las reducciones (`.sum()`, `.mean()`) combinan los elementos a lo largo de un eje y, por defecto, **eliminan ese eje de la forma**:
  - **Todos los ejes (`A.sum()`):** Se suman todos los elementos y se obtiene un escalar, con el cambio de forma `(2, 3) -> ()`.
  - **Suma sobre las filas (`axis=0`):** Cada $c_j = \sum_{i=1}^m a_{ij}$ es la suma de una columna. El vector tiene forma **`(3,)`**.
  - **Suma sobre las columnas (`axis=1`):** Cada $r_i = \sum_{j=1}^n a_{ij}$ es la suma de una fila. El vector tiene forma **`(2,)`**.

<!--en:4d4b8410-->
::: {.slide title="Sumas que conservan el eje (keepdims=True) y normalización con broadcasting"}

<!--en:de5a2274-->
[Reducción y broadcasting]{.kicker}

<!--en:a3d926ef-->
- **Por qué falla `A / A.sum(axis=1)`:** Al dividir `(2, 3)` entre `(2,)`, las formas se alinean por la derecha. Quedan `(2, 3)` y `(1, 2)`, con dimensiones finales incompatibles ($3 \neq 2$).

<!--en:89e78bf5-->
- **`keepdims=True` conserva el eje con longitud 1 (`(2, 1)`):** En `A / sum_A`, el broadcasting extiende la suma de cada fila a todas las columnas. Así, cada fila suma $1$ (función **softmax**, **atención**).

<!--en:92140e49-->
- **Centrado de $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:** Para restar las medias por píxel (`axis=0`, `(784,)`), el broadcasting se aplica directamente. Para restar las medias por imagen (`axis=1`, `(256, 1)`), se necesita `keepdims=True` (**LayerNorm**).

<!--en:4a076fd7-->
::: {.slide title="El producto escalar: sumas ponderadas y proyección geométrica"}

<!--en:fc1c769f-->
[Productos internos]{.kicker}

<!--en:7f04b0d4-->
- Dados dos vectores $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, su **producto escalar** (producto interno) es la suma de los productos de las coordenadas correspondientes:
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$

<!--en:57eda7b1-->
- **Uso en aprendizaje profundo:** La preactivación de una neurona, $\mathbf{w}^\top \mathbf{x} + b$, es la suma de un producto escalar y un sesgo. Cuando $w_i \geq 0$ y $\sum_i w_i = 1$, $\mathbf{w}^\top \mathbf{x}$ es una media ponderada convexa.

<!--en:a866b490-->
::: {.slide title="Similitud coseno y desigualdad de Cauchy-Schwarz"}

<!--en:3dda3eba-->
[Ángulos en espacios de dimensión alta]{.kicker}

<!--en:5e1a83b4-->
- Al dividir el producto escalar por el producto de las longitudes euclidianas, se obtiene la **similitud coseno** en cualquier dimensión $d$:
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$

<!--en:3a97012c-->
- **Invariancia de escala:** Multiplicar el brillo de una imagen o la magnitud de un embedding por un factor positivo (`2 * x`) conserva $\cos\theta$. Por eso se usa la similitud coseno para comparar embeddings de tokens o de imágenes y para la recuperación de información.

<!--en:2e7af27c-->
- **Cauchy-Schwarz ($|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$):** Se deduce directamente de $0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ para los vectores unitarios $\mathbf{u}, \mathbf{v}$.

<!--en:5361ae52-->
::: {.slide title="Productos de matrices por vectores como transformaciones lineales entre espacios de características"}

<!--en:43ed7a0c-->
[Productos de matrices por vectores]{.kicker}

<!--en:d0b78abd-->
- Una matriz $\mathbf{A} \in \mathbb{R}^{m \times n}$ define una transformación lineal $\mathbb{R}^n \to \mathbb{R}^m$ que admite dos interpretaciones complementarias:
  1. **Por filas ($m$ productos escalares en paralelo):** Cada componente $[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$ mide la proyección escalar de la entrada $\mathbf{x}$ sobre la fila correspondiente, ponderada por la norma de esa fila. Las $m$ filas de $\mathbf{A}$ actúan como plantillas.
  2. **Por columnas (imágenes de los vectores de base):** El producto $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$ es una combinación lineal de las columnas de $\mathbf{A}$ cuyos coeficientes son las coordenadas de $\mathbf{x}$.

<!--en:c18351a7-->
::: {.slide title="Interpretación geométrica de cómo las matrices transforman el espacio"}

<!--en:34234143-->
[Geometría lineal]{.kicker}

<!--en:f40b1d19-->
- Como $\mathbf{A}\mathbf{e}_j$ da la columna $j^\textrm{th}$ de $\mathbf{A}$, las columnas muestran en qué se transforman los vectores de la base canónica $\mathbf{e}_1, \mathbf{e}_2$:
  - Las **rotaciones, los cambios de escala a lo largo de los ejes y los cizallamientos** transforman el cuadrado unitario de línea discontinua en el paralelogramo que determinan $\mathbf{A}\mathbf{e}_1$ y $\mathbf{A}\mathbf{e}_2$.
  - En cada capa de una red neuronal, la matriz de pesos $\mathbf{W}$ puede rotar, estirar y proyectar el espacio de características. En combinación con las activaciones no lineales, estas transformaciones pueden hacer que las clases entremezcladas sean linealmente separables.

<!--en:5a5f4987-->
::: {.slide title="Multiplicación de matrices para el procesamiento por lotes en capas lineales"}

<!--en:ec5e4916-->
[Productos de matrices]{.kicker}

<!--en:44e5aac2-->
- Dadas $\mathbf{A} \in \mathbb{R}^{m \times k}$ y $\mathbf{B} \in \mathbb{R}^{k \times n}$, el producto $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ (`A @ B`) se obtiene con $mn$ productos escalares de longitud $k$:
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$

<!--en:14b7fe90-->
- **Regla de la forma:** $(m, k) \times (k, n) \to (m, n)$. Las dimensiones internas deben tener el mismo tamaño $k$ y desaparecen al sumar sobre el índice común.

<!--en:a67cd923-->
- **Procesamiento por lotes con un clasificador de 10 clases ($\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$):** La operación `(256, 784) @ (784, 10) + (10,) -> (256, 10)` calcula los $2{,}560$ logits a la vez. Con `argmax` a lo largo del eje 1 se predice la clase de cada imagen:

<!--en:0bdf452c-->
::: {.slide title="Complejidad computacional e intensidad aritmética de la multiplicación de matrices"}

<!--en:e7fe691c-->
[Sistemas y FLOP]{.kicker}

<!--en:311c2dee-->
- **Número de FLOP:** Una multiplicación de matrices de formas $(m, k) \times (k, n)$ requiere $mn$ productos escalares de longitud $k$, con un costo de **$\approx 2mkn\text{ FLOPs}$**.

<!--en:8d62184e-->
- **$O(n^2)$ bytes frente a $O(n^3)$ FLOP:** El ancho de banda de la memoria HBM limita el rendimiento de las operaciones elemento a elemento ($0.33\text{ FLOP/el}$) y de los productos de una matriz por un solo vector ($2\text{ FLOP/el}$).

<!--en:652c5047-->
- **Por qué se procesa por lotes:** Agrupar los vectores en una matriz para calcular el producto $\mathbf{X}\mathbf{W}$ eleva la intensidad aritmética a $O(n)$ ($2{,}730\text{ FLOP/el}$ para $n=4096$) y satura los Tensor Core de la GPU.

<!--en:8631da31-->
::: {.slide title="Repaso de conceptos: predicción de formas en reducciones, broadcasting y productos de matrices"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:2d84dbac-->
El minilote `X` tiene forma `(256, 784)` y contiene una imagen aplanada por fila. La matriz de pesos `W_T` se almacena por filas y tiene forma `(10, 784)`.

<!--en:5fc52908-->
1. ¿Por qué falla `X @ W_T`? ¿Qué expresión calcula la matriz de logits de forma `(256, 10)`?

<!--en:0788f94f-->
2. ¿Qué formas tienen los resultados de `X.sum(axis=0)` y `X.sum(axis=1, keepdims=True)`?

<!--en:304dc4e8-->
3. Si un minilote contiene $n = 784$ imágenes, `X` es cuadrada y tiene forma `(784, 784)`. ¿Qué ocurre al evaluar `X - X.mean(axis=1)` *sin* `keepdims=True`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:1039b8e9-->
1. Las dimensiones internas no coinciden ($784 \neq 10$). Al transponer la matriz de pesos en **`X @ W_T.T`**, las dimensiones sí coinciden: `(256, 784) @ (784, 10) -> (256, 10)`.

<!--en:e627917e-->
2. `X.sum(axis=0)` tiene forma **`(784,)`** (una suma por píxel) y `X.sum(axis=1, keepdims=True)` tiene forma **`(256, 1)`** (una suma por imagen).

<!--en:4c5a1955-->
3. **Error silencioso de broadcasting:** `X.mean(axis=1)` tiene forma `(784,)`, que al alinearse por la derecha equivale a `(1, 784)`. Así se resta *la media de la imagen $j$ al píxel $j$ de cada imagen* sin que se produzca ningún mensaje de error.

<!--en:7d06e264-->
::: {.slide title="Normas de vectores y matrices: medida de la magnitud"}

<!--en:b39d105e-->
[Normas]{.kicker}

<!--en:a19b37a7-->
- Toda norma $\|\cdot\|$ satisface $\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$, $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$ y $\|\mathbf{x}\| > 0$ para $\mathbf{x} \neq \mathbf{0}$:
  - **Euclidiana ($\ell_2$):** $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$ (para $(3, -4)$, $\|\mathbf{x}\|_2 = 5$)
  - **De Manhattan ($\ell_1$):** $\|\mathbf{x}\|_1 = \sum_i |x_i|$ (para $(3, -4)$, $\|\mathbf{x}\|_1 = 7$)
  - **$\ell_p$ y de Frobenius:** $\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$, $\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$

<!--en:e2f67264-->
::: {.slide title="Por qué importa la elección de la norma: valores atípicos, decaimiento de pesos y dispersidad"}

<!--en:e6689021-->
[Normas en el aprendizaje automático]{.kicker}

<!--en:25657f5a-->
- **Valores atípicos (pérdida $\ell_2^2$ frente a $\ell_1$):** En $\mathbf{r} = (1, -1, 1, -1, 10)$, el único valor atípico, $10$, aporta el **$96\%$** de $\|\mathbf{r}\|_2^2$ (pendiente $2r$) frente al **$71\%$** de $\|\mathbf{r}\|_1$ (pendiente acotada, $\pm 1$).

<!--en:f2189057-->
- **Decaimiento de pesos ($\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$):** La forma redonda de la bola $\ell_2$ hace que los pesos se acerquen gradualmente a cero.

<!--en:130d50e6-->
- **Dispersidad ($\lambda\|\mathbf{w}\|_1$):** Los vértices del rombo $\ell_1$ se sitúan sobre los ejes y hacen que los pesos irrelevantes valgan **exactamente cero**.

<!--en:a04776c7-->
::: {.slide title="Direcciones invariantes y teorema espectral en la descomposición en valores propios"}

<!--en:54cce930-->
[Descomposición en valores propios]{.kicker}

<!--en:1465fe79-->
- Un vector no nulo $\mathbf{v}$ es un **vector propio** de $\mathbf{A} \in \mathbb{R}^{n \times n}$ con **valor propio** $\lambda$ si satisface la igualdad de la izquierda, de la que se deduce la de la derecha: $\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$.

<!--en:d2bdf815-->
- **Teorema espectral:** Toda matriz simétrica real $\mathbf{S} = \mathbf{S}^\top$ de orden $n$ tiene **valores propios reales** (uno por fila si se cuentan con multiplicidad) y una **base ortonormal de vectores propios** (`linalg.eigh`).

<!--en:8efc277b-->
::: {.slide title="Iteración de la potencia y norma espectral"}

<!--en:bfa75699-->
[Multiplicación repetida por una matriz]{.kicker}

<!--en:5ef7357f-->
- Al expresar cualquier entrada $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ en la base ortonormal de vectores propios, se ve el efecto de multiplicar repetidamente por la matriz:
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$

<!--en:4bc6f80d-->
- **Iteración de la potencia:** Al aumentar $k$, domina el término con mayor $|\lambda_i|$ si ese máximo es único y el coeficiente correspondiente es distinto de cero. Entonces $\mathbf{A}^k\mathbf{x}$ tiende a alinearse con el vector propio dominante y el factor por el que cambia su norma en cada paso tiende a $\max_i |\lambda_i|$.

<!--en:345f04ce-->
- Si $\mathbf{A}$ es simétrica, $\max_i |\lambda_i|$ coincide con la **norma espectral** $\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ (factor máximo de estiramiento).

<!--en:ca91fb4d-->
::: {.slide title="Dinámica espectral en redes profundas: señales que explotan o se desvanecen"}

<!--en:e4de5c27-->
[Importancia de la inicialización y la normalización]{.kicker}

<!--en:e5f6e025-->
- Al aplicar la misma matriz en $L = 50$ capas, una desviación de solo un $10\%$ respecto de uno en los valores propios ($\lambda_1 = 1.1$, $\lambda_2 = 0.9$) multiplica las componentes de la señal en las dos direcciones propias por $1.1^{50} \approx \mathbf{117.4\times}$ y $0.9^{50} \approx \mathbf{0.0052\times}$, respectivamente.

<!--en:4e5674a7-->
- El objetivo de mantener los factores de estiramiento de cada capa (sus valores singulares) cerca de $1$ motiva el uso de la **inicialización de Xavier o de He**, las **conexiones residuales** y **LayerNorm**.

<!--en:dc9c827f-->
::: {.slide title="Resumen de las operaciones de álgebra lineal, sus formas y sus usos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:78c9afef-->
| Operación | Expresión | Regla de forma | FLOP | Uso en aprendizaje profundo |

<!--en:34b7c196-->
| **Producto de Hadamard** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | Compuertas en las LSTM y en SwiGLU, aplicación de máscaras |

<!--en:df28d43e-->
| **Reducción por eje** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | Normalización softmax, LayerNorm |

<!--en:27eb2724-->
| **Producto escalar y coseno** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | Logit de una neurona, similitud entre consulta y clave |

<!--en:b49749e0-->
| **Producto de una matriz por un vector** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | Transformación lineal de un solo ejemplo |

<!--en:20ce1c9b-->
| **Producto de matrices** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | Procesamiento por lotes en capas densas y de atención |

<!--en:2b77318a-->
| **Normas ($\ell_2, \ell_1, \textrm{F}$)** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | Cualquier tensor $\to ()$ | $2N$ | Funciones de pérdida MSE y MAE, decaimiento de pesos, recorte |

<!--en:555bc743-->
| **Descomposición en valores propios** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | Explosión o desvanecimiento de señales, curvatura |
