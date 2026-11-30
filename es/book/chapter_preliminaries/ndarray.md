<!--en:cb1cc458-->
# Manipulación de datos

<!--en:5632b2b2-->
Para trabajar en aprendizaje automático, necesitamos almacenar y manipular datos de forma eficiente en memoria. Empecemos por los arrays de $n$ dimensiones, que en aprendizaje profundo se llaman *tensores*.

<!--en:b52a1394-->
Para entender por qué son indispensables los contenedores especializados para arrays, consideremos un solo *minilote* (en inglés, minibatch) de $256$ fotografías en escala de grises con una resolución de $28 \times 28$ píxeles. En total, el minilote contiene $256 \times 28 \times 28 = 200{,}704$ números. Los archivos de imagen almacenan cada píxel como un entero de $\{0, \ldots, 255\}$. Para llevar esos valores al intervalo $[0, 1]$, los dividimos por $255$. Solo con Python, tres bucles anidados ejecutarían $200{,}704$ divisiones escalares por separado en el intérprete. Con una biblioteca de tensores, basta la expresión `images / 255` para invocar kernels compilados de C++ o CUDA que dividen los $200{,}704$ números en paralelo en una CPU o GPU. En aprendizaje profundo operamos con tensores completos de una sola vez, en lugar de recorrer sus elementos escalares uno por uno con bucles de Python.

<!--en:39c908fa-->
En todos los frameworks modernos de aprendizaje profundo, la clase que representa los tensores sigue de cerca el diseño de `ndarray` de NumPy :cite:`Harris.Millman.Walt.ea.2020` e incorpora dos funciones fundamentales:

<!--en:123e4041-->
1. **Aceleración por hardware:** Los frameworks pueden ejecutar operaciones con tensores en GPU y en aceleradores especializados de IA, mientras que NumPy se ejecuta en CPU.

<!--en:445a944f-->
2. **Diferenciación automática:** Los frameworks registran las operaciones con tensores y calculan los gradientes automáticamente mediante retropropagación (en inglés, backpropagation) (:numref:`sec_autograd`).

<!--en:83fa9602-->
En MXNet, la clase que representa los tensores es `ndarray`. Importamos el módulo de arrays de MXNet compatible con NumPy como `mnp` (reservamos `np` para NumPy estándar), junto con `npx` (`numpy_extension`). Llamamos a `npx.set_np()` para que las operaciones con tensores sigan las reglas de NumPy.

<!--en:32babc1e-->
En PyTorch, la clase que representa los tensores es `torch.Tensor`. Importamos PyTorch (`torch`).

<!--en:c35bf960-->
En TensorFlow, la clase que representa los tensores es `tf.Tensor`. Importamos TensorFlow con su alias habitual `tf`.

<!--en:04efb4ec-->
En JAX, la clase que representa los tensores es `jax.Array`. Importamos `jax` y su interfaz de arrays compatible con NumPy, `jax.numpy`, con el alias `jnp` para esta última.

<!--en:7c5d99a4-->
## Creación de tensores

<!--en:f0c15e8f-->
### Forma

<!--en:0e43cefb-->
Un tensor organiza valores numéricos a lo largo de sus *ejes*. Un tensor con un eje es un *vector*, uno con dos ejes es una *matriz* y uno con $k > 2$ ejes es un *tensor de orden* $k^\textrm{th}$. El número de ejes es el *orden* del tensor y en el código se consulta con `ndim`. El minilote de imágenes en escala de grises de nuestro ejemplo es un tensor de orden $4^\textrm{th}$ y forma $(256, 1, 28, 28)$. El eje $0$ indica la posición de la imagen en el lote (en inglés, batch) y el eje $1$ indica el canal de color ($1$ para la escala de grises, $3$ para RGB). El eje $2$ indica la fila del píxel (posición vertical) y el eje $3$ indica la columna (posición horizontal).

<!--en:c9c043b0-->
La llamada a `arange(n)` crea un vector 1D de valores equiespaciados desde $0$ (incluido) hasta $n$ (excluido). De forma predeterminada, los tensores se crean en la memoria principal para operar con ellos en la CPU. Aquí solicitamos valores de punto flotante de 32 bits (`float32`):

<!--en:aad7421d-->
En TensorFlow, esta función se llama `tf.range`.

<!--en:06cf7339-->
Cada valor de un tensor es un *elemento*. Podemos consultar el número total de elementos de `x`, es decir, su *tamaño* (en inglés, size):

<!--en:0f848b6d-->
En PyTorch, `numel()` devuelve el número total de elementos.

<!--en:81342bbc-->
A continuación, consultamos la *forma* (en inglés, shape) del tensor con `x.shape`. El resultado es una tupla que indica la longitud de cada eje. Para el vector de 12 elementos, obtenemos la tupla `(12,)`, cuyo único componente es la longitud del vector:

<!--en:406bcdec-->
La :numref:`fig_ndarray_shapes` muestra tensores de órdenes del $0$ al $3$. Un solo número (un *escalar*) es un tensor de orden $0^\textrm{th}$ cuya forma es la tupla vacía `()`. El tamaño de cualquier tensor es el producto de las longitudes de sus ejes, que figuran en la tupla de forma ($256 \times 1 \times 28 \times 28 = 200{,}704$ para el minilote de imágenes).

<!--en:3c284b12-->
![Tensores de cero, uno, dos y tres ejes. La forma indica la longitud de cada eje. El tamaño es el producto de esas longitudes y, en estos ejemplos, vale 1, 4, 12 y 24 elementos, respectivamente.](../img/ndarray-rank-ladder.svg)

<!--en:3abedce3-->
### Tipos de datos

<!--en:38c45ac0-->
Cada tensor tiene un *tipo de datos* (`dtype`) que especifica la representación binaria de cada elemento. Los modelos de aprendizaje profundo efectúan la mayoría de sus operaciones aritméticas en punto flotante de 32 bits (`float32`, con $4$ bytes por elemento y $\approx 7$ dígitos decimales de precisión) o en formatos de 16 bits (`float16` / `bfloat16`, con $2$ bytes por elemento, véase la :numref:`sec_numerics`). Los píxeles de una imagen sin procesar suelen almacenarse como enteros sin signo de 8 bits (`uint8`, con $1$ byte por píxel para los valores de $\{0, \ldots, 255\}$). Por tanto, el minilote de $200{,}704$ píxeles ocupa $0.2\textrm{ MB}$ en `uint8` y $0.8\textrm{ MB}$ en `float32`.

<!--en:73e23848-->
MXNet usa `float32` por defecto. Para convertir el tensor a otro tipo, usamos `x.astype('int32')`.

<!--en:a05aa3d4-->
`torch.arange` usa `int64` por defecto cuando los argumentos son enteros. Para convertir el tensor a otro tipo, usamos `x.to(torch.int32)`.

<!--en:d7d18414-->
`tf.range` usa `int32` por defecto cuando los argumentos son enteros. Para convertir el tensor a otro tipo, usamos `tf.cast(x, tf.int32)`.

<!--en:80509d43-->
`jnp.arange` usa `int32` por defecto cuando los argumentos son enteros. Para convertir el tensor a otro tipo, usamos `x.astype(jnp.int32)`.

<!--en:a1451368-->
### Valores iniciales

<!--en:a73dab82-->
Las funciones `zeros` y `ones` crean tensores de cualquier forma con todos sus elementos iguales a $0$ o a $1$, respectivamente. Estos tensores se usan para sesgos o búferes:

<!--en:67eb9f20-->
Para inicializar los pesos de una red neuronal, se suele muestrear cada elemento de forma independiente a partir de una distribución de probabilidad (:numref:`sec_numerical_stability`). A continuación, generamos una matriz de $3 \times 4$ cuyos elementos se extraen de una distribución gaussiana estándar (media $0$ y desviación estándar $1$):

<!--en:9943c1e2-->
Los números aleatorios que genera una computadora son *seudoaleatorios*. Un algoritmo determinista los calcula a partir de un entero llamado *semilla* (en inglés, seed). Por eso, al volver a partir de la misma semilla se reproduce exactamente la misma secuencia. En el siguiente ejemplo, `a` y `c` coinciden, mientras que `b` es diferente:

<!--en:f3a59237-->
MXNet reinicia su generador global con `mnp.random.seed`.

<!--en:7c122650-->
PyTorch reinicia su generador global con `torch.manual_seed`.

<!--en:019626e5-->
TensorFlow restablece la semilla global con `tf.random.set_seed`.

<!--en:847f739a-->
JAX es puramente funcional y no mantiene un estado aleatorio global. Cada función aleatoria recibe una *clave* explícita del generador de números seudoaleatorios (en inglés, pseudorandom number generator, PRNG). La función `jax.random.split` genera nuevas subclaves independientes de forma determinista. En el ejemplo siguiente, `c` reutiliza `key_a` y, por tanto, reproduce los valores de `a`.

<!--en:2784729a-->
Si conocemos de antemano los valores exactos de los elementos de un tensor pequeño, podemos construirlo directamente a partir de listas anidadas de Python. Aquí creamos una matriz de $3 \times 4$. La lista exterior contiene las tres filas y cada lista interior aporta los valores de las cuatro columnas de una fila:

<!--en:d5df7d75-->
Por último, construimos el minilote sintético `images` que usaremos en los ejemplos. Tiene forma `(256, 1, 28, 28)` y tipo `uint8`, y lo llenamos con enteros aleatorios de $\{0, \ldots, 255\}$:

<!--en:61162d7f-->
## Cambio de forma e indexación

<!--en:78c24351-->
### Cambio de forma

<!--en:09daef49-->
Al llamar a `reshape`, reconfiguramos los ejes de un tensor sin cambiar el número de elementos ni su orden por filas en memoria (:numref:`fig_ndarray_reshape`). Aquí cambiamos la forma del vector `x` de 12 elementos para obtener la matriz `X` de $3 \times 4$:

<!--en:d9ea25c5-->
![Cambio de forma de un vector de 12 elementos para obtener una matriz de $3 \times 4$. Los elementos conservan su orden y llenan la matriz fila por fila.](../img/ndarray-reshape.svg)

<!--en:b9d1a50b-->
Como el tamaño total es fijo, si pasamos `-1` para una de las dimensiones, el framework determina automáticamente su longitud. Por ejemplo, podemos aplanar las imágenes del minilote de forma $(256, 1, 28, 28)$ para obtener una matriz de forma $(256, 784)$ con una imagen por fila:

<!--en:05c1e3a7-->
En TensorFlow, `reshape` es una función que se invoca como `tf.reshape(x, (-1, 4))`.

<!--en:ddcd8c3c-->
Al usar `None` como índice, insertamos en esa posición un nuevo eje de longitud $1$. En cambio, `squeeze` elimina un eje de longitud $1$:

<!--en:dae7f07d-->
En PyTorch, `image.unsqueeze(0)` también inserta un eje de longitud uno en la posición `0`.

<!--en:fef7814a-->
En TensorFlow, la función `squeeze` se invoca como `tf.squeeze`.

<!--en:5f2e805b-->
Un cambio de forma conserva el orden de los elementos y solo los reagrupa. Para intercambiar ejes, usamos otra operación. Algunas bibliotecas esperan un minilote de imágenes con el eje de los canales en la última posición, como en $(256, 28, 28, 1)$. Para pasar de la forma $(256, 1, 28, 28)$ a esa disposición, movemos el eje $1$ al final. Para obtener la *transpuesta*, indicamos los ejes originales en el nuevo orden, en este caso $(0, 2, 3, 1)$. En una matriz, la única manera de reordenar los ejes es intercambiar filas y columnas. Comparamos la transpuesta `X.T` con el resultado de un cambio de forma que da una matriz de la misma forma:

<!--en:7d9d078c-->
En PyTorch, el método que reordena todos los ejes se llama `permute`. El método `transpose(i, j)` intercambia solo los ejes `i` y `j`.

<!--en:d3fb23c4-->
En TensorFlow, `tf.transpose(x, perm)` recibe el nuevo orden de los ejes en el argumento `perm`, y `tf.transpose(X)` equivale a `X.T`.

<!--en:4cdf3ff5-->
Ambas matrices son de $4 \times 3$. Tras el cambio de forma, los valores siguen el orden $0, 1, 2, \ldots$ al leer la matriz por filas. En la transpuesta, las filas de `X` pasan a ser columnas. Como las formas coinciden, cambiar la forma cuando se quería calcular la transpuesta no produce ningún error. La siguiente capa recibe los números correctos en las posiciones equivocadas.

<!--en:38f55b42-->
### Indexación y selección de rebanadas

<!--en:48cffdf7-->
Para acceder a elementos y subtensores usamos índices enteros a partir de $0$ (los índices negativos cuentan hacia atrás desde el final) y rebanadas (en inglés, slices). Cada rebanada `start:stop` corresponde a un intervalo semiabierto que incluye `start` y excluye `stop`. Separamos con comas los índices o las rebanadas de los distintos ejes:

<!--en:9df70605-->
Observemos la diferencia de forma (:numref:`fig_ndarray_index`). Un índice entero (`X[-1]`) elimina ese eje y devuelve un vector de forma `(4,)`. En cambio, una rebanada (`X[1:3]`) conserva el eje y devuelve una matriz de forma `(2, 4)`.

<!--en:6db876ee-->
![Indexación de una matriz de $3 \times 4$. El índice entero `X[-1]` selecciona la última fila y elimina el eje 0. La forma resultante es $(4,)$. La rebanada `X[1:3]` selecciona las filas 1 y 2 y conserva el eje 0. La forma resultante es $(2, 4)$.](../img/ndarray-index-read.svg)

<!--en:2d211507-->
En el minilote de imágenes de forma $(256, 1, 28, 28)$, `images[0]` extrae la primera imagen, de forma $(1, 28, 28)$. Con `images[:32]` seleccionamos las primeras $32$ imágenes y obtenemos un tensor de forma $(32, 1, 28, 28)$. Con `images[:, 0, 14, 14]` extraemos el píxel central de cada una de las $256$ imágenes y obtenemos un vector de forma $(256,)$:

<!--en:ed556481-->
También podemos indexar un tensor con *tensores de índices enteros*. Esta operación se llama *selección por índices* (en inglés, gather). Al pasar los dos tensores 1D de enteros `rows = (0, 1, 2)` y `cols = (3, 0, 2)`, seleccionamos los elementos `(0, 3)`, `(1, 0)` y `(2, 2)`:

<!--en:2d74d7e4-->
En TensorFlow, `tf.gather(X, cols, batch_dims=1)` extrae el elemento `cols[i]` de cada fila `i` de `X`:

<!--en:5937e24b-->
De manera similar, una comparación elemento a elemento produce una *máscara booleana* (en inglés, Boolean mask) con valores `True` o `False` que podemos combinar con los operadores `&`, `|` y `~`. La expresión `X[mask]` extrae todos los elementos para los que `mask` vale `True` y los aplana en un vector 1D:

<!--en:dcd81acb-->
Como la longitud de la salida de `X[mask]` depende de los datos, la indexación con máscaras booleanas solo funciona en modo de ejecución inmediata (en inglés, eager mode). Dentro de las funciones compiladas con `jax.jit`, use `jnp.where`.

<!--en:bafd1481-->
Si queremos conservar la forma de $3 \times 4$ que tiene `X`, la expresión `where(mask, X, 0)` toma los valores de `X` en las posiciones donde `mask` vale `True` y rellena las demás posiciones con `0`:

<!--en:f0185de3-->
La :numref:`fig_ndarray_gather_mask` compara las tres selecciones. En este ejemplo, los tensores de índices seleccionan un elemento por fila. La indexación con la máscara devuelve un vector cuya longitud depende de los datos. La función `where` devuelve un tensor con la misma forma que `X`.

<!--en:e717b5a8-->
![Selección de elementos de la matriz `X` de $3 \times 4$. (a) Los tensores de índices `rows = (0, 1, 2)` y `cols = (3, 0, 2)` seleccionan un elemento de cada fila. (b) La máscara `(X > 2) & (X < 8)` extrae en un vector los cinco elementos entre $2$ y $8$. En cambio, `where` conserva la forma de `X` y escribe $0$ en las demás posiciones.](../img/ndarray-gather-mask.svg)

<!--en:57724fb4-->
### Escritura de elementos

<!--en:b6598b00-->
El diseño del framework determina si podemos sobrescribir un tensor en la misma zona de memoria (en inglés, in place):

<!--en:50b5bbc2-->
Los tensores de MXNet son *mutables*. La asignación `X[i, j] = val` sobrescribe el valor en la misma zona de memoria. Asignamos `17` a `X[1, 2]` (índice lineal $6$) y examinamos tanto `X` como `x`:

<!--en:0b9633b1-->
Los tensores de PyTorch son *mutables*. La asignación `X[i, j] = val` sobrescribe el valor en la misma zona de memoria. Además, `reshape` devolvió una *vista* (en inglés, view) que comparte el búfer original sin copiar los datos. Por eso, al modificar `X` también se modifica `x`. Asignamos `17` a `X[1, 2]` (índice lineal $6$) y examinamos tanto `X` como `x`:

<!--en:0488a7c8-->
Los tensores de TensorFlow son *inmutables*. Los parámetros entrenables se almacenan en contenedores mutables de tipo `tf.Variable` y se actualizan con `.assign()`:

<!--en:eebb9866-->
Los arrays de JAX son *inmutables*. En JAX, una actualización funcional como `X.at[1, 2].set(17)` devuelve un nuevo array y deja `X` intacto:

<!--en:11d7ab24-->
En MXNet, `x[6]` conserva el valor `6.0` porque `reshape` creó una copia en memoria.

<!--en:77417afe-->
En PyTorch, `x[6]` pasó a valer `17.` porque `reshape` devolvió una vista que comparte memoria con `x`.

<!--en:d835c242-->
Con una rebanada a la izquierda de la asignación, podemos escribir en todo un bloque a la vez:

<!--en:b10e1541-->
## Operaciones

<!--en:8b8c8f75-->
### Operaciones elemento a elemento

<!--en:6bbaa75f-->
Los operadores aritméticos binarios habituales (`+`, `-`, `*`, `/`, `**`) aplican la aritmética escalar a dos tensores de la misma forma, `x` e `y`. Cada par de elementos que ocupan la misma posición se procesa de forma independiente:

<!--en:c562e2d2-->
Las funciones matemáticas unarias, como `exp`, también se aplican elemento a elemento. En este caso se calcula $e^{x_i}$ para cada elemento de `x`:

<!--en:8ccf5103-->
Al dividir el minilote de tipo `uint8` llamado `images` por `255`, reescalamos los $200{,}704$ píxeles a la vez y el resultado se convierte automáticamente a `float32`:

<!--en:d729dbe7-->
Los operadores relacionales, como `x == y`, también actúan elemento a elemento. Devuelven un tensor booleano con el valor `True` en las posiciones donde coinciden `x` e `y` (aquí solo en el índice $1$, donde ambos valen `2.0`):

<!--en:7a68e3f5-->
Al sumar los elementos de un tensor con `sum()`, obtenemos un único escalar ($1 + 2 + 4 + 8 = 15$ para `x`). Como `True` cuenta como $1$ y `False` como $0$, al sumar la máscara booleana con `(x == y).sum()` obtenemos el número de elementos que coinciden:

<!--en:b24309b1-->
En TensorFlow usamos `tf.reduce_sum` (primero convertimos los valores booleanos con `tf.cast`).

<!--en:2b732c2e-->
### Broadcasting

<!--en:3fe4c267-->
A menudo combinamos tensores de formas *distintas*. Por ejemplo, sumamos el vector de sesgo `v`, de 4 elementos, a cada fila de la matriz `X` de $3 \times 4$:

<!--en:d3423cf8-->
Las bibliotecas de tensores aplican una regla de *broadcasting* en dos pasos sin crear copias físicas de los datos:

<!--en:caf27bbf-->
1. **Alinear las formas por la derecha:** Añadimos valores $1$ al inicio de la tupla de forma del tensor de menor orden hasta que ambas tuplas tengan la misma longitud. Dos dimensiones alineadas son compatibles si son iguales o si una de ellas vale $1$.

<!--en:7e123c16-->
2. **Expandir los ejes de longitud uno:** En cada eje de longitud $1$, repetimos los valores de forma virtual hasta igualar la longitud $k > 1$ del eje correspondiente del otro tensor, sin copiar datos en memoria. Luego aplicamos la operación elemento a elemento.

<!--en:8b7c4d65-->
Para ver cómo se expanden ambos tensores a la vez (:numref:`fig_ndarray_broadcasting`), construyamos un vector columna `a` de $3 \times 1$ y un vector fila `b` de $1 \times 2$:

<!--en:5a2b7ca2-->
![El broadcasting expande los ejes de longitud 1. Antes de la suma elemento a elemento, tanto la columna `a` de forma $(3, 1)$ como la fila `b` de forma $(1, 2)$ se expanden hasta alcanzar la forma $(3, 2)$ (las líneas discontinuas indican copias virtuales).](../img/ndarray-broadcasting.svg)

<!--en:4a389b60-->
En la suma `a + b`, la columna `a` se repite virtualmente en dos columnas y la fila `b` en tres filas. Así obtenemos la matriz de $3 \times 2$ con todas las sumas por pares $a_{i0} + b_{0j}$:

<!--en:695f8011-->
Si dos dimensiones alineadas tienen longitudes distintas y ninguna tiene longitud $1$ (como ocurre con las formas `(3, 2)` y `(2, 3)`), el broadcasting produce un error:

<!--en:76ab211e-->
Imprimimos la última línea, que resume la excepción de MXNet:

<!--en:72f2a96e-->
Imprimimos el nombre de la clase de la excepción:

<!--en:feb6393f-->
Por tanto, al restar una imagen media de forma $(28, 28)$ al tensor `images` de forma $(256, 1, 28, 28)$, el broadcasting trata la imagen media como si tuviera forma $(1, 1, 28, 28)$. En cambio, si sumamos un vector de forma $(256,)$ con un valor por imagen a las imágenes aplanadas de forma $(256, 784)$, la operación falla a menos que demos al vector forma de columna $(256, 1)$.

<!--en:e3d748fe-->
Si recibimos un mensaje de error, tenemos suerte. Las mismas reglas permiten restar etiquetas de forma $(3,)$ a predicciones de forma $(3, 1)$. Así obtenemos una matriz de $3 \times 3$ con todas las diferencias por pares cuando solo queríamos tres errores (:numref:`fig_ndarray_broadcast_bug`). Al promediar la pérdida sobre esa matriz, seguimos obteniendo un solo número. Por eso, todo parece correcto hasta que vemos que el modelo no aprende.

<!--en:348de320-->
![Broadcasting sin mensaje de error. (a) Las predicciones `y_hat` tienen forma $(3, 1)$. Al restarles las etiquetas `y` de forma $(3,)$, se obtienen las nueve diferencias por pares. Solo la diagonal (línea continua) contiene los tres errores buscados. (b) Al cambiar la forma de `y` a $(3, 1)$, la misma resta devuelve solo esos tres errores.](../img/ndarray-broadcast-bug.svg)

<!--en:51414c62-->
### Concatenación

<!--en:64c43707-->
`concatenate` (o `cat` / `concat`) une tensores uno a continuación de otro a lo largo de un eje *existente*. Las longitudes deben coincidir en cada uno de los demás ejes. Consideremos las matrices `X` e `Y` de $3 \times 4$. Con `axis=0` se apilan sus filas y se obtiene la forma `(6, 4)`, mientras que con `axis=1` se unen sus columnas y se obtiene la forma `(3, 8)`:

<!--en:a7c40ec8-->
En cambio, `stack` une tensores de la misma forma a lo largo de un eje *nuevo*. Al apilar `X` e `Y`, obtenemos un tensor de orden $3^\textrm{rd}$ cuya forma es `(2, 3, 4)` con el eje predeterminado (`axis=0`) o `(3, 4, 2)` si los apilamos a lo largo de `axis=2`:

<!--en:b21e55fe-->
## Memoria y conversión

<!--en:baec9e9b-->
### Reserva de memoria y actualizaciones en la misma memoria

<!--en:e06c866f-->
Expresiones habituales como `Y = Y + X` reservan un búfer nuevo. El nombre `Y` pasa a referirse al tensor que contiene el resultado. Con la función `id()` de Python podemos comprobar que se trata de otro objeto:

<!--en:8904224b-->
En modelos cuyos parámetros ocupan gigabytes, las reservas innecesarias desperdician ancho de banda de memoria. Además, otras referencias pueden seguir apuntando a búferes con valores desactualizados. Durante la pasada hacia adelante (en inglés, forward pass), evite sobrescribir las activaciones que la diferenciación automática aún necesita (véase la :numref:`sec_autograd`).

<!--en:bf156b68-->
En MXNet y PyTorch, la asignación a una rebanada `Z[:] = X + Y` escribe el resultado en el búfer `Z`, que ya está reservado. Por eso, `id(Z)` nunca cambia:

<!--en:3e69c8f9-->
En TensorFlow, `Z.assign(X + Y)` escribe el resultado en la misma zona de memoria que ocupa el búfer de la variable mutable de tipo `tf.Variable` llamada `Z`. Por eso, `id(Z)` conserva su valor:

<!--en:50bc6933-->
En JAX, los arrays son inmutables. Con `@jax.jit`, el compilador XLA gestiona automáticamente la reutilización de los búferes.

<!--en:b07ca996-->
Cuando ya no necesitamos el valor anterior de `X`, la asignación aumentada (en inglés, augmented assignment) `X += Y` solicita que se escriba la suma en el propio tensor `X`. Con `id(X)` comprobamos si el framework pudo hacerlo:

<!--en:b2f311d8-->
`id(X) == before` da `True` porque `X` se actualizó en la misma zona de memoria.

<!--en:e8b95dcd-->
Como `X` es un tensor inmutable, `id(X) == before` da `False`.

<!--en:8a0a218d-->
### Conversión a otros objetos de Python

<!--en:9a9b9877-->
Cuando trabajamos con bibliotecas de gráficos o de análisis de datos, es habitual convertir tensores de un framework en arrays de NumPy y viceversa. Según el framework, el resultado de la conversión comparte memoria con el original o contiene una copia de los datos:

<!--en:c84a8f6e-->
`X.asnumpy()` y `mnp.array(A)` crean cada una una copia independiente. Por eso, tras la escritura que se muestra a continuación, tanto `X[0, 0]` como `B[0, 0]` conservan sus valores.

<!--en:9ea05b86-->
En la CPU, los objetos que devuelven `X.numpy()` y `torch.from_numpy(A)` **comparten exactamente el mismo búfer de memoria**. Al modificar un elemento en ese mismo búfer, el cambio se refleja de inmediato en los objetos que lo comparten. Tras la escritura que se muestra a continuación, tanto `X[0, 0]` como `B[0, 0]` pasan a valer `100.0`.

<!--en:7c39c1e3-->
`X.numpy()` y `tf.constant(A)` crean cada una una copia independiente. Por eso, tras la escritura que se muestra a continuación, tanto `X[0, 0]` como `B[0, 0]` conservan sus valores.

<!--en:4550f68d-->
`jax.device_get(X)` devuelve un array de NumPy de solo lectura (en la CPU puede evitarse la copia) y `jax.device_put(A)` lo transfiere de vuelta al dispositivo. Como la vista de NumPy es de solo lectura, el intento de escritura que se muestra a continuación produce un `ValueError`.

<!--en:7712ee82-->
Para comprobar si `A`, `B` y `X` comparten memoria, sobrescribimos un elemento del array de NumPy con `A[0, 0] = 100` y examinamos los valores de `X[0, 0]` y `B[0, 0]`:

<!--en:bd861d87-->
Para extraer el valor de un tensor de un solo elemento (aquí, de orden $0^\textrm{th}$) como `float` o `int` de Python, por ejemplo al registrar la pérdida escalar, llamamos a `.item()`, `float()` o `int()`. Si el tensor está en la GPU, la CPU debe esperar a que terminen los kernels necesarios para obtener el valor:

<!--en:d3669e77-->
Para extraer el valor de un tensor de un solo elemento (aquí, de orden $0^\textrm{th}$) como `float` o `int` de Python, por ejemplo al registrar la pérdida escalar, podemos llamar primero a `.numpy()` y convertir el resultado con `float()` o `int()`. También podemos convertir el tensor directamente. Si el tensor está en la GPU, la CPU debe esperar a que terminen los kernels necesarios para obtener el valor:

<!--en:dd106620-->
> **Consejo: cómo explorar las API de los frameworks.** Cuando encuentre un módulo o una función que no conozca, use `dir(obj)` o el autocompletado con la tecla Tab para ver la lista de atributos disponibles. En Jupyter, use `help(fn)` o `fn?` para consultar la firma de la función y su cadena de documentación, y `fn??` para ver el código fuente en Python. Para comprobar que entiende cómo funciona, pruebe con una entrada tan pequeña que pueda calcular a mano la salida esperada.

<!--en:30ac03ff-->
## Resumen

<!--en:dbea8ceb-->
Los tensores almacenan entradas, parámetros, activaciones y gradientes como arrays de $n$ dimensiones con una forma (`shape`) y un tipo de datos (`dtype`). En el código de aprendizaje profundo operamos sobre tensores completos. Por ejemplo, reescalamos los $200{,}704$ píxeles de un minilote con una sola operación compilada (`images / 255`). Reconfiguramos los ejes con `reshape` y extraemos o modificamos subconjuntos de elementos con índices enteros, rebanadas y máscaras booleanas (`where`). Unimos tensores con `concatenate` y `stack`, y combinamos tensores de distintas formas mediante *broadcasting*, que alinea las formas por la derecha y expande los ejes de longitud uno. Por último, si los tensores son mutables, podemos actualizarlos en la misma zona de memoria (`Z[:] = ...`, `X += Y`). En caso contrario, los contenedores mutables o el compilador se encargan de reutilizar la memoria.

<!--en:2294243a-->
## Ejercicios

<!--en:04c3f832-->
1. [code] **Inferencia de la longitud de un eje al cambiar la forma.** Suponga que recibe un minilote de $n$ imágenes en escala de grises con resolución de $28 \times 28$ en un tensor de forma $(n, 1, 28, 28)$. Debe aplanar cada imagen para obtener un vector fila de $784$ valores de píxel. Compruebe con código cada una de las siguientes predicciones:
    1. Prediga la forma de la salida al cambiar la forma del minilote a `(-1, 784)` y a `(256, -1)`. Considere primero un minilote completo de $n = 256$ imágenes y después el último minilote de una época, más pequeño, con $n = 100$ imágenes. ¿Cuál de las dos formas de destino funciona para *cualquier* tamaño del lote $n$?
    1. Suponga que por error se cargaron las imágenes en formato RGB de 3 canales y que el tensor tiene forma $(n, 3, 28, 28)$. ¿Qué ocurre al cambiar su forma a `(-1, 784)`? ¿Detecta `reshape(-1, 784)` el error en el número de canales o altera sin aviso la dimensión del lote?

<!--en:f62268d4-->
2. [code] **Formas y errores silenciosos de broadcasting.** El broadcasting alinea por la derecha las tuplas que describen las formas de dos tensores.
    1. Construya dos tensores de orden $3^\textrm{rd}$, `a` y `b`, compatibles con el broadcasting. La longitud de cada eje debe diferir entre los dos tensores. Prediga a mano la forma de `a + b` y ejecute el código para comprobar su predicción.
    1. Un modelo de regresión produce una columna de predicciones `y_hat` de forma $(5, 1)$ para cinco ejemplos. El vector 1D `y`, de forma $(5,)$, contiene los valores objetivo que constituyen la verdad de referencia. Prediga la forma del residuo `y_hat - y`. A continuación, asigne a `y` los valores `[0.0, 1.0, 2.0, 3.0, 4.0]` y ejecute `y_hat = y.reshape(5, 1)` para que cada predicción coincida exactamente con su etiqueta. Calcule la media de los cuadrados de los elementos de `y_hat - y`. Explique por qué este «error cuadrático medio» es distinto de cero aunque las predicciones sean perfectas. Muestre cómo cambiar la forma de `y` (o de `y_hat`) para que cada predicción se compare solo con su propia etiqueta.

<!--en:dee00484-->
2. [code] **Formas y errores silenciosos de broadcasting.** El broadcasting alinea por la derecha las tuplas que describen las formas de dos tensores.
    1. Construya dos tensores de orden $3^\textrm{rd}$, `a` y `b`, compatibles con el broadcasting. La longitud de cada eje debe diferir entre los dos tensores. Prediga a mano la forma de `a + b` y ejecute el código para comprobar su predicción.
    1. Un modelo de regresión produce una columna de predicciones `y_hat` de forma $(5, 1)$ para cinco ejemplos. El vector 1D `y`, de forma $(5,)$, contiene los valores objetivo que constituyen la verdad de referencia. Prediga la forma del residuo `y_hat - y`. A continuación, asigne a `y` los valores `[0.0, 1.0, 2.0, 3.0, 4.0]` y ejecute `y_hat = tf.reshape(y, (5, 1))` para que cada predicción coincida exactamente con su etiqueta. Calcule la media de los cuadrados de los elementos de `y_hat - y`. Explique por qué este «error cuadrático medio» es distinto de cero aunque las predicciones sean perfectas. Muestre cómo cambiar la forma de `y` (o de `y_hat`) para que cada predicción se compare solo con su propia etiqueta.

<!--en:7d1c39d7-->
3. [code] **Límites aritméticos de los tipos de datos.** Los valores originales de los píxeles de `images` se almacenan como enteros sin signo de 8 bits (`uint8`), mientras que las capas de una red neuronal operan en punto flotante (`float32`).
    1. Prediga el resultado numérico de sumar `100` a un elemento de tipo `uint8` que vale `200` en un tensor. Compruebe su predicción con código. Explique por qué, al superar el máximo representable, la suma continúa a partir de cero. Muestre cómo aumentar la intensidad de los píxeles de la primera imagen de `images` en $100$ niveles sin desbordamiento de enteros. Puede limitar el resultado al máximo representable o convertir los valores a un tipo con mayor intervalo de representación antes de sumarlos.
    1. En el estándar IEEE 754, un número de tipo `float32` tiene $24$ bits de precisión en el significando (mantisa). Explique por qué `float32` puede representar exactamente todos los enteros consecutivos desde cero hasta $2^{24} = 16{,}777{,}216$. Compruebe con código que, al evaluar `float32(2**24) + float32(1)`, el valor se mantiene en $16{,}777{,}216$. Suponga que un bucle de entrenamiento lleva la cuenta de los ejemplos o tokens procesados en un contador escalar de tipo `float32` y suma $1$ cada vez. ¿Después de cuántos ejemplos dejará de aumentar el contador por completo? ¿Qué tipo de datos debería usar en su lugar?

<!--en:b7e3d5e9-->
4. [code] **Composición de operaciones en la misma memoria.** ● Evalúe `(A + B) * (-A / 2)` para dos tensores de tipo `float32`, `A` y `B`, que tengan la misma forma, *sin reservar memoria para ningún tensor intermedio*. Use solo los métodos de PyTorch que actualizan el tensor en la misma zona de memoria (`add_`, `div_`, `neg_`, `mul_`) o el argumento por palabra clave `out=`. Confirme que `A.data_ptr()` y `B.data_ptr()` conservan sus valores y que el resultado final coincide con el de la expresión `(A + B) * (-A / 2)` evaluada en memoria aparte. Explique por qué escribir `A[:] = A + B` *no* cumpliría el requisito de evitar toda reserva de memoria temporal.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:82846945-->
4. [code] **Composición de operaciones en la misma memoria.** ● Evalúe `(A + B) * (-A / 2)` para dos arrays de tipo `float32`, `A` y `B`, que tengan la misma forma, *sin reservar memoria para ningún array intermedio*. Use solo los operadores de asignación aumentada `+=`, `*=` y `/=` para actualizar los arrays en la misma zona de memoria. Confirme que el resultado final coincide con el de la expresión `(A + B) * (-A / 2)` evaluada en memoria aparte. Explique por qué escribir `A[:] = A + B` *no* cumpliría el requisito de evitar toda reserva de memoria temporal.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:1c47aae5-->
4. [code] **Composición de operaciones en la misma memoria.** ● Como los tensores ordinarios de TensorFlow son inmutables, cada operador aritmético reserva memoria para un tensor nuevo. Coloque dos tensores de tipo `float32`, `A` y `B`, de la misma forma, en sendos contenedores `tf.Variable`. Calcule `(A + B) * (-A / 2)` con `assign`, `assign_add` y otros métodos de las variables de modo que el resultado final quede almacenado en una de las dos. Enumere los pasos del cálculo e indique en cuáles se sigue reservando memoria para un `Tensor` temporal en el modo de ejecución inmediata. Explique por qué la ejecución inmediata no puede eliminar esos tensores temporales sin la compilación de grafos con `@tf.function`.

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:75c3d141-->
4. [code] **Composición de operaciones en la misma memoria y fusión de operaciones en el compilador.** ● Como los arrays de JAX son inmutables, en el modo de ejecución inmediata cada operación aritmética reserva memoria para un array nuevo. Escriba `(A + B) * (-A / 2)` dentro de una función de Python `f(A, B)` y cuente cuántos arrays intermedios crea la evaluación inmediata. A continuación, compile `f` con `jax.jit(f)` y examine el programa resultante en HLO con `jax.jit(f).lower(A, B).compile().as_text()` para ver cuántos kernels fusionados quedan. Compare esta ejecución compilada con una implementación en NumPy que sobrescribe `A` en la misma zona de memoria. ¿Qué reservas de memoria para arrays intermedios de la ejecución inmediata elimina `jax.jit` automáticamente? Si no se especifica `donate_argnums`, ¿cuándo necesita todavía la función compilada reservar un búfer de salida?

    *Adaptado de Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problema 35.*

<!--en:3354eba6-->
5. [code] **Bucles de Python frente a broadcasting.** ● Dados un vector 1D `a` de $200$ elementos y un vector 1D `b` de $300$ elementos, queremos calcular la matriz $D$ de $200 \times 300$ que contiene las diferencias absolutas entre todos los pares de elementos. Cada elemento de la matriz es $d_{ij} = |a_i - b_j|$.
    1. Calcule $D$ primero con dos bucles `for` anidados de Python. Luego, cambie la forma de `a` a `(200, 1)` y la de `b` a `(1, 300)` y calcule la misma matriz con una sola resta mediante broadcasting. Compruebe que ambas matrices coinciden numéricamente, mida el tiempo real de ejecución de cada método e indique el factor de aceleración.
    1. Aunque el broadcasting evita copiar las entradas `a` y `b`, la matriz de salida $D$ debe materializarse en memoria. ¿Cuántos megabytes ocupa $D$ en `float32` si `a` y `b` contienen $10{,}000$ elementos cada uno? ¿Qué conclusión extrae sobre la huella de memoria máxima de las operaciones que combinan todos los pares mediante broadcasting?

<!--en:04aaf7ed-->
[Discusiones](https://d2l.discourse.group/t/26)

<!--en:217ad141-->
[Discusiones](https://d2l.discourse.group/t/27)

<!--en:effab0b9-->
[Discusiones](https://d2l.discourse.group/t/187)

<!--en:0bdbb840-->
[Discusiones](https://d2l.discourse.group/t/17966)

<!--en:b99fff1d-->
Tensores como memoria contigua, vistas geométricas y cálculo en paralelo<br>**búferes de almacenamiento · formas y tipos de datos · vistas sin copia · broadcasting · control de la memoria**

<!--en:778c16ef-->
::: {.slide title="¿Por qué usar tensores? De los punteros de Python a los kernels paralelos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:14675fec-->
- **Escala de un lote:** Un lote de 256 imágenes de Fashion-MNIST ($28 \times 28$) contiene $200{,}704$ píxeles. Las redes modernas actualizan miles de millones de parámetros en cada paso.

<!--en:a173f09f-->
- **Listas de Python (`PyObject*`):** Seguir punteros de 8 bytes a objetos de 24 bytes dispersos en la memoria dinámica provoca fallos de caché y añade sobrecarga al bucle que ejecuta el intérprete.

<!--en:5d595ca8-->
- **Búferes contiguos de los tensores:** Los valores (`uint8`, `float32`, `bfloat16`) se almacenan uno tras otro en RAM/HBM, sin un objeto por valor. Así, un solo kernel vectorizado puede procesarlos en CPU o GPU con diferenciación automática.

<!--en:e0196559-->
::: {.slide title="Un modelo común para los tensores: búfer de almacenamiento y cabecera de metadatos"}

<!--en:c5ccffef-->
[Perspectiva de sistemas]{.kicker}

<!--en:0b79e11b-->
Cada tensor combina un **búfer de almacenamiento contiguo 1D** con una pequeña **cabecera de metadatos** (`shape`, `strides`, `offset`, `dtype`):

<!--en:27b4502e-->
- Las **vistas con strides de costo $O(1)$** crean una cabecera sobre el *mismo* búfer. Algunos ejemplos son las rebanadas como `X[1:3]`, la transpuesta, el broadcasting con $s_r = 0$ y `reshape` sobre datos contiguos cuando se admiten vistas.

<!--en:bba10d25-->
- Las **reservas de memoria de costo $O(N)$** (`X + Y`, selección por índices, selección por máscara, `cat`) escriben el resultado en un búfer nuevo.

<!--en:505a1df8-->
::: {.slide title="Ejes, orden (rango) y forma"}

<!--en:d710c13a-->
[Geometría]{.kicker}

<!--en:649036ed-->
- El **orden (rango)** es el número de ejes. La **forma** indica la longitud de cada eje y el **tamaño** es el producto de esas longitudes:
  - **Escalar 0D `()`** (p. ej., la pérdida $\mathcal{L}$) $\;\to\;$ **vector 1D `(d,)`** (sesgo $\mathbf{b}$) $\;\to\;$ **matriz 2D `(n, d)`** (pesos $\mathbf{W}$).
  - **Lote 4D de imágenes `(N, C, H, W)`:** El minilote de Fashion-MNIST del ejemplo tiene forma `(256, 1, 28, 28)` y contiene $256 \times 1 \times 28 \times 28 = 200{,}704$ píxeles.

<!--en:0239f042-->
::: {.slide title="Creación de un tensor e inspección de sus metadatos"}

<!--en:e0590469-->
[Primeros pasos]{.kicker}

<!--en:78966a08-->
- `arange(n)` reserva un único búfer contiguo para un tensor 1D de $n$ valores consecutivos $[0, 1, \ldots, n-1]$.

<!--en:d5a67abd-->
- Al depurar cualquier modelo, comprobar `.shape` (longitudes de los ejes) y el número de elementos (`.numel()` o `.size`, siempre igual a $\prod_r d_r$).

<!--en:4bb85d14-->
::: {.slide title="Efecto del tipo de datos en la precisión, el intervalo de valores y el uso de memoria"}

<!--en:f7d5e909-->
[Tipos de datos]{.kicker}

<!--en:839cbf66-->
- **`float32` (4 B):** Tipo predeterminado para los pesos maestros, los gradientes y las reducciones de la pérdida ($4\text{ GB} / 10^9$ parámetros).

<!--en:2b63bbe6-->
- **`bfloat16` (2 B):** Conserva el exponente de 8 bits de `float32` (**mismo rango dinámico**). Así se evitan los desbordamientos debidos a un exponente más corto y se reduce a la mitad el tráfico de datos en la memoria HBM al multiplicar matrices con los Tensor Core.

<!--en:95e43866-->
- **`uint8` (1 B) e `int64` (8 B):** El primero almacena de forma compacta los píxeles originales ($0\ldots 255$) y el segundo representa con exactitud los índices de clases o tokens.

<!--en:c2465420-->
::: {.slide title="Construcción determinista frente a inicialización aleatoria de pesos"}

<!--en:1580e77b-->
[Inicialización]{.kicker}

<!--en:991cb1e8-->
- **Constantes y literales:** `zeros` y `ones` reservan búferes con valores fijos para sesgos, máscaras de relleno y acumuladores. Con listas de Python se construyen pequeñas tablas de consulta.

<!--en:a87d0f07-->
- **Por qué los pesos deben ser aleatorios:** Si todas las neuronas de una capa partieran de pesos idénticos, cada una calcularía exactamente la misma activación y recibiría exactamente el mismo gradiente. El muestreo de $\mathcal{N}(0, 1)$ (`randn`) rompe la simetría.

<!--en:b4a8e734-->
::: {.slide title="Aleatoriedad reproducible: semillas y estado del PRNG" except="jax"}

<!--en:0101bb1c-->
[Reproducibilidad]{.kicker}

<!--en:f9f8aa19-->
- El entrenamiento recurre al azar al inicializar los pesos, barajar los minilotes, generar máscaras de dropout y aplicar el aumento de datos.

<!--en:f73a242e-->
- Los generadores de números seudoaleatorios (PRNG) son máquinas de estados deterministas. Al restablecer la **semilla**, se reproduce exactamente la misma secuencia de valores y se puede repetir el experimento.

<!--en:3122909d-->
- **Estado global:** El framework hace avanzar un generador con estado cada vez que se extrae un valor. Así, la semilla determina toda la secuencia posterior.

<!--en:4a47b9ac-->
::: {.slide title="Aleatoriedad reproducible: semillas y estado del PRNG" only="jax"}

<!--en:0101bb1c-2-->
[Reproducibilidad]{.kicker}

<!--en:f9f8aa19-2-->
- El entrenamiento recurre al azar al inicializar los pesos, barajar los minilotes, generar máscaras de dropout y aplicar el aumento de datos.

<!--en:f73a242e-2-->
- Los generadores de números seudoaleatorios (PRNG) son máquinas de estados deterministas. Al restablecer la **semilla**, se reproduce exactamente la misma secuencia de valores y se puede repetir el experimento.

<!--en:0a430843-->
- **Estado explícito:** JAX divide una clave `PRNGKey` explícita en subclaves sin hacer avanzar un generador global. Así, el código paralelo compilado con JIT conserva su pureza.

<!--en:7bd087ed-->
::: {.slide title="Reinterpretación de los ejes en orden por filas al cambiar la forma"}

<!--en:ceb57638-->
[Cambio de forma]{.kicker}

<!--en:6b7323fd-->
- `x.reshape(3, 4)` cambia la forma de `(12,)` a `(3, 4)` sin mover los 12 elementos (**orden por filas**, con stride $1$ entre columnas y stride $4$ entre filas).

<!--en:3e65fa0e-->
- En un tensor mutable contiguo, `reshape` solo actualiza los metadatos de forma y strides en tiempo $O(1)$ si la implementación correspondiente al framework devuelve una vista. Se crea una copia si los strides impiden representar la nueva forma como vista o si la implementación copia los datos.

<!--en:bdd8106a-->
::: {.slide title="Inferencia automática de dimensiones (-1) y ejes de longitud uno"}

<!--en:d6fe8036-->
[Cambios de forma en pipelines]{.kicker}

<!--en:89bad67a-->
- **Aplanamiento con `-1`:** `images.reshape(256, -1)` determina la longitud de cada fila, $\textrm{size}/256 = 784$. En cambio, `reshape(-1, 784)` determina el tamaño del lote y funciona también si el último lote es más pequeño.

<!--en:7f97f90a-->
- **Ejes de longitud uno (`None` / `squeeze`):** `None` inserta un eje de longitud 1 para el procesamiento por lotes o el broadcasting. `squeeze` elimina los ejes de longitud 1.

<!--en:f77a7fcb-->
::: {.slide title="Reducción del orden con índices enteros y conservación del orden con rebanadas"}

<!--en:ba434d5c-->
[Selección de subconjuntos]{.kicker}

<!--en:ed229995-->
- **La indexación con enteros elimina un eje** (el orden disminuye en 1). `X[-1]` devuelve la última fila como un vector 1D de forma `(4,)`. `images[0]` devuelve una imagen de forma `(1, 28, 28)`.

<!--en:e04a7045-->
- **La indexación con rebanadas (`start:stop`) conserva el eje** (se mantiene el orden). `X[1:3]` devuelve las filas 1 y 2 como una matriz de forma `(2, 4)`, que es una vista si el framework comparte el búfer. `images[:32]` selecciona un sublote de 32 imágenes.

<!--en:0dfef9e5-->
::: {.slide title="Repaso de conceptos: predicción de formas e identificación de vistas sin copia"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:68661989-->
Si `images` tiene forma `(256, 1, 28, 28)`, ¿qué forma tiene la salida de cada expresión y cómo utiliza la memoria?

<!--en:ed758382-->
1. `images[5]` frente a `images[5:6]`

<!--en:d73dba95-->
3. `images.reshape(256, -1)` frente a `images.reshape(-1, 784)` si el último lote de la época contiene 100 imágenes y tiene forma `(100, 1, 28, 28)`

<!--en:557b98b6-->
**Respuestas:**

<!--en:e6c6443f-->
1. `images[5]` tiene forma **`(1, 28, 28)`** (se elimina el eje 0). `images[5:6]` tiene forma **`(1, 1, 28, 28)`** (se conserva el eje 0 con longitud 1). En frameworks como PyTorch, ambas expresiones crean vistas sin copia en tiempo $O(1)$.

<!--en:d23bfc02-->
2. **`(64, 1, 14, 14)`:** Se seleccionan 64 imágenes y se toman filas y columnas alternas de cada imagen. Si el framework devuelve la rebanada como una vista, sus strides espaciales son el doble de los originales.

<!--en:3e40284d-->
3. `reshape(256, -1)` **produce un error** ($100 \times 784$ no es divisible por 256). `reshape(-1, 784)` determina correctamente la forma **`(100, 784)`**.

<!--en:8232a43c-->
::: {.slide title="Selección por índices enteros y enmascaramiento booleano en aprendizaje automático"}

<!--en:cd8888c4-->
[Indexación selectiva]{.kicker}

<!--en:e50cf724-->
- **Selección por índices enteros:** Se emparejan índices de fila y columna. En la entropía cruzada se usan estos pares para extraer la puntuación de la clase verdadera de cada ejemplo.

<!--en:be526d20-->
- **Máscara frente a `where`:** La máscara reúne los elementos seleccionados en un **vector 1D**, mientras que `where(mask, X, 0)` conserva la forma 2D para ReLU y las máscaras de atención.

<!--en:be62489c-->
::: {.slide title="Vistas y mutabilidad al escribir a través de un tensor tras cambiar su forma" only="pytorch"}

<!--en:d1c95dc0-->
[Vistas y modificación de datos]{.kicker}

<!--en:5a15ccae-->
- `X = x.reshape(3, 4)` crea una **vista** que comparte el búfer de `x`. Por eso, `X[1, 2] = 17` escribe en ese mismo búfer en la posición $1 \times 4 + 2 = 6$ y también cambia `x[6]` a `17`.

<!--en:fb7c25e6-->
::: {.slide title="Asignación en la misma memoria en tensores mutables" only="mxnet"}

<!--en:d1c95dc0-2-->
[Vistas y modificación de datos]{.kicker}

<!--en:a8143282-->
- Los índices a la izquierda de `=` indican qué elementos se sobrescriben en el búfer de `X` (`X[1, 2] = 17`, `X[:2, :] = 12`). En MXNet, `reshape` copia el búfer, por lo que `x` conserva sus valores.

<!--en:53369b52-->
::: {.slide title="Pureza funcional con arrays inmutables y .at[].set() en JAX" only="jax"}

<!--en:d1c95dc0-3-->
[Vistas y modificación de datos]{.kicker}

<!--en:41758b1c-->
- Los arrays de JAX son **inmutables**, por lo que XLA puede fusionar y diferenciar funciones puras de forma segura. Para actualizarlos se usan `X.at[1, 2].set(17)` y `X.at[:2, :].set(12)`. Dentro de `@jax.jit`, el compilador puede reutilizar el búfer para estas actualizaciones.

<!--en:52115b36-->
::: {.slide title="Tensores inmutables frente al estado mutable de tf.Variable" only="tensorflow"}

<!--en:d1c95dc0-4-->
[Vistas y modificación de datos]{.kicker}

<!--en:152e6e79-->
- En TensorFlow, los valores de tipo `tf.Tensor` son **inmutables**. Los parámetros entrenables se almacenan en contenedores mutables de tipo **`tf.Variable`** y se actualizan en la misma memoria con `.assign(...)`.

<!--en:8ab2a5ef-->
::: {.slide title="Operaciones vectorizadas elemento a elemento y promoción de tipos" except="tensorflow"}

<!--en:4823693b-->
[Cálculo elemento a elemento]{.kicker}

<!--en:7fbbfad7-->
- Las operaciones escalares (`+`, `-`, `*`, `/`, `**`, `exp`) se aplican elemento a elemento. Para una operación binaria, $c_i = f(x_i, y_i)$. La expresión `x * y` calcula el **producto de Hadamard** $\mathbf{x} \odot \mathbf{y}$, distinto del producto matricial.

<!--en:286a156e-->
- **Promoción de tipos:** Al dividir los píxeles de tipo `uint8` de `images` por `255`, se obtiene una salida de tipo `float32` con valores en $[0, 1]$ ($0.8\text{ MB}$), lista para calcular gradientes.

<!--en:74d3ac75-->
::: {.slide title="Operaciones vectorizadas elemento a elemento y promoción de tipos" only="tensorflow"}

<!--en:4823693b-2-->
[Cálculo elemento a elemento]{.kicker}

<!--en:7fbbfad7-2-->
- Las operaciones escalares (`+`, `-`, `*`, `/`, `**`, `exp`) se aplican elemento a elemento. Para una operación binaria, $c_i = f(x_i, y_i)$. La expresión `x * y` calcula el **producto de Hadamard** $\mathbf{x} \odot \mathbf{y}$, distinto del producto matricial.

<!--en:947549d3-->
::: {.slide title="Operaciones vectorizadas elemento a elemento y promoción de tipos (cont.)" only="tensorflow"}

<!--en:4823693b-3-->
[Cálculo elemento a elemento]{.kicker}

<!--en:286a156e-2-->
- **Promoción de tipos:** Al dividir los píxeles de tipo `uint8` de `images` por `255`, se obtiene una salida de tipo `float32` con valores en $[0, 1]$ ($0.8\text{ MB}$), lista para calcular gradientes.

<!--en:0324c883-->
::: {.slide title="Comparaciones booleanas y reducciones por ejes"}

<!--en:e2594c05-->
[Comparaciones y reducciones]{.kicker}

<!--en:7e7d5d4b-->
- Las **comparaciones elemento a elemento** (`x == y`, `x < y`, `x >= y`) devuelven un tensor de la misma forma que sirve de máscara booleana.

<!--en:c3244691-->
- Las **reducciones** (`sum`, `mean`, `max`) combinan los valores a lo largo de un eje o de todos los ejes. Al reducir todos los ejes, se obtiene un **tensor escalar 0D** de forma `()`.

<!--en:cb3e043e-->
- **Aciertos del lote en una llamada:** Como `True` cuenta como `1` y `False` como `0`, `(predictions == labels).sum()` cuenta las predicciones correctas sin bucles.

<!--en:0d66d82d-->
::: {.slide title="Replicación virtual sin copia de datos mediante broadcasting"}

<!--en:f09f2998-->
[Broadcasting]{.kicker}

<!--en:59a838df-->
Cuando dos formas difieren, el **broadcasting** las alinea y expande virtualmente los ejes de longitud 1 en dos pasos:

<!--en:ae8e9fd0-->
1. **Alinear las formas por la derecha** y añadir ejes de longitud `1` a la izquierda del tensor de menor orden. Así, `(3, 4)` y `(4,)` se alinean como `(3, 4)` y `(1, 4)`.

<!--en:f9ea115e-->
2. **Coincidencia o expansión:** En cada eje, las dos longitudes deben coincidir o una de ellas debe ser `1`.

<!--en:d681743b-->
**Expansión sin copia:** Al ampliar un eje de longitud 1 hasta la longitud $n$, se fija su **stride en `0`**. Así, el kernel lee la misma dirección de memoria $n$ veces sin copiar datos.

<!--en:7233882f-->
::: {.slide title="Cuándo falla el broadcasting y cuándo produce errores silenciosos"}

<!--en:bafd8aa9-->
[Riesgos del broadcasting]{.kicker}

<!--en:501f4648-->
- **Error con mensaje (`(3, 2)` + `(2, 3)`):** Las longitudes de los últimos ejes difieren ($2 \neq 3$) y ninguna es `1`.

<!--en:ce8e1df9-->
- **Error silencioso (`(B, 1)` − `(B,)` $\to$ `(B, B)`):** Al alinear las formas por la derecha, `y: (B,)` se interpreta como `(1, B)` y `y_hat - y` calcula las $B^2$ diferencias entre todos los pares de predicciones y etiquetas.

<!--en:3e6228b0-->
::: {.slide title="Unión de tensores por concatenación o apilamiento"}

<!--en:0fc2794e-->
[Combinación de tensores]{.kicker}

<!--en:fb823954-->
- **`concatenate` / `cat` une tensores a lo largo de un eje *existente* en ambos** (se conserva el orden):
  - `axis=0` apila las filas: $(3, 4) + (3, 4) \to (6, 4)$ (unión de lotes).
  - `axis=1` une las columnas: $(3, 4) + (3, 4) \to (3, 8)$ (fusión de características).

<!--en:6017a4db-->
- **`stack` crea un *nuevo* eje** (orden $+1$). Al apilar dos matrices de forma $(3, 4)$, se obtiene la forma $(2, 3, 4)$ con `axis=0` o $(3, 4, 2)$ con `axis=2`.

<!--en:64e7e7df-->
::: {.slide title="Control de la reserva de memoria mediante reasignación de nombres o actualización en la misma memoria" except="jax,tensorflow"}

<!--en:19590d36-->
[Uso eficiente de la memoria]{.kicker}

<!--en:76991d5c-->
- **Reasignación de un nombre (`Y = Y + X`):** Se guarda el resultado de `Y + X` en un **búfer nuevo** y se reasigna el nombre `Y` al tensor resultante. Cambia `id(Y)` y cada tensor temporal ocupa $4\text{ GB}$ para $10^9$ parámetros de tipo `float32`.

<!--en:f841321d-->
- **Actualización en la misma memoria (`Z[:] = X + Y` o `X += Y`):** El resultado se escribe directamente en el búfer existente (`id` se conserva). Usar esta actualización en los pasos del optimizador. Evitarla siempre en activaciones necesarias para calcular los gradientes en la pasada hacia atrás.

<!--en:071fb042-->
::: {.slide title="Control de la reserva de memoria con variables mutables y tensores inmutables" only="tensorflow"}

<!--en:19590d36-2-->
[Uso eficiente de la memoria]{.kicker}

<!--en:d8d48069-->
- **`tf.Tensor` inmutable (`Y = Y + X` o `X += Y`):** Se reserva un búfer nuevo y el nombre de Python pasa a referirse al nuevo tensor (cambia `id`).

<!--en:a24d3272-->
- **`tf.Variable` mutable (`Z.assign(X + Y)`):** Los búferes de los parámetros entrenables se actualizan en la misma memoria sin reservar espacio para una segunda copia.

<!--en:c2b4ad60-->
::: {.slide title="Control de la reserva de memoria con arrays inmutables y reutilización de búferes en XLA" only="jax"}

<!--en:19590d36-3-->
[Uso eficiente de la memoria]{.kicker}

<!--en:b0429661-->
- En el modo de ejecución inmediata de Python, tanto `Y = Y + X` como `X += Y` reservan memoria para un nuevo array de JAX. El nombre pasa a referirse al nuevo array (cambia `id`).

<!--en:eb305b4f-->
- Con **`@jax.jit`**, el compilador XLA fusiona operaciones y decide automáticamente si puede **reutilizar los búferes de entrada cuya donación se haya autorizado** cuando ya no se necesiten sus valores anteriores.

<!--en:70aaa0df-->
::: {.slide title="Interoperabilidad sin copia con NumPy y extracción de escalares de Python" only="pytorch"}

<!--en:401c0022-->
[Interoperabilidad]{.kicker}

<!--en:a0f317d9-->
- **Búfer compartido en la CPU (`X.numpy()` / `torch.from_numpy(A)`):** Los datos comparten un único búfer contiguo en la RAM (**sin copia**). Por eso, al modificar `A`, también cambian `X` y `B`.

<!--en:d54609f6-->
- **Extracción de escalares (`.item()`, `float()`):** Se convierte un tensor de 1 elemento en un número de Python. Si está en la GPU, la CPU debe esperar a que el valor esté disponible, por lo que conviene registrar los valores a intervalos.

<!--en:16897b32-->
::: {.slide title="Conversión entre tensores del framework y arrays de NumPy y extracción de escalares" only="mxnet,tensorflow"}

<!--en:401c0022-2-->
[Interoperabilidad]{.kicker}

<!--en:064f5956-->
- **Conversión a NumPy (`X.asnumpy()` / `X.numpy()`):** Se copia el contenido del búfer en un `ndarray` independiente de NumPy para trazar gráficos o trabajar con pandas o SciPy. Al modificar `A`, tanto `X` como `B` conservan sus valores.

<!--en:0d9ad65e-->
- **Extracción de escalares (`.item()`, `float()`, `int()`):** En MXNet se puede usar cualquiera de las tres llamadas. En TensorFlow se usan las dos últimas para obtener un escalar de Python a partir de un tensor de 1 elemento. Si está en la GPU, la CPU espera a que el valor esté disponible.

<!--en:ab9b3cc5-->
::: {.slide title="Vistas de NumPy sin copia y de solo lectura y extracción de escalares en JAX" only="jax"}

<!--en:401c0022-3-->
[Interoperabilidad]{.kicker}

<!--en:5dedeced-->
- **`jax.device_get(X)` / `np.asarray(X)`:** Convierte un array de JAX en un `ndarray` de NumPy. En la CPU, ambos pueden compartir memoria, por lo que JAX marca la vista de NumPy como **de solo lectura** para preservar la inmutabilidad.

<!--en:95f44065-->
- **Extracción de escalares (`.item()`, `float()`, `int()`):** Se convierte un array de 1 elemento en un número de Python y se sincroniza el sistema anfitrión con el dispositivo.

<!--en:a3bc587f-->
::: {.slide title="Resumen de vistas creadas a partir de metadatos y operaciones que reservan memoria"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:821bd817-->
| Operación | Ejemplo | Forma de la salida | Uso de memoria | Uso principal en aprendizaje profundo |

<!--en:d027a570-->
| **Cambio de forma / aplanamiento** | `images.reshape(-1, 784)` | `(256, 784)` | **Vista** ($O(1)$ si los datos son contiguos) o copia | Adaptación de tensores espaciales 4D a la entrada 2D de las capas lineales |

<!--en:e68a7ecb-->
| **Rebanada / stride** | `images[:32]`, `X[1:3]` | `(32, 1, 28, 28)` para el primer ejemplo | **Vista sin copia** ($O(1)$) si el framework admite vistas para estas rebanadas | Procesamiento por microlotes, recorte y submuestreo con stride |

<!--en:52cb6a1e-->
| **Broadcasting** | `X + b` (`(3, 4) + (4,)`) | `(3, 4)` | **Stride virtual $= 0$** | Sesgos por canal y normalización por lotes |

<!--en:3a95cfc1-->
| **Selección por índices / enmascaramiento** | `X[rows, cols]`, `X[mask]` | `(3,)`, `(k,)` | **Nuevo búfer** (copia de costo $O(k)$) | Selección del logaritmo de la probabilidad de la clase objetivo para la entropía cruzada y filtrado de elementos |

<!--en:e4936183-->
| **Concatenación / apilamiento** | `cat([X, Y], 0)`, `stack` | `(6, 4)`, `(2, 3, 4)` | **Nuevo búfer** (copia de costo $O(N)$) | Fusión de características (`axis=1`) y formación de minilotes |

<!--en:32b5a32e-->
| **Actualización en la misma memoria** | `X += Y`, `Z[:] = X + Y` | Sin cambios | **Se reutiliza el búfer** | Actualización de parámetros en cada paso del optimizador ($W \leftarrow W - \eta \nabla \mathcal{L}$) |
