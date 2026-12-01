<!--en:33d3b96b-->
# Convoluciones para imágenes

<!--en:852f5868-->
En la :numref:`sec_why-conv` dedujimos la fórmula de la capa convolucional a partir de dos principios geométricos: la equivarianza a traslaciones y la localidad. Ahora veremos qué calcula esa fórmula al aplicarla a una imagen y si el descenso de gradiente puede aprender núcleos (en inglés, kernels) útiles a partir de los datos.

<!--en:55f0a41b-->
Consideremos cómo localizar los bordes verticales que separan una región clara de otra oscura. Si al valor de cada píxel le restamos el de su vecino de la derecha ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$), obtenemos cero en el interior de las regiones uniformes, $+1$ al pasar del blanco al negro y $-1$ al volver del negro al blanco. Al deslizar el detector de dos pesos $(1, -1)$ por todas las posiciones válidas de la imagen, obtenemos un *mapa de bordes* (en inglés, edge map). En esta sección implementamos la correlación cruzada bidimensional, probamos el detector de bordes diseñado a mano y dejamos que el descenso de gradiente *aprenda* $(1, -1)$ directamente de los datos. Después mostramos cómo expresar una convolución como una sola multiplicación de matrices (*im2col*) y deducimos cómo se amplía el campo receptivo de una unidad al apilar capas.

<!--en:47958ed8-->
## Correlación cruzada

<!--en:5e4296fe-->
### La operación

<!--en:ae7e906d-->
Dejemos por ahora de lado los canales. Sea la entrada $\mathbf{X}$ una matriz de $n_\textrm{h} \times n_\textrm{w}$ y sea el núcleo $\mathbf{K}$ una matriz de $k_\textrm{h} \times k_\textrm{w}$. El núcleo define una *ventana* deslizante de forma $k_\textrm{h} \times k_\textrm{w}$. Colocamos la esquina superior izquierda de la ventana en $(i, j)$. Multiplicamos el parche de entrada que queda dentro de la ventana por $\mathbf{K}$ elemento a elemento. Sumamos los productos para obtener el elemento de salida en $(i, j)$:

<!--en:3688b38b-->
Esta es la *correlación cruzada bidimensional* de $\mathbf{X}$ con $\mathbf{K}$. La escribimos como $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ y numeramos los índices desde cero, como en el código. En la :numref:`sec_why-conv` tomamos los desplazamientos simétricamente alrededor de cero, desde $-\Delta$ hasta $\Delta$. Tomar como referencia la esquina superior izquierda solo introduce un desplazamiento fijo de $\Delta$. Así podemos usar la misma fórmula para núcleos de tamaño par, como un núcleo de $2 \times 2$ o el detector de bordes de $1 \times 2$, que carecen de píxel central.

<!--en:fa1b7da9-->
![Correlación cruzada bidimensional. El sombreado indica el primer elemento de la salida y los elementos de la entrada y del núcleo que se usan para calcularlo: $0\times0+1\times1+3\times2+4\times3=19$.](../img/correlation.svg)

<!--en:2f8e5deb-->
En la :numref:`fig_correlation` deslizamos un núcleo de $2 \times 2$ sobre una entrada de $3 \times 3$, de píxel en píxel, de izquierda a derecha y de arriba abajo. La ventana cabe por completo en cuatro posiciones, por lo que obtenemos una salida de $2 \times 2$:

<!--en:4741e012-->
La salida se reduce ligeramente en cada eje porque el núcleo debe quedar por completo dentro de la entrada. Una ventana de anchura $k$ cabe en un eje de longitud $n$ en $n - k + 1$ posiciones. Por tanto, la forma de la salida es

<!--en:12d81c14-->
Así, una entrada de $3 \times 3$ con un núcleo de $2 \times 2$ produce una salida de $2 \times 2$. Una imagen de $6 \times 8$ con un núcleo de $1 \times 2$ produce una salida de $6 \times 7$, y una imagen de Fashion-MNIST de $28 \times 28$ con un núcleo de $5 \times 5$ produce una de $24 \times 24$. Cuando queremos conservar las dimensiones espaciales, rodeamos la entrada con un marco de ceros (*relleno*; en inglés, padding). En la :numref:`sec_padding` estudiaremos el relleno junto con los strides y la dilatación.

<!--en:869d223f-->
### Implementación

<!--en:6a869f7c-->
Implementamos la :eqref:`eq_corr2d` directamente en `corr2d` con dos bucles que recorren todas las coordenadas de la salida.

<!--en:81e1f383-->
Para comprobar que `corr2d` coincide con el cálculo a mano de la :numref:`fig_correlation`, construimos el tensor de entrada `X` de $3 \times 3$ y el núcleo `K` de $2 \times 2$ y evaluamos `corr2d(X, K)`.

<!--en:f567e1b2-->
La salida reproduce el resultado de la :numref:`fig_correlation` elemento a elemento. Como vimos en la :numref:`sec_why-conv`, con la convolución en sentido matemático estricto y un núcleo volteado $\mathbf{K}'$ se aprende exactamente la misma familia de capas. Por eso seguimos la terminología habitual del aprendizaje profundo y llamamos «convolución» a la correlación cruzada.

<!--en:bfe11c62-->
## Capas convolucionales

<!--en:2cdc020d-->
### La capa

<!--en:c6371ece-->
Una capa convolucional bidimensional calcula la correlación cruzada de la entrada con un núcleo aprendido y suma un sesgo escalar. Como hicimos con los pesos de los MLP en el :numref:`chap_perceptrons`, inicializamos el núcleo con valores extraídos de $\mathcal{N}(0, 0.01^2)$ y el sesgo a cero. En el código siguiente, `Conv2D` registra ambos parámetros y llama a `corr2d` en la pasada hacia adelante (en inglés, forward pass). Una capa cuyo núcleo tiene altura $h$ y anchura $w$ se denomina capa convolucional de $h \times w$.

<!--en:29cd9061-->
A diferencia de una capa densa, una capa convolucional admite distintas resoluciones de entrada porque el número de parámetros solo depende del tamaño del núcleo. La misma capa de $2 \times 2$ (5 parámetros en total) procesa tanto el tensor `X` de $3 \times 3$ como una imagen de $6 \times 8$. Las salidas tienen formas de $2 \times 2$ y $5 \times 7$, respectivamente:

<!--en:c9e5aa07-->
### Detección de bordes

<!--en:3d9a357b-->
Probemos ahora el detector de bordes verticales de la introducción en una imagen sintética de $6 \times 8$. Las cuatro columnas centrales son negras (`0`) y las exteriores son blancas (`1`).

<!--en:68513ff0-->
Definimos el núcleo de $1 \times 2$

<!--en:eb45803b-->
En cada posición $(i, j)$, este núcleo calcula la *diferencia finita* horizontal $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$. Esta diferencia aproxima de forma discreta, salvo el signo, la derivada horizontal del brillo. Vale cero en las regiones de brillo uniforme y presenta picos donde la intensidad cambia bruscamente.

<!--en:e810b3a9-->
Calculamos la correlación cruzada de la imagen `X` de $6 \times 8$, que contiene la banda, con el núcleo de diferencia horizontal `K` de $1 \times 2$. Al evaluar `corr2d(X, K)`, obtenemos el mapa de bordes `Y` de $6 \times 7$:

<!--en:568358e4-->
Como esperábamos, `Y` vale `+1` en la frontera donde se pasa de blanco a negro, `-1` donde se pasa de negro a blanco y `0` en el resto de la imagen. Al transponer la imagen, la banda vertical pasa a ser horizontal. Si aplicamos el mismo núcleo a la imagen transpuesta, solo obtenemos ceros:

<!--en:71c591a4-->
En este ejemplo, `[1, -1]` solo responde a los bordes verticales. Para detectar de forma selectiva bordes horizontales, bordes diagonales, esquinas o texturas, necesitamos otros núcleos.

<!--en:f0af4887-->
### Aprendizaje de un núcleo

<!--en:61cacfaf-->
Es fácil diseñar `[1, -1]` a mano cuando sabemos exactamente qué característica queremos detectar. Sin embargo, nadie puede especificar a mano los miles de filtros intermedios de una red profunda. ¿Puede el descenso de gradiente recuperar el núcleo `[1, -1]` solo a partir del par de entrada y salida `(X, Y)`? Para comprobarlo, usamos la capa convolucional 2D integrada de cada framework, omitimos el sesgo e inicializamos los pesos con valores extraídos de $\mathcal{N}(0, 0.01^2)$. Minimizamos la suma de los errores cuadráticos de los 42 elementos de salida mediante 10 pasos de gradiente con una tasa de aprendizaje de $0.03$. Las capas integradas esperan tensores 4D con un eje de lote (en inglés, batch) y otro de canales (:numref:`sec_channels`), por lo que cambiamos la forma de `X` y de `Y` para incluir ambos ejes.

<!--en:c29c5d61-->
Al principio, los pesos aleatorios del núcleo son cercanos a cero. El error tiene una magnitud de aproximadamente 1 en cada uno de los 12 píxeles de borde con valor $\pm 1$, por lo que la pérdida inicial es cercana a 12. En apenas nueve pasos, la pérdida baja de 0.01. Al examinar el núcleo aprendido, comprobamos qué valores alcanzaron los pesos:

<!--en:67d25b0b-->
Cada uno de los dos elementos difiere de su valor correspondiente en `[1, -1]` en aproximadamente 0.02 o menos. El bucle no contenía información sobre los bordes. A partir de la señal de pérdida, el descenso de gradiente descubrió el filtro por sí solo. Aquí supervisamos la única capa directamente con `Y`. En una CNN profunda, la retropropagación (en inglés, backpropagation) permite aprender de extremo a extremo los núcleos de todas las capas a partir de la pérdida final de la tarea como única señal.

<!--en:0b85caf9-->
## La convolución como multiplicación de matrices

<!--en:5bdffcd7-->
Los bucles anidados de `corr2d` muestran con claridad cómo se calcula la correlación cruzada, pero recorrer la salida píxel a píxel en Python resulta demasiado lento para las cargas de trabajo reales. Una solución clásica que aún utilizan las bibliotecas consiste en expresar la correlación cruzada como una sola multiplicación de matrices de gran tamaño. Precisamente en esa operación las GPU alcanzan su máxima velocidad. Cada elemento de salida de la :numref:`fig_correlation` es el producto escalar entre el núcleo aplanado de $k_\textrm{h} k_\textrm{w}$ elementos y la ventana de entrada correspondiente, también aplanada. Extraemos las $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ ventanas de la entrada y aplanamos cada una para formar una fila de la matriz de parches. Al multiplicar esta matriz por el núcleo aplanado, calculamos toda la correlación cruzada en una sola operación. Esta forma estándar de reorganizar los datos se llama *im2col* (del inglés «image to columns», de imagen a columnas, aunque aquí usamos filas). La :numref:`fig_conv_im2col` muestra la transformación aplicada al ejemplo de la :numref:`fig_correlation`.

<!--en:107554a5-->
![La correlación cruzada de la :numref:`fig_correlation` como un solo producto de matrices. Cada una de las cuatro ventanas de entrada de $2 \times 2$ forma una fila de la matriz de parches. Al multiplicar esta matriz por el núcleo aplanado, se obtiene la salida aplanada. Las celdas sombreadas indican la primera ventana, la fila que le corresponde y el valor de salida 19. El píxel central, de valor 4, pertenece a las cuatro ventanas, por lo que aparece en todas las filas.](../img/conv-im2col.svg)

<!--en:76713479-->
La contrapartida es que necesitamos más memoria de trabajo, ya que cada píxel interior se copia en hasta $k_\textrm{h} k_\textrm{w}$ parches. Comprobemos con el ejemplo de la :numref:`fig_correlation` que este único producto de matrices da exactamente el mismo resultado que `corr2d`:

<!--en:3bcd7d8a-->
La diferencia es exactamente cero. Un solo producto de matrices reproduce el resultado de `corr2d` elemento por elemento.

<!--en:c30f2dea-->
Otra forma de obtener el mismo resultado consiste en desenrollar el *núcleo* en vez de la entrada. Así obtenemos una matriz banda dispersa $\mathbf{W}$ que multiplica la imagen aplanada. Es el equivalente exacto en 2D del panel (c) de la :numref:`fig_why_conv_weight_sharing`, donde en cada fila se repite el mismo conjunto reducido de pesos del núcleo. Al interpretar la convolución como una capa densa con esta estructura, volvemos a la deducción de la :numref:`sec_why-conv`. En los ejercicios construiremos $\mathbf{W}$ de forma explícita.

<!--en:ad4fc956-->
## Mapas de características y campos receptivos

<!--en:e7983df8-->
Una sola capa convolucional solo ve un parche del tamaño del núcleo. Para reconocer objetos enteros, en cambio, hace falta integrar información de regiones mucho más amplias. Como vimos en la :numref:`subsec_why-conv-channels`, la salida de una capa convolucional se llama *mapa de características* (en inglés, feature map). El mapa de bordes verticales `Y` es un ejemplo. Para cualquier elemento $x$ de un mapa de características, el *campo receptivo* es la región de la imagen de entrada (o de una capa anterior) cuyos valores pueden influir en $x$ durante la pasada hacia adelante. El término procede de la neurofisiología (véase :numref:`field_visual`).

<!--en:b36f221e-->
### Capas apiladas

<!--en:24a25ec4-->
En la :numref:`fig_correlation`, el elemento de salida sombreado `19` tiene un campo receptivo de $2 \times 2$ que abarca los cuatro píxeles de la esquina superior izquierda de $\mathbf{X}$. Apilemos ahora una *segunda* capa convolucional de $2 \times 2$ sobre la salida $\mathbf{Y}$ de $2 \times 2$ para obtener un solo escalar $z$. El valor de $z$ depende de los cuatro elementos de $\mathbf{Y}$, que en conjunto dependen de los nueve elementos de $\mathbf{X}$. Al apilar capas, el campo receptivo se amplía de forma gradual con la profundidad.

<!--en:f95c9394-->
¿A qué ritmo crece el campo receptivo? En cada eje, una capa convolucional de $k \times k$ abarca $k - 1$ píxeles más que un solo elemento de su entrada. Por tanto, al apilar $L$ capas con núcleos de tamaños $k_1, \ldots, k_L$, obtenemos un campo receptivo cuya longitud de lado es

<!--en:b302e3ef-->
Al apilar $L$ capas consecutivas de $3 \times 3$, cada capa aumenta en 2 píxeles la longitud del lado del campo receptivo. Así, el campo receptivo abarca $(2L + 1) \times (2L + 1)$ píxeles de entrada. Tras dos capas cubre $5 \times 5$ píxeles y tras tres, $7 \times 7$ (:numref:`fig_conv_receptive_field`). Este crecimiento lineal ofrece una ventaja que podemos aprovechar sin recurrir a núcleos enormes. Tres capas apiladas de $3 \times 3$ alcanzan el mismo campo receptivo de $7 \times 7$ que una sola capa de $7 \times 7$, con muchos menos parámetros ($3 \times 9 = 27$ pesos frente a 49 por par de canales). Además, permiten intercalar tres no linealidades en vez de una.

<!--en:39917513-->
![Campo receptivo de una unidad tras tres capas unidimensionales con núcleos de tamaño 3. Las celdas sombreadas representan las unidades de las que depende la unidad superior. Las líneas conectan cada una de ellas con sus entradas. Cada capa amplía el campo receptivo en 2 unidades hasta abarcar 7 entradas.](../img/conv-receptive-field.svg)

<!--en:48e4c9cc-->
### Campos receptivos efectivos

<!--en:77d044db-->
La longitud $r$ mide el campo receptivo *teórico*. Este abarca todos los píxeles de entrada que tienen *algún* camino hasta una unidad de salida, aunque su tamaño no indica cuánto contribuye cada píxel. Al medir directamente los gradientes respecto a la entrada, :citet:`Luo.Li.Urtasun.ea.2016` mostraron que, en el campo receptivo *efectivo*, la influencia de los píxeles disminuye con rapidez al alejarse del centro y sigue una curva de campana aproximadamente gaussiana. Esto ocurre tanto en redes sin entrenar como en redes entrenadas. En teoría, las unidades de las capas profundas pueden captar información de píxeles muy distantes entre sí, pero su sensibilidad se concentra sobre todo cerca del centro.

<!--en:eed4e2a0-->
El recuento de caminos explica la forma de campana. Una entrada en el margen del campo receptivo llega a la unidad de salida por una sola cadena de conexiones, mientras que desde la entrada central hay muchos caminos a través de las capas intermedias. La :numref:`fig_conv_rf_paths` muestra el recuento para las capas apiladas de la :numref:`fig_conv_receptive_field`. Desde la entrada central hay siete caminos hasta la unidad superior y desde cada extremo hay uno. Si todos los pesos tienen magnitudes similares, la influencia de una entrada crece con el número de caminos que la conectan con la salida.

<!--en:b92775ee-->
![Número de caminos desde cada unidad hasta la unidad superior de la :numref:`fig_conv_receptive_field` (tres capas unidimensionales con núcleos de tamaño 3). El recuento de cada celda es la suma de los recuentos de las unidades a las que envía su salida. Las celdas más oscuras tienen más caminos que las demás celdas de su capa. Las barras muestran los mismos recuentos que la fila de entrada (1, 3, 6, 7, 6, 3, 1).](../img/conv-rf-paths.svg)

<!--en:405695e8-->
La capa básica aún presenta dos limitaciones prácticas. Sin relleno, la convolución reduce la dimensión espacial en cada eje en el que el núcleo abarca más de un píxel. En esos ejes, los píxeles de los márgenes participan en menos ventanas que los del interior. Además, un solo núcleo detecta un único patrón. A continuación, en la :numref:`sec_padding`, veremos cómo controlar las dimensiones espaciales y tratar los márgenes. En la :numref:`sec_channels` estudiaremos los mapas de características con varios canales.

<!--en:30ac03ff-->
## Resumen

<!--en:92688a0c-->
Una capa convolucional calcula la correlación cruzada bidimensional al deslizar un núcleo aprendido por todas las ventanas válidas de la entrada y suma un sesgo escalar al resultado. El sencillo núcleo de diferencia finita `[1, -1]`, de $1 \times 2$, detecta bordes verticales en cualquier parte de una imagen. El descenso de gradiente recupera esos mismos pesos solo a partir de los datos de entrada y salida, del mismo modo que las CNN profundas aprenden jerarquías enteras de filtros de extremo a extremo. En la convolución matemática se voltea el núcleo. Cuando los núcleos se aprenden, ambas operaciones pueden representar las mismas funciones. Podemos calcular una convolución con una sola multiplicación de matrices (*im2col*). Al apilar $L$ capas convolucionales, el campo receptivo de cada unidad crece de forma lineal, a razón de $k_i - 1$ píxeles por eje y por capa.

<!--en:2294243a-->
## Ejercicios

<!--en:6f4ddec6-->
1. [code] **Núcleos diseñados a mano.** Diseñe algunos núcleos manualmente.
    1. Dado un vector de dirección $\mathbf{v} = (v_1, v_2)$, deduzca un núcleo que detecte bordes ortogonales a $\mathbf{v}$, es decir, bordes en la dirección $(v_2, -v_1)$.
    1. Deduzca un operador de diferencias finitas para la segunda derivada. ¿Qué estructuras de una imagen producen la respuesta de mayor magnitud al aplicar este operador?
    1. ¿Cuál es el tamaño mínimo de un núcleo para obtener una derivada de orden $d$?
    1. ¿Cómo diseñaría un núcleo de desenfoque? ¿Por qué podría interesarle usarlo?
    1. Cargue una fotografía, conviértala a un solo canal y reduzca su resolución por submuestreo hasta obtener una imagen de unos $100 \times 100$ píxeles (`corr2d` usa bucles en Python). Aplique el detector de bordes, el núcleo de desenfoque y el núcleo de nitidez «el doble de la identidad menos el desenfoque». Muestre cada resultado junto a la fotografía original. ¿Qué muestra el mapa de bordes de una fotografía que no podía mostrar el de la banda negra?

    *Adaptado del cuaderno de Jupyter ConvolutionalNetworks de [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), del curso CS231n de Stanford.*

<!--en:ec8621f8-->
2. [code] **La convolución como matriz banda.** La matriz de parches de la :numref:`subsec_conv_matmul` despliega la entrada en parches aplanados. En la construcción opuesta se desenrolla el núcleo. Sean $\mathbf{X}$ una entrada de $4 \times 4$, $\mathbf{K}$ un núcleo de $3 \times 3$ y $\textrm{vec}(\cdot)$ la operación que aplana una matriz fila por fila.
    1. Construya la matriz $\mathbf{W}$ de $4 \times 16$ que satisface $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$, donde $\mathbf{Y}$ es la correlación cruzada de $\mathbf{X}$ con $\mathbf{K}$. ¿Cuántos elementos distintos de cero tiene cada fila? ¿Cuántos valores distintos aparecen en $\mathbf{W}$?
    1. Construya $\mathbf{W}$ en código a partir de `K` y compruebe que el producto reproduce el resultado de `corr2d(X, K)`.
    1. Para una entrada de $n \times n$ y un núcleo de $k \times k$, cuente los elementos que se almacenan al representar $\mathbf{W}$ como un array denso, los elementos distintos de cero de $\mathbf{W}$ y los elementos de la matriz de parches. ¿Cómo crece cada recuento en función de $n$?
    1. Conserve el patrón de dispersidad de $\mathbf{W}$, pero asigne a cada fila sus propios $k^2$ valores. El resultado es una capa localmente conectada. En la expresión $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$, esta capa se obtiene al restringir el tensor de cuarto orden $\mathsf{V}$ de la :numref:`sec_why-conv` a una ventana de $k \times k$ desplazamientos $(a, b)$. Cada posición de salida conserva sus propios pesos hasta que se impone la equivarianza a traslaciones, que exige compartirlos. Para una entrada de $n \times n$, cuente los parámetros de esta capa, los de una capa totalmente conectada con las mismas formas de entrada y salida y los de la convolución.

    *Adaptado de [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html), del curso 11-785 de CMU.*

<!--en:54bcee26-->
3. [code] **Campo receptivo efectivo.** ● El campo receptivo teórico $r$ de esta sección delimita qué entradas *pueden* influir en una salida. El campo receptivo efectivo mide en qué grado influye realmente cada una :cite:`Luo.Li.Urtasun.ea.2016`. Apile $L$ capas convolucionales de $3 \times 3$ de un solo canal, sin relleno ni sesgo y sin aplicar ninguna no linealidad. Use la capa integrada de la :numref:`subsec_learning_kernel` en cada nivel y aplique la pila a una entrada de $32 \times 32$. Para cada elemento de cada núcleo, extraiga de forma independiente un valor de una distribución normal estándar.
    1. Para $L = 3$ y una sola realización aleatoria de los núcleos, retropropague un gradiente de valor uno desde una unidad de salida cercana al centro de la última capa hasta la entrada. Represente gráficamente la magnitud del gradiente respecto a la entrada. Compare su soporte con el campo receptivo teórico de $7 \times 7$ e indique dónde es máxima la magnitud.
    1. Para $L = 3$ y para $L = 10$, calcule la media del cuadrado del gradiente respecto a la entrada en cada posición a partir de 500 realizaciones aleatorias de los núcleos. En cada mapa promedio, sume los elementos de cada columna y normalice el perfil resultante para que sus valores sumen uno. ¿Cómo varía con la profundidad el cociente entre la desviación estándar del perfil y la longitud teórica del lado del campo receptivo, $2L + 1$?
    1. La :numref:`fig_conv_rf_paths` muestra el recuento de caminos para $L = 3$ en una dimensión. Demuestre que, para cualquier $L$, al sumar por columna los valores esperados del cuadrado del gradiente respecto a la entrada se obtiene un perfil proporcional a la convolución de $L$ copias del vector $(1, 1, 1)$. Deduzca cómo crece con $L$ la desviación estándar del perfil normalizado.

<!--en:6ab5b67c-->
4. [code] **Pasada hacia atrás de una convolución.** ● Sea $\mathbf{Y}$ la correlación cruzada de un solo canal de una entrada $\mathbf{X}$ con un núcleo $\mathbf{K}$, tal como la calcula `corr2d`. Sea $\ell$ una pérdida escalar que depende de $\mathbf{X}$ y de $\mathbf{K}$ solo a través de $\mathbf{Y}$.
    1. Deduzca $\partial \ell/\partial \mathbf{K}$ y $\partial \ell/\partial \mathbf{X}$ en función de $\partial \ell/\partial \mathbf{Y}$ siguiendo el modelo de las ecuaciones de retropropagación de la :numref:`sec_backprop`.
    1. Implemente su expresión de $\partial \ell/\partial \mathbf{K}$ sin diferenciación automática para la pérdida $\ell = \sum_{i,j} G_{ij} Y_{ij}$, donde $\mathbf{G}$ es una matriz aleatoria que se mantiene fija y tiene la misma forma que $\mathbf{Y}$. Compare el resultado con el gradiente aproximado mediante diferencias finitas centradas con un tamaño de paso de $10^{-2}$. Use una entrada `X` y un núcleo `K` pequeños y aleatorios e indique el mayor error relativo.
    1. Compruebe su expresión de $\partial \ell/\partial \mathbf{K}$ por comparación con el gradiente respecto al núcleo que se obtiene mediante diferenciación automática en el experimento de la :numref:`subsec_learning_kernel`.

    *Adaptado del capítulo 6 de [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), de Michael Nielsen, y del cuaderno de Jupyter ConvolutionalNetworks de [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), del curso CS231n de Stanford.*

<!--en:657a396a-->
[Discusiones](https://d2l.discourse.group/t/65)

<!--en:63c44b48-->
[Discusiones](https://d2l.discourse.group/t/66)

<!--en:00b73d0b-->
[Discusiones](https://d2l.discourse.group/t/271)

<!--en:b79af65b-->
[Discusiones](https://d2l.discourse.group/t/17996)

<!--en:91b0010d-->
Convoluciones para imágenes<br>**Correlación cruzada 2D · detección de bordes · núcleos aprendidos · im2col · campos receptivos**

<!--en:1d94295a-->
::: {.slide title="Detección de bordes locales en toda la imagen"}

<!--en:687ed302-->
[Motivación e idea central]{.kicker}

<!--en:05fceed0-->
- **Imagen sintética de prueba de $6 \times 8$:** Las columnas exteriores blancas (`1`) flanquean una banda vertical negra de 4 columnas (`0`).

<!--en:71e700b3-->
- **Diferencia finita horizontal:** Al deslizar $\mathbf{K} = [1, -1]$, se calcula $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$. El resultado es `+1` en los bordes de blanco a negro y `-1` en los de negro a blanco.

<!--en:957dc033-->
- **Aprendizaje frente a diseño a mano:** Las CNN profundas descubren automáticamente miles de núcleos de este tipo mediante descenso de gradiente.

<!--en:cb1045e1-->
::: {.slide title="La operación de correlación cruzada 2D"}

<!--en:17bcece5-->
[Productos internos con una ventana deslizante]{.kicker}

<!--en:8d45aae8-->
Para una matriz de entrada $\mathbf{X}$ de $n_\textrm{h} \times n_\textrm{w}$ y un núcleo $\mathbf{K}$ de $k_\textrm{h} \times k_\textrm{w}$, la correlación cruzada 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ se calcula en cada posición $(i, j)$. Allí se coloca la esquina superior izquierda de la ventana. Se multiplica el parche de entrada por el núcleo elemento a elemento y se suman los productos:

<!--en:e484380c-->
- **Anclaje en la esquina superior izquierda:** Los índices $a, b \ge 0$ empiezan en cero, como los de los arrays en el código. Así también se usan núcleos de tamaño par (por ejemplo, de $2 \times 2$ o de $1 \times 2$).

<!--en:137c0980-->
- **Elemento sombreado en la esquina superior izquierda de la salida, $(0,0)$:**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$.

<!--en:575c4aea-->
::: {.slide title="Posiciones válidas de la ventana y forma espacial de la salida"}

<!--en:7eda4531-->
[Por qué las convoluciones sin relleno reducen la cuadrícula]{.kicker}

<!--en:891243ae-->
- **Posiciones válidas de la ventana:** Una ventana de $k_\textrm{h} \times k_\textrm{w}$ cabe por completo en una cuadrícula de $n_\textrm{h} \times n_\textrm{w}$ en $n - k + 1$ posiciones por eje.

<!--en:55cc8c32-->
- **Ejemplos de formas:** $3 \times 3 \star 2 \times 2 \to 2 \times 2$ ($19, 25, 37, 43$) y $28 \times 28 \star 5 \times 5 \to 24 \times 24$

<!--en:1e3463da-->
::: {.slide title="Implementación de la correlación cruzada 2D"}

<!--en:07566992-->
[Implementación directa con bucles anidados]{.kicker}

<!--en:202aa5d3-->
La función `corr2d` reserva memoria para el tensor de salida de forma $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ y calcula cada elemento como la suma de los valores de `X[i:i+h, j:j+w] * K`:

<!--en:bef130ba-->
En cada iteración se extrae una subventana de $k_\textrm{h} \times k_\textrm{w}$ de `X`, se multiplica elemento a elemento por `K` y se suman los productos con `sum`.

<!--en:4ee9f6b1-->
::: {.slide title="Verificación de corr2d y de la equivalencia al voltear el núcleo"}

<!--en:2b0be423-->
[Correlación cruzada frente a convolución matemática]{.kicker}

<!--en:74b9b745-->
- **Núcleo $\mathbf{K}'$ volteado 180°:** Calcular la correlación cruzada con $\mathbf{K}$ equivale a calcular la convolución con $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$.

<!--en:5c8af7cd-->
- **Se aprende la misma familia de capas:** Los frameworks calculan la correlación cruzada y la llaman «convolución».

<!--en:a69e29b5-->
::: {.slide title="Construcción de un módulo de capa convolucional 2D"}

<!--en:55763603-->
[Pesos entrenables del núcleo y sesgo escalar]{.kicker}

<!--en:5b8bad24-->
La capa convolucional usa `corr2d` con una matriz de pesos entrenables de $k_\textrm{h} \times k_\textrm{w}$ (inicializados a partir de $\mathcal{N}(0, 0.01^2)$) y suma un sesgo escalar (inicializado en $0$):

<!--en:c16d97d6-->
::: {.slide title="Independencia de las capas convolucionales respecto a la resolución"}

<!--en:a7d1e48f-->
[Los mismos parámetros para cualquier tamaño de entrada]{.kicker}

<!--en:53a2bce7-->
- **Independencia respecto a $H \times W$:** Con los mismos 5 parámetros (un núcleo de $2 \times 2$ y 1 sesgo) se procesan entradas de $3 \times 3$, de $6 \times 8$ o del orden de los megapíxeles sin cambiar la forma de los pesos.

<!--en:017fec24-->
::: {.slide title="Construcción de una imagen sintética con bordes verticales"}

<!--en:896e641c-->
[Patrón binario de prueba de 6×8]{.kicker}

<!--en:0a4b456b-->
Se construye la imagen de prueba `X` de $6 \times 8$ con unos en las columnas de ambos extremos y ceros en las cuatro columnas centrales (`X[:, 2:6] = 0`):

<!--en:dfc7e3e3-->
- **Intensidad constante por tramos:** La intensidad es constante (`1` o `0`) en cada grupo de columnas ($0\text{--}1$, $2\text{--}5$ y $6\text{--}7$). Solo cambia en las transiciones $1 \to 2$ y $5 \to 6$.

<!--en:3ce31cbe-->
::: {.slide title="Aplicación del núcleo de diferencia finita horizontal"}

<!--en:b37a1029-->
[Detección de bordes verticales con K = [1, -1]]{.kicker}

<!--en:9be85019-->
La correlación cruzada de `X` con el núcleo $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ de $1 \times 2$ calcula $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$ para cada par de píxeles contiguos en una fila:

<!--en:f649cfae-->
- **Mapa de bordes con signo:** La columna 1 vale `+1` (de blanco a negro), la columna 5 vale `-1` (de negro a blanco) y las columnas interiores de las regiones uniformes valen `0`.

<!--en:e6d155be-->
::: {.slide title="Selectividad de los núcleos detectores de bordes según la orientación"}

<!--en:b525cde4-->
[Por qué un solo núcleo no puede detectar todas las orientaciones]{.kicker}

<!--en:38159de6-->
- **Sin respuesta a los bordes horizontales:** Al transponer `X` (`X.T`), los píxeles contiguos de cada fila tienen el mismo valor, por lo que $[1, -1]$ solo produce ceros.

<!--en:f0f30f76-->
- **Bancos de filtros (§{sec_channels}):** Las capas de las redes de visión aprenden filtros que se aplican en paralelo y producen canales de salida sensibles a las orientaciones horizontal, vertical y diagonal.

<!--en:b755e31b-->
::: {.slide title="Aprendizaje de un detector de bordes mediante descenso de gradiente"}

<!--en:86bbeea7-->
[Entrenamiento supervisado de una capa convolucional integrada con el par (X, Y)]{.kicker}

<!--en:a569780c-->
- **Tensores 4D del framework:** Dar a `X` y `Y` forma de tensores 4D (un ejemplo, un canal) y minimizar $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$ con una tasa de aprendizaje de $\eta = 0.03$.

<!--en:2489ce6e-->
::: {.slide title="Inspección de los pesos aprendidos del núcleo"}

<!--en:e49eaf11-->
[Por qué la pérdida inicial es cercana a 12 y el núcleo converge a [1, -1]]{.kicker}

<!--en:9cd1c645-->
- **Por qué la pérdida inicial es cercana a $12.0$:** Con pesos cercanos a cero se predice $\hat{Y} \approx 0$, de modo que el error es de aproximadamente una unidad en cada uno de los doce píxeles de borde con valor $\pm 1$ en `Y` ($12 \times 1^2 = 12$).

<!--en:04d69b68-->
- **Convergencia en 10 pasos:** A partir de los datos, el descenso de gradiente aprende automáticamente pesos cercanos a $[0.99, -0.99]$.

<!--en:3ba929d2-->
::: {.slide title="Ejecución rápida de la convolución mediante multiplicación de matrices"}

<!--en:1711f812-->
[Transformación im2col (de imagen a columnas)]{.kicker}

<!--en:a040f3d7-->
- **Una sola operación GEMM densa:** Aplanar cada ventana de $k_\textrm{h} \times k_\textrm{w}$ para formar una fila de la matriz de parches `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ y multiplicar esa matriz por $\textrm{vec}(\mathbf{K})$.

<!--en:1fb18ec4-->
- **Contrapartida:** Se alcanza la velocidad máxima de los Tensor Core de la GPU a costa de repetir los datos de entrada en la memoria de trabajo de los parches (hasta $k_\textrm{h} k_\textrm{w}\times$).

<!--en:0d757cf6-->
::: {.slide title="Formulación dual mediante el desenrollado del núcleo en una matriz banda"}

<!--en:7f0defaa-->
[Multiplicación por una matriz de pesos de Toeplitz]{.kicker}

<!--en:5898ba57-->
En lugar de desplegar la imagen de entrada en parches que repiten píxeles, se puede desenrollar el *núcleo* para formar una matriz banda dispersa $\mathbf{W}$ que multiplica el vector de entrada aplanado $\textrm{vec}(\mathbf{X})$:

<!--en:dae51741-->
- **Producto de matriz por vector:** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$, donde $\mathbf{W}$ tiene $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ filas y $n_\textrm{h} n_\textrm{w}$ columnas.

<!--en:f0e86ee3-->
- **Relación con §{sec_why-conv} y con la retropropagación:** Cada fila de $\mathbf{W}$ contiene los mismos $k_\textrm{h} k_\textrm{w}$ elementos del núcleo, desplazados a lo largo de las columnas (panel c). En la pasada hacia atrás, el gradiente respecto a $\mathbf{X}$ se obtiene al multiplicar $\mathbf{W}^\top$ por el gradiente respecto a la salida (una convolución transpuesta).

<!--en:af8cf19a-->
::: {.slide title="Mapas de características y campos receptivos a distintas profundidades"}

<!--en:4eb965f3-->
[Crecimiento lineal del campo receptivo al apilar capas]{.kicker}

<!--en:5599a6e9-->
El **campo receptivo** de una unidad es la región de la imagen de entrada original cuyos píxeles pueden influir en la activación de esa unidad durante la pasada hacia adelante:

<!--en:eba74f75-->
- **Una sola capa ($L=1$):** Un núcleo de $k_1 \times k_1$ abarca un parche de entrada de $k_1 \times k_1$.

<!--en:01c175bf-->
- **Apilamiento de $L$ capas con stride 1:** La capa $i$, con un núcleo de tamaño $k_i$, abarca en cada eje $k_i - 1$ píxeles más que un solo elemento de la capa $i-1$:
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$

<!--en:2bde5822-->
- **$L$ capas apiladas de $3 \times 3$:** Cada capa añade $3 - 1 = 2$ píxeles a la longitud del lado, que alcanza $r = 2L + 1$ ($3 \to 5 \to 7$).

<!--en:cbb9e97a-->
::: {.slide title="Ventajas de apilar capas con núcleos de 3×3 frente a usar un solo núcleo grande"}

<!--en:95e46e70-->
[Uso eficiente de los parámetros y capacidad expresiva no lineal]{.kicker}

<!--en:bd1d7cc0-->
- **Mismo campo receptivo de $7 \times 7$:** Tres capas apiladas de $3 \times 3$ ($r = 1 + 2 + 2 + 2 = 7$) abarcan el mismo parche de $7 \times 7$ que una sola capa de $7 \times 7$.

<!--en:755ac11a-->
- **Un 45 % menos de parámetros:** Se usan $3 \times 9 c^2 = 27 c^2$ pesos en lugar de $49 c^2$ para los $c$ canales.

<!--en:e3aa1086-->
- **Mayor capacidad expresiva:** Se componen **3 activaciones no lineales** en lugar de aplicar una sola (principio central del diseño de VGG en §{sec_blocks}).

<!--en:9ec83bf6-->
::: {.slide title="Campo receptivo teórico frente a campo receptivo efectivo"}

<!--en:72a52c3b-->
[Decaimiento gaussiano de la sensibilidad con la distancia al centro]{.kicker}

<!--en:33bb377d-->
- **Campo receptivo teórico ($r = 2L+1$):** Cuadro delimitador de todos los píxeles con *al menos un* camino hasta la unidad de salida

<!--en:293436eb-->
- **Teorema del límite central:** El número de caminos desde un píxel central hasta la unidad de salida crece exponencialmente con la profundidad. Desde cada esquina hay **un solo camino**.

<!--en:f47d181e-->
- **Campo receptivo efectivo (Luo et al., 2016):** La magnitud del gradiente $\partial y / \partial \mathbf{X}$ respecto a la entrada disminuye con la distancia al centro. Su perfil tiene forma de campana aproximadamente gaussiana, con desviación estándar $\sigma \propto \sqrt{L}$.

<!--en:fac792d0-->
::: {.slide title="Repaso de conceptos: correlación cruzada y campos receptivos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:8fe554e5-->
Comprobar la comprensión de las formas de salida, de `im2col` y del cálculo del tamaño del campo receptivo:

<!--en:281c7c78-->
1. **Dimensiones de la matriz de im2col:** Se aplica un núcleo de $3 \times 3$ de un solo canal a una imagen de $10 \times 10$ mediante `im2col`, sin relleno. ¿Cuál es la forma espacial de la salida? ¿Qué dimensiones exactas tienen la matriz `patches` y el vector que se obtiene al aplanar el núcleo?

<!--en:16976d18-->
2. **Profundidad para abarcar una imagen de Fashion-MNIST:** Con stride 1, ¿cuántas capas de $3 \times 3$ hay que apilar como mínimo para que el lado del campo receptivo teórico de una unidad alcance o supere el de una imagen de $28 \times 28$? ¿Cuántas se necesitan con capas de $5 \times 5$?

<!--en:ab2e0d6a-->
3. **La pérdida si la banda llega al borde de la imagen:** En el experimento con la imagen de $6 \times 8$, ¿por qué la pérdida inicial del detector de bordes verticales era de $\approx 12$? ¿Cuál sería la pérdida inicial si la banda negra llegara hasta el margen derecho (`X[:, 2:8] = 0`)?

<!--en:250d6877-->
**Respuestas:**
(1) La salida tiene forma de $(10-3+1) \times (10-3+1) = 8 \times 8$ ($64$ elementos de salida). La matriz `patches` tiene forma de $(64, 9)$ y se multiplica por el vector del núcleo, de forma $(9, 1)$.
(2) Para capas de $3 \times 3$, el mínimo se obtiene de $2L + 1 \ge 28 \implies L = 14$. Para capas de $5 \times 5$, el mínimo se obtiene de $4L + 1 \ge 28 \implies L = 7$.
(3) Cada una de las 6 filas tenía dos bordes con valores de $\pm 1$ ($6 \times 2 \times 1^2 = 12$). Si la banda negra llega hasta el margen derecho, desaparece la transición de negro a blanco de ese lado. Queda un solo borde por fila y la pérdida inicial se reduce a la mitad, a $\approx 6$.

<!--en:ba43a2dd-->
::: {.slide title="Resumen y puntos clave"}

<!--en:ce12e85f-->
[Síntesis de la sección]{.kicker}

<!--en:ebc1b04f-->
- **Correlación cruzada 2D y aprendizaje de un detector de bordes:** Se desliza $\mathbf{K}$ por todas las posiciones válidas de la ventana ($(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$). El descenso de gradiente aprende $[1, -1]$ en 10 pasos.

<!--en:09efe4f0-->
- **Multiplicación de matrices con im2col:** Se replican los datos en los parches (hasta $k_\textrm{h} k_\textrm{w}\times$) para alcanzar el throughput máximo de GEMM en la GPU.

<!--en:3af8acd0-->
- **Campos receptivos en capas apiladas:** Con capas de $3 \times 3$, el lado del campo receptivo mide $r = 1 + \sum (k_i - 1) = 2L+1$. La sensibilidad sigue un perfil gaussiano con un máximo en el centro.
