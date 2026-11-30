<!--en:e207b0fd-->
# Relleno, stride y dilatación

<!--en:2a517bb8-->
Una convolución de $k \times k$ sin relleno (en inglés, padding) reduce la entrada en $k - 1$ píxeles por eje (:numref:`sec_conv_layer`). Al pasar por diez capas de $5 \times 5$, una imagen de $240 \times 240$ se reduce a $200 \times 200$ y pierde cerca del 30 % de su área en los márgenes. Sin embargo, mantener la resolución completa en todas las capas con stride 1 plantea el problema opuesto. Cada capa de $3 \times 3$ amplía el campo receptivo de una unidad en solo dos píxeles, por lo que hacen falta más de cien capas para abarcar una imagen de $224 \times 224$. En tareas de predicción densa como la segmentación semántica, queremos *tanto* un campo de visión amplio como la resolución espacial completa, sin el costo cuadrático de usar un núcleo (en inglés, kernel) de gran tamaño.

<!--en:d0e92128-->
Tres parámetros geométricos permiten equilibrar estos objetivos. El *relleno* añade un marco alrededor de la entrada para que los núcleos puedan centrarse en los píxeles del margen y se conserven las dimensiones espaciales. Con un *stride* mayor que uno, la ventana avanza más de un píxel por paso, lo que permite submuestrear los mapas de características y acelerar el crecimiento del campo receptivo. La *dilatación* separa los pesos del núcleo para que un núcleo pequeño abarque una región más amplia a resolución completa.

<!--en:d305fe05-->
## Relleno

<!--en:4924faaf-->
### Píxeles del margen

<!--en:b78ebdc5-->
Incluso antes de que las sucesivas capas recorten el perímetro de una imagen, los píxeles cercanos al margen se aprovechan muy poco. La :numref:`img_conv_reuse` muestra cuántas ventanas deslizantes cubren cada píxel en una convolución sin relleno. Con un núcleo de $k\times k$, cualquier píxel interior que esté al menos a $k-1$ pasos de cada lado participa en $k^2$ ventanas. En cambio, un píxel del margen aparece como máximo en $k$ ventanas y uno de una esquina, en una sola. Con un núcleo de $5\times 5$, un píxel interior contribuye a 25 posiciones de salida y uno de una esquina, a una sola. Por eso, un objeto situado cerca de una esquina apenas se detecta en la capa siguiente. Sin ninguna corrección, cada capa utiliza una proporción excesiva de información del centro de la entrada.

<!--en:ab749495-->
![Número de ventanas que contienen cada píxel cuando un núcleo de $1\times 1$, $2\times 2$ o $3\times 3$ se desliza sobre una entrada grande sin relleno. Las ventanas cubren cada píxel interior $k^2$ veces y cada píxel de una esquina una sola vez. Cada celda alargada representa todos los píxeles que están a esa distancia del margen, sea cual sea su número.](../img/conv-reuse.svg)

<!--en:1bcae6d2-->
### Relleno con ceros

<!--en:c54c2692-->
La solución más sencilla consiste en rodear la entrada con un marco de píxeles adicionales (por lo general, ceros) antes de deslizar el núcleo sobre ella. Esta técnica se conoce como *relleno*. En la :numref:`img_conv_pad` añadimos una fila de ceros arriba y otra abajo, y una columna de ceros a la izquierda y otra a la derecha. Así ampliamos una entrada de $3\times 3$ hasta obtener una cuadrícula de $5\times 5$. Con este relleno, un núcleo de $2\times 2$ produce una salida de $4\times 4$ en vez de $2\times 2$. El elemento sombreado de la esquina superior izquierda de la salida combina tres ceros del relleno con el píxel de la esquina de la entrada original mediante la operación $0\times0+0\times1+0\times2+0\times3=0$.

<!--en:b2d4bab4-->
![Correlación cruzada bidimensional con un píxel de relleno con ceros por lado.](../img/conv-pad.svg)

<!--en:9bddf95d-->
Como en los frameworks de aprendizaje profundo, contamos el relleno por lado. Añadimos $p_\textrm{h}$ filas por encima de la entrada y $p_\textrm{h}$ por debajo. A izquierda y derecha añadimos $p_\textrm{w}$ columnas por lado. La entrada con relleno tiene la forma $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$ y la salida tiene la forma

<!--en:22b35f8b-->
Cada fila de relleno que añadimos arriba o abajo agrega una fila a la salida, y cada columna de relleno agrega una columna. Como el núcleo elimina $k_\textrm{h}-1$ filas y $k_\textrm{w}-1$ columnas, al fijar $p_\textrm{h}=(k_\textrm{h}-1)/2$ y $p_\textrm{w}=(k_\textrm{w}-1)/2$ conservamos exactamente la altura y la anchura de la entrada. Esta es, con diferencia, la opción más habitual en la práctica. Al apilar capas que conservan la forma, mantenemos la misma resolución espacial a cualquier profundidad. Así resulta mucho más fácil diseñar las arquitecturas de red y analizar su funcionamiento.

<!--en:ca96b71a-->
La división de $k-1$ entre dos explica por qué las CNN casi siempre usan núcleos de tamaño impar, como 1, 3, 5 o 7, con rellenos de 0, 1, 2 o 3 píxeles, respectivamente. Un núcleo de tamaño impar tiene un píxel central bien definido. Con relleno simétrico, la ventana que calcula la salida `Y[i, j]` queda centrada en el píxel de entrada `X[i, j]`, de modo que las cuadrículas de entrada y salida quedan alineadas. Si el tamaño del núcleo es par, $k_\textrm{h}-1$ es impar. En ese caso, conservar las dimensiones espaciales exige un relleno asimétrico (una fila más en un lado que en el otro) y desplaza la cuadrícula de salida medio píxel respecto a la de entrada.

<!--en:e1dd1834-->
Para comprobar en el código estas fórmulas de la forma de salida, definimos primero una función auxiliar. Las capas convolucionales integradas esperan entradas de cuatro dimensiones, con un eje de lote (en inglés, batch) y otro de canal. Por eso, `comp_conv2d` añade dos dimensiones de tamaño uno a la entrada 2D, aplica la capa y elimina del resultado las dimensiones añadidas.

<!--en:d7eff6ba-->
Con un núcleo de $3\times 3$, el relleno necesario para conservar la forma es $p = (3-1)/2 = 1$ (`padding=1` en el código). Al aplicar esta capa a una entrada de $8\times 8$, la forma espacial debería seguir siendo de $8\times 8$.

<!--en:12bf77dd-->
En Keras, `Conv2D` admite `padding='valid'` (sin relleno) o `padding='same'` (tamaño de salida $\lceil n/s \rceil$, el mismo que se obtiene con un relleno simétrico de $(k-1)/2$ por lado si el stride es 1 y $k$ es impar). Para especificar otros anchos de relleno, se usa `ZeroPadding2D` antes de la capa con `padding='valid'`. En las entradas, el eje de canales va después de los ejes espaciales, según el orden `(batch, height, width, channel)`.

<!--en:8b11f2c1-->
`nnx.Conv` usa `padding='SAME'` de forma predeterminada. También admite `'VALID'`, un entero (o una tupla con un valor por eje), `'REFLECT'` o `'CIRCULAR'`. En las entradas, el eje de canales va después de los ejes espaciales, según el orden `(batch, height, width, channel)`.

<!--en:093e8cb5-->
### Valores de relleno

<!--en:8a2b4aa3-->
El relleno con ceros supone de forma implícita que los píxeles que rodean la imagen por fuera son negros. En términos más formales, el relleno especifica una *condición de contorno* (en inglés, boundary condition), es decir, una regla que asigna valores fuera de la imagen, donde no hay mediciones. Para ver cómo afecta el relleno con ceros a la salida, tomemos una imagen uniforme de $5\times 5$ cuyos valores son todos unos y rodeémosla con un marco de ceros de un píxel de ancho. Calculemos la correlación cruzada entre la imagen con relleno y un núcleo de $3\times 3$ formado por unos mediante la función `corr2d` de la :numref:`sec_conv_layer`. Cada elemento de la salida indica cuántos píxeles de la imagen original quedan dentro de su ventana.

<!--en:ea31b813-->
En el interior, los valores de salida son iguales a 9. En los bordes bajan a 6 y en las esquinas, a 4. Aunque la imagen original es completamente uniforme, la capa ve un marco oscuro a su alrededor. En las capas siguientes, ese marco artificial se propaga hacia el interior. Estas capas pueden aprender a usarlo como una pista implícita sobre la posición. A la vez, los artefactos de borde pueden crear zonas ciegas cerca del perímetro, donde la red responde débilmente :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`. Dos alternativas habituales evitan introducir ceros. El *relleno por reflexión* (en inglés, reflect padding) refleja los píxeles al otro lado del borde de la imagen, mientras que el *relleno por replicación* (en inglés, replicate padding) repite hacia fuera los valores del borde. Con ambos métodos, una imagen de valor constante produce una salida de valor constante. Por eso se usan a menudo en redes de generación y restauración de imágenes, donde el oscurecimiento del borde aparecería directamente en los píxeles generados. Sin embargo, en las redes de clasificación, el relleno con ceros sigue siendo la opción habitual porque es sencillo y los kernels rápidos pueden aplicarlo de forma implícita sin reservar memoria para un tensor más grande con relleno.

<!--en:d3ceace8-->
## Stride

<!--en:03c515ae-->
### Convolución con stride

<!--en:27f9c895-->
Mantener una imagen de $224\times 224$ a resolución completa en toda la red resulta costoso. Cada canal contiene 50 176 posiciones espaciales por capa. Además, la red necesita muchas capas para reunir información de toda la imagen. Como cada convolución de $3\times 3$ amplía el campo receptivo de una unidad en solo dos píxeles por eje, harían falta más de 100 capas para que una sola unidad pudiera ver la imagen completa. Si desplazamos la ventana de convolución por la entrada con pasos más grandes, resolvemos ambos problemas a la vez. Así reducimos tanto la resolución espacial como la profundidad necesaria para captar el contexto global.

<!--en:e072585d-->
Hasta ahora, la ventana deslizante avanzaba de píxel en píxel hacia la derecha en cada fila y hacia abajo en cada columna. Llamamos *stride* al tamaño del paso en cada eje. Con un stride vertical $s_\textrm{h}$ y un stride horizontal $s_\textrm{w}$, la capa evalúa el núcleo solo cada $s_\textrm{h}$ filas y cada $s_\textrm{w}$ columnas. Así, el número de elementos de salida se reduce aproximadamente en un factor de $s_\textrm{h} s_\textrm{w}$. La :numref:`img_conv_stride` muestra un stride vertical de 3 y uno horizontal de 2 sobre la entrada con relleno de la :numref:`img_conv_pad`. Esta elección asimétrica facilita distinguir los dos ejes. Cada elemento sombreado de la salida tiene el color de la ventana que lo produjo. El elemento azul vale $0\times0+0\times1+1\times2+2\times3=8$ y corresponde a la ventana desplazada dos columnas a la derecha de la primera. El elemento naranja vale $0\times0+6\times1+0\times2+0\times3=6$ y corresponde a la ventana desplazada tres filas hacia abajo. Un paso de dos columnas más hacia la derecha llevaría la ventana más allá del borde derecho de la entrada con relleno. Por eso solo hay dos elementos de salida por fila.

<!--en:cc8e31e5-->
![Correlación cruzada con strides de 3 y 2 en la altura y la anchura, respectivamente. Cada elemento sombreado de la salida tiene el color de la ventana que lo produce.](../img/conv-stride.svg)

<!--en:fa2e28db-->
Para determinar la altura de salida en el caso general, observemos que la ventana parte de la fila 0 de la entrada con relleno y debe caber por completo dentro de sus $n_\textrm{h}+2p_\textrm{h}$ filas. Las filas iniciales válidas son $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ y no pueden superar el índice $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$. Si aplicamos el mismo razonamiento a la anchura, obtenemos la siguiente forma de salida

<!--en:e7574d4d-->
El término redondeado hacia abajo cuenta cuántos pasos completos puede dar la ventana desde su posición inicial, y el $+1$ cuenta esa posición. En la :numref:`img_conv_stride` obtenemos $\lfloor 3/3\rfloor+1=2$ filas y $\lfloor 3/2\rfloor+1=2$ columnas. Si fijamos $s_\textrm{h}=s_\textrm{w}=1$, recuperamos la fórmula anterior para el relleno. Cuando combinamos el stride con el relleno que conserva la forma ($2p_\textrm{h}=k_\textrm{h}-1$), la altura de salida se simplifica a $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$. Con un stride de $s$, dividimos la resolución espacial de ese eje por $s$ y redondeamos el resultado hacia arriba.

<!--en:c84b7c96-->
Una capa de submuestreo muy común en toda la familia ResNet (:numref:`sec_resnet`) es la convolución de $3\times 3$ con relleno 1 y stride 2. Al aplicarla a la entrada de $8\times 8$, ambas dimensiones espaciales se reducen a la mitad y la salida tiene una forma de $4\times 4$.

<!--en:b8c52bcd-->
Con el núcleo de este ejemplo, stride 2 y una entrada de altura y anchura pares, `padding='same'` añade una fila de relleno abajo y una columna a la derecha. Arriba y a la izquierda no añade relleno. Así, en cada eje, la ventana que produce la salida $i$ queda centrada en el píxel de entrada $2i+1$ en vez de $2i$. Si se usa `ZeroPadding2D(1)` antes de la capa con `padding='valid'`, se añade 1 píxel de relleno a cada lado.

<!--en:1fa12c06-->
El tamaño del núcleo, el relleno y el stride pueden ser distintos para la altura y la anchura. La fórmula de la forma de salida se aplica a cada eje por separado.

<!--en:1efa53f7-->
Cuando el stride coincide con el tamaño del núcleo y no hay relleno, las ventanas forman parches que no se superponen. Si el tamaño de la entrada en cada eje es múltiplo del tamaño del núcleo en ese eje, los parches cubren toda la entrada. Por ejemplo, una convolución de $16\times 16$ con stride 16 divide una imagen de $224\times 224$ en una cuadrícula de $14\times 14$ parches y proyecta cada parche a un vector con un valor por canal de salida. En los Vision Transformers, la etapa inicial (en inglés, stem) usa esta capa de *división en parches* (en inglés, patchify) para convertir cada imagen en una secuencia de tokens. Varias CNN modernas comienzan con la misma operación.

<!--en:3615417b-->
Cuando usamos los mismos valores para la altura y la anchura, omitimos los subíndices y escribimos $p$ y $s$. Salvo que se indique lo contrario, una capa convolucional usa un stride de 1 y no añade relleno ($p=0$).

<!--en:0dd739bf-->
En `nnx.Conv`, sin embargo, el valor predeterminado es `padding='SAME'`.

<!--en:1754b416-->
### El stride y el campo receptivo

<!--en:f1d9d49c-->
En la :numref:`sec_conv_layer` vimos que, con stride 1, cada capa de $k\times k$ amplía el campo receptivo en $k-1$ píxeles por eje. Así, el campo receptivo solo crece linealmente con la profundidad. El stride acelera mucho este crecimiento. Dos elementos adyacentes de la salida de una capa con stride 2 corresponden a posiciones separadas por dos píxeles en la imagen original. Por tanto, un núcleo de $3\times 3$ en la capa siguiente amplía el campo receptivo en $(3-1)\cdot 2=4$ píxeles de entrada en lugar de

<!--en:ed79abf2-->
2. En general, un solo paso en la entrada de la capa $i$ abarca $\prod_{j<i} s_j$ píxeles de la imagen original. Por tanto, si apilamos $L$ capas con tamaños de núcleo $k_i$ y strides $s_i$, el campo receptivo de una unidad de la última capa tiene una anchura de

<!--en:0575ddb9-->
donde el producto vacío para $i = 1$ vale 1 por definición. La contribución de cada capa es el alcance de su núcleo medido en píxeles de la imagen original. Si fijamos todos los strides en 1, cada término se reduce a $k_i-1$ y recuperamos el recuento lineal de la :numref:`sec_conv_layer`. El relleno no interviene en la fórmula. Determina en qué posiciones hay una salida, pero no la anchura del parche que observa cada unidad. Comparemos dos pilas de tres capas convolucionales de $3\times 3$. Con strides $(1, 1, 1)$, el campo receptivo mide $r = 1+2+2+2 = 7$ píxeles. Con strides $(2, 2, 1)$, el alcance aumenta a más del doble y llega a $r = 1+2+4+8 = 15$ píxeles.

<!--en:a1f9471a-->
Como cada stride multiplica el alcance efectivo de todas las capas posteriores, el campo receptivo crece geométricamente mientras continúa el submuestreo. Después de cinco etapas con stride 2, habituales en los clasificadores de imágenes con entradas de $224\times 224$, un solo paso en el mapa de características equivale a 32 píxeles de la entrada. Así, bastan unas pocas capas para que las unidades superiores abarquen toda la imagen.

<!--en:551ff1e1-->
## Dilatación

<!--en:6059ce21-->
### Convolución dilatada

<!--en:8bcefe89-->
Las convoluciones con stride amplían el campo receptivo a costa de la resolución espacial. Sin embargo, en algunas tareas necesitamos tanto un contexto amplio como una salida en cada píxel de la entrada. Un núcleo cuadrado mayor abarcaría una región más amplia, pero el número de parámetros y el costo de cálculo crecen de forma cuadrática con la longitud de su lado. El relleno y el stride determinan *dónde* se coloca el núcleo, mientras que la dilatación modifica la *separación entre sus posiciones de muestreo*. En una *convolución dilatada* :cite:`yu2016dilated`, los pesos adyacentes se aplican a posiciones separadas por $d$ píxeles, donde $d$ es la tasa de *dilatación*. Un núcleo de $k\times k$ con dilatación $d$ conserva sus $k^2$ pesos entrenables y tiene un *tamaño efectivo del núcleo* de

<!--en:74641642-->
píxeles en cada eje, con $d-1$ píxeles sin muestrear entre dos posiciones de muestreo consecutivas. Con $d=1$ recuperamos la convolución densa habitual. La :numref:`fig_conv_dilation` compara un núcleo de $3\times 3$ con $d=1$ y con $d=2$. Con dilatación 2, los mismos nueve pesos abarcan una región de $5\times 5$ al muestrear uno de cada dos píxeles en cada eje. El cálculo sigue requiriendo solo nueve multiplicaciones por posición de salida.

<!--en:23b2b719-->
![Un núcleo de $3\times 3$ con dilatación 1 y con dilatación 2. Con dilatación 2, sus nueve pesos abarcan una región de $5\times 5$.](../img/arch-conv-dilation.svg)

<!--en:51ef77b5-->
Un núcleo dilatado produce las mismas dimensiones de salida que un núcleo denso de tamaño $k'$. Si sustituimos $k$ por $k' = d(k-1)+1$ en la fórmula para la convolución con stride, obtenemos una única expresión para el tamaño de la salida a lo largo de un eje con cualquier combinación de relleno, stride y dilatación

<!--en:86ea3af7-->
que se aplica por separado a la altura y a la anchura con los parámetros $n$, $k$, $p$, $s$ y $d$ de cada eje. Con $d=1$ recuperamos la fórmula para la convolución con stride. Si además fijamos $s=1$ y $p=0$, volvemos a obtener $n-k+1$. Por tanto, para la entrada de $8\times 8$, un núcleo de $3\times 3$ con dilatación 2 debería producir una salida de $4\times 4$. Un núcleo denso de $5\times 5$ daría la misma forma de salida.

<!--en:91f42d5c-->
### La dilatación y el campo receptivo

<!--en:b3e58ac7-->
Con stride 1, una capa dilatada amplía el campo receptivo en $k'-1 = d(k-1)$ píxeles. Por tanto, la :eqref:`eq_receptive_field` sigue siendo válida si sustituimos cada $k_i$ por su tamaño efectivo $k'_i$. Si duplicamos la tasa de dilatación en cada capa, con $d_i = 1, 2, 4, \ldots, 2^{L-1}$, una pila de $L$ capas con núcleos de $3\times 3$ alcanza un campo receptivo de anchura $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$. El campo receptivo crece exponencialmente con la profundidad, como en la pila con submuestreo sucesivo. Con stride 1 y el relleno adecuado, cada capa dilatada conserva toda la resolución espacial de la entrada.

<!--en:f861b4b8-->
La :numref:`fig_conv_rf_towers` compara ambas estrategias. El panel (a) muestra la pila de capas con strides $(2, 2, 1)$. Las tres capas añaden $2$, $4$ y $8$ píxeles, respectivamente, al campo receptivo de la unidad superior, que abarca en total 15 píxeles de la entrada. En el panel (b), con stride 1 y dilataciones $(1, 2, 4)$, se obtiene el mismo campo receptivo de 15 píxeles. El patrón de conexiones entre la unidad superior y la entrada es idéntico. La única diferencia es la densidad espacial. La pila con stride conserva solo una de cada cuatro posiciones espaciales, mientras que la pila con dilatación las evalúa todas. De hecho, sin relleno y con pesos compartidos, obtenemos la salida de la pila con stride al tomar uno de cada cuatro elementos de la salida de la pila con dilatación. Esta relación se mantiene incluso si aplicamos una función no lineal elemento a elemento después de cada capa. Por eso, las convoluciones dilatadas resultan especialmente útiles en tareas de *predicción densa* como la segmentación semántica, donde debemos asignar una etiqueta de clase a cada píxel a partir de una región amplia de su entorno :cite:`yu2016dilated`. La contrapartida es el mayor costo de cálculo y memoria, porque cada capa debe procesar mapas de características a resolución completa. Una alternativa es usar strides para el submuestreo y recuperar después la resolución espacial con capas de sobremuestreo cuyos pesos se aprenden, como la convolución transpuesta de la :numref:`sec_transposed_conv`.

<!--en:5f14ab5c-->
![Campo receptivo de la unidad superior de tres capas apiladas con núcleos de tamaño 3 en una dimensión. Las celdas representan las posiciones que evalúa cada capa. Las celdas sombreadas indican de qué posiciones depende la unidad superior y las líneas indican las posiciones de muestreo del núcleo. (a) Con strides 2, 2 y 1, la capa 1 conserva una de cada dos posiciones y las capas 2 y 3, una de cada cuatro. (b) Con stride 1 y dilataciones 1, 2 y 4, cada capa conserva todas las posiciones. Ambas unidades superiores abarcan los mismos 15 píxeles de la entrada.](../img/conv-rf-towers.svg)

<!--en:282a444e-->
Hasta aquí, en todos los ejemplos de esta sección aplicamos un solo núcleo a una entrada de un solo canal. Las imágenes reales contienen varios canales de color y una capa oculta puede detectar decenas o cientos de patrones distintos a la vez. En la :numref:`sec_channels` veremos cómo usar varios canales tanto en la entrada como en la salida.

<!--en:30ac03ff-->
## Resumen

<!--en:68ea0e27-->
Sin relleno, una convolución reduce la entrada en $k-1$ píxeles por eje. Los píxeles del borde aparecen en muchas menos ventanas que los del interior. Si el núcleo es de tamaño impar, añadir $(k-1)/2$ píxeles de relleno a cada lado de la entrada conserva su forma y mantiene la ventana de cada elemento de salida centrada en el píxel de entrada correspondiente. Sin embargo, el relleno con ceros introduce una condición de contorno que las capas profundas pueden detectar. Con un stride $s > 1$, solo se evalúa una de cada $s$ posiciones de la ventana por eje. Así, la resolución espacial y el costo de cálculo se reducen aproximadamente en un factor de $s$ por eje. Al repetir este submuestreo, el campo receptivo de las capas superiores crece geométricamente. Por último, la dilatación $d$ separa los pesos del núcleo de modo que este abarca $d(k-1)+1$ píxeles por eje. Al duplicar la dilatación en cada capa, el campo receptivo crece exponencialmente a resolución completa sin añadir parámetros. La :eqref:`eq_conv_output_shape` reúne los tres mecanismos en una sola fórmula para la forma de la salida.

<!--en:2294243a-->
## Ejercicios

<!--en:a4611816-->
1. [code] **Relleno en espejo.** El relleno en espejo, también llamado relleno por reflexión, extiende un tensor al reflejar sus elementos respecto al borde sin repetir el elemento del borde. Al añadir un elemento a cada lado del vector $(1, 2, 3)$ de esta manera, se obtiene $(2, 1, 2, 3, 2)$.
    1. Implemente el relleno en espejo de un elemento por lado para un tensor bidimensional y compruebe el resultado a mano con un tensor de $3 \times 3$ cuyos elementos sean todos distintos.
    1. Repita el cálculo de la :numref:`subsec_padding_values` con relleno en espejo en lugar de relleno con ceros y explique el resultado.
    1. Considere la rampa de $5\times 5$ definida por $x_{ij} = j$ y el núcleo de $3\times 3$ cuyos elementos valen todos $\frac{1}{9}$. Demuestre que en el interior la salida coincide con la entrada. Calcule los valores de salida de la primera y la última columna tanto con relleno con ceros como con relleno en espejo. Encuentre una forma de rellenar la entrada que reproduzca la rampa exactamente.

<!--en:5b3a3c91-->
2. **Dilatación y efecto de rejilla.** Una red apila cuatro convoluciones de $3 \times 3$ con stride 1. Con la secuencia de dilataciones $(1, 2, 4, 8)$, que duplica la dilatación en cada capa, un elemento de salida tiene un campo receptivo de lado $31$. Compare esta secuencia con la secuencia constante $(4, 4, 4, 4)$.
    1. Use la :eqref:`eq_receptive_field` para calcular el campo receptivo de la secuencia constante. Sustituya el tamaño de cada núcleo por su tamaño efectivo.
    1. Para cada secuencia, determine de qué píxeles del campo receptivo depende realmente la salida y cuéntelos. Se dice que una secuencia presenta *efecto de rejilla* cuando la salida depende solo de los píxeles de una rejilla dispersa dentro del campo receptivo.
    1. Dé una razón por la que el efecto de rejilla perjudica las tareas de predicción densa, como la segmentación.
    1. ● Enuncie una condición sobre las dilataciones $d_1, \ldots, d_L$ de una pila de convoluciones de $3 \times 3$ con stride 1 que garantice que la salida dependa de todos los píxeles de su campo receptivo. Demuestre que la condición es suficiente.

<!--en:47f1579b-->
3. **Strides frente a dilataciones.** Considere las dos pilas de capas unidimensionales de la :numref:`fig_conv_rf_towers`. Ambas usan los mismos núcleos $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ de tamaño 3, sin relleno, y aplican una no linealidad elemento a elemento después de cada capa.
    1. Exprese la salida de cada pila en la posición $i$ en función de la entrada. Demuestre que la salida de la pila con stride en la posición $i$ coincide con la salida de la pila con dilatación en la posición $4i$.
    1. Para una entrada de longitud $n$, cuente las multiplicaciones que requiere cada pila sin tener en cuenta el borde.
    1. Generalice el resultado del primer apartado. ¿Con qué dilataciones se reproduce una pila con strides $s_1, \ldots, s_L$?

<!--en:f87c6e0f-->
4. **Formas de salida en una etapa inicial.** Una imagen de $224\times 224$ pasa por una etapa inicial de cuatro capas. La primera es una convolución de $7\times 7$ con 3 píxeles de relleno por lado y stride 2. La segunda es una convolución de $3\times 3$ con 1 píxel de relleno por lado y stride 2. Las dos últimas son convoluciones de $3\times 3$ con 1 píxel de relleno por lado y stride 1.
    1. Indique la altura de la salida de cada capa.
    1. Use la :eqref:`eq_receptive_field` para calcular el campo receptivo de una unidad de la última capa. ¿Qué fracción de la anchura de la imagen abarca ese campo?
    1. Sustituya las dos primeras capas por la capa de división en parches de esta sección, una sola convolución de $4\times 4$ con stride 4 y sin relleno. Vuelva a indicar la altura de la salida y el campo receptivo. ¿Siguen solapándose las ventanas vecinas de la primera capa?

<!--en:9c565944-->
[Discusiones](https://d2l.discourse.group/t/67)

<!--en:da98f5a3-->
[Discusiones](https://d2l.discourse.group/t/68)

<!--en:5f479630-->
[Discusiones](https://d2l.discourse.group/t/272)

<!--en:3dee25a1-->
[Discusiones](https://d2l.discourse.group/t/17997)

<!--en:6d38b3e3-->
Relleno, stride y dilatación<br>**control de los bordes · submuestreo espacial · alcance de los núcleos dilatados · crecimiento del campo receptivo**

<!--en:3dea6ae0-->
::: {.slide title="Tres dilemas geométricos de las convoluciones básicas"}

<!--en:bf18c1e6-->
[Motivación y compromisos espaciales]{.kicker}

<!--en:3bb2a0d7-->
- **Pérdida en los márgenes $\to$ relleno ($p$):** Diez capas de $5 \times 5$ sin relleno reducen una imagen de $240 \times 240$ a $200 \times 200$ (se pierde cerca del 30 % de su área). Con un relleno de $p = (k-1)/2$ se conserva la resolución.

<!--en:70fb56da-->
- **Crecimiento lineal lento del campo receptivo $\to$ stride ($s$):** Con núcleos de $3 \times 3$ y stride 1, se necesitan $>110$ capas para abarcar una imagen de $224 \times 224$. Al usar repetidamente un stride $s > 1$, el alcance crece geométricamente.

<!--en:bc39ba1f-->
- **Contexto a resolución completa $\to$ dilatación ($d$):** La distancia entre posiciones de muestreo consecutivas del núcleo pasa a ser de $d$ píxeles sin añadir parámetros.

<!--en:f589c777-->
::: {.slide title="Por qué las convoluciones sin relleno muestrean menos veces los píxeles cercanos al margen"}

<!--en:9339a7d9-->
[Aprovechamiento de los píxeles del margen]{.kicker}

<!--en:06442400-->
Incluso en una sola capa de $k \times k$ sin relleno, los píxeles cercanos al borde de la imagen aparecen en muchas menos ventanas deslizantes que los del interior:

<!--en:4eb9a971-->
- **Diferencia entre el interior y las esquinas:** Cada píxel interior a una distancia $\ge k-1$ del margen aparece en $k^2$ ventanas ($25$ ventanas para un núcleo de $5 \times 5$). Un píxel del margen aparece como máximo en $k$ ventanas y un píxel de esquina, en **una sola ventana**.

<!--en:6d4d3d27-->
- **Sesgo acumulativo hacia el centro:** Al apilar capas convolucionales sin relleno, el peso de la información cercana al perímetro de la imagen disminuye exponencialmente.

<!--en:f3365d64-->
::: {.slide title="Conservación de los márgenes y de las dimensiones de salida mediante relleno con ceros"}

<!--en:0d99853e-->
[Relleno simétrico por lado]{.kicker}

<!--en:117a0d0a-->
Se añaden $p_\textrm{h}$ filas de ceros tanto arriba como abajo y $p_\textrm{w}$ columnas de ceros tanto a la izquierda como a la derecha. Así, la cuadrícula efectiva de entrada se amplía a $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$:

<!--en:977dd02e-->
- **Relleno que conserva la forma («same»):** Con $p_\textrm{h} = (k_\textrm{h}-1)/2$ y $p_\textrm{w} = (k_\textrm{w}-1)/2$ se compensa la reducción de $k - 1$ píxeles por eje y la salida conserva la forma $n_\textrm{h} \times n_\textrm{w}$.

<!--en:5646658d-->
- **Ejemplo (entrada de $3 \times 3$, $p=1$, núcleo de $2 \times 2$):** El relleno amplía la entrada ($3 \times 3 \to 5 \times 5$) y la salida pasa a ser de $4 \times 4$ en lugar de $2 \times 2$.

<!--en:93818bda-->
::: {.slide title="Por qué los núcleos de convolución casi siempre tienen tamaño impar"}

<!--en:bb86dc3f-->
[Alineación de las cuadrículas con relleno simétrico]{.kicker}

<!--en:7b285dec-->
- **Tamaño impar $k \in \{1, 3, 5, 7\}$:** Como $k - 1$ es par, con $p = (k-1)/2$ se añade el mismo relleno a ambos lados y cada ventana queda centrada en el píxel de entrada $(i, j)$ correspondiente.

<!--en:6e568516-->
- **Dificultad con un tamaño $k$ par:** Como $k - 1$ es impar, conservar la forma exige un relleno asimétrico ($p_{\textrm{left}} \ne p_{\textrm{right}}$) y las coordenadas se desplazan medio píxel entre capas.

<!--en:557484f9-->
::: {.slide title="Comprobación con código de que el relleno conserva la forma"}

<!--en:5c731266-->
[Función auxiliar para añadir los ejes de lote y canal]{.kicker}

<!--en:62ed7b52-->
Las capas convolucionales 2D integradas requieren tensores 4D con ejes de lote y canal. La función auxiliar `comp_conv2d` añade dos dimensiones de tamaño uno a una matriz 2D de forma $(H, W)$, una para el lote y otra para el canal. Tras aplicar la capa, devuelve la salida espacial 2D:

<!--en:ced56228-->
::: {.slide title="El marco oscuro que crea el relleno con ceros en el borde de la imagen"}

<!--en:7fd77227-->
[Pista implícita de posición frente al relleno por reflexión o por replicación]{.kicker}

<!--en:aac66a79-->
- **Oscurecimiento del borde de la imagen ($9 \to 6 \to 4$):** El relleno con ceros crea un marco oscuro artificial que revela la posición espacial absoluta a las capas profundas.

<!--en:35f2275d-->
- **Solución para redes generativas:** El relleno por reflexión o por replicación conserva la intensidad constante hasta el borde de la imagen.

<!--en:df9ca757-->
::: {.slide title="Submuestreo de la cuadrícula con convoluciones de stride mayor que uno"}

<!--en:29df5332-->
[Avance de la ventana deslizante en pasos de s > 1 píxeles]{.kicker}

<!--en:b707d505-->
En vez de evaluar el núcleo en cada píxel ($s = 1$), se usan un stride vertical $s_\textrm{h}$ y un stride horizontal $s_\textrm{w}$. Así, la ventana avanza $s_\textrm{h}$ filas por paso vertical y $s_\textrm{w}$ columnas por paso horizontal:

<!--en:1a429866-->
- **Ejemplo ($s_\textrm{h} = 3$, $s_\textrm{w} = 2$ en una entrada de $3 \times 3$ con relleno):**
  - Ventana inicial en la esquina superior izquierda (gris): $0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$.
  - A 2 columnas a la derecha de la ventana inicial (azul): $0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$.
  - A 3 filas por debajo de la ventana inicial (naranja): $0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$.

<!--en:e66b8254-->
- **Ahorro de cálculo:** Si en cada eje se evalúa una de cada $s$ posiciones, el número de activaciones de salida y de operaciones de multiplicación y suma se reduce aproximadamente en un factor de $s_\textrm{h} s_\textrm{w}$.

<!--en:9dd2c78f-->
::: {.slide title="Deducción de la fórmula de la forma de salida con stride"}

<!--en:03440481-->
[Recuento de pasos válidos más la posición inicial]{.kicker}

<!--en:aaa04f58-->
- **Recuento de pasos:** Una vez situada la primera ventana de tamaño $k$ en el índice $0$, los $n + 2p - k$ píxeles restantes permiten dar $\lfloor (n+2p-k)/s \rfloor$ pasos de tamaño $s$.

<!--en:1319c338-->
- **Con relleno «same» ($2p = k - 1$):** La fórmula se simplifica a $h_\textrm{o} = \lceil n / s \rceil$. La resolución en ese eje se divide por $s$ y el resultado se redondea hacia arriba.

<!--en:b3420b9f-->
::: {.slide title="Submuestreo con stride en el código y en los patrones de diseño"}

<!--en:1987095f-->
[Tres configuraciones habituales de relleno y stride]{.kicker}

<!--en:c6bd4b18-->
- **Tres configuraciones habituales:** Conservar la resolución ($k=3, p=1, s=1$), reducirla a la mitad al pasar de una etapa a la siguiente ($k=3, p=1, s=2$) o dividir la entrada en parches sin solapamiento, uno por token ($p=0, s=k$).

<!--en:02004b37-->
::: {.slide title="Crecimiento geométrico del campo receptivo con stride"}

<!--en:648e90dc-->
[Cómo los primeros strides multiplican el alcance de todos los núcleos posteriores]{.kicker}

<!--en:67c223c5-->
- **Factor multiplicativo acumulado $\prod_{j < i} s_j$:** El stride de cada capa multiplica el alcance espacial de todas las capas posteriores. Este factor es independiente del relleno $p$.

<!--en:438b240d-->
- **Alcance lineal frente a geométrico:** Tres capas de $3 \times 3$ alcanzan un campo receptivo de anchura $r = 7$ con $s=(1,1,1)$ y de anchura $r = 15$ con $s=(2,2,1)$.

<!--en:305a4fe8-->
::: {.slide title="Mayor alcance con convoluciones dilatadas de stride 1"}

<!--en:bb3c4876-->
[Separación entre posiciones de muestreo del núcleo según la tasa de dilatación d]{.kicker}

<!--en:1b40ed45-->
Cuando una tarea exige un campo receptivo amplio *sin* perder resolución espacial (p. ej., la segmentación semántica píxel a píxel), la **dilatación** deja $d - 1$ píxeles entre dos posiciones de muestreo consecutivas del núcleo:

<!--en:512b62ba-->
- **Tamaño efectivo del núcleo $k'$:** Un núcleo de $k \times k$ con tasa de dilatación $d$ abarca el siguiente número de píxeles por eje:
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$

<!--en:f173637d-->
- **Sin parámetros ni operaciones de punto flotante adicionales:** Con $d = 2$, un núcleo de $3 \times 3$ abarca una región de $5 \times 5$ ($k' = 2(2)+1 = 5$) con solo **$9$ pesos y $9$ operaciones de multiplicación y suma** por píxel en lugar de $25$.

<!--en:85bc43f9-->
::: {.slide title="Fórmula unificada de la forma de salida con relleno, stride y dilatación"}

<!--en:4618cf50-->
[Sustitución del tamaño del núcleo por su tamaño efectivo k' = d(k - 1) + 1]{.kicker}

<!--en:e0579832-->
Al sustituir $k$ por $k' = d(k - 1) + 1$ en la fórmula de la forma de salida con stride, se obtiene una sola ecuación para calcular el tamaño de salida de cualquier capa convolucional a lo largo de un eje:

<!--en:fc33cfa0-->
- **Comprobación básica:** Para una entrada de $8 \times 8$ sin relleno ($p=0, s=1$), un núcleo de $3 \times 3$ con dilatación $d=2$ tiene tamaño efectivo $k' = 5$ y produce exactamente la misma forma de salida de $4 \times 4$ que un núcleo denso de $5 \times 5$.

<!--en:4d83de10-->
::: {.slide title="Alcance y densidad al apilar convoluciones con stride o dilatadas"}

<!--en:beaa7f85-->
[Strides (2, 2, 1) frente a dilataciones (1, 2, 4)]{.kicker}

<!--en:d81317fb-->
Al sustituir $k_i - 1$ por $k'_i - 1 = d_i(k_i - 1)$ en la fórmula del campo receptivo, se ve que, con stride 1, duplicar la dilatación en cada capa ($d_i = 2^{i-1}$) hace crecer el campo receptivo **exponencialmente** ($r = 2^{L+1} - 1$ para núcleos de $3 \times 3$):

<!--en:3e852a96-->
- **(a) Pila de capas con stride ($s = 2, 2, 1$, $d = 1, 1, 1$):** El campo receptivo abarca $r = 1 + 2 + 4 + 8 = 15$ píxeles de entrada. El submuestreo conserva una de cada 4 posiciones por eje (en 2D, el número de posiciones de salida se reduce en un factor de $16\times$ si se omiten los efectos de borde).

<!--en:36154d31-->
- **(b) Pila de capas dilatadas ($s = 1, 1, 1$, $d = 1, 2, 4$):** El mismo patrón de conexiones entre posiciones de muestreo da exactamente el mismo campo receptivo de $r = 1 + 2(1) + 2(2) + 2(4) = 15$ píxeles de entrada. Se evalúa **cada posición espacial** a resolución completa.

<!--en:652eda86-->
::: {.slide title="Artefactos de rejilla en la práctica con convoluciones dilatadas"}

<!--en:9567807f-->
[Por qué una secuencia de dilataciones constantes deja huecos en la cuadrícula de muestreo]{.kicker}

<!--en:c8829717-->
- **Riesgo del efecto de rejilla:** Con la secuencia de dilataciones $d = (4, 4, 4, 4)$, los desplazamientos en cada eje son múltiplos de cuatro. Desde la posición central solo se alcanzan las posiciones $(i+4a, j+4b)$. Se leen apenas $81$ de los $1{,}089$ píxeles ($7.4\%$) de la región de $33 \times 33$.

<!--en:1f0f86cf-->
- **Estructuras finas que pasan inadvertidas:** Las líneas de la rejilla están separadas por $4$ píxeles. Ningún peso se aplica a los objetos pequeños que quedan entre ellas.

<!--en:b7405c20-->
- **Solución con dilatación exponencial:** Al duplicar la dilatación en cada capa, $d = (1, 2, 4, 8)$, se cubre el $100\%$ del campo receptivo sin dejar huecos ($r = 31$).

<!--en:8c9c2da1-->
::: {.slide title="Repaso de conceptos: formas y campos receptivos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:a52334f7-->
Comprobar el dominio de la fórmula unificada de la forma de salida y de la ecuación del campo receptivo:

<!--en:93bcee8a-->
1. **Pila de capas con y sin relleno:** ¿Qué forma tiene la salida cuando una imagen de $28 \times 28$ pasa por tres capas de $5 \times 5$ sin relleno y con stride 1? ¿Qué relleno $p$ por lado conserva la forma de $28 \times 28$ en las tres capas?

<!--en:7a44956c-->
2. **Etapa inicial de tipo ResNet:** Una imagen de $224 \times 224$ pasa por una convolución de $7 \times 7$ ($p=3, s=2$) seguida de otra de $3 \times 3$ ($p=1, s=2$). ¿Qué forma espacial tiene la salida de cada capa? ¿Cuál es la anchura $r$ del campo receptivo de una unidad de la segunda capa?

<!--en:06207387-->
3. **Relleno que conserva la forma con dilatación:** Para un núcleo de $3 \times 3$ con dilatación $d = 4$ y stride $s = 1$, ¿qué relleno $p$ por lado conserva la altura y la anchura de la entrada?

<!--en:d7036035-->
**Respuestas:**
(1) Cada capa de $5 \times 5$ sin relleno resta $4$ píxeles por eje. La secuencia es $28 \to 24 \to 20 \to 16$ y la forma final es de $16 \times 16$. Un relleno de $p = (5-1)/2 = 2$ píxeles por lado conserva la forma de $28 \times 28$.
(2) Salida de la capa 1: $\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$. Salida de la capa 2: $\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$. El campo receptivo tras la capa 2 abarca $r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ píxeles.
(3) El tamaño efectivo del núcleo es $k' = 4(3-1)+1 = 9$, por lo que conservar la forma requiere un relleno de $p = (k'-1)/2 = 4$ píxeles por lado.

<!--en:ba43a2dd-->
::: {.slide title="Resumen y puntos clave"}

<!--en:ce12e85f-->
[Síntesis de la sección]{.kicker}

<!--en:5c38ee2c-->
| Hiperparámetro | Efecto en el tamaño de salida $n_\textrm{out}$ | Efecto en el campo receptivo $r$ | Función en el sistema y en la arquitectura de la red |

<!--en:b8c6b292-->
| **Relleno ($p$ por lado)** | Suma $2p$ a la longitud efectiva de la entrada | Ninguno ($r$ es independiente de $p$) | Evita la pérdida de tamaño en los bordes. Con $p = (k-1)/2$ se conserva la forma $H \times W$ cuando $s=1$ |

<!--en:b8219f6e-->
| **Stride ($s$)** | Divide la longitud de salida por $s$ ($\approx \lceil n/s \rceil$) | Multiplica el alcance de todas las capas posteriores por $s$ | En 2D, el número de activaciones y el de operaciones MAC se reducen aproximadamente en un factor de $s^2$. Con el submuestreo sucesivo, el campo receptivo crece geométricamente |

<!--en:53776224-->
| **Dilatación ($d$)** | Amplía el tamaño efectivo del núcleo ($k \to k' = d(k-1)+1$) | Suma $d(k-1) \prod_{j<i} s_j$ a $r$ | Al duplicar la dilatación en cada capa, el campo receptivo crece exponencialmente a resolución completa ($0$ parámetros adicionales) |

<!--en:5c6bc7dd-->
| **Fórmula general** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | Se aplica por eje a todas las capas convolucionales y de pooling en 1D, 2D y 3D |

<!--en:5ec9d0bc-->
**A continuación (§{sec_channels}):** Pasar de cuadrículas 2D de un solo canal a tensores 3D con múltiples canales tanto en la entrada como en la salida, calcular cómo influye el factor $c_\textrm{i} c_\textrm{o}$ en el costo de cálculo y en la memoria que ocupan los pesos, y construir capas de cuello de botella de $1 \times 1$.
