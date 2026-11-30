<!--en:d4c58907-->
# Múltiples canales de entrada y múltiples canales de salida

<!--en:7ff92f27-->
Hasta ahora, en cada convolución pasábamos de una sola cuadrícula 2D a otra. Con imágenes reales y representaciones ocultas, hay múltiples *canales* tanto en la entrada como en la salida. Una fotografía RGB es un tensor de $3 \times h \times w$. Para detectar la frontera entre una región roja y otra verde de igual luminancia, hay que comparar los canales. Por su parte, una capa oculta extrae en paralelo decenas o cientos de mapas de características (en inglés, feature maps) distintos.

<!--en:117785bc-->
Como dedujimos en la :numref:`sec_why-conv`, una capa con $c_\textrm{i}$ canales de entrada y $c_\textrm{o}$ canales de salida tiene un núcleo (en inglés, kernel) de $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ por cada canal de salida. Para obtener cada mapa de salida, calcula una correlación cruzada por canal de entrada y suma los resultados. En esta sección implementamos convoluciones multicanal y calculamos el número de parámetros, el número de operaciones de punto flotante (FLOP) y la memoria de activaciones. El producto $c_\textrm{i} c_\textrm{o}$ determina cómo crecen el número de pesos y el costo aritmético al añadir canales. También presentamos las convoluciones de $1 \times 1$ que forman cuellos de botella (en inglés, bottlenecks).

<!--en:c36b8301-->
## Múltiples canales de entrada

<!--en:df7b8e0b-->
Comencemos por la entrada. Si tiene $c_\textrm{i}$ canales, el núcleo debe contener un filtro de $k_\textrm{h}\times k_\textrm{w}$ por cada canal de entrada. Por tanto, el núcleo es un tensor de tercer orden con forma $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Calculamos la correlación cruzada bidimensional de cada canal de entrada $\mathbf{X}_c$ con la rebanada (en inglés, slice) correspondiente del núcleo, $\mathbf{K}_c$. Para cada par usamos la función `corr2d` de la :numref:`sec_conv_layer`. Luego sumamos las $c_\textrm{i}$ cuadrículas intermedias:

<!--en:acfd3e45-->
Así, cada elemento de la salida bidimensional es una suma ponderada que abarca la misma ventana espacial en todos los canales de entrada. En total se suman $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ productos de escalares. La :numref:`fig_conv_multi_in` ilustra el cálculo con dos canales de entrada. El elemento sombreado en la esquina superior izquierda de la salida vale $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$.

<!--en:9bf57c84-->
![Correlación cruzada con dos canales de entrada. Se calcula una correlación cruzada por canal y luego se suman los resultados.](../img/conv-multi-in.svg)

<!--en:2cb504fd-->
Al sumar los resultados de los canales, un núcleo puede comparar la información que aportan los distintos canales, por ejemplo, sobre el color. Consideremos un núcleo de $1\times 1$ con peso $+1$ en el canal rojo y $-1$ en el verde. En cada píxel, resta el valor del canal verde al del rojo. El resultado es positivo en las regiones rojas, negativo en las verdes y cero en las de gris neutro, sea cual sea su brillo. Donde el resultado cambia de signo entre píxeles adyacentes, una región roja limita con una verde. Esto ocurre incluso si ambas tienen la misma luminancia, en cuyo caso un filtro de brillo en escala de grises no detectaría ningún borde.

<!--en:28706580-->
Para implementar la correlación cruzada con múltiples canales de entrada, traducimos la fórmula directamente a Python. Llamamos a `corr2d` una vez por canal y sumamos los resultados.

<!--en:c6e41198-->
Comprobemos la implementación con los tensores de la :numref:`fig_conv_multi_in`, el de entrada y el del núcleo. El elemento de la esquina superior izquierda de la salida debería valer 56.

<!--en:cbcc9b57-->
## Múltiples canales de salida

<!--en:f137bf78-->
Por muchos canales de entrada que reciba, un núcleo produce un solo *mapa de características* bidimensional (:numref:`subsec_why-conv-channels`). Para extraer $c_\textrm{o}$ mapas de características distintos en paralelo, una capa convolucional necesita $c_\textrm{o}$ núcleos de este tipo, cada uno de forma $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Al apilarlos a lo largo de un eje nuevo, obtenemos un tensor de núcleos de cuarto orden con forma $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. El canal de salida $o$ se calcula mediante

<!--en:2c0b4ddd-->
Cada canal de salida se conecta a *cada* canal de entrada mediante una rebanada del núcleo específica para ese par, $\mathbf{K}_{o,c}$, de $k_\textrm{h}\times k_\textrm{w}$. Estas conexiones de todos con todos explican la mayor parte del costo computacional de la capa. Si añadimos un sesgo escalar (en inglés, bias) $u_o$ por canal de salida, recuperamos la capa convolucional multicanal que dedujimos en la :numref:`sec_why-conv`. En las arquitecturas habituales de redes neuronales convolucionales (en inglés, convolutional neural networks, CNN), el número de canales aumenta a medida que los strides o el pooling reducen la resolución espacial. Se pierde detalle espacial, pero en cada posición se obtiene una descripción más rica de las características que se aprenden en conjunto.

<!--en:7cadb75c-->
Gluon almacena los núcleos con los ejes de canales antes de los ejes espaciales, en el orden $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:c92f279b-->
PyTorch almacena los núcleos con los ejes de canales antes de los ejes espaciales, en el orden $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.

<!--en:eda768f2-->
Keras almacena los núcleos con los ejes de canales después de los ejes espaciales, en el orden $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:034fcca0-->
Flax almacena los núcleos con los ejes de canales después de los ejes espaciales, en el orden $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$.

<!--en:95ef245a-->
Para implementar la correlación cruzada con varios canales de salida, recorremos los núcleos de salida, aplicamos `corr2d_multi_in` a cada uno y apilamos los mapas de características resultantes a lo largo del eje 0.

<!--en:09d93357-->
Probemos esta función. Para ello, apilemos `K`, `K + 1` y `K + 2` para formar un tensor de núcleos con tres canales de salida.

<!--en:560c5457-->
Aplicamos `corr2d_multi_in_out` a la entrada `X` de dos canales y al núcleo `K` de $3 \times 2 \times 2 \times 2$ formado en el paso anterior. Obtenemos un tensor de salida de tres canales con forma $(3, 2, 2)$.

<!--en:51ee9067-->
El primer canal de salida coincide con el resultado anterior porque su núcleo es el `K` original. Podemos comprobar el segundo canal con un cálculo mental. Al sumar 1 a cada peso del núcleo, cada elemento de salida aumenta en una cantidad igual a la suma de todos los elementos de ambos canales de entrada que abarca su ventana receptiva. En la ventana superior izquierda, esa suma es 20, de modo que el primer elemento del segundo canal vale $56 + 20 = 76$.

<!--en:b34f2951-->
### Parámetros y costo

<!--en:0c564b8d-->
Al añadir canales, aumenta la capacidad expresiva de la red, pero también crecen rápidamente el consumo de memoria y el costo de cálculo. Si contamos un sesgo escalar por canal de salida, una capa convolucional tiene

<!--en:8d9a71a1-->
parámetros entrenables. Cerca de la entrada de la red, este número es pequeño. La capa de $3\times 3$ que transforma los 3 canales RGB en 64 canales en la :numref:`sec_why-conv` tiene solo 1792 parámetros. En las capas más profundas, sin embargo, el número de canales es mucho mayor. Una capa de $3\times 3$ con 256 canales de entrada y 256 de salida necesita 589 824 pesos más 256 sesgos.

<!--en:2827b201-->
En cuanto al costo de cálculo, cada elemento de salida requiere una operación de multiplicación y suma por cada peso de su canal de salida ($c_\textrm{i} k_\textrm{h} k_\textrm{w}$ en total). Si cada mapa de características de salida tiene un tamaño espacial de $h_\textrm{o}\times w_\textrm{o}$ y hay $c_\textrm{o}$ canales de salida, la capa ejecuta

<!--en:4acec263-->
operaciones de multiplicación y suma. Al aplicar la capa con 256 canales de entrada y 256 de salida a un mapa de características de $56\times 56$, se ejecutan $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ operaciones de multiplicación y suma para una sola imagen. Tanto el número de pesos como el costo aritmético son proporcionales al producto $c_\textrm{i} c_\textrm{o}$. Por tanto, si duplicamos la anchura de todas las capas, ambas cantidades se cuadruplican. Como se reutilizan los mismos pesos en cada posición espacial, el costo aritmético también es directamente proporcional al área de salida $h_\textrm{o} w_\textrm{o}$.

<!--en:25258d98-->
Durante el entrenamiento, un tercer costo es igual de importante, aunque es fácil pasarlo por alto. Se trata de la *memoria de activaciones*. Para calcular los gradientes en la pasada hacia atrás (en inglés, backward pass), el framework debe conservar las activaciones de salida de cada capa. Por tanto, almacena $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ números por ejemplo de entrenamiento (:numref:`subsec_memory_during_training`). A diferencia de la memoria que ocupan los parámetros, la memoria de activaciones alcanza su máximo en las *primeras* capas. Allí la resolución espacial es máxima, aunque hay muy pocos parámetros. Por ejemplo, una capa con 3 canales de entrada y 64 de salida que produce una salida de $224\times 224$ debe almacenar en caché $224^2\cdot 64 \approx 3.2\times 10^6$ activaciones por ejemplo, casi dos mil veces la cantidad que representan sus 1792 parámetros.

<!--en:b8045b4b-->
## La convolución de $1\times 1$

<!--en:f9996044-->
A primera vista, una convolución de $1\times 1$ ($k_\textrm{h} = k_\textrm{w} = 1$) podría parecer inútil. Como su ventana espacial solo cubre un píxel, no puede detectar bordes, esquinas ni otros patrones que abarquen posiciones vecinas. Sin embargo, cuando hay varios canales, esta convolución resulta muy útil, como vimos con el filtro de color que resta el verde del rojo. En cada posición espacial $(i, j)$, una convolución de $1\times 1$ multiplica el vector de canales de dimensión $c_\textrm{i}$ por una matriz de pesos compartida de $c_\textrm{o}\times c_\textrm{i}$ para producir un vector de salida de dimensión $c_\textrm{o}$. Es decir, actúa como una capa totalmente conectada que se aplica a cada píxel por separado y utiliza los mismos pesos en todas las posiciones. La :numref:`fig_conv_1x1` muestra una convolución de $1\times 1$ que transforma 3 canales de entrada en 2 de salida y conserva la altura y la anchura.

<!--en:331016e1-->
![Convolución de $1\times 1$ con tres canales de entrada y dos canales de salida. Cada elemento de salida es una combinación lineal de los elementos de entrada que ocupan la misma posición.](../img/conv-1x1.svg)

<!--en:18b53dd9-->
Como aplicamos la misma transformación lineal a todos los píxeles, podemos calcular toda la convolución de $1\times 1$ con una sola multiplicación de matrices. Damos a la entrada forma de matriz de $c_\textrm{i}\times hw$, con una columna por píxel. Multiplicamos la matriz de pesos del núcleo, de $c_\textrm{o}\times c_\textrm{i}$, por la matriz de entrada y damos al resultado la forma $(c_\textrm{o}, h, w)$.

<!--en:acf19fca-->
Comprobemos con entradas aleatorias que esta formulación mediante multiplicación de matrices da el mismo resultado que `corr2d_multi_in_out`.

<!--en:cb5fbe75-->
Como era de esperar, los dos resultados coinciden salvo por el error de redondeo en punto flotante.

<!--en:3bc0704b-->
¿Por qué son tan frecuentes las convoluciones de $1\times 1$ en las arquitecturas modernas? Su principal ventaja es que permiten ajustar la dimensionalidad de los canales a bajo costo. Así, las convoluciones espaciales, más costosas, pueden operar sobre representaciones más estrechas. Volvamos a la capa de $3\times 3$ con 256 canales de entrada y 256 de salida. En lugar de aplicar núcleos de $3\times 3$ directamente a los 256 canales, podemos usar una convolución de $1\times 1$ para proyectar los 256 canales sobre 64. Después aplicamos la convolución de $3\times 3$ a esos 64 canales y usamos una segunda convolución de $1\times 1$ para volver a 256. En conjunto, las tres capas usan solo $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ pesos en lugar de $589{,}824$. Tanto el número de parámetros como el de operaciones de multiplicación y suma se reducen en un factor de aproximadamente $8.5\times$. Este *cuello de botella* limita la combinación de información espacial en la capa intermedia a un subespacio de 64 canales. Arquitecturas como ResNet (:numref:`sec_resnet`) aceptan esta limitación a cambio de una profundidad mucho mayor. Al añadir una función de activación después de una convolución de $1\times 1$, obtenemos un pequeño MLP no lineal que se evalúa en cada píxel :cite:`Lin.Chen.Yan.2013`. Sin una no linealidad, las convoluciones lineales consecutivas equivaldrían a una sola transformación lineal.

<!--en:83ff5562-->
Otros dos mecanismos reducen el factor $c_\textrm{i} c_\textrm{o}$ al restringir los canales de entrada que contribuyen a cada canal de salida. Las *convoluciones agrupadas* se popularizaron con ResNeXt (:numref:`subsec_resnext`). Las *convoluciones separables por canales* (en inglés, depthwise-separable convolutions) son la base de modelos ligeros para dispositivos móviles (:numref:`sec_depthwise_separable`). En el próximo capítulo presentaremos ambos mecanismos al construir las arquitecturas que los utilizan.

<!--en:83bd0b3f-->
Añadir canales conserva una propiedad básica de la convolución con stride 1. Si la entrada se desplaza, la salida se desplaza el mismo número de píxeles en la misma dirección. En la :numref:`sec_pooling` presentaremos las capas de pooling, que resumen la información de cada vecindad y aportan tolerancia a pequeños desplazamientos espaciales.

<!--en:30ac03ff-->
## Resumen

<!--en:ecfa5438-->
Para procesar entradas multicanal, una capa convolucional calcula la correlación cruzada de cada canal de entrada con su propio núcleo espacial y suma los resultados. Así, un solo filtro combina información de distintos canales, como los de color. Para producir $c_\textrm{o}$ mapas de características de salida, la capa apila $c_\textrm{o}$ núcleos en un tensor de forma $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Cada uno de estos núcleos abarca todos los canales de entrada. La capa tiene $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parámetros y efectúa $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ operaciones de multiplicación y suma. El número de pesos y el de operaciones son proporcionales a $c_\textrm{i} c_\textrm{o}$. Durante el entrenamiento, además, se deben almacenar $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ activaciones por ejemplo. Una convolución de $1\times 1$ aplica la misma capa totalmente conectada en cada píxel. Así se pueden combinar canales y construir cuellos de botella que requieren menos parámetros y menos cálculo.

<!--en:2294243a-->
## Ejercicios

<!--en:4c55fece-->
1. **Composición de convoluciones.** Dos capas convolucionales tienen stride 1 y carecen de relleno. Entre ellas no se aplica ninguna no linealidad. Sus núcleos tienen formas $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ y $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$, respectivamente.
    1. Demuestre que la composición de las dos capas equivale a una sola convolución e indique la forma de su núcleo.
    1. Compare el número de pesos de las dos capas juntas con el de la convolución equivalente. ¿Para qué valores de la anchura intermedia $c_\textrm{m}$ requieren menos pesos las dos capas?
    1. Como vimos en la :numref:`sec_conv_layer`, al apilar tres núcleos de $3 \times 3$ de un solo canal se obtiene un campo receptivo de $7 \times 7$. Determine si todo núcleo de $7 \times 7$ de un solo canal se puede obtener por composición de tres núcleos de $3 \times 3$ y justifique su respuesta.

<!--en:47dc79e1-->
1. **Tres costos, tres capas.** Una red que procesa imágenes RGB de $224\times 224$ comienza con cuatro convoluciones de $3\times 3$ con relleno de 1 píxel. La primera pasa de 3 a 64 canales con stride 1, la segunda de 64 a 128 con stride 2, la tercera de 128 a 128 con stride 1 y la cuarta de 128 a 256 con stride 2.
    1. Para cada capa, indique la forma de la salida, el número de pesos, el número de operaciones de multiplicación y suma por imagen y el número de valores de salida que se deben conservar durante el entrenamiento para la pasada hacia atrás.
    1. ¿Qué capa tiene más pesos? ¿Cuál efectúa más operaciones de multiplicación y suma? ¿Cuál conserva más valores de salida? Explique por qué se trata de tres capas distintas.
    1. Si se sustituyen las imágenes por otras de $448\times 448$, ¿cuáles de los tres costos cambian y por qué factor se multiplica cada uno?

<!--en:4917601d-->
1. [code] **im2col multicanal.** Extienda la matriz de parches de la :numref:`subsec_conv_matmul` al caso de varios canales de entrada y de salida. Reconstruya el tensor `X` de dos canales de la :numref:`fig_conv_multi_in` y el tensor `K` de tres canales de salida de la :numref:`subsec_multi-output-channels`, ya que las celdas posteriores de esta sección sobrescriben ambos tensores. Construya la matriz de parches de modo que cada fila contenga un parche de entrada de forma $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ aplanado según ese orden de los ejes. Organice los pesos de `K` en una matriz de pesos del núcleo de $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ cuyas filas sigan el mismo orden. Multiplique las dos matrices, dé al producto la forma de la salida y compruebe que reproduce el resultado de `corr2d_multi_in_out(X, K)`.

    *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), problemas 10.6 y 10.7.*

<!--en:23645f35-->
[Discusiones](https://d2l.discourse.group/t/69)

<!--en:b7d28c4f-->
[Discusiones](https://d2l.discourse.group/t/70)

<!--en:3df6a369-->
[Discusiones](https://d2l.discourse.group/t/273)

<!--en:d46791c7-->
[Discusiones](https://d2l.discourse.group/t/17998)

<!--en:adcd2a94-->
Múltiples canales de entrada y múltiples canales de salida<br>**núcleos multicanal · mapas de características · crecimiento del costo de cálculo y del consumo de memoria · cuellos de botella de 1×1**

<!--en:eb89328a-->
::: {.slide title="Por qué las redes de visión necesitan tensores multicanal"}

<!--en:0f618e37-->
[Motivación y limitaciones que impone el crecimiento cuadrático del costo al añadir canales]{.kicker}

<!--en:483bd06e-->
- **Entradas multicanal ($c_\textrm{i}$):** Las imágenes RGB tienen 3 canales por píxel. Las capas ocultas producen $64\text{--}512$ mapas de características en paralelo ($c_\textrm{o}$).

<!--en:a3b9493c-->
- **El costo crece con $c_\textrm{i} c_\textrm{o}$:** Cada canal de salida se conecta a todos los canales de entrada. Por eso, una sola capa con $256 \to 256$ canales y núcleos de $3 \times 3$ requiere **$590{,}080$ parámetros** y **$1.85 \times 10^9$ operaciones de multiplicación y acumulación (MAC)** para una salida de $56 \times 56$.

<!--en:6263b39a-->
- **Adelanto de la solución:** Las proyecciones de $1 \times 1$ en un cuello de botella reducen ambas cantidades en un factor de $8.5\times$.

<!--en:c449b1cb-->
::: {.slide title="Correlación cruzada con múltiples canales de entrada"}

<!--en:ffdeab82-->
[Una rebanada del filtro espacial por canal de entrada y una suma final]{.kicker}

<!--en:cafb904b-->
Si la entrada $\mathsf{X}$ tiene $c_\textrm{i}$ canales y su forma es $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$, el núcleo $\mathsf{K}$ de un solo canal de salida debe tener la forma $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$. Se calcula la correlación cruzada de cada canal $\mathbf{X}_c$ con la rebanada correspondiente del filtro $\mathbf{K}_c$ y se suman los resultados de los $c_\textrm{i}$ canales:

<!--en:d23a6827-->
- **Productos de escalares por píxel de salida:** Cada elemento $[\mathbf{Y}]_{i,j}$ suma $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ productos que abarcan todas las posiciones de la ventana y todos los canales.

<!--en:c4a50dc7-->
- **Elemento sombreado de la esquina superior izquierda de la salida $(0,0)$ ($c_\textrm{i}=2$):**
  - Canal 0: $0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$.
  - Canal 1: $1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$.
  - Suma: $19 + 37 = 56$.

<!--en:3fe01a6f-->
::: {.slide title="Detección de la oposición cromática mediante la suma entre canales"}

<!--en:aba6d6f4-->
[Por qué el filtrado espacial en escala de grises no detecta bordes entre regiones de igual luminancia]{.kicker}

<!--en:0e97af97-->
- **Pesos de signo opuesto para el rojo y el verde:** Con pesos de $+1$ en el canal rojo y $-1$ en el verde, la salida es $+1$ para el rojo puro de intensidad unitaria, $-1$ para el verde puro de intensidad unitaria y $0$ para el gris neutro de cualquier brillo.

<!--en:f30c84ce-->
- **Bordes isoluminantes:** El filtro detecta la frontera entre el rojo y el verde incluso donde la luminancia en escala de grises es constante.

<!--en:c84b01ea-->
::: {.slide title="Implementación en código de la correlación cruzada con varios canales de entrada"}

<!--en:486329f7-->
[Suma de correlaciones cruzadas 2D a lo largo del eje de canales]{.kicker}

<!--en:723cfe5e-->
En Python, `corr2d_multi_in` empareja las rebanadas de `X` y `K` canal por canal, llama a `d2l.corr2d(x, k)` para cada par y suma las cuadrículas 2D resultantes:

<!--en:599bb492-->
::: {.slide title="Múltiples canales de salida: el tensor 4D de núcleos"}

<!--en:ff61ad3f-->
[Extracción de c_o mapas de características en paralelo]{.kicker}

<!--en:b4e99e35-->
- **Banco de filtros 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Se apilan $c_\textrm{o}$ núcleos 3D independientes para producir $c_\textrm{o}$ mapas de características de salida.

<!--en:cd7c35c1-->
- **Disposición en memoria:** Según el framework, el eje de canales va antes de los ejes espaciales, $(B, C, H, W)$, o después, $(B, H, W, C)$. Las operaciones aritméticas son las mismas.

<!--en:f35c6f53-->
::: {.slide title="Implementación de la convolución con múltiples canales de entrada y de salida"}

<!--en:fe4131c7-->
[Apilamiento de los mapas de características de salida a lo largo del eje 0]{.kicker}

<!--en:f63ff0cd-->
Se aplica `corr2d_multi_in(X, k)` a cada núcleo 3D `k` del tensor 4D `K` y se apilan los resultados a lo largo del eje 0 para obtener el tensor de salida 3D de forma $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$:

<!--en:392772ee-->
::: {.slide title="Comprobación de las salidas multicanal mediante cálculo mental"}

<!--en:46657185-->
[Por qué sumar +1 a cada peso del núcleo aumenta en 20 la salida en la posición (0,0)]{.kicker}

<!--en:01da81d9-->
- **Linealidad respecto al núcleo:** Si cada peso de $\mathsf{K}$ se incrementa en $+c$, a la salida se le suma $c$ veces la suma de todos los elementos de entrada de la ventana.

<!--en:f1b73f6a-->
- **Suma en la ventana superior izquierda de $2 \times 2$:** $(0+1+3+4) + (1+2+4+5) = 20$.

<!--en:b84b2e43-->
- **Salidas exactas en $(0,0)$:** El canal 0 da $56$, el canal 1 ($\mathsf{K}+1$) da $56 + 20 = 76$ y el canal 2 ($\mathsf{K}+2$) da $56 + 40 = 96$.

<!--en:a17c1d9b-->
::: {.slide title="Tres costos de una capa convolucional"}

<!--en:d11dd2d7-->
[Parámetros, operaciones MAC y memoria de activaciones]{.kicker}

<!--en:f000c0f0-->
- **1. Parámetros:** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ (el número de parámetros es independiente de $H \times W$).

<!--en:884729d6-->
- **2. Operaciones de multiplicación y acumulación (MAC):** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ (área de salida $\times$ número de pesos).

<!--en:505e0f46-->
- **3. RAM para activaciones:** Se guardan $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$ activaciones durante la pasada hacia adelante para la retropropagación.

<!--en:c9d0b865-->
::: {.slide title="Un error frecuente al estimar qué capas consumen más memoria y cuáles requieren más cálculo"}

<!--en:a1fec68d-->
[Capas de la etapa inicial frente a capas profundas con muchos canales]{.kicker}

<!--en:eca5f817-->
- **Etapa inicial ($3 \to 64$ con resolución de $224^2$):** Los parámetros ocupan poca memoria ($1{,}792$ parámetros = $7\textrm{ KB}$) y las activaciones almacenadas ocupan mucha ($3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**).

<!--en:93b55dbe-->
- **Etapa profunda ($256 \to 256$ con resolución de $56^2$):** Los parámetros ocupan mucha memoria ($590\textrm{K}$ parámetros = **$2.36\textrm{ MB}**). La memoria de activaciones se reduce en un factor de $4\times$ respecto a la etapa inicial ($3.2\textrm{ MB/image}$).

<!--en:0e5dca4e-->
- **Regla práctica sobre el agotamiento de memoria durante el entrenamiento:** El consumo de VRAM de la GPU depende sobre todo del **tamaño del lote $\times$ tamaño de los mapas de características de alta resolución de las primeras capas**.

<!--en:e1143667-->
::: {.slide title="La convolución de 1×1 como MLP sobre los canales de cada píxel"}

<!--en:e3fcb98d-->
[Combinación de canales sin agregación espacial]{.kicker}

<!--en:cfb5d8de-->
Cuando $k_\textrm{h} = k_\textrm{w} = 1$, la ventana espacial abarca un solo píxel $(i, j)$. Entonces, ¿qué calcula una convolución de $1 \times 1$?

<!--en:cdce3af1-->
- **Capa densa compartida entre posiciones:** En cada píxel $(i, j)$, el vector de los $c_\textrm{i}$ canales de entrada se multiplica por la misma matriz de pesos $\mathbf{K}$ de $c_\textrm{o} \times c_\textrm{i}$.

<!--en:d96a2a05-->
- **Funciones:** Combinar características entre canales, aumentar o reducir el número de canales mediante una proyección ($c_\textrm{i} \to c_\textrm{o}$) y añadir una no linealidad en cada píxel (si después se aplica ReLU).

<!--en:519a917e-->
::: {.slide title="Implementación de la convolución de 1×1 con un solo producto de matrices"}

<!--en:dd506663-->
[Cambio de forma de (c_i, H, W) a (c_i, H*W) sin duplicar datos en una matriz de parches de im2col]{.kicker}

<!--en:7073f7c0-->
::: {.slide title="Cuellos de botella de 1×1: 8.5× menos parámetros y MAC"}

<!--en:8243e380-->
[Reducción del costo c_i * c_o en convoluciones de 3×3 con muchos canales]{.kicker}

<!--en:458f4642-->
- **Convolución directa de $3 \times 3$ ($256 \to 256$):** Requiere $589{,}824$ pesos y $1.85 \times 10^9$ MAC para una salida de $56 \times 56$.

<!--en:fa0351f2-->
- **Cuello de botella ($256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$):** Usa solo $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ pesos (**reducción de $8.5\times$**).

<!--en:f6ba3d9c-->
- **No linealidades necesarias:** Intercalar ReLU impide que las 3 capas lineales se reduzcan a una sola convolución cuyas matrices de pesos entre canales tienen rango como máximo 64.

<!--en:ec1d20c1-->
::: {.slide title="Más allá de los cuellos de botella de 1×1: convoluciones agrupadas y por canal"}

<!--en:7f00cbed-->
[Factorización de las conexiones entre todos los canales de entrada y de salida en las CNN modernas]{.kicker}

<!--en:73317876-->
- **Convolución agrupada ($g$ grupos):** Divide los canales en $g$ grupos independientes y reduce el número de pesos y de MAC por un factor de $g\times$ (ResNeXt, RegNet).

<!--en:7ff32900-->
- **Convolución separable por canales ($g = c_\textrm{i}$ + $1 \times 1$):** Separa el filtrado espacial ($c_\textrm{i} k^2$) de la mezcla de canales ($c_\textrm{o} c_\textrm{i}$) y reduce el costo por un factor de $\approx 8\text{--}9\times$ en las capas de $3 \times 3$ (MobileNet, ConvNeXt).

<!--en:fa526291-->
::: {.slide title="Repaso de conceptos: cálculos con varios canales y variación del costo"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:fe04b7e4-->
Resolver estos tres cálculos:

<!--en:911e1641-->
1. **Correlación cruzada a mano:** En el ejemplo resuelto, con una entrada de $3 \times 3$ de dos canales y un núcleo de $2 \times 2$, se obtuvo $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$. Calcular el elemento $[\mathbf{Y}]_{0,1}$ de la primera fila y la segunda columna.

<!--en:b55b74ef-->
2. **Segunda capa convolucional de LeNet:** Transforma $c_\textrm{i} = 6$ canales de entrada en $c_\textrm{o} = 16$ canales de salida con núcleos de $5 \times 5$ sobre una entrada de $14 \times 14$ sin relleno. ¿Qué forma tiene la salida? ¿Cuántos parámetros tiene la capa y cuántas operaciones de multiplicación y suma efectúa?

<!--en:020b07fd-->
3. **Efecto de duplicar la resolución:** La imagen de entrada pasa de $224 \times 224$ a $448 \times 448$ y también se duplican la altura y la anchura de la salida. ¿Por qué factor se multiplica (a) el número de parámetros de la capa convolucional, (b) el número de operaciones de multiplicación y suma y (c) la memoria de activaciones?

<!--en:2bc32333-->
**Respuestas:**
(1) Ventana superior derecha del canal 0: $1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$. Ventana superior derecha del canal 1: $2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$. Suma: $25 + 47 = 72$.
(2) Forma de la salida: $16 \times 10 \times 10$. Parámetros: $16 \times 6 \times 25 + 16 = 2{,}416$. MAC: $10^2 \times 2{,}400 = 240{,}000$.
(3) (a) Parámetros: **$1\times$** (sin cambios). (b) Operaciones de multiplicación y suma: **$4\times$** (se cuadruplica el área $h_\textrm{o} w_\textrm{o}$). (c) Memoria de activaciones: **$4\times$**.

<!--en:ba43a2dd-->
::: {.slide title="Resumen y puntos clave"}

<!--en:ce12e85f-->
[Síntesis de la sección]{.kicker}

<!--en:ec7742dc-->
| Concepto o mecanismo | Expresión matemática o forma del tensor | Cómo varía el costo | Función en la arquitectura |

<!--en:e0bc0b35-->
| **Convolución con varios canales de entrada** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | Combina información de distintos canales sobre el color u otras características |

<!--en:54409a32-->
| **Convolución con varios canales de salida** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ parámetros | Extrae $c_\textrm{o}$ mapas de características en paralelo. Su número aumenta al disminuir las dimensiones $H, W$ |

<!--en:e86127d9-->
| **Cálculo y memoria** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | Las primeras capas consumen la mayor parte de la RAM. Las capas profundas y anchas concentran la mayor parte de los parámetros |

<!--en:fab47780-->
| **Convolución de $1 \times 1$** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ parámetros | Combina los canales en cada píxel y, con una activación no lineal, actúa como un MLP. En el ejemplo, las proyecciones del cuello de botella reducen el costo en un factor de $8.5\times$ |

<!--en:59564370-->
**A continuación (§{sec_pooling}):** Cómo usar las **capas de pooling** para resumir vecindades locales y ganar tolerancia a pequeños desplazamientos espaciales. Con el pooling global, cada mapa de características se reduce a un valor y el vector resultante es invariante a las traslaciones que conservan los valores de cada mapa.
