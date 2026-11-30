<!--en:b363e5df-->
# Pooling

<!--en:310052b4-->
Las capas convolucionales responden a preguntas locales. Por ejemplo, ¿hay un borde en el píxel $(i, j)$? En cambio, un clasificador debe responder a una pregunta global sobre la imagen completa. Para pasar de los mapas de características locales (en inglés, feature maps) a una predicción global, necesitamos tanto un amplio alcance espacial (:numref:`subsec_stride_rf`) como robustez ante pequeños desplazamientos. Así, una vibración de la cámara que desplace la imagen un píxel no alterará la predicción.

<!--en:35e7fd65-->
Una *capa de pooling* cumple ambos objetivos sin añadir parámetros entrenables. Desliza una ventana por cada canal de forma independiente y resume cada parche mediante su *máximo* o su *media*. El máximo de un bloque pequeño no cambia mientras el pico de respuesta permanezca dentro del bloque. Por eso, el pooling local ofrece *tolerancia* a los desplazamientos pequeños. Por su parte, el *pooling global* abarca cada mapa de características por completo y elimina las coordenadas espaciales para producir un único vector con un valor por canal.

<!--en:70a2ce9e-->
## Max pooling y average pooling

<!--en:96f50ea3-->
Al igual que una capa convolucional, un operador de pooling desliza una ventana de forma fija (la *ventana de pooling*) sobre la entrada y calcula un único escalar de salida en cada posición. A diferencia de la convolución, la capa de pooling no tiene pesos entrenables en el núcleo (en inglés, kernel). Aplica una reducción fija y determinista a los elementos de la ventana. El *pooling por máximo* (*max pooling*) devuelve el mayor de esos elementos, mientras que el *average pooling* devuelve su media aritmética.

<!--en:aacb14ad-->
![Max pooling con una ventana de pooling de $2\times 2$. El sombreado indica el primer elemento de la salida y los elementos del tensor de entrada que intervienen en su cálculo: $\max(0, 1, 3, 4)=4$.](../img/pooling.svg)

<!--en:e1debe05-->
En la :numref:`fig_pooling`, una ventana de $2\times2$ recorre una entrada de $3\times3$ con stride 1, de izquierda a derecha y de arriba abajo. Como la ventana cabe en dos posiciones a lo largo de cada eje, la salida tiene forma de $2\times2$. Cada elemento es el máximo de la ventana correspondiente:

<!--en:0b6c9c44-->
Cinco de los nueve elementos de la entrada (0, 1, 2, 3 y 6) no son el máximo en ninguna ventana. Si los modificamos ligeramente, la salida no cambia en absoluto, porque el max pooling solo depende del elemento de mayor valor de cada ventana. El mismo procedimiento se aplica a cualquier ventana de pooling de $k_\textrm{h} \times k_\textrm{w}$.

<!--en:a0a332c0-->
A continuación implementamos la pasada hacia adelante (en inglés, forward propagation) del pooling bidimensional en `pool2d`. El bucle anidado sigue el mismo esquema que `corr2d` en la :numref:`sec_conv_layer`, pero sustituye el producto interno ponderado por `max` o `mean`. También incluimos el argumento `stride` para estudiar después el submuestreo (en inglés, downsampling).

<!--en:1969ade8-->
Al probar `pool2d` con el tensor de $3\times3$ de la :numref:`fig_pooling`, comprobamos que el max pooling devuelve 4, 5, 7 y 8.

<!--en:37f39316-->
Si aplicamos average pooling a la misma entrada, obtenemos las medias de las cuatro ventanas: 2, 3, 5 y 6.

<!--en:058c2abb-->
## Tolerancia a desplazamientos pequeños

<!--en:f35d56eb-->
¿Qué magnitud de desplazamiento espacial puede absorber el pooling? Probemos el caso más sencillo. Una capa de pooling de $2\times2$ con stride 2 divide la entrada en bloques de $2\times2$ sin solapamiento y resume cada bloque con un único valor. Imaginemos un mapa de características de $4\times4$ con una única respuesta distinta de cero, de valor 1, como la de un detector de bordes que se activa ante un borde aislado. Desplacemos esa respuesta de píxel en píxel a lo largo de la fila 1. A continuación comparamos las salidas del max pooling y del average pooling para tres columnas consecutivas.

<!--en:09dd1ba4-->
Al desplazar la respuesta de la columna 0 a la columna 1, las dos salidas del pooling permanecen idénticas a las iniciales porque ambas posiciones pertenecen al mismo bloque de $2\times2$. Si la desplazamos un píxel más, hasta la columna 2, la respuesta de entrada cruza el límite del bloque y la respuesta de salida salta a la celda contigua. Por tanto, el pooling absorbe un desplazamiento horizontal de un píxel siempre que la respuesta permanezca en su bloque, lo que ocurre para la mitad de las columnas de partida. En los demás casos, la salida se desplaza una posición. El pooling local hace que la representación sea *tolerante* a ciertos desplazamientos pequeños, aunque no garantiza la invariancia estricta frente a ellos. La :numref:`fig_pooling_shift` muestra las salidas del max pooling para las cuatro columnas.

<!--en:2d8be369-->
![Una única respuesta se desplaza por las cuatro columnas de un mapa de características de $4\times4$ (arriba). Se muestran el mapa que resulta de aplicar max pooling de $2\times2$ con stride 2 (centro) y el máximo global (abajo). Las líneas gruesas delimitan los bloques de pooling. Mientras la respuesta de entrada permanece en su bloque, la respuesta de salida conserva su posición. Cuando la primera pasa al bloque siguiente, la segunda salta a la posición contigua. El valor del máximo global permanece constante.](../img/pooling-shift.svg)

<!--en:40e6884e-->
Veamos también cómo difieren el max pooling y el average pooling al resumir un bloque. El max pooling conserva toda la intensidad de la activación (1) en cualquier posición del bloque. Así responde a la pregunta de si la característica aparece en algún punto de esa región. El average pooling devuelve 0.25 porque la característica ocupa solo una de las cuatro celdas. De este modo, mide la fracción del bloque que ocupa la característica y atenúa una respuesta intensa y aislada al promediarla con los ceros que la rodean.

<!--en:7df4381e-->
El submuestreo con stride 2 también plantea un problema sutil de procesamiento de señales cuando una característica cruza un límite de muestreo. En el caso extremo de una señal alternante de alta frecuencia $1, 0, 1, 0, \ldots$, si tomamos una de cada dos muestras, un desplazamiento de un solo píxel determina si obtenemos solo unos o solo ceros. Esta distorsión se llama *aliasing* y aparece cuando una señal varía demasiado rápido para que la frecuencia de muestreo permita distinguir sus variaciones. Afecta a toda operación de submuestreo con stride 2, ya sea por pooling o por convolución. Si aplicamos un pequeño filtro de suavizado antes del submuestreo, reducimos el aliasing :cite:`zhang2019making`. Exploraremos esta técnica en los ejercicios.

<!--en:42aa14cd-->
La tolerancia a pequeños desplazamientos fue la principal motivación original del pooling. En el Neocognitron de Fukushima :cite:`Fukushima.1980`, cada capa de células detectoras de características se combinaba con células que funcionaban de forma similar al pooling. Estas se activaban cuando aparecía una característica en cualquier punto de una región local. Una de las primeras versiones del max pooling se utilizó en el reconocimiento del habla :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`. Más tarde, en neurociencia computacional se propuso el max pooling como modelo de cómo la corteza visual combina indicios de forma jerárquica :cite:`Riesenhuber.Poggio.1999`.

<!--en:0c7ed5da-->
## Pooling global

<!--en:81a09bc1-->
¿Cómo conseguimos la invariancia a traslaciones (en inglés, translation invariance) que buscábamos en la :numref:`sec_why-conv` al preguntarnos si Wally aparece *en algún lugar* de una imagen? Como acabamos de ver, una ventana fija y pequeña no garantiza la invariancia completa. Para conseguirla, ampliamos la ventana de pooling hasta cubrir *toda* la extensión espacial de cada mapa de características. El máximo o la media de todas las posiciones espaciales da el mismo escalar esté donde esté la respuesta (fila inferior de la :numref:`fig_pooling_shift`). Esta operación se llama *pooling global* y reduce cada canal a un solo número.

<!--en:b33d7dbc-->
Sin embargo, en una red neuronal convolucional (en inglés, convolutional neural network, CNN) completa, el pooling global se aplica después de capas convolucionales con relleno con ceros (en inglés, zero padding). Estas capas solo son estrictamente equivariantes a traslaciones lejos de los márgenes de la imagen (:numref:`sec_why-conv`). Como vimos en la :numref:`subsec_padding_values`, un píxel interior participa en las nueve ventanas de un núcleo de $3 \times 3$. Un píxel del margen que no está en una esquina participa en seis ventanas y uno de una esquina, en cuatro. Así, el máximo global de una respuesta aislada permanece constante al cambiar de columna, pero la media global disminuye cuando una característica llega al margen con relleno. Por tanto, las pilas de capas convolucionales con stride 1 que terminan en pooling global son estrictamente invariantes a los desplazamientos que mantienen el contenido relevante lejos de los márgenes. En los demás casos, la invariancia es aproximada. Las capas con stride mayor que 1 debilitan esta garantía. Debido al aliasing, incluso lejos de los márgenes solo se garantiza la invariancia exacta si el desplazamiento es múltiplo del producto de los strides.

<!--en:89e11729-->
En las arquitecturas modernas del :numref:`chap_modern_cnn`, las dos funciones del pooling suelen separarse. En las etapas intermedias, el submuestreo espacial suele hacerse con convoluciones de stride 2. Estas aprenden a ponderar los elementos de cada ventana en lugar de aplicar una regla fija, como tomar el máximo o la media. Al final de la red se aplica *global average pooling* :cite:`Lin.Chen.Yan.2013` antes del clasificador lineal final. LeNet, la arquitectura clásica que construiremos en la siguiente sección, es anterior a ambas prácticas.

<!--en:c93fd141-->
## Relleno y stride

<!--en:033a3b60-->
En el pooling, la ventana recorre la cuadrícula espacial igual que en una convolución. Por eso, los frameworks de aprendizaje profundo usan los mismos argumentos para especificar la forma de la ventana, el relleno (en inglés, padding) y el stride en las capas de pooling. La forma de la salida se calcula con la misma fórmula que en la :numref:`sec_padding`. Si añadimos $p$ píxeles de relleno en cada extremo de un eje de longitud $n$ y usamos una ventana de tamaño $k$ con stride $s$, obtenemos $\lfloor(n+2p-k)/s\rfloor+1$ salidas a lo largo de ese eje. La única diferencia es sutil y está en el *valor* que se usa para rellenar el margen. Para ver cómo funcionan las capas de pooling integradas, construimos primero un tensor de cuatro dimensiones que contiene un solo mapa de características de $4\times4$ con elementos del 0 al 15.

<!--en:7f76be93-->
Como el pooling suele resumir regiones que no se superponen, la mayoría de los frameworks usan por defecto un stride igual al tamaño de la ventana de pooling. Así, las ventanas cubren la entrada sin superponerse. En la entrada de $4\times4$, una ventana de $3\times3$ con stride 3 solo cabe en una posición, por lo que la capa devuelve el máximo del bloque de $3\times3$ de la esquina superior izquierda (10). Como el pooling no tiene pesos entrenables, no hace falta inicializar ningún parámetro de la capa.

<!--en:0a4a16a1-->
Sin embargo, la función `nnx.max_pool` usa por defecto un stride de 1, por lo que especificamos `strides` de forma explícita.

<!--en:adf5335d-->
Podemos cambiar estos valores predeterminados si queremos que las ventanas se superpongan o si queremos especificar el relleno. Con un relleno de 1 y un stride de 2, la salida tiene un tamaño de $\lfloor(4+2-3)/2\rfloor+1 = 2$ tanto en altura como en anchura.

<!--en:0bb2fdd0-->
¿Con qué valor conviene rellenar el margen en una capa de pooling? En una convolución, cada cero de relleno aporta cero a la suma ponderada, sea cual sea el peso que lo multiplica. En el max pooling, en cambio, el elemento neutro es $-\infty$. Ninguna celda de relleno puede superar el valor de una activación de la entrada, de modo que cada salida es el máximo de los elementos de entrada que abarca la ventana. En el ejemplo anterior, cada ventana abarca uno de dos conjuntos de filas de la entrada, $\{0, 1\}$ o $\{1, 2, 3\}$, y uno de esos mismos conjuntos de columnas. Los cuatro máximos son 5, 7, 13 y 15. El relleno con $-\infty$ también conserva la equivarianza ante desplazamientos en el *valor* de las activaciones. Si sumamos una constante a cada elemento de la entrada, esa misma constante se suma a cada salida del pooling. Podemos comprobarlo con `X - 16`, cuyos elementos son todos estrictamente negativos.

<!--en:728b7c1d-->
Como esperábamos, cada salida disminuye exactamente en 16. Si la capa hubiera usado ceros como relleno, las tres ventanas que tocan el margen habrían devuelto 0. El resultado habría sido incorrecto porque 0 es mayor que todos los valores negativos de la entrada.

<!--en:c490c62c-->
El average pooling no tiene una constante neutra análoga. Si contamos los ceros de relleno en el denominador, las medias en los márgenes quedan sesgadas hacia 0. Para evitar ese sesgo, dividimos solo por el recuento de elementos de la entrada que abarca cada ventana.

<!--en:4a3217eb-->
Aquí el average pooling cuenta por defecto los ceros de relleno (`count_include_pad=True`). Con `count_include_pad=False`, solo se promedian los elementos de la entrada que hay en cada ventana.

<!--en:70d6b165-->
Con `tf.keras.layers.AvgPool2D` y `padding='same'`, solo se promedian los elementos de la entrada que hay en cada ventana.

<!--en:ec7f4e81-->
## Múltiples canales

<!--en:f45817df-->
Una capa convolucional combina la información de todos los canales de entrada al sumar sus contribuciones (:numref:`sec_channels`). En cambio, una capa de pooling procesa cada canal por separado. Por tanto, la salida siempre tiene exactamente el mismo número de canales que la entrada. Para comprobarlo, concatenamos `X` y `X + 1` a lo largo del eje de canales y obtenemos un tensor de dos canales.

<!--en:179c9726-->
Al aplicar la operación de pooling anterior (relleno de 1 y stride de 2), obtenemos dos canales de salida. El primero reproduce los valores 5, 7, 13 y 15. El segundo devuelve esos mismos valores incrementados en 1.

<!--en:1fddc623-->
En el resultado, el eje de canales va después de los ejes espaciales, por lo que los dos canales aparecen uno junto al otro en el último eje.

<!--en:ef68dcb8-->
Como el pooling no tiene pesos entrenables, se limita a resumir las características que detectan las capas convolucionales anteriores. Con las convoluciones, el relleno, el stride, la dilatación, los mapas de características multicanal y el pooling, ya tenemos todos los componentes para construir y entrenar una red neuronal convolucional completa. A continuación la compararemos directamente con los MLP que vimos antes.

<!--en:30ac03ff-->
## Resumen

<!--en:dd1d2041-->
Las capas de pooling resumen cada ventana espacial de un mapa de características de entrada mediante su máximo o su media. No añaden parámetros entrenables y procesan cada canal por separado. Para calcular la forma de la salida se aplican las mismas reglas de relleno y stride que en las convoluciones. El max pooling rellena los márgenes con $-\infty$ para que las posiciones de relleno nunca afecten al máximo. Una capa de pooling de $2\times2$ con stride 2 reduce a la mitad la resolución espacial en cada eje. La capa absorbe los pequeños desplazamientos de una respuesta dentro de un mismo bloque. Si la respuesta cruza la frontera entre dos bloques, la salida cambia de forma abrupta. El max pooling conserva la activación máxima de cada región, mientras que el average pooling atenúa los picos aislados al promediarlos con los demás valores de la ventana. Por último, el pooling global reduce cada mapa de características a un solo escalar. Si se aplica después de capas con stride 1, la invariancia a traslaciones es total para los patrones del interior y aproximada cerca de los márgenes con relleno. Con capas de stride mayor que 1, la invariancia solo es exacta para desplazamientos múltiplos del producto de los strides.

<!--en:2294243a-->
## Ejercicios

<!--en:2a8148cd-->
1. **Variantes del pooling.**
    1. ¿Hace falta una capa específica para el pooling por mínimo o se puede expresar este cálculo mediante una operación que ya se presentó en esta sección?
    1. El *pooling con softmax* con temperatura $\tau > 0$ sustituye los elementos de la ventana $x_1, \ldots, x_m$ por su media ponderada con los pesos de la función softmax
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       Calcule los límites de esta media cuando $\tau \to 0$ y cuando $\tau \to \infty$. Indique un costo adicional del pooling con softmax respecto al max pooling.

<!--en:726decd1-->
2. **Aliasing y BlurPool.** El submuestreo directo con stride 2 conserva uno de cada dos elementos de la entrada. Mida la frecuencia en ciclos por muestra de entrada. Así, las señales unidimensionales $(1, 0, 1, 0, 1, 0)$ y $(0, 1, 0, 1, 0, 1)$ tienen ambas una frecuencia de $\tfrac{1}{2}$.
    1. Aplique el submuestreo directo con stride 2 a ambas señales, que solo difieren en un desplazamiento de una posición, y compare las dos salidas. ¿Por qué se llama *aliasing* a este fenómeno?
    1. ¿Qué frecuencias de entrada puede representar fielmente el submuestreo con stride 2?
    1. BlurPool :cite:`zhang2019making` contrarresta el aliasing al aplicar un pequeño filtro de media antes del submuestreo. Calcule la salida de BlurPool para cada una de las dos señales anteriores con el filtro de caja de dos coeficientes $(\tfrac{1}{2}, \tfrac{1}{2})$. ¿Con qué operación de pooling de esta sección coincide?

<!--en:786ccf6e-->
3. [code] **Pasada hacia atrás del max pooling.** Deduzca el gradiente del max pooling bidimensional respecto a la entrada para una ventana de $k_\textrm{h} \times k_\textrm{w}$ con stride igual al tamaño de la ventana. Implemente su cálculo sin diferenciación automática. Para comprobar el resultado, aplique la operación integrada de max pooling de esta sección a un tensor aleatorio pequeño y calcule el gradiente mediante diferenciación automática. Compruebe que el error relativo de su implementación respecto a ese gradiente sea inferior a $10^{-4}$.

    *Adaptado de Stanford CS231n, [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/), ConvolutionalNetworks, implementación directa de la pasada hacia atrás del max pooling.*

<!--en:aa5dc1e5-->
4. **Max pooling mediante ReLU.** ● Una convolución es lineal, por lo que no puede calcular un máximo por sí sola.
    1. Exprese $\max(a, b)$ usando solo operaciones afines y $\textrm{ReLU}(x) = \max(0, x)$.
    1. Use esta expresión para implementar el max pooling con capas convolucionales y capas ReLU apiladas.
    1. Cuente cuántos canales por capa y cuántas capas ReLU requiere su implementación para una ventana de $2 \times 2$ y para una de $3 \times 3$. ¿Cómo crece el número de capas ReLU al aumentar el número de elementos de la ventana?

<!--en:ca3b0d45-->
[Discusiones](https://d2l.discourse.group/t/71)

<!--en:a34e1b18-->
[Discusiones](https://d2l.discourse.group/t/72)

<!--en:886c76c6-->
[Discusiones](https://d2l.discourse.group/t/274)

<!--en:427755e2-->
[Discusiones](https://d2l.discourse.group/t/17999)

<!--en:a8baa677-->
Capas de pooling<br>**max pooling y average pooling · tolerancia local a desplazamientos · aliasing · pooling global · relleno con −∞**

<!--en:a65bc89b-->
::: {.slide title="Por qué los mapas de características equivariantes necesitan agregación espacial"}

<!--en:3c60aaa5-->
[Motivación y problema de la sensibilidad a los desplazamientos]{.kicker}

<!--en:e1508917-->
- **Sensibilidad a desplazamientos de un píxel:** Si la imagen de entrada se desplaza 1 píxel, las activaciones que responden a bordes se desplazan también 1 píxel en cada mapa de características.

<!--en:b71ac0b2-->
- **Tolerancia y submuestreo:** Los clasificadores necesitan estabilidad ante pequeños desplazamientos y una reducción progresiva de la resolución espacial.

<!--en:222e735f-->
- **Pooling sin parámetros:** En cada canal se resume cada parche de $k \times k$ por su **máximo** o su **media** ($0$ pesos entrenables).

<!--en:471a5a3b-->
::: {.slide title="Max pooling y average pooling"}

<!--en:9a9125e4-->
[Reducciones deterministas con ventana deslizante]{.kicker}

<!--en:9387a0db-->
Una ventana de pooling de $k_\textrm{h} \times k_\textrm{w}$ recorre la cuadrícula de entrada igual que en `corr2d`, pero aplica una reducción fija (`max` o `mean`) en lugar de un producto interno ponderado:

<!--en:97bd32d4-->
- **Max pooling de $2 \times 2$ ($s=1$) sobre una entrada de $3 \times 3$:**
  $\max(0,1,3,4) = 4$, $\max(1,2,4,5) = 5$, $\max(3,4,6,7) = 7$, $\max(4,5,7,8) = 8$.

<!--en:cc6074fe-->
- **Distribución del gradiente en la retropropagación:** El max pooling asigna el 100 % del gradiente entrante a un único elemento de cada ventana, el que alcanza el máximo. El average pooling lo reparte por igual entre todos los elementos (una fracción de $1 / (k_\textrm{h} k_\textrm{w})$ para cada uno).

<!--en:2869a7aa-->
::: {.slide title="Implementación del pooling 2D desde cero"}

<!--en:819c2547-->
[Sustitución del producto interno con el núcleo por el máximo o la media]{.kicker}

<!--en:cffee92f-->
La función `pool2d` sigue el esquema de `corr2d`. La esquina superior izquierda avanza en pasos de tamaño `stride` y cada ventana de $k_\textrm{h} \times k_\textrm{w}$ se reduce con `.max()` o `.mean()`:

<!--en:ef77fef7-->
::: {.slide title="Comparación de las salidas del max pooling y del average pooling"}

<!--en:44bb56d5-->
[Conservación de la activación máxima frente al promedio espacial]{.kicker}

<!--en:6861c156-->
::: {.slide title="Prueba de tolerancia al desplazamiento de un impulso"}

<!--en:97844879-->
[Respuesta del pooling de 2×2 con stride 2 a desplazamientos de 1 píxel]{.kicker}

<!--en:dc8e9cf4-->
- **Desplazamiento dentro del bloque ($j=0 \to 1$):** El $100\%$ de la salida permanece igual.

<!--en:91f16320-->
- **Salto al cruzar la frontera ($j=1 \to 2$):** El pico pasa al bloque de $2 \times 2$ de la derecha.

<!--en:3f1cb0f0-->
::: {.slide title="Tolerancia local a los desplazamientos frente a invariancia global"}

<!--en:8531bc94-->
[Por qué el pooling local absorbe la mitad de los desplazamientos de 1 píxel]{.kicker}

<!--en:f5e5c8dc-->
Al desplazar el impulso por las cuatro columnas de la cuadrícula de $4 \times 4$, se compara el pooling local de $2 \times 2$ con stride 2 (centro) con el pooling global sobre toda la cuadrícula (abajo):

<!--en:bb265c92-->
- **Pooling local ($k \times k$, stride $k$):** Absorbe un desplazamiento horizontal de 1 píxel hacia la derecha siempre que el pico no parta de la última columna de su bloque. Esto ocurre en una fracción $(k - 1)/k$ de las columnas de partida ($50\%$ para $k = 2$, $67\%$ para $k = 3$).

<!--en:2aaeb04a-->
- **Intensidad de la señal con el máximo y con la media:** El max pooling conserva toda la amplitud del impulso ($1.0$) en cualquier posición del bloque (*«¿Apareció la característica?»*). El average pooling multiplica la amplitud de una respuesta aislada por $1/k^2 = 0.25$ en el bloque de 2×2 del ejemplo (*«¿Qué fracción del bloque ocupó?»*).

<!--en:e0e8ce9f-->
::: {.slide title="Un problema del procesamiento de señales: el aliasing en el submuestreo"}

<!--en:59b20ed5-->
[Por qué un desplazamiento de 1 píxel puede invertir el resultado del submuestreo con stride 2 en una señal de alta frecuencia]{.kicker}

<!--en:39119cd4-->
- **Aliasing en la frecuencia de Nyquist:** Para $\mathbf{x} = (1,0,1,0,1,0)$, el submuestreo directo con stride 2 produce $(1,1,1)$. Al desplazar la señal 1 píxel, $T_1 \mathbf{x} = (0,1,0,1,0,1)$, la salida cambia a $(0,0,0)$.

<!--en:083ee9ea-->
- **Solución con BlurPool (Zhang, 2019):** Aplicar el filtro de caja de paso bajo $[\tfrac{1}{2}, \tfrac{1}{2}]$ antes del submuestreo con stride 2 (el equivalente en 2D es el average pooling de $2 \times 2$) da la misma salida para ambas señales: $(0.5, 0.5, 0.5)$.

<!--en:dbe2f66d-->
::: {.slide title="Pooling global y límites de la invariancia en los márgenes de la imagen"}

<!--en:818eee33-->
[Reducción de cada mapa de características a un solo escalar]{.kicker}

<!--en:97f0696b-->
- **Pooling global ($H \times W \to 1 \times 1$):** Reduce cada canal a un escalar y forma así un vector de dimensión $c_\textrm{o}$. El cabezal denso ya no necesita pesos específicos para cada posición espacial.

<!--en:6ec45b91-->
- **Invariancia exacta en el interior:** El máximo global vale $1$ en cualquier posición del impulso.

<!--en:94f337bf-->
- **Efecto del relleno con ceros:** En las convoluciones anteriores con relleno, un píxel interior participa en 9 ventanas y uno del margen, fuera de las esquinas, en 6 (medias de $9/16$ y $6/16$, respectivamente).

<!--en:27c279ca-->
::: {.slide title="Capas de pooling integradas: stride predeterminado para ventanas sin solapamiento"}

<!--en:beb0ee8b-->
[Valores predeterminados de los frameworks y tensores de entrada 4D]{.kicker}

<!--en:f5e29b7a-->
::: {.slide title="Relleno y stride personalizados en las capas de pooling"}

<!--en:643e4e39-->
[La misma fórmula que en las convoluciones para calcular la forma de la salida]{.kicker}

<!--en:fd1bd384-->
Al cambiar los valores predeterminados a `padding=1` y `stride=2` para una ventana de $3 \times 3$, se obtiene una salida de tamaño $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$:

<!--en:c1c9ad15-->
::: {.slide title="Un detalle de implementación: por qué el max pooling rellena los márgenes con −∞"}

<!--en:07d6c6b2-->
[Elementos neutros y equivarianza al sumar una constante a las activaciones]{.kicker}

<!--en:5d00534b-->
- **Elemento neutro $-\infty$:** Los valores de relleno del margen nunca superan las activaciones negativas de la entrada ($\max(\mathbf{X}-16) = \max(\mathbf{X})-16$).

<!--en:0daf6482-->
- **Opción de AvgPool:** Usar `count_include_pad=False` para dividir solo por el número de píxeles de la entrada que hay en cada ventana.

<!--en:9dcbe32a-->
::: {.slide title="Independencia de los canales en las capas de pooling"}

<!--en:bd620028-->
[Una reducción espacial por canal, sin mezclar canales]{.kicker}

<!--en:61d8fd10-->
::: {.slide title="Evolución del pooling: convoluciones con stride mayor que 1 y global average pooling"}

<!--en:603d9a1a-->
[Cómo separan las arquitecturas modernas el submuestreo de la invariancia]{.kicker}

<!--en:29ac716d-->
- **Submuestreo intermedio:** Las CNN modernas (ResNet, ConvNeXt) sustituyen el pooling local fijo entre etapas por **convoluciones de stride 2** que aprenden los pesos del submuestreo.

<!--en:e4d95220-->
- **Agregación en el cabezal:** El **global average pooling** ($c \times h \times w \to c$) seguido de una sola capa lineal sustituye a los cabezales que aplanan la entrada y aplican varias capas densas. Así se elimina una proporción $>75\%$ de los parámetros.

<!--en:0e2f10cd-->
::: {.slide title="Repaso de conceptos: funcionamiento del pooling e invariancia"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:ec87df8e-->
Comprobar lo aprendido sobre las formas de los tensores en el pooling, el costo de cálculo y la tolerancia a los desplazamientos:

<!--en:a593fc8c-->
1. **Primera capa de pooling de LeNet:** Recibe un mapa de características de forma $6 \times 28 \times 28$ y aplica pooling de $2 \times 2$ con stride $2$ y relleno $0$. ¿Cuál es la forma de la salida? ¿Cuántos parámetros tiene la capa y cuántas comparaciones entre pares de valores requiere en total el max pooling?

<!--en:e74475df-->
2. **Probabilidad de absorber un desplazamiento:** Un pico de activación aislado parte de un píxel $(i, j)$ elegido al azar con igual probabilidad entre todos los píxeles de un mapa de características grande. El pico se desplaza $+1$ fila y $+1$ columna (en diagonal). ¿Para qué fracción de las posiciones de partida permanece igual la salida de una capa de max pooling de $3 \times 3$ con stride 3?

<!--en:62ca5ac3-->
3. **Expresión del pooling por mínimo y del pooling con softmax:** ¿Cómo se calcula el pooling por mínimo $\min_{x \in W} x$ usando solo max pooling? En los límites de temperatura $\tau \to 0^+$ y $\tau \to \infty$, ¿qué operaciones se recuperan a partir del pooling con softmax $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$?

<!--en:942b6cee-->
**Respuestas:**
(1) La salida tiene forma de $6 \times 14 \times 14$ ($1{,}176$ valores). La capa tiene **$0$** parámetros. Cada ventana de $2 \times 2$ contiene 4 números y requiere $3$ comparaciones, para un total de $1{,}176 \times 3 = 3{,}528$ comparaciones (frente a $117{,}600$ operaciones MAC en la capa convolucional anterior).
(2) El pico permanece en su bloque de $3 \times 3$ si y solo si el índice de su fila pertenece a $\{0, 1\} \pmod 3$ y el de su columna pertenece a $\{0, 1\} \pmod 3$. Esto ocurre en una fracción $(2/3) \times (2/3) = 4/9 \approx 44.4\%$ de las posiciones.
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$. Cuando $\tau \to 0^+$, los pesos de la función softmax se concentran en los elementos que alcanzan el máximo (**max pooling**). Cuando $\tau \to \infty$, todos los pesos tienden a $1/m$ (**average pooling**).

<!--en:ba43a2dd-->
::: {.slide title="Resumen y puntos clave"}

<!--en:ce12e85f-->
[Síntesis de la sección]{.kicker}

<!--en:1df0d637-->
| Variante de pooling | Reducción por ventana | Regla de relleno | Parámetros y relación entre canales | Función en la arquitectura |

<!--en:284410c6-->
| **Max pooling ($k \times k$)** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | Relleno con $-\infty$ | $0$ parámetros, $c_\textrm{o} = c_\textrm{i}$ (cada canal se procesa por separado) | Conserva la activación máxima de la característica y dirige el gradiente al elemento que alcanza ese máximo |

<!--en:8aaeb1a1-->
| **Average pooling ($k \times k$)** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | División por el recuento de elementos de la entrada que abarca la ventana (`count_include_pad=False`) | $0$ parámetros, $c_\textrm{o} = c_\textrm{i}$ (cada canal se procesa por separado) | Atenúa el aliasing de las frecuencias altas y mide la fracción de la ventana que ocupa la característica |

<!--en:9cfcc27f-->
| **Pooling local con stride $k$** | Bloques de $k \times k$ sin solapamiento | Tamaño de salida por eje: $\lfloor (n+2p-k)/k \rfloor + 1$ | Reduce el número de posiciones espaciales en un factor de $k^2$ | En cada eje absorbe una fracción $(k-1)/k$ de los desplazamientos de 1 píxel (tolerancia local) |

<!--en:090b3f84-->
| **Pooling global ($H \times W$)** | $\max$ o $\textrm{mean}$ sobre todas las posiciones $(i,j)$ | No requiere relleno | Forma de la salida: $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | Sustituye al cabezal denso que recibe el mapa aplanado y aporta invariancia a los desplazamientos en el interior |

<!--en:fd8eb11c-->
**A continuación (§{sec_lenet}):** Se combinan convoluciones, relleno, mapas de características multicanal y pooling para construir **LeNet**, una CNN completa de extremo a extremo. Se compara LeNet con el MLP anterior en dos condiciones. En la primera, los píxeles de las imágenes de Fashion-MNIST conservan su orden original. En la segunda, se aplica la misma permutación de píxeles a todas las imágenes.
