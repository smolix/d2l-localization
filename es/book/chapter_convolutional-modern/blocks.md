<!--en:14015428-->
# Bloques, cuellos de botella y ramas: VGG, NiN y GoogLeNet

<!--en:734692bf-->
AlexNet (:numref:`sec_alexnet`) se diseñó capa por capa. En una capa se eligió un núcleo (en inglés, kernel) de $11 \times 11$, en otra se fijaron 384 canales y tras la primera, la segunda y la quinta convolución se aplicó max pooling. Ajustar cada capa a mano es viable en un modelo de ocho capas, pero pasar a veinte o más capas exige reglas de diseño sistemáticas. También llama la atención que AlexNet concentre el 92 % de sus 47 millones de parámetros en el cabezal de clasificación totalmente conectado (en inglés, fully connected classification head). Este cabezal solo requiere el 5 % de las operaciones aritméticas y depende de una tasa alta de dropout para evitar que la red memorice el conjunto de entrenamiento. Entre 2013 y 2014, tres arquitecturas que marcaron un hito abordaron sucesivamente estos cuellos de botella (en inglés, bottlenecks). Aunque hoy rara vez se despliegan estos modelos en su forma original, las ideas de diseño que introdujeron aparecen en casi todas las redes convolucionales modernas.

<!--en:59f11b2c-->
En primer lugar, con *VGG* :cite:`Simonyan.Zisserman.2014` la unidad de diseño pasó de la capa individual al *bloque* repetible. Cada bloque consta de varias convoluciones de $3 \times 3$ seguidas de pooling. Así, basta una lista compacta de especificaciones de bloques para describir toda la arquitectura. En segundo lugar, *Network in Network* (NiN) :cite:`Lin.Chen.Yan.2013` eliminó por completo el voluminoso cabezal totalmente conectado. NiN mezcla los canales en cada píxel mediante convoluciones de $1 \times 1$ y aplica global average pooling a los mapas de características (en inglés, feature maps) finales para obtener directamente una puntuación por clase. En tercer lugar, *GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` evitó tener que elegir un único tamaño de núcleo al aplicar filtros de varios tamaños en paralelo dentro de cada bloque. Los cuellos de botella de $1 \times 1$ reducen el número de canales y mantienen bajo el costo de las convoluciones más grandes. A continuación construimos las tres arquitecturas y contamos sus parámetros y sus operaciones de multiplicación y suma, como hicimos con AlexNet. Para compararlas directamente, las entrenamos en Fashion-MNIST con la misma programación cosenoidal de la tasa de aprendizaje.

<!--en:debe1453-->
## VGG: el bloque como unidad de diseño

<!--en:dd8fad6a-->
### Pilas de convoluciones de $3 \times 3$

<!--en:3f6b9c8a-->
Si aplicáramos pooling con stride 2 después de cada capa convolucional, una entrada de anchura $d$ admitiría como máximo $\lfloor\log_2 d\rfloor$ capas antes de reducirse a $1 \times 1$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Para aumentar la profundidad, en cada resolución espacial hay que apilar varias convoluciones con stride 1 que conserven la forma antes de aplicar el submuestreo (en inglés, downsampling).

<!--en:71ea682c-->
VGG :cite:`Simonyan.Zisserman.2014` adoptó como norma el núcleo de $3 \times 3$, el filtro simétrico más pequeño que abarca los vecinos de la izquierda, la derecha, arriba y abajo. Dos capas de $3 \times 3$ apiladas cubren el mismo campo receptivo de $5 \times 5$ que una capa de $5 \times 5$, con $2 \cdot 9c^2 = 18c^2$ pesos en lugar de $25c^2$. Tres capas de $3 \times 3$ apiladas cubren una ventana de $7 \times 7$ con $27c^2$ pesos en lugar de $49c^2$ e introducen tres no linealidades ReLU en lugar de una. Un *bloque VGG* apila `num_convs` convoluciones de $3 \times 3$ con relleno (en inglés, padding) y ReLU. A continuación aplica max pooling de $2 \times 2$ con stride 2.

<!--en:0dbd5afd-->
### La red VGG

<!--en:76991338-->
Una red VGG completa encadena estos bloques y añade al final el cabezal de clasificación denso de AlexNet. El cabezal consta de dos capas ocultas de 4096 unidades cada una, ambas con dropout, seguidas de la capa de salida. La :numref:`fig_vgg` compara VGG-11 con AlexNet. Cada una de las cinco etapas de pooling reduce a la mitad ambas dimensiones espaciales. En conjunto, las cinco etapas reducen la entrada de $224 \times 224$ a $7 \times 7$. A su vez, el número de canales se duplica de una etapa a la siguiente hasta llegar a 512.

<!--en:078f5220-->
![AlexNet (izquierda) y VGG-11 (derecha) para imágenes de un solo canal de $224 \times 224$ y diez clases. La entrada está en la parte inferior. En AlexNet, las capas se eligen una a una. VGG repite un mismo bloque de varias convoluciones de $3 \times 3$ seguidas de max pooling, con un número creciente de canales.](../img/arch-vgg.svg)

<!--en:eb54da00-->
Dos enteros especifican por completo cada bloque VGG (el número de convoluciones y el número de canales de salida). Por eso podemos pasar el tronco convolucional completo como una lista de tuplas `(num_convs, out_channels)` (`arch`). VGG define toda una *familia parametrizada* de arquitecturas. VGG-11, VGG-16 y VGG-19 comparten la misma clase y solo difieren en `arch`. La aportación más duradera de VGG fue representar la topología de la red mediante datos modulares, sin tener que programar a mano cada conexión. Como en la :numref:`sec_alexnet`, en todas las redes de esta sección usamos la inicialización normal de He para los pesos e inicializamos los sesgos en cero.

<!--en:4da14f49-->
Al igual que en AlexNet, construimos las redes con contenedores `HybridSequential` y bloques `HybridBlock`. Con `hybridize()` compilamos cada red en un único grafo. La capa `Dense` de Gluon aplana la entrada, por lo que el cabezal no necesita una capa de aplanamiento.

<!--en:6bf815dd-->
Al igual que en AlexNet, `Trainer` llama a `weight_init` en cada capa una vez que el primer minilote (en inglés, minibatch) ha determinado las formas de los parámetros de las capas de inicialización diferida.

<!--en:c38ad8f5-->
`he()` asigna a cada capa su propio inicializador, ya que un inicializador de Keras sin semilla explícita devuelve los mismos valores en cada llamada.

<!--en:29e469ea-->
El diccionario `init` proporciona a cada capa el inicializador de pesos y los flujos de números aleatorios.

<!--en:211ab761-->
`VGG` recibe el tamaño de la imagen en `input_shape` porque las capas de NNX necesitan conocer el tamaño de su entrada en el momento de su creación. La primera capa totalmente conectada lee $h w c$ números si el mapa de características final tiene $h \times w$ píxeles y $c$ canales.

<!--en:ce5d79ce-->
VGG-11, la variante más pequeña del artículo original, apila cinco bloques con (1, 1, 2, 2, 2) capas convolucionales y (64, 128, 256, 512, 512) canales, respectivamente. Las ocho capas convolucionales y las tres capas densas suman 11 capas con parámetros. Examinemos las formas de los tensores intermedios para una sola imagen de $224 \times 224$.

<!--en:c53876b3-->
El último bloque convolucional produce un tensor de $512 \times 7 \times 7$ que, al aplanarse, proporciona las 25 088 características que recibe el cabezal denso. Si repetimos el recuento capa por capa que hicimos para AlexNet, vemos que VGG-11 tiene 128.8 millones de parámetros y realiza 7500 millones de operaciones de multiplicación y suma por imagen, ocho veces el cómputo de AlexNet. Una vez más, los parámetros y el cómputo se concentran en partes distintas de la red. El cabezal denso reúne el 93 % de todos los pesos y solo su primera matriz, de $25{,}088 \times 4096$, contiene 103 millones de parámetros.

<!--en:70d292d9-->
### Entrenamiento

<!--en:7fb7b362-->
Para una demostración con Fashion-MNIST, dedicar ocho veces el cómputo de AlexNet resulta excesivo. Por eso entrenamos una VGG-11 con la cuarta parte de la anchura original, con 16, 32, 64, 128 y 128 canales en los bloques sucesivos. Esta red realiza 512 millones de operaciones de multiplicación y suma por imagen, aproximadamente la mitad de los 938 millones de AlexNet. Mantenemos los demás ajustes de entrenamiento de la :numref:`sec_alexnet`. Ampliamos las imágenes a $224 \times 224$, usamos un tamaño del lote de 128 y entrenamos durante 10 épocas con descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD). Para aplicar el calentamiento inicial y el posterior decaimiento cosenoidal de la :numref:`sec_alexnet`, reutilizamos `configure_optimizers` de AlexNet.

<!--en:bec8842c-->
El único hiperparámetro que varía entre las redes de esta sección es la tasa de aprendizaje máxima. Con un máximo de 0.1, varias de las arquitecturas sin normalización que veremos a continuación rozan el límite de la estabilidad. En algunas ejecuciones, el entrenamiento diverge o la exactitud se estanca en el nivel que se obtendría al predecir al azar. Por eso entrenamos esos modelos con un máximo de 0.03. La VGG con la cuarta parte de la anchura original se entrena de forma estable con 0.1 y gana entre 1.5 y 2 puntos porcentuales respecto a 0.03, por lo que usamos 0.1.

<!--en:be5ef793-->
Con el calentamiento inicial y el posterior decaimiento cosenoidal, entrenamos la `VGG` de anchura reducida a la cuarta parte durante 10 épocas con imágenes de Fashion-MNIST de $224 \times 224$. Guardamos la trayectoria de la exactitud de validación en `val_acc['VGG']`.

<!--en:53d06342-->
La VGG con la cuarta parte de la anchura original alcanza una exactitud de validación de aproximadamente el 93 %. Supera a AlexNet en dos puntos porcentuales con cerca de la mitad de las operaciones aritméticas. Gran parte de esa ventaja se debe a la mayor tasa de aprendizaje. Como comprobaremos en breve, con la tasa máxima de 0.03 de AlexNet, la misma VGG termina ligeramente por debajo del 92 %. Sin embargo, reducir la anchura del tronco convolucional deja un problema pendiente. Aunque las convoluciones solo suman 0.6 millones de parámetros, el cabezal denso todavía conecta $128 \times 7 \times 7 = 6272$ activaciones con 4096 unidades ocultas. El cabezal concentra así 42.5 millones de los 43.1 millones de parámetros del modelo, un sorprendente 99 %. Los bloques dieron al cuerpo de la red una estructura regular, pero el cabezal sigue tan sobredimensionado como antes.

<!--en:bfb24bf3-->
## NiN: convoluciones de $1 \times 1$ y global average pooling

<!--en:6abc2384-->
Un cabezal de clasificación denso consume decenas de millones de parámetros porque asigna un peso distinto a cada conexión entre una posición espacial de un canal y una unidad oculta. Toda esa capacidad cumple una sola tarea: resumir los mapas de características finales en un logit por clase. Con *Network in Network* (NiN) se plantea una pregunta: ¿podemos prescindir por completo del cabezal denso y, al mismo tiempo, enriquecer la no linealidad de cada bloque convolucional? Recordemos que una convolución estándar seguida de una ReLU solo aplica un filtro lineal a cada parche local y un umbral a su respuesta. Para calcular una función no lineal más rica sobre la misma ventana espacial sin ampliar el núcleo, podemos apilar capas que mezclen los canales en cada píxel. Eso es precisamente lo que hacen las convoluciones de $1 \times 1$ que presentamos en la :numref:`subsec_1x1`.

<!--en:4831b688-->
### Bloques NiN

<!--en:195f8123-->
Una convolución de $1 \times 1$ aplica la misma capa totalmente conectada a cada píxel por separado. Por eso, si después de una convolución espacial aplicamos dos convoluciones de $1 \times 1$, cada una seguida de una ReLU, obtenemos en cada posición espacial un pequeño perceptrón multicapa (en inglés, multilayer perceptron, MLP) con una sola capa oculta. De ahí el nombre *Network in Network*. La :numref:`fig_nin` compara el cabezal denso de VGG con la parte final de NiN.

<!--en:4eb38e1a-->
![El cabezal de VGG (izquierda) y la parte final de NiN (derecha), ambos para diez clases. La entrada aparece abajo. VGG aplana el último mapa de características y lo pasa a las capas totalmente conectadas. Tras el dropout, el último bloque de NiN aplica una convolución de $3 \times 3$ y dos de $1 \times 1$, sin ReLU después de la última. El bloque produce un canal por clase y el global average pooling convierte cada canal en una puntuación.](../img/arch-nin.svg)

<!--en:7d7f64a2-->
### Global average pooling

<!--en:84f24cf0-->
En su red troncal (en inglés, backbone), NiN adopta los tamaños de núcleo y el número de canales de las primeras capas de AlexNet. Los tres primeros bloques comienzan con convoluciones de $11 \times 11$, $5 \times 5$ y $3 \times 3$, con 96, 256 y 384 canales, respectivamente. Después de cada bloque se aplica max pooling de $3 \times 3$ con stride 2. En la parte final de la red, sin embargo, NiN se aparta del diseño de AlexNet y VGG. Tras el dropout, un cuarto bloque NiN de 384 canales termina en una convolución de $1 \times 1$ con tantos canales de salida como clases (10 en Fashion-MNIST). El *global average pooling* calcula la media de cada uno de esos diez mapas de características sobre todas sus posiciones espaciales y produce directamente los diez logits de clase. Como el cabezal de pooling no tiene parámetros, el propio bloque final debe aprender a producir activaciones cuya media espacial sea alta en el canal de la clase correcta.

<!--en:4b90a4d9-->
Cuando pasamos `num_classes` a `nin_block`, omitimos la activación ReLU tras la última convolución de $1 \times 1$ porque sus salidas son puntuaciones de clase sin transformar. Aplicarles una ReLU podría desactivar una clase de forma permanente. Si todos los valores del canal de esa clase fueran negativos en todas las posiciones y para todos los ejemplos del conjunto de datos, el logit sería cero para cada ejemplo. Mientras se mantuviera esa condición, el gradiente respecto a los pesos de ese canal también sería cero y el SGD no podría reactivarlo mediante una actualización de esos pesos.

<!--en:9700d406-->
Además del ahorro de parámetros, el global average pooling ofrece una segunda ventaja conceptual. Las convoluciones son equivariantes a traslaciones y la media sobre todas las posiciones espaciales es invariante a permutaciones. Por tanto, salvo por los efectos del borde de la imagen y del stride, las puntuaciones de las clases no dependen de *dónde* aparece el objeto en la imagen. En cambio, un cabezal denso con entrada aplanada asigna pesos distintos a cada posición espacial y debe aprender de nuevo a reconocer cada objeto en cada posición.

<!--en:c178d69b-->
Sigamos los cambios de forma de los tensores para una sola entrada de $224 \times 224$.

<!--en:f99ca3ba-->
Como en AlexNet, las dimensiones espaciales se reducen sucesivamente de 224 a 54, 26, 12 y 5. A continuación, el último bloque NiN produce diez mapas de puntuaciones de $5 \times 5$ que el global average pooling resume en diez logits. Al eliminar el cabezal denso, el número de parámetros baja a solo 3.4 millones, el 7 % de los de AlexNet. Sin embargo, el costo aritmético sigue siendo comparable: 798 millones de operaciones de multiplicación y suma por imagen frente a los 938 millones de AlexNet. Esto se debe a que las convoluciones adicionales de $1 \times 1$ trasladan parte del cómputo al cuerpo convolucional.

<!--en:513da5f5-->
### Entrenamiento de NiN

<!--en:def88d1b-->
Para entrenar NiN, usamos en el optimizador la misma programación cosenoidal de la tasa de aprendizaje que en VGG. Fijamos la tasa máxima en 0.03 porque con 0.1 el entrenamiento diverge en algunas ejecuciones.

<!--en:385f30aa-->
Tras 10 épocas, NiN alcanza una exactitud de validación de aproximadamente el 89 %. Queda unos dos puntos porcentuales por debajo de AlexNet y cuatro por debajo de la VGG con la cuarta parte de la anchura original. La pérdida de entrenamiento termina cerca de 0.30 (frente a unos 0.22 en AlexNet) y la pérdida de validación se mantiene cerca de la de entrenamiento. Esto indica que, con 10 épocas, NiN presenta un ligero subajuste (en inglés, underfitting) y ningún sobreajuste (en inglés, overfitting). Dado su costo aritmético, los resultados de NiN como arquitectura son modestos. Su contribución más duradera son los dos componentes reutilizables que popularizó: las convoluciones de $1 \times 1$ que mezclan los canales y los cabezales de global average pooling.

<!--en:e79ddcb0-->
### Un cabezal con pooling para VGG

<!--en:09a0e42f-->
Como NiN cambia a la vez el cuerpo convolucional y el cabezal de clasificación, su exactitud por sí sola no revela cuánto aportaba el cabezal denso. Para aislar esa contribución, conservamos intacto el cuerpo de la VGG con la cuarta parte de la anchura original y redefinimos solo `VGG.head`. En `PooledVGG`, el global average pooling resume cada uno de los 128 canales de salida del último bloque en un valor. Una sola capa lineal transforma esas 128 características directamente en puntuaciones para las diez clases. Así eliminamos 42.5 millones de los 43.1 millones de parámetros de la red y el mismo número de operaciones de multiplicación y suma.

<!--en:52776463-->
Con una tasa de aprendizaje máxima de 0.1, el entrenamiento de `PooledVGG`, al igual que el de `NiN`, puede divergir o colapsar. Por eso entrenamos `VGG` y `PooledVGG` con la misma tasa de aprendizaje máxima, `lr=0.03`, y guardamos la exactitud de validación final de cada modelo en `heads`.

<!--en:54984f27-->
`PooledVGG` termina con una exactitud de validación de entre el 89 % y el 90 %, unos dos puntos porcentuales por debajo de la `VGG` con cabezal denso (entre el 91 % y el 92 % con la misma tasa máxima de 0.03). Su pérdida de entrenamiento también es mayor (cerca de 0.25 frente a cerca de 0.20). Así, cuando entrenamos este cuerpo convolucional estrecho durante 10 épocas en Fashion-MNIST, la capacidad adicional del cabezal denso aporta unos dos puntos porcentuales de exactitud, pero el cabezal consume el 99 % de los parámetros del modelo.

<!--en:ad6b848c-->
## GoogLeNet: bloques con varias ramas

<!--en:91b674ce-->
Hasta aquí, todas las arquitecturas nos han obligado a elegir un único tamaño de núcleo por capa. Un núcleo de $1 \times 1$ mezcla los canales en cada posición, uno de $3 \times 3$ capta texturas finas y uno de $5 \times 5$ abarca regiones más amplias. Sin embargo, en las fotografías reales aparecen objetos a todas las escalas. GoogLeNet evita tener que elegir. Su *bloque Inception* procesa la misma entrada en paralelo con núcleos de distintos tamaños y concatena las salidas a lo largo del eje de canales. Aplicar directamente filtros de varios tamaños a la vez dispararía tanto el número de parámetros como el costo de cálculo. Por eso GoogLeNet usa la convolución de $1 \times 1$ de NiN como cuello de botella para reducir la dimensionalidad antes de cada filtro espacial costoso.

<!--en:c0b25dcc-->
### El bloque Inception

<!--en:de521f68-->
Como muestra la :numref:`fig_inception`, cada bloque Inception envía la misma entrada a cuatro ramas paralelas. La rama (1) aplica una convolución de $1 \times 1$. La (2) reduce el número de canales con una convolución de $1 \times 1$ y luego aplica una de $3 \times 3$. La (3) reduce el número de canales con una convolución de $1 \times 1$ y luego aplica una de $5 \times 5$. La (4) aplica una capa de max pooling de $3 \times 3$ con stride 1 y después una convolución de $1 \times 1$. Cada rama usa el relleno necesario para conservar la altura y la anchura de la entrada. Así podemos concatenar las cuatro salidas a lo largo del eje de canales. Al ajustar el número de canales de cada rama, distribuimos la capacidad del bloque entre las distintas escalas espaciales. (El nombre del bloque es un guiño a la película *Inception* y al meme del aprendizaje profundo «tenemos que ir más profundo»).

<!--en:fd7b1972-->
![Bloque Inception con la entrada en la parte inferior. Cuatro ramas paralelas procesan la misma entrada con núcleos de distintos tamaños. Las convoluciones de $1 \times 1$ reducen el número de canales antes de las convoluciones de $3 \times 3$ y $5 \times 5$. Las salidas de las ramas se concatenan a lo largo del eje de canales. Las formas corresponden al primer bloque Inception de GoogLeNet para una entrada de $224 \times 224$.](../img/arch-inception-block.svg)

<!--en:9c4879f5-->
El primer bloque Inception de GoogLeNet ilustra cuánto se ahorra al reducir el número de canales con convoluciones de $1 \times 1$. Para una entrada de $224 \times 224$, el bloque recibe 192 canales con una resolución de $28 \times 28$ (:numref:`fig_inception`). Con las anchuras de rama $c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$ y $c_4 = 32$, produce $64 + 128 + 32 + 32 = 256$ canales con la misma resolución de $28 \times 28$. Aplicar una convolución de $5 \times 5$ directamente de 192 canales a 32 requeriría $25 \cdot 192 \cdot 32 = 153{,}600$ pesos. Si primero proyectamos los 192 canales a 16, solo necesitamos $192 \cdot 16 = 3{,}072$ pesos para la reducción de $1 \times 1$ y otros $25 \cdot 16 \cdot 32 = 12{,}800$ para el filtro de $5 \times 5$. En total son 15 872 pesos, lo que reduce por un factor de casi diez tanto el número de parámetros como el de operaciones de multiplicación y suma. Llamamos *cuello de botella* a esta proyección estrecha de $1 \times 1$ que precede a una convolución espacial costosa. Se convirtió en uno de los componentes más utilizados en las redes profundas de visión y volveremos a encontrarlo en la :numref:`subsec_resnext` y en la :numref:`sec_efficient_cnns`.

<!--en:95ddcd32-->
### Etapa inicial, cuerpo y cabezal

<!--en:8fbced55-->
GoogLeNet estableció la estructura general en tres partes que comparten casi todas las redes troncales de visión modernas: *etapa inicial, cuerpo y cabezal*. La *etapa inicial* recibe los valores originales de los píxeles y les aplica una breve sucesión de convoluciones estándar y capas de pooling (aquí, tres convoluciones y dos capas de max pooling). Así reduce rápidamente cada dimensión espacial a la octava parte y aumenta el número de canales a 192. El *cuerpo* encadena nueve bloques Inception en tres etapas de dos, cinco y dos bloques, con max pooling de stride 2 entre etapas. Por último, el *cabezal* adopta el diseño compacto de NiN: global average pooling seguido de una sola capa lineal de clasificación.

<!--en:e6d43d32-->
Los autores del artículo original ajustaron a mano las anchuras de las ramas de los nueve bloques Inception, sin deducirlas de una fórmula sencilla. Como en VGG, codificamos la secuencia completa como datos estructurados. Usamos una tupla de etapas y, dentro de cada etapa, una tupla de configuración por bloque Inception:

<!--en:5edb9d08-->
Al pasar `arch` a `GoogLeNet`, se ensamblan la etapa inicial, las tres etapas Inception separadas por capas de max pooling y el cabezal de pooling global.

<!--en:3e671361-->
GoogLeNet reduce la resolución espacial por un factor de 32 mediante cinco operaciones de submuestreo con stride 2. Tres pertenecen a la etapa inicial (la convolución de $7 \times 7$ y dos capas de max pooling) y las otras dos se sitúan entre las etapas Inception. Para agilizar el entrenamiento en Fashion-MNIST, cambiamos el tamaño de las entradas a $96 \times 96$. Así, las tres etapas Inception trabajan con resoluciones de $12 \times 12$, $6 \times 6$ y $3 \times 3$, mientras que el número de canales pasa de 192 al final de la etapa inicial a 480, 832 y 1024, respectivamente.

<!--en:a9a0d159-->
GoogLeNet es, con diferencia, la arquitectura más profunda de esta sección. Su camino más largo recorre 22 capas con parámetros (tres en la etapa inicial, dos en cada uno de los nueve bloques Inception y el cabezal lineal). Al igual que con NiN, usamos una tasa de aprendizaje máxima de 0.03 porque en algunas ejecuciones con 0.1 la exactitud se estanca en el nivel que se obtendría al predecir al azar. Para la comparación que sigue, conviene tener en cuenta el tamaño de las entradas. Como entrenamos con entradas de $96 \times 96$ en lugar de $224 \times 224$, GoogLeNet, con sus 6.0 millones de parámetros, solo necesita 276 millones de operaciones de multiplicación y suma por imagen.

<!--en:86c504cb-->
Tras 10 épocas, GoogLeNet alcanza una exactitud de validación cercana al 91 % e iguala a AlexNet con la misma tasa de aprendizaje máxima. Su pérdida de entrenamiento es ligeramente menor (justo por debajo de 0.20) y su pérdida de validación coincide con la de AlexNet (cerca de 0.25).

<!--en:8c8caa4a-->
## Comparación de las redes

<!--en:76ffc31a-->
Con la programación cosenoidal, la tasa de aprendizaje disminuye gradualmente hasta cero. Así, la exactitud de validación se estabiliza en la última época en los cuatro modelos y podemos compararlos directamente:

<!--en:ec6e9425-->
La :numref:`tab_blocks_scoreboard` reúne LeNet, AlexNet y las cuatro arquitecturas de esta sección. Para cada red se indican la resolución de entrada, el número de parámetros, las operaciones de multiplicación y suma por imagen, la tasa de aprendizaje máxima y la exactitud de validación en Fashion-MNIST.

<!--en:2bf8fec3-->
:Parámetros, operaciones de multiplicación y suma y exactitud de validación en Fashion-MNIST de las redes de la :numref:`sec_lenet`, la :numref:`sec_alexnet` y esta sección. Las operaciones de multiplicación y suma se cuentan por imagen con el tamaño de entrada usado en el entrenamiento. Los intervalos muestran cómo varía la exactitud entre ejecuciones tras 10 épocas con la tasa de aprendizaje máxima indicada. Un valor único indica que los resultados difieren como máximo en medio punto porcentual. Los resultados de LeNet corresponden a 30 épocas con una tasa de aprendizaje constante.

<!--en:802f11e3-->
| red | entrada | parámetros | operaciones de multiplicación y suma | tasa de aprendizaje máxima | exactitud de validación |

<!--en:66e6fc81-->
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88-90 % (30 épocas) |

<!--en:4595ffc4-->
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91 % |

<!--en:59c5d0fe-->
| VGG con un cuarto de la anchura original | $224 \times 224$ | 43.1M | 512M | 0.1 | 93 % |

<!--en:8209b159-->
| VGG con un cuarto de la anchura original | $224 \times 224$ | 43.1M | 512M | 0.03 | 91-92 % |

<!--en:fe2927cf-->
| VGG con un cuarto de la anchura original y cabezal con pooling | $224 \times 224$ | 0.6M | 470M | 0.03 | 89-90 % |

<!--en:addf48a5-->
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89 % |

<!--en:8b2c2564-->
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91 % |

<!--en:21d8f540-->
De la :numref:`tab_blocks_scoreboard` se desprenden tres conclusiones:

<!--en:4ea9280a-->
1. **El número de operaciones por sí solo no determina la exactitud:** VGG con un cuarto de la anchura original alcanza la mayor exactitud con la mitad de las operaciones de multiplicación y suma de AlexNet. En cambio, NiN requiere casi tanto cómputo como AlexNet y obtiene dos puntos porcentuales menos de exactitud.

<!--en:0cf9f67e-->
2. **Los cuellos de botella y el submuestreo en la etapa inicial reducen considerablemente el número de parámetros y de píxeles que se procesan:** GoogLeNet iguala la exactitud del 91 % de AlexNet con $8\times$ menos parámetros (6.0 millones frente a 46.8 millones) y entradas de $96 \times 96$. A esa resolución necesita 276 millones de operaciones de multiplicación y suma por imagen, aunque con entradas de $224 \times 224$ necesita unos 1500 millones.

<!--en:24622eca-->
3. **En redes con un tronco convolucional estrecho, el global average pooling ahorra gran parte de los parámetros a cambio de una pequeña pérdida de exactitud:** Al sustituir el cabezal denso de `VGG` por global average pooling (`PooledVGG`), se elimina el 99 % de los parámetros (43.1 millones $\to$ 0.6 millones) y la exactitud en Fashion-MNIST disminuye unos 2 puntos porcentuales. En ImageNet, en cambio, GoogLeNet superó con claridad a los modelos VGG de 144 millones de parámetros con un cuerpo más profundo y un cabezal con pooling.

<!--en:af1f2655-->
Las cuatro redes también comparten una limitación. Ninguna normaliza las activaciones intermedias y ninguna supera las 22 capas aproximadamente sin recurrir a cabezales auxiliares o al preentrenamiento por etapas. Además, NiN, `PooledVGG` y GoogLeNet se vuelven inestables cuando la tasa de aprendizaje máxima pasa de 0.03 a 0.1. En la :numref:`sec_batch_norm` veremos cómo corregir esta sensibilidad a la escala de las activaciones.

<!--en:30ac03ff-->
## Resumen

<!--en:87cbece4-->
Después de AlexNet, el diseño de redes profundas para visión pasó del diseño manual de cada capa a la composición de bloques modulares. VGG introdujo bloques repetibles que apilan convoluciones de $3 \times 3$ con relleno y terminan con una capa de pooling. Así mostró que, al apilar núcleos pequeños, se obtienen campos receptivos amplios con menos pesos y más no linealidades. Además, VGG permitió especificar la topología de la red mediante datos. NiN introdujo las convoluciones de $1 \times 1$ para mezclar los canales en cada píxel. Sustituyó los grandes cabezales de clasificación densos, que concentran más del 90 % de los pesos en AlexNet y VGG, por global average pooling sin parámetros. GoogLeNet combinó ramas paralelas multiescala con cuellos de botella de $1 \times 1$ en una estructura sencilla de etapa inicial, cuerpo y cabezal. Al comparar las redes en Fashion-MNIST con la misma programación cosenoidal de la tasa de aprendizaje con calentamiento, la VGG con un cuarto de la anchura original alcanza la mayor exactitud. GoogLeNet iguala la exactitud de AlexNet con la octava parte de los parámetros de esta última. Al sustituir el cabezal denso de la VGG de anchura reducida por global average pooling, se ahorra el 99 % de los parámetros de la red y la exactitud disminuye unos dos puntos porcentuales.

<!--en:2294243a-->
## Ejercicios

<!--en:e377c9ef-->
1. **VGG-16 a partir de su configuración.** VGG-16 apila 13 capas convolucionales en cinco bloques con `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))`, seguidos de tres capas totalmente conectadas de 4096, 4096 y 1000 unidades. La red recibe imágenes RGB de $224 \times 224$.
    1. Cuente a mano los parámetros y las operaciones de multiplicación y suma, por separado para el cuerpo convolucional y el cabezal totalmente conectado. Compruebe si el total de parámetros coincide con los 138 millones que indican :citet:`Simonyan.Zisserman.2014`.
    1. ¿Qué capa contiene el mayor número de parámetros? ¿Qué capas realizan más operaciones de multiplicación y suma? ¿Por qué empatan varias capas convolucionales?

<!--en:3e0b32bf-->
1. [code] **Resolución nativa.** Las imágenes de Fashion-MNIST son de $28 \times 28$, por lo que el sobremuestreo a $224 \times 224$ aumenta el costo de cómputo sin añadir información.
    1. Entrene `VGG` con un cuarto de la anchura original (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) con imágenes redimensionadas a $56 \times 56$ y a $84 \times 84$. Indique las dimensiones espaciales del mapa de características que recibe el cabezal denso en cada resolución. Compare la exactitud de validación y el tiempo por época con los de la ejecución con imágenes de $224 \times 224$.
    1. La implementación de `GoogLeNet` admite una entrada de $28 \times 28$ porque cada operación con stride 2 aplica relleno para reducir a la mitad cada dimensión espacial, con redondeo hacia arriba. Calcule la resolución espacial a la que opera cada una de las tres etapas Inception con una entrada de $28 \times 28$. ¿Qué calculan las ramas de $3 \times 3$ y $5 \times 5$ en la última etapa?

<!--en:f0cb83fb-->
1. **Origen de los ahorros.** ● Utilice los recuentos por capa de esta sección y de la :numref:`tab_alexnet_cost`.
    1. Considere VGG-11, `NiN` y `GoogLeNet` para una tarea de clasificación con 10 clases y una imagen de un solo canal de $224 \times 224$. Para cada red, desglose el número de parámetros y el de operaciones de multiplicación y suma entre las capas convolucionales y el cabezal de clasificación.
    1. En comparación con VGG-11, ¿ahorra `NiN` más parámetros en el cuerpo o en el cabezal? ¿Y `GoogLeNet`? Responda las mismas preguntas para las operaciones de multiplicación y suma e indique a qué decisión de diseño se debe cada ahorro.

<!--en:ab640df9-->
1. [code] **Estudio de ablación con bloques Inception de una sola rama.** ● Construya una variante de `GoogLeNet` cuyos bloques Inception conserven solo la rama de $3 \times 3$ con su reducción de canales de $1 \times 1$. Haga que la convolución de $3 \times 3$ produzca tantos canales como el bloque completo de cuatro ramas. Elija la anchura de la reducción de $1 \times 1$ de modo que el número de parámetros de cada bloque difiera como máximo un 10 % del original. Entrene ambas redes con imágenes de Fashion-MNIST de $96 \times 96$ y compare la exactitud de validación de una y otra. ¿Qué indica el resultado sobre la combinación de distintos tamaños de núcleo en un mismo bloque?

<!--en:432ec46c-->
[Discusiones](https://d2l.discourse.group/t/77)

<!--en:0d4deb7f-->
[Discusiones](https://d2l.discourse.group/t/78)

<!--en:f7aec69c-->
[Discusiones](https://d2l.discourse.group/t/277)

<!--en:fbf2271e-->
[Discusiones](https://d2l.discourse.group/t/18002)

<!--en:a4f10707-->
Bloques, cuellos de botella y ramas: VGG, NiN y GoogLeNet<br>**bloques repetibles de $3\times 3$ · mezcla de canales con convoluciones de $1\times 1$ · global average pooling · Inception con varias ramas**

<!--en:bd6fc5c8-->
::: {.slide title="Dos problemas estructurales del diseño capa por capa de AlexNet"}

<!--en:b8c6532e-->
[Motivación y cuellos de botella del diseño]{.kicker}

<!--en:5399ca25-->
- **Listas de capas definidas caso por caso:** Elegir núcleos de $11 \times 11$, $5 \times 5$ y $3 \times 3$ capa por capa no ofrece una pauta sistemática para diseñar redes de 20 o más capas.

<!--en:1829027e-->
- **Cabezal denso de 43 millones de parámetros:** Concentra el 92 % de los pesos de AlexNet y solo requiere el 5 % de las operaciones de multiplicación y acumulación (MAC) de la red.

<!--en:0d7a223e-->
- **Tres soluciones:** **VGG** (bloques de $3 \times 3$), **NiN** (convoluciones de $1 \times 1$ y global average pooling) y **GoogLeNet** (cuellos de botella de $1 \times 1$ en varias ramas, con una arquitectura de etapa inicial, cuerpo y cabezal).

<!--en:58f86fd8-->
::: {.slide title="¿Por qué apilar convoluciones de 3×3 en lugar de usar núcleos grandes?"}

<!--en:2a75b96a-->
[VGG: campo receptivo por operación de punto flotante]{.kicker}

<!--en:19b10211-->
- **Mismo campo receptivo:** Dos capas de $3 \times 3$ abarcan un campo de $5 \times 5$ y tres capas de $3 \times 3$ abarcan uno de $7 \times 7$ ($r = 2k+1$).

<!--en:5394399f-->
- **Menos pesos y menos MAC:** Dos capas de $3 \times 3$ usan $18c^2$ pesos frente a $25c^2$ (**un 28 % menos**). Tres capas de $3 \times 3$ usan $27c^2$ frente a $49c^2$ (**un 45 % menos**).

<!--en:0eb07bd0-->
- **Función no lineal más rica:** Se aplican $k$ activaciones ReLU en lugar de una sola.

<!--en:229acbd5-->
::: {.slide title="Implementación de un bloque VGG reutilizable" except="tensorflow"}

<!--en:d80dad6b-->
[VGG: código del bloque modular]{.kicker}

<!--en:9808143d-->
Un bloque VGG apila `num_convs` convoluciones de $3\times 3$ con relleno ($p=1$ para conservar la altura y la anchura). A continuación, un max pooling de $2\times 2$ con stride 2 reduce a la mitad ambas dimensiones espaciales:

<!--en:59b4c445-->
::: {.slide title="Implementación de un bloque VGG reutilizable" only="tensorflow"}

<!--en:d80dad6b-2-->
[VGG: código del bloque modular]{.kicker}

<!--en:1a7057c8-->
Un bloque VGG apila `num_convs` convoluciones de $3\times 3$ con relleno (`padding='same'` para conservar la altura y la anchura). A continuación, un max pooling de $2\times 2$ con stride 2 reduce a la mitad ambas dimensiones espaciales:

<!--en:d51ddf7d-->
::: {.slide title="La topología de la red como datos: la familia VGG"}

<!--en:020c4f87-->
[VGG: arquitectura parametrizada]{.kicker}

<!--en:cbea8bf4-->
Una tupla `(num_convs, out_channels)` define cada bloque VGG. Así, basta con pasar una lista `arch` a una sola clase para especificar toda una familia de arquitecturas:

<!--en:3169cc16-->
- **Especificación de VGG-11:** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))` (8 capas convolucionales + 3 capas densas = 11 capas)

<!--en:970c1bb9-->
- **Relación entre resolución espacial y anchura:** Cada una de las cinco capas de pooling con stride 2 reduce a la mitad las dimensiones espaciales ($224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$). El número de canales se duplica entre etapas hasta alcanzar el máximo ($64$ $\to$ $128$ $\to$ $256$ $\to$ $512$). Así, el costo por capa, $h w c^2$, se mantiene aproximadamente constante entre etapas.

<!--en:202e9168-->
- **VGG-16 y VGG-19:** Cambiar en `arch` el número de convoluciones de cada bloque según `(2, 2, 3, 3, 3)` o `(2, 2, 4, 4, 4)`, sin modificar el código de la clase

<!--en:8441c2d9-->
::: {.slide title="Formas de los tensores de VGG-11 y cuello de botella de la capa densa de 103 millones de parámetros" layout="tall-output"}

<!--en:93979781-->
[VGG: recuento de parámetros y operaciones]{.kicker}

<!--en:d2880844-->
Con una entrada de $224\times 224$, se observa que, aun con un tronco convolucional modular, el cabezal de clasificación de VGG-11 tiene incluso más parámetros que el de AlexNet:

<!--en:b49e37da-->
- **Tronco convolucional:** Sus 8 capas contienen $9.2\text{M}$ parámetros (el 7 % del total) y ejecutan $7.43\text{G}$ operaciones de multiplicación y suma (el 98 % del cómputo de VGG-11, aproximadamente $8\times$ el de AlexNet).

<!--en:73437086-->
- **Cabezal denso con entrada aplanada:** El mapa final de $512 \times 7 \times 7$ se aplana en un vector de $25{,}088$ características, por lo que la primera matriz densa tiene $25{,}088 \times 4096 = 102.8\text{M}$ pesos. Las tres capas densas suman $119.6\text{M}$ parámetros, **el 93 % de los 128.8 millones de parámetros de VGG-11**.

<!--en:87522563-->
::: {.slide title="Entrenamiento de VGG-11 con un cuarto de la anchura original en Fashion-MNIST"}

<!--en:2483d5f2-->
[VGG: resultados experimentales]{.kicker}

<!--en:47015710-->
Con la cuarta parte de los canales en cada bloque, `(16, 32, 64, 128, 128)`, VGG-11 necesita $512\text{M}$ operaciones de multiplicación y suma por imagen (la mitad que AlexNet). El entrenamiento es estable con una tasa de aprendizaje máxima de $\eta_0 = 0.1$:

<!--en:3ef4e79c-->
- **Exactitud frente a cómputo:** Con un cuarto de la anchura original, VGG alcanza en 10 épocas una exactitud de validación de **$\approx 93\%$**. Supera a AlexNet en 2 puntos porcentuales con la mitad de las operaciones. Con la tasa máxima de AlexNet, la exactitud de VGG es de $91\text{--}92\%$ ($\eta_0 = 0.03$).

<!--en:ff585b8a-->
- **Persiste el problema del cabezal:** Al estrechar el tronco, el número de pesos de las capas convolucionales baja a $0.6\text{M}$, pero el cabezal denso ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) aún concentra **$42.5\text{M}$ de los $43.1\text{M}$ parámetros (el 99 %)**.

<!--en:ff1f6ff2-->
::: {.slide title="NiN: mezcla de canales en cada píxel con convoluciones de 1×1"}

<!--en:5f7fef73-->
[Network in Network (NiN)]{.kicker}

<!--en:c9b91b19-->
- **MLP compartido entre píxeles:** Tras cada convolución espacial de $k \times k$, dos convoluciones de $1 \times 1$, cada una con ReLU, mezclan los canales en cada posición $(x, y)$.

<!--en:a1d6cc2e-->
::: {.slide title="El global average pooling elimina el cabezal de 43 millones de parámetros"}

<!--en:cdcf1228-->
[NiN: cabezal de clasificación sin parámetros]{.kicker}

<!--en:dd7c2fa2-->
En lugar de aplanar los mapas de características para alimentar grandes capas densas, NiN proyecta la salida del último bloque directamente a $K$ canales, uno por clase, y calcula la media espacial de cada canal:

<!--en:a30a4c7e-->
- **Agregación espacial sin parámetros:** El último bloque de NiN produce un mapa de características de $h \times w$ por clase ($K=10$). El *global average pooling* calcula la media de cada mapa de $5\times 5$ para obtener los $10$ logits de clase:
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$

<!--en:c3881a33-->
- **Invariancia a traslaciones integrada:** La media sobre todas las coordenadas $(x,y)$ hace que las puntuaciones de las clases sean independientes de la posición del objeto, salvo por los efectos del borde de la imagen y del stride.

<!--en:a9d7a3bf-->
- **Reducción de 14× en el número de parámetros:** El total pasa de $46.8\text{M}$ en AlexNet a **$3.4\text{M}$** en NiN, que realiza $798\text{M}$ operaciones de multiplicación y acumulación (MAC) por imagen.

<!--en:05cae7ad-->
::: {.slide title="Un error crítico: aplicar ReLU a los mapas finales de logits"}

<!--en:ae734a52-->
[NiN: un error de implementación que afecta al entrenamiento]{.kicker}

<!--en:862014d0-->
Cuando se pasa `num_classes` al último `nin_block`, omitir la ReLU tras la convolución final de $1\times 1$ es esencial para que la red pueda aprender:

<!--en:e84c07b7-->
- **Cómo puede dejar de aprender una clase:** Si una ReLU siguiera a la última capa de $1\times 1$ y todos los elementos del mapa de $5\times 5$ de una clase fueran negativos en todo el conjunto de datos, la ReLU daría $0$ en cada posición. Mientras eso ocurriera, se obtendrían un logit $z_k = 0$ y un gradiente $\partial L / \partial W = 0$ para los pesos del canal, que podría quedar inactivo de forma permanente.

<!--en:bd649a11-->
- **Entrenamiento de NiN en Fashion-MNIST:** Con una tasa de aprendizaje máxima de $\eta_0 = 0.03$, NiN alcanza una exactitud de validación del $\approx 89\%$ (pérdida de entrenamiento de $\approx 0.30$, con un ligero subajuste tras 10 épocas y sin sobreajuste).

<!--en:d93000b9-->
::: {.slide title="Estudio de ablación controlado: global average pooling en VGG"}

<!--en:b89d56ef-->
[Ablación del cabezal: VGG frente a PooledVGG]{.kicker}

<!--en:4895dc28-->
::: {.slide title="Estudio de ablación controlado: global average pooling en VGG (cont.)"}

<!--en:b89d56ef-2-->
[Ablación del cabezal: VGG frente a PooledVGG]{.kicker}

<!--en:69982f19-->
Entrenamiento de `VGG` con cabezal denso y una tasa de aprendizaje máxima de 0.03:

<!--en:c079cd65-->
::: {.slide title="Estudio de ablación controlado: global average pooling en VGG (resultado)"}

<!--en:b89d56ef-3-->
[Ablación del cabezal: VGG frente a PooledVGG]{.kicker}

<!--en:1953351b-->
Se entrena `PooledVGG` con la misma tasa de aprendizaje máxima y luego se muestra la exactitud de validación final de cada modelo:

<!--en:8193bca6-->
::: {.slide title="GoogLeNet: ramas paralelas multiescala y cuellos de botella"}

<!--en:59573d68-->
[GoogLeNet y el bloque Inception]{.kicker}

<!--en:ef3a7052-->
En las imágenes naturales, los objetos aparecen a escalas espaciales muy distintas. Para combinar varios tamaños de núcleo en una misma capa, el *bloque Inception* de GoogLeNet procesa la entrada en cuatro ramas paralelas y concatena sus salidas a lo largo del eje de canales:

<!--en:9026cd16-->
- **Cuatro ramas espaciales en paralelo:**
  1. Convolución de $1\times 1$ ($c_1$ canales) para extraer características en cada píxel a partir de sus canales.
  2. Reducción de canales con una convolución de $1\times 1$ $\to$ convolución de $3\times 3$ ($c_{2,1} \to c_{2,2}$ canales).
  3. Reducción de canales con una convolución de $1\times 1$ $\to$ convolución de $5\times 5$ ($c_{3,1} \to c_{3,2}$ canales).
  4. Max pooling de $3\times 3$ con stride 1 $\to$ convolución de $1\times 1$ ($c_4$ canales).

<!--en:87beead4-->
- **Cuellos de botella de 1×1 para la reducción de dimensionalidad:** Proyectan los $c_{\textrm{i}}$ canales de entrada en un subespacio intermedio de menor dimensión antes de aplicar los filtros costosos de $3\times 3$ y $5\times 5$.

<!--en:beedde80-->
::: {.slide title="Implementación del bloque Inception de cuatro ramas"}

<!--en:e93e07a5-->
[GoogLeNet: código del bloque]{.kicker}

<!--en:39cf5573-->
Con el relleno «same», las salidas de las cuatro ramas conservan las mismas dimensiones espaciales y se pueden concatenar a lo largo del eje de canales:

<!--en:2e7f69b8-->
::: {.slide title="Por qué los cuellos de botella de 1×1 reducen a la décima parte el costo del filtro espacial"}

<!--en:28a40e4d-->
[GoogLeNet: costo del cuello de botella]{.kicker}

<!--en:68a442e2-->
- **Rama directa de $5 \times 5$ ($192 \to 32$):** Requiere $25 \cdot 192 \cdot 32 = 153{,}600$ pesos y realiza $120.4\textrm{M}$ MAC con una resolución de $28 \times 28$.

<!--en:5c6a6e7e-->
- **Con cuello de botella de $1 \times 1$ ($192 \to 16 \to 32$):** La rama usa $3{,}072 + 12{,}800 = 15{,}872$ pesos y realiza $12.4\textrm{M}$ MAC. Tanto el número de parámetros como el de MAC **se reducen en un factor de $9.7\times$**.

<!--en:174728c3-->
::: {.slide title="Estructura general de la red: etapa inicial, cuerpo y cabezal"}

<!--en:d2d1987e-->
[GoogLeNet: arquitectura general]{.kicker}

<!--en:764dd9cd-->
GoogLeNet estableció la estructura de tres partes que heredaron ResNet, MobileNet, ConvNeXt y RegNet:

<!--en:4f9ebdce-->
- **Submuestreo rápido en la etapa inicial:** A una convolución de $7\times 7$ con stride 2 le siguen un max pooling con stride 2, una convolución de $1\times 1$, otra de $3\times 3$ y un segundo max pooling con stride 2. Esta etapa reduce la resolución espacial en un factor de $8\times$ y aumenta el número de canales a 192.

<!--en:b3ed955f-->
- **Cuerpo Inception de tres etapas:** Las etapas apilan 2, 5 y 2 bloques Inception, respectivamente, con max pooling de stride 2 entre etapas. El número de canales sigue la secuencia $192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$. El camino más largo de la red tiene 22 capas con pesos.

<!--en:8bdd7497-->
- **Cabezal con global average pooling:** Las medias espaciales de los $1024$ canales finales forman un vector de 1024 elementos que sirve de entrada a una única capa lineal de $1024 \to 10$.

<!--en:3ae062cf-->
::: {.slide title="Entrenamiento de GoogLeNet y comparación de las cinco arquitecturas"}

<!--en:343fa0a9-->
[Comparación empírica]{.kicker}

<!--en:ca5a43d2-->
Tras el entrenamiento con imágenes de Fashion-MNIST de $96\times 96$ y una tasa de aprendizaje máxima de $\eta_0 = 0.03$, GoogLeNet iguala la exactitud de validación del 91 % de AlexNet con $8\times$ menos parámetros ($6.0\text{M}$ frente a $46.8\text{M}$):

<!--en:bb820883-->
| Modelo | Entrada | Parámetros | MAC | Tasa máxima $\eta_0$ | Exactitud de validación |

<!--en:f35a92ba-->
| LeNet (30 épocas) | $28^2$ | 0.06M | 0.4M | 2.0 | 88-90 % |

<!--en:9ddbff60-->
| AlexNet | $224^2$ | 46.8M | 938M | 0.03 | 91 % |

<!--en:ac4046db-->
| VGG con un cuarto de la anchura original | $224^2$ | 43.1M | 512M | 0.1 / 0.03 | 93 % / 91-92 % |

<!--en:cda69361-->
| PooledVGG | $224^2$ | 0.6M | 470M | 0.03 | 89-90 % |

<!--en:248691f0-->
| NiN | $224^2$ | 3.4M | 798M | 0.03 | 89 % |

<!--en:a66d24a1-->
| GoogLeNet | $96^2$ | 6.0M | 276M | 0.03 | 91 % |

<!--en:df4bc07a-->
::: {.slide title="Repaso de conceptos: diseño de bloques y cálculo del costo de los cuellos de botella"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:4b021d66-->
Preguntas de repaso sobre bloques, cuellos de botella y cabezales con pooling:

<!--en:fb2aa204-->
1. **Convoluciones de $3\times 3$ apiladas frente a una de $7\times 7$:** Una etapa trabaja con $c = 256$ canales. Sin contar los sesgos, ¿cuántos parámetros requieren tres convoluciones de $3\times 3$ apiladas y cuántos requiere una sola convolución de $7\times 7$? ¿Qué campo receptivo abarcan ambas configuraciones?

<!--en:b826971a-->
2. **Cuello de botella en la rama de $3\times 3$ de Inception:** En el primer bloque Inception de GoogLeNet ($c_{\textrm{i}} = 192$), la rama 2 reduce el número de canales ($192 \to 96$) con una convolución de $1\times 1$. A continuación, una convolución de $3\times 3$ produce $128$ canales. ¿Por qué factor se reduce el número de pesos de la rama al usar la reducción de $1\times 1$, en comparación con la transformación directa de canales ($192 \to 128$) mediante una convolución de $3\times 3$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:fe0bdd62-->
1. Ambas configuraciones abarcan un **campo receptivo de $7\times 7$**. Las tres capas de $3\times 3$ usan $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ pesos frente a los $49 \cdot 256^2 = 3{,}211{,}264$ de una sola capa de $7\times 7$. Así se ahorran $1.44\text{M}$ pesos (un $45\%$) y se incorporan dos no linealidades ReLU adicionales.

<!--en:51ab2409-->
2. La convolución directa de $3\times 3$ requiere $9 \cdot 192 \cdot 128 = 221{,}184$ pesos. Con el cuello de botella de $1\times 1$ se necesitan $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ pesos (una **reducción de $1.71\times$**).

<!--en:1c83799f-->
::: {.slide title="Resumen: puntos clave de VGG, NiN y GoogLeNet"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:6f02fc7f-->
- **VGG (bloques de $3 \times 3$):** Parametriza la topología de la red con una tupla `(num_convs, c)` por etapa.

<!--en:7ca3dde1-->
- **NiN ($1 \times 1$ + GAP):** Mezcla los canales en cada píxel y elimina $>90\%$ de los pesos al sustituir los cabezales densos por global average pooling.

<!--en:a3997cb8-->
- **GoogLeNet (etapa inicial, cuerpo y cabezal):** Combina ramas Inception multiescala con cuellos de botella de $1 \times 1$ en el esquema universal de 3 partes de la red troncal.
