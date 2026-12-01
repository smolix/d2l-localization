<!--en:63e3e111-->
# Redes residuales

<!--en:d871a8ba-->
Hasta aquí, en ImageNet, la exactitud siempre había aumentado con la profundidad, desde las 8 capas de AlexNet hasta las 22 de GoogLeNet. Como vimos en la :numref:`sec_batch_norm`, la normalización por lotes (en inglés, batch normalization) parecía eliminar el último obstáculo para aumentar aún más la profundidad. Cabía esperar que, al apilar más capas, el error de entrenamiento siguiera disminuyendo, al menos hasta que apareciera el sobreajuste (en inglés, overfitting). Sin embargo, :citet:`He.Zhang.Ren.ea.2016` observaron lo contrario al entrenar redes *sin atajos* (en inglés, plain) de profundidad creciente, con convoluciones apiladas al estilo de VGG, normalización por lotes y ReLU. En CIFAR-10, la red sin atajos de 56 capas terminó con un error de *entrenamiento* considerablemente mayor que la de 20 capas. La red más profunda se ajustaba peor incluso al conjunto de entrenamiento. Por tanto, este *problema de degradación* se debe a un fallo de optimización. En principio, la red de 56 capas podría copiar la solución de la red de 20 capas y reproducir la función identidad en las 36 capas restantes. Así obtendría una pérdida de entrenamiento igual o menor que la de la red de 20 capas. ¿Por qué el descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) no encuentra esa solución? ¿Cómo podemos rediseñar el bloque básico para que la encuentre?

<!--en:9a2a4300-->
Las *redes residuales* (ResNet) resuelven la paradoja con una reparametrización de apariencia sencilla. En vez de aprender desde cero toda la transformación que produce la salida, cada bloque residual suma a la entrada una corrección aprendida. Si la corrección se hace cero, se recupera de inmediato la función identidad. Este único atajo (en inglés, shortcut) permitió alcanzar profundidades sin precedentes. En ImageNet, la exactitud de una red sin atajos de 34 capas era inferior a la de otra de 18 capas. En cambio, una ResNet de 34 capas superó a la de 18 por casi tres puntos porcentuales, y las ResNet de 152 capas ganaron la competición de ImageNet de 2015.

<!--en:d3cad837-->
En esta sección, primero estudiamos la profundidad mediante clases de funciones anidadas y diseñamos el bloque residual. Después reproducimos el fenómeno de degradación en Fashion-MNIST. Entrenamos redes sin atajos y redes residuales de 20 y 56 capas para observar directamente cómo aparece la degradación en las primeras y desaparece en las segundas. A continuación construimos y entrenamos ResNet-18. Cerramos la sección con dos descendientes influyentes. *ResNeXt* emplea convoluciones agrupadas para ensanchar los bloques con el mismo costo de cálculo, y *DenseNet* concatena los mapas de características (en inglés, feature maps) en vez de sumarlos.

<!--en:27aff704-->
## Clases de funciones y profundidad

<!--en:2398692e-->
Consideremos la *clase de funciones* $\mathcal{F}$ de una arquitectura, es decir, el conjunto de funciones que relacionan la entrada con la salida y que la arquitectura puede representar al variar sus parámetros. ¿Cuándo podemos garantizar que la clase $\mathcal{F}'$ de una arquitectura mayor contiene una solución cuya pérdida de entrenamiento es igual o inferior a la mínima de $\mathcal{F}$? Siempre que las clases estén *anidadas*, es decir, que $\mathcal{F} \subseteq \mathcal{F}'$ (:numref:`fig_functionclasses`). Si $\mathcal{F} \not\subseteq \mathcal{F}'$, una clase mayor puede alejarse de la función que queremos aproximar, $f^*$.

<!--en:7724569d-->
![Clases de funciones de tamaño creciente. A la izquierda, las clases no están anidadas. Una clase mayor no tiene por qué contener las funciones de otra más pequeña ni acercarse más a la función que se quiere aproximar, $f^*$. A la derecha, cada clase contiene las anteriores, de modo que, al crecer la clase, la mejor aproximación posible solo puede mantenerse o mejorar.](../img/functionclasses.svg)

<!--en:9205c011-->
Al añadir una capa, las clases de funciones quedan anidadas siempre que la nueva capa pueda representar la función identidad $f(\mathbf{x}) = \mathbf{x}$. Un bloque sin atajos $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *puede* representar la identidad para entradas no negativas. Por tanto, las redes sin atajos ya corresponden al caso de clases anidadas que muestra el panel derecho de la :numref:`fig_functionclasses`. La capacidad basta para representar la solución. El fallo se produce en la optimización porque al SGD le cuesta aproximar la identidad a través de decenas de capas no lineales. Un bloque residual reparametriza la capa de modo que la identidad corresponde al origen $g(\mathbf{x}) = 0$, donde los pesos de la rama residual son cero.

<!--en:413d44c4-->
## Bloques residuales

<!--en:fc8e39f3-->
En lugar de aprender directamente la aplicación deseada $f(\mathbf{x})$, un bloque residual (:numref:`fig_residual_block`) aprende el *residuo* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$. La conexión de *atajo*, también llamada conexión de *salto* (en inglés, skip connection), lleva la entrada hasta la suma. Así, la salida es $\mathbf{x} + g(\mathbf{x})$. Para que el bloque reproduzca la identidad, basta con hacer que la última capa de $g$ devuelva cero.

<!--en:9c8f5f4b-->
![Un bloque convencional (izquierda) debe aprender directamente la aplicación $f(\mathbf{x})$. Un bloque residual (derecha) aprende la aplicación residual $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ y le suma la entrada, de modo que la función identidad $f(\mathbf{x}) = \mathbf{x}$ corresponde a $g(\mathbf{x}) = 0$.](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
Los atajos también cambian la forma en que se propagan los gradientes. Consideremos dos bloques apilados, $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ y $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$. La matriz jacobiana es $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$. Al desarrollar este producto, obtenemos la matriz identidad $\mathbf{I}$ más los términos de las ramas. Así, los gradientes de la pérdida llegan a los primeros bloques sin tener que multiplicarse por todas las matrices de pesos intermedias. Desde la perspectiva del tiempo continuo, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ es una discretización de Euler con paso unitario de la ecuación diferencial ordinaria (en inglés, ordinary differential equation, ODE) $\dot{\mathbf{x}} = g(\mathbf{x}, t)$ (véase la :numref:`sec_mdl-neural-odes-cnf`).

<!--en:9d828a45-->
Podríamos pensar que las redes sin atajos se degradan porque sus gradientes se desvanecen. Sin embargo, :citet:`He.Zhang.Ren.ea.2016` comprobaron que, con normalización por lotes, estas redes mantienen normas del gradiente de magnitud adecuada a cualquier profundidad. El fallo es más sutil y estudios posteriores ofrecen dos explicaciones complementarias. En una red profunda sin atajos, los gradientes de entradas cercanas pierden correlación al aumentar la profundidad, hasta parecerse al ruido blanco. Así, el SGD se queda sin una dirección coherente que seguir. Con atajos, la correlación disminuye mucho más despacio :cite:`Balduzzi.Frean.Leary.ea.2017`. Si consideramos los pesos, el paisaje de la función de pérdida de una red profunda sin atajos es accidentado y caótico, mientras que los atajos lo mantienen suave en torno al minimizador :cite:`Li.Xu.Taylor.ea.2018`. La matriz jacobiana anterior sugiere una explicación. Para $L$ bloques, la matriz jacobiana es un producto de factores de la forma $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$. Al desarrollar el producto, obtenemos una suma sobre $2^L$ caminos. La mayor parte del gradiente fluye por los caminos cortos, por lo que una ResNet se entrena como un ensamble de redes relativamente poco profundas :cite:`Veit.Wilber.Belongie.2016`. Eliminar un solo bloque de ese ensamble apenas perjudica el resultado. La profundidad estocástica de la :numref:`sec_training_recipes` aprovecha esta propiedad para regularizar la red.

<!--en:d7c8289b-->
El bloque básico `Residual` de ResNet apila dos convoluciones de $3 \times 3$ sin sesgo, cada una seguida de normalización por lotes, con una ReLU entre ambas. Suma la entrada del atajo $\mathbf{x}$ a la salida de la segunda normalización por lotes y aplica una ReLU final. Si fijamos $\gamma = \beta = 0$ en la segunda normalización por lotes, anulamos la rama residual. Con un atajo de identidad, recuperamos $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ para entradas no negativas. En el entrenamiento a gran escala se aprovecha esta propiedad al inicializar en 0 el último $\gamma$ de cada rama residual. Así, en el primer paso los bloques con conexión de identidad reproducen la entrada. La red profunda empieza a entrenarse como una red poco profunda y las ramas residuales empiezan a contribuir de forma gradual :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`. Nuestras redes son lo bastante poco profundas para entrenarse con el valor predeterminado $\gamma = 1$, que conservamos. Si se activa `use_1x1conv=True` o se cumple `strides != 1`, el atajo aplica una convolución de $1 \times 1$ con el mismo stride que la rama residual, seguida de normalización por lotes. Así, la suma queda bien definida aunque cambie el número de canales o la resolución espacial.

<!--en:6e7fd0da-->
Para construir una capa NNX se necesita el número de canales de entrada. Por eso, en JAX, `Residual` recibe el argumento `in_channels`, cuyo valor predeterminado es `num_channels`.

<!--en:a886ef60-->
La :numref:`fig_resnet_block` muestra ambas configuraciones. Al pasar `use_1x1conv=True` o fijar un stride mayor que 1, se activa la conexión de proyección que aparece a la derecha.

<!--en:a7125e94-->
![Las dos variantes del bloque de ResNet. Cuando coinciden las formas de la entrada y la salida, el bloque usa una conexión de identidad (izquierda). Si es necesario ajustar el número de canales o la resolución espacial para poder sumar las dos ramas, el atajo aplica una convolución de $1 \times 1$ seguida de normalización por lotes (derecha).](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
Comprobemos las formas de salida. Si la entrada y la salida tienen el mismo número de canales y el stride es 1, el bloque conserva la forma `(4, 3, 6, 6)` del tensor.

<!--en:30a7a02f-->
Con `num_channels=6`, `use_1x1conv=True` y `strides=2`, el bloque duplica el número de canales y reduce a la mitad tanto la altura como la anchura. Este es el bloque de submuestreo con el que comienza cada una de las etapas 2, 3 y 4 de la ResNet que veremos más adelante.

<!--en:186dc197-->
## Comparación entre redes sin atajos y redes residuales

<!--en:ca806a63-->
¿Podemos reproducir el problema de degradación directamente en Fashion-MNIST y observar cómo lo eliminan las conexiones de atajo residuales? Para aislar el efecto de los atajos, construimos dos familias de redes que difieren *únicamente* en la presencia o ausencia de conexiones de atajo. Adaptamos el diseño que propusieron :citet:`He.Zhang.Ren.ea.2016` para CIFAR-10 a las imágenes de Fashion-MNIST en su resolución original de $28 \times 28$. Así podemos entrenar las redes profundas en poco tiempo. Un *bloque sin atajos* reproduce `Residual` capa por capa, pero omite la suma que combina las dos ramas. Consta de dos convoluciones de $3 \times 3$, cada una seguida de normalización por lotes y ReLU.

<!--en:cac4eb24-->
Cada red comienza con una convolución de $3 \times 3$ con 16 canales, seguida de normalización por lotes y ReLU. A continuación vienen tres etapas de $n$ bloques cada una, con 16, 32 y 64 canales, respectivamente. Tanto en la etapa 2 como en la 3, el primer bloque aplica submuestreo con stride 2. La red termina con global average pooling y un clasificador lineal. Si contamos la etapa inicial (en inglés, stem), dos convoluciones por bloque y el cabezal lineal (en inglés, head), obtenemos $6n + 2$ capas en total, con 20 capas para $n = 3$ y 56 para $n = 9$. Para construir las dos redes que comparamos a cada profundidad, pasamos `plain_block` o `Residual` como argumento `block`. Como antes, aplicamos la inicialización de He a todos los pesos (:numref:`subsec_he_init`) y entrenamos las redes con `d2l.cosine_warmup` (:numref:`sec_alexnet`) y una tasa de aprendizaje máxima de 0.1. Esta tasa desestabilizó las redes sin normalización en la :numref:`sec_blocks`, pero aquí el entrenamiento es estable gracias a la normalización por lotes después de cada convolución (:numref:`sec_batch_norm`).

<!--en:40b85248-->
En MXNet, `init.MSRAPrelu('in', 0)` es el nombre de la inicialización de He. Construimos la red con bloques de tipo `HybridBlock` y la compilamos con `hybridize()` en un único grafo. MXNet ejecuta el grafo varias veces más rápido que si ejecutara los operadores uno por uno.

<!--en:18c9df80-->
Al igual que con LeNet en la :numref:`sec_lenet`, el entrenador (Trainer) llama al método `weight_init` del modelo una vez que el primer minilote determina las formas de los pesos de las capas de inicialización diferida. El método aplica la inicialización de He (`kaiming_normal_`) a todas las capas convolucionales y totalmente conectadas, incluidas las de los bloques `Residual`.

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` implementa la inicialización de He. En Keras, un inicializador sin semilla repite los valores si varias capas comparten la misma instancia. Por eso, cada capa recibe su propia instancia. `Residual` hace lo mismo internamente.

<!--en:4da82e81-->
Al construir una capa NNX, se muestrean sus pesos. Por eso, cada capa, incluidas las de `Residual`, recibe la inicialización de He (`variance_scaling(2.0, 'fan_in', 'normal')`) como valor de `kernel_init`.

<!--en:26832912-->
Entrenamos las cuatro configuraciones (con y sin atajos a cada profundidad, 20 y 56 capas) durante cinco épocas con un tamaño del lote de 128. Registramos el historial completo de entrenamiento de cada una.

<!--en:dd7231ea-->
Superpongamos las cuatro curvas de pérdida de entrenamiento con una escala logarítmica en el eje vertical. El azul corresponde a las redes de 20 capas y el rojo a las de 56 capas. Las líneas discontinuas representan las redes sin atajos y las continuas, las redes residuales.

<!--en:5bed84df-->
Examinemos también los valores de `train_loss` y `val_acc` que se registraron en `history` en la última época para las cuatro configuraciones de 20 y 56 capas.

<!--en:734feddf-->
La degradación se aprecia con claridad en las redes sin atajos. La red de 56 capas termina con una pérdida de entrenamiento de entre 0.25 y 0.30, aproximadamente, frente a unos 0.20 en la de 20 capas. En todas las épocas, la curva de la red más profunda se sitúa estrictamente *por encima* de la otra. Como la pérdida es mayor en el propio conjunto de entrenamiento, podemos descartar el sobreajuste como explicación. Al añadir los atajos residuales, el orden se invierte por completo. La pérdida de la red residual de 56 capas baja a valores de entre 0.15 y 0.17, aproximadamente. Ambas redes de 20 capas terminan con una pérdida mayor, cercana a 0.19 tanto con atajos como sin ellos. Con 20 capas, el efecto de los atajos apenas se aprecia. Con 56, los atajos determinan si las 36 capas adicionales dificultan o facilitan la optimización. Como en estos cuatro entrenamientos solo varían la profundidad y la presencia de conexiones de atajo, podemos atribuir la inversión del orden a los atajos. La exactitud de validación muestra el mismo patrón, aunque menos marcado. Tras cinco épocas, la red de 56 capas sin atajos queda rezagada, con una exactitud de entre el 88 % y el 90 %, mientras que las otras tres alcanzan valores muy próximos entre sí, aproximadamente entre el 90.5 % y el 91.5 %.

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### Etapa inicial, etapas del cuerpo y cabezal

<!--en:35145558-->
A la escala de ImageNet, ResNet adopta la arquitectura de etapa inicial, cuerpo y cabezal que introdujo GoogLeNet (:numref:`sec_googlenet`). La *etapa inicial* comienza con una convolución de $7 \times 7$ con 64 canales y stride 2, seguida de normalización por lotes, ReLU y max pooling de $3 \times 3$ con stride 2. Así, cada dimensión espacial se reduce a la cuarta parte ya en esta etapa. En el código siguiente, `ResNet.stem` construye este módulo de entrada.

<!--en:77b9068d-->
El *cuerpo* consta de cuatro *etapas*. En cada una se apilan `num_residuals` bloques residuales con un número fijo de canales. Como el submuestreo de la etapa inicial ya redujo cada dimensión espacial de la entrada a la cuarta parte, la etapa 1 conserva la resolución y los 64 canales que recibe. Cada etapa posterior comienza con un bloque de proyección con stride 2 que reduce la altura y la anchura a la mitad y duplica el número de canales. El método `stage` construye una de estas etapas.

<!--en:8345e519-->
El *cabezal* completa el modelo y sigue el diseño de NiN y GoogLeNet. Aplica global average pooling y clasifica la salida con una sola capa lineal. Como en `VGG`, el argumento `arch` especifica `(num_residuals, num_channels)` para cada etapa. Aplicamos la inicialización de He a todos los pesos de las capas convolucionales y lineales. El único sesgo, el de la capa de salida, se inicializa en cero.

<!--en:4b5dad34-->
Al colocar dos bloques residuales en cada una de las cuatro etapas, obtenemos *ResNet-18*. El recuento es de cuatro etapas $\times$ cuatro convoluciones de $3 \times 3$ por etapa, sin contar las proyecciones de $1 \times 1$ de los atajos. Con la convolución de $7 \times 7$ de la etapa inicial y la capa lineal final, suman 18 capas con parámetros. ResNet-34 usa `(3, 4, 6, 3)` bloques en las etapas respectivas. Las variantes más profundas (ResNet-50, ResNet-101 y ResNet-152) usan bloques de tres capas con *cuello de botella* (en inglés, bottleneck) ($1 \times 1 \to 3 \times 3 \to 1 \times 1$). Estos bloques coinciden con el bloque de ResNeXt de un solo grupo que veremos más adelante. La :numref:`fig_resnet18` muestra la arquitectura completa de ResNet-18.

<!--en:dbec9ebe-->
![ResNet-18 tiene una etapa inicial con una convolución de $7\times 7$, cuatro etapas de dos bloques residuales cada una y un cabezal con global average pooling y una capa totalmente conectada. El primer bloque de cada una de las etapas 2, 3 y 4 reduce la resolución a la mitad y duplica el número de canales. Las formas indicadas corresponden a una entrada de $96 \times 96$.](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
Sigamos las formas de los tensores a lo largo de ResNet-18 para una imagen de un solo canal de $96 \times 96$. A medida que avanzamos hacia el global average pooling, la resolución disminuye por etapas y el número de canales aumenta.

<!--en:70d292d9-->
### Entrenamiento

<!--en:ce91f088-->
Para entrenar `ResNet18`, primero incorporamos la programación cosenoidal de la tasa de aprendizaje de `DeepNet` mediante `configure_optimizers`. El SGD comienza con una fase de calentamiento antes del decaimiento cosenoidal.

<!--en:b890539e-->
Ahora ajustamos `ResNet18` durante 10 épocas con las imágenes de Fashion-MNIST redimensionadas a $96 \times 96$. Usamos un tamaño del lote de 128 y fijamos la tasa de aprendizaje máxima con `lr=0.1`.

<!--en:9974eeb8-->
El último elemento de `trainer.history['val_acc']` indica la exactitud de validación al final de las 10 épocas de la programación cosenoidal de la tasa de aprendizaje.

<!--en:c451ee49-->
Tras 10 épocas, ResNet-18 alcanza una exactitud de validación de aproximadamente el 93 %, con una variación inferior a un punto porcentual en las últimas tres épocas. Así iguala la exactitud de la variante de VGG que estudiamos en la :numref:`sec_blocks`, cuya anchura se redujo a la cuarta parte. ResNet-18 lo consigue con solo la cuarta parte de los parámetros de esa variante y con imágenes de $96 \times 96$ en vez de $224 \times 224$ píxeles. Como siempre, conviene interpretar con cautela una sola comparación entre familias en la que cambiaron a la vez la arquitectura, la normalización y la resolución de entrada. El experimento de la :numref:`subsec_plain_residual` demuestra el valor de la conexión residual al comparar, para cada profundidad (20 y 56 capas), una red sin atajos con su equivalente residual.

<!--en:2d188fba-->
También observamos un signo clásico de sobreajuste. ResNet-18 reduce la pérdida de entrenamiento por debajo de 0.01, mientras que la pérdida de validación alcanza una meseta en torno a 0.27 tras las primeras épocas. Con 11.2 millones de parámetros, a la red le resulta fácil memorizar las 60 000 imágenes de prendas en escala de grises del conjunto de entrenamiento. Para cerrar esa brecha de generalización (en inglés, generalization gap), hacen falta un mayor aumento de datos (en inglés, data augmentation) y una regularización más intensa. Estudiaremos ambos métodos de forma sistemática en la :numref:`sec_training_recipes`.

<!--en:6792a7b4-->
## ResNeXt y DenseNet

<!--en:b73dedb5-->
Las conexiones residuales determinan *cómo* se transmite la entrada de un bloque. El bloque la suma al resultado de la transformación aprendida. Dos sucesoras destacadas de ResNet conservan la idea de los atajos, pero modifican el bloque. *ResNeXt* rediseña las convoluciones internas para aumentar el número de canales sin aumentar el costo de cálculo. *DenseNet* sustituye las conexiones de salto aditivas por la concatenación de canales. Volveremos al bloque de ResNeXt cuando estudiemos de forma sistemática los espacios de diseño de redes en la :numref:`sec_cnn-design`.

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
Las capas más anchas aprenden representaciones más ricas. Sin embargo, el costo de una convolución estándar que transforma $c_\textrm{i}$ canales de entrada en $c_\textrm{o}$ canales de salida crece en proporción al producto $c_\textrm{i} c_\textrm{o}$ (:numref:`sec_channels`). Por tanto, duplicar la anchura tanto de entrada como de salida cuadruplica el número de pesos y el de operaciones aritméticas. *ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` adapta la idea del bloque Inception de GoogLeNet con sus múltiples ramas (:numref:`sec_googlenet`). La estructura resultante es uniforme: todas las ramas tienen exactamente la misma topología.

<!--en:8c7b6b5b-->
Una *convolución agrupada* divide los $c_\textrm{i}$ canales de entrada en $g$ grupos disjuntos de $c_\textrm{i}/g$ canales. La convolución se aplica por separado a cada grupo y produce $c_\textrm{o}/g$ canales de salida por grupo. Suponemos que $g$ divide tanto a $c_\textrm{i}$ como a $c_\textrm{o}$. Cada grupo requiere un núcleo de tamaño $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$. Para el conjunto de los $g$ grupos, tanto el número total de parámetros como el número de operaciones de multiplicación y suma por posición espacial de salida se dividen por $g$ y pasan de $c_\textrm{i} c_\textrm{o} k^2$ a $c_\textrm{i} c_\textrm{o} k^2 / g$. En la práctica, el factor de aceleración que se observa al medir el tiempo transcurrido suele ser inferior a $g$ porque el tráfico de memoria no disminuye en la misma proporción que el número de operaciones aritméticas. Estudiaremos esta diferencia en la :numref:`sec_efficient_cnns`. Las convoluciones agrupadas aparecieron por primera vez en AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`, que dividió tres de sus cinco capas convolucionales en dos grupos cada una para que la red cupiera en dos GPU.

<!--en:0cdd3ac3-->
Como los grupos independientes no pueden intercambiar información por sí solos, el bloque de ResNeXt (:numref:`fig_resnext_block`) sitúa una convolución agrupada de $3 \times 3$ entre dos convoluciones densas de $1 \times 1$. La primera proyecta los $c$ canales de entrada a los $b$ canales del *cuello de botella*. La segunda vuelve a proyectar la representación a $c$ canales y combina la información de todos los grupos. Las dos capas de $1 \times 1$ usan $2cb$ pesos en total y la capa agrupada de $3 \times 3$ usa $9b^2/g$. Para el submuestreo, el stride 2 se aplica en la convolución de $3 \times 3$ en vez de en la primera proyección de $1 \times 1$. El atajo es igual al de `Residual`.

<!--en:d785bcfb-->
Para ver en cifras qué significa «mayor anchura al mismo costo», comparemos dos bloques. Un bloque de cuello de botella estándar de ResNet-50 ($c = 256$, $b = 64$, $g = 1$) usa $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ pesos. El bloque de ResNeXt de la :numref:`fig_resnext_block` ($b = 128$, $g = 32$) usa $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ pesos. Así se duplica la anchura interna del cuello de botella con un aumento inferior al 1 % en el número de pesos. En ImageNet, este cambio reduce el error top-1 de ResNet-50 del 23.9 % al 22.2 % :cite:`Xie.Girshick.Dollar.ea.2017`.

<!--en:b595fbd7-->
![En el bloque de ResNeXt, una convolución agrupada de $3 \times 3$ con $\mathit{g}$ grupos se sitúa entre dos convoluciones de $1 \times 1$ que combinan información de los distintos grupos. El bloque de la figura tiene $\mathit{c} = 256$ canales, $\mathit{b} = 128$ canales en el cuello de botella y $\mathit{g} = 32$ grupos de cuatro canales.](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
En el código siguiente, `ResNeXtBlock` recibe tres parámetros. `num_channels` indica la anchura de salida ($c$), `groups` indica el número de grupos ($g$) y `bot_mul` expresa la razón entre la anchura del cuello de botella y la de salida ($b/c$). Al igual que en `Residual`, al pasar `strides=2` se reducen a la mitad la altura y la anchura del mapa de características y se activa automáticamente la proyección de $1 \times 1$ del atajo.

<!--en:ce969008-->
Comprobemos que un bloque de 32 canales con 16 grupos y `bot_mul=1` conserva la forma del tensor de entrada.

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
Un bloque residual suma la salida de su rama residual a la entrada ($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$). Así mantiene fijo el número de canales y combina las características anteriores con las nuevas. En cambio, *DenseNet* (red convolucional densa) :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` *concatena* la salida de cada capa con su entrada a lo largo del eje de canales:

<!--en:88f97c2c-->
donde $[\cdot, \cdot]$ denota la concatenación a lo largo del eje de canales. Nunca se sobrescribe ningún canal: $\mathbf{x}_k$ conserva la entrada original del bloque junto con las salidas de las $k$ capas precedentes. Así, cada capa se conecta directamente con todas las anteriores del mismo bloque. La :numref:`fig_densenet_block` muestra un bloque denso de dos capas.

<!--en:0759dfd9-->
![Bloque denso de dos capas con una tasa de crecimiento de 32. Cada capa añade sus 32 canales de salida a la entrada. Así, una entrada de 64 canales pasa a tener 96 y luego 128 canales, y cada capa recibe las salidas de todas las capas anteriores.](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
Dentro de un bloque denso, cada convolución sigue el orden de preactivación (normalización por lotes $\to$ ReLU $\to$ convolución sin sesgo). En los ejercicios veremos este mismo orden en ResNet. El número de canales nuevos que añade cada capa (32 en la :numref:`fig_densenet_block`) se denomina *tasa de crecimiento* (en inglés, growth rate). Como el número de canales crece linealmente dentro de cada bloque denso, DenseNet intercala una *capa de transición* entre bloques consecutivos. Esta capa aplica una convolución de $1 \times 1$ para reducir el número de canales y average pooling con stride 2 para reducir a la mitad la altura y la anchura. Una DenseNet completa apila cuatro bloques densos separados por capas de transición, en correspondencia con las cuatro etapas de ResNet-18. En el ejercicio :exref:`ex_resnet-densenet` construiremos y entrenaremos una DenseNet paso a paso.

<!--en:4ef70d83-->
DenseNet igualó la exactitud de ResNet en ImageNet con menos parámetros. Sus autores atribuyeron este resultado a la reutilización de características a lo largo de la red. Sin embargo, DenseNet necesita más memoria para las activaciones. El número de mapas de características *distintos* crece linealmente con la profundidad del bloque. Aun así, en cada capa una implementación directa reserva memoria para un nuevo tensor concatenado, cada vez más ancho, y para su copia normalizada. Ambos se almacenan en caché para la retropropagación. Por ello, el consumo de memoria crece *cuadráticamente* con la profundidad, salvo que se use una implementación especializada que vuelva a calcular los tensores intermedios durante la pasada hacia atrás :cite:`pleiss2017memory`. Las conexiones de atajo residuales evitan por completo este costo adicional de memoria al sumar las características. Esta es una de las principales razones por las que las conexiones de salto aditivas se convirtieron en la opción habitual en el aprendizaje profundo.

<!--en:c29e608b-->
Sin embargo, las conexiones de salto por concatenación siguen siendo fundamentales en una de las principales familias de arquitecturas para la segmentación de imágenes, la *U-Net* :cite:`Ronneberger.Fischer.Brox.2015`. U-Net aplica submuestreo a la imagen etapa por etapa y luego aumenta la resolución hasta recuperar la original. A cada escala, concatena el mapa de características ampliado con el mapa de alta resolución que produjo el codificador a esa escala. Como los mapas se concatenan una sola vez por escala espacial en lugar de en cada capa, el consumo de memoria se mantiene bajo. Más adelante, los modelos modernos de difusión de imágenes adoptaron esa misma red troncal U-Net (:numref:`sec_diffusion-images`).

<!--en:30ac03ff-->
## Resumen

<!--en:6208eea3-->
Aunque parezca sorprendente, apilar más capas en una red sin atajos con normalización por lotes puede *aumentar* la pérdida de entrenamiento respecto a la de un modelo menos profundo. Esto ocurre incluso cuando la clase de funciones de la arquitectura más profunda contiene estrictamente la de la menos profunda. Los bloques residuales resuelven este problema de degradación al aprender una corrección que se suma a la entrada, como en $\mathbf{x} + g(\mathbf{x})$. La función identidad corresponde ahora a $g = 0$. A medida que aumenta la profundidad, el atajo mantiene la coherencia de los gradientes y la suavidad del paisaje de la función de pérdida. En Fashion-MNIST, una red sin atajos de 56 capas se ajusta peor a los datos de entrenamiento que una de 20 capas. Con conexiones de atajo residuales, la red de 56 capas se ajusta mejor que la de 20. Al organizar los bloques residuales en cuatro etapas con normalización por lotes, obtenemos ResNet-18. Tras 10 épocas de entrenamiento en Fashion-MNIST, su exactitud de validación alcanza aproximadamente el 93 %. El mismo diseño permite superar sin dificultad las 150 capas. ResNeXt ensancha la representación interna de los bloques de cuello de botella mediante convoluciones agrupadas a igual costo de cálculo. DenseNet sustituye las conexiones de salto aditivas por la concatenación de características, lo que aumenta el consumo de memoria. Desde entonces, las conexiones residuales se han convertido en un componente indispensable de casi todas las arquitecturas modernas, incluidos los Transformers del :numref:`chap_transformers`.

<!--en:2294243a-->
## Ejercicios

<!--en:1cfa2051-->
1. **Bloques Inception frente a bloques residuales.** En la configuración `arch` de GoogLeNet (:numref:`sec_googlenet`), las ramas del segundo bloque de la etapa intermedia tienen anchuras $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$ y $c_4 = 64$. El bloque transforma 512 canales de entrada en 512 canales de salida. Compárelo con un bloque `Residual` de 512 canales con una conexión de identidad.
    1. Para cada bloque, cuente los pesos de las convoluciones y calcule cuántas operaciones de multiplicación y suma se necesitan por píxel de salida. Omita los sesgos y los parámetros de la normalización por lotes.
    1. Si la rama residual produce una salida nula, el bloque `Residual` calcula la función identidad para entradas no negativas. Las entradas cumplen esta condición siempre que el bloque siga a una ReLU. Compruebe qué devuelve `bn2` en los modos de entrenamiento y de predicción cuando se fijan en cero todos los parámetros de `conv2`. Indique qué valores de los parámetros de `bn2` hacen que el bloque calcule exactamente la función identidad en ambos modos. ¿Existe alguna elección de parámetros con la que el bloque Inception de cuatro ramas calcule la función identidad para entradas no negativas?

<!--en:3d66c141-->
1. **Orden de preactivación.** :citet:`He.Zhang.Ren.ea.2016*1` situaron la normalización por lotes y la ReLU *antes* de cada convolución ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) y eliminaron la ReLU posterior a la suma. Así, cada bloque calcula $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ y la conexión de identidad transmite la entrada sin modificarla. Los bloques de DenseNet de la :numref:`sec_densenet` siguen el mismo orden.
    1. Para $K$ bloques de preactivación apilados, exprese $\mathbf{x}_K$ en función de $\mathbf{x}_0$ y de las salidas de las ramas residuales. Demuestre que uno de los sumandos de la matriz jacobiana $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ es exactamente la matriz identidad $\mathbf{I}$.
    1. Para $K$ bloques `Residual` estándar con posactivación, cada uno con una ReLU después de la suma, ¿qué factor sustituye a $\mathbf{I}$ en $\partial \mathbf{x}_K / \partial \mathbf{x}_0$?

<!--en:75ba313b-->
1. [code] **Gradientes de las redes sin atajos.** ● :citet:`He.Zhang.Ren.ea.2016` observaron que las redes sin atajos con normalización por lotes no sufren el problema del desvanecimiento del gradiente, aunque su ajuste empeora al aumentar la profundidad. Compruébelo en las cuatro redes de 20 y 56 capas de la :numref:`subsec_plain_residual`.
    1. Para cada una de las cuatro redes, calcule el gradiente de la pérdida en un minilote al inicializar la red y tras 1 época de entrenamiento. En ambos casos, represente la norma de Frobenius del gradiente respecto a los pesos de cada capa convolucional en función del índice de la capa. ¿Se desvanecen los gradientes de la red sin atajos de 56 capas a medida que se acercan a la entrada?
    1. Entrene la red sin atajos de 56 capas durante 20 épocas en vez de 5. ¿Llega su pérdida de entrenamiento a ser tan baja como la de la red sin atajos de 20 capas?

<!--en:c8b7e14f-->
1. [code] **ResNet-34 y los cuellos de botella de ResNet-50.** ● La tabla 1 de :citet:`He.Zhang.Ren.ea.2016` define las redes desde ResNet-18 hasta ResNet-152 según la profundidad de cada etapa y el tipo de bloque.
    1. Construya ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) con `ResNet` y compare su número de parámetros con el de `ResNet18`.
    1. ResNet-50 sustituye el bloque `Residual` de dos capas por un bloque de cuello de botella de tres capas. La primera convolución, de $1 \times 1$, reduce la anchura en un factor de $4\times$. Le sigue una convolución de $3 \times 3$ y, por último, una de $1 \times 1$ que restablece la anchura. `ResNeXtBlock` con `groups=1, bot_mul=0.25` implementa este bloque. Cada etapa de ResNet-50 tiene una anchura de salida $4\times$ mayor que la de la etapa correspondiente de ResNet-34. Los números de canales de salida de las cuatro etapas de ResNet-50 son `(256, 512, 1024, 2048)`, respectivamente. Compare el número de parámetros y el de operaciones de multiplicación y suma de un bloque de cuello de botella de ResNet-50 de anchura $4c$ con los de un bloque `Residual` de ResNet-34 de anchura $c$. A continuación, redefina `stage` en una subclase de `ResNet` para construir ResNet-50 y compruebe su número total de parámetros.

<!--en:0bb65924-->
1. [code] **Atajo de submuestreo de ResNet-D.** En un bloque `Residual` con stride 2, la convolución de $1 \times 1$ con stride 2 del atajo solo muestrea una de cada cuatro posiciones espaciales y descarta las otras tres. :citet:`He.Zhang.Zhang.ea.2019` la sustituyen por average pooling de $2 \times 2$ con stride 2, seguido de una convolución de $1 \times 1$ con stride 1 y normalización por lotes. Implemente este atajo de ResNet-D en una subclase de `Residual` y compruebe que se conservan las formas de salida y el número de parámetros. En varias ejecuciones, compare la exactitud de validación que alcanza esta variante en Fashion-MNIST tras 10 épocas con la de `ResNet18`.

<!--en:9e4e8c78-->
1. [code] **ResNet-18 con preactivación.** ● Implemente el bloque de preactivación de :citet:`He.Zhang.Ren.ea.2016*1` como variante de `Residual`. Redefina `stage` en una subclase de `ResNet` para apilar estos bloques y compare la curva de entrenamiento de la red resultante con la de `ResNet18`.

<!--en:fecf63c0-->
1. [code] **DenseNet.** ● Construya y entrene la DenseNet de la :numref:`sec_densenet`. Después, calcule cuántos parámetros tiene y cuánta memoria de activaciones necesita.
    1. Implemente un `DenseBlock` que aplique `num_convs` unidades de la forma $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$. En cada unidad, concatene la entrada con la salida a lo largo del eje de canales, de modo que los `growth_rate` canales nuevos queden al final. Implemente también una capa de transición de la forma $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Con una entrada de 3 canales, compruebe que un bloque denso con 2 convoluciones y una tasa de crecimiento de 10 devuelve $3 + 10 + 10 = 23$ canales. Compruebe también que, al aplicar a esa salida una capa de transición con 10 canales de salida, el número de canales se reduce a 10 y tanto la altura como la anchura se reducen a la mitad.
    1. Construya una DenseNet con la etapa inicial de `ResNet` y cuatro bloques densos de 4 convoluciones cada uno, con una tasa de crecimiento de 32. Entre cada par de bloques consecutivos, intercale una capa de transición que reduzca a la mitad el número de canales. Añada $\textrm{BN} \to \textrm{ReLU}$ antes del cabezal de `ResNet`. Entrene la red con imágenes de Fashion-MNIST de $96 \times 96$ y compare su número de parámetros, su exactitud de validación y su tiempo por época con los de `ResNet18`.
    1. Considere un bloque denso con $n$ convoluciones que producen $r$ canales cada una. El bloque recibe una entrada de $c$ canales. Compárelo con $n$ bloques `Residual` de anchura constante $c$. En una implementación directa que conserva cada tensor de entrada concatenado para la pasada hacia atrás, ¿cuántos canales recibe la $i$-ésima convolución? ¿Cuál es la suma de esas cantidades para $i = 1, \ldots, n$? Compare esta suma con los $2nc$ canales que conservan los $n$ bloques residuales y con los $c + nr$ canales distintos que se almacenan con el método de :citet:`pleiss2017memory` para $c = 64, r = 32, n = 6$.
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[Discusiones](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[Discusiones](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[Discusiones](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[Discusiones](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
Redes residuales: ResNet, ResNeXt y DenseNet<br>**la paradoja de la degradación · clases de funciones anidadas · conexiones de salto aditivas · ResNet-18 · convoluciones agrupadas y concatenación**

<!--en:2270986f-->
::: {.slide title="La paradoja de la degradación en redes profundas sin atajos"}

<!--en:0156804f-->
[Motivación y enigma de la optimización]{.kicker}

<!--en:2fdab455-->
- **Sin atajos, las redes más profundas se ajustan peor a los datos de entrenamiento:** Una red convolucional sin atajos de 56 capas termina con una pérdida de *entrenamiento* ($\approx 0.28$) mayor que la de una red del mismo tipo de 20 capas ($0.20$). Esto descarta el sobreajuste como explicación.

<!--en:0abde548-->
- **Demostración constructiva de existencia:** Copiar la red de 20 capas y ajustar las 36 capas restantes para que representen la identidad $f(\mathbf{x}) = \mathbf{x}$ demuestra que la red más profunda admite una solución con pérdida $\le 0.20$. El SGD no logra aproximar $f(\mathbf{x}) = \mathbf{x}$ a través de las capas no lineales sin atajos.

<!--en:312c253c-->
::: {.slide title="Clases de funciones anidadas: garantía de que la pérdida mínima no aumenta"}

<!--en:5e8a4952-->
[Marco teórico]{.kicker}

<!--en:d926bdde-->
Considerar una sucesión de familias de modelos $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$ con las que se busca aproximar una función $f^*$:

<!--en:148e4bc2-->
- **Clases no anidadas ($\mathcal{F} \not\subseteq \mathcal{F}'$):** Ampliar una capa sin conservar las funciones que ya representa puede alejar toda la clase de $f^*$.

<!--en:e5cc70df-->
- **Clases anidadas ($\mathcal{F} \subseteq \mathcal{F}'$):** La inclusión garantiza que la pérdida mínima alcanzable nunca aumente con la profundidad:
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **La dificultad de la optimización:** Una capa sin atajos $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ *puede* representar $\mathbf{x}$ cuando $\mathbf{x} \ge 0$. Por tanto, en teoría, las clases de funciones de estas redes están anidadas. Sin embargo, la identidad corresponde a una configuración en el interior del espacio de pesos que el SGD no logra alcanzar.

<!--en:6d68295f-->
::: {.slide title="Bloques residuales: aprendizaje de correcciones a la identidad"}

<!--en:836521cf-->
[El bloque residual]{.kicker}

<!--en:352c74d5-->
En lugar de parametrizar directamente la aplicación deseada $f(\mathbf{x})$, un bloque residual de la pila aprende la corrección *residual* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ y le suma la entrada mediante una conexión de atajo:

<!--en:cba7621a-->
- **La identidad se encuentra en el origen ($g(\mathbf{x}) = \mathbf{0}$):**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **Es fácil llevar el bloque a la identidad:** Para que la salida del bloque se aproxime a $\mathbf{x}$, basta con acercar a cero los pesos de la rama residual (o los parámetros de escala y desplazamiento $\gamma_2, \beta_2$ de su última normalización por lotes). Esa rama representa $g$.

<!--en:f107f1ae-->
- **Precondicionamiento en torno a la identidad:** Incluso cuando $g(\mathbf{x}) \neq \mathbf{0}$, aprender pequeñas correcciones en torno a $\mathbf{x}$ es un problema mucho mejor condicionado que aprender desde cero una transformación completa de coordenadas cercana a la identidad.

<!--en:ede30e22-->
::: {.slide title="Propagación directa del gradiente a través de las capas por la conexión de identidad"}

<!--en:45a1a20f-->
[Análisis de la matriz jacobiana en la pasada hacia atrás]{.kicker}

<!--en:958253b1-->
- **La matriz identidad $\mathbf{I}$ como sumando:** Al desarrollar la recurrencia se obtiene $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$. Los gradientes entrantes $\partial L / \partial \mathbf{x}_L$ tienen un camino directo hasta las activaciones $\mathbf{x}_\ell$ de una capa anterior. Por ese camino se propagan sin multiplicarse por las matrices de pesos intermedias.

<!--en:dbc5ca70-->
::: {.slide title="Conexión de identidad frente a conexión de proyección de 1×1"}

<!--en:c92c7fa9-->
[Topología del bloque]{.kicker}

<!--en:5d018d98-->
El bloque básico `Residual` de ResNet apila dos convoluciones de $3\times 3$ sin sesgo, cada una con normalización por lotes. Suma la salida del atajo antes de la segunda ReLU y usa una proyección de $1\times 1$ siempre que cambian las dimensiones:

<!--en:e249fb2e-->
- **Conexión de identidad (izquierda, misma forma):** Cuando $c_{\textrm{o}} = c_{\textrm{i}}$ y el stride es $s = 1$, se suma $\mathbf{x}$ directamente **sin parámetros adicionales**.

<!--en:d69c0764-->
- **Conexión de proyección (derecha, submuestreo):** Cuando $c_{\textrm{o}} \neq c_{\textrm{i}}$ o el stride es $s = 2$, el atajo usa el mismo stride $s$ en una convolución de $1\times 1$ seguida de normalización por lotes. Así proyecta $\mathbf{x}$ para igualar el tamaño espacial y el número de canales de la rama residual.

<!--en:878951c7-->
- **Condición para anular la rama residual:** Fijar $\gamma_2 = \beta_2 = 0$ en la segunda normalización por lotes anula la rama residual tanto en el modo de entrenamiento como en el de evaluación. Con una conexión de identidad, se recupera $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ para $\mathbf{x} \ge 0$.

<!--en:b75c468c-->
::: {.slide title="Implementación del bloque residual" except="jax"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:7238f9e5-->
Si se activa `use_1x1conv` o se cumple `strides != 1`, se habilita la conexión de proyección de $1\times 1$ formada por `conv3` y `bn3`:

<!--en:cb5c1623-->
::: {.slide title="Implementación del bloque residual: convoluciones" only="jax"}

<!--en:a4fbb6b9-2-->
[Implementación en código]{.kicker}

<!--en:7238f9e5-2-->
Si se activa `use_1x1conv` o se cumple `strides != 1`, se habilita la conexión de proyección de $1\times 1$ formada por `conv3` y `bn3`:

<!--en:376dc88d-->
::: {.slide title="Implementación del bloque residual: atajo y pasada hacia adelante" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="Verificación de la conservación de la forma y del submuestreo con stride 2"}

<!--en:b1e57915-->
[Comprobación de las formas de entrada y salida del bloque]{.kicker}

<!--en:f80f8026-->
::: {.slide title="Comparación controlada entre redes sin atajos y redes residuales de 20 y 56 capas"}

<!--en:609d293c-->
[Reproducción del problema de degradación]{.kicker}

<!--en:a6240732-->
Para estudiar la degradación de forma controlada con imágenes de Fashion-MNIST de $28\times 28$, se construye `DeepNet` con $6n+2$ capas. La etapa inicial tiene una convolución de $3\times 3$ con 16 canales. Le siguen tres etapas de $n$ bloques con 16, 32 y 64 canales, respectivamente, y un cabezal lineal con pooling. Se comparan `plain_block` y `Residual` con $n=3$ (20 capas) y $n=9$ (56 capas):

<!--en:9489ec14-->
- **Las redes sin atajos se degradan (pérdida: $56 > 20$):** En todas las épocas, la curva de la red de 56 capas (línea roja discontinua) queda estrictamente *por encima* de la curva de la red de 20 capas (línea azul discontinua). Las pérdidas finales de entrenamiento son **$0.25\text{--}0.30$ frente a $0.20$**.

<!--en:4b933554-->
- **Las conexiones de atajo residuales invierten el orden (pérdida: $56 < 20$):** Los atajos no añaden ningún parámetro al tronco de la red. Con ellos, la pérdida de la ResNet de 56 capas (línea roja continua) baja a **$0.15\text{--}0.17$** y queda por debajo de la pérdida de ambos modelos de 20 capas ($\approx 0.19$).

<!--en:bd41cc28-->
::: {.slide title="Arquitectura de ResNet-18: etapa inicial, cuatro etapas residuales y cabezal con pooling"}

<!--en:1cb9acb5-->
[Arquitectura de ResNet-18]{.kicker}

<!--en:4d7d3831-->
A escala de ImageNet, ResNet sigue la estructura de GoogLeNet, con una etapa inicial, un cuerpo de cuatro etapas residuales y un cabezal:

<!--en:cb9e0c1b-->
- **Etapa inicial con submuestreo 4× (1 capa con pesos):** Una convolución de $7\times 7$ con 64 canales y stride 2 ($p=3$), seguida de normalización por lotes, ReLU y max pooling de $3\times 3$ con stride 2 ($p=1$), reduce las dimensiones espaciales ($96\times 96 \to 24\times 24$).

<!--en:7402d91d-->
- **Cuatro etapas residuales (16 capas con pesos):** Cada etapa apila 2 bloques `Residual`. Las anchuras respectivas son de $(64, 128, 256, 512)$ canales. La etapa 1 conserva la resolución de $24\times 24$. Las etapas 2-4 comienzan con un bloque de proyección con stride 2 ($24$ $\to$ $12$ $\to$ $6$ $\to$ $3$).

<!--en:f029ef7a-->
- **Cabezal con pooling (1 capa con pesos):** Global average pooling seguido de una capa lineal de $512 \to 10$ ($1 + 16 + 1 = 18$ capas, **11.18 millones de parámetros**).

<!--en:9bfa17c0-->
::: {.slide title="Construcción de las etapas y evolución de las formas de los tensores en ResNet-18" layout="tall-output"}

<!--en:a1b2534c-->
[Estructura de una etapa y formas de los tensores]{.kicker}

<!--en:d50d524c-->
En `ResNet.stage`, el primer bloque de cada una de las etapas 2, 3 y 4 (`not first_block`) reduce a la mitad la altura y la anchura y duplica el número de canales:

<!--en:906819fe-->
::: {.slide title="Entrenamiento de ResNet-18 en Fashion-MNIST"}

<!--en:3078e51d-->
[Resultados experimentales]{.kicker}

<!--en:e48c6213-->
Gracias a la normalización por lotes tras cada convolución, ResNet-18 se entrena de forma estable con una tasa de aprendizaje máxima de $\eta_0 = 0.1$ durante 10 épocas con imágenes de Fashion-MNIST de $96\times 96$:

<!--en:653412df-->
- **Alta exactitud con $4\times$ menos pesos que VGG:** ResNet-18 alcanza una exactitud de validación del **$\approx 93\%$** con $11.2\text{M}$ parámetros ($319\text{M}$ operaciones de multiplicación y suma con imágenes de $96\times 96$). Iguala así la exactitud de la VGG de anchura reducida a la cuarta parte ($43.1\text{M}$ parámetros con imágenes de $224\times 224$).

<!--en:de20ae78-->
- **Brecha de generalización por memorización sin regularización moderna:** En ResNet-18, la pérdida de entrenamiento cae por debajo de $0.01$, mientras que la de validación alcanza una meseta en torno a $0.27$. Para reducir esta brecha se recurre a las recetas de aumento de datos y regularización de §{sec_training_recipes}.

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt: cuellos de botella más anchos con convoluciones agrupadas"}

<!--en:ce700238-->
[ResNeXt y cardinalidad]{.kicker}

<!--en:fb7cd37a-->
Duplicar el número de canales de entrada y de salida cuadruplica el costo de una convolución densa ($c_{\textrm{i}} c_{\textrm{o}} k^2$). *ResNeXt* (Xie et al., 2017) ensancha el cuello de botella interno con un costo de cálculo comparable al dividir la convolución de $3\times 3$ en $g$ grupos independientes. El número de grupos se denomina *cardinalidad*:

<!--en:63b8636d-->
- **Ahorro en la convolución agrupada de $3\times 3$:** Al repartir los $b$ canales del cuello de botella en $g$ grupos de $b/g$ canales, el número de pesos de la convolución de $3\times 3$ se divide por $g$ y pasa de $9b^2$ a $9(b/g)^2 \cdot g = 9b^2/g$.

<!--en:dbeabe0f-->
- **Mezcla de todos los canales mediante convoluciones de $1\times 1$:** La capa agrupada de $3\times 3$ se sitúa entre dos convoluciones densas de $1\times 1$ ($c \to b$ y $b \to c$, con $2cb$ pesos en total). Así, los grupos intercambian información en cada bloque.

<!--en:60e6ed72-->
- **Mayor anchura con un costo comparable:** Un bloque de ResNet-50 ($c=256, b=64, g=1$) usa $2(256)(64) + 9(64^2) = 69{,}632$ pesos. El bloque de ResNeXt-50 ($b=128, g=32$) duplica la anchura del cuello de botella hasta $128$ canales con $2(256)(128) + 9(128^2)/32 = 70{,}144$ pesos (+0.7 %). Con este cambio, el error top-1 de la red en ImageNet baja **del 23.9 % al 22.2 %**.

<!--en:498b2b8d-->
::: {.slide title="Implementación del bloque de ResNeXt" except="jax,tensorflow"}

<!--en:9b7d005a-->
[Código de ResNeXt]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock` generaliza `Residual` y el bloque de cuello de botella de ResNet-50 en un único módulo reutilizable:

<!--en:ab635393-->
::: {.slide title="Implementación del bloque de ResNeXt: convoluciones" only="jax"}

<!--en:9b7d005a-2-->
[Código de ResNeXt]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock` generaliza `Residual` y el bloque de cuello de botella de ResNet-50 en un único módulo reutilizable:

<!--en:ff43aa48-->
::: {.slide title="Implementación del bloque de ResNeXt: atajo y pasada hacia adelante" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="Implementación del bloque de ResNeXt: convoluciones" only="tensorflow"}

<!--en:9b7d005a-3-->
[Código de ResNeXt]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock` generaliza `Residual` y el bloque de cuello de botella de ResNet-50 en un único módulo reutilizable:

<!--en:f2c5645c-->
::: {.slide title="Implementación del bloque de ResNeXt: atajo y pasada hacia adelante" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet: concatenación y crecimiento cuadrático de la memoria de activaciones con la profundidad"}

<!--en:f60f1971-->
[DenseNet y topologías de las conexiones de salto]{.kicker}

<!--en:8cd321fd-->
En lugar de calcular la suma $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$, *DenseNet* (Huang et al., 2017) conserva todos los mapas de características anteriores y les añade por concatenación los canales de salida de cada capa. La *tasa de crecimiento* $r$ indica cuántos canales añade cada capa:

<!--en:7394b097-->
- **Reutilización explícita de características:**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  Tras $n$ capas, una entrada de $c$ canales da lugar a un tensor de $c + n r$ canales. Entre bloques densos, las capas de transición (convolución de $1\times 1$ y average pooling de $2\times 2$) reducen la anchura.

<!--en:074c3fd7-->
- **Por qué se impusieron las conexiones de salto aditivas en la práctica (consumo de memoria):** Una implementación directa de DenseNet reserva memoria para un nuevo búfer de anchura $c + (i-1)r$ en cada capa $i=1,\ldots,n$ y conserva en él la entrada concatenada para la retropropagación. La memoria de activaciones es proporcional al total de canales almacenados, $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ (p. ej., $10{,}368$ canales frente a los $3{,}072$ de ResNet con $n=24, c=64, r=32$).

<!--en:939e954f-->
::: {.slide title="Redes ResNet con preactivación y conexiones de salto de U-Net"}

<!--en:274d47c8-->
[Variantes y extensiones]{.kicker}

<!--en:80eceb16-->
- **ResNet con preactivación (He et al., 2016b):** Aplica $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ dentro de $g(\mathbf{x})$ y elimina la ReLU posterior a la suma. Así, la contribución de los atajos a la matriz jacobiana es exactamente $\mathbf{I}$ a cualquier profundidad.

<!--en:c258091b-->
- **Atajo de ResNet-D (He et al., 2019):** Aplica average pooling de $2 \times 2$ con stride 2 antes de una convolución de $1 \times 1$ con stride 1. Así se muestrea el 100 % de los píxeles en vez del 25 %.

<!--en:207e858a-->
::: {.slide title="Repaso de conceptos: atajos, costo de ResNeXt y consumo de memoria de DenseNet"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:475a3a2c-->
Hacer los siguientes cálculos para comparar los tres diseños:

<!--en:2d7fb78f-->
1. **Limitación del atajo con stride 2 (ResNet-D):** En un bloque `Residual` con stride 2 que recibe un mapa de características de $24\times 24$, `conv3` es una convolución de $1\times 1$ con stride 2. ¿Qué fracción de las $24\times 24$ posiciones espaciales de entrada lee `conv3`? ¿Cómo resuelve ResNet-D esta limitación?

<!--en:25b2759a-->
2. **Número de pesos en los bloques de ResNet-50 y ResNeXt-50:** Para $c = 512$, comprobar que un bloque de cuello de botella de ResNet-50 ($b = 128, g = 1$) y un bloque de ResNeXt-50 ($b = 256, g = 32$) tienen casi el mismo número de parámetros.

<!--en:24782c56-->
3. **Crecimiento del número de canales en DenseNet:** Un bloque denso recibe $c = 64$ canales y aplica $n = 4$ capas con una tasa de crecimiento de $r = 32$. ¿Cuántos canales tiene la salida del bloque? ¿Cuántos canales de entrada leen en total las 4 convoluciones?

<!--en:557b98b6-->
**Respuestas:**

<!--en:17dd4b9e-->
1. Un núcleo de $1\times 1$ con stride 2 solo muestrea las posiciones donde se cruzan filas y columnas de índice par. Así, toma **$1/4$ de los píxeles (el 25 %)** y descarta el $75\%$ restante. ResNet-D aplica una capa de average pooling de $2\times 2$ con stride 2 y sin parámetros antes de una convolución de $1\times 1$ con stride 1. Así contribuyen todos los píxeles.

<!--en:f2aecbad-->
2. **ResNet-50:** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ pesos. **ResNeXt-50:** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ pesos (diferencia de $<0.8\%$ con una anchura del cuello de botella $2\times$ mayor).

<!--en:c55fdc02-->
3. La anchura de salida es de $64 + 4(32) = 192$ canales. En total, las 4 capas leen $64 + 96 + 128 + 160 = 448$ canales de entrada concatenados.

<!--en:3f4e4f9a-->
::: {.slide title="Resumen: puntos clave sobre las redes residuales"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:277a8607-->
- **ResNet ($\mathbf{x} + g(\mathbf{x})$):** Representa la función identidad con $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$). Así resuelve el problema de degradación de las redes profundas sin atajos con un consumo de memoria de activaciones de $O(n \cdot c)$.

<!--en:08978f77-->
- **ResNeXt ($g$ grupos):** Reduce el número de pesos de la convolución de $3 \times 3$ a $9b^2/g$ y duplica la anchura $b$ del cuello de botella con el mismo número de operaciones de punto flotante.

<!--en:7fab2417-->
- **DenseNet ($[\mathbf{x}, f(\mathbf{x})]$):** Concatena características con una tasa de crecimiento $r$. Una implementación directa requiere $O(n^2 r)$ de memoria de activaciones.
