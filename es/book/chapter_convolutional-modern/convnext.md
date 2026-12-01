<!--en:30d49f41-->
# ConvNeXt: modernización de una ResNet paso a paso

<!--en:c5cc31ab-->
Todas las arquitecturas que vimos hasta ahora en este capítulo son convolucionales. Hasta 2020, las redes convolucionales encabezaban las principales tablas de clasificación de modelos para la clasificación de imágenes. Luego tomaron la delantera las arquitecturas basadas en la *atención*, sin una sola convolución espacial con ventanas superpuestas. El primer Vision Transformer lo consiguió a finales de 2020 con un conjunto de preentrenamiento mucho mayor que ImageNet. En 2021, *Swin Transformer* :cite:`liu2021swin` prescindió de esa ayuda. Con ImageNet como único conjunto de entrenamiento, alcanzó una exactitud top-1 del 81.3 %, frente al 76.1 % de una ResNet-50 de tamaño similar. ¿Se debía ese salto de cinco puntos a la atención en sí? De ser así, ¿habían quedado obsoletas las redes convolucionales?

<!--en:b3b4f1d4-->
Aquí basta con una breve descripción de los Vision Transformers (los estudiaremos en detalle en el :numref:`chap_transformers`). Un *Vision Transformer* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` divide una imagen en una cuadrícula de parches (en inglés, patches), representa cada parche mediante un vector de características y procesa la secuencia de vectores con una pila de bloques idénticos. Cada bloque tiene dos subcapas. La primera es una capa de *atención* en la que cada parche calcula una media de los vectores de los demás parches, ponderada con pesos que dependen de los datos. La segunda es un perceptrón multicapa (en inglés, multilayer perceptron, MLP) que se aplica por separado al vector de cada parche. Swin recupera la estructura jerárquica de las redes convolucionales al calcular la atención dentro de ventanas locales de $7 \times 7$ y aplicar submuestreo (en inglés, downsampling) entre etapas.

<!--en:b3e0ff6f-->
Como vimos en la :numref:`sec_training_recipes`, hay motivos para dudar de que la atención por sí sola explique una diferencia de cinco puntos. Aparte de la atención, Swin difiere de una ResNet de 2015 en al menos una docena de aspectos. Se entrena con una receta moderna de 300 épocas, divide las imágenes en parches en la etapa inicial (en inglés, stem), distribuye la profundidad de otro modo entre las etapas y usa otras activaciones y normalizaciones. Para aislar el efecto de cada factor, :citet:`liu2022convnet` diseñaron un experimento controlado que marcó un hito. Partieron de una ResNet-50 estándar e introdujeron uno a uno los cambios inspirados en Swin. Tras cada cambio midieron la exactitud top-1 en ImageNet, sin añadir atención en ningún momento. La red puramente convolucional resultante, *ConvNeXt*, alcanza el 82.0 % y supera por poco a Swin-T. Combina técnicas que ya implementamos en este capítulo, entre ellas las recetas modernas de entrenamiento (:numref:`sec_training_recipes`), las convoluciones por canal (en inglés, depthwise convolutions) y los cuellos de botella invertidos (en inglés, inverted bottlenecks) (:numref:`sec_efficient_cnns`), así como la normalización por capas (:numref:`sec_batch_norm`). Cada fila del estudio de ablación exige un entrenamiento completo en ImageNet. Por eso, repasaremos paso a paso la secuencia de cambios que publicaron e implementaremos ConvNeXt desde cero. Después haremos nuestro propio experimento de modernización en tres pasos en Fashion-MNIST, a partir de una ResNet-18 con un número de parámetros similar al del modelo ConvNeXt que evaluaremos.

<!--en:2b70bd1e-->
## Pasos de la modernización

<!--en:9e563797-->
La :numref:`tab_convnext_roadmap` muestra la secuencia exacta de cambios que probaron :citet:`liu2022convnet`. Cada fila incorpora todas las modificaciones anteriores. El costo se mantiene cerca del de Swin-T, con unos 4500 millones de operaciones de multiplicación y suma por imagen (en el artículo se indican como 4.5 GFLOPs).

<!--en:539829c1-->
:Pasos de la modernización que dio lugar a ConvNeXt :cite:`liu2022convnet`. Exactitud top-1 de una ResNet-50 en ImageNet a medida que se acumulan los cambios de diseño. Cada fila incorpora los cambios de todas las anteriores y el costo se mantiene casi constante. Swin-T, un Transformer de costo similar, alcanza el 81.3 %.

<!--en:7514b4e5-->
| Cambio | Descripción | Exactitud top-1 |

<!--en:048500dc-->
| (punto de partida) | ResNet-50 con su receta de 2015 | 76.1 % |

<!--en:ee1bdb96-->
| Receta de entrenamiento moderna | 300 épocas, AdamW, Mixup, suavizado de etiquetas y profundidad estocástica (:numref:`sec_training_recipes`) | 78.8 % |

<!--en:f7c6bf8e-->
| Distribución de bloques por etapa | Número de bloques por etapa $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4 % |

<!--en:a1c9b63f-->
| Etapa inicial de división en parches | Convolución de $7 \times 7$ con stride 2 seguida de pooling $\to$ una sola convolución de $4 \times 4$ con stride 4 | 79.5 % |

<!--en:ef74bc05-->
| Convoluciones por canal | La convolución de $3 \times 3$ pasa a aplicarse por canal y la anchura aumenta de 64 a 96 canales | 80.5 % |

<!--en:89578dea-->
| Cuello de botella invertido | Expansión de la anchura por un factor de $4\times$ dentro del bloque en lugar de compresión | 80.6 % |

<!--en:71f13a8d-->
| Núcleos grandes | La convolución por canal pasa al principio del bloque y su núcleo se amplía a $7 \times 7$ | 80.6 % |

<!--en:aae0b946-->
| ReLU $\to$ GELU | Una activación suave, como en los Transformers | 80.6 % |

<!--en:cd521e70-->
| Menos activaciones | Una activación por bloque en lugar de tres | 81.3 % |

<!--en:525058ea-->
| Menos normalizaciones | Una normalización por bloque en lugar de tres | 81.4 % |

<!--en:34d162d0-->
| BN $\to$ LN | Normalización por capas sobre los canales de cada posición | 81.5 % |

<!--en:73b38d26-->
| Submuestreo independiente | LN seguida de una convolución de $2 \times 2$ con stride 2 entre etapas | 82.0 % |

<!--en:45a10c81-->
El primer cambio de la tabla produce el mayor aumento de exactitud sin modificar una sola capa de la red. Como vimos en la :numref:`sec_training_recipes`, basta con modernizar la receta de entrenamiento para que la exactitud de una ResNet-50 aumente en 2.7 puntos porcentuales. De los 5.9 puntos de mejora total entre la ResNet-50 de 2015 y ConvNeXt, 2.7 corresponden al entrenamiento y 3.2 a la arquitectura cuando se introducen los cambios en este orden. Esto confirma que, al comparar un Transformer moderno con una ResNet entrenada con la receta de 2015, se confundía el efecto de la receta con el de la arquitectura.

<!--en:bba128fc-->
### Diseño de la estructura global

<!--en:831bbb6a-->
Las dos filas siguientes modifican la estructura global de la red. Swin-T distribuye sus bloques entre cuatro etapas en una proporción de $1{:}1{:}3{:}1$. Así concentra la profundidad en la etapa 3, donde los mapas de características son compactos y el costo de cálculo es bajo. En ResNet-50, pasar de $(3, 4, 6, 3)$ a $(3, 3, 9, 3)$ bloques por etapa aumenta la exactitud en 0.6 puntos. El siguiente cambio afecta a la etapa inicial. ResNet comienza con una convolución de $7 \times 7$ con stride 2 y ventanas superpuestas, seguida de max pooling. En conjunto, estas operaciones reducen a la cuarta parte cada dimensión espacial. Un Vision Transformer divide la imagen en parches disjuntos y proyecta cada parche mediante una capa lineal compartida. Para parches de cuatro píxeles de lado, esto equivale algebraicamente a una convolución de $4 \times 4$ con stride 4 y sin superposición (:numref:`sec_padding`). Sustituir la etapa inicial de ResNet por esta *división en parches* (en inglés, patchify) mantiene la exactitud (79.5 %) y produce un vector por cada parche de $4 \times 4$. Cada vector representa un token, como en un Transformer.

<!--en:e27dd1f8-->
### Convoluciones por canal y cuello de botella invertido

<!--en:6a1aeed8-->
Un bloque Transformer separa el cálculo en dos etapas. La atención combina información *entre posiciones espaciales* y el MLP combina información *entre canales* en cada posición. Como vimos en la :numref:`sec_depthwise_separable`, una red convolucional puede aplicar exactamente la misma factorización. Una convolución *por canal* combina información de distintas posiciones dentro de cada canal, y las convoluciones de $1 \times 1$ combinan información de distintos canales en cada píxel. Sustituir la convolución densa de $3 \times 3$ del cuello de botella de ResNet por una convolución por canal reduce el costo de cálculo lo suficiente para ampliar la etapa 1 de 64 a 96 canales, la misma anchura que en Swin-T. La exactitud sube al 80.5 %.

<!--en:cc700527-->
Al pasar de una convolución espacial densa a una convolución por canal, el costo pasa de crecer cuadráticamente con la anchura a crecer linealmente. Por tanto, ya no hay motivo para comprimir los canales antes del filtrado. ConvNeXt adopta así el *cuello de botella invertido* de MobileNetV2 (:numref:`sec_efficient_cnns`). Mantiene estrecho el flujo residual (en inglés, residual stream) y amplía la anchura por un factor de $4\times$ dentro del bloque, con la misma geometría $1\times \to 4\times \to 1\times$ que el MLP de un Transformer. Con este cambio, la exactitud sube ligeramente, hasta el 80.6 %.

<!--en:818d022d-->
Como el filtrado espacial cuesta ahora tan poco, también resulta fácil aumentar el tamaño del núcleo (en inglés, kernel). Primero se adelanta la convolución por canal al principio del bloque para que actúe sobre $c$ canales en lugar de $4c$. La exactitud baja 0.7 puntos, hasta el 79.9 %, la única caída en toda la secuencia de cambios. Al ampliar el núcleo de $3 \times 3$ a $7 \times 7$, se recuperan de inmediato esos puntos. Un filtro de $7 \times 7$ tiene el mismo campo receptivo que tres capas de $3 \times 3$ apiladas (:numref:`sec_padding`). Si ambas opciones cubren la misma ventana, ¿qué ventaja tendría usar un solo núcleo grande? Las capas apiladas cubren la ventana de manera desigual. Desde un píxel central parten muchos más caminos hacia la salida que desde un píxel del margen de la ventana. Por eso, el campo receptivo *efectivo* de las capas apiladas es aproximadamente gaussiano y mucho menor que el nominal :cite:`Luo.Li.Urtasun.ea.2016`. Un solo núcleo de $7 \times 7$ puede asignar a cada posición de la ventana el peso que aprenda para ella, todo en una sola capa. En VGG (:numref:`sec_vgg`), el costo de los núcleos densos de $7 \times 7$ era prohibitivo ($k^2 c_\textrm{i} c_\textrm{o}$). Con un núcleo por canal ($k^2 c$), pasar de $3 \times 3$ a $7 \times 7$ multiplica por $49/9 \approx 5$ solo una pequeña fracción del cálculo del bloque. La exactitud deja de aumentar justo en $7 \times 7$, el tamaño exacto de la ventana de atención local de Swin.

<!--en:b33cc02e-->
### Diseño interno del bloque

<!--en:98b3b5d6-->
El último grupo de cambios modifica las capas individuales del bloque. Sustituir ReLU por *GELU* :cite:`Hendrycks.Gimpel.2016`, la activación suave que suelen usar los Transformers, mantiene la exactitud en el 80.6 %. Lo que *sí* mejora la exactitud es reducir el *número* de activaciones y normalizaciones. En un cuello de botella clásico de ResNet, a cada una de las tres convoluciones le siguen una normalización y una activación. Un bloque Transformer usa una sola activación dentro del MLP y menos normalizaciones. Al eliminar dos de las tres activaciones GELU y conservar solo la que separa las dos capas de $1 \times 1$, la exactitud aumenta en 0.7 puntos. Es la mayor mejora de la tabla entre los cambios de diseño interno. (Todavía no hay una demostración teórica clara de por qué eliminar dos no linealidades mejora la exactitud. Por ahora, conviene considerar esta mejora un resultado empírico). Pasar de tres normalizaciones a una aporta 0.1 puntos. Sustituir la única normalización por lotes que queda (en inglés, batch normalization) por una *normalización por capas* sobre los canales de cada posición (:numref:`subsec_layer-normalization-in-bn`) añade otros 0.1 puntos y lleva la exactitud al 81.5 %. La :numref:`fig_resnet_vs_convnext_block` compara el cuello de botella original de ResNet con el bloque ConvNeXt resultante. Este incluye el factor de escala de capa (en inglés, layer scale) $\boldsymbol{\gamma}$, con un valor entrenable por canal, que se describe más adelante.

<!--en:bf78d4e3-->
![El bloque de cuello de botella de ResNet-50 y el bloque ConvNeXt que resulta de modernizarlo paso a paso. De las tres normalizaciones y las tres activaciones queda una de cada tipo. El cuello de botella que comprime, procesa y expande los canales se convierte en un cuello de botella invertido que comienza con una convolución por canal de $7 \times 7$. Antes de la suma, se multiplica la salida de la rama por el factor de escala de capa $\boldsymbol{\gamma}$, con un valor entrenable por canal.](../img/arch-resnet-vs-convnext-block.svg)

<!--en:42161037-->
Por último, ResNet aplica el submuestreo dentro del primer bloque de cada etapa mediante una convolución con stride 2, mientras que Swin intercala entre etapas capas dedicadas a la fusión de parches. ConvNeXt adopta capas de submuestreo independientes entre etapas, con una normalización por capas seguida de una convolución de $2 \times 2$ con stride 2. Para estabilizar el entrenamiento, también añade normalizaciones después de la etapa inicial y antes del cabezal lineal. Con estos últimos cambios, la exactitud alcanza el 82.0 %. La :numref:`fig_convnext` muestra la red troncal (en inglés, backbone) de ConvNeXt-T al completo. Sus cuatro etapas apilan $(3, 3, 9, 3)$ bloques con anchuras de $(96, 192, 384, 768)$ canales, respectivamente, según el esquema clásico de etapa inicial, cuerpo y cabezal (:numref:`sec_googlenet`).

<!--en:c73b5217-->
![ConvNeXt-T. Una etapa inicial de división en parches sustituye la combinación de convolución y pooling. Entre las etapas de 3, 3, 9 y 3 bloques se intercalan capas de submuestreo independientes, con una LN seguida de una convolución de $2 \times 2$ con stride 2. En todo el cuerpo de la red se prescinde del pooling.](../img/arch-convnext.svg)

<!--en:fb705e5d-->
A igual costo de cálculo, ConvNeXt-T supera a Swin-T sin una sola capa de atención. Este resultado no implica que las convoluciones sean intrínsecamente superiores a la atención. La diferencia de exactitud de 2021 no se debía solo a la atención: también influían las recetas de entrenamiento y las decisiones de diseño de la arquitectura. En condiciones de ajuste equivalentes, ambos enfoques escalan de forma similar.

<!--en:50c31334-->
## Implementación

<!--en:956d50c7-->
Como al modernizar la red eliminamos más capas de las que añadimos, el bloque ConvNeXt resulta especialmente sencillo de implementar.

<!--en:87a6e561-->
### El bloque ConvNeXt

<!--en:fa3d9c60-->
Cada bloque aplica, en este orden, una convolución por canal de $7 \times 7$, una normalización por capas en cada posición, una expansión de $1 \times 1$ ($c \to 4c$), una activación GELU y una proyección de $1 \times 1$ ($4c \to c$). Al resultado le suma la entrada del bloque. El bloque incorpora dos mecanismos del artículo que estabilizan el entrenamiento. El *factor de escala de capa* :cite:`touvron2021cait` multiplica la salida de la rama residual por un vector entrenable $\boldsymbol{\gamma}$ con un componente por canal. Inicializamos todos sus componentes en $10^{-6}$. Este factor es distinto del factor de escala de la normalización por lotes. Así, cada bloque se aproxima al principio a la función identidad, lo que facilita el inicio de la optimización de una red profunda. En un bloque con normalización por capas, el efecto es el mismo que se consigue en una ResNet al inicializar en cero el factor de escala de la última normalización por lotes de una rama residual (:numref:`subsec_residual-blks`). La *profundidad estocástica* omite al azar ramas residuales enteras durante el entrenamiento mediante `d2l.drop_path` (:numref:`sec_training_recipes`).

<!--en:99c3d4f8-->
La normalización por capas actúa sobre el vector de canales de cada posición espacial. Por eso, en un tensor con los canales al final, `(batch, height, width, channels)`, basta con aplicar la `LayerNorm` estándar al último eje. Las dos convoluciones de $1 \times 1$ son capas lineales ordinarias que operan sobre ese mismo eje. Al igual que :citet:`liu2022convnet`, inicializamos todos los pesos de las capas convolucionales y lineales con valores extraídos de $\mathcal{N}(0, 0.02^2)$ y todos los sesgos en cero.

<!--en:10cd6d69-->
Las imágenes se almacenan con el eje de canales antes de los ejes espaciales. Por eso, el bloque normaliza sobre `axis=1` y mantiene las convoluciones de $1 \times 1$ como capas convolucionales.

<!--en:2a72720c-->
Las imágenes se almacenan con el eje de canales antes de los ejes espaciales. Por eso, `LayerNorm2d` mueve el eje de canales al final para aplicar la normalización y luego restaura el orden original. El bloque hace lo mismo antes y después de aplicar sus dos capas lineales.

<!--en:2e5c3cbe-->
Las imágenes se almacenan con el eje de canales después de los ejes espaciales. Por eso, el bloque usa directamente la normalización por capas y las capas densas de la biblioteca.

<!--en:9076b3b8-->
### La red completa

<!--en:d3acc2b1-->
Como en VGG (:numref:`sec_vgg`), para construir la red completa recorremos una tupla de pares `(depth, channels)` que especifican la profundidad y el número de canales de cada etapa. En la etapa inicial se divide la imagen en parches y se aplica la normalización por capas. Entre las etapas se intercalan capas de submuestreo independientes. El cuerpo de la red prescinde del pooling espacial. Con la profundidad estocástica, la probabilidad de omitir una rama residual aumenta linealmente desde 0 en el primer bloque hasta `drop_path_max` en el último. Para Fashion-MNIST adoptamos la configuración compacta *ConvNeXt-atto*, con anchuras de $(40, 80, 160, 320)$ canales y profundidades de $(2, 2, 6, 2)$ bloques por etapa. Como en ConvNeXt-T, la tercera etapa es la más profunda. Al definir `norm` como argumento y `stem` como método, podemos cambiar fácilmente la normalización y la etapa inicial en el estudio de ablación que sigue.

<!--en:7ac5c063-->
Con imágenes de Fashion-MNIST de $64 \times 64$ como entrada, la etapa inicial de división en parches produce una cuadrícula de $16 \times 16$. Las tres capas de submuestreo reducen sucesivamente la resolución a $8 \times 8$, $4 \times 4$ y $2 \times 2$ antes del global average pooling. Comprobemos la forma de la salida y contemos los parámetros entrenables.

<!--en:2bad9a37-->
El modelo ConvNeXt-atto tiene exactamente 3 376 450 parámetros, cerca de un tercio de los 11.2 millones de ResNet-18 (:numref:`sec_resnet`). Cualquier error al configurar la anchura de una capa o el tamaño de un núcleo altera de inmediato esa cifra. Por eso, comprobar que el número de parámetros coincide es una forma fiable de verificar una nueva implementación.

<!--en:d5dc597f-->
## Tres pasos de modernización en Fashion-MNIST

<!--en:fb403840-->
Cada decisión de la :numref:`tab_convnext_roadmap` se validó con 1.3 millones de fotografías de ImageNet de $224 \times 224$. ¿Funcionan igual esas decisiones de diseño con imágenes de prendas en escala de grises de solo $64 \times 64$? Para averiguarlo, partimos de una ResNet-18 como modelo de control. Reducimos su anchura base de 64 a 35 canales. Así, la red tiene 3.35 millones de parámetros, una cifra comparable a la de ConvNeXt. A partir de ese modelo, introducimos los cambios de ConvNeXt en tres pasos acumulativos. Entrenamos cada modelo durante 20 épocas con todo Fashion-MNIST y la receta moderna compacta de la :numref:`sec_training_recipes`. La receta combina AdamW con decaimiento desacoplado de pesos, calentamiento lineal (en inglés, warmup) durante el primer 10 % del entrenamiento seguido de decaimiento cosenoidal, suavizado de etiquetas y Mixup. El :numref:`chap_optimization` describe AdamW en detalle. Para aislar el efecto de la arquitectura, fijamos en 0 la tasa de profundidad estocástica de ConvNeXt. Así, ambas familias tienen la misma regularización.

<!--en:a3efe332-->
Definimos el procedimiento de entrenamiento en una clase de mezcla (en inglés, mixin) llamada `ModernRecipe`. Así, todos los modelos del estudio heredan el mismo optimizador, la misma programación de la tasa de aprendizaje y el mismo paso de entrenamiento con mezcla de ejemplos. Para la pérdida de validación mantenemos la entropía cruzada habitual.

<!--en:897adc24-->
El modelo de referencia `CompactResNet18` apila bloques `d2l.Residual` (:numref:`sec_resnet`) en etapas con anchuras de 35, 70, 140 y 280 canales. Antes de estas etapas se aplica la etapa inicial estándar de ResNet, con una convolución de $7 \times 7$ con stride 2 seguida de max pooling.

<!--en:ae3af592-->
Agrupamos los cambios del artículo en tres pasos según la parte de la arquitectura que modificamos. (1) Sustituimos los bloques y las etapas de ResNet por los de ConvNeXt. Usamos cuellos de botella invertidos con convoluciones por canal de $7 \times 7$, una distribución de bloques por etapa de $(2, 2, 6, 2)$, una sola GELU y una sola normalización por bloque, un factor de escala de capa y capas de submuestreo independientes. Conservamos la etapa inicial de ResNet y la normalización por lotes. Este paso abarca ocho filas de la :numref:`tab_convnext_roadmap`. (2) Sustituimos la normalización por lotes por la normalización por capas. (3) Reemplazamos la etapa inicial de ResNet por la de división en parches de $4 \times 4$ y obtenemos así la ConvNeXt completa. (En el artículo original se cambió antes la etapa inicial. El orden no afecta a la arquitectura final, aunque la contribución que se atribuye a cada paso puede variar ligeramente). Para implementar los cuatro modelos, basta con redefinir `stem` en `ResNetStemConvNeXt` y elegir la normalización mediante `norm`.

<!--en:a96fac67-->
Entrenemos los cuatro modelos uno tras otro y registremos el número de parámetros y la exactitud de validación final de cada uno.

<!--en:bdb0ba0d-->
Ahora recorremos `results` para mostrar el número de parámetros y la exactitud de validación tras 20 épocas en cada paso de `roadmap`.

<!--en:91750d9c-->
:Comparación de los pasos de modernización en Fashion-MNIST con los del artículo. La última columna muestra la exactitud de validación tras 20 épocas con la receta moderna y una resolución de $64 \times 64$. El redondeo refleja la variación entre ejecuciones. La columna de mejora en ImageNet suma, para cada paso, los aumentos de exactitud top-1 de las filas correspondientes de la :numref:`tab_convnext_roadmap`.

<!--en:dfbf7dc3-->
| Paso | Filas del artículo | Mejora en ImageNet | Parámetros | Exactitud de validación |

<!--en:569dbb99-->
| ResNet-18 compacta | (ResNet-50 con la receta moderna) | | 3.35M | ≈ 94 % |

<!--en:da372328-->
| Bloques y etapas de ConvNeXt con BN | Desde la distribución de bloques por etapa hasta la reducción del número de normalizaciones, salvo el cambio de etapa inicial, más el submuestreo independiente | +3.0 | 3.38M | ≈ 94 % |

<!--en:bb2785fb-->
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94 % |

<!--en:7b866602-->
| Etapa inicial de división en parches (nuestra ConvNeXt) | Etapa inicial de división en parches | +0.1 | 3.38M | ≈ 92 % |

<!--en:df64c61a-->
Los resultados de la :numref:`tab_convnext_local` muestran qué cambios funcionan también en las imágenes de $64 \times 64$ de Fashion-MNIST y cuáles no. Si conservamos la etapa inicial con solapamiento de ResNet y usamos los bloques modernizados de ConvNeXt, su distribución de bloques por etapa y su normalización por capas, igualamos la exactitud de `CompactResNet18`, que tiene un número similar de parámetros. Ambas redes alcanzan cerca del 94 % de exactitud y requieren entre 43 y 46 millones de operaciones de multiplicación y suma por imagen, aproximadamente. La caída de unos 2 puntos, hasta cerca del 92 %, se debe por completo al único paso que apenas afectó a la exactitud en las imágenes de $224 \times 224$ de ImageNet. La etapa inicial de división en parches de $4 \times 4$ sin solapamiento, con stride 4, reduce de golpe la resolución a una cuadrícula de $16 \times 16$ mediante una sola proyección lineal. Las decisiones de diseño ajustadas a la resolución de ImageNet no siempre funcionan con imágenes de baja resolución. Un estudio de ablación acumulativo identifica de inmediato qué componente conviene adaptar.

<!--en:89c23ea2-->
## Límites y problemas abiertos

<!--en:445b387f-->
ConvNeXt mostró que, con la misma receta de entrenamiento, las redes puramente convolucionales igualan la exactitud de los Vision Transformers jerárquicos en clasificación supervisada. Aun así, siguen abiertas dos líneas de investigación:

<!--en:da5732b3-->
1. **Preentrenamiento autosupervisado con enmascaramiento:** En una secuencia de tokens que representan parches de imagen, resulta natural omitir parches al azar, como se hace en los autocodificadores con enmascaramiento (en inglés, masked autoencoders) :cite:`he2022masked`. En cambio, al deslizarse por la imagen, las convoluciones densas propagan información a través de las regiones enmascaradas. *ConvNeXt V2* :cite:`woo2023convnextv2` supera esta dificultad mediante convoluciones dispersas y la normalización de la respuesta global (en inglés, Global Response Normalization, GRN) (ejercicio :exref:`ex_convnext-global-response-normalization`).

<!--en:dacf6f37-->
2. **Contexto global:** Incluso un filtro por canal de $7 \times 7$ tiene un alcance local. Aún queda por comparar el rendimiento de los núcleos por canal de gran tamaño :cite:`ding2022replknet`, las convoluciones deformables y las pilas de capas que combinan convolución y atención a la escala de los modelos más avanzados.

<!--en:30ac03ff-->
## Resumen

<!--en:1ca2bb4d-->
ConvNeXt partió de una ResNet-50 estándar e incorporó una a una varias mejoras inspiradas en Swin. La primera fue una receta de entrenamiento moderna de 300 épocas (+2.7 puntos). Los bloques se distribuyeron entre las etapas en proporción $1{:}1{:}3{:}1$. La etapa inicial divide la imagen en parches de $4 \times 4$ con stride 4. Cada cuello de botella invertido comienza con una convolución por canal de $7 \times 7$ y tiene un factor de expansión de $4\times$. Cada bloque usa una sola activación GELU, una sola LayerNorm y un factor de escala de capa. El submuestreo se realiza en capas independientes de $2 \times 2$ con stride 2. Con estos cambios, ConvNeXt alcanza una exactitud del 82.0 % en ImageNet sin usar atención. Con imágenes de Fashion-MNIST de $64 \times 64$, el cuerpo de ConvNeXt con LayerNorm iguala la exactitud de una ResNet-18 con un número comparable de parámetros (cerca del 94 %). Sin embargo, la etapa inicial de división en parches de $4 \times 4$ produce una cuadrícula de baja resolución y reduce la exactitud en unos 2 puntos.

<!--en:2294243a-->
## Ejercicios

<!--en:c936467e-->
1. **Costo de cambiar de posición la convolución por canal y ampliar su núcleo.** En la :numref:`tab_convnext_roadmap`, justo antes de la fila «Núcleos grandes», cada bloque expande la representación ($c \to 4c$) con una convolución de $1 \times 1$, filtra los $4c$ canales con una convolución por canal de $3 \times 3$ y proyecta el resultado ($4c \to c$) con una segunda convolución de $1 \times 1$. El paso «Núcleos grandes» traslada primero la convolución por canal al *principio* del bloque, donde opera sobre $c$ canales en vez de $4c$, y luego amplía el núcleo a $7 \times 7$.
    1. Cuente las operaciones de multiplicación y suma por píxel de la capa por canal antes del traslado ($3 \times 3$ sobre $4c$ canales), después del traslado ($3 \times 3$ sobre $c$ canales) y después de ampliar el núcleo a $7 \times 7$ sobre $c$ canales. Compare el cambio neto con el costo adicional que habría supuesto ampliar el núcleo a $7 \times 7$ *sin mover la capa*, con $4c$ canales.
    1. Del total de operaciones de multiplicación y suma por píxel de `ConvNeXtBlock` ($49c + 8c^2$), ¿qué fracción corresponde a la convolución por canal de $7 \times 7$ cuando $c = 96$ y cuando $c = 384$?

<!--en:c3ea99ca-->
1. **Distribución de los parámetros en ConvNeXt.**
    1. Para el modelo `ConvNeXt` de esta sección ($3{,}376{,}450$ parámetros), calcule la fracción exacta de parámetros que corresponde a cada grupo: (i) las convoluciones por canal de $7 \times 7$, (ii) las capas de expansión y proyección de $1 \times 1$, (iii) los vectores de normalización y de escala de capa dentro de los bloques, (iv) las capas de submuestreo y (v) la etapa inicial y el cabezal.
    1. Considere un `ConvNeXtBlock` y un bloque `Residual` de dos capas (véase la :numref:`sec_resnet`) sin atajo de $1 \times 1$. Exprese el número de parámetros de cada bloque en función de su anchura $c$. Para valores grandes de $c$, ¿por qué factor se divide el número de parámetros al pasar del bloque residual a `ConvNeXtBlock`? ¿Qué decisión de diseño explica ese factor asintótico?

<!--en:d1bd7ee0-->
1. [code] **Factor de escala de capa frente a profundidad estocástica.** Con la receta de entrenamiento de la :numref:`tab_convnext_local`, entrene `ConvNeXt` en tres condiciones: con el factor de escala de capa inicializado en $\gamma_0 = 10^{-6}$ (valor predeterminado), con $\gamma_0 = 1$ y sin el factor de escala de capa. Compare las curvas de entrenamiento. Tanto el factor de escala de capa inicializado en $10^{-6}$ como la profundidad estocástica (:numref:`sec_training_recipes`) reducen la profundidad efectiva de una red profunda al inicio del entrenamiento. Compare cómo funciona cada mecanismo, en qué momentos del entrenamiento está activo y si modifica la red que se usa durante la evaluación.

<!--en:cbfe078b-->
1. [code] **Normalización de la respuesta global (ConvNeXt V2).** ConvNeXt V2 :cite:`woo2023convnextv2` elimina el factor de escala de capa e introduce la normalización de la respuesta global (GRN) justo después de la GELU de cada bloque. Para un mapa de características $\mathbf{X}$ con $C$ canales, sea $g_c = \|\mathbf{X}_c\|_2$ la norma espacial $\ell_2$ del canal $c$ y sea $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$ la media de estas normas. La GRN reescala cada canal según su respuesta relativa mediante una transformación afín entrenable y una conexión residual:
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   donde $\epsilon = 10^{-6}$ y los vectores $\boldsymbol{\gamma}, \boldsymbol{\beta}$ se inicializan en cero para que la GRN actúe al principio como la identidad. Implemente la GRN en unas pocas líneas de código, insértela en `ConvNeXtBlock` en lugar del factor de escala de capa y compare la exactitud de validación con la receta de entrenamiento de la :numref:`tab_convnext_local`.
   :exlabel:`ex_convnext-global-response-normalization`

<!--en:efc082d2-->
1. [code] **Barrido de valores del tamaño del núcleo por canal.** ● Con la receta de la :numref:`tab_convnext_local`, entrene `ConvNeXt` con núcleos por canal de $3 \times 3$, $7 \times 7$ y $11 \times 11$ (con relleno de 1, 3 y 5 píxeles, respectivamente). Compare el número de parámetros, el número de operaciones de multiplicación y suma, el tiempo transcurrido por época y la exactitud de validación. Al pasar de $7 \times 7$ a $11 \times 11$, ¿por qué aumenta el tiempo transcurrido por época mucho más de lo que cabría esperar a partir del número total de operaciones de multiplicación y suma?

<!--en:f083bf2d-->
1. [code] **Estudio de ablación 2×2 de arquitecturas y recetas.** ● En la primera y la última fila de la :numref:`tab_convnext_local` se comparan `CompactResNet18` y `ModernConvNeXt` con la receta moderna que combina AdamW, Mixup y suavizado de etiquetas. Complete el cuadro de ablación de $2 \times 2$. Para ello, entrene ambas arquitecturas con la receta A de la :numref:`sec_training_recipes` (SGD con momentum y decaimiento escalonado, sin Mixup ni suavizado de etiquetas) y vuelva a ajustar la tasa de aprendizaje máxima para cada arquitectura. ¿Mejora la receta de entrenamiento moderna la exactitud de ambas arquitecturas en la misma medida?

<!--en:edb361f4-->
[Discusiones](https://d2l.discourse.group/t/36762)

<!--en:839b6fcc-->
ConvNeXt: modernización de una ResNet paso a paso<br>**estudio de ablación controlado con Swin-T como referencia · convolución por canal de $7\times 7$ + cuello de botella invertido con expansión $4\times$ · una sola GELU y una sola LayerNorm · limitación de la etapa inicial de división en parches**

<!--en:a413214a-->
::: {.slide title="¿Quedaron obsoletas las redes convolucionales en 2021 por la autoatención?"}

<!--en:b8129b07-->
[Motivación y reto de Swin-T]{.kicker}

<!--en:745bfbf6-->
- **El reto de Swin-T en 2021:** Con $4.5\textrm{G}$ operaciones de multiplicación y acumulación (MAC) por imagen, Swin-T alcanzó una exactitud top-1 del **$81.3\%$** en ImageNet, frente al **$76.1\%$** de la ResNet-50 de 2015.

<!--en:aa02b7da-->
- **Variables cuyos efectos se confundían:** Swin-T también cambió la receta de entrenamiento (300 épocas con AdamW), la distribución de bloques por etapa, la etapa inicial, la geometría del cuello de botella y el método de normalización.

<!--en:b0d0a715-->
- **ConvNeXt (Liu et al., 2022):** Al modernizar ResNet-50 paso a paso, se alcanza una exactitud del **$82.0\%$** con *cero capas de atención*.

<!--en:18e6e279-->
::: {.slide title="De ResNet-50 a ConvNeXt en once pasos"}

<!--en:df528262-->
[Estudio de ablación acumulativo en ImageNet]{.kicker}

<!--en:b2d2e4e6-->
- **Paso 1. Receta moderna de 300 épocas (+2.7 puntos):** La exactitud de ResNet-50 aumenta sin modificar la red ($76.1\% \to 78.8\%$), lo que representa el 46 % de la mejora total.

<!--en:a72818cf-->
- **Pasos 2-6. Estructura global y cuello de botella invertido de $7 \times 7$ (+1.8 puntos):** Distribución de bloques por etapa $(3,3,9,3)$, etapa inicial de división en parches de $4 \times 4_{s4}$ y convolución por canal de $7 \times 7$ al principio del cuello de botella invertido con expansión $4\times$ ($80.6\%$).

<!--en:ce2447a8-->
- **Pasos 7-11. Ajustes en las capas (+1.4 puntos):** 1 GELU y 1 LayerNorm por bloque, factor de escala de capa y capas independientes de submuestreo de $2 \times 2_{s2}$ (**$82.0\%$**).

<!--en:70abae3c-->
::: {.slide title="Diseño de la estructura global: receta, distribución de bloques por etapa en proporción 1:1:3:1 y división inicial en parches"}

<!--en:971aa8b6-->
[Pasos 1-3: estructura global]{.kicker}

<!--en:8e16de5b-->
- **Distribución de bloques por etapa $(3,4,6,3) \to (3,3,9,3)$ (+0.6 puntos):** El 50 % de los bloques se concentra en la etapa 3 (resolución de $14 \times 14$).

<!--en:5433ef7d-->
- **Etapa inicial de división en parches (+0.1 puntos en imágenes de $224^2$):** Una convolución de $7 \times 7_{s2}$ con ventanas superpuestas seguida de max pooling da paso a una convolución de $4 \times 4$ con stride 4 y sin solapamiento. Esta operación equivale al embedding de parches de ViT, aunque la cuadrícula resultante tiene una resolución demasiado baja para imágenes de $64 \times 64$.

<!--en:0c3eb298-->
::: {.slide title="Geometría del bloque: convoluciones por canal y de 1×1 para separar espacio y canales como en los Transformers"}

<!--en:c3eba31e-->
[Pasos 4-6: factorización y núcleos de 7×7]{.kicker}

<!--en:90679531-->
- **Convolución por canal al principio del bloque:** Al colocar $\textrm{DWConv}_{7\times 7}$ *antes* de la expansión $c \to 4c$, se filtran $c$ canales en vez de $4c$ ($49c$ frente a $196c$ MAC por píxel).

<!--en:629e58bd-->
- **Núcleo espacial grande con $<6\%$ de las MAC del bloque:** El bloque requiere $49c + 8c^2$ MAC por píxel. Con $c=96$, el filtro espacial de $7 \times 7$ solo representa el **$6.0\%$** del total (el $1.6\%$ con $c=384$).

<!--en:6d4d09ac-->
::: {.slide title="Diseño interno del bloque: por qué mejora la exactitud con menos activaciones y normalizaciones"}

<!--en:c52f312f-->
[Pasos 7-11: simplificación del bloque]{.kicker}

<!--en:7f3fd738-->
Al pasar del cuello de botella de ResNet-50 al diseño de ConvNeXt, la exactitud aumenta en $+1.4$ puntos. Parte de la mejora se consigue al eliminar activaciones y normalizaciones redundantes:

<!--en:92a62e2a-->
- **Una GELU por bloque ($+0.7\%$):** En la ResNet clásica se aplica ReLU después de cada convolución (3 por bloque). Conservar una *sola* GELU entre las dos capas de $1\times 1$, como en el MLP de un Transformer, produce la mayor mejora de exactitud entre los cambios internos del bloque.

<!--en:7b1301e4-->
- **Una LayerNorm por bloque ($+0.2\%$):** Se conserva una sola `LayerNorm` que normaliza los canales de cada píxel justo después de la convolución por canal de $7\times 7$.

<!--en:2901ed94-->
- **Factor de escala de capa $\boldsymbol{\gamma} \in \mathbb{R}^c$ (valor inicial $10^{-6}$):** Multiplica la salida de la rama residual antes de la suma. Así, incluso en una red profunda, cada bloque se aproxima a la función identidad al inicio del entrenamiento.

<!--en:8de6e316-->
::: {.slide title="Capas de submuestreo independientes y arquitectura completa de ConvNeXt-T"}

<!--en:ca6f2a60-->
[Topología de la red troncal completa]{.kicker}

<!--en:c2f554c2-->
ResNet aplica el submuestreo *dentro* del primer bloque residual de cada etapa mediante una convolución con stride 2. En ConvNeXt, las capas de fusión de parches ($\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$) se sitúan *entre* las etapas ($+0.5\%$):

<!--en:92f8dd11-->
- **Cuerpo sin pooling:** Todo el submuestreo se hace con convoluciones sin solapamiento, con stride 4 en la etapa inicial ($4\times 4$) y stride 2 entre etapas ($2\times 2$).

<!--en:07569a9f-->
- **Normalizaciones que estabilizan el entrenamiento:** Añadir `LayerNorm` antes de cada convolución de submuestreo de $2\times 2$ con stride 2, después de la etapa inicial y después del global average pooling evita aumentos bruscos en la escala de las activaciones al fusionar los tokens espaciales.

<!--en:aef0235d-->
- **Exactitud final en ImageNet:** ConvNeXt-T alcanza el **82.0 %** (el 82.1 % tras ajustar la media móvil exponencial, EMA). Supera así el 81.3 % de Swin-T con el mismo número de operaciones de punto flotante y mayor throughput.

<!--en:9525227f-->
::: {.slide title="Implementación del bloque ConvNeXt"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:79705590-->
::: {.slide title="Construcción de la clase ConvNeXt completa"}

<!--en:7fd9e4ea-->
[Implementación de la red troncal]{.kicker}

<!--en:cdf6505c-->
`ConvNeXt` aplica submuestreo entre etapas y aumenta linealmente, de un bloque al siguiente, la probabilidad de omitir la rama residual:

<!--en:979e2f41-->
::: {.slide title="Comprobación de las formas de los tensores y del número de parámetros de ConvNeXt-atto"}

<!--en:bfee07a2-->
[Comprobación básica: 3 376 450 parámetros]{.kicker}

<!--en:48f0018e-->
- **Pirámide compacta de Atto:** Con profundidades de $(2, 2, 6, 2)$ bloques y anchuras de $(40, 80, 160, 320)$ canales por etapa, el modelo suma $3.38\textrm{M}$ parámetros ($1/3$ de los de ResNet-18).

<!--en:cfd6719c-->
::: {.slide title="ModernRecipe: clase de mezcla para usar la misma receta en todo el estudio de ablación"}

<!--en:d4c97741-->
[Protocolo de entrenamiento controlado]{.kicker}

<!--en:442240ba-->
`ModernRecipe` mantiene fijos el optimizador y la regularización en todos los pasos del estudio:

<!--en:52dc538f-->
::: {.slide title="Estudio de ablación controlado en tres pasos en Fashion-MNIST con imágenes de 64×64"}

<!--en:5b3f4289-->
[Pasos de modernización en Fashion-MNIST]{.kicker}

<!--en:526101a8-->
Con `ModernRecipe` fija, se transforma `CompactResNet18` en `ConvNeXt` en tres pasos. Los dos modelos tienen un número comparable de parámetros.

<!--en:7baaece1-->
::: {.slide title="Cuándo las decisiones de diseño tomadas para ImageNet perjudican el rendimiento con imágenes pequeñas"}

<!--en:793b88f8-->
[Resultados del estudio de ablación y efecto de la baja resolución]{.kicker}

<!--en:958965a4-->
- **Empate con el cuerpo de ConvNeXt y LN ($\approx 94.0\%$):** Se iguala la exactitud de `CompactResNet18` al conservar la etapa inicial con solapamiento.

<!--en:b531a4ca-->
- **Limitación de la división en parches ($\approx -2$ puntos):** Con parches de $4 \times 4_{s4}$ sin solapamiento, la etapa inicial reduce demasiado la resolución espacial de las miniaturas de $64 \times 64$.

<!--en:32e76c34-->
::: {.slide title="Fronteras de investigación: preentrenamiento con enmascaramiento y normalización de la respuesta global"}

<!--en:638a8d0c-->
[ConvNeXt V2 y preguntas abiertas]{.kicker}

<!--en:b8c74fb7-->
- **Preentrenamiento con autocodificadores con enmascaramiento (MAE):** Las convoluciones dispersas de subvariedad operan solo en las posiciones visibles y evitan así que los ceros de las regiones enmascaradas afecten a sus vecinas.

<!--en:79e05660-->
- **Normalización de la respuesta global (GRN):** Normaliza la norma L2 de cada canal, $g_c = \|\mathbf{X}_c\|_2$, respecto a la media de esas normas en la capa, $\bar{g}$, para evitar que los canales queden inactivos o colapsen.

<!--en:a17b64a1-->
::: {.slide title="Repaso de conceptos: operaciones de punto flotante del bloque, parámetros y factor de escala de capa"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:fef1ccdc-->
- **1. Reparto de las MAC del bloque ($c=96$):** Por píxel, la convolución por canal de $7 \times 7$ requiere $49c = 4{,}704$ MAC (**solo el 6.0 %** del total) y las dos capas de $1 \times 1$ requieren juntas $8c^2 = 73{,}728$ MAC.

<!--en:28079747-->
- **2. Por qué se coloca la convolución por canal al principio:** Al filtrar $c$ canales en vez de $4c$, el costo se reduce en un factor de $4\times$ ($49c$ frente a $196c$).

<!--en:ec52d9fe-->
- **3. LayerScale frente a DropPath:** LayerScale ($\gamma_0 = 10^{-6}$) aplica un factor multiplicativo determinista que se conserva durante la evaluación. DropPath usa una puerta aleatoria que se desactiva ($b \equiv 1$) durante la evaluación.

<!--en:b818de07-->
::: {.slide title="Resumen: puntos clave de ConvNeXt"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:aca28f12-->
| Aspecto del diseño | ResNet-50 clásica (2015) | ConvNeXt-T modernizada (2022) | Efecto en ImageNet y principio de diseño |

<!--en:fa318c3e-->
| **Receta de entrenamiento** | 90 épocas, SGD con decaimiento escalonado, recortes y volteos | 300 épocas, AdamW, Mixup/CutMix, suavizado de etiquetas y media móvil exponencial (EMA) | **$+2.7\%$** ($76.1\% \to 78.8\%$), cerca de la mitad de la diferencia de exactitud respecto al Transformer de visión Swin-T |

<!--en:c3a556f1-->
| **Distribución de bloques por etapa y etapa inicial** | $(3, 4, 6, 3)$ bloques por etapa, convolución de $7\times 7_{s2}$ y max pooling | $(3, 3, 9, 3)$ bloques por etapa, convolución de $4\times 4_{s4}$ para la división en parches | **$+0.7\%$** en imágenes de $224^2$ de ImageNet (pero la convolución de $4\times 4_{s4}$ reduce la exactitud en $\approx 2\%$ en miniaturas de $64^2$) |

<!--en:7cb7faf6-->
| **Mezcla entre posiciones espaciales y entre canales** | Convolución densa de $3\times 3$ dentro de un cuello de botella con compresión $4\times$ | Convolución por canal de $7\times 7$ al principio de un cuello de botella invertido con expansión $4\times$ | **$+1.1\%$**. Las $49c$ MAC de la convolución por canal representan el $\approx 6\%$ de las $49c + 8c^2$ MAC del bloque cuando $c=96$ |

<!--en:d29f0747-->
| **Activaciones y normalizaciones** | 3 ReLU y 3 normalizaciones por lotes por bloque | **1 GELU** y **1 LayerNorm por píxel** en cada bloque | **$+0.9\%$**. Solo con eliminar 2 no linealidades por bloque se obtiene una mejora de $+0.7\%$ |

<!--en:9cdffe32-->
| **Submuestreo y factor de escala de capa** | Convolución con stride 2 dentro del bloque 1 de cada etapa | Submuestreo independiente entre etapas ($\textrm{LN} + 2\times 2_{s2}$ indica una LN seguida de una convolución), factor de escala de capa con valor inicial $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$** (ConvNeXt-T alcanza el **$82.0\%$** sin atención, frente al $81.3\%$ de Swin-T) |
