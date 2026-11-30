<!--en:166ede32-->
# AlexNet y las representaciones aprendidas de imágenes

<!--en:9aae5d5b-->
En la :numref:`sec_lenet`, LeNet aprendía de extremo a extremo a partir de los píxeles sin procesar. El entrenamiento abarcaba todas las etapas del pipeline, desde los filtros convolucionales hasta el clasificador final. Sin embargo, durante las dos décadas posteriores a los resultados que obtuvo LeCun en 1989, en visión artificial predominó un enfoque que separaba la extracción de características de la clasificación. Los descriptores diseñados a mano, como SIFT :cite:`Lowe.2004`, SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`, HOG :cite:`Dalal.Triggs.2005` y las bolsas de palabras visuales :cite:`Sivic.Zisserman.2003`, transformaban los píxeles en vectores de características fijos. Estos servían de entrada a un clasificador lineal o a uno basado en una función núcleo. Como la pérdida de entrenamiento solo intervenía en la actualización del clasificador y las características permanecían fijas, los avances dependían de la ingeniería de características a cargo de especialistas.

<!--en:40e28344-->
El punto de inflexión llegó con el concurso ImageNet de 2012. Había que distinguir 1000 categorías de objetos y la evaluación se basaba en el *error top-5* (en inglés, top-5 error), la fracción de imágenes de validación cuya etiqueta verdadera queda fuera de las cinco predicciones más probables del modelo. Con *AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` se entrenó una red convolucional de ocho capas de extremo a extremo a partir de los píxeles sin procesar. El ensamble de siete redes de este tipo que participó en el concurso redujo de golpe el error top-5 del 26.2 % (el resultado del mejor pipeline diseñado a mano) al 15.3 %. Una sola red ya alcanzaba un error cercano al 18 %. En cuanto a su arquitectura, AlexNet es una LeNet a mayor escala. Su repentino triunfo apunta a tres factores que coincidieron en 2012. ImageNet aportó un conjunto de datos de un millón de imágenes etiquetadas. Las GPU ya permitían entrenar decenas de millones de pesos en días en vez de meses. Además, las activaciones ReLU, el dropout y el aumento de datos (en inglés, data augmentation) hicieron posible entrenar redes profundas y las hicieron resistentes a la memorización.

<!--en:b4c8f338-->
## Características aprendidas, datos y hardware

<!--en:fd231cf1-->
¿Qué patrones descubrió la retropropagación (en inglés, backpropagation) en ImageNet que los descriptores diseñados a mano pasaban por alto? La :numref:`fig_filters` muestra los 96 núcleos (en inglés, kernel) de $11 \times 11$ que aprendió la primera capa convolucional de AlexNet. Algunos son detectores de bordes y frecuencias espaciales con distintas orientaciones. Otros presentan manchas de colores oponentes. La red aprendió estos patrones solo al minimizar la pérdida de clasificación. Las capas más profundas los combinan para representar texturas, partes de objetos y categorías de objetos.

<!--en:32ac17c4-->
![Los 96 núcleos que aprendió la primera capa convolucional de AlexNet en ImageNet. Reproducción por cortesía de :citet:`Krizhevsky.Sutskever.Hinton.2012`.](../img/filters.png)

<!--en:983bf7f9-->
### Datos y hardware

<!--en:dd27076e-->
Los modelos con 60 millones de parámetros memorizan rápidamente benchmarks pequeños como PASCAL VOC (unas $10^4$ imágenes). La partición de entrenamiento de ImageNet de 2012 :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` aportó 1.2 millones de fotografías etiquetadas de 1000 categorías. AlexNet multiplicó la diversidad efectiva de las muestras mediante el aumento de datos. De las imágenes de $256 \times 256$ se extraían recortes aleatorios de $224 \times 224$. Cada recorte se podía usar con o sin volteo horizontal (hasta $32 \cdot 32 \cdot 2 = 2{,}048$ vistas por fotografía).

<!--en:9cc6347b-->
El hardware hizo posible la otra mitad de este avance. Aplicar un filtro por convolución en cada posición espacial y en cada canal requiere millones de operaciones independientes de multiplicación y suma. Las unidades de procesamiento gráfico (en inglés, graphics processing units, GPU) se diseñaron precisamente para repartir este tipo de trabajo entre cientos de núcleos que operan en paralelo y se conectan a una memoria de gran ancho de banda. Cada una de las dos GPU NVIDIA GTX 580 que se usaron para AlexNet ofrecía unos 1.6 TFLOPS y un ancho de banda de memoria de 192 GB/s, frente a unos 0.2 TFLOPS y 20 GB/s en una CPU de cuatro núcleos de la época. Una pasada hacia adelante de AlexNet con una imagen RGB de $224 \times 224$ requiere unas $10^9$ operaciones de multiplicación y suma. Si contamos el doble de operaciones para la pasada hacia atrás que para la pasada hacia adelante y 2 operaciones de punto flotante (FLOP) por cada operación de multiplicación y suma, 90 épocas con 1.2 millones de imágenes requieren

<!--en:9993a536-->
, lo que equivale a entre cinco y seis días con dos GTX 580 y los kernels CUDA que escribió Krizhevsky ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)), frente a bastante más de un mes con una CPU.

<!--en:d8a63500-->
## La arquitectura de AlexNet

<!--en:be22b458-->
La :numref:`fig_alexnet` compara LeNet (:numref:`sec_lenet`) con la variante de AlexNet que entrenaremos en Fashion-MNIST. Ambas siguen el mismo diseño general. Las etapas convolucionales se apilan y su salida alimenta un cabezal de clasificación denso (en inglés, dense classification head). AlexNet amplía todas las dimensiones y moderniza la función de activación, el pooling y la regularización, tres componentes fundamentales del diseño.

<!--en:e76f9d90-->
![Implementaciones de LeNet (izquierda) según la :numref:`sec_lenet` y de AlexNet (derecha) según esta sección. Ambas clasifican imágenes de un solo canal de Fashion-MNIST en diez clases. La entrada aparece en la parte inferior. AlexNet es más profunda y más ancha, usa activaciones ReLU y max pooling, y regulariza sus capas densas con dropout.](../img/arch-alexnet.svg)

<!--en:38ff34c9-->
### Profundidad, anchura, ReLU y dropout

<!--en:01994f99-->
AlexNet pasa de las cinco capas con parámetros de LeNet a ocho, cinco convolucionales y tres densas (:numref:`fig_alexnet`). Como las entradas de $224 \times 224$ tienen ocho veces la anchura de las miniaturas de $28 \times 28$, la capa 1 usa un núcleo de $11 \times 11$ con stride 4. La capa 2 usa un núcleo de $5 \times 5$ y las capas 3 a 5 usan núcleos de $3 \times 3$. Después de la primera, la segunda y la quinta convolución se aplica max pooling con ventanas superpuestas de $3 \times 3$ y stride 2. El número de canales aumenta de 96 a 384 (frente a 6 y 16 en LeNet), y las dos capas densas ocultas se amplían a 4096 unidades cada una (frente a 120 y 84). Nuestra implementación omite dos particularidades de la versión de 2012. La primera era el reparto de las capas entre dos GPU de 3 GB. La segunda era la normalización de respuesta local, que luego dio paso a la normalización por lotes (en inglés, batch normalization) de la :numref:`sec_batch_norm`.

<!--en:58e3b4f0-->
Tres decisiones de diseño hacen que esta red de mayor tamaño funcione bien. Las dos primeras proceden de la AlexNet original y la tercera es una actualización que incorporamos aquí:

<!--en:1f8fbf30-->
1. **Activaciones ReLU:** Las sigmoides se saturan. Su derivada es $\le 1/4$, de modo que el producto de las derivadas de K sigmoides es como máximo $4^{-K}$. Al sustituir las sigmoides por $\textrm{ReLU}(x) = \max(x, 0)$, la derivada se mantiene en 1 en las unidades activas. Así se alcanza un error de entrenamiento del 25 % en CIFAR-10 en una sexta parte del tiempo que se necesita con $\tanh$ :cite:`Krizhevsky.Sutskever.Hinton.2012`.

<!--en:acd2e8d2-->
2. **Dropout:** Aplicar dropout ($p = 0.5$, :numref:`sec_dropout`) después de cada una de las dos capas densas de 4096 unidades evita que el cabezal de clasificación memorice el conjunto de entrenamiento.

<!--en:8ce5e2f1-->
3. **Inicialización de He:** En la versión original de AlexNet, los pesos se extraían de una distribución gaussiana con una desviación estándar fija de 0.01. Sustituimos ese método por la inicialización que :citet:`He.Zhang.Ren.ea.2015` dedujeron para las redes con ReLU tres años después. Como ReLU convierte en cero aproximadamente la mitad de sus entradas, extraemos los pesos de $\mathcal{N}(0, 2/n_{\textrm{in}})$ (:numref:`subsec_he_init`, con $n_{\textrm{in}} = c_{\textrm{i}} k^2$ para las convoluciones) e inicializamos los sesgos en cero.

<!--en:04ec5e6e-->
`init.MSRAPrelu('in', 0)` extrae los pesos de una distribución normal con varianza $2/n_\textrm{in}$. Esta es la inicialización de He para una ReLU (una PReLU con pendiente 0 en la parte negativa). La red es de tipo `HybridSequential` y `hybridize()` la compila en un único grafo.

<!--en:ef1062f1-->
Las capas de inicialización diferida (en inglés, lazy layers) no tienen pesos hasta que el primer minilote (en inglés, minibatch) determina la forma de esos pesos. Como en LeNet, `Trainer` llama entonces al método `weight_init` del modelo para cada capa.

<!--en:8a38b88f-->
Cada capa recibe su propio inicializador porque, si no se especifica una semilla, un mismo inicializador de Keras devuelve los mismos valores en cada llamada.

<!--en:b97d36cf-->
Las capas de NNX generan sus pesos al azar en el constructor, por lo que cada capa recibe el inicializador.

<!--en:b95a4310-->
Para comprobar que el código reproduce la arquitectura de la :numref:`fig_alexnet`, pasamos una imagen ficticia de un solo canal y de $224 \times 224$ píxeles por `layer_summary` y examinamos la forma de cada tensor de salida.

<!--en:caa71645-->
Cada dimensión coincide con lo que predicen las fórmulas de la :numref:`sec_padding`. La convolución inicial con stride 4 reduce la longitud de cada lado de 224 a $\lfloor (224 - 11)/4 \rfloor + 1 = 54$. Cada capa de max pooling con ventanas superpuestas de $3 \times 3$ y stride 2 reduce esa longitud de $n$ a $\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Como las convoluciones intermedias con relleno (en inglés, padding) conservan las dimensiones espaciales, al aplanar la salida de la última etapa convolucional obtenemos un vector de $256 \times 5 \times 5 = 6400$ elementos para el cabezal de clasificación denso.

<!--en:51e9e5ff-->
### Parámetros y operaciones de multiplicación y suma

<!--en:5cfc6b21-->
Una vez comprobadas las formas de las salidas de las capas, podemos contar los parámetros y calcular el costo aritmético como hicimos con LeNet (:numref:`sec_lenet`). Una capa convolucional reutiliza cada uno de sus $c_\textrm{i} c_\textrm{o} k^2$ pesos en todas las posiciones espaciales de la salida, mientras que una capa totalmente conectada multiplica cada peso una sola vez por ejemplo. La :numref:`tab_alexnet_cost` resume los resultados para nuestra versión de AlexNet, con un canal de entrada y diez clases.

<!--en:565b1a22-->
:Parámetros de cada capa de AlexNet y operaciones de multiplicación y suma que ejecuta por imagen, con una entrada de $224 \times 224$ píxeles de un solo canal y diez clases de salida. Las capas de pooling, de activación y de dropout no tienen parámetros.

<!--en:ca5784dc-->
| capa | salida | parámetros | operaciones de multiplicación y suma |

<!--en:26751744-->
| convolución de $11\times11$, de 1 a 96 canales, stride 4 | 96@54×54 | $11{,}712$ | $33.9$M |

<!--en:be50f70f-->
| convolución de $5\times5$, de 96 a 256 canales | 256@26×26 | $614{,}656$ | $415.3$M |

<!--en:d3af0869-->
| convolución de $3\times3$, de 256 a 384 canales | 384@12×12 | $885{,}120$ | $127.4$M |

<!--en:011e42b9-->
| convolución de $3\times3$, de 384 a 384 canales | 384@12×12 | $1{,}327{,}488$ | $191.1$M |

<!--en:265c9f4b-->
| convolución de $3\times3$, de 384 a 256 canales | 256@12×12 | $884{,}992$ | $127.4$M |

<!--en:73625dfb-->
| capa totalmente conectada, de 6400 a 4096 unidades | 4096 | $26{,}218{,}496$ | $26.2$M |

<!--en:9ee71496-->
| capa totalmente conectada, de 4096 a 4096 unidades | 4096 | $16{,}781{,}312$ | $16.8$M |

<!--en:6b2a11c6-->
| capa totalmente conectada, de 4096 a 10 unidades | 10 | $40{,}970$ | $0.04$M |

<!--en:651e3113-->
| total | | $46{,}764{,}746$ | $938.1$M |

<!--en:942fa9c7-->
Los parámetros y el cálculo se reparten entre las capas de forma aún más desigual que en LeNet. Las cinco capas convolucionales contienen solo el 8 % de los 47 millones de parámetros de AlexNet, pero ejecutan el 95 % de las operaciones de multiplicación y suma. Las tres capas totalmente conectadas concentran el 92 % de los parámetros (unos 170 MB en punto flotante de 32 bits) y ejecutan solo el 5 % de las operaciones aritméticas. LeNet tiene 61 706 parámetros y ejecuta 416 520 operaciones de multiplicación y suma por imagen. Respecto a LeNet, AlexNet multiplica el número de parámetros por un factor de aproximadamente $760\times$ y el número de operaciones por imagen por un factor de $2{,}250\times$. En ImageNet (3 canales RGB y 1000 clases), el modelo completo alcanza unos 60 millones de parámetros, que siguen concentrados en su gran mayoría en las mismas capas densas.

<!--en:f22fafe5-->
## Entrenamiento en Fashion-MNIST

<!--en:b739f70b-->
Entrenar AlexNet en ImageNet lleva horas en una GPU moderna. Se necesita un conjunto de datos de unos 150 GB y una canalización de entrada (en inglés, input pipeline) lo bastante rápida para suministrar datos a la GPU sin interrupciones. Para poder experimentar de forma interactiva, entrenamos la red en Fashion-MNIST. Las imágenes originales de Fashion-MNIST, de $28 \times 28$ píxeles, son demasiado pequeñas para pasar por una primera capa con un núcleo de $11 \times 11$ y stride 4 y luego por tres etapas de pooling. Por eso aumentamos su resolución a $224 \times 224$ mediante el argumento `resize` de `d2l.FashionMNIST`. Este sobremuestreo (en inglés, upsampling) multiplica por 64 el número de píxeles y aumenta el costo de cálculo sin aportar información visual. Aquí aceptamos ese costo adicional únicamente para poder ejecutar la arquitectura de AlexNet sin modificarla.

<!--en:1e998ac0-->
Entrenamos la red con SGD con minilotes durante 10 épocas (un tercio de las 30 de LeNet). El tamaño del lote es de 128 ejemplos. Gracias a las activaciones ReLU, los gradientes se propagan sin la atenuación propia de las sigmoides. Así podemos entrenar la red de forma estable con una tasa de aprendizaje mucho menor que la que usamos para LeNet (2.0).

<!--en:be465fee-->
### Programación de la tasa de aprendizaje

<!--en:9a3afc3c-->
Una tasa de aprendizaje fija rara vez es óptima tanto al principio como al final del entrenamiento. Al principio, cuando los pesos son aleatorios, un paso demasiado grande puede desestabilizar la optimización. Hacia el final, un paso grande hace que los parámetros sigan oscilando alrededor de un mínimo sin llegar a estabilizarse en él. Los autores de AlexNet reducían la tasa de aprendizaje a mano. La dividían por 10 cada vez que el error de validación se estancaba. Aquí adoptamos una programación de la tasa de aprendizaje (en inglés, learning rate schedule) que ajusta la tasa de forma gradual y automática. Esta programación se ha convertido en una práctica habitual. Usaremos la misma en el resto del capítulo para comparar todos los modelos en condiciones equivalentes. Un *calentamiento* lineal (en inglés, warmup) eleva la tasa de aprendizaje de 0 a su valor máximo $\eta_0$ durante los primeros $t_\textrm{w}$ pasos. Después, la tasa sigue un decaimiento cosenoidal de medio período hasta volver a 0 en el último paso $T$:

<!--en:b960d7fa-->
En $t = t_\textrm{w}$, el coseno vale 1 y la tasa de aprendizaje alcanza su valor máximo, $\eta_t = \eta_0$. A mitad del decaimiento, la tasa baja a $\eta_0/2$ y en $t = T$ llega a 0. Gracias al calentamiento gradual, podemos alcanzar una tasa mayor de la que admitiría el entrenamiento en el paso 1. Aquí entrenamos AlexNet con una tasa de aprendizaje máxima de $\eta_0 = 0.03$. Para cada arquitectura de la :numref:`sec_blocks` también elegimos el mayor valor de esa tasa que permite entrenarla de forma estable. En el código siguiente, `cosine_warmup` calcula el factor por el que se multiplica la tasa máxima en el paso $t$. Guardamos la función en `d2l` para reutilizarla a lo largo del capítulo. En la :numref:`sec_scheduler` estudiaremos de forma sistemática la programación de la tasa de aprendizaje. La :numref:`fig_cosine_warmup` muestra cómo varía la tasa a lo largo del entrenamiento.

<!--en:a3913f2f-->
![Programación de la tasa de aprendizaje que se usa en todo el capítulo. Un calentamiento lineal eleva la tasa de 0 a su valor máximo $\eta_0$ durante los primeros $t_\textrm{w}$ pasos, que aquí representan la décima parte del entrenamiento. El decaimiento cosenoidal de medio período de la :eqref:`eq_cosine_warmup` reduce la tasa hasta llegar a 0 en el último paso $T$. A mitad del decaimiento, la tasa vale $\eta_0/2$.](../img/arch-cosine-warmup.svg)

<!--en:5a96159f-->
`AlexNet` actualiza la tasa de aprendizaje según esta programación después de cada minilote. El argumento `num_steps` especifica el número total de pasos $T$ del entrenamiento. El calentamiento abarca la primera décima parte del entrenamiento (una época de las diez).

<!--en:6f605338-->
### Comparación con LeNet

<!--en:672d7973-->
Antes de ejecutar el bucle de entrenamiento, conviene pensar qué resultados cabe esperar. Fashion-MNIST carece tanto del volumen de datos como de la complejidad visual necesarios para aprovechar los 47 millones de parámetros de AlexNet. Por eso, solo cabe esperar una mejora modesta de la exactitud respecto a LeNet. Lo que buscamos aquí es verificar la implementación, examinar cómo se reparte el costo de cálculo y averiguar qué aprende la primera capa. Para ello, antes de iniciar el entrenamiento guardamos una copia de los 96 núcleos de la primera capa. Así podremos medir con exactitud cómo los modifica la optimización.

<!--en:62f70a0f-->
Una vez guardados los núcleos iniciales de $11 \times 11$ en `K0`, ajustamos `AlexNet` durante 10 épocas con el conjunto de datos `data`, que contiene las imágenes ampliadas de Fashion-MNIST.

<!--en:ec13376c-->
Tras 10 épocas, AlexNet alcanza una exactitud de validación de aproximadamente el 91 %, con una pérdida de entrenamiento cercana a 0.22 y una pérdida de validación cercana a 0.25. Durante las últimas épocas, la programación cosenoidal reduce la tasa de aprendizaje hasta acercarla a cero. Por eso, al final la exactitud fluctúa menos de un punto porcentual y la última época resume bien el resultado del entrenamiento. LeNet alcanza aproximadamente entre el 88 % y el 90 % tras 30 épocas. AlexNet la supera en uno o dos puntos porcentuales con un tercio de las épocas, a costa de multiplicar por $2{,}250\times$ el número de operaciones aritméticas por imagen. Incluso esa modesta mejora se debe tanto a las activaciones ReLU, la inicialización de He y la programación de la tasa de aprendizaje como a la mayor capacidad de AlexNet.

<!--en:041edcb8-->
### Lo que aprende la primera capa

<!--en:438c0f44-->
Los núcleos de $5 \times 5$ de LeNet eran demasiado pequeños para distinguir en ellos patrones a simple vista (:numref:`sec_lenet`). En cambio, los 96 núcleos de $11 \times 11$ de AlexNet son lo bastante grandes para interpretarlos como pequeñas imágenes, como vimos en la :numref:`fig_filters` para ImageNet. Para ver qué aprendió el modelo en Fashion-MNIST, restamos los pesos aleatorios iniciales `K0` a los pesos de la primera capa tras el entrenamiento. Representamos las diferencias de cada núcleo con su propia escala de grises.

<!--en:54055dc7-->
En diez épocas, el cambio absoluto medio de los pesos de la primera capa equivale a cerca del 4 % de su magnitud inicial media. Por eso, si representáramos directamente los núcleos entrenados, seguiríamos viendo sobre todo el ruido aleatorio inicial. Sin embargo, al representar las *actualizaciones de los pesos*, distinguimos gradientes suaves de brillo y franjas anchas con distintas orientaciones. Son el equivalente, en bajas frecuencias, de los filtros que detectan bordes nítidos en ImageNet (:numref:`fig_filters`). Los datos de entrada explican la ausencia tanto de bordes finos de alta frecuencia como de manchas de color. Las imágenes están en escala de grises y, tras el sobremuestreo por un factor de ocho en cada eje, carecen de detalles reales de menos de unos ocho píxeles. A esa escala, un núcleo de $11 \times 11$ percibe un gradiente suave. En suma, la primera capa se adapta fielmente a las propiedades estadísticas espaciales del conjunto de datos.

<!--en:22605a92-->
Por último, como vimos en la :numref:`tab_alexnet_cost`, el cabezal totalmente conectado de AlexNet concentra el 92 % de los parámetros. Este enorme cabezal ejecuta pocas operaciones aritméticas, pero necesita una tasa de dropout alta para limitar la memorización. En la siguiente sección estudiaremos cómo construir arquitecturas profundas de forma sistemática a partir de bloques reutilizables y si realmente hace falta un cabezal denso tan grande.

<!--en:30ac03ff-->
## Resumen

<!--en:661ef86f-->
En 2012, las representaciones visuales aprendidas de extremo a extremo superaron a los pipelines de extracción de características diseñados a mano. Confluyeron tres factores: grandes conjuntos de datos etiquetados como ImageNet, GPU con un paralelismo masivo capaces de entrenar decenas de millones de parámetros en días y técnicas modernas de entrenamiento (activaciones ReLU, dropout y aumento de datos). Con estas herramientas, los autores de AlexNet ampliaron el diseño básico de LeNet. La versión de AlexNet que presentaron a la competición de ImageNet redujo el error top-5 del 26.2 % al 15.3 %. El recuento por capa muestra un reparto muy desigual: el tronco convolucional ejecuta el 95 % de las operaciones aritméticas y el cabezal denso concentra el 92 % de los parámetros. En Fashion-MNIST, donde no se aprovecha toda esa capacidad, AlexNet supera a LeNet en uno o dos puntos porcentuales de exactitud con solo un tercio de las épocas. A cambio, el costo aritmético por imagen es aproximadamente $2{,}250\times$ el de LeNet.

<!--en:2294243a-->
## Ejercicios

<!--en:4665b383-->
1. **Consumo de memoria y costo de cálculo.** Amplíe la :numref:`tab_alexnet_cost` para incluir la memoria que necesita `AlexNet` en punto flotante de 32 bits.
    1. Calcule, capa por capa, cuántas activaciones se almacenan en la pasada hacia adelante de una imagen de $224 \times 224$. Cuente los elementos de salida de cada capa convolucional, de pooling y totalmente conectada. ¿En qué capas se concentra la memoria de activaciones? ¿En cuáles se concentra la memoria de parámetros?
    1. Durante el entrenamiento deben caber en memoria los parámetros, sus gradientes y las activaciones almacenadas para un minilote completo. ¿A partir de qué tamaño del lote supera la memoria de activaciones a la que ocupan en conjunto los parámetros y sus gradientes?
    1. Repita el cálculo del número de parámetros de la :numref:`tab_alexnet_cost` para la versión de ImageNet (3 canales de entrada, 1000 clases y entradas de $227 \times 227$, de modo que la salida de la última etapa convolucional sea de $6 \times 6$ en lugar de $5 \times 5$). Compare el total con los 60 millones de parámetros que indican :citet:`Krizhevsky.Sutskever.Hinton.2012`.
   :exlabel:`ex_alexnet-memory-compute-ledger`

<!--en:41667d5b-->
1. **Campos receptivos de las primeras capas.** Si se apilan capas con tamaños de núcleo $k_i$ y strides $s_i$, cada unidad de la última capa tiene un campo receptivo de lado $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$ (:numref:`sec_padding`). Calcule el campo receptivo de una unidad a la salida de cada una de las cinco capas convolucionales de `AlexNet`. Incluya en el cálculo cada capa de max pooling con su propio tamaño de núcleo y su stride. Para una entrada de $224 \times 224$, ¿qué fracción de la longitud de un lado abarca cada campo receptivo? ¿Hay alguna capa convolucional en la que una unidad vea la imagen entera?

<!--en:9479cb04-->
1. **Intensidad aritmética.** ● La *intensidad aritmética* de una capa es el número de operaciones de multiplicación y suma que ejecuta por cada byte de parámetros que lee de la memoria. Use los datos de la :numref:`tab_alexnet_cost`.
    1. Calcule la intensidad aritmética de cada capa de `AlexNet` para un lote de 1 imagen y para un lote de 128 imágenes. Suponga que cada parámetro se lee una sola vez por lote.
    1. Considere un acelerador que ejecuta 10 operaciones de multiplicación y suma en el tiempo que tarda en leer un byte de la memoria. En cada capa, el tiempo de ejecución es el máximo entre el tiempo de cálculo y el de lectura de los parámetros. Para la inferencia con una sola imagen ($B = 1$), ¿qué mejora reduce más el tiempo de ejecución: duplicar el throughput de cálculo o duplicar el ancho de banda de memoria? ¿Cuál de las dos mejoras acelera más el entrenamiento con $B = 128$?

<!--en:2593248d-->
1. [code] **Tamaño del lote, throughput y memoria.** ● Entrene `AlexNet` como en esta sección y varíe solo el tamaño del lote.
    1. A partir de los resultados del ejercicio :exref:`ex_alexnet-memory-compute-ledger`, prediga cuántas imágenes por lote podrá usar como máximo durante el entrenamiento dada la memoria disponible en su GPU.
    1. Empiece con un lote de 32 imágenes y duplique el tamaño del lote en cada prueba. Determine el mayor tamaño con el que pueda entrenar el modelo sin agotar la memoria. Si el resultado difiere de su predicción, explique la causa principal de la diferencia.
    1. Mida el throughput de entrenamiento (imágenes por segundo) con al menos cuatro tamaños de lote hasta llegar a ese límite. ¿A partir de qué tamaño del lote deja de aumentar el throughput? ¿Por qué?

<!--en:96178d0b-->
[Discusiones](https://d2l.discourse.group/t/75)

<!--en:e8b31413-->
[Discusiones](https://d2l.discourse.group/t/76)

<!--en:85e75fe7-->
[Discusiones](https://d2l.discourse.group/t/276)

<!--en:5de5d3ba-->
[Discusiones](https://d2l.discourse.group/t/18001)

<!--en:84c209f6-->
AlexNet y las representaciones aprendidas de imágenes<br>**características aprendidas de extremo a extremo · datos y GPU · ReLU y dropout · recuento de parámetros y operaciones · calentamiento lineal y decaimiento cosenoidal de medio período**

<!--en:2c07535b-->
::: {.slide title="Estancamiento de los pipelines de visión diseñados a mano en ImageNet"}

<!--en:00b15d4f-->
[Motivación y cuello de botella histórico]{.kicker}

<!--en:0b37144d-->
- **Descriptores fijos (de la década de 1990 a 2011):** Con SIFT/HOG y una SVM, solo se actualizaba el clasificador lineal. Las características permanecían fijas y el mejor resultado en ImageNet se estancó en un **26.2 % de error top-5**.

<!--en:f5026552-->
- **El avance de AlexNet en 2012:** Se entrenaron 8 capas de extremo a extremo a partir de los píxeles de 1.2 millones de imágenes. Con un ensamble de siete redes, el error top-5 bajó al **15.3 %** (con una sola red, $\approx 18\%$).

<!--en:fc35e159-->
- **Tres factores decisivos:** Un conjunto de un millón de imágenes, el paralelismo de las GPU y la optimización con la activación ReLU, que no se satura

<!--en:80dfeb4e-->
::: {.slide title="Descubrimiento de bordes orientados y manchas de color mediante retropropagación"}

<!--en:3d101cf0-->
[Representaciones aprendidas]{.kicker}

<!--en:8e157bb0-->
Basta con minimizar la pérdida de entropía cruzada para que las primeras capas convolucionales aprendan filtros espaciales que se asemejan a los de la visión biológica y a las ondículas clásicas:

<!--en:c0d75130-->
- **Filtros de la primera capa ($11\times 11$):** Los 96 núcleos aprendidos se agrupan de forma natural en detectores orientados de bordes y frecuencias, similares a los filtros de Gabor, y manchas de colores oponentes.

<!--en:a0d26948-->
- **Composición jerárquica:** Las capas más profundas combinan estos patrones locales para formar texturas (capa 2), partes de objetos (capas 3-4) y plantillas de categorías completas (capa 5).

<!--en:8a5db882-->
- **Características adaptadas a la tarea:** A diferencia de lo que ocurre con SIFT, cada peso de los filtros se ajusta junto con el clasificador para aprender las fronteras entre las clases del conjunto de datos.

<!--en:45db8300-->
::: {.slide title="Catalizador 1: escala de ImageNet y aumento de datos durante el entrenamiento"}

<!--en:cefd1cad-->
[Datos frente a capacidad]{.kicker}

<!--en:6dbc0cb9-->
- **Escala de ILSVRC-2012:** $1.2 \times 10^6$ imágenes de entrenamiento distribuidas en $1{,}000$ categorías ($\sim 1{,}200$ por clase)

<!--en:adbb222c-->
- **Aumento geométrico de datos:** Se extraen recortes aleatorios de $224 \times 224$ de imágenes de $256 \times 256$. Con las dos orientaciones posibles de cada recorte (con o sin volteo horizontal), se obtienen $32^2 \times 2 = 2{,}048$ vistas por imagen.

<!--en:45dadd71-->
- **Perturbación fotométrica mediante PCA:** Se varían las intensidades RGB en las direcciones de los vectores propios de la matriz de covarianza de los datos para lograr invariancia ante cambios de iluminación.

<!--en:dad0ddf7-->
::: {.slide title="Catalizador 2: throughput de las GPU y presupuesto de operaciones aritméticas"}

<!--en:ebc9fa4f-->
[Aumento de la capacidad del hardware]{.kicker}

<!--en:54722b4a-->
- **Costo por imagen:** Una pasada hacia adelante con una imagen de $224 \times 224$ requiere $\approx 10^9$ operaciones de multiplicación y acumulación (MAC), equivalentes a $2 \times 10^9$ operaciones de punto flotante.

<!--en:17fc5dc9-->
- **Costo de 90 épocas de entrenamiento:** Las dos pasadas juntas cuestan $3\times$ lo que cuesta la pasada hacia adelante. Para $1.2\textrm{M}$ imágenes por época, el total es de $\approx 6.5 \times 10^{17}$ operaciones de punto flotante.

<!--en:280a848f-->
- **CPU frente a GPU:** Con dos GPU GTX 580 ($1.6\textrm{ TFLOPS}$ y $192\textrm{ GB/s}$ cada una), el entrenamiento pasó de bastante más de un mes en una CPU ($\approx 38$ días a máximo rendimiento) a **5-6 días**.

<!--en:120aaa9f-->
::: {.slide title="Comparación entre LeNet y AlexNet"}

<!--en:d3f1407c-->
[Arquitectura general]{.kicker}

<!--en:5b2044e8-->
AlexNet conserva el diseño general de LeNet. Un tronco convolucional extrae las características que recibe el cabezal de clasificación totalmente conectado. AlexNet aumenta la profundidad, la anchura y la resolución de entrada:

<!--en:0e31cc44-->
- **Submuestreo inicial intenso:** Las entradas de $224\times 224$ contienen $64\times$ el número de píxeles de las miniaturas de $28\times 28$. Por eso, la capa 1 usa un núcleo de $11\times 11$ con stride 4. A continuación se aplica max pooling con ventanas de $3\times 3$ y stride 2.

<!--en:c467659f-->
- **Cuerpo de tres convoluciones:** Tras una convolución de $5\times 5$ y una segunda capa de max pooling, se aplican tres convoluciones consecutivas de $3\times 3$ con relleno (384 $\to$ 384 $\to$ 256 canales). El cuerpo termina con una capa de max pooling.

<!--en:0bede016-->
- **Cabezal de clasificación ancho:** El tensor de características de $256\times 5\times 5$ se aplana. El vector resultante pasa por dos capas densas de 4096 unidades cada una con dropout ($p=0.5$).

<!--en:c661283a-->
::: {.slide title="Comparación de las arquitecturas de LeNet y AlexNet"}

<!--en:5ee09b97-->
[Mejoras estructurales]{.kicker}

<!--en:3c73d9cc-->
- **Aumento de escala:** El número de píxeles de entrada se multiplica por $64\times$ ($28^2 \to 224^2$), el número de parámetros por $760\times$ ($61.7\textrm{K} \to 46.8\textrm{M}$) y el número de MAC por $2{,}250\times$ ($0.42\textrm{M} \to 938\textrm{M}$).

<!--en:1d9e1095-->
- **Operaciones básicas actualizadas:** MaxPool con ventanas superpuestas de $3 \times 3$ y stride 2 sustituye a AvgPool. **ReLU**, que no se satura en la región activa, sustituye a Sigmoid. **Dropout ($p=0.5$)** regulariza las dos capas densas de 4096 unidades cada una.

<!--en:ea73def2-->
::: {.slide title="Catalizador 3: ReLU y dropout con inicialización de He"}

<!--en:b93e3b0f-->
[Optimización y regularización]{.kicker}

<!--en:948d8324-->
- **1. ReLU sin saturación:** La pendiente $\textrm{ReLU}'(x) = 1$ para $x>0$ evita la atenuación del gradiente por el factor $4^{-K}$ de las sigmoides. En CIFAR-10, con ReLU se alcanza el mismo error de entrenamiento $6\times$ más rápido que con la tangente hiperbólica.

<!--en:0fd172b3-->
- **2. Ajuste de la varianza de He (2015, actualización de esta sección):** La inicialización $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ compensa el efecto de ReLU, que pone a cero la mitad de las activaciones. La AlexNet original usaba $\mathcal{N}(0, 0.01^2)$.

<!--en:36bbc3db-->
- **3. Dropout ($p=0.5$):** Durante el entrenamiento, pone a cero en promedio la mitad de las 4096 activaciones de cada capa densa y multiplica las restantes por $2\times$.

<!--en:c799eb72-->
::: {.slide title="Implementación de AlexNet en código"}

<!--en:c79b0487-->
[Definición del modelo]{.kicker}

<!--en:8257720e-->
Cinco capas convolucionales, tres capas de max pooling con ventanas superpuestas y dos capas densas con regularización por dropout:

<!--en:b276ceb6-->
::: {.slide title="Evolución de las dimensiones espaciales en el codificador" layout="tall-output"}

<!--en:517b8f22-->
[Verificación de las formas]{.kicker}

<!--en:3194ce35-->
Al pasar un tensor de prueba de forma $(1, 1, 224, 224)$ por `layer_summary`, se comprueba cómo se reducen las dimensiones espaciales y aumenta el número de canales.

<!--en:4eeeaf0d-->
- **Etapa inicial con stride 4:** La longitud de cada lado se reduce según $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$ y la salida tiene forma $96 \times 54 \times 54$.

<!--en:702e7ebe-->
- **Pooling con ventanas superpuestas de $3\times 3$ y stride 2:** Cada capa reduce la longitud del lado según $n \to \lfloor(n - 3)/2\rfloor + 1$. La resolución disminuye en tres etapas ($54$ $\to$ $26$ $\to$ $12$ $\to$ $5$).

<!--en:b287cb7b-->
- **Convoluciones con relleno:** El relleno $p = (k-1)/2$ ($p=2$ para núcleos de $5\times 5$, $p=1$ para núcleos de $3\times 3$) conserva las dimensiones espaciales entre las capas de pooling.

<!--en:b5797e25-->
- **Aplanamiento:** El mapa final de $256 \times 5 \times 5$ se aplana en un vector de $6{,}400$ características por imagen.

<!--en:ed660c11-->
::: {.slide title="Recuento de parámetros y operaciones por capa"}

<!--en:e859c495-->
[Recuento de recursos]{.kicker}

<!--en:cc83ab10-->
Una capa convolucional reutiliza cada uno de sus $c_{\textrm{i}} c_{\textrm{o}} k^2$ pesos en cada uno de los $h_{\textrm{o}} w_{\textrm{o}}$ píxeles de salida. En cambio, una capa densa usa cada peso una sola vez por imagen.

<!--en:fab4af05-->
| Capa | Forma de la salida | Parámetros ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Operaciones de multiplicación y suma ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |

<!--en:5b763994-->
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |

<!--en:09037f70-->
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |

<!--en:2d348c4f-->
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |

<!--en:6fa3c807-->
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |

<!--en:dd023610-->
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |

<!--en:09fc5a21-->
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |

<!--en:5c071ebf-->
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |

<!--en:be16500f-->
| **Total** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |

<!--en:8a603cad-->
::: {.slide title="El reparto desigual de los parámetros y del cálculo"}

<!--en:2fc3255e-->
[Cuello de botella del sistema]{.kicker}

<!--en:f7aeca79-->
- **Convoluciones (8 % de los parámetros, 95.4 % de las MAC):** Las cinco capas convolucionales contienen $3.72\textrm{M}$ pesos ($15\textrm{ MB}$) y ejecutan $895.1\textrm{M}$ MAC.

<!--en:bc6d642b-->
- **Cabezal denso (92 % de los parámetros, 4.6 % de las MAC):** Contiene $43.04\textrm{M}$ pesos ($172\textrm{ MB}$) y ejecuta solo $43.0\textrm{M}$ MAC. Con $0.25$ MAC por byte para $B=1$, el ancho de banda de memoria limita mucho el rendimiento.

<!--en:b6a88d6e-->
::: {.slide title="Programación cosenoidal de la tasa de aprendizaje con calentamiento lineal"}

<!--en:28b05c62-->
[Programación de la optimización]{.kicker}

<!--en:035dd722-->
- **Calentamiento ($t < t_\textrm{w}$):** La tasa aumenta de forma lineal ($0 \to \eta_0$) durante $T/10$ pasos.

<!--en:5c26eb66-->
- **Decaimiento cosenoidal de medio período:** La tasa disminuye suavemente ($\eta_t \to 0$) hasta llegar a cero en el paso $T$.

<!--en:bc018297-->
::: {.slide title="Actualización de la tasa de aprendizaje tras cada minilote"}

<!--en:455c6b5d-->
[Configuración del optimizador]{.kicker}

<!--en:a874b7e2-->
La tasa de aprendizaje $\eta_t$ se actualiza tras cada minilote ($T = 10 \times 469 = 4{,}690$ pasos en 10 épocas con un tamaño del lote de 128). Su valor máximo es $\eta_0 = 0.03$.

<!--en:6587f722-->
ReLU evita que el gradiente se atenúe por el factor $4^{-K}$ característico de las sigmoides de LeNet. Así, AlexNet se entrena de forma estable con una tasa de aprendizaje máxima de $\eta_0 = 0.03$, sin necesitar la tasa mucho mayor de LeNet ($\eta = 2.0$).

<!--en:b49371ea-->
::: {.slide title="Entrenamiento de AlexNet con imágenes sobremuestreadas de Fashion-MNIST"}

<!--en:3078e51d-->
[Resultados experimentales]{.kicker}

<!--en:ff419ecc-->
Las imágenes de Fashion-MNIST se amplían de $28\times 28$ a $224\times 224$ mediante sobremuestreo para que puedan pasar por la etapa inicial con stride 4 y las tres etapas de pooling. A continuación se entrena AlexNet durante 10 épocas.

<!--en:dd76aa9c-->
- **Convergencia más rápida que la de LeNet:** AlexNet alcanza una exactitud de validación de $\approx 91\%$ en 10 épocas (un tercio de las 30 épocas de LeNet), con una pérdida de entrenamiento de $\approx 0.22$ y una pérdida de validación de $\approx 0.25$.

<!--en:567ddc7c-->
- **Sobremuestreo para evaluar la arquitectura:** El sobremuestreo multiplica por $64\times$ el número de píxeles sin añadir información visual. El costo aritmético por imagen de AlexNet supera al de LeNet por un factor de $2{,}250\times$. En este conjunto de datos sencillo de 10 clases, la ventaja de 1-2 puntos porcentuales de exactitud se debe tanto a ReLU, a la inicialización de He y al decaimiento cosenoidal como a la mayor capacidad del modelo.

<!--en:e398de76-->
::: {.slide title="Lo que aprendió la primera capa en Fashion-MNIST"}

<!--en:947e1e93-->
[Análisis de las actualizaciones de los pesos]{.kicker}

<!--en:868db9c2-->
Al restar los pesos aleatorios iniciales `K0` de los filtros de $11\times 11$ de la primera capa tras el entrenamiento, se observa cómo la representación se adapta a las propiedades estadísticas del conjunto de datos.

<!--en:365da7d2-->
- **Pequeño cambio relativo:** Tras diez épocas, el cambio absoluto medio de los pesos de la primera capa equivale a $\approx 4\%$ de su magnitud media inicial con la inicialización normal de He. Por eso, al representar directamente los pesos entrenados, aún predomina el ruido.

<!--en:b4de2b17-->
- **Actualizaciones estructuradas de baja frecuencia:** Las diferencias $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ forman rampas suaves de brillo y barras anchas con distintas orientaciones.

<!--en:3b501b73-->
- **Resolución acorde con los datos:** Al ampliar por un factor de $8\times$ cada lado de las imágenes de $28\times 28$ en escala de grises, no aparecen detalles reales de menos de 8 píxeles. Por eso, los filtros de $11\times 11$ aprenden a detectar gradientes suaves en lugar de los bordes nítidos de ImageNet.

<!--en:cd77233b-->
::: {.slide title="Repaso de conceptos: campos receptivos y consumo de memoria"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:3aa51f18-->
Resolver estas dos cuestiones de sistemas y arquitectura.

<!--en:f2645529-->
1. **Intensidad aritmética de las primeras capas:** Conv1 tiene $11{,}712$ parámetros de tipo float32 ($46.8\text{ KB}$) y ejecuta $33.9\text{M}$ operaciones de multiplicación y suma por imagen. Dense1 tiene $26.22\text{M}$ parámetros de tipo float32 ($104.9\text{ MB}$) y ejecuta $26.22\text{M}$ operaciones de multiplicación y suma. Con un tamaño del lote $B=1$, ¿cuántas operaciones de multiplicación y suma ejecuta cada capa por byte de pesos leído y cuál es la razón entre los dos valores?

<!--en:544642c2-->
2. **Cálculo de las dimensiones espaciales de salida:** Conv1 recibe una imagen RGB de $227\times 227$, como en la versión completa de AlexNet para ImageNet. Si la capa usa un núcleo de $11\times 11$, stride 4 y relleno 0, ¿qué dimensiones tiene la cuadrícula que entra en la primera capa de max pooling? ¿Qué tamaño tiene el vector que se obtiene al aplanar la salida de la tercera capa de max pooling?

<!--en:557b98b6-->
**Respuestas:**

<!--en:7a13a8ed-->
1. **Conv1:** $33.9\text{M} / 46.8\text{ KB} \approx 724$ MAC por byte (rendimiento muy limitado por cómputo). **Dense1:** $26.22\text{M} / 104.9\text{ MB} = 0.25$ MAC por byte (intensidad aritmética casi $2{,}900\times$ menor y rendimiento muy limitado por el ancho de banda de memoria).

<!--en:e0f3aa8d-->
2. Conv1 reduce la longitud de cada lado según $227 \to \lfloor(227 - 11)/4\rfloor + 1 = 55$. Las capas de max pooling de $3\times 3$ con stride 2 reducen el lado en tres etapas ($55$ $\to$ $27$ $\to$ $13$ $\to$ $6$). Al aplanar el mapa de características final de $256\times 6\times 6$, se obtienen $9{,}216$ unidades, por lo que Dense1 tiene $9216 \times 4096 = 37.7\text{M}$ pesos.

<!--en:7f134bd0-->
::: {.slide title="Resumen: puntos clave de AlexNet"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:93d75aff-->
| Concepto o componente | Forma matemática o estructura | Función e implicaciones para el sistema |

<!--en:b561cecf-->
| **Aprendizaje de representaciones de extremo a extremo** | La retropropagación actualiza las capas de Conv1 a Conv5 junto con las de Dense1 a Dense3 | La versión de AlexNet presentada a la competición sustituyó SIFT/HOG por características aprendidas y redujo el error top-5 en ImageNet del 26.2 % al 15.3 % |

<!--en:bbacd6a5-->
| **ReLU con inicialización de He (2015)** | $\max(x, 0)$ con $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | La derivada vale $1$ en las unidades activas y evita que el gradiente se atenúe por el factor $4^{-K}$ de las sigmoides |

<!--en:56d23347-->
| **Max pooling con ventanas superpuestas** | Ventana de $3\times 3$ con stride $2$, de modo que $n \mapsto \lfloor(n-3)/2\rfloor + 1$ | En la secuencia $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$, la primera reducción corresponde a la convolución inicial y las tres siguientes al max pooling, que conserva la activación máxima de cada ventana |

<!--en:e1879c70-->
| **Distribución del cálculo y de los parámetros** | Convoluciones con 3.7 millones de parámetros (8 %) y 895 millones de MAC (95 %)<br>Cabezal denso con 43.0 millones de parámetros (92 %) y 43 millones de MAC (5 %) | Las convoluciones reutilizan los pesos en distintas posiciones espaciales. El cabezal denso ocupa mucha memoria y requiere dropout con una tasa de $0.5$ |

<!--en:a6c4c949-->
| **Programación con calentamiento lineal y decaimiento cosenoidal** | Aumento lineal hasta $\eta_0$ durante los primeros $t_{\textrm{w}}$ pasos, seguido de $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Estabiliza el entrenamiento cuando los pesos aún son aleatorios y permite que los parámetros se asienten cerca de un mínimo en las últimas iteraciones |
