<!--en:d1b764e3-->
# Redes convolucionales eficientes

<!--en:a3a1ebfa-->
Las arquitecturas que estudiamos hasta ahora se diseñaron para encabezar las tablas de clasificación por exactitud en pruebas académicas con GPU de centros de datos. Sin embargo, en la práctica, muchísimas redes convolucionales se ejecutan en teléfonos inteligentes, cámaras inteligentes, vehículos autónomos y placas de sistemas embebidos. En estos dispositivos, la latencia, la huella de memoria y el consumo de batería tienen límites estrictos. Un modelo que los supere no se puede desplegar, por alta que sea su exactitud en un benchmark. Pensemos en un teléfono que clasifica en tiempo real los fotogramas de su cámara. VGG-16 necesita 15 300 millones de operaciones de multiplicación y suma para un solo fotograma de $224 \times 224$. A 30 fotogramas por segundo, esto supone 460 000 millones de operaciones de multiplicación y suma por segundo. Además, sus 138 millones de parámetros en precisión simple ocupan 550 MB de la RAM que comparte con las demás aplicaciones del dispositivo. ¿Cómo podemos reducir en un orden de magnitud el costo de una red convolucional y qué supone esa reducción para la exactitud?

<!--en:c3fd22ce-->
En esta sección exploramos tres ideas centrales para diseñar redes convolucionales eficientes. La *factorización* descompone cada convolución densa en dos pasos de bajo costo. Primero, una convolución por canal filtra cada canal por separado en el espacio. Después, una convolución puntual de $1 \times 1$ mezcla los canales. Con el *escalado y la búsqueda*, partimos de un bloque de eficacia probada y optimizamos de forma sistemática la profundidad y la anchura de las etapas, así como la resolución de entrada. Con la *reparametrización estructural*, entrenamos una arquitectura de varias ramas para facilitar la optimización. Después, para el despliegue, fusionamos las ramas algebraicamente en una sola convolución rápida. Al evaluar la factorización, medimos tanto la exactitud como el tiempo transcurrido. El número teórico de operaciones de multiplicación y suma rara vez basta para explicar la velocidad observada. Que la factorización dé mejor resultado que reducir la anchura de un modelo denso depende en gran medida de la escala de la tarea.

<!--en:df769c4e-->
## Redes con convoluciones separables por canales

<!--en:76f7fabc-->
Las convoluciones espaciales densas concentran la mayor parte de las operaciones aritméticas de una red convolucional. Por eso, la forma más directa de mejorar la eficiencia es factorizar la propia capa convolucional.

<!--en:03abecf8-->
### Convoluciones separables por canales

<!--en:0423d65d-->
El costo de una convolución densa estándar es proporcional a $c_\textrm{i} c_\textrm{o}$ porque cada canal de salida lee cada canal de entrada con un filtro espacial propio de ese par. En la :numref:`subsec_resnext` vimos cómo la convolución agrupada de ResNeXt rompe esa conectividad total al dividir los canales en $g$ grupos disjuntos. Así, cada grupo de salida solo lee el grupo de entrada correspondiente, y tanto el número de pesos como el de operaciones de multiplicación y suma se dividen por $g$. Como muestra la :numref:`fig_conv_groups`, al agrupar los canales, su matriz de conectividad pasa de ser densa a ser diagonal por bloques.

<!--en:644d83f5-->
![Canales de entrada que lee cada canal de salida en una convolución con 8 canales de entrada y 8 de salida. Cada celda sombreada representa un núcleo de $k_\textrm{h}\times k_\textrm{w}$. Con $g$ grupos se conserva una fracción $1/g$ de los núcleos.](../img/conv-groups.svg)

<!--en:768dd916-->
Llevemos la agrupación al límite con $g = c_\textrm{i} = c_\textrm{o}$. Así, cada grupo contiene un solo canal. Esta *convolución por canal* aplica un filtro espacial de $k\times k$ a cada canal de entrada por separado, sin mezclar los canales. Es el complemento exacto de una convolución de $1\times 1$ (:numref:`subsec_1x1`), que mezcla todos los canales en cada píxel sin interacción entre posiciones espaciales. Si encadenamos una convolución por canal de $k\times k$ y una convolución *puntual* de $1\times 1$, recuperamos tanto el filtrado espacial como la mezcla de canales en dos pasos de bajo costo. El resultado es una *convolución separable por canales* (en inglés, depthwise-separable convolution) :cite:`chollet2017xception,howard2017mobilenet`. La :numref:`fig_conv_depthwise` compara esta factorización en dos etapas con la convolución densa a la que sustituye.

<!--en:67555a41-->
![Tres canales de entrada y tres de salida con núcleos de $3\times 3$. En la parte superior, cada canal de salida de la convolución densa tiene su propia pila de núcleos para leer todos los canales de entrada. En la parte inferior, una convolución por canal filtra cada canal de entrada por separado, una sola vez para todos los canales de salida. A continuación, una convolución puntual mezcla los canales con una pila de núcleos de $1\times 1$ por canal de salida.](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
Cuantifiquemos el ahorro. Para una salida de $h\times w$ y un núcleo (en inglés, kernel) de $k\times k$, una convolución densa requiere $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ operaciones de multiplicación y suma. En cambio, el par de convoluciones de la factorización separable requiere $hw\cdot c_\textrm{i} k^2$ para el filtrado espacial y $hw\cdot c_\textrm{i} c_\textrm{o}$ para la mezcla puntual de canales. El cociente entre el costo del par y el de la convolución densa es

<!--en:b265e527-->
y el cociente es exactamente el mismo para el número de parámetros. En la :numref:`fig_conv_depthwise` ($c_\textrm{i} = c_\textrm{o} = k = 3$), la capa densa usa $3 \cdot 27 = 81$ pesos y el par de convoluciones usa $27 + 9 = 36$ (un cociente de $1/3 + 1/9 = 4/9$). Añadir un canal de salida requiere 27 pesos nuevos en la capa densa y solo 3 en la separable. Cuando $c_\textrm{o}$ es grande y $k = 3$, el cociente se aproxima a $1/9$, de modo que tanto el número de pesos como el de operaciones se reducen por un factor de casi nueve.

<!--en:363f2411-->
Este ahorro tiene una contrapartida: impone una restricción estructural al tensor de filtros efectivo. El par de convoluciones aplica un único filtro espacial $\mathbf{D}_c$ al canal de entrada $c$ y luego combina linealmente los mapas filtrados con los pesos escalares $P_{o,c}$ de la convolución puntual. Por tanto, equivale a una convolución densa cuyos núcleos deben tener la forma factorizada $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$. Para el canal de entrada $c$, todos los canales de salida deben compartir el mismo filtro espacial, salvo un factor escalar. En cambio, una convolución densa puede aprender un filtro arbitrario e independiente de $k\times k$ para cada par $(o, c)$. Las redes eficientes aceptan esta restricción de rango 1 y dedican los recursos que ahorran a etapas más profundas o más anchas.

<!--en:d08249f7-->
Comprobemos con código el cociente entre los números de parámetros para una capa de $3\times 3$ sin sesgo, con 128 canales de entrada y 128 de salida. Para este caso, la :eqref:`eq_depthwise_sep_ratio` predice un factor de reducción de $(1/128 + 1/9)^{-1} \approx 8.4$.

<!--en:d3afba07-->
Las capas de Keras reciben entradas con el eje de canales al final, después de los ejes espaciales. Por eso, en el código siguiente, `X` tiene la forma $(1, 32, 32, c_\textrm{i})$.

<!--en:b1dd828c-->
Las capas de Flax reciben entradas con el eje de canales al final, después de los ejes espaciales. Por eso, en el código siguiente, `X` tiene la forma $(1, 32, 32, c_\textrm{i})$.

<!--en:9f0aa01c-->
La capa densa usa 147 456 pesos y las dos convoluciones del bloque separable suman 17 536. El factor de reducción es de aproximadamente $8.4\times$.

<!--en:55a23717-->
En Gluon, `groups=c_i` convierte `nn.Conv2D` en una convolución por canal.

<!--en:46aab459-->
En PyTorch, `groups=c_i` convierte `nn.Conv2d` en una convolución por canal. Cualquier valor de `groups` que divida tanto el número de canales de entrada como el de salida da lugar a una convolución agrupada.

<!--en:02da8b14-->
Keras ofrece una capa específica `DepthwiseConv2D`. Para las convoluciones agrupadas se usa el argumento `groups` de `Conv2D`.

<!--en:87f5ad0a-->
En Flax, `feature_group_count=c_i` convierte `nnx.Conv` en una convolución por canal. El argumento indica el número de grupos $g$.

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
*MobileNet* :cite:`howard2017mobilenet` utilizó convoluciones separables por canales para construir una red troncal (en inglés, backbone) completa para dispositivos móviles. La etapa inicial consta de una sola convolución densa. A partir de ahí, cada capa usa el bloque de la :numref:`fig_dws_block`, que combina una convolución por canal de $3 \times 3$ con una convolución puntual de $1 \times 1$, en ese orden. Después de cada convolución se aplican la normalización por lotes y una ReLU. Las convoluciones por canal con stride 2 se encargan directamente del submuestreo espacial (en inglés, downsampling), sin necesidad de capas de pooling separadas. El modelo termina con el global average pooling de NiN y una sola capa lineal (véase la :numref:`sec_nin`). En ImageNet, MobileNet quedó a menos de un punto porcentual de VGG-16 en exactitud top-1 (70.6 % frente a 71.5 %) con solo 570 millones de operaciones de multiplicación y suma y 4.2 millones de parámetros. Esto supone $27\times$ menos operaciones aritméticas y $33\times$ menos parámetros.

<!--en:7d025d59-->
![Bloque separable por canales con $c_\textrm{i}$ canales de entrada y $c_\textrm{o}$ canales de salida. La convolución por canal de $3 \times 3$ filtra cada canal de entrada por separado. La convolución puntual de $1 \times 1$ mezcla los canales en cada posición. Después de cada convolución se aplican la normalización por lotes y una ReLU.](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### El cuello de botella invertido

<!--en:8f1af9d0-->
Recordemos que el cuello de botella clásico (en inglés, bottleneck) de ResNet o ResNeXt (véase la :numref:`subsec_resnext`) *comprime* los canales antes del filtrado espacial. Una capa de $1 \times 1$ lleva una representación ancha a un subespacio de menor dimensión para mantener bajo control el costo de la convolución densa de $3 \times 3$. Una segunda capa de $1 \times 1$ recupera la anchura inicial. Sin embargo, cuando la capa de $3 \times 3$ es *por canal*, la lógica se invierte. Una convolución por canal cuesta poco incluso en mapas de características con muchos canales. Como aprende un solo filtro espacial por canal, le conviene trabajar con una anchura grande.

<!--en:a8fa9a28-->
Por eso, *MobileNetV2* :cite:`sandler2018mobilenetv2` *invierte* el cuello de botella. La vía residual se mantiene estrecha, por ejemplo, con 24 canales. Dentro del bloque, una convolución de $1 \times 1$ multiplica por seis el número de canales hasta llegar a 144. Una convolución por canal de $3 \times 3$ filtra ese espacio ampliado y una proyección lineal de $1 \times 1$ vuelve a reducirlo a 24 canales. Es crucial omitir la ReLU en la proyección final. En un cuello de botella muy estrecho, una ReLU pone a cero las coordenadas negativas y descarta información que las capas posteriores ya no pueden recuperar. La :numref:`fig_inverted_bottleneck` muestra lado a lado el cuello de botella clásico y el invertido.

<!--en:e017f202-->
![Bloque de cuello de botella de ResNet (izquierda) y cuello de botella invertido de MobileNetV2 (derecha), con la entrada en la parte inferior. El cuello de botella reduce de 256 a 64 el número de canales para aplicar una convolución densa de $3 \times 3$ y luego recupera la anchura inicial. El cuello de botella invertido pasa de 24 a 144 canales para aplicar una convolución por canal de $3 \times 3$, que aprende un filtro por canal. A continuación, una proyección sin ReLU reduce de nuevo el número de canales a 24. La conexión residual une los extremos estrechos.](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
La conexión de atajo residual une los extremos estrechos del bloque. Por eso, entre un bloque y el siguiente solo se conservan en memoria tensores compactos. Esto supone una gran ventaja en los procesadores móviles, donde la RAM disponible para las activaciones suele ser más limitada que el almacenamiento flash para los pesos. Volveremos a encontrar esta geometría de cuello de botella invertido en ConvNeXt, con un núcleo por canal más grande, de $7 \times 7$, situado al principio del bloque (véase la :numref:`sec_convnext`).

<!--en:2137ad92-->
### Una Mini-MobileNet

<!--en:92cf26f6-->
Para probar la factorización separable por canales en Fashion-MNIST, construimos una red compacta al estilo de MobileNetV1. Usamos el bloque sencillo de la :numref:`fig_dws_block` para centrar el experimento en la propia factorización. Como después de cada convolución se aplica la normalización por lotes, omitimos los sesgos en todas las convoluciones. Para todos los pesos de las capas convolucionales y lineales usamos la inicialización de He (véase la :numref:`sec_numerical_stability`).

<!--en:27895821-->
Al igual que en VGG (véase la :numref:`sec_vgg`), especificamos la arquitectura mediante una lista de pares `(out_channels, stride)`. La etapa inicial, con una convolución de $3 \times 3$ y stride 2, transforma la entrada de un solo canal en 32 canales con la mitad de resolución. A continuación vienen siete bloques separables por canales. En tres de ellos se duplica el número de canales y se reduce a la mitad la resolución espacial. Por último, el global average pooling y un cabezal lineal producen los diez logits de las clases.

<!--en:2ce722e9-->
Aquí también cambiamos de optimizador y usamos descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con un momentum de 0.9. El optimizador acumula los gradientes anteriores con pesos que decrecen exponencialmente. Así, con la misma tasa de aprendizaje, el tamaño de paso efectivo puede llegar a ser diez veces el del SGD sin momentum (:numref:`sec_momentum`). Debido a este cambio de optimizador, evite comparar directamente las cifras de exactitud de este experimento con las que obtuvimos al entrenar ResNet-18 con SGD sin momentum en la :numref:`sec_resnet`. Como antes, la tasa de aprendizaje sigue un decaimiento cosenoidal de medio período hasta llegar a cero (:numref:`sec_alexnet`). El decaimiento abarca los `num_steps` pasos de entrenamiento (4690 minilotes en 10 épocas). Esta vez usamos el programador de tasa de aprendizaje por coseno integrado en cada framework, sin calentamiento.

<!--en:ba2d0b68-->
Contemos los parámetros entrenables de `MiniMobileNet` y comparemos el resultado con el de una red densa. Guardamos la función `num_params` en `d2l` para reutilizarla en secciones posteriores.

<!--en:3fc40ed4-->
`MiniMobileNet` tiene 542 474 parámetros entrenables. Si sustituyéramos cada bloque separable por una convolución densa convencional de $3 \times 3$ con las mismas anchuras de entrada y salida, necesitaríamos $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ pesos solo en los siete bloques. El factor de reducción respecto a la versión densa es de $8.8\times$ con los 530 528 pesos de las capas separables. Este factor se acerca al límite asintótico de $9\times$ cuando la anchura alcanza los 512 canales.

<!--en:99381c15-->
### Costo aritmético, exactitud y tiempo

<!--en:e9057bcb-->
¿Cuánta exactitud perdemos al factorizar y cuánto tiempo ahorramos en la práctica? Para averiguarlo, construimos primero `VGGSmall`, una red densa de estilo VGG (:numref:`sec_vgg`) con aproximadamente el mismo *número de parámetros* que `MiniMobileNet`. Cada capa densa de $3 \times 3$ usa aproximadamente nueve veces el número de pesos de un bloque separable. Por eso, con el mismo presupuesto de parámetros, `VGGSmall` se limita a 128 canales, mientras que `MiniMobileNet` llega a 512. Ambos modelos usan normalización por lotes, inicialización de He, un cabezal con global average pooling y exactamente el mismo programa de entrenamiento. Tenga en cuenta que, al igualar el número de parámetros, el tipo de capa y la anchura en canales pueden variar a la vez.

<!--en:42b473c7-->
Antes de iniciar el entrenamiento, calculemos el número exacto de operaciones de multiplicación y suma para entradas de $96 \times 96$. Con relleno (en inglés, padding) de tipo «same» y stride $s$, una entrada de $h \times h$ produce una salida de lado $\lceil h/s \rceil$. Una convolución agrupada de $k \times k$ con $g$ grupos requiere $k^2 c_\textrm{i} / g$ operaciones de multiplicación y suma por elemento de salida.

<!--en:9bb59df6-->
Aunque tienen un número similar de parámetros, `VGGSmall` ejecuta 385 millones de operaciones de multiplicación y suma por imagen, mientras que `MiniMobileNet` solo necesita 50 millones, una reducción del costo aritmético por un factor de $7.7\times$. La diferencia se explica por *dónde* utiliza cada modelo sus pesos. `VGGSmall` aplica filtros densos a mapas de características de alta resolución, de $96 \times 96$ a $24 \times 24$. En cambio, casi tres cuartas partes de los pesos de `MiniMobileNet` se concentran en sus dos últimas capas puntuales, que operan sobre pequeñas cuadrículas de $6 \times 6$.

<!--en:f0b54cc4-->
Sin embargo, en los dispositivos de borde, la comparación decisiva se hace *a igual costo aritmético*. Para que `VGGSmall` requiera unos 50 millones de operaciones de multiplicación y suma, como `MiniMobileNet`, dividimos el número de canales de cada etapa por un factor de aproximadamente 2.8. Las anchuras resultantes son `(11, 23, 46, 46)` (`narrow` en el código anterior). Así quedan solo 76 000 parámetros, aproximadamente la séptima parte del número de pesos de `MiniMobileNet`. Entrenemos los tres modelos durante 10 épocas con imágenes de Fashion-MNIST de $96 \times 96$.

<!--en:5877a09f-->
El recuento de operaciones mide el trabajo aritmético. El tiempo transcurrido se mide por separado. Para averiguar cómo se traduce el número de operaciones de multiplicación y suma en latencia real, medimos cuánto tarda una pasada hacia adelante durante la inferencia en la GPU para un lote (en inglés, batch) de 128 imágenes. Ejecutamos primero una pasada de calentamiento y sincronizamos el dispositivo antes de cada lectura del reloj (:numref:`subsec_async_dispatch`).

<!--en:65b3d15b-->
La :numref:`tab_dws_vs_dense` resume los resultados de varias ejecuciones de los tres modelos. Para cada uno, muestra la exactitud de validación y la latencia de la pasada hacia adelante dividida por la de `MiniMobileNet`.

<!--en:afc4bc70-->
:Comparación de Mini-MobileNet con dos redes densas de estilo VGG, una con un número similar de parámetros y otra más estrecha con un número similar de operaciones de multiplicación y suma. Se muestran la exactitud de validación y el tiempo de la pasada hacia adelante relativo al de Mini-MobileNet en varias ejecuciones con imágenes de Fashion-MNIST de $96 \times 96$ y 10 épocas de entrenamiento.

<!--en:3f3239aa-->
| Modelo | Parámetros | Operaciones de multiplicación y suma | Exactitud de validación | Tiempo relativo de la pasada hacia adelante |

<!--en:5accfe08-->
| Mini-MobileNet | 542 474 | 50.3 millones | 91-92 % | 1 |

<!--en:84a10f56-->
| Estilo VGG | 583 594 | 384.9 millones | 93.5-94 % | 2-3.5 |

<!--en:e0caa43a-->
| Estilo VGG, estrecha | 75 854 | 49.1 millones | 93 % | 0.5-0.8 |

<!--en:a54a2084-->
De la :numref:`tab_dws_vs_dense` se desprenden tres conclusiones:

<!--en:47dec844-->
1. **Igualar el número de parámetros no iguala el costo de cálculo:** Con unos 550 000 parámetros, `VGGSmall` supera a `MiniMobileNet` en unos 2 puntos porcentuales de exactitud, pero ejecuta $7.7\times$ más operaciones de multiplicación y suma (mantiene la resolución completa de $96 \times 96$ en la etapa inicial y aprende núcleos densos sin restricciones).

<!--en:350d827e-->
2. **Con el mismo número de operaciones en un conjunto de datos pequeño, reducir la anchura da mejores resultados que factorizar:** Al reducir la anchura de `VGGSmall` hasta llegar a 50 millones de operaciones de multiplicación y suma, la variante resultante (`VGG-style, narrow`, con 76 000 parámetros) supera a `MiniMobileNet` en aproximadamente 1 punto porcentual de exactitud *y* se ejecuta más rápido. Según la :eqref:`eq_depthwise_sep_ratio`, la factorización por canales ahorra más operaciones cuando hay muchos canales (el factor de reducción es de $5\times$ con $c = 11$ y de casi $9\times$ con $c = 512$). Las capas densas estrechas tienen capacidad de sobra para las 10 clases de Fashion-MNIST. En cambio, las 1000 clases de ImageNet requieren etapas anchas, y estrechar una red convolucional densa limita demasiado su capacidad.

<!--en:1e9eb4dd-->
3. **El número de operaciones de multiplicación y suma predice mal la latencia real en la GPU:** Reducir el número de operaciones por un factor de $7.7\times$ solo acelera la ejecución por un factor de $2\text{--}3.5\times$. Una capa densa de $3 \times 3$ ejecuta $9c_\textrm{o}$ operaciones de multiplicación y suma por cada elemento de entrada que lee (alta intensidad aritmética). En cambio, una capa por canal de $3 \times 3$ solo ejecuta 9 por cada elemento que lee, por lo que el ancho de banda de memoria limita el rendimiento de la GPU.

<!--en:cd448cb3-->
## Escalado y búsqueda de arquitecturas

<!--en:a3ca54f7-->
MobileNet parte de un bloque eficiente y fija a mano la anchura de cada etapa. Esto plantea dos preguntas. ¿Cómo conviene ampliar una arquitectura de base cuando disponemos de más recursos de cálculo? ¿Puede la optimización automática elegir la anchura, la profundidad y la resolución de cada etapa mejor que una persona por ensayo y error?

<!--en:af2c2a66-->
### Escalado compuesto

<!--en:be09a483-->
Contar las operaciones aclara enseguida cómo cambia el costo al ampliar una red convolucional. El número de operaciones crece linealmente con la profundidad, con el cuadrado de la anchura en canales (por el producto $c_\textrm{i} c_\textrm{o}$) y con el cuadrado de la resolución de entrada (por el producto $hw$). Si aumentamos una sola dimensión, pronto obtenemos mejoras cada vez menores. Por profunda que sea una red, en una imagen diminuta apenas hay detalles finos que analizar. Las imágenes de alta resolución, por su parte, requieren más capas para que los campos receptivos abarquen objetos grandes. El *escalado compuesto* (en inglés, compound scaling) :cite:`tan2019efficientnet` aumenta las tres dimensiones de forma coordinada. Cada paso multiplica la profundidad por 1.2, la anchura por 1.1 y la resolución por 1.15, con lo que casi se duplica el número total de operaciones ($1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). Así, un solo parámetro entero genera toda una familia de redes. Tras tres pasos, la profundidad se multiplica por $1.7\times$ y la anchura por $1.3\times$. La red procesa imágenes con lados $1.5\times$ más largos y ejecuta aproximadamente $7\times$ el número inicial de operaciones.

<!--en:2c425c8f-->
### Búsqueda de arquitecturas

<!--en:147c0036-->
Para diseñar la red de base, EfficientNet recurrió a la *búsqueda de arquitecturas neuronales* (en inglés, neural architecture search, NAS). La búsqueda exploró pilas de bloques con cuello de botella invertido y optimizó una función objetivo que ponderaba la exactitud y el número de operaciones de multiplicación y suma. Como vimos al medir los tiempos en la GPU, un menor número teórico de operaciones no siempre se traduce en una ejecución más rápida. En la función objetivo de búsqueda, *EfficientNetV2* :cite:`tan2021efficientnetv2` sustituyó ese recuento por la velocidad de entrenamiento medida y el número de parámetros. En las etapas iniciales de alta resolución, la búsqueda sustituyó automáticamente los bloques que usaban convoluciones por canal por convoluciones densas estándar de $3 \times 3$. Estas se ejecutan más rápido en los aceleradores pese a que requieren más operaciones. En ambas generaciones, el equipo de ingeniería diseñó los componentes básicos y la búsqueda automática eligió la anchura, la profundidad y la resolución de cada etapa.

<!--en:64310170-->
### Puertas de compresión y excitación

<!--en:41fc5d22-->
Los bloques con cuello de botella invertido que EfficientNet considera en su búsqueda incluyen un módulo adicional de bajo costo justo después de la convolución por canal. Se trata de una puerta de *compresión y excitación* (en inglés, squeeze-and-excitation, SE) :cite:`Hu.Shen.Sun.2018`. Una convolución solo reúne información de una ventana espacial local. Con una puerta SE, la red puede usar el contexto global de la imagen para ajustar dinámicamente el peso de cada canal de características en su conjunto. La puerta *comprime* cada uno de los $c$ canales en un solo escalar mediante global average pooling. Este resumen de dimensión $c$ pasa por un pequeño MLP de dos capas con cuello de botella. La capa oculta tiene anchura $c/r$ y usa ReLU. La capa de salida tiene anchura $c$ y aplica la función sigmoide para completar la *excitación*. La puerta multiplica cada canal del mapa de características por el factor que predice para ese canal en el intervalo $(0, 1)$. Con un factor de reducción $r$, el MLP solo añade unos $2c^2/r$ parámetros. Su costo aritmético es despreciable porque opera sobre un único vector por imagen en vez de procesar cada píxel. Así, SE actúa como un mecanismo sencillo de atención por canal y anticipa las capas de atención más generales del :numref:`chap_attention`.

<!--en:b40dde8f-->
Las puertas SE mejoran la exactitud de forma sistemática con un costo de cálculo casi nulo. Por eso se usan en toda la arquitectura de MobileNetV3 y de RegNetY (véase la :numref:`sec_cnn-design`, donde el ejercicio :exref:`ex_cnn-design-regnety` incorpora puertas SE a RegNet). Bastan unas pocas líneas de código para implementar un bloque SE con pooling global, dos capas lineales y un cambio de escala por canal.

<!--en:d04b00ef-->
Con $c = 32$ y $r = 4$, el módulo SE añade solo $2 \cdot 32^2 / 4 = 512$ pesos y 40 sesgos. Como conserva exactamente la forma del tensor, se puede incorporar a cualquier bloque sin ajustes.

<!--en:3816b7ca-->
## Reparametrización estructural

<!--en:f5df6932-->
### El bloque RepVGG

<!--en:a63a231f-->
ResNet (:numref:`sec_resnet`) demostró que los bloques con varias ramas y atajos son mucho más fáciles de optimizar que una pila secuencial de capas sin atajos. Sin embargo, durante la inferencia, las ramas paralelas imponen un costo adicional al sistema. Hay que ejecutar cada rama por separado y conservar su resultado en memoria hasta la suma, lo que reduce el aprovechamiento del hardware. En cambio, una pila secuencial de convoluciones de $3 \times 3$ es ideal para los aceleradores. Solo requiere un kernel de cálculo denso muy optimizado por capa y un único búfer activo para las activaciones. *RepVGG* :cite:`ding2021repvgg` combina ambas ventajas al separar la topología de entrenamiento de la de inferencia. Durante el entrenamiento, antes de aplicar ReLU, cada capa suma las salidas de tres ramas paralelas. La primera aplica una convolución de $3 \times 3$, la segunda aplica una convolución de $1 \times 1$ y la tercera aplica la función identidad. A continuación, cada rama aplica su propia normalización por lotes (:numref:`fig_repvgg_reparam`). Tras el entrenamiento, cada rama calcula una función afín de la entrada. Por eso, las tres *se fusionan en una sola convolución de $3 \times 3$* mediante operaciones algebraicas. Esta convolución calcula exactamente la misma función que la suma de las ramas. Así, entrenamos una red residual con varias ramas y desplegamos una red rápida de tipo VGG con capas en secuencia y sin atajos.

<!--en:224c6169-->
![Reparametrización estructural. Durante el entrenamiento, cada capa de RepVGG suma las salidas de tres ramas con normalización por lotes en cada una. La primera aplica una convolución de $3 \times 3$, la segunda una convolución de $1 \times 1$ y la tercera, la función identidad. Para la inferencia, las ramas se fusionan en una sola convolución de $3 \times 3$ con sesgo. Ambas redes calculan la misma función.](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### Fusión de las ramas

<!--en:cb473a65-->
Para fusionar las tres ramas en una sola convolución bastan tres pasos sencillos de álgebra lineal. En primer lugar, en modo de inferencia, la normalización por lotes es una aplicación afín fija por canal. Resta la media móvil $\mu_o$, divide por $\sqrt{\sigma_o^2 + \epsilon}$, multiplica por $\gamma_o$ y suma $\beta_o$. Incorporamos esta aplicación afín directamente a la convolución precedente, cuyo núcleo es $\mathbf{W}$ y cuyo sesgo es $b_o$ (el índice $o$ identifica el canal de salida). Así obtenemos el núcleo y el sesgo de la convolución fusionada equivalente:

<!--en:cde7613e-->
El núcleo de cada canal de salida se multiplica por su factor de normalización y el sesgo fusionado absorbe todos los términos constantes independientes de la entrada. Por ejemplo, con $\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$ y $b_o = 0$, obtenemos $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ y $\hat{b}_o = 1 - 0.5 = 0.5$. Como las convoluciones de `RepVGGBlock` no tienen sesgo, la función `fuse_bn` que aparece a continuación implementa el caso $b_o = 0$. La técnica de incorporar la normalización por lotes a la convolución es completamente general. Los compiladores de inferencia la aplican habitualmente a cualquier par `Conv + BN`.

<!--en:3a411048-->
En segundo lugar, expresamos las otras dos ramas como convoluciones de $3 \times 3$. Para representar un núcleo de $1 \times 1$ como uno de $3 \times 3$, basta con añadir un marco de ceros de un píxel alrededor del elemento central. La función identidad equivale a una convolución de $3 \times 3$ cuyo núcleo $\mathbf{W}^{\textrm{id}}_{o,i}$ vale 1 en el centro cuando $i = o$ y 0 en todos los demás casos. En tercer lugar, por la linealidad de la convolución, sumar las salidas de tres convoluciones paralelas aplicadas a la misma entrada equivale a aplicar una sola convolución. Su núcleo es la suma de los tres núcleos que ya incorporan la normalización y su sesgo es la suma de los tres sesgos correspondientes (:numref:`fig_repvgg_kernels`).

<!--en:888fb74f-->
![Núcleos de un canal de salida $o$ aplicados al canal de entrada $i = o$ tras incorporar la normalización por lotes a cada rama. Los valores son ilustrativos. Tras esta transformación, el elemento central del núcleo de la identidad pasa de 1 a $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$. Tanto el núcleo de $1 \times 1$ con relleno como el núcleo de la identidad solo tienen un elemento distinto de cero en el centro. Por eso, el núcleo fusionado solo difiere del de la rama de $3 \times 3$ en esa posición. Para $i \neq o$, el núcleo de la identidad es nulo.](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
Como la fusión depende de las estadísticas acumuladas que se usan en modo de inferencia, probamos `fuse_block` con rigor. Primero hacemos pasar varios lotes de entrenamiento (con media 1 y desviación estándar de

<!--en:eefd35e9-->
2) por `RepVGGBlock` para que sus estadísticas acumuladas se aparten de los valores iniciales de 0 y 1. Asignamos valores aleatorios a $\gamma_o$ y $\beta_o$ para poner a prueba cada término de la :eqref:`eq_bn_fold`. Por último, calculamos con datos nuevos la diferencia absoluta máxima entre la salida del bloque de varias ramas en modo de inferencia y la de la convolución fusionada seguida de ReLU.

<!--en:bb4f4ead-->
En las GPU recientes de NVIDIA, TensorFlow ejecuta por defecto las convoluciones float32 en el formato TF32 de precisión reducida (:numref:`sec_numerics`). Desactivamos TF32 para aislar el efecto de la fusión del efecto del redondeo en la convolución.

<!--en:1dc72969-->
La diferencia máxima es del orden de $10^{-6}$ y se debe por completo al redondeo en aritmética de punto flotante de precisión simple, lo que confirma la equivalencia funcional exacta. Aunque el número de pesos solo disminuye una décima parte (de $10c^2$ a $9c^2$), la ejecución se simplifica mucho. Una convolución densa y un solo tensor de activaciones en memoria sustituyen a dos convoluciones, tres normalizaciones, dos sumas y tres búferes de características que debían mantenerse en memoria a la vez.

<!--en:29e6fc49-->
### Cuantización después de la fusión

<!--en:d7545c91-->
Al desplegar el modelo aparece una dificultad que pasa inadvertida si solo consideramos la equivalencia algebraica en punto flotante. Para ahorrar energía y ancho de banda de memoria, los aceleradores de los dispositivos de borde suelen cuantizar los pesos y las activaciones a enteros de 8 bits. Así, el rango dinámico de cada tensor se representa con solo 256 niveles equidistantes. El núcleo fusionado de RepVGG suma las contribuciones de tres ramas con normalización por lotes independiente. Tras incorporar la normalización a cada rama, sus escalas pueden diferir en varios órdenes de magnitud. Por eso, los pesos y las activaciones de la red fusionada suelen presentar distribuciones de colas pesadas cuyo rango dinámico se representa mal con 256 niveles discretos. El efecto puede ser drástico. Al aplicar directamente la cuantización posterior al entrenamiento a 8 bits, la exactitud top-1 de una RepVGG-B0 fusionada en ImageNet cae del 75.1 % al 40.2 %, mientras que una ResNet estándar solo pierde una fracción de punto porcentual :cite:`chu2024qarepvgg`. Regularizar las escalas de las ramas durante el entrenamiento resuelve el problema. La lección para el despliegue es que la equivalencia algebraica exacta en FP32 no garantiza la equivalencia tras cuantizar a baja precisión.

<!--en:30ac03ff-->
## Resumen

<!--en:50fe9e47-->
En el diseño de redes convolucionales eficientes, la latencia, el uso de memoria y el consumo de energía tienen tanta importancia como la exactitud. Una convolución separable por canales consta de dos pasos. Primero, una convolución por canal aplica el filtrado espacial. Después, una convolución puntual mezcla los canales. El costo de la capa se reduce así a la fracción $1/c_\textrm{o} + 1/k^2$ del costo de una convolución densa. En MobileNetV2, el cuello de botella invertido mantiene estrecha la vía residual para minimizar el uso máximo de memoria de activaciones. En Fashion-MNIST, la exactitud de `MiniMobileNet` es unos dos puntos porcentuales menor que la de una red densa con un número similar de parámetros. El número de operaciones de multiplicación y suma se reduce por un factor de $7.7\times$, pero la aceleración es de solo $2\text{--}3.5\times$. Las convoluciones por canal tienen baja intensidad aritmética y el ancho de banda de memoria limita su velocidad. Si reducimos la anchura de la red densa hasta igualar el número de operaciones, esta supera a `MiniMobileNet` tanto en exactitud como en velocidad en esta tarea pequeña. Más allá de la factorización de capas, el escalado compuesto y la búsqueda de arquitecturas que tiene en cuenta la latencia determinan la profundidad, la anchura y la resolución de cada etapa. Las puertas de compresión y excitación reponderan los canales a partir del contexto global con un costo aritmético insignificante. Con la reparametrización estructural, entrenamos bloques de varias ramas y fusionamos las ramas de cada bloque en una sola convolución rápida para la inferencia. La cuantización posterior a la fusión requiere cuidado. Tras estudiar cómo diseñar redes eficientes a mano y cómo buscar una arquitectura individual, pasamos a las recetas de entrenamiento, la modernización sistemática de ResNet y los espacios de diseño de poblaciones de redes.

<!--en:2294243a-->
## Ejercicios

<!--en:0e537f07-->
1. **Permutación de canales entre grupos (ShuffleNet).** ● Se puede mezclar información entre los grupos de canales de dos convoluciones agrupadas consecutivas sin usar pesos densos de $1 \times 1$ :cite:`Zhang.Zhou.Lin.ea.2018`. Tras una convolución agrupada de $k \times k$ ($c_\textrm{i} \to c_\textrm{o}$ canales, $g$ grupos), aplique una permutación fija a los $c_\textrm{o}$ canales intermedios y luego una segunda convolución agrupada ($c_\textrm{o} \to c_\textrm{o}$, $g$ grupos). Determine qué condición deben cumplir $g$ y $c_\textrm{o}$ para que exista una permutación que permita a cada canal de salida de la segunda capa depender de todos los $c_\textrm{i}$ canales de entrada. Construya esa permutación de forma explícita.

<!--en:b8d1a2e9-->
1. [code] **Multiplicador de anchura.** Añada un multiplicador de anchura $m$ a `MiniMobileNet` para multiplicar por $m$ el número de canales de cada etapa :cite:`howard2017mobilenet`. Prediga cómo varían el número de parámetros y el número de operaciones de multiplicación y suma en función de $m$. Compruebe su predicción para $m = 0.5$ con `num_params` y `mobilenet_macs`.
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **Incorporación de la normalización por lotes a una convolución con sesgo.** Extienda `fuse_bn` al caso en que la convolución precedente tiene un sesgo $b_o$ distinto de cero. Para ello, use la :eqref:`eq_bn_fold`. Compruebe numéricamente que la diferencia absoluta entre la salida del par `Conv + BN` en modo de inferencia y la de la convolución fusionada es como máximo de $10^{-6}$ en cada elemento. ¿Por qué ningún par fijo de núcleo y sesgo puede reproducir la salida de `Conv + BN` cuando la normalización por lotes opera en modo de *entrenamiento*?

<!--en:9393b933-->
1. [code] **El cuello de botella invertido de MobileNetV2.** ● MobileNetV2 :cite:`sandler2018mobilenetv2` sustituye el bloque de la :numref:`fig_dws_block` por un cuello de botella invertido. El bloque aplica una convolución de $1 \times 1$ que multiplica el número de canales por $t = 6$, una convolución por canal de $3 \times 3$ y una proyección *lineal* de $1 \times 1$ (sin ReLU). Incluye una conexión de atajo residual siempre que coincidan las formas de la entrada y la salida.
    1. Implemente el bloque de cuello de botella invertido con $t = 6$ y úselo en lugar de los bloques de `MiniMobileNet`. Elija la anchura de cada etapa de modo que el número total de parámetros se mantenga cerca de 542 474. Entrene la red en las condiciones de la :numref:`tab_dws_vs_dense` y compare la exactitud de validación y la latencia de la pasada hacia adelante con las de `MiniMobileNet`.
    1. Añada una ReLU después de la proyección final de $1 \times 1$. Entrene tres veces la variante lineal y tres veces la variante con ReLU. Compruebe si, a esta escala, la proyección lineal supera a la proyección con ReLU.
    1. Para una entrada de $96 \times 96$, indique en una tabla cuántos elementos tienen la entrada, la salida y el tensor interno expandido de cada bloque. Explique por qué un motor de inferencia que, canal por canal, fusiona la expansión y el filtrado o los ejecuta por bloques nunca necesita materializar en RAM el tensor expandido completo.

<!--en:0ed4abbf-->
1. [code] **Intensidad aritmética y tamaño del lote.** ● `MiniMobileNet` reduce el número de operaciones de multiplicación y suma por un factor de $7.7\times$ respecto a `VGGSmall`. Sin embargo, según la :numref:`tab_dws_vs_dense`, la aceleración de la pasada hacia adelante en la GPU es de solo $2\text{--}3.5\times$.
    1. Defina la intensidad aritmética de una capa como el número de operaciones de multiplicación y suma dividido por el número total de elementos de los tensores que lee y escribe (pesos + activaciones de entrada + activaciones de salida). Calcule la intensidad aritmética de la convolución por canal, de la convolución puntual y de una convolución densa equivalente de $3 \times 3$ en cada etapa de `MiniMobileNet`. ¿En qué etapas alcanza su mínimo la intensidad aritmética de la convolución por canal? ¿Cómo explica esto que EfficientNetV2 :cite:`tan2021efficientnetv2` sustituya las convoluciones por canal de las primeras etapas por convoluciones densas?
    1. Mida con `forward_ms` la latencia por lote de `MiniMobileNet` y `VGGSmall` para los tamaños de lote $B \in \{1, 16, 128, 512\}$ y represente la latencia por imagen en función de $B$. ¿Cómo varía el cociente entre las velocidades de las dos redes al cambiar $B$ y por qué?

<!--en:a8076f23-->
1. [code] **Entrenamiento y cuantización de bloques RepVGG.** ● ¿Por qué entrenar un `RepVGGBlock` de tres ramas si para la inferencia las ramas se fusionan en una sola convolución de $3 \times 3$?
    1. Extienda `RepVGGBlock` y `fuse_block` para que admitan bloques de submuestreo con stride 2 que cambien el número de canales. Cuando las formas de la entrada y la salida difieran, conserve solo las ramas de $3 \times 3$ y $1 \times 1$ :cite:`ding2021repvgg`. Construya una red convolucional pequeña con bloques `RepVGGBlock`. Para compararlas, construya otra red con la misma disposición de bloques, pero conserve en cada bloque solo la rama de $3 \times 3$ durante el entrenamiento. Entrene ambas redes en Fashion-MNIST, compare su convergencia y compruebe que la fusión de las ramas de la red RepVGG entrenada conserva su exactitud de validación.
    1. Incorpore la normalización por lotes a las convoluciones de la red de una sola rama con `fuse_bn`. A continuación, cuantice los pesos de ambas redes en su forma de despliegue a enteros de 8 bits mediante un escalado simétrico por tensor ($\hat{w} = s \cdot \mathrm{round}(w / s)$ con $s = \max |w| / 127$). Compare la caída de exactitud de la red RepVGG fusionada con la de la red de una sola rama y relacione el resultado con el análisis de la distribución de los pesos de :citet:`chu2024qarepvgg`.

<!--en:2733dd2c-->
[Discusiones](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
Redes convolucionales eficientes<br>**factorización separable por canales · cuellos de botella invertidos · operaciones de punto flotante frente a latencia · escalado compuesto · fusión de ramas en RepVGG**

<!--en:58314379-->
::: {.slide title="Límites de los dispositivos de borde: por qué 15 000 millones de operaciones de multiplicación y suma son demasiadas"}

<!--en:f0e670cc-->
[Motivación y restricciones de despliegue]{.kicker}

<!--en:62dd1f60-->
- **Centro de datos frente a dispositivo de borde:** VGG-16 requiere $15.3\textrm{B}$ operaciones de multiplicación y acumulación (MAC) por fotograma y $550\textrm{ MB}$ de pesos en fp32. MobileNetV1 alcanza un $70.6\%$ de exactitud top-1 en ImageNet ($-0.9\%$) con **$27\times$ menos MAC** ($0.57\textrm{B}$) y **$33\times$ menos pesos** ($4.2\textrm{M}$).

<!--en:d96b6e16-->
- **Tres ideas centrales:** Factorización separable por canales, escalado compuesto con puertas SE y fusión de las ramas de RepVGG al pasar del entrenamiento a la inferencia.

<!--en:1b0f625e-->
::: {.slide title="De la convolución agrupada al caso límite de un canal por grupo"}

<!--en:7aedd311-->
[Matriz de conectividad entre canales]{.kicker}

<!--en:5e2de1a2-->
El costo de una convolución estándar de $k \times k$ crece con el cuadrado de la anchura ($c_{\textrm{i}} c_{\textrm{o}} k^2$) porque cada canal de salida aplica un filtro espacial independiente a cada canal de entrada:

<!--en:0b190196-->
- **Convolución agrupada ($g$ grupos):** Divide los canales en $g$ bloques disjuntos de $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$ canales. Así, la matriz de conectividad pasa a ser diagonal por bloques y tanto el número total de pesos como el de MAC por posición de salida se reducen a $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$.

<!--en:7acb2031-->
- **Caso límite de la convolución por canal ($g = c_{\textrm{i}} = c_{\textrm{o}}$):** Cada grupo contiene **un solo canal**. Cada uno de los $c_{\textrm{i}}$ canales se filtra con su propio núcleo de $k \times k$ ($c_{\textrm{i}} k^2$ pesos en total), sin mezclar canales.

<!--en:5149dafa-->
::: {.slide title="Convoluciones separables por canales: separación del filtrado espacial y la mezcla de canales"}

<!--en:17304bef-->
[Factorización en dos pasos]{.kicker}

<!--en:ad551ea1-->
Al encadenar un filtro espacial de $k \times k$ por canal con una convolución puntual de $1 \times 1$ que mezcla los canales, se descompone una convolución densa en dos pasos de bajo costo:

<!--en:fdb7b3a7-->
- **Paso 1. Convolución por canal ($k \times k$, $g = c_{\textrm{i}}$):** Filtra las vecindades espaciales de cada canal de entrada por separado con $h w c_{\textrm{i}} k^2$ operaciones de multiplicación y suma.

<!--en:415a4090-->
- **Paso 2. Convolución puntual ($1 \times 1$, $c_{\textrm{i}} \to c_{\textrm{o}}$):** Combina linealmente los $c_{\textrm{i}}$ canales filtrados en cada píxel con un total de $h w c_{\textrm{i}} c_{\textrm{o}}$ operaciones de multiplicación y suma.

<!--en:5f6baf27-->
- **Límite de la capacidad expresiva (factorización de rango 1 del núcleo):** Para cada par $(o, c)$, el filtro denso de $k\times k$ debe tener la forma factorizada $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$.

<!--en:d87a183c-->
::: {.slide title="Proporción de operaciones de punto flotante y de parámetros en la convolución separable por canales respecto a la densa"}

<!--en:aefbeeb4-->
[Cuantificación del ahorro]{.kicker}

<!--en:c70202d8-->
Al dividir el costo de la convolución separable en dos pasos por el de la convolución densa estándar, se obtiene la misma proporción exacta para el número de parámetros y el de operaciones de multiplicación y suma:

<!--en:1145c70e-->
- **Reducción asintótica del costo aritmético por un factor de $k^2$:** Cuando $c_{\textrm{o}} \gg k^2$, el término $1/c_{\textrm{o}}$ es despreciable. Una capa separable de $3\times 3$ requiere **$\approx 1/9$** de las operaciones (una reducción por un factor de $8\text{--}9\times$) que requiere una capa densa de $3\times 3$. Para una capa separable de $7\times 7$ (ConvNeXt), la proporción es $\approx 1/49$.

<!--en:d1fda345-->
- **Comprobación con $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$:** El número de pesos se reduce por un factor de $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$:

<!--en:177d1957-->
::: {.slide title="MobileNetV1 y el bloque separable por canales"}

<!--en:9cb76810-->
[Arquitectura de MobileNet]{.kicker}

<!--en:599b5ec7-->
MobileNetV1 sustituye cada capa convolucional estándar posterior a la etapa inicial por un bloque `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU`:

<!--en:ab3a7868-->
- **Submuestreo con stride en la convolución por canal:** Con `stride=2`, la convolución por canal de $3\times 3$ reduce la resolución a la mitad en cada eje sin necesidad de capas de pooling separadas.

<!--en:0e5df5cd-->
- **Mini-MobileNet en Fashion-MNIST con imágenes de $96\times 96$:** Una etapa inicial de 32 canales con stride 2 y una convolución de $3\times 3$, seguida de 7 bloques separables que llegan a 512 canales, da una red de **$542{,}474$ parámetros**. Esos 7 bloques necesitarían $4.66\text{M}$ pesos si fueran convoluciones densas de $3\times 3$. La factorización reduce sus pesos por un factor de $8.8\times$.

<!--en:436878ba-->
::: {.slide title="Implementación en código de un bloque separable por canales"}

<!--en:2e26dadc-->
[Bloque de Mini-MobileNet]{.kicker}

<!--en:0a4ee8f1-->
Una convolución por canal de $3\times 3$ (un filtro por canal), seguida de una convolución puntual de $1\times 1$ que mezcla los canales:

<!--en:74fbe6b0-->
::: {.slide title="Construcción de Mini-MobileNet y recuento de parámetros"}

<!--en:e7d7882e-->
[Red troncal de Mini-MobileNet]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2: cuello de botella invertido y proyección lineal"}

<!--en:3d34459c-->
[Cuellos de botella invertidos]{.kicker}

<!--en:3cc26e9d-->
Una convolución por canal de $3\times 3$ ya tiene un costo bajo. Como aprende un solo filtro por canal, necesita una representación *ancha* para tener capacidad expresiva:

<!--en:2f48a61d-->
- **Cuello de botella clásico de ResNet (izquierda):** El bloque sigue el esquema $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$. La primera capa reduce el número de canales para que la costosa convolución densa de $3\times 3$ opere con pocos canales. La última capa recupera la anchura inicial.

<!--en:a093c0fc-->
- **Cuello de botella invertido (derecha, MobileNetV2):** Mantiene estrecho el flujo residual ($24$ canales), *expande* su anchura $6\times$ con una convolución de $1\times 1$ ($24 \to 144$), aplica una convolución por canal de $3\times 3$ a los $144$ canales y proyecta de nuevo a la anchura inicial ($144 \to 24$).

<!--en:2d5c7a4c-->
- **Por qué la proyección final de $1\times 1$ omite ReLU:** Aplicar ReLU a un cuello de botella de baja dimensión con 24 canales anula las coordenadas negativas. Mantener *lineal* la proyección estrecha conserva la información, y los atajos estrechos minimizan el tráfico de datos en la SRAM entre bloques.

<!--en:a19c00b2-->
::: {.slide title="Benchmark controlado: comparación a igual número de parámetros o de FLOP"}

<!--en:fd01f7e0-->
[Comparación de tres modelos]{.kicker}

<!--en:75e96104-->
En Fashion-MNIST, con imágenes de $96\times 96$, se compara `MiniMobileNet` ($542\text{K}$ parámetros, $50.3\text{M}$ MAC) con dos redes densas de estilo VGG que sirven como modelos de referencia. `VGGSmall` tiene un número similar de *parámetros* ($584\text{K}$ parámetros, hasta 128 canales) y `VGG-style, narrow` ejecuta un número similar de *operaciones de multiplicación y suma* ($49.1\text{M}$ MAC, anchura $\div 2.8$, $76\text{K}$ parámetros):

<!--en:95ae5244-->
::: {.slide title="Por qué una reducción de 7.7× en operaciones de punto flotante solo acelera la ejecución en GPU por un factor de 2-3.5×"}

<!--en:4103de9d-->
[Análisis de sistemas: intensidad aritmética]{.kicker}

<!--en:7362d81c-->
- **A igual número de parámetros (`VGGSmall`, 385 millones de MAC):** Ejecuta $7.7\times$ más MAC que `MiniMobileNet` ($50.3\textrm{M}$), pero en GPU solo tarda $2\text{--}3.5\times$ lo que tarda ese modelo (exactitud del $93.8\%$ frente al $91.5\%$).

<!--en:af9cadc9-->
- **A igual número de FLOP (`VGG-style, narrow`, 49.1 millones de MAC):** Supera a `MiniMobileNet` en exactitud ($93\%$) *y* se ejecuta en menos tiempo ($0.5\text{--}0.8\times$ el tiempo de ese modelo).

<!--en:2bed1aa9-->
- **Cuello de botella según el modelo roofline:** La convolución por canal de $3 \times 3$ solo ejecuta $9$ MAC por lectura, frente a $9c_\textrm{o}$ para la convolución densa de $3 \times 3$.

<!--en:f772c259-->
::: {.slide title="Escalado compuesto y búsqueda de arquitecturas que tiene en cuenta la latencia"}

<!--en:2f40a7f0-->
[EfficientNet y EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **Escalado compuesto (Tan y Le, 2019):** Tras $\phi$ pasos, las dimensiones iniciales $(d, w, r)$ se han multiplicado, respectivamente, por $(1.2^\phi, 1.1^\phi, 1.15^\phi)$. El número de operaciones es $\approx 1.92^\phi$ veces el inicial.

<!--en:f77313f2-->
- **Búsqueda de arquitecturas neuronales (NAS) que tiene en cuenta la latencia (EfficientNetV2):** En las etapas iniciales de alta resolución, sustituye los bloques que usan convoluciones por canal por convoluciones densas fusionadas de $3 \times 3$ para aumentar la intensidad aritmética en la GPU.

<!--en:43835e8c-->
::: {.slide title="Compresión y excitación (SE): atención global por canal"}

<!--en:4bc9f364-->
[Puertas de compresión y excitación]{.kicker}

<!--en:bed3fb4c-->
- **Comprimir $\to$ excitar $\to$ cambiar de escala:** El global average pooling reduce las dimensiones espaciales según $(C, H, W) \to (C, 1, 1)$. Un MLP de dimensiones $C \to C/r \to C$ calcula un factor por canal con la función sigmoide ($\sigma$). El número de MAC aumenta en $<0.03\%$.

<!--en:6359e329-->
::: {.slide title="RepVGG: entrenamiento con varias ramas e inferencia con un solo camino"}

<!--en:86db09c5-->
[Reparametrización estructural]{.kicker}

<!--en:2bc40b68-->
Las topologías residuales con varias ramas se optimizan con facilidad durante el entrenamiento. En la inferencia, las pilas secuenciales de convoluciones de $3\times 3$ con un solo camino aprovechan al máximo la memoria y la capacidad de cálculo. *RepVGG* (Ding et al., 2021) combina ambas ventajas mediante la fusión algebraica.

<!--en:d709b6fd-->
- **Bloque durante el entrenamiento:** Antes de aplicar ReLU, se suman las salidas de tres ramas paralelas, cada una con su propia normalización por lotes.
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **Fusión para el despliegue:** Durante la inferencia, las tres ramas dentro de $\textrm{ReLU}(\cdot)$ son aplicaciones afines. Por tanto, se pueden combinar algebraicamente en una **sola convolución de $3\times 3$ con sesgo**. Así se eliminan dos ramas y dos búferes de activaciones que debían mantenerse en memoria.

<!--en:b5dc86c5-->
::: {.slide title="Los tres pasos de álgebra lineal para fusionar las ramas"}

<!--en:d4659533-->
[Incorporación algebraica de la normalización por lotes y suma de núcleos]{.kicker}

<!--en:e6870553-->
Para convertir un `RepVGGBlock` entrenado en una sola capa de $3\times 3$ con parámetros $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$, se aplican tres transformaciones exactas por canal de salida $o$:

<!--en:3cb97bb7-->
- **1. Incorporar la normalización por lotes a cada rama en modo de inferencia:** Con las estadísticas acumuladas $(\mu_o, \sigma_o^2)$ ya fijas y los parámetros $(\gamma_o, \beta_o)$, el núcleo y el sesgo resultantes son
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. Representar la convolución de $1\times 1$ y la identidad con núcleos de $3\times 3$:** Añadir al núcleo de $1\times 1$ un marco de ceros de 1 píxel de ancho. Representar la identidad del canal $o$ con un núcleo de $3\times 3$ que vale $1$ en la posición central $(i=o, 1, 1)$ y $0$ en las demás posiciones.

<!--en:d66a0b6d-->
- **3. Sumar por linealidad:** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$ y $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$.

<!--en:486821bc-->
::: {.slide title="Implementación de la fusión de ramas (`fuse_bn` y `fuse_block`)"}

<!--en:880813c7-->
[Código de fusión de ramas en RepVGG]{.kicker}

<!--en:db01073f-->
Incorporar la normalización por lotes a la convolución equivalente de $3\times 3$ de cada rama. Sumar los tres núcleos y, por separado, los tres sesgos para obtener una sola convolución.

<!--en:1f50b2a3-->
::: {.slide title="Equivalencia exacta en FP32 y riesgo de la cuantización en INT8"}

<!--en:f02f2aab-->
[Verificación del código y riesgo en el despliegue]{.kicker}

<!--en:24eda2a4-->
Se implementan `fuse_bn` y `fuse_block`, se comprueba la equivalencia en `float32` hasta el error de redondeo y se examina un riesgo de la cuantización posterior al entrenamiento.

<!--en:b18025f2-->
- **Equivalencia exacta salvo el redondeo en FP32 ($\sim 10^{-6}$):** Tras actualizar las estadísticas acumuladas y asignar valores aleatorios a $(\gamma, \beta)$, la salida de la capa fusionada de $3\times 3$ seguida de ReLU coincide con la del bloque de 3 ramas dentro de un margen de $10^{-6}$.

<!--en:e72d5886-->
- **Riesgo de la cuantización: equivalencia en FP32 $\neq$ equivalencia en INT8 (Chu et al., 2024):** El elemento central de $\hat{\mathbf{W}}_{\text{fused}}$ suma las contribuciones de tres ramas que se normalizan por separado y tienen escalas muy distintas ($\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$). Por eso, la distribución de los pesos fusionados presenta colas pesadas con valores atípicos. Al aplicar directamente la cuantización uniforme de 8 bits (256 niveles), la exactitud de RepVGG-B0 fusionada en ImageNet cae **del $75.1\%$ al $40.2\%$**. Se puede recuperar mediante el entrenamiento que tiene en cuenta la cuantización (QAT) o la regularización de las escalas de las ramas.

<!--en:09253856-->
::: {.slide title="Repaso de conceptos: ahorro con convoluciones separables por canales, costo de las puertas SE e incorporación de la normalización por lotes"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:f9fb00e6-->
Cuantificar la eficiencia de cada técnica con estos tres cálculos.

<!--en:f606a35e-->
1. **Ahorro con una convolución separable por canales de $7\times 7$:** En ConvNeXt (§{sec_convnext}), un bloque usa una convolución por canal de $7\times 7$ seguida de una convolución puntual de $1\times 1$, con $c_{\textrm{i}} = c_{\textrm{o}} = 96$ canales. ¿Por qué factor se divide el costo de una convolución densa de $7\times 7$ con $c = 96$ al sustituirla por este par?

<!--en:9b68d009-->
2. **Costo adicional de la compresión y excitación:** En una etapa con $c = 256$ canales y una resolución de $14\times 14$, comparar el número de operaciones de multiplicación y suma de una puerta SE ($r = 4$) con el de una convolución densa de $3\times 3$ ($256 \to 256$).

<!--en:c3c0d55f-->
3. **Incorporación de la normalización por lotes a mano:** En un canal de una convolución sin sesgo ($b_o = 0$), se aplica el núcleo $\mathbf{W}_o$ y luego la normalización por lotes con media móvil $\mu_o = 0.5$, varianza móvil más el término de estabilidad $\sigma_o^2 + \epsilon = 0.25$, escala $\gamma_o = 1$ y desplazamiento $\beta_o = 0$. ¿Qué núcleo $\hat{\mathbf{W}}_o$ y qué sesgo $\hat{b}_o$ se obtienen tras la fusión?

<!--en:557b98b6-->
**Respuestas:**

<!--en:81bc8be9-->
1. El cociente entre el costo separable y el denso es $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$. Por tanto, **el costo se reduce por un factor de $32.4\times$** (el factor se acerca a $49\times$ a medida que aumenta $c_{\textrm{o}}$).

<!--en:968327b3-->
2. **Puerta SE:** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ MAC (sobre un vector de tamaño espacial $1\times 1$ tras el pooling). **Convolución densa de $3\times 3$:** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ MAC. La puerta SE añade solo un **$0.028\%$** al costo aritmético.

<!--en:730748a7-->
3. El factor de escala es $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$. Por tanto, $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$ y $\hat{b}_o = 0 + 2(0 - 0.5) = -1$.

<!--en:75d81987-->
::: {.slide title="Resumen: puntos clave sobre las redes convolucionales eficientes"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:a8e09fc7-->
| Técnica | Forma matemática o estructural | Ganancia de eficiencia y limitación práctica |

<!--en:88758c7b-->
| **Convolución separable por canales** | Convolución por canal de $k\times k$ ($g=c_{\textrm{i}}$) + convolución puntual de $1\times 1$ ($c_{\textrm{i}}\to c_{\textrm{o}}$) | Tanto el número de pesos como el de MAC se reducen a una fracción $1/c_{\textrm{o}} + 1/k^2$ del valor de la convolución densa ($\approx 1/9$ para $3\times 3$), pero el paso por canal tiene baja intensidad aritmética ($9$ MAC por lectura) |

<!--en:5c41767d-->
| **Cuello de botella invertido (MBConv)** | Flujo residual estrecho ($c$) $\to$ convolución de $1\times 1$ ($tc$) $\to$ $\text{DW } 3\times 3$ ($tc$) $\to$ proyección lineal de $1\times 1$ ($c$) | Mantiene pocos canales en los tensores que se guardan en la SRAM entre bloques. Omite la ReLU final para evitar el colapso del rango en el cuello de botella estrecho |

<!--en:256d7589-->
| **Escalado compuesto** | Escalado según $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ con $\alpha\beta^2\gamma^2 \approx 2$ | Equilibra a la vez el campo receptivo, la capacidad de representar características y el nivel de detalle de la imagen (EfficientNet) |

<!--en:62f9a8b9-->
| **Compresión y excitación (SE)** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | Atención global por canal con $2c^2/r$ pesos y un costo adicional en FLOP de $<0.1\%$ |

<!--en:cd2f0df5-->
| **Reparametrización de RepVGG** | Incorporar $\textrm{BN}$ a cada una de las ramas ($3\times 3, 1\times 1, \mathbf{I}$) y sumarlas en una sola convolución de $3\times 3$ | Las ramas múltiples facilitan el entrenamiento y el camino único acelera la inferencia en FP32. La cuantización en INT8 requiere controlar la escala de cada rama |
