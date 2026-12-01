<!--en:6e254baa-->
# LeNet

<!--en:629af925-->
Ya conocemos todos los componentes de una red neuronal convolucional (en inglés, convolutional neural network, CNN): las capas convolucionales (:numref:`sec_conv_layer`), el relleno (en inglés, padding) y el stride (:numref:`sec_padding`), los múltiples canales (:numref:`sec_channels`) y el pooling (:numref:`sec_pooling`). Combinemos estos componentes en un clasificador de imágenes completo y pongamos a prueba nuestros argumentos anteriores. ¿Se obtienen mejores resultados que con un perceptrón multicapa (en inglés, multilayer perceptron, MLP) estándar si se respeta la estructura espacial bidimensional?

<!--en:59500680-->
El modelo de referencia es el MLP de la :numref:`sec_mlp-implementation`, que alcanza una exactitud de validación de aproximadamente el 87 % en Fashion-MNIST tras 30 épocas. El MLP aplana cada imagen y la convierte en 784 números sin orden espacial (:numref:`sec_why-conv`). En cambio, una CNN conserva la cuadrícula de píxeles y aplica el mismo núcleo (en inglés, kernel) local en todas las posiciones para cada filtro. Para comparar las dos arquitecturas en condiciones equivalentes, entrenamos la CNN con la misma pérdida de entropía cruzada, el mismo optimizador de descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) y el mismo límite de 30 épocas. Una sola cifra de exactitud nunca ofrece una visión completa. Por eso también examinaremos los filtros que aprende la primera capa convolucional. Para comprobar de dónde proviene la ventaja de la CNN, haremos un experimento controlado con la misma permutación de píxeles en todas las imágenes.

<!--en:87a8f03e-->
La arquitectura que implementamos se llama *LeNet* en honor a Yann LeCun, quien la desarrolló junto con colegas de AT&T Bell Labs para reconocer dígitos manuscritos :cite:`LeCun.Bottou.Bengio.ea.1998`. LeNet fue la culminación de una década de investigación que comenzó con una de las primeras redes convolucionales que se entrenaron de extremo a extremo mediante retropropagación (en inglés, backpropagation) :cite:`LeCun.Boser.Denker.ea.1989`. En 1998, LeNet-5 ya alcanzaba tasas de error inferiores al 1 % en el reconocimiento de dígitos manuscritos y competía con las máquinas de vectores de soporte, que dominaban el aprendizaje automático en aquella época. Se usaron variantes de LeNet en sistemas comerciales para leer importes manuscritos en cheques bancarios y en depósitos en cajeros automáticos. LeNet ofreció una de las primeras pruebas convincentes de que una red entrenada de extremo a extremo podía sustituir a los pipelines de visión diseñados minuciosamente a mano.

<!--en:83a13027-->
## La arquitectura de LeNet

<!--en:3c5b9eb4-->
Como muestra la :numref:`img_lenet`, en LeNet se distinguen dos etapas. La primera es un *codificador convolucional* (en inglés, convolutional encoder) con dos bloques convolucionales. Le sigue un *cabezal de clasificación denso* (en inglés, dense classification head) de tres capas totalmente conectadas.

<!--en:b734da0c-->
![Flujo de datos en LeNet al procesar una imagen de Fashion-MNIST de $28\times28$, con los mapas de características dibujados a escala. Cada ventana sombreada produce la unidad oscura que señala en la capa siguiente. Las tres capas totalmente conectadas tienen 120, 84 y 10 salidas.](../img/lenet.svg)

<!--en:9c8ccaf1-->
Cada bloque convolucional combina una capa convolucional de $5\times5$ y una activación sigmoide con una capa de average pooling de $2\times2$ con stride 2. La primera capa convolucional produce 6 canales y la segunda produce 16.

<!--en:e1eac88f-->
La salida del codificador tiene la forma `(batch_size, channels, height, width)`, con el eje de canales antes de los ejes espaciales.

<!--en:faa798a0-->
La salida del codificador tiene la forma `(batch_size, height, width, channels)`, con el eje de canales después de los ejes espaciales.

<!--en:2385e032-->
Para conectar el codificador convolucional al bloque denso, aplanamos los mapas de características espaciales (en inglés, spatial feature maps) de cada ejemplo en un solo vector. Así obtenemos una matriz bidimensional con una fila por cada ejemplo del minilote (en inglés, minibatch). A continuación, el vector pasa por tres capas totalmente conectadas. Las dos primeras tienen 120 y 84 unidades ocultas, respectivamente. La tercera produce 10 logits de salida, uno por clase, como en la regresión softmax.

<!--en:918076a4-->
Usamos la versión de LeNet-5 habitual en la enseñanza, que reproduce la arquitectura histórica con algunas simplificaciones. Conserva tanto la alternancia entre convoluciones y pooling de la red de 1998 como las anchuras de sus capas (6, 16, 120 y 84). Las simplificaciones afectan a detalles que hoy rara vez se usan, como la activación $\tanh$ escalada, los factores de escala y los sesgos entrenables del pooling, las conexiones dispersas entre los canales de las dos convoluciones y las unidades de salida con funciones de base radial. En el código aún se aprecia un detalle histórico. La LeNet-5 original recibía entradas de $32\times32$. Las imágenes de los dígitos de MNIST son de $28\times28$. En el artículo de 1998, los autores añadieron dos píxeles de fondo a cada lado para que los trazos cercanos al borde de un dígito quedaran dentro de los campos receptivos de los detectores de características de las capas superiores. Los dos píxeles de relleno de la primera capa convolucional cumplen la misma función y la primera convolución de $5\times5$ vuelve a producir una salida de $28\times28$.

<!--en:0d5281e2-->
Antes de definir la red, escribimos `init_cnn` para aplicar la inicialización uniforme de Xavier a todos los pesos de las capas convolucionales y lineales (:numref:`subsec_xavier`).

<!--en:a66f8205-->
Con los frameworks modernos de aprendizaje profundo, para construir `LeNet` basta un solo bloque `Sequential`. El bloque `self.net` encadena las dos etapas de convolución y pooling con las tres capas totalmente conectadas. Inicializamos todos los sesgos en cero.

<!--en:f459d050-->
## Formas de salida de las capas

<!--en:b0274796-->
Un solo valor de relleno incorrecto o la omisión de una capa de aplanamiento cambia la forma de todos los tensores posteriores. Por eso conviene comprobar las formas intermedias antes de empezar el entrenamiento. La :numref:`img_lenet_vert` representa LeNet con una notación compacta e indica la forma esperada del tensor en cada transición entre capas. Para comprobar que la implementación coincide con el diagrama, pasamos por el modelo un tensor de prueba de $28 \times 28$ con un solo canal e imprimimos la forma de salida de cada capa. Definimos esta comprobación como método `layer_summary` de `d2l.Classifier` para reutilizarla con arquitecturas más profundas en el capítulo siguiente.

<!--en:1867a293-->
![LeNet en notación compacta. Junto a cada flecha se indica la forma del tensor correspondiente en el formato canales@altura×anchura.](../img/lenet-vert.svg)

<!--en:2122c23a-->
Las formas que imprime el código coinciden exactamente con las de la :numref:`img_lenet_vert` y siguen las reglas de la :numref:`sec_padding` para calcular la forma de la salida. Un núcleo de $5\times5$ sin relleno reduce en 4 tanto la altura como la anchura. La primera capa convolucional añade 2 píxeles de relleno por lado para conservar la resolución de $28\times28$. La segunda no usa relleno y reduce la resolución de $14\times14$ a $10\times10$. Cada capa de average pooling de $2\times2$ reduce a la mitad ambas dimensiones espaciales ($28 \to 14$ y $10 \to 5$). A su vez, el número de canales pasa de 1 a 6 y luego a 16. Así, el codificador sacrifica resolución espacial a cambio de representaciones más ricas de las características. Al aplanar el tensor final de $16 \times 5 \times 5$, obtenemos un vector de dimensión 400 que el bloque denso comprime progresivamente hasta obtener 10 logits, uno por clase.

<!--en:f6e676b8-->
## Parámetros y operaciones de multiplicación y suma

<!--en:713fe72e-->
Una vez comprobada la forma de la salida de cada capa, podemos calcular tanto la memoria que ocupan los parámetros como el costo aritmético. Como vimos en la :numref:`subsec_multi-output-channels`, una capa convolucional con $c_\textrm{i}$ canales de entrada, $c_\textrm{o}$ canales de salida y un núcleo de $k\times k$ almacena $c_\textrm{i} c_\textrm{o} k^2$ pesos y $c_\textrm{o}$ sesgos. La capa reutiliza cada peso una vez por posición espacial de la salida. En cambio, una capa totalmente conectada usa cada peso una sola vez por ejemplo. La :numref:`tab_lenet_cost` desglosa estas cifras por capa para LeNet.

<!--en:2bc4477b-->
:Número de parámetros de cada capa de LeNet y número de operaciones de multiplicación y suma por ejemplo. Las capas de pooling y de activación no tienen parámetros.

<!--en:ca5784dc-->
| capa | salida | parámetros | operaciones de multiplicación y suma |

<!--en:bc4602f5-->
| convolución de $5\times5$, de 1 a 6 canales | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |

<!--en:6c059c52-->
| convolución de $5\times5$, de 6 a 16 canales | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |

<!--en:8d330626-->
| totalmente conectada, de 400 a 120 unidades | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |

<!--en:bcec0073-->
| totalmente conectada, de 120 a 84 unidades | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |

<!--en:26c8e770-->
| totalmente conectada, de 84 a 10 unidades | 10 | $840 + 10 = 850$ | $840$ |

<!--en:4dfec91a-->
| total | | $61{,}706$ | $416{,}520$ |

<!--en:12fbcf12-->
El desglose muestra una marcada diferencia entre la distribución de la memoria y la del cálculo, habitual en el diseño de las CNN. Las dos capas convolucionales contienen solo el 4 % de los parámetros de LeNet, pero efectúan el 86 % de las operaciones de multiplicación y suma porque usan cada peso del núcleo en todas las posiciones de la cuadrícula. En cambio, la primera capa totalmente conectada concentra por sí sola el 78 % de los parámetros y efectúa solo el 12 % de las operaciones aritméticas. El MLP que usamos antes con Fashion-MNIST tiene 203 530 parámetros y efectúa unas 203 000 operaciones de multiplicación y suma por imagen. LeNet usa menos de un tercio de esos parámetros y efectúa aproximadamente el doble de cálculos.

<!--en:4723154f-->
## Entrenamiento

<!--en:775533ff-->
Al igual que con el MLP, entrenamos LeNet durante 30 épocas mediante SGD con minilotes para minimizar la pérdida de entropía cruzada. Usamos minilotes de 128 ejemplos, la mitad de los 256 que usamos con el MLP. Sin embargo, la tasa de aprendizaje es un hiperparámetro que debemos cambiar considerablemente. La derivada de la activación sigmoide nunca supera $1/4$ (:numref:`subsec_activation-functions`). Por eso, las cuatro sigmoides sucesivas atenúan los gradientes que se retropropagan hasta la primera capa convolucional. Con la tasa de aprendizaje de 0.1 del MLP, el entrenamiento avanza muy despacio. La exactitud de validación se mantiene cerca del nivel del azar durante las primeras dos a cuatro épocas. Tras 10 épocas, apenas alcanza el 73 % aproximadamente. Por tanto, elevamos la tasa de aprendizaje a 2.0. Elegimos el factor de veinte mediante pruebas empíricas para compensar la menor magnitud de los gradientes.

<!--en:ffc3de5f-->
Como en la :numref:`subsec_device_aware_trainer`, `d2l.Trainer` ejecuta automáticamente el entrenamiento en una GPU cuando hay una disponible.

<!--en:b2055964-->
Tras 30 épocas, LeNet alcanza una exactitud de validación de entre el 88 % y el 90 % aproximadamente. Supera así la del MLP, de alrededor del 87 %, pese a tener menos de un tercio de sus parámetros.

<!--en:225296ea-->
Examine también el inicio de la curva de entrenamiento. Según la inicialización aleatoria, la exactitud puede aumentar de inmediato o mantenerse durante unas épocas cerca del nivel del azar (10 %) antes de subir de golpe. En este último caso, la pérdida permanece cerca de $\ln 10 \approx 2.3$ durante la meseta inicial. En esa meseta, la red predice prácticamente la misma distribución uniforme de probabilidades para todas las imágenes. Tras el paso por cuatro capas sigmoides, los logits varían tan poco con la entrada que no permiten distinguir las clases. En uno de los ejercicios cuantificamos este desvanecimiento de la señal. Veremos reaparecer la misma meseta en el experimento de permutación de píxeles.

<!--en:3b95e448-->
### Características aprendidas

<!--en:8652eca9-->
En la regresión softmax pudimos visualizar directamente los pesos de cada clase como una imagen de $28\times28$ que servía de plantilla (:numref:`sec_softmax_scratch`). De manera similar, cada unidad oculta de un MLP asignaba pesos a posiciones fijas de la imagen (:numref:`sec_mlp-implementation`). En cambio, un núcleo convolucional no está ligado a ningún píxel concreto. Es un parche de pesos de $5\times5$ que resulta difícil interpretar por sí solo. Para entender qué ha descubierto la primera capa convolucional, empezamos por extraer de un minilote de validación una imagen de una zapatilla deportiva (clase 7) y otra de una camisa (clase 6). Reunimos las dos imágenes en un tensor `X`.

<!--en:eebfd86c-->
A continuación, pasamos `X` por la primera capa convolucional y su activación sigmoide. Extraemos los seis mapas de características de $28 \times 28$ (`maps`) y los núcleos aprendidos de $5 \times 5$ (`kernels`).

<!--en:2a6b26c1-->
Ahora podemos mostrar los seis núcleos (`kernels`) en la fila superior. Debajo colocamos las imágenes de entrada (`images`), cada una junto a sus seis mapas de características tras la sigmoide (`maps`). Ajustamos la escala de cada panel por separado, desde su valor mínimo (negro) hasta su máximo (blanco).

<!--en:84a317cb-->
En las distintas ejecuciones de entrenamiento aparecen sistemáticamente dos familias de mapas de características. Algunos canales detectan el brillo local o las regiones de primer plano y reproducen la silueta rellena de la prenda, clara sobre fondo oscuro o a la inversa. Los demás canales se activan de forma selectiva a lo largo del contorno de la prenda, en particular en el borde izquierdo o en el derecho. Al examinar sus núcleos de $5\times5$, vemos cómo lo consiguen. Las columnas claras se sitúan junto a columnas oscuras. Así, los núcleos aprendidos son variantes de varias filas del núcleo $(1, -1)$ que diseñamos a mano para detectar bordes verticales en la :numref:`subsec_edge_detection`. Antes tuvimos que proporcionar explícitamente un mapa de bordes como valor objetivo para que el descenso de gradiente aprendiera un filtro de bordes. Aquí, con solo los píxeles sin procesar de las prendas y las etiquetas de clase, LeNet descubre por sí sola que los bordes y las siluetas son características útiles para la clasificación visual. (La función concreta de cada uno de los seis canales varía de una ejecución a otra).

<!--en:4a8cca01-->
### Píxeles permutados

<!--en:b6768043-->
¿Qué importancia tiene una mejora de 1 a 3 puntos porcentuales respecto al MLP? Por sí sola, esa diferencia podría deberse al ruido. La exactitud de validación del MLP fluctúa aproximadamente un punto porcentual de una época a la siguiente (:numref:`sec_mlp-implementation`). Además, LeNet difiere del MLP en la profundidad, la función de activación y la tasa de aprendizaje. Para aislar mejor el efecto de las convoluciones, eliminamos la información que solo estas aprovechan en la comparación: la adyacencia espacial entre los píxeles. Retomemos el experimento mental de la introducción del capítulo. Elegimos al azar una permutación de las 784 posiciones de los píxeles y aplicamos esa misma permutación a todas las imágenes de entrenamiento y de validación.

<!--en:bfb39243-->
Aplicamos ahora `shuffle_pixels` con esa misma permutación `perm` a cada imagen de las particiones de entrenamiento y de validación de `data_shuffled`.

<!--en:fa4a499d-->
Al visualizar un minilote de validación de `data_shuffled`, comprobamos que la permutación de las 784 coordenadas de los píxeles destruye todos los contornos reconocibles de las prendas. A nuestros ojos, los patrones resultantes parecen puro ruido.

<!--en:ab4a5b04-->
Esta permutación no cambia el comportamiento estadístico de un MLP durante el entrenamiento. Para entender por qué, ni siquiera hace falta volver a entrenarlo. Permutar las coordenadas de entrada equivale a reordenar las filas de la primera matriz de pesos $\mathbf{W}^{(1)}$. Como inicializamos cada peso de forma independiente a partir de la misma distribución, entrenar con los píxeles permutados es estadísticamente idéntico a entrenar con las imágenes originales. En ambos casos se obtiene una exactitud de alrededor del 87 %. En LeNet, en cambio, la permutación destruye la localidad espacial. Cada núcleo de $5\times5$ lee ahora 25 píxeles dispersos al azar por la imagen original de la prenda. Volvamos a entrenar LeNet con el conjunto de datos de píxeles permutados y exactamente la misma configuración. Representemos juntas las dos curvas de validación para compararlas.

<!--en:8e6425cd-->
En una ejecución típica con los píxeles permutados, la exactitud de LeNet cae varios puntos porcentuales y queda aproximadamente entre el 85 % y el 86 %. Así, iguala la exactitud del MLP o queda ligeramente por debajo. Cuando se destruyen las relaciones de vecindad entre los píxeles, desaparece la ventaja de LeNet sobre el MLP. Esto confirma que esa ventaja proviene directamente del sesgo inductivo convolucional (en inglés, convolutional inductive bias).

<!--en:313a1350-->
También aquí puede reaparecer, de forma igualmente impredecible, la meseta inicial en la que la exactitud se mantiene al nivel del azar. Con los píxeles en su orden original, la meseta rara vez dura más de unas pocas épocas. Con los píxeles permutados, una inicialización desfavorable puede mantener la exactitud cerca del nivel del azar durante gran parte de las 30 épocas de entrenamiento y reducir aún más la exactitud final. Esta inestabilidad tiene su origen en las cuatro activaciones sigmoides apiladas. Incluso en las ejecuciones en las que LeNet sale de la meseta de inmediato, su exactitud con los píxeles permutados nunca supera la del MLP.

<!--en:eab348fa-->
Por último, volvamos a los principios de simetría de la :numref:`sec_why-conv` para ver cómo se aplican a LeNet. En un clasificador de imágenes ideal, las capas que extraen características serían estrictamente equivariantes a traslaciones y la salida sería estrictamente invariante a traslaciones. LeNet solo se aproxima a estas dos propiedades. Las convoluciones con relleno rompen la equivarianza cerca del borde de la imagen. El pooling solo absorbe los desplazamientos que se mantienen dentro de un bloque de pooling (:numref:`sec_pooling`). Tras el aplanamiento de los mapas finales de $5\times5$, la capa densa asigna pesos distintos a cada posición espacial. Por tanto, la tolerancia de LeNet a los desplazamientos es parcial. Basta para Fashion-MNIST, donde cada prenda está bien centrada, pero resulta insuficiente para escenas sin restricciones.

<!--en:783e6248-->
En conjunto, los dos experimentos demuestran que una CNN puede igualar e incluso superar la exactitud de un MLP con menos de un tercio de sus parámetros. Esto se debe precisamente a la compartición de pesos (en inglés, weight sharing), que permite a cada núcleo aprender un patrón visual local una sola vez y detectarlo en cualquier punto de la cuadrícula. En imágenes tan pequeñas como las de $28\times28$, esta eficiencia supone una ventaja modesta. En las fotografías de resolución del orden del megapíxel que vimos en la :numref:`sec_why-conv`, una sola capa densa requiere mil millones de pesos. A esa escala, el mismo principio determina si es viable construir el modelo. El siguiente reto es conseguir que las redes convolucionales profundas sean *fáciles de entrenar* a gran escala. La convergencia lenta e irregular de LeNet con sus cuatro capas sigmoides ya da una idea de por qué las arquitecturas modernas tuvieron que ir mucho más allá del diseño de 1998.

<!--en:30ac03ff-->
## Resumen

<!--en:48f23353-->
LeNet combina un codificador convolucional con un cabezal de clasificación de tres capas totalmente conectadas. A medida que el codificador reduce la resolución espacial, aumenta el número de canales. Las capas convolucionales contienen solo el 4 % de los parámetros, pero ejecutan el 86 % de las operaciones de multiplicación y suma. La primera capa densa, por sí sola, concentra el 78 % de los parámetros. Al igual que el MLP de la :numref:`sec_mlp-implementation`, LeNet se entrena con SGD durante 30 épocas. Con menos de un tercio de los parámetros del MLP, LeNet alcanza en Fashion-MNIST una exactitud de validación de entre el 88 % y el 90 % aproximadamente, frente a cerca del 87 % del MLP. LeNet aprende automáticamente filtros de siluetas y de bordes verticales solo a partir de las etiquetas de clase. Al aplicar la misma permutación de píxeles a todas las imágenes, esa ventaja desaparece. Así podemos atribuirla a la localidad espacial. A su vez, propagar los gradientes a través de cuatro capas sigmoides exige una tasa de aprendizaje mucho mayor (2.0 en vez de 0.1) y provoca mesetas impredecibles al inicio del entrenamiento.

<!--en:c044f774-->
El esquema de codificador y cabezal sigue siendo fundamental, aunque desde entonces se han modernizado casi todos los componentes de LeNet. Las activaciones ReLU sustituyeron a las sigmoides. El max pooling y las convoluciones con stride sustituyeron al average pooling. El global average pooling seguido de una sola capa lineal reemplazó a los cabezales densos con muchos parámetros. Las capas de normalización estabilizaron el entrenamiento de las redes profundas. En el próximo capítulo, comenzaremos con AlexNet (:numref:`sec_alexnet`) y examinaremos estos avances uno por uno a medida que pasemos a redes de mayor profundidad, anchura y resolución.

<!--en:2294243a-->
## Ejercicios

<!--en:13b58d32-->
1. [code] **Componentes modernos.** Vuelva a entrenar `LeNet` con los cambios que se indican a continuación y la configuración de entrenamiento de esta sección. Compare la exactitud de validación de cada variante tras 30 épocas con la de `LeNet`.
    1. Sustituya el average pooling por max pooling.
    1. Sustituya las activaciones sigmoides por ReLU. Si la pérdida diverge o la exactitud se mantiene al nivel del azar, reduzca la tasa de aprendizaje hasta que la red aprenda e indique qué tasa utilizó.
    1. Aplique ambos cambios a la vez y llame al resultado LeNet modernizada. ¿Cuál de los dos cambios explica la mayor parte de la diferencia de exactitud?
    1. ● Con los pesos iniciales de cada modelo, mida tanto para `LeNet` como para la LeNet modernizada la norma del gradiente de la pérdida respecto al primer núcleo convolucional y la desviación estándar de los logits entre los ejemplos de un minilote. En la :numref:`subsec_xavier`, la deducción de la inicialización de Xavier parte de dos supuestos: las entradas tienen media cero y las transformaciones son lineales. Use la media de la salida de la sigmoide y su pendiente $\sigma'(0) = 1/4$ para explicar las mediciones, la tasa de aprendizaje que necesita `LeNet` y por qué la exactitud puede mantenerse al nivel del azar durante las primeras épocas de entrenamiento.
   :exlabel:`ex_lenet-modern-components`

<!--en:01889a98-->
2. [code] **MNIST original.** Escriba una clase de datos `MNIST` a partir de `d2l.FashionMNIST`. Entrene con esos datos tanto `LeNet` como el MLP de la :numref:`sec_mlp-implementation`, con la configuración que usa cada modelo para Fashion-MNIST. :citet:`LeCun.Bottou.Bengio.ea.1998` obtuvieron una tasa de error de prueba inferior al 1 % con LeNet-5 en MNIST.
    1. Compare la tasa de error de validación de `LeNet` con esa cifra. Ambas tasas se miden sobre las mismas imágenes porque, al igual que en Fashion-MNIST, usamos el conjunto de prueba oficial como conjunto de validación.
    1. Para cada conjunto de datos, calcule la diferencia y el cociente entre las tasas de error de validación de las dos redes. En la :numref:`sec_fashion_mnist` se afirma que con MNIST las diferencias entre clases de modelos son menos visibles. ¿Respalda cada una de las dos medidas esta afirmación?

<!--en:acca566c-->
3. [code] **Mapas de características de capas más profundas.** En esta sección representamos los mapas de características de la primera capa convolucional.
    1. Muestre los 16 mapas de características de la segunda capa convolucional de `LeNet` ya entrenada, tras aplicar la sigmoide. Use imágenes de validación de dos clases que se confundan con facilidad, por ejemplo, suéteres y abrigos. ¿Todavía puede identificar a qué responde un canal? ¿Qué canales muestran las mayores diferencias entre las dos clases?
    1. Entrene la LeNet modernizada del ejercicio :exref:`ex_lenet-modern-components` y mida la activación máxima de cada una de sus dos capas convolucionales después de la ReLU. Haga la medición con imágenes de validación de Fashion-MNIST, con fotos fuera de distribución, por ejemplo, de un gato o de un automóvil, y con ruido aleatorio de distribución uniforme. Convierta cada foto en una imagen de $28 \times 28$ en escala de grises y mantenga los valores de todas las entradas en $[0, 1]$, el intervalo de valores de píxel de `d2l.FashionMNIST`. ¿Los máximos de las fotos y del ruido quedan dentro del intervalo observado en las imágenes de validación o claramente fuera de él?

<!--en:6490782e-->
4. [code] **Prendas desplazadas.** En esta sección vimos por qué `LeNet` solo tolera parcialmente los desplazamientos.
    1. Desplace cada imagen de validación uno, dos y cuatro píxeles hacia la derecha y rellene con ceros las columnas que queden vacías. Mida la exactitud de validación de `LeNet` ya entrenada en cada conjunto de imágenes desplazadas. ¿Qué desplazamientos tolera la red? Relacione los resultados con las dos capas de pooling y con el cabezal denso.
    1. Explique por qué entrenar `LeNet` con copias desplazadas de las imágenes de entrenamiento puede mejorar la exactitud en imágenes de validación desplazadas, aunque las capas convolucionales compartan los pesos en todas las posiciones.

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    capítulo 6.*

<!--en:f636dc67-->
5. [code] **El cabezal denso.** ● La :numref:`tab_lenet_cost` muestra que la primera capa totalmente conectada contiene el 78 % de los parámetros de LeNet.
    1. Sustituya todo el cabezal denso, desde la capa de aplanamiento hasta la de salida, por global average pooling seguido de una sola capa lineal con 16 entradas y 10 salidas. ¿Cuántos parámetros tiene ahora la red? Antes de entrenarla, prediga si la exactitud de validación cambiará en más de un punto porcentual respecto a la de `LeNet`. Luego vuelva a entrenar la red y compare el resultado con su predicción.
    1. Como alternativa, aplane la salida convolucional y conecte el vector de dimensión 400 directamente a una capa de salida lineal con diez unidades. ¿Cuántos parámetros tiene esta red? Vuelva a entrenarla y compare las exactitudes de los dos cabezales reducidos entre sí y con su predicción. ¿Qué indica esta comparación sobre dónde se aprovecha la capacidad de LeNet?

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    capítulo 6.*

<!--en:882b13af-->
[Discusiones](https://d2l.discourse.group/t/73)

<!--en:c3a0473c-->
[Discusiones](https://d2l.discourse.group/t/74)

<!--en:5d436cd1-->
[Discusiones](https://d2l.discourse.group/t/275)

<!--en:65c2bcd0-->
[Discusiones](https://d2l.discourse.group/t/18000)

<!--en:d77a1722-->
Redes neuronales convolucionales (LeNet)<br>**codificador convolucional · cabezal denso · reparto de parámetros y operaciones de punto flotante por capa · filtros aprendidos · prueba de permutación de píxeles**

<!--en:492c0a27-->
::: {.slide title="Comparación entre una CNN que conserva la estructura espacial y un MLP que aplana la entrada"}

<!--en:81cd2726-->
[Motivación y benchmark de Fashion-MNIST]{.kicker}

<!--en:c4ed34fa-->
- **MLP del capítulo §{num:chap_perceptrons} ($784 \to 256 \to 10$):** Aplana las imágenes de $28 \times 28$ y, con **$203{,}530$ parámetros**, alcanza una exactitud de validación de $\approx 87\%$.

<!--en:b1c34e5d-->
- **CNN espacial LeNet-5:** Conserva la localidad en 2D y comparte los núcleos de $5 \times 5$ entre todas las posiciones. Alcanza una exactitud de validación de **$\approx 88\text{--}90\%$** con **$3.3\times$ menos parámetros** ($61{,}706$).

<!--en:8759dcc1-->
- **Experimento controlado:** Se aplica la misma permutación de píxeles a todas las imágenes para aislar el efecto del sesgo inductivo espacial. La permutación reordena las 784 posiciones de cada imagen.

<!--en:e50f452a-->
::: {.slide title="Arquitectura de LeNet: codificador y cabezal denso"}

<!--en:c5f70411-->
[Dos bloques convolucionales seguidos de tres capas densas]{.kicker}

<!--en:22a096cd-->
LeNet consta de un **codificador convolucional**, que reduce la resolución espacial ($28 \to 14 \to 10 \to 5$) y aumenta el número de canales ($1 \to 6 \to 16$), y de un **cabezal de clasificación denso** ($400 \to 120 \to 84 \to 10$):

<!--en:bb36daae-->
- **Bloque convolucional 1:** Convolución de $5 \times 5$ ($1 \to 6$ canales, $p=2, s=1$) $\to$ sigmoide $\to$ average pooling de $2 \times 2$ ($s=2$)

<!--en:04c80968-->
- **Bloque convolucional 2:** Convolución de $5 \times 5$ ($6 \to 16$ canales, $p=0, s=1$) $\to$ sigmoide $\to$ average pooling de $2 \times 2$ ($s=2$)

<!--en:11db2e6e-->
- **Cabezal denso:** Aplanar ($16 \times 5 \times 5 = 400$) $\to$ capa densa ($120$) $\to$ sigmoide $\to$ capa densa ($84$) $\to$ sigmoide $\to$ capa densa ($10$)

<!--en:307e5639-->
::: {.slide title="LeNet-5 original (1998) frente a la versión didáctica de LeNet"}

<!--en:9b1af922-->
[Por qué la primera capa usa un relleno de p = 2 en imágenes de 28×28]{.kicker}

<!--en:fcb91f01-->
- **Relleno de $p = 2$ en Conv1:** Amplía las imágenes de Fashion-MNIST de $28 \times 28$ a $32 \times 32$ para reproducir la cuadrícula de entrada de $32 \times 32$ del artículo de 1998.

<!--en:7781f7c1-->
- **Operaciones simplificadas:** Se usa la sigmoide estándar $\sigma(x)$ y se aplica average pooling de $2 \times 2$ sin parámetros. En Conv2, cada canal de entrada se conecta con cada canal de salida ($6 \to 16$). Una salida lineal con función softmax y pérdida de entropía cruzada sustituye a las unidades de base radial euclidianas.

<!--en:bacd5e5b-->
::: {.slide title="Implementación de LeNet como módulo secuencial"}

<!--en:e3a9c3b8-->
[Inicialización uniforme de Xavier para los pesos y apilamiento secuencial de capas]{.kicker}

<!--en:e20fcc30-->
Se inicializan todos los pesos con el método de Xavier y se apilan el codificador y el cabezal denso en un único bloque `Sequential`:

<!--en:b6da03f3-->
::: {.slide title="Formas de los tensores a lo largo de LeNet" layout="tall-output"}

<!--en:4f849f5f-->
[Menor resolución espacial y más canales, capa por capa]{.kicker}

<!--en:dc839126-->
::: {.slide title="Distribución de los parámetros y las operaciones de punto flotante por capa"}

<!--en:6b0789e3-->
[Asimetría fundamental entre memoria y cálculo en las CNN]{.kicker}

<!--en:6fe2c2f9-->
- **Convoluciones ($4.2\%$ de los parámetros, $85.9\%$ de las operaciones de multiplicación y acumulación):** Conv1 ($156$ parámetros) y Conv2 ($2{,}416$ parámetros) reutilizan cada peso en $784$ y $100$ posiciones espaciales, respectivamente ($357{,}600$ MAC en total).

<!--en:b2f786a6-->
- **Cabezal denso ($95.8\%$ de los parámetros, $14.1\%$ de las MAC):** `Dense1` ($400 \to 120$) contiene **el $78\%$ de todos los parámetros** ($48{,}120$), pero se ejecuta una sola vez por imagen.

<!--en:0cef38df-->
::: {.slide title="El problema del desvanecimiento del gradiente con cuatro sigmoides"}

<!--en:4f83174a-->
[Por qué LeNet necesita una tasa de aprendizaje de 2.0 frente a la de 0.1 del MLP]{.kicker}

<!--en:e11c7a95-->
- **Cota superior de la derivada $\sigma'(x) \le \tfrac{1}{4}$:** En el gradiente de Conv1 intervienen cuatro factores $\sigma'$ cuyo producto es como máximo $(1/4)^4 = 1/256$.

<!--en:2080985e-->
- **Meseta inicial de la pérdida en $\ln 10 \approx 2.30$:** Las salidas de las sigmoides se concentran cerca de $0.5$, lo que reduce mucho la varianza de los logits al inicio del entrenamiento.

<!--en:3ff26384-->
- **Compensación:** La versión clásica de LeNet necesita una tasa de aprendizaje $\eta = 2.0$ ($20\times$ la tasa del MLP con ReLU, $\eta = 0.1$).

<!--en:0a3764ba-->
::: {.slide title="Entrenamiento de LeNet con Fashion-MNIST"}

<!--en:07c0ec53-->
[30 épocas de SGD con minilotes (tamaño del lote 128, lr = 2.0)]{.kicker}

<!--en:7679eaff-->
- **Trayectoria:** Según la inicialización, la pérdida puede mantenerse en $\mathcal{L} \approx 2.30$ durante unas pocas épocas o no presentar meseta inicial. La exactitud de validación alcanza **$\approx 88\text{--}90\%$** con $3.3\times$ menos parámetros que el MLP.

<!--en:57cf3c2b-->
::: {.slide title="Extracción de núcleos y mapas de características de la primera capa"}

<!--en:b780b779-->
[Respuesta de Conv1 a una zapatilla deportiva y una camisa del conjunto de validación]{.kicker}

<!--en:dbb9208b-->
Una capa densa aprende plantillas globales de $28 \times 28$, mientras que Conv1 aprende seis núcleos locales de $5 \times 5$. Para ver qué detecta cada canal, se extraen los $6$ núcleos aprendidos de $5 \times 5$ junto con sus mapas de características de $28 \times 28$, obtenidos tras la sigmoide para las imágenes de una zapatilla deportiva y una camisa:

<!--en:056731f1-->
::: {.slide title="Visualización de los filtros de bordes y siluetas aprendidos por LeNet"}

<!--en:22ed13d5-->
[Aprendizaje de detectores de bordes orientados solo con etiquetas de clase]{.kicker}

<!--en:443367df-->
::: {.slide title="Experimento controlado: prueba de permutación de píxeles"}

<!--en:942bfcb7-->
[Pérdida de la adyacencia espacial al aplicar la misma permutación aleatoria de píxeles a todas las imágenes]{.kicker}

<!--en:b2578795-->
- **Invariancia del MLP:** Por la igualdad $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$, permutar los píxeles equivale a reordenar las filas de la matriz de pesos. Como al inicio las filas son independientes e idénticamente distribuidas, la exactitud tras el entrenamiento sigue en torno al mismo valor ($\approx 87\%$).

<!--en:710cd6d1-->
- **Pérdida de la localidad en la CNN:** Cada ventana de $5 \times 5$ lee 25 píxeles dispersos en la imagen original.

<!--en:4b2870ea-->
::: {.slide title="Visualización de prendas de Fashion-MNIST con los píxeles permutados"}

<!--en:8561407b-->
[Mismo contenido de información, sin geometría local]{.kicker}

<!--en:e6fdf370-->
Cada imagen conserva exactamente las mismas 784 intensidades de píxel. El nuevo orden de las coordenadas es común a todas las imágenes, pero a simple vista cada una parece puro ruido blanco:

<!--en:39c8f583-->
::: {.slide title="Píxeles en orden original frente a píxeles permutados: el supuesto de localidad espacial"}

<!--en:a08e4c47-->
[Reentrenamiento de LeNet en Fashion-MNIST con píxeles permutados]{.kicker}

<!--en:8a230a85-->
::: {.slide title="Píxeles en orden original frente a píxeles permutados: el supuesto de localidad espacial (cont.)"}

<!--en:a08e4c47-2-->
[Reentrenamiento de LeNet en Fashion-MNIST con píxeles permutados]{.kicker}

<!--en:2338f6dd-->
- **Efecto aislado del sesgo inductivo:** Al destruir la localidad espacial en 2D, la exactitud de LeNet cae $3\text{--}4$ puntos porcentuales ($\approx 85\text{--}86\%$) y desaparece su ventaja sobre el MLP.

<!--en:e114d365-->
::: {.slide title="Límites de la invariancia de LeNet a las traslaciones"}

<!--en:7de759d8-->
[Efectos de borde, bloques locales de pooling y cabezal denso con entrada aplanada]{.kicker}

<!--en:66464491-->
- **1. Relleno en los márgenes:** Un desplazamiento cerca del borde de la imagen cambia el número de ceros que abarca el núcleo de Conv1 ($p=2$).

<!--en:98278698-->
- **2. Bloques locales de pooling:** La salida del average pooling de $2 \times 2$ cambia bruscamente cada vez que un pico cruza el límite de un bloque.

<!--en:8b5d249d-->
- **3. Cabezal denso con entrada aplanada ($400 \to 120$):** Asigna pesos distintos a cada posición de la cuadrícula de $5 \times 5$.

<!--en:a07c408a-->
::: {.slide title="Treinta años de evolución: de LeNet a las CNN modernas"}

<!--en:68b00a4d-->
[Mismo esquema de codificador y cabezal, con componentes modernizados]{.kicker}

<!--en:749d9fe0-->
- **Propagación de la señal:** Las CNN modernas sustituyen la sigmoide y la inicialización de Xavier por **ReLU/GELU, inicialización de He, BatchNorm/LayerNorm y conexiones de salto residuales**. Así eliminan la atenuación del gradiente por el factor $(1/4)^L$.

<!--en:f466586f-->
- **Submuestreo y cabezal:** Las convoluciones con stride 2 sustituyen al average pooling y el **global average pooling** sustituye al cabezal denso de 3 capas.

<!--en:65ec60bc-->
::: {.slide title="Repaso de conceptos: arquitectura y costo de LeNet"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:99d3198b-->
- **1. Cabezal con global average pooling:** Se sustituye `Flatten + 3 Dense` ($59{,}134$ parámetros) por global average pooling (GAP, $16 \times 5 \times 5 \to 16$) seguido de una capa lineal de $16 \to 10$ unidades ($170$ parámetros). Así, el número total de parámetros de LeNet se reduce por un factor de $22.5\times$ ($61{,}706 \to 2{,}742$).

<!--en:16a674c6-->
- **2. Por qué reducir la tasa de aprendizaje con ReLU:** ReLU tiene pendiente unitaria ($\sigma' = 1$ para $x>0$). Desaparecen los cuatro factores $\sigma' \le \tfrac{1}{4}$, por lo que el entrenamiento diverge con $\eta = 2.0$.

<!--en:de9914b4-->
::: {.slide title="Resumen y puntos clave: el MLP frente a LeNet"}

<!--en:c686688d-->
[Síntesis de la sección y del capítulo]{.kicker}

<!--en:f04be9cc-->
| Métrica o componente | MLP del capítulo §{num:chap_perceptrons} ($784 \to 256 \to 10$) | LeNet clásica (arquitectura de 1998) | CNN modernas (avance del capítulo §{num:chap_modern_cnn}) |

<!--en:57607b42-->
| **Parámetros** | $203{,}530$ ($98.6\%$ en la capa 1) | **$61{,}706$** ($4.2\%$ en las capas convolucionales y $95.8\%$ en las densas) | Cuellos de botella y cabezal con global average pooling |

<!--en:9bb9d68b-->
| **Operaciones de multiplicación y suma por imagen** | $\approx 203{,}000$ | **$416{,}520$** ($85.9\%$ en las capas convolucionales) | Las capas convolucionales espaciales concentran la mayoría de las operaciones |

<!--en:ba7a8c1b-->
| **Activación y tasa de aprendizaje** | ReLU, $\eta = 0.1$ | Sigmoide ($\sigma' \le 1/4$), $\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |

<!--en:408688a4-->
| **Submuestreo y cabezal** | Sin submuestreo (se aplana la entrada al inicio) | Average pooling de $2 \times 2$ + cabezal denso de 3 capas | Convolución con stride mayor que uno o max pooling, seguidos de global average pooling |

<!--en:dd2223d0-->
| **Fashion-MNIST (píxeles en su orden original)** | $\approx 87\%$ | **$\approx 88\text{--}90\%$** ($3.3\times$ menos parámetros) | $> 92\%$ con etapas residuales más profundas |

<!--en:10033a07-->
| **Fashion-MNIST (píxeles permutados)** | $\approx 87\%$ (la distribución de la exactitud se conserva al aplicar la misma permutación a todas las imágenes) | **$\approx 85\text{--}86\%$** (se pierde la localidad espacial) | La exactitud cae drásticamente al perderse la estructura de la cuadrícula espacial |
