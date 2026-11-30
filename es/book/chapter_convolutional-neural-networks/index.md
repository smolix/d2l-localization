<!--en:ef761b00-->
# Redes neuronales convolucionales

<!--en:029944cc-->
Todos los clasificadores de imágenes que construimos hasta ahora pasan por alto la geometría espacial de las imágenes al aplanar una cuadrícula bidimensional de píxeles en un vector unidimensional. El perceptrón multicapa (en inglés, multilayer perceptron, MLP) del :numref:`chap_perceptrons` trata una foto de Fashion-MNIST de $28 \times 28$ píxeles como una lista de 784 números sin un orden particular. Si aplicáramos la misma permutación aleatoria fija a los píxeles de todas las imágenes y volviéramos a entrenar el MLP, su exactitud sería idéntica, aunque a nuestros ojos las imágenes parecerían puro ruido. Los seres humanos reconocemos una zapatilla deportiva por su contorno y sus texturas. Estos patrones los forman píxeles *vecinos*, y un contorno conserva su significado en cualquier parte de la imagen.

<!--en:9838d1c2-->
La neurociencia aportó una de las primeras pistas. En experimentos clásicos con gatos y monos, Hubel y Wiesel descubrieron que en las primeras áreas de la corteza visual hay neuronas que responden a bordes y barras de determinada orientación. La región del campo visual en la que estos estímulos provocan una respuesta es el *campo receptivo* de cada neurona :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. Más tarde, :citet:`Field.1987` modeló estas respuestas en imágenes naturales con un pequeño banco de filtros locales que aplicó en cada posición de la imagen (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![Seis filtros de campo receptivo y sus respuestas a una imagen natural, a partir de :citet:`Field.1987`. El panel izquierdo muestra los filtros y el central, la imagen de entrada. El panel derecho muestra las respuestas de los filtros, muestreadas a intervalos proporcionales al tamaño de cada filtro. Los distintos filtros responden a distintos patrones locales de bordes.](../img/field-visual.png)

<!--en:b6ce82d4-->
En el Neocognitron, Fukushima se inspiró en estos hallazgos y organizó los detectores locales en una jerarquía de capas. En cada capa, los detectores se repiten en distintas posiciones :cite:`Fukushima.1980`. LeCun y sus colaboradores mostraron cómo entrenar estas arquitecturas de extremo a extremo mediante retropropagación (en inglés, backpropagation) para reconocer códigos postales estadounidenses escritos a mano :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. Las representaciones que aprenden las capas más profundas de las redes de visión incluso se asemejan a las de etapas superiores de la vía visual de los primates :cite:`Kuzovkin.Vicente.Petton.ea.2018`. La biología inspiró la arquitectura sin llegar a dictar cómo se hacen los cálculos en silicio.

<!--en:65cf35a0-->
La pieza central de estas arquitecturas es la *capa convolucional*, que desliza un pequeño núcleo (en inglés, kernel) de pesos compartidos por todas las regiones de la imagen. Cada unidad de salida depende solo de los píxeles cercanos, y un desplazamiento de la entrada produce el mismo desplazamiento en la salida. Así, la propia arquitectura incorpora la localidad y la equivarianza a traslaciones y reduce el número de parámetros en varios órdenes de magnitud. Estas *redes neuronales convolucionales* (en inglés, convolutional neural networks, CNN) impulsaron un avance decisivo en ImageNet :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012` y siguen siendo un pilar de la visión artificial junto con los modelos Vision Transformer (:numref:`chap_transformers`).

<!--en:d976ee85-->
En este capítulo deducimos la estructura de las CNN y las construimos a partir de principios básicos en tres pasos. Primero mostramos que, al imponer la localidad y la equivarianza a traslaciones a una capa densa, la convolución es la única operación lineal posible (:numref:`sec_why-conv`). A continuación, implementamos la correlación cruzada bidimensional, aprendemos un núcleo detector de bordes mediante descenso de gradiente y expresamos la convolución como una multiplicación de matrices (*im2col*). También examinamos cómo se amplían los campos receptivos al apilar capas (:numref:`sec_conv_layer`). En el segundo paso controlamos la resolución espacial, el campo de visión y la capacidad de representar características. Para ello usamos el relleno (en inglés, padding), el stride y la dilatación (:numref:`sec_padding`), los bancos de filtros multicanal y los cuellos de botella de $1 \times 1$ (:numref:`sec_channels`) y el pooling local y global (:numref:`sec_pooling`). Por último, combinamos estas piezas para construir LeNet (:numref:`sec_lenet`), la comparamos con el MLP en Fashion-MNIST y examinamos los filtros que aprendió la primera capa. Para aislar la contribución del sesgo inductivo espacial, aplicamos la misma permutación de píxeles a todas las imágenes y volvemos a entrenar LeNet con ellas. Por simetría, la exactitud del MLP se mantiene si también lo volvemos a entrenar con los píxeles permutados. En el :numref:`chap_modern_cnn` estudiaremos las arquitecturas convolucionales profundas modernas.

<!--en:5dd576ec-->
## Recursos y lecturas complementarias {.unnumbered}

<!--en:a64691d2-->
Cada uno de los siguientes recursos indica qué sección del capítulo complementa. Salvo donde se indique lo contrario, todos se pueden consultar gratis en línea.

<!--en:f3e47eb0-->
**Libros**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/) está disponible gratis en HTML. El capítulo 9 explica en detalle las interacciones dispersas, la compartición de pesos y la equivarianza (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/) está disponible gratis en PDF. El capítulo 10 explica las convoluciones, el stride, la dilatación y los campos receptivos con ilustraciones geométricas claras (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html) se puede consultar gratis en línea. El capítulo 6 presenta las capas convolucionales, los pesos compartidos y el pooling a partir de principios básicos (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**Cursos y clases en video**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/) ofrece apuntes gratuitos. El módulo «Convolutional Networks» explica cómo calcular las dimensiones de las capas, contar sus parámetros y reconocer patrones en su organización. Es un complemento en línea muy utilizado para los temas de este capítulo (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/) ofrece clases gratuitas en video que explican paso a paso los cálculos de la convolución y del pooling al mismo ritmo que este capítulo (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**Tutoriales, apuntes y recursos interactivos**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): guía gratuita con [animaciones](https://github.com/vdumoulin/conv_arithmetic) complementarias. Sirve de referencia visual para el relleno, el stride, la dilatación y las convoluciones transpuestas (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): red convolucional interactiva que permite examinar las activaciones, los núcleos y los campos receptivos en el navegador (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): deduce las fórmulas en forma cerrada para el cálculo de campos receptivos que se presenta en la :numref:`sec_conv_layer`. Incluye los casos con stride y con múltiples caminos.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): breve texto clásico que explica de forma intuitiva la convolución como una forma estructurada de compartición de pesos (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): herramienta interactiva para deslizar núcleos diseñados a mano sobre una imagen. Complementa la :numref:`sec_conv_layer`.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): exploración visual de los patrones a los que responden las unidades de una red convolucional. Complementa la :numref:`sec_lenet`.

<!--en:d63f4e40-->
**Artículos fundacionales**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): artículo sobre LeNet-5 en el que se basa la :numref:`sec_lenet`. El PDF es gratuito.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): presenta la primera red convolucional que se entrenó de extremo a extremo mediante retropropagación (acceso de pago) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): presenta un precursor de las redes que alternan etapas de convolución y pooling, anterior al uso de la retropropagación (acceso de pago) (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): estudio de acceso gratuito en PMC que sentó las bases biológicas de los campos receptivos locales y de la detección jerárquica de características (:numref:`sec_why-conv`).

<!--en:49541e54-->
Redes neuronales convolucionales: capas de visión que aprovechan la geometría de las imágenes<br>**localidad · equivarianza a traslaciones · correlación cruzada · relleno · canales · pooling · LeNet**

<!--en:67402ace-->
::: {.slide title="Pérdida de la geometría espacial al aplanar imágenes"}

<!--en:ae166c83-->
[Motivación y sesgo inductivo]{.kicker}

<!--en:d1c67e2f-->
- **Insensibilidad a las permutaciones:** Si se reordenan los 784 píxeles de cada imagen de Fashion-MNIST con la misma permutación fija y se vuelve a entrenar el MLP, su exactitud se mantiene ($\approx 87\%$).

<!--en:874a0bc3-->
- **Crecimiento explosivo del número de parámetros:** Una capa densa con tantos valores de entrada como de salida y una entrada RGB de 1 megapíxel necesita $(3 \times 10^6)^2 = 9 \times 10^{12}$ pesos (**36 TB** en `float32`).

<!--en:bdbc2d1f-->
- **Supuesto geométrico:** Al imponer la **localidad** y la **equivarianza a traslaciones**, se pasa de billones de pesos a un núcleo compartido de unos cientos de parámetros.

<!--en:c2ffd101-->
::: {.slide title="Campos receptivos en la visión biológica y artificial"}

<!--en:3ae29bb0-->
[De la corteza visual a las redes convolucionales]{.kicker}

<!--en:49025cdd-->
Hubel y Wiesel descubrieron que las neuronas de las primeras áreas de la corteza visual responden a bordes con una orientación determinada dentro de *campos receptivos* localizados. Este hallazgo inspiró los bancos jerárquicos de filtros que recorren toda la imagen.

<!--en:02cc4043-->
- **Banco de filtros locales (izquierda $\to$ derecha):** Al aplicar por convolución seis filtros de bordes orientados a una imagen natural, se obtienen mapas de activación dispersos que resaltan contornos locales de distintas orientaciones y escalas.

<!--en:1169bf6b-->
- **Aprendizaje de extremo a extremo:** Las redes neuronales convolucionales (CNN) prescinden del diseño manual de los bancos de filtros. Mediante retropropagación, aprenden simultáneamente los pesos de los núcleos de todas las capas.

<!--en:39d2dfa9-->
::: {.slide title="Matemáticas y arquitecturas del capítulo §{num:chap_cnn}"}

<!--en:00be04d1-->
[Estructura del capítulo]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (simetría y capa convolucional):** De la equivarianza a traslaciones y la localidad se deduce la correlación cruzada 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$, que se calcula con `im2col` y GEMM.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (geometría y canales):** Relleno $p$, stride $s$, dilatación $d$, bancos de filtros 4D $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ y cuellos de botella de $1 \times 1$

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (pooling y LeNet):** Pooling sin parámetros y evaluación de LeNet de extremo a extremo en comparación con el MLP

<!--en:d8bc79ea-->
::: {.slide title="Resultados numéricos del capítulo §{num:chap_cnn}"}

<!--en:418d9f93-->
[Cifras de referencia]{.kicker}

<!--en:f9c20798-->
- **Número de pesos independiente de la resolución:** La etapa inicial consta de una capa convolucional de $3 \times 3$ con entrada RGB y 64 canales de salida. Usa $1{,}792$ parámetros a cualquier resolución de imagen. Los cuellos de botella de $1 \times 1$ reducen el costo de las capas profundas de $3 \times 3$ en un factor de $8.5\times$.

<!--en:f4667bb8-->
- **Campo receptivo y tolerancia a desplazamientos:** Con strides $(2,2,1)$ o dilataciones $(1,2,4)$, el campo receptivo de 3 capas pasa de $r=7$ a $r=15$, algo más del doble. El pooling de $2 \times 2$ absorbe el $50\%$ de los desplazamientos de 1 píxel.

<!--en:e3569e2a-->
- **Distribución de recursos en LeNet:** Las capas convolucionales contienen el $4.2\%$ de los pesos, pero ejecutan el $85.9\%$ de las operaciones de multiplicación y acumulación (MAC).

<!--en:2caa5954-->
::: {.slide title="Repaso de conceptos y estrategia de estudio del capítulo"}

<!--en:6a3f295c-->
[Repaso y síntesis]{.kicker}

<!--en:3ed99e5d-->
- **1. Aumento de la resolución ($224^2 \to 448^2$):** ¿Cómo varían el número de parámetros, el número de operaciones MAC y la memoria RAM que ocupan las activaciones cuando se duplican la altura y la anchura?

<!--en:81f49b72-->
- **2. Prueba del sesgo inductivo:** ¿Por qué una CNN supera a un MLP en imágenes naturales, pero pierde esa ventaja al aplicar la misma permutación aleatoria a los píxeles de cada imagen?

<!--en:e6db9f74-->
- **Respuesta:** El número de parámetros se mantiene (**$1\times$**) porque lo determinan $c_\textrm{o}, c_\textrm{i}, k$. El número de operaciones MAC y la memoria que ocupan las activaciones aumentan en la misma proporción (**$4\times$**) que el área $H \times W$. La permutación de píxeles destruye la localidad en 2D.
