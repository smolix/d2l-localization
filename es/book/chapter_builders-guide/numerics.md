<!--en:e2043a49-->
# Formatos numéricos

<!--en:ccc19a83-->
Hasta ahora hemos usado punto flotante de 32 bits (fp32) en todos los tensores de los modelos, sin preguntarnos si las redes neuronales necesitan tantos bits. Reducir a la mitad el número de bits por valor disminuye de inmediato el uso de memoria y aumenta el throughput. Los pesos del modelo de 8000 millones de parámetros que usamos a lo largo del capítulo ocupan 32 GB en 32 bits y solo 16 GB en 16 bits. Además, las GPU modernas ejecutan las multiplicaciones de matrices de 16 bits al menos al doble de velocidad que las de 32 bits. ¿Podemos entrenar en 16 bits y obtener el mismo modelo?

<!--en:389dab82-->
No basta con cambiar de formato. En los formatos de 16 bits, la separación entre números representables es mayor que en fp32. Esto puede provocar dos fallos que pasan inadvertidos durante la ejecución. En fp16, $300^2$ ya se desborda y da `inf`. A partir de ahí, los valores `inf` y NaN se propagan durante el entrenamiento. En bf16, si sumamos $0.001$ a un peso de $1$, el resultado se redondea de nuevo a $1$. La actualización se pierde por redondeo y el aprendizaje se estanca, aunque los gradientes parezcan normales.

<!--en:facb2fdc-->
En esta sección veremos cómo evitar ambos fallos para entrenar de forma fiable en 16 bits. Cada tensor tiene un *tipo de datos* (en inglés, dtype) que indica su formato numérico. Cada formato establece un compromiso entre el *rango dinámico* (desde qué magnitud mínima hasta qué magnitud máxima puede representar valores) y la *precisión* (la separación entre valores representables consecutivos). En el *entrenamiento con precisión mixta* (en inglés, mixed-precision training) conservamos una copia maestra de los pesos en fp32 para acumular incluso las actualizaciones más pequeñas. Ejecutamos las multiplicaciones de matrices, que son costosas, y almacenamos las activaciones en 16 bits. Con fp16 usamos además el *escalado de la pérdida* (en inglés, loss scaling) para evitar que los gradientes pequeños se redondeen a cero por subdesbordamiento. En la :numref:`sec_parameters` contamos los bytes por parámetro. Aquí controlamos los bytes por número. La segunda subsección, sobre la promoción de tipos y la conversión de modelos, sirve de referencia práctica y admite una lectura rápida. Todos los ejemplos se ejecutan en CPU o GPU. Para acelerar los cálculos en 16 bits se necesitan las unidades de cálculo matricial de la GPU. En la :numref:`sec_use_gpu` mediremos esa aceleración.

<!--en:a88f1a64-->
## Formatos de punto flotante

<!--en:86cc19a8-->
### Rango dinámico y precisión

<!--en:cadfff4a-->
Basta con elevar 300 al cuadrado en ambos formatos de 16 bits para ver dos problemas distintos que plantea la baja precisión. El valor 300 no tiene nada de excepcional en una red neuronal. Tanto un logit sin normalizar como una suma intermedia en el cálculo de la varianza pueden alcanzar fácilmente esa magnitud.

<!--en:1b3a70ab-->
MXNet admite bf16 solo en parte y no puede entrenar pesos en bf16. Por eso aquí trabajamos en fp16 y solo elevamos 300 al cuadrado en ese formato. En bf16 el resultado sería 90 112.

<!--en:03799ea0-->
En fp16 (*media precisión*), $300^2$ se desborda y da `inf` porque el mayor valor finito del formato es de apenas 65 504. En bf16 (*brain floating point*), el resultado sigue siendo finito (90 112 en lugar de 90 000), pero el error de redondeo ya se aprecia en la tercera cifra significativa. Ambos formatos ocupan 16 bits y los distribuyen de manera distinta. Para representar un número normal de punto flotante se almacenan un bit de signo $s$, un exponente $e$ y una mantisa de $t$ bits que codifica una fracción $f \in [0, 1)$. El número que representan es

<!--en:1bde83c0-->
Los bits del exponente determinan el rango dinámico (las magnitudes $|x|$ máxima y mínima que admite el formato). Los bits de la mantisa determinan la precisión relativa. Entre $1$ y $2$, la distancia entre números consecutivos es $2^{-t}$, y entre $2^e$ y $2^{e+1}$ es $2^{e-t}$. Así se mantiene una separación relativa uniforme a distintas escalas. La tabla muestra cómo se distribuyen los bits en los tres formatos que usamos.

<!--en:1aa87e21-->
| formato | signo | exponente | mantisa |

<!--en:c0692661-->
| fp32   | 1    | 8        | 23       |

<!--en:43191e09-->
| bf16   | 1    | 8        | 7        |

<!--en:3201724b-->
| fp16   | 1    | 5        | 10       |

<!--en:d29aceba-->
La tabla deja ver el compromiso entre rango dinámico y precisión. El formato bf16 conserva los 8 bits del exponente de fp32 y reduce la mantisa a 7 bits. Así cubre las mismas escalas de valores normales que fp32, con menor resolución. En fp16 ocurre lo contrario. Con 10 bits para la mantisa y solo 5 para el exponente, los pasos entre valores consecutivos son más pequeños, pero el rango dinámico es mucho más estrecho. Podemos comprobar a mano los dos resultados anteriores. Con 5 bits de exponente, $e$ toma valores en $[-14, 15]$, por lo que el máximo de fp16 es $2^{15}(2 - 2^{-10}) = 65504$. Con 7 bits de mantisa, los valores consecutivos de bf16 entre $2^{16}$ y $2^{17}$ distan $2^9 = 512$ entre sí. Por tanto, 90 000 queda entre $175 \cdot 512 = 89600$ y $176 \cdot 512 = 90112$ y se redondea al valor más cercano, 90 112.

<!--en:149abb7b-->
La :numref:`fig_bg_float-formats` compara la distribución de los bits en los tres formatos (véase la :numref:`sec_mdl-numerical-stability-conditioning` para un análisis más detallado de la aritmética de punto flotante del estándar IEEE).

<!--en:69f19240-->
![Distribución de los bits en los formatos de la tabla. Las barras se alinean por el bit de signo. Una barra más larga indica un mayor número de bits. El formato bf16 conserva el exponente de 8 bits de fp32. Los dos formatos de 16 bits reparten esos bits de forma distinta: fp16 dedica más bits a la mantisa que bf16 y menos al exponente.](../img/bg-float-formats.svg)

<!--en:0b37d631-->
Podemos consultar los límites numéricos exactos de cada formato con `finfo`. Nos interesan tres campos: `max` (el mayor valor finito), `tiny` (el menor valor positivo *normal*) y `eps` (la distancia $2^{-t}$ entre 1 y el siguiente número representable). Por debajo de `tiny`, el exponente ya ha alcanzado su mínimo. A partir de ahí, la precisión disminuye gradualmente a medida que los números *subnormales*, espaciados a intervalos iguales, se acercan a cero. En fp16 son múltiplos de $2^{-24}$, de modo que un valor cercano a $3 \times 10^{-5}$ aún conserva 9 bits significativos, mientras que uno cercano a $10^{-7}$ solo conserva un bit.

<!--en:8f3901aa-->
`mnp.finfo` denomina `smallest_normal` al menor valor normal positivo, en lugar de `tiny`. En bf16, que la celda omite, `max` vale $3.39 \times 10^{38}$, `tiny` vale $1.18 \times 10^{-38}$ y `eps` vale $2^{-7} \approx 0.0078$.

<!--en:b1df3d91-->
TensorFlow carece de una función `finfo` propia para bf16. Los valores proceden de `ml_dtypes`, el pequeño paquete que define el tipo bf16 que usa TensorFlow.

<!--en:41b1e754-->
Como bf16 y fp32 tienen el mismo exponente de 8 bits, sus valores de `tiny` coinciden y sus valores de `max` son casi iguales. En bf16, `eps` vale $0.0078$, lo que da entre dos y tres dígitos decimales de precisión. fp16 ofrece entre tres y cuatro dígitos decimales de precisión, pero se desborda por encima de 65 504. Por debajo de $6.1 \times 10^{-5}$ entra en la zona de los subnormales, y el formato no puede representar ningún valor positivo menor que $2^{-24} \approx 6.0 \times 10^{-8}$. ¿Qué perjudica más al aprendizaje profundo, la falta de rango dinámico o la falta de precisión? Las activaciones y los gradientes suelen abarcar muchos órdenes de magnitud. Rebasar los límites del rango tiene un efecto drástico: los valores se convierten en `inf` o en cero. En cambio, una precisión algo menor solo introduce un leve ruido de redondeo. Por eso, bf16 se ha convertido en el formato de 16 bits predeterminado para el entrenamiento en hardware moderno. fp16 se usa principalmente en GPU más antiguas y para la inferencia.

<!--en:b1be5b05-->
### Redondeo de actualizaciones pequeñas

<!--en:89914b9b-->
La mayor separación entre valores de bf16 *sí* causa problemas al actualizar los parámetros. Un solo paso de descenso de gradiente modifica un peso en $\eta g$. A menudo, la magnitud del cambio es de $10^{-3}$ veces la del peso o menos. Con el redondeo al más cercano (en inglés, round-to-nearest), cualquier paso de magnitud inferior a la mitad de la distancia al valor representable vecino en esa dirección se pierde por completo. A continuación sumamos $10^{-3}$ y $10^{-4}$, por separado, a un peso de $1$ en cada formato:

<!--en:a6e8a227-->
En bf16, que la celda omite, ambas sumas dan `1.0000000`.

<!--en:cfd77475-->
En fp32, ambos incrementos se reflejan en el resultado. En bf16, la separación entre valores justo por encima de 1 es $2^{-7} \approx 0.0078$. Con cualquiera de los dos incrementos, la suma se redondea de nuevo a 1 y el peso queda fijo. En fp16 (separación de $2^{-10} \approx 0.00098$), el paso de $10^{-3}$ se conserva, redondeado a un paso de la rejilla, mientras que el de $10^{-4}$ se pierde. La :numref:`fig_bg_update-swamping` muestra ambas rejillas a la misma escala. Para que cambie el peso inicial de 1, la actualización debe superar la mitad de la distancia al punto vecino en la dirección del cambio. Por tanto, almacenar los pesos directamente en 16 bits puede detener la optimización incluso cuando todos los gradientes son exactos. Por eso, durante el entrenamiento se conservan los pesos maestros (en inglés, master weights) en fp32.

<!--en:4b821142-->
![Rejillas de bf16 (arriba) y fp16 (abajo) en torno a un peso de 1, a la misma escala. El intervalo sombreado contiene los valores que se redondean de nuevo a 1. A cada lado, el intervalo se extiende hasta la mitad de la distancia al punto vecino. La separación por debajo de 1 es la mitad de la que hay por encima. En bf16, la suma $1 + 10^{-3}$ cae dentro del intervalo y la actualización se pierde por redondeo. En fp16, la suma cae fuera del intervalo y se redondea al siguiente punto de la rejilla, $1 + 2^{-10}$.](../img/bg-update-swamping.svg)

<!--en:5ed0c3f8-->
## Promoción de tipos y conversión de modelos

<!--en:e2b34395-->
### Promoción de tipos

<!--en:c3d1eb2d-->
¿Qué tipo de datos tiene el resultado cuando una expresión combina operandos de tipos distintos? Probemos a sumar un tensor en fp16 con cada uno de estos operandos por separado: un tensor en fp32, un número de punto flotante de Python y un tensor de enteros.

<!--en:631308e1-->
Al combinar dos tensores de punto flotante de distinto número de bits, el resultado toma el formato con más bits. Al combinar fp16 y bf16, ambos de 16 bits, el resultado se promueve a fp32. Por eso, basta un solo tensor en fp32 para que todo el cálculo posterior de 16 bits pase a fp32 sin aviso. Los literales de punto flotante de Python y los tensores de enteros no cambian el tipo de los tensores de punto flotante con los que se combinan.

<!--en:1653e4aa-->
TensorFlow nunca aplica la promoción de tipos entre tensores. Al combinar fp16 y fp32 se produce un `InvalidArgumentError`, a menos que se conviertan los operandos al mismo tipo de forma explícita con `tf.cast`.

<!--en:cb7a9569-->
### Conversión de un modelo

<!--en:67db367f-->
Como los parámetros son tensores, podemos convertir un modelo completo a 16 bits. En toda esta sección usamos el MLP para Fashion-MNIST de la :numref:`sec_mlp-implementation`. Tiene 784 entradas, una capa oculta de 256 unidades con activación ReLU y 10 salidas. Inicializamos los pesos según la distribución $\mathcal{N}(0, 0.01^2)$ y los sesgos en cero. En total, sus 203 530 parámetros ocupan 814 120 bytes en fp32.

<!--en:78dbf419-->
`net.cast('float16')` convierte todos los parámetros del árbol de bloques. También hay que convertir las entradas al mismo tipo.

<!--en:b5cae599-->
`net.to(dtype)` (o `net.bfloat16()`) convierte todos los parámetros y búferes. Las capas rechazan las entradas cuyo tipo de datos difiere del de sus pesos.

<!--en:746729d6-->
Si pasamos `dtype='bfloat16'` al construir cada capa de Keras, tanto `variable_dtype` como `compute_dtype` toman ese valor. Cada capa convierte automáticamente sus entradas al tipo de cálculo cuando la llamamos.

<!--en:0ffd0454-->
Las capas de Flax NNX distinguen el tipo de datos para el almacenamiento (`param_dtype`, fp32 por defecto) del tipo para el cálculo (`dtype`). Al aplicar `.astype(jnp.bfloat16)` a cada `nnx.Param`, se convierten los pesos almacenados.

<!--en:2712a7d2-->
La conversión reduce de inmediato a la mitad la memoria que ocupan los parámetros. Según el framework, un modelo de 16 bits convierte automáticamente una entrada en fp32 o la rechaza porque los tipos de datos no coinciden.

<!--en:1e386f60-->
Para la *inferencia*, convertir un modelo entrenado a 16 bits reduce de inmediato a la mitad la memoria que ocupan los pesos. Hay que comprobar que se mantenga la exactitud en la tarea. Durante el *entrenamiento*, en cambio, si los pesos se mantienen exclusivamente en 16 bits, las actualizaciones pequeñas se pierden por redondeo, como acabamos de ver. Lo comprobaremos a continuación con un experimento.

<!--en:cc92e612-->
## Entrenamiento con precisión mixta

<!--en:edcc5a6f-->
### Pesos maestros y cálculo en 16 bits

<!--en:b73cffcb-->
Para actualizar los pesos de forma fiable necesitamos almacenarlos en 32 bits, pero la aritmética de 16 bits permite aprovechar la aceleración del hardware. El *entrenamiento con precisión mixta* :cite:`Micikevicius.Narang.Alben.ea.2018` resuelve este dilema al separar la precisión de almacenamiento de la de cálculo. Conservamos los *pesos maestros* en fp32 para acumular las actualizaciones pequeñas que se perderían por redondeo en 16 bits. Para las operaciones más costosas de las pasadas hacia adelante y hacia atrás, como las multiplicaciones de matrices y el cálculo de las activaciones, convertimos los pesos a 16 bits. Mantenemos en fp32 las reducciones sensibles a la precisión, como el cálculo de la pérdida. La :numref:`fig_bg_amp-loop` resume un paso de entrenamiento.

<!--en:5dd1d066-->
![Un paso de entrenamiento con precisión mixta. Los pesos maestros en fp32 se convierten a bf16 para la pasada hacia adelante, que produce activaciones en bf16. La pérdida se calcula en fp32. La pasada hacia atrás produce los gradientes y el optimizador los aplica a los pesos maestros en fp32. Con fp16, además, se multiplica la pérdida por un factor de escala antes de la pasada hacia atrás y se dividen los gradientes por ese mismo factor antes de la actualización.](../img/bg-amp-loop.svg)

<!--en:b02a9f42-->
Convertimos la red a fp16 (`net.cast('float16')`) y pasamos `multi_precision=True` al optimizador para que conserve internamente los pesos maestros en fp32.

<!--en:d7722fe6-->
`torch.autocast` conserva los parámetros en fp32 y convierte automáticamente a 16 bits las operaciones que admiten esa conversión (multiplicaciones de matrices y convoluciones). Las reducciones y las pérdidas se siguen calculando en fp32.

<!--en:26e4ff12-->
Si construimos un modelo con la política de precisión global `'mixed_bfloat16'`, en cada capa `variable_dtype` toma el valor fp32 y `compute_dtype` toma el valor bf16.

<!--en:36fb72b5-->
Si construimos las capas de NNX con `dtype=jnp.bfloat16` y dejamos `param_dtype` en su valor predeterminado, fp32, los pesos maestros se almacenan en fp32 y las pasadas hacia adelante se calculan en bf16.

<!--en:14102884-->
### Entrenamiento en fp32 y en 16 bits

<!--en:2e2724c9-->
¿Cuánto afecta la aritmética de 16 bits a la optimización? ¿Qué falla si prescindimos de la copia maestra en fp32? Entrenamos el MLP tres veces con SGD básico y minilotes de 256 imágenes de Fashion-MNIST. En la primera ejecución usamos fp32 en todo el entrenamiento, en la segunda mantenemos los pesos solo en bf16 (sin copia maestra en fp32) y en la tercera usamos precisión mixta. Las tres ejecuciones parten de los mismos pesos aleatorios y procesan exactamente los mismos minilotes en el mismo orden.

<!--en:0f6313cc-->
Fijamos la tasa de aprendizaje en $\eta = 0.01$ (la décima parte de la que usamos en la :numref:`sec_mlp-implementation`) y entrenamos durante 1000 pasos (unas cuatro épocas). El análisis del redondeo explica por qué influye tanto $\eta$. Al sumar una actualización $\eta g$ a un peso en bf16, la actualización se pierde por redondeo si su magnitud es menor que la mitad de la separación local entre puntos de la rejilla. Por tanto, con una tasa de aprendizaje menor se pierden más actualizaciones. Una tasa pequeña también se da en la práctica. Toda ejecución de entrenamiento llega a una cuando decae la tasa de aprendizaje. Justo antes de entrenar mediremos cuánto se pierde con cada una de las dos tasas.

<!--en:15c4aa5e-->
Con los minilotes de entrenamiento y un subconjunto de 1024 imágenes de validación ya en memoria, `train` ejecuta $1{,}000$ pasos de SGD con $\eta = 0.01$ y devuelve la pérdida de cada paso y la exactitud final en validación.

<!--en:630d971c-->
En `train` aplicamos una buena práctica de programación que sirve con cualquier precisión. Durante el bucle conservamos en el dispositivo los tensores de pérdida de cada paso y al final los convertimos todos de una vez en números de punto flotante de Python. Así evitamos la espera que supondría sincronizar la CPU y la GPU en cada paso (:numref:`sec_use_gpu`).

<!--en:826ab51d-->
Como MXNet no puede entrenar directamente pesos en bf16, `bf16_round` redondea los pesos en fp32 a la mantisa de 7 bits de bf16 después de cada paso. En la ejecución con precisión mixta se usa fp16 con `multi_precision=True`.

<!--en:3c56a48e-->
Antes de entrenar, comprobamos con el primer minilote lo que predice el análisis del redondeo. Consideremos las actualizaciones $\eta g$ de la primera capa que son distintas de cero en la inicialización. Si almacenáramos los pesos en bf16, ¿qué fracción de esas actualizaciones se perdería por redondeo con $\eta = 0.01$ y con $\eta = 0.1$? ¿Qué proporción de la magnitud total de las actualizaciones correspondería a las que se pierden?

<!--en:e3227b36-->
Con $\eta = 0.01$, unas nueve de cada diez actualizaciones se pierden por redondeo. En conjunto representan unas cuatro quintas partes de la magnitud total de las actualizaciones (la «masa», que en la salida del código aparece como «mass»). Así, la mayor parte del paso de gradiente nunca llega a los pesos. Con $\eta = 0.1$ todavía se pierde cerca de la mitad de las actualizaciones, pero son las pequeñas y solo representan alrededor del 15 % de la magnitud total. En ese caso, la mayor parte del paso sí se refleja en los pesos y el problema pasa inadvertido hasta que decae la tasa de aprendizaje. Ahora entrenamos las tres variantes con $\eta = 0.01$.

<!--en:a0e135f0-->
Las curvas de pérdida en fp32 y en precisión mixta prácticamente se superponen. La diferencia de exactitud en validación es de alrededor de un punto porcentual como máximo. El modelo con pesos solo en bf16 ya se queda atrás en los primeros cien pasos. Después de 1000 pasos, su pérdida apenas ha bajado a 1.15 frente a 0.85, y su exactitud en validación ronda el 64 % frente al 68 %. Como predijo el experimento con un escalar, al almacenar los pesos directamente en bf16 se pierde por redondeo la mayoría de las actualizaciones de la primera capa. Con precisión mixta, esas actualizaciones se aplican sin esa pérdida a los pesos maestros en fp32. Ninguna de las tres ejecuciones llega hasta la convergencia. Lo que importa aquí es comparar las tres en igualdad de condiciones, con los mismos datos y el mismo número de pasos.

<!--en:24829a89-->
La precisión mixta tiene dos limitaciones importantes. En primer lugar, al entrenar un MLP tan pequeño en la CPU, no observamos una reducción del tiempo transcurrido. La aceleración en 16 bits se obtiene cuando los Tensor Core de la GPU multiplican matrices grandes. En la :numref:`subsec_async_dispatch` mediremos el rendimiento de estas operaciones. En segundo lugar, la precisión mixta *no* reduce el mínimo de memoria estática por parámetro que calculamos en la :numref:`sec_parameters`, porque los pesos maestros y los momentos del optimizador se conservan en fp32. Los 16 GB mencionados al principio corresponden a la memoria que ocupan los pesos de un modelo de 8000 millones de parámetros tras convertirlos a 16 bits para la *inferencia*. Durante el *entrenamiento*, cada activación que se almacena en 16 bits ocupa la mitad de memoria que en fp32. También se reduce el tiempo de las multiplicaciones de matrices.

<!--en:734dcac4-->
En la ejecución anterior con precisión mixta en MXNet, hicimos los cálculos en fp16 en lugar de bf16 y entrenamos sin escalado de la pérdida. En la siguiente subsección mediremos cómo afecta fp16 a los gradientes de esta red y explicaremos cuándo hace falta escalar la pérdida.

<!--en:f22f8c6a-->
### Escalado de la pérdida para fp16

<!--en:d25bafc9-->
Con bf16 basta con conservar los pesos maestros. En fp16, en cambio, el estrecho intervalo de exponentes plantea un segundo riesgo en el extremo inferior: los gradientes pequeños sufren *subdesbordamiento*. Las magnitudes inferiores a $2^{-14} \approx 6.1 \times 10^{-5}$ entran en la zona de los subnormales y pierden bits significativos. Cualquier magnitud inferior a la mitad del menor subnormal positivo ($\approx 3 \times 10^{-8}$) se redondea a cero. Un gradiente de $10^{-8}$ se pierde en fp16, pero al multiplicarlo por $2^{16}$ obtenemos un valor que queda dentro del intervalo normal:

<!--en:ca471153-->
¿Con qué frecuencia aparecen gradientes tan pequeños en la práctica? Con el primer minilote calculamos en fp32 los gradientes de la primera capa del MLP. Medimos qué fracción de los elementos no nulos queda en la zona subnormal y qué fracción se redondea a cero en fp16, tanto sin escalado como tras multiplicarlos por $2^{16}$:

<!--en:216f4fab-->
Aproximadamente un tercio de los gradientes no nulos de la primera capa cae en la zona subnormal de fp16, y unos dos de cada mil se redondean a cero por subdesbordamiento. En este MLP pequeño el efecto es leve porque solo se pierden los elementos de menor magnitud. De hecho, cuesta construir un modelo de juguete cuyo entrenamiento en fp16 fracase por completo y que llegue a entrenarse gracias al escalado de la pérdida. El subdesbordamiento es grave en modelos grandes y profundos en los que se promedian las pérdidas de muchos tokens o píxeles y los gradientes se atenúan a lo largo de decenas de capas. :citet:`Micikevicius.Narang.Alben.ea.2018` observaron que varios clasificadores de ImageNet se entrenaban sin problemas en fp16 sin escalado. Sin embargo, un detector de objetos divergió y un modelo de lenguaje recurrente de gran tamaño solo igualó la exactitud de fp32 al activar el escalado de la pérdida.

<!--en:b7601f70-->
Al multiplicar los gradientes por $2^{16}$, ya no queda ningún elemento en la zona subnormal y todas las magnitudes quedan muy por debajo de 65 504, el límite de desbordamiento de fp16. En eso consiste el *escalado de la pérdida*: antes de la pasada hacia atrás, multiplicamos la pérdida escalar por una constante grande $S$. Por la linealidad de la derivación, durante la retropropagación cada gradiente intermedio queda multiplicado por $S$. Antes de que el optimizador dé el paso, dividimos los gradientes por $S$ en fp32, formato que representa con precisión los valores pequeños. Así, la actualización de parámetros es matemáticamente idéntica y los gradientes intermedios en fp16 se mantienen fuera de la zona de subdesbordamiento.

<!--en:03953dc7-->
Es difícil elegir un valor fijo de $S$. Si es demasiado pequeño, los gradientes sufren subdesbordamiento. Si es demasiado grande, los gradientes de mayor magnitud se desbordan y dan `inf`. El *escalado dinámico de la pérdida* (en inglés, dynamic loss scaling) automatiza la elección. Partimos de un valor grande de $S$ y comprobamos los gradientes en cada paso. Si aparece un `inf` o un NaN, omitimos la actualización del optimizador y reducimos $S$ a la mitad. Tras varios pasos consecutivos con gradientes finitos, duplicamos $S$ para mantener las magnitudes de los gradientes cerca del límite superior de fp16. La :numref:`fig_bg_loss-scaling` muestra un paso de este bucle.

<!--en:a1d50e83-->
![Un paso del escalado dinámico de la pérdida. Se multiplica la pérdida por $S$, se ejecuta la pasada hacia atrás en fp16 y se dividen los gradientes por $S$ en fp32. Si todos los gradientes son finitos, el optimizador actualiza los parámetros. Tras varios pasos consecutivos de este tipo, se duplica $S$. Si algún gradiente vale `inf` o NaN, se omite el paso y se reduce $S$ a la mitad.](../img/bg-loss-scaling.svg)

<!--en:ecadaad3-->
La clase `Trainer` de Gluon no escala la pérdida automáticamente. Si entrena en fp16, multiplique la pérdida por $S$ antes de la pasada hacia atrás y divida los gradientes por $S$ antes de que el optimizador actualice los parámetros.

<!--en:e7b1f7ed-->
Optax no escala la pérdida automáticamente (JAX se orienta principalmente a las TPU y a las GPU modernas que admiten bf16 de forma nativa). Si entrena en fp16, multiplique la pérdida por $S$ antes de la pasada hacia atrás y divida los gradientes por $S$ antes de que el optimizador actualice los parámetros.

<!--en:06e204d0-->
`torch.amp.GradScaler` automatiza el escalado dinámico de la pérdida cuando se usa `autocast` en fp16:

<!--en:47632e7d-->
`tf.keras.mixed_precision.LossScaleOptimizer` encapsula un optimizador para escalar la pérdida, deshacer el escalado de los gradientes y comprobar que sean finitos con la política `'mixed_float16'`:

<!--en:e2449b05-->
Por tanto, en hardware moderno que admite bf16 de forma nativa (GPU recientes, TPU y CPU de servidor), lo habitual es entrenar con precisión mixta en bf16 sin escalar la pérdida. En las GPU más antiguas, el entrenamiento en fp16 con escalado dinámico de la pérdida sigue siendo esencial.

<!--en:b84ad983-->
Una última función del hardware acelera los modelos en fp32 sin cambiar el tipo de datos de ningún tensor. A partir de la arquitectura Ampere de NVIDIA, los Tensor Core pueden ejecutar multiplicaciones de matrices en fp32 en modo *tf32*. Para el cálculo, la mantisa de cada entrada se reduce a 10 bits, como en fp16, y el exponente conserva los 8 bits de fp32. Los productos internos se acumulan con toda la precisión de fp32. Así se acelera considerablemente el cálculo y los resultados coinciden con los de la aritmética fp32 estricta en tres o cuatro cifras significativas.

<!--en:28a4867a-->
MXNet activa tf32 de forma predeterminada en las GPU compatibles. Para desactivarlo, se usa `NVIDIA_TF32_OVERRIDE=0`.

<!--en:94513602-->
TensorFlow activa tf32 de forma predeterminada en las GPU compatibles. Para desactivarlo, se usa `tf.config.experimental.enable_tensor_float_32_execution(False)`.

<!--en:19618544-->
JAX activa tf32 de forma predeterminada en las GPU compatibles. Para solicitar la precisión de fp32, se usa `jax.default_matmul_precision('float32')`.

<!--en:c220008e-->
Por defecto, PyTorch usa aritmética fp32 estricta para las multiplicaciones de matrices. La llamada `torch.set_float32_matmul_precision('high')` (:numref:`sec_use_gpu`) activa tf32.

<!--en:c276086f-->
## Tipos de fallos numéricos

<!--en:eee5ba43-->
Tres riesgos explican la gran mayoría de los errores numéricos en el código de 16 bits. Un desbordamiento puede manifestarse más adelante como un NaN. Una exponencial sin desplazamiento puede desbordarse antes de que el logaritmo final reduzca su valor. En una reducción con muchos términos, la suma deja de crecer cuando cada término queda por debajo del umbral de redondeo del acumulador.

<!--en:36f7cf6d-->
### Del desbordamiento a NaN

<!--en:53cc5294-->
Cuando la pérdida toma el valor NaN, rara vez se origina ahí el problema. Lo habitual es que una operación anterior se haya desbordado y haya dado `inf`. A partir de ese valor, operaciones indeterminadas como `inf - inf` o `inf / inf` producen NaN:

<!--en:2bc98b26-->
Ese primer desbordamiento puede ocurrir varias capas antes de que el NaN llegue a la pérdida. Basta con que una sola actualización de parámetros introduzca un NaN para que el error se propague a todos los pasos posteriores. Si la pérdida toma el valor NaN, compruebe los intervalos de valores antes de atribuir el problema a la tasa de aprendizaje o a la arquitectura. ¿Hay alguna operación en fp16 con valores cercanos al límite de 65 504?

<!--en:226bcd8d-->
Para detener la ejecución durante la depuración en cuanto una operación produzca `inf` o NaN, active `tf.debugging.enable_check_numerics()`.

<!--en:df7541ec-->
Para detener la ejecución durante la depuración cuando aparezca `inf`, active la opción jax_debug_infs. Para detectar NaN, active `jax.config.update('jax_debug_nans', True)`.

<!--en:d01706d3-->
### Log-sum-exp

<!--en:16493783-->
La entropía cruzada con softmax requiere calcular $\log \sum_i \exp(x_i)$. Evaluar la expresión tal como está escrita provoca un desbordamiento en fp16 incluso cuando el resultado final es pequeño:

<!--en:69bb28de-->
Aunque el resultado final es de aproximadamente 12.4, el término intermedio $e^{12} \approx 163{,}000$ supera con creces el límite de 65 504 de fp16. Para evitar el desbordamiento, aplicamos el desplazamiento exacto que introdujimos en la :numref:`subsec_softmax-implementation-revisited`. Restamos el elemento máximo $m = \max_i x_i$ antes de calcular las exponenciales y volvemos a sumar $m$ después de tomar el logaritmo:

<!--en:4e5bdd13-->
Todos los exponentes del lado derecho son menores o iguales a cero, por lo que no hay riesgo de desbordamiento. Además, el término mayor vale exactamente $e^0 = 1$, así que la suma no puede reducirse a cero por subdesbordamiento y dar lugar a $\log 0$. En la práctica, rara vez hace falta programar este desplazamiento, porque las funciones integradas de log-softmax y de entropía cruzada lo aplican automáticamente.

<!--en:a770a33b-->
### Acumulación en fp32

<!--en:00adeb21-->
Al acumular muchos sumandos en 16 bits, la suma puede dejar de crecer sin aviso. Cuando la suma parcial es lo bastante grande, un sumando pequeño puede quedar por debajo de la mitad de la separación local entre puntos de la rejilla. En ese caso se produce absorción: al añadir el sumando, el resultado se redondea al valor anterior de la suma. A continuación sumamos $2^{-10}$ (que se representa *exactamente* en fp16) 4096 veces y comparamos un acumulador en fp16 con otro en fp32:

<!--en:4a20d599-->
La suma exacta es 4 y el acumulador en fp32 obtiene ese valor. El acumulador en fp16 se queda en 2 después de 2048 pasos. Entre 2 y 4, la separación entre valores consecutivos de fp16 es de $2^{-9}$, por lo que $2 + 2^{-10}$ cae justo en el punto medio. El redondeo al más cercano con desempate al par vuelve a dar 2 en cada paso. El mismo riesgo se presenta al calcular medias por lote, sumar las pérdidas de una época o calcular la varianza en las capas de normalización. Por eso las políticas de precisión mixta mantienen las reducciones y las normalizaciones en fp32. Por la misma razón, cualquier reducción personalizada sobre tensores de 16 bits debería usar un acumulador en fp32.

<!--en:d7f562b9-->
Los tres fallos tienen un origen común. Una cantidad intermedia queda fuera del rango dinámico de un formato de 16 bits o requiere más precisión de la que ofrece, aunque el resultado final se pueda representar sin dificultad. Recordemos también que, por diseño, la precisión mixta y TF32 pueden alterar los bits menos significativos de los resultados. Por eso no se garantiza que coincidan bit a bit con los de un cálculo íntegramente en fp32. En la :numref:`sec_repro` veremos en qué condiciones *es posible* reproducir una ejecución bit a bit y cómo lograrlo.

<!--en:30ac03ff-->
## Resumen

<!--en:1306b986-->
En los formatos de punto flotante, el reparto de bits entre el exponente y la mantisa determina el compromiso entre rango dinámico y precisión. En fp16, la separación entre valores adyacentes es menor que en bf16, pero el rango dinámico es más estrecho. Las magnitudes superiores a 65 504 exceden el máximo finito y los gradientes muy pequeños pueden sufrir subdesbordamiento. En cambio, bf16 conserva los 8 bits del exponente de fp32, con solo dos o tres cifras decimales de precisión. Si almacenamos los pesos directamente en 16 bits, una actualización pequeña se pierde por redondeo al sumarla al peso y el entrenamiento puede estancarse. Por eso, en el entrenamiento con precisión mixta conservamos los pesos maestros en fp32, calculamos las multiplicaciones de matrices en 16 bits y almacenamos las activaciones en 16 bits. En el MLP para Fashion-MNIST, la precisión mixta iguala la exactitud de fp32, mientras que con pesos solo en bf16 la exactitud es menor. Con fp16, el escalado dinámico de la pérdida aumenta la magnitud de los gradientes durante la retropropagación para que no queden en la zona subnormal ni se redondeen a cero. Con bf16, este paso es innecesario. Para evitar que las exponenciales se desborden y den lugar a un NaN más adelante, use log-sum-exp con desplazamiento. En las reducciones largas y las normalizaciones, use acumuladores en fp32 para que los sumandos pequeños sigan contribuyendo al total.

<!--en:2294243a-->
## Ejercicios

<!--en:cbbfb276-->
1. **Uso de memoria con precisión mixta.** El entrenamiento con Adam en fp32 requiere almacenar 16 bytes por parámetro (:numref:`sec_parameters`). Suponga que `train` usa Adam en lugar de SGD.
    1. Al entrenar con precisión mixta, ¿en qué tipo de datos almacena su framework los pesos, los gradientes y las medias móviles de Adam entre un paso y el siguiente? ¿Reduce la precisión mixta el número de bytes por parámetro?
    1. Cuente como activaciones almacenadas la entrada de cada capa lineal y los logits. Para el MLP de `train`, calcule cuántos bytes ocupan las activaciones de un solo ejemplo, tanto en fp32 como en el formato de 16 bits que usa `train`. ¿Con qué tamaño del lote se ahorra tanta memoria en las activaciones como la que ocupa el estado persistente de entrenamiento de este MLP?

<!--en:1619a51c-->
2. **Escalado de la pérdida en caso de desbordamiento.** Con el escalado dinámico de la pérdida (:numref:`subsec_loss_scaling`), si los gradientes de un paso contienen un `inf` o un NaN tras deshacer el escalado, se omite el paso y se reduce el factor de escala a la mitad. Tras $N$ pasos consecutivos con gradientes finitos, se duplica el factor de escala.
    1. Al omitir un paso, las medias móviles de Adam deben conservar sus valores. Explique qué problema surgiría si se actualizaran con el gradiente que contiene valores no finitos. ¿Qué problema surgiría si se sustituyeran por ceros los elementos no finitos antes de actualizar las medias?
    1. Explique por qué el factor de escala debe volver a aumentar tras varios pasos consecutivos con gradientes finitos. ¿Por qué no basta con reducirlo cada vez que hay un desbordamiento?
    1. Suponga que todos los pasos producen un desbordamiento cuando el factor de escala supera un umbral fijo y que ninguno lo produce por debajo de ese umbral. Una vez que el factor de escala alcanza un régimen estable, ¿qué fracción de los pasos se omite en función de $N$? Si se prescinde del supuesto de un umbral fijo, ¿qué costo tiene elegir un valor mayor de $N$?

<!--en:75c0bf01-->
3. [code] **Normalización en fp16.** En el entrenamiento con precisión mixta, las capas de normalización se ejecutan en fp32. Para ver por qué, considere RMSNorm con la ganancia igual a uno (en la :numref:`sec_custom_layer` se implementa como un módulo). RMSNorm divide una fila de entrada $\mathbf{x}$ de anchura $d$ por su media cuadrática con un término de estabilización:

   $$\frac{\mathbf{x}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}},$$

   donde la constante pequeña $\epsilon$ evita la división por cero. Calcule el resultado íntegramente en fp16 para un lote de 64 filas de anchura $d = 1024$ cuyos elementos tengan una desviación estándar de aproximadamente 100.
    1. ¿Qué cantidad intermedia es la primera en tomar el valor `inf`? ¿Qué devuelve la capa para las filas afectadas?
    1. Suponga que cada fila tiene media cero y que los cuadrados son exactos. ¿Para qué valores de la desviación estándar de la fila supera la media de los cuadrados el valor máximo de fp16? ¿Para qué valores lo supera la suma de los cuadrados de los $d$ elementos?

<!--en:d15472d0-->
4. **El formato e4m3fn.** ● El formato fp8 `float8_e4m3fn` tiene un bit de signo, 4 bits de exponente con un desplazamiento de 7 y 3 bits de mantisa. Deduzca los valores de `tiny` y `eps` y compárelos con los de fp16 y bf16. Explique el nombre `e4m3fn`. Un formato con la misma distribución de bits que siguiera la convención IEEE reservaría el exponente con todos los bits a uno para `inf` y NaN. Calcule el mayor valor finito de ese formato y explique cómo `float8_e4m3fn` alcanza un valor finito máximo de 448.

<!--en:1cacf75c-->
4. [code] **El formato e4m3fn.** ● Muestre el resultado de `torch.finfo(torch.float8_e4m3fn)` y compare sus valores de `max`, `tiny` y `eps` con los de fp16 y bf16. Explique el nombre `e4m3fn`. Un formato con un exponente de 4 bits y una mantisa de 3 bits que siguiera la convención IEEE reservaría el exponente con todos los bits a uno para `inf` y NaN. Calcule el mayor valor finito de ese formato y explique cómo `e4m3fn` alcanza un `max` de 448.

<!--en:7cbee749-->
4. [code] **El formato e4m3fn.** ● Muestre el resultado de `ml_dtypes.finfo(ml_dtypes.float8_e4m3fn)` y compare sus valores de `max`, `tiny` y `eps` con los de fp16 y bf16. Explique el nombre `e4m3fn`. Un formato con un exponente de 4 bits y una mantisa de 3 bits que siguiera la convención IEEE reservaría el exponente con todos los bits a uno para `inf` y NaN. Calcule el mayor valor finito de ese formato y explique cómo `e4m3fn` alcanza un `max` de 448.

<!--en:3e379431-->
4. [code] **El formato e4m3fn.** ● Muestre el resultado de `jnp.finfo(jnp.float8_e4m3fn)` y compare sus valores de `max`, `tiny` y `eps` con los de fp16 y bf16. Explique el nombre `e4m3fn`. Un formato con un exponente de 4 bits y una mantisa de 3 bits que siguiera la convención IEEE reservaría el exponente con todos los bits a uno para `inf` y NaN. Calcule el mayor valor finito de ese formato y explique cómo `e4m3fn` alcanza un `max` de 448.

<!--en:09740702-->
[Discusiones](https://d2l.discourse.group/t/36756)

<!--en:f531cb1a-->
Precisión numérica y entrenamiento con precisión mixta<br>**fp32 frente a bf16 y fp16 · redondeo de actualizaciones · pesos maestros en fp32 · escalado dinámico de la pérdida · riesgos numéricos**

<!--en:0fac2724-->
::: {.slide title="Formatos de 16 bits: la mitad de memoria por valor que en fp32 y dos riesgos numéricos"}

<!--en:41974952-->
[Ventajas y riesgos de la baja precisión]{.kicker}

<!--en:8711c691-->
- **Desbordamiento en `fp16`:** Al elevar $300.0$ al cuadrado, el resultado se desborda a `inf` ($\max = 65{,}504$).

<!--en:7016a4d2-->
- **Redondeo por precisión limitada en `bf16`:** En `bf16`, $300^2$ da un valor finito ($90{,}112$), pero $1.0 + 10^{-3}$ se redondea de nuevo a $1.0$. Así, el peso queda fijo si se actualiza directamente en 16 bits.

<!--en:df2e5164-->
::: {.slide title="Estructura de un número de punto flotante: rango dinámico frente a precisión"}

<!--en:ffea472c-->
[Bits del exponente frente a bits de la mantisa]{.kicker}

<!--en:8542ff32-->
- **Los bits del exponente determinan el rango dinámico:** Con 8 bits de exponente, `fp32` y `bf16` cubren las mismas escalas de magnitud para los números normales ($\sim 10^{\pm 38}$). Con 5 bits de exponente, el máximo de `fp16` es $65{,}504$.

<!--en:8bd06156-->
- **Los bits de la mantisa ($t$) determinan la precisión relativa:** En cualquier octava $[2^e, 2^{e+1})$, la distancia entre números consecutivos es $2^{e-t}$ ($\text{eps} = 2^{-t}$).

<!--en:d4e43903-->
::: {.slide title="Comparación de la distribución de bits en fp32, bf16 y fp16"}

<!--en:8b8d45c5-->
[Dos formas opuestas de repartir 16 bits]{.kicker}

<!--en:e282682a-->
- **`bf16` conserva menos bits de mantisa que `fp32`:** Al conservar los 8 bits del exponente, `bf16` cubre el mismo intervalo de exponentes que `fp32`. Así, los desbordamientos y subdesbordamientos son casi tan infrecuentes como en el entrenamiento en 32 bits.

<!--en:3c2484d6-->
- **`fp16` da prioridad a la mantisa frente al rango dinámico:** Sus 10 bits de mantisa permiten distinguir pasos $8\times$ más finos que en `bf16`. Con 5 bits de exponente, hay desbordamiento por encima de $65{,}504$ y se entra en la zona subnormal por debajo de $6.1 \times 10^{-5}$.

<!--en:8b809e20-->
::: {.slide title="Consulta de los límites numéricos con finfo"}

<!--en:4f57abfc-->
[Límites exactos de cada formato]{.kicker}

<!--en:f2f6d721-->
Se pueden consultar directamente en el código `max` (mayor valor finito), `tiny` (menor número normal positivo) y `eps` (distancia de $2^{-t}$ entre $1.0$ y el siguiente número representable):

<!--en:553ffcb8-->
- **Por qué importa más el rango dinámico que la precisión en el aprendizaje profundo:** Las activaciones y los gradientes abarcan muchos órdenes de magnitud a lo largo de las capas. Fuera del rango representable, los valores pasan a `inf` o a $0$, mientras que una mantisa con menos bits solo introduce un ligero ruido de cuantización.

<!--en:da9caba3-->
::: {.slide title="Por qué se estanca el entrenamiento con pesos de 16 bits: redondeo de actualizaciones pequeñas"}

<!--en:1500c236-->
[Absorción de las actualizaciones de parámetros]{.kicker}

<!--en:8ed7d580-->
- **Regla de los pesos maestros:** Para un peso $w = 1.0$, la distancia al siguiente valor mayor en `bf16` es $2^{-7} \approx 0.0078$. La distancia al vecino inferior es la mitad. Los umbrales de redondeo son aproximadamente $0.0039$ al sumar y $0.0020$ al restar. Si la magnitud del cambio queda por debajo del umbral correspondiente, la suma se redondea de nuevo a $1.0$ y la actualización se pierde, salvo que se acumule en `fp32`.

<!--en:1f640abd-->
::: {.slide title="Reglas de promoción de tipos para operandos de distinto tipo" except="tensorflow"}

<!--en:c7c4bdbe-->
[Aritmética con operandos de distinto tipo]{.kicker}

<!--en:afcbf4d4-->
- Al combinar formatos de punto flotante distintos, los operandos se promueven a un formato más amplio (`fp16 + fp32 -> fp32`, `fp16 + bf16 -> fp32`). Basta un solo búfer en `fp32` para que los cálculos posteriores de una pasada de 16 bits se ejecuten en fp32:

<!--en:5fcfa4be-->
::: {.slide title="Comprobación explícita de tipos de datos en TensorFlow" only="tensorflow"}

<!--en:c7c4bdbe-2-->
[Aritmética con operandos de distinto tipo]{.kicker}

<!--en:a4aab688-->
- TensorFlow rechaza la promoción implícita entre tipos (`InvalidArgumentError`) y exige una conversión explícita con `tf.cast`:

<!--en:12bf018f-->
::: {.slide title="Conversión de un modelo a 16 bits: la mitad de memoria para los pesos en inferencia"}

<!--en:3189d5d0-->
[Conversión del tipo de datos de todo el modelo]{.kicker}

<!--en:6d9a7fc1-->
- Al recorrer el árbol de estado y convertir los parámetros a 16 bits, se reduce a la mitad la memoria que ocupan los pesos (`814,120 B -> 407,060 B`).

<!--en:2925cdc0-->
::: {.slide title="Conversión de todos los parámetros a 16 bits"}

<!--en:3189d5d0-2-->
[Conversión del tipo de datos de todo el modelo]{.kicker}

<!--en:a0480104-->
::: {.slide title="Precisión mixta: pesos maestros en fp32 y cálculo en 16 bits"}

<!--en:5effde73-->
[Bucle de entrenamiento con precisión mixta automática (AMP)]{.kicker}

<!--en:ebbff779-->
El **entrenamiento con precisión mixta** (Micikevicius et al., 2018) separa la precisión de cálculo de la de almacenamiento:

<!--en:3d0aa97c-->
1. **Conversión para el cálculo:** Convertir los pesos maestros de `fp32` a `bf16` (o `fp16`). Usar ese formato para las multiplicaciones de matrices en las pasadas hacia adelante y hacia atrás y para almacenar las activaciones.

<!--en:825ea479-->
2. **Reducción en `fp32`:** Calcular las funciones de pérdida, las funciones softmax y las normalizaciones por capas en `fp32`.

<!--en:aa571651-->
3. **Actualización en `fp32`:** Aplicar los gradientes (y los momentos de Adam en `fp32`, $\mathbf{m}, \mathbf{v}$) directamente a los pesos maestros en `fp32`.

<!--en:4a26b7c3-->
::: {.slide title="Activación de la precisión mixta en cuatro líneas de código"}

<!--en:c5230a82-->
[Conversión automática de tipos y políticas de precisión en los frameworks]{.kicker}

<!--en:7bfb304a-->
Con una política de precisión o un gestor de contexto, los pesos se mantienen en `fp32` y las activaciones se producen en 16 bits:

<!--en:cc2647a3-->
::: {.slide title="El entrenamiento se estanca con pesos solo en bf16 y alcanza los resultados de fp32 con precisión mixta"}

<!--en:80ef6c1b-->
[Comparación del entrenamiento en Fashion-MNIST]{.kicker}

<!--en:a56529a7-->
Se entrenan MLP idénticos en Fashion-MNIST durante $1{,}000$ pasos de SGD con $\eta = 0.01$. La comparación de tres modos de precisión muestra por qué son imprescindibles los pesos maestros en `fp32`:

<!--en:491c1167-->
- **El 90 % de las actualizaciones se pierde por redondeo con pesos en `bf16`:** En el primer minilote, con pesos solo en `bf16`, cerca del $90\%$ de las actualizaciones no nulas de la primera capa tienen una magnitud inferior a la mitad de la separación local entre valores representables en `bf16`. La pérdida queda en $\sim 1.15$ tras $1{,}000$ pasos. Con precisión mixta, la curva de pérdida casi coincide con la de `fp32` ($\sim 0.85$).

<!--en:aa5d80c8-->
::: {.slide title="Por qué un modelo de 8000 millones de parámetros sigue necesitando 128 GB de memoria estática para entrenarse con precisión mixta"}

<!--en:a8221560-->
[Uso de memoria en el entrenamiento y en la inferencia]{.kicker}

<!--en:d5d18fe7-->
- **La memoria estática mínima de entrenamiento sigue siendo de `128 GB`:** La precisión mixta requiere conservar los pesos maestros en `fp32` (`32 GB`), los gradientes en `fp32` (`32 GB`) y los momentos de Adam en `fp32`, $\mathbf{m}, \mathbf{v}$ (`64 GB`). Para la pasada hacia adelante, los pesos maestros se convierten a 16 bits.

<!--en:9ee3131d-->
- **Ventajas de la precisión mixta:** Reduce a la mitad la **memoria de activaciones de la pasada hacia adelante**, que es dinámica, y duplica el throughput de la multiplicación de matrices en los Tensor Core.

<!--en:5123d8cd-->
::: {.slide title="Medición del subdesbordamiento de gradientes en fp16"}

<!--en:b7a98ba1-->
[Por qué fp16 necesita el escalado de la pérdida]{.kicker}

<!--en:c6973b6f-->
::: {.slide title="Subdesbordamiento de gradientes en fp16 y escalado dinámico de la pérdida"}

<!--en:b7a98ba1-2-->
[Por qué fp16 necesita el escalado de la pérdida]{.kicker}

<!--en:cce47e23-->
- **Un tercio de los gradientes entra en la zona subnormal:** Sin escalado (`scale 1`), cerca de un tercio de los gradientes no nulos de la primera capa tienen una magnitud inferior a $2^{-14}$ y un $\sim 0.1\text{--}0.2\%$ de los gradientes no nulos se redondea a cero.

<!--en:8fe130bd-->
- **Escalado de la pérdida ($S = 2^{16}$):** Al multiplicar la pérdida por $S$ antes de la retropropagación, todos esos gradientes quedan dentro del intervalo normal de `fp16`.

<!--en:fae3259d-->
::: {.slide title="Escalado dinámico automático de la pérdida en la práctica" only="pytorch,tensorflow"}

<!--en:fa9956b9-->
[GradScaler y LossScaleOptimizer]{.kicker}

<!--en:f35fd1f7-->
- El **escalado dinámico de la pérdida** comienza con un factor de escala $S$ grande. Se omite el paso del optimizador y se reduce $S$ a la mitad cada vez que un gradiente toma el valor `inf` o `NaN`. Tras varios pasos consecutivos con gradientes finitos, se duplica $S$:

<!--en:a10ccbab-->
::: {.slide title="Cuándo usar bf16, fp16 o TF32"}

<!--en:3a5b3b6f-->
[Guía para elegir la precisión según el hardware]{.kicker}

<!--en:cd9709ea-->
- **Precisión mixta con `bfloat16` (opción predeterminada en Ampere, Hopper y TPU):** Los pesos maestros se conservan en `fp32` y los cálculos se hacen en `bf16`, **sin necesidad de escalar la pérdida**.

<!--en:6061c698-->
- **Precisión mixta con `float16` y `GradScaler` (GPU Volta y Turing):** Evita el subdesbordamiento de los gradientes debido al exponente de 5 bits.

<!--en:297bb0cd-->
- **Modo de cálculo TensorFloat-32 (`TF32`):** Opera con tensores `fp32`. Al multiplicar matrices, redondea internamente las entradas a 10 bits de mantisa.

<!--en:0492b1a7-->
::: {.slide title="Riesgos numéricos: del desbordamiento a NaN y cálculo de log-sum-exp"}

<!--en:e0801be8-->
[Cálculos dentro del intervalo representable en 16 bits]{.kicker}

<!--en:cbb4411b-->
- **Log-sum-exp con desplazamiento:** Restar $m = \max_i x_i$ antes de calcular las exponenciales evita que el término $e^{12} \approx 163{,}000 > 65{,}504$ se desborde y dé `inf`, lo que podría producir un `NaN` en operaciones posteriores.

<!--en:cf57fcb3-->
::: {.slide title="Riesgo numérico: estancamiento de las sumas acumuladas en 16 bits"}

<!--en:e5c2ed8c-->
[Reducciones con acumulación en fp32]{.kicker}

<!--en:60c4ba08-->
- Entre $2$ y $4$, la separación entre valores `fp16` adyacentes es de $2^{-9}$. Por eso, cada vez que se calcula $2 + 2^{-10}$, el resultado se redondea de nuevo a $2.0$. Usar siempre acumuladores en `fp32` para las sumas y las normalizaciones.

<!--en:07f63548-->
::: {.slide title="Repaso de conceptos: formatos de punto flotante y precisión mixta"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:01f25877-->
Resolver a mano estas tres preguntas sobre precisión numérica:

<!--en:27d0c9af-->
1. En `bfloat16` (7 bits de mantisa), ¿qué separación hay entre dos números representables consecutivos en el intervalo $[512, 1024)$? ¿Qué resultado da `bf16(1000.0) + bf16(1.0)`?

<!--en:961ae03f-->
2. Un elemento del gradiente tiene magnitud $g = 2 \times 10^{-6}$. En `fp16` sin escalado (`tiny` $= 6.1 \times 10^{-5}$, mínimo subnormal positivo $= 6.0 \times 10^{-8}$), ¿se representa $g$ como número normal, subnormal o cero? ¿Qué ocurre al multiplicarlo por $S = 2^{16}$?

<!--en:7ef24957-->
3. Si el escalado dinámico de la pérdida detecta un gradiente `inf` en el paso $t$, ¿por qué debe omitirse la actualización de los momentos $\mathbf{m}$ y $\mathbf{v}$ de Adam en vez de sustituir el elemento `inf` por cero?

<!--en:557b98b6-->
**Respuestas:**

<!--en:c4dd3a33-->
1. **La separación es de $2^{9 - 7} = 4.0$, por lo que $1000.0 + 1.0 = 1000.0$:** Como $512 = 2^9$, los valores consecutivos de `bf16` distan $4$ entre sí. Un incremento de $1$ es menor que la mitad de esa separación ($2.0$) y se pierde al redondear.

<!--en:fc70e501-->
2. **Subnormal sin escalado (quedan $\sim 5$ bits de precisión) y normal con escalado:** El valor escalado es $S \cdot g = 65{,}536 \times 2 \times 10^{-6} \approx 0.131$ y se representa con los 10 bits de mantisa de `fp16`.

<!--en:97f83244-->
3. **Actualizar $\mathbf{m}, \mathbf{v}$ con `inf` hace que Adam produzca valores `NaN` en los pasos siguientes sin posibilidad de recuperación**. Sustituir `inf` por $0$ falsea el historial de los momentos de los parámetros cuyos gradientes tienen mayor magnitud.

<!--en:8ca49a5e-->
::: {.slide title="Resumen: formatos numéricos y precisión mixta"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a2e07a05-->
- **Ventajas y limitaciones de cada formato:** En `fp32` ($1+8+23$) se almacenan los pesos maestros y los momentos de Adam. También se usa este formato para acumular las reducciones. El formato `bf16` ($1+8+7$) ofrece un rango dinámico comparable al de `fp32` y permite entrenar sin escalar la pérdida. El formato `fp16` ($1+5+10$) requiere el escalado dinámico de la pérdida $S \cdot L$.

<!--en:bcd05c66-->
- **Precisión mixta automática (AMP):** Los pesos maestros en `fp32` se convierten a 16 bits para las multiplicaciones de matrices y las activaciones. Así se iguala la convergencia de `fp32` y se reduce a la mitad la memoria de activaciones.

<!--en:d0162d32-->
- **Reducciones estables:** Usar `logsumexp` con desplazamiento para evitar el desbordamiento y acumuladores en `fp32` para evitar que la suma parcial deje de crecer.
