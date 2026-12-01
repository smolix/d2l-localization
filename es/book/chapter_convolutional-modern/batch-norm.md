<!--en:d8eab9a9-->
# Capas de normalización

<!--en:e56249eb-->
Cuando entrenamos LeNet en la :numref:`sec_lenet`, la tasa de aprendizaje que había funcionado bien para un perceptrón multicapa (en inglés, multilayer perceptron, MLP) dio malos resultados. Con una tasa de 0.1, la exactitud de validación se mantuvo durante varias épocas al nivel del azar y al cabo de diez solo alcanzó alrededor del 73 %. Para alcanzar cerca del 89 %, tuvimos que multiplicar la tasa de aprendizaje por veinte, hasta 2.0, y entrenar la red durante 30 épocas. En la :numref:`sec_blocks` encontramos la misma dificultad. Con una tasa de aprendizaje máxima de 0.1, VGG se entrenó sin problemas, mientras que el entrenamiento de NiN y GoogLeNet se estancó o divergió. Una red de cinco capas no debería ser tan sensible al tamaño de paso. ¿Por qué depende tanto de la arquitectura la elección de una tasa de aprendizaje que funcione? ¿Podemos introducir una capa en la red para eliminar esa fragilidad?

<!--en:e8b34625-->
El problema de fondo es que la escala de la señal y la del gradiente cambian a medida que ambos se propagan de una capa a otra. En cada una de las cuatro capas con activación sigmoide de LeNet, el gradiente retropropagado se multiplica por un factor de como máximo $1/4$. Por eso, las actualizaciones en las primeras capas son diminutas en comparación con las de las últimas, y ninguna tasa de aprendizaje resulta adecuada para toda la red. Aumentar la profundidad agrava el problema porque cada capa cambia la escala de las activaciones que recibe la siguiente. Con activaciones ReLU y una inicialización cuidadosa (:numref:`subsec_he_init`), la varianza de las activaciones está equilibrada entre capas en el paso cero. Sin embargo, nada mantiene ese equilibrio una vez que empezamos a actualizar los pesos con los gradientes.

<!--en:e37f2d69-->
La *normalización por lotes* (en inglés, batch normalization) :cite:`Ioffe.Szegedy.2015` resuelve este problema de forma dinámica durante todo el entrenamiento. Se aplica justo antes de la no linealidad de una capa. Primero estandariza cada característica con la media y la varianza de esa característica en el minilote actual (en inglés, minibatch). Luego aplica una escala y un desplazamiento aprendidos. Esta sencilla transformación estabiliza tanto las activaciones en la pasada hacia adelante como los gradientes en la pasada hacia atrás. Además, hace que cada capa normalizada sea invariante a los cambios de escala de sus pesos. Como veremos, con la normalización por lotes LeNet se entrena sin problemas tanto con la tasa de aprendizaje del MLP como en todo un intervalo de tamaños de paso cuyo máximo es 300 veces el mínimo. La normalización por lotes y las conexiones residuales que veremos en la sección siguiente hicieron posible entrenar redes de más de cien capas. Aún se debate qué mecanismos explican exactamente todos los beneficios observados en la práctica. Sin embargo, la normalización por lotes acopla los ejemplos de un mismo minilote y pierde eficacia cuando los minilotes son muy pequeños. En la segunda mitad de esta sección presentamos la *normalización por capas* (en inglés, layer normalization) y la *normalización por grupos* (en inglés, group normalization), que normalizan cada ejemplo por separado.

<!--en:22ec41e3-->
## Normalización por lotes

<!--en:8b3ff613-->
### Estandarización por minilote

<!--en:e224ffde-->
Consideremos una sola característica de preactivación que una capa totalmente conectada calcula para un minilote $\mathcal{B}$ de $m$ ejemplos. Los valores resultantes son los escalares $x_1, \ldots, x_m$. La normalización por lotes calcula la media muestral y la varianza muestral de estos valores en el minilote,

<!--en:3cc0f4e3-->
y transforma cada valor mediante

<!--en:14583b99-->
Tras estandarizar la característica con esta fracción, su media en el minilote es cero y su varianza es $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$. Esta varianza se aproxima a 1 cuando la varianza muestral es mucho mayor que la constante $\epsilon > 0$ (por lo general, $10^{-5}$). La constante evita la división por cero cuando la característica toma el mismo valor en todos los ejemplos del minilote. En una capa con varias características, cada una se normaliza por separado con su propia media y varianza en el minilote.

<!--en:8a3b4680-->
Comprobémoslo con un ejemplo. Los cuatro valores $(2, 4, 6, 8)$ tienen media 5 y varianza $(9 + 1 + 1 + 9)/4 = 5$. Si despreciamos $\epsilon$, al estandarizarlos obtenemos $(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$. Bajo ese mismo supuesto, tanto con $(20, 40, 60, 80)$ como con $(102, 104, 106, 108)$ obtenemos exactamente los mismos cuatro números. La estandarización elimina el efecto de un cambio de escala positivo y de un desplazamiento constante de la característica de entrada.

<!--en:9120362f-->
Sin embargo, una media nula y una varianza unitaria no son necesariamente ideales para todas las funciones de activación que se apliquen después. Por ejemplo, una sigmoide se comporta de forma casi lineal con entradas de varianza unitaria. Para recuperar toda la capacidad expresiva, la :eqref:`eq_batchnorm` introduce dos parámetros entrenables por característica, una *escala* $\gamma$ y un *desplazamiento* $\beta$. Los inicializamos con $\gamma = 1$ y $\beta = 0$ y los entrenamos junto con los pesos de la red. Si asignamos a $\gamma$ y $\beta$ la desviación estándar y la media verdaderas de la característica en el conjunto de datos, respectivamente, recuperamos la característica original sin normalizar, salvo las fluctuaciones debidas al muestreo del minilote. Por tanto, la normalización por lotes conserva la capacidad expresiva de la red.

<!--en:b651f2b7-->
### Invariancia de escala

<!--en:cf7aaf74-->
Eliminar la escala de las características tiene dos efectos importantes en la optimización. El primero es inmediato y explica por qué la normalización por lotes resuelve el problema de LeNet. Supongamos que una característica varía muy poco entre los ejemplos del minilote, como ocurre cuando las salidas de las sigmoides se concentran cerca de $1/2$. Si el efecto de la constante de estabilización es despreciable, al dividir la característica centrada por su pequeña desviación estándar $\hat{\sigma}_\mathcal{B}$ recuperamos la varianza unitaria en la pasada hacia adelante. Por la regla de la cadena, en la pasada hacia atrás aparece el mismo factor de amplificación $1/\hat{\sigma}_\mathcal{B}$. Este cambio automático de escala contrarresta tanto el desvanecimiento de la señal como el desvanecimiento del gradiente.

<!--en:23531496-->
El segundo efecto es más sutil y actúa sobre los propios pesos de la capa. Escribamos $x_i = \mathbf{w}^\top \mathbf{h}_i + b$ para la preactivación del ejemplo $i$. Si multiplicamos $\mathbf{w}$ y $b$ por cualquier constante positiva $a > 0$, cada valor $x_i$, la media y la desviación estándar de esos valores se multiplican por $a$. Por tanto, si despreciamos $\epsilon$, la salida normalizada sigue siendo la misma:

<!--en:a30e3f63-->
Por tanto, la pérdida depende solo de la *dirección* de $\mathbf{w}$ y es independiente de su norma euclidiana. Al derivar ambos miembros de la igualdad respecto a $\mathbf{w}$, vemos que el gradiente en $a \mathbf{w}$ es $1/a$ veces el gradiente en $\mathbf{w}$ :cite:`Ioffe.Szegedy.2015`. Así, a los pesos de menor norma les corresponden gradientes mayores y a los de mayor norma, gradientes menores.

<!--en:e2a9f2c0-->
Veamos qué ocurre si elegimos una tasa de aprendizaje $\eta$ demasiado alta. Como la pérdida es constante a lo largo de la semirrecta que parte del origen y pasa por $\mathbf{w}$, el gradiente $\mathbf{g}$ es ortogonal a $\mathbf{w}$. Así, cada paso del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con gradiente distinto de cero aumenta estrictamente la norma del vector de pesos, pues $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$. Un paso excesivamente grande aumenta con rapidez $\|\mathbf{w}\|$, lo que a su vez reduce todos los gradientes posteriores en el mismo factor. Este bucle de retroalimentación estabiliza automáticamente el entrenamiento cuando la tasa de aprendizaje es alta :cite:`Arora.Li.Lyu.2019`.

<!--en:c1c22d9c-->
Tengamos presentes las limitaciones de este análisis. En rigor, supone que usamos SGD básico sin decaimiento de pesos (en inglés, weight decay). Con decaimiento de pesos, las normas de los pesos alcanzan un equilibrio cuando el aumento que produce el paso de gradiente compensa la reducción que produce el decaimiento. Además, el análisis solo se aplica a las capas seguidas inmediatamente de una normalización, lo que excluye la capa de salida final de un clasificador. La invariancia de escala tampoco puede impedir que el entrenamiento diverja en los primeros pasos, antes de que crezcan las normas de los pesos. Aun con estas limitaciones, la invariancia de escala ofrece la explicación más clara de por qué las redes normalizadas toleran intervalos mucho más amplios de tasas de aprendizaje.

<!--en:5a5aaace-->
### Capas totalmente conectadas y capas convolucionales

<!--en:6e69d93b-->
En una capa totalmente conectada con pesos $\mathbf{W}$, sesgo $\mathbf{b}$ y no linealidad $\phi$, la normalización por lotes se aplica entre la transformación afín y la función de activación, como propusieron :citet:`Ioffe.Szegedy.2015`:

<!--en:5692d9dc-->
Aquí, cada unidad de salida se trata como una característica distinta. Para cada una se calculan la media y la varianza en el minilote y se usan parámetros propios $\gamma_j$ y $\beta_j$.

<!--en:0b65ca2f-->
En una capa convolucional, la normalización por lotes conserva la equivarianza a traslaciones al tratar cada *canal* de salida como una característica. Para calcular una sola media y una sola varianza por canal, se toman en cuenta los $m$ ejemplos del minilote *y* las $p \times q$ posiciones espaciales ($m \cdot p \cdot q$ valores por canal). En la primera capa convolucional de LeNet (6 canales de $28 \times 28$ y un tamaño del lote de 128), las estadísticas de cada canal se calculan a partir de $128 \cdot 28 \cdot 28 = 100{,}352$ elementos. Por eso son mucho más estables que las calculadas con los 128 elementos por unidad de una capa densa. Del mismo modo, todas las posiciones espaciales de un canal comparten los dos escalares $\gamma$ y $\beta$, de modo que la capa normalizada conserva la equivarianza a traslaciones.

<!--en:8ac5cc0f-->
### Entrenamiento y predicción

<!--en:875adeaa-->
Durante la inferencia, un modelo desplegado suele evaluar una imagen a la vez. La predicción para una entrada dada debe ser determinista e independiente de las demás imágenes que coincidan en el minilote. Por eso, la normalización por lotes tiene dos modos de funcionamiento. En *modo de entrenamiento*, la capa normaliza las entradas con las estadísticas del minilote actual, como en la :eqref:`eq_batchnorm`. Después de cada paso, actualiza las medias móviles exponenciales $\hat{\mu}$ y $\hat{\sigma}^2$ (con valores iniciales de 0 y 1, respectivamente):

<!--en:07007bfa-->
El *factor de decaimiento* $\rho$ determina la ventana efectiva de estas estadísticas acumuladas. Un minilote de hace $k$ pasos tiene un peso de $(1 - \rho)\rho^k$. Con $\rho = 0.9$, ese peso se reduce a la mitad aproximadamente cada siete pasos. Así, la ventana efectiva abarca unos $1/(1 - \rho) = 10$ minilotes recientes (de los 469 minilotes de tamaño 128 por época en Fashion-MNIST). En *modo de predicción*, la capa fija las estimaciones acumuladas de la media y la varianza y las usa para normalizar cada entrada. La normalización por lotes se reduce así a una transformación afín fija y determinista. Al igual que el dropout (véase la :numref:`sec_dropout`), la normalización por lotes se comporta de forma distinta durante el entrenamiento y la evaluación.

<!--en:7fa1e9f4-->
Conviene tener presente una conocida discrepancia entre las API de las bibliotecas. En algunos frameworks, el parámetro $\rho$ se llama `momentum`, mientras que en otros es $1 - \rho$ lo que se denomina `momentum`. Ninguna de las dos convenciones tiene relación con el momentum de la optimización. En todo el capítulo usamos $\rho = 0.9$ y $\epsilon = 10^{-5}$ y especificamos estos valores cuando difieren de los predeterminados del framework.

<!--en:6275dcac-->
## Implementación desde cero

<!--en:82349654-->
La función `batch_norm` que definimos a continuación implementa la :eqref:`eq_batchnorm` y la :eqref:`eq_bn_running` para los modos de entrenamiento y predicción. Admite tanto entradas de capas totalmente conectadas (2D) como entradas de capas convolucionales (4D).

<!--en:36418d60-->
Las imágenes se almacenan con los ejes en el orden (ejemplos, canales, altura, anchura), por lo que el eje de canales es el 1.

<!--en:739885b6-->
Las imágenes se almacenan con los ejes en el orden (ejemplos, altura, anchura, canales), por lo que el eje de canales es el último.

<!--en:de3e3273-->
Para encapsular `batch_norm` en una capa `BatchNorm`, hay que mantener dos tipos de estado. El primero comprende los parámetros entrenables (`gamma` y `beta`), que el optimizador actualiza. El segundo comprende los búferes no entrenables (`moving_mean` y `moving_var`). El optimizador los ignora, pero el módulo los guarda en disco y los transfiere a las GPU junto con los pesos.

<!--en:dcb6990a-->
`autograd.is_training()` devuelve verdadero dentro de `autograd.record()` (el entrenador registra cada paso de entrenamiento), por lo que no hace falta un indicador aparte para el modo. Las estadísticas acumuladas se guardan como parámetros con `grad_req='null'` y no reciben gradiente.

<!--en:1716b73d-->
`register_buffer` registra un tensor que `model.to(device)` traslada y `state_dict()` guarda, pero que `parameters()` no devuelve. El valor del atributo `self.training` se fija mediante `model.train()` y `model.eval()`. El entrenador llama al primero antes del entrenamiento y al segundo antes de la validación.

<!--en:02781d76-->
`add_weight(..., trainable=False)` crea variables que la capa guarda y que el optimizador ignora. Keras pasa `training=True` a `call` durante los pasos de entrenamiento.

<!--en:b37493b3-->
NNX guarda las estadísticas acumuladas en variables de tipo `BatchStat`. El optimizador las ignora porque solo actualiza las de tipo `Param`. El entrenador crea una vista del modelo para el entrenamiento con `deterministic=False` y otra para la predicción con `deterministic=True`. La función `set_view` recibe este indicador.

<!--en:41d61185-->
Para verificar la implementación desde cero, aplicamos `BatchNorm` y la capa integrada del framework, ambas con $\rho = 0.9$ y $\epsilon = 10^{-5}$, al mismo minilote. El minilote contiene 128 mapas de características de seis canales de $28 \times 28$, cuyos valores muestreamos de una distribución con media 2 y desviación estándar 3. Comprobamos que cada canal de salida tiene media 0 y varianza 1 y que la salida de nuestra implementación coincide con la de la capa integrada. También comprobamos que las medias móviles se actualizan correctamente tras un paso.

<!--en:a9c1549e-->
En cada canal, la media es cero salvo por el redondeo en precisión simple. La varianza es prácticamente unitaria, con una pequeña diferencia debida a la constante de estabilización y al redondeo. La salida de nuestra implementación difiere de la de la capa integrada en no más de $10^{-6}$. Tras un solo minilote, cada media móvil ha recorrido una fracción $1 - \rho = 0.1$ de la distancia entre 0 y la media de su canal en el minilote, cercana a 2.

<!--en:867943c9-->
`nn.BatchNorm2d(6)` usa el valor predeterminado de PyTorch, `momentum=0.1`, que en nuestra notación corresponde a $\rho = 0.9$.

<!--en:43014826-->
## LeNet con normalización por lotes

<!--en:a445abe5-->
Volvamos a LeNet (:numref:`sec_lenet`) y pongamos a prueba la normalización por lotes. `BNLeNet` conserva la misma inicialización de Xavier e inserta una capa integrada de normalización por lotes después de cada una de las cuatro capas ocultas de LeNet, justo antes de la activación sigmoide. Las cuatro capas son las convolucionales de 6 y 16 canales y las densas de 120 y 84 unidades. Desactivamos los sesgos en esas cuatro capas porque al restar la media del minilote se cancela por completo cualquier sesgo aditivo que preceda inmediatamente a la normalización por lotes. El parámetro $\beta$ cumple entonces la función del sesgo. Para las $6 + 16 + 120 + 84 = 226$ características normalizadas, sustituimos 226 sesgos por 226 pares $(\gamma, \beta)$. Así añadimos solo 226 parámetros entrenables a los 61 706 de LeNet.

<!--en:6a087edb-->
En Gluon, `BatchNorm` usa por defecto `momentum=0.9`, que corresponde a $\rho$, y `epsilon=1e-5`. La función `init.Xavier()` extrae los pesos de las capas convolucionales y densas de la distribución uniforme de Xavier y deja la escala y el desplazamiento de cada capa de normalización por lotes en 1 y 0, respectivamente.

<!--en:42205d61-->
`LazyBatchNorm2d` normaliza cada canal de una entrada de cuatro ejes y `LazyBatchNorm1d` normaliza cada característica de una entrada de dos ejes. El valor predeterminado `momentum=0.1` corresponde en nuestra notación a $\rho = 0.9$. El otro valor predeterminado, `eps=1e-5`, coincide con el que usamos para $\epsilon$. `BNLeNet` reutiliza la función `weight_init` de LeNet. Solo la capa de salida tiene un sesgo que esta función inicializa en cero.

<!--en:5733f14b-->
En Keras, `BatchNormalization` usa por defecto `momentum=0.99` y `epsilon=1e-3`, por lo que especificamos $\rho = 0.9$ y $\epsilon = 10^{-5}$. El parámetro `momentum` corresponde a $\rho$, como en nuestra implementación. Keras usa por defecto la inicialización de Xavier (`glorot_uniform`) e inicializa en cero el sesgo de la capa de salida.

<!--en:41658cf6-->
En Flax, `nnx.BatchNorm` usa por defecto `momentum=0.99`, por lo que especificamos $\rho = 0.9$. El valor predeterminado de `epsilon` es $10^{-5}$. Por defecto, la capa calcula la varianza como la media de los cuadrados menos el cuadrado de la media. Este cálculo pierde precisión cuando la media es grande respecto a la desviación estándar. Con `use_fast_variance=False`, la capa resta la media antes de elevar los valores al cuadrado, como en nuestra implementación. Flax usa por defecto el relleno `'SAME'`, por lo que especificamos `'VALID'` en la segunda convolución. La salida aplanada tiene $16 \cdot 5 \cdot 5 = 400$ elementos.

<!--en:e5fbde30-->
Antes de entrenar, veamos cómo influye la tasa de aprendizaje en el modo de predicción. Las medias móviles llevan un retraso de unos diez minilotes. Mientras los pesos cambian con rapidez, esas medias reflejan un estado ligeramente anterior de la red. Con una tasa de aprendizaje constante de 0.1, la exactitud de validación de `BNLeNet` en modo de predicción puede caer de golpe 10 puntos porcentuales o más en algunas épocas, incluso en la última. El problema se resuelve al reducir gradualmente la tasa de aprendizaje hasta cero. A medida que disminuye el tamaño de paso, los pesos se estabilizan y las medias móviles se ajustan a las estadísticas de la red final. Por eso retomamos la programación cosenoidal de la tasa de aprendizaje con calentamiento de la :numref:`sec_alexnet`, que estudiaremos con más detalle en el :numref:`chap_optimization`. El calentamiento ocupa la primera décima parte de los pasos indicados por `num_steps`. A partir de `d2l.LeNet` definimos la subclase `CosineLeNet` para que ambos modelos sigan la misma programación.

<!--en:74f1f1c6-->
Entrenemos `CosineLeNet` y `BNLeNet` en las mismas condiciones (tasa de aprendizaje máxima de 0.1, tamaño del lote de 128 y 10 épocas) y registremos la exactitud de validación en cada época.

<!--en:ac6f42a5-->
Al trazar las curvas de exactitud de validación por época guardadas en `curves`, podemos comparar directamente la velocidad de convergencia de `CosineLeNet` y `BNLeNet`.

<!--en:e5d7e7da-->
También imprimimos la exactitud de validación al cabo de 10 épocas (`acc[-1]`) que guardamos en `curves` para cada modelo. Así comparamos el rendimiento final de ambos.

<!--en:a2d5d289-->
Sin normalización por lotes, la exactitud de LeNet se estanca en el nivel del azar (10 %) durante las primeras dos a cinco épocas y al cabo de diez solo llega a cerca del 60 %. Este resultado queda por debajo del 73 % de la :numref:`sec_lenet`, posiblemente porque el decaimiento cosenoidal reduce a la mitad el tamaño de paso medio. Con normalización por lotes, la misma arquitectura supera el 70 % ya en la primera época y alcanza cerca del 88 % al cabo de diez. Así casi iguala la exactitud de entre el 88 % y el 90 % que LeNet sin normalización solo alcanzó con una tasa de aprendizaje veinte veces mayor y el triple de épocas. Observemos también cómo se aplana gradualmente la curva en las últimas épocas a medida que la tasa de aprendizaje disminuye hasta cero. Los 226 parámetros adicionales no ampliaron la capacidad de representación de la red. Su efecto fue situar las activaciones y los gradientes de cada capa en una escala adecuada.

<!--en:356e3195-->
Sin embargo, comparar los modelos con una sola tasa de aprendizaje deja abierta una pregunta importante. ¿La normalización por lotes solo cambia el tamaño de paso óptimo o amplía el intervalo de tasas de aprendizaje con las que se puede entrenar la red? Para averiguarlo, hacemos un barrido de valores de la tasa de aprendizaje máxima de 0.03 a 10, un intervalo que abarca un factor de aproximadamente 300. Representamos la exactitud de validación de ambos modelos al cabo de 10 épocas.

<!--en:e97c29d2-->
El barrido de valores da una respuesta clara. LeNet sin normalización solo funciona bien en un intervalo estrecho, aproximadamente de 1 a 3, donde alcanza una exactitud de entre el 84 % y el 87 %. Por debajo de ese intervalo, aprende demasiado despacio en 10 épocas. Con una tasa de 10, el entrenamiento se vuelve errático y a veces la exactitud se estanca en el nivel del azar. En cambio, `BNLeNet` supera aproximadamente el 85 % con *cada una* de las tasas de aprendizaje ensayadas entre 0.03 y 10. Con tasas de 1 o más, alcanza cerca del 91 %, tres puntos porcentuales más que con 0.1. La red sin normalización exige ajustar la tasa dentro de un intervalo que abarca un factor de tres. La red normalizada se entrena sin problemas en un intervalo que abarca un factor de aproximadamente 300, tal como predijo el análisis de la invariancia de escala. Sin embargo, este intervalo tiene un límite superior porque la capa de salida sigue sin normalizarse.

<!--en:736faea4-->
Los beneficios de la normalización por lotes en redes profundas van más allá de lo que explica la hipótesis del cambio de covariables interno (en inglés, internal covariate shift) :cite:`Ioffe.Szegedy.2015`. Estudios posteriores mostraron que la normalización por lotes suaviza el paisaje de la función de pérdida y los gradientes :cite:`Santurkar.Tsipras.Ilyas.ea.2018`. También mantiene equilibradas las escalas de las activaciones y los gradientes de una capa a otra. La invariancia de la salida normalizada ante cambios de escala de los pesos de las capas ocultas permite que el tamaño de paso efectivo se autorregule incluso con tasas de aprendizaje altas. Además, introduce un leve ruido de minilote que tiene un efecto regularizador similar al del dropout :cite:`Luo.Wang.Shao.ea.2018,brock2021nfnet`.

<!--en:172ed380-->
## Normalización sin estadísticas del lote

<!--en:02ca3136-->
En una capa de una red neuronal, es poco habitual que la salida de un ejemplo dependa de los demás ejemplos de su minilote. Este acoplamiento presenta dos inconvenientes prácticos. En primer lugar, las estadísticas del minilote pierden fiabilidad al disminuir el tamaño del lote. En el caso extremo de una capa totalmente conectada con un minilote de un solo ejemplo, cada elemento coincide con la media de su característica. Por tanto, cada activación estandarizada vale 0 y la salida de la capa es la constante $\beta$, sea cual sea la entrada. En tareas que requieren mucha memoria, como la detección de objetos y la segmentación semántica, a menudo solo caben una o dos imágenes de alta resolución por GPU. Con esos tamaños de lote, las estadísticas presentan el mayor ruido. En segundo lugar, la normalización por lotes calcula funciones distintas en los modos de entrenamiento y de predicción. Si las estadísticas acumuladas dejan de reflejar la distribución de las entradas de prueba, la exactitud puede disminuir sin que se advierta. Esto puede ocurrir, por ejemplo, tras un ajuste fino (en inglés, fine-tuning) en otro dominio, y la causa puede ser muy difícil de localizar.

<!--en:97dc7ae3-->
Ambas limitaciones desaparecen si calculamos las estadísticas de normalización *dentro de cada ejemplo por separado*. La :numref:`fig_norm_axes` compara las capas de normalización de esta familia en un tensor de activaciones convolucionales con eje de lote $N$, eje de canales $C$ y ejes espaciales $H \cdot W$. Todas las variantes usan exactamente la misma fórmula de estandarización. Solo difieren en qué elementos se agrupan para compartir una media y una varianza.

<!--en:9204beca-->
![Métodos de normalización de activaciones con $N$ ejemplos, $C$ canales y $H\cdot W$ posiciones espaciales. Los números sombreados comparten una media y una varianza. La normalización por lotes promedia, para cada canal, los valores de todo el minilote y de todas las posiciones. La normalización por capas promedia, para cada ejemplo, los valores de todos los canales y posiciones. En cada ejemplo, la normalización por grupos toma todas las posiciones de un grupo de canales y la normalización por instancias toma las de un solo canal. En los Transformers y en ConvNeXt, la normalización por capas promedia los valores de los canales en una misma posición.](../img/arch-norm-axes.svg)

<!--en:166c5c32-->
### Normalización por capas

<!--en:c131c077-->
La *normalización por capas* :cite:`Ba.Kiros.Hinton.2016` trata cada ejemplo por separado y estandariza en conjunto sus $n$ características $\mathbf{x} = (x_1, \ldots, x_n)$:

<!--en:c45dacf4-->
Es la :eqref:`eq_batchnorm` con los ejes intercambiados. En vez de promediar una característica entre varios ejemplos, promediamos las características de un solo ejemplo. Conservamos una escala $\gamma_j$ y un desplazamiento $\beta_j$ entrenables por característica. Como ningún otro ejemplo interviene en el cálculo, la normalización por capas funciona igual con cualquier tamaño del lote, tanto en modo de entrenamiento como en modo de predicción. Tampoco necesita estadísticas acumuladas. En la práctica, la arquitectura determina los ejes sobre los que la «normalización por capas» calcula las estadísticas. En un tensor convolucional, el cálculo puede abarcar todos los canales y todas las posiciones espaciales de un ejemplo (segundo panel de la :numref:`fig_norm_axes`). En cambio, los Transformers normalizan el vector de características de cada token por separado. De forma similar, ConvNeXt (:numref:`sec_convnext`) normaliza el vector de canales de cada píxel sin promediar entre posiciones espaciales (panel del extremo derecho).

<!--en:fdefa096-->
### Normalización por grupos y por instancias

<!--en:a2b632d1-->
La *normalización por grupos* :cite:`wu2018groupnorm` se diseñó específicamente para las capas convolucionales. Divide los $c$ canales en $G$ grupos de $c/G$ canales. En cada ejemplo, estandariza en conjunto los $(c/G) \cdot p \cdot q$ elementos de cada grupo y después aplica una escala y un desplazamiento aprendidos por canal. El número de grupos permite pasar gradualmente de un extremo al otro. Con $G = 1$, las estadísticas se calculan sobre todos los canales y posiciones (normalización espacial por capas en la :numref:`fig_norm_axes`). Con $G = c$, se normaliza por separado cada canal de cada ejemplo, lo que se conoce como *normalización por instancias* (en inglés, instance normalization). Con valores intermedios (por lo general, $G = 32$), cada grupo contiene suficientes elementos para obtener estadísticas fiables sin obligar a que canales de características no relacionadas compartan una media y una varianza. A continuación, usamos un lote de 32 tensores (16 canales, 4 grupos) para comprobar que, tras la estandarización, cada rebanada `(example, group)` tiene media cero y varianza prácticamente unitaria. También comprobamos que normalizar el primer ejemplo por separado produce exactamente la misma salida que normalizarlo dentro del lote completo.

<!--en:66985a96-->
Como esperábamos, cada grupo tiene media cero salvo por el redondeo y varianza prácticamente unitaria debido a la pequeña constante de estabilización. La salida del primer ejemplo es estrictamente independiente del resto del lote. ¿Se pierde exactitud a cambio de esa independencia? Con lotes grandes, la pérdida es mínima. En ImageNet, con ResNet-50 y 32 imágenes por GPU, :citet:`wu2018groupnorm` obtuvieron un error top-1 del 23.6 % con normalización por lotes y del 24.1 % con normalización por grupos. Sin embargo, al reducir el lote a 2 imágenes por GPU, el error de la normalización por lotes se dispara al 34.7 %, mientras que el de la normalización por grupos se mantiene en el 24.1 %. Por eso, la normalización por grupos es la opción habitual para los modelos de detección y segmentación que se entrenan con lotes pequeños por GPU.

<!--en:7737984e-->
### Redes sin capas de normalización

<!--en:1d14a901-->
Además de normalizar las activaciones, hay otras formas de mantener la escala de las señales en niveles adecuados en las redes convolucionales profundas. Con las *redes sin capas de normalización* (en inglés, normalizer-free networks, NFNets) :cite:`brock2021nfnet` se entrenaron arquitecturas profundas de tipo ResNet sin una sola capa de normalización. Su exactitud en ImageNet estuvo entre las mejores de los modelos entrenados exclusivamente en ImageNet. Las NFNets estandarizan directamente los pesos de cada núcleo convolucional en lugar de normalizar las activaciones. Así conservan durante todo el entrenamiento el equilibrio entre las varianzas que la inicialización (:numref:`subsec_he_init`) establece solo en el paso cero. Combinan esta estandarización con un recorte adaptativo de gradientes (en inglés, adaptive gradient clipping) que toma como referencia la norma de cada tensor de pesos. Aunque aquí no implementaremos las NFNets, su éxito ayuda a entender la función de la normalización. Las redes convolucionales profundas se entrenan igual de bien cuando la escala de las señales se controla mediante los pesos que cuando se controla mediante las activaciones. Este resultado respalda con fuerza la idea de que controlar la escala es la función principal de una capa de normalización.

<!--en:30ac03ff-->
## Resumen

<!--en:3391a45d-->
La normalización por lotes estandariza cada característica de una capa densa o cada canal de una capa convolucional con la media y la varianza del minilote actual. Después aplica una escala y un desplazamiento aprendidos. Mantiene en una escala adecuada tanto las señales de la pasada hacia adelante como los gradientes de la pasada hacia atrás y hace que las capas normalizadas sean invariantes respecto a las normas de los pesos. Así, LeNet se entrena sin problemas con tasas de aprendizaje máximas de 0.03 a 10, un intervalo que abarca un factor de 300 frente a un factor de 3 sin normalización por lotes. Aún falta una explicación teórica completa de sus ventajas en redes profundas. Durante la inferencia, la normalización por lotes usa las medias móviles exponenciales de las estadísticas de entrenamiento y mantiene fijos sus valores. Como el acoplamiento entre ejemplos deja de funcionar bien con lotes muy pequeños, la normalización por capas y la normalización por grupos calculan sus estadísticas solo con los valores de cada ejemplo. Así eliminan tanto la sensibilidad al tamaño del lote como la diferencia de comportamiento entre los modos de entrenamiento y de prueba. En la siguiente sección combinaremos la normalización por lotes con conexiones residuales para aumentar la profundidad de la red hasta superar las cien capas.

<!--en:2294243a-->
## Ejercicios

<!--en:d11bcf56-->
1. **Sesgo antes de la normalización por lotes.** `BNLeNet` construye sus cuatro capas normalizadas sin sesgo. Demuestre a partir de la :eqref:`eq_batchnorm` que añadir un sesgo $\mathbf{b}$ antes de la normalización por lotes no cambia ni la salida en modo de entrenamiento ni los gradientes respecto a los pesos, y que $\partial L / \partial \mathbf{b} = \mathbf{0}$. ¿Qué ocurre con ese sesgo en modo de predicción?

<!--en:e2e993ff-->
1. [code] **Límite superior de la tasa de aprendizaje.** En el barrido de valores de esta sección, `BNLeNet` se entrenó sin problemas con todas las tasas de aprendizaje máximas ensayadas hasta 10.
    1. Amplíe el barrido de valores de `BNLeNet` para incluir tasas máximas de 30, 100 y 300. ¿A partir de qué tasa falla el entrenamiento?
    1. La capa lineal de salida es la única capa con pesos a la que no sigue una normalización por lotes. Compruebe si esta capa determina el límite superior. Para ello, fije su tasa de aprendizaje en 0.1 y pruebe tasas máximas de 30, 100 y 300 en las capas normalizadas.
    1. Sustituya las sigmoides de `CosineLeNet` y `BNLeNet` por activaciones ReLU, use la inicialización de He y repita el barrido de valores de la tasa de aprendizaje. ¿Cómo cambia el intervalo de tasas con las que se puede entrenar la red sin normalización? ¿Por qué?

<!--en:e4dcb016-->
1. [code] **Medias móviles y estadísticas recalculadas.** El factor de decaimiento $\rho$ de la :eqref:`eq_bn_running` determina cuántos minilotes recientes contribuyen de forma apreciable a las estadísticas acumuladas.
    1. ¿Al cabo de cuántos pasos cae el peso de un minilote en la media móvil por debajo del 1 % del peso del minilote más reciente para $\rho = 0.9$ y para $\rho = 0.99$? Compare ambos resultados con los 469 pasos de una época de Fashion-MNIST.
    1. Entrene `BNLeNet` durante 10 épocas con una tasa de aprendizaje constante de 0.1 (`d2l.Classifier.configure_optimizers`). Después de cada época, evalúe el modelo dos veces. En la primera evaluación, use el modo de predicción con las medias móviles. Para la segunda, vuelva a calcular las estadísticas con 100 minilotes de entrenamiento y los pesos fijos. Trace ambas curvas de validación junto a la obtenida con la programación cosenoidal de la tasa de aprendizaje y explique las diferencias.

<!--en:0090525b-->
1. [code] **Acoplamiento entre ejemplos de un minilote.** La normalización por lotes acopla los ejemplos de un mismo minilote. Para estudiar este efecto, evalúe un modelo `BNLeNet` ya entrenado en el conjunto de validación de tres maneras: (i) en modo de predicción, (ii) en modo de entrenamiento con lotes de validación de tamaño 128 y (iii) en modo de entrenamiento con lotes de validación de tamaño 2 (o 1). Evalúe primero en modo de predicción para evitar que las pasadas en modo de entrenamiento sobrescriban las estadísticas acumuladas antes de la medición. Explique los tres valores de exactitud obtenidos.

<!--en:79dc5ec7-->
1. [code] **Entrenamiento con lotes pequeños: BatchNorm frente a la combinación de GroupNorm y LayerNorm.** ● Construya una variante de `BNLeNet` que sustituya `BatchNorm` por normalización por grupos (2 grupos) después de cada una de las dos capas convolucionales y por normalización por capas (:numref:`subsec_layer-normalization-in-bn`) después de cada una de las dos capas densas ocultas. Entrene `BNLeNet` y la variante durante 2 épocas con un tamaño del lote de 4 y repita el entrenamiento con un tamaño del lote de 128. ¿Cómo cambia la exactitud de validación de cada modelo al reducir el tamaño del lote de 128 a 4? ¿Por qué?

<!--en:bb9c5cac-->
1. [code] **Pasada hacia atrás de la normalización por lotes.** ● Como $\hat{\mu}_\mathcal{B}$ y $\hat{\sigma}^2_\mathcal{B}$ en la :eqref:`eq_batchnorm` dependen de todos los elementos del minilote, la pasada hacia atrás de la normalización por lotes acopla los $m$ ejemplos.
    1. Deduzca a mano el gradiente $\partial L / \partial x_i$ de una pérdida escalar $L$ respecto a cada entrada $x_i$ de una capa de normalización por lotes 1D. A partir de su fórmula, demuestre que la igualdad $\sum_{i=1}^m \partial L / \partial x_i = 0$ se cumple de forma idéntica.
    1. Implemente la fórmula que dedujo para la pasada hacia atrás y compruebe que el resultado coincide, hasta la precisión de máquina, con el que se obtiene por diferenciación automática.

<!--en:47c258e3-->
[Discusiones](https://d2l.discourse.group/t/83)

<!--en:53204b95-->
[Discusiones](https://d2l.discourse.group/t/84)

<!--en:d0e38981-->
[Discusiones](https://d2l.discourse.group/t/330)

<!--en:035119cf-->
[Discusiones](https://d2l.discourse.group/t/18005)

<!--en:57d0028c-->
Capas de normalización<br>**estandarización por minilote · invariancia de escala y autorregulación del tamaño de paso efectivo · modos de entrenamiento y evaluación · LayerNorm y GroupNorm**

<!--en:430c6eb6-->
::: {.slide title="Por qué las redes sin normalización son tan sensibles a la tasa de aprendizaje"}

<!--en:d6899680-->
[Motivación y desviación de las escalas]{.kicker}

<!--en:1fb35e28-->
- **Desviación de las escalas con sigmoides y ReLU:** Con $\eta = 0.1$, LeNet se estanca y su exactitud apenas alcanza el $\approx 60\%$. LeNet solo se entrena bien en un intervalo estrecho de tasas de aprendizaje, con un factor de $3\times$ entre los extremos ($\eta_0 \in [1, 3]$). NiN y GoogLeNet divergen con $\eta_0 = 0.1$.

<!--en:355c0085-->
- **La inicialización solo equilibra las escalas en el paso 0:** En cuanto los pasos de gradiente modifican los pesos, las escalas de las activaciones y de los gradientes de las distintas capas empiezan a diferir si no se aplica una normalización explícita.

<!--en:ab784ce0-->
::: {.slide title="Normalización por lotes: estandarización por minilote"}

<!--en:6f14e397-->
[Formulación matemática]{.kicker}

<!--en:ac889cd0-->
- **Media y varianza del minilote:** $\hat{\mu}_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m x_i$ y $\hat{\sigma}^2_\mathcal{B} = \frac{1}{m}\sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2$ ($\epsilon = 10^{-5}$).

<!--en:b1a56146-->
- **Transformación afín ($\gamma, \beta$):** La escala (valor inicial $1$) y el desplazamiento (valor inicial $0$), ambos entrenables por característica, preservan la capacidad expresiva.

<!--en:19d8c7d8-->
::: {.slide title="Ejemplo de estandarización y por qué se anulan los sesgos previos a la normalización por lotes"}

<!--en:b8b322d9-->
[Invariancia a desplazamientos afines]{.kicker}

<!--en:a24eef5e-->
- **Invariancia a desplazamientos y cambios de escala:** Al estandarizar $(2, 4, 6, 8)$, $(20, 40, 60, 80)$ o $(102, 104, 106, 108)$ y redondear a dos decimales, se obtiene en los tres casos $(-1.34, -0.45, 0.45, 1.34)$.

<!--en:e0ad67ea-->
- **Por qué usar `bias=False` antes de la normalización por lotes:** En $x_i = \mathbf{w}^\top \mathbf{h}_i + b$, el sesgo $b$ desplaza la media $\hat{\mu}_\mathcal{B}$ en $+b$ y se cancela exactamente en $x_i - \hat{\mu}_\mathcal{B}$ ($\partial L / \partial b = 0$).

<!--en:d718880e-->
::: {.slide title="Invariancia de escala y autorregulación del tamaño de paso efectivo"}

<!--en:4fa35305-->
[Teoría de la optimización]{.kicker}

<!--en:6234647c-->
- **Gradientes ortogonales ($\mathbf{w}^\top \mathbf{g} = 0$):** Por el teorema de Pitágoras, $\|\mathbf{w} - \eta \mathbf{g}\|^2 = \|\mathbf{w}\|^2 + \eta^2 \|\mathbf{g}\|^2$.

<!--en:27414d8a-->
- **Autorregulación del tamaño de paso efectivo:** Un valor alto de $\eta$ hace crecer $\|\mathbf{w}\|$. Así se atenúan los gradientes posteriores, cuya magnitud es proporcional a $1/\|\mathbf{w}\|$ al comparar pesos de igual dirección.

<!--en:1b3a4b35-->
::: {.slide title="Normalización por lotes en capas densas y convolucionales"}

<!--en:80a97033-->
[Equivarianza espacial]{.kicker}

<!--en:3bbb8e85-->
- **Capas densas ($m \times d$):** La media y la varianza se calculan a lo largo del eje `0` ($m$ ejemplos por característica, forma $1 \times d$).

<!--en:c8cc1b00-->
- **Capas convolucionales ($m$ ejemplos, $c$ canales, $p \times q$ píxeles):** Se calculan una media y una varianza por canal a lo largo del eje de lote y de los dos ejes espaciales ($m \cdot p \cdot q$ valores por canal). Así se conserva la equivarianza a traslaciones espaciales ($100{,}352$ valores por canal en la primera capa convolucional de LeNet).

<!--en:46d80023-->
::: {.slide title="Medias móviles en los modos de entrenamiento y predicción"}

<!--en:e2c40921-->
[Dos modos de ejecución]{.kicker}

<!--en:8111d88a-->
- **Entrenamiento y evaluación:** Durante el entrenamiento se usan las estadísticas del lote actual $(\hat{\mu}_\mathcal{B}, \hat{\sigma}^2_\mathcal{B})$ y se actualizan los búferes de las medias móviles. Durante la evaluación se mantienen fijos los valores $(\hat{\mu}, \hat{\sigma}^2)$ para obtener predicciones deterministas con $N=1$.

<!--en:a923807b-->
- **Advertencia:** Las capas BatchNorm de los distintos frameworks llaman `momentum` al peso de mezcla. Algunos frameworks lo definen como $1-\rho$ (p. ej., $0.1$) y otros como $\rho$ (p. ej., $0.9$). Por eso se indica el valor de forma explícita cuando el predeterminado difiere del que se quiere usar.

<!--en:9a2c3acb-->
::: {.slide title="Implementación desde cero de la normalización por lotes"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:16345209-->
La función `batch_norm` selecciona el modo según `training`. En modo de entrenamiento, calcula la media y la varianza sobre el eje `0` para las capas densas y sobre los ejes `(0, 2, 3)` (o `(0, 1, 2)` si el eje de canales es el último) para las capas convolucionales:

<!--en:9e945765-->
::: {.slide title="Implementación de la capa BatchNorm con estado"}

<!--en:e36546be-->
[Parámetros entrenables y búferes de estadísticas acumuladas]{.kicker}

<!--en:857d6950-->
`BatchNorm` distingue los parámetros entrenables `gamma` y `beta` de los búferes `moving_mean` y `moving_var`, que guardan las estadísticas acumuladas:

<!--en:4f9f2937-->
::: {.slide title="Verificación por comparación con la capa integrada del framework"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:bc7266f6-->
::: {.slide title="Incorporación de la normalización por lotes a LeNet (BNLeNet)"}

<!--en:0854bfd4-->
[Implementación concisa]{.kicker}

<!--en:87676cc6-->
Aplicar BatchNorm antes de las cuatro sigmoides de las capas ocultas de LeNet añade solo $226$ parámetros a los $61{,}706$ originales:

<!--en:f9435a20-->
::: {.slide title="Por qué el decaimiento cosenoidal estabiliza las estadísticas acumuladas"}

<!--en:224db193-->
[Interacción entre la programación de la tasa de aprendizaje y las estadísticas acumuladas]{.kicker}

<!--en:e1d844af-->
La comparación entre `CosineLeNet` y `BNLeNet` durante 10 épocas con una tasa de aprendizaje máxima de $\eta_0 = 0.1$ muestra cómo la normalización por lotes acelera la convergencia y por qué el decaimiento de la tasa de aprendizaje es esencial para estabilizar las estadísticas acumuladas:

<!--en:9dc5b527-->
- **Inicio inmediato de la convergencia con $\eta_0 = 0.1$:** LeNet sin normalización se estanca durante varias épocas en la exactitud que se obtiene al azar (10 %) y termina con $\approx 60\%$. `BNLeNet` supera el $70\%$ en la época 1 y alcanza **$\approx 88\%$**.

<!--en:d74675bf-->
- **Eliminación del desfase de las estadísticas acumuladas:** Con una tasa constante de $\eta = 0.1$, los pesos siguen cambiando bruscamente y las medias móviles llevan un retraso de $\sim 10$ pasos. Esto provoca caídas de 10 puntos porcentuales en la exactitud de validación. Al reducir gradualmente la tasa ($\eta_t \to 0$), los pesos se estabilizan y las estimaciones $(\hat{\mu}, \hat{\sigma}^2)$ se ajustan a las estadísticas de la red final.

<!--en:993a9787-->
::: {.slide title="Tasas de aprendizaje utilizables: un factor de aproximadamente 300 entre los extremos"}

<!--en:50374458-->
[Invariancia de escala en la práctica]{.kicker}

<!--en:bd00240a-->
El barrido de valores de la tasa de aprendizaje máxima $\eta_0 \in \{0.03, 0.1, 0.3, 1, 3, 10\}$, con 10 épocas por valor, confirma la autorregulación del tamaño de paso efectivo que predice el análisis de la invariancia de escala:

<!--en:ee5c1d97-->
- **LeNet sin normalización (intervalo de $3\times$):** El entrenamiento solo da buenos resultados en un intervalo estrecho, aproximadamente $\eta_0 \in [1, 3]$ (exactitud del $84\text{--}87\%$). Por debajo de $1$, los gradientes son demasiado pequeños. Con $10$, el entrenamiento se vuelve errático o la exactitud se estanca en el nivel del azar.

<!--en:3b88f3fe-->
- **`BNLeNet` con normalización (intervalo de unos $300\times$):** La exactitud supera el umbral de $\approx 85\%$ con **cada** tasa máxima ensayada entre $0.03$ y $10$. Alcanza el $\approx 91\%$ con $\eta_0 \ge 1$. A tasas aún mayores, el único límite se debe a que la capa lineal de salida carece de normalización.

<!--en:85f544ff-->
::: {.slide title="Cuándo fallan las estadísticas del lote: lotes pequeños y secuencias"}

<!--en:cb93cc31-->
[Límites del acoplamiento entre ejemplos de un minilote]{.kicker}

<!--en:94305245-->
- **Colapso con microlotes ($m \le 2$):** En una capa densa con $m=1$, se cumple $x_1 = \hat{\mu}_\mathcal{B} \implies \textrm{BN}(x_1) \equiv \beta$ (gradiente nulo respecto a la entrada). En ImageNet, al reducir de 32 a 2 el número de imágenes por GPU, el error de ResNet-50 con normalización por lotes sube del $23.6\%$ al **$34.7\%$**.

<!--en:554f16a8-->
- **Desajuste entre entrenamiento y prueba y límites en las secuencias:** Durante el ajuste fino en un nuevo dominio, las estadísticas acumuladas pueden dejar de reflejar los datos de prueba. En una secuencia autorregresiva causal, incluir tokens futuros en el cálculo de las estadísticas rompería la causalidad. Incluir otros ejemplos haría que la predicción dependiera de ellos.

<!--en:47f93a49-->
::: {.slide title="Normalización por capas, por grupos y por instancias"}

<!--en:4de0874f-->
[Normalización de cada ejemplo por separado]{.kicker}

<!--en:1032c542-->
Todos estos métodos aplican la misma fórmula $\gamma (x - \hat{\mu})/\sqrt{\hat{\sigma}^2 + \epsilon} + \beta$, pero calculan $(\hat{\mu}, \hat{\sigma}^2)$ *solo con los valores de cada ejemplo* (sin promediar a lo largo del eje $N$):

<!--en:e54f0cf6-->
- **Normalización por capas (LN):** Se normaliza cada ejemplo sobre todos sus canales o características. En los Transformers y en ConvNeXt, se normalizan los $C$ canales de cada token o de cada píxel por separado.

<!--en:e4885e2f-->
- **Normalización por grupos (GN):** Se dividen los $C$ canales en $G$ grupos (por lo general, $G=32$). En cada ejemplo, la media y la varianza se calculan sobre los $(C/G) \times H \times W$ valores de cada grupo.

<!--en:9a7d90b8-->
- **Normalización por instancias (IN):** En el caso límite $G = C$, cada mapa espacial $(N, C)$ se normaliza por separado sobre sus $H \times W$ posiciones.

<!--en:0da434fa-->
::: {.slide title="Error estable con normalización por grupos y 2 imágenes por GPU"}

<!--en:9ea88d7b-->
[Independencia respecto al tamaño del lote]{.kicker}

<!--en:c304e362-->
El código muestra por qué `GroupNorm` prescinde de las medias móviles al normalizar cada ejemplo por separado. En el experimento con ImageNet, el error se mantiene incluso con lotes pequeños:

<!--en:2cfcf3f3-->
- **Invariancia exacta al evaluar un ejemplo por separado:** `gn(X[:1])` produce exactamente el mismo tensor que `gn(X)[:1]`. El cálculo es idéntico en los modos de entrenamiento y de evaluación.

<!--en:6f56dd9b-->
- **Error top-1 de ResNet-50 en ImageNet (Wu y He, 2018):**
  - Con **32 imágenes por GPU:** BatchNorm alcanza un error del $23.6\%$ frente al $24.1\%$ de GroupNorm (diferencia absoluta de $0.5\%$ a favor de BN, atribuida al ruido de minilote).
  - Con **2 imágenes por GPU:** El error de BatchNorm se dispara al **$34.7\%$**, mientras que el de GroupNorm se mantiene en el **$24.1\%$**.

<!--en:c4df3146-->
::: {.slide title="Redes sin capas de normalización y ajuste directo de la escala de los pesos"}

<!--en:a43607cf-->
[Otra forma de controlar la escala]{.kicker}

<!--en:5a3958a2-->
- **NFNets (Brock et al., 2021):** Estandarizan directamente los pesos de los filtros y aplican un recorte adaptativo de gradientes ($\|\mathbf{G}_l\|_F / \|\mathbf{W}_l\|_F \le \lambda$).

<!--en:2eec1f98-->
- **Conclusión:** El resultado confirma que la función principal de la normalización es mantener la escala de la señal de una capa a otra.

<!--en:bf7bbaf0-->
::: {.slide title="Repaso de conceptos: ejes de normalización, búferes y errores en la evaluación"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:aaceeb94-->
Resolver estos tres problemas concretos de normalización:

<!--en:94b02109-->
1. **Recuento de elementos por media:** Una capa convolucional recibe $N = 16$ ejemplos con $C = 64$ canales y $H \times W = 32 \times 32$ posiciones espaciales. ¿Cuántas activaciones escalares se promedian para calcular una sola media $\hat{\mu}$ en (a) la normalización por lotes 2D, (b) la normalización por grupos ($G = 16$) y (c) la normalización por capas sobre los canales de cada píxel (como en ConvNeXt)?

<!--en:06591bb6-->
2. **Parámetros entrenables y búferes:** ¿Cuántos parámetros entrenables añade una capa de normalización por lotes 2D con 64 canales? ¿En cuántos búferes no entrenables guarda las estadísticas acumuladas?

<!--en:f668323d-->
3. **Modo de entrenamiento con $N=1$:** ¿Qué ocurre si por error se evalúa una red densa con normalización por lotes 1D en modo de entrenamiento con un tamaño del lote de $N=1$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:92f01a3e-->
1. **(a) BatchNorm:** Se promedia sobre $(N, H, W) \implies 16 \cdot 32 \cdot 32 = 16{,}384$ elementos. **(b) GroupNorm ($G=16$):** Se promedia sobre $(C/G, H, W) = (4, 32, 32) \implies 4{,}096$ elementos. **(c) LayerNorm por píxel:** Se promedia sobre $C \implies 64$ elementos.

<!--en:bd9a94bf-->
2. **128 parámetros entrenables** ($\gamma, \beta \in \mathbb{R}^{64}$) y **128 valores no entrenables en dos búferes** (`moving_mean`, `moving_var` $\in \mathbb{R}^{64}$).

<!--en:c9a2bc81-->
3. Cada característica coincide con su propia media ($x_1 - \hat{\mu}_\mathcal{B} = 0$), por lo que la salida de cada capa normalizada es la constante $\beta$ para cualquier imagen de entrada (o el framework lanza un `ValueError`).

<!--en:af89cf6a-->
::: {.slide title="Resumen: puntos clave sobre las capas de normalización"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:d137458d-->
- **BatchNorm (BN):** Calcula las estadísticas sobre $(N, H, W)$ para cada canal $C$. En modo de evaluación, usa las estadísticas acumuladas $(\hat{\mu}, \hat{\sigma}^2)$ y se puede incorporar a la convolución precedente (tamaño del lote durante el entrenamiento: $N \ge 16$).

<!--en:4914ee94-->
- **GroupNorm (GN, $G=32$):** Calcula las estadísticas sobre $(C/G, H, W)$ para cada ejemplo del lote de tamaño $N$. Es independiente del tamaño del lote en detección y segmentación ($N=1\text{--}2$).

<!--en:94e5df68-->
- **LN por píxel y normalización por instancias:** LN calcula la media y la varianza sobre el eje de canales $(C,)$ de cada token (ViT) o píxel (ConvNeXt). IN las calcula sobre los ejes espaciales $(H, W)$ de cada canal (transferencia de estilo).
