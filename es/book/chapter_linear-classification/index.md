<!--en:768360f4-->
# Clasificación lineal

<!--en:0bb62bb9-->
En el :numref:`chap_regression`, el objetivo era predecir una cantidad continua, como el precio de venta de una vivienda. En muchas tareas, en cambio, se pide una categoría discreta. Una foto de un catálogo en línea muestra una camisa, un abrigo o una sandalia, nunca «5.5» de algo. Numerar las categorías del 1 al 10 y aplicar regresión lineal da muy malos resultados porque impone un orden arbitrario, como si un suéter estuviera a medio camino entre un pantalón y un vestido. Además, el modelo no puede expresar la incertidumbre de forma calibrada («lo más probable es que sea una camisa, aunque podría ser un suéter»).

<!--en:586df2de-->
En *clasificación* podemos aprovechar casi todos los recursos que usamos para entrenar modelos de regresión, desde los cargadores de datos que entregan minilotes (en inglés, minibatches) y las pasadas hacia adelante vectorizadas hasta la diferenciación automática y el SGD con minilotes. Solo cambian tres cosas. Primero, representamos las categorías sin orden mediante *vectores one-hot*. Segundo, calculamos una puntuación lineal (*logit*) por categoría y normalizamos las puntuaciones con la función *softmax* para obtener una distribución de probabilidad. Tercero, sustituimos el error cuadrático por la *pérdida de entropía cruzada*. Deducimos esta pérdida por máxima verosimilitud con un modelo categórico para las etiquetas, del mismo modo que dedujimos el error cuadrático a partir del ruido gaussiano. Casi todos los clasificadores neuronales de este libro, incluidos los modelos de lenguaje de gran tamaño, terminan en esta capa softmax y se entrenan con esta pérdida.

<!--en:c5bbaa25-->
Primero formulamos la regresión softmax y la pérdida de entropía cruzada. Deducimos que el gradiente de la pérdida respecto a los logits es el residuo $\hat{\mathbf{y}} - \mathbf{y}$ y relacionamos la pérdida con la teoría de la información de Shannon (:numref:`sec_softmax`). Después construimos un pipeline reutilizable para procesar imágenes con `FashionMNIST` (:numref:`sec_fashion_mnist`) y presentamos dos implementaciones de la regresión softmax, una desde cero y otra concisa (:numref:`sec_softmax_scratch`). Diagnosticamos los errores con matrices de confusión y plantillas aprendidas de $28 \times 28$. Para evitar el desbordamiento y el subdesbordamiento en punto flotante, usamos la forma log-sum-exp de la pérdida en una operación fusionada.

<!--en:3a0e3086-->
Las mayores diferencias entre clasificación y regresión aparecen en la *evaluación* y el *despliegue*, a los que dedicamos la segunda mitad del capítulo. La exactitud (en inglés, accuracy) por sí sola resulta engañosa cuando los ejemplos positivos son escasos o los errores tienen costos distintos. Por eso estudiamos la precisión, la exhaustividad (en inglés, recall), los umbrales de decisión según los costos y los métodos de diagnóstico de la calibración (:numref:`sec_classification`). Incluso con clases equilibradas, la exactitud que estimamos con un conjunto de prueba finito tiene un margen de incertidumbre que representamos con barras de error. Si reutilizamos el conjunto una y otra vez para elegir modelos, esas barras pierden fiabilidad. Esto nos lleva a las cotas de Hoeffding, al sobreajuste adaptativo (en inglés, adaptive overfitting) y a la teoría de Vapnik-Chervonenkis (VC) (:numref:`chap_classification_generalization`). Por último, en la :numref:`sec_environment-and-distribution-shift` estudiamos qué ocurre cuando la distribución de los datos de despliegue se aparta de la distribución de entrenamiento. Vemos cómo corregir el cambio de covariables (en inglés, covariate shift) mediante ponderación por importancia, cómo estimar el cambio de etiquetas (en inglés, label shift) con una matriz de confusión y cómo evitar que los bucles de retroalimentación se descontrolen.

<!--en:53a3d02e-->
Redes neuronales lineales para clasificación: de los logits a las decisiones fiables<br>**etiquetas one-hot · softmax · entropía cruzada · Fashion-MNIST · calibración · generalización · cambio de distribución**

<!--en:f8833c6b-->
::: {.slide title="Por qué la clasificación necesita su propia pérdida y sus propios diagnósticos"}

<!--en:1f3b154f-->
[El problema central]{.kicker}

<!--en:6846f0a9-->
Predecir una categoría discreta sin orden ($y \in \{1, \ldots, q\}$) difiere en tres aspectos fundamentales de predecir una cantidad continua mediante regresión:

<!--en:a88f331f-->
- **Los códigos enteros arbitrarios distorsionan la geometría:** Si se numeran diez prendas del $1$ al $10$, la pérdida cuadrática penaliza el error camiseta ($1$) $\to$ bota ($10$) $81\times$ más que el error camiseta ($1$) $\to$ pantalón ($2$).

<!--en:8b78f045-->
- **La exactitud por sí sola oculta errores asimétricos:** Si la prevalencia de la enfermedad es del $1\%$, predecir siempre *sano* da una exactitud del $99\%$, aunque así se detecta al $0\%$ de los pacientes enfermos.

<!--en:3f28b9a2-->
- **Los conjuntos de prueba solo ofrecen garantías para su propia distribución:** La exactitud de un modelo lineal puede caer del $85\%$ en la distribución de origen al $\sim 50\%$ si la distribución cambia en el despliegue.

<!--en:5ab41206-->
::: {.slide title="Qué cambia al pasar de la regresión a la clasificación"}

<!--en:a1c79e72-->
[Cómo se construye el modelo]{.kicker}

<!--en:416c0c4a-->
El pipeline de entrenamiento de la regresión (cargadores de minilotes, GEMM vectorizada, diferenciación automática y SGD) se adapta a la clasificación con tres cambios concretos:

<!--en:b8e2a924-->
- **Valor objetivo one-hot y cabezal con varios logits:** Sustituir los escalares $y \in \mathbb{R}$ y $\hat{y}$ por el vector one-hot $\mathbf{y} \in \{0, 1\}^q$ y los $q$ logits afines $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, respectivamente. Normalizar los logits mediante $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$.

<!--en:e3dd7b1d-->
- **Pérdida de entropía cruzada a partir de la verosimilitud:** Sustituir el error cuadrático del modelo gaussiano por la log-verosimilitud negativa del modelo categórico $l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$.

<!--en:92befe33-->
- **Misma forma del gradiente:** El gradiente respecto a los logits se simplifica al residuo $\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$ (predicción menos valor objetivo).

<!--en:5ae0c3fe-->
::: {.slide title="Estructura y recorrido del capítulo §{num:chap_classification}"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:7e143e5a-->
Las seis secciones parten de la formulación matemática y los datos de referencia para abordar la implementación, las métricas de decisión, las garantías estadísticas y la robustez en el despliegue:

<!--en:c8693da4-->
- **Modelo y pipeline (§{sec_softmax}–§{sec_softmax_scratch}):** Probabilidades de la función softmax, pérdida de entropía cruzada, `DataModule` de Fashion-MNIST ($60\text{k} + 10\text{k}$ prendas), clase base `Classifier`, matrices de confusión de $10\times 10$ y pérdida con la operación fusionada LogSumExp

<!--en:7f5ddf9f-->
- **Decisiones, cotas y cambios de distribución (§{sec_classification}–§{sec_environment-and-distribution-shift}):** Precisión y exhaustividad, umbrales de Bayes según los costos, calibración medida con el ECE, barras de error del conjunto de prueba ($\le 0.5/\sqrt{n}$), sobreajuste adaptativo, dimensión VC y corrección del cambio de covariables y del cambio de etiquetas

<!--en:268ead54-->
::: {.slide title="Benchmarks a lo largo de las seis secciones"}

<!--en:4ed205ed-->
[Referencias empíricas]{.kicker}

<!--en:f91443c1-->
Cada concepto del capítulo se ilustra con cifras concretas y experimentos reproducibles:

<!--en:58cb1508-->
- **Modelo básico (§{sec_softmax}–§{sec_softmax_scratch}):** En el ejemplo de $2\times 2$, los logits se convierten en probabilidades $(1.0, 2.2, 0.3) \to (0.21, 0.69, 0.10)$, con una pérdida de $0.37\text{ nats}$. El clasificador de Fashion-MNIST tiene $7{,}850$ parámetros y alcanza una exactitud de validación del $\sim 83\%$ en $10$ épocas.

<!--en:a0955624-->
- **Auditoría y cambio de distribución (§{sec_classification}–§{sec_environment-and-distribution-shift}):** Prueba de detección con una prevalencia del $1\%$ (exhaustividad del $90\%$ $\to 15.4\%$ de precisión, umbral $\tau^* \approx 1\%$ para una relación de costos de $100:1$). Intervalos de confianza con márgenes de $\pm 0.7\%$ para el intervalo normal y de $\pm 1.4\%$ para el de Hoeffding cuando $n=10\text{k}$. Mejora de la exactitud en el dominio de destino mediante ponderación por importancia ($\sim 55\% \to 95\%$) y recuperación de las proporciones de clase en ese dominio mediante $\mathbf{C}^{-1}\boldsymbol{\mu}$ ante un cambio de etiquetas.

<!--en:55017918-->
::: {.slide title="Repaso de conceptos y guía de estudio del capítulo"}

<!--en:7a972241-->
[Autoevaluación]{.kicker}

<!--en:73302fd2-->
Antes de comenzar §{sec_softmax}, poner a prueba la intuición con tres preguntas fundamentales que motivan el capítulo:

<!--en:0b028eac-->
1. **Número de salidas:** ¿Por qué un clasificador lineal de 10 clases para imágenes de $28 \times 28$ necesita $7{,}850$ parámetros en lugar de los $785$ que se usan en la regresión lineal?

<!--en:9c4d1a39-->
2. **Intervalo representable:** En aritmética de punto flotante de precisión simple (`float32`), ¿por qué al evaluar $\exp(1000) / (\exp(1000) + \exp(0) + \exp(0))$ se obtiene `NaN` si el valor matemático del cociente es casi $1$?

<!--en:4deeeb78-->
3. **Precisión de la evaluación:** Las exactitudes de dos modelos difieren en $0.3$ puntos porcentuales en un conjunto de prueba de $10{,}000$ imágenes. Si ambas rondan el $83\%$, ¿se puede distinguir estadísticamente esa diferencia del ruido de muestreo?

<!--en:c5f3f3eb-->
**Respuestas:** **(1)** Cada una de las $q = 10$ clases necesita un vector con un peso por cada uno de los $784$ píxeles, $\mathbf{w}_j$, y un sesgo $b_j$ para puntuar la clase $j$ frente a las demás ($784 \times 10 + 10 = 7{,}850$). **(2)** En `float32`, el desbordamiento produce `inf` alrededor de $\exp(88.7) \approx 3.4 \times 10^{38}$, por lo que el cociente da $\infty / \infty = \texttt{NaN}$. Si primero se resta $\max_k o_k = 1000$, todos los exponentes quedan $\le 0$. **(3)** Con esos datos no se puede determinar. Para $\epsilon = 0.17$ y $n = 10{,}000$, el error estándar de la exactitud de un solo modelo es de $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.38$ puntos porcentuales (margen de error al $95\%$ de aproximadamente $\pm 0.74$ puntos). Para evaluar la diferencia entre ambos modelos, también hace falta saber en cuántas imágenes acierta uno y falla el otro.
