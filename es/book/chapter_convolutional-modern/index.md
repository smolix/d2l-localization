<!--en:c3e528a8-->
# Redes neuronales convolucionales modernas

<!--en:fcbebf97-->
Ya vimos cómo funcionan las capas convolucionales y LeNet (:numref:`chap_cnn`). Ahora recorremos una década de diseño de arquitecturas convolucionales, desde el éxito de AlexNet en ImageNet en 2012 hasta el intercambio de ideas entre las redes convolucionales y los Vision Transformers a principios de la década de 2020. Para entender cómo se relacionan estos modelos, nos preguntamos qué cuello de botella (en inglés, bottleneck) motivó cada decisión de diseño. Así, a lo largo del capítulo, reunimos herramientas que volvemos a usar de un modelo a otro.

<!--en:b5e7c447-->
En las primeras secciones pasamos de conectar capas a mano a construir redes con bloques modulares. AlexNet (:numref:`sec_alexnet`) muestra cómo el aprendizaje de características de extremo a extremo superó a los pipelines de visión diseñados a mano cuando se combinaron dos recursos: los grandes conjuntos de datos etiquetados y las GPU. En esa sección introducimos las activaciones ReLU, el dropout, el aumento de datos (en inglés, data augmentation) y la programación cosenoidal de la tasa de aprendizaje con calentamiento (en inglés, warmup) que volveremos a usar a lo largo del capítulo. En AlexNet, las convoluciones concentran la mayor parte del cálculo y el cabezal denso concentra la mayor parte de los parámetros. VGG, Network in Network (NiN) y GoogLeNet (:numref:`sec_blocks`) abordan ese desequilibrio con bloques repetibles de convoluciones de $3 \times 3$, convoluciones de $1 \times 1$ que mezclan los canales en cada píxel y global average pooling en lugar de grandes cabezales densos. En GoogLeNet veremos cómo se combinan ramas paralelas multiescala en una arquitectura con etapa inicial, cuerpo y cabezal.

<!--en:4e79ff87-->
En las secciones centrales estudiamos cómo aumentar la profundidad de las redes y aprovechar mejor el hardware. Las capas de normalización (:numref:`sec_batch_norm`) estandarizan las activaciones intermedias en el conjunto del minilote (en inglés, minibatch) o dentro de cada ejemplo. Así, las capas ocultas se vuelven insensibles a la escala de los pesos y el intervalo de tasas de aprendizaje utilizables se amplía en varios órdenes de magnitud. Las redes residuales (:numref:`sec_resnet`) resuelven el problema de degradación que dificulta la optimización de las redes sin atajos al aumentar su profundidad. Para ello emplean conexiones de salto aditivas $\mathbf{x} + g(\mathbf{x})$ que conservan la función identidad cuando $g = 0$. Después veremos cómo se amplía el bloque con convoluciones agrupadas (ResNeXt) y con la concatenación de características (DenseNet). En las redes convolucionales eficientes (:numref:`sec_efficient_cnns`), la latencia, el uso de memoria y el consumo de energía se tienen en cuenta junto con la exactitud. La convolución separable por canales (en inglés, depthwise-separable convolution) divide el cálculo en dos pasos: una convolución por canal para el filtrado espacial y una convolución puntual para mezclar los canales. También estudiaremos los cuellos de botella invertidos, el escalado compuesto, las puertas de compresión y excitación (en inglés, squeeze-and-excitation gates) y la reparametrización estructural. Veremos por qué el recuento de operaciones a menudo no se corresponde con el tiempo transcurrido en la GPU.

<!--en:e931cb7c-->
En las últimas secciones distinguimos los efectos del método de entrenamiento de los de la arquitectura. Las recetas modernas de entrenamiento (:numref:`sec_training_recipes`) muestran que las técnicas actuales de optimización y regularización aportan varios puntos porcentuales de exactitud en ImageNet sin modificar la arquitectura de una ResNet. Entre ellas se encuentran AdamW, la programación cosenoidal de la tasa de aprendizaje con calentamiento, el suavizado de etiquetas (en inglés, label smoothing), Mixup, CutMix, la profundidad estocástica y el promedio de pesos. Con una misma receta en todos los pasos, ConvNeXt (:numref:`sec_convnext`) moderniza una ResNet hasta igualar el rendimiento de los Vision Transformers jerárquicos sin recurrir a la atención. Por último, al estudiar los espacios de diseño de redes convolucionales (:numref:`sec_cnn-design`), comparamos las distribuciones empíricas del error en distintas poblaciones de arquitecturas obtenidas por muestreo. De esa comparación se deducen las reglas estructurales sencillas que definen la familia RegNet.

<!--en:e0422d3d-->
Redes neuronales convolucionales modernas<br>**AlexNet · bloques · normalización · conexiones de atajo residuales · redes convolucionales eficientes · recetas de entrenamiento · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="Por qué falla en la práctica apilar más capas de LeNet"}

<!--en:acc8203e-->
[El problema central]{.kicker}

<!--en:8e2134cc-->
- **Atenuación de la señal y degradación del entrenamiento:** En la retropropagación, el producto de las derivadas de las sigmoides aporta un factor $\le 1/4^L$ al gradiente. Incluso con ReLU y BN, una red sin atajos de 56 capas alcanza una pérdida de entrenamiento mayor que otra de 20 capas ($\approx 0.28$ frente a $0.20$).

<!--en:42c9fb0c-->
- **Más del 92 % de los pesos en el cabezal denso y FLOP frente a latencia:** En AlexNet y VGG, el cabezal concentra $>92\%$ de los pesos. Las convoluciones por canal reducen el número de operaciones de multiplicación y acumulación (MAC) en un factor de $8\times$, pero el ancho de banda de memoria de la GPU limita su velocidad.

<!--en:8dc95df8-->
- **La receta como factor de confusión:** Una receta moderna (LAMB, pérdida BCE, RandAugment/Mixup/CutMix, 600 épocas) basta para aumentar en $4.3$ puntos la exactitud de una ResNet-50 sin modificar su arquitectura ($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="Herramientas de diseño de arquitecturas del capítulo"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet):** ReLU, dropout, bloques de $3 \times 3$, cuellos de botella de $1 \times 1$ y global average pooling en un esquema con etapa inicial, cuerpo y cabezal

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (normalización y redes residuales):** BatchNorm, LayerNorm, GroupNorm, conexiones de salto aditivas $\mathbf{x} + g(\mathbf{x})$, bloques de ResNeXt con convoluciones agrupadas y concatenación en DenseNet

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (eficiencia, recetas, ConvNeXt, RegNet):** Factorización por canales, fusión de ramas en RepVGG, AdamW/Mixup/EMA, bloques de ConvNeXt de $7 \times 7$ y funciones de distribución empíricas (CDF) del error en cada población de arquitecturas

<!--en:a2a396a1-->
::: {.slide title="Tres invariantes que unifican el diseño"}

<!--en:acd261d6-->
[Modelos mentales fundamentales]{.kicker}

<!--en:c98fd784-->
- **1. Campo receptivo por FLOP y GAP:** Al apilar convoluciones de $3 \times 3$ se obtiene un campo receptivo de $5 \times 5$ ($18c^2$ frente a $25c^2$) o de $7 \times 7$ ($27c^2$ frente a $49c^2$), con más no linealidades. El global average pooling (GAP) elimina los cabezales de 43 millones de parámetros.

<!--en:b524125d-->
- **2. Invariancia de escala y clases de funciones anidadas:** Se cumple $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$ y el bloque $\mathbf{x} + g(\mathbf{x})$ conserva la función identidad cuando $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. Factorización e intensidad aritmética:** Con las convoluciones separables por canales, el número de operaciones de multiplicación y acumulación (MAC) se reduce a $1/c_\textrm{o} + 1/k^2 \approx 1/9$ del que requiere una convolución densa. Sin embargo, la convolución por canal solo ejecuta $9$ MAC por lectura de memoria, frente a $9c_\textrm{o}$ en la convolución densa.

<!--en:e47006f5-->
::: {.slide title="Benchmark controlado en Fashion-MNIST a lo largo del capítulo"}

<!--en:343fa0a9-->
[Comparación empírica]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ Quarter-VGG / ResNet-18:** La exactitud sube del $91\%$ al $93\text{--}94\%$ y el número de parámetros baja de $46.8\textrm{M}$ a $11.2\textrm{M}$ (o a $0.6\textrm{M}$ con GAP).

<!--en:9616121d-->
- **BNLeNet y ResNet-56:** Con BatchNorm, las tasas de aprendizaje utilizables abarcan un factor de aproximadamente $300\times$ entre los extremos ($\eta_0 \in [0.03, 10]$). Las conexiones de salto residuales revierten la degradación del entrenamiento en la red de 56 capas.

<!--en:684beff0-->
- **ConvNeXt y RegNetX32:** Igualan la exactitud de ResNet-18 ($\approx 94\%$) con $3.38\textrm{M}$ y $0.52\textrm{M}$ parámetros, respectivamente. La reducción en el número de parámetros respecto a ResNet-18 es de un factor de $21\times$ en el caso de RegNetX32.
