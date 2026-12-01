<!--en:7fa7f22f-->
# Vision Transformer (ViT)

<!--en:c6fa6769-->
Las redes neuronales convolucionales (en inglés, convolutional neural networks, CNN) incorporan en su arquitectura dos supuestos geométricos sobre las imágenes (véanse el :numref:`chap_cnn` y el :numref:`chap_modern_cnn`). El primero es la **localidad espacial**. Un núcleo (en inglés, kernel) de $k \times k$ solo relaciona píxeles vecinos. El segundo es la **equivarianza a traslaciones**. Al deslizar el núcleo, se aplican los mismos pesos en cada posición $(r, c)$. ¿Puede un codificador del Transformer con la configuración bidireccional estándar (véase la :numref:`sec_transformer`) clasificar imágenes con resultados competitivos si *no* incorpora ninguna noción de vecindad en una cuadrícula 2D ni de equivarianza a traslaciones?

<!--en:53060e18-->
Si aplicamos la autoatención directamente a cada píxel, el número de pares de atención crece con el cuadrado del número de píxeles. Incluso una imagen de $96 \times 96$ tiene $9{,}216$ píxeles ($9216^2 \approx 8.5 \times 10^7$ pares de atención por cabeza). :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` presentaron el **Vision Transformer (ViT)** (véase la :numref:`fig_vit`), que tokeniza cada imagen al dividirla en una cuadrícula de **parches** (en inglés, patches) de $p \times p$ sin solapamiento. Así, una imagen de $96 \times 96$ con parches de tamaño $p = 16$ se convierte en una secuencia corta de $m = (96 / 16)^2 = 36$ tokens de parche. Se proyecta cada parche a un vector de dimensión $d$, se antepone un token `<cls>` entrenable y se suman los embeddings posicionales 1D aprendidos. Los 37 tokens pasan por $L$ bloques Transformer bidireccionales con normalización previa.

<!--en:87b0b119-->
## Parches como tokens (`PatchEmbedding`)

<!--en:a07ebd71-->
Dividimos un tensor de imágenes de forma $(B, C, H, W)$ en parches de $p \times p$ sin solapamiento y aplicamos a cada parche la misma proyección lineal $\mathbb{R}^{C p^2} \to \mathbb{R}^d$. Esto equivale a aplicar una **convolución 2D con un núcleo de tamaño $p \times p$, stride $p$ y $d$ canales de salida** y luego aplanar la cuadrícula espacial 2D de altura $H/p$ y anchura $W/p$ para obtener una secuencia de $m = (H/p)(W/p)$ vectores de token:

<!--en:3ac60a92-->
Dado un minilote (en inglés, minibatch) de cuatro imágenes de $96 \times 96$, cada una con un solo canal, y un tamaño de parche $p = 16$, `PatchEmbedding` produce $(96 / 16)^2 = 36$ tokens de parche de dimensión $d = 512$ por imagen:

<!--en:14fec1c0-->
## Arquitectura del Vision Transformer

<!--en:4bc4497f-->
![El Vision Transformer aplicado a una imagen de $96 \times 96$. Una convolución con stride convierte la cuadrícula de $6 \times 6$ parches de $16 \times 16$ en 36 tokens. Se antepone un token «&lt;cls&gt;» aprendido y se suman los embeddings posicionales aprendidos. Los $L$ bloques Transformer con normalización previa procesan los 37 tokens y un cabezal lineal clasifica la imagen a partir de la representación final del token «&lt;cls&gt;».](../img/mdl-transformers-vit.svg)

<!--en:c5faa4f9-->
### Bloque del codificador (`ViTBlock`)

<!--en:a7eda102-->
Siguiendo la propuesta de :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, definimos `ViTBlock` como subclase del bloque configurable `d2l.TransformerBlock` (véase la :numref:`sec_transformer-block`). El bloque usa `LayerNorm` para la normalización previa y un perceptrón multicapa (en inglés, multilayer perceptron, MLP) de dos capas con activación `GELU`. El parámetro `mlp_num_hiddens` determina la anchura de la capa oculta. Por defecto, las proyecciones de atención no usan sesgo (`use_bias=False`), mientras que las dos capas lineales del MLP y la capa `LayerNorm` conservan sus sesgos:

<!--en:147edaf3-->
### El token `<cls>`, los embeddings posicionales y `ViT`

<!--en:47ddf104-->
Para combinar las $m$ representaciones de los parches en un único vector que represente la imagen sin favorecer ninguna posición espacial, `ViT` antepone en el índice $0$ el vector entrenable `cls_token`, de forma $(1, 1, d)$. Luego suma a las representaciones de las $m + 1$ posiciones los vectores de la tabla de embeddings posicionales entrenable `pos_embedding`, de forma $(1, m + 1, d)$. A continuación, aplica $L$ capas `ViTBlock` y normaliza la secuencia con `LayerNorm`. Por último, pasa el vector del índice $0$ (`X[:, 0]`) a un cabezal de clasificación lineal:

<!--en:f22fafe5-->
## Entrenamiento en Fashion-MNIST

<!--en:4f512446-->
### Primera ejecución de entrenamiento

<!--en:ff8ef1e7-->
Entrenamos un `ViT` de 2 bloques ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ parámetros) con imágenes de $96 \times 96$ de Fashion-MNIST durante 10 épocas. Usamos AdamW ($\lambda = 0.05$) con calentamiento lineal (en inglés, linear warmup) seguido de un decaimiento cosenoidal de la tasa de aprendizaje:

<!--en:865738b7-->
Antes del entrenamiento, creamos una instancia del modelo con `model = vit()` y guardamos en `pos_init` una copia de los embeddings posicionales de los parches, inicializados al azar. Así podremos medir cuánta estructura espacial añade el entrenamiento respecto a la inicialización:

<!--en:c6cefe6e-->
Al entrenar `model` durante 10 épocas con `d2l.Trainer`, alcanzamos una exactitud de validación de aproximadamente el $89\%$ en las imágenes de Fashion-MNIST ampliadas a $96 \times 96$:

<!--en:952c0308-->
### El papel de la posición espacial y el aprendizaje de la topología de la cuadrícula 2D

<!--en:6073c5ae-->
Sin `pos_embedding`, `ViT` es **invariante a las permutaciones** de los $m = 36$ parches. Cualquier permutación de los 36 parches reordena las filas y columnas $1 \dots 36$ de cada matriz de atención. En la fila $0$ cambian de orden los pesos asociados a los parches, pero la representación del token `<cls>` permanece idéntica. Con la tabla aprendida `pos_embedding`, el parche que ocupa la posición $k$ recibe el vector posicional $\mathbf{p}_k$ correspondiente a esa posición $k$. Para comprobar en qué medida el `ViT` entrenado depende de la disposición espacial, aplicamos 5 permutaciones aleatorias a los 36 parches de cada imagen de validación durante la prueba (`shuffled_accuracy`):

<!--en:7f33e8c4-->
Evaluamos `shuffled_accuracy` con cinco permutaciones aleatorias fijas de los $36$ parches. Así medimos cuánto disminuye la exactitud al alterar la disposición espacial durante la prueba:

<!--en:3d7fc488-->
Al barajar los parches de la cuadrícula de $6 \times 6$, la exactitud de validación pasa de alrededor de 0.89 a valores entre 0.25 y 0.45, según la permutación. Por tanto, el `ViT` entrenado depende en gran medida de la posición de cada parche. Aun así, la exactitud sigue muy por encima del 0.1 que se obtendría al azar. Incluso si tratamos la imagen como una «bolsa de parches», las texturas locales de los parches de $16 \times 16$, como los tacones de los zapatos o la forma de los cuellos, bastan para identificar muchas categorías generales de prendas.

<!--en:72056fdd-->
¿Llega la tabla 1D de embeddings posicionales `pos_embedding` ($36 \times d$) a representar la geometría 2D de la cuadrícula de $6 \times 6$ de la imagen? Para averiguarlo, calculamos la similitud coseno media entre los vectores posicionales de los parches según la distancia $\max(|r - r'|, |c - c'|)$ que los separa en la cuadrícula de $6 \times 6$ (`grid_similarity`). Como referencia, calculamos la misma curva para un código sinusoidal 2D que incorpora la geometría de la cuadrícula por construcción. También la calculamos para vectores aleatorios sin esa estructura:

<!--en:bdde23ef-->
Tras diez épocas, apenas se distingue la geometría de la cuadrícula. Tanto para parches adyacentes (distancia 1) como para parches situados en bordes opuestos (distancia 5), los vectores posicionales son algo más similares entre sí que los vectores aleatorios (aproximadamente $+0.05$ frente a $-0.03$). A distancias intermedias, la curva de los vectores aprendidos queda ligeramente por debajo de cero. El mayor aumento de similitud respecto a la inicialización se observa a distancia 5. En cambio, la similitud del código sinusoidal 2D cae desde aproximadamente $0.75$ a distancia 1 hasta valores muy inferiores a cero. La clara estructura 2D que :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` observan en los embeddings posicionales de ViT surge tras un entrenamiento mucho más largo con conjuntos de datos mucho mayores.

<!--en:03bd98aa-->
## Comparación con una red convolucional con un número similar de parámetros

<!--en:ce0809f3-->
¿Qué resultados obtiene el `ViT` de 6.5 millones de parámetros en este conjunto de 60 000 imágenes frente a un modelo convolucional de referencia de tipo ResNet con un número similar de parámetros (`CompactResNet`, $\approx 6.5\textrm{M}$ parámetros)? Entrenamos ambos modelos durante 10 épocas con AdamW y exactamente la misma programación cosenoidal de la tasa de aprendizaje.

<!--en:dc9fe370-->
Definimos la función `compact_cnn` para crear modelos y la usamos para crear la instancia `cnn` con una tasa de aprendizaje máxima de $10^{-3}$:

<!--en:5a68eccd-->
Entrenamos `CompactResNet` durante 10 épocas y repetimos el entrenamiento de `CompactResNet` y `ViT` con una segunda semilla para comprobar la estabilidad entre ejecuciones. Así comparamos las dos arquitecturas con un número similar de parámetros, $6.5\textrm{M}$ por modelo según el recuento redondeado:

<!--en:bbbe1ed4-->
Al superponer las curvas de exactitud de validación de `ViT` y `CompactResNet` durante las 10 épocas, se aprecia la diferencia de eficiencia muestral a lo largo de todo el entrenamiento:

<!--en:72ac6143-->
En un conjunto pequeño de 60 000 imágenes, sin aumento de datos ni preentrenamiento a gran escala, `CompactResNet` converge más rápido y termina con una ventaja de unos 5 puntos porcentuales de exactitud sobre `ViT`. Este resultado ilustra el compromiso fundamental que identificaron :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`. La localidad 2D y la equivarianza a traslaciones, integradas en la arquitectura de las CNN, aportan un fuerte **sesgo inductivo** (en inglés, inductive bias) cuando hay pocos datos. El Vision Transformer, en cambio, aprende las relaciones espaciales de forma flexible a partir de los datos. Con conjuntos pequeños y sin aumento de datos, queda por detrás de las CNN. Sin embargo, las iguala o supera si se preentrena con decenas de millones de imágenes (o si se entrena con aumento intensivo de datos, destilación :cite:`touvron2021training` o reconstrucción de parches enmascarados :cite:`he2022masked`).

<!--en:30ac03ff-->
## Resumen

<!--en:a0fe5dc4-->
Los **Vision Transformers (ViT)** convierten una imagen de forma $(C, H, W)$ en una secuencia de $m = (H/p)(W/p)$ tokens mediante una convolución con stride $p$ (`PatchEmbedding`). Anteponen un token `<cls>`, suman los embeddings posicionales 1D aprendidos y procesan la secuencia con un codificador del Transformer que usa atención bidireccional y normalización previa (véase la :numref:`fig_vit`). Sin embeddings posicionales, un ViT es estrictamente invariante a las permutaciones de los parches. Con embeddings posicionales 1D aprendidos, el modelo entrenado depende en gran medida de la disposición de los parches. Aun así, tras diez épocas de entrenamiento en Fashion-MNIST, la tabla de embeddings posicionales apenas refleja la estructura de la cuadrícula 2D. Las convoluciones incorporan localidad 2D y equivarianza a traslaciones, dos propiedades de las que carece ViT. Por eso, una ResNet de igual número de parámetros supera al ViT cuando ambos modelos se entrenan desde cero con conjuntos de datos pequeños y sin aumento de datos. Con preentrenamiento a gran escala, en cambio, ViT supera a las CNN y ofrece una interfaz unificada de tokens para los modelos multimodales.

<!--en:2294243a-->
## Ejercicios

<!--en:189817e5-->
1. **Tamaño del parche $p$, número de parámetros y operaciones de punto flotante de la atención.** Para imágenes de $96 \times 96$, el modelo `ViT` usa un tamaño de parche de $p = 16$ ($m = 36$ parches).
   1. ¿Cómo cambia el número de parámetros de cada componente (`PatchEmbedding`, `pos_embedding` y el conjunto de las $L$ capas `ViTBlock`) si reduce el tamaño del parche a la mitad, a $p = 8$ ($m = 144$), o a la cuarta parte, a $p = 4$ ($m = 576$)?
   2. En cada capa, ¿por qué factor se multiplica el tamaño de la matriz de puntuaciones de atención, $(m + 1)^2$, al pasar de $p = 16$ a $p = 8$ y a $p = 4$? Con $p = 8$, entrene `ViT` durante 10 épocas y compare el tiempo transcurrido y la exactitud de validación con los resultados para $p = 16$.
   :exlabel:`ex_vision-transformer-parameters-compute`

<!--en:a373a571-->
2. **Lectura del token `<cls>` frente al global average pooling.** Sustituya la lectura del token `<cls>` en `ViT` por el global average pooling de los $m = 36$ tokens de parche. Para ello, use `self.head(X[:, 1:].mean(1))` o elimine `cls_token` por completo y promedie los 36 tokens. Entrene el modelo durante 10 épocas en Fashion-MNIST y compare su exactitud de validación con la que se obtiene al leer el token `<cls>`.

<!--en:d14dd4ce-->
3. **Invariancia exacta ante permutaciones sin embeddings posicionales.** Ponga a cero todos los elementos de `model.pos_embedding` y cambie `model` al modo de evaluación para desactivar el dropout. Demuestre algebraicamente y compruebe numéricamente, con un lote de validación y una tolerancia de $10^{-6}$, que aplicar `shuffle_patches(X, perm)` con cualquier permutación `perm` de $\{0, \dots, 35\}$ conserva exactamente los logits de salida `model(X)`.
   :exlabel:`ex_vision-transformer-position-information`

<!--en:dd9df7c7-->
4. **Prueba de permutación para detectar la estructura de la cuadrícula 2D.** Sea $\Delta$ la diferencia de similitud según `grid_similarity` entre los pares de parches adyacentes (distancia 1 en la cuadrícula) y los pares a distancia $\ge 4$. Use para ello la tabla de embeddings posicionales aprendida `model.pos_embedding`. Calcule la distribución nula de $\Delta$ con 1000 permutaciones aleatorias de las 36 filas de `pos_embedding` que corresponden a los parches e indique el valor $p$ empírico. ¿Se puede distinguir del azar la débil estructura de cuadrícula de los embeddings posicionales aprendidos?
   :exlabel:`ex_vision-transformer-grid-test`

<!--en:676e510d-->
5. **Sensibilidad a traslaciones de una fracción de parche y de un parche entero.** En una CNN, al desplazar la imagen de entrada $s$ píxeles, los mapas de características internos se desplazan el equivalente a $s$ píxeles en la escala de la entrada, con la salvedad del stride del pooling. En `ViT` ($p = 16$), al desplazar la imagen $s = 16$ píxeles (la anchura de un parche entero), cada parche pasa a la posición contigua. En cambio, un desplazamiento de $s = 8$ píxeles (medio parche) hace que los nuevos parches crucen los límites de los parches originales de $16 \times 16$. Evalúe la exactitud de validación de los modelos entrenados `ViT` y `CompactResNet` con imágenes de validación desplazadas $s \in \{0, 2, 4, 8, 12, 16\}$ píxeles a la derecha (aplique relleno con ceros en el margen izquierdo). ¿Por qué la exactitud de `ViT` cae en $s = 8$ por debajo del valor que alcanza con un desplazamiento mayor, $s = 16$?

<!--en:2f521364-->
6. **Distancia media de atención según la profundidad.** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` definen la **distancia media de atención** de una cabeza como la media de las distancias euclidianas 2D en píxeles, ponderada por los pesos de atención. Su expresión es $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$, donde la distancia se mide entre el parche de consulta $i$ y el parche de clave $j$. En el modelo `ViT` entrenado, calcule la distancia media de atención para cada una de las 8 cabezas de cada bloque (1 y 2). ¿Se concentra la atención de las cabezas de las primeras capas en parches más cercanos que la de las capas más profundas, de forma análoga al crecimiento del campo receptivo en una CNN?

<!--en:28963ddf-->
[Discusiones](https://d2l.discourse.group/t/36778)

<!--en:8981109a-->
Transformers para visión (ViT)<br>**parches como tokens · etapa inicial convolucional con stride · `<cls>` y embeddings posicionales · análisis de la cuadrícula 2D · comparación con una CNN con un número similar de parámetros**

<!--en:108e2d3e-->
::: {.slide title="Por qué el costo de la autoatención entre píxeles crece de forma cuadrática"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:e72d1820-->
- **Un token por píxel ($96 \times 96$):** $m = 9{,}216$ tokens $\to$ $m^2 = 84.9\text{M}$ pares de atención por cabeza y por capa ($2.52\text{B}$ pares para una imagen de ImageNet de $224 \times 224$).

<!--en:c5de31ae-->
- **Un token por parche de $16 \times 16$ (`ViT`):** Dividir la imagen en parches de $p \times p$ sin solapamiento reduce la longitud de la secuencia en un factor de $p^2$ ($256\times$) y el número de puntuaciones de atención en un factor de $p^4$ (**$65{,}536\times$ menos pares**).

<!--en:89db0573-->
::: {.slide title="Sesgo inductivo: localidad de las CNN frente a mezcla global de parches"}

<!--en:2cd89814-->
[Compromiso entre arquitecturas]{.kicker}

<!--en:6441d104-->
- **Redes convolucionales (CNN):** Incorporan la localidad espacial 2D (filtros deslizantes de $k \times k$) y la equivarianza a traslaciones. El campo receptivo crece gradualmente con la profundidad.

<!--en:3bf3359f-->
- **Vision Transformers (ViT):** Desde la capa 1, el campo receptivo es global y abarca todos los pares de parches (atención de $m \times m$). Sin embeddings posicionales, la arquitectura no incorpora ningún supuesto a priori sobre la cuadrícula 2D.

<!--en:5799703e-->
::: {.slide title="Anatomía del Vision Transformer (ViT)"}

<!--en:c12b0ef7-->
[Vista general de la arquitectura]{.kicker}

<!--en:6f578e53-->
- **1. Etapa inicial de división en parches (`PatchEmbedding`):** Transforma una imagen de $96 \times 96$ con parches de tamaño $p = 16$ en una cuadrícula de $6 \times 6$ con $m = 36$ vectores de parche en $\mathbb{R}^d$.

<!--en:724be03b-->
- **2. Token `<cls>` y tabla de embeddings posicionales:** Antepone un vector `<cls>` entrenable y suma un embedding posicional 1D aprendido en cada una de las $m + 1 = 37$ posiciones.

<!--en:eed762ac-->
- **3. Codificador bidireccional y cabezal:** Los 37 tokens pasan por $L$ capas `ViTBlock` sin máscara y con normalización previa. El cabezal clasifica la imagen a partir del vector final del token `<cls>`, `X[:, 0]`.

<!--en:36eb8456-->
::: {.slide title="División en parches y proyección en una sola convolución con stride"}

<!--en:621fc398-->
[Etapa inicial de embedding de parches]{.kicker}

<!--en:61dc082b-->
- Dividir una imagen de forma $(H, W, C)$ en $m = (H/p)(W/p)$ parches de $p \times p$ sin solapamiento y multiplicar cada uno por $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$ equivale a aplicar una **convolución 2D con `kernel_size=p, stride=p`**.

<!--en:fd210403-->
- Para obtener la secuencia de tokens, se reordenan los ejes de la salida de la convolución de forma $(B, d, H/p, W/p)$ y se aplanan los ejes espaciales. El resultado tiene forma $(B, m, d)$ y se obtiene en un solo kernel fusionado de GPU.

<!--en:d081e713-->
::: {.slide title="Implementación y verificación de PatchEmbedding"}

<!--en:65ee4e26-->
[Implementación de la etapa inicial]{.kicker}

<!--en:64cf8649-->
`PatchEmbedding` comprueba que `96 % 16 == 0` y transforma cuatro imágenes de $96 \times 96$ en un tensor de forma `(4, 36, 512)`:

<!--en:bee85e49-->
::: {.slide title="Verificación de PatchEmbedding con cuatro imágenes"}

<!--en:65ee4e26-2-->
[Implementación de la etapa inicial]{.kicker}

<!--en:319f2d20-->
::: {.slide title="El bloque del codificador de ViT (ViTBlock)"}

<!--en:96ecf918-->
[Bloque del codificador]{.kicker}

<!--en:afff07f5-->
Siguiendo el diseño de Dosovitskiy et al. (2021), `ViTBlock` configura `d2l.TransformerBlock` (§{sec_transformer-block}) con normalización previa mediante `LayerNorm`, autoatención multicabeza sin máscara y un MLP de dos capas con activación `GELU` exacta:

<!--en:0ca42c37-->
¿Por qué usa ViT `LayerNorm` y `GELU` en lugar de `RMSNorm` y `SwiGLU`? Solo para reproducir fielmente el diseño del artículo de 2020 sobre ViT. Las redes troncales de visión modernas incorporan componentes de los LLM. AIMv2 usa `RMSNorm` y `SwiGLU` y DINOv3 usa `RoPE` en 2D.

<!--en:a1032097-->
::: {.slide title="El token de lectura `<cls>` y la pasada hacia adelante de ViT" only="pytorch"}

<!--en:90f2d159-->
[Lectura y pasada hacia adelante]{.kicker}

<!--en:f3140bb0-->
Para combinar los $m = 36$ tokens de parche en una sola representación de la imagen sin favorecer ninguna posición, `ViT` antepone `self.cls_token` en el índice $0$ y lee `X[:, 0]` tras los $L$ bloques:

<!--en:49827e40-->
En la práctica, el global average pooling de las $m$ salidas de los parches (`X[:, 1:].mean(dim=1)`) da resultados similares. Usar `<cls>` es una convención sencilla heredada de BERT.

<!--en:3c54726a-->
::: {.slide title="El token de lectura `<cls>` y la pasada hacia adelante de ViT" only="jax"}

<!--en:90f2d159-2-->
[Lectura y pasada hacia adelante]{.kicker}

<!--en:f3140bb0-2-->
Para combinar los $m = 36$ tokens de parche en una sola representación de la imagen sin favorecer ninguna posición, `ViT` antepone `self.cls_token` en el índice $0$ y lee `X[:, 0]` tras los $L$ bloques:

<!--en:29290362-->
En la práctica, el global average pooling de las $m$ salidas de los parches (`X[:, 1:].mean(axis=1)`) da resultados similares. Usar `<cls>` es una convención sencilla heredada de BERT.

<!--en:c9a0f98c-->
::: {.slide title="Codificación de la posición espacial 2D en una secuencia 1D"}

<!--en:2f80ed13-->
[Codificaciones posicionales para cuadrículas]{.kicker}

<!--en:9df0869b-->
- **Tabla 1D aprendida (ViT original):** Un vector libre $\mathbf{p}_k \in \mathbb{R}^d$ por cada índice $k \in \{0, \dots, m\}$. El token de clase ocupa la primera posición y le siguen los parches ordenados por filas. El modelo debe descubrir la topología de la cuadrícula 2D a partir de los datos.

<!--en:d64d0b17-->
- **Código sinusoidal 2D:** Se concatenan el código de fila de dimensión $d/2$ ($\mathbf{s}_r$) y el código de columna de dimensión $d/2$ ($\mathbf{s}_c$).

<!--en:f5dedde4-->
- **RoPE axial 2D:** En las consultas y las claves, la mitad de los canales rota según la fila $r$ y la otra mitad según la columna $c$ (DINOv3 usa este método).

<!--en:b93b7db6-->
::: {.slide title="Sensibilidad al optimizador: por qué los ViT necesitan AdamW"}

<!--en:821003f6-->
[Receta de optimización]{.kicker}

<!--en:8e1f839b-->
- Las ResNet se entrenan de forma fiable con SGD y momentum. En cambio, los ViT dan resultados mucho peores con SGD porque las escalas de los gradientes de las proyecciones de atención ($\mathbf{W}_q, \mathbf{W}_k$) y de los MLP son muy distintas.

<!--en:c6a60229-->
- **Receta de entrenamiento del ViT:** AdamW ($\eta_{\max} = 3 \times 10^{-4}$), decaimiento selectivo de pesos ($\lambda = 0.05$ solo para pesos 2D y 4D) y calentamiento lineal de 1 época seguido de decaimiento cosenoidal.

<!--en:7086b512-->
::: {.slide title="Entrenamiento del ViT de 6.5 millones de parámetros en Fashion-MNIST"}

<!--en:14def771-->
[Primera ejecución de entrenamiento]{.kicker}

<!--en:1e6ec4fe-->
- **Configuración del modelo:** Imágenes de $96 \times 96$, tamaño de parche $p = 16$ ($m = 36$ parches), anchura $d = 512$, anchura de la capa oculta del MLP $d_{\text{mlp}} = 2{,}048$, $H = 8$ cabezas de atención y $L = 2$ bloques ($\mathbf{6.46\text{M}}$ parámetros).

<!--en:f90e7eca-->
- **Evolución durante 10 épocas:** La exactitud de validación aumenta de forma gradual hasta **$\approx 89\%$** ($0.888\text{--}0.892$ según la semilla) en $10$ épocas con minilotes de $128$ imágenes.

<!--en:d249e1a4-->
::: {.slide title="¿Depende el ViT entrenado de la disposición de los parches?"}

<!--en:9ba06f49-->
[Prueba con permutaciones espaciales]{.kicker}

<!--en:45fd7828-->
Para medir cuánto depende el `ViT` entrenado de la disposición espacial 2D, se aplican cinco permutaciones aleatorias a los $36$ parches de cada imagen de validación durante la evaluación (`shuffle_patches`):

<!--en:dd06c2da-->
- **Fuerte dependencia de la posición ($89\% \to 25\%\text{--}45\%$):** Al barajar los parches, la exactitud cae unos **45-65 puntos porcentuales**, lo que demuestra que el clasificador depende mucho de la posición de los parches.

<!--en:af71198f-->
- **Exactitud mínima con una «bolsa de parches» ($\gg 10\%$ de aciertos al azar):** Incluso con los parches barajados, la exactitud supera por un factor de $2.5\text{--}4.5\times$ el nivel de azar del $10\%$ porque las texturas locales de $16 \times 16$ (suelas de botas, formas de los escotes) permiten identificar varias clases de prendas sin conocer la geometría global.

<!--en:c112abed-->
::: {.slide title="¿Descubren los embeddings posicionales aprendidos la cuadrícula 2D?"}

<!--en:175f74a3-->
[Análisis de la geometría de los embeddings posicionales]{.kicker}

<!--en:8fe65723-->
- **Similitud coseno según la distancia de Chebyshev en la cuadrícula $k = \max(|r - r'|, |c - c'|)$:** Se compara la tabla de embeddings posicionales de $36 \times 512$ obtenida tras el entrenamiento con una codificación sinusoidal 2D fija de la cuadrícula y con vectores aleatorios.

<!--en:39b3df14-->
- **Estructura local débil tras 10 épocas:** Solo para $k = 1$ y $k = 5$ (bordes opuestos) se observa una similitud superior a la del ruido aleatorio ($\approx +0.05$ frente a $-0.03$ para el ruido). En el código sinusoidal 2D, la similitud cae con rapidez de $+0.76$ a $-0.46$.

<!--en:a39b3e9f-->
- **¿Por qué?** Descubrir toda la topología de la cuadrícula 2D a partir de índices 1D que enumeran las posiciones por filas requiere grandes conjuntos de datos y cientos de épocas (Dosovitskiy et al., 2021).

<!--en:1d907085-->
::: {.slide title="Similitud entre embeddings posicionales según la distancia en la cuadrícula"}

<!--en:175f74a3-2-->
[Análisis de la geometría de los embeddings posicionales]{.kicker}

<!--en:d367ee5d-->
::: {.slide title="Comparación controlada: ViT frente a una ResNet con un número similar de parámetros"}

<!--en:0663da23-->
[Diseño experimental]{.kicker}

<!--en:b1718875-->
- Para aislar el efecto del sesgo inductivo de la convolución, se comparan `CompactResNet` (7 bloques residuales) y `ViT` ($L = 2, d = 512, p = 16$) con presupuestos similares de parámetros y cómputo y el mismo protocolo de entrenamiento:

<!--en:0c453e25-->
- **Presupuesto comparable:** $6.46\text{M}$ frente a $6.45\text{M}$ parámetros, $0.48$ frente a $0.55\text{ GFLOPs/image}$, 10 épocas con imágenes de $96 \times 96$ de Fashion-MNIST y AdamW ($\lambda = 0.05$) con calentamiento y decaimiento cosenoidal.

<!--en:50877f48-->
::: {.slide title="Con pocos datos, la CNN aventaja al ViT en 5 puntos porcentuales"}

<!--en:436d3895-->
[Resultados del ViT frente a la CNN]{.kicker}

<!--en:9111f2fe-->
- **Ventaja de 5 puntos de la CNN en ambas ejecuciones:** En dos ejecuciones por modelo, la exactitud de validación de `CompactResNet` alcanza el **$\approx 94\%$** frente al **$\approx 89\%$** de `ViT`. Para cada modelo, la diferencia entre semillas es como máximo de aproximadamente medio punto porcentual.

<!--en:d180e70b-->
- **Convergencia inicial más rápida:** La localidad 2D y la equivarianza a traslaciones, integradas en la arquitectura de la CNN, le dan una ventaja de varios puntos en la época 1 que se mantiene hasta la época 10.

<!--en:cdbbe9b0-->
::: {.slide title="¿Cuándo supera ViT a las CNN? Escala y preentrenamiento"}

<!--en:058a0b2b-->
[Leyes de escalado en visión]{.kicker}

<!--en:7592c382-->
- **Cambio de ventaja según el tamaño del conjunto de datos (Dosovitskiy et al., 2021):** Con menos de $10\text{M}$ imágenes, las ResNet llevan la ventaja. Con $30\text{M}\text{--}300\text{M}$ imágenes, los ViT superan a las ResNet porque, a esa escala, la atención global da mejores resultados que los filtros locales fijos.

<!--en:2bc5aec2-->
- **Interfaz multimodal unificada:** ViT representa los parches de la imagen como vectores de tokens estándar. Así, un LLM o un remuestreador Perceiver puede recibir esos tokens **sin ningún cambio en su arquitectura**.

<!--en:be2dcdbe-->
::: {.slide title="Repaso de conceptos: tamaño del parche, FLOPs e invariancia"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:175ccaf7-->
Resolver estas tres preguntas cuantitativas:

<!--en:88c71ef3-->
1. **Reducción del tamaño del parche a la mitad:** Para imágenes de $96 \times 96$, en `ViT` ($d = 512, L = 2$) se reduce el tamaño del parche de $p = 16$ a $p = 8$. ¿Cómo cambian (a) el número de tokens de parche $m$, (b) el número de parámetros de las $L$ capas `ViTBlock` y (c) el número de operaciones de punto flotante por imagen en la pasada hacia adelante?

<!--en:c5aee1f6-->
2. **Recuento de tokens en ImageNet:** ¿Cuántos tokens de parche ($m$) y cuántas puntuaciones de atención por cabeza ($m^2$) produce una imagen de ImageNet de $224 \times 224$ con $p = 16$ y con $p = 8$?

<!--en:c7c1d11e-->
3. **Embeddings posicionales en cero:** Si durante la prueba se ejecuta `model.pos_embedding.zero_()` y se evalúa `shuffled_accuracy(model, data, perm)` con 5 permutaciones aleatorias distintas `perm`, ¿cuánto difieren entre sí los 5 valores de exactitud?

<!--en:09b92175-->
::: {.slide title="Repaso de conceptos: tamaño del parche, FLOPs e invariancia (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:afeed5a0-->
1. (a) El número de tokens de parche se cuadruplica. **$m = 36 \to 144$** (cuadrícula de $12 \times 12$). (b) El número de parámetros de las capas `ViTBlock` ($12 L d^2$) **se mantiene exactamente igual**. El número total de parámetros disminuye en $<1\%$ al reducir el núcleo de la etapa convolucional inicial de $16 \times 16$ a $8 \times 8$. La tabla de embeddings posicionales crece y compensa parte de esa reducción. (c) Las operaciones de punto flotante de la pasada hacia adelante **se cuadruplican aproximadamente** ($0.48 \to 1.92\text{ GFLOPs}$).

<!--en:135cbdc3-->
2. Con $p = 16$ se obtienen **$m = 14^2 = 196$ tokens** ($38{,}416$ puntuaciones por cabeza). Con $p = 8$ se obtienen **$m = 28^2 = 784$ tokens** ($614{,}656$ puntuaciones por cabeza, **$16\times$ más puntuaciones de atención**).

<!--en:55a51afa-->
3. **Diferencia nula (resultados idénticos salvo por el redondeo en punto flotante):** Sin embeddings posicionales, la autoatención es estrictamente equivariante a las permutaciones y la lectura del token `<cls>` es estrictamente invariante a ellas.

<!--en:55f782ca-->
::: {.slide title="Resumen: Vision Transformers frente a redes convolucionales"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:19eacaf6-->
- **Etapa inicial de división en parches con stride $p$:** Una sola capa convolucional convierte la imagen en una secuencia de tokens según $(C, H, W) \to m = HW / p^2$. El número de parámetros de los bloques ($12 L d^2$) es independiente de $m$.

<!--en:dcd36d6f-->
- **Sesgo inductivo espacial:** Sin embeddings posicionales, ViT es invariante a las permutaciones de los parches. Con embeddings posicionales aprendidos, barajar los parches durante la prueba reduce la exactitud del $89\%$ al $25\%\text{--}45\%$.

<!--en:04007229-->
- **Pocos datos frente al preentrenamiento a gran escala:** Al entrenar desde cero con pocos datos, la ResNet con un número similar de parámetros supera al ViT en cinco puntos porcentuales ($5\%$ de diferencia absoluta en la exactitud). A la escala de los modelos fundacionales, predominan los ViT preentrenados.
