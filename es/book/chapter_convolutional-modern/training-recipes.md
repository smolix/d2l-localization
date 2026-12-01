<!--en:c4c997a5-->
# Recetas modernas de entrenamiento para redes convolucionales

<!--en:ab7bab8c-->
A lo largo de este capítulo pusimos especial cuidado en mantener constante el procedimiento de entrenamiento dentro de cada sección para poder atribuir a la arquitectura las diferencias de exactitud. Incluso en esas condiciones controladas, bastó con cambiar la tasa de aprendizaje máxima para que la exactitud de VGG variara en 1.5 puntos porcentuales (:numref:`sec_blocks`). En los benchmarks publicados, las condiciones suelen estar mucho menos controladas. Se entrena una red recién propuesta con las técnicas más recientes de optimización y regularización. Luego se la compara con un modelo de referencia clásico cuya exactitud se toma de un artículo de años atrás. Cuando se anuncia un gran avance, ¿qué parte se debe a la *receta de entrenamiento* (en inglés, training recipe) y qué parte a la arquitectura en sí? La receta comprende el optimizador, la programación de la tasa de aprendizaje, el aumento de datos, la regularización y la duración del entrenamiento.

<!--en:ef4de680-->
ResNet-50, una versión más profunda de la ResNet-18 que construimos en la :numref:`sec_resnet`, ofrece una respuesta sorprendente. Sin modificar una sola capa de la arquitectura de 2015, :citet:`wightman2021resnet` volvieron a entrenar ResNet-50 con técnicas de principios de la década de 2020. La exactitud top-1 en ImageNet pasó del 76.1 % al 80.4 %, una mejora de 4.3 puntos atribuible por entero a la receta de entrenamiento. Esa ganancia iguala o supera las mejoras que se atribuyeron a muchas arquitecturas nuevas durante los años transcurridos. Por tanto, cuando un artículo anuncia una ventaja de dos puntos sobre un modelo de referencia entrenado con una receta anticuada, no podemos determinar si la mejora se debe a la arquitectura o a la receta.

<!--en:a50801f9-->
En esta sección examinamos qué cambió entre 2015 y 2022 e implementamos cada ingrediente principal en unas pocas líneas de código. Para observar la diferencia directamente, entrenamos la misma ResNet-18 con dos recetas, una clásica y otra moderna. Ninguna de estas técnicas es exclusiva de las convoluciones. Hoy se usan exactamente las mismas herramientas para entrenar Transformers, de modo que lo que veremos aquí sirve de base para la práctica actual del aprendizaje profundo en general.

<!--en:b7d3f81b-->
## Recetas de entrenamiento de 2015 a 2022

<!--en:8981fbca-->
La receta original de ResNet de 2015 ya se había ajustado con cuidado. Combinaba descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con momentum (:numref:`sec_efficient_cnns`), decaimiento de pesos (en inglés, weight decay), decaimiento escalonado de la tasa de aprendizaje (se dividía por 10 en dos ocasiones) y recortes aleatorios con volteos horizontales :cite:`He.Zhang.Ren.ea.2016`. En los años siguientes, la comunidad investigadora volvió a estudiar cada componente del pipeline, primero por separado y luego en combinaciones que se evaluaron sistemáticamente a gran escala :cite:`He.Zhang.Zhang.ea.2019,wightman2021resnet`. La :numref:`tab_recipe_2015_2022` compara la receta de referencia de 2015 con una representativa de principios de la década de 2020. A continuación explicamos e implementamos cada componente nuevo.

<!--en:a9e73cbd-->
:Una receta de 2015 para ImageNet y una receta representativa de principios de la década de 2020 que alcanza una exactitud alta. La última columna no constituye un estándar universal. Las recetas que dan buenos resultados siguen variando según el modelo y el presupuesto de cómputo.

<!--en:5025cb3a-->
| Ingrediente | Receta de 2015 | Receta de 2022 |

<!--en:7bd86666-->
| Optimizador | SGD con momentum | AdamW o LAMB (SGD bien ajustado sigue siendo competitivo) |

<!--en:f5c33644-->
| Programación de la tasa de aprendizaje | decaimiento escalonado (dividir por 10 dos veces) | decaimiento cosenoidal con calentamiento lineal |

<!--en:87e49180-->
| Aumento de datos | recortes aleatorios, volteos horizontales | RandAugment, Mixup, CutMix, borrado aleatorio |

<!--en:8548bff3-->
| Regularización | decaimiento de pesos | + suavizado de etiquetas, profundidad estocástica |

<!--en:0db7158c-->
| Duración | 90 épocas | 300-600 épocas |

<!--en:d1275538-->
| Pesos usados en la evaluación | pesos finales | media móvil exponencial de los pesos |

<!--en:bbf1305c-->
Para interpretar la :numref:`tab_recipe_2015_2022` conviene tener presentes dos observaciones. En primer lugar, los componentes de las distintas filas interactúan estrechamente. Al intensificar el aumento de datos y la regularización, resulta más difícil ajustar el modelo al objetivo de entrenamiento y hacen falta muchas más épocas. Así se explica que la duración del entrenamiento pasara de 90 épocas a entre 300 y 600. La intensidad de regularización y la duración del entrenamiento deben aumentar juntas. Si el entrenamiento es breve, un aumento de datos intenso a menudo *reduce* la exactitud en comparación con una receta más ligera.

<!--en:ace742e2-->
En segundo lugar, la fila del optimizador muestra que ahora hay más opciones, sin imponer una para todos los casos. Los optimizadores adaptativos como Adam (que estudiaremos en detalle en el :numref:`chap_optimization`) normalizan el gradiente de cada parámetro mediante una estimación de su magnitud que se actualiza a cada paso. Así, el cambio en cada coordenada es aproximadamente de la misma escala que la tasa de aprendizaje. Las implementaciones clásicas incorporaban el decaimiento de pesos al gradiente antes de este cambio de escala, lo que distorsionaba la penalización de forma involuntaria. *AdamW* :cite:`Loshchilov.Hutter.2019` desacopla el decaimiento de pesos del paso adaptativo de gradiente. Reduce directamente cada peso en una fracción de su valor igual al producto de la tasa de aprendizaje por el coeficiente de decaimiento. Con esta sencilla corrección, los optimizadores adaptativos pasaron a competir con SGD bien ajustado en los benchmarks de visión. (LAMB es un optimizador emparentado con AdamW y diseñado para lotes grandes. Para alcanzar el 80.4 % de exactitud de ResNet-50 que mencionamos antes, se usó LAMB durante 600 épocas, con una pérdida de entropía cruzada binaria y sin promediar los pesos. Aquí no necesitaremos LAMB).

<!--en:fd526baf-->
## Implementación de los ingredientes

<!--en:98edfcd0-->
Cada ingrediente de las recetas modernas requiere solo unas líneas de código. A continuación implementamos el suavizado de etiquetas (en inglés, label smoothing), la programación cosenoidal de la tasa de aprendizaje con calentamiento (en inglés, warmup), Mixup, la profundidad estocástica y el promedio exponencial de los pesos. (Omitimos RandAugment :cite:`cubuk2020randaugment`, que aplica secuencias aleatorias de transformaciones habituales de imágenes con una intensidad ajustable. En la práctica basta con llamar a una función de una biblioteca de preprocesamiento. Lo importante es ajustar la intensidad).

<!--en:b3b9e624-->
### Suavizado de etiquetas

<!--en:c65e6b69-->
Con la entropía cruzada habitual y valores objetivo one-hot, la pérdida de un ejemplo bien clasificado se acerca cada vez más a cero si el logit de la clase correcta tiende a $+\infty$ y los demás se mantienen fijos. Como ningún conjunto de logits finitos minimiza la función objetivo, el entrenamiento empuja a la red a predecir con una confianza cada vez mayor y mal calibrada. El *suavizado de etiquetas* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` frena esta tendencia al sustituir el valor objetivo one-hot por una distribución suavizada. Esta asigna un peso de $1-\epsilon$ a la clase correcta $y$ y reparte $\epsilon$ por igual entre las $K$ clases. Si $p_k$ denota la probabilidad predicha para la clase correspondiente mediante la función softmax, la pérdida por ejemplo pasa a ser

<!--en:5e7af1ed-->
El primer término es la entropía cruzada habitual multiplicada por $1-\epsilon$. El segundo penaliza que la probabilidad de cualquier clase se acerque a cero. La pérdida alcanza su mínimo cuando $p_y = 1-\epsilon+\epsilon/K$ y $p_k = \epsilon/K$ para $k \neq y$. Esto corresponde a un margen finito y bien definido entre los logits. Para una predicción correcta que ya tiene una confianza alta, comparemos la pérdida sin suavizado de etiquetas y con él.

<!--en:5c2a9cce-->
Con $\epsilon = 0.1$, la pérdida pasa de 0.0001 a 0.67. Para tres clases, la pérdida mínima con suavizado es de aproximadamente 0.29 y se alcanza cuando el logit de la clase correcta supera a los demás en unos 3.3. Por tanto, un margen de 10 se penaliza por exceso de confianza. El gradiente cambia de signo y la actualización acerca los logits extremos hasta una separación más moderada en vez de alejarlos aún más.

<!--en:67ba5751-->
### Programación cosenoidal de la tasa de aprendizaje con calentamiento

<!--en:8df91990-->
La programación escalonada tradicional mantiene constante la tasa de aprendizaje durante decenas de épocas y luego la divide de golpe por 10. Las épocas en las que se reduce la tasa son hiperparámetros adicionales que hay que ajustar. Ya vimos la programación más habitual en las recetas modernas :cite:`Loshchilov.Hutter.2016` al estudiar AlexNet (:numref:`sec_alexnet`). Durante el *calentamiento* lineal, la tasa de aprendizaje sube de 0 a su valor máximo $\eta_0$ en $t_\textrm{w}$ pasos. Luego sigue un *decaimiento* cosenoidal de medio período que reduce suavemente la tasa hasta llegar a 0 en el paso $T$. El calentamiento ayuda a evitar que el entrenamiento diverja al principio. También da tiempo a que se estabilicen las estadísticas acumuladas de la normalización por lotes y los momentos de los optimizadores adaptativos antes de que la tasa alcance su valor máximo. Con el decaimiento cosenoidal desaparecen las caídas bruscas de la tasa. A continuación representamos `step_decay` (30 épocas, con dos de calentamiento) junto con `d2l.cosine_warmup` (45 épocas, con tres de calentamiento). Usamos 79 minilotes por época para reproducir exactamente las duraciones del experimento que veremos más adelante en esta sección.

<!--en:1c567062-->
### Mixup

<!--en:d8821c75-->
*Mixup* :cite:`zhang2018mixup` regulariza un clasificador al entrenarlo con combinaciones convexas de pares de ejemplos de entrenamiento. Para cada minilote, extrae un coeficiente de mezcla $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ y empareja cada ejemplo $i$ con el ejemplo $j$ que le corresponde en una copia del minilote barajada al azar. Así se obtienen

<!--en:b675a511-->
donde $\mathbf{y}_i$ y $\mathbf{y}_j$ son vectores de clase one-hot, de modo que $\tilde{\mathbf{y}}$ es una distribución objetivo suave. Como la entropía cruzada es lineal respecto a la distribución objetivo, la pérdida para $\tilde{\mathbf{y}}$ equivale a la suma ponderada, con coeficiente de mezcla $\lambda$, de las entropías cruzadas respecto a $y_i$ e $y_j$. Esta suma es más sencilla y rápida de calcular. Al favorecer que las predicciones interpolen linealmente entre los ejemplos de cada par, se dificulta que la red memorice puntos individuales con cambios bruscos de predicción a su alrededor. Con los valores pequeños habituales ($\alpha \in [0.1, 0.2]$), la distribución beta se concentra cerca de 0 y de 1. Así, la mezcla altera poco la mayoría de los minilotes y solo es intensa en unos pocos. A continuación implementamos `mixup` con un único valor de $\lambda$ por minilote y guardamos la función en `d2l` para reutilizarla en la :numref:`sec_convnext`.

<!--en:5a3a29de-->
Para ver el efecto con claridad, mezclamos las imágenes de un minilote de prendas de Fashion-MNIST con $\alpha = 2$. Así, los valores de $\lambda$ se concentran cerca de 0.5 (durante el entrenamiento usamos un valor de $\alpha$ mucho menor). La fila superior muestra las imágenes originales y la inferior, las mezclas que se obtienen al superponerlas.

<!--en:0ac1df1d-->
Como Mixup crea dobles exposiciones de aspecto fantasmal que nunca se dan en fotografías reales, *CutMix* :cite:`yun2019cutmix` combina las imágenes por regiones. Recorta un parche rectangular de una imagen, lo pega sobre otra y mezcla las etiquetas en proporción al área del parche. Así, cada píxel conserva un aspecto realista en su entorno. Muchas recetas modernas de visión eligen al azar entre Mixup y CutMix para cada minilote (véanse los ejercicios que siguen).

<!--en:8d5fe393-->
### Profundidad estocástica

<!--en:4faa31ef-->
Mientras que el dropout (:numref:`sec_dropout`) pone a cero activaciones individuales al azar durante el entrenamiento, la *profundidad estocástica* :cite:`huang2016stochasticdepth` descarta ramas residuales enteras al azar. Con probabilidad $p$, se omite la rama residual de un bloque y la entrada pasa directamente a la salida. En la práctica, así se entrena un ensamble de subredes menos profundas. Las conexiones residuales permiten omitir ramas sin interrumpir la señal, porque esta siempre puede pasar por la conexión de identidad. Si un bloque calcula $\mathbf{x} + f(\mathbf{x})$, al aplicar profundidad estocástica obtenemos

<!--en:81025784-->
Al igual que en el dropout invertido, multiplicar por $1/(1-p)$ conserva la esperanza de la salida de la rama durante el entrenamiento. Así se evita un nuevo cambio de escala durante la evaluación. Las implementaciones modernas muestrean $b$ de forma independiente para cada ejemplo del minilote. Así lo hace la función `drop_path`, que definimos a continuación y guardamos en `d2l` para ConvNeXt. Creamos una subclase de `d2l.Residual` (:numref:`sec_resnet`) y aplicamos la máscara a la rama residual justo antes de sumar la salida del atajo. Si pasamos 1000 entradas aleatorias por el bloque en modo de entrenamiento con $p = 0.5$, aproximadamente la mitad de las salidas deberían coincidir exactamente con $\mathrm{ReLU}(\mathbf{x})$.

<!--en:245ba973-->
MXNet guarda el modo de entrenamiento en un indicador global. Al ejecutarse la red, `npx.dropout` lee ese indicador, incluso dentro de una red hibridada. En MXNet, `drop_path` aplica dropout con una sola realización aleatoria por ejemplo, por lo que no recibe ningún argumento `training`.

<!--en:e3bef312-->
En las arquitecturas profundas, la probabilidad de omitir una rama, $p$, suele aumentar linealmente desde 0 en el primer bloque hasta un máximo de entre 0.1 y 0.5 en el bloque más profundo. Cuando se aplica una máscara por ejemplo, se evalúa cada rama antes de poner a cero su salida para los ejemplos en los que se omite. Así se regulariza la red sin acelerar el entrenamiento. En la formulación original por minilote, se extrae un solo valor de $b$ por bloque y se ahorra cómputo al omitir por completo la evaluación de las ramas descartadas.

<!--en:51464ebd-->
### Promedio de pesos

<!--en:1f45044f-->
El método de la última fila de la :numref:`tab_recipe_2015_2022` mejora la generalización con un costo adicional casi nulo. Hacia el final del entrenamiento, el ruido de minilote hace que los parámetros oscilen en el fondo de una cuenca de baja pérdida. Al promediar los vectores de parámetros de las últimas iteraciones, obtenemos un vector más cercano al centro de la cuenca que el de cualquier checkpoint individual. El *promedio estocástico de pesos* (en inglés, stochastic weight averaging, SWA) :cite:`Izmailov.Podoprikhin.Garipov.ea.2018` da el mismo peso a los vectores de parámetros registrados en la fase final del entrenamiento. En cambio, las recetas modernas de visión suelen mantener una *media móvil exponencial* (en inglés, exponential moving average, EMA). Para ello usan la misma fórmula recurrente que la normalización por lotes emplea para actualizar sus estadísticas acumuladas (:numref:`sec_batch_norm`). Después de cada paso del optimizador, actualizamos una *copia auxiliar* (en inglés, shadow copy) $\bar{\theta}$ de los parámetros entrenables con los pesos más recientes $\theta$ y un factor de decaimiento $\rho$:

<!--en:707dbcc2-->
Los valores que tenían los parámetros hace $k$ pasos contribuyen con un peso de $(1-\rho)\rho^k$. Así, el horizonte efectivo del promedio es de unos $1/(1-\rho)$ pasos (100 pasos para $\rho = 0.99$). Durante la optimización seguimos actualizando $\theta$ como de costumbre y para la evaluación usamos $\bar{\theta}$. (La normalización por lotes guarda sus estadísticas acumuladas en búferes separados de los pesos entrenables. En uno de los ejercicios examinamos cómo combinar esas estadísticas con los pesos de la EMA). Para ver cómo influye la elección de $\rho$ en la atenuación del ruido y el retraso de la media, sigamos un único peso sintético que sube de 0 a 1 en 50 pasos y después oscila alrededor de 1 debido al ruido.

<!--en:18a8712b-->
Con $\rho = 0.9$ (un horizonte de unos 10 pasos), el peso de la copia auxiliar sigue la rampa con un retraso de unos 10 pasos y luego atenúa mucho el ruido. Con $\rho = 0.99$ (un horizonte de unos 100 pasos), la trayectoria es aún más suave, pero el retraso es tan grande que, después de 200 pasos, el valor todavía está aproximadamente un 20 % por debajo de 1. Este es el principal inconveniente de la EMA. Cuando $1/(1-\rho)$ es grande en comparación con la duración del entrenamiento, la copia auxiliar tarda en reflejar las mejoras de los pesos y su rendimiento es inferior al del checkpoint final. Por eso, los factores de decaimiento muy altos, como 0.999 o 0.9999, solo son adecuados para ejecuciones de entrenamiento largas.

<!--en:c75ec7c4-->
## Dos recetas para una misma red

<!--en:2887d925-->
Combinemos ahora estos ingredientes y comparemos las dos recetas en una misma arquitectura. Usamos la ResNet-18 de la :numref:`sec_resnet`, que reconstruimos a partir de `d2l.Residual` con la inicialización de He (:numref:`sec_numerical_stability`). Para el entrenamiento elegimos al azar un subconjunto de 10 000 imágenes de Fashion-MNIST y cambiamos su tamaño a $96 \times 96$. En cada ejecución usamos el mismo subconjunto para ambas recetas. Con menos ejemplos de entrenamiento, la regularización tiene mayor efecto y podemos repetir el experimento en poco tiempo. Ambas recetas calculan la tasa de aprendizaje de cada paso directamente a partir de `lr` y `num_steps`.

<!--en:fea68a3a-->
Los dos modelos comparten la arquitectura y la partición de entrenamiento, pero sus recetas de optimización y regularización son completamente distintas. La *receta A* sigue la práctica de 2015. Durante 30 épocas usa SGD con momentum de 0.9, decaimiento acoplado de pesos de $5 \times 10^{-4}$ y la pérdida de entropía cruzada habitual. La tasa de aprendizaje alcanza su máximo de 0.05 tras dos épocas de calentamiento lineal y se divide por 10 al llegar al 60 % y al 85 % del entrenamiento. (El breve calentamiento de dos épocas es un pequeño ajuste moderno para estabilizar el entrenamiento. :citet:`Goyal.Dollar.Girshick.ea.2017` introdujeron el calentamiento para SGD con minilotes grandes. Sin él, SGD con normalización por lotes y una tasa de aprendizaje de 0.05 divergió en la época 1 en aproximadamente un tercio de las ejecuciones). La *receta moderna compacta* usa AdamW con un decaimiento de pesos de 0.05 y una tasa de aprendizaje máxima de 0.002, con tres épocas de calentamiento seguidas de un decaimiento cosenoidal. Combina el suavizado de etiquetas ($\epsilon = 0.1$) con Mixup ($\alpha = 0.2$) y prolonga el entrenamiento a 45 épocas porque la regularización moderna requiere más tiempo. Para limitar el tiempo de ejecución, probamos solo parte de los ingredientes y prescindimos de RandAugment, CutMix, la profundidad estocástica y la EMA.

<!--en:f5fb9f2a-->
La diferencia de un factor de 100 entre los dos valores de decaimiento de pesos (0.05 frente a $5 \times 10^{-4}$) puede llevar a engaño. La contracción por paso, expresada como fracción de cada peso, es el producto de la tasa de aprendizaje por el decaimiento de pesos. Con la tasa máxima, esa fracción vale $0.002 \times 0.05 = 10^{-4}$ para AdamW y $0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ para SGD. El momentum puede multiplicar hasta por diez el efecto en SGD, de modo que su decaimiento efectivo resulta mayor. Por último, ambas recetas calculan la pérdida de validación con la entropía cruzada habitual sobre imágenes de validación sin mezclar. El suavizado de etiquetas y Mixup solo modifican la función objetivo del entrenamiento.

<!--en:78e3dda8-->
Primero entrenamos el modelo con la receta A durante 30 épocas y lo evaluamos en las 10 000 imágenes de la partición de validación.

<!--en:325c0fac-->
A continuación aplicamos la receta moderna compacta durante 45 épocas, con la misma arquitectura y el mismo subconjunto de entrenamiento.

<!--en:8a5de035-->
La :numref:`tab_recipe_results` muestra el intervalo de exactitud de validación observado al repetir el experimento. En cada repetición elegimos al azar un nuevo subconjunto de 10 000 imágenes, una nueva inicialización y un nuevo orden de los minilotes.

<!--en:8c39c630-->
:Exactitud de validación de la misma ResNet-18 con ambas recetas. El intervalo recoge los resultados de varias ejecuciones con 10 000 imágenes de entrenamiento de Fashion-MNIST de $96 \times 96$.

<!--en:156e6023-->
| Receta | Épocas | Exactitud de validación |

<!--en:ce822964-->
| A (2015): SGD, calentamiento y decaimiento escalonado | 30 | 89-90.5 % |

<!--en:55920dc8-->
| Moderna compacta: AdamW, decaimiento cosenoidal, suavizado de etiquetas y Mixup | 45 | 90.5-91 % |

<!--en:3710cf17-->
En cada par de ejecuciones con el mismo subconjunto de 10 000 imágenes, `ModernRecipe` supera a `ClassicRecipe` por entre 0.5 y 1.5 puntos porcentuales, incluso sin RandAugment, CutMix, la profundidad estocástica ni la EMA. De esta comparación se desprenden tres lecciones prácticas:

<!--en:f3391242-->
1. **Comparación de recetas completas frente a estudios de ablación:** Cambiamos a la vez el optimizador, la programación de la tasa de aprendizaje, la pérdida, el aumento de datos y el número de épocas. Por eso, solo un estudio de ablación que cambie un ingrediente a la vez (ejercicio :exref:`ex_training-recipes-ablation`) permite determinar cuál contribuyó más a la mejora. Las tasas de aprendizaje óptimas difieren en un factor de $25\times$ entre AdamW ($0.002$) y SGD ($0.05$), por lo que cada cambio de optimizador exige volver a ajustar la tasa de aprendizaje.

<!--en:6ca54307-->
2. **Nunca compare directamente las pérdidas de entrenamiento de distintas recetas:** Con `ClassicRecipe`, la pérdida de entrenamiento cae rápidamente hacia cero. A medida que los logits reflejan un exceso de confianza, la pérdida de validación vuelve a subir hasta situarse entre 0.4 y 0.5. Con `ModernRecipe`, la pérdida de validación baja de 0.4, mientras que la pérdida de entrenamiento se mantiene *por encima* de la de validación porque Mixup y el suavizado de etiquetas hacen que la función objetivo del entrenamiento se evalúe con ejemplos mezclados y valores objetivo suavizados.

<!--en:fc4d6290-->
3. **Interpretación de las tablas de clasificación publicadas:** Cambiar solo la receta de entrenamiento puede variar en $>4$ puntos la exactitud en ImageNet de una misma ResNet-50 :cite:`wightman2021resnet`. Por eso, atribuir a la arquitectura una mejora de 1 punto respecto al resultado de un modelo de referencia tomado de un artículo anterior confunde el efecto de la receta con el de la arquitectura. Incluso con recetas idénticas, influyen el ruido del conjunto de prueba y la ambigüedad de las imágenes de ImageNet que contienen varios objetos :cite:`Recht.Roelofs.Schmidt.ea.2019,beyer2020imagenetreal`. Por ello, transferir la red troncal (en inglés, backbone) a tareas de detección o segmentación suele revelar mejor su calidad que las diferencias de menos de un punto en la exactitud top-1 de ImageNet.

<!--en:30ac03ff-->
## Resumen

<!--en:9f75b629-->
Entre 2015 y los primeros años de la década de 2020, las recetas de entrenamiento para redes convolucionales cambiaron en todos sus aspectos. Incorporaron optimizadores adaptativos con decaimiento desacoplado de pesos (AdamW, LAMB), programación cosenoidal de la tasa de aprendizaje con calentamiento, RandAugment, Mixup y CutMix, suavizado de etiquetas, profundidad estocástica, entrenamientos más largos y una media móvil exponencial (EMA) de los pesos. Una de estas recetas combinó LAMB, una programación cosenoidal de la tasa de aprendizaje, RandAugment con Mixup y CutMix y profundidad estocástica durante 600 épocas, sin promedio de pesos. Con ella, la exactitud de una ResNet-50 sin modificar pasó del 76.1 % al 80.4 % en ImageNet. Cada ingrediente requiere pocas líneas de código. Una receta compacta que combina algunos de ellos mejora de forma sistemática la exactitud de ResNet-18 en `FashionMNIST10k`. En la :numref:`sec_convnext` mantendremos fija la receta moderna y modificaremos paso a paso la arquitectura de ResNet.

<!--en:2294243a-->
## Ejercicios

<!--en:73308c8d-->
1. **Entropía cruzada binaria y Mixup.** :citet:`wightman2021resnet` entrenan clasificadores de ImageNet con entropía cruzada binaria. Tratan cada una de las $K$ clases como una tarea independiente de clasificación binaria con una salida sigmoide, en lugar de usar entropía cruzada con una función softmax para las $K$ clases. Explique por qué las salidas sigmoides independientes se combinan de forma natural con Mixup y CutMix cuando una imagen mezclada contiene a la vez objetos de dos clases distintas.

<!--en:266b1851-->
1. [code] **CutMix.** CutMix :cite:`yun2019cutmix` muestrea $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ y pega un parche rectangular aleatorio de otra imagen que se elige al barajar el minilote. La fracción del área que se pretende cubrir es $1 - \lambda$. Implemente `cutmix` como una variante que pueda sustituir directamente a `mixup`. Mezcle las etiquetas one-hot según la fracción *exacta* de píxeles de la imagen original que se conservan tras recortar el rectángulo en los bordes de la imagen. Entrene `ModernRecipe` en `FashionMNIST10k` dos veces. En la primera ejecución, use CutMix en lugar de Mixup. En la segunda, elija al azar entre Mixup y CutMix en cada minilote. Compare la exactitud de validación con los resultados de la :numref:`tab_recipe_results`.

<!--en:7be79003-->
1. [code] **Horizonte del promedio de pesos (EMA).** Integre la clase `EMA` en `ModernRecipe`. Actualice los pesos de la copia auxiliar después de cada paso del optimizador y evalúe la exactitud de validación con los parámetros de esa copia. Haga un barrido de los valores del factor de decaimiento $\rho \in \{0.9, 0.99, 0.999\}$ en la :eqref:`eq_ema`. Relacione el valor de $\rho$ que dé la mayor exactitud con el horizonte efectivo $1/(1-\rho)$ y con el número total de pasos ($45 \times 79 = 3{,}555$). Explique cómo se deben tratar las estadísticas acumuladas de la normalización por lotes al evaluar los pesos de la EMA.

<!--en:26db2a61-->
1. [code] **Estudio de ablación de la receta, un ingrediente a la vez.** ● En la :numref:`tab_recipe_results`, `ModernRecipe` supera a `ClassicRecipe` por un margen de entre 0.5 y 1.5 puntos porcentuales cuando cambian los cinco ingredientes a la vez.
    1. Ejecute `ClassicRecipe` y `ModernRecipe` cinco veces cada una en `FashionMNIST10k` para estimar la desviación estándar de la exactitud de validación entre ejecuciones.
    1. Parta de `ModernRecipe` y, en cada prueba, restablezca un solo ingrediente de `ClassicRecipe`. Haga estos cambios por separado: (i) elimine Mixup, (ii) elimine el suavizado de etiquetas, (iii) sustituya el calentamiento seguido de decaimiento cosenoidal por `step_decay`, (iv) sustituya AdamW por SGD con momentum y reajuste la tasa de aprendizaje máxima a $0.05$, y (v) acorte el entrenamiento de 45 a 30 épocas. ¿Qué cambios individuales producen un efecto mayor que la variación debida al ruido entre ejecuciones?
    1. Complete la tabla de $2 \times 2$ que cruza los dos factores, optimizador (SGD frente a AdamW) $\times$ programación de la tasa de aprendizaje (`step_decay` frente a `cosine_warmup`), con Mixup y el suavizado de etiquetas activados. ¿Hay interacción entre el optimizador y la programación de la tasa de aprendizaje?
   :exlabel:`ex_training-recipes-ablation`

<!--en:b10df53f-->
1. [code] **Profundidad estocástica en la receta.** ● En la receta moderna compacta omitimos la profundidad estocástica. Incorpórela a `ResNet18`:
    1. Amplíe `StochasticResidual` para que admita bloques de submuestreo con stride 2 y atajos de $1 \times 1$. Construya `ResNet18` de modo que la probabilidad de omitir la rama residual aumente linealmente desde $0$ en el bloque 1 hasta $p_{\max}$ en el bloque 8. ¿Cuál es el número esperado de ramas residuales activas por pasada hacia adelante en función de $p_{\max}$?
    1. Haga un barrido de valores de $p_{\max} \in \{0.1, 0.2, 0.5\}$ con `ModernRecipe` en `FashionMNIST10k` y compare los resultados con los de $p_{\max} = 0$. ¿Por qué los valores altos de $p_{\max}$ benefician menos a una red poco profunda de 8 bloques que a una de 50 o 100 bloques?
    1. Implemente la variante por minilote de :citet:`huang2016stochasticdepth`, que muestrea una sola variable de Bernoulli $b$ por bloque y omite por completo el cálculo de la rama residual cuando $b = 0$. Para $p_{\max} = 0.5$, compare la fracción teórica de ramas omitidas con la reducción observada en el tiempo transcurrido durante el entrenamiento.

<!--en:1bf530dd-->
[Discusiones](https://d2l.discourse.group/t/36761)

<!--en:8e1d1a79-->
Recetas modernas de entrenamiento para redes convolucionales<br>**AdamW · calentamiento y decaimiento cosenoidal · suavizado de etiquetas · Mixup y CutMix · profundidad estocástica · media móvil exponencial de los pesos (EMA)**

<!--en:967ae85e-->
::: {.slide title="Por qué las mejoras atribuidas a la arquitectura suelen deberse a la receta"}

<!--en:41a9af55-->
[Motivación y factores de confusión en los benchmarks]{.kicker}

<!--en:38eafcaf-->
- **ResNet-50 Strikes Back (Wightman et al., 2021):** Con la nueva receta de entrenamiento, la exactitud en ImageNet de una ResNet-50 de 2015 *sin modificar* pasa del **$76.1\%$ al $80.4\%$** (+4.3 puntos). La receta combina LAMB, una pérdida de entropía cruzada binaria (BCE) y RandAugment, Mixup y CutMix durante 600 épocas.

<!--en:ea9cc06f-->
- **Regla científica:** Comparar siempre las arquitecturas con la misma receta de entrenamiento. Una ventaja de 1-2 puntos frente a un modelo de referencia que no se ha vuelto a entrenar confunde el efecto de la receta con el de la arquitectura.

<!--en:47d63efd-->
::: {.slide title="Evolución de las recetas de entrenamiento en visión (2015 frente a 2022)"}

<!--en:12640fed-->
[Ingredientes de la receta moderna]{.kicker}

<!--en:620a13b1-->
- **Datos y pasada hacia adelante:** RandAugment + Mixup + CutMix + profundidad estocástica (`drop_path`)

<!--en:c48ef72c-->
- **Función objetivo y optimizador:** Suavizado de etiquetas ($\epsilon = 0.1$) + AdamW o LAMB (decaimiento desacoplado de pesos) + calentamiento lineal seguido de un decaimiento cosenoidal de medio período durante un total de 300-600 épocas

<!--en:eff40975-->
- **Checkpoint:** A menudo se usa la copia auxiliar $\bar{\boldsymbol{\theta}}_T$, que contiene la media móvil exponencial (EMA) de los pesos. La ejecución en la que ResNet-50 alcanzó el $80.4\%$ prescindió de la EMA.

<!--en:b09bebf5-->
::: {.slide title="Decaimiento desacoplado de pesos en AdamW frente al decaimiento acoplado de pesos en SGD"}

<!--en:9d99e476-->
[Funcionamiento del optimizador]{.kicker}

<!--en:cf6dabdc-->
- **Por qué falla la regularización L2 en Adam:** Al dividir $\lambda \boldsymbol{\theta}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$, los pesos con gradientes grandes se reducen *menos*.

<!--en:e1d8c97f-->
- **Comparación entre optimizadores:** Comparar la reducción de cada peso como fracción de su valor en un paso a la tasa de aprendizaje máxima, $\eta_0 \lambda$ ($0.002 \times 0.05 = 10^{-4}$ en AdamW).

<!--en:ae58226a-->
::: {.slide title="Suavizado de etiquetas y límites de los márgenes óptimos entre logits"}

<!--en:f2895473-->
[Regularización de la pérdida]{.kicker}

<!--en:4066a510-->
Con la entropía cruzada habitual y valores objetivo one-hot ($-\log p_y$), acercar la pérdida a cero exige que el logit de la clase correcta crezca sin límite respecto a los demás ($z_y \to +\infty$ si estos se mantienen fijos). Así se obtienen predicciones mal calibradas y con un exceso de confianza.

<!--en:0c324d55-->
- **Distribución objetivo suavizada:** El *suavizado de etiquetas* (Szegedy et al., 2016) asigna una probabilidad de $1 - \epsilon$ a la clase correcta $y$ y reparte $\epsilon$ por igual entre las $K$ clases ($\epsilon / K$ para cada una).
  $$l_\epsilon(\mathbf{p}, y) = -(1 - \epsilon)\log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k$$

<!--en:c63fe72c-->
- **Margen óptimo finito entre logits:** La pérdida alcanza su mínimo cuando $p_y^* = 1 - \epsilon + \epsilon/K$ y $p_k^* = \epsilon/K$ ($k \neq y$). El margen entre logits vale entonces exactamente $z_y^* - z_k^* = \log\bigl(1 + \frac{K(1-\epsilon)}{\epsilon}\bigr)$ (p. ej., $\approx 3.33$ para $K=3, \epsilon=0.1$).

<!--en:20733a37-->
- **Penalización del exceso de confianza:** Para los logits $(10, 0, 0)$, el suavizado con $\epsilon=0.1$ eleva la pérdida de $0.0001$ a $0.67$ y favorece una menor separación entre los logits.

<!--en:a4e33015-->
::: {.slide title="Decaimiento escalonado frente a decaimiento cosenoidal con calentamiento lineal"}

<!--en:3f8bdcbc-->
[Programación de la tasa de aprendizaje]{.kicker}

<!--en:f56fcb4e-->
La gráfica compara dos programaciones de la tasa de aprendizaje, una escalonada de 30 épocas y otra de 45 épocas con calentamiento y decaimiento cosenoidal. Así se aprecia por qué las recetas modernas abandonaron las caídas bruscas de la tasa de aprendizaje.

<!--en:cda8041a-->
- **Calentamiento ($0 \le t < t_{\textrm{w}}$):** La tasa de aprendizaje aumenta linealmente según $\eta_t = \eta_0 \cdot (t / t_{\textrm{w}})$. Las estadísticas acumuladas de BatchNorm y las estimaciones del segundo momento $\hat{\mathbf{v}}_t$ de AdamW tienen así tiempo de estabilizarse antes de que la tasa alcance su valor máximo.

<!--en:c2642ee2-->
- **Decaimiento cosenoidal de medio período ($t_{\textrm{w}} \le t \le T$):**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi(t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)$$
  La tasa de aprendizaje disminuye suavemente hasta llegar a $0$ en el paso $T$, sin necesidad de elegir en qué épocas reducirla.

<!--en:dc7cd99a-->
::: {.slide title="Mixup y CutMix: mezcla de ejemplos y etiquetas"}

<!--en:3593950d-->
[Aumento de datos]{.kicker}

<!--en:f5eb25af-->
- **Combinaciones convexas ($\lambda \sim \mathrm{Beta}(\alpha, \alpha)$):** Mixup mezcla imágenes completas. CutMix pega un parche rectangular que ocupa una fracción $1-\lambda$ de la imagen y mezcla las etiquetas en proporción al área.

<!--en:f8066232-->
::: {.slide title="Visualización de Mixup y comparación con CutMix"}

<!--en:71b43dec-->
[Geometría del aumento de datos]{.kicker}

<!--en:e1585c10-->
Durante el entrenamiento, con $\alpha = 0.2$ los valores de $\lambda$ se concentran cerca de $0$ y de $1$. La figura muestra la mezcla con $\alpha = 2.0$ ($\lambda \approx 0.5$) para que se distingan las prendas superpuestas:

<!--en:61e293f8-->
- **Fronteras de decisión lineales:** Mixup favorece que las predicciones de la red varíen linealmente entre clases y desincentiva las oscilaciones bruscas fuera de la variedad de los datos de entrenamiento.

<!--en:5bb91583-->
- **CutMix (Yun et al., 2019):** Como la mezcla alfa de imágenes completas produce dobles exposiciones de aspecto fantasmal, CutMix toma un parche rectangular que ocupa una fracción $1 - \lambda$ de la imagen $\mathbf{x}_j$ y lo pega sobre $\mathbf{x}_i$. Mezcla las etiquetas en proporción al área exacta del parche y conserva las estadísticas locales de los píxeles.

<!--en:67a18c6f-->
::: {.slide title="Profundidad estocástica: omisión de ramas residuales completas"}

<!--en:f8bf7148-->
[Regularización estructural]{.kicker}

<!--en:a5b18102-->
- **Ensamble implícito de redes de distinta profundidad:** Para cada ejemplo se omiten ramas residuales completas con una probabilidad que aumenta linealmente con la profundidad según $p_\ell = (\ell/L)p_{\max}$.

<!--en:5cbb04ea-->
- **Conservación de la esperanza:** Al multiplicar por $1/(1-p_\ell)$ se mantiene la igualdad $\mathbb{E}[\mathbf{x}_{\ell+1}] = \mathbf{x}_\ell + f(\mathbf{x}_\ell)$. Por eso, en la evaluación se usa $b \equiv 1$ sin el factor de escala.

<!--en:b313c488-->
::: {.slide title="Implementación y verificación de `drop_path`"}

<!--en:122bdc92-->
[Código de la profundidad estocástica]{.kicker}

<!--en:0e46f917-->
::: {.slide title="Implementación y verificación de `drop_path` (cont.)"}

<!--en:122bdc92-2-->
[Código de la profundidad estocástica]{.kicker}

<!--en:596e3671-->
Se muestrea una máscara de Bernoulli por ejemplo (`shape = (B, 1, 1, 1)`) y se pasan 1000 entradas por `StochasticResidual(p=0.5)`. En aproximadamente la mitad de los ejemplos se omite la rama y la salida coincide exactamente con $\textrm{ReLU}(\mathbf{X})$:

<!--en:5de347cc-->
::: {.slide title="Media móvil exponencial (EMA) de los pesos del modelo"}

<!--en:9570a38b-->
[Promedio de los parámetros de iteraciones sucesivas]{.kicker}

<!--en:5bd29606-->
Cerca de la convergencia, el ruido de minilote hace que los parámetros del modelo $\boldsymbol{\theta}_t$ oscilen entre las paredes de un valle de pérdida de fondo plano cuando se usa SGD o AdamW. La copia auxiliar no entrenable $\bar{\boldsymbol{\theta}}_t$ atenúa esa oscilación al promediar los valores de los parámetros de iteraciones sucesivas:

<!--en:b95c5816-->
- **Actualización de la EMA tras cada paso del optimizador:**
  $$\bar{\boldsymbol{\theta}}_t \leftarrow \rho\,\bar{\boldsymbol{\theta}}_{t-1} + (1 - \rho)\,\boldsymbol{\theta}_t$$

<!--en:d2c9e65f-->
- **Horizonte efectivo de memoria $1/(1-\rho)$:** El vector de parámetros $\boldsymbol{\theta}_{t-k}$ tiene un peso de $(1-\rho)\rho^k$ en la media.

<!--en:c8a46f64-->
- **Riesgo de un horizonte largo respecto a la duración del entrenamiento:** Con $\rho = 0.99$ (horizonte de $100$ pasos), la copia auxiliar aún está un $20\%$ por debajo del valor final de la rampa de 50 pasos en el paso 200. Elegir siempre $1/(1-\rho) \ll T$ (p. ej., usar $\rho = 0.9999$ solo en ejecuciones de $>50{,}000$ pasos).

<!--en:9b9ffadb-->
::: {.slide title="Experimento controlado con dos recetas para una misma ResNet-18"}

<!--en:b2dd487e-->
[Comparación directa]{.kicker}

<!--en:5ff67b96-->
- **La misma ResNet-18 de 11.2 millones de parámetros en `FashionMNIST10k`:** Se compara `ClassicRecipe` (30 épocas, SGD con $\eta_0=0.05$, decaimiento escalonado, entropía cruzada con etiquetas one-hot) con `ModernRecipe` (45 épocas, AdamW con $\eta_0=0.002$, calentamiento y decaimiento cosenoidal, Mixup con $0.2$ y suavizado de etiquetas con $0.1$).

<!--en:a31b360e-->
- **Resultado:** En cada par de ejecuciones, `ModernRecipe` mejora la exactitud de validación **entre +0.5 y +1.5 puntos porcentuales** ($90.5\text{--}91.0\%$ frente a $89.0\text{--}90.5\%$).

<!--en:c4ffaa83-->
::: {.slide title="Implementación del paso de entrenamiento en la receta clásica y en la moderna" except="tensorflow"}

<!--en:bf90e49c-->
[Implementación de las recetas]{.kicker}

<!--en:1d35e97e-->
`ClassicRecipe` y `ModernRecipe` comparten `ResNet18` y solo difieren en dos métodos:

<!--en:34f62700-->
::: {.slide title="Implementación de las recetas: programación de la tasa de aprendizaje y decaimiento acoplado de pesos" only="tensorflow"}

<!--en:bf90e49c-2-->
[Implementación de las recetas]{.kicker}

<!--en:1d35e97e-2-->
`ClassicRecipe` y `ModernRecipe` comparten `ResNet18` y solo difieren en dos métodos:

<!--en:399c317b-->
::: {.slide title="Implementación del paso de entrenamiento en la receta clásica y en la moderna" only="tensorflow"}

<!--en:9d4a1416-->
::: {.slide title="Trayectoria de referencia: 30 épocas con la receta clásica A"}

<!--en:187bcb15-->
[Curva de entrenamiento con la receta clásica]{.kicker}

<!--en:6636b2c2-->
Con `ClassicRecipe` (30 épocas, entropía cruzada sin suavizado ni Mixup), la pérdida de entrenamiento cae rápidamente hacia cero. A medida que los logits reflejan un exceso de confianza, la pérdida de validación vuelve a subir hasta $0.4\text{--}0.5$:

<!--en:7fc5bb6f-->
::: {.slide title="Error de diagnóstico: comparar directamente las pérdidas de entrenamiento de distintas recetas"}

<!--en:7d41d3bb-->
[Interpretación de las curvas de cada receta]{.kicker}

<!--en:596a47ef-->
Las curvas de entrenamiento y validación de `ModernRecipe` ilustran un error frecuente al interpretar las pérdidas:

<!--en:cf9543d0-->
- **Por qué `train_loss > val_loss` con `ModernRecipe`:** La pérdida `train_loss` se calcula con imágenes mezcladas mediante Mixup y valores objetivo suavizados. Su mínimo teórico está muy por encima de $0$. En cambio, `val_loss` se calcula con la entropía cruzada habitual sobre las imágenes de validación originales, sin mezclar.

<!--en:26cbd97e-->
- **Mejor calibración:** Con `ClassicRecipe`, la pérdida de entrenamiento llega a $\approx 0$ y el exceso de confianza en las predicciones hace que la pérdida de validación vuelva a subir hasta $0.4\text{--}0.5$. Con `ModernRecipe`, la pérdida de validación se mantiene por debajo de $0.4$.

<!--en:7dbd1c20-->
::: {.slide title="Interpretación de las tablas de clasificación: estudios de ablación y cambio de distribución"}

<!--en:ca3f2751-->
[Metodología de los benchmarks]{.kicker}

<!--en:4178ac9b-->
- **1. Reajustar siempre la tasa de aprendizaje al cambiar de optimizador:** Las tasas óptimas de AdamW ($\eta_0 = 0.002$) y SGD ($\eta_0 = 0.05$) difieren en un factor de $25\times$.

<!--en:6dcbe7d2-->
- **2. Cambio de distribución en ImageNet-V2 (Recht et al., 2019):** La exactitud de todos los modelos registra una caída absoluta del $11\text{--}14\%$. Las exactitudes en ImageNet y en ImageNet-V2 guardan una relación lineal y se conserva el orden relativo de los modelos.

<!--en:d3cba3a4-->
- **3. Transferencia a otras tareas:** Cuando el error top-1 en ImageNet se acerque al mínimo que impone la ambigüedad entre etiquetas, evaluar las redes troncales en tareas de detección y segmentación en COCO.

<!--en:c5697f19-->
::: {.slide title="Repaso de conceptos: logits con suavizado de etiquetas, media móvil exponencial (EMA) y decaimiento de pesos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:e2a1fdec-->
Tres cálculos para comprobar la comprensión de las recetas modernas de entrenamiento:

<!--en:e442ab94-->
1. **Margen óptimo entre logits con suavizado de etiquetas:** Con $K = 10$ clases y $\epsilon = 0.1$, ¿qué probabilidad $p_y^*$ asigna el suavizado de etiquetas a la clase correcta y qué probabilidad $p_k^*$ asigna a cada una de las 9 clases incorrectas? ¿Cuánto vale la diferencia óptima entre logits $z_y^* - z_k^* = \log(p_y^* / p_k^*)$?

<!--en:ffe9ea88-->
2. **Horizonte de la EMA frente al número de épocas:** En el entrenamiento de 45 épocas con `FashionMNIST10k` ($79$ pasos por época, $T = 3{,}555$ pasos en total), ¿a cuántas épocas equivale la ventana efectiva de una EMA con $\rho = 0.999$? ¿Por qué puede disminuir la exactitud de validación al final del entrenamiento?

<!--en:d6f3adc5-->
3. **Desajuste entre la EMA y BatchNorm:** Cuando se usan los pesos $\bar{\boldsymbol{\theta}}$ de la copia auxiliar de la EMA para evaluar el modelo, ¿por qué pueden quedar ligeramente desajustadas las estadísticas acumuladas de BatchNorm $(\hat{\mu}, \hat{\sigma}^2)$? ¿Cómo se corrige ese desajuste?

<!--en:557b98b6-->
**Respuestas:**

<!--en:fa7dfd6c-->
1. La probabilidad de la clase correcta es $p_y^* = 1 - 0.1 + 0.1/10 = 0.91$ y la de cada una de las otras 9 clases es $p_k^* = 0.1/10 = 0.01$. El margen óptimo entre logits es $\log(0.91 / 0.01) = \log(91) \approx \mathbf{4.51}$ (frente a $\infty$ sin suavizado).

<!--en:7e314645-->
2. La ventana efectiva abarca $1/(1 - 0.999) = 1{,}000$ pasos $\approx \mathbf{12.7\text{ epochs}}$ (algo más de una cuarta parte de las 45 épocas). Por eso, los pesos de las primeras épocas, cuando el modelo aún estaba poco entrenado, todavía influyen en la media final.

<!--en:3b92e61b-->
3. BatchNorm acumuló `moving_mean` y `moving_var` a partir de los pesos que actualizaba el optimizador, $\boldsymbol{\theta}_t$, con $\rho_{\text{BN}} = 0.9$ (ventana de 10 pasos). Al evaluar se usan otros pesos, los suavizados $\bar{\boldsymbol{\theta}}_t$. Se pueden mantener copias auxiliares de los búferes de BatchNorm con la EMA o hacer una pasada hacia adelante por los lotes de entrenamiento con $\bar{\boldsymbol{\theta}}$ fijo para recalcular las estadísticas de BatchNorm.

<!--en:489f0ab3-->
::: {.slide title="Resumen: puntos clave sobre las recetas modernas de entrenamiento"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:08d2d255-->
| Ingrediente | Formulación matemática | Función práctica y criterio de ajuste |

<!--en:39bd2fd3-->
| **AdamW** | $\boldsymbol{\theta}_{t+1} = (1 - \eta_t \lambda)\boldsymbol{\theta}_t - \eta_t \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$ | Desacopla la contracción de los pesos por paso, $\eta_t \lambda$, de la normalización adaptativa del gradiente. La tasa de aprendizaje base es $\sim 25\times$ menor que la de SGD |

<!--en:d9fa35ad-->
| **Calentamiento y decaimiento cosenoidal** | Aumento lineal $0 \to \eta_0$ durante $t_{\textrm{w}}$ pasos, seguido de $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Evita la divergencia inicial con BatchNorm o Adam y elimina la necesidad de elegir en qué pasos reducir la tasa de aprendizaje |

<!--en:8b1ff5e7-->
| **Suavizado de etiquetas** | $l_\epsilon = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_k \log p_k$ | Limita el margen óptimo entre logits a $\log(1 + K(1-\epsilon)/\epsilon)$ y mejora la calibración |

<!--en:82cac13a-->
| **Mixup / CutMix** | Mixup mezcla las imágenes según $\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1-\lambda)\mathbf{x}_j$. CutMix sustituye un parche. Ambos mezclan las etiquetas según $\tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1-\lambda)\mathbf{y}_j$ | Regularizan las trayectorias entre clases y requieren entrenamientos más largos (300-600 épocas en ImageNet) |

<!--en:6fb2a641-->
| **Profundidad estocástica** | $\mathbf{x} + \frac{b}{1-p}f(\mathbf{x})$, donde se muestrea $b \sim \mathrm{Bernoulli}(1-p)$ para cada ejemplo | Omite ramas residuales completas durante el entrenamiento. La probabilidad $p_\ell$ aumenta linealmente de $0$ a $p_{\max}$ con la profundidad |

<!--en:23b98033-->
| **EMA de los pesos** | $\bar{\boldsymbol{\theta}}_t \leftarrow \rho \bar{\boldsymbol{\theta}}_{t-1} + (1-\rho)\boldsymbol{\theta}_t$ | Atenúa las oscilaciones al final del entrenamiento sin aumentar el costo de inferencia. Elegir el horizonte de modo que $1/(1-\rho) \ll T$ |
