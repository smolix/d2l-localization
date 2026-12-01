<!--en:dd7e5485-->
# Espacios de diseño de redes convolucionales

<!--en:85727b90-->
Diseñamos a mano la mayoría de las redes que construimos en este capítulo. En cada etapa fijamos unos pocos hiperparámetros estructurales que determinan cuántos bloques apilar, cuántos canales de salida tendrá la etapa y qué topología de bloque usar. ¿De dónde salen esas cifras? ¿Hay principios generales que las rijan? Los modelos que ya vimos ofrecen sorprendentemente pocas pistas. ResNet-18 usa $(2, 2, 2, 2)$ bloques por etapa, ResNet-50 usa $(3, 4, 6, 3)$ y ConvNeXt-T usa $(3, 3, 9, 3)$, una configuración tomada de Swin que se validó una sola vez. Para complicar las cosas, estos parámetros dependen estrechamente unos de otros. Con un presupuesto de cómputo fijo, aumentar la profundidad de una etapa obliga a reducir su anchura, mientras que las convoluciones agrupadas liberan recursos para usar más canales. Una búsqueda exhaustiva es inviable. Con cuatro números por etapa y cuatro etapas, incluso con solo dos opciones por número se obtienen $2^{16} = 65{,}536$ redes distintas, cada una con su propia ejecución de entrenamiento. Y aunque encontráramos por fuerza bruta la mejor red, una sola estimación puntual no revelaría *qué* decisiones de diseño influyeron en el resultado ni cómo adaptarlas a otro presupuesto de cómputo o a otro tipo de bloque.

<!--en:b7db15b5-->
La *búsqueda de arquitecturas neuronales* (en inglés, neural architecture search, NAS) :cite:`zoph2016neural,liu2018darts` dio origen a EfficientNet (:numref:`sec_efficient_cnns`) y automatiza la selección de un modelo. Sin embargo, al igual que el diseño manual, solo proporciona una solución puntual, sin ofrecer reglas científicas reutilizables. :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` adoptaron un enfoque muy distinto. Compararon *espacios de diseño* completos, es decir, poblaciones de redes que se generan a partir de una plantilla común y unas pocas restricciones. Tomaron muestras de redes de cada espacio, las entrenaron brevemente y comprobaron si la restricción propuesta mejoraba la *distribución del error* de toda la población. Así dedujeron reglas de diseño sencillas y generalizables que definen la familia *RegNet*. A continuación implementamos su plantilla AnyNet y examinamos los resultados que obtuvieron con poblaciones de redes en ImageNet (500 modelos por espacio). Ponemos a prueba la regla de mayor efecto en dos poblaciones pequeñas de redes en Fashion-MNIST y entrenamos una RegNet compacta para compararla directamente con ResNet-18.

<!--en:651c2162-->
## El espacio de diseño de AnyNet

<!--en:674b68e4-->
A lo largo del capítulo vimos cómo las redes convolucionales modernas convergieron en la plantilla de tres partes que presentamos en la :numref:`sec_googlenet`. La *etapa inicial* (en inglés, stem) procesa los píxeles originales con una o unas pocas convoluciones y suele reducir la resolución de inmediato. El *cuerpo* concentra la mayor parte del cómputo en una secuencia de *etapas*. Cada etapa repite un mismo *bloque* a resolución fija. Al pasar de una etapa a la siguiente, las dimensiones espaciales se reducen a la mitad y aumenta el número de canales. El *cabezal* (en inglés, head) transforma el tensor final de características en logits de clase mediante global average pooling y una capa lineal. Las cuatro etapas de ResNet producen características a resoluciones de $1/4$, $1/8$, $1/16$ y $1/32$ de la resolución de entrada. Esta pirámide multiescala se mantuvo hasta ConvNeXt, en gran medida porque los detectores de objetos y los cabezales de segmentación que reciben estas características aprovechan las cuatro escalas a la vez (:numref:`sec_multiscale-object-detection`).

<!--en:15d398df-->
### Parámetros de las etapas de las redes diseñadas a mano

<!--en:2705380d-->
La :numref:`tab_hand_designed_stages` compara cuatro arquitecturas de referencia de este capítulo. En todas las filas, el número de canales se duplica de una etapa a la siguiente, mientras que la profundidad de las etapas no sigue ninguna regla evidente.

<!--en:de7f42b3-->
:Profundidades y anchuras de las etapas de cuatro redes diseñadas a mano (versiones para ImageNet).

<!--en:f6b660ee-->
| Red | Bloques por etapa | Canales de salida por etapa | Bloque |

<!--en:b851f020-->
| ResNet-18 (:numref:`sec_resnet`) | 2, 2, 2, 2 | 64, 128, 256, 512 | dos convoluciones de $3 \times 3$ |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | cuello de botella con convoluciones de $1 \times 1$, $3 \times 3$ y $1 \times 1$ |

<!--en:2c183258-->
| ResNeXt-50 (:numref:`subsec_resnext`) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | cuello de botella con 32 grupos |

<!--en:d4ff45dc-->
| ConvNeXt-T (:numref:`sec_convnext`) | 3, 3, 9, 3 | 96, 192, 384, 768 | convolución por canal de $7 \times 7$, cuello de botella invertido |

<!--en:147fcec6-->
El espacio de diseño *AnyNet* de :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` fija esta estructura general y deja libres los hiperparámetros de cada etapa (:numref:`fig_anynet_full`). La etapa inicial contiene una sola convolución de $3 \times 3$ con stride 2 y $c_0 = 32$ canales de salida, seguida de normalización por lotes (en inglés, batch normalization) y ReLU. Recibe imágenes RGB en ImageNet e imágenes de un solo canal en escala de grises en Fashion-MNIST. El cuerpo consta de cuatro etapas. La etapa $i$ apila $d_i$ bloques ResNeXt (:numref:`fig_resnext_block`). Una convolución de $1 \times 1$ proyecta los canales de entrada a una anchura interna que se obtiene al dividir la anchura de salida $c_i$ por el factor de compresión, es decir, a $c_i / b_i$ canales. Una convolución agrupada de $3 \times 3$ procesa grupos de $g_i$ canales y una segunda convolución de $1 \times 1$ produce los $c_i$ canales de salida. Cada convolución va seguida de normalización por lotes y el bloque cuenta con una conexión de atajo residual. En la notación del artículo, $b_i$ es el *factor de compresión del cuello de botella* (en inglés, bottleneck ratio). Por tanto, la anchura del cuello de botella que en la :numref:`subsec_resnext` denotamos por $b$ es aquí $c_i / b_i$. El primer bloque de cada etapa reduce la resolución espacial a la mitad con stride 2 y aplica una convolución de $1 \times 1$ con stride 2 como proyección en la conexión de atajo. El cabezal consta de global average pooling y un clasificador lineal.

<!--en:de87ac6d-->
![El espacio de diseño de AnyNet consta de una etapa inicial, un cuerpo de cuatro etapas y un cabezal. La etapa $\mathit{i}$ repite un bloque ResNeXt $\mathit{d_i}$ veces. El primer bloque de cada etapa reduce la resolución a la mitad. Las anotaciones indican el número de canales y la resolución a la salida de cada parte para una entrada de $\mathit{r} \times \mathit{r}$. El cabezal produce $\mathit{n}$ puntuaciones de clase. En cada etapa se eligen libremente la profundidad $\mathit{d_i}$, la anchura $\mathit{c_i}$, la anchura de grupo $\mathit{g_i}$ y el factor de compresión del cuello de botella $\mathit{b_i}$.](../img/arch-anynet.svg)

<!--en:543f804e-->
Por tanto, cada etapa tiene cuatro grados de libertad. Son la profundidad $d_i$, la anchura de salida $c_i$, el factor de compresión del cuello de botella $b_i \geq 1$ y la *anchura de grupo* $g_i$, que indica cuántos canales contiene cada grupo. Conviene distinguirla del *número de grupos* $g$ de la :numref:`subsec_resnext`. El argumento `groups` de `d2l.ResNeXtBlock` sigue indicando el número de grupos. En las cuatro etapas hay 16 valores libres. Para el muestreo, elegimos profundidades de hasta 16, anchuras de hasta 1024 en incrementos de 8, factores de compresión del cuello de botella en $\{1, 2, 4\}$ y anchuras de grupo que sean potencias de dos de hasta 32. Así se obtienen unas $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ combinaciones candidatas. Es imposible enumerarlas todas, pero es fácil tomar una muestra al azar. Con entradas de ImageNet de $224 \times 224$, la etapa inicial y las cuatro etapas del cuerpo reducen a la mitad cada dimensión espacial cinco veces en total. La cuadrícula final tiene siete posiciones por lado ($224 / 2^5 = 7 \times 7$ en la notación de la figura).

<!--en:8c3a694a-->
### Implementación de AnyNet

<!--en:257d0a51-->
Para explorar este espacio en código, definimos un constructor general de `AnyNet` que configura las etapas a partir de tuplas. Empezamos por las tres capas de la etapa inicial.

<!--en:0bd64da6-->
Cada etapa apila `depth` instancias de `d2l.ResNeXtBlock` (:numref:`subsec_resnext`). Cada bloque se configura con la anchura de salida $c_i$, el número de grupos y la razón entre la anchura del cuello de botella y la de salida (`bot_mul` $= 1/b_i$). La anchura de grupo es $(c_i/b_i)/\text{groups}$. Solo el primer bloque de cada etapa usa stride 2.

<!--en:f1c5f25e-->
Al combinar la etapa inicial, una etapa por cada tupla `(depth, num_channels, groups, bot_mul)` de `arch` y el cabezal con pooling global, completamos `AnyNet`. Como en la :numref:`sec_resnet`, aplicamos la inicialización de He a todos los pesos de las capas convolucionales y lineales (:numref:`subsec_he_init`). Omitimos el sesgo en las convoluciones que preceden a la normalización por lotes.

<!--en:8b298540-->
Para evaluar todos los modelos muestreados de un espacio de diseño con el mismo protocolo de entrenamiento, incorporamos el optimizador directamente a `AnyNet`. Seguimos el protocolo que usaron :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` y que también empleamos en la receta A de la :numref:`sec_training_recipes`. Usamos descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con momentum de 0.9 (véanse la :numref:`sec_efficient_cnns` y el :numref:`chap_optimization`) y decaimiento acoplado de pesos (en inglés, coupled weight decay) (:numref:`sec_weight_decay`). Como en el resto del capítulo, usamos `d2l.cosine_warmup` para la programación cosenoidal de la tasa de aprendizaje con calentamiento (:numref:`sec_alexnet`). Durante el primer 10 % de los pasos de entrenamiento (`num_steps`), la tasa aumenta hasta `lr`. Después sigue un decaimiento cosenoidal de medio período hasta cero. En el artículo, los autores fijaron el decaimiento de pesos en $5 \times 10^{-5}$ para entrenar durante 100 épocas en ImageNet. Para nuestros entrenamientos más cortos en Fashion-MNIST usamos $10^{-3}$. Este valor dio los mejores resultados al ajustar `RegNetX32` (:numref:`subsec_regnet`) y funcionó igual de bien con `ResNet18`.

<!--en:6d5b44d4-->
El argumento `weight_decay` de un optimizador de Keras reduce los pesos directamente, fuera del búfer de momentum. En cambio, `CoupledSGD` suma el término de decaimiento al gradiente, como en la :numref:`sec_training_recipes`.

<!--en:b1969d0f-->
## Comparación de espacios de diseño

<!--en:14c71ec1-->
¿Cómo podemos comparar dos espacios de diseño enormes sin tener que identificar la mejor arquitectura de cada uno? :citet:`radosavovic2019network` parten de cuatro supuestos de trabajo para que una muestra relativamente pequeña de modelos entrenados durante poco tiempo pueda representar fielmente todo un espacio:

<!--en:be3dded9-->
1. **Abundan las redes que dan buenos resultados.** Muchas redes que siguen reglas de diseño acertadas alcanzan una buena exactitud, de modo que hay muchas «agujas» en el pajar. Por eso tiene sentido optimizar una *distribución* sobre las arquitecturas.

<!--en:a3a3da84-->
1. **La ordenación tras un entrenamiento breve se mantiene en gran medida.** La exactitud de validación tras una ejecución de entrenamiento breve se correlaciona bien con la exactitud final una vez que el modelo converge. Por eso bastan 10 épocas en ImageNet en el artículo y 1 época en Fashion-MNIST en el experimento que sigue.

<!--en:d4635cf1-->
1. **Los resultados a pequeña escala se pueden extrapolar.** Las reglas que se descubren con presupuestos de cómputo reducidos siguen siendo válidas para modelos grandes (al final se comprueba su validez a gran escala).

<!--en:fe4e9df4-->
1. **Los factores de diseño son en gran medida independientes.** Se pueden evaluar las restricciones estructurales una por una sin que haya interacciones ocultas de gran magnitud.

<!--en:545673bb-->
Ninguno de estos cuatro supuestos está garantizado a priori. El segundo y el tercero son especialmente fuertes. En los ejercicios se ponen a prueba los cuatro directamente a pequeña escala.

<!--en:76c030ba-->
Si aceptamos estos supuestos, elegimos al azar $n$ redes de un espacio, entrenamos cada una durante poco tiempo y registramos sus errores de validación $e_1, \ldots, e_n$. La *función de distribución empírica* (en inglés, empirical cumulative distribution function, CDF) indica, para cada umbral de error $e$, qué fracción de los modelos de la muestra tiene un error menor o igual que $e$:

<!--en:ddfa313d-->
Cuanto más arriba y más a la izquierda se sitúa la curva de la CDF, mayor es la proporción de redes con alta exactitud en el espacio. Para cada umbral de error, la altura de la curva indica la fracción de redes de la muestra cuyo error es menor o igual que ese umbral. Así estimamos la probabilidad de obtener una red con ese nivel de error al elegirla al azar en el espacio. Si la CDF del primer espacio se mantiene por encima de la del segundo, la probabilidad estimada es mayor allí donde las curvas se separan. Esto puede ocurrir incluso si los dos espacios tienen el mismo mejor modelo.

<!--en:1d6667d3-->
Con este método, :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` muestrearon 500 redes por espacio, cada una con unos 400 millones de operaciones de multiplicación y suma (400 MFLOP). Entrenaron cada red durante 10 épocas en ImageNet. La :numref:`fig_regnet-fig` muestra las CDF que obtuvieron al añadir reglas una por una al espacio sin restricciones AnyNetX$_A$. Usar un mismo factor de compresión del cuello de botella $b$ en las cuatro etapas (AnyNetX$_B$) y luego una misma anchura de grupo $g$ (AnyNetX$_C$) apenas altera la distribución del error. El error medio se mantiene cerca del 49 %. Esto ya supone un avance considerable, pues se eliminan 6 de los 16 hiperparámetros libres sin perder exactitud. La mayor mejora se obtiene al restringir las *anchuras de las etapas*. Exigir anchuras no decrecientes ($c_{i+1} \geq c_i$) reduce el error poblacional medio en seis puntos porcentuales, hasta cerca del 43 %. En cambio, con anchuras constantes o decrecientes, el error medio sube al 56 % y al 63 %, respectivamente. Exigir además profundidades no decrecientes ($d_{i+1} \geq d_i$) reduce el error medio en otro medio punto porcentual, mientras que las profundidades constantes o decrecientes dan peores resultados.

<!--en:f3c273f3-->
![CDF del error de los espacios de diseño, reproducidas de :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`. De cada espacio se muestrearon 500 redes de unos 400 millones de operaciones de multiplicación y suma cada una. Cada red se entrenó durante 10 épocas en ImageNet. Las leyendas indican el error top-1 mínimo y medio en porcentaje. En el artículo, $w_i$ denota la anchura $c_i$. Arriba se compara el uso de un mismo factor de compresión del cuello de botella en todas las etapas (AnyNetX$_B$) con la elección libre de ese factor en cada etapa (AnyNetX$_A$). Luego se comparte también la anchura de grupo (AnyNetX$_C$). Abajo se comparan anchuras crecientes, constantes y decrecientes de una etapa a la siguiente. Después se comparan las mismas tres opciones para la profundidad en el espacio de anchuras crecientes (AnyNetX$_D$).](../img/regnet-fig.png)

<!--en:01ed24d5-->
Las reglas empíricas dependen del conjunto de datos, del presupuesto de cómputo y del tipo de bloque. Por eso conviene aplicar el mismo método de comparación de poblaciones en Fashion-MNIST para estudiar la regla de mayor efecto en ImageNet. Comparamos las redes de anchuras crecientes con las de anchuras decrecientes. Definimos dos espacios de redes con dos etapas en el cuerpo, una etapa inicial de 32 canales y bloques ResNeXt ($b = 1$, anchura de grupo de 16 canales). Muestreamos las profundidades $d_i \in \{1, \ldots, 8\}$ y las anchuras $c_i \in \{16, 32, \ldots, 256\}$ de las etapas, con la condición $c_1 < c_2$ en un espacio y $c_1 > c_2$ en el otro. Como en el artículo, igualamos los presupuestos de cómputo contando las operaciones de multiplicación y suma en la etapa inicial, en cada bloque y en todas las conexiones de proyección (:numref:`sec_alexnet`).

<!--en:a3bf3cf4-->
Para generar un modelo candidato, elegimos al azar dos profundidades y dos anchuras distintas y ordenamos las anchuras según la restricción del espacio. Aceptamos el modelo solo si el número de operaciones de multiplicación y suma se desvía como máximo un 20 % del presupuesto de 112 millones por imagen de $96 \times 96$. Este presupuesto coincide con el del modelo `RegNetX32` que entrenamos en la :numref:`subsec_regnet`.

<!--en:150c4d5a-->
Con el mismo presupuesto de cómputo, los modelos de anchuras decrecientes concentran los canales en los mapas de características de alta resolución de las primeras etapas y usan menos canales en las últimas. A continuación, entrenamos cada arquitectura de la muestra durante una época (la décima parte de una ejecución de entrenamiento completa en la :numref:`subsec_regnet`) con el optimizador de `AnyNet` y registramos su error de validación.

<!--en:090eb88b-->
Elegimos al azar y entrenamos 12 modelos de cada espacio (24 ejecuciones de entrenamiento de una época en total).

<!--en:0a3a9764-->
Al representar la CDF empírica de la :eqref:`eq_edf`, obtenemos una función escalonada que sube $1/n$ por cada error de validación de la muestra, en orden de menor a mayor.

<!--en:bab61b88-->
Aquí las dos CDF se solapan en gran medida. Al repetir el muestreo, los errores medios rondan el 12 % y difieren en menos de un punto porcentual, por lo general a favor de las anchuras crecientes. Los mejores modelos de ambos espacios alcanzan un error cercano al 11 %. La misma restricción que reduce el error medio en veinte puntos porcentuales en ImageNet lo reduce en menos de un punto en Fashion-MNIST. La diferencia es demasiado pequeña para distinguir con claridad las dos poblaciones con 12 modelos por espacio. Este resultado pone en perspectiva la ventaja observada en ImageNet. En un conjunto de datos sencillo de diez clases, casi cualquier red convolucional razonable alcanza una exactitud cercana al 88 % en una sola época. Queda poco margen para que las restricciones de arquitectura produzcan diferencias entre poblaciones. Las reglas de diseño carecen de validez universal. La magnitud de su efecto depende directamente de la complejidad de la tarea en la que se descubrieron.

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### Principios de diseño

<!--en:c3b3c8cc-->
Al combinar las restricciones que conservamos tras los experimentos con ImageNet, obtenemos el espacio de diseño compacto AnyNetX$_E$:

<!--en:079fb53d-->
* un único factor de compresión del cuello de botella $b$ para todas las etapas,

<!--en:186bb35a-->
* una única anchura de grupo $g$ para todas las etapas,

<!--en:bf4495e3-->
* anchuras de etapa no decrecientes, $c_{i} \leq c_{i+1}$,

<!--en:948823d2-->
* profundidades de etapa no decrecientes, $d_{i} \leq d_{i+1}$.

<!--en:7612532d-->
Al examinar las redes de AnyNetX$_E$ que obtienen los mejores resultados, observamos otro patrón llamativo. Si numeramos los bloques en orden desde la entrada hasta la salida con el índice $j = 0, 1, \ldots$, las anchuras óptimas de los bloques siguen una rampa lineal sencilla,

<!--en:76ca4139-->
definida por una anchura inicial $u_0$ y una pendiente $a > 0$. Como todos los bloques de una etapa tienen la misma anchura, RegNet cuantiza cada $u_j$ en una escala geométrica. La duplicación de la anchura entre etapas en las redes diseñadas a mano de la :numref:`tab_hand_designed_stages` sigue una progresión similar. Los bloques consecutivos con la misma anchura cuantizada forman una sola etapa. Así, la anchura aumenta en escalones. La :numref:`fig_regnet_staircase` muestra los escalones de una RegNet y el ejercicio :exref:`ex_cnn-design-quantized-widths` pide calcular los de otra. Para sorpresa de los autores, usar $b = 1$ (sin compresión interna en el cuello de botella) dio sistemáticamente mejores resultados que usar los cuellos de botella con $b = 4$ de ResNet-50 y ResNeXt-50. La combinación de anchuras lineales cuantizadas con $b = 1$ define la familia *RegNetX*. Así, para cada presupuesto de cómputo, unos pocos parámetros interpretables sustituyen a los 16 valores que antes se elegían libremente para las etapas.

<!--en:622424c3-->
![Anchuras lineales cuantizadas de RegNetX-200MF, una red de 13 bloques. A la anchura de cada bloque en la rampa lineal $u_j = u_0 + a j$ (puntos) le corresponde el nivel más cercano, en escala logarítmica, de la progresión geométrica $u_0, u_0 m, u_0 m^2, \ldots$ (líneas discontinuas). Los bloques consecutivos que quedan en el mismo nivel forman una etapa. Con $u_0 = 24$, $a = 36.44$ y $m = 2.49$ se obtienen cuatro etapas de profundidades 1, 1, 4 y 7. Tras el redondeo a múltiplos de 8, sus anchuras son de 24, 56, 152 y 368 canales, respectivamente.](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### RegNetX32 en Fashion-MNIST

<!--en:b4a7cf95-->
Construyamos ahora una red compacta de tipo RegNet que siga estas reglas y comparémosla directamente con ResNet-18. Las imágenes de Fashion-MNIST ampliadas a $96 \times 96$ proceden de miniaturas de $28 \times 28$. Con cuatro etapas, la resolución se reduciría a la mitad cinco veces y las dos últimas etapas operarían en cuadrículas de apenas $6 \times 6$ y $3 \times 3$. Por eso usamos dos etapas que operan a resoluciones de $24 \times 24$ y $12 \times 12$ (en el ejercicio :exref:`ex_cnn-design-four-stages` se prueban cuatro etapas). Tras la etapa inicial de 32 canales, elegimos a mano profundidades y anchuras crecientes para el cuerpo. En la etapa 1 fijamos $d_1 = 4$ y $c_1 = 64$, y en la etapa 2, $d_2 = 6$ y $c_2 = 160$. En ambas usamos $b = 1$ y una anchura de grupo común $g = 16$, lo que da $64/16 = 4$ y $160/16 = 10$ grupos, respectivamente. La convolución de la etapa inicial, los diez bloques de tres capas y el clasificador lineal suman 32 capas. De ahí el nombre `RegNetX32`.

<!--en:86f84044-->
La salida de `layer_summary` confirma que la resolución espacial se reduce por pasos ($96 \to 48 \to 24 \to 12$) a medida que aumenta el número de canales.

<!--en:3e8d7f3c-->
Si contamos las operaciones como en la :numref:`sec_alexnet`, `RegNetX32` ejecuta 112 millones de operaciones de multiplicación y suma por imagen de $96 \times 96$, poco más de un tercio de los 319 millones que ejecuta ResNet-18.

<!--en:5c0758b0-->
Entrenemos `RegNetX32` con imágenes de $96 \times 96$ de Fashion-MNIST durante 10 épocas, con un tamaño del lote de 128. Usemos el optimizador SGD con momentum de `AnyNet`, con una tasa de aprendizaje máxima de 0.1 y una época de calentamiento (en inglés, warmup).

<!--en:8a4c475c-->
Al terminar la ejecución de entrenamiento de 10 épocas, llamamos a `d2l.num_params(model)` para mostrar el número total de parámetros de `RegNetX32` junto con la exactitud final de validación, `trainer.history["val_acc"][-1]`.

<!--en:0be8cdc7-->
Para controlar estrictamente la comparación, entrenamos ResNet-18 con el mismo optimizador de `AnyNet`. Como ResNet-18 comparte la estructura de etapa inicial, cuerpo y cabezal, basta con crear una subclase de `AnyNet` y redefinir `stem` y `stage`. Usamos `d2l.Residual` para construir las etapas (:numref:`sec_resnet`) y pasamos la tupla `(depth, width, stride)` para cada una.

<!--en:a941e187-->
Ahora entrenamos `ResNet18` con exactamente los mismos datos durante 10 épocas.

<!--en:85bd46bd-->
Como antes, imprimimos el valor de `d2l.num_params(model)` y la exactitud final de validación, `trainer.history["val_acc"][-1]`, para comparar `ResNet18` directamente con `RegNetX32`.

<!--en:f652903e-->
Ambas arquitecturas terminan con una exactitud de validación cercana al 94 % (entre el 93.7 % y el 94.2 % en las distintas ejecuciones). Sin embargo, `RegNetX32` usa solo 519 658 parámetros frente a los 11 175 370 de ResNet-18. Usa menos del 5 % de los pesos y ejecuta un tercio de las operaciones de multiplicación y suma (112 millones frente a 319 millones). Para interpretar este resultado, conviene tener en cuenta tres matices:

<!--en:77157e85-->
1. **Acoplamiento entre la arquitectura y el optimizador:** Con SGD sin momentum ni decaimiento de pesos (:numref:`sec_resnet`), la exactitud de `RegNetX32` baja a cerca del 91 %, mientras que ResNet-18 alcanza alrededor del 93 %. `RegNetX32` solo iguala la exactitud de ResNet-18 con el protocolo de momentum y decaimiento de pesos que se usó para calibrar el espacio de diseño de RegNet.

<!--en:d62d4759-->
2. **Límite de exactitud en el conjunto de datos:** Incluso con redes RegNet más grandes, de cuatro etapas (RegNetX-400MF, -800MF y -1.6GF, con entre 4.8 y 8.3 millones de parámetros), la exactitud en Fashion-MNIST se estanca en el mismo intervalo, entre el 93 % y el 94 %.

<!--en:4c1a0c24-->
3. **Operaciones aritméticas frente a latencia en la GPU:** El tiempo por época de `RegNetX32` es aproximadamente $1.5\times$ el de ResNet-18, aunque solo ejecuta un tercio de las operaciones de multiplicación y suma. Este recuento mide el trabajo aritmético, pero por sí solo no indica cuánto dura una época (:numref:`sec_efficient_cnns`). `RegNetX32` tiene casi el doble de capas. Sus numerosas capas estrechas con convoluciones agrupadas escriben en memoria aproximadamente $2.5\times$ el número de activaciones por imagen que escribe ResNet-18. Por eso el tráfico de memoria determina el tiempo de ejecución. Los autores de RegNet observaron lo mismo en ImageNet :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`. El tiempo de ejecución en la GPU guarda una relación más estrecha con el número de activaciones que con el de operaciones de multiplicación y suma. Los modelos RegNetX se entrenan y se ejecutan aproximadamente a la misma velocidad que las redes ResNet con igual número de activaciones. Con un número comparable de operaciones de multiplicación y suma, las redes RegNet se ejecutan hasta $5\times$ más rápido que las EfficientNet, cuyo número de activaciones crece linealmente con el de esas operaciones.

<!--en:30ac03ff-->
## Resumen

<!--en:8710da22-->
Al comparar *espacios de diseño*, pasamos de analizar arquitecturas mediante estimaciones puntuales a estudiar la distribución del error en poblaciones de redes muestreadas a partir de una plantilla parametrizada (`AnyNet`). En ImageNet se entrenaron brevemente 500 redes de cada espacio. Compartir el factor de compresión del cuello de botella $b$ y la anchura de grupo $g$ entre todas las etapas no redujo la exactitud. Al exigir además que ni la anchura ni la profundidad disminuyeran de una etapa a la siguiente, el error poblacional medio bajó del 49 % al 43 %. En la familia RegNetX, las anchuras siguen la rampa lineal $u_j = u_0 + a j$ cuantizada en escalones. En Fashion-MNIST, `RegNetX32` iguala la exactitud de ResNet-18, cercana al 94 %, con menos del 5 % de sus parámetros y un tercio de sus operaciones de multiplicación y suma. A lo largo del capítulo vimos que las redes troncales modernas para visión se basan en unos pocos elementos estructurales (bloques que se pueden repetir, normalización de las activaciones y conexiones de atajo residuales) y en la práctica de distinguir las mejoras que aporta la arquitectura de las que aporta la receta de entrenamiento.

<!--en:2294243a-->
## Ejercicios

<!--en:fc80b192-->
1. [code] **Cuatro etapas con un presupuesto de parámetros comparable.** `RegNetX32` usa dos etapas para procesar imágenes de $96 \times 96$ de Fashion-MNIST. Amplíe la red a las cuatro etapas de la :numref:`fig_anynet_full`. Mantenga las anchuras y las profundidades no decrecientes de una etapa a la siguiente y el número total de parámetros dentro de un margen del 10 % respecto al de `RegNetX32`. Compare la exactitud de validación y el tiempo por época con los de `RegNetX32`. Indique la resolución espacial de los mapas de características con los que opera cada una de las cuatro etapas.
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **Anchuras lineales cuantizadas.** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` parametrizan las anchuras de los bloques de una red de $d$ bloques mediante la rampa lineal $u_j = u_0 + a\, j$ ($j = 0, \ldots, d-1$) de la :numref:`subsec_regnet`. A continuación, ajustan la anchura de cada bloque a un nivel de una escala geométrica de razón $m$ según las expresiones
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   y agrupan en una sola etapa los bloques con la misma anchura $\tilde{u}_j$.
    1. La :numref:`fig_regnet_staircase` muestra el resultado para RegNetX-200MF. Repita el cálculo para RegNetX-400MF, con $d = 22$, $u_0 = 24$, $a = 24.48$ y $m = 2.54$ (en el artículo, los tres últimos parámetros se denotan por $w_0, w_a, w_m$). Calcule el número de etapas, la profundidad $d_i$ de cada una y sus anchuras redondeadas al múltiplo de 8 más cercano.
    1. ¿Cómo varían el número de etapas y la aproximación escalonada $\tilde{u}_j \approx u_j$ cuando $m \to 1$? ¿Y cuando $m$ toma valores grandes?
    1. De las anchuras de etapa que redondeó en (a), ¿cuáles no son divisibles por la anchura de grupo compartida $g = 16$? ¿Cómo debería ajustarlas?
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY (incorporación del mecanismo de compresión y excitación).** RegNetY inserta la puerta de compresión y excitación `SE` (:numref:`subsec_se`, con un factor de reducción $r = 4$) en cada `ResNeXtBlock`, justo después de la convolución agrupada de $3 \times 3$ :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`.
    1. Construya `RegNetY32` con la configuración de etapas de `RegNetX32`. Use la fórmula $2c^2/r$ para predecir cuántos parámetros añaden en total las puertas y compruebe el resultado con `d2l.num_params`.
    1. Entrene `RegNetY32` con imágenes de $96 \times 96$ de Fashion-MNIST y compare la exactitud de validación y el tiempo por época con los de `RegNetX32`. ¿Por qué la puerta `SE` aumenta de forma medible el tiempo transcurrido si apenas añade operaciones de multiplicación y suma?
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **Variantes que incumplen las reglas de RegNet.** ● Implemente tres variantes de `RegNetX32` con un número de parámetros similar al del modelo original. Haga que cada variante incumpla una regla de AnyNetX$_E$ (:numref:`subsec_regnet`) mediante uno de estos cambios: (i) profundidades decrecientes de una etapa a la siguiente ($d_1 > d_2$), (ii) anchuras de grupo distintas entre etapas y (iii) un factor de compresión del cuello de botella $b_i > 1$ distinto en cada etapa. Entrene cada variante tres veces con Fashion-MNIST, compare sus resultados con los de `RegNetX32` y contrástelos con las CDF poblacionales de la :numref:`fig_regnet-fig`. ¿Por qué se obtienen indicios menos sólidos al probar una sola red elegida a mano por cada regla incumplida que al comparar dos CDF empíricas?
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **Un espacio de diseño para ConvNeXt.** ● Construya un espacio de diseño AnyNet de dos etapas con `ConvNeXtBlock` (:numref:`sec_convnext`). Añada al bloque el factor de expansión $t \in \{2, 4\}$ como argumento. Use la etapa inicial y las capas de submuestreo de `ConvNeXt`. Elija al azar las profundidades $d_i \in \{1, 2, 4\}$ y las anchuras $c_i \in \{32, 64, 128\}$ de las etapas.
    1. ¿Cuáles de los cuatro grados de libertad por etapa de AnyNet ($d_i, c_i, g_i, b_i$) tienen un equivalente directo en `ConvNeXtBlock` y cuáles quedan fijados por la separabilidad por canales?
    1. Elija al azar 16 redes del espacio sin restricciones, 16 con un factor de expansión compartido $t_1 = t_2$ y 16 que cumplan $c_1 \le c_2$ y $d_1 \le d_2$. Entrene cada red durante 2 épocas con imágenes de $96 \times 96$ de Fashion-MNIST. Trace las tres CDF empíricas del error según la :eqref:`eq_edf` y compruebe qué principios de RegNet se aplican también a los bloques ConvNeXt.
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[Discusiones](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[Discusiones](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[Discusiones](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[Discusiones](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
Espacios de diseño de redes convolucionales (RegNet)<br>**la plantilla AnyNet · funciones de distribución acumulada (CDF) del error en cada población de redes · refinamiento progresivo del espacio · anchuras lineales cuantizadas · RegNetX32**

<!--en:31761307-->
::: {.slide title="De los modelos diseñados a mano a los espacios de diseño de poblaciones de redes"}

<!--en:a5c18c67-->
[Motivación y límites de la búsqueda de un solo modelo]{.kicker}

<!--en:148aec12-->
- **Límites de la búsqueda puntual:** Tanto el ajuste manual como la NAS buscan un único modelo para un presupuesto de cómputo dado entre unas $1.8 \times 10^{18}$ combinaciones de hiperparámetros. Así se obtienen profundidades por etapa difíciles de justificar, como $(3,4,6,3)$ o $(3,3,9,3)$.

<!--en:87454ec3-->
- **Extracción de reglas del espacio de diseño (RegNet, Radosavovic et al., 2020):** Muestrear $n=500$ modelos de cada espacio parametrizado y comparar las funciones de distribución empíricas (CDF) del error $\hat{F}(e)$ para descubrir reglas estructurales válidas para distintos presupuestos de cómputo medidos en FLOP.

<!--en:275ed874-->
::: {.slide title="El espacio de diseño de AnyNet: 16 grados de libertad"}

<!--en:9610a108-->
[Plantilla sin restricciones]{.kicker}

<!--en:5ae161b3-->
La plantilla *AnyNet* fija la estructura general de etapa inicial, cuerpo y cabezal, y deja cuatro hiperparámetros libres en cada una de las cuatro etapas del cuerpo $(i = 1, 2, 3, 4)$:

<!--en:5518916a-->
- **Etapa inicial y cabezal fijos:** La etapa inicial usa una convolución de $3\times 3$ con stride 2 ($c_0 = 32$ canales, BN, ReLU). El cabezal combina global average pooling y una capa lineal.

<!--en:8799cfe4-->
- **Cuatro parámetros libres por etapa ($d_i, c_i, b_i, g_i$):** La etapa $i$ apila $d_i$ bloques ResNeXt (§{sec_resnet}) con $c_i$ canales de salida. El factor de compresión del cuello de botella es $b_i \in \{1, 2, 4\}$, de modo que la anchura interna es $c_i / b_i$. La *anchura de grupo* es $g_i \in \{1, 2, \ldots, 32\}$, con valores que son potencias de dos. Por tanto, hay $(c_i / b_i)/g_i$ grupos.

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ modelos candidatos:** Para profundidades $d_i \le 16$ y anchuras $c_i \le 1024$ (múltiplos de 8), hay $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ combinaciones candidatas de hiperparámetros.

<!--en:eed2b063-->
::: {.slide title="Implementación de la red troncal parametrizada de AnyNet"}

<!--en:30e13891-->
[Plantilla de código modular]{.kicker}

<!--en:82957f13-->
En `AnyNet`, cada etapa se define mediante una tupla de 4 elementos `(depth, num_channels, groups, bot_mul)`, donde `bot_mul` $= 1/b_i$. El primer bloque de cada etapa reduce la resolución con `strides=2`:

<!--en:9cf07d72-->
::: {.slide title="Comparación de espacios de diseño mediante las funciones de distribución empíricas (CDF) del error"}

<!--en:2c0f30e4-->
[Metodología estadística]{.kicker}

<!--en:3f9ed38f-->
- **Dominancia estocástica:** Si $\hat{F}_1(e)$ queda por encima y a la izquierda de $\hat{F}_2(e)$, una red elegida al azar del espacio 1 tiene mayor probabilidad de alcanzar un error menor o igual que cualquier umbral $e$ dado.

<!--en:b12ae4d6-->
- **Perspectiva poblacional:** Se evalúa toda la distribución de arquitecturas válidas en lugar de basarse en estimaciones puntuales del óptimo sujetas a ruido.

<!--en:d4f49cf3-->
::: {.slide title="Refinamiento del espacio de diseño de AnyNetXA a AnyNetXE"}

<!--en:f9f0dc24-->
[Resultados poblacionales en ImageNet]{.kicker}

<!--en:1dcfb984-->
Al muestrear $n = 500$ modelos por espacio, cada uno con $\approx 400\text{M}$ operaciones de multiplicación y suma, y entrenarlos durante 10 épocas en ImageNet, se obtienen cuatro reglas estructurales:

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$ (factor compartido $b_i = b$):** Usar el mismo factor de compresión del cuello de botella en todas las etapas apenas altera la CDF (error medio $49.0\% \to 49.2\%$) y elimina 3 hiperparámetros libres.

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$ (anchura compartida $g_i = g$):** Usar la misma anchura de grupo en todas las etapas también deja la CDF casi sin cambios (error medio del $49.4\%$) y elimina otros 3 hiperparámetros libres.

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$ (anchuras no decrecientes $c_{i+1} \ge c_i$):** El error medio baja **6 puntos porcentuales hasta el $43.2\%$** (con anchuras decrecientes $c_{i+1} < c_i$, sube al $63.2\%$).

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$ (profundidades no decrecientes $d_{i+1} \ge d_i$):** El error medio baja al **$42.7\%$**. Tras aplicar las cuatro reglas, el cambio total en el número de hiperparámetros libres por red es $16 \to 10$.

<!--en:ced90e17-->
::: {.slide title="Recuento de operaciones de multiplicación y suma en una instancia de AnyNet"}

<!--en:8365710d-->
[Cálculo del presupuesto en FLOP]{.kicker}

<!--en:1aafb36f-->
- **Costo lineal de la convolución agrupada de $3 \times 3$:** Con $b=1$ y anchura de grupo $g$, el número de grupos $= c/g$. Por tanto, en la convolución agrupada de $3 \times 3$, el número de operaciones de multiplicación y acumulación (MAC) por bloque $= 9 r^2 g c$.

<!--en:93056b14-->
::: {.slide title="Muestreo de arquitecturas candidatas con igual presupuesto de cómputo"}

<!--en:f4579ce1-->
[Muestreo por rechazo con un presupuesto de 112 millones de MAC]{.kicker}

<!--en:f3933ad9-->
`sample_arch` elige al azar profundidades $d_i \in \{1,\ldots,8\}$ y anchuras distintas $c_i \in \{16, 32, \ldots, 256\}$. Ordena las anchuras para que se cumpla $c_1 < c_2$ (`increasing=True`) o $c_1 > c_2$ (`increasing=False`). Acepta los modelos cuyo costo queda dentro de un margen del $\pm 20\%$ respecto al presupuesto de $112\text{M}$ operaciones de multiplicación y suma:

<!--en:68553b1e-->
::: {.slide title="Comparación de anchuras crecientes y decrecientes en Fashion-MNIST"}

<!--en:d8398283-->
[Experimento poblacional a pequeña escala]{.kicker}

<!--en:6743c5d1-->
Se muestrean $n = 12$ redes de dos etapas con anchuras crecientes ($c_1 < c_2$) y $12$ con anchuras decrecientes ($c_1 > c_2$). Todas requieren $112\text{M} \pm 20\%$ operaciones de multiplicación y suma. Cada red se entrena durante 1 época con imágenes de $96\times 96$ de Fashion-MNIST:

<!--en:e9af2c80-->
- **Sensibilidad a la complejidad de la tarea:** En ImageNet, con anchuras no decrecientes ($c_{i+1} \ge c_i$) el error medio poblacional es **20 puntos porcentuales** menor que con anchuras decrecientes ($43\%$ frente al $63\%$). En Fashion-MNIST, con 10 clases, las dos CDF se solapan en gran medida y los errores medios difieren en **menos de 1 punto porcentual** (error medio $\approx 12\%$, mínimo $\approx 11\%$).

<!--en:b1c9f1bd-->
- **Conclusión:** En un conjunto de datos sencillo con imágenes en escala de grises, casi cualquier red convolucional bien diseñada alcanza una exactitud del $\approx 88\%$ en una época. Dedicar más canales a las primeras etapas de alta resolución no impide que las últimas representen conceptos de alto nivel. El efecto de las reglas de diseño depende del conjunto de datos.

<!--en:02e53641-->
::: {.slide title="La familia RegNetX: escalones de anchuras lineales cuantizadas"}

<!--en:7a2d70e6-->
[De AnyNetXE a RegNetX]{.kicker}

<!--en:81bd99ac-->
- **Rampa lineal cuantizada en escalones:** Las anchuras de los bloques siguen una rampa lineal $(u_0, a)$ y se redondean a niveles de una progresión geométrica con índices $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$.

<!--en:9d3a264c-->
- **Sin compresión en el cuello de botella ($b = 1$):** Con las anchuras cuantizadas, los 16 hiperparámetros de las etapas se reducen a $(d, u_0, a, m, g)$.

<!--en:ecdf1c7f-->
::: {.slide title="Construcción de RegNetX32 para Fashion-MNIST"}

<!--en:9bafa7c7-->
[Implementación de RegNetX32]{.kicker}

<!--en:cc240e25-->
Con las reglas de RegNetX ($b = 1$, anchura de grupo compartida $g = 16$, profundidades crecientes $d_1 < d_2$ y anchuras crecientes $c_1 < c_2$), se construye una `RegNetX32` de 32 capas y dos etapas ($1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$):

<!--en:024e1392-->
::: {.slide title="Comparación controlada entre RegNetX32 y ResNet-18"}

<!--en:3078e51d-->
[Resultados experimentales]{.kicker}

<!--en:fa285b89-->
Se entrenan `RegNetX32` y `ResNet18` durante 10 épocas con imágenes de Fashion-MNIST de $96\times 96$. Ambas redes usan el mismo optimizador de `AnyNet` (SGD con momentum de $0.9$, decaimiento acoplado de pesos de $10^{-3}$, calentamiento lineal durante 1 época hasta $\eta_0 = 0.1$ y posterior decaimiento cosenoidal):

<!--en:5fe60df9-->
| Modelo ($96^2$, 10 épocas) | Parámetros | Operaciones de multiplicación y suma | Exactitud de validación |

<!--en:b2c62a49-->
| **ResNet-18** (4 etapas) | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32** (2 etapas) | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **$21\times$ menos pesos y $3\times$ menos MAC:** `RegNetX32` iguala la exactitud de ResNet-18 ($\approx 94\%$) con $<5\%$ de sus parámetros.

<!--en:2f9ee3e7-->
::: {.slide title="Una subclase de AnyNet para comparar ResNet-18 en igualdad de condiciones"}

<!--en:78c9556c-->
[Modelo de referencia con el mismo protocolo]{.kicker}

<!--en:a0e85c98-->
Como ResNet-18 comparte la plantilla de etapa inicial, cuerpo y cabezal, se crea una subclase de `AnyNet` y se redefinen `stem` y `stage`. Este último método construye las etapas con `d2l.Residual`. Así, ambos modelos heredan el mismo optimizador SGD con momentum y decaimiento de pesos:

<!--en:30ce10d1-->
::: {.slide title="Tres matices: acoplamiento con el optimizador, límite de exactitud y latencia"}

<!--en:d0da1ad0-->
[Dificultades al comparar sistemas e interpretar experimentos]{.kicker}

<!--en:e35aadea-->
- **1. Acoplamiento entre arquitectura y optimizador:** Sin momentum ni decaimiento de pesos, la exactitud de `RegNetX32` baja al $\approx 91\%$, frente al $\approx 93\%$ de ResNet-18.

<!--en:e64462a6-->
- **2. Límite de exactitud en el conjunto de datos:** Al aumentar el tamaño de las RegNet y usar 4 etapas, la exactitud en Fashion-MNIST se estanca en el mismo valor ($\approx 94\%$).

<!--en:c5af6b4e-->
- **3. Latencia en la GPU:** `RegNetX32` (32 capas, convoluciones agrupadas) tarda por época aproximadamente $1.5\times$ lo que tarda ResNet-18 (18 capas, convoluciones densas), aunque requiere un tercio de las operaciones de multiplicación y suma. El tiempo de ejecución guarda mayor relación con el número de activaciones que con el de operaciones de punto flotante. Con un número comparable de estas operaciones, las RegNet se ejecutan **hasta $5\times$ más rápido** que las EfficientNet.

<!--en:72e12ebf-->
::: {.slide title="Repaso de conceptos: anchuras cuantizadas en escalones, número de grupos y funciones de distribución empíricas (EDF)"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:071b5283-->
Comprobar la comprensión de los espacios de diseño y de la parametrización de RegNet:

<!--en:cb4d12bb-->
1. **Número de grupos y anchura de grupo:** En `RegNetX32`, la etapa 1 tiene una anchura de $c_1 = 64$ y la etapa 2, de $c_2 = 160$. Ambas comparten el factor de compresión del cuello de botella $b = 1$ y la *anchura de grupo* $g = 16$. ¿Cuántos grupos (`groups = (c_i / b) // g`) usa la convolución de $3\times 3$ en la etapa 1 y cuántos en la etapa 2?

<!--en:9cef72d6-->
2. **Rampa lineal cuantizada en escalones:** Sea una RegNet con anchura inicial $u_0 = 24$, pendiente $a = 36$ y razón geométrica entre escalones $m = 2.5$. Para el bloque $j = 2$, ¿cuál es la anchura lineal sin cuantizar $u_2$? ¿Qué índice de etapa $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ le corresponde? ¿Cuánto vale $\tilde{u}_2 = u_0 m^{s_2}$?

<!--en:cb48bc48-->
3. **Interpretación de las CDF empíricas:** Supóngase que en el espacio $\mathcal{A}$ un único modelo atípico alcanza un error del $18\%$, pero el error medio es del $52\%$. En el espacio $\mathcal{B}$, el error mínimo es del $19\%$ y el medio es del $42\%$. En el intervalo de umbrales que interesa comparar, se cumple que $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$ para todo $e > 20\%$. ¿Por qué se prefiere $\mathcal{B}$ al comparar los espacios de diseño con este método?

<!--en:f0f4dccf-->
::: {.slide title="Repaso de conceptos: anchuras cuantizadas en escalones, número de grupos y funciones de distribución empíricas (EDF) (respuestas)"}

<!--en:26a317d8-2-->
[Repaso de conceptos]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:d3a65c3a-->
1. **Etapa 1:** $64 / 16 = \mathbf{4\text{ groups}}$. **Etapa 2:** $160 / 16 = \mathbf{10\text{ groups}}$. Si la anchura de grupo se mantiene fija en $g = 16$, el número de grupos paralelos (la cardinalidad) crece en proporción a la anchura de la etapa.

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$. Como $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$, al redondear se obtiene el índice de etapa $s_2 = \mathbf{2}$. La anchura cuantizada es $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$ (o $152$ al redondear al múltiplo de 8 más cercano).

<!--en:0f27bf18-->
3. Un solo modelo con un resultado excepcional por azar da una estimación sujeta a ruido que no se puede extrapolar a otros presupuestos de cómputo. La dominancia estocástica que se observa en el intervalo considerado ($\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$) explica la preferencia por el segundo espacio. Para cada umbral de ese intervalo, una mayor proporción de las redes muestreadas en el segundo espacio alcanza un error igual o inferior al umbral.

<!--en:bcc25f39-->
::: {.slide title="Resumen: puntos clave sobre los espacios de diseño de redes"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:d819240e-->
| Espacio de diseño o concepto | Restricción o regla matemática | Efecto en la población y conclusión |

<!--en:e0e705a5-->
| **AnyNet ($\text{AnyNetX}_A$)** | 4 etapas $\times$ 4 valores libres $(d_i, c_i, b_i, g_i) \implies 16$ hiperparámetros | Abarca $\sim 1.8 \times 10^{18}$ redes de tipo ResNeXt. Error medio del $49.0\%$ tras 10 épocas en ImageNet |

<!--en:f30c9ab7-->
| **Función de distribución empírica del error (CDF)** | $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ para $n=500$ modelos con el mismo presupuesto de operaciones de punto flotante | Evalúa la distribución completa de arquitecturas. Elegir solo el mejor modelo da una estimación puntual del óptimo sujeta a ruido |

<!--en:d75d9eb7-->
| **$b$ y $g$ compartidos ($\text{AnyNetX}_C$)** | $b_i = b$ y $g_i = g$ en las 4 etapas ($16 \to 10$ hiperparámetros libres) | **Sin pérdida de exactitud** (error medio del $49.4\%$). Se reduce el número de hiperparámetros que hay que explorar |

<!--en:218037fe-->
| **Etapas monótonas ($\text{AnyNetX}_E$)** | Anchuras no decrecientes $c_{i+1} \ge c_i$ y profundidades no decrecientes $d_{i+1} \ge d_i$ | En ImageNet, el error medio baja **unos 6 puntos porcentuales** ($49\% \to 43\%$). En Fashion-MNIST, una tarea más sencilla, la mejora es de $<1$ punto porcentual |

<!--en:f40fbf15-->
| **Familia RegNetX** | $b = 1$ (sin compresión en el cuello de botella) y rampa lineal cuantizada $u_j = u_0 + a j$ | Los 16 valores de las etapas se reducen a $(d, u_0, a, m, g)$. `RegNetX32` iguala la exactitud de ResNet-18 ($\approx 94\%$) con $21\times$ menos pesos |
