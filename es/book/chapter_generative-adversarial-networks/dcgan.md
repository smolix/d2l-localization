<!--en:49b70a11-->
# Generación adversarial de imágenes

<!--en:0ce6b095-->
El perceptrón multicapa de la :numref:`sec_basic_gan` generó siluetas reconocibles de Fashion-MNIST de $28 \times 28$, pero sus texturas resultaban granulosas porque las capas totalmente conectadas ignoran la localidad espacial. Generar una imagen RGB de $64 \times 64$ requiere producir $12{,}288$ valores de píxeles a partir de un vector latente de dimensión 100. Surgen dos preguntas:

<!--en:c7caa376-->
1. ¿Qué arquitecturas convolucionales se entrenan de forma estable para la generación adversarial de imágenes?

<!--en:a86b90d2-->
2. ¿Cómo podemos evaluar y comparar generadores de imágenes cuantitativamente cuando no se dispone de una verosimilitud?

<!--en:dda3900e-->
Los generadores y discriminadores convolucionales llevaron por primera vez las GAN a imágenes naturales con la Deep Convolutional GAN (DCGAN) de :citet:`Radford.Metz.Chintala.2015`. Aunque los modelos de difusión (:numref:`chap_diffusion`) se han convertido desde entonces en el método principal para la generación de imágenes de propósito general, los discriminadores convolucionales y las métricas de evaluación en el espacio de características siguen siendo fundamentales en los tokenizadores de imágenes modernos y en los generadores destilados de un solo paso (:numref:`sec_gan_beyond`).

<!--en:223f61a6-->
En esta sección entrenamos con un conjunto de datos de 40 597 sprites de Pokémon de $64 \times 64$. Primero implementamos la arquitectura DCGAN clásica de 2015 y luego construimos una red troncal (en inglés, backbone) convolucional minimalista sin normalización, inspirada en R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Al entrenar esta red troncal sin normalización con tres objetivos (la pérdida logística clásica sin penalización, la pérdida logística clásica con penalizaciones $R_1 + R_2$ y la pérdida de emparejamiento relativista con penalizaciones $R_1 + R_2$), comprobamos si las penalizaciones de gradiente centradas en cero (:numref:`sec_gan_convergence`) sustituyen a la normalización por lotes y a otras heurísticas arquitectónicas. A continuación implementamos las métricas estándar de evaluación en el espacio de características —la distancia de Fréchet (FID), la Kernel Inception Distance (KID) y la precisión y exhaustividad (en inglés, recall) de $k$-NN— y examinamos la interpolación en el espacio latente y el sobreajuste (en inglés, overfitting) del discriminador.

<!--en:f34a8962-->
## La arquitectura DCGAN

<!--en:9a2ac32a-->
DCGAN :cite:`Radford.Metz.Chintala.2015` conserva el objetivo logístico clásico no saturante de la :numref:`sec_basic_gan` y estabiliza el entrenamiento convolucional mediante un conjunto de convenciones arquitectónicas:

<!--en:5de4940a-->
- El sobremuestreo (en inglés, upsampling) espacial en el generador emplea *convoluciones transpuestas* (convoluciones de stride fraccionario), mientras que el submuestreo (en inglés, downsampling) en el discriminador utiliza convoluciones con stride en lugar de capas de pooling.

<!--en:1f14b42f-->
- La *normalización por lotes* se aplica después de cada convolución, excepto en la capa de salida del generador y en la capa de entrada del discriminador.

<!--en:fcfb6174-->
- El generador utiliza activaciones ReLU en las capas ocultas y una activación $\tanh$ en la salida (acorde con los valores de píxeles en $[-1, 1]$), mientras que el discriminador utiliza ReLU con fuga (en inglés, leaky ReLU; $\text{slope} = 0.2$) en todas sus capas para evitar zonas muertas de gradiente nulo.

<!--en:416195ca-->
- Los pesos se inicializan a partir de $\mathcal{N}(0, 0.02^2)$ y Adam utiliza un momentum reducido $\beta_1 = 0.5$.

<!--en:2c3850f5-->
### El conjunto de datos de sprites de Pokémon

<!--en:1f2c9537-->
El conjunto de datos consta de 40 597 sprites RGB de 721 especies de Pokémon procedentes de [pokemondb.net](https://pokemondb.net/sprites), redimensionados a $64 \times 64$ y escalados a $[-1, 1]$. Como todo el conjunto de datos cabe en memoria, `load_pokemon` lo decodifica en un único tensor.

<!--en:5e89459f-->
Una permutación fija aparta una décima parte de las imágenes, que nunca se usan para entrenar. Constituyen la muestra real frente a la cual se puntúan las imágenes generadas y permiten comprobar si el crítico asigna puntuaciones más altas a las imágenes de entrenamiento que a las no vistas. La partición se hace por imagen y no por especie, de modo que variantes de una misma especie pueden caer en ambos lados y un generador que copie un sprite de entrenamiento puede quedar cerca de una variante reservada de esa misma especie.

<!--en:53d12cd4-->
### Convoluciones transpuestas y normalización por lotes

<!--en:7944a414-->
Para sobremuestrear un mapa de características de $1 \times 1$ con 100 canales hasta obtener una imagen de $64 \times 64$, DCGAN utiliza *convoluciones transpuestas* (:numref:`sec_transposed_conv`). Una convolución transpuesta con tamaño del núcleo (en inglés, kernel) $k$, stride $s$ y relleno (en inglés, padding) $p$ transforma una cuadrícula espacial de $n \times n$ en una salida de lado

<!--en:699a7d9e-->
Con $k = 4, s = 2, p = 1$, cada capa duplica la resolución espacial ($n \to 2n$); en la capa inicial ($k = 4, s = 1, p = 0$), una entrada de $1 \times 1$ se expande a $4 \times 4$. A la inversa, una convolución con stride con $k = 4, s = 2, p = 1$ reduce a la mitad la resolución espacial.

<!--en:4f1346b0-->
Como muestra la :numref:`fig_gan_dcgan`, el generador de DCGAN encadena cinco convoluciones transpuestas a través de las resoluciones $1 \to 4 \to 8 \to 16 \to 32 \to 64$ y reduce a la mitad la anchura de canales en cada etapa antes de producir 3 canales RGB. El discriminador reproduce esta jerarquía en sentido inverso mediante convoluciones con stride hasta obtener un único logit de $1 \times 1$.

<!--en:f3bfbf48-->
![Arquitectura DCGAN :cite:`Radford.Metz.Chintala.2015` (con anchura base de 512 canales y núcleos de $4 \times 4$). El generador transforma un vector latente de 100 dimensiones mediante convoluciones transpuestas en una imagen RGB de $64 \times 64$; el crítico invierte la jerarquía con convoluciones con stride. Se aplica normalización por lotes en todos los bloques excepto en la capa de salida del generador y en el bloque de entrada del crítico.](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
Al apilar cuatro etapas `G_block` con una convolución transpuesta final y `tanh` se forma `net_G`, mientras que cuatro etapas `D_block` (sin normalización por lotes en el primer bloque) y una convolución de $4 \times 4$ forman `net_D`; una pasada hacia adelante sobre dos vectores latentes de dimensión 100 verifica sus formas de salida:

<!--en:d589dd62-->
### Entrenamiento con la pérdida clásica

<!--en:6065b2da-->
El bucle `d2l.train_gan` de la :numref:`sec_basic_gan`, que alterna un paso de regresión logística del crítico con un paso no saturante del generador, se aplica sin cambios a las imágenes. Usamos la configuración de DCGAN con un minilote mayor, de 256 imágenes en lugar de las 128 del artículo: tasa de aprendizaje $2 \cdot 10^{-4}$, $\beta_1 = 0.5$ y núcleos de convolución extraídos de $\mathcal{N}(0, 0.02^2)$. Las escalas de la normalización por lotes parten de $\mathcal{N}(1, 0.02^2)$ y los términos constantes de cero, como en el código publicado por los autores.

<!--en:46765edb-->
Muestreamos a partir de un promedio de los pesos recientes del generador en lugar de los últimos. `EMA` mantiene una media móvil exponencial de los parámetros, que se actualiza tras cada paso como

<!--en:df4704de-->
de modo que el peso de un paso anterior se reduce a la mitad cada $n_{1/2}$ pasos, la *vida media* (en inglés, half-life). Los iterados del juego rotan alrededor del equilibrio (:numref:`sec_gan_convergence`), por lo que su promedio se sitúa más cerca de él que los propios iterados. Las estadísticas de la normalización por lotes no son parámetros y la media móvil las copia de la red activa. Esas copias corresponden a los pesos activos, no a los promediados, así que las reestimamos al terminar el entrenamiento.

<!--en:55993539-->
Las ejecuciones posteriores de esta sección promedian sobre 32 000 imágenes, una vida media de 500 pasos con tamaño del lote 64. Con tamaño del lote 256, esas mismas 32 000 imágenes equivalen a 125 pasos, menos de una vigésima parte de los 2840 pasos de esta ejecución (20 épocas de 142).

<!--en:fb1ae5b0-->
La pérdida del crítico que se imprime es la suma de las dos medias por lote de la :numref:`sec_basic_gan`, igual a $2 \log 2 \approx 1.39$ en el equilibrio; allí la pérdida del generador sería igual a $\log 2 \approx 0.69$.

<!--en:1b036a95-->
La celda siguiente reestima las estadísticas de normalización por lotes del promedio al ejecutar el generador promediado en modo de entrenamiento sobre 100 lotes nuevos de códigos latentes. Las medias móviles olvidan a una tasa de 0.1 por lote, por lo que los valores copiados conservan un peso de $0.9^{100} \approx 3 \cdot 10^{-5}$, es decir, prácticamente nulo.

<!--en:058a2619-->
Muestreamos en modo de evaluación para que cada imagen dependa únicamente de su propio código latente.

<!--en:29851e2c-->
Los sprites generados muestran siluetas y paletas de colores diversas sobre fondos blancos, aunque con texturas algo manchadas. Observemos que la pérdida del discriminador ($\sim 0.25\text{--}0.45$) permanece muy por debajo de $2\log 2 \approx 1.39$ sin provocar colapso de modos (en inglés, mode collapse).

<!--en:b69ac394-->
## Una red troncal sin normalización

<!--en:e7113128-->
En los años posteriores a DCGAN, las GAN de imágenes a gran escala acumularon numerosos estabilizadores arquitectónicos (StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` combinaba diez técnicas distintas). R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` demostró que, una vez regularizado el objetivo con las penalizaciones del gradiente $R_1 + R_2$ y la pérdida de emparejamiento relativista, se pueden eliminar esos mecanismos arquitectónicos específicos. En particular, omitir la normalización por lotes en el discriminador es esencial cuando se usan $R_1$ y $R_2$, porque la normalización por lotes acopla las muestras de un minilote e invalida el cálculo del gradiente de entrada por muestra.

<!--en:bdd2d929-->
### Arquitectura e inicialización según el número de entradas por unidad

<!--en:075c9db5-->
Construimos una red troncal convolucional minimalista (:numref:`fig_gan_backbone`) sin capas de normalización ni $\tanh$ de salida:

<!--en:9d929955-->
- El generador concatena un tensor constante aprendido de $4 \times 4 \times 128$ con una proyección lineal de $z$ ($4 \times 4 \times 100$, más canales adicionales opcionales usados para el condicionamiento por clase en la :numref:`sec_gan_conditional`) y aplica sobremuestreo cuatro veces ($4 \to 8 \to 16 \to 32 \to 64$) mediante interpolación bilineal seguida de una convolución de $3 \times 3$ y una ReLU con fuga ($\text{slope} = 0.2$). El sobremuestreo bilineal seguido de una convolución de $3 \times 3$ evita los artefactos en tablero de ajedrez causados por el solapamiento desigual de la convolución transpuesta (:numref:`fig_gan_transposed_overlap`) :cite:`Odena.Dumoulin.Olah.2016`.

<!--en:5fc2d4d5-->
- El crítico refleja esta estructura con convoluciones de $3 \times 3$, ReLU con fuga y submuestreo bilineal hasta obtener un mapa de características $\phi(x)$ de $4 \times 4$ seguido de un cabezal lineal.

<!--en:cfc66be1-->
- Para conservar la varianza de las activaciones a lo largo de las capas sin normalización por lotes, todos los pesos usan la inicialización de He según el número de entradas por unidad :cite:`He.Zhang.Ren.ea.2015`, escalada para una ReLU con fuga de pendiente $0.2$: varianza $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

<!--en:871cea05-->
![La red troncal convolucional sin normalización. El generador combina una constante aprendida de $4 \times 4 \times 128$ con un vector latente proyectado y aplica después cuatro etapas de sobremuestreo bilineal, convolución de $3 \times 3$ y ReLU con fuga. El crítico refleja esta jerarquía con submuestreo bilineal hasta un cabezal lineal.](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![Recuentos de solapamiento de una convolución transpuesta con stride 2. Cada píxel de entrada estampa una copia del núcleo sobre la salida, y cada número cuenta las copias que cubren ese píxel de salida, lejos de los márgenes. Se resaltan dos copias vecinas. Con un núcleo de $3 \times 3$ (izquierda), los recuentos alternan entre 4, 2 y 1, por lo que incluso unos pesos constantes dibujan un patrón de tablero de ajedrez. Con un núcleo de $4 \times 4$ (derecha), cuyo tamaño es múltiplo del stride, cada píxel queda cubierto cuatro veces.](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
El crítico refleja al generador. Cuatro etapas de convolución, ReLU con fuga y submuestreo bilineal reducen una imagen de $64 \times 64$ a $4 \times 4$, y una convolución de mezcla junto con un cabezal lineal devuelven una única puntuación.

<!--en:7267de97-->
El generador tiene $\sim 2.8\text{M}$ de parámetros y el crítico $\sim 1.6\text{M}$ de parámetros.

<!--en:33e620a8-->
## Una comparación controlada de pérdidas

<!--en:ec05deb8-->
### Tres ramas experimentales

<!--en:f7aa79a4-->
Entrenamos la red troncal sin normalización tres veces a partir de pesos iniciales idénticos con Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), tamaño del lote 64, volteos horizontales aleatorios y EMA ($\text{half-life} = 500$ pasos), variando únicamente el objetivo de entrenamiento:

<!--en:07a5188f-->
donde $L(D)$ es la pérdida logística clásica (`d2l.gan_loss_D`) o la pérdida de emparejamiento relativista (`d2l.rpgan_loss_D`), y el generador usa la pérdida no saturante correspondiente:

<!--en:8e72bae3-->
| rama | pérdida del crítico | penalización del gradiente | pasos |

<!--en:c298424f-->
| `NS` | logística clásica | $\gamma = 0$ (ninguna) | 6000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | logística clásica | $\gamma = 10$ | 12 000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | emparejamiento relativista | $\gamma = 10$ | 12 000 |

<!--en:61fe43a0-->
Comparar las dos primeras ramas aísla el efecto de la penalización del gradiente $R_1 + R_2$ (la rama sin penalización se detiene en el paso 6000 porque colapsa mucho antes); comparar la segunda y la tercera aísla el efecto de la ordenación por pares (en el ejercicio :exref:`ex_dcgan-penalty-weight-resolution` se analiza cómo escala $\gamma$ con la resolución de imagen). Dos funciones auxiliares guardadas respaldan el bucle de entrenamiento: `sample_real` extrae minilotes aleatorios con volteos horizontales, y `pair_stats` calcula la exactitud de ordenación por pares $\hat P(D(x) > D(x'))$ y el peso medio de ordenación relativista $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

<!--en:1360b763-->
En JAX, primero compilamos `r3gan_step` para combinar `d2l.critic_step` y `d2l.generator_step` en una sola llamada compilada con JIT por iteración de entrenamiento:

<!--en:5ac5a855-->
El bucle guardado `train_r3gan` alterna `d2l.critic_step` y `d2l.generator_step` de la :numref:`sec_gan_convergence` sobre lotes reales volteados y actualiza el generador EMA después de cada paso. El paso del crítico devuelve las medias por lote de $R_1$ y $R_2$, por lo que la pendiente del crítico sobre imágenes reales, $\mathbb{E}_x\|\nabla_x D(x)\|^2$, se registra en todas las ramas (con peso $\gamma = 0$ en la primera). Cada 250 pasos, el bucle también aplica `pair_stats` a 256 pares nuevos:

<!--en:38e55f80-->
`train_arm` construye ambas redes a partir de la misma semilla en cada rama, las entrena y devuelve la brecha del crítico entre entrenamiento y reserva: la diferencia entre su puntuación media en 1024 imágenes de entrenamiento y en 1024 imágenes reservadas.

<!--en:31fa408d-->
Un paso penalizado cuesta más que uno sin penalizar, porque la penalización deriva por segunda vez el gradiente de entrada del crítico. Después de cada ejecución imprimimos la pérdida y la penalización del crítico, promediadas sobre las ocho comprobaciones de los últimos 2000 pasos, junto con la brecha entre entrenamiento y reserva.

<!--en:5c279c0f-->
Ambos críticos penalizados se estabilizan moderadamente por debajo de sus valores de equilibrio ($1.04$ frente a $2\log 2 \approx 1.39$ para la logística clásica; $0.47\text{--}0.51$ frente a $\log 2 \approx 0.69$ para el emparejamiento), mientras que el crítico sin penalizar cae hasta $0.57\text{--}0.58$.

<!--en:690cf827-->
### Trazas de entrenamiento y muestras generadas

<!--en:72bd2f80-->
Al representar cada 250 pasos el gradiente de entrada al cuadrado del crítico $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, la exactitud de ordenación por pares $\hat P(D(x) > D(x'))$ y el peso de ordenación relativista $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$, se observa cómo la penalización del gradiente estabiliza el entrenamiento:

<!--en:2c9526bf-->
Sin $R_1 + R_2$, la norma al cuadrado del gradiente del crítico sube dos órdenes de magnitud (alcanza $1\text{--}8$ frente a $\sim 0.01$ en los críticos penalizados). Aunque los tres críticos ordenan correctamente $> 90\%$ de los pares, los críticos penalizados mantienen un pequeño margen de puntuación ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, lo que corresponde a una diferencia mediana de logits cercana a $0.7$), mientras que el crítico sin penalizar empuja $w_{\mathrm{Rp}}$ por debajo de $0.15$.

<!--en:a759f42e-->
Para comparar visualmente la calidad de las muestras, definimos primero la función auxiliar `tile_images`, que dispone un lote de imágenes en $[-1, 1]$ dentro de una sola cuadrícula en $[0, 1]$:

<!--en:a9dec851-->
Evaluamos ahora los cuatro generadores EMA (DCGAN y las tres ramas sin normalización) sobre los mismos 64 vectores latentes `z_show` y disponemos sus salidas en cuadrículas de $8 \times 8$:

<!--en:ee7a24ce-->
Sin normalización por lotes ni penalizaciones del gradiente, la rama `NS` sufre un colapso de modos completo (produce una textura gris uniforme para los 64 códigos latentes; véase el ejercicio :exref:`ex_dcgan-rerun-arm-classic-loss`). Añadir $R_1 + R_2$ (`NS + R1 + R2` y `RpGAN + R1 + R2`) evita el colapso y genera siluetas de sprites diversas y centradas sobre fondos blancos limpios.

<!--en:ae892e27-->
## Métricas de evaluación cuantitativa

<!--en:c70106dc-->
La inspección visual detecta con facilidad un colapso catastrófico, pero comparar dos generadores funcionales exige métricas cuantitativas. La evaluación estándar de GAN proyecta $n$ imágenes reales y $n$ imágenes generadas mediante un extractor de características preentrenado $\phi(x) \in \mathbb{R}^d$ y mide la discrepancia entre las dos distribuciones empíricas de características usando distancias en forma cerrada de la :numref:`sec_gan_objectives`.

<!--en:cbb2d481-->
### FID y KID

<!--en:81b55e3e-->
1. La **distancia de Fréchet Inception (FID)** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` ajusta gaussianas multivariantes $\mathcal{N}(\mu_p, \Sigma_p)$ y $\mathcal{N}(\mu_q, \Sigma_q)$ a las nubes de características reales y generadas, y calcula la distancia de Wasserstein-2 al cuadrado entre ellas :cite:`Dowson.Landau.1982,Givens.Shortt.1984`:

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   La FID depende únicamente de los dos primeros momentos de la distribución de características, y su estimador por sustitución de la covarianza muestral tiene un sesgo positivo $O(1/n)$ para tamaños muestrales finitos (ejercicio :exref:`ex_dcgan-measure-finite-sample-bias`).

<!--en:1143fbfe-->
2. La **Kernel Inception Distance (KID)** :cite:`Binkowski.Sutherland.Arbel.ea.2018` calcula la discrepancia máxima de medias al cuadrado insesgada (`d2l.mmd2_unbiased`, :numref:`sec_gan_objectives`) con el núcleo polinómico cúbico $k(u, v) = (u^\top v / d + 1)^3$, que compara momentos de las características hasta el orden tres (ejercicio :exref:`ex_dcgan-moments-fid-kid`):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### Una red de características

<!--en:ccb9c3b6-->
Los benchmarks estándar calculan la FID y la KID con características de 2048 dimensiones procedentes de una red Inception-v3 preentrenada en ImageNet o con características autosupervisadas de DINOv2 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`. Para que este cuaderno sea autocontenido, entrenamos un clasificador ligero de CIFAR-10 de 3 bloques, `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`), a resolución de $32 \times 32$ durante 15 épocas y usamos su penúltima capa de 128 dimensiones como $\phi$ (tras submuestrear los sprites de $64 \times 64$ a $32 \times 32$ mediante average pooling de $2 \times 2$).

<!--en:450419b5-->
Con `batched` para evaluar sin desbordar la memoria, cargamos CIFAR-10, entrenamos `d2l.FeatureCNN` a resolución de $32 \times 32$ con desplazamientos aleatorios de 4 píxeles y verificamos su exactitud de clasificación en el conjunto de prueba:

<!--en:49a641c9-->
### Precisión y exhaustividad

<!--en:64be1072-->
Una única distancia como la FID o la KID confunde dos modos de fallo distintos: *baja fidelidad* (generar imágenes poco realistas fuera del soporte de $p$) y *baja cobertura* (omisión de modos, es decir, no cubrir partes de $p$). :citet:`Kynkaanniemi.Karras.Laine.ea.2019` los separan mediante bolas de $K$ vecinos más cercanos en el espacio de características. Alrededor de cada característica real $\phi(x_i)$, sea $B(\phi(x_i), r_i)$ la bola euclidiana que llega hasta su $K$-ésimo vecino real más cercano; definimos $B(\phi(x'_j), r'_j)$ de manera análoga entre las características generadas (usamos $K = 3$). Entonces:

<!--en:fe8ec8eb-->
La *precisión* es la fracción de muestras generadas que caen dentro del soporte estimado de las características reales, mientras que la *exhaustividad* es la fracción de muestras reales cubiertas por el soporte estimado de las características generadas. Cuando un generador colapsa en una única salida, sus radios $K$-NN $r'_j$ se reducen a cero y llevan la exhaustividad a $0$.

<!--en:a6739e5e-->
### Evaluación de las ejecuciones

<!--en:7ed020bf-->
Evaluamos $n = 4{,}059$ muestras de cada generador, tomadas de su media móvil, frente a los 4059 sprites reservados. Cada generador se evalúa sobre dos realizaciones aleatorias de códigos latentes, de modo que la segunda fila muestra cuánto varía una puntuación cuando solo cambian las muestras. Como cota inferior de referencia, comparamos entre sí dos conjuntos disjuntos de 4059 imágenes de entrenamiento: cualquier distancia entre ellos corresponde a ruido del estimador y, en el caso de la FD, a sesgo de muestra finita. Como la red de características es propia, llamamos FD y $\mathrm{MMD}^2$ a las puntuaciones en lugar de FID y KID; no se pueden comparar con los valores publicados, que además emplean doce veces más muestras. La red troncal no tiene tanh, así que recortamos sus salidas antes de evaluarlas; las dos últimas columnas indican la fracción de valores brutos de píxel por encima de $+1$ y por debajo de $-1$.

<!--en:d3c3cc72-->
Cada conjunto de características se compara con el de los sprites reservados; la primera fila es la cota inferior de referencia.

<!--en:97919362-->
La tabla pone de relieve varias lecciones clave:

<!--en:4e846ab4-->
1. **Cota inferior de referencia real frente a real:** Dos conjuntos disjuntos de $4{,}059$ sprites reales obtienen $\text{FD} \approx 0.2$ (debido al sesgo de muestra finita de la covarianza), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ y una precisión y exhaustividad de $0.95$. Evaluar una segunda realización aleatoria de códigos latentes modifica la FD en $\leq 0.2$.

<!--en:2caff9c3-->
2. **Colapso frente a entrenamiento penalizado:** La rama `NS` sin penalizar, que colapsa, obtiene $\text{FD} \approx 64\text{--}72$ con $\text{recall} = 0.00$ y $\text{precision} \leq 0.07$. Añadir $R_1 + R_2$ reduce la FD en un orden de magnitud ($\sim 3.5\text{--}5.5$) y eleva la precisión a $\sim 0.35\text{--}0.4$ y la exhaustividad a $\sim 0.4$.

<!--en:9afe1c5e-->
3. **Sensibilidad al espacio de características (DCGAN frente a red troncal penalizada):** Aunque la red troncal penalizada produce contornos visualmente más limpios y fondos blancos a $64 \times 64$, la DCGAN de 2015 alcanza valores menores de FD ($\sim 2$) y $\widehat{\mathrm{MMD}}^2$ en las características de nuestro clasificador de CIFAR-10 a $32 \times 32$, donde el submuestreo de $2 \times 2$ suaviza las manchas de alta frecuencia de la DCGAN. Las métricas en el espacio de características siempre reflejan la invariancia y la resolución de la red de características subyacente.

<!--en:ee96e2fa-->
## Interpolación latente y sobreajuste del crítico

<!--en:33782492-->
### Interpolación en el espacio latente

<!--en:b788f25a-->
Para comprobar que el generador ha aprendido una aplicación suave de los códigos latentes a las imágenes, en lugar de memorizar plantillas discretas, interpolamos linealmente entre 64 pares de vectores latentes, $z_t = (1 - t)z_0 + t z_1$ para $t \in [0, 1]$, y comparamos las imágenes generadas $G(z_t)$ con fundidos cruzados píxel a píxel $(1 - t)G(z_0) + t G(z_1)$.

<!--en:2955f868-->
Las interpolaciones latentes intermedias mantienen la misma precisión en características ($\sim 0.35\text{--}0.38$) que las realizaciones aleatorias del generador y cambian de forma y color con suavidad, mientras que los fundidos cruzados píxel a píxel producen dobles exposiciones fantasma cuya precisión cae a la mitad ($\sim 0.18\text{--}0.21$).

<!--en:603b81a4-->
### Sobreajuste del crítico y aumento de datos sin fugas

<!--en:42f4e159-->
Con $1.6\text{M}$ de parámetros y $36{,}538$ sprites de entrenamiento, el crítico ve cada imagen de entrenamiento unas 20 veces a lo largo de 12 000 pasos. Los críticos penalizados muestran una brecha de puntuación muy pequeña entre entrenamiento y reserva (de $+0.02$ a $+0.05$, frente a un margen entre reales y generadas de $\sim 0.7$; ejercicio :exref:`ex_dcgan-scale-free-overfitting-statistic`). Sin embargo, en conjuntos de datos más pequeños o en entrenamientos más largos, la memorización del discriminador puede degradar la FID :cite:`Karras.Aittala.Hellsten.ea.2020`. El remedio habitual, Adaptive Discriminator Augmentation (ADA, :citet:`Karras.Aittala.Hellsten.ea.2020`) y DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`, aplica aumentos invertibles *sin fugas* (en inglés, non-leaking) tanto a las imágenes reales como a las generadas dentro del camino del gradiente (mientras que aumentar solo las imágenes reales, como con nuestros volteos horizontales, entrena al generador para que reproduzca la distribución aumentada; ejercicio :exref:`ex_dcgan-augmentation-leaks`).

<!--en:30ac03ff-->
## Resumen

<!--en:c913f398-->
La arquitectura DCGAN estabiliza el entrenamiento adversarial convolucional con la pérdida logística clásica mediante convoluciones transpuestas y con stride, normalización por lotes, una inicialización de pesos pequeña ($\sigma = 0.02$) y Adam con $\beta_1 = 0.5$. Eliminar la normalización por lotes y los estabilizadores arquitectónicos provoca el colapso completo de la pérdida logística sin penalizar, mientras que añadir penalizaciones de gradiente centradas en cero ($R_1 + R_2$) amortigua los gradientes del crítico en dos órdenes de magnitud y permite entrenar con fiabilidad una red troncal minimalista con remuestreo bilineal. El promedio móvil exponencial de los pesos del generador atenúa aún más las oscilaciones minimax, siempre que se recalibren las estadísticas móviles de la normalización por lotes cuando esta esté presente. Por último, la evaluación cuantitativa de imágenes compara las nubes de características reales y generadas mediante la distancia de Fréchet (:eqref:`eq_gan_fid`), la Kernel Inception Distance (:eqref:`eq_gan_kid`) y la precisión y exhaustividad $K$-NN, siempre calibradas respecto a una cota inferior de muestra finita real frente a real.

<!--en:2294243a-->
## Ejercicios

<!--en:079b218a-->
1. **Peso de la penalización del gradiente y resolución de imagen.** Como $\nabla_x D(x)$ tiene unidades de inverso de longitud, el peso de penalización $\gamma$ depende de la resolución de imagen y del cambio de escala de los píxeles.
    1. Sea $U$ el operador que sobremuestrea una imagen $x$ de $64 \times 64$ a $128 \times 128$ al replicar cada píxel en un bloque de $2 \times 2$, y sea $A$ el que promedia cada bloque de $2 \times 2$ de modo que $D' = D \circ A$ satisfaga $D'(Ux) = D(x)$. Exprese $\|\nabla D'(Ux)\|^2$ en función de $\|\nabla D(x)\|^2$ y halle el peso de penalización $\gamma'$ que hace que la penalización a $128 \times 128$ sea igual a la de $64 \times 64$.
    1. ¿Cómo debe reescalarse $\gamma$ si los valores de los píxeles se normalizan en $[0, 1]$ en lugar de $[-1, 1]$?
    1. Relacione el resultado del apartado (a) con la heurística $\gamma \propto r^2 / B$ (para una resolución $r$ y un tamaño del lote $B$) utilizada en StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020`.
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **Estadísticos de sobreajuste del crítico invariantes a la escala.** Para comparar la memorización del crítico entre funciones objetivo con distintas escalas de puntuación, :citet:`Karras.Aittala.Hellsten.ea.2020` definen

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Demuestre que $r_v$ es invariante frente a transformaciones afines positivas $D \mapsto aD + c$ ($a > 0$), mientras que la diferencia bruta $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ escala con $a$ y $r_t$ depende del desplazamiento $c$.
    1. Para un crítico de emparejamiento invariante a desplazamientos, ¿bajo qué transformaciones de $D$ es invariante $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ y qué valor toma cuando las puntuaciones de entrenamiento y de reserva tienen distribuciones idénticas?
    1. Modifique `train_arm` para que devuelva `net_D` y calcule $r_v$ y $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ sobre 1024 imágenes para cada una de las tres ramas.
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **Sesgo por muestra finita de FID frente a KID.**
    1. Calcule los valores real frente a real de FD y $\widehat{\mathrm{MMD}}^2$ entre dos conjuntos disjuntos de $n$ sprites de entrenamiento para $n \in \{250, 500, 1000, 2000, 4059\}$, con cinco particiones aleatorias en cada caso.
    1. Ajuste una regresión lineal de FD respecto a $1/n$ y extrapole hasta $1/n \to 0$ (:citet:`Chong.Forsyth.2020`). ¿Qué magnitud tiene el sesgo por muestra finita en $n = 500$ y en $n = 4{,}059$?
    1. Repita el ajuste lineal en $1/n$ para el generador `RpGAN + R1 + R2` frente a los sprites de reserva. Dado que la pendiente respecto a $1/n$ depende de la covarianza de las características del generador, explique cómo el sesgo por muestra finita con $n$ pequeño puede invertir la ordenación de dos generadores.
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **Inicialización de pesos y colapso de modos.** ● Defina la diversidad de las muestras como la distancia media entre pares en el espacio de características de las imágenes generadas a partir de `z_show`, dividida entre la distancia media entre pares en el espacio de características de 64 sprites de reserva.
    1. Registre la diversidad de las muestras y $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ cada 500 pasos durante 5000 pasos para la rama `NS` sin penalización, con la inicialización de He según el número de entradas por unidad y con la inicialización $\mathcal{N}(0, \sigma^2)$ para $\sigma \in \{0.01, 0.02, 0.05\}$. ¿Precede el repunte de la norma del gradiente del crítico a la caída de la diversidad?
    1. Repita la ejecución con inicialización según el número de entradas por unidad con tres semillas y mida cuánto varía el paso del colapso de una semilla a otra.
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **Momentos capturados por FID y KID.** ●
    1. Desarrolle la función núcleo cúbica de KID $k(u, v) = (u^\top v / d + 1)^3$ mediante el teorema del binomio para demostrar que la $\mathrm{MMD}^2(p, q)$ poblacional es igual a

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       y, por tanto, compara los tres primeros momentos de la distribución de características.
    1. En 1D ($d = 1$), calcule la FID poblacional y la $\mathrm{MMD}^2$ con función núcleo cúbica entre $p = \mathcal{N}(0, 1)$ y (i) una distribución exponencial desplazada $X - 1$ con $X \sim \textrm{Exp}(1)$ (media $0$, varianza $1$, asimetría $2$), y (ii) la mezcla simétrica $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$).
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **Aumentos de datos sin fugas.** ● Sea $F$ el operador de volteo horizontal y sea $T_\rho r = (1 - \rho)r + \rho\,F_\# r$ la distribución que se obtiene al voltear muestras de $r$ con probabilidad $\rho$.
    1. Cuando solo se voltean las imágenes reales con $\rho = \tfrac12$ (como en `sample_real`), el generador se entrena hacia $T_{1/2} p$. Si una fracción $\alpha$ de los sprites reales mira hacia la izquierda sin un equivalente que mire hacia la derecha, ¿qué fracción de las muestras de un generador óptimo mirará hacia la derecha?
    1. Cuando $T_\rho$ se aplica tanto a las imágenes reales como a las generadas dentro del crítico, use $F^2 = I$ para demostrar que $T_\rho q = T_\rho p \implies q = p$ siempre que $\rho \neq \tfrac12$ (*sin fugas*, :citet:`Karras.Aittala.Hellsten.ea.2020`), mientras que para $\rho = \tfrac12$ cualquier distribución que comparta la densidad simetrizada por volteo de $p$ resulta indistinguible de $p$.
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[Discusiones](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
GAN convolucionales profundas y estabilización arquitectónica<br>**convoluciones transpuestas · convenciones de DCGAN · EMA y recalibración de BatchNorm · red troncal R3GAN sin normalización · FID, KID y precisión/exhaustividad**

<!--en:35b9cdb9-->
::: {.slide title="De vectores planos a imágenes RGB de 64×64"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:a3111a77-->
Los generadores MLP densos (§{sec_basic_gan}) ignoran la localidad 2D y dieron siluetas granulosas de $28 \times 28$; las imágenes RGB de $64 \times 64$ son más exigentes:

<!--en:e10682ad-->
- **Síntesis espacial de alta dimensión:** Una imagen RGB de $64 \times 64$ contiene $3 \times 64 \times 64 = 12{,}288$ valores de píxeles correlacionados generados a partir de una realización aleatoria latente de dimensión $100$, $z \sim \mathcal{N}(0, I_{100})$.

<!--en:53247227-->
- **Conjunto de datos de referencia ($40{,}597$ sprites de Pokémon):** Redimensionados a $64 \times 64$ y escalados a $[-1, 1]$, divididos en $36{,}538$ sprites de entrenamiento y $4{,}059$ sprites de prueba reservados para la evaluación cuantitativa.

<!--en:fc02691c-->
- **Dos preguntas guía:** (1) ¿Sustituyen las penalizaciones de gradiente centradas en cero ($R_1 + R_2$) a BatchNorm y a los estabilizadores arquitectónicos? (2) ¿Cómo evaluar la fidelidad de las imágenes y la cobertura de modos sin una verosimilitud?

<!--en:a24e26c4-->
::: {.slide title="Sobremuestreo espacial mediante convoluciones transpuestas"}

<!--en:b6eae6dc-->
[Duplicación de la resolución]{.kicker}

<!--en:ad1ec1ba-->
- **Jerarquía de duplicación de la resolución:** La etapa 1 ($k = 4, s = 1, p = 0$) proyecta $1 \times 1 \to 4 \times 4$; las etapas 2-5 ($k = 4, s = 2, p = 1$) duplican la anchura espacial en $4 \to 8 \to 16 \to 32 \to 64$.

<!--en:b76a100f-->
- **Trampa del solapamiento en tablero de ajedrez (Odena et al., 2016):** Cuando el tamaño del núcleo $k$ no es divisible por el stride $s$ (p. ej., $k = 3, s = 2$), los píxeles de salida adyacentes reciben recuentos de solapamiento alternos ($2, 1, 2, 1$), lo que produce artefactos en tablero de ajedrez.

<!--en:e453b079-->
::: {.slide title="Arquitectura DCGAN de 2015 y estabilizadores"}

<!--en:fc0cea51-->
[Convenciones arquitectónicas]{.kicker}

<!--en:9fa67d90-->
Radford, Metz y Chintala (2015) estabilizaron la pérdida logística no saturante sin penalización mediante cinco convenciones arquitectónicas:

<!--en:2bac0b35-->
1. **Jerarquía totalmente convolucional:** Sustituir todas las capas de pooling y totalmente conectadas por convoluciones transpuestas en $G$ ($512 \to 256 \to 128 \to 64 \to 3$) y convoluciones con stride en $D$.

<!--en:1a348546-->
2. **Normalización por lotes:** Normalizar las activaciones después de cada convolución *excepto* en la capa de salida del generador y el bloque de entrada del discriminador.

<!--en:fc065211-->
3. **Activaciones, inicialización y Adam:** ReLU + $\tanh$ de salida en $G$; ReLU con fuga ($\text{slope} = 0.2$) en todo $D$; pesos extraídos de $\mathcal{N}(0, 0.02^2)$; Adam con momentum reducido $\beta_1 = 0.5$.

<!--en:e8e90be1-->
::: {.slide title="Implementación de los bloques del generador y del crítico de DCGAN" only="pytorch"}

<!--en:5a2cf839-->
[Construcción del código]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="Implementación de los bloques del generador y del crítico de DCGAN" only="jax"}

<!--en:5a2cf839-2-->
[Construcción del código]{.kicker}

<!--en:2b40cbf8-->
Inicialización de DCGAN: núcleos de $\mathcal{N}(0, 0.02^2)$, escalas de BatchNorm de $\mathcal{N}(1, 0.02^2)$ y medias móviles con decaimiento $0.9$:

<!--en:0a270180-->
::: {.slide title="Implementación de los bloques del generador y del crítico de DCGAN (cont.)" only="jax"}

<!--en:5a2cf839-3-->
[Construcción del código]{.kicker}

<!--en:53de967e-->
El bloque del generador sobremuestrea con una convolución transpuesta; el bloque del crítico submuestrea con una convolución con stride:

<!--en:6859f9b8-->
::: {.slide title="Implementación de los bloques del generador y del crítico de DCGAN (redes)" only="jax"}

<!--en:5a2cf839-4-->
[Construcción del código]{.kicker}

<!--en:ad26929f-->
Al apilar los bloques, un vector latente de dimensión 100 se transforma en una imagen RGB de $64 \times 64$ y de vuelta en una única puntuación:

<!--en:19d942e0-->
::: {.slide title="Promediado de pesos EMA y recalibración de BatchNorm" only="pytorch"}

<!--en:b5f00f5b-->
[Amortiguación de órbitas rotacionales]{.kicker}

<!--en:2bc5bedd-->
Como los iterados de gradiente minimax orbitan alrededor del equilibrio (§{sec_gan_convergence}), su centro de masas se sitúa más cerca de la solución que el último iterado. Por ello se muestrea a partir de una **media móvil exponencial (EMA)** de los parámetros del generador:

<!--en:c4f2d78e-->
- **Parametrización por vida media ($n_{1/2}$ pasos, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  La vida media se fija en $32{,}000$ imágenes ($n_{1/2} = 125$ pasos con tamaño del lote $256$; $500$ pasos con tamaño del lote $64$).

<!--en:9d2a1a2b-->
- **Trampa: estadísticas de BatchNorm obsoletas:** Copiar los búferes de media y varianza móviles de la red activa no concuerda con los pesos promediados $\bar{\theta}$. Tras el entrenamiento, se ejecutan $100$ lotes nuevos hacia adelante en modo `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) para recalibrar los búferes de BatchNorm para $\bar{\theta}$.

<!--en:a2c4041d-->
::: {.slide title="Promediado de pesos EMA y recalibración de BatchNorm" only="jax"}

<!--en:b5f00f5b-2-->
[Amortiguación de órbitas rotacionales]{.kicker}

<!--en:2bc5bedd-2-->
Como los iterados de gradiente minimax orbitan alrededor del equilibrio (§{sec_gan_convergence}), su centro de masas se sitúa más cerca de la solución que el último iterado. Por ello se muestrea a partir de una **media móvil exponencial (EMA)** de los parámetros del generador:

<!--en:c4f2d78e-2-->
- **Parametrización por vida media ($n_{1/2}$ pasos, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  La vida media se fija en $32{,}000$ imágenes ($n_{1/2} = 125$ pasos con tamaño del lote $256$; $500$ pasos con tamaño del lote $64$).

<!--en:9d2a1a2b-2-->
- **Trampa: estadísticas de BatchNorm obsoletas:** Copiar los búferes de media y varianza móviles de la red activa no concuerda con los pesos promediados $\bar{\theta}$. Tras el entrenamiento, se ejecutan $100$ lotes nuevos hacia adelante en modo `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) para recalibrar los búferes de BatchNorm para $\bar{\theta}$.

<!--en:b432368a-->
::: {.slide title="Promediado de pesos EMA y recalibración de BatchNorm (cont.)" only="jax"}

<!--en:b5f00f5b-3-->
[Amortiguación de órbitas rotacionales]{.kicker}

<!--en:d80c2dfa-->
`average` es una única actualización compilada: desplaza cada parámetro de la copia hacia el modelo activo y copia el resto del estado, como las estadísticas de BatchNorm:

<!--en:93e63b94-->
::: {.slide title="Resultados del entrenamiento de DCGAN en sprites de Pokémon"}

<!--en:14bf9eab-->
[Modelo de referencia de 20 épocas]{.kicker}

<!--en:7beed333-->
Entrenar DCGAN durante $20$ épocas ($2{,}840$ pasos con tamaño del lote $256$, $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$) con la pérdida logística clásica no saturante produce sprites reconocibles y diversos:

<!--en:3169b1fd-->
- **Inspección visual:** Los sprites generados muestran siluetas y paletas de colores diversas sobre fondos blancos, aunque con texturas manchadas de alta frecuencia.

<!--en:d0193b27-->
- **Pérdida del crítico por debajo del equilibrio:** Aunque `loss_D` ($\sim 0.25\text{--}0.45$) permanece muy por debajo del nivel de acierto al azar $2\log 2 \approx 1.39$, la normalización por lotes y la inicialización $\mathcal{N}(0, 0.02^2)$ evitan el colapso de modos.

<!--en:ae811728-->
::: {.slide title="¿Por qué eliminar BatchNorm? La red troncal minimalista de R3GAN"}

<!--en:9ca574c2-->
[De las heurísticas a los objetivos penalizados]{.kicker}

<!--en:3f445209-->
- **¿Por qué eliminar BatchNorm con $R_1 + R_2$?** La normalización por lotes acopla todas las muestras de un minilote, lo que invalida los gradientes de entrada independientes por muestra $\nabla_{x_i} D(x_i)$ penalizados por $R_1$ y $R_2$.

<!--en:c1c99b0b-->
- **Arquitectura minimalista sin normalización (inspirada en R3GAN, Huang et al., 2024):**
  - **Remuestreo bilineal + convoluciones de $3 \times 3$:** Sustituye las convoluciones transpuestas y con stride de $4 \times 4$ para evitar artefactos en tablero de ajedrez.
  - **Sin capas de normalización ni $\tanh$ de salida:** Tanto $G$ ($2.8\text{M}$ de parámetros, a partir de una constante aprendida de $4 \times 4 \times 128$ + $z$ proyectado) como $D$ ($1.6\text{M}$ de parámetros) usan ReLU con fuga ($\text{slope} = 0.2$) con inicialización de He según el número de entradas por unidad $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$.

<!--en:b461d260-->
::: {.slide title="Implementación del generador sin normalización" layout="tight"}

<!--en:ccb020e5-->
[Arquitectura del código]{.kicker}

<!--en:49cc584e-->
- **Etapa inicial de 4×4 + 4 etapas bilineales:** Concatena un tensor constante aprendido de $4 \times 4 \times 128$ con un vector latente proyectado y sobremuestrea mediante remuestreo bilineal + convoluciones de $3 \times 3$ + ReLU con fuga:

<!--en:dc0074ae-->
::: {.slide title="Implementación del generador sin normalización (código)" layout="tight"}

<!--en:ccb020e5-2-->
[Arquitectura del código]{.kicker}

<!--en:2940236e-->
::: {.slide title="Implementación del crítico sin normalización" layout="tight"}

<!--en:ccb020e5-3-->
[Arquitectura del código]{.kicker}

<!--en:66aaa1ab-->
- **Filas independientes por lote:** Refleja a $G$ con cuatro etapas de convolución de $3 \times 3$, ReLU con fuga y submuestreo bilineal hasta un mapa de características $\phi(x)$ de $4 \times 4$ sin BatchNorm:

<!--en:6259aa2e-->
::: {.slide title="Implementación del crítico sin normalización (código)" layout="tight"}

<!--en:ccb020e5-4-->
[Arquitectura del código]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="Ablación controlada del objetivo en tres ramas"}

<!--en:0663da23-->
[Diseño experimental]{.kicker}

<!--en:32e84cac-->
Se entrena la red troncal sin normalización tres veces a partir de pesos iniciales idénticos (Adam $\beta_1 = 0$, $\beta_2 = 0.99$, $\text{lr} = 2 \times 10^{-4}$, tamaño del lote $64$, volteos horizontales, vida media de EMA de $500$ pasos), cambiando un solo componente del objetivo cada vez:

<!--en:8162d4c0-->
| Rama experimental | Pérdida del crítico $L(D)$ | Penalización del gradiente $\frac{\gamma}{2}(R_1 + R_2)$ | Pasos de entrenamiento | Hipótesis evaluada |

<!--en:fa0fcd32-->
| **`NS`** | Logística clásica (`gan_loss_D`) | $\gamma = 0$ (ninguna) | $6{,}000$ | ¿Se entrena la red troncal básica sin BatchNorm ni penalizaciones? |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | Logística clásica (`gan_loss_D`) | $\gamma = 10$ | $12{,}000$ | ¿Sustituyen las penalizaciones centradas en cero $R_1 + R_2$ a BatchNorm? |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | Emparejamiento relativista (`rpgan_loss_D`) | $\gamma = 10$ | $12{,}000$ | ¿Mejora la ordenación por pares a la pérdida logística clásica penalizada? |

<!--en:01dba6a4-->
::: {.slide title="Pendiente del crítico, exactitud por pares y pesos de ordenación" layout="tight"}

<!--en:2b547e79-->
[Trazas de dinámica de entrenamiento]{.kicker}

<!--en:b0b9dd59-->
Registrar $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, la exactitud de ordenación por pares $\hat{P}(D(x) > D(x'))$ y el peso de ordenación relativista $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ cada $250$ pasos explica por qué colapsa la ejecución sin penalizar:

<!--en:dd7363ec-->
- **Pendiente del crítico ($\mathbb{E}_x\|\nabla_x D\|^2$, izquierda):** Sin $R_1 + R_2$, la norma del gradiente del crítico sube $100\times$ más ($1\text{--}8$ frente a $\sim 0.01$ en ambas ramas penalizadas).

<!--en:273f7849-->
- **Exactitud frente a peso de ordenación (centro y derecha):** Los tres críticos ordenan correctamente $> 90\%$ de los pares, por lo que la exactitud de ordenación por sí sola no avisa del colapso. Sin embargo, el crítico sin penalizar empuja $w_{\mathrm{Rp}}$ por debajo de $0.15$, mientras que los críticos penalizados mantienen un pequeño margen de logits ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, diferencia mediana $\approx 0.7$).

<!--en:b8b95539-->
::: {.slide title="Comparación visual: las penalizaciones evitan el colapso"}

<!--en:2112c738-->
[Cuadrículas de sprites generados]{.kicker}

<!--en:21457778-->
Evaluación de los cuatro generadores EMA sobre los mismos $64$ vectores latentes `z_show`:

<!--en:89c9a9fc-->
- Sin BatchNorm ni $R_1 + R_2$, la rama `NS` sin penalizar colapsa por completo hacia una textura gris uniforme, mientras que ambas ramas penalizadas (`NS + R1 + R2` y `RpGAN + R1 + R2`) producen siluetas de sprites nítidas y diversas sobre fondos blancos limpios.

<!--en:c6e73c89-->
::: {.slide title="Evaluación en el espacio de características: FID y KID" layout="tight"}

<!--en:f0159241-->
[Métricas cuantitativas de calidad]{.kicker}

<!--en:54199155-->
Para comparar generadores de forma cuantitativa, se proyectan las imágenes reales y generadas mediante un extractor de características preentrenado $\phi(x) \in \mathbb{R}^d$ y se calculan distancias en forma cerrada entre sus distribuciones de características:

<!--en:24f70f07-->
- **Distancia de Fréchet Inception (FID; Heusel et al., 2017):** Ajusta gaussianas $\mathcal{N}(\mu_p, \Sigma_p)$ y $\mathcal{N}(\mu_q, \Sigma_q)$ a las características reales y generadas y calcula su distancia $W_2$ al cuadrado:
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  Captura los dos primeros momentos; presenta un sesgo positivo de covarianza de orden $O(1/n)$ en muestras finitas.

<!--en:cd71c20c-->
- **Kernel Inception Distance (KID; Bińkowski et al., 2018):** Estimador insesgado $\widehat{\mathrm{MMD}}^2$ con núcleo polinómico cúbico $k(u, v) = (u^\top v / d + 1)^3$ (compara hasta los momentos de orden 3; insesgado para cualquier tamaño muestral $n$).

<!--en:1b1c670f-->
::: {.slide title="Evaluación en el espacio de características: FID y KID (código)" layout="tight"}

<!--en:f0159241-2-->
[Métricas cuantitativas de calidad]{.kicker}

<!--en:787c5433-->
::: {.slide title="Fidelidad frente a cobertura: precisión y exhaustividad k-NN" layout="tight"}

<!--en:20d5e8e3-->
[Estimación del soporte con k-NN]{.kicker}

<!--en:bd718e29-->
Una única distancia como la FID o la KID confunde la **baja fidelidad de las muestras** (artefactos poco realistas) con la **baja cobertura de modos** (omisión de modos). Kynkäänniemi et al. (2019) los separan mediante bolas de $K$ vecinos más cercanos ($K = 3$) en el espacio de características:

<!--en:0b363998-->
- Alrededor de cada característica real $\phi(x_i)$, trazar la bola euclidiana $B(\phi(x_i), r_i)$ que llega hasta su $K$-ésimo vecino real más cercano; definir $B(\phi(x'_j), r'_j)$ de forma análoga entre las características generadas:
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- Cuando un generador colapsa en una única salida, sus radios $r'_j \to 0$, lo que lleva a **$\mathrm{recall} \to 0$**.

<!--en:b718d984-->
::: {.slide title="Fidelidad frente a cobertura: precisión y exhaustividad k-NN (código)" layout="tight"}

<!--en:20d5e8e3-2-->
[Estimación del soporte con k-NN]{.kicker}

<!--en:e5215078-->
::: {.slide title="Evaluación de ejecuciones respecto a la cota real frente a real" layout="tall-output"}

<!--en:8ac029fe-->
[Evaluación de 4059 sprites]{.kicker}

<!--en:5bed6823-->
Con características de 128 dimensiones del clasificador de CIFAR-10 de 3 bloques `FeatureCNN` (sprites de $64 \times 64$ reducidos a $32 \times 32$ mediante average pooling), se evalúan $n = 4{,}059$ muestras generadas frente a los $4{,}059$ sprites reservados en dos realizaciones latentes independientes:

<!--en:03af1577-->
- **1. Cota inferior real frente a real:** Dos conjuntos reales disjuntos obtienen $\mathrm{FD} \approx 0.18$ (sesgo de muestra finita de la covarianza), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ y precisión/exhaustividad de $0.95$.

<!--en:b563e641-->
::: {.slide title="Evaluación de ejecuciones respecto a la cota real frente a real (cont.)"}

<!--en:8ac029fe-2-->
[Evaluación de 4059 sprites]{.kicker}

<!--en:335de6ba-->
- **2. Colapso frente a ramas penalizadas:** La rama `NS` sin penalizar obtiene $\mathrm{FD} \approx 64\text{--}72$ con $\mathrm{recall} = 0.00$; añadir $R_1 + R_2$ reduce la FD diez veces ($\sim 3.5\text{--}5.5$) y restablece la precisión en $\sim 0.35\text{--}0.4$ y la exhaustividad en $\sim 0.4$.

<!--en:2da0588a-->
- **3. Invariancia de la red de características:** Como el pooling de $2 \times 2$ hacia `FeatureCNN` de $32 \times 32$ suaviza las manchas de alta frecuencia de la DCGAN, esta obtiene la FD más baja ($\sim 2.0$) pese a presentar más manchas a $64 \times 64$.

<!--en:db5473ce-->
::: {.slide title="Interpolación en el espacio latente frente a fundidos píxel a píxel"}

<!--en:76209c44-->
[Prueba de suavidad de la variedad]{.kicker}

<!--en:59b3813b-->
Para comprobar que `RpGAN + R1 + R2` aprende una variedad suave de imágenes en lugar de memorizar plantillas discretas, se interpola linealmente entre $64$ pares de códigos latentes, $z_t = (1 - t)z_0 + t z_1$ ($t \in [0, 1]$), y se compara $G(z_t)$ con fundidos cruzados píxel a píxel $(1 - t)G(z_0) + t G(z_1)$:

<!--en:97326296-->
- **Transiciones sobre la variedad:** Los pasos latentes intermedios mantienen toda la precisión 3-NN en características del generador ($\sim 0.35\text{--}0.38$) y cambian de forma y color con suavidad, sin saltos discretos.

<!--en:542afbe6-->
- **Fundidos fuera de la variedad:** Las mezclas píxel a píxel generan dobles exposiciones fantasma cuya precisión en características cae a la mitad ($\sim 0.18\text{--}0.21$).

<!--en:f14e1a83-->
::: {.slide title="Sobreajuste del crítico y aumento de datos sin fugas"}

<!--en:3573544c-->
[Riesgo de generalización con pocos datos]{.kicker}

<!--en:d16ea3fa-->
- **Riesgo de sobreajuste en conjuntos pequeños:** Con $R_1 + R_2$, la brecha del crítico entre entrenamiento y reserva se mantiene mínima ($+0.02\text{--}0.05$) en $36{,}538$ sprites, pero los conjuntos de datos más pequeños requieren aumento de datos para evitar la memorización del crítico.

<!--en:d5350e55-->
- **Por qué aumentar solo las imágenes reales produce fugas:** Aplicar un volteo aleatorio $T_\rho$ solo a las imágenes reales entrena a $G$ para reproducir $T_\rho p$ (genera copias orientadas a la derecha de sprites que solo miran a la izquierda).

<!--en:791eb4be-->
- **Aumento sin fugas (ADA / DiffAugment):** Aplicar una transformación invertible $T_\rho$ ($\rho \neq \frac{1}{2}$) **tanto** a las imágenes reales como a las generadas dentro de $D$, de modo que $T_\rho q = T_\rho p \implies q = p$.

<!--en:1d3250fe-->
::: {.slide title="Repaso de conceptos: convoluciones, métricas y volteos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8bc0297f-->
Comprobar la comprensión de las arquitecturas GAN convolucionales y las métricas de evaluación:

<!--en:9738d455-->
1. **Escalado de $\gamma$ con la resolución:** Se sobremuestrea una imagen $x$ de $64 \times 64$ a $128 \times 128$ al replicar cada píxel en un bloque de $2 \times 2$ ($Ux$), y un crítico $D'(Ux) = D(x)$ de $128 \times 128$ vuelve a promediar cada bloque de $2 \times 2$. ¿Cómo se compara $\|\nabla D'(Ux)\|^2$ con $\|\nabla D(x)\|^2$, y cómo debe escalar $\gamma'$ con la resolución $r$ para mantener invariante la penalización?

<!--en:1fc8339e-->
2. **Diagnóstico de modos de fallo a partir de la precisión y la exhaustividad:** El generador A alcanza $(\text{precision}, \text{recall}) = (0.78, 0.01)$, mientras que el generador B alcanza $(\text{precision}, \text{recall}) = (0.12, 0.68)$. ¿Qué modo de fallo presenta cada generador?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b2c4dafe-->
1. Como cada píxel de $x$ se reparte entre $4$ píxeles de $Ux$ con peso $\frac{1}{4}$ cada uno, $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$. Para mantener invariante la penalización al duplicar la resolución, el peso debe cuadruplicarse: **$\gamma' = 4\gamma \propto r^2$**.

<!--en:8e071ade-->
2. El **generador A** tiene alta precisión pero una exhaustividad casi nula: sufre **colapso de modos** (emite muestras realistas de solo uno o unos pocos modos). El **generador B** tiene baja precisión pero alta exhaustividad: cubre ampliamente el soporte de los datos, pero produce muchas **imágenes atípicas ruidosas o de baja fidelidad**.

<!--en:ffd482b1-->
::: {.slide title="Repaso de conceptos: convoluciones, métricas y volteos (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1d3a1a7c-->
3. **Volteos horizontales con fugas:** Una fracción $\alpha$ de los sprites reales mira hacia la izquierda sin contraparte orientada a la derecha, mientras que todos los demás sprites son simétricos por reflexión. Si solo las imágenes reales de entrenamiento se voltean con probabilidad $\frac{1}{2}$, ¿qué fracción de las muestras generadas por un generador óptimo mirará hacia la derecha?

<!--en:23db34b8-->
**Respuesta:**

<!--en:9731ed3c-->
3. El generador reproduce la distribución simetrizada por volteo $T_{1/2}p$, en la que la mitad de la masa asimétrica $\alpha$ orientada a la izquierda se voltea hacia la derecha; así, una fracción **$\alpha / 2$** de las muestras generadas mirará hacia la derecha.

<!--en:4ae564a6-->
::: {.slide title="Resumen: GAN convolucionales y evaluación de imágenes"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:c1d616dd-->
- **De las heurísticas de DCGAN a R3GAN:** El remuestreo bilineal junto con convoluciones de $3 \times 3$ elimina los patrones en tablero de ajedrez de las convoluciones transpuestas, mientras que prescindir de BatchNorm mantiene independientes las filas del lote para calcular penalizaciones de gradiente $R_1 + R_2$ exactas por muestra.

<!--en:98821b57-->
- **Promedio móvil exponencial (EMA) de pesos:** Suaviza las órbitas rotacionales minimax ($\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$); requiere $100$ pasadas nuevas en modo `train()` para recalibrar los búferes de BatchNorm cuando está presente.

<!--en:abe10f69-->
- **Métricas complementarias en características:** Calibrar la **FID** frente a la cota inferior $+O(1/n)$ real frente a real, usar la **KID** para comparaciones insesgadas con $n$ finito e informar la **precisión y exhaustividad $K$-NN** para separar la fidelidad de la cobertura de modos.
