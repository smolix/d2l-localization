<!--en:15ae8a37-->
# Difusión latente y Transformers

<!--en:d62ada5c-->
Al ejecutar un modelo de difusión directamente en el espacio de píxeles, la red de eliminación de ruido se evalúa en cada píxel en cada paso de muestreo. Mientras que las imágenes en escala de grises de $28 \times 28$ contienen solo $784$ valores, una fotografía RGB de $512 \times 512$ contiene $786{,}432$ y, como mostró la :numref:`subsec_diffusion-design-space-scales`, la mayoría de estas dimensiones de alta frecuencia recogen texturas finas imperceptibles. La *difusión latente* :cite:`Rombach.Blattmann.Lorenz.ea.2022` separa la compresión perceptual de la generación semántica: un autocodificador variacional comprime primero cada imagen en una cuadrícula espacial de *latentes* de menor dimensión, y el modelo de difusión se entrena y muestrea en este espacio latente con una fracción de las operaciones de punto flotante por paso; el decodificador solo se ejecuta una vez por muestra generada.

<!--en:7c154fd2-->
Un segundo cambio arquitectónico sustituye la U-Net convolucional por un *Diffusion Transformer* (DiT) :cite:`Peebles.Xie.2023` que procesa la imagen o la cuadrícula latente como una secuencia de tokens de parches (en inglés, patches) modulados mediante normalización adaptativa de capa (`adaLN-Zero`). En esta sección entrenamos un autocodificador convolucional con regularización KL en Fashion-MNIST, ejecutamos flow matching de velocidad sobre sus latentes de $7 \times 7 \times 4$, diagnosticamos el compromiso entre la distorsión del decodificador y la modelabilidad de los latentes :cite:`Dieleman.2025` y comparamos las redes troncales (en inglés, backbones) U-Net y DiT a distintas escalas de cómputo.

<!--en:6a9d3aa9-->
## Compresión perceptual

<!--en:f46e8f27-->
### El costo de los píxeles

<!--en:90d14b59-->
Cada paso de muestreo evalúa la red sobre la imagen completa. Una convolución aplica su núcleo (en inglés, kernel) en cada píxel, por lo que el costo de una U-Net crece con el número de píxeles; la atención compara cada posición con todas las demás, de modo que su costo crece con el cuadrado de ese número. Una imagen en color de $512 \times 512$ contiene $512 \cdot 512 \cdot 3 = 786{,}432$ números, y un muestreador de cincuenta pasos pasa por cada uno de ellos cincuenta veces. La mayoría de estos números describen detalles. Escribamos una imagen en una base de Fourier: el número de frecuencias hasta $k$ ciclos por imagen crece como $k^2$, por lo que la mayoría de las coordenadas corresponden a frecuencias finas; además, en la :numref:`subsec_diffusion-design-space-scales` la potencia de las imágenes de Fashion-MNIST cayó tres órdenes de magnitud al pasar de uno a catorce ciclos por imagen. Esas numerosas coordenadas finas concentran muy poca potencia de la imagen.

<!--en:eab3eae3-->
La teoría de tasa-distorsión nos da el vocabulario para decidir qué descartar: para cada nivel de distorsión, la función de tasa-distorsión indica el menor número de bits por imagen que necesita un código (:numref:`subsec_mdl-rate-distortion`). Qué bits echa en falta un observador es una cuestión sobre las personas, no sobre el error cuadrático, y :citet:`Rombach.Blattmann.Lorenz.ea.2022` la respondieron mediante la observación: un modelo de verosimilitud de imágenes naturales gasta la mayor parte de sus bits en el extremo de baja distorsión de la curva, en detalles que nadie percibe. Por eso dejan esta *compresión perceptual* en manos de un autocodificador y reservan la *compresión semántica*, el modelado de lo que muestra la imagen, para el modelo de difusión. El autocodificador de Stable Diffusion lleva una imagen de $512 \times 512 \times 3$ a un latente de $64 \times 64 \times 4$, es decir, 48 veces menos números. Cada paso de difusión opera sobre el latente, y el decodificador se ejecuta una sola vez por muestra.

<!--en:147e8a54-->
¿Qué hace que un latente sea bueno? Debe conservar suficiente información para que el decodificador restaure la imagen y, al mismo tiempo, resultar fácil de aprender para el modelo de difusión, y ambos requisitos tiran en direcciones opuestas: un latente que almacenara todos los píxeles reconstruiría a la perfección, pero sería tan difícil de modelar como los propios píxeles. :citet:`Dieleman.2025` nombra las tres magnitudes de este compromiso. La *tasa* es cuántos números tiene el latente, la *distorsión* es cuánto pierde el decodificador y la *modelabilidad* es lo bien que funciona un modelo generativo sobre los latentes. Nuestro autocodificador lleva 784 números a una cuadrícula de $7 \times 7$ con cuatro canales, una tasa de 196 números (:numref:`fig_diffusion-latent-pipeline`).

<!--en:77f4f66a-->
![Difusión latente. El codificador lleva una imagen a un latente más pequeño, el modelo de difusión se entrena y muestrea sobre latentes, y el decodificador devuelve el latente muestreado al espacio de imágenes. Arriba: el autocodificador de esta sección, de $28 \times 28 \times 1$ (784 números) a $7 \times 7 \times 4$ (196). Abajo: el de Stable Diffusion, de $512 \times 512 \times 3$ (786 432) a $64 \times 64 \times 4$ (16 384).](../img/mdl-diffusion-latent-pipeline.svg)

<!--en:add4c25c-->
### El autocodificador

<!--en:e8fc9287-->
La modelabilidad es la menos evidente de las tres, así que precisemos qué necesita un modelo de difusión de un latente. Necesita una escala conocida frente a la cual calibrar el ruido de la trayectoria gaussiana; ausencia de valores atípicos (en inglés, outliers) aislados; y que latentes cercanos se decodifiquen en imágenes similares, de modo que un latente ligeramente erróneo siga produciendo una imagen verosímil. Un autocodificador entrenado solo para reconstruir no garantiza nada de esto. Nada le impide almacenar sus códigos a una escala de mil, ni decodificar dos códigos vecinos en un zapato y una camisa.

<!--en:d40c20e7-->
El autocodificador variacional :cite:`Kingma.Welling.2014` ofrece un remedio para los tres requisitos. El codificador produce una media $\boldsymbol\mu$ y una desviación estándar $\mathbf{s}$ para cada uno de los 196 números latentes, el latente se muestrea como $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ con $\boldsymbol\xi$ de distribución normal estándar y el decodificador lleva $\mathbf{z}$ a una reconstrucción $\hat{\mathbf{x}}$. La pérdida suma al error de reconstrucción un término que acerca cada número latente a una distribución normal estándar:

<!--en:b35f2e80-->
La suma es la divergencia de Kullback-Leibler $D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2)) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$, el término de la cota inferior de la evidencia (:numref:`sec_mdl-latent-em-elbo`), y $\beta$ es su peso (no el $\beta_k$ de la programación del ruido). Evaluada frente a las tres necesidades, la pérdida hace dos cosas. Acercar cada $\mu_j$ a cero y cada $s_j$ a uno fija la escala y penaliza los valores atípicos. Muestrear $\mathbf{z}$ con ruido de magnitud $\mathbf{s}$ durante el entrenamiento expone al decodificador a códigos que varían aproximadamente en $\mathbf{s}$, de modo que aprende a decodificarlos de forma parecida, lo que satisface la tercera necesidad.

<!--en:e4dd6f0c-->
En qué medida ocurre esto depende de $\beta$. Con $\beta = 10^{-4}$, nuestra elección, domina la reconstrucción. Con este peso, el término KL fija la escala e impide que el ruido del codificador colapse a cero, pero es demasiado débil para hacer que latentes vecinos se decodifiquen de forma similar. No es evidente si eso importa, y lo mediremos más adelante.

<!--en:64af9974-->
Los autocodificadores de los sistemas grandes añaden más elementos. Por lo general se han entrenado con un crítico que puntúa parches de imagen y con una pérdida perceptual, porque el error cuadrático promedia texturas verosímiles y las vuelve borrosas (:numref:`sec_gan_beyond`); un autocodificador grande reciente, ViTok-v2, prescindió del crítico en favor de una pérdida perceptual fija al aumentar de escala :cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`. El nuestro no necesita ninguno de los dos, ya que conserva una cuarta parte de los números de una imagen pequeña en escala de grises sobre fondo negro, mientras que el de Stable Diffusion conserva una cuadragésima octava parte de una fotografía. Otros autocodificadores cuantizan el latente en tokens discretos :cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`, lo que produce un código acotado sin escala que calibrar y el tipo de entrada con el que trabaja la difusión enmascarada (:numref:`sec_diffusion-discrete`).

<!--en:e00a796f-->
Nuestro autocodificador apila los bloques residuales de la U-Net, sin embedding, con anchuras de 64 y 128; su codificador reduce a la mitad la resolución dos veces hasta obtener una cuadrícula de $7 \times 7$ con una media y un logaritmo de la varianza por canal latente, y el decodificador reproduce la estructura de forma simétrica.

<!--en:2e80b005-->
Lo entrenamos durante 20 000 actualizaciones con `d2l.train_regression` de la :numref:`sec_diffusion-denoising`, que ejecuta Adam sobre una pérdida y devuelve el modelo entrenado, una media móvil de sus pesos y las pérdidas. La tasa de aprendizaje decae hasta cero siguiendo un coseno, de modo que los pesos finales no necesitan promediado. Una advertencia sobre el costo antes de empezar: esta sección entrena dos autocodificadores y catorce modelos de difusión durante 20 000 actualizaciones cada uno; en una RTX 4090 el cuaderno completo tarda alrededor de una hora y media, y mucho más en una CPU.

<!--en:1cc1ca62-->
La primera fila muestra ocho imágenes de prueba y la segunda, la salida del decodificador para sus medias latentes.

<!--en:97f0e3e5-->
Las reconstrucciones apenas se distinguen de las originales. Para medirlas usamos la distancia de Fréchet (FD) de la :numref:`sec_diffusion-images`, es decir, la distancia entre distribuciones gaussianas ajustadas a las características que un pequeño clasificador, `d2l.FeatureCNN`, extrae de dos conjuntos de imágenes. Dos conjuntos de imágenes reales también difieren por azar, así que imprimimos la FD entre dos conjuntos disjuntos de 5000 imágenes de prueba como *suelo* (en inglés, floor). Todas las FD de esta sección usan 5000 imágenes; con 1000, el suelo es unas cinco veces mayor (:numref:`subsec_diffusion-fd-reference`).

<!--en:1e0ba686-->
Con `fd`, codificamos y decodificamos ahora por lotes (en inglés, batches) las 5000 imágenes de prueba restantes `X_test[5000:]` para medir tanto el error cuadrático de reconstrucción por píxel como la distancia de Fréchet de reconstrucción `fd_rec`:

<!--en:03882441-->
Las reconstrucciones obtienen una FD de 0.6 a 0.8 frente al suelo de 0.17, con un error cuadrático de aproximadamente 0.004 por píxel. Esta es la distorsión del autocodificador, y es también la puntuación de un modelo latente perfecto: si el modelo de difusión muestreara latentes exactamente tal como los produce el codificador, el decodificador los convertiría en reconstrucciones, salvo por el pequeño ruido del codificador. Cada modelo latente que veremos a continuación se interpreta frente a esta cifra. Se trata de una referencia y no de una cota inferior, por un motivo que mostrará la prueba de perturbación más adelante.

<!--en:960b0453-->
Codificamos una sola vez el conjunto de entrenamiento e imprimimos la desviación estándar de los latentes, la media de $\mathbf{s}$ del codificador y el exceso de curtosis de todos los valores latentes, que es cero para una distribución normal y grande cuando unos pocos valores quedan muy alejados.

<!--en:d619b862-->
Los latentes tienen una desviación estándar ligeramente inferior a uno, así que los multiplicamos por un factor $c$ de aproximadamente 1.05, lo que los lleva a la varianza unitaria del ruido de la trayectoria; además, el exceso de curtosis es cercano a cero o negativo, por lo que no hay colas pesadas. Dos de las tres necesidades quedan cubiertas. La desviación estándar del codificador es de 0.02 a 0.03, de modo que durante el entrenamiento el decodificador vio cada código difuminado en alrededor de un 3 % de la dispersión de los latentes, y casi nunca en más de una décima parte. La tercera necesidad, que los latentes ligeramente erróneos se decodifiquen en imágenes verosímiles, es la que este término KL débil no proporciona.

<!--en:8aa0cf44-->
## Difusión en el espacio latente

<!--en:5c74e200-->
### La misma regresión sobre latentes

<!--en:a0951d82-->
Con el autocodificador fijo, lo único que cambia son los datos, y ese es el
atractivo del enfoque: todo lo construido en las secciones anteriores sigue
siendo válido. Cada lote extrae los latentes de 128 imágenes de
entrenamiento, $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot
\boldsymbol\xi)$, recién muestreados de la distribución del codificador, tal
como hacen :citet:`Rombach.Blattmann.Lorenz.ea.2022`. Entrenamos sobre la
trayectoria lineal de la :numref:`sec_diffusion-gaussian-paths`: formamos
$\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$ y ajustamos
mediante regresión la salida de la red a la velocidad
$\boldsymbol\epsilon - \mathbf{z}_0$.

<!--en:b9148a39-->
El factor de escala importa porque la trayectoria mezcla los datos con ruido
de varianza unitaria. Unos latentes con una desviación estándar de cinco
desplazarían el log-SNR en cada instante en $\log 25$ (ejercicio
:exref:`ex_latent-scale-factor`), y por esa razón Stable Diffusion multiplica
sus latentes por 0.18215. La red es la U-Net de la
:numref:`sec_diffusion-images` con cuatro canales de entrada y cuatro de
salida, y una misma `loss_fn` sirve tanto para imágenes como para latentes.

<!--en:72605a81-->
Como referencia, entrenamos la misma U-Net sobre píxeles. Ambas ejecuciones
constan de 20 000 actualizaciones, el doble del presupuesto de la
:numref:`sec_diffusion-samplers`, porque los Transformers que veremos más
adelante requieren entrenamientos más largos y este modelo en píxeles también
sirve como referencia para ellos.

<!--en:cda5c60c-->
`sample` genera 5000 muestras a partir de ruido fijo con 50 pasos de Euler
mediante `d2l.ode_sample` (:numref:`sec_diffusion-integration`), mientras que
`decode` deshace el factor de escala y decodifica los latentes. La primera
fila contiene muestras del modelo de píxeles; la segunda, muestras
decodificadas del modelo latente.

<!--en:ad554a23-->
Ambas filas muestran prendas reconocibles. El modelo latente obtiene una FD
cercana a 2 (de 2.0 a 2.2), frente a aproximadamente 1.5 del modelo de
píxeles. Ambos son incondicionales, al igual que todos los modelos de esta
sección, por lo que ninguno puede compararse con el valor de 0.8 condicional
a la clase de la :numref:`sec_diffusion-images`.

<!--en:f3f6c787-->
¿Qué ahorró el modelo latente? `train_step_gflops` cuenta las operaciones de
punto flotante de un paso de entrenamiento (pasada hacia adelante y hacia
atrás sobre 128 entradas) en miles de millones (GFLOP).

<!--en:139c4f5e-->
Al evaluar `train_step_gflops` en la U-Net latente de cuatro canales
(`latent_shape`) y en la U-Net de píxeles de un solo canal (`image_shape`),
comparamos directamente su costo aritmético por paso:

<!--en:5aa239c7-->
La U-Net latente necesita alrededor de una docena de GFLOP por paso; la U-Net de píxeles, unos

<!--en:b90c7543-->
200. Cada evaluación de la red latente, tanto en el entrenamiento como en cada
paso de muestreo, cuesta menos de una décima parte de las operaciones.

<!--en:b4719f82-->
### Tolerancia del decodificador y error del modelo

<!--en:b66ef335-->
Así pues, el modelo latente es mucho más barato y algo peor: su FD es
aproximadamente 1.4 veces la del modelo de píxeles y alrededor del triple de
la de las reconstrucciones. En los términos de Dieleman, una tasa de 196
números conllevó una distorsión de 0.6 a 0.8, y la distancia desde ahí hasta
las muestras mide la modelabilidad. ¿De dónde procede esa brecha? Se perfilan
dos posibles causas. El modelo latente podría generar latentes distintos de
los del codificador, lo que constituiría su propio error. O bien podría
generar latentes apenas desviados, que un decodificador entrenado con códigos
desplazados en torno a un 3 % de la dispersión acabaría convirtiendo en malas
imágenes. El término KL débil hace plausible esta segunda causa.

<!--en:aa30e078-->
Para distinguir entre ambas causas, construimos un decodificador que tolere
códigos erróneos, comprobamos que lo hace y luego entrenamos modelos latentes
sobre sus latentes. Si la intolerancia provoca la brecha, sus muestras
deberían acercarse a las reconstrucciones. El candidato es un segundo
autocodificador, entrenado con un peso KL diez veces mayor. La comprobación
consiste en decodificar latentes alterados a propósito: las medias latentes
de las otras 5000 imágenes de prueba más ruido gaussiano de $\sigma$ veces la
desviación estándar de los latentes. Predigamos primero el resultado: el
segundo codificador debería difuminar más sus códigos, de modo que su
decodificador toleraría errores mayores y reconstruiría peor.

<!--en:b2f1ae2c-->
`perturbed_decodes` imprime la desviación estándar del codificador en
unidades de la desviación estándar de los latentes, el error de
reconstrucción y la FD, y para cada $\sigma$ el cambio cuadrático medio de la
imagen decodificada y su FD.

<!--en:41722e85-->
Ambas predicciones se cumplen. Un peso diez veces mayor hace que el
codificador difumine cada código aproximadamente una quinta parte de la
dispersión de los latentes —siete veces más que antes—, y sus
reconstrucciones empeoran en alrededor de 0.3 puntos. Con la mitad de la dispersión,
la FD del decodificador débil supera el valor de 3, mientras que la del
tolerante se mantiene cerca de 1.3. Sin embargo, las imágenes decodificadas
cambian casi lo mismo en ambos casos: entre 0.053 y 0.055 por píxel, frente a
valores de 0.061 a 0.062. El término KL más fuerte no enseñó al
decodificador a ignorar un código erróneo, sino a decodificarlo en una prenda
distinta pero verosímil, que es precisamente lo que premia la distancia de
Fréchet.

<!--en:9578d355-->
La salida impresa depara además una pequeña sorpresa. En ambos
autocodificadores, un poco de ruido reduce la FD por debajo de la de las
reconstrucciones (con $\sigma = 0.1$ en los dos, y aún más con $\sigma = 0.3$
en el tolerante), aunque las imágenes decodificadas se alejen de las
originales. Una razón probable es que decodificar la media de cada código
produce una imagen algo más suave de lo debido —un promedio de los códigos
que el decodificador vio durante el entrenamiento— y que un poco de ruido
restituye parte de la variedad de las imágenes reales; ninguna celda de esta
sección comprueba esta hipótesis. En cualquier caso, los números impresos zanjan la
cuestión importante: la FD de reconstrucción es una referencia, no una cota
que ningún modelo latente pueda superar.

<!--en:bae8cb07-->
¿Produce mejores muestras el decodificador más tolerante? `latent_unet_fd`
aplica el procedimiento anterior sobre los latentes de un autocodificador
dado —una U-Net latente entrenada durante 20 000 actualizaciones y muestreada
con 50 pasos de Euler— y devuelve la FD de las muestras decodificadas.
Entrenamos dos por autocodificador, con dos semillas distintas.

<!--en:54d1facf-->
No. Todas las U-Net latentes entrenadas con el peso diez veces mayor obtienen
peores resultados que cualquiera de las entrenadas con el peso débil, por
alrededor de medio punto (de 0.4 a 0.8). Esa diferencia es al menos dos veces
y media la dispersión entre las dos semillas de cada configuración, y las
muestras del autocodificador con peso diez veces mayor también quedan más
lejos de sus propias reconstrucciones. Si la intolerancia fuera la causa, el
decodificador tolerante habría reducido la brecha; en ninguna ejecución
ocurrió. La prueba de perturbación aporta una segunda pista. Un ruido
equivalente a la mitad de la dispersión de los latentes solo le cuesta al
decodificador tolerante una FD cercana a 1.3, mientras que los modelos
latentes entrenados sobre sus latentes obtienen de 2.6 a 2.8. Por tanto, sea cual sea el fallo de estos modelos, no se trata de un pequeño error
aleatorio sobre los latentes correctos: sus errores son mayores o de otra
índole. A nuestra escala, la brecha corresponde al propio error del modelo
latente.

<!--en:91ed84dd-->
Esto no exime de responsabilidad al autocodificador. La misma U-Net, entrenada
con el mismo procedimiento, rindió claramente peor sobre los latentes de un
codificador que sobre los del otro, de modo que el codificador determina cuán
difícil resulta la tarea del modelo latente. En eso consiste la modelabilidad
de Dieleman, una propiedad del autocodificador que solo puede medirse mediante
un modelo de difusión entrenado. El peso KL es, por tanto, una decisión
relevante, y aquí la opción adecuada es el valor pequeño: el término KL más
fuerte empeoró tanto las reconstrucciones como las muestras. El ejercicio
:exref:`ex_latent-bottleneck` lleva ese peso más lejos en ambas direcciones.

<!--en:cb29a3e1-->
¿Qué hace entonces que un latente sea fácil de modelar? Los trabajos
publicados desde 2024 apuntan menos al peso KL que a lo que el latente
representa. REPA :cite:`Yu.Kwak.Jang.ea.2025` añade una pérdida que alinea
los estados ocultos del modelo de difusión con las características de un
codificador de imágenes preentrenado como DINOv2, y el entrenamiento alcanza
una calidad de las muestras dada varias veces antes. Los autocodificadores de
representaciones :cite:`Zheng.Ma.Tong.ea.2026` van más allá y prescinden por
completo del codificador regularizado con KL: un codificador preentrenado y
congelado proporciona el latente, y solo se entrena un decodificador para
invertirlo. Un latente así tiene muchos más canales que uno compresivo, lo
que según el razonamiento anterior jugaría en su contra, y sin embargo un
modelo de difusión lo aprende con mayor facilidad. En estos latentes, los
puntos cercanos representan objetos similares en lugar de píxeles similares.
Un latente organizado por significado, al parecer, importa más que uno
simplemente pequeño y suave.

<!--en:04c835a6-->
A $28 \times 28$, el compromiso no resulta atractivo. El modelo de píxeles ya
es barato de por sí, el autocodificador requiere su propia ejecución de
entrenamiento y las muestras latentes obtienen peores resultados.

<!--en:cde99bc9-->
## La red troncal Transformer

<!--en:db77d44f-->
La U-Net incorpora los supuestos de una red convolucional: los píxeles
cercanos son los más relevantes y las mismas características pueden aparecer
en cualquier lugar. El Vision Transformer de la :numref:`sec_vision-transformer`
parte de menos supuestos; en clasificación de imágenes queda por detrás de las
redes convolucionales cuando se entrena con pocos datos y las supera cuando se
preentrena con grandes volúmenes. :citet:`Peebles.Xie.2023` se preguntaron si
ocurre lo mismo en difusión.

<!--en:6a7dc2cc-->
### Parches y tokens

<!--en:932a4099-->
El DiT lee su entrada igual que el Vision Transformer. Divide la imagen en
parches de $p \times p$, proyecta cada uno a un vector de anchura $d$ mediante
una transformación lineal (una convolución con tamaño del núcleo y stride $p$),
suma un embedding posicional aprendido y pasa los tokens por bloques
Transformer con normalización previa (:numref:`sec_transformer-block`). Con
$p = 4$, una imagen de $28 \times 28$ se convierte en 49 tokens de 16 píxeles
cada uno; en los latentes con $p = 1$, cada una de las 49 posiciones de la
cuadrícula es un token de cuatro números.

<!--en:7e320bf6-->
La salida difiere de la de un clasificador. Un modelo de eliminación de ruido
devuelve una predicción con la forma de su entrada, por lo que el DiT
transforma cada token mediante una capa lineal final en los valores de su
parche y vuelve a ensamblar los parches. Cada token predice la velocidad de su
propio parche, informado por todos los demás mediante la atención. Con un
token por píxel, la imagen tendría 16 veces más tokens y la atención costaría
256 veces más.

<!--en:e09b131b-->
### Normalización adaptativa de capa

<!--en:750ea5db-->
El Transformer también necesita el instante $t$ y, en su caso, una etiqueta.
La U-Net de la :numref:`sec_diffusion-images` resolvía esto sumando una
proyección aprendida de los embeddings del tiempo y la etiqueta a los mapas de
características de cada bloque, con un desplazamiento por canal. La
normalización adaptativa de capa conserva ese desplazamiento y añade una
escala y una puerta.

<!--en:fa367693-->
La normalización por capas estandariza cada token y aplica una escala y un
desplazamiento aprendidos. En la *normalización adaptativa de capa*, la escala
$\mathbf{a}$ y el desplazamiento $\mathbf{b}$ se calculan a partir de la
condición $\mathbf{c}$ (la suma de un embedding temporal y un embedding de
etiqueta), y esta condición fija además una *puerta* $\mathbf{g}$ (en inglés,
gate) sobre la salida de cada subcapa. Un bloque calcula

<!--en:44a699ba-->
donde $\mathrm{LN}$ no tiene escala ni desplazamiento propios y los seis
vectores proceden de una única capa lineal aplicada a $\mathrm{SiLU}(\mathbf{c})$,
compartida por todos los tokens de una imagen. Así, un pequeño producto
matricial por imagen atenúa o amplifica cada característica de cada subcapa de
manera distinta en cada nivel de ruido.

<!--en:74ae89a3-->
La capa lineal se inicializa a cero, de ahí el nombre *adaLN-Zero*. Todas las
puertas valen entonces cero, cada bloque calcula la identidad y la capa final,
también inicializada a cero, devuelve cero. El entrenamiento parte así de una
red que predice velocidad nula en todas partes, y cada bloque entra en acción
a medida que crecen sus puertas (:numref:`fig_diffusion-dit-block`). De todo
el bloque, el detalle clave son estas puertas inicializadas a cero.
:citet:`Peebles.Xie.2023` compararon este diseño con añadir la condición como
tokens adicionales, con aplicar atención cruzada sobre ella y con usar
normalización adaptativa de capa sin puertas; adaLN-Zero produjo las mejores
muestras de los cuatro. El ejercicio :exref:`ex_latent-zero-gate` muestra el
efecto de este arranque desde cero en las primeras dos mil actualizaciones.

<!--en:8fce95cf-->
Un instante o una etiqueta se representan con un solo vector por imagen, lo
que encaja bien con la normalización adaptativa de capa. Una descripción
textual, en cambio, es una secuencia de vectores (uno por token procedente de
un codificador de texto congelado), para la cual la atención cruzada es la vía
natural. En la *atención cruzada*, los $m$ tokens de imagen aportan las
consultas y los $n$ tokens de la descripción aportan las claves y los valores,
de modo que la salida tiene una fila por token de imagen, es decir, la forma
de la imagen :cite:`Rombach.Blattmann.Lorenz.ea.2022`; el DiT multimodal de
:citet:`Esser.Kulal.Blattmann.ea.2024`, por el contrario, reúne los tokens de
imagen y de descripción en una única secuencia. Al omitir la descripción al
azar durante el entrenamiento, la descripción vacía actúa como la etiqueta
nula del guiado sin clasificador (:numref:`subsec_diffusion-images-guided`).

<!--en:b5a2fb8a-->
![El Diffusion Transformer. Izquierda: los parches de $4 \times 4$ se convierten en 49 tokens con posiciones aprendidas. Centro: un bloque DiT; la condición $\mathbf{c}$, suma de los embeddings de tiempo y etiqueta, fija un desplazamiento, una escala y una puerta para cada subcapa, y las puertas comienzan en cero. Derecha: una normalización adaptativa de capa final y una capa lineal inicializada a cero proyectan cada token a su parche.](../img/mdl-diffusion-dit-block.svg)

<!--en:1a2041f2-->
`DiTBlock` construye el bloque a partir del `ViTBlock` de la
:numref:`sec_vision-transformer`, con `ada` como transformación lineal.

<!--en:acf5df53-->
`DiT` añade el embedding de parches, las posiciones aprendidas, los embeddings
de tiempo y etiqueta, y la normalización adaptativa de capa y la capa lineal
finales.

<!--en:d3e06193-->
Construimos un DiT de anchura 256 y profundidad 6 con cuatro cabezas, y
pasamos por él ocho imágenes y ocho instantes.

<!--en:f84afe55-->
La salida sin entrenar es exactamente cero, como se había previsto. El DiT
tiene 7.39 millones de parámetros, seis veces más que la U-Net, pero el
experimento de escalado que sigue muestra que ambos requieren casi la misma
aritmética por paso. La diferencia radica en cómo aprovecha cada uno sus
pesos: una convolución aplica pocos pesos en cada una de muchas posiciones,
mientras que el DiT aplica muchos pesos sobre solo 49 tokens.

<!--en:aedce44e-->
### Escalado con el cómputo

<!--en:d952acb2-->
¿Es el Transformer mejor que la U-Net? Para un único tamaño la pregunta no
tiene respuesta general, pues una red más grande de cualquiera de los dos
tipos supera a una más pequeña. Lo que importa es cómo mejora cada una al
crecer. :citet:`Peebles.Xie.2023` entrenaron modelos DiT de cuatro tamaños con
tres tamaños de parche cada uno. Con un número fijo de pasos de entrenamiento,
la FID descendió de forma sostenida a medida que aumentaba la aritmética de la
red por pasada hacia adelante, tanto si provenía de una red mayor como de
parches más pequeños. Su modelo más grande, entrenado durante siete millones
de pasos, estableció una nueva mejor marca de FID en ImageNet condicional a la clase a
$256 \times 256$.

<!--en:d503c5f7-->
Repetimos la medición a nuestra escala para ambas redes troncales. Dos modelos
DiT crecen en anchura y profundidad a la vez, con 64 dimensiones por cabeza
como en la mayoría de los modelos del artículo: DiT-S (anchura 128,
profundidad 4, dos cabezas) y DiT-M, el modelo anterior. Dos U-Net duplican
sus canales, de `ch=32` al `ch=64` del modelo en píxeles anterior. Cada modelo
se entrena sobre píxeles con la misma pérdida y la misma receta durante 20 000
actualizaciones, dos veces con semillas distintas, y medimos su tamaño por los
FLOP de un paso de entrenamiento.

<!--en:c191b609-->
Representamos la FD media de las dos ejecuciones de cada modelo frente a sus
FLOP por paso, en ejes logarítmicos.

<!--en:d99ede63-->
Cada diferencia que comentamos a continuación es al menos el doble de la
dispersión entre las dos ejecuciones de cada modelo implicado, por lo que tres
conclusiones son firmes. La primera es la sorpresa. DiT-S tiene tantos
parámetros como la U-Net con `ch=64` (1.26 frente a 1.20 millones) y el triple
de su FD; DiT-M, con seis veces más parámetros, sigue quedando por detrás. En
prendas de $28 \times 28$, los supuestos incorporados en una convolución valen
más que multiplicar por seis el número de parámetros.

<!--en:c6692f6d-->
Medida por cómputo, la U-Net sigue por delante en ambos niveles, aunque por
menos margen. En el extremo pequeño, la U-Net con `ch=32`, con unos 50 GFLOP
por paso, obtiene alrededor de 2.5, y DiT-S, con un tercio menos de aritmética,
de 4.5 a 4.9. Cerca de los 200 GFLOP, la U-Net obtiene alrededor de 1.5 y DiT-M
de 1.7 a 1.9. Sin embargo, el Transformer gana más al crecer: multiplicar por
5.8 el cómputo reduce la FD del DiT por un factor de 2.5 a 2.8, mientras que
multiplicar por cuatro el cómputo reduce la de la U-Net por un factor de
aproximadamente 1.65. Su curva en la gráfica es la más empinada.

<!--en:3ceb1ea8-->
Las filas siguientes muestran las ocho primeras muestras de DiT-S, DiT-M y las
dos U-Net, generadas a partir del mismo ruido.

<!--en:4bc12576-->
En su mayoría, los cuatro modelos dibujan la misma prenda en cada columna, ya
que cada uno integra una ODE que lleva una imagen de ruido a una única imagen;
en una o dos columnas cambia la propia prenda. Poco en estas ocho columnas
delataría que la fila superior tiene una FD tres veces mayor que la inferior.
La distancia de Fréchet compara miles de muestras mediante las características
de un clasificador; nuestros ojos comparan ocho.

<!--en:ab886351-->
Nuestros cuatro puntos no bastan para demostrar la afirmación que convirtió al
Transformer en la red troncal de referencia a gran escala: que sigue mejorando
a lo largo de órdenes de magnitud de cómputo mediante una receta tan simple
como hacerlo más ancho y más profundo. Esa tendencia es la de Peebles y Xie,
no la nuestra. Nuestra gráfica muestra la pendiente más pronunciada, pero
ningún cruce. Lo que hace atractivo al Transformer más allá de esa tendencia
es que su aritmética se ejecuta como grandes productos matriciales, de modo
que se trasladan directamente los métodos empleados para entrenar modelos de
lenguaje a gran escala.

<!--en:84e1dd3c-->
## Elección de la representación y la red troncal

<!--en:b4a2cb96-->
Las dos mitades de la sección se reúnen en un último experimento. ¿Ayuda el
Transformer en el espacio latente? Entrenamos DiT-M sobre los latentes con
parches de tamaño 1, de modo que recibe 49 tokens, igual que con los píxeles, y
consume las mismas operaciones aritméticas por paso, entre doce y diecisiete
veces más que la U-Net latente.

<!--en:9f37d6f5-->
El DiT-M latente obtiene una FD de alrededor de 2 (de 1.8 a 2.2), prácticamente
la misma que las U-Net latentes (de 1.9 a 2.2), y, al igual que ellas, se sitúa
en torno al triple de la FD de reconstrucción. Aquí los latentes tampoco ayudan
al Transformer: a igualdad de cómputo, el DiT-M latente no supera al de píxeles,
y el mejor modelo en el espacio de píxeles supera a todos los modelos latentes
de la sección.

<!--en:ce7fc6ea-->
¿Cuándo compensa entonces el uso de latentes el costo del autocodificador? El
ahorro crece con el número de píxeles, mientras que sus costos —la distorsión
del autocodificador y un problema de modelado más difícil— no lo hacen. A una
resolución de $512 \times 512$, una U-Net sobre el latente de Stable Diffusion
opera en 64 veces menos posiciones y sus operaciones aritméticas se reducen en
ese mismo factor aproximado: nuestra U-Net de píxeles necesitó entre 13 y 18
veces más operaciones que la latente para dieciséis veces más posiciones. El
ahorro se aplica en cada actualización del entrenamiento y en cada uno de los
cincuenta pasos de muestreo, y a ese tamaño supera los costos del
autocodificador.

<!--en:8626af46-->
Para un Transformer, la cuenta es distinta. Con parches de tamaño 2 sobre el
latente de $64 \times 64 \times 4$, un DiT recibe 1024 tokens; con parches de
tamaño 16 sobre los píxeles, recibe los mismos 1024 tokens casi al mismo costo
(ejercicio :exref:`ex_latent-compression-arithmetic`). El autocodificador no le
ahorra tokens al Transformer: sustituye un embedding lineal de
$16 \cdot 16 \cdot 3 = 768$ valores de píxeles sin procesar por uno no lineal
aprendido. Un embedding lineal de tantos valores tolera mal el ruido, que llena
las 768 dimensiones mientras la imagen reside cerca de un conjunto de dimensión
mucho menor. Dos diseños recientes construyen Transformers de píxeles que
abordan este problema: :citet:`Li.He.2026` mantienen los parches grandes y
predicen la imagen limpia en lugar del ruido o la velocidad (ejercicio
:exref:`ex_latent-large-patches`), y los Transformers de reloj de arena
:cite:`Crowson.Baumann.Birch.ea.2024` adoptan la estructura multirresolución de
la U-Net y aplican atención solo de forma local en los niveles finos, de modo
que su costo crece solo linealmente con los píxeles.

<!--en:00e49096-->
En resumen: para imágenes de baja resolución en las que la difusión en el espacio de píxeles cabe en el presupuesto de cómputo, difunda los píxeles directamente con una U-Net. Para imágenes de alta resolución, difunda los latentes de un autocodificador con regularización KL ligera, trate el autocodificador como una parte central del pipeline generativo que determina tanto la distorsión de reconstrucción como la modelabilidad latente, y emplee una red troncal DiT al escalar a grandes presupuestos de cómputo.

<!--en:30ac03ff-->
## Resumen

<!--en:df3b398f-->
La difusión latente comprime las imágenes mediante un autocodificador con regularización KL en una cuadrícula espacial de menor dimensión, cambia la escala de los latentes para que tengan desviación estándar unitaria y aplica la regresión estándar de difusión o de flow matching en el espacio latente. El autocodificador equilibra la tasa (dimensión latente), la distorsión (FD de reconstrucción) y la modelabilidad (la facilidad con que el modelo de difusión aprende la distribución latente): aumentar el peso KL $\beta$ hace que el decodificador tolere mejor las perturbaciones latentes aleatorias, pero empeora tanto la calidad de reconstrucción como la FD de las muestras generadas. En cuanto a la propia red troncal de eliminación de ruido, un Diffusion Transformer (DiT) tokeniza la imagen o la cuadrícula latente en parches e inyecta el condicionamiento mediante `adaLN-Zero`, una normalización adaptativa de capa con puertas residuales inicializadas a cero. Con presupuestos de cómputo pequeños en imágenes de $28 \times 28$, la U-Net convolucional supera a DiT con igual número de operaciones de punto flotante, mientras que DiT muestra una pendiente de mejora más pronunciada a medida que escala el cómputo por paso.

<!--en:2294243a-->
## Ejercicios

<!--en:59096950-->
1. **La escala de los latentes.** La trayectoria lineal mezcla los datos con
   ruido de varianza unitaria.
    1. Suponga que cada valor latente tiene desviación estándar $\varsigma$ en
       lugar de uno. Demuestre que su relación señal-ruido en el instante $t$
       es $\varsigma^2 (1 - t)^2 / t^2$, de modo que la log-SNR se desplaza en
       $\log \varsigma^2$ en todo instante.
    1. ¿En qué instante un latente con $\varsigma = 5$ tiene la relación
       señal-ruido que un latente con $\varsigma = 1$ tiene en $t = \tfrac12$?
       ¿Qué fracción de los instantes de entrenamiento muestreados de forma
       uniforme cae entonces donde la señal todavía domina al ruido?
    1. [code] Entrene la U-Net latente sobre latentes multiplicados por $5c$ en
       lugar de $c$ y compare la FD decodificada. Relacione el resultado con la
       forma en que la programación del ruido se desplaza con la resolución
       (:numref:`subsec_diffusion-design-space-scales`).
   :exlabel:`ex_latent-scale-factor`

<!--en:cf232065-->
1. **Tokens a alta resolución.** El autocodificador de Stable Diffusion lleva
   una imagen de $512 \times 512 \times 3$ a $64 \times 64 \times 4$.
    1. ¿Cuántos tokens recibe un DiT con parches de tamaño 2 sobre el latente y
       con parches de tamaño 16 sobre los píxeles? ¿Cuántos números contiene
       cada token en ambos casos?
    1. Un bloque DiT de anchura $d$ tiene aproximadamente $12 d^2$ pesos, y un
       paso de entrenamiento cuesta unas seis operaciones de punto flotante por
       peso y token, más la atención. Estime las operaciones de punto flotante
       de un paso de entrenamiento con un lote de 256 para un DiT de anchura
       1152 y profundidad 28 sobre los latentes con parche 2. ¿Qué tamaño tiene
       la parte correspondiente a la atención?
    1. Repita la estimación para parche 16 sobre los píxeles. ¿Qué parte del
       costo del paso le ahorra el autocodificador al Transformer y cuánto le
       ahorra a una U-Net, cuyo costo crece con el número de posiciones?
   :exlabel:`ex_latent-compression-arithmetic`

<!--en:2883ca35-->
1. [code] **Anchura y peso del autocodificador.** La tasa y el peso KL son los
   dos ajustes del autocodificador.
    1. Entrene autocodificadores con 2, 4 y 8 canales latentes e indique la FD
       de reconstrucción de cada uno y la FD decodificada de una U-Net latente
       entrenada sobre cada uno. ¿Cuál de los dos valores cambia más? ¿Se cierra
       la brecha entre ambos a medida que crece el latente? ¿Qué sugiere esto
       sobre los cuatro canales del autocodificador de Stable Diffusion y los 16
       o más de los posteriores?
    1. Extienda la prueba de latentes perturbados de esta sección a
       $\beta \in \{0, 10^{-2}\}$ e imprima también la desviación estándar de
       los latentes, la desviación estándar del codificador y el exceso de
       curtosis. Con $\beta = 0$, nada fija la escala de los latentes a uno.
       ¿Por qué el factor de escala $c$ sigue haciéndolos utilizables?
    1. Entrene U-Net latentes sobre ambos autocodificadores nuevos. ¿Se mantiene
       hasta $\beta = 0$ el orden observado en el texto, en el que un peso KL
       menor produce mejores muestras?
   :exlabel:`ex_latent-bottleneck`

<!--en:4a9dd609-->
1. [code] **Por qué empezar en cero.** Sustituya la inicialización a cero de las
   capas `ada` en `d2l.DiTBlock` y `d2l.DiT` por la inicialización
   predeterminada del framework.
    1. Imprima la magnitud de la salida de la red sin entrenar para ambas
       inicializaciones.
    1. Entrene ambos modelos DiT-M durante 2000 actualizaciones y represente
       gráficamente sus pérdidas. Explique la diferencia a partir de la
       identidad en la inicialización.
   :exlabel:`ex_latent-zero-gate`

<!--en:8b81a146-->
1. **La atención cruzada como consulta de tabla.** Los tokens de imagen
   $\mathbf{Y} \in \mathbb{R}^{m \times d}$ consultan a los tokens de la
   descripción $\mathbf{X} \in \mathbb{R}^{n \times d}$: las consultas son
   $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$, las claves son
   $\mathbf{K} = \mathbf{X}\mathbf{W}_k$ y los valores son
   $\mathbf{V} = \mathbf{X}\mathbf{W}_v$, y la capa produce
   $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$.
    1. Demuestre que cada posición de la imagen recibe una combinación convexa
       de los vectores de valor de la descripción. Con una descripción vacía de
       un solo token, demuestre que todas las posiciones reciben el mismo
       vector, de modo que la predicción incondicional del guiado ve la atención
       cruzada como un desplazamiento constante aprendido.
    1. Suponga que los valores se calcularan en cambio a partir de la imagen,
       $\mathbf{V} = \mathbf{Y}\mathbf{W}_v$. ¿Qué falla en las formas cuando
       $m \neq n$ y qué calcularía una capa así cuando $m = n$?
    1. En la atención cruzada, las claves y los valores de la descripción no
       dependen de $\mathbf{x}_t$; en un DiT multimodal, los tokens de la
       descripción se actualizan a partir de los tokens de la imagen en cada
       bloque. Para una descripción de 77 tokens, 1024 tokens de imagen y 50
       pasos con guiado, ¿qué cálculos del lado de la descripción puede hacer un
       modelo con atención cruzada una sola vez por muestra, y qué fracción de
       los cálculos sobre tokens de un DiT multimodal corresponde a la
       descripción?

    *La parte (b) está adaptada de CMU 10-423/623,
    [Generative AI](https://www.cs.cmu.edu/~mgormley/courses/10423/),
    Homework 4, Question 2.3 (Spring 2026).*
   :exlabel:`ex_latent-cross-attention`

<!--en:52bc1f44-->
1. [code] **Parches grandes y el objetivo de imagen limpia.** ● Entrene `DiT`
   sobre píxeles con `patch_size=7`, de modo que cada uno de sus 16 tokens
   contenga 49 valores de píxeles, con anchura 32 y una cabeza, y con anchura
   256, durante 10 000 actualizaciones en cada caso. Asigne a cada anchura dos
   parametrizaciones de salida bajo la misma pérdida de velocidad: la red
   devuelve la velocidad, o bien devuelve $\hat{\mathbf{x}}_0$ y la velocidad se
   forma como $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$, con $t$ acotado
   inferiormente en $0.05$.
    1. Presente la FD de los cuatro modelos en una tabla de $2 \times 2$.
    1. ¿Ayuda la salida de imagen limpia con anchura 32, donde un token contiene
       más valores que canales tiene la red, y se cierra la brecha con anchura
       256?
    1. Explique el resultado con el argumento de la
       :numref:`sec_diffusion-design-space`: una imagen reside cerca de un
       conjunto de dimensión mucho menor que su recuento de píxeles, mientras
       que el ruido llena todas las dimensiones. Compare con el hallazgo de
       :citet:`Li.He.2026`.
   :exlabel:`ex_latent-large-patches`

<!--en:babfd9db-->
[Discusiones](https://d2l.discourse.group/t/36892)

<!--en:74e0d6a5-->
Difusión latente y Diffusion Transformers (DiT)<br>**compresión perceptual (VAE) · tasa-distorsión-modelabilidad · cambio de escala de latentes · tokens de parches y adaLN-Zero · escalado de U-Net frente a DiT**

<!--en:06d6c5fe-->
::: {.slide title="Por qué la difusión en el espacio de píxeles choca con un muro de cómputo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:71e64ad8-->
- **Escalado espacial cuadrático y cuártico:** Una imagen de $512 \times 512 \times 3$ tiene $786{,}432$ valores ($1{,}000\times$ más que una de $28 \times 28$); la autoatención escala como $(HW)^2$ en los $50$ pasos de muestreo.

<!--en:69aae63c-->
- **Bits imperceptibles de alta frecuencia:** La mayoría de las dimensiones de píxeles contienen grano fino que el ojo humano apenas percibe.

<!--en:b407520e-->
- **Dos avances clave:** Comprimir en latentes mediante un autocodificador perceptual (Rombach et al., 2022) y sustituir las U-Net por Diffusion Transformers sobre tokens de parches (Peebles y Xie, 2023).

<!--en:ed6a8906-->
::: {.slide title="Compresión perceptual frente a compresión semántica"}

<!--en:fc943e9d-->
[El pipeline de difusión latente]{.kicker}

<!--en:1d75dc3c-->
La difusión latente descompone la generación de imágenes en un **autocodificador perceptual** congelado $(\mathcal{E}, \mathcal{D})$ y un **modelo de difusión latente** entrenado sobre $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$:

<!--en:69a89b46-->
- **Relaciones de compresión espacial:**
  - *Benchmark de Fashion-MNIST:* $28 \times 28 \times 1$ ($784$ píxeles) $\to$ $7 \times 7 \times 4$ ($196$ latentes, compresión $4\times$, $16\times$ menos posiciones espaciales).
  - *Stable Diffusion:* $512 \times 512 \times 3$ ($786{,}432$ valores) $\to$ $64 \times 64 \times 4$ ($16{,}384$ latentes, **compresión $48\times$**, $64\times$ menos posiciones espaciales).

<!--en:1291462e-->
- **El compromiso triple (Dieleman, 2025):**
  - **Tasa:** Número de dimensiones latentes ($196$).
  - **Distorsión:** Pérdida de reconstrucción del decodificador $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ frente a $\mathbf{x}_0$.
  - **Modelabilidad:** Facilidad con la que el modelo de difusión aprende la distribución latente.

<!--en:d14041c3-->
::: {.slide title="Regularización del espacio latente del autocodificador"}

<!--en:52b08bb2-->
[Por qué los autocodificadores simples fallan en difusión]{.kicker}

<!--en:9621ce66-->
- **Tres requisitos para latentes aptos para difusión:** (1) escala unitaria acorde con $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, (2) ausencia de valores atípicos de colas pesadas y (3) una variedad de decodificación suave mediante $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$.

<!--en:30d38158-->
- **Ponderación KL ligera ($\beta = 10^{-4}$):** Fija la escala cerca de $1$ e impide que el ruido del codificador colapse a cero ($s_j \to 0$), al tiempo que conserva reconstrucciones nítidas.

<!--en:9638303a-->
::: {.slide title="Implementación del autocodificador con regularización KL" only="pytorch"}

<!--en:b6fd9d82-->
[Codificador y decodificador convolucionales residuales]{.kicker}

<!--en:80aa98bc-->
La clase `Autoencoder` reduce la resolución $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (dividida en $4$ canales de media y $4$ de logaritmo de la varianza acotado) y reproduce la jerarquía de forma simétrica en el decodificador:

<!--en:35f34d55-->
::: {.slide title="Implementación del autocodificador con regularización KL" only="jax"}

<!--en:b6fd9d82-2-->
[Codificador y decodificador convolucionales residuales]{.kicker}

<!--en:80aa98bc-2-->
La clase `Autoencoder` reduce la resolución $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$ (dividida en $4$ canales de media y $4$ de logaritmo de la varianza acotado) y reproduce la jerarquía de forma simétrica en el decodificador:

<!--en:83ebf44d-->
::: {.slide title="Reconstrucciones del autocodificador y referencia de distorsión"}

<!--en:b8fc1ea1-->
[Medición de la calidad de reconstrucción en Fashion-MNIST]{.kicker}

<!--en:0147e25e-->
Se entrena el `Autoencoder` convolucional residual ($2.4\text{M}$ parámetros) durante $20{,}000$ actualizaciones con Adam y decaimiento por coseno con $\beta = 10^{-4}$, y se evalúan $5{,}000$ reconstrucciones de prueba frente al suelo de FD real frente a real sobre $5{,}000$ imágenes ($0.17$):

<!--en:0a8301ac-->
**La referencia de reconstrucción ($\mathrm{FD} \approx 0.65$-$0.80$):** Si un modelo de difusión latente generara la distribución latente exacta del codificador, la decodificación de sus muestras daría esta FD de reconstrucción.

<!--en:21be4406-->
::: {.slide title="Calibración de la escala latente y la curtosis de las colas"}

<!--en:b0a9ba84-->
[Ajuste a la programación del ruido de varianza unitaria]{.kicker}

<!--en:cabf546c-->
- **Factor de escala obligatorio $c = 1/\mathrm{std}(\mathbf{z})$:** Los latentes sin escalar con desviación estándar $\varsigma$ desplazan el log-SNR en $+\log \varsigma^2$ (en Stable Diffusion, con $\varsigma \approx 5.5$, se usa $c = 0.18215$ para evitar un desplazamiento de $+3.4\text{ nat}$).

<!--en:44b2f62c-->
- **Colas subgaussianas:** Un exceso de curtosis $\le 0$ confirma que la penalización KL eliminó los valores atípicos de colas pesadas.

<!--en:8554a7bc-->
::: {.slide title="U-Net de píxeles frente a U-Net latente: calidad y FLOP"}

<!--en:2c554576-->
[El mismo flow matching en el espacio latente]{.kicker}

<!--en:d005019c-->
Con los latentes reescalados $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$, la pérdida de regresión de velocidad $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ y el muestreador ODE de Euler de 50 pasos se ejecutan sin cambios:

<!--en:ba370568-->
- **Reducción $>13\times$ del cómputo por paso:** La U-Net latente (entrada de $7 \times 7$) requiere solo **$\approx 12$-$15\text{ GFLOP}$** por paso de entrenamiento frente a **$\approx 200\text{ GFLOP}$** para la U-Net de píxeles (entrada de $28 \times 28$).

<!--en:8df8678b-->
- **Brecha de modelabilidad a $28 \times 28$:** Las muestras latentes decodificadas obtienen $\mathrm{FD} \approx 2.0$-$2.2$ frente a $\approx 1.5$ en la U-Net de píxeles y $\approx 0.7$ en las reconstrucciones del autocodificador.

<!--en:bbed38e7-->
::: {.slide title="Diagnóstico de la brecha latente: error del decodificador frente al de difusión"}

<!--en:61ec7853-->
[Prueba de un peso KL 10× mayor (β = 10⁻³)]{.kicker}

<!--en:e1b3f5d6-->
¿Por qué las muestras decodificadas de difusión latente obtienen $\mathrm{FD} \approx 2.0$ cuando las reconstrucciones obtienen $\approx 0.7$? Se contrastan dos hipótesis rivales al entrenar un segundo autocodificador `ae_10` con un peso KL $10\times$ mayor ($\beta = 10^{-3}$):

<!--en:654a0d37-->
- **Hipótesis A: Intolerancia del decodificador:** Con $\beta = 10^{-4}$, el codificador difumina los códigos solo en $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$, por lo que el decodificador podría arruinar los latentes ligeramente fuera de la variedad que produce el modelo de difusión.

<!--en:376d8efb-->
- **Hipótesis B: Error de modelado de la difusión latente:** La propia U-Net de difusión comete grandes errores de distribución sobre el código latente comprimido de $7 \times 7 \times 4$.

<!--en:f248b576-->
::: {.slide title="Tolerancia a perturbaciones frente a calidad de las muestras de extremo a extremo"}

<!--en:822f9bb4-->
[El compromiso de modelabilidad de Dieleman en acción]{.kicker}

<!--en:7bb97652-->
Entrenar dos U-Net latentes (semillas 10 y 11) sobre los latentes de cada autocodificador resuelve qué hipótesis explica la brecha:

<!--en:2bf3e612-->
- **$\beta = 10^{-3}$ hace al decodificador tolerante al ruido aleatorio:** Añadir ruido gaussiano con $\sigma = 0.5$ a latentes de prueba reales solo degrada `ae_10` hasta $\mathrm{FD} \approx 1.3$ (mientras que el decodificador con $\beta = 10^{-4}$ salta a $\mathrm{FD} > 3.0$).

<!--en:b866529e-->
- **Sin embargo, $\beta = 10^{-3}$ produce *peores* muestras de difusión de extremo a extremo ($\mathrm{FD} \approx 2.7$ frente a $2.1$):** Como una perturbación aleatoria del $50\%$ en los latentes de `ae_10` cuesta solo $1.3$ de FD mientras que las U-Net latentes entrenadas alcanzan alrededor de $2.7$, la brecha se debe al **error de modelado de la difusión latente**, no a la fragilidad del decodificador.

<!--en:aac03969-->
- **Conclusión:** Mantener ligero el peso KL del autocodificador ($\beta = 10^{-4}$) para que las reconstrucciones sigan siendo nítidas y los canales latentes resulten fáciles de modelar.

<!--en:57c617a3-->
::: {.slide title="Diffusion Transformers (DiT): división de imágenes en parches"}

<!--en:8a135cce-->
[Sustitución de convoluciones por atención sobre secuencias]{.kicker}

<!--en:7d317e6c-->
- **Tokenización en parches (`PatchEmbedding`):** Una convolución con stride $p$ y núcleo de $p \times p$ divide $H \times W \times C$ en $L = (H/p)(W/p)$ tokens de dimensión $d$ ($L = 49$ para píxeles de $28 \times 28$ con $p = 4$, o latentes de $7 \times 7$ con $p = 1$).

<!--en:5729466a-->
- **Atención cuadrática determinada por $p$:** La autoatención escala como $L^2 = (HW/p^2)^2$ ($p = 1$ sobre píxeles de $28 \times 28$ cuesta $256\times$ más FLOP de atención que $p = 4$).

<!--en:41441b5d-->
- **Cabezal lineal de reconstrucción de parches:** Proyecta cada token $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ y le devuelve la forma $(H, W, C)$.

<!--en:0fbf0bc5-->
::: {.slide title="Condicionamiento de Transformers mediante adaLN-Zero"}

<!--en:e48edd75-->
[Normalización adaptativa de capa con puertas inicializadas a cero]{.kicker}

<!--en:3532f00a-->
¿Cómo deben dirigir el tiempo $t$ y la etiqueta de clase $y$ cada bloque Transformer? Peebles y Xie (2023) hallaron que la **normalización adaptativa de capa con puertas inicializadas a cero (`adaLN-Zero`)** supera a la atención cruzada y a la concatenación de tokens:

<!--en:423d4fee-->
- **Seis vectores de modulación por bloque:** Una capa lineal sobre $\mathrm{SiLU}(\mathbf{c})$ produce $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$ compartidos por los $L$ tokens.

<!--en:c1659b5b-->
- **Inicialización a la identidad (`Zero`):** Inicializar a **cero** las capas lineales `ada` y la proyección de salida final fija $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$, de modo que cada bloque comienza como una aplicación identidad exacta y la red sin entrenar produce $\mathbf{0}$ en todas partes.

<!--en:8d50322e-->
::: {.slide title="Implementación de DiTBlock con adaLN-Zero"}

<!--en:4ec82074-->
[Extensión de ViTBlock con modulación inicializada a cero]{.kicker}

<!--en:92d2889c-->
`DiTBlock` desactiva los parámetros afines integrados de `LayerNorm` y predice seis vectores de modulación `(shift1, scale1, gate1, shift2, scale2, gate2)` a partir del vector de condición `c`:

<!--en:79db20af-->
::: {.slide title="Condicionamiento por texto: atención cruzada frente a DiT multimodal"}

<!--en:398b9960-->
[Condicionamiento sobre secuencias de tokens de longitud variable]{.kicker}

<!--en:396204d2-->
- **Consulta por atención cruzada (Rombach et al., 2022):** Los tokens de imagen aportan las consultas $\mathbf{Q}$; los embeddings de texto congelados aportan las claves y valores $\mathbf{K}, \mathbf{V}$ (precalculados una vez por prompt fuera del bucle de muestreo de 50 pasos).

<!--en:559a431e-->
- **DiT multimodal conjunto (MM-DiT; Esser et al., 2024):** Concatena $m$ tokens de imagen y $n$ tokens de texto en una sola secuencia de longitud $m + n$ para aplicar autoatención bidireccional en cada bloque.

<!--en:a8b2540f-->
::: {.slide title="Verificación de formas, parámetros e inicialización a cero en DiT"}

<!--en:53a01b93-->
[Reutilización de pesos en convoluciones frente a Transformers]{.kicker}

<!--en:9c1ed749-->
Al pasar un lote de $8$ imágenes por el `DiT` de 6 bloques y anchura 256 (`patch_size = 4`, $4$ cabezas) se verifican las formas de los tokens y la inicialización exacta a cero:

<!--en:b3a95bd7-->
- **Por qué DiT-M tiene $6\times$ más parámetros ($7.39\text{M}$) que la U-Net ($1.20\text{M}$) con FLOP similares:** Las convoluciones a resolución completa de la U-Net reutilizan un pequeño núcleo de $3 \times 3$ en $28 \times 28 = 784$ posiciones espaciales, mientras que DiT aplica grandes matrices densas de $d \times 4d$ sobre solo $L = 49$ tokens de parche.

<!--en:770691a6-->
::: {.slide title="Comparación de escalado: U-Net frente a DiT en difusión en píxeles"}

<!--en:9edbf7d9-->
[Parámetros frente a GFLOP por paso en Fashion-MNIST]{.kicker}

<!--en:670991ae-->
Se entrenan dos tamaños de Transformer (`DiT-S`: anchura 128, profundidad 4; `DiT-M`: anchura 256, profundidad 6) y dos anchuras de U-Net (`ch = 32` y `ch = 64`) sobre píxeles durante $20{,}000$ actualizaciones con dos semillas cada uno:

<!--en:604d1fe0-->
- **A pequeña escala gana el sesgo inductivo convolucional:** `DiT-S` ($1.26\text{M}$ parámetros) iguala a `U-Net 64` ($1.20\text{M}$ parámetros) en número de parámetros, pero obtiene una **FD $3\times$ mayor** ($\approx 4.7$ frente a $1.5$).

<!--en:245fa1af-->
- **Pendiente de escalado con el cómputo más pronunciada para DiT:** Aumentar $5.8\times$ el cómputo de DiT reduce la FD en **$2.7\times$** ($4.7 \to 1.8$), mientras que aumentar $4\times$ el de la U-Net la reduce en **$1.65\times$** ($2.5 \to 1.5$).

<!--en:9c1b06dd-->
::: {.slide title="Visualización de muestras entre redes troncales y escalas"}

<!--en:9f804295-->
[Comparación de DiT-S, DiT-M, U-Net 32 y U-Net 64]{.kicker}

<!--en:60d6d44f-->
Ocho muestras generadas desde el mismo ruido inicial en los cuatro modelos en píxeles muestran que sus trayectorias de la ODE coinciden:

<!--en:728a8c96-->
- **Correspondencia compartida de la ODE:** En casi todas las columnas, ambos DiT y ambas U-Net llevan el mismo ruido inicial a la misma prenda y postura: los cuatro aproximan la misma ecuación diferencial ordinaria de flujo de probabilidad.

<!--en:440f6e4f-->
- **Por qué el ojo humano necesita la FD:** Aunque 8 miniaturas parecen visualmente comparables entre la fila 1 (`DiT-S`, $\mathrm{FD} \approx 4.7$) y la fila 4 (`U-Net 64`, $\mathrm{FD} \approx 1.5$), la FD sobre $5{,}000$ muestras detecta distorsiones sutiles de bordes y deriva de la covarianza.

<!--en:6845be1f-->
::: {.slide title="Combinación de latentes y Transformers: cuándo conviene cada uno" layout="tight"}

<!--en:f15aef4a-->
[Matriz de decisión arquitectónica]{.kicker}

<!--en:b69861f9-->
- **Baja resolución ($\le 64^2$):** Usar **U-Net en píxeles**; los FLOP en píxeles son baratos y se evita la brecha de modelabilidad del autocodificador ($\mathrm{FD} \approx 1.5$ frente a $2.0$).

<!--en:8e1e9424-->
- **Alta resolución ($512^2+$) a gran escala:** Usar **DiT latente ($p=2$)**; reduce $64\times$ las posiciones espaciales mientras los tokens del Transformer escalan con limpieza con los GFLOP.

<!--en:70b94762-->
- **DiT en píxeles con parches grandes (Li y He, 2026):** Predecir $\hat{\mathbf{x}}_0$ limpio para eliminar por proyección el ruido ortogonal de alta dimensión.

<!--en:8c44d4c2-->
::: {.slide title="Combinación de latentes y Transformers: cuándo conviene cada uno (código)" layout="tight"}

<!--en:f15aef4a-2-->
[Matriz de decisión arquitectónica]{.kicker}

<!--en:0d017295-->
::: {.slide title="Repaso de conceptos: cambio de escala latente, adaLN-Zero y tokens"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:560552b6-->
Comprobar la comprensión de los autocodificadores de difusión latente y los Diffusion Transformers:

<!--en:14ca7d79-->
1. **Factor de escala $0.18215$ de Stable Diffusion:** Stable Diffusion multiplica los latentes de su autocodificador por $c = 0.18215$ antes de sumar ruido gaussiano de varianza unitaria. ¿Cuál era la desviación estándar sin escalar $\varsigma$ de los latentes y en cuántos nats desplazaría la log-SNR $\lambda_t$ omitir $c$?

<!--en:3ef0e43b-->
2. **Inicialización parcial a cero en DiT:** Si la puerta `ada` de cada `DiTBlock` y la modulación de la normalización final empiezan en cero, *salvo* la capa lineal de salida final `self.out`, que usa la inicialización aleatoria estándar, ¿qué produce el DiT sin entrenar en el instante $t$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:80cf7ccb-->
1. La desviación estándar latente sin escalar era $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$ (varianza $\varsigma^2 \approx 30.1$). Omitir $c$ aumenta $30\times$ la varianza de la señal en cada $t$ y desplaza $\lambda_t$ hacia arriba en $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$.

<!--en:d5a47a12-->
2. Cada `DiTBlock` calcula la identidad exacta ($\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$), por lo que la red devuelve `self.out(self.ln(patch(x) + pos))`: una proyección lineal **distinta de cero** de los parches de entrada normalizados que es completamente **independiente del tiempo $t$**.

<!--en:a993a288-->
::: {.slide title="Repaso de conceptos: cambio de escala latente, adaLN-Zero y tokens (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e5b470e9-->
3. **Recuento de tokens y escalado de la atención en $1024 \times 1024$:** Con un autocodificador de submuestreo $8\times$ y parches latentes de $2 \times 2$ ($p = 2$), ¿cuántos tokens $L$ procesa un DiT en una imagen de $1024 \times 1024$ en comparación con $512 \times 512$, y en qué factor aumenta el costo de la autoatención?

<!--en:23db34b8-->
**Respuesta:**

<!--en:cf736bda-->
3. La cuadrícula latente es de $128 \times 128 \times 4$, de modo que $p = 2$ produce $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$ ($4\times$ los $1{,}024$ tokens de $512^2$), lo que aumenta el costo cuadrático de la autoatención $O(L^2)$ en **$16\times$**.

<!--en:aa6b5dac-->
::: {.slide title="Resumen: difusión latente y redes troncales Transformer"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:32bcc062-->
| Componente / concepto | Forma matemática / arquitectónica | Hallazgo empírico en §{sec_diffusion-latent} | Recomendación de diseño |

<!--en:5d245b9b-->
| **Autocodificador perceptual** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ da $\mathrm{FD}_{\textrm{rec}} \approx 0.7$, curtosis $\le 0$ | Mantener un peso KL ligero ($\beta \approx 10^{-4}$) para preservar la modelabilidad |

<!--en:1df2d269-->
| **Cambio de escala latente** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | Aquí $c \approx 1.05$ ($c = 0.18215$ en Stable Diffusion) | Obligatorio para que la varianza de la señal latente iguale al ruido unitario $\boldsymbol\epsilon$ |

<!--en:8ff1bbb8-->
| **U-Net latente ($7 \times 7 \times 4$)** | Flow matching estándar de velocidad sobre $\mathbf{z}_t$ | Reduce el cómputo por paso **$13\text{--}17\times$** ($200 \to 12\text{ GFLOP}$) | Esencial en modelos convolucionales de alta resolución ($512^2+$) |

<!--en:760381f0-->
| **División en parches de DiT** | Convolución con stride $p$ $\to L = (H/p)(W/p)$ tokens | $p = 4$ lleva $28 \times 28$ a $L = 49$ tokens ($16$ píxeles cada uno) | Elegir $p$ para equilibrar la atención cuadrática $O(L^2)$ frente a la dim. del parche |

<!--en:c0a32bca-->
| **Modulación `adaLN-Zero`** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | Salida sin entrenar idénticamente $\mathbf{0}$; estabiliza DiT profundos | Inicializar a cero todas las puertas de condicionamiento y la capa de salida final |

<!--en:0fbe1911-->
| **Escalado de U-Net frente a DiT** | Jerarquía convolucional frente a tokens isotrópicos | U-Net gana en $\le 200\text{ GFLOP}$; DiT tiene mayor pendiente | Usar U-Net con presupuestos pequeños; usar DiT al escalar el cómputo |
