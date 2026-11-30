<!--en:b7e57356-->
# Datos para la clasificación de imágenes

<!--en:58c1a818-->
Para entrenar y poner a prueba la regresión softmax, necesitamos un benchmark de clasificación de imágenes con suficiente variedad para distinguir los modelos de bajo rendimiento de los de alto rendimiento. A la vez, debe ser lo bastante pequeño para entrenar un modelo en segundos en un cuaderno interactivo. El clásico conjunto de dígitos manuscritos [MNIST](https://en.wikipedia.org/wiki/MNIST_database) :cite:`LeCun.Bottou.Bengio.ea.1998` marcó un hito en la década de 1990 con sus $70{,}000$ imágenes en escala de grises de $28 \times 28$ píxeles, repartidas en 10 clases, una por dígito. Hoy, incluso los modelos más sencillos superan el $97\%$ de exactitud y las redes convolucionales superan el $99\%$. Esto deja muy poco margen para apreciar el efecto de las mejoras en la arquitectura. En el otro extremo, ImageNet :cite:`Deng.Dong.Socher.ea.2009`, con $1.2$ millones de fotografías en color repartidas en $1{,}000$ categorías, requiere horas de cálculo en GPU por ejecución.

<!--en:8e26b233-->
*Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` ofrece un buen equilibrio. Conserva el tamaño y el formato de MNIST ($60{,}000$ imágenes de entrenamiento y $10{,}000$ de prueba, todas en escala de grises, de $28 \times 28$ píxeles y repartidas en $10$ clases equilibradas), pero sustituye los dígitos por artículos de vestir (camiseta, pantalón, suéter, vestido, abrigo, sandalia, camisa, zapatilla deportiva, bolso y botín). En Fashion-MNIST, la regresión softmax lineal alcanza una exactitud de aproximadamente el $83\%$ y las redes convolucionales superan el $90\%$. En esta sección creamos la clase `FashionMNIST(d2l.DataModule)`, que suministrará los datos a los clasificadores de imágenes en los próximos capítulos.

<!--en:b17ecc77-->
## Carga del conjunto de datos

<!--en:176884aa-->
Fashion-MNIST contiene $6{,}000$ imágenes de entrenamiento y $1{,}000$ de prueba por cada una de sus $10$ categorías de artículos de vestir ($60{,}000$ y $10{,}000$ en total, respectivamente). Los valores de los píxeles se almacenan como enteros de 8 bits sin signo en el intervalo $[0, 255]$ ($0$ corresponde al fondo oscuro). De acuerdo con el diseño orientado a objetos de la :numref:`sec_oo-design`, `FashionMNIST` hereda de `d2l.DataModule` y acepta `batch_size` y una tupla opcional `resize` que especifica las dimensiones espaciales (por defecto, $(28, 28)$):

<!--en:87d23308-->
`torchvision.datasets.FashionMNIST` descarga el conjunto de datos y conserva todas las imágenes de una partición en un único tensor de tipo `uint8`. El cargador de datos (en inglés, data loader) que definimos más adelante lee este tensor y convierte un minilote (en inglés, minibatch) completo a la vez. El pipeline `transforms.Compose` cambia el tamaño de una imagen y reescala las intensidades de sus píxeles para obtener un tensor de tipo float32 con valores en $[0, 1]$. Este pipeline se aplica cada vez que accedemos directamente al conjunto de datos por índice, como en `data.train[i]`, o pasamos `data.train` a un cargador propio.

<!--en:ec960caa-->
La herramienta integrada de Gluon para Fashion-MNIST usa una partición de entrenamiento y otra de prueba que difieren de las oficiales. Por eso, `FashionMNIST.read` descarga y lee directamente los archivos binarios IDX oficiales comprimidos con gzip. Al leerlos, omite la cabecera de 16 bytes de las imágenes y la de 8 bytes de las etiquetas. A continuación, `to_dataset` reescala los valores de los píxeles al intervalo $[0, 1]$ y los expresa en float32.

<!--en:39dafe97-->
`tf.keras.datasets.fashion_mnist.load_data()` devuelve las particiones oficiales de entrenamiento y prueba como pares de arrays de NumPy `(images, labels)`.

<!--en:34e29cd6-->
Creemos una instancia del conjunto de datos y comprobemos el tamaño de cada partición.

<!--en:6bf891a9-->
Como Fashion-MNIST solo incluye dos particiones, usamos la de prueba, de $10{,}000$ imágenes, como conjunto de validación durante el entrenamiento. Más adelante analizaremos el efecto estadístico de evaluar repetidamente los modelos con el mismo conjunto de prueba (:numref:`chap_classification_generalization`). Añadamos también el método `text_labels` para convertir los índices enteros de clase $0, \ldots, 9$ en nombres de prendas y accesorios:

<!--en:c7bbce38-->
## Lectura de minilotes

<!--en:246f68c9-->
Consideremos un minilote de tamaño $n$ en el que cada imagen tiene $c$ canales ($c = 1$ para imágenes en escala de grises y $c = 3$ para imágenes en color RGB), altura $h$ y anchura $w$. Según el framework de aprendizaje profundo, el eje de canales se sitúa antes o después de los ejes espaciales. En el formato con los *canales al principio* (en inglés, channel-first), el minilote tiene la forma $(n, c, h, w)$. En el formato con los *canales al final* (en inglés, channel-last), tiene la forma $(n, h, w, c)$.

<!--en:78e754d8-->
MXNet almacena las imágenes en el formato con los canales al principio, $(n, c, h, w)$.

<!--en:81fbd3bc-->
PyTorch almacena las imágenes en el formato con los canales al principio, $(n, c, h, w)$.

<!--en:2becfc30-->
TensorFlow almacena las imágenes en el formato con los canales al final, $(n, h, w, c)$.

<!--en:3977e682-->
JAX almacena las imágenes en el formato con los canales al final, $(n, h, w, c)$. Encapsulamos `tf.data.Dataset` en una clase auxiliar ligera, `TensorFlowDataLoader`, que ofrece los métodos `.as_numpy_iterator()` y `__len__`. Así, en cada época obtenemos directamente minilotes de NumPy:

<!--en:8b8388c8-->
Añadimos ahora el método `get_dataloader(self, train)` a `FashionMNIST`. El método utiliza el cargador de datos nativo del framework para volver a barajar la partición de entrenamiento en cada época y conservar el último minilote, aunque esté incompleto ($60{,}000 = 937 \times 64 + 32$). Así, cada imagen se lee una vez por época:

<!--en:14da29fe-->
El método auxiliar `batchify` cambia el tamaño de las imágenes de cada minilote cuando el cargador lo lee.

<!--en:c7d69d37-->
El método auxiliar `batchify` convierte los píxeles de cada minilote a float32, cambia su escala al intervalo $[0, 1]$ y ajusta el tamaño de las imágenes cuando el cargador lee el minilote. Una sola operación sobre el minilote completo cuesta mucho menos que una operación por imagen. Por eso el cargador omite la transformación individual de las imágenes.

<!--en:bf3b82c3-->
Extraigamos un minilote `(X, y)` de `train_dataloader()` y examinemos tanto la disposición de los ejes de una imagen como las formas y los tipos de datos de los tensores del minilote completo:

<!--en:e7d36e8d-->
Al apilar los ejemplos en un minilote, añadimos un eje de lote (en inglés, batch axis) delante de los ejes de las imágenes. Las etiquetas, por su parte, forman un vector unidimensional con un elemento por imagen.

<!--en:c4629ba6-->
Con $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ por minilote (y $\sim 190\textrm{ MB}$ para las $60{,}000$ imágenes de entrenamiento en float32), el conjunto de datos completo cabe con holgura en la RAM. Aun así, conviene acostumbrarse a medir el rendimiento del cargador de datos por separado. Para ello, cronometramos una pasada completa por `train_dataloader()` sin conectar ningún modelo. Esta medición es fundamental porque ninguna época de entrenamiento puede completarse en menos tiempo del que necesita el pipeline de datos.

<!--en:2683844a-->
## Inspección de las imágenes

<!--en:60b66265-->
Antes de entrenar cualquier modelo, examine siempre a simple vista una muestra de imágenes etiquetadas. Unas etiquetas que no correspondan a sus imágenes, unas intensidades invertidas o un cambio de forma que desordene los píxeles arruinarán el entrenamiento sin provocar un error de ejecución. Añadimos el método `visualize` a `FashionMNIST` para eliminar el eje de canal de longitud uno y mostrar una cuadrícula de imágenes en escala de grises, cada una con su etiqueta de texto como título:

<!--en:a6c48d84-->
El cargador de validación siempre devuelve las imágenes en un orden determinista. Aprovechemos ese orden para mostrar las tres primeras imágenes de validación de cada clase, con una columna por categoría:

<!--en:1dc92377-->
Basta un vistazo para anticipar las dificultades del clasificador lineal. Los pantalones y los bolsos tienen siluetas inconfundibles. Las sandalias, las zapatillas deportivas y los botines forman un grupo de calzado bien diferenciado. En cambio, las cuatro prendas para la parte superior del cuerpo (camiseta, suéter, abrigo y camisa) tienen casi el mismo contorno rectangular en el torso. Solo se distinguen por pequeños detalles del cuello, las mangas y los botones que apenas se aprecian con una resolución de $28 \times 28$.

<!--en:30ac03ff-->
## Resumen

<!--en:4ff99acb-->
Fashion-MNIST contiene $60{,}000$ imágenes de entrenamiento y $10{,}000$ de prueba, todas en escala de grises y de $28 \times 28$ píxeles, repartidas por igual entre $10$ categorías de indumentaria. El conjunto tiene suficiente variedad para distinguir los modelos lineales ($\sim 83\%$ de exactitud) de las redes convolucionales ($>90\%$) y es lo bastante pequeño para entrenarlos en segundos. El pipeline `FashionMNIST(d2l.DataModule)` convierte los valores originales de los píxeles de `uint8` a `float32` en el intervalo $[0, 1]$ y permite cambiar el tamaño de las imágenes. Tras barajar los ejemplos en cada época de entrenamiento, entrega los minilotes con sus etiquetas enteras y los ejes de las imágenes en el orden nativo de cada framework. Cronometrar el cargador por separado establece un límite inferior para la duración de cada época. Examinar una cuadrícula de imágenes etiquetadas permite detectar, antes del entrenamiento, errores de forma o de etiquetado que de otro modo pasarían inadvertidos.

<!--en:2294243a-->
## Ejercicios

<!--en:1e747f1f-->
1. [code] **Medias de las clases.** Calcule la imagen media de cada clase a partir del conjunto de entrenamiento y muestre las diez imágenes medias en una cuadrícula.
    1. Calcule la distancia euclidiana entre las imágenes medias de cada par de clases y presente las distancias en una tabla de $10 \times 10$. ¿Qué pares tienen las medias más cercanas? ¿Qué clase tiene la media más alejada de todas las demás?
    1. Prediga a partir de la tabla qué clases confundirá con mayor frecuencia un clasificador lineal y cuáles casi nunca confundirá. Guarde su predicción. En la :numref:`sec_softmax_scratch` calcularemos la respuesta.
    1. Nombre un par de clases que una persona distinga con facilidad aunque sus medias sean cercanas e indique en qué píxeles se aprecia la diferencia.

<!--en:b30b2618-->
2. [code] **Throughput del cargador.** La duración de una pasada por el conjunto de entrenamiento depende del tamaño del minilote y de la proporción del trabajo del pipeline que se ejecuta en paralelo.
    1. Cronometre una pasada completa de `train_dataloader` para cada instancia de `FashionMNIST`, con un valor distinto de `batch_size` en cada caso (1, 16, 64, 256 y 1024). Represente el throughput en imágenes por segundo en función de `batch_size`. Explique la forma de la curva a partir del costo adicional por lote y del trabajo por imagen.
    1. El pipeline de `tf.data` en `get_dataloader` no utiliza el atributo `num_workers` de `DataModule`. El paralelismo se configura por separado para cada etapa. Cronometre una pasada con el código tal como está. Después, repita la medición con `num_parallel_calls=tf.data.AUTOTUNE` en la llamada a `map` y con `.prefetch(tf.data.AUTOTUNE)` al final del pipeline. Indique en qué condiciones aumentar el paralelismo deja de reducir el tiempo.

<!--en:b30b2618-2-->
2. [code] **Throughput del cargador.** La duración de una pasada por el conjunto de entrenamiento depende del tamaño del minilote y de la proporción del trabajo del pipeline que se ejecuta en paralelo.
    1. Cronometre una pasada completa de `train_dataloader` para cada instancia de `FashionMNIST`, con un valor distinto de `batch_size` en cada caso (1, 16, 64, 256 y 1024). Represente el throughput en imágenes por segundo en función de `batch_size`. Explique la forma de la curva a partir del costo adicional por lote y del trabajo por imagen.
    1. El pipeline de `tf.data` en `get_dataloader` no utiliza el atributo `num_workers` de `DataModule`. El paralelismo se configura por separado para cada etapa. Cronometre una pasada con el código tal como está. Después, repita la medición con `num_parallel_calls=tf.data.AUTOTUNE` en la llamada a `map` y con `.prefetch(tf.data.AUTOTUNE)` al final del pipeline. Indique en qué condiciones aumentar el paralelismo deja de reducir el tiempo.

<!--en:2c202c24-->
2. [code] **Throughput del cargador.** La duración de una pasada por el conjunto de entrenamiento depende del tamaño del minilote y del tamaño de las imágenes que entrega el cargador.
    1. Cronometre una pasada completa de `train_dataloader` para cada instancia de `FashionMNIST`, con un valor distinto de `batch_size` en cada caso (1, 16, 64, 256 y 1024). Represente el throughput en imágenes por segundo en función de `batch_size`. Explique la forma de la curva a partir del costo adicional por lote y del trabajo por imagen.
    1. `batchify` cambia el tamaño de las imágenes de cada minilote cuando el cargador lo lee. Cronometre una pasada de `train_dataloader` para `FashionMNIST(resize=(s, s))` con $s$ = 28, 56, 112 y 224. Represente el tiempo en función del número de píxeles por imagen. ¿Qué parte del tiempo aumenta con el número de píxeles y cuál se mantiene constante?

<!--en:834d5fa5-->
3. [code] **Sobremuestreo y modelos lineales.** ● Considere el cambio de tamaño de $28 \times 28$ a $32 \times 32$ como una transformación lineal $\mathbf{x}' = \mathbf{A}\mathbf{x}$ que lleva los 784 píxeles originales a los 1024 de la imagen resultante. Las columnas de $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ son linealmente independientes.
    1. Demuestre que la regresión softmax con entrada $\mathbf{x}'$ puede representar exactamente los mismos clasificadores que la regresión softmax con entrada $\mathbf{x}$.
    1. Después de leer la :numref:`sec_softmax_scratch`, entrene `SoftmaxRegressionScratch` primero con datos de `FashionMNIST()` y luego con datos de `FashionMNIST(resize=(32, 32))`. En cada caso, asigne a `num_inputs` el número de píxeles por imagen. Compare la exactitud de ambos modelos en el conjunto de validación y explique cualquier diferencia a partir del resultado del apartado anterior.

<!--en:303e9696-->
[Discusiones](https://d2l.discourse.group/t/48)

<!--en:8ea5b6a1-->
[Discusiones](https://d2l.discourse.group/t/49)

<!--en:e3e1e385-->
[Discusiones](https://d2l.discourse.group/t/224)

<!--en:2445e033-->
[Discusiones](https://d2l.discourse.group/t/17980)

<!--en:654df33f-->
El conjunto de datos para clasificación de imágenes: Fashion-MNIST y los pipelines de datos<br>**Benchmark Fashion-MNIST · API de `DataModule` · disposición de los ejes del tensor · cargadores de minilotes · throughput del pipeline · depuración visual**

<!--en:242af7f7-->
::: {.slide title="Por qué se usa Fashion-MNIST como benchmark de visión en varios capítulos"}

<!--en:fb220909-->
[Selección del benchmark]{.kicker}

<!--en:6bcee1fe-->
Un buen benchmark para el desarrollo debe distinguir los modelos débiles de las arquitecturas más potentes, caber en memoria y permitir el entrenamiento en segundos:

<!--en:a5a1209d-->
- **MNIST (1998) es demasiado fácil:** Los modelos lineales alcanzan una exactitud de $\approx 92\%$ y las CNN pequeñas superan el $99\%$. Queda muy poco margen para probar ideas nuevas.

<!--en:5ee54d1d-->
- **ImageNet-1K (ILSVRC-2012) exige demasiado cómputo:** Con $1.2\text{M}$ de fotos en color repartidas en $1{,}000$ clases, cada experimento requiere horas de cálculo con varias GPU.

<!--en:95042594-->
- **Fashion-MNIST (2017) ofrece un buen equilibrio:** Puede sustituir directamente a MNIST porque conserva sus dimensiones, con $70{,}000$ imágenes de $28\times 28$. La regresión softmax lineal alcanza una exactitud de $\sim 83\%$ y las CNN superan el $90\%$.

<!--en:1f31cb57-->
::: {.slide title="Diez categorías equilibradas de prendas y accesorios"}

<!--en:bf1f79d1-->
[Taxonomía de las clases]{.kicker}

<!--en:4365e2e5-->
Fashion-MNIST contiene $6{,}000$ imágenes de entrenamiento y $1{,}000$ de prueba por cada una de sus $q = 10$ categorías de prendas y accesorios. Los índices empiezan en $0$ y toman los valores $0, \ldots, 9$:

<!--en:28263c77-->
- **Grupos por silueta:** $4$ prendas de torso con contorno rectangular (`0, 2, 4, 6`), $3$ tipos de calzado (`5, 7, 9`) y $3$ siluetas distintas (`1` pantalón, `3` vestido, `8` bolso)

<!--en:eebb18ff-->
::: {.slide title="Encapsulación de Fashion-MNIST en un DataModule"}

<!--en:ab1af787-->
[Pipeline de datos orientado a objetos]{.kicker}

<!--en:c905e05f-->
`FashionMNIST` es una subclase de `d2l.DataModule`. Con `resize=(h, w)` se cambia la resolución sin escribir nuevo código de entrenamiento:

<!--en:daa6aa4a-->
::: {.slide title="Cambio de escala de los valores de píxel en el módulo de datos"}

<!--en:ab1af787-2-->
[Pipeline de datos orientado a objetos]{.kicker}

<!--en:5e2e9ef9-->
- **Normalización antes del modelo:** Los valores originales de los píxeles de 8 bits (`uint8` en $[0, 255]$, fondo oscuro $= 0$) se convierten a `float32` y se llevan al intervalo $[0, 1]$ antes de que el cargador entregue el minilote.

<!--en:a3dc4c9b-->
- **Un solo punto de modificación:** Como el cambio de escala se define en el `DataModule`, todos los modelos que cargan Fashion-MNIST reciben las mismas entradas en $[0, 1]$.

<!--en:5d22d1a4-->
::: {.slide title="Verificación de las particiones oficiales de entrenamiento y de prueba usada para validación"}

<!--en:7b706305-->
[Particiones del conjunto de datos y errores frecuentes]{.kicker}

<!--en:b7b0ad97-->
Al crear una instancia con `FashionMNIST()`, se cargan en memoria las $60{,}000$ imágenes de la partición oficial de entrenamiento y las $10{,}000$ de la partición oficial de prueba:

<!--en:aa5474af-->
- **Huella de memoria reducida:** Con $784$ píxeles por imagen, las $60{,}000$ imágenes de entrenamiento ocupan $\approx 47\text{ MB}$ en `uint8` o $\approx 188\text{ MB}$ en `float32`.

<!--en:d75004c7-->
- **Precaución al reutilizar el conjunto de prueba:** Como Fashion-MNIST solo incluye dos particiones, `data.val` usa las $10\text{k}$ imágenes de prueba para la validación (en §{chap_classification_generalization} se cuantifica cuánto se sobreestima el rendimiento al reutilizar estos datos).

<!--en:0c406a0a-->
::: {.slide title="Por qué MXNet lee directamente los archivos binarios IDX originales" only="mxnet"}

<!--en:2e837f54-->
[Reproducibilidad entre frameworks]{.kicker}

<!--en:8ca07960-->
¿Por qué MXNet interpreta directamente los archivos oficiales `*-ubyte.gz` en vez de llamar a `gluon.data.vision.FashionMNIST`?

<!--en:2b5cce62-->
- **Partición no estándar en la función auxiliar de Gluon:** La función auxiliar integrada en Gluon toma aproximadamente el $80\%$ de sus $10{,}000$ imágenes de «prueba» de la partición de **entrenamiento** publicada.

<!--en:392e5ab8-->
- **Comparabilidad entre frameworks:** La lectura directa de los archivos binarios IDX oficiales (sin leer la cabecera de $16$ bytes de las imágenes ni la de $8$ bytes de las etiquetas) garantiza que todos los frameworks usen las mismas particiones de $60\text{k} + 10\text{k}$ imágenes.

<!--en:75dae6bc-->
::: {.slide title="Construcción del cargador de minilotes"}

<!--en:072b7a25-->
[Barajado y procesamiento por lotes]{.kicker}

<!--en:03c4cfa2-->
El método `get_dataloader(train)` encapsula el conjunto de datos en un cargador de minilotes iterable:

<!--en:4e70ebd1-->
::: {.slide title="Barajado en cada época y lote final incompleto"}

<!--en:072b7a25-2-->
[Barajado y procesamiento por lotes]{.kicker}

<!--en:b613bdf8-->
- **Barajado en cada época (`shuffle=train`):** En cada época se vuelven a barajar los $60{,}000$ índices de entrenamiento. Los ejemplos de validación se recorren en un orden determinista.

<!--en:c61d2324-->
- **Conservación del minilote final incompleto:** Con `batch_size=64`, la igualdad $60{,}000 = 937 \times 64 + 32$ da $938$ lotes por época sin descartar ningún ejemplo.

<!--en:3ab9e463-->
::: {.slide title="Orden de los ejes de una imagen con los canales al principio o al final" only="pytorch,mxnet"}

<!--en:89169841-->
[Convenciones de los frameworks para los tensores]{.kicker}

<!--en:c59b6981-->
Una imagen en escala de grises ($c = 1$, $h = 28$, $w = 28$) se almacena como un tensor 3D. La posición del eje de canales depende del framework:

<!--en:2017e56d-->
- **Canales al principio $(c, h, w) = (1, 28, 28)$:** Este framework coloca el eje de canales antes de los ejes espaciales (`NCHW` para un minilote).

<!--en:5f8d4a20-->
- **La otra convención:** Con los canales al final $(h, w, c)$ (`NHWC`), los canales de cada píxel se almacenan juntos. Al aplanar la imagen se obtienen las mismas $784$ características con ambas convenciones.

<!--en:79ff072e-->
::: {.slide title="Orden de los ejes de una imagen con los canales al principio o al final" only="tensorflow,jax"}

<!--en:89169841-2-->
[Convenciones de los frameworks para los tensores]{.kicker}

<!--en:c59b6981-2-->
Una imagen en escala de grises ($c = 1$, $h = 28$, $w = 28$) se almacena como un tensor 3D. La posición del eje de canales depende del framework:

<!--en:5297f67f-->
- **Canales al final $(h, w, c) = (28, 28, 1)$:** Este framework coloca el eje de canales después de los ejes espaciales (`NHWC` para un minilote).

<!--en:ee88cca1-->
- **La otra convención:** Con los canales al principio $(c, h, w)$ (`NCHW`), cada canal ocupa un plano contiguo en memoria. Al aplanar la imagen se obtienen las mismas $784$ características con ambas convenciones.

<!--en:45502e6e-->
::: {.slide title="Inspección de un minilote completo de imágenes y etiquetas"}

<!--en:250b91a1-->
[Tensores 4D de imágenes y vectores 1D de etiquetas]{.kicker}

<!--en:dfc87e63-->
Al apilar $n = 64$ imágenes, se añade un eje de lote al principio de `X`. El vector 1D de enteros `y` contiene las etiquetas correspondientes:

<!--en:ec5ae56b-->
- **Huella de memoria del minilote:** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$ ($\approx 803\text{ KB}$ con $n = 256$)

<!--en:76a108cb-->
- **Aplanamiento para modelos lineales:** Al cambiar la forma de `X` a `(-1, 784)`, se obtiene $\mathbf{X} \in \mathbb{R}^{n \times 784}$ tanto con `NCHW` como con `NHWC`.

<!--en:6778a1a6-->
::: {.slide title="Medición del throughput del cargador de datos por separado"}

<!--en:be6df23a-->
[Análisis de cuellos de botella del sistema]{.kicker}

<!--en:0e92e41a-->
Antes de conectar una red neuronal, cronometrar siempre una pasada completa del cargador `train_dataloader()` por separado:

<!--en:88677add-->
- **Cota inferior del tiempo por época:** La carga de datos y la ejecución del modelo forman un pipeline productor-consumidor. Por eso, una época de entrenamiento dura al menos tanto como una pasada del cargador de datos por sí solo.

<!--en:531fcaa9-->
::: {.slide title="Diagnóstico de cuellos de botella en el pipeline de datos"}

<!--en:4449fc1d-->
[Ejecución simultánea del productor y el consumidor]{.kicker}

<!--en:ade3b69c-->
Mientras la GPU procesa un lote, los procesos de carga de la CPU precargan el siguiente en segundo plano. Si esos lotes son, respectivamente, el $b + 1$ para la CPU y el $b$ para la GPU, el tiempo por época satisface la siguiente desigualdad:

<!--en:432b519e-->
- **Tamaño del lote pequeño ($n = 1$ o $16$):** Predomina el costo adicional de iniciar en Python el procesamiento de cada lote (`T_load >> T_compute`) y la GPU queda a la espera de datos.

<!--en:953472f5-->
- **Número de procesos de carga:** Con `num_workers=0`, cada paso debe esperar a que terminen de cargarse los datos. Una vez que $T_{\text{load}} < T_{\text{compute}}$, añadir más procesos ya no acelera el entrenamiento.

<!--en:55577406-->
::: {.slide title="Visualización de minilotes etiquetados antes del entrenamiento"}

<!--en:ed2a54a4-->
[Inspección preventiva de los datos]{.kicker}

<!--en:0ed0c665-->
Los errores silenciosos en los datos, como una correspondencia desplazada entre imágenes y etiquetas, ejes espaciales transpuestos o canales desordenados, nunca provocan errores de sintaxis. Mostrar siempre primero una cuadrícula de imágenes con sus etiquetas:

<!--en:c9708f00-->
- **Eliminación del eje de canal unitario:** Al cambiar la forma de `X` a `(-1, *self.resize)`, se elimina el eje de canal de longitud $1$ tanto de `(n, 1, h, w)` como de `(n, h, w, 1)`.

<!--en:b3690aa4-->
::: {.slide title="Qué errores del modelo se pueden prever por la silueta de las prendas"}

<!--en:a2cb3498-->
[Previsión de errores por inspección visual]{.kicker}

<!--en:b1db23f1-->
Al mostrar las tres primeras imágenes de validación de cada categoría, con una columna por clase, se ve de inmediato qué clases le costará distinguir a un clasificador lineal basado en plantillas:

<!--en:6550ae41-->
**Grupos por silueta:** Los pantalones (`1`) y los bolsos (`8`) tienen contornos inconfundibles. Las sandalias (`5`), las zapatillas deportivas (`7`) y los botines (`9`) forman un grupo de calzado. Las cuatro prendas que cubren el torso (**camiseta `0`, suéter `2`, abrigo `4`, camisa `6`**) tienen siluetas rectangulares casi idénticas a una resolución de $28 \times 28$.

<!--en:12288d86-->
::: {.slide title="Repaso de conceptos: formas, lotes y depuración visual"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:33f6c107-->
Tres preguntas prácticas para comprobar si se entiende cómo funciona el pipeline de `FashionMNIST`:

<!--en:b16f38c9-->
1. **Recuento de minilotes:** Al pasar a `batch_size=256` en §{sec_softmax_scratch}, ¿cuántos minilotes se obtienen en una época de entrenamiento ($60{,}000$ imágenes) y cuántas imágenes contiene el último minilote?

<!--en:0d67d6d5-->
2. **Errores visuales y numéricos:** ¿Cuáles de estos cuatro errores se ven de inmediato en una cuadrícula de imágenes de `data.visualize` y cuáles pasan inadvertidos? *(a)* Etiquetas desplazadas en $+1$, *(b)* imágenes transpuestas $(h \leftrightarrow w)$, *(c)* píxeles sin normalizar en $[0, 255.0]$, *(d)* cada imagen aparece dos veces por época.

<!--en:1602c854-->
3. **Invariancia ante el sobremuestreo:** Si se usa `resize=(32, 32)` ($1{,}024$ píxeles por interpolación bilineal $\mathbf{x}' = \mathbf{A}\mathbf{x}$), ¿aumenta la capacidad expresiva de un clasificador softmax lineal?

<!--en:074c68ab-->
**Respuestas:** **(1)** Como $60{,}000 = 234 \times 256 + 96$, se obtienen $235$ minilotes por época, con $96$ imágenes en el último lote (en validación, $39 \times 256 + 16 \to 40$ lotes). **(2)** Los errores *(a)* y *(b)* se ven a simple vista (títulos incorrectos y prendas de lado). El error *(c)* pasa inadvertido porque `imshow` determina automáticamente los límites `[vmin, vmax]` a partir de las intensidades de la imagen. Para detectar *(d)* hay que comprobar `len(dataloader)`. **(3)** No. Toda puntuación lineal $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ ya es una puntuación lineal de los $784$ píxeles originales.

<!--en:604fe64c-->
::: {.slide title="Resumen del pipeline de datos de Fashion-MNIST"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:a132a410-->
| Etapa del pipeline | Especificación / forma | Consecuencias para el sistema y el modelado |

<!--en:29bb5206-->
| **Particiones del conjunto de datos** | $60{,}000$ imágenes de entrenamiento / $10{,}000$ de prueba usadas para validación ($6\text{k} / 1\text{k}$ por clase) | Igual número de imágenes en cada una de las $10$ categorías de prendas y accesorios. Las imágenes de entrenamiento ocupan $\approx 188\text{ MB}$ en `float32` |

<!--en:530280f7-->
| **Codificación de los píxeles** | Valores originales `uint8` $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | Fondo oscuro $= 0$. El cambio de escala mantiene los logits lineales iniciales $\mathbf{W}^\top\mathbf{x}$ cerca de $0$ |

<!--en:afbfee75-->
| **Tensor del minilote `X`** | `(n, 1, 28, 28)` (canales al principio) o `(n, 28, 28, 1)` (canales al final), según el framework | $n = 64 \to 200\text{ KB}$ y $n = 256 \to 803\text{ KB}$. Al aplanar cada imagen para las capas lineales, el tensor toma la forma `(n, 784)` |

<!--en:9b179642-->
| **Vector de etiquetas `y`** | Tensor 1D de enteros de forma `(n,)` con valores en $\{0, \ldots, 9\}$ | Almacena directamente los índices de clase, que empiezan en $0$. `text_labels` convierte los índices en nombres de prendas |

<!--en:9467e747-->
| **Recorrido en cada época** | $938$ lotes con $n=64$ ($235$ con $n=256$) | En cada época se baraja la partición de entrenamiento y se conserva el último lote incompleto para aprovechar todos los ejemplos |

<!--en:afc26c27-->
| **Cota superior del throughput** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | Medir siempre el throughput del cargador por separado y ajustar `batch_size` y el paralelismo de los procesos de carga |
