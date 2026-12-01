<!--en:f5b9081b-->
# Computación

<!--en:d5436961-->
Hasta ahora hemos dejado en manos de los frameworks la construcción de los modelos, la gestión de sus parámetros, la inicialización y la ejecución en los dispositivos. Para pasar de los prototipos de un libro de texto a los sistemas de producción a gran escala, necesitamos entender cómo funcionan esos mecanismos. Entrenar con Adam un modelo de lenguaje de 8000 millones de parámetros en punto flotante de 32 bits requiere 128 GB para los parámetros, los gradientes y el estado del optimizador antes de almacenar una sola activación. El entrenamiento se distribuye entre miles de GPU y los fallos de hardware lo interrumpen cada pocas horas. A esa escala, es esencial entender cómo los frameworks representan e inicializan los modelos, hacen cálculos con ellos y los guardan.

<!--en:6ddf6de1-->
Todo el capítulo se basa en una estructura de datos. Una red neuronal es un *árbol de módulos* cuyas hojas contienen su *estado*. Este abarca tanto los parámetros entrenables como los búferes fijos, y cada uno se identifica por su ruta desde la raíz. En la primera mitad del capítulo desarrollamos esta abstracción y vemos cómo las operaciones del framework recorren el árbol. Empezamos por las jerarquías de módulos, el registro de módulos hijos en contenedores, las conexiones de salto residuales, la inferencia diferida de la forma y las funciones de construcción que crean modelos a partir de una configuración (:numref:`sec_model_construction`). Luego examinamos el árbol de estado para distinguir los parámetros entrenables de los búferes no entrenables. Deducimos por qué el entrenamiento con Adam en fp32 necesita un mínimo de 16 bytes por parámetro, contamos los parámetros sin reservar memoria y vemos cómo compartir o congelar pesos (:numref:`sec_parameters`). Después pasamos de las reglas de varianza por capa a la inicialización del árbol completo y de las redes residuales. Vemos por qué, sin un factor de escala, las ramas residuales multiplican la varianza de las activaciones por $(1 + g^2)^N$. Estudiamos cómo se estabilizan las redes residuales profundas al multiplicar la proyección de salida de cada rama por $1/\sqrt{N}$ o al inicializarla a cero (:numref:`sec_init_param`). Por último, ampliamos el framework con capas sin estado, capas con parámetros (`RMSNorm`) y capas con búferes fijos (`RandomFeatures`). Con el estimador de paso directo (en inglés, straight-through estimator) definimos una regla personalizada para la pasada hacia atrás (:numref:`sec_custom_layer`).

<!--en:9959aaf9-->
En la segunda mitad pasamos de la estructura del modelo a la representación numérica, la persistencia, la ejecución en el hardware y el diagnóstico. Comparamos fp32, fp16 y bf16 y explicamos por qué, con pesos de 16 bits, las actualizaciones pequeñas se pierden por redondeo. Vemos cómo el entrenamiento con precisión mixta combina pesos maestros (en inglés, master weights) en fp32 con cálculos de 16 bits y, en fp16, con el escalado de la pérdida (en inglés, loss scaling) (:numref:`sec_numerics`). Luego comparamos los archivos `pickle`, cuya carga es insegura, con los archivos `safetensors`, que no contienen código. Creamos checkpoints atómicos de cinco partes para reanudar el entrenamiento con resultados idénticos bit a bit. Al cargar redes troncales preentrenadas (en inglés, pretrained backbones), comprobamos si faltan claves o si aparecen claves inesperadas (:numref:`sec_read_write`). Por último, colocamos tensores y modelos en las GPU y medimos con precisión cuánto tardan en ejecutarse los comandos de las colas asíncronas. Analizamos el uso de la memoria de la GPU y el guardado selectivo de activaciones (en inglés, activation checkpointing), que requiere memoria de orden $O(\sqrt{K})$ para las activaciones (:numref:`sec_use_gpu`). Combinamos el control de las semillas de los generadores de números seudoaleatorios y el determinismo de la GPU con puntos de extensión (en inglés, hooks) que permiten observar las pasadas hacia adelante y hacia atrás sin modificarlas (:numref:`sec_repro`).

<!--en:5dd576ec-->
## Recursos y lecturas complementarias {.unnumbered}

<!--en:a64691d2-->
Cada uno de los siguientes recursos indica qué secciones del capítulo complementa. Todos se pueden consultar gratis en línea, salvo que se indique lo contrario.

<!--en:f3e47eb0-->
**Libros**

<!--en:d3974bde-->
- [Deep Learning with PyTorch (Stevens, Antiga y Viehmann)](https://web.archive.org/web/20211012030609/https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf). Copia archivada del PDF gratuito del equipo de PyTorch. La parte 1 trata los tensores, el almacenamiento, la diferenciación automática y `nn.Module` al mismo nivel que la :numref:`sec_model_construction` y la :numref:`sec_parameters`.

<!--en:d790fd9e-->
- [Machine Learning Systems (Vijay Janapa Reddi)](https://mlsysbook.ai/). Libro gratuito en línea que aborda los temas del capítulo desde la perspectiva de los sistemas. Abarca los frameworks, los pipelines de datos, la infraestructura de entrenamiento y el despliegue eficiente (:numref:`sec_use_gpu`, :numref:`sec_repro`).

<!--en:51311a3d-->
**Cursos y clases en video**

<!--en:c7ced7f4-->
- [CMU 10-414/714: Deep Learning Systems (Chen y Kolter)](https://dlsyscourse.org/). Clases y ejercicios gratuitos en los que los estudiantes construyen «needle», un framework en miniatura con diferenciación automática, módulos, inicialización y compatibilidad con GPU (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_use_gpu`).

<!--en:7dee2f99-->
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html). Serie gratuita de videos en la que se implementan desde cero la diferenciación automática, los módulos y los bucles de entrenamiento usando solo Python (:numref:`sec_model_construction`, :numref:`sec_custom_layer`).

<!--en:b066c45d-->
- [fast.ai Part 2: Deep Learning Foundations (Howard et al.)](https://course.fast.ai/Lessons/part2.html). Curso gratuito en el que se reconstruye un framework de entrenamiento a partir de operaciones con tensores. Abarca los módulos, la inicialización y la precisión mixta (:numref:`sec_model_construction`, :numref:`sec_init_param`, :numref:`sec_numerics`).

<!--en:b24c3731-->
**Tutoriales, apuntes y recursos interactivos**

<!--en:84cbfaef-->
- [PyTorch internals (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/). Guía sobre el funcionamiento interno de PyTorch que profundiza un nivel más que la :numref:`sec_model_construction` en los tensores, los strides, el despacho de operaciones y la diferenciación automática.

<!--en:565210e5-->
- [JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html) explica el diseño funcional de JAX a partir de dificultades habituales relacionadas con las funciones puras, las claves explícitas del generador de números seudoaleatorios (PRNG) y las restricciones de la compilación JIT (:numref:`sec_parameters`, :numref:`sec_repro`).

<!--en:599e8531-->
- [Train With Mixed Precision (NVIDIA)](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) es la guía del fabricante sobre la aritmética en fp16 y bf16 y el escalado de la pérdida. La :numref:`sec_numerics` recoge sus ideas principales.

<!--en:57c07d87-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (David Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) es la obra de referencia para entender todos los problemas de redondeo y desbordamiento que se tratan en la :numref:`sec_numerics`.

<!--en:3dcc9c62-->
- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html) explica desde los principios básicos el cómputo, el ancho de banda de memoria y el costo adicional que introduce el framework (:numref:`sec_use_gpu`).

<!--en:d8f41a16-->
- [safetensors (Hugging Face)](https://huggingface.co/docs/safetensors/index) describe el formato de archivo que permite compartir pesos sin ejecutar código al cargarlos y explica por qué sustituyó a los checkpoints basados en pickle (:numref:`sec_read_write`).

<!--en:00a668af-->
- [Reproducibility (notas de PyTorch)](https://pytorch.org/docs/stable/notes/randomness.html) complementa la :numref:`sec_repro` con una descripción de las opciones que controlan el determinismo, su costo en rendimiento y sus limitaciones.

<!--en:d63f4e40-->
**Artículos fundamentales**

<!--en:6dad5c08-->
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul y Siskind, 2018, *JMLR*)](https://jmlr.org/papers/v18/17-468.html) es la revisión de referencia sobre los modos directo e inverso de la diferenciación automática, el algoritmo en que se basa cada gradiente personalizado de la :numref:`sec_custom_layer`.

<!--en:f8791fdd-->
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740) introdujo el método que combina fp16, pesos maestros y escalado de la pérdida en la :numref:`sec_numerics`.

<!--en:303a71d3-->
- [PyTorch: An Imperative Style, High-Performance Deep Learning Library (Paszke et al., 2019)](https://arxiv.org/abs/1912.01703) explica las decisiones de diseño que sustentan el estilo imperativo de la :numref:`sec_model_construction` y la :numref:`sec_use_gpu`, entre ellas la ejecución inmediata, la diferenciación automática y el asignador de memoria con caché.

<!--en:8c19e674-->
Computación en aprendizaje profundo: del código de los prototipos a los sistemas de producción<br>**árboles de módulos · estado de los parámetros · inicialización · capas personalizadas · cálculo numérico · checkpoints · GPU · reproducibilidad**

<!--en:7ca5d243-->
::: {.slide title="De un MLP con 4 arrays a un modelo fundacional de 8000 millones de parámetros"}

<!--en:961550ab-->
[El reto de los sistemas]{.kicker}

<!--en:f970f620-->
- **Capacidad de memoria (mínimo de `128 GB`):** Almacenar 8000 millones de pesos requiere `16 GB` en formato `bfloat16`, pero entrenar con Adam en `float32` requiere `128 GB` para los parámetros, los gradientes y los momentos del optimizador antes de calcular una sola activación.

<!--en:c3e2c46f-->
- **Estabilidad numérica y precisión:** Sin un cambio de escala, las ramas residuales multiplican la varianza de las activaciones por $2^{32}$ al cabo de 32 bloques. Con pesos de 16 bits, las actualizaciones pequeñas se pierden por redondeo sin que se advierta.

<!--en:075308b7-->
- **Tolerancia a fallos, seguridad y ejecución asíncrona en GPU:** Checkpoints atómicos (`96 GB`), `safetensors` frente al riesgo de ejecución remota de código con `pickle`, mediciones de tiempo sincronizadas con la GPU y puntos de extensión no invasivos en las capas

<!--en:798ec937-->
::: {.slide title="El modelo como árbol de módulos, la abstracción común"}

<!--en:fc6976eb-->
[Modelo mental central]{.kicker}

<!--en:127806f1-->
- **Direccionamiento por rutas estructuradas:** La ruta desde el módulo raíz identifica de forma única cada parámetro y cada búfer no entrenable (p. ej., bloque 1, capa 0, peso).

<!--en:c82ab8fd-->
- **Recorrido común del árbol:** Al configurar el optimizador, inicializar el modelo, serializarlo con `safetensors`, convertir tipos de datos, colocar el modelo en la GPU o aplicar puntos de extensión, se recorren de forma recursiva los módulos hijos registrados.

<!--en:d30ce925-->
- **Regla implícita del registro:** Si una capa o un tensor se guarda en un atributo o una lista de Python y queda fuera del registro de módulos, los optimizadores no lo ven, los checkpoints no lo incluyen y no se transfiere a la GPU con el modelo.

<!--en:347e847f-->
::: {.slide title="Recorrido del capítulo §{num:chap_computation}: arquitectura, estado y ejecución"}

<!--en:8b8a96b7-->
[Recorrido por la arquitectura y los sistemas]{.kicker}

<!--en:e20c1d9c-->
- **Estructura y estado del modelo (§§{sec_model_construction}–§{num:sec_custom_layer}):** Árboles de módulos y registro mediante `__setattr__`, mínimo de $16\text{ B/param}$ para entrenar con Adam en `fp32`, vinculación de pesos, crecimiento de la varianza residual por un factor de $(1+g^2)^N$ ($g = 1/\sqrt{N}$), `RMSNorm`, búferes fijos y estimador de paso directo

<!--en:392bb4e2-->
- **Precisión, E/S y hardware (§§{sec_numerics}–§{num:sec_repro}):** Pesos maestros en `fp32` con cálculos en `bf16`/`fp16`, carga sin copia con `safetensors` y checkpoints atómicos de 5 partes, colas asíncronas de la GPU, guardado selectivo de activaciones con memoria de orden $O(\sqrt{K})$, inicialización del PRNG con una semilla y puntos de extensión en las pasadas hacia adelante y hacia atrás

<!--en:5b6075a6-->
::: {.slide title="Benchmarks utilizados a lo largo del capítulo"}

<!--en:418d9f93-->
[Cifras de referencia]{.kicker}

<!--en:84dc51a2-->
- **Número de parámetros y uso de memoria según la escala (§§{sec_model_construction}–§{num:sec_parameters}, §{sec_numerics}):** MLP residual de ejemplo con 4 bloques ($729{,}866$ parámetros) frente a Llama 3 8B ($291$ tensores, `16 GB` para los pesos en `bf16` durante la inferencia y un mínimo de `128 GB` para entrenar en `fp32` con Adam)

<!--en:18c93e45-->
- **Estabilidad de la señal y E/S (§{sec_init_param}, §{sec_read_write}):** Con $g = 1/\sqrt{N}$, la desviación estándar de las activaciones crece como máximo por un factor de $\sqrt{e} \approx 1.65\times$ en 32 bloques (frente a $65{,}536\times$ sin cambio de escala). Los checkpoints de 5 partes y `96 GB` permiten reanudar el entrenamiento y reproducir los resultados bit a bit.

<!--en:7b14e43e-->
- **Memoria de activaciones (§{sec_use_gpu}):** Al dividir $K = 16$ bloques en segmentos de $s = \sqrt{K} = 4$ bloques, se reduce la memoria del paso ($1.1\text{ GiB} \to 0.45\text{ GiB}$). Esta cifra mide el pico de memoria adicional a la que ocupan los parámetros y las entradas.

<!--en:15d021a2-->
::: {.slide title="Guía de lectura del capítulo"}

<!--en:72fdbd10-->
[Guía de estudio e ingeniería]{.kicker}

<!--en:5ba38583-->
Cada sección combina código que se puede ejecutar en varios frameworks con técnicas de diagnóstico del sistema para prevenir fallos que pasarían inadvertidos durante el entrenamiento:

<!--en:93729ff5-->
- **Recorrido básico de lectura:** Leer **§{sec_model_construction}–§{sec_init_param}** para dominar el registro de módulos, el recuento de parámetros y búferes y el efecto del factor de escala de las ramas residuales sobre la varianza de las activaciones. Continuar con **§{sec_numerics}–§{sec_use_gpu}** para estudiar la precisión mixta, el guardado seguro de checkpoints y la gestión de la memoria de la GPU.

<!--en:39e92d3c-->
- **Convenciones propias de cada framework:** Prestar especial atención a cómo gestiona el framework los contenedores de tipo lista, la inferencia diferida de la forma, el estado del generador de números seudoaleatorios (PRNG) y la compilación de grafos.

<!--en:4b6f6be4-->
- **Hábitos de diagnóstico para adoptar desde el principio:** Contar los bytes que ocupan los parámetros y las activaciones antes de iniciar el entrenamiento. Comprobar las desviaciones estándar iniciales de las activaciones con una sola pasada hacia adelante. Cada vez que se carguen pesos externos, comprobar si faltan claves o si aparecen claves inesperadas.
