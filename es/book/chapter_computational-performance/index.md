<!--en:89775820-->
# Rendimiento computacional

<!--en:549c6289-->
Hasta ahora, para entrenar cada modelo, escribíamos el código de la red, iniciábamos el bucle de entrenamiento y esperábamos. Dábamos por sentados el tiempo por paso y el consumo de memoria. Este enfoque deja de funcionar cuando el entrenamiento tarda días, el modelo no cabe en la GPU o añadir una segunda GPU ralentiza el entrenamiento. Consideremos el GPT de la :numref:`sec_gpt` con el doble de anchura para darle más trabajo a la GPU. Si dividimos el número de operaciones aritméticas de un paso por la tasa máxima de cálculo de la GPU, obtenemos la duración mínima del paso. Al medirlo, comprobamos que tarda varias veces más. ¿En qué se va el resto del tiempo?

<!--en:9065c484-->
Quienes diseñan arquitecturas de computadoras se plantearon esta pregunta mucho antes de que surgiera en el aprendizaje profundo. En la década de 1990, la velocidad de los procesadores ya superaba tanto a la de la memoria que muchos programas pasaban la mayor parte del tiempo a la espera de datos. En 2009, Williams, Waterman y Patterson resumieron el efecto de ese desfase en el modelo *roofline* :cite:`Williams.Waterman.Patterson.2009`. La velocidad de un programa tiene dos límites, uno impuesto por la capacidad de cálculo de las unidades aritméticas y otro por la tasa a la que la memoria suministra los bytes necesarios. Cuando controlamos una GPU desde Python, el costo de enviar cada operación desde el sistema anfitrión (en inglés, host) impone un tercer límite. El cambio que acelera un paso depende de cuál de los tres límites lo frena. Así se explican decisiones de capítulos anteriores, como el uso de minilotes grandes y de números de 16 bits (:numref:`sec_numerics`). El método consiste en contar las operaciones aritméticas y los bytes transferidos en un paso, predecir cuánto tardará, medir el tiempo y explicar la diferencia.

<!--en:c6fc2e2b-->
El capítulo se apoya en la :numref:`sec_perf_model`, donde introducimos la *intensidad aritmética* (el número de operaciones de punto flotante, abreviadas FLOP, por cada byte que transfiere una operación) y aplicamos el método. En la sección sobre hardware (:numref:`sec_hardware`) vemos de dónde provienen la capacidad de cálculo y el ancho de banda. La compilación (:numref:`sec_compilation`) y las técnicas de gestión de memoria de la :numref:`sec_memory_precision` son las herramientas que usa a diario la mayoría de quienes trabajan con una sola GPU. En las tres secciones siguientes pasamos a varias GPU. Primero estudiamos el paralelismo de datos desde sus fundamentos (:numref:`sec_multi_gpu`) y luego en la práctica (:numref:`sec_multi_gpu_concise`). Con la partición del estado de entrenamiento (en inglés, sharding), repartimos los pesos, los gradientes y el estado del optimizador entre las GPU (:numref:`sec_sharding`). Así podemos entrenar modelos que no caben en una sola GPU. Por último, en el estudio de caso (:numref:`sec_fast_transformer`) retomamos el GPT anterior con una GPU y con cuatro, y desglosamos en milisegundos el tiempo de un paso de entrenamiento.

<!--en:db7377ea-->
Suponemos que sabe medir el tiempo de ejecución del código en la GPU y consultar el pico de memoria (:numref:`sec_use_gpu`). También damos por conocidos los formatos bf16 y tf32 (:numref:`sec_numerics`), el GPT y su caché de claves y valores (en inglés, key–value cache) (:numref:`sec_gpt`, :numref:`sec_kv-cache`). Todas las mediciones se hicieron en un único anfitrión con cuatro tarjetas RTX 4090, PyTorch 2.11 y JAX 0.12. En su equipo los tiempos serán distintos. Los recuentos de FLOP y de bytes serán los mismos, al igual que el método para estimar los tiempos a partir de ellos.

<!--en:d3fc9c8f-->
Rendimiento computacional: modelos roofline, hardware, compiladores y escalado con varias GPU<br>**intensidad aritmética · cotas del modelo roofline y del tiempo de envío · memoria y precisión · fusión y grafos CUDA · operaciones colectivas y FSDP**

<!--en:9cfc653f-->
::: {.slide title="Cuatro cuellos de botella del entrenamiento: tiempo y capacidad"}

<!--en:acc8203e-->
[El problema central]{.kicker}

<!--en:83f99cd3-->
- **Capacidad de cálculo ($P$) frente a ancho de banda ($\beta$):** Los productos matriciales GEMM de gran tamaño ($8192^2$) en `bf16` saturan los Tensor Core cerca de $165\text{ TFLOP/s}$. Las sumas elemento a elemento ($I = 0.25$) se quedan en $0.25\text{ TFLOP/s}$.

<!--en:c1bba8c6-->
- **Envío de operaciones desde el anfitrión ($h$):** Lanzar kernels desde Python en modo de ejecución inmediata cuesta $10\text{--}100\,\mu\text{s}$ por operación. La GPU permanece inactiva entre llamadas que duran microsegundos.

<!--en:98072254-->
- **Capacidad de memoria ($C$):** Un GPT de mil millones de parámetros con Adam en `fp32` ocupa $16N \approx 15.1\text{ GiB}$ de los $24\text{ GiB}$ de la tarjeta antes de almacenar las activaciones de un solo token.

<!--en:d4347d14-->
::: {.slide title="Tres cotas inferiores del tiempo de ejecución y punto de transición del modelo roofline"}

<!--en:fdea0be7-->
[Modelo analítico unificador]{.kicker}

<!--en:37d5a07f-->
- **Intensidad aritmética ($I = \textrm{FLOPs}/\textrm{bytes}$):** Número de operaciones de punto flotante por byte transferido entre la DRAM externa al chip y los registros o la SRAM del chip

<!--en:f13f4db5-->
- **Punto de transición ($I^* = P/\beta$):** Intensidad aritmética a la que el techo de ancho de banda $I\beta$ coincide con el techo de cómputo $P$ ($I^* \approx 164\text{ FLOP/B}$ en `bf16` en la RTX 4090 y $\sim 295$ en la H100)

<!--en:81da9a50-->
- **Escalado con varias GPU:** Al repartir el trabajo entre $k$ GPU, se añaden la latencia de la operación colectiva y el tiempo de transferencia. En la suma $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$, el coeficiente del enlace se expresa en tiempo por byte.

<!--en:f822e7b2-->
::: {.slide title="Cinco constantes de hardware del sistema anfitrión de pruebas" only="pytorch"}

<!--en:58ad8689-->
[Máquina de referencia]{.kicker}

<!--en:64333825-->
- **Capacidad de cálculo y ancho de banda ($P, \beta, I^*$):** Cada una de las cuatro RTX 4090 de $24\text{ GiB}$ alcanza $P = 165.2\text{ TFLOP/s}$ (`bf16`) y un ancho de banda de DRAM de $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:aa13136d-->
- **Envío desde el anfitrión ($h$):** Enviar una sola operación tarda $\sim 13\,\mu\text{s}$.

<!--en:c64da95f-->
- **Enlace entre GPU ($\beta_{\textrm{link}}$):** Las operaciones allreduce por PCIe 4.0 que pasan por la memoria del anfitrión alcanzan un ancho de banda de bus de $\sim 2.4\text{ GB/s}$ ($0.42\text{ ns/B}$).

<!--en:07e28794-->
::: {.slide title="Cinco constantes de hardware del sistema anfitrión de pruebas" only="jax"}

<!--en:58ad8689-2-->
[Máquina de referencia]{.kicker}

<!--en:64333825-2-->
- **Capacidad de cálculo y ancho de banda ($P, \beta, I^*$):** Cada una de las cuatro RTX 4090 de $24\text{ GiB}$ alcanza $P = 165.2\text{ TFLOP/s}$ (`bf16`) y un ancho de banda de DRAM de $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:8931d8c6-->
- **Envío desde el anfitrión ($h$):** Sin compilación JIT, enviar una sola operación tarda $50\text{--}100\,\mu\text{s}$.

<!--en:c64da95f-2-->
- **Enlace entre GPU ($\beta_{\textrm{link}}$):** Las operaciones allreduce por PCIe 4.0 que pasan por la memoria del anfitrión alcanzan un ancho de banda de bus de $\sim 2.4\text{ GB/s}$ ($0.42\text{ ns/B}$).

<!--en:84b25b7f-->
::: {.slide title="Organización temática del capítulo §{num:chap_performance}"}

<!--en:ddfd1d8f-->
[Estructura del capítulo]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Modelo roofline y hardware:** Intensidad aritmética, medición de tiempos con sincronización, jerarquía de memoria, multiprocesadores de flujo (SM), Tensor Core y tiempo constante de $20\text{ ms}$ por barrido de memoria

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} Compiladores y memoria:** Registro simbólico de operaciones, fusión de operaciones ($9\times$), grafos CUDA, memoria del estado de entrenamiento con Adam ($16N$), `bf16`, recálculo de activaciones y acumulación de gradientes

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} Varias GPU y estudio de caso:** Operación allreduce en anillo, agrupación de gradientes en DDP, partición del estado de entrenamiento con ZeRO/FSDP y aceleración de $6\times$ en el entrenamiento de GPT al aplicar las mejoras paso a paso

<!--en:83b000ef-->
::: {.slide title="Cómo estudiar este capítulo"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:e740867f-->
- **Predecir siempre antes de medir:** Antes de ejecutar una celda de medición del rendimiento, anotar el número de operaciones de punto flotante, los bytes transferidos y la cota inferior prevista del tiempo de ejecución $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$. Si la medición difiere de la estimación en papel, la discrepancia revela una transferencia de memoria que se pasó por alto, una barrera oculta en el anfitrión o competencia por los SM.

<!--en:51ab4ecd-->
- **Verificar primero la equivalencia numérica:** Una optimización solo cuenta como aceleración si conserva los gradientes, las estadísticas de la normalización por lotes y el enmascaramiento causal. Cualquier alteración inadvertida introduce un error. Cada sección combina mediciones de tiempo con comprobaciones de gradientes en un solo paso (`allclose`) y criterios de aceptación basados en la pérdida de validación en pruebas de extremo a extremo.

<!--en:6ba34608-->
**A continuación (§{sec_perf_model} El modelo de rendimiento):** Definir la intensidad aritmética, establecer la cota del modelo roofline, evitar errores de medición debidos al envío asíncrono y obtener el perfil de rendimiento de un paso completo de entrenamiento de un MLP.
