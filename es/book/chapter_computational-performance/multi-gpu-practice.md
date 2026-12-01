<!--en:412e09c0-->
# Paralelismo de datos en la práctica

<!--en:0ee7f281-->
En la :numref:`sec_multi_gpu`, el bucle de paralelismo de datos que escribimos a mano ralentizó LeNet con dos GPU. Un solo hilo de Python enviaba los kernels primero a una GPU y luego a la otra. Además, la operación allreduce esperaba hasta el final de la pasada hacia atrás, aunque los gradientes de las últimas capas ya estaban listos mucho antes.

<!--en:b84b4541-->
Las herramientas de paralelismo de datos en producción eliminan ambos cuellos de botella. Ejecutan un proceso en el sistema anfitrión por GPU o compilan un único programa que se reparte entre todas las GPU. Además, reúnen los gradientes en *grupos* (en inglés, buckets). El allreduce de cada grupo empieza en cuanto este se llena durante la pasada hacia atrás. Para medir cuánto tiempo de intercambio de gradientes se puede ocultar al solaparlo con el cálculo de la pasada hacia atrás, pasamos de LeNet a ResNet-18 con imágenes de Fashion-MNIST de $64 \times 64$. Cada imagen requiere 2200 millones de operaciones de multiplicación y suma. El entrenamiento requiere unas 300 operaciones de punto flotante por cada byte de los 45 MB de gradientes. Cada paso de 256 imágenes mantiene ocupada una RTX 4090 durante unos 100 ms. Verificamos el resultado del cálculo en paralelo con una comprobación con un solo paso. Después medimos el escalado débil y el escalado fuerte con una, dos y cuatro GPU y comparamos los resultados con las predicciones del modelo de costo.

<!--en:607aceb6-->
## Paralelismo de datos en producción

<!--en:c7dc4357-->
### Modelo de ejecución

<!--en:ea6097a1-->
Todo framework moderno controla $k$ GPU con uno de estos dos diseños de *un solo programa con múltiples datos* (en inglés, single program, multiple data, SPMD):

<!--en:88ca6568-->
1. **Multiproceso ($k$ copias + biblioteca de operaciones colectivas):** Un programa lanzador inicia $k$ procesos independientes de Python, uno por GPU. Cada proceso tiene su propio *rango* (en inglés, rank) en $\{0, \ldots, k-1\}$ y su propio hilo de CPU. Los procesos sincronizan los gradientes mediante NCCL. En cada proceso se puede ejecutar cualquier código de Python.

<!--en:491cd6bd-->
2. **Programa único particionado por el compilador:** Se escribe un paso para un solo dispositivo y se indica mediante anotaciones cómo se reparten las entradas en una malla de dispositivos. El compilador divide el cálculo e inserta y programa automáticamente las operaciones colectivas :cite:`Xu.Lee.Chen.ea.2021`.

<!--en:ced4e3e3-->
PyTorch usa el diseño multiproceso. `torchrun` inicia $k$ procesos y `DistributedDataParallel` (DDP) encapsula el modelo. Como el cuaderno de Jupyter se ejecuta en un solo proceso, la función auxiliar `torchrun` escribe un script autónomo en un archivo temporal, ejecuta `torchrun --standalone --nproc-per-node=k` y analiza la salida JSON de cada proceso.

<!--en:db9b0d11-->
JAX usa el diseño en el que el compilador particiona el programa. `nnx.jit` compila un paso de entrenamiento para un solo dispositivo. Al combinar parámetros replicados (`P()`) con una entrada repartida a lo largo del eje de lote (`P('data')`), el particionador Shardy/GSPMD inserta automáticamente una operación allreduce para los gradientes.

<!--en:f7aad6d2-->
### Solapamiento de la comunicación con la pasada hacia atrás

<!--en:d27667dd-->
Los frameworks que se usan en producción reúnen los gradientes en *grupos* de unas decenas de megabytes. Recorren las capas en orden inverso, el mismo orden en que la retropropagación produce los gradientes. En cuanto está listo el último gradiente de un grupo, inician su operación allreduce asíncrona :cite:`Li.Zhao.Varma.ea.2020` (véase la :numref:`fig_ddp_overlap`).

<!--en:363b5d96-->
![Arriba, el allreduce espera hasta que termina la pasada hacia atrás. Abajo, los gradientes se reúnen en grupos y el allreduce de cada grupo empieza en cuanto la pasada hacia atrás produce su último gradiente. Solo el allreduce del último grupo se ejecuta después de la pasada hacia atrás. Las operaciones allreduce de los grupos anteriores quedan ocultas solo si cada una termina mientras la pasada hacia atrás sigue en curso.](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
El tamaño del grupo determina el compromiso entre la latencia por llamada $\alpha$ y el solapamiento. Con grupos muy pequeños se incurre muchas veces en la latencia $\alpha$. Con un solo grupo muy grande, el allreduce solo puede empezar al final de la pasada hacia atrás. El *modelo de grupos* ideal supone que los enlaces entre GPU son lo bastante rápidos para que cada allreduce termine antes de que se llene el grupo siguiente. También supone que la comunicación no ralentiza los kernels de la pasada hacia atrás que se ejecutan al mismo tiempo. En estas condiciones, la pasada hacia atrás oculta el allreduce de todos los grupos salvo el último.

<!--en:7d28b52b-->
DDP cierra el primer grupo al alcanzar el umbral de 1 MiB y los siguientes al alcanzar el de 25 MiB (`bucket_cap_mb`). Con los 45 MB de gradientes de ResNet-18, DDP forma tres grupos de aproximadamente 9, 26 y 9 MB. El último grupo, de 9 MB, contiene los gradientes de las primeras capas. Esos gradientes se calculan al final.

<!--en:3af6d37e-->
XLA combina las operaciones allreduce de los gradientes hasta un umbral de 30 MiB (`--xla_gpu_all_reduce_combine_threshold_bytes`). Para los 45 MB de gradientes de ResNet-18, forma dos pares asíncronos `all-reduce-start` / `all-reduce-done` y los programa para que se solapen con el cálculo de la pasada hacia atrás.

<!--en:c6d66c16-->
### El paso de entrenamiento

<!--en:98c1ff7a-->
Definimos la versión de ResNet-18 para imágenes pequeñas de la :numref:`sec_resnet` (la guardamos con `#@save` para el :numref:`chap_cv`) y calculamos el número de bytes $S$ que ocupan sus gradientes (45 MB en fp32):

<!--en:c4b82ea0-->
A continuación, cargamos Fashion-MNIST y calculamos el número de parámetros `num_params` de ResNet-18 y el volumen `S` que ocupan sus gradientes en fp32:

<!--en:3b6eb283-->
También calculamos los grupos de gradientes (`buckets`) que DDP forma en orden inverso al de los parámetros antes de iniciar las operaciones allreduce. El umbral es de 1 MiB para el primer grupo y de 25 MiB para los siguientes.

<!--en:2a8c1699-->
Definimos ahora el paso de entrenamiento con paralelismo de datos para imágenes de Fashion-MNIST de $64 \times 64$:

<!--en:bbdb1767-->
`TRAIN_DDP` encapsula `resnet18` en `DDP` y mide el tiempo de ejecución de `train_step` en los distintos procesos. También permite usar `model.no_sync()` y obtener el perfil de rendimiento de los kernels.

<!--en:45b09c1b-->
`setup` replica el modelo y el conjunto de datos en la malla `'data'`. Con compilación justo a tiempo, `train_step` ejecuta una actualización por descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) sobre los índices `idx` del minilote (en inglés, minibatch), repartidos entre las GPU.

<!--en:6b9ff784-->
### Comprobación con un solo paso

<!--en:9588c6d3-->
A diferencia de LeNet, ResNet-18 usa normalización por lotes (en inglés, batch normalization) (:numref:`sec_batch_norm`). Esta operación normaliza cada canal con la media y la varianza de ese canal en el minilote. Al repartir un minilote de 256 ejemplos entre dos GPU, ¿usa cada GPU las estadísticas de sus propios 128 ejemplos, como al acumular gradientes de dos microlotes de 128 ejemplos en una sola GPU? ¿O sincronizan las dos GPU las estadísticas globales de los 256 ejemplos? Comparemos la actualización en dos GPU con ambas referencias de una sola GPU.

<!--en:3f4081f7-->
De forma predeterminada, DDP de PyTorch normaliza el fragmento de cada GPU con las estadísticas de ese fragmento. La actualización difiere en unos $10^{-7}$ de la que se obtiene al acumular los gradientes de las dos mitades. La diferencia respecto a la actualización con estadísticas del lote completo es de varios puntos porcentuales de la magnitud de la actualización. La conversión a `nn.SyncBatchNorm` sincroniza las estadísticas globales a costa de operaciones colectivas adicionales (véase :exref:`ex_mgp-syncbn`).

<!--en:e698ab3f-->
Como el eje de lote se reparte a lo largo del eje `'data'` de la malla en modo `Auto`, el particionador de XLA calcula las medias y varianzas de la normalización por lotes sobre el minilote completo. La actualización coincide con la de un paso de 256 ejemplos en una sola GPU. Además de las operaciones allreduce de los dos grandes búferes de gradiente, XLA inserta pequeñas operaciones allreduce para las estadísticas de cada canal:

<!--en:18691108-->
Al compilar `train_step` en la malla de varias GPU y aplicar `allreduce_megabytes`, identificamos dos operaciones allreduce grandes para los gradientes (`big`, con el último búfer registrado como `last_bucket`) y otras pequeñas para las estadísticas de normalización por lotes de cada canal:

<!--en:f42cdf9b-->
## Escalado con cuatro GPU

<!--en:273845bf-->
Medimos ahora el escalado débil (256 ejemplos por GPU) y el escalado fuerte (512 ejemplos en total) con $k \in \{1, 2, 4\}$ GPU.

<!--en:f437de37-->
Primero medimos $\beta_\textrm{link}$ con una operación allreduce aislada de 256 MB mediante NCCL. Después comparamos dos predicciones del tiempo de comunicación expuesto $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ con escalado débil:

<!--en:e9dfabbd-->
1. **Sin solapamiento:** Queda expuesto todo el tiempo del allreduce en anillo de $S = 45$ MB ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).

<!--en:0fb0c95f-->
2. **Solapamiento completo por grupos:** Solo queda expuesta la comunicación del último grupo o búfer ($last\_bucket$) una vez que termina la pasada hacia atrás.

<!--en:bf36961e-->
Al llamar a `allreduce_beta()` obtenemos el costo medido del enlace, `beta_link`. Con este valor calculamos `exposed[k]` para $k \in \{2, 4\}$ GPU según dos modelos: uno sin solapamiento ($2(k-1)S\beta_\textrm{link}/k$) y otro con solapamiento completo (`last_bucket`):

<!--en:b6403425-->
Ahora medimos el escalado débil con 256 ejemplos por GPU (`step_time(k, 256)`) en $k \in \{1, 2, 4\}$ GPU. Comparamos con ambas predicciones los valores medidos del throughput, la eficiencia de escalado y el costo adicional expuesto `weak[k] - weak[1]`:

<!--en:fabf84c6-->
Con un ancho de banda del bus de unos 2.4 GB/s, un allreduce de 45 MB sin solapamiento tarda unos 18 ms con dos GPU y unos 28 ms con cuatro. En las mediciones de escalado débil, cuatro GPU alcanzan $3.1\text{--}3.3\times$ el throughput de una sola GPU, con una eficiencia de escalado de entre el 77 % y el 83 %. El resultado se acerca mucho a la predicción *sin solapamiento* y queda muy por debajo de la predicción del modelo de grupos con solapamiento completo.

<!--en:8c2f51ca-->
En el escalado fuerte, el lote global se mantiene fijo en 512 ejemplos. Así, cada una de las $k$ GPU procesa $512/k$ ejemplos y el volumen de comunicación permanece constante. Con $k = 4$, la eficiencia disminuye aún más:

<!--en:b5d509d0-->
### Supuestos del modelo de grupos

<!--en:4ca093b8-->
¿Por qué el solapamiento ocultó tan poco tiempo de comunicación? El modelo de grupos parte de tres supuestos. (1) El allreduce de cada grupo comienza durante la pasada hacia atrás. (2) NCCL alcanza la misma tasa de transferencia que en el benchmark aislado. (3) Los kernels de cálculo de la pasada hacia atrás mantienen su velocidad cuando NCCL se ejecuta a la vez. Para comprobar los tres supuestos, analizamos el perfil de rendimiento de la GPU 0 en tres configuraciones (1 GPU, 2 GPU sin comunicación y 2 GPU con comunicación):

<!--en:beb7c03b-->
Ejecutamos `profile_step` con $b = 256$ ejemplos por GPU en las tres configuraciones (una GPU, dos GPU sin sincronización de gradientes y dos GPU con allreduce). Medimos el tiempo transcurrido por paso y registramos por separado los tiempos de los kernels de cálculo en el dispositivo y de los kernels de NCCL:

<!--en:6292a865-->
Sin comunicación, dos GPU tardan exactamente lo mismo que una en completar un paso. Los kernels de NCCL tardan entre 20 y 22 ms, un tiempo cercano a los 18 ms del benchmark aislado. Falla el tercer supuesto. **Cuando NCCL se ejecuta al mismo tiempo que la pasada hacia atrás, los propios kernels de cálculo tardan entre 8 y 13 ms más**. En las GPU sin acceso directo entre pares, NCCL copia los datos a través de la memoria del anfitrión con sus propios kernels. Estos kernels ocupan multiprocesadores de flujo (SM) y consumen ancho de banda de memoria. La pasada hacia atrás podría usar ambos recursos si se ejecutara por separado.

<!--en:44901085-->
En microbenchmarks aislados, una opción sin documentar de NCCL (`NCCL_SHM_USE_CUDA_MEMCPY=1`, presente en las versiones de NCCL de la 2.28 a la 2.30) permite trasladar a los motores de copia DMA de la GPU las copias que pasan por la memoria del anfitrión:

<!--en:deda2485-->
Esa misma opción provoca un interbloqueo en DDP cuando sus operaciones allreduce se solapan con el cálculo de la pasada hacia atrás.

<!--en:e5ef6ff2-->
En las GPU para centros de datos conectadas mediante NVLink (de 450 a 900 GB/s por sentido, véase la :numref:`subsec_hw-interconnects`), el allreduce de 45 MB de ResNet-18 tarda mucho menos de un milisegundo y el escalado es casi lineal. Incluso con un escalado ideal, el paralelismo de datos replica en cada GPU los $16N$ bytes que ocupan los parámetros y el estado del optimizador. En la :numref:`sec_sharding` veremos cómo repartir el estado de entrenamiento entre las GPU.

<!--en:30ac03ff-->
## Resumen

<!--en:36948aa3-->
En producción, el paralelismo de datos coordina $k$ GPU mediante $k$ procesos independientes que se sincronizan con NCCL o mediante un único programa que el compilador reparte entre los dispositivos. En ambos casos, se reúnen los gradientes en grupos de 25 a 30 MiB para solapar las operaciones allreduce con la pasada hacia atrás. Una comprobación con un solo paso frente a los resultados de referencia de una sola GPU revela si la normalización por lotes usa estadísticas de cada fragmento o calcula estadísticas globales mediante operaciones colectivas adicionales. En nuestro equipo, las cuatro RTX 4090 se comunican a través de la memoria del anfitrión con un ancho de banda del bus de 2.4 GB/s. Con escalado débil, las cuatro GPU alcanzan $3.1\text{--}3.3\times$ el throughput de una sola GPU. El perfil de los kernels muestra que los kernels de NCCL que transfieren datos a través de la memoria del anfitrión compiten por los SM con los de la pasada hacia atrás. Esa competencia anula la mayor parte del ahorro de tiempo que aporta el solapamiento.

<!--en:2294243a-->
## Ejercicios

<!--en:7e19e56e-->
1. [code] **Partición de los datos.** En `TRAIN_DDP`, el proceso de rango $r$ toma de una permutación aleatoria compartida la rebanada que comienza en $(sk + r)b$ en el paso $s$.
    1. Elimine `rank` de este desplazamiento para que todos los procesos tomen los mismos $b$ ejemplos. Prediga qué ocurrirá con `step_time` para $k = 2$ y con el gradiente promediado. Para comprobar la predicción, imprima la suma de comprobación del minilote en cada proceso.
    1. Restablezca el desplazamiento, pero asigne a cada proceso una semilla aleatoria distinta. ¿Qué propiedad pierde la partición del minilote?
    1. Proponga una aserción de bajo costo para detectar en tiempo de ejecución si distintos procesos reciben fragmentos de datos idénticos en el primer paso.

<!--en:3de9337c-->
1. [code] **Partición de los datos.** En `minibatches`, la distribución de los índices se especifica con `P('data')`.
    1. Use `P()` en su lugar para que cada GPU reciba todos los índices. Prediga qué operaciones colectivas contendrá la versión compilada de `train_step` y cómo se comparará `step_time(2, 256)` con `step_time(1, 256)`. Compruebe ambas predicciones.
    1. Restablezca `P('data')` y, dentro de `train_step`, imponga a `X[idx]` la distribución `NamedSharding(mesh, P(None, 'data'))` para repartir la altura de cada imagen entre las GPU. ¿Qué valores de los bordes de los fragmentos deben intercambiar las GPU vecinas para una convolución de $3 \times 3$? ¿Qué operación colectiva aparece en el HLO compilado?

<!--en:77f4c861-->
2. **Extrapolación del escalado débil.** Suponga que un paso en $k$ GPU tarda lo que tarda en una sola GPU, $t_1$, más un tiempo de comunicación expuesto proporcional al tráfico en el anillo, $2(k-1)S/k$.
    1. Exprese la eficiencia del escalado débil $E(k) = t_1 / t_{\textrm{step}}(k)$ en función de una sola constante. Calibre esa constante con el valor medido de $E(2)$ y compare la predicción para $E(4)$ con el valor medido en la :numref:`subsec_mgp-scaling`.
    1. Suponga que se acumulan los gradientes de $a$ microlotes de 256 ejemplos por GPU y que solo se comunican en el último microlote. Halle el menor valor de $a$ que eleve $E(4)$ al 95 % e indique cómo cambia el tamaño del lote global.

<!--en:553c3576-->
3. [code] **Tamaño de los grupos de gradientes.** ● Modele el solapamiento de las operaciones allreduce de los grupos de gradientes con la pasada hacia atrás (véase la :numref:`fig_ddp_overlap`). Suponga que la pasada hacia atrás dura $t_b$ y que los $n$ grupos, todos del mismo tamaño, quedan listos en los instantes $i\,t_b/n$ ($i = 1, \ldots, n$). Las operaciones allreduce se ejecutan una tras otra. Cada una tarda $\alpha + \tau/n$, donde $\tau = S\,\beta_\textrm{link}$.
    1. Demuestre que el tiempo de comunicación que queda expuesto al terminar la pasada hacia atrás es
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       y halle el valor óptimo de $n$ para cada uno de los dos casos, $\tau < t_b$ y $\tau > t_b$.
    1. Haga un barrido de valores de `bucket_cap_mb` en `DDP` de 1 MB a 100 MB con $k = 2$ y compare el tiempo de comunicación expuesto que mida con el que predice el modelo.
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **Normalización por lotes sincronizada.** ● En la :numref:`subsec_mgp-production`, la comprobación con un solo paso mostró que, por defecto, DDP normaliza cada fragmento con sus estadísticas locales.
    1. Convierta `model` en `CHECK_DDP` con `nn.SyncBatchNorm.convert_sync_batchnorm` antes de encapsular el modelo en `DDP` y repita la comprobación. ¿Con cuál de las referencias de una sola GPU coincide ahora el resultado?
    1. Cuente las operaciones colectivas adicionales que introduce `SyncBatchNorm` en cada paso y mida `step_time` con $k = 2$ y con $k = 4$. Explique por qué esas operaciones tardan más de lo que indica el producto del volumen de datos en bytes por $\beta_\textrm{link}$.
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **Tamaño de los grupos de gradientes.** ● Modele el solapamiento de las operaciones allreduce de los grupos de gradientes con la pasada hacia atrás (véase la :numref:`fig_ddp_overlap`). Suponga que la pasada hacia atrás dura $t_b$ y que los $n$ grupos, todos del mismo tamaño, quedan listos en los instantes $i\,t_b/n$ ($i = 1, \ldots, n$). Las operaciones allreduce se ejecutan una tras otra. Cada una tarda $\alpha + \tau/n$, donde $\tau = S\,\beta_\textrm{link}$.
    1. Demuestre que el tiempo de comunicación que queda expuesto al terminar la pasada hacia atrás es
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       y halle el valor óptimo de $n$ para cada uno de los dos casos, $\tau < t_b$ y $\tau > t_b$.
    1. Haga un barrido de valores de `--xla_gpu_all_reduce_combine_threshold_bytes` de 1 MB a 100 MB en procesos nuevos. Cuente las operaciones allreduce de gradientes resultantes y compare el tiempo de comunicación expuesto que mida con el que predice el modelo.
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **Estadísticas de la normalización por lotes.** ● Con `nnx.jit` y ejes de la malla en modo `Auto`, la normalización por lotes calcula las estadísticas globales con los datos de todas las GPU.
    1. Justifique el recuento de 74 operaciones allreduce pequeñas en `allreduce_megabytes(compiled)` a partir del número de capas `BatchNorm` de `resnet18` y de las operaciones de las pasadas hacia adelante y hacia atrás.
    1. Llame a `model.eval()` antes de compilar para que `BatchNorm` use las medias móviles en lugar de las estadísticas del lote. Compruebe que las operaciones allreduce pequeñas desaparecen y mida cuánto tiempo añaden a cada paso con $k = 1, 2, 4$.
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[Discusiones](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
Paralelismo de datos distribuido (DDP) en la práctica: agrupación y solapamiento<br>**SPMD con varios procesos frente a SPMD con partición por el compilador · agrupación de gradientes · solapamiento con la pasada hacia atrás · estadísticas que usa BatchNorm · escalado y competencia por los SM**

<!--en:c39f4f82-->
::: {.slide title="Del ejemplo sencillo de LeNet a la alta carga de cálculo de ResNet-18" only="pytorch"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:26271afe-->
- **Por qué se ralentizó LeNet en §{sec_multi_gpu}:** Un solo hilo de Python enviaba los kernels primero a una GPU y luego a la otra ($k \cdot h_{\textrm{step}}$). El allreduce esperaba a que terminara `backward()`.

<!--en:766d3bf2-->
- **Solución de DDP en producción:** Se inicia **1 proceso por GPU** (`torchrun`) y se lanza una operación allreduce por grupo de gradientes *durante* `backward()`.

<!--en:6fb6c76f-->
- **Benchmark de ResNet-18 ($64 \times 64$, $b=256$):** Cada RTX 4090 trabaja durante $\sim 100\text{ ms/step}$ con $11.2\text{M}$ parámetros ($S = 45\text{ MB}$ de gradientes). Así se puede medir cuánto se solapa la comunicación con el cálculo.

<!--en:baf56e1b-->
::: {.slide title="Del ejemplo sencillo de LeNet a la alta carga de cálculo de ResNet-18" only="jax"}

<!--en:e02fdbdc-2-->
[Motivación]{.kicker}

<!--en:26271afe-2-->
- **Por qué se ralentizó LeNet en §{sec_multi_gpu}:** Un solo hilo de Python enviaba los kernels primero a una GPU y luego a la otra ($k \cdot h_{\textrm{step}}$). El allreduce esperaba a que terminara `backward()`.

<!--en:01ea7f28-->
- **Solución con paralelismo de datos compilado:** Se compila **1 programa para varias GPU** (`jax.jit`). Las operaciones allreduce que inserta XLA se ejecutan *durante* la pasada hacia atrás.

<!--en:6fb6c76f-2-->
- **Benchmark de ResNet-18 ($64 \times 64$, $b=256$):** Cada RTX 4090 trabaja durante $\sim 100\text{ ms/step}$ con $11.2\text{M}$ parámetros ($S = 45\text{ MB}$ de gradientes). Así se puede medir cuánto se solapa la comunicación con el cálculo.

<!--en:b26faf98-->
::: {.slide title="SPMD con varios procesos: un proceso de Python por GPU" only="pytorch"}

<!--en:728ab2d9-->
[Modelos de ejecución]{.kicker}

<!--en:e8d87c33-->
- **SPMD con varios procesos (`torchrun` + `DDP`):** Se inician $k$ procesos independientes de Python (1 por GPU). Los puntos de extensión de la diferenciación automática lanzan una operación allreduce asíncrona de NCCL por grupo de gradientes durante `backward()`.

<!--en:39fdb034-->
::: {.slide title="SPMD con partición a cargo del compilador: un programa para k GPU" only="jax"}

<!--en:728ab2d9-2-->
[Modelos de ejecución]{.kicker}

<!--en:104e3863-->
- **SPMD con partición a cargo del compilador (`jax.jit` + `Mesh`):** Un proceso registra las operaciones de una función para un solo dispositivo anotada con `NamedSharding`. XLA (GSPMD/Shardy) inserta operaciones colectivas de NCCL en HLO y las solapa con el cálculo.

<!--en:d99e3656-->
::: {.slide title="Cómo resuelve DDP en producción los problemas del bucle escrito a mano" only="pytorch"}

<!--en:88567b84-->
[DDP de PyTorch]{.kicker}

<!--en:12285187-->
- **Envío en paralelo desde el anfitrión ($1 \cdot h_{\textrm{step}}$):** Los $k$ procesos de `torchrun` envían los kernels en paralelo, cada uno a su propia GPU. Así se elimina el cuello de botella de un solo hilo ($k \cdot h_{\textrm{step}}$).

<!--en:5ef8f6b9-->
- **Operaciones colectivas de NCCL en anillo o en árbol:** DDP sustituye la recolección y distribución en estrella, con tráfico $O(kS)$ y un cuello de botella en el nodo central, por operaciones colectivas de NCCL con tráfico $\frac{2(k-1)}{k}S$ por GPU y uso óptimo del ancho de banda.

<!--en:24610f06-->
- **Puntos de extensión para solapar la comunicación con la pasada hacia atrás:** DDP inicia operaciones allreduce asíncronas para grupos de $25\text{ MiB}$ formados en orden inverso mientras continúa la retropropagación en las capas anteriores.

<!--en:227417f6-->
::: {.slide title="Cómo automatiza el compilador el paralelismo de datos al particionar el programa" only="jax"}

<!--en:d7ab51d6-->
[Compilación JIT con particionamiento en JAX]{.kicker}

<!--en:f007d007-->
- **Código para un solo dispositivo:** Se escribe una función `train_step(model, opt, X, y, idx)` como de costumbre, sin llamadas explícitas a `shard_map`, `ravel_pytree` ni `lax.psum`.

<!--en:02f501bb-->
- **Generación automática de operaciones colectivas:** Al indicar que los pesos se replican (`P()`) y los índices del lote se reparten (`P('data')`), XLA inserta automáticamente las operaciones allreduce de los gradientes.

<!--en:24644b2a-->
- **Combinación asíncrona de hasta 30 MiB:** XLA combina operaciones allreduce hasta un límite de $30\text{ MiB}$ y programa el cálculo de la pasada hacia atrás entre `all-reduce-start` y `all-reduce-done`.

<!--en:51ec55b7-->
::: {.slide title="Un proceso por GPU con torchrun y DDP" only="pytorch"}

<!--en:923104f1-->
[Flujo de trabajo con varios procesos]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` inicia $k$ procesos. Cada proceso se vincula a la GPU que le corresponde según `LOCAL_RANK` y encapsula el modelo en `DDP`:

<!--en:43426f53-->
Al inicializarse, DDP difunde los valores iniciales de los parámetros y los búferes desde el proceso de rango $0$. En cada parámetro registra puntos de extensión de la diferenciación automática que inician una operación allreduce de NCCL por grupo de gradientes durante `backward()`.

<!--en:627c56f7-->
::: {.slide title="Distribución declarativa en una malla con NamedSharding" only="jax"}

<!--en:081419f0-->
[Flujo de trabajo con particionamiento en malla]{.kicker}

<!--en:966ce62e-->
En JAX se escribe `train_step` como si se usara una sola GPU. En la malla se replica el modelo (`P()`) y se reparten los índices del minilote (`P('data')`) con el modo `Auto`:

<!--en:ae45aa85-->
Se replica `model` (`P()`) y se reparte `idx` (`P('data')`). Por ello, derivar la pérdida media sobre el eje `'data'` requiere automáticamente un allreduce a lo largo de `'data'` para que los parámetros sigan replicados tras la actualización.

<!--en:fe5a93a6-->
::: {.slide title="Solapamiento de las operaciones allreduce por grupos con la retropropagación"}

<!--en:be09af21-->
[Solapamiento de la comunicación]{.kicker}

<!--en:6fbdd9fc-->
- **Cálculo de gradientes en orden inverso:** La retropropagación calcula los gradientes desde la última capa, la de salida, hasta la primera, la de entrada.

<!--en:49953467-->
- **Solapamiento de la comunicación y el cálculo:** Los gradientes se reúnen en **grupos** de $25\text{--}30\text{ MiB}$ en orden inverso al de los parámetros. El allreduce de cada grupo puede ejecutarse en un flujo de comunicación independiente mientras continúa la retropropagación en las capas anteriores.

<!--en:5efbf928-->
::: {.slide title="Modelo de grupos ideal: compromiso entre latencia y solapamiento al elegir el tamaño de los grupos"}

<!--en:e65677b7-->
[Modelo de grupos]{.kicker}

<!--en:d9fba47b-->
- **Grupos pequeños ($c \gg 1$) frente a 1 grupo gigante ($c = 1$):** Con grupos pequeños, la latencia de cada llamada se paga decenas de veces y suma $c\alpha$ en total. Con un solo grupo gigante, la comunicación espera hasta el final de la pasada hacia atrás.

<!--en:1253f937-->
- **Intervalo favorable de 25-30 MiB:** Con solapamiento ideal (enlaces rápidos y sin competencia por los SM), la retropropagación oculta la comunicación de todos los grupos salvo la del último, $S_{\textrm{last}}$.

<!--en:0ca0117e-->
::: {.slide title="Agrupación de gradientes en orden inverso en DDP de PyTorch (1 y 25 MiB)" only="pytorch"}

<!--en:976c295c-->
[Grupos de gradientes en DDP]{.kicker}

<!--en:1a6f49c1-->
DDP de PyTorch cierra el primer grupo al alcanzar o superar $1\text{ MiB}$, por lo que la comunicación empieza casi de inmediato. Para los grupos siguientes, el umbral es `bucket_cap_mb = 25` ($25\text{ MiB} = 26.2\text{ MB}$):

<!--en:d6d59017-->
- **Grupos de gradientes de ResNet-18 ($S = 44.7\text{ MB}$ en total):** Al recorrer `reversed(list(net.parameters()))` se forman tres grupos de **$9.5\text{ MB}$, $26.5\text{ MB}$ y $8.7\text{ MB}$**. Un solo tensor de pesos de $9.4\text{ MB}$ de una capa `Conv2d` cercana a la salida ya supera el primer umbral de $1\text{ MiB}$.

<!--en:713a9638-->
- **Predicción con solapamiento ideal:** Si la comunicación de los dos primeros grupos ($9.5$ y $26.5\text{ MB}$) termina durante la retropropagación, solo queda expuesta la del último grupo, de **$S_{\textrm{last}} = 8.7\text{ MB}$**. Ese grupo contiene los gradientes de las primeras capas, que se calculan al final. El tiempo de comunicación expuesto se reduce en un factor de **$5\times$**.

<!--en:d6ce97df-->
::: {.slide title="Combinación de operaciones allreduce asíncronas en XLA (30 MiB)" only="jax"}

<!--en:d3936478-->
[Combinación de operaciones colectivas en XLA]{.kicker}

<!--en:22148851-->
En JAX, la pasada `all-reduce-combiner` de XLA combina las operaciones allreduce de los gradientes hasta un umbral de $30\text{ MiB}$ (`--xla_gpu_all_reduce_combine_threshold_bytes`):

<!--en:5c9d7cd5-->
- **Búferes de ResNet-18 ($S = 44.7\text{ MB}$ en total):** XLA agrupa los gradientes de los parámetros en dos búferes y programa para cada uno un par asíncrono `all-reduce-start` / `all-reduce-done`. Los búferes ocupan **$25.8\text{ MB}$** y **$18.9\text{ MB}$**. Entre `start` y `done`, XLA programa las convoluciones de la pasada hacia atrás.

<!--en:3db25691-->
- **Predicción con solapamiento ideal:** Si el allreduce del primer búfer de $25.8\text{ MB}$ termina durante la retropropagación de las capas anteriores, solo queda expuesta la comunicación del último búfer de **$S_{\textrm{last}} = 18.9\text{ MB}$** al terminar la pasada hacia atrás.

<!--en:95737bc5-->
::: {.slide title="Comprobación con un solo paso: BatchNorm por fragmento en DDP de PyTorch" only="pytorch"}

<!--en:f43a71ed-->
[Qué calcula BatchNorm]{.kicker}

<!--en:59d1fba6-->
A diferencia de LeNet, ResNet-18 contiene capas `BatchNorm2d`. Para comprobar qué calcula `BatchNorm2d`, se compara un paso de DDP con 2 GPU y $256$ imágenes con dos referencias: (a) una GPU que procesa las $256$ imágenes juntas y (b) una GPU que acumula los gradientes de dos mitades de $128$ imágenes cada una:

<!--en:2ee742e6-->
- **Estadísticas locales por fragmento de forma predeterminada:** DDP de PyTorch normaliza el fragmento de $128$ imágenes de cada GPU con **la media y la varianza del propio fragmento**. La actualización coincide con la que se obtiene al acumular los gradientes de ambas mitades, con una diferencia del orden de $10^{-7}$. Frente a BatchNorm global con las 256 imágenes, la diferencia es de $\sim 6\%$ de la magnitud de la actualización.

<!--en:fda4ab83-->
::: {.slide title="Comprobación con un solo paso: BatchNorm global con una malla Auto de JAX" only="jax"}

<!--en:f43a71ed-2-->
[Qué calcula BatchNorm]{.kicker}

<!--en:fdb3a971-->
Para comprobar qué estadísticas usa BatchNorm, se compara un paso de `nnx.jit` con 2 GPU y $256$ imágenes con dos referencias: (a) una GPU que procesa las $256$ imágenes juntas y (b) una GPU que acumula los gradientes de dos mitades de $128$ imágenes cada una:

<!--en:fcdbcc9f-->
- **Estadísticas globales del lote con el particionamiento en modo `Auto`:** Como el eje de lote se reparte a lo largo de `'data'` en modo `AxisType.Auto`, XLA distribuye entre **todas las GPU** las reducciones que calculan la media y la varianza globales de BatchNorm. La actualización difiere muy poco de la que se obtiene en una GPU con 256 imágenes ($\sim 10^{-5}$, frente a $1.7 \times 10^{-2}$ con dos mitades independientes).

<!--en:8271517a-->
::: {.slide title="Ventajas y costos de BatchNorm local y SyncBatchNorm" only="pytorch"}

<!--en:6e5c7db9-->
[Sincronización de estadísticas]{.kicker}

<!--en:42b5f2ad-->
¿Cuándo importa que BatchNorm use estadísticas por fragmento y cuánto cuesta sincronizarlas?

<!--en:75a578c3-->
- **Cuándo funciona bien BatchNorm local:** Si el tamaño del fragmento por GPU $b = B/k$ es grande ($b \ge 32\text{--}64$ imágenes por GPU), las medias y varianzas de cada fragmento son estimaciones de baja varianza. Su uso evita cualquier barrera de comunicación durante la pasada hacia adelante.

<!--en:c08b1a43-->
- **Cuándo se necesita `nn.SyncBatchNorm`:** En la detección de objetos o la segmentación con lotes muy pequeños por GPU ($b = 1\text{--}4$ imágenes de alta resolución por GPU), las estadísticas locales son demasiado ruidosas. `nn.SyncBatchNorm.convert_sync_batchnorm(model)` inserta una operación allreduce en **cada capa BatchNorm** durante las pasadas hacia adelante y hacia atrás. Esto añade decenas de puntos de sincronización cuyo costo depende principalmente de la latencia $\alpha$.

<!--en:4ce2697d-->
::: {.slide title="Inspección de las operaciones colectivas generadas en el HLO compilado" only="jax"}

<!--en:8b56306d-->
[Operaciones colectivas del compilador]{.kicker}

<!--en:60128aae-->
El análisis del HLO compilado en formato de texto (`compiled.as_text()`) con `allreduce_megabytes` confirma que los gradientes se agrupan en dos búferes y que BatchNorm usa operaciones allreduce para calcular estadísticas globales:

<!--en:fa62ed27-->
- **Dos búferes grandes y 74 llamadas pequeñas:** Las dos operaciones allreduce grandes ($25.8\text{ MB}$ y $18.9\text{ MB}$) transfieren los $44.7\text{ MB}$ de gradientes de los parámetros. Las $74$ operaciones allreduce pequeñas ($0.10\text{ MB}$ en total) sincronizan, por canal, las medias, las varianzas y los gradientes de las activaciones en las 20 capas BatchNorm durante las pasadas hacia adelante y hacia atrás.

<!--en:535d16b0-->
::: {.slide title="Errores que pasan inadvertidos al repartir los datos en el entrenamiento distribuido"}

<!--en:aa8e1c30-->
[Errores frecuentes en la práctica]{.kicker}

<!--en:155555e4-->
- **Error 1 (fragmentos idénticos en todos los procesos):** Si se omite `rank` en el desplazamiento de la rebanada o se replican los índices con `P()`, las $k$ GPU procesan exactamente los mismos $b$ ejemplos. Así se desperdician $k-1$ GPU.

<!--en:877cda21-->
- **Error 2 (barajado sin semilla común):** Con permutaciones aleatorias independientes, el muestreo entre procesos es *con reemplazo* y los ejemplos de la época dejan de repartirse en fragmentos disjuntos.

<!--en:1c7303e5-->
- **Comprobación en el paso 1:** Usar la misma semilla para la época en todos los procesos y comprobar mediante una aserción que la suma de comprobación del minilote sea distinta en cada proceso.

<!--en:f9b47f8f-->
::: {.slide title="Cotas del tiempo de comunicación expuesto sin solapamiento y con solapamiento por grupos"}

<!--en:f71d221d-->
[Predicciones teóricas]{.kicker}

<!--en:ac235475-->
Primero se mide $\beta_{\textrm{link}}$ con una operación allreduce aislada de $256\text{ MB}$ en NCCL (ancho de banda del bus de $\sim 2.4\text{ GB/s}$, equivalente a $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$). A partir de esa medida se calculan las dos cotas teóricas del tiempo de comunicación expuesto $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ con escalado débil:

<!--en:d5005e2e-->
- **Dos predicciones bien diferenciadas:** Sin solapamiento, el tiempo de comunicación expuesto debería ser de **$\sim 18\text{ ms}$** ($k=2$) y **$\sim 28\text{ ms}$** ($k=4$). Con solapamiento ideal por grupos, solo debería quedar expuesta la comunicación del último grupo o búfer (**$4\text{--}8\text{ ms}$** con $k=2$, **$5\text{--}12\text{ ms}$** con $k=4$).

<!--en:ff262940-->
::: {.slide title="Escalado débil con cuatro GPU: 3.1-3.3× el throughput de una GPU"}

<!--en:71a06e07-->
[Medición del escalado débil]{.kicker}

<!--en:0b28927f-->
Para medir el throughput y el tiempo de comunicación expuesto con escalado débil, se fija el tamaño del lote en $b = 256$ imágenes por GPU y se usan $k \in \{1, 2, 4\}$ GPU. El tiempo expuesto es $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$:

<!--en:1a5b0948-->
Cuatro GPU alcanzan **$3.1\text{--}3.3\times$ el throughput de una GPU** (una eficiencia de escalado del $77\text{--}83\%$). El tiempo de comunicación expuesto que se mide concuerda con la **predicción sin solapamiento** ($\sim 18\text{ ms}$ con $k=2$, $\sim 28\text{ ms}$ con $k=4$) y se aleja de la predicción del modelo ideal por grupos.

<!--en:c8950dcf-->
::: {.slide title="Escalado fuerte con cuatro GPU: el cálculo ocupa una fracción menor del tiempo por paso"}

<!--en:e9389891-->
[Medición del escalado fuerte]{.kicker}

<!--en:d16540a6-->
Escalado fuerte con un lote global fijo de $B = 512$ ejemplos ($b = 512/k$ por GPU), con $k \in \{1, 2, 4\}$:

<!--en:d325cd8d-->
- **Por qué la eficiencia del escalado fuerte cae más rápido con $k = 4$:** Con $k = 4$, cada GPU procesa solo $128$ imágenes, lo que reduce a la mitad el tiempo de cálculo local de la pasada hacia atrás respecto a $b = 256$. Para los $45\text{ MB}$ de gradientes, el volumen que envía cada GPU en el allreduce sigue siendo $\frac{2(k-1)}{k}S = 1.5\,S$.

<!--en:b794134a-->
::: {.slide title="¿Por qué quedó expuesto tanto tiempo de comunicación? Perfil de rendimiento de la GPU 0"}

<!--en:c7cfc960-->
[Comprobación de los supuestos del modelo de grupos]{.kicker}

<!--en:a25d5f46-->
Aunque el allreduce de cada grupo se inició durante `backward()`, el tiempo de comunicación expuesto coincidió con la fórmula sin solapamiento. Para averiguar por qué, se analiza el perfil de rendimiento de la GPU 0 en tres ejecuciones (1) con 1 GPU, (2) con 2 GPU sin comunicación (`no_sync` / `shard_map`) y (3) con 2 GPU y toda la comunicación activada:

<!--en:b7bbd273-->
**Fallo del supuesto 3 del modelo de grupos:** Los kernels de comunicación de NCCL se solapan con la retropropagación, pero **los kernels de cálculo de la pasada hacia atrás que se ejecutan a la vez que NCCL tardan $8\text{--}13\text{ ms}$ más**. Así se pierde la mayor parte del tiempo que se ahorra con el solapamiento.

<!--en:a6a406dd-->
::: {.slide title="Competencia por los SM al copiar datos con kernels de NCCL a través de la memoria del anfitrión" only="pytorch"}

<!--en:f08d41f0-->
[Cuello de botella en el transporte]{.kicker}

<!--en:338f8c3e-->
¿Por qué un allreduce de NCCL ralentiza los kernels de convolución que se ejecutan al mismo tiempo en esta estación de trabajo?

<!--en:2927e363-->
- **Cómo transfiere NCCL los datos sin acceso directo entre GPU (P2P):** Las RTX 4090 de consumo de esta estación carecen de NVLink y de acceso P2P por PCIe. Por eso, NCCL transfiere cada fragmento a través de la DRAM compartida del anfitrión (`SHM`). Para ello ejecuta **kernels dedicados en los SM de la GPU** que leen y escriben datos por PCIe y suman los fragmentos en los SM.

<!--en:b29c6dd8-->
- **Competencia por los recursos:** Los kernels de NCCL que se ejecutan en los SM compiten directamente con los kernels de convolución y de GEMM de la pasada hacia atrás por los **multiprocesadores de flujo** y el **ancho de banda de la DRAM**.

<!--en:5f0a1604-->
Trasladar a los motores de copia DMA las copias que pasan por la memoria del anfitrión (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplica por un factor de $4\text{--}5\times$ el ancho de banda del allreduce aislado. Cuando el allreduce se solapa con el cálculo de la pasada hacia atrás, la opción provoca un interbloqueo en PyTorch DDP. Comprobar siempre las opciones de transporte en el bucle de entrenamiento real.

<!--en:ca762d90-->
::: {.slide title="Competencia por los SM al copiar datos con kernels de NCCL a través de la memoria del anfitrión" only="jax"}

<!--en:f08d41f0-2-->
[Cuello de botella en el transporte]{.kicker}

<!--en:338f8c3e-2-->
¿Por qué un allreduce de NCCL ralentiza los kernels de convolución que se ejecutan al mismo tiempo en esta estación de trabajo?

<!--en:2927e363-2-->
- **Cómo transfiere NCCL los datos sin acceso directo entre GPU (P2P):** Las RTX 4090 de consumo de esta estación carecen de NVLink y de acceso P2P por PCIe. Por eso, NCCL transfiere cada fragmento a través de la DRAM compartida del anfitrión (`SHM`). Para ello ejecuta **kernels dedicados en los SM de la GPU** que leen y escriben datos por PCIe y suman los fragmentos en los SM.

<!--en:b29c6dd8-2-->
- **Competencia por los recursos:** Los kernels de NCCL que se ejecutan en los SM compiten directamente con los kernels de convolución y de GEMM de la pasada hacia atrás por los **multiprocesadores de flujo** y el **ancho de banda de la DRAM**.

<!--en:75df2a19-->
Trasladar a los motores de copia DMA las copias que pasan por la memoria del anfitrión (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplica por un factor de $4\text{--}5\times$ el ancho de banda del allreduce aislado. El resultado del microbenchmark solo describe la operación aislada. Comprobar siempre las opciones de transporte en el bucle de entrenamiento real, con el solapamiento de la comunicación y el cálculo.

<!--en:f2f2fd7e-->
::: {.slide title="Transferencias PCIe a través de la memoria del anfitrión frente a redes NVLink"}

<!--en:0c8a12a8-->
[Efecto de la interconexión]{.kicker}

<!--en:b31cad40-->
- **PCIe 4.0 en equipos de consumo con transferencias por la DRAM del anfitrión (bus de $\sim 2.4\text{ GB/s}$):** Un allreduce de $45\text{ MB}$ con $k=4$ tarda $\sim 28\text{ ms}$ y compite por los SM. El escalado débil alcanza una eficiencia del $77\text{--}83\%$ ($3.1\text{--}3.3\times$).

<!--en:9e6c2e94-->
- **NVLink 4/5 en centros de datos ($450\text{--}900\text{ GB/s}$):** Con los motores dedicados de la red de interconexión, el mismo allreduce de $45\text{ MB}$ tarda $< 0.2\text{ ms}$. La eficiencia del escalado es $>99\%$ ($\approx 4.0\times$).

<!--en:7a261daa-->
- **Siguiente limitación:** Incluso con NVLink, DDP replica los $16N$ bytes del estado de entrenamiento en cada GPU (§{sec_sharding}).

<!--en:94b9cc06-->
::: {.slide title="Repaso de conceptos: agrupación de gradientes, BatchNorm y escalado" only="pytorch"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1ee91468-->
Tres preguntas para comprobar lo aprendido sobre el paralelismo de datos en producción:

<!--en:7284b3af-->
1. ¿Qué orden de los parámetros sigue DDP al agrupar los gradientes? ¿Por qué agruparlos en el orden de las capas de la pasada hacia adelante ($1, 2, \ldots, L$) impediría solapar la comunicación con el cálculo?

<!--en:4b6706f7-->
2. Con cuatro RTX 4090 y $b = 256$ imágenes por GPU, la eficiencia del escalado débil fue de $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$. Al tiempo de cálculo de referencia, $t_1 \approx 100\text{ ms}$, se sumaron $28\text{ ms}$ de comunicación expuesta del allreduce. Si se acumulan los gradientes de $a = 5$ microlotes de $256$ imágenes por GPU antes de ejecutar el allreduce (con `model.no_sync()` en los primeros $4$ microlotes), ¿qué valor alcanza la eficiencia del escalado débil $E(4)$?

<!--en:df806d12-->
3. Al comparar un paso de entrenamiento con 2 GPU y con 1 GPU en una red con `BatchNorm`, ¿con cuál de las referencias de una sola GPU coincide `DDP` en su configuración predeterminada?

<!--en:557b98b6-->
**Respuestas:**

<!--en:71f82d96-->
1. **Orden inverso de los parámetros ($L, L-1, \ldots, 1$):** `backward()` calcula los gradientes desde la capa $L$ hasta la capa $1$. Si se siguiera el orden de la pasada hacia adelante, el allreduce del grupo que contiene el gradiente de la capa $1$ solo podría empezar al final de `backward()`.

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$:** El tiempo de cálculo local pasa a $5\times$ su valor inicial y llega a $5 \times 100 = 500\text{ ms}$. El único allreduce sigue tardando $28\text{ ms}$. Así se obtiene $E(4) = \frac{500}{500 + 28} \approx 94.7\%$, a costa de llevar el tamaño del lote global a $5\times$ su valor inicial, con $B = 5 \times 4 \times 256 = 5{,}120$.

<!--en:eaf3cd9c-->
3. **`DDP`** usa por defecto las estadísticas de cada fragmento del lote (el resultado coincide con el de **1 GPU que acumula los gradientes de dos mitades de $B/2$ ejemplos cada una**).

<!--en:2de9da18-->
::: {.slide title="Repaso de conceptos: agrupación de gradientes, BatchNorm y escalado" only="jax"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1ee91468-2-->
Tres preguntas para comprobar lo aprendido sobre el paralelismo de datos en producción:

<!--en:e624febf-->
1. ¿Qué orden de los parámetros se debe seguir al agrupar los gradientes? ¿Por qué agruparlos en el orden de las capas de la pasada hacia adelante ($1, 2, \ldots, L$) impediría solapar la comunicación con el cálculo?

<!--en:a1825221-->
2. Con cuatro RTX 4090 y $b = 256$ imágenes por GPU, la eficiencia del escalado débil fue de $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$. Al tiempo de cálculo de referencia, $t_1 \approx 100\text{ ms}$, se sumaron $28\text{ ms}$ de comunicación expuesta del allreduce. Si se acumulan los gradientes de $a = 5$ microlotes de $256$ imágenes por GPU antes de ejecutar el allreduce, ¿qué valor alcanza la eficiencia del escalado débil $E(4)$?

<!--en:d91f24c3-->
3. Al comparar un paso de entrenamiento con 2 GPU y con 1 GPU en una red con `BatchNorm`, ¿con qué referencia de una sola GPU coincide el resultado del particionamiento en modo `Auto`?

<!--en:557b98b6-2-->
**Respuestas:**

<!--en:71f82d96-2-->
1. **Orden inverso de los parámetros ($L, L-1, \ldots, 1$):** `backward()` calcula los gradientes desde la capa $L$ hasta la capa $1$. Si se siguiera el orden de la pasada hacia adelante, el allreduce del grupo que contiene el gradiente de la capa $1$ solo podría empezar al final de `backward()`.

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$:** El tiempo de cálculo local pasa a $5\times$ su valor inicial y llega a $5 \times 100 = 500\text{ ms}$. El único allreduce sigue tardando $28\text{ ms}$. Así se obtiene $E(4) = \frac{500}{500 + 28} \approx 94.7\%$, a costa de llevar el tamaño del lote global a $5\times$ su valor inicial, con $B = 5 \times 4 \times 256 = 5{,}120$.

<!--en:a2264ab8-->
3. **El particionamiento en modo `Auto`** introduce reducciones entre las GPU para calcular las estadísticas de BatchNorm (el resultado coincide con el de **1 GPU que procesa el lote completo $B$**).

<!--en:41573c56-->
::: {.slide title="Resumen: paralelismo de datos en producción y solapamiento de la comunicación con el cálculo" only="pytorch"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:245fd9ed-->
- **Ejecución SPMD:** La combinación de `torchrun` y `DDP` ($k$ procesos) elimina el cuello de botella que supone usar un solo hilo ($k \cdot h_{\textrm{step}}$).

<!--en:6de04781-->
- **Agrupación en orden inverso:** Con grupos de gradientes de $25\text{--}30\text{ MiB}$ formados en orden inverso al de los parámetros, las operaciones allreduce de NCCL se solapan con la retropropagación.

<!--en:8854fcb2-->
- **Verificación y competencia por los SM:** Hacer siempre una comprobación con un solo paso para detectar errores en BatchNorm y en el reparto de los datos. Analizar el perfil de rendimiento para evaluar la competencia por los SM cuando las transferencias por PCIe pasan por la memoria del anfitrión.

<!--en:d278285f-->
::: {.slide title="Resumen: paralelismo de datos en producción y solapamiento de la comunicación con el cálculo" only="jax"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:92c2b61f-->
- **Ejecución SPMD:** `jax.jit` y `NamedSharding` generan 1 programa compilado que elimina el cuello de botella de enviar trabajo a las GPU desde un solo hilo ($k \cdot h_{\textrm{step}}$).

<!--en:6de04781-2-->
- **Agrupación en orden inverso:** Con grupos de gradientes de $25\text{--}30\text{ MiB}$ formados en orden inverso al de los parámetros, las operaciones allreduce de NCCL se solapan con la retropropagación.

<!--en:8854fcb2-2-->
- **Verificación y competencia por los SM:** Hacer siempre una comprobación con un solo paso para detectar errores en BatchNorm y en el reparto de los datos. Analizar el perfil de rendimiento para evaluar la competencia por los SM cuando las transferencias por PCIe pasan por la memoria del anfitrión.
