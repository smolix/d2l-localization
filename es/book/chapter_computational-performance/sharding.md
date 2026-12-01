<!--en:bd41d179-->
# Partición del estado de entrenamiento

<!--en:4cf89bb8-->
En la :numref:`sec_memory_precision` vimos que el entrenamiento con Adam en fp32 requiere 16 bytes por parámetro. El peso, su gradiente y las dos estimaciones de momentos de Adam ocupan cuatro bytes cada uno. En el GPT de 18 bloques y 1000 millones de parámetros, ese estado fijo ya ocupa 15.1 GiB de una tarjeta de 24 GiB antes de leer un solo token. El paralelismo de datos (véanse la :numref:`sec_multi_gpu` y la :numref:`sec_multi_gpu_concise`) replica los 16 bytes en cada GPU. Si duplicamos la profundidad del GPT hasta llegar a 36 bloques (1920 millones de parámetros y 28.6 GiB de estado), el estado sigue sin caber en la memoria de cada GPU. Con paralelismo de datos, cuatro GPU de 24 GiB tienen la misma limitación que una sola.

<!--en:f94066ad-->
¿Pueden $k$ GPU entrenar un modelo que no cabe en una sola tarjeta? Sí. Cada GPU solo necesita todos los pesos de un bloque mientras calcula la pasada hacia adelante o la pasada hacia atrás de ese bloque. En ningún momento necesita el gradiente completo ni el estado completo del optimizador. Por tanto, cada una de las $k$ GPU puede almacenar $1/k$ de los pesos, los gradientes y los momentos del optimizador. Las GPU reúnen los pesos de cada bloque justo antes de ejecutarlo y aplican reduce-scatter a sus gradientes en cuanto se calculan.

<!--en:8cc4f943-->
Primero usamos un dispositivo meta, que representa los tensores por su forma sin almacenar sus datos. Comprobamos así que los $16N$ bytes del estado de entrenamiento del GPT de 36 bloques superan los 24 GiB de capacidad de una sola RTX 4090:

<!--en:4617892b-->
## Partición del estado del optimizador, los gradientes y los pesos

<!--en:b6eaf86a-->
En el paralelismo de datos estándar, las $k$ GPU conservan copias idénticas de las estimaciones de momentos de Adam y aplican las mismas actualizaciones del optimizador. La familia *ZeRO* (*Zero Redundancy Optimizer*) :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` elimina esta redundancia en tres etapas acumulativas (véase la :numref:`tab_mgp-zero`):

<!--en:c943fe60-->
* La **etapa 1 de ZeRO** reparte solo el estado del optimizador. Cada GPU conserva los dos momentos de Adam correspondientes a $1/k$ de los parámetros ($8 + 8/k$ bytes por parámetro). El allreduce ($=\text{reduce-scatter} + \text{all-gather}$, véase la :numref:`subsec_mg-ring`) da paso a dos operaciones colectivas con una actualización entre ellas. Primero se aplica reduce-scatter a los gradientes. Cada GPU recibe la suma de los gradientes de su fragmento, que contiene $1/k$ de los parámetros, y actualiza esos parámetros. A continuación, las GPU reúnen los pesos actualizados mediante all-gather. En total se transfiere exactamente el mismo número de bytes que con el paralelismo de datos.

<!--en:2371aa8f-->
* La **etapa 2 de ZeRO** reparte también los gradientes ($4 + 12/k$ bytes por parámetro). En cuanto se completa un grupo de gradientes durante la pasada hacia atrás, las GPU le aplican reduce-scatter y cada GPU libera la fracción $1 - 1/k$ de los gradientes que corresponde a las demás. Tampoco en esta etapa se transfiere ningún byte adicional respecto al paralelismo de datos.

<!--en:146dff2a-->
* La **etapa 3 de ZeRO**, o *paralelismo de datos con fragmentación completa* (en inglés, fully sharded data parallelism, FSDP) :cite:`Zhao.Gu.Varma.ea.2023`, reparte también los pesos ($16/k$ bytes por parámetro). Antes de ejecutar un bloque en la pasada hacia adelante o hacia atrás, una operación all-gather reúne todos sus pesos. En cuanto termina el bloque, cada GPU libera los fragmentos de pesos que corresponden a las demás. Al terminar la pasada hacia atrás del bloque, las GPU aplican también reduce-scatter a sus gradientes (véase la :numref:`fig_fsdp_lifecycle`).

<!--en:d07e7ede-->
:Estado de entrenamiento por GPU al final de la pasada hacia atrás con Adam en fp32 para $k$ GPU y, en el caso del GPT de 36 bloques y 1920 millones de parámetros, para $k = 2$.

<!--en:f160e345-->
| qué conserva cada GPU | pesos | gradientes | estado de Adam | bytes por parámetro | GPT, $k = 2$ |

<!--en:4978c5e7-->
| paralelismo de datos | todos | todos | todo | 16 | 28.6 GiB |

<!--en:6fb3025f-->
| etapa 1 de ZeRO | todos | todos | $1/k$ | $8 + 8/k$ | 21.4 GiB |

<!--en:654ca3e8-->
| etapa 2 de ZeRO | todos | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |

<!--en:6891dea4-->
| etapa 3 de ZeRO (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

<!--en:b6fcf1f3-->
![Ciclo de vida de los pesos de un bloque en una GPU con FSDP. Entre usos, el bloque permanece particionado y cada GPU conserva $1/k$ de sus pesos. Los demás bloques permanecen particionados en todo momento. Una operación all-gather reúne todos los pesos del bloque para la pasada hacia adelante. Al terminar la pasada, se libera la copia completa. Una segunda operación all-gather vuelve a reunir los pesos para la pasada hacia atrás. Al terminar esta pasada, se libera de nuevo la copia completa y, tras una operación reduce-scatter, cada GPU conserva la parte de los gradientes que le corresponde.](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
En cada paso, FSDP ejecuta dos operaciones all-gather (una en la pasada hacia adelante y otra en la pasada hacia atrás) y una operación reduce-scatter, cada una sobre $S = 4N$ bytes. Son tres fases colectivas frente a las dos de un allreduce en anillo. Por tanto, FSDP transfiere **$1.5\times$ el volumen de datos del paralelismo de datos**. La :numref:`tab_collectives` resume las cuatro operaciones colectivas principales del entrenamiento en paralelo y la :numref:`fig_collectives` muestra qué datos transfiere cada una entre dos GPU.

<!--en:51637ac0-->
![Transferencia de datos entre dos GPU en las cuatro operaciones colectivas. Se muestra el contenido de cada GPU antes y después de la operación. La GPU 0 comienza con los fragmentos $a_0, a_1$ y la GPU 1 con $b_0, b_1$. En all-gather, la GPU $g$ comienza solo con su propio fragmento, el $g$. Los fragmentos originales aparecen en azul y las sumas en verde.](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:Operaciones colectivas que se usan en el entrenamiento con paralelismo de datos y en el entrenamiento con estado particionado.

<!--en:cf05ac75-->
| operación colectiva | resultado en cada GPU | uso |

<!--en:e0ced2ce-->
| allreduce | la suma completa | gradientes en el paralelismo de datos |

<!--en:3aa03358-->
| reduce-scatter | un fragmento que contiene $1/k$ de la suma | gradientes en ZeRO y FSDP |

<!--en:3fbf4ab3-->
| all-gather | todos los fragmentos concatenados | pesos en ZeRO y FSDP |

<!--en:d1e3cb62-->
| all-to-all | una rebanada distinta de cada GPU | enrutamiento de tokens en las mezclas de expertos (véase la :numref:`sec_moe`) |

<!--en:8c105a55-->
## Memoria y comunicación

<!--en:4706d640-->
Estimemos el pico de memoria y la duración de un paso del GPT de 36 bloques con FSDP en $k = 2$ GPU. Usamos 2 secuencias de 1024 tokens por GPU y aplicamos el guardado selectivo de activaciones (en inglés, activation checkpointing) por bloque (véase la :numref:`subsec_mp-checkpointing`).

<!--en:3b593ca0-->
* **Memoria:** El estado de entrenamiento particionado ocupa $16N/2 = 14.3$ GiB por GPU. Las activaciones guardadas ocupan aproximadamente 1 MiB/token (unos 2 GiB para 2048 tokens). A eso se suman los pesos reunidos de uno o dos bloques a la vez (unos 0.2 GB por bloque). El pico de memoria por GPU no supera **unos 17 GiB**, por debajo de los 24 GiB disponibles.

<!--en:fa979f07-->
* **Comunicación:** En cada una de las tres fases colectivas, cada GPU envía $(k-1)S/k$ bytes. El tiempo total de comunicación es

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  Con FSDP, **la memoria que ocupa el estado en cada GPU se divide por $k$ y el volumen que envía cada GPU por paso aumenta de $1.5S$ (con $k = 2$) a casi $3S$ (para valores grandes de $k$)**. La fracción del tiempo por paso dedicada a la comunicación solo se reduce si se procesan más tokens por GPU o se usa una interconexión más rápida.

<!--en:c38baa04-->
Primero medimos $\beta_\textrm{link}$ para una operación all-gather de 256 MiB entre $k = 2$ GPU:

<!--en:e71ed503-->
Con el valor medido de $\beta_\textrm{link}$ y el rendimiento máximo de la RTX 4090 en tf32 (82.6 TFLOP/s, `peak_flops`), podemos calcular las estimaciones teóricas de la memoria del estado por GPU ($16N/k$), el tiempo de comunicación ($3(k-1)S\beta_\textrm{link}/k$) y el tiempo de cálculo con guardado selectivo de activaciones ($8NbT/P$):

<!--en:d8e4559b-->
Con un ancho de banda del bus de unos 2.2 GB/s, transferir $1.5S = 11.5$ GB por paso a través de la memoria del sistema lleva unos 5 s. En cambio, los cálculos para los 2048 tokens solo llevan unos 0.4 s. Como 0.4 s de cálculo no bastan para ocultar 5 s de comunicación, el paso debería durar unos 5 s.

<!--en:ccdcccea-->
## Entrenamiento con estado particionado en dos GPU

<!--en:33e0eb2b-->
Ahora ejecutamos en dos GPU un paso de entrenamiento del GPT de 36 bloques con estado particionado. Construimos el modelo de modo que ninguna GPU llegue a materializar a la vez los 28.6 GiB del estado completo.

<!--en:104ab75c-->
En PyTorch, construimos el modelo en el dispositivo `'meta'`. Aplicamos `fully_shard` de `torch.distributed.fsdp` a cada bloque con guardado selectivo de activaciones y al modelo de nivel superior. Con `model.to_empty(device=device)` materializamos solo los fragmentos que corresponden a este proceso y los inicializamos en la misma zona de memoria.

<!--en:982e1a82-->
Lanzamos `TRAIN_FSDP` en $k$ procesos con `d2l.torchrun` y registramos el mayor pico de memoria asignada entre todos los procesos (`peak_bytes`). Del proceso 0 obtenemos la duración de cada paso (`times`) y el tiempo de comunicación con NCCL (`comm`):

<!--en:b010f490-->
En JAX, `fsdp_sharding` fragmenta cada tensor de parámetros a lo largo del primer eje cuyo tamaño es divisible por $k$ (`P('data')`). La función `create` aplica esta restricción de partición para que cada GPU inicialice solo sus propios fragmentos de `model` y `opt`:

<!--en:f2a1ce6c-->
A continuación, aplicamos `nnx.remat` a cada bloque para el guardado selectivo de activaciones. En `loss_fn` exigimos que las activaciones de salida de cada bloque sigan repartidas a lo largo del eje del lote (`data`). Así, XLA genera automáticamente las operaciones all-gather y reduce-scatter de FSDP. Donamos los búferes de `model` y `opt` en `train_step` para que el estado actualizado sobrescriba los fragmentos anteriores en la misma zona de memoria:

<!--en:abe6c0d1-->
Antes de ejecutar el paso, compilamos `train_step` con un lote de tokens `X` de forma $(kb, T)$ repartido a lo largo del eje del lote. Consultamos `compiled.memory_analysis()` para comprobar cuánta memoria ocupan en cada GPU el estado cuyos búferes se donan y los búferes temporales:

<!--en:e7939c2f-->
Para comprobar que XLA generó las operaciones colectivas de FSDP previstas, `collective_megabytes` analiza el texto HLO del paso compilado. Para cada tipo de operación colectiva, suma los bytes de los resultados por GPU:

<!--en:273274b6-->
El recuento de las operaciones colectivas en `compiled` confirma el volumen de bytes previsto para las dos fases de `all-gather` y la fase de `reduce-scatter` de cada paso:

<!--en:166f61d5-->
Ahora ejecutamos `train_step` como calentamiento, cronometramos tres repeticiones y analizamos el perfil de ejecución del paso para registrar el tiempo de comunicación con NCCL (`comm`) y el pico de memoria del dispositivo (`peak_bytes`):

<!--en:1148a2a5-->
Por último, mostramos el pico de memoria medido por GPU, la mediana de las duraciones de los pasos y el tiempo que la GPU 0 dedica a los kernels de comunicación de NCCL:

<!--en:a083b8f3-->
El modelo de 36 bloques cabe entre las dos GPU, con un pico de unos 16 GiB por GPU, por debajo de la cota de 17 GiB. Cada paso dura unos 5.5 s y la GPU 0 dedica más del 90 % de ese tiempo a los kernels de comunicación de NCCL. La diferencia respecto a la estimación teórica de 5 s no supera una sexta parte de ese valor. Con NVLink 5 (900 GB/s en cada sentido), transferir los mismos 11.5 GB mediante operaciones colectivas tarda solo unos 13 ms, menos de una trigésima parte de los 0.4 s de cálculo.

<!--en:57aba994-->
Esta comparación también muestra *cuándo* conviene repartir el estado de entrenamiento. Si el estado cabe en una sola GPU junto con un microlote (en inglés, micro-batch) de tamaño razonable, como ocurre con el GPT de 18 bloques, el modelo se entrena mucho más rápido con paralelismo de datos y acumulación de gradientes que con FSDP sobre PCIe. En el primer caso, las GPU se comunican una sola vez por paso global. Con FSDP vuelven a reunir los pesos dos veces por microlote.

<!--en:30ac03ff-->
## Resumen

<!--en:d634531c-->
El paralelismo de datos replica en cada GPU los $16N$ bytes del estado de entrenamiento con Adam en fp32. ZeRO reparte este estado entre $k$ GPU. La etapa 1 reparte los momentos del optimizador ($8 + 8/k$ bytes por parámetro) y la etapa 2 reparte también los gradientes ($4 + 12/k$ bytes por parámetro). En ambos casos se transfieren exactamente los mismos $2(k-1)S/k$ bytes por GPU y por paso que con un allreduce en anillo. La etapa 3 (FSDP) reparte además los pesos ($16/k$ bytes por parámetro). Reúne los pesos de cada bloque para la pasada hacia adelante y de nuevo para la pasada hacia atrás. También aplica reduce-scatter a los gradientes. El volumen de comunicación es $1.5\times$ el del paralelismo de datos ($3(k-1)S/k$ bytes por GPU). La partición del estado de entrenamiento permite entrenar en dos GPU de 24 GiB un GPT de 36 bloques cuyos 28.6 GiB de estado superan la capacidad de cada tarjeta.

<!--en:2294243a-->
## Ejercicios

<!--en:93e21771-->
1. **Costo de la partición del estado de entrenamiento.** ● Calcule el volumen de comunicación por GPU y por paso en unidades de $S = 4N$, el número de bytes que ocupa un conjunto completo de pesos o de gradientes en fp32.
    1. Una variante de la etapa 3 de ZeRO conserva en memoria los pesos reunidos de cada bloque desde su pasada hacia adelante hasta que termina su pasada hacia atrás. ¿Qué operación colectiva se elimina? ¿Qué parte del ahorro de memoria indicado en la :numref:`tab_mgp-zero` se pierde?
    1. FSDP con precisión mixta reúne los pesos mediante all-gather en bf16 y aplica reduce-scatter a los gradientes en bf16. Cada GPU conserva en fp32 sus fragmentos de los pesos principales y del estado de Adam. Compare el número de bytes transferidos por paso con el del paralelismo de datos en fp32 y la memoria por parámetro con la indicada en la última fila de la :numref:`tab_mgp-zero`.
    1. Para el GPT de 36 bloques en $k = 2$ GPU y con el valor medido de $\beta_\textrm{link}$, ¿cuántos tokens por GPU se necesitarían en un paso para que el tiempo de cálculo con guardado selectivo de activaciones ($8N$ operaciones de punto flotante por token a 83 TFLOP/s) igualara el tiempo de comunicación dado por la :eqref:`eq_fsdp_comm`? ¿Caben esas activaciones en la tarjeta? ¿Por qué no ayuda la acumulación de gradientes cuando FSDP vuelve a reunir los pesos en cada microlote?

<!--en:1f9dc34e-->
2. [extended] **Estado particionado del optimizador.** ● Implemente a mano la etapa 1 de ZeRO :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` a partir de `TRAIN_DDP` (véase la :numref:`sec_multi_gpu_concise`) con `torch.optim.Adam`.
    1. Reparta los tensores de parámetros entre los procesos de modo que a cada uno le corresponda aproximadamente una fracción $1/k$ de los parámetros. En cada proceso, ejecute Adam solo sobre los tensores que le corresponden. Luego, difunda cada tensor actualizado desde el proceso propietario con `dist.broadcast`. Verifique que, tras varios pasos, los parámetros coincidan con los que se obtienen al ejecutar Adam con DDP sin partición del estado. Compare su implementación con `torch.distributed.optim.ZeroRedundancyOptimizer`.
    1. Mida la memoria asignada en la GPU y su valor máximo con $k = 2$ y $k = 4$, con y sin partición del estado. Compare el total de bytes enviados por el allreduce de DDP y las difusiones de los procesos propietarios con el total que envían reduce-scatter y all-gather en la etapa 1.

<!--en:d13a5945-->
3. [code] **Paralelismo de tensores frente a paralelismo de datos.** ● Considere el bloque MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ con $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ y $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ en $k$ dispositivos. El paralelismo de tensores (véase la :numref:`fig_splitting`, :cite:`shoeybi2019megatron`) divide $\mathbf{W}_1$ por columnas y $\mathbf{W}_2$ por filas.
    1. Demuestre que cada dispositivo puede calcular una salida parcial de $n \times d$ sin comunicación y que la suma de las $k$ salidas parciales da $\mathbf{Y}$. ¿Qué operación colectiva necesita la pasada hacia adelante? ¿Cuál necesita la pasada hacia atrás para calcular $\nabla_{\mathbf{X}}$?
    1. Compare cuántos valores envía cada dispositivo por paso con el paralelismo de tensores y con el paralelismo de datos. Determine el número de tokens $n$ por debajo del cual el paralelismo de tensores envía menos datos. ¿Por qué, aun así, se limita el paralelismo de tensores a dominios con enlaces NVLink de alta velocidad dentro de un mismo nodo?
    1. Use `parallelize_module` con `ColwiseParallel()` y `RowwiseParallel()` en una malla `DeviceMesh` unidimensional. Cuente con `CommDebugMode` las operaciones colectivas de la pasada hacia adelante y de la pasada hacia atrás.
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **Estado particionado del optimizador.** ● Implemente de forma declarativa la etapa 1 de ZeRO :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` a partir de `train_step` (véase la :numref:`sec_multi_gpu_concise`) con `optax.adam`. Mantenga replicados los parámetros del modelo (`P()`) y distribuya las hojas de `nnx.state(opt)` con `fsdp_sharding`.
    1. Asegúrese de que los parámetros sigan replicados al final de `train_step`. Use `jax.sharding.reshard` si es necesario. Verifique que las actualizaciones de parámetros a lo largo de varios pasos coincidan con las de Adam con estado replicado.
    1. Inspeccione el paso compilado con `collective_megabytes`. Para $k = 2$ y $k = 4$, compare las operaciones colectivas, la memoria en uso y el pico de memoria con lo indicado en la :numref:`tab_mgp-zero`.

<!--en:7d3b57ef-->
3. [code] **Paralelismo de tensores frente a paralelismo de datos.** ● Considere el bloque MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ con $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ y $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ en $k$ dispositivos. El paralelismo de tensores (véase la :numref:`fig_splitting`, :cite:`shoeybi2019megatron`) divide $\mathbf{W}_1$ por columnas (`P(None, 'data')`) y $\mathbf{W}_2$ por filas (`P('data', None)`).
    1. Demuestre que cada dispositivo puede calcular una salida parcial de $n \times d$ sin comunicación y que la suma de las $k$ salidas parciales da $\mathbf{Y}$. ¿Qué operación colectiva necesita la pasada hacia adelante? ¿Cuál necesita la pasada hacia atrás para calcular $\nabla_{\mathbf{X}}$?
    1. Compare cuántos valores envía cada dispositivo por paso con el paralelismo de tensores y con el paralelismo de datos. Determine el número de tokens $n$ por debajo del cual el paralelismo de tensores envía menos datos. ¿Por qué, aun así, se limita el paralelismo de tensores a dominios con enlaces NVLink de alta velocidad dentro de un mismo nodo?
    1. Distribuya $\mathbf{W}_1$ con `P(None, 'data')` y $\mathbf{W}_2$ con `P('data', None)`, y replique $\mathbf{X}$ en una malla `Auto`. Compile con JIT las pasadas hacia adelante y hacia atrás e inspeccione las operaciones colectivas que genera el compilador.
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **Precarga del bloque siguiente.** En la pasada hacia adelante con FSDP, sea $g$ el tiempo que tarda la operación all-gather de un bloque y $c$ su tiempo de cálculo. Sin solapamiento, procesar $L$ bloques lleva $L(g + c)$. Con la precarga, se inicia el all-gather del bloque $l + 1$ mientras se ejecutan los cálculos del bloque $l$.
    1. Demuestre que la precarga reduce el tiempo de la pasada hacia adelante a $g + (L-1)\max(g, c) + c$ y explique por qué ninguna planificación de las operaciones puede lograr un tiempo inferior a $L\max(g, c)$.
    1. Calcule $g$ y $c$ para un bloque del GPT de 36 bloques ($50$ millones de parámetros, 2048 tokens/GPU, 83 TFLOP/s) tanto con el enlace PCIe del experimento como con NVLink 5 (900 GB/s). Indique cuánto tiempo ahorra la precarga con cada interconexión.

<!--en:3ee51ae5-->
[Discusiones](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO y paralelismo de datos con fragmentación completa (FSDP)<br>**Cuello de botella del estado de 16N bytes · etapas 1-3 de ZeRO · all-gather y reduce-scatter · ciclo de vida de los pesos en FSDP · comunicación frente a memoria**

<!--en:39dbafcc-->
::: {.slide title="Cuando los 16N bytes del estado de entrenamiento superan por sí solos la memoria de la GPU"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:974ac1de-->
Al duplicar de $18$ a $36$ el número de bloques del GPT de 1000 millones de parámetros (anchura $d = 2048$), se obtiene un modelo de $1.92\text{B}$ parámetros. El estado de entrenamiento con Adam en `float32` ($16N$ bytes) ya no cabe en una RTX 4090 de $24\text{ GiB}$:

<!--en:842c633b-->
- **Por qué el paralelismo de datos no resuelve el problema:** DDP estándar replica los $16\text{ B/param}$ ($28.6\text{ GiB}$) en cada GPU. Por eso, con cuatro tarjetas de $24\text{ GiB}$ la memoria se agota antes de procesar un solo token, igual que con una sola tarjeta.

<!--en:05f1f61d-->
::: {.slide title="Por qué es redundante replicar el estado en k GPU"}

<!--en:5e1073f6-->
[Idea central]{.kicker}

<!--en:9cd5c2c2-->
- **Pesos ($\mathbf{W}_\ell$, $4\text{ B/param}$):** Solo se necesitan mientras el bloque $\ell$ ejecuta la pasada hacia adelante o hacia atrás.

<!--en:e8f295e3-->
- **Gradientes ($\nabla\mathbf{W}_\ell$, $4\text{ B/param}$):** Solo se necesitan desde la pasada hacia atrás del bloque $\ell$ hasta el paso del optimizador.

<!--en:534d7df8-->
- **Momentos de Adam ($\mathbf{m}, \mathbf{v}$, $8\text{ B/param}$):** Se accede a ellos **solo durante la actualización elemento a elemento de Adam**, al final del paso. A cada una de las $k$ GPU le basta con almacenar y actualizar $1/k$ de los parámetros.

<!--en:5d82e95a-->
::: {.slide title="Memoria por GPU en las tres etapas de ZeRO"}

<!--en:8c793f18-->
[Clasificación de las etapas de ZeRO]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1 ($8 + 8/k\text{ B/param}$):** Reparte los momentos de Adam $\mathbf{m}, \mathbf{v}$ entre $k$ GPU ($21.4\text{ GiB}$ por GPU con $k=2$ para el GPT de $1.92\text{B}$ parámetros).

<!--en:2f13cd68-->
- **ZeRO-2 ($4 + 12/k\text{ B/param}$):** Reparte los momentos y los gradientes ($17.9\text{ GiB}$ por GPU con $k=2$). El volumen de comunicación es de $2\,\frac{k-1}{k}S$, igual que con DDP.

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP ($16/k\text{ B/param}$):** Reparte los pesos, los gradientes y los momentos ($14.3\text{ GiB}$ por GPU con $k=2$, con lo que quedan $\sim 10\text{ GiB}$ para las activaciones).

<!--en:40665bcf-->
::: {.slide title="Primitivas de comunicación colectiva para el entrenamiento con estado particionado"}

<!--en:67dff45d-->
[Operaciones colectivas]{.kicker}

<!--en:66919a60-->
- **Allreduce en anillo = reduce-scatter + all-gather:** Para calcular la suma, cada GPU transfiere $\frac{2(k-1)}{k}S$ bytes en dos fases colectivas de $\frac{k-1}{k}S$ bytes cada una.

<!--en:cdd8936a-->
- **Reduce-scatter ($\text{Full } S \to \text{Summed } S/k$):** Suma los gradientes de todas las GPU y entrega el fragmento $j$ a la GPU $j$, a la que está asignado.

<!--en:0cf1cef3-->
- **All-gather ($\text{Shard } S/k \to \text{Full } S$):** Reúne todos los pesos en cada GPU justo antes de ejecutar una capa o después de que el optimizador actualice los pesos por fragmentos.

<!--en:218963e7-->
::: {.slide title="Etapa 1 de ZeRO: reparto de los momentos del optimizador sin comunicación adicional"}

<!--en:f2456114-->
[Etapa 1 de ZeRO]{.kicker}

<!--en:ae23fc50-->
- **Insertar Adam entre las dos fases de allreduce:** (1) Aplicar reduce-scatter a los gradientes ($\frac{k-1}{k}S$), (2) actualizar la fracción $1/k$ de los pesos de cada GPU con la fracción $1/k$ correspondiente de los momentos de Adam y (3) reunir los pesos actualizados mediante all-gather ($\frac{k-1}{k}S$).

<!--en:cea32378-->
- **Sin tráfico adicional:** Cada GPU envía $\frac{2(k-1)}{k}S$ bytes en total, igual que con DDP estándar. La memoria que ocupa el estado de Adam por GPU se reduce $k\times$.

<!--en:f2093eb9-->
::: {.slide title="Etapa 2 de ZeRO: reduce-scatter de los gradientes a medida que se calculan"}

<!--en:8d7acada-->
[Etapa 2 de ZeRO]{.kicker}

<!--en:6c2247a7-->
¿Por qué conservar los $4N$ bytes de gradientes hasta el final de la pasada hacia atrás si cada GPU solo actualiza $1/k$ de los parámetros? En la **etapa 2 de ZeRO** se liberan los gradientes durante la propia pasada hacia atrás:

<!--en:f90afe4c-->
- **Reduce-scatter por grupos durante `backward()`:** En cuanto la retropropagación termina de calcular los gradientes de un bloque o grupo, las GPU inician una operación **reduce-scatter** sobre esos gradientes.

<!--en:9c3b5f14-->
- **Liberación inmediata de los fragmentos de las demás GPU:** Cada GPU conserva solo la rebanada que le corresponde de la suma de los gradientes ($1/k$). Libera las demás rebanadas ($(k-1)/k$) antes de ejecutar el siguiente bloque de la pasada hacia atrás.

<!--en:27e2a04b-->
- **Mismo volumen de comunicación que con DDP:** Entre la pasada hacia atrás y la operación all-gather de los pesos tras el paso del optimizador, cada GPU envía $\frac{2(k-1)}{k}S$ bytes en total. En ningún momento almacena los $4N$ bytes del tensor completo de gradientes.

<!--en:f3e5680d-->
::: {.slide title="Etapa 3 de ZeRO (FSDP): reunión y liberación de los pesos de cada bloque"}

<!--en:939754cb-->
[Paralelismo de datos con fragmentación completa]{.kicker}

<!--en:8f34fb2e-->
- **Reparto de los pesos ($16N/k$ bytes de estado en total por GPU):** Entre un uso y otro de cada bloque, cada GPU almacena solo $1/k$ de sus pesos.

<!--en:ecf1f68b-->
- **Ciclo de vida de los pesos de cada bloque:** Antes de ejecutar el bloque $\ell$ en la **pasada hacia adelante**, una operación **all-gather** reúne todos sus pesos en un búfer temporal. El búfer se libera en cuanto termina el bloque $\ell$. En la **pasada hacia atrás**, una segunda operación **all-gather** vuelve a reunir los pesos del bloque $\ell$. A continuación se aplica una operación **reduce-scatter** a los gradientes del bloque $\ell$ y se liberan de inmediato los pesos reunidos.

<!--en:f3069360-->
::: {.slide title="Costo de comunicación de FSDP: 1.5× el volumen de datos que se transfiere con el paralelismo de datos"}

<!--en:cd44412f-->
[Modelo de comunicación]{.kicker}

<!--en:84b3ef16-->
- **$1.5\times$ el tráfico de DDP:** Como FSDP libera los pesos reunidos al terminar la pasada hacia adelante, necesita una operación all-gather adicional en la pasada hacia atrás ($3$ fases colectivas frente a $2$).

<!--en:bd6d5aef-->
- **Ley de escalado al aumentar $k$:** En régimen estacionario, la memoria que ocupa el estado por GPU es inversamente proporcional al número de GPU ($16N/k \downarrow$). El volumen de comunicación por GPU crece desde $1.5\,S$ ($k=2$) y se aproxima a $3S$ ($k \to \infty$).

<!--en:d3dd03aa-->
::: {.slide title="Medición del ancho de banda de una operación all-gather entre dos RTX 4090"}

<!--en:37794ebb-->
[Calibración del enlace]{.kicker}

<!--en:60816398-->
Antes de ejecutar el GPT de 36 bloques en $k = 2$ GPU, se calibra $\beta_{\textrm{link}}$ para una operación all-gather de $256\text{ MiB}$ entre dos RTX 4090:

<!--en:af7e39d8-->
- **Ancho de banda a través de la memoria del sistema:** Cada GPU envía una fracción $(k-1)/k = 1/2$ de los $256\text{ MiB}$ de salida ($128\text{ MiB}$). El ancho de banda del bus es de $\sim 2.2\text{--}2.3\text{ GB/s}$ ($\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$), en consonancia con la medición del allreduce aislado (§{sec_multi_gpu_concise}).

<!--en:378ce7de-->
::: {.slide title="Estimación del pico de memoria y los tiempos de comunicación y cálculo del GPT de 1900 millones de parámetros"}

<!--en:649eb15a-->
[Predicción por paso]{.kicker}

<!--en:d0078a9c-->
Se predicen el pico de memoria y los tiempos de comunicación y cálculo para un paso de FSDP con el GPT de 36 bloques y $1.92\text{B}$ parámetros ($S = 4N = 7.7\text{ GB}$). Se usan $k = 2$ GPU con $b = 2$ secuencias de $T = 1{,}024$ tokens por GPU y guardado selectivo de activaciones por bloque:

<!--en:ffae7134-->
- **Estimación del pico de memoria ($\le 17\text{ GiB} < 24\text{ GiB}$):** Estado particionado ($16N/2 = 14.3\text{ GiB}$) + activaciones guardadas ($\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$) + pesos reunidos de 1-2 bloques en memoria ($\sim 0.4\text{ GiB}$) $\approx 16.7\text{ GiB}$.

<!--en:061ae86e-->
- **Predicción de tiempo ($\sim 5\text{ s}$ de comunicación frente a $0.4\text{ s}$ de cálculo):** Con $k = 2$, cada GPU transmite $1.5\,S = 11.5\text{ GB}$ por el enlace PCIe de $2.2\text{ GB/s}$. La transferencia tarda $\sim 5.0\text{ s}$, mucho más que los $0.4\text{ s}$ de cálculo en `tf32` ($8N$ operaciones de punto flotante por token con guardado selectivo de activaciones).

<!--en:297a373a-->
::: {.slide title="Inicialización en el dispositivo meta y uso de fully_shard en PyTorch" only="pytorch"}

<!--en:98bce545-->
[FSDP en PyTorch]{.kicker}

<!--en:43f4b79d-->
Para evitar reservar en una sola GPU los $28.6\text{ GiB}$ del estado completo durante el arranque, se construye el modelo en el dispositivo `'meta'`, que no reserva memoria para los datos. Se fragmenta cada bloque con `fully_shard` y se materializan solo los fragmentos locales con `to_empty`:

<!--en:9a4fa79a-->
- **Por qué se aplica `fully_shard` a cada bloque por separado:** Así, all-gather reúne los pesos bloque a bloque. Cada operación reúne un solo bloque de $50\text{M}$ parámetros ($\sim 200\text{ MB}$) y evita reunir el modelo completo de $1.92\text{B}$ parámetros.

<!--en:a01b2fe4-->
::: {.slide title="Prevención de errores por falta de memoria en el anfitrión al iniciar FSDP con varios procesos" only="pytorch"}

<!--en:081c51a0-->
[Buenas prácticas de inicialización]{.kicker}

<!--en:e6288fc8-->
Cuando `torchrun` lanza $k$ procesos de trabajo en un solo sistema anfitrión, la inicialización del modelo completo en cada proceso puede agotar la RAM del anfitrión o la VRAM de la GPU antes incluso de que se inicie FSDP:

<!--en:d6b2012a-->
- **Error 1 (materializar el modelo en la GPU antes de aplicar `fully_shard`):** La llamada a `d2l.GPT(**config).to(device)` antes de aplicar `fully_shard` reserva memoria para $4N = 7.7\text{ GB}$ en la tarjeta. Con modelos más grandes ($7\text{B+}$ parámetros), CUDA da de inmediato un error por falta de memoria.

<!--en:25bbfbd2-->
- **Error 2 ($k$ copias en la RAM del anfitrión):** Si los $k = 8$ procesos construyen e inicializan a la vez un modelo de $30\text{ GB}$ en la RAM, en conjunto consumen $8 \times 30 = 240\text{ GB}$ de DRAM del anfitrión.

<!--en:9474ff4b-->
- **Patrón de inicialización en producción:** Construir el modelo en `torch.device('meta')` $\to$ aplicar `fully_shard` a cada bloque $\to$ reservar en cada GPU memoria para su fracción $1/k$ de los parámetros con `model.to_empty(device=device)` $\to$ inicializar los tensores `DTensor` fragmentados o cargar en ellos directamente y por partes los datos de los checkpoints.

<!--en:bdf836d1-->
::: {.slide title="Partición declarativa de parámetros y activaciones en JAX" only="jax"}

<!--en:4307d10f-->
[FSDP en JAX]{.kicker}

<!--en:9256a6b5-->
En JAX, FSDP no requiere programar a mano las operaciones all-gather ni reduce-scatter. Cada tensor de parámetros se divide a lo largo del primer eje cuyo tamaño es divisible por $k$ (`fsdp_sharding`). Las activaciones de salida de cada bloque deben seguir repartidas a lo largo del eje del lote (`P('data')`):

<!--en:d7362e20-->
- Los pesos de cada bloque se reparten a lo largo del eje `'data'` y las activaciones *también* se reparten a lo largo de `'data'`. Por eso, XLA genera automáticamente un all-gather de los pesos de cada bloque antes del producto de matrices y un reduce-scatter de los gradientes de esos pesos en la pasada hacia atrás.

<!--en:b42d90d7-->
- **El tráfico coincide con la predicción:** En HLO, el resultado de all-gather ocupa $2 \times$ la cantidad de bytes enviados con $k=2$. La operación all-gather produce $2S \approx 15.0\text{ GB}$ (se envían $S = 7.5\text{ GB}$) y la operación reduce-scatter produce $S/2 \approx 3.8\text{ GB}$ (se envían $3.8\text{ GB}$). En total se envían $11.3\text{ GB} \approx 1.5\,S$.

<!--en:c803ae9c-->
::: {.slide title="Memoria prevista por GPU y donación de búferes en XLA" only="jax"}

<!--en:6be3765f-->
[Plan de memoria del compilador]{.kicker}

<!--en:4b51524b-->
Al consultar `compiled.memory_analysis()` antes de ejecutar el primer paso, se comprueba que el uso de memoria previsto en el plan estático de XLA queda muy por debajo de los $24\text{ GiB}$ por GPU:

<!--en:30c55f2f-->
- **Donación de búferes (`donate_argnums=(0, 1)`):** Los búferes que contienen los fragmentos de los pesos y de los momentos de Adam anteriores a la actualización ($10.7\text{ GiB} = 12N/2$) se marcan como reutilizables. Así se escribe el estado actualizado en esos mismos búferes. Sin la donación, conservar a la vez el estado anterior y el nuevo durante el paso del optimizador requeriría $2 \times 10.7 = 21.4\text{ GiB}$ y provocaría un error por falta de memoria.

<!--en:f7c44630-->
::: {.slide title="Medición de un paso de FSDP: pico de 16 GiB por GPU y 90 % del tiempo del paso en comunicación en la GPU 0"}

<!--en:dbb2c465-->
[Verificación experimental]{.kicker}

<!--en:c62bb76c-->
Al ejecutar un paso del GPT de 36 bloques y $1.92\text{B}$ parámetros en dos RTX 4090 de $24\text{ GiB}$ cada una, se confirman las predicciones de memoria y de duración del paso:

<!--en:02b7140a-->
- **El modelo cabe con margen:** El pico de memoria por GPU es de **$\sim 16\text{ GiB}$**, por debajo del límite previsto de $17\text{ GiB}$. Así se entrena un modelo cuyo estado ocupa $28.6\text{ GiB}$ y no cabe en ninguna de las dos tarjetas por separado.

<!--en:8f6ea900-->
- **Con PCIe predomina la comunicación:** Cada paso dura **$\sim 5.5\text{ s}$**. La GPU 0 dedica más del **$90\%$ del paso ($\sim 5.0\text{ s}$) a los kernels de comunicación de NCCL** y solo $\sim 0.4\text{ s}$ al cálculo.

<!--en:b31c925b-->
::: {.slide title="FSDP con PCIe a través de la memoria del sistema frente a redes NVLink 5"}

<!--en:1c7e2089-->
[Sensibilidad al tipo de interconexión]{.kicker}

<!--en:92c65c19-->
- **PCIe 4.0 a través de la memoria del sistema ($\sim 2.2\text{ GB/s}$):** Transferir $1.5\,S = 11.5\text{ GB}$ requiere $\sim 5.0\text{ s}$ frente a $0.40\text{ s}$ de cálculo. El enlace determina casi toda la duración del paso. El cálculo ocupa solo el $\sim 7\%$ del tiempo.

<!--en:580b942d-->
- **NVLink 4/5 ($450\text{--}900\text{ GB/s}$):** Los mismos $11.5\text{ GB}$ se transfieren en $13\text{--}26\text{ ms}$, menos de lo que tarda el cálculo del paso completo en las GPU correspondientes ($14\text{--}32\text{ ms}$ al rendimiento máximo de las B200/H100 en `bf16`).

<!--en:5f61af62-->
- **Precarga de bloques:** Solapar la operación all-gather del bloque $\ell+1$ con el cálculo del bloque $\ell$ oculta por completo el tiempo de esa transferencia cuando $g \le c$.

<!--en:bd7a3f83-->
::: {.slide title="Cuándo repartir el estado y cuándo replicarlo con acumulación de gradientes"}

<!--en:69e9d074-->
[Criterios de elección]{.kicker}

<!--en:4c286512-->
- **Cuando los $16N$ bytes caben en una GPU (p. ej., un GPT de 1000 millones de parámetros en una GPU de $24\text{ GiB}$):** Usar **DDP con acumulación de gradientes**. Las GPU se comunican solo **una vez por paso global**, después de procesar los $m$ microlotes.

<!--en:9c457b05-->
- **Por qué FSDP es más lento con PCIe al acumular gradientes:** FSDP libera los pesos después de ejecutar cada bloque. Por eso debe volver a reunir todos los pesos **dos veces por cada microlote** ($2m\times$ de tráfico adicional por PCIe).

<!--en:a9e82535-->
- **Elección según la memoria necesaria:** Seguir la secuencia DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3 (FSDP) y pasar a la opción siguiente solo cuando lo exijan las necesidades de memoria.

<!--en:82d02841-->
::: {.slide title="Repaso de conceptos: memoria de ZeRO, tráfico de FSDP y enlaces"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:dedd14db-->
Resolver tres casos de partición del estado de entrenamiento. En cada caso, $S = 4N$ es el número de bytes que ocupa una copia completa de los pesos o de los gradientes en `float32`:

<!--en:f15dc987-->
1. Un modelo con $N = 4 \times 10^9$ parámetros ($16N = 64\text{ GB}$ de estado de entrenamiento con Adam en `float32`) se entrena en $k = 4$ GPU. ¿Cuántos GB de estado conserva cada GPU al terminar la pasada hacia atrás con **DDP**, **ZeRO-1**, **ZeRO-2** y **ZeRO-3 (FSDP)**?

<!--en:f7419112-->
2. FSDP con precisión mixta conserva los fragmentos en `float32`, pero ejecuta el all-gather de los pesos y el reduce-scatter de los gradientes en `bfloat16` ($2\text{ B}$). ¿Cuántos bytes transmite cada GPU por paso con FSDP y cuántos con DDP en `float32`?

<!--en:a2522324-->
3. Al pasar de $k = 2$ GPU a $k = 64$ GPU con FSDP, ¿cuál es el factor de cambio de la memoria que ocupa el estado en cada GPU? ¿Y el del volumen de comunicación por GPU y por paso?

<!--en:557b98b6-->
**Respuestas:**

<!--en:3da1bef2-->
1. Memoria por GPU con **DDP ($16N$):** $\mathbf{64\text{ GB}}$. **ZeRO-1 ($(8 + 8/k)N = 10N$):** $\mathbf{40\text{ GB}}$. **ZeRO-2 ($(4 + 12/k)N = 7N$):** $\mathbf{28\text{ GB}}$. **ZeRO-3 / FSDP ($16N/k = 4N$):** $\mathbf{16\text{ GB}}$.

<!--en:c582273f-->
2. **Menos tráfico que con DDP en `float32`:** Con `bfloat16`, cada valor ocupa la mitad de bytes en las operaciones colectivas. Así, $S_{\textrm{comm}}$ se reduce a la mitad ($4N \to 2N = S/2$). Las 3 fases de FSDP transfieren $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ bytes (un $25\%$ *menos* que con DDP en `float32`, que transfiere $\frac{2(k-1)}{k}S$ bytes).

<!--en:89b4cc07-->
3. **La memoria del estado por GPU se reduce $32\times$** ($16N/2 \to 16N/64$), mientras que **el volumen de comunicación por GPU y por paso aumenta casi $2\times$** (de $3(1/2)S = 1.5\,S$ con $k=2$ a $3(63/64)S \approx 2.95\,S$ con $k=64$).

<!--en:9a53155d-->
::: {.slide title="Resumen: etapas 1-3 de ZeRO y compromiso entre memoria y comunicación en FSDP"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d851a9dd-->
| Estrategia | Qué se reparte entre $k$ GPU | Memoria por parámetro (Adam en `fp32`) | Operaciones colectivas por paso | Bytes enviados por GPU ($S = 4N$) |

<!--en:2e6299c4-->
| **DDP estándar** | Solo el minilote | $16\text{ B}$ | 1 allreduce | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **Etapa 1 de ZeRO** | Momentos del optimizador ($\mathbf{m}, \mathbf{v}$) | $8 + \frac{8}{k}\text{ B}$ | 1 reduce-scatter + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **Etapa 2 de ZeRO** | Momentos y gradientes ($\nabla \mathbf{W}$) | $4 + \frac{12}{k}\text{ B}$ | Reduce-scatter por grupos de gradientes + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **Etapa 3 de ZeRO (FSDP)** | Momentos, gradientes y pesos ($\mathbf{W}$) | **$\frac{16}{k}\text{ B}$** | 2 operaciones all-gather + 1 reduce-scatter | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **FSDP con comunicación en `bf16`** | Todo el estado (fragmentos principales en `fp32`) | $\frac{16}{k}\text{ B}$ (+ los pesos del bloque activo) | 2 operaciones all-gather en `bf16` + 1 reduce-scatter en `bf16` | $\frac{1.5(k-1)}{k}S < 1.5S$ |
