<!--en:c310ce27-->
# Entrenamiento distribuido de modelos

<!--en:31fbbddd-->
En las secciones multi-GPU del :numref:`chap_performance` entrenamos una ResNet y un GPT en las cuatro GPU de una misma máquina con una copia del modelo en cada una, y analizamos cómo repartir el estado de entrenamiento entre ellas abre espacio para un modelo que no cabe en una sola GPU. Los modelos a los que se aplica un ajuste fino en la práctica suelen ser aún mayores. Un modelo de lenguaje con 7000 millones de parámetros, entrenado con Adam, necesita unos 112 GB para sus pesos, gradientes y estado del optimizador antes de almacenar una sola activación. Eso supera los 80 GB de una H100, y entrenar un modelo así desde cero en una sola GPU llevaría años.

<!--en:b56d6631-->
¿Cómo repartimos el estado y el trabajo de una ejecución de entrenamiento entre muchos aceleradores, posiblemente en varias máquinas, para obtener el mismo resultado en menos tiempo? Toda solución particiona algo: el lote, el estado de entrenamiento, las capas o la secuencia. Cada partición añade comunicación, y cada trabajador adicional supone un punto más donde la ejecución puede fallar. Por eso partimos de una referencia medida en un solo dispositivo y añadimos la técnica más sencilla que elimine un límite observado de memoria o de throughput. Ordenamos las técnicas según el límite que elimina cada una, las relacionamos con las bibliotecas que las implementan en noviembre de 2026 y cerramos con las prácticas que mantienen viva una ejecución de varias semanas.

<!--en:088b5d9f-->
## Formas de paralelismo

<!--en:0ff34f78-->
### La escalera de escalado

<!--en:d7bd8d9e-->
Cada técnica que sigue elimina un límite de la anterior y añade comunicación, de modo que las adoptamos en orden, como los peldaños de una *escalera de escalado* (:numref:`fig_tools_training_ladder`).

<!--en:55fbf3be-->
![Una escalera de escalado práctica avanza desde un solo acelerador hacia la replicación, la partición del estado y el paralelismo compuesto.](../img/tools-training-ladder.svg)

<!--en:19311187-->
1. **Un solo acelerador** establece la referencia: curva de pérdida, tokens o ejemplos por segundo, pico de memoria y un checkpoint fiable.

<!--en:385fa20b-->
1. El **paralelismo de datos (DDP)** replica el modelo en cada GPU, entrega a cada una una porción distinta del lote y promedia los gradientes tras cada pasada hacia atrás. Es la opción adecuada siempre que el modelo, los gradientes y el estado del optimizador quepan en un solo dispositivo.

<!--en:e2839387-->
1. El **paralelismo de datos totalmente particionado (FSDP)**, etapa 3 de la familia ZeRO, reparte los parámetros, los gradientes y el estado del optimizador entre las GPU y reúne cada capa solo mientras se utiliza (:numref:`subsec_mgp-fsdp`). Divide la memoria de estado por dispositivo entre el número de GPU y comunica aproximadamente 1.5 veces más datos que DDP.

<!--en:2d06d5b3-->
1. El **paralelismo de tensores, de pipeline, de contexto y de expertos** divide, respectivamente, capas individuales, grupos de capas consecutivas, la dimensión de secuencia y los expertos de una mezcla de expertos (:numref:`sec_moe`). Los sistemas grandes combinan varios de estos ejes, porque ninguno basta por sí solo para escalar lo suficiente.

<!--en:6c259180-->
En PyTorch, DDP y FSDP necesitan un lanzador y un envoltorio:

<!--en:4d947696-->
Dentro de `train.py`, `DistributedDataParallel(model)` aplica DDP y `fully_shard(model)` de `torch.distributed.fsdp` aplica FSDP. Esta API, conocida como FSDP2, almacena cada parámetro particionado como un `DTensor`, y PyTorch la recomienda frente al envoltorio anterior `FullyShardedDataParallel`. En JAX, los arrays llevan un `NamedSharding` sobre una malla de dispositivos, y `jax.jit` compila las operaciones colectivas que implican esas ubicaciones (:numref:`sec_multi_gpu_concise`).

<!--en:9ffe9991-->
El paralelismo de tensores intercambia activaciones dentro de cada capa, mientras que el paralelismo de pipeline solo envía activaciones en los límites entre etapas. En el *Ultra-Scale Playbook* de Hugging Face, basado en más de 4000 ejecuciones en hasta 512 GPU, extender el paralelismo de tensores de un nodo de 8 GPU a dos solía costar alrededor de un 43 % del throughput, mientras que extender del mismo modo el paralelismo de pipeline costaba un 14 % cuando cada paso tenía pocos microlotes. Conviene mantener el paralelismo de tensores dentro de un nodo, donde NVLink transporta su tráfico, y asignar las operaciones colectivas de mayor volumen a los enlaces más rápidos.

<!--en:a82e512b-->
Una misma identidad se cumple en todos los peldaños. El tamaño del lote que ve el optimizador es

<!--en:00a1b670-->
el tamaño del lote por dispositivo multiplicado por el número de rangos de paralelismo de datos y por el número de microlotes acumulados en cada paso del optimizador. Por tanto, cambiar el número de GPU sin ajustar el tamaño del lote por dispositivo o la tasa de aprendizaje cambia el problema de optimización. Dos reglas más afectan a los datos: los muestreadores distribuidos no deben duplicar ejemplos, y la evaluación debe agregar las métricas con los denominadores correctos. Incumplir cualquiera de las dos es la causa habitual de que una ejecución multi-GPU informe una exactitud distinta.

<!--en:1b9865b8-->
### Memoria de entrenamiento

<!--en:567a9a13-->
La mayoría de los trabajos superan la capacidad de una sola GPU porque el estado de entrenamiento no cabe en ella, así que el primer cálculo es un presupuesto de memoria (:numref:`fig_tools_training_memory`).

<!--en:1d117875-->
![La partición del estado, el guardado selectivo de activaciones, la acumulación y la descarga reducen distintos términos de memoria e introducen costos diferentes.](../img/tools-training-memory.svg)

<!--en:d6d93568-->
El pico de memoria durante el entrenamiento es la suma de los parámetros, los gradientes, el estado del optimizador, las activaciones, los búferes de comunicación y el costo adicional del asignador. En un modelo de 7000 millones de parámetros entrenado en BF16 con Adam, los parámetros y los gradientes ocupan 14 GB cada uno y los dos momentos en FP32 de Adam ocupan 56 GB. La copia principal en FP32 de los parámetros que mantiene el entrenamiento en precisión mixta añade 28 GB, hasta un total de 112 GB, o 16 bytes por parámetro. El modelo simplificado que sigue omite esa copia principal de 28 GB (lo que deja $14 + 14 + 56 = 84\text{ GiB}$ de estado del modelo al reutilizar las cifras en GB como GiB) y suma 18 GiB de activaciones y 5 GiB de búferes temporales ($107\text{ GiB}$ en total). Es aproximado, pero ordena correctamente las estrategias y no necesita GPU para ejecutarse:

<!--en:c47bf712-->
El entrenamiento básico necesita 107 GiB, más de lo que admite una H100 de 80 GB. DDP con guardado selectivo de activaciones (en inglés, activation checkpointing) sigue necesitando 95 GiB en cada GPU: replica los 84 GiB de estado y solo reduce las activaciones. FSDP con guardado selectivo de activaciones en ocho GPU divide el estado entre ocho y necesita 22 GiB por dispositivo.

<!--en:f52d10b5-->
Cada técnica estándar de ahorro de memoria modifica un término distinto de la suma con un costo diferente. La **precisión mixta** reduce los bytes empleados por determinados tensores y operaciones. La **acumulación de gradientes** ejecuta un microlote más pequeño en cada paso y mantiene el lote global de la :eqref:`eq_global_batch`, lo que reduce la memoria de activaciones pero no el estado del modelo. El **guardado selectivo de activaciones** vuelve a calcular ciertas activaciones durante la retropropagación; su ahorro de memoria y su costo adicional de cómputo dependen de qué activaciones conserve. La **descarga a CPU o NVMe** (en inglés, offload), como ZeRO-Offload de DeepSpeed, traslada el estado fuera de la memoria del dispositivo y añade transferencias entre el sistema anfitrión y el dispositivo en cada paso. **LoRA y QLoRA** entrenan pequeños adaptadores de bajo rango en lugar de todos los pesos, lo que elimina la mayor parte de los gradientes y del estado del optimizador; QLoRA almacena además los pesos congelados en 4 bits, de modo que un modelo de 7B se puede ajustar en una sola tarjeta de 16 GB. Conviene combinar las técnicas con criterio: optimizaciones razonables por separado pueden interferir con la compilación, el solapamiento o la estabilidad numérica.

<!--en:259e3520-->
## Bibliotecas de software

<!--en:7d406ca9-->
Más allá de un solo nodo, pocas personas programan estas técnicas a mano. Las bibliotecas las implementan, y la elección entre ellas depende sobre todo de la escala de la tarea. Los proyectos siguientes seguían activos y eran muy utilizados en noviembre de 2026; esta capa evoluciona con rapidez, así que compruebe las versiones recientes de un proyecto antes de adoptarlo.

<!--en:33f5f6db-->
**Funciones integradas de PyTorch.** Además de DDP y FSDP2, PyTorch incluye API de paralelismo de tensores y de contexto basadas en `DTensor`, así como una API de paralelismo de pipeline, `torch.distributed.pipelining`. Su documentación todavía las marca como experimentales o en fase alfa. La mayoría de las herramientas de más alto nivel descritas a continuación generan llamadas a estas primitivas.

<!--en:fe24493f-->
**Pila de Hugging Face.** `accelerate` lanza el mismo script en DDP, FSDP2 o DeepSpeed mediante un archivo de configuración en lugar de cambiar el código; `transformers.Trainer` se apoya en esta biblioteca; `peft` implementa LoRA y QLoRA; y `trl` ofrece entrenadores para ajuste fino supervisado, DPO y aprendizaje por refuerzo al estilo GRPO. Esta pila cubre la mayoría de las tareas de ajuste fino en un solo nodo o en un clúster pequeño.

<!--en:073dadb5-->
**DeepSpeed.** Etapas 1 a 3 de ZeRO (que reparten primero el estado del optimizador, luego los gradientes y por último los parámetros), además de descarga a CPU y NVMe. ZeRO introdujo la partición del estado de entrenamiento que FSDP2 ofrece hoy de forma nativa, y FSDP2 también puede descargar estado a la memoria de la CPU. DeepSpeed sigue siendo la opción habitual cuando una tarea descarga estado a NVMe o cuando otro framework se apoya en él.

<!--en:3ffc5da7-->
**Megatron Core y TorchTitan.** Bibliotecas para preentrenamiento a gran escala. Megatron Core, de NVIDIA, implementa paralelismo de tensores, de pipeline, de contexto y de expertos con entrenamiento en FP8 y FP4; Megatron-LM es su pila de entrenamiento de referencia. TorchTitan es su equivalente nativo en PyTorch: una pila de referencia compacta que combina FSDP2 con paralelismo de tensores, de pipeline, de contexto y de expertos, con definiciones de modelos que incluyen Llama 3 405B y DeepSeek-V3 y mediciones publicadas en hasta 512 GPU. Ambas resultan adecuadas para modelos que necesitan varias formas de paralelismo a la vez.

<!--en:55007933-->
**Entornos de ajuste fino.** Unsloth comenzó ofreciendo LoRA y QLoRA rápidos en una sola GPU mediante kernels fusionados y ahora también abarca el ajuste fino completo, GRPO y varias GPU; sus mejoras dependen del modelo, la longitud de secuencia y el hardware. Axolotl ejecuta ajustes finos completos y eficientes en parámetros en uno o varios nodos a partir de un único archivo YAML, apoyándose en FSDP2 y DeepSpeed. LLaMA-Factory cubre un ámbito similar mediante una interfaz web. `torchtune`, del equipo de PyTorch, dejó de desarrollarse de forma activa en 2025.

<!--en:dc2faa5a-->
**JAX.** MaxText es la pila de referencia para el preentrenamiento y el postentrenamiento en TPU y GPU. Marin, que entrena con Levanter, registra sus ejecuciones de entrenamiento desde los datos sin procesar hasta el modelo final, incluidos los experimentos fallidos, y publica el código, los pipelines de datos y los registros para que cualquiera pueda reproducirlos.

<!--en:7c97c656-->
**Postentrenamiento con aprendizaje por refuerzo.** veRL combina el entrenamiento con FSDP, FSDP2 o Megatron con vLLM o SGLang para generar despliegues. OpenRLHF se apoya en Ray, DeepSpeed y vLLM.

<!--en:d0d1298e-->
### Herramientas según la escala

<!--en:9ff3d72f-->
:Herramientas de entrenamiento según la escala (en noviembre de 2026)

<!--en:a4983b78-->
| Escala | Tarea habitual | Herramienta recomendada |

<!--en:c8af2005-->
| 1 GPU, ≥ 8 GB | ajuste fino LoRA/QLoRA ≤ 8B | Unsloth o PEFT + Trainer |

<!--en:991f291b-->
| 1 nodo, 2-8 GPU | ajuste fino completo hasta ~30B, DDP/FSDP2 | Accelerate o Axolotl |

<!--en:0a41747f-->
| pocos nodos | ajuste fino grande, preentrenamiento pequeño | FSDP2 + torchrun, DeepSpeed |

<!--en:ae7e196c-->
| muchos nodos | preentrenamiento a gran escala, MoE | Megatron Core, TorchTitan, MaxText |

<!--en:9bb29cd5-->
| postentrenamiento con RL | pipelines de GRPO/DPO | TRL (pequeño), veRL/OpenRLHF (grande) |

<!--en:25d603b1-->
Los tamaños de modelo se deducen de los 16 bytes por parámetro de un ajuste fino completo: ocho GPU de 80 GB alojan el estado de unos 30 000 millones de parámetros y dejan margen para las activaciones. Utilice la fila más sencilla que cumpla las restricciones medidas, ya que las filas inferiores de la tabla requieren más configuración.

<!--en:d6d63535-->
## Tolerancia a fallos en ejecuciones largas

<!--en:154ed00e-->
Una ejecución que se interrumpe al décimo día y no puede reanudarse no ha producido nada. A medida que aumentan el número de procesos de trabajo y la duración de una tarea, los fallos de hardware, red y software se vuelven habituales, por lo que hay que diseñar y probar la recuperación igual que el resto del entrenamiento.

<!--en:4e6556dd-->
* **Guarde checkpoints completos y de forma atómica.** Un checkpoint reanudable contiene el estado del modelo y del optimizador, la programación de la tasa de aprendizaje y el recuento de pasos, la posición del cargador de datos y el estado del generador de números aleatorios (RNG). Escriba en una ruta temporal y renombre el archivo al terminar, para que un fallo del proceso de entrenamiento a mitad de escritura no destruya el checkpoint anterior; conserve más de uno hasta haber probado la restauración. Los checkpoints particionados (por rango) evitan reunir un modelo mayor que la memoria de un solo sistema anfitrión.

<!--en:f24f9752-->
* **Ensaye la recuperación.** Interrumpa la tarea de forma deliberada, restaure el estado en procesos de trabajo nuevos y compruebe que la pérdida, el recuento de pasos y la posición en los datos continúan como si nada hubiera ocurrido. Pruebe la recuperación antes de depender de instancias de precio spot (:numref:`sec_cloud_instances`), cuyo ahorro depende de reanudar la ejecución tras cada interrupción.

<!--en:99bf43c1-->
* **Mantenga los aceleradores abastecidos de datos.** Analice el rendimiento de la carga de datos por separado del cómputo: lecturas de almacenamiento, decodificación y aumento de datos, tokenización y transferencia del anfitrión al dispositivo. Una GPU que espera datos de entrada ofrece un throughput bajo, y añadir más GPU a una tarea limitada por los datos aumenta la contención sin incrementar la velocidad.

<!--en:7ec275cf-->
* **Supervise tanto la convergencia como la velocidad.** Una tasa elevada de tokens no dice nada sobre la pérdida. Registre ambas métricas, además del tiempo invertido en las operaciones colectivas y en el guardado de checkpoints. Depure los fallos distribuidos reproduciéndolos primero en un proceso, luego en un nodo y después en varios, con el rango y el anfitrión en cada línea de registro.

<!--en:2ec91de0-->
Estas prácticas permiten reiniciar una ejecución, pero cada checkpoint y cada reinicio siguen costando tiempo; en los ejercicios analizamos cómo ese costo determina el intervalo óptimo de guardado de checkpoints para una tasa de fallos dada.

<!--en:30ac03ff-->
## Resumen

<!--en:dffc5f25-->
El entrenamiento distribuido reparte el lote, el estado de entrenamiento, las capas o la secuencia entre los procesos de trabajo. A partir de una referencia medida en una sola GPU, utilice DDP mientras el estado del modelo quepa en memoria, pase a FSDP o ZeRO cuando no sea así y añada paralelismo de tensores, de pipeline, de contexto o de expertos solo cuando la escala del modelo lo exija, manteniendo el paralelismo de tensores (intensivo en comunicación) dentro de un nodo NVLink. Dado que el pico de memoria es la suma de distintos términos, la partición del estado de entrenamiento, el guardado selectivo de activaciones, la acumulación de gradientes, la descarga al anfitrión y LoRA reducen cada uno un término concreto a un costo predecible en comunicación, recálculo o tiempo de transferencia. En noviembre de 2026, las opciones habituales son Unsloth o PEFT en una sola GPU, Accelerate o Axolotl con FSDP2 en un solo nodo, Megatron Core, TorchTitan o MaxText para el preentrenamiento multinodo y TRL o veRL para el postentrenamiento con aprendizaje por refuerzo. Las ejecuciones de varias semanas terminan de forma fiable cuando los checkpoints son completos y se escriben de manera atómica, la recuperación se ensaya con antelación, los pipelines de datos siguen el ritmo del cómputo y la convergencia se registra junto con el throughput.

<!--en:2294243a-->
## Ejercicios

<!--en:2c003954-->
1. **Tamaño del lote global.** Un trabajo de preentrenamiento utiliza secuencias de 4096
   tokens y un lote global de $2^{22} \approx 4.2$ millones de tokens, es decir,
   1024 secuencias por paso del optimizador. Cada GPU admite como máximo 4
   secuencias por microlote.
    1. Para $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$, elija
       $B_{\textrm{device}}$ y $N_{\textrm{accumulation}}$ en la
       :eqref:`eq_global_batch` de modo que el lote global se mantenga en 1024
       secuencias con el menor número posible de pasos de acumulación. ¿Cuál es el
       mayor número total de procesos que puede entrenar con este lote global solo
       con paralelismo de datos?
    1. Suponga que un microlote de 4 secuencias tarda un tiempo $t_{\textrm{mb}}$ y
       que el allreduce de gradientes al final de cada paso del optimizador tarda un
       tiempo $t_{\textrm{ar}}$, sin solapamiento. Escriba el tiempo por paso del
       optimizador y los tokens por segundo por GPU en función de
       $N_{\textrm{ranks}}$. Para $t_{\textrm{ar}} = 2t_{\textrm{mb}}$, ¿en qué
       factor se reduce el tiempo necesario para entrenar con un número fijo de tokens
       cuando el número total de procesos se duplica de 32 a 64, y de 128 a 256? ¿Qué
       limita la aceleración a medida que aumenta el número total de procesos?
    1. Un colega traslada la ejecución de 64 a 128 GPU y mantiene sin cambios
       $B_{\textrm{device}}$ y $N_{\textrm{accumulation}}$. ¿Cómo cambian el lote
       global y el número de pasos del optimizador para un número fijo de tokens? En
       métodos adaptativos como Adam, la :numref:`sec_batch_size` escala la tasa de
       aprendizaje con la raíz cuadrada del tamaño del lote,
       $\eta(b) = \sqrt{b/b_0}\,\eta_0$, donde $\eta_0$ se ajusta para un tamaño del
       lote $b_0$. ¿Qué tasa de aprendizaje sugiere esta regla si se mantiene el lote
       mayor, y qué ocurre con un calentamiento especificado en pasos?
   :exlabel:`ex_training-systems-global-batch`

<!--en:8a871c5d-->
1. [code] **Fragmentos de evaluación con relleno.** Un conjunto de evaluación de 10 001
   ejemplos se evalúa en 8 rangos, y el rango $r$ recorre
   `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`.
   Como `num_replicas` y `rank` se pasan de forma explícita, un solo proceso puede
   construir los muestreadores de todos los rangos sin iniciar un grupo de procesos.
    1. Recopile los índices de los 8 muestreadores para
       `dataset = list(range(10001))`. ¿Cuántos índices hay, qué ejemplos aparecen dos
       veces y en cuántos puntos porcentuales como máximo pueden desviar los
       duplicados la exactitud medida?
    1. Repita el procedimiento con `drop_last=True`. ¿Qué ejemplos no se evalúan
       nunca?
    1. Escriba una evaluación exacta en la que los rangos particionen los 10 001
       ejemplos sin relleno, cada rango cuente sus predicciones correctas y sus
       ejemplos, y los rangos combinen los recuentos con
       `torch.distributed.all_reduce`. Pruebe la reducción en un solo proceso: simule
       los 8 rangos con predicciones aleatorias y sustituya el allreduce por una suma
       sobre los rangos. ¿Por qué la media de las 8 exactitudes por rango no es exacta
       para estos fragmentos?
   :exlabel:`ex_training-systems-padded-evaluation`

<!--en:eb54014a-->
1. [code] **Paridad al reanudar.** Una ejecución reanudada es correcta cuando calcula
   los mismos parámetros que una ejecución ininterrumpida. Construya un pequeño
   experimento en la CPU: un MLP de dos capas con dropout, entrenado con 1024 ejemplos
   aleatorios de 20 características mediante Adam y un calentamiento programado con
   `LambdaLR`. Los ejemplos proceden de un `DataLoader` con tamaño del lote 32 y
   `shuffle=True`, cuyo barajado recibe una semilla en cada época a partir de su propio
   `torch.Generator`.
    1. Entrene durante 64 pasos sin interrupción. En una segunda ejecución, entrene
       durante 40 pasos, guarde un checkpoint, reconstruya el modelo, el optimizador,
       el programador y el cargador de datos a partir de una semilla distinta,
       restaure el checkpoint y entrene durante los 24 pasos restantes. Haga que los
       parámetros finales de ambas ejecuciones sean idénticos bit a bit. ¿Qué objeto
       de este experimento almacena cada componente del estado que enumera la
       :numref:`subsec_training_long_run`, y cómo reanuda la restauración el cargador
       de datos en mitad de una época?
    1. Omita por turnos cada componente del estado al restaurar e indique la mayor
       diferencia en los parámetros al cabo de los 64 pasos. ¿Qué omisiones se
       reflejarían en una curva de pérdida y cuáles pasarían inadvertidas?
    1. Para simular un fallo durante `torch.save`, escriba solo la primera mitad de los
       bytes de un checkpoint en su ruta final y cargue el archivo. A continuación,
       escriba cada checkpoint en un archivo temporal dentro del mismo directorio y
       colóquelo en su ruta definitiva con `os.replace`. ¿Por qué la ruta final
       contiene siempre un checkpoint completo, ya sea el anterior o el nuevo, cuando
       el proceso de entrenamiento falla durante este segundo procedimiento? Un corte
       de electricidad puede dejar el renombrado en disco antes del contenido del
       archivo. ¿Qué llamadas necesita el procedimiento para sobrevivir también a un
       corte de electricidad?
   :exlabel:`ex_training-systems-resume-parity`

<!--en:e5fa1b8d-->
1. **Descarga del optimizador.** ● ZeRO-Offload
   :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` mantiene parámetros de 16 bits en la GPU
   para las pasadas hacia adelante y hacia atrás, y guarda los parámetros principales
   en FP32 y los dos momentos de Adam en la memoria del sistema anfitrión, donde la CPU
   ejecuta la actualización. En cada paso se envían los gradientes de 16 bits al
   anfitrión y se devuelven los parámetros actualizados de 16 bits. El artículo emplea
   FP16, que ocupa el mismo tamaño que BF16. Considere un modelo de 7B en una GPU capaz
   de sostener 400 TFLOP/s, conectada por PCIe a 50 GB/s en cada sentido a un anfitrión
   cuya memoria alcanza 200 GB/s.
    1. Calcule el tiempo por paso de las dos transferencias si se ejecutan una después
       de la otra.
    1. La actualización en la CPU está limitada por el tráfico de memoria. Cuente los
       bytes por parámetro que lee y escribe una actualización de Adam con esta
       disposición y estime el tiempo de la actualización.
    1. Una pasada hacia adelante y hacia atrás cuesta aproximadamente $6N$ operaciones
       de punto flotante por token en un modelo de $N$ parámetros
       (:numref:`sec_scaling-laws`). ¿Cuántos tokens debe contener un paso para que las
       transferencias y la actualización ocupen menos del 20 % del tiempo del paso
       cuando nada se solapa?
    1. La actualización de parámetros diferida en un paso de ZeRO-Offload calcula en la
       CPU la actualización correspondiente a los gradientes del paso $k$ mientras la
       GPU ejecuta las pasadas hacia adelante y hacia atrás del paso $k + 1$ con los
       parámetros producidos por los gradientes del paso $k - 1$. ¿En qué condición la
       actualización no añade entonces ningún tiempo? ¿Qué cambia este retardo en la
       optimización?
   :exlabel:`ex_training-systems-optimizer-offload`

<!--en:468cec61-->
1. **Reanudación con menos trabajadores.** ● Un entrenamiento con FSDP en 64 rangos con
   $B_{\textrm{device}} = 4$ secuencias y $N_{\textrm{accumulation}} = 4$ guarda
   checkpoints particionados y debe reanudarse en 48 rangos tras perder dos nodos.
    1. Clasifique el contenido de un checkpoint reanudable, tal como se enumera en la
       :numref:`subsec_training_long_run`, entre el estado que es igual en todos los
       rangos y el estado que difiere entre rangos. Para cada elemento propio de cada
       rango, indique qué debe hacer la restauración cuando cambia el número de rangos.
    1. Demuestre que ninguna elección de $B_{\textrm{device}}$ y
       $N_{\textrm{accumulation}}$ en 48 rangos reproduce el lote global de 1024
       secuencias. Compare dos soluciones —un lote global distinto y microlotes
       desiguales entre los rangos— según lo que cada una cambia en la optimización y
       lo que exige en la normalización de la pérdida.
    1. Diseñe un orden de datos con el que la ejecución reanudada vea exactamente una
       vez cada ejemplo restante de la época, para cualquier número de rangos. ¿Por qué
       no basta con guardar la posición de cada rango en su propio fragmento?
   :exlabel:`ex_training-systems-elastic-resume`

<!--en:1f7c36d7-->
1. [extended] **Planificaciones de pipeline.** ●● Un pipeline de $p$ etapas entrena con
   $m$ microlotes por paso del optimizador. La pasada hacia adelante de un microlote
   por una etapa tarda un tiempo $t_f$, y su pasada hacia atrás tarda $t_b = 2t_f$. Una
   etapa puede ejecutar la pasada hacia adelante del microlote $j$ en cuanto la etapa
   anterior la ha terminado, y la pasada hacia atrás de $j$ en cuanto la etapa siguiente
   ha terminado su pasada hacia atrás de $j$. Cada etapa conserva las activaciones de
   $j$ desde su pasada hacia adelante hasta su pasada hacia atrás. GPipe
   :cite:`Huang.Cheng.Bapna.ea.2019` ejecuta todas las pasadas hacia adelante antes que
   todas las pasadas hacia atrás, mientras que la planificación 1F1B de
   :citet:`Narayanan.Shoeybi.Casper.ea.2021` ejecuta unas cuantas pasadas hacia adelante
   de calentamiento y después alterna una pasada hacia adelante y una hacia atrás. La
   fracción de burbuja de una planificación es su tiempo de paso menos el tiempo ideal
   $m(t_f + t_b)$, dividido por el tiempo ideal.
    1. Escriba un simulador que reciba el orden de las operaciones en cada etapa,
       ejecute cada operación en cuanto su etapa esté libre y sus entradas estén
       listas, y devuelva el tiempo de paso y, para cada etapa, el mayor número de
       microlotes cuyas activaciones conserva a la vez.
    1. Genere los órdenes de GPipe y 1F1B para cualesquiera $p$ y $m$, y deduzca el
       número de pasadas hacia adelante de calentamiento que necesita cada etapa de
       1F1B. Ejecútelos para $p \in \{2, 4, 8\}$ y $m \in \{1, 4, 8, 32\}$. A partir de
       los resultados, deduzca la fracción de burbuja y la memoria de activaciones de
       cada planificación en función de $p$ y $m$.
    1. En la asignación intercalada de :citet:`Narayanan.Shoeybi.Casper.ea.2021`, cada
       dispositivo aloja $v$ bloques no consecutivos de capas. Un microlote pasa
       entonces por $pv$ etapas y visita cada dispositivo $v$ veces, cada una con un
       costo de $1/v$. Simúlelo para $v \in \{1, 2, 4\}$ con todas las pasadas hacia
       adelante al principio. ¿Cómo dependen de $v$ la fracción de burbuja y el número
       de transferencias punto a punto por paso?
    1. Con paralelismo de datos de grado $d$ alrededor del pipeline y microlotes de $b$
       secuencias, el lote global de 1024 secuencias del ejercicio
       :exref:`ex_training-systems-global-batch` da $m = 1024/(db)$. Para $p = 8$ y
       $b = 1$, calcule la fracción de burbuja de 1F1B para $d = 8$, 16 y 64. ¿Qué
       limita el grado de paralelismo de datos de un entrenamiento con pipeline para un
       lote global fijo?
   :exlabel:`ex_training-systems-pipeline-schedules`

<!--en:27107f33-->
[Discusiones](https://d2l.discourse.group/t/36846)

<!--en:4b9e61de-->
Entrenamiento distribuido de modelos: DDP, FSDP/ZeRO, paralelismo 3D y tolerancia a fallos<br>**escalera de escalado · DDP frente a FSDP2 · paralelismo de tensores y de pipeline · invariante de lote global · partición de memoria · ZeRO-Offload · checkpoints atómicos**

<!--en:4333579a-->
::: {.slide title="Por qué el entrenamiento en un solo acelerador alcanza su límite"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:a10504d6-->
- **Límite de memoria para 7B en una sola GPU ($112\text{ GB}$):** Adam en precisión mixta mantiene pesos en BF16 ($14\text{ GB}$), gradientes en BF16 ($14\text{ GB}$), pesos principales en FP32 ($28\text{ GB}$) y momentos $m, v$ de Adam en FP32 ($56\text{ GB}$), lo que supera una H100 de $80\text{ GB}$ antes de guardar activaciones.

<!--en:010aba3a-->
- **Cuatro ejes de partición:** Dividir el lote (DDP), el estado de entrenamiento (FSDP/ZeRO), las matrices o etapas de capas (TP/PP), o la secuencia o los expertos (CP/EP).

<!--en:12aa0b35-->
- **Regla de oro:** Partir de una referencia verificada en 1 GPU y subir un peldaño cada vez.

<!--en:7b517e9c-->
::: {.slide title="La escalera de escalado distribuido"}

<!--en:30faf367-->
[Escalado progresivo]{.kicker}

<!--en:a69f9ac3-->
Subir la escalera de escalado en orden estricto de volumen de comunicación y complejidad de ingeniería crecientes:

<!--en:bdd325e9-->
1. **Referencia en un solo acelerador:** Verificar la convergencia de la pérdida, el throughput en tok/s, el pico de memoria y la restauración de checkpoints.

<!--en:049fa70e-->
2. **Paralelismo de datos (DDP):** Replicar el modelo en cada GPU, dividir el lote y aplicar `all_reduce` a los gradientes una vez por paso. Usar siempre DDP mientras el estado quepa en una GPU.

<!--en:021cf049-->
3. **Paralelismo de datos totalmente particionado (FSDP / ZeRO-3):** Repartir parámetros, gradientes y estados del optimizador entre $W$ GPU y reunir las capas sobre la marcha con `all_gather` ($\sim 1.5\times$ el tráfico de DDP).

<!--en:e65169f9-->
4. **Paralelismo compuesto 3D/4D (TP / PP / CP / EP):** Dividir capas individuales, etapas de capas, secuencias o expertos cuando una sola capa o activación supere la capacidad del dispositivo.

<!--en:7a5961de-->
::: {.slide title="Paralelismo de datos (DDP) frente a FSDP2 / NamedSharding"}

<!--en:4fe76198-->
[Peldaños 2 y 3]{.kicker}

<!--en:2b492f7e-->
- **Peldaño 2: DDP (`DistributedDataParallel`):** Replica todo el estado de $16N$ en cada GPU y promedia los gradientes agrupados mediante `all_reduce` ($\approx 2S$ de tráfico); mejor opción siempre que el estado quepa.

<!--en:8969e8c6-->
- **Peldaño 3: FSDP2 (`fully_shard` / `DTensor` y `NamedSharding` de JAX):** Divide parámetros, gradientes y momentos de Adam entre $W$ ($16N/W$) y solapa `all_gather` y `reduce_scatter` por capa ($\approx 3S = 1.5\times$ el tráfico de DDP).

<!--en:feb12591-->
::: {.slide title="Paralelismo de tensores, de pipeline, de contexto y de expertos"}

<!--en:bc8ffa14-->
[Peldaño 4: ejes de modelo y secuencia]{.kicker}

<!--en:7dd7bf96-->
- **División intracapa frente a intercapa:** El paralelismo de tensores (TP) divide matrices dentro de cada bloque (2 colectivas por capa en el camino crítico), mientras que el paralelismo de pipeline (PP) pasa activaciones punto a punto en los límites entre etapas.

<!--en:5faef273-->
- **Regla de topología de hardware (*Ultra-Scale Playbook*):** Mantener **TP dentro de un nodo NVLink de 8 GPU** por su alta frecuencia ($450\text{--}900\text{ GB/s}$; extender TP entre nodos cuesta $-43\%$) y escalar **PP + FSDP/DDP entre nodos**.

<!--en:83d4d72a-->
::: {.slide title="Planificaciones de pipeline: burbuja y memoria en GPipe frente a 1F1B"}

<!--en:b208fad1-->
[Mecánica del paralelismo de pipeline]{.kicker}

<!--en:a9bf4ba1-->
- **GPipe (las $m$ pasadas hacia adelante y luego las $m$ hacia atrás):** Requiere $m \gg p$ para reducir la burbuja, lo que obliga a la etapa 1 a conservar **las activaciones de los $m$ microlotes a la vez** (memoria $O(m)$).

<!--en:1d99dac9-->
- **Planificación 1F1B:** Alterna 1 pasada hacia adelante y 1 hacia atrás tras el calentamiento; logra la misma burbuja $(p-1)/m$ y limita las activaciones activas a **$\le p$ microlotes**.

<!--en:3ce7aa9b-->
::: {.slide title="El invariante del tamaño del lote global en cada peldaño"}

<!--en:b7775888-->
[Semántica de la optimización]{.kicker}

<!--en:d909aaf0-->
- **Preservar la dinámica de optimización:** Duplicar $N_{\text{ranks}}$ de $64 \to 128$ sin reducir a la mitad $N_{\text{accumulation}}$ **duplica $B_{\text{global}}$** de forma silenciosa y reduce a la mitad los pasos del optimizador.

<!--en:bcd952de-->
- **Cuando $B_{\text{global}}$ aumenta:** Escalar la tasa de aprendizaje de Adam por $\sqrt{B/B_0}$ y definir el calentamiento en **tokens** en lugar de pasos.

<!--en:982da7b6-->
::: {.slide title="Muestreadores distribuidos y agregación exacta de métricas"}

<!--en:ee33801a-->
[Errores de corrección]{.kicker}

<!--en:b2201c61-->
- **Error del relleno en `DistributedSampler`:** El relleno por defecto repite los primeros ejemplos para que cada rango reciba $\lceil N/W \rceil$ elementos, lo que sesga las métricas de validación.

<!--en:d74770ad-->
- **Evaluación distribuida exacta:** Dividir los ejemplos sin relleno, contar los enteros locales `(correct_r, count_r)` y aplicar `all_reduce(SUM)` una vez al numerador y al denominador.

<!--en:8b290817-->
::: {.slide title="Anatomía del pico de memoria en entrenamiento"}

<!--en:0531592f-->
[Presupuesto de memoria]{.kicker}

<!--en:5cbb6d02-->
El pico de memoria por GPU es la suma del estado del modelo, las activaciones guardadas, los búferes temporales de comunicación y la fragmentación del asignador:

<!--en:c26dbe97-->
- **Estado de Adam en precisión mixta para un modelo de 7B ($16\text{ B/param} = 112\text{ GB}$):**
  - Parámetros en BF16: $2N = 14\text{ GB}$
  - Gradientes en BF16: $2N = 14\text{ GB}$
  - Parámetros principales en FP32: $4N = 28\text{ GB}$
  - Primer y segundo momento de Adam en FP32 ($m, v$): $8N = 56\text{ GB}$

<!--en:f825af10-->
- **Términos dinámicos:** Las activaciones crecen linealmente con $B_{\text{device}} \times T$, mientras que los búferes intermedios de colectivas añaden $4\text{--}8\text{ GiB}$.

<!--en:966b2c09-->
::: {.slide title="Modelado de la memoria por dispositivo: DDP frente a FSDP" layout="tight"}

<!--en:866d757c-->
[Modelo ejecutable de memoria]{.kicker}

<!--en:2786e9c1-->
Incluso omitiendo la copia de pesos principales de $28\text{ GB}$ ($84\text{ GiB}$ de estado $+ 18\text{ GiB}$ de activaciones $+ 5\text{ GiB}$ de búferes temporales), el script de dimensionamiento muestra por qué DDP no puede alojar un ajuste fino completo de 7B en GPU de 80 GB:

<!--en:5c1dbd2b-->
- **1 GPU básica ($107.0\text{ GiB}$):** Supera una H100 de $80\text{ GB}$.

<!--en:61b01a6c-->
- **DDP en 8 GPU + guardado selectivo de activaciones ($95.3\text{ GiB/GPU}$):** El guardado selectivo reduce las activaciones de $18\text{ GiB}$ a $6.3\text{ GiB}$, pero DDP **replica los $84\text{ GiB}$ del estado del modelo** en cada GPU; sigue agotando la memoria (OOM).

<!--en:fb57d3ee-->
- **FSDP en 8 GPU + guardado selectivo de activaciones ($21.8\text{ GiB/GPU}$):** Particionar el estado entre $8$ reduce el estado por GPU a $10.5\text{ GiB}$ y deja casi $60\text{ GiB}$ de margen para microlotes mayores.

<!--en:858b6f84-->
::: {.slide title="Modelado de la memoria por dispositivo: DDP frente a FSDP (código)" layout="tight"}

<!--en:866d757c-2-->
[Modelo ejecutable de memoria]{.kicker}

<!--en:ed77d72f-->
::: {.slide title="Cinco técnicas ortogonales para reducir la memoria"}

<!--en:8e48918b-->
[Compromisos en la optimización de memoria]{.kicker}

<!--en:ba6c0ae5-->
- **Partición y guardado selectivo:** FSDP2/ZeRO divide el estado de $16N$ entre $W$ ($\sim 1.5\times$ comunicación), mientras que el guardado selectivo de activaciones intercambia $+25\text{--}33\%$ de FLOP por conservar solo la entrada de cada bloque (aún $O(L)$, pero solo $d$ valores por token y bloque).

<!--en:b62044f9-->
- **Acumulación, descarga y adaptadores:** La acumulación de gradientes reduce el microlote $B_{\text{device}}$, la descarga a CPU mueve los pesos principales y el estado de Adam por PCIe, y LoRA/QLoRA congelan los pesos base para eliminar $>98\%$ de los gradientes y del estado del optimizador.

<!--en:1278d0c7-->
::: {.slide title="Aritmética de la descarga del optimizador a CPU (ZeRO-Offload)"}

<!--en:3ab8c8de-->
[Modelo roofline anfitrión-dispositivo]{.kicker}

<!--en:64d40f17-->
- **Costo de descarga por paso ($1.54\text{ s}$ para 7B):** Enviar $14\text{ GB}$ de gradientes en BF16 y recibir $14\text{ GB}$ de pesos en BF16 por PCIe a $50\text{ GB/s}$ lleva $0.56\text{ s}$, más $0.98\text{ s}$ para transferir $196\text{ GB}$ ($28\text{ B/param}$) a través de memoria DDR de CPU a $200\text{ GB/s}$.

<!--en:0fb8ac44-->
- **Amortización y actualización diferida:** Mantener la descarga en $< 20\%$ del tiempo de paso a $400\text{ TFLOP/s}$ exige $\ge 58{,}700\text{ tok/step}$ (o una actualización en CPU diferida 1 paso).

<!--en:04ff772f-->
::: {.slide title="Selección de la herramienta más sencilla según la escala (nov. 2026)"}

<!--en:71e8c4d2-->
[Ecosistema de software]{.kicker}

<!--en:f3656b79-->
- **De 1 GPU a 1 nodo (2-8 GPU):** Usar **Unsloth** o **HF PEFT** para LoRA/QLoRA en una sola GPU, y **HF Accelerate**, **Axolotl** o **LLaMA-Factory** para DDP/FSDP2 en un solo nodo.

<!--en:fe21b2ca-->
- **Multinodo y postentrenamiento con RL:** Usar **PyTorch FSDP2 (`fully_shard`)** o **DeepSpeed** en pocos nodos, **TorchTitan / Megatron Core / MaxText** en 64-512+ GPU y **TRL / veRL / OpenRLHF** para DPO/GRPO.

<!--en:27fd5c3f-->
::: {.slide title="Tolerancia a fallos: guardado de checkpoints completo y atómico"}

<!--en:9ae90677-->
[Resistencia a fallos de hardware]{.kicker}

<!--en:99fcbc1a-->
- **Conjunto completo de checkpoint bit a bit:** Guardar los pesos particionados del modelo, los momentos de Adam, el **estado del programador de tasa de aprendizaje**, los contadores de pasos y tokens, un **cursor de datos** determinista y los **estados PRNG** por rango.

<!--en:79d99a8b-->
- **Renombrado atómico a prueba de fallos:** No sobrescribir nunca `ckpt` directamente; escribir en `ckpt.tmp`, llamar a `f.flush()` + `os.fsync()`, intercambiar mediante **`os.replace("ckpt.tmp", "ckpt")`** y aplicar `fsync` al directorio.

<!--en:4e319fc5-->
::: {.slide title="Disciplina operativa para ejecuciones distribuidas largas"}

<!--en:07746822-->
[Operaciones en producción]{.kicker}

<!--en:34318867-->
Cuatro hábitos operativos distinguen las ejecuciones de entrenamiento de varias semanas que terminan de las que se atascan o divergen en silencio:

<!--en:a5c1c392-->
- **1. Ensayar la recuperación antes del primer día:**
  - Interrumpir deliberadamente el trabajo de entrenamiento en el paso 40, restaurar en trabajadores nuevos y verificar que la pérdida, la norma del gradiente y el lote de datos del paso 41 coinciden bit a bit con una ejecución ininterrumpida.
  - Diseñar el orden de los datos globalmente por índice de ejemplo para que la **reanudación elástica** funcione incluso si es necesario reanudar en 48 GPU tras perder dos nodos de 8 GPU.

<!--en:ebca2309-->
- **2. Perfilar los pipelines de entrada por separado del cómputo en GPU:**
  - Medir de forma independiente las lecturas de almacenamiento, la decodificación de imágenes o texto y las tasas de copia anfitrión-dispositivo; añadir GPU a un trabajo limitado por E/S solo aumenta la contención en el almacenamiento.

<!--en:d4c6663d-->
- **3. Supervisar la convergencia junto con el throughput del sistema:**
  - Registrar `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)` con **rango y nombre de anfitrión** en cada línea de registro; aislar los fallos en $1\text{ process}$ $\to$ $1\text{ node}$ $\to$ $N\text{ nodes}$.

<!--en:0cbe457f-->
::: {.slide title="Repaso de conceptos: partición, invariantes de lote y recuperación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:82bb2da5-->
Analizar estos tres escenarios de entrenamiento distribuido:

<!--en:5cf54973-->
1. Un trabajo de preentrenamiento mantiene un lote global fijo de $B_{\text{global}} = 1{,}024$ secuencias (4096 tokens cada una, $\approx 4.2\text{M}$ tokens), y cada GPU admite como máximo $B_{\text{device}} = 4$ secuencias por microlote. ¿Cuál es la acumulación de gradientes mínima $N_{\text{accumulation}}$ en $N_{\text{ranks}} = 64$ GPU y cuál es el mayor número total de procesos que puede entrenar este lote global solo con paralelismo de datos?

<!--en:a990bf3a-->
2. Al restaurar un checkpoint, un colega restaura los pesos del modelo, los momentos de Adam y la posición del cargador de datos, pero olvida restaurar el estado del programador `LambdaLR`. ¿Qué ocurre con la ejecución de entrenamiento? ¿Se lanzará una excepción?

<!--en:4d68d2ac-->
3. ¿Por qué el volumen de datos que comunica FSDP2 por paso es aproximadamente $1.5\times$ el de DDP?

<!--en:ea89a84b-->
::: {.slide title="Repaso de conceptos: partición, invariantes de lote y recuperación (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:9cf4ce3b-->
1. En 64 GPU con $B_{\text{device}} = 4$, $N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$. El mayor número total de procesos con paralelismo de datos puro (con $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$) es **$N_{\text{ranks}} = 1{,}024$ GPU** (o $256$ GPU si se mantiene $B_{\text{device}} = 4$).

<!--en:228b99e7-->
2. **Nunca lanza una excepción**, pero la tasa de aprendizaje se reinicia al paso 0 (vuelve a ejecutar el calentamiento o salta de nuevo al pico $\eta_{\max}$), **lo que provoca un pico repentino de pérdida o una degradación silenciosa de la exactitud**.

<!--en:f3292fb3-->
3. Para $N$ parámetros de tamaño $S = 2N$ bytes, DDP ejecuta un `all_reduce` de gradientes ($\approx 2S$ bytes enviados y recibidos por GPU). FSDP ejecuta un `all_gather` de pesos en la pasada hacia adelante ($S$), otro `all_gather` de pesos en la pasada hacia atrás ($S$) y un `reduce_scatter` de gradientes ($S$), para un total de **$3S$ bytes ($1.5\times$ DDP)**.

<!--en:5074c86a-->
::: {.slide title="Resumen: sistemas de entrenamiento multi-GPU y distribuido"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:c9292749-->
| Dimensión del sistema | Regla o ecuación central | Guía práctica de ingeniería |

<!--en:69072e13-->
| **Escalera de escalado** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | Usar DDP mientras el estado quepa; particionar luego el estado con FSDP2; mantener TP dentro de un nodo NVLink |

<!--en:af500e38-->
| **Tamaño del lote global** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | Ajustar $N_{\text{accumulation}}$ o $\eta(B)$ al cambiar el número de GPU para mantener invariante la dinámica de optimización |

<!--en:7e8b7a09-->
| **Contabilidad de memoria** | $M_{\text{state}} = 16N\text{ B}$ (pesos/gradientes BF16 + copia principal/Adam FP32) | Combinar FSDP ($\div W$), guardado selectivo de activaciones y LoRA/QLoRA con criterio para ajustarse a la VRAM objetivo |

<!--en:02391c7e-->
| **Planificación de pipeline** | Fracción de burbuja $= (p - 1)/m$ | Usar **1F1B** en lugar de GPipe para acotar la memoria de activaciones activas a $p$ microlotes |

<!--en:85329bb7-->
| **Evaluación distribuida** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | Evitar duplicados por relleno del muestreador en evaluación; aplicar `all_reduce` por separado a los recuentos del numerador y del denominador |

<!--en:781c7364-->
| **Tolerancia a fallos** | Escritura atómica: `tmp` $\to$ `fsync` $\to$ `os.replace` | Guardar modelo, optimizador, programador, cursor de datos y estado RNG; ensayar la recuperación antes de ejecuciones largas o en instancias spot |
