<!--en:7902ddfd-->
# Lecturas complementarias

<!--en:cfd5025b-->
En este capítulo vimos un ejemplo representativo de cada idea. Estudiamos un modelo roofline con un solo ancho de banda de memoria, una GPU con sus enlaces, un compilador por framework, tres formas de ahorrar memoria en una GPU, un algoritmo colectivo, un método para repartir el estado de un modelo entre varias GPU y un Transformer que aceleramos en una sola máquina. Dos libros de acceso abierto complementan el capítulo. [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Austin et al., 2025) desarrolla modelos roofline y una notación para la partición (sharding), y calcula el costo de las operaciones colectivas en TPU y GPU. [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) examina los presupuestos de memoria, el paralelismo de datos, ZeRO y el paralelismo entre varios nodos con mediciones empíricas. Para una breve introducción a los tres regímenes de la :numref:`sec_perf_model`, véase el ensayo de Horace He :cite:`He.2022`.

<!--en:300df661-->
## Medición y modelado

<!--en:f256a612-->
### Modelos de rendimiento más detallados

<!--en:896b73c9-->
El modelo roofline de la :numref:`sec_perf_model` :cite:`Williams.Waterman.Patterson.2009` puede subestimar o sobreestimar el rendimiento. Algunos kernels superan el techo de ancho de banda del modelo porque los tensores que caben en la caché L2 de 72 MB o en la memoria compartida se transfieren a una velocidad superior a $\beta$. El modelo roofline que tiene en cuenta la caché :cite:`Ilic.Pratas.Sousa.2014` traza un techo de ancho de banda por cada nivel de la jerarquía de memoria. Para los kernels de aprendizaje profundo, :citet:`Yang.Wang.Farrell.ea.2020` obtienen de los contadores de hardware el número de bytes transferidos en cada nivel. Otros kernels quedan por debajo del techo porque mantienen muy pocos bytes en tránsito (ley de Little, :numref:`subsec_hw-gpu`). :citet:`Volkov.2016` muestra que las instrucciones independientes de un mismo hilo pueden suplir a los warps adicionales. También muestra que una aplicación incorrecta de la ley de Little hacía que las predicciones de throughput de modelos anteriores de GPU difirieran del valor medido hasta en un factor de 1.7.

<!--en:12f50225-->
### Temporizadores de dispositivo y perfiladores de sistema

<!--en:977e410a-->
`d2l.Benchmark` (:numref:`sec_perf_model`) espera a que se vacíe la cola antes de consultar el reloj. Esa espera ralentizaría un bucle de entrenamiento en curso. Los eventos de CUDA (`torch.cuda.Event`) registran marcas de tiempo en el flujo de la GPU sin esperar a que se vacíe la cola. El intervalo medido incluye los períodos en que la GPU esperó al sistema anfitrión. El perfilador de la :numref:`subsec_perf-profiler` distingue los tiempos de actividad e inactividad de un proceso y exporta trazas de ejecución para Perfetto. Nsight Systems de NVIDIA sitúa en una misma línea de tiempo los hilos del sistema operativo, las copias de memoria y las llamadas a NCCL de todos los procesos. Por su parte, Nsight Compute mide el rendimiento de un solo kernel y lo compara con ambos techos.

<!--en:e288fbfc-->
### La canalización de entrada

<!--en:e06cf234-->
Al entrenar con imágenes o audio, es frecuente que el cargador de datos (data loader) no suministre los datos con suficiente rapidez antes de que el costo adicional de Python se haga notar. La GPU espera mientras la CPU decodifica y transforma los datos del siguiente minilote (minibatch) para aumentar su variedad. Si el anfitrión tiene menos núcleos libres de los que necesita la GPU (:numref:`subsec_hw-cpu`), se puede trasladar la decodificación a la GPU, por ejemplo, con NVIDIA DALI. :citet:`Mohan.Phanishayee.Raniwala.ea.2021` analizan las esperas por falta de datos en distintas ejecuciones de entrenamiento. Eliminan gran parte de las esperas con una caché que tiene en cuenta el entrenamiento y un preprocesamiento compartido entre las ejecuciones de los barridos de hiperparámetros.

<!--en:62ae0657-->
### Utilización y tiempo para alcanzar una pérdida objetivo

<!--en:f311bb68-->
El estudio de caso concluye con un desglose por kernel (:numref:`subsec_ft-account`). :citet:`Ivanov.Dryden.Ben-Nun.ea.2021` hicieron el mismo tipo de desglose para BERT y fusionaron los kernels limitados por el ancho de banda que se ejecutan entre productos de matrices. Así obtuvieron una aceleración de $1.3\times$ en una capa del codificador. La columna `MFU` del estudio de caso muestra la métrica habitual en los informes de ejecuciones de entrenamiento a gran escala :cite:`chowdhery2022palm`. La *utilización de FLOP del hardware* (hardware FLOPs utilization, HFU) cuenta también las operaciones de punto flotante que se repiten durante el recálculo. Por eso, con el guardado selectivo de activaciones (activation checkpointing), la HFU supera a la MFU :cite:`Korthikanti.Casper.Lym.ea.2022`. Solo la MFU permite comparar los sistemas en igualdad de condiciones porque solo contabiliza el trabajo que requiere el modelo.

<!--en:7ebe969a-->
El throughput en tokens por segundo favorece cualquier cambio que acorte un paso, incluso si hacen falta más pasos para converger. Por eso, la prueba cronometrada modded-nanoGPT :cite:`Jordan.2024` clasifica los cambios según el tiempo transcurrido desde el inicio del entrenamiento de un GPT en ocho GPU hasta que alcanza una pérdida de validación prefijada. En la prueba se combinan kernels compilados y formatos de baja precisión con el optimizador Muon (:numref:`sec_muon`).

<!--en:a2dc8fea-->
## Hardware y formatos numéricos

<!--en:a8b82c6f-->
### Otros aceleradores

<!--en:7cc73e82-->
El mismo análisis con el modelo roofline se aplica a aceleradores que no figuran en la :numref:`tab_gpu_specs`. Instinct MI355X de AMD, TPU7x de Google, Gaudi 3 de Intel y Trainium2 de AWS combinan memoria HBM apilada con unidades de cálculo matricial. En bf16, los puntos de transición (ridge points) van de unos 230 FLOP/byte en Trainium2 a más de 450 en Gaudi 3. Estos valores corresponden a factores de $1.4\times$ a $3\times$ respecto a los 164 FLOP/byte de nuestra RTX 4090. Por eso cobran aún más importancia la fusión de operaciones y los formatos de pocos bits.

<!--en:11d5e0c1-->
### Memoria unificada

<!--en:261372a5-->
Si los pesos caben en memoria, la velocidad de decodificación de una sola secuencia no puede superar el ancho de banda de memoria dividido por el número de bytes que ocupan los pesos (:numref:`subsec_hw-two-workloads`). En el M3 Ultra de Apple, la CPU y la GPU comparten hasta 512 GB de memoria con un ancho de banda de 819 GB/s. Un modelo de 70 000 millones de parámetros con pesos de 8 bits (unos 70 GB) no cabe en una tarjeta de 24 GB. En el M3 Ultra, en cambio, la cota que impone el ancho de banda es de cerca de una docena de tokens por segundo. Estas máquinas con memoria unificada ofrecen una gran capacidad de memoria a costa de un techo de cómputo más bajo. Por eso se adaptan mejor a la inferencia de una sola secuencia que al entrenamiento.

<!--en:12a312f2-->
### Formatos con escalado por bloques en detalle

<!--en:9ca89418-->
Los factores de escala por bloque de la :numref:`subsec_hw-gpu` requieren unos pocos bits adicionales. En los formatos de microescalado de OCP :cite:`Rouhani.Zhao.More.ea.2023`, cada grupo de 32 valores comparte un factor de escala de 8 bits que es una potencia de dos. Esto añade 0.25 bits por valor. En el formato NVFP4 de NVIDIA, cada grupo de 16 valores comparte un factor de escala fp8 (0.5 bits por valor) y cada tensor tiene además un factor de escala fp32. Así, al aplicar el escalado, el mayor valor de cada bloque puede quedar cerca de 6 (el máximo del intervalo de fp4). Con una escala que sea una potencia de dos, el mayor valor solo queda dentro de un factor de dos de ese máximo. Si contamos los factores de escala por bloque, un peso o una activación de 4 bits ocupa como máximo 4.5 bits en ambos casos.

<!--en:4234eebd-->
## Compiladores y kernels

<!--en:4246a638-->
### Programación de kernels fusionados

<!--en:342bd9f6-->
Los compiladores de la :numref:`sec_compilation` fusionan cadenas de operaciones elemento a elemento y reducciones (:cite:`Ansel.Yang.He.ea.2024` para PyTorch 2). Sin embargo, no deducen por sí solos reformulaciones por bloques como FlashAttention. En Triton :cite:`Tillet.Kung.Cox.2019`, al igual que en Pallas de JAX, la unidad de programación es un bloque del tensor (tile). Quien programa especifica la división en bloques y el uso de búferes en el chip. El compilador gestiona los hilos, las instrucciones vectoriales y la memoria compartida. FlashAttention-2 :cite:`Dao.2024` procesa en paralelo los bloques de consultas. FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` solapa las transferencias de datos con los productos matriciales en los Tensor Core y el cálculo de exponenciales en las GPU Hopper. Además, admite fp8.

<!--en:090623ed-->
### Tiempo de compilación a gran escala

<!--en:d17843bc-->
Compilar un paso pequeño (:numref:`subsec_comp-wholestep`) lleva segundos. En un modelo grande, la compilación puede llevar minutos por cada combinación de proceso y forma. Con la compilación por regiones, un bloque repetido, como una capa Transformer, se compila una sola vez para todas sus copias (`torch.compiler.nested_compile_region`). Las cachés persistentes permiten compartir el código compilado entre procesos (`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). El ajuste automático (autotuning) se activa con `mode='max-autotune'` en PyTorch y está integrado en XLA. Durante la compilación mide el rendimiento de varias formas de dividir en bloques los productos de matrices. La compilación inicial lleva más tiempo, pero luego cada paso es más rápido (:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### Reejecución de kernels durante el entrenamiento

<!--en:578fa2da-->
Al registrar un grafo CUDA, quedan fijas las formas y las direcciones de memoria (:numref:`subsec_comp-overhead`). Los árboles de grafos CUDA que utiliza `mode='reduce-overhead'` registran las pasadas hacia adelante y hacia atrás una vez por cada forma en una reserva común de memoria. Los tensores que se conservan entre pasos, como un valor de pérdida registrado, se sobrescriben en la siguiente reejecución a menos que se clonen. Si el entorno de ejecución no puede detectar automáticamente el comienzo de un paso, `torch.compiler.cudagraph_mark_step_begin` lo marca de forma explícita.

<!--en:f418163a-->
### Exportación de grafos y diseños anteriores

<!--en:5ae5488c-->
Un grafo capturado también puede ejecutarse fuera de Python. `torch.export` captura el grafo completo y exige que no haya cortes. En JAX, una función compilada con JIT se traduce a StableHLO para su despliegue en dispositivos móviles, en la web y en entornos de atención de solicitudes de inferencia. En frameworks anteriores, como Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` y TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016`, quien programaba debía construir explícitamente los grafos simbólicos estáticos. Los compiladores que registran las operaciones recuperan ese mismo grafo del programa completo a partir de código escrito para la ejecución inmediata :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## Memoria

<!--en:ea815006-->
### Menor consumo de memoria del estado del optimizador

<!--en:5899876d-->
Las dos estimaciones de momentos de Adam ocupan 8 de los 16 bytes por parámetro que se desglosan en la :numref:`subsec_mp-anatomy`. Una alternativa a repartir esas estimaciones entre varias GPU (:numref:`sec_sharding`) es usar Adam de 8 bits :cite:`Dettmers.Lewis.Shleifer.ea.2022`. Este optimizador cuantiza ambos momentos por bloques. Así, las dos estimaciones ocupan en conjunto 2 bytes por parámetro sin pérdida de exactitud. Adafactor :cite:`Shazeer.Stern.2018` omite el primer momento y factoriza el segundo en sumas por filas y por columnas.

<!--en:ed1ab25e-->
### Transferencia de datos a la memoria del anfitrión y al disco

<!--en:11df9f73-->
La DRAM del anfitrión ofrece un orden de magnitud más de capacidad que la memoria de la GPU a un costo por byte un orden de magnitud menor. ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` conserva los pesos principales en fp32 y los momentos de Adam en la memoria del anfitrión. La CPU ejecuta la actualización del optimizador y en la GPU solo quedan los pesos y los gradientes de 16 bits. ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` extiende esta técnica a las unidades NVMe.

<!--en:f5658cf5-->
### Selección de los valores que se vuelven a calcular

<!--en:33201ec9-->
Guardar solo las entradas de cada bloque (:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) corresponde a un punto de la curva de compromiso entre el uso de memoria y el costo del recálculo. El guardado binomial de puntos de control :cite:`Griewank.Walther.2008` minimiza el recálculo en una cadena para un número fijo de estados almacenados. Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` resuelve este problema en grafos de cálculo generales mediante programación lineal entera. Los compiladores modernos también aplican el recálculo selectivo de forma automática (con el particionador de corte mínimo de AOTAutograd en PyTorch) o mediante políticas explícitas (`jax.checkpoint_policies` en JAX).

<!--en:3062a30b-->
### Fragmentación y preasignación de memoria

<!--en:ef607908-->
Cuando las formas de los tensores varían de un paso a otro, el asignador de memoria con caché de PyTorch puede dividir la memoria libre en fragmentos no contiguos («memoria reservada pero sin asignar»). Con `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, los segmentos pueden crecer en la misma zona de memoria. En JAX, el asignador predeterminado preasigna el 75 % de la memoria de la GPU al inicio (`XLA_PYTHON_CLIENT_PREALLOCATE=false` desactiva la preasignación y `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` usa la gestión de memoria virtual de CUDA).

<!--en:afbbe1cd-->
## Comunicación y escalabilidad

<!--en:850e4cd9-->
### Algoritmos colectivos más allá del anillo

<!--en:7e0cc107-->
La operación allreduce en anillo (:numref:`subsec_mg-ring`) minimiza el número total de bytes transferidos, pero requiere $2(k-1)$ saltos sucesivos. En los algoritmos en árbol, el número de saltos crece como $\log_2 k$. NCCL combina dos árboles binarios complementarios, de modo que un dispositivo que es nodo interno en un árbol es hoja en el otro. Cuando $k$ es una potencia de dos, el algoritmo de división por mitades y duplicación recursivas transfiere el mismo volumen de bytes que el anillo en $2\log_2 k$ pasos :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### Servidores de parámetros y actualizaciones asíncronas

<!--en:20c318c1-->
Antes de que se generalizaran las bibliotecas de comunicación colectiva, en el entrenamiento distribuido se agregaban los gradientes en servidores de parámetros :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`. Este esquema admitía actualizaciones asíncronas y el descenso de gradiente estocástico local (stochastic gradient descent, SGD) :cite:`Stich.2019`. Como los gradientes desactualizados alteran la dinámica de la optimización, hoy lo habitual para los modelos densos es usar allreduce o ZeRO de forma síncrona (:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`). Los servidores de parámetros siguen siendo habituales para las enormes tablas dispersas de los sistemas de recomendación (:numref:`chap_recsys`).

<!--en:8defd137-->
### Interfaces de paralelismo y ejecución en varias máquinas

<!--en:186506b2-->
PyTorch ofrece para cada estrategia de paralelismo una API que se puede combinar con las demás (`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`) en una malla de dispositivos. En cambio, JAX expresa todas estas estrategias de forma declarativa al especificar cómo se distribuyen los arrays en una malla con ejes nombrados. El cálculo se compila con GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021`. El paralelismo de tensores, el de pipeline y el de expertos para varios nodos
[(véase el :numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, el entrenamiento en fp8
[(véase la :numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, el procesamiento continuo por lotes y PagedAttention
[(véase el :numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023` y la cuantización de pesos
[(véase el :numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} [son el tema de la parte Modelos de lenguaje, que está en preparación]{.content-hidden when-profile="staging"}[se desarrollan en la parte Modelos de lenguaje]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[Discusiones](https://d2l.discourse.group/t/36854)
