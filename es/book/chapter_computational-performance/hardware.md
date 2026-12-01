<!--en:b8374a83-->
# Hardware

<!--en:036ff085-->
En la sección anterior caracterizamos una GPU mediante dos constantes, la capacidad de cálculo $P$ y el ancho de banda de memoria $\beta$. Vimos que una operación que ejecuta $I$ operaciones de punto flotante por byte alcanza como máximo una tasa de $\min(P, I\beta)$. En la RTX 4090, $P = 165$ TFLOP/s para los productos de matrices en bf16 y $\beta \approx 1$ TB/s. En el tiempo que tarda en leer un byte de la memoria, la tarjeta puede ejecutar 165 operaciones de punto flotante. ¿De dónde salen estas dos cifras? ¿Por qué se tarda tanto más en mover un byte que en ejecutar una operación de punto flotante?

<!--en:8c1d525f-->
Consideremos un GPT de 1000 millones de parámetros que genera texto token a token (véase la :numref:`sec_kv-cache`). En bf16, los pesos ocupan 2 GB y se leen todos para generar cada token. Los Tensor Core tardan 12 µs en ejecutar las operaciones aritméticas de un token ($2 \times 10^9$ operaciones de punto flotante). Leer los 2 GB de pesos lleva 2.2 ms al ancho de banda de 0.9 TB/s que se alcanza en la práctica. Por tanto, la decodificación de una sola secuencia alcanza como máximo unos 450 tokens/s y deja las unidades aritméticas inactivas más del 99 % del tiempo.

<!--en:e523b495-->
Tres hechos físicos explican esta diferencia. Los datos deben pasar de un chip a otro. De una generación a otra, el número de conductores externos al chip crece más despacio que el de transistores en su interior. Además, mover un byte consume varios órdenes de magnitud más energía que operar con él. En conjunto, estos hechos explican por qué el punto de transición (en inglés, ridge point) $P/\beta$ es del orden de cientos de operaciones de punto flotante por byte y por qué ha aumentado con las sucesivas generaciones de hardware. Para el ejemplo resuelto usaremos la estación de trabajo donde ejecutamos los cuadernos de Jupyter de este libro (cuatro GPU RTX 4090 a finales de 2026). :citet:`Hennessy.Patterson.2011` estudian en profundidad la arquitectura de computadoras. En la :numref:`sec_hardware_buyers` se analiza cómo elegir el hardware.

<!--en:e4c07350-->
## La jerarquía de memoria

<!--en:27b5060f-->
Cada byte al que accede un programa se encuentra en una jerarquía de memorias cuyos niveles más rápidos tienen menor capacidad (véase la :numref:`fig_memory_hierarchy`). Los registros y las cachés SRAM del dado (en inglés, die) almacenan unos 0.1 GB y ofrecen un ancho de banda de decenas de TB/s. La DRAM de la GPU está fuera del dado. En las tarjetas para centros de datos se usa *memoria de alto ancho de banda* (en inglés, high-bandwidth memory, HBM) y en las de consumo, GDDR. Esta DRAM almacena entre decenas y cientos de GB y transfiere de 1 a 8 TB/s. La DRAM del sistema anfitrión almacena cientos de GB y transfiere unos 0.5 TB/s por zócalo de CPU. La memoria flash NVMe almacena terabytes y transfiere unos 14 GB/s. El almacenamiento en red se encuentra aún más lejos del procesador.

<!--en:c4043676-->
![Jerarquía de memoria a finales de 2026. Al descender un nivel, la cantidad de bytes que se pueden almacenar aumenta en varios órdenes de magnitud y la cantidad que se pueden transferir por segundo disminuye en varios órdenes de magnitud.](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### Ancho de banda y latencia

<!--en:46abf130-->
La :numref:`fig_bandwidth_ladder` ordena las vías de transferencia de datos que se usan durante el entrenamiento según su ancho de banda. Los valores abarcan casi tres órdenes de magnitud, desde 14 GB/s (NVMe) hasta 8 TB/s (HBM de la NVIDIA B200). Una misma regla explica cada salto. **El ancho de banda es el producto del número de conductores de datos por la tasa de bits por conductor**. La RTX 4090 accede a su memoria GDDR6X por 384 conductores a 21 Gb/s cada uno (aproximadamente 1 TB/s). Su ranura PCIe 4.0 ×16 tiene 16 carriles por sentido a 16 Gb/s cada uno (32 GB/s). La tasa de bits por carril de PCIe es similar a la de un conductor de GDDR6X. El número de carriles es $24\times$ menor que el de conductores de GDDR6X.

<!--en:7e21786d-->
La distancia determina el número de conductores. Las pilas de memoria HBM se encuentran dentro del encapsulado de la GPU, a milímetros del dado, y se conectan a él mediante miles de conductores cortos. Las pistas de la placa de circuito impreso admiten cientos de conductores. Las ranuras o los cables admiten unas pocas decenas de carriles. **Cada paso que nos aleja del dado reduce el número de conductores y, con él, el ancho de banda en aproximadamente un orden de magnitud.** Una B200 lee la HBM a 8 TB/s, se comunica con otras GPU por NVLink 5 a 0.9 TB/s (con unos 36 carriles a 200 Gb/s cada uno) y con el anfitrión por PCIe 5.0 a 64 GB/s.

<!--en:3450b9d9-->
![Ancho de banda de las vías de transferencia de datos que se usan durante el entrenamiento, a finales de 2026. Para cada enlace se indica el ancho de banda en un solo sentido. En naranja se muestran la memoria y el enlace con el anfitrión de la estación de trabajo utilizada.](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
El ancho de banda determina el flujo de datos en régimen estacionario. La *latencia* es el tiempo que tarda en llegar el primer byte (véase la :numref:`fig_latency_ladder`, con microbenchmarks de la RTX 4090 de :citet:`Luo.Fan.Li.ea.2024`). Enviar desde Python una operación en modo de ejecución inmediata (en inglés, eager execution) consume entre 10 y 100 µs de tiempo del anfitrión. De ese tiempo, entre 1 y 5 µs corresponden al lanzamiento del kernel. En 10 µs, la RTX 4090 puede transferir 10 MB. Por eso, el costo adicional de envío domina el tiempo de ejecución de las operaciones pequeñas.

<!--en:55464b1b-->
![Latencias en escala logarítmica. El valor resaltado indica el tiempo que consume en el anfitrión el envío de una operación del framework desde Python. Ese tiempo incluye el lanzamiento del kernel.](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
La relación entre latencia y ancho de banda depende del *patrón de acceso*. La DRAM solo alcanza su ancho de banda nominal con direcciones consecutivas. Comparemos dos extracciones mediante índices (en inglés, gather) de un vector fp32 de 1 GiB con `x[idx]`. Usemos primero la permutación identidad como valor de `idx` y después una permutación aleatoria. La memoria de la GPU transfiere los datos en *sectores* de 32 bytes. Cada lectura aleatoria de 4 bytes recupera un sector completo de 32 bytes. Los accesos a los vectores de índices y de salida siguen siendo secuenciales. En conjunto, la extracción aleatoria transfiere aproximadamente $3\times$ el volumen de datos de la extracción secuencial.

<!--en:9e6597e0-->
Con la permutación identidad, la extracción mediante índices alcanza unos 0.9 TB/s. Con la permutación aleatoria, tarda unos 37 ms ($8\text{--}11\times$ el tiempo de la extracción secuencial) y solo alcanza un tercio del ancho de banda máximo, incluso si contamos un sector completo de 32 bytes por lectura. A una escala mayor que la de los sectores de 32 bytes, la DRAM suministra los datos desde *filas* abiertas de unos pocos kilobytes. Las direcciones consecutivas comparten una fila abierta. Con direcciones aleatorias, se incurre repetidamente en la latencia de abrir una nueva fila y se producen fallos en las cachés de traducción de direcciones.

<!--en:3d6edfdb-->
Los productos de matrices densas y las consultas de embeddings transfieren datos de forma eficiente. En las consultas de embeddings, se lee por cada token una fila de miles de bytes contiguos. En cambio, los accesos aleatorios de pocos bytes, como los de las matrices dispersas, los recorridos de grafos y las tablas hash, solo alcanzan una fracción de $\beta$. En general, transferir un bloque contiguo de $n$ bytes con una latencia inicial $\alpha$ lleva un tiempo $t(n) = \alpha + n/\beta$. La transferencia alcanza la mitad del ancho de banda máximo cuando el tamaño del bloque es $n_{1/2} = \alpha\beta$ :cite:`Hockney.1994`. En una unidad NVMe ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ GB/s), ese tamaño es $n_{1/2} \approx 1$ MB. Por eso, al barajar un conjunto de datos en disco, se reordenan bloques del orden de megabytes en lugar de ejemplos individuales.

<!--en:bb94955d-->
## Capacidad de cálculo y ancho de banda de memoria

<!--en:da2b5f00-->
### Área y perímetro

<!--en:8aba480d-->
Las unidades aritméticas ocupan el interior de un dado de silicio. Su número crece en proporción al área, $O(n^2)$. En cambio, los contactos de entrada y salida se distribuyen a lo largo del *perímetro del dado* (en inglés, shoreline). Su número crece en proporción a la longitud del lado, $O(n)$, como muestra la :numref:`fig_shoreline`. Al reducir el tamaño de los transistores se observa el mismo efecto. La densidad de la lógica se cuadruplica cuando la dimensión característica se reduce a la mitad, mientras que la separación entre los centros de los contactos de soldadura en el borde del dado disminuye mucho más despacio.

<!--en:8e1beade-->
![La capacidad de cálculo crece con el área y el espacio para los contactos de E/S, con el perímetro. Al duplicar la longitud del lado de un dado, se cuadruplica la capacidad de cálculo y se duplica el espacio para los contactos de E/S.](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
Quienes diseñan los procesadores mitigan de dos maneras el cuello de botella que impone el perímetro del dado:

<!--en:47d2f167-->
1. **HBM sobre un interpositor de silicio:** Al apilar verticalmente los dados de DRAM junto al dado de la GPU, se sustituyen unos cientos de pistas de la placa de circuito impreso por miles de conductores cortos y muy próximos entre sí en el interpositor. Así, una B200 alcanza 8 TB/s frente a unos 0.5 TB/s por zócalo de CPU.

<!--en:eca8a252-->
2. **Encapsulados con varios dados:** La litografía impone un máximo al área de cada dado, el *límite de la retícula* (en inglés, reticle limit), de unos $858\,\textrm{mm}^2$. Por eso, los aceleradores de gama alta como la B200 reúnen en un solo encapsulado dos dados de esa área máxima. Así se duplica el perímetro disponible para alojar ocho pilas de HBM.

<!--en:4fadae63-->
### Evolución de una generación a otra

<!--en:5a052362-->
En las GPU de NVIDIA para centros de datos, desde la V100 (2017) hasta la B200 (2024), pasando por la A100 y la H100, los FLOP/s en operaciones densas de 16 bits crecieron por un factor de aproximadamente $2.6\times$ por generación. El ancho de banda de memoria creció por un factor de aproximadamente $2.0\times$ y la capacidad, por un factor de aproximadamente $1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`. Por tanto, el punto de transición se duplicó al pasar de 139 FLOP/byte en la V100 a 295 en la H100 (281 en la B200). Una operación con una intensidad de 200 FLOP/byte estaba limitada por cómputo en una V100, pero en una H100 o una B200 está limitada por el ancho de banda.

<!--en:56e34a57-->
### Energía por operación

<!--en:8a2d8354-->
La potencia disponible impone un segundo límite físico al ancho de banda. En un proceso CMOS de 45 nm (véase la :numref:`fig_energy_ladder` y el trabajo de :citet:`Horowitz.2014`), una multiplicación en fp32 consume 3.7 pJ y una suma de enteros de 8 bits consume 0.03 pJ. Leer 64 bits de la DRAM externa al chip consume entre 1.3 y 2.6 nJ, aproximadamente la energía de **500 multiplicaciones en fp32**. Las lecturas de la SRAM del chip tienen un costo energético intermedio (entre 10 y 100 pJ, según la distancia). Los procesos de fabricación modernos reducen todas estas cifras y conservan el orden relativo. Mover datos consume mucha más energía que operar con ellos. La fusión de kernels, los formatos numéricos de menos bits y el recálculo de activaciones reducen la potencia consumida por la misma razón por la que ahorran tiempo.

<!--en:f095d206-->
![Energía por operación en un proceso de 45 nm. Leer 64 bits de la DRAM consume aproximadamente la misma energía que 500 multiplicaciones en fp32.](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## La GPU

<!--en:7a32f066-->
### Multiprocesadores de flujo

<!--en:a146d685-->
Una GPU dedica el área del dado a miles de unidades aritméticas agrupadas en *multiprocesadores de flujo* (en inglés, streaming multiprocessors, SM). La RTX 4090 tiene 128. Cada SM ejecuta los hilos en grupos de 32 llamados *warps*. Los hilos de cada grupo ejecutan las instrucciones al unísono. Para ocultar la latencia de la DRAM sin depender de cachés enormes, el SM cambia de warp en cada ciclo. Así, unos warps realizan cálculos mientras otros esperan los datos de la memoria.

<!--en:3d5148b0-->
Según la ley de Little :cite:`Little.1961`, saturar un canal de memoria con un ancho de banda de $\beta = 1.0$ TB/s y una latencia de 250 ns exige mantener $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB en tránsito en todo momento. Esto equivale a unos 2 KB por SM, o a 16 warps por SM si cada hilo espera el resultado de una lectura de 4 bytes. Si un kernel ofrece demasiado poco paralelismo para mantener 250 KB en tránsito, el rendimiento queda limitado por la latencia.

<!--en:055566b3-->
### Tensor Core y formatos numéricos

<!--en:ae6bb8ee-->
Los *Tensor Core* multiplican pequeños bloques de matriz y acumulan los resultados con una sola instrucción. Así reparten el costo de leer y decodificar la instrucción entre todos los elementos del bloque, de forma similar a la matriz sistólica de una TPU :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`. En una H100, los Tensor Core alcanzan 989 TFLOP/s en bf16 frente a 67 TFLOP/s en operaciones escalares en fp32 ($15\times$). En la RTX 4090, una tarjeta de consumo, la relación es de $2\times$.

<!--en:9ac905a3-->
Podemos calcular el throughput máximo de la RTX 4090 directamente a partir de sus especificaciones. Cuenta con 128 SM $\times$ 128 unidades fp32 por SM $= 16{,}384$ unidades. A la frecuencia de reloj máxima de 2.52 GHz, cada unidad ejecuta por ciclo una operación fusionada de multiplicación y suma (2 operaciones de punto flotante):

<!--en:2e904c80-->
Los Tensor Core de la tarjeta alcanzan los mismos 82.6 TFLOP/s en tf32. En bf16 (con acumulación en fp32) alcanzan $2\times = 165.2$ TFLOP/s y en fp8 el valor nominal es de $4\times = 330.4$ TFLOP/s. En este capítulo medimos el throughput en tf32 y bf16. Ninguno de los ejemplos de código pone a prueba la cifra nominal de fp8.

<!--en:a4e9d5bf-->
![Formatos de punto flotante representados bit a bit. Los formatos fp32, tf32 y bf16 comparten un exponente de 8 bits y, por tanto, tienen un rango dinámico similar. El formato tf32 es un modo de cálculo de los Tensor Core cuyos valores se almacenan en 32 bits. En los demás casos, cada paso a un formato de menos bits reduce a la mitad los bytes por valor.](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
Como muestra la :numref:`fig_float_formats`, reducir el número de bits del formato tiene dos efectos en el modelo roofline:

<!--en:4684f3ff-->
1. **Reducir a la mitad el número de bits reduce a la mitad los bytes transferidos**. Esto acelera hasta $2\times$ los kernels limitados por el ancho de banda y reduce a la mitad la memoria que ocupan los pesos. La excepción es tf32. En este modo, los Tensor Core operan con valores de 19 bits (con una mantisa de 10 bits), pero los valores se siguen almacenando en memoria como números de punto flotante de 32 bits.

<!--en:710b060c-->
2. **Reducir a la mitad el número de bits suele duplicar el techo de cómputo $P$ de los Tensor Core.**

<!--en:227b7338-->
Los formatos de 8 bits o menos requieren factores de escala explícitos. El formato fp8 usa E4M3 para las activaciones y los pesos en la pasada hacia adelante y E5M2 para los gradientes, con un factor de escala por tensor o por bloque :cite:`Micikevicius.Stosic.Burgess.ea.2022`. Con 4 bits (fp4 / E2M1, que solo codifica 15 valores entre $-6$ y $6$), el escalado por tensor falla en presencia de valores atípicos. Por eso, el hardware aplica *microescalado* (en inglés, microscaling), con un factor de escala compartido por cada bloque de 16 (NVFP4) o 32 (OCP MX) elementos :cite:`Rouhani.Zhao.More.ea.2023`.

<!--en:6cb67747-->
### Especificaciones de los aceleradores

<!--en:d14e0128-->
La :numref:`tab_gpu_specs` compara dos GPU para centros de datos y dos tarjetas de consumo.

<!--en:03b7cff0-->
:Cuatro GPU de uso extendido. Throughput de los Tensor Core para operaciones densas con acumulación en fp32 a la frecuencia de reloj máxima, en TFLOP/s (TF). Las cifras de fp8 y fp4 de las dos tarjetas de consumo son nominales. Para fp8 se indica el doble del throughput de bf16. La cifra de fp4 de la RTX 5090 corresponde al valor anunciado por el fabricante, sin medición experimental. El ancho de banda de los enlaces se indica por sentido.

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090 (la de nuestro equipo) | RTX 5090 |

<!--en:5048ecd2-->
| capacidad de memoria $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |

<!--en:cc557107-->
| ancho de banda de memoria $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1979 TF | 4500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | — | 9000 TF | — | 1676 TF |

<!--en:b34b5278-->
| punto de transición (bf16) | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |

<!--en:a65c09fa-->
| enlace con otras GPU | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | PCIe 4.0 ×16 a través del anfitrión, $\le 32$ GB/s | PCIe 5.0 ×16 a través del anfitrión, $\le 64$ GB/s |

<!--en:4d30628a-->
| potencia | 700 W | 1000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## Vías de transferencia de datos fuera de la GPU

<!--en:f4e34623-->
### El sistema anfitrión

<!--en:766b1cca-->
Mientras la GPU ejecuta las operaciones aritméticas, la CPU del sistema anfitrión se encarga de tres tareas que pueden limitar el rendimiento del entrenamiento. Envía los kernels a la GPU ($h$ por llamada), ejecuta la canalización de carga y preprocesamiento de datos y prepara las transferencias del anfitrión al dispositivo por PCIe.

<!--en:8d1e251e-->
El *motor de copia* (en inglés, copy engine) de la GPU usa el acceso directo a memoria (DMA) para transferir datos por PCIe. La transferencia puede solaparse con el cómputo de los SM solo si los datos proceden de la *memoria fijada* del anfitrión (en inglés, pinned memory), cuyas páginas permanecen en la RAM. Para transferir datos desde la memoria *paginable* (en inglés, pageable memory), la CPU debe copiarlos primero a un búfer intermedio de memoria fijada. Comparemos las tasas de transferencia de un array de 256 MiB desde cada tipo de memoria.

<!--en:d65690a3-->
La transferencia desde memoria fijada alcanza unos 23 GB/s, cerca de tres cuartas partes del límite teórico de 32 GB/s de PCIe 4.0 ×16. Esa tasa es $40\times$ menor que la de la memoria de la GPU. Desde memoria paginable, la tasa es aún menor por la copia adicional en la memoria del anfitrión. Si un conjunto de datos cabe en la memoria de la GPU, conviene mantenerlo en el dispositivo. Si los minilotes se transfieren desde el anfitrión, conviene usar memoria fijada y solapar las transferencias con el cómputo.

<!--en:db32fa18-->
Un `DataLoader` con `pin_memory=True` prepara los minilotes en memoria fijada.

<!--en:b46f1c32-->
Los arrays para los que se especifica el tipo de memoria `'pinned_host'` residen en memoria fijada.

<!--en:22a7fd3a-->
### Enlaces entre GPU

<!--en:369927ea-->
Las GPU para centros de datos se comunican mediante redes de interconexión NVLink dedicadas (450 GB/s por sentido en la H100 y 900 GB/s por sentido en la B200). Las tarjetas de consumo RTX 4090 carecen tanto de NVLink como de acceso directo entre pares (en inglés, peer-to-peer, P2P) por PCIe. Como muestra la :numref:`fig_pcie_topology`, en nuestra estación de trabajo con cuatro GPU cada byte que pasa de una GPU a otra recorre un enlace PCIe 4.0 hasta la DRAM del anfitrión. Después recorre otro enlace hasta la GPU de destino. Este recorrido limita las transferencias entre GPU a la tasa de copia con memoria fijada, unos 23 GB/s (una tasa $40\times$ menor que la de NVLink 5).

<!--en:6391251c-->
![Topología del equipo según `nvidia-smi topo`. Las cuatro RTX 4090 se conectan por pares a dos puentes PCIe del anfitrión, sin acceso directo entre pares ni NVLink. La vía resaltada muestra el recorrido de cada byte que pasa de una GPU a otra.](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
Para nuestro GPT de 1000 millones de parámetros ($S = 4$ GB de gradientes en fp32), transferir los gradientes una vez a 23 GB/s tarda al menos 0.17 s en nuestra estación de trabajo, frente a menos de 5 ms por NVLink 5. En nuestra estación, esa transferencia tarda más de la mitad de los 0.3 s de cómputo que requiere un paso de 8192 tokens al throughput máximo en bf16.

<!--en:9c20bb79-->
## Cargas de trabajo en el modelo roofline

<!--en:9eaa867a-->
La inferencia de los modelos de lenguaje abarca dos regímenes (véase la :numref:`subsec_kv-cache-prefill-decode`). En el *prefill* se procesan en paralelo los $n$ tokens de un prompt. La intensidad aritmética es $I \approx n$ (hasta la anchura de la capa) y el rendimiento alcanza el techo de cómputo. En la *decodificación* (en inglés, decode) se genera un token por paso. Cada paso lee los $2N$ bytes de los pesos en bf16 y la caché KV. La intensidad aritmética es de $I \approx 1$ FLOP/byte.

<!--en:cda2d309-->
### Decodificación de una sola secuencia y decodificación por lotes

<!--en:a6d22476-->
Como la decodificación de una sola secuencia está limitada por el ancho de banda, el número de tokens que se pueden generar por segundo está acotado por

<!--en:c819778b-->
Cuando los pesos de un modelo ocupan toda la capacidad de memoria $C$ de una tarjeta, la tasa máxima de decodificación de una sola secuencia es la inversa del *tiempo de barrido de la memoria* (en inglés, memory sweep time) $C/\beta$. Es el tiempo que tarda la GPU en leer una vez todos los bytes de su DRAM. Entre las cuatro GPU de la :numref:`tab_gpu_specs`, la capacidad y el ancho de banda varían en un factor de $7\text{--}8\times$, pero $C/\beta$ se mantiene cerca de **20 ms** (24 ms en la H100 y la RTX 4090, 22.5 ms en la B200 y 18 ms en la RTX 5090). Por tanto, cualquier modelo denso cuyos pesos ocupen toda la memoria de la GPU decodifica una sola secuencia a una tasa aproximada de 40 a 55 tokens/s, tanto en una tarjeta de consumo como en una GPU de gama alta para centros de datos. Este límite supone que para generar cada token se leen todos los pesos. Un modelo de mezcla de expertos (véase la :numref:`sec_moe`) solo lee los pesos de los expertos que el enrutador selecciona para cada token. Por eso decodifica más rápido de lo que sugiere $C/\beta$.

<!--en:7695a731-->
Al agrupar $B$ secuencias simultáneas en un lote (en inglés, batch), repartimos el costo de leer los pesos entre $B$ tokens. La intensidad aritmética asociada a la lectura de los pesos crece según $I \approx B$ FLOP/byte hasta que $B$ alcanza el punto de transición (como se midió en la :numref:`subsec_perf-roofline-test`). Aun así, cada secuencia sigue leyendo su propia caché KV (véase la :numref:`subsec_kv-cache-batching`).

<!--en:0d18d98a-->
### Reglas prácticas

<!--en:6ddc5a12-->
La :numref:`tab_rules_of_thumb` resume las principales constantes del hardware que usaremos en el resto del capítulo.

<!--en:a97066dd-->
:Reglas prácticas para las GPU de uso extendido de la :numref:`tab_gpu_specs`. Se indican las magnitudes características, sus valores en nuestro equipo (cuatro RTX 4090 sin acceso directo entre pares) y la importancia de cada una. Las GPU más recientes para centros de datos superan los extremos superiores de los intervalos.

<!--en:4c142f60-->
| magnitud | valor típico | nuestro equipo | importancia práctica |

<!--en:4194e0ec-->
| tiempo del anfitrión por llamada, $h$ | de 10 µs a 0.1 ms | 13-100 µs (:numref:`sec_perf_model`) | las operaciones pequeñas no mantienen ocupada la GPU |

<!--en:b7ce8508-->
| capacidad de cálculo en bf16, $P$ | 0.17-2.3 PFLOP/s | 165 TFLOP/s | limita la velocidad de los productos de matrices grandes |

<!--en:6548fdf7-->
| ancho de banda de memoria de la GPU, $\beta$ | 1-8 TB/s | ~0.9 TB/s (1.0 nominal) | limita la velocidad de las operaciones elemento a elemento y de la decodificación |

<!--en:9b4c845f-->
| punto de transición, $P/\beta$ | 120-300 FLOP/byte | 164 FLOP/byte | por debajo de este punto, el ancho de banda de memoria determina el tiempo de ejecución |

<!--en:6f1cf57e-->
| tiempo de barrido de la memoria, $C/\beta$ | ~20 ms | 24 ms | el mayor modelo denso que cabe en la GPU decodifica una sola secuencia a ~40-55 tok/s |

<!--en:e5f16b92-->
| del anfitrión al dispositivo, con memoria fijada | 32-64 GB/s (PCIe 4/5) | ~23 GB/s | mantener los datos de entrenamiento en el dispositivo o en memoria fijada |

<!--en:98d11524-->
| de GPU a GPU | 450-900 GB/s (NVLink) | $\le 23$ GB/s a través del anfitrión (:numref:`sec_multi_gpu`) | determina cuánto tarda cada intercambio de gradientes |

<!--en:f1c3dc0f-->
| bytes por parámetro (Adam) | 16 (fp32), 18 (precisión mixta) | 16-18 | determina el tamaño máximo del modelo que cabe en memoria (:numref:`sec_memory_precision`) |

<!--en:a653e3ca-->
| bytes por token en la decodificación | $2N$ + caché KV (bf16) | | tokens/s $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## Resumen

<!--en:b1f04222-->
El ancho de banda es el producto del número de conductores por la tasa de bits de cada conductor. Los conductores salen por el perímetro del dado, mientras que las unidades aritméticas se distribuyen por su superficie. Además, transferir datos fuera del chip cuesta cientos de veces más energía que efectuar operaciones aritméticas. Por estas razones, el punto de transición $P/\beta$ es del orden de cientos de FLOP/byte y ha aumentado de una generación de hardware a otra. La memoria transfiere sectores de 32 bytes desde filas abiertas de la DRAM, por lo que las lecturas aleatorias de pocos bytes solo alcanzan una fracción de $\beta$. Para saturar $\beta$, los warps deben mantener en tránsito un total de $\beta \times \textrm{latency}$ bytes. Si se reduce a la mitad el número de bits del formato numérico, el tráfico de memoria se reduce a la mitad y $P$ suele duplicarse. Por último, la velocidad de decodificación de una sola secuencia tiene como límite $\beta / (2N + \textrm{KV bytes})$. Como el tiempo de barrido de la memoria $C/\beta$ ronda los 20 ms en las GPU modernas, el mayor modelo denso que cabe en cada tarjeta decodifica una sola secuencia a una velocidad aproximada de 40 a 55 tokens/s.

<!--en:2294243a-->
## Ejercicios

<!--en:2c201d4b-->
1. [code] **Medición de la latencia y del ancho de banda.** ● El modelo de transferencia por bloques $t(n) = \alpha + n/\beta$, con $n_{1/2} = \alpha\beta$ (:numref:`subsec_hw-bytes`), describe una sola llamada síncrona.
    1. Prediga $n_{1/2}$ para la multiplicación elemento a elemento `x * 1.5` de la :numref:`subsec_perf-regimes`. Tome $\alpha = h$ y use los valores de latencia de envío y ancho de banda $\beta$ que midió en la :numref:`sec_perf_model`.
    1. Mida cuánto tarda `x * 1.5` para tensores de tamaños entre 1 MB y 2 GB. Represente el ancho de banda alcanzado en función del tamaño, con ambos ejes en escala logarítmica. Relacione los cambios de régimen con la :numref:`fig_latency_ladder` y con la capacidad de la caché L2 integrada en el dado que se indica en la :numref:`fig_memory_hierarchy`.
    1. Repita la medición de las transferencias del anfitrión al dispositivo de la :numref:`subsec_hw-cpu` para tamaños de 4 KB a 256 MB. Estime $\alpha$ y el ancho de banda asintótico mediante un ajuste a los datos.

<!--en:a983328c-->
2. **Conductores y tasas de bits.** En la :numref:`subsec_hw-bytes` expresamos el ancho de banda como el producto del número de conductores por la tasa de bits de cada conductor.
    1. Un módulo DIMM DDR5-6400 tiene 64 conductores de datos que transmiten a 6.4 Gb/s cada uno. Una pila de HBM3e tiene 1024 conductores de datos y una B200 incorpora ocho pilas. Calcule el ancho de banda de un módulo DIMM y el número de módulos DIMM necesarios para que un zócalo de CPU alcance 0.5 TB/s. Calcule también la tasa de bits por conductor que se deduce de los 8 TB/s de la B200 en la :numref:`tab_gpu_specs`. ¿Qué factor explica la diferencia entre el zócalo de CPU y la B200?
    1. Cada uno de los dos dados de una B200 se encuentra junto a cuatro de las ocho pilas de HBM. Si los SM de cada dado leen ambas mitades de la memoria con igual frecuencia y entre los dos dados alcanzan 8 TB/s, ¿qué ancho de banda debe proporcionar en cada sentido el puente que los conecta dentro del encapsulado?

<!--en:5079d506-->
3. **Suministro insuficiente de datos en la canalización de entrada.** Suponga que, durante el entrenamiento, la GPU puede procesar 2 GB/s de imágenes decodificadas. Cada proceso de carga ejecuta en la CPU dos etapas en secuencia. Primero lee imágenes JPEG comprimidas desde una unidad NVMe a 1 GB/s. Después las decodifica en un núcleo de CPU a una velocidad de salida de 0.3 GB/s. La decodificación aumenta el tamaño de los datos en un factor de $8\times$. Antes del cálculo, el bucle de entrenamiento copia cada lote de imágenes decodificadas desde la memoria paginable del anfitrión a la GPU. La copia es síncrona y se realiza a 12 GB/s.
    1. ¿A qué velocidad entrega los lotes un proceso de carga, en bytes decodificados por segundo? ¿Qué etapa limita esa velocidad?
    1. ¿Cuántos procesos de carga en paralelo se necesitan para suministrar datos a la GPU al ritmo que los procesa?
    1. ¿En qué proporción se alarga cada paso debido a la copia síncrona desde memoria paginable? ¿Cómo cambia esa proporción si se usan copias asíncronas desde memoria fijada a 24 GB/s?

<!--en:22ca7d18-->
4. **Punto de transición de un enlace.** El punto de transición $P/\beta$ se aplica a cualquier vía de transferencia de datos con ancho de banda $\beta$. Indica cuántas operaciones de punto flotante puede ejecutar un dispositivo en el tiempo que tarda un byte en recorrer esa vía.
    1. Calcule $P/\beta$ en bf16 para una RTX 4090, tanto para su propia DRAM como para la vía de 23 GB/s entre dos GPU a través de la memoria del anfitrión. Repita el cálculo para una B200 con su HBM y con NVLink 5 en un solo sentido (900 GB/s).
    1. En el entrenamiento con paralelismo de datos (:numref:`sec_multi_gpu`), cada GPU almacena un modelo de $N$ parámetros y procesa $T$ tokens por paso con unas $6N$ operaciones de punto flotante por token. Los gradientes en bf16 se suman mediante una operación allreduce que envía unos $4N$ bytes por GPU. Suponga que la comunicación y el cálculo no se solapan. Demuestre que la comunicación tarda como máximo lo mismo que el cálculo si y solo si $T$ alcanza o supera un umbral proporcional al punto de transición del enlace e independiente de $N$.
    1. Calcule este umbral de tokens para NVLink 5, para los 23 GB/s de la copia desde memoria fijada y para los 2.4 GB/s que alcanza NCCL con la configuración predeterminada al transferir datos a través de la memoria del anfitrión en nuestra estación de trabajo (:numref:`sec_multi_gpu_concise`).

<!--en:de47107f-->
5. **Decodificación limitada por el lanzamiento de kernels.** En la decodificación de una sola secuencia con ejecución inmediata, la CPU lanza todos los kernels de cada bloque mientras la GPU lee los pesos del bloque. Suponga que cada uno de los $L$ bloques tiene anchura $d$, contiene $12d^2$ pesos en bf16 y requiere el lanzamiento de $K = 12$ kernels por token. Cada lanzamiento ocupa al anfitrión durante $h = 8$ µs.
    1. Demuestre que el tiempo que limita la velocidad de decodificación, sea el de lanzamiento desde el anfitrión o el de lectura de los pesos, no depende de $L$. Determine la anchura $d^*$ a la que se igualan ambos tiempos en la RTX 4090 y en la B200.
    1. Calcule ambos límites para GPT-2 Small ($d = 768$, $L = 12$) en la RTX 4090. ¿Cuál de los dos determina la velocidad de decodificación?
    1. ¿Qué indica el cambio de $d^*$ al pasar de la RTX 4090 a la B200 sobre la importancia de la captura y reejecución de grafos CUDA (:numref:`sec_compilation`) en GPU más rápidas?

<!--en:da2d37bc-->
6. [code] **Extracción mediante índices con permutación por bloques.** ● Repita el benchmark de extracción mediante índices de la :numref:`subsec_hw-bytes`, pero permute bloques contiguos de $k$ elementos para $k \in \{1, 2, 4, \ldots, 1024\}$ en lugar de permutar elementos individuales. Represente el ancho de banda alcanzado en función del tamaño del bloque en bytes. Compare el tamaño de bloque al que cambia el régimen con los 32 bytes de un sector y con el tamaño de una fila de DRAM, del orden de kilobytes.

<!--en:eed363c8-->
7. **Ocultación de la latencia.** ● Aplique la ley de Little (:numref:`subsec_hw-gpu`) a la ocultación de la latencia de acceso a la memoria.
    1. Calcule cuántos bytes deben mantenerse en tránsito para saturar los 8 TB/s de la HBM de la B200 con una latencia de 250 ns. Compare el resultado con los 250 KB de la RTX 4090. Si el ancho de banda aumenta en un factor de aproximadamente $2\times$ por generación y la latencia de la DRAM se mantiene casi constante, ¿cuánto paralelismo deben ofrecer los kernels para aprovechar ese aumento?
    1. En el seguimiento de punteros, la dirección de cada lectura depende de la anterior. Por tanto, solo puede haber una solicitud en tránsito por cadena. Para una CPU con memoria DDR5 de 90 ns de latencia y líneas de caché de 64 bytes, calcule el ancho de banda de una sola cadena y el número de cadenas independientes que se necesitan para saturar un zócalo de CPU con un ancho de banda de 0.5 TB/s.

<!--en:8886704a-->
[Discusiones](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
Anatomía del hardware: CPU, GPU, Tensor Core y jerarquía de memoria<br>**jerarquía de memoria · número de conductores y perímetro del dado · acceso por sectores · SM y Tensor Core · PCIe y NVLink · tiempo de barrido de la memoria en la decodificación**

<!--en:9faf768d-->
::: {.slide title="Por qué una GPU de 165 TFLOP/s solo genera 450 tokens/s"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:e9ec4f16-->
- **Tiempo de cálculo ($12\,\mu\text{s}$):** Ejecutar $2N = 2 \times 10^9\text{ FLOPs}$ por token en un GPT de 1000 millones de parámetros lleva $12\,\mu\text{s}$ a $165\text{ TFLOP/s}$.

<!--en:8349ac13-->
- **Tiempo de transferencia desde la memoria ($2.2\text{ ms}$):** Leer los $2\text{ GB}$ de pesos en `bf16` de la GDDR6X a $0.9\text{ TB/s}$ tarda $2.2\text{ ms}$, casi **$200\times$ más tiempo** que el cálculo.

<!--en:646fa542-->
- **Límite de throughput ($\sim 450\text{ tok/s}$):** Al decodificar una sola secuencia, los Tensor Core permanecen inactivos más del $99\%$ del tiempo.

<!--en:ceff8f2d-->
::: {.slide title="Jerarquía de memoria: mayor capacidad a costa de menor ancho de banda"}

<!--en:9a868bb7-->
[Jerarquía de memoria]{.kicker}

<!--en:ac361101-->
- **Registros y SRAM en el dado ($L_1$/memoria compartida, $L_2$):** Almacenan $\sim 0.1\text{ GB}$ a milímetros de las unidades aritmético-lógicas y ofrecen decenas de $\text{TB/s}$ de ancho de banda.

<!--en:7c70234a-->
- **DRAM de la GPU fuera del dado (GDDR6X / HBM3e) y niveles siguientes:** La capacidad aumenta en órdenes de magnitud ($24\text{--}180\text{ GB}$ de DRAM $\to$ cientos de $\text{GB}$ de RAM del anfitrión $\to$ $\text{TB}$ de almacenamiento NVMe). El ancho de banda disminuye en órdenes de magnitud al pasar de un nivel al siguiente.

<!--en:8acc2b43-->
::: {.slide title="Ancho de banda: número de conductores por tasa de bits por conductor"}

<!--en:4b6b3fdf-->
[Ancho de banda físico]{.kicker}

<!--en:2597bfe4-->
- **Ley de los conductores:** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$ (número de conductores de datos multiplicado por la tasa de bits por conductor).

<!--en:64fb383f-->
- **GDDR6X de la RTX 4090 frente a PCIe 4.0 $\times 16$:** Para la memoria, $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$. Para PCIe, $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$ por sentido. La tasa de bits por carril es similar a la de un conductor. El número de carriles es **$24\times$ menor** que el de conductores de GDDR6X.

<!--en:7b5ca0d2-->
- **La distancia determina el número de conductores:** Cada paso que aleja los datos del dado de silicio (interpositor de la HBM $\to$ pistas de la placa de circuito impreso $\to$ ranura o cables PCIe) reduce la densidad de conductores y el ancho de banda en un factor de aproximadamente $10\times$.

<!--en:1db0205f-->
::: {.slide title="Escala de latencias: de los ciclos de acceso a registros a Python"}

<!--en:e0e9d590-->
[Latencia de acceso]{.kicker}

<!--en:669a3c23-->
- **Ancho de banda y latencia:** El ancho de banda determina el flujo de datos en régimen estacionario. La latencia $\alpha$ es el tiempo que tarda en llegar el primer byte.

<!--en:e33038c7-->
- **Lecturas dentro y fuera del chip:** Leer de los registros o de la SRAM tarda nanosegundos ($10\text{--}30\text{ ns}$). Leer de la DRAM externa al chip de la GPU tarda $\sim 250\text{ ns}$.

<!--en:211bd83a-->
- **Envío de operaciones desde Python ($10\text{--}100\,\mu\text{s}$):** Enviar desde Python una operación en modo de ejecución inmediata lleva $40\text{--}400\times$ el tiempo de una lectura de DRAM. En el extremo inferior del intervalo de envío, la RTX 4090 ya puede transferir $10\text{ MB}$ de datos.

<!--en:1236efd3-->
::: {.slide title="Lectura secuencial frente a lectura aleatoria de sectores de 32 bytes"}

<!--en:861ebe13-->
[Patrones de acceso]{.kicker}

<!--en:5fbe5e09-->
La DRAM de la GPU solo alcanza su ancho de banda nominal $\beta$ con accesos coalescentes a direcciones consecutivas. En un array de $1\text{ GiB}$ de tipo `float32`, se comparan dos extracciones mediante índices `x[idx]`, una con la permutación identidad y otra con una permutación aleatoria:

<!--en:12e94181-->
**Por qué la extracción mediante índices aleatorios tarda $8\text{--}10\times$ más:** Cada transacción de memoria recupera **sectores de 32 bytes** (se desaprovechan $28$ de los $32\text{ B}$ en cada lectura aleatoria de 4 bytes). Las direcciones aleatorias obligan a abrir repetidamente **filas de la DRAM, de varios kilobytes**, y provocan fallos frecuentes de caché en la traducción de direcciones.

<!--en:3253bb5b-->
::: {.slide title="Transferencias por bloques y tamaño n_1/2 para alcanzar la mitad del ancho de banda"}

<!--en:a9e4506f-->
[Modelo de transferencia de Hockney]{.kicker}

<!--en:4d6b3c77-->
- **Tamaño para alcanzar la mitad del ancho de banda ($n_{1/2} = \alpha\beta$):** Con este tamaño de bloque, el tiempo de transferencia $n/\beta$ iguala la latencia inicial $\alpha$ y el ancho de banda efectivo alcanza $\frac{1}{2}\beta$.

<!--en:4d490071-->
- **Barajado de datos en una unidad NVMe ($\alpha \approx 70\,\mu\text{s}$, $\beta = 14\text{ GB/s}$):** $n_{1/2} \approx \mathbf{1\text{ MB}}$. Las lecturas aleatorias de $4\text{ KB}$ desaprovechan $>99\%$ del ancho de banda de la unidad. Por eso, los conjuntos de datos deben almacenarse en bloques del orden de megabytes.

<!--en:2ca8ab27-->
::: {.slide title="El perímetro del dado como cuello de botella: la capacidad de cálculo crece con el área y la E/S con el perímetro"}

<!--en:88086dce-->
[Geometría del silicio]{.kicker}

<!--en:b226c581-->
- **Crecimiento con el área y con el perímetro:** Los transistores lógicos ocupan el interior del dado ($O(L^2)$), mientras que los contactos de E/S hacia el exterior se distribuyen a lo largo del *perímetro del dado* ($O(L)$).

<!--en:92b35be2-->
- **HBM sobre un interpositor de silicio:** Los dados de DRAM se apilan verticalmente junto a la GPU y se conectan a ella mediante miles de conductores de escala micrométrica en el interpositor. Así, una B200 alcanza $8\text{ TB/s}$ (frente a $\sim 0.5\text{ TB/s}$ con los canales DDR5 de una CPU).

<!--en:627a28cc-->
- **Encapsulados con varios dados:** Al unir dos dados del área máxima que permite la retícula ($\sim 858\text{ mm}^2$ cada uno), se duplica el perímetro disponible y caben ocho pilas de HBM.

<!--en:50e9371a-->
::: {.slide title="Evolución por generaciones: la capacidad de cálculo crece más rápido que el ancho de banda"}

<!--en:da7e4482-->
[Tendencias del hardware]{.kicker}

<!--en:afe26494-->
- **Crecimiento desigual (2017-2024):** A lo largo de la serie V100 $\to$ A100 $\to$ H100 $\to$ B200, la capacidad de cálculo $P$ de los Tensor Core en 16 bits se multiplicó por $18\times$ y el ancho de banda de la HBM $\beta$, por $8.9\times$.

<!--en:770f9622-->
- **El punto de transición se duplicó ($I^* = P/\beta$):** La intensidad aritmética necesaria para saturar las unidades de cómputo pasó de $139\text{ FLOP/B}$ (V100) a $281\text{--}295\text{ FLOP/B}$ (B200/H100).

<!--en:7ade6fe2-->
- **Consecuencia para el sistema:** Una operación con $I = 200\text{ FLOP/B}$ que en la V100 estaba limitada por cómputo queda **limitada por el ancho de banda** en la H100 y la B200.

<!--en:575c0de0-->
::: {.slide title="Costo energético de transferir bytes y de ejecutar operaciones aritméticas"}

<!--en:b01d7338-->
[Potencia y energía]{.kicker}

<!--en:1149fd5a-->
- **La memoria externa al chip es la que más potencia consume:** En un proceso CMOS de $45\text{ nm}$ (Horowitz, 2014), una multiplicación en `fp32` consume $3.7\text{ pJ}$. Leer $64\text{ bits}$ de la DRAM externa al chip consume $1.3\text{--}2.6\text{ nJ}$, aproximadamente la energía de **500 multiplicaciones en `fp32`**.

<!--en:12144c91-->
- **Leer la SRAM del chip consume $20\text{--}100\times$ menos energía** ($10\text{--}100\text{ pJ}$).

<!--en:344e9dd4-->
- **La potencia limita el ancho de banda:** Toda técnica que reduce el tráfico de memoria (fusión de operaciones, formatos de menos bits o procesamiento por bloques en el chip) ahorra vatios por la misma razón física por la que ahorra milisegundos.

<!--en:b2e6fbc2-->
::: {.slide title="Multiprocesadores de flujo y ocultación de la latencia"}

<!--en:58dec86e-->
[Modelo de ejecución de la GPU]{.kicker}

<!--en:afaf00b8-->
- **Cambio de warp sin costo adicional:** Cada uno de los $128$ SM ejecuta los hilos en **warps** de 32 hilos. En cada ciclo, si un warp queda a la espera de una carga de la DRAM que tarda $250\text{ ns}$, el SM pasa a otro warp residente.

<!--en:36818245-->
- **Ocupación mínima según la ley de Little:** Mantener $1.0\text{ TB/s}$ exige tener $\ge 250\text{ KB}$ en tránsito ($\sim 16$ warps activos por SM que solicitan cargas de 4 bytes). Las cuadrículas muy pequeñas no pueden ocultar la latencia de la DRAM.

<!--en:6096c028-->
::: {.slide title="Cálculo de los FLOP/s máximos a partir de los SM, la frecuencia de reloj y los Tensor Core"}

<!--en:f9421e0b-->
[Tensor Core]{.kicker}

<!--en:2697ce8b-->
- **Multiplicadores sistólicos por bloques:** Los Tensor Core multiplican bloques de matriz y acumulan en `fp32` con una sola instrucción. Así reparten entre los elementos del bloque el costo de leer la instrucción y acceder a los registros.

<!--en:3b6e2834-->
- **Throughput máximo teórico según la precisión:** Con `tf32` se alcanzan $82.6\text{ TFLOP/s}$ ($1\times$), con `bf16`/`fp16` el doble, $165.2\text{ TFLOP/s}$ ($2\times$), y con `fp8` el cuádruple, $330.4\text{ TFLOP/s}$ ($4\times$).

<!--en:cd2f677f-->
::: {.slide title="Formatos de punto flotante: intervalo del exponente y precisión"}

<!--en:024af3ca-->
[Formatos numéricos]{.kicker}

<!--en:c8e7c385-->
- **Por qué `bfloat16` sustituyó a `float16` en el entrenamiento:** `fp32`, `tf32` y `bf16` comparten un **exponente de 8 bits** (rango dinámico $\sim 10^{\pm 38}$), por lo que `bf16` no requiere escalado de la pérdida.

<!--en:48dc42ec-->
- **Doble ventaja en el modelo roofline:** Al pasar a un formato con la mitad de bits, se **reduce a la mitad el número de bytes transferidos** y se **duplica la capacidad de cálculo $P$ de los Tensor Core**. La excepción es `tf32`, cuyos valores se almacenan en la DRAM como `fp32` de 32 bits. Los formatos de 8 bits o menos requieren factores de escala. En `fp8` se aplican por tensor o por bloque. En `fp4` se aplica microescalado por bloques de 16-32 elementos.

<!--en:37ffb105-->
::: {.slide title="Especificaciones de las GPU para centros de datos y las GPU de consumo"}

<!--en:4c4e1fe3-->
[Comparación de aceleradores]{.kicker}

<!--en:233e6669-->
La comparación de dos GPU de gama alta para centros de datos con dos tarjetas de consumo muestra las concesiones de estas últimas en capacidad de memoria, ancho de banda e interconexión entre GPU:

<!--en:6fbf18ae-->
| Especificación | H100 SXM | B200 | RTX 4090 (equipo de pruebas) | RTX 5090 |

<!--en:698f600d-->
| **Capacidad de memoria ($C$)** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **Ancho de banda de memoria ($\beta$)** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **Capacidad de cálculo de los Tensor Core en `bfloat16` ($P$)** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **Capacidad de cálculo de los Tensor Core en `fp8` / `fp4`** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **Punto de transición ($I^*$, `bf16`)** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **Enlace entre GPU (por sentido)** | NVLink 4 ($450\text{ GB/s}$) | NVLink 5 ($900\text{ GB/s}$) | PCIe 4.0 ($\le 32\text{ GB/s}$) | PCIe 5.0 ($\le 64\text{ GB/s}$) |

<!--en:4b9de433-->
::: {.slide title="Transferencias del anfitrión al dispositivo: memoria paginable frente a memoria fijada"}

<!--en:59dc1eb4-->
[Vías de transferencia de datos del anfitrión]{.kicker}

<!--en:7fe7216f-->
Los motores de copia DMA de la GPU solo pueden transferir minilotes por PCIe en paralelo con el cómputo de los SM si el búfer de origen reside en la RAM del anfitrión y sus páginas permanecen fijas (**memoria fijada**):

<!--en:98d38aee-->
- **Por qué la memoria paginable es más lenta:** El sistema operativo puede trasladar las páginas de esta memoria al área de intercambio en cualquier momento. Por eso, antes de iniciar la transferencia DMA, el controlador debe usar la CPU para copiar los arrays de la memoria paginable a un búfer intermedio privado de memoria fijada.

<!--en:fdbf2ad1-->
- **Regla práctica:** Mantener los conjuntos de datos pequeños en la DRAM de la GPU. Si los datos llegan desde el anfitrión, reservar allí memoria fijada para los lotes (`pin_memory=True` / `'pinned_host'`) y copiarlos de forma asíncrona (`non_blocking=True`).

<!--en:017b8b3c-->
::: {.slide title="Enlaces entre GPU: redes NVLink frente a PCIe a través de la memoria del anfitrión"}

<!--en:6827c9e1-->
[Topología de un sistema con varias GPU]{.kicker}

<!--en:f0aa8e1a-->
- **Sin NVLink ni acceso directo entre pares (P2P) por PCIe:** Como muestra `nvidia-smi topo`, cada byte que se intercambia entre dos GPU de nuestra estación de trabajo llega por un enlace PCIe 4.0 $\times 16$ a la DRAM del anfitrión. Después recorre otro enlace hasta la GPU de destino. La tasa de transferencia de $\le 23\text{ GB/s}$ es casi **$40\times$ menor** que los $900\text{ GB/s}$ de NVLink 5.

<!--en:6c670de2-->
- **Efecto en nuestro GPT de 1000 millones de parámetros ($4\text{ GB}$ de gradientes en `fp32`):** Una transferencia de gradientes tarda $\ge 0.17\text{ s}$ por PCIe a través de la memoria del anfitrión, frente a $< 5\text{ ms}$ por NVLink 5.

<!--en:c434f3fb-->
::: {.slide title="Inferencia de los LLM en el modelo roofline: prefill frente a decodificación"}

<!--en:2881e5bb-->
[Análisis de cargas de trabajo]{.kicker}

<!--en:4cb24938-->
Para un modelo de lenguaje autorregresivo con $N$ parámetros almacenados en `bfloat16` ($2N$ bytes), la atención de solicitudes de inferencia presenta dos regímenes distintos en el modelo roofline:

<!--en:b668aa7a-->
- **Límite de la decodificación de una sola secuencia:** Para generar un token se leen los $2N$ bytes de los pesos y la caché KV. Con una intensidad aritmética de $I \approx 1 \ll I^*$, la velocidad de generación depende exclusivamente del ancho de banda de memoria $\beta$:
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **GPT de 1000 millones de parámetros en la RTX 4090 ($\beta \approx 0.9\text{ TB/s}$, $2N = 2\text{ GB}$):** Con contextos cortos, $\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$.

<!--en:21c5f513-->
::: {.slide title="Barrido de la memoria en 20 ms y decodificación por lotes"}

<!--en:ffecd950-->
[Capacidad y tiempo de barrido]{.kicker}

<!--en:353a2c75-->
- **Tiempo de barrido casi constante de $\sim 20\text{ ms}$ ($C/\beta$):** Leer una vez toda la DRAM de la GPU tarda $18\text{--}24\text{ ms}$ en las cuatro tarjetas (RTX 4090, RTX 5090, H100 y B200).

<!--en:ce62d29d-->
- **Límite para 1 secuencia con la memoria llena:** Cualquier modelo denso cuyos pesos llenen la memoria de la tarjeta decodifica una sola secuencia a una velocidad máxima de $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$.

<!--en:04c98d60-->
- **Decodificación por lotes ($B$ secuencias):** Cada lectura de un peso sirve para generar $B$ tokens ($I \approx B$). El throughput total crece linealmente hasta que $B \approx I^*$.

<!--en:9809da66-->
::: {.slide title="Repaso de conceptos: ancho de banda del hardware, formatos y decodificación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:394a8301-->
Calcular las siguientes estimaciones para la RTX 4090 (ancho de banda alcanzado $\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$, capacidad de cálculo en `bf16` de $P = 165\text{ TFLOP/s}$, capacidad en `fp8` de $330\text{ TFLOP/s}$ y punto de transición $I^* = 164\text{ FLOP/byte}$):

<!--en:d82f2004-->
1. Se pasa de `bfloat16` a `fp8` en dos casos: (a) un kernel que opera elemento a elemento con $I = 0.25\text{ FLOP/B}$ y (b) un producto de matrices grandes con $I = 1{,}000\text{ FLOP/B}$. ¿Qué aceleración se obtiene en cada caso? ¿Por qué en ninguno se alcanza una aceleración de $4\times$?

<!--en:d62d1ae2-->
2. En la RTX 4090 se ejecuta un modelo de 8000 millones de parámetros en `bfloat16` ($16\text{ GB}$ de pesos, sin contar la caché KV). ¿Cuántos tokens por segundo se pueden generar como máximo con **1 secuencia** ($B = 1$) y cuántos en total con **64 secuencias simultáneas** ($B = 64$)?

<!--en:557b98b6-->
**Respuestas:**

<!--en:034b037c-->
1. **(a) $2\times$ más rápido** (el ancho de banda limita el kernel y se transfiere la mitad de los bytes). **(b) $2\times$ más rápido** (el producto matricial está limitado por cómputo y se duplica la capacidad de cálculo $P$ de los Tensor Core, $165 \to 330\text{ TFLOP/s}$). Ninguno alcanza una aceleración de $4\times$ porque en cada caso solo uno de los dos techos determina el rendimiento.

<!--en:811a5b39-->
2. **1 secuencia ($B = 1$):** Leer $16\text{ GB}$ a $0.9\text{ TB/s}$ tarda $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**. **Lote de $B = 64$ secuencias:** El ancho de banda sigue siendo el límite ($I \approx 64 < 164$), por lo que cada paso sigue tardando $\sim 17.8\text{ ms}$ $\to$ **$64 \times 56 \approx 3{,}600\text{ tokens/s}$** en total.

<!--en:a5e27904-->
::: {.slide title="Resumen: leyes del hardware y magnitudes características"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d1a2ffc6-->
| Principio o métrica del hardware | Regla o fórmula | RTX 4090 / estación de trabajo | Consecuencia práctica para el sistema |

<!--en:e4f0c827-->
| **Ancho de banda por número de conductores** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ en DRAM frente a $23\text{ GB/s}$ en PCIe | Cada salto que aleja los datos del dado reduce el número de conductores y el ancho de banda en un factor de $\sim 10\text{--}40\times$ |

<!--en:f3d02f2e-->
| **Perímetro del dado y energía** | Capacidad de cómputo $\propto L^2$, capacidad de E/S $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | El punto de transición ($117\text{--}295\text{ FLOP/B}$) aumenta de una generación a otra |

<!--en:140ff3fb-->
| **Acceso a sectores y filas** | $t(n) = \alpha + n/\beta$, sectores de 32 B | La extracción mediante índices aleatorios tarda $\sim 10\times$ más | Usar lecturas de memoria coalescentes y barajar los datos en disco en bloques de $\ge 1\text{ MB}$ |

<!--en:4d57db85-->
| **Ley de Little (SM)** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$ ($128$ SM) | Los kernels deben tener suficientes warps disponibles para ocultar los $250\text{ ns}$ de latencia de la DRAM |

<!--en:ebf9d672-->
| **Reducción de la precisión** | $\textrm{Bytes} \div 2$, capacidad de cálculo de los Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | Acelera tanto los kernels limitados por el ancho de banda como los limitados por cómputo |

<!--en:33127d6d-->
| **Decodificación y tiempo de barrido de la memoria** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$ ($\sim 42\text{ tok/s}$ cuando los pesos llenan la memoria) | La decodificación de una sola secuencia está limitada por memoria. El procesamiento por lotes eleva la intensidad a $I \approx B$ |
