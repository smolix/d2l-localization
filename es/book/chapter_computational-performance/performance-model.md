<!--en:9a8660c5-->
# El modelo de rendimiento

<!--en:dfdf5910-->
En las redes que hemos entrenado hasta ahora, los productos de matrices concentran la mayor parte de las operaciones aritméticas. Hasta aquí dimos por supuesto que una GPU calcula esos productos casi al ritmo máximo del hardware. Ese supuesto falla a menudo. En la RTX 4090 que usamos para ejecutar los cuadernos de Jupyter de este libro, el producto de dos matrices de $8192 \times 8192$ en bf16 queda a pocos puntos porcentuales del máximo de 165 TFLOP/s. En cambio, un producto de matrices de $256 \times 256$ alcanza menos del dos por ciento de ese máximo. En ambos casos medimos correctamente el tiempo de la misma operación en el mismo chip. Un paso de entrenamiento consta de muchas operaciones, algunas pequeñas. Si la mayoría se ejecuta a una fracción del rendimiento máximo, una GPU más rápida o una segunda tarjeta apenas ayudan porque la espera ocupa la mayor parte del tiempo.

<!--en:9e3c7216-->
En una GPU, cada operación queda limitada por uno de tres factores. Puede limitarla la capacidad de las unidades aritméticas, el ancho de banda de memoria que las abastece o el costo fijo de enviar la operación desde Python en el sistema anfitrión (en inglés, host). Para distinguir entre los dos primeros basta con contar cuántas operaciones de punto flotante (en inglés, floating-point operations, FLOP) se ejecutan y cuántos bytes se transfieren. Si añadimos una constante medida, el tiempo $h$ que tarda el anfitrión en enviar una operación, también podemos predecir cuándo predomina el tercer factor. A lo largo del capítulo contaremos FLOP y bytes, predeciremos el tiempo, lo mediremos y explicaremos la diferencia.

<!--en:cf8ca2bf-->
En PyTorch también fijamos en `'high'` la precisión de la multiplicación de matrices en float32 para que los productos de matrices en fp32 usen los Tensor Core en modo tf32:

<!--en:b26d632e-->
En las GPU de NVIDIA, JAX ya usa por defecto los Tensor Core en modo tf32 para calcular los productos de matrices en fp32.

<!--en:621580d5-->
## La intensidad aritmética y el modelo roofline

<!--en:a07f3c91-->
Antes de medir el tiempo de ejecución, podemos predecir qué recurso limita una operación a partir de las formas de los tensores que intervienen en ella. En la :numref:`subsec_kv-cache-prefill-decode` esbozamos esta idea al explicar por qué el prefill procesa tokens mucho más rápido que la decodificación autorregresiva. Aquí la desarrollamos en detalle.

<!--en:88ee42f5-->
### Recuento de FLOP y bytes

<!--en:19d328b3-->
Cada operación con tensores exige dos cosas de la GPU. Por un lado, la GPU hace cálculos aritméticos, que se cuentan en *operaciones de punto flotante* (FLOP). Cada suma o multiplicación cuenta como una operación. Por otro lado, la GPU transfiere bytes entre su memoria principal y los procesadores integrados en el chip.

<!--en:789d5633-->
La GPU tiene un límite para el cálculo y otro para la transferencia de datos. La memoria principal de la RTX 4090 transfiere como máximo $\beta = 1.008 \times 10^{12}$ bytes/s (aproximadamente 1 TB/s). La capacidad de cálculo $P$ depende del formato numérico y de la unidad de cálculo. Los productos de matrices en bf16 alcanzan $P = 165 \times 10^{12}$ FLOP/s en los Tensor Core. Los productos de matrices en tf32 y la aritmética estándar en fp32 alcanzan la mitad de esa tasa (82.6 TFLOP/s) a la frecuencia de reloj máxima nominal de 2.52 GHz. La frecuencia real puede variar unos puntos porcentuales respecto a la nominal según la temperatura y la potencia que consuma la tarjeta. Por eso consideramos que se alcanza el techo de cómputo cuando el rendimiento medido queda dentro de un margen de aproximadamente el 5 % por encima o por debajo de $P$.

<!--en:1c5e19c2-->
Para saber qué límite se alcanza primero, tomamos el cociente entre el número de operaciones de punto flotante y el de bytes transferidos. Este cociente es la *intensidad aritmética*

<!--en:538f18c6-->
Consideremos el producto de matrices $\mathbf{X}\mathbf{W}$, con $\mathbf{X} \in \mathbb{R}^{B \times D}$ y $\mathbf{W} \in \mathbb{R}^{D \times F}$. Corresponde a aplicar una capa lineal a un lote (en inglés, batch) de $B$ filas. El producto requiere $2BDF$ FLOP (una multiplicación y una suma por cada término del producto interno). En el mejor de los casos, se leen $\mathbf{X}$ y $\mathbf{W}$ una sola vez y se escribe la salida una sola vez ($BD + DF + BF$ números en total). Con $b$ bytes por número, la intensidad es

<!--en:cd9c9bfe-->
La expresión intermedia muestra que la menor de las tres dimensiones $(B, D, F)$ determina la intensidad. Cuando el tamaño del lote $B$ es mucho menor que las dimensiones de la capa, la intensidad crece linealmente con $B$ porque cada peso que se lee de la memoria se reutiliza en las $B$ filas.

<!--en:227bf092-->
Consideremos un GPT de 1000 millones de parámetros con anchura $D = F = 2048$ en bf16 ($b = 2$). Un minilote de entrenamiento de 8 secuencias de 1024 tokens cada una tiene $B = 8192$ filas. La intensidad es $I \approx 910$ FLOP/byte según la :eqref:`eq_matmul_intensity` y está limitada por la anchura $D$. Durante la generación autorregresiva de una sola secuencia, $B = 1$ e $I \approx 1$ FLOP/byte. Así, la intensidad de una misma capa varía en casi tres órdenes de magnitud entre el entrenamiento y la decodificación. En el extremo inferior se sitúa una operación elemento a elemento como $y_i = x_i + 1$, que ejecuta 1 FLOP por cada $2b$ bytes transferidos ($I = 0.25$ FLOP/byte en bf16), sea cual sea el tamaño del tensor.

<!--en:acd2838d-->
### El modelo roofline

<!--en:d862bfcd-->
El *modelo roofline* usa la intensidad aritmética para establecer una cota superior del throughput :cite:`Williams.Waterman.Patterson.2009`. El throughput de una operación queda acotado tanto por el techo de cómputo $P$ como por la tasa de cálculo que puede sostener la memoria al suministrar los datos, $I\beta$:

<!--en:a392fb84-->
En un gráfico con ambos ejes logarítmicos, el techo de ancho de banda es un tramo inclinado y el techo de cómputo es horizontal. Ambos se encuentran en el *punto de transición* (en inglés, ridge point) $I^* = P/\beta$ (:numref:`fig_roofline`). Por debajo de $I^*$, la operación está *limitada por el ancho de banda* (en inglés, bandwidth-bound). La memoria no suministra datos al ritmo que requieren las unidades aritméticas, por lo que los cálculos adicionales con datos que ya están en el chip no cuestan tiempo. Por encima de $I^*$, la operación está *limitada por cómputo* (en inglés, compute-bound). Las unidades aritméticas están saturadas y transferir menos bytes no acelera la operación. En este capítulo, $\beta$ denota el ancho de banda de la memoria principal (DRAM). Si los operandos caben en los 72 MB de la caché L2 del chip, el throughput puede superar el techo de ancho de banda de la DRAM.

<!--en:71c501f1-->
![Modelo roofline de la RTX 4090. El throughput alcanzable es el menor de dos valores: el techo de cómputo $P$ y el producto de la intensidad aritmética por el ancho de banda de memoria $\beta$. Los puntos corresponden a los ejemplos del texto: $x + 1$ en bf16, una capa lineal de anchura 2048 aplicada a un token y la misma capa aplicada a un minilote de 8192 tokens. El punto de transición se sitúa cerca de 164 FLOP/byte.](../img/mdl-perf-roofline.svg)

<!--en:eab7f042-->
### El punto de transición

<!--en:e9c96704-->
En la RTX 4090, el punto de transición para los productos en bf16 con los Tensor Core es $I^* = 165.2 / 1.008 \approx 164$ FLOP/byte. Para los productos en tf32 ($P = 82.6$ TFLOP/s), es $I^* \approx 82$ FLOP/byte. En las GPU modernas para centros de datos, el punto de transición es aún más alto (aproximadamente de 280 a 300 FLOP/byte) porque los FLOP/s de los Tensor Core han aumentado más rápido que el ancho de banda de la memoria HBM. Solo los productos de matrices grandes superan estos umbrales. Las operaciones elemento a elemento, las normalizaciones y la decodificación de un solo token quedan muy por debajo del punto de transición.

<!--en:e0804497-->
En un producto de matrices cuadradas en bf16 ($B = D = F = n$), la intensidad es $I = n / 3$. Por tanto, el modelo roofline predice que todo producto con $n \gtrsim 500$ está limitado por cómputo. Para comprobar esa predicción necesitamos medir con precisión los tiempos de ejecución en la GPU.

<!--en:dda822cb-->
## Medición del tiempo de ejecución del código en la GPU

<!--en:20176669-->
Como el envío de operaciones a la GPU es asíncrono (véase la :numref:`subsec_async_dispatch`), Python pone los kernels en la cola y continúa de inmediato. Si consultamos el reloj antes y después de llamar a un kernel sin sincronizar, solo medimos cuánto tardó Python en poner el trabajo en la cola. Para medir el tiempo de ejecución en la GPU con precisión, primero calentamos el dispositivo. Luego sincronizamos antes de iniciar el cronómetro y antes de detenerlo, y calculamos la media de muchas repeticiones, como hace `d2l.Benchmark`.

<!--en:a16bb7f5-->
### Puntos de sincronización

<!--en:47308057-->
Python solo espera a la GPU cuando solicita un valor que reside en el dispositivo. Esto ocurre al convertir un tensor en un escalar de Python o en un array de NumPy, al imprimirlo o al evaluar una condición que depende de su valor (`if loss < 0.1:`). También ocurre al ejecutar una operación cuya forma de salida depende de los valores del tensor, como el enmascaramiento booleano `x[x > 0]`.

<!--en:92032801-->
Supongamos que el anfitrión tarda $h$ en enviar el trabajo de un paso y que la GPU tarda $t_\textrm{dev}$ en ejecutarlo. En un bucle sin sincronización, el envío de operaciones desde el anfitrión se solapa con la ejecución en el dispositivo. Si leemos un escalar en cada paso, el envío y la ejecución se suceden en serie y se añade una latencia de ida y vuelta $\sigma$ entre el dispositivo y el anfitrión:

<!--en:725cdca6-->
Comparamos dos bucles de 1000 pasos. En cada paso, ambos multiplican una matriz de $1024 \times 1024$ por sí misma y acumulan en la GPU la suma de los elementos del producto. Un bucle convierte el total acumulado en un `float` de Python en cada paso y el otro lo lee una sola vez al final.

<!--en:4a1949db-->
Sin lecturas en cada paso, el anfitrión tarda unos 40 µs en enviar las tres operaciones de un paso. La GPU tarda unos 26 µs en ejecutarlas en tf32, así que el envío desde el anfitrión marca el ritmo. Leer `float(s)` en cada paso obliga al anfitrión y al dispositivo a turnarse y multiplica el tiempo del bucle por aproximadamente 1.6.

<!--en:27de2bbf-->
Sin lecturas en cada paso, el tiempo de envío desde el anfitrión es de unos 0.1 ms por llamada a la función compilada con JIT. Leer `float(s)` en cada paso añade a cada iteración la latencia de ida y vuelta $\sigma$ entre el dispositivo y el anfitrión. Así, el bucle tarda más del triple.

<!--en:dcc891cf-->
Por tanto, conviene acumular las métricas en el dispositivo durante el bucle de entrenamiento y leerlas solo cuando corresponda registrarlas.

<!--en:e3edefcc-->
### Una herramienta auxiliar para medir el rendimiento

<!--en:78984368-->
A partir de aquí medimos el tiempo de las operaciones con `d2l.Benchmark`. Esta herramienta ejecuta llamadas de calentamiento para que el costo adicional de compilar y cargar los kernels quede fuera de la medición. Luego cronometra `repeats` llamadas entre dos barreras de dispositivo. Como primera comprobación, consideremos un producto de matrices de $4096 \times 4096$ en bf16. Su intensidad es $I \approx 1365$ FLOP/byte, muy por encima del punto de transición, por lo que el modelo roofline predice un tiempo de $2 \cdot 4096^3 / P \approx 0.83$ ms.

<!--en:2ac18b01-->
El tiempo medido queda dentro de un margen de aproximadamente el 10 % respecto de los 0.83 ms previstos.

<!--en:6423eb8e-->
## Tres regímenes

<!--en:b317d80d-->
El tiempo transcurrido al ejecutar un programa en la GPU se reparte entre los kernels limitados por cómputo, los kernels limitados por el ancho de banda y los intervalos de inactividad en los que el dispositivo espera al anfitrión :cite:`He.2022`. En cada uno de los tres experimentos aislamos un régimen distinto.

<!--en:8bfe044d-->
### El techo de ancho de banda y el techo de cómputo

<!--en:9a4cd0d8-->
Primero multiplicamos una matriz de activaciones de $B$ filas por una matriz de pesos de $d \times d$ en bf16, con $d = 16{,}384$ (512 MiB). Según la :eqref:`eq_matmul_intensity`, la intensidad del producto es aproximadamente $B$ y cruza el punto de transición cerca de $B = 164$. Por debajo de ese punto, cada llamada debe leer 512 MiB de pesos (unos 0.53 ms a 1.008 TB/s), sea cual sea el valor de $B$. Por encima, las $2Bd^2$ operaciones de punto flotante determinan el tiempo, que crece linealmente con $B$ (0.83 ms para $B = 256$ y 3.32 ms para $B = 1024$).

<!--en:a912d1a0-->
Con la misma matriz de pesos, el producto alcanza ambos techos. De $B = 1$ a $B = 128$, el tiempo se mantiene cerca de 0.6 ms pese al aumento del trabajo aritmético ($128\times$). A partir de $B = 256$, el tiempo crece linealmente con $B$ y el rendimiento se mantiene cerca del techo de cómputo. Durante la atención de solicitudes de inferencia, procesar 1024 tokens a la vez exige $1{,}024\times$ el trabajo aritmético y lleva menos de $6\times$ el tiempo que requiere procesar un solo token.

<!--en:8b8c8f75-->
### Operaciones elemento a elemento

<!--en:9f21b610-->
A continuación, nos mantenemos muy por debajo del punto de transición y variamos el cálculo que se aplica a cada elemento de un tensor de $8192 \times 8192$ en fp32 (256 MiB). Comparamos la suma, la multiplicación, el seno y la función sigmoide. Cada operación lee 256 MiB y escribe 256 MiB (512 MiB en total, lo que supone 0.53 ms a 1.008 TB/s).

<!--en:5e2a1a99-->
Las cuatro operaciones tardan unos 0.6 ms y alcanzan un ancho de banda de memoria efectivo de unos 0.9 TB/s. Como el tráfico de memoria determina el tiempo de ejecución, las operaciones trascendentes (`sin`, `sigmoid`) no tardan más que `x + 1`.

<!--en:50f8c537-->
En la ejecución inmediata (en inglés, eager execution), el tráfico de memoria de las operaciones elemento a elemento se acumula al encadenarlas. La siguiente aproximación de GELU mediante la tangente hiperbólica (`gelu_ish`) encadena 8 operaciones elemento a elemento. Cada una de las seis operaciones unarias lee un tensor y escribe otro (12 transferencias de tensores). Cada una de las dos operaciones binarias (`x + 0.04 * x**3` y la multiplicación final por `0.5 * x`) lee dos tensores y escribe uno (6 transferencias). En total se transfieren 18 tensores de 256 MiB, lo que equivale a $9\times$ la cantidad de bytes que se transfieren en una sola suma.

<!--en:a6250733-->
Como preveíamos, la cadena sin fusionar tarda entre $8\times$ y $9\times$ lo que tarda `x + 1`. La *fusión de kernels* (véase la :numref:`sec_compilation`) combina las operaciones de la cadena en un solo kernel que lee `x` una vez y escribe la salida una vez.

<!--en:ebaa1b9d-->
### Productos de matrices de distintos tamaños

<!--en:656764b8-->
¿Alcanza el producto de dos matrices cuadradas en bf16 el techo de cómputo en cuanto la intensidad $I = n / 3$ rebasa el punto de transición de 164 FLOP/byte, cerca de $n = 500$? Hagamos un barrido de tamaños con $n$ de 256 a 8192.

<!--en:79ab6795-->
Representamos los TFLOP/s alcanzados en función de la intensidad aritmética $n / 3$ e incluimos en la gráfica la cota del modelo roofline de la :eqref:`eq_roofline`.

<!--en:04a31947-->
Al mostrar la latencia exacta por llamada `t` (en microsegundos) y el throughput `tf` para cada tamaño de matriz `n`, se ve que el tiempo por llamada se mantiene en un mínimo constante para valores pequeños de $n$:

<!--en:93d5fcbf-->
Para $n = 4096$ y $8192$, el producto alcanza el techo de cómputo de 165 TFLOP/s dentro del margen del 5 % de variación de la frecuencia de reloj. Sin embargo, para tamaños pequeños, los puntos quedan muy por debajo de la cota del modelo roofline y ascienden con pendiente 3 en la gráfica con ambos ejes logarítmicos. Esa pendiente indica que el tiempo por llamada se mantiene constante mientras el trabajo crece en proporción a $n^3$. De $n = 256$ a $1024$, el trabajo pasa a ser $64\times$ el inicial, pero el tiempo por llamada varía por un factor inferior a $2\times$.

<!--en:0e0869a9-->
Para averiguar si ese tiempo constante corresponde al anfitrión o al dispositivo, cronometramos un producto de matrices de $256 \times 256$ y la operación `x + 1` sobre un tensor de la misma forma. Con la función auxiliar `d2l.kernel_times` (que implementaremos más adelante en la :numref:`subsec_perf-profiler`), medimos el tiempo de actividad de la GPU por llamada.

<!--en:21a340a2-->
En ambos casos, la GPU solo trabaja unos microsegundos. El resto corresponde al tiempo de envío desde el anfitrión $h$ (Python, el framework y el controlador). En una multiplicación de matrices de $256 \times 256$, la parte que más tiempo consume es la línea de Python que solicita la operación. Cuando ponemos las llamadas en cola una tras otra, el trabajo del anfitrión se solapa con el del dispositivo y cada llamada tarda $\max(h, 2n^3/P)$. Para valores pequeños de $n$, el dispositivo termina antes de que el anfitrión envíe la siguiente operación. El programa entra así en el régimen *limitado por el costo adicional de envío* (en inglés, overhead-bound). El umbral entre envío y cómputo se sitúa en el tamaño de matriz $n \approx (hP/2)^{1/3}$.

<!--en:6286e9f8-->
Con $h \approx 13$ µs, el umbral se sitúa cerca de $n = 1{,}000$.

<!--en:df6dc6e8-->
Enviar una sola operación tarda $h \approx 50\text{--}100$ µs. Si se compila todo el paso de entrenamiento con JIT, se incurre en ese costo una sola vez por paso. El umbral se sitúa, por tanto, cerca de $n = 1{,}600\text{--}2{,}000$.

<!--en:0d6e17db-->
Al combinar las tres cotas inferiores del tiempo de ejecución, obtenemos la cota fundamental para una sola operación enviada al dispositivo:

<!--en:91a6772b-->
Con $h = 10$ µs, cualquier operación que efectúe menos de $hP \approx 1.6 \times 10^9$ operaciones de punto flotante y transfiera menos de $h\beta \approx 10$ MB tarda solo lo que dura el envío desde el anfitrión. Además, el umbral $n \approx (hP/2)^{1/3}$ aumenta con $P$. Por eso, las GPU más rápidas necesitan operaciones más grandes para evitar que el costo adicional de envío limite el rendimiento.

<!--en:bd6f952d-->
### Diagnóstico y soluciones

<!--en:f92155c2-->
En un paso de entrenamiento completo se combinan los tres regímenes. El que ocupa más tiempo determina el régimen del paso (véase la :numref:`fig_regimes`). La :numref:`tab_perf_regimes` resume el síntoma característico de cada régimen y las soluciones habituales.

<!--en:147facc7-->
![Esquema de los tres regímenes. La solución adecuada depende de cómo se reparte el tiempo de un paso entre los kernels limitados por cómputo, los kernels limitados por el ancho de banda y los intervalos de inactividad. Cada barra indica una solución habitual.](../img/mdl-perf-regimes.svg)

<!--en:1ae3d8f8-->
:Síntomas y soluciones habituales de los tres regímenes.

<!--en:e3bb30ac-->
| régimen | síntoma | solución habitual |

<!--en:f7a75e80-->
| limitado por cómputo | dispositivo ocupado, intensidad por encima del punto de transición y tiempo creciente con el número de operaciones de punto flotante | menos operaciones aritméticas, un formato con el que los Tensor Core calculen más rápido o más dispositivos |

<!--en:eba49ef1-->
| limitado por el ancho de banda | dispositivo ocupado, intensidad por debajo del punto de transición y tiempo creciente con el número de bytes transferidos | un lote mayor para aumentar la intensidad de los productos, un formato de menos bits, fusión, recálculo en lugar de almacenamiento o algoritmos que reutilicen los datos en el chip |

<!--en:b7d24a65-->
| limitado por el costo adicional de envío | dispositivo inactivo entre kernels y tiempo por llamada independiente del tamaño | un lote mayor para reducir el número de llamadas por ejemplo o captura del programa completo para volver a ejecutarlo sin Python |

<!--en:fd55bd6d-->
## Análisis del rendimiento de un paso de entrenamiento

<!--en:f0375286-->
Un *perfilador* (en inglés, profiler) registra la duración de cada kernel de la GPU. Así podemos comparar el tiempo de actividad del dispositivo con el tiempo transcurrido y desglosar el tiempo de actividad por tipo de kernel. Antes de medirlo, predigamos cuánto tarda un paso de SGD en un MLP ($4096 \to 4096 \to 4096 \to 10$) con un minilote de 1024 ejemplos en fp32 y productos de matrices en tf32 ($P = 82.6$ TFLOP/s).

<!--en:c6a296af-->
### Predicción del tiempo por paso

<!--en:38133422-->
Cada una de las dos capas de $4096 \times 4096$ ejecuta $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ operaciones de punto flotante por producto en la pasada hacia adelante. En un paso de entrenamiento calculamos cinco productos de ese tamaño (dos en la pasada hacia adelante, dos para los gradientes respecto a los pesos y uno para el gradiente respecto a la entrada de la segunda capa oculta). La intensidad es $I \approx 340$ FLOP/byte, por encima del punto de transición de 82 FLOP/byte en tf32. Por tanto, cada producto tarda $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms. Para actualizar cada uno de los 33.6 millones de pesos en fp32, SGD lee el peso y su gradiente y escribe el nuevo peso. En total transfiere $12 \times 33.6 \times 10^6 \approx 0.40$ GB, lo que tarda unos 0.40 ms a 1 TB/s. Si omitimos la pequeña capa final y las activaciones ReLU, el paso debería tardar

<!--en:4aa48a5d-->
`kernel_times` ejecuta una función `steps` veces con el perfilador del framework. Para cada kernel que se lanza, devuelve el tiempo medio que este ocupa en el dispositivo por llamada a la función, en milisegundos.

<!--en:670d6498-->
El perfilador del framework también puede exportar una traza de ejecución que se puede visualizar como una línea de tiempo en <https://ui.perfetto.dev>.

<!--en:33c9ecc7-->
`prof.export_chrome_trace` escribe la traza de ejecución del perfil obtenido en `kernel_times`.

<!--en:ba509a88-->
`jax.profiler.trace` escribe la traza de ejecución en su directorio de trazas.

<!--en:161ec600-->
### Interpretación del perfil de rendimiento

<!--en:35a8955c-->
`show_profile` compara el tiempo de actividad del dispositivo con el tiempo transcurrido durante el paso. Calcula qué proporción del tiempo de actividad corresponde a los kernels de multiplicación de matrices y enumera los kernels que más tiempo consumen.

<!--en:8c644e58-->
Aplicamos ahora `show_profile` a los tiempos de los kernels de un paso de entrenamiento del MLP de tres capas (`kernel_times(step)`). Comparamos el tiempo de actividad del dispositivo con el tiempo transcurrido que medimos para el paso (`1000 * wall`):

<!--en:46de3966-->
El tiempo medido queda dentro de un margen de aproximadamente el 10 % respecto a los 2.5 ms previstos. La GPU está ocupada durante casi todo el paso. Los productos de matrices (kernels *gemm*) consumen más de tres cuartas partes del tiempo de actividad del dispositivo.

<!--en:24b833bb-->
Las tres líneas de `gemm` agrupan los cinco productos matriciales de mayor tamaño. La línea de `multi_tensor_apply_kernel` corresponde a la actualización de SGD por lotes de tensores, que tarda los 0.4 ms previstos.

<!--en:39fb1ca7-->
Cuando la actualización del optimizador se ejecuta sin fusión, tarda un tiempo fijo, independiente del tamaño del lote. Con un lote de 128 ejemplos, el ancho de banda pasa a limitar los cinco productos y cada uno tarda unos 0.07 ms. La actualización de 0.4 ms tarda entonces más que los cinco productos juntos.

<!--en:844ba5af-->
XLA fusiona la actualización de SGD directamente con los productos que calculan los gradientes respecto a los pesos (`gemm_fusion_dot`). Antes de escribir cada peso actualizado, resta el gradiente escalado. Así se evita escribir el gradiente en memoria y volver a leerlo por separado.

<!--en:30ac03ff-->
## Resumen

<!--en:61a21e71-->
La cota inferior del tiempo de ejecución de una operación en la GPU se expresa como $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$. En esta expresión, $h$ es el tiempo adicional de envío de operaciones desde el sistema anfitrión, $P$ es la capacidad de cálculo y $\beta$ es el ancho de banda de memoria. La intensidad aritmética $I = \textrm{FLOPs}/\textrm{bytes}$ permite comparar los dos últimos términos de la cota. Por debajo del punto de transición $I^* = P/\beta$ (unos 164 FLOP/byte en bf16 en la RTX 4090), la operación está limitada por el ancho de banda. Por encima de ese punto, está limitada por cómputo. En una capa lineal, la intensidad aumenta con el tamaño del lote, desde aproximadamente 1 FLOP/byte al decodificar un solo token hasta cientos de FLOP/byte durante el entrenamiento. Para medir los tiempos con precisión, hay que sincronizar el dispositivo fuera de los bucles y ejecutar iteraciones de calentamiento (`d2l.Benchmark`). Con `d2l.kernel_times` y `d2l.show_profile` podemos comprobar las predicciones teóricas kernel por kernel.

<!--en:2294243a-->
## Ejercicios

<!--en:681f09d4-->
1. **La dimensión más pequeña.** La expresión exacta de la intensidad del producto $\mathbf{X}\mathbf{W}$ en la :eqref:`eq_matmul_intensity`, antes de aplicar la aproximación $B \ll D, F$, es válida para todas las formas de las matrices. Sea $m = \min(B, D, F)$.
    1. Demuestre que la intensidad está entre $2m/(3b)$ y $2m/b$. Considere una GPU con un punto de transición de 164 FLOP/byte en bf16. Deduzca que, según el modelo roofline, el ancho de banda limita todo producto de matrices en bf16 con alguna dimensión menor que 164.
    1. Aplique la cota a tres productos en bf16. El primero corresponde a la capa final del MLP de la :numref:`subsec_perf-profiler` ($4096 \to 10$ con un lote de 4096 ejemplos). El segundo calcula las puntuaciones de atención $\mathbf{Q}\mathbf{K}^\top$ de una cabeza con $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$. El tercero corresponde a una convolución de $1 \times 1$ (:numref:`subsec_1x1`) con 64 canales de entrada y 64 de salida sobre un lote de 128 imágenes de $32 \times 32$ píxeles. ¿Qué dimensiones tendrían que aumentar en cada caso para alcanzar el punto de transición?
    1. Una capa de atención multicabeza calcula las puntuaciones de todas sus cabezas en un solo kernel mediante procesamiento por lotes. ¿Cambia la intensidad aritmética del cálculo de las puntuaciones al agrupar las cabezas en un lote?

<!--en:68357fd0-->
2. [code] **El tamaño del lote y el punto de transición.** Considere el producto $\mathbf{X}\mathbf{W}$ con $\mathbf{X} \in \mathbb{R}^{B \times 8192}$ y $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ en bf16.
    1. A partir de la expresión exacta de la :eqref:`eq_matmul_intensity`, calcule el tamaño del lote con el que el producto alcanza el punto de transición de su GPU. Compárelo con el que predice la aproximación para valores pequeños de $B$.
    1. A partir de la :eqref:`eq_perf-time`, prediga cuánto tarda el producto al decodificar $B = 1$ y $B = 64$ secuencias en paralelo. Mida ambos tiempos con `d2l.Benchmark` y determine hasta qué tamaño del lote se pueden atender más secuencias con un costo adicional casi nulo por paso.

<!--en:08624ba7-->
3. [code] **Barreras ocultas.** Cada una de las siguientes líneas se ejecuta una vez por paso de un bucle de entrenamiento. Las variables `x` y `g` son tensores en la GPU y `c` es un número de punto flotante de Python. Las líneas son `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`, `if g.norm() > c: g *= c / g.norm()` y `x * torch.tensor(0.5, device=x.device)`.
    1. Determine qué líneas obligan al anfitrión a esperar al dispositivo y justifique su respuesta para cada línea.
    1. Reescriba cada línea que fuerce una sincronización para que calcule el mismo resultado sin una barrera en el anfitrión.
    1. Compruebe sus respuestas con `torch.cuda.set_sync_debug_mode('warn')`.

<!--en:229fb9ef-->
3. [code] **Barreras ocultas.** Cada una de las siguientes líneas se ejecuta una vez por paso de un bucle de entrenamiento. Las variables `x` y `g` son arrays en la GPU y `c` es un número de punto flotante de Python. Las líneas son `x[x > 0].sum()`, `print(x.shape)`, `jnp.argmax(x)`, `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)` y `x * jnp.asarray(0.5)`.
    1. Determine qué líneas obligan al anfitrión a esperar al dispositivo y justifique su respuesta para cada línea.
    1. Reescriba cada línea que fuerce una sincronización para que calcule el mismo resultado sin una barrera en el anfitrión.
    1. Compruebe sus respuestas dentro del bloque `with jax.transfer_guard_device_to_host('disallow'):`.

<!--en:a344c0b2-->
4. **Diagnóstico a partir de los tiempos medidos.** Suponga que `d2l.Benchmark` arroja los siguientes tiempos por llamada para cuatro operaciones en bf16 en la RTX 4090 ($P = 165$ TFLOP/s, $\beta = 1.008$ TB/s). La operación A multiplica dos matrices de $8192 \times 8192$ en 7.4 ms. La operación B aplica la función softmax a cada fila de una matriz de $8192 \times 8192$ en 0.30 ms (unas 5 operaciones de punto flotante, una lectura y una escritura por elemento). La operación C multiplica dos matrices de $256 \times 256$ en 10 µs. La operación D multiplica dos matrices de $1536 \times 1536$ en 0.10 ms.
    1. Para cada operación, calcule la intensidad aritmética y las fracciones de $P$ y de $\beta$ que alcanza. Clasifique cada operación según su intensidad respecto al punto de transición y según el techo al que se acerca. ¿En qué casos difieren las dos clasificaciones?
    1. Para cada operación que quede lejos de ambos techos, distinga dos posibles causas. Una es la latencia de envío desde el anfitrión $h$. La otra es que los bloques de matriz y sus correspondientes bloques de hilos sean demasiado pocos para ocupar todos los multiprocesadores de flujo. Indique qué mostraría la línea de tiempo del perfilador en cada caso.

<!--en:cfefce55-->
5. [code] **Un modelo de pipeline para el envío de operaciones.** ● Modele una llamada a la GPU mediante tres tiempos. El anfitrión tarda $h$ en poner la llamada en cola, el dispositivo tarda $t_\textrm{dev}$ en ejecutarla y la barrera final tiene una latencia $\sigma$.
    1. Demuestre que, al poner en cola $R$ llamadas una tras otra y aplicar una sola barrera al final, el tiempo total es $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$. ¿Qué tiempo indica `d2l.Benchmark` cuando $t_\textrm{dev} < h$?
    1. Para los bucles de la :numref:`subsec_perf-measuring`, deduzca el cociente entre el tiempo del bucle con una lectura en cada paso y el del bucle con una sola lectura en función de $h$, $t_\textrm{dev}$ y $\sigma$.
    1. Ejecute ambos bucles con matrices cuadradas de $256, 512, 1024, 2048, 4096$ elementos por lado. Estime $h$, $\sigma$ y $t_\textrm{dev}$. Determine por encima de qué tiempo de ejecución por paso en el dispositivo la lectura de un escalar en cada paso aumenta el tiempo del bucle en menos de un 10 %.

<!--en:be94d524-->
6. [code] **Bloques de matriz y tandas.** ● Una GPU consta de $n_\textrm{SM}$ multiprocesadores de flujo ($n_\textrm{SM} = 128$ en la RTX 4090). Suponga que un kernel de producto de matrices divide la matriz de salida de $n \times n$ en bloques de $128 \times 128$. Cada SM calcula un bloque a la vez a un ritmo de $P / n_\textrm{SM}$. Los bloques se procesan en tandas de hasta $n_\textrm{SM}$ bloques cada una.
    1. Deduzca la fracción del throughput máximo que permite alcanzar este modelo en función de $n$ y $n_\textrm{SM}$. Compárela con las mediciones del barrido de tamaños de la :numref:`subsec_perf-sweep`.
    1. Prediga y mida la fracción del throughput máximo para $n = 2048, 2176, 2304,
       2432, 2560$ (múltiplos consecutivos de 128). Explique en qué casos se apartan las mediciones de lo que predice este modelo sencillo de ejecución por tandas.
    1. Describa dos formas en que un kernel puede dividir un producto con $n = 512$ en más unidades de trabajo para que participen todos los SM. Indique el costo adicional de cada una.

<!--en:30a6603f-->
[Discusiones](https://d2l.discourse.group/t/36787)

<!--en:55c4c1bd-->
El modelo roofline y los regímenes limitados por cómputo, por ancho de banda o por el costo adicional de envío<br>**intensidad aritmética · cota del modelo roofline · punto de transición · medición del tiempo en ejecución asíncrona · análisis del rendimiento de los kernels**

<!--en:a0f57dd4-->
::: {.slide title="¿Por qué los productos de matrices alcanzan el 2 % o el 100 % del rendimiento máximo?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:45eea63b-->
- **Producto de matrices cuadradas grandes ($8192 \times 8192$):** Sostiene casi el $100\%$ del máximo de la RTX 4090, que es de $165.2\text{ TFLOP/s}$ en `bfloat16`.

<!--en:d376f65f-->
- **Producto de matrices cuadradas pequeñas ($256 \times 256$):** Alcanza **menos del $2\%$ del rendimiento máximo**. Para la misma operación, la utilización es más de $50\times$ menor.

<!--en:43afe09e-->
- **Por qué importa:** Para saber si una GPU más rápida o una segunda tarjeta ayudará, hay que determinar qué limita el paso de entrenamiento: **la capacidad de cálculo ($P$)**, **el ancho de banda de memoria ($\beta$)** o **el tiempo de envío desde el anfitrión ($h$)**.

<!--en:1a7692d0-->
::: {.slide title="Recuento de FLOP y bytes para calcular la intensidad aritmética"}

<!--en:de2b3858-->
[Intensidad aritmética]{.kicker}

<!--en:38e385eb-->
- **Diferencia entre memoria y cómputo:** Al ritmo que marca el ancho de banda de la DRAM, se transfiere $1\text{ B}$ cada $1/\beta \approx 1\text{ ps}$. En ese picosegundo, los Tensor Core pueden ejecutar $P/\beta \approx 164\text{ FLOPs}$.

<!--en:0e1eaa35-->
- **Benchmark elemento a elemento ($y_i = x_i + 1$):** Por cada elemento se ejecuta $1\text{ FLOP}$, se leen $2\text{ B}$ y se escriben $2\text{ B}$ en `bf16`. La intensidad es $I = 0.25\text{ FLOP/B}$ para cualquier tamaño.

<!--en:20fbc4d8-->
::: {.slide title="Intensidad aritmética de la multiplicación de matrices en una capa lineal"}

<!--en:d03bbf68-->
[Multiplicación de matrices]{.kicker}

<!--en:55680adb-->
- **La menor dimensión impone el límite:** La reutilización de datos depende del menor de estos tres valores: el número de tokens del lote $B$, la anchura de entrada $D$ y la anchura de salida $F$.

<!--en:3e19d291-->
- **Reutilización de pesos en el lote:** Cuando $B \ll D, F$, la lectura de $\mathbf{W}$ ($bDF$ bytes) domina el tráfico de la DRAM. Cada peso se reutiliza en las $B$ filas del lote.

<!--en:25f52557-->
::: {.slide title="La intensidad de una capa de GPT varía en un factor de 1000"}

<!--en:6644cf3b-->
[Entrenamiento frente a decodificación]{.kicker}

<!--en:21d67f0d-->
- **Decodificación de un solo token ($B = 1$):** Se leen $8.4\text{ MB}$ de pesos para usarlos una sola vez ($I \approx 1.0\text{ FLOP/B}$, régimen fuertemente limitado por el ancho de banda).

<!--en:288741ad-->
- **Decodificación por lotes ($B = 64$):** Los pesos se reutilizan en $64$ secuencias concurrentes ($I \approx 60\text{ FLOP/B}$). El throughput aumenta por un factor de $\sim 60\times$ con el mismo tiempo por paso.

<!--en:607f77ec-->
- **Entrenamiento ($B = 8{,}192$):** La anchura de la capa $D = 2048$ pasa a ser la dimensión limitante ($I \approx 910 \gg I^* = 164$) y los Tensor Core se saturan.

<!--en:55d8f406-->
::: {.slide title="La cota del modelo roofline y el punto de transición"}

<!--en:eacee862-->
[Modelo roofline]{.kicker}

<!--en:119ec426-->
- Para una operación de intensidad aritmética $I$, el throughput queda acotado por el ritmo de cálculo que puede sostener la memoria al suministrar operandos ($I\beta$) y por el ritmo de las unidades aritméticas ($P$):
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$

<!--en:8bb7fee2-->
- **Por debajo del punto de transición ($I < I^*$):** El kernel está **limitado por el ancho de banda**. Las unidades aritméticas esperan a la DRAM. Por eso, fusionar cálculos adicionales que usan los datos ya cargados en los registros apenas cuesta tiempo.

<!--en:f3d74edc-->
- **Por encima del punto de transición ($I > I^*$):** El kernel está **limitado por cómputo**. Las unidades aritméticas están saturadas. Solo se gana tiempo con formatos que permitan calcular más rápido o con menos operaciones de punto flotante.

<!--en:a5c4d808-->
::: {.slide title="Punto de transición de la RTX 4090: 164 FLOP/byte en bf16"}

<!--en:f6875d79-->
[Umbrales del hardware]{.kicker}

<!--en:60d2d297-->
El **punto de transición** $I^* = P/\beta$ es la intensidad aritmética mínima necesaria para alcanzar el techo de cómputo:

<!--en:dd156e83-->
- **Los aceleradores para centros de datos tienen puntos de transición aún más altos:** En una H100 ($P = 989\text{ TFLOP/s}$, $\beta = 3.35\text{ TB/s}$), $I^* \approx 295\text{ FLOP/byte}$ porque los FLOP/s de los Tensor Core han aumentado más rápido que el ancho de banda de la memoria HBM.

<!--en:7e57fa08-->
- **Multiplicación de matrices cuadradas ($B = D = F = n$ en `bf16`):** Dado que $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$, el modelo roofline predice que estos productos pasan a estar limitados por cómputo cuando $n \gtrsim 3 I^* \approx 500$.

<!--en:5ff51373-->
- **Efecto de la caché:** Aquí $\beta$ es el ancho de banda de la DRAM externa al chip. Si los operandos caben en los $72\text{ MB}$ de caché L2 del chip y permanecen allí, el throughput puede superar el techo de ancho de banda de la DRAM.

<!--en:bb9e2b45-->
::: {.slide title="Envío asíncrono y errores al medir el tiempo de ejecución en la GPU"}

<!--en:1dd824ef-->
[Medición precisa del rendimiento]{.kicker}

<!--en:d1b9b025-->
- **Ejecución asíncrona:** Python coloca los descriptores de los kernels en la cola del controlador de la GPU y pasa de inmediato a la siguiente instrucción mientras la GPU ejecuta el trabajo en cola.

<!--en:3352965d-->
- **Por qué falla el cronometraje sin sincronización:** Si se usa `time.perf_counter()` antes y después de llamar a un kernel sin sincronizar, solo se mide el tiempo $h$ que tarda la CPU en poner el trabajo en cola ($\sim 10\,\mu\text{s}$). El tiempo de ejecución en la GPU $t_{\textrm{dev}}$ queda sin medir.

<!--en:fd25c35b-->
::: {.slide title="Las barreras ocultas entre el anfitrión y el dispositivo serializan la ejecución"}

<!--en:c3c23369-->
[Riesgos de la sincronización]{.kicker}

<!--en:bbf5afdb-->
Cuando Python solicita un valor de un tensor que reside en la GPU, el anfitrión se bloquea hasta que terminan todos los kernels en cola. Esto añade una latencia de transferencia $\sigma$ del dispositivo al anfitrión e impide que el envío de operaciones se solape con la ejecución en la GPU:

<!--en:d1756fd0-->
**Barreras ocultas en los bucles de entrenamiento:** Algunos ejemplos son `float(loss)`, `loss.item()`, `print(x)`, las bifurcaciones que decide el anfitrión (`if loss < 0.1:`) y las operaciones cuya forma de salida depende de los datos (`x[x > 0]`). Acumular siempre las métricas en la GPU y sincronizar solo cuando corresponda registrarlas.

<!--en:5e830498-->
::: {.slide title="Medición precisa del rendimiento con calentamiento y barreras"}

<!--en:40595b68-->
[Buenas prácticas de medición]{.kicker}

<!--en:25919570-->
- `d2l.Benchmark` ejecuta primero **iteraciones de calentamiento** para que el costo de la compilación JIT, la creación del identificador de contexto de cuBLAS y la carga de los kernels quede fuera de la medición.

<!--en:9ce867ea-->
- Después, al cronometrar `repeats` llamadas, coloca **barreras de dispositivo** explícitas antes de iniciar el cronómetro y antes de detenerlo.

<!--en:7019f73f-->
- **Verificación (multiplicación de matrices de $4096 \times 4096$ en `bf16`):** La intensidad es $I = 4096/3 \approx 1365 \gg 164$, por lo que el modelo roofline predice un tiempo de $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$. El tiempo medido queda dentro de un margen de $\sim 10\%$ respecto de la predicción.

<!--en:a49884c2-->
::: {.slide title="Punto de transición entre los dos techos al variar el número de filas de activaciones con una misma matriz de pesos"}

<!--en:d1125891-->
[Techo de ancho de banda frente a techo de cómputo]{.kicker}

<!--en:3ce085b6-->
Al multiplicar $B$ filas de activaciones por una matriz de pesos de $16384 \times 16384$ en `bfloat16` ($512\text{ MiB}$), se obtiene una intensidad aritmética $I \approx B$. Esta cruza el punto de transición $I^* = 164$ entre $B = 128$ y $B = 256$:

<!--en:622ad622-->
De $B = 1$ a $B = 128$, el tiempo de ejecución se mantiene cerca de $0.6\text{ ms}$ (lo que tarda la lectura de $512\text{ MiB}$ a $\sim 0.9\text{ TB/s}$), pese al aumento del trabajo aritmético ($128\times$). Por encima de $B = 256$, el tiempo crece linealmente con $B$ y el throughput se mantiene en el techo de cómputo.

<!--en:8ace8f34-->
::: {.slide title="Los kernels elemento a elemento alcanzan el techo de ancho de banda"}

<!--en:1210151a-->
[Régimen limitado por el ancho de banda]{.kicker}

<!--en:a878f070-->
En una matriz de $8192 \times 8192$ en `float32` ($256\text{ MiB}$), cada operación unaria (`x + 1`, `x * 1.5`, `sin(x)`, `sigmoid(x)`) lee $256\text{ MiB}$ y escribe $256\text{ MiB}$ ($512\text{ MiB}$ en total, o $0.53\text{ ms}$ a $1.008\text{ TB/s}$):

<!--en:3011fd20-->
- **El cálculo adicional no aumenta el tiempo si se alcanza el techo de ancho de banda:** Como $I \le 1 \ll 82\text{ FLOP/byte}$, las operaciones trascendentes (`sin`, `sigmoid`) tardan lo mismo que una suma simple, $\sim 0.6\text{ ms}$ ($\sim 0.9\text{ TB/s}$).

<!--en:752373a8-->
::: {.slide title="Las cadenas de operaciones elemento a elemento multiplican el tráfico de memoria en ejecución inmediata"}

<!--en:fbe7a6e9-->
[Cadenas sin fusionar]{.kicker}

<!--en:eaeac70e-->
En ejecución inmediata, cada una de las 8 operaciones de `gelu_ish`, la aproximación a GELU, lanza un kernel distinto que lee sus entradas de la DRAM y escribe allí su salida:

<!--en:c512ce43-->
Seis operaciones unarias transfieren $6 \times 2 = 12$ tensores y dos binarias transfieren $2 \times 3 = 6$ tensores ($18$ transferencias de arrays frente a $2$ para `x + 1`). Por eso, la cadena en ejecución inmediata **tarda $8\text{--}9\times$ lo que tarda la suma** hasta que un compilador la fusiona en un solo kernel (§{sec_compilation}).

<!--en:e07742ae-->
::: {.slide title="Los productos de matrices pequeñas quedan muy por debajo de la cota del modelo roofline"}

<!--en:a570da7c-->
[Barrido de tamaños]{.kicker}

<!--en:0ca3d57e-->
- Al variar el tamaño de las matrices cuadradas en `bfloat16` desde $n = 256$ hasta $8192$, se comprueba si los productos saturan las unidades de cómputo a partir del umbral teórico $n \approx 500$ ($I = n/3 = 164$).

<!--en:da8ed78c-->
- Para $n = 4096$ y $8192$, el throughput medido se acerca al techo de $165\text{ TFLOP/s}$.

<!--en:15b862de-->
- Sin embargo, para valores pequeños de $n$, el throughput queda muy por debajo de la cota del modelo roofline y crece con una **pendiente de $3$ en una gráfica con ambos ejes logarítmicos**. Esto indica que el tiempo por llamada es constante mientras el número de operaciones de punto flotante crece como $2n^3$.

<!--en:baeee84b-->
::: {.slide title="La latencia de envío desde el anfitrión domina el tiempo de las operaciones pequeñas"}

<!--en:64caa0c3-->
[Régimen limitado por el costo adicional de envío]{.kicker}

<!--en:9f5664f3-->
Al comparar el tiempo transcurrido por llamada (`d2l.Benchmark`) con el tiempo de ejecución de los kernels en la GPU (`d2l.kernel_times`) para un tensor de $256 \times 256$ en `bfloat16`, se observa en qué se emplea ese tiempo constante:

<!--en:9784eace-->
La GPU tarda $1\text{--}4\,\mu\text{s}$ en ejecutar cualquiera de las dos operaciones. Los $10\text{--}100\,\mu\text{s}$ restantes corresponden a la **latencia de envío desde el anfitrión $h$** (intérprete de Python, mecanismo de envío del framework y lanzamiento del kernel por el controlador de CUDA). En un producto de matrices de $256 \times 256$, la parte que más tiempo consume es la línea de Python que solicita el producto.

<!--en:bb99d80f-->
::: {.slide title="Tres cotas inferiores del tiempo de ejecución y tamaño de matriz en el umbral entre envío y cómputo" only="pytorch"}

<!--en:2fc8e397-->
[Modelo unificado del tiempo de ejecución]{.kicker}

<!--en:67141a66-->
- **La mayor de las tres cotas inferiores del tiempo de ejecución determina el régimen:** Limitado por el costo adicional de envío ($h$), por cómputo ($\textrm{FLOPs}/P$) o por el ancho de banda ($\textrm{bytes}/\beta$).

<!--en:3cab3273-->
- **Umbral entre envío y cómputo ($n^* \approx (hP/2)^{1/3}$):** En los productos de matrices cuadradas, el tiempo de cómputo supera al de envío desde el anfitrión a partir del tamaño $n^* \approx 1{,}000$ ($h \approx 13\,\mu\text{s}$ por operación).

<!--en:12741b2c-->
- **Las GPU más rápidas necesitan matrices cuadradas de mayor tamaño:** Una GPU con $14\times$ la capacidad de cálculo eleva el umbral $n^*$ en un factor de $14^{1/3} \approx 2.4\times$.

<!--en:c08eec94-->
::: {.slide title="Tres cotas inferiores del tiempo de ejecución y tamaño de matriz en el umbral entre envío y cómputo" only="jax"}

<!--en:2fc8e397-2-->
[Modelo unificado del tiempo de ejecución]{.kicker}

<!--en:67141a66-2-->
- **La mayor de las tres cotas inferiores del tiempo de ejecución determina el régimen:** Limitado por el costo adicional de envío ($h$), por cómputo ($\textrm{FLOPs}/P$) o por el ancho de banda ($\textrm{bytes}/\beta$).

<!--en:9f5d1c60-->
- **Umbral entre envío y cómputo ($n^* \approx (hP/2)^{1/3}$):** En los productos de matrices cuadradas, el tiempo de cómputo supera al de envío desde el anfitrión a partir del tamaño $n^* \approx 1{,}800$ cuando las operaciones se envían por separado ($h \approx 70\,\mu\text{s}$).

<!--en:12741b2c-2-->
- **Las GPU más rápidas necesitan matrices cuadradas de mayor tamaño:** Una GPU con $14\times$ la capacidad de cálculo eleva el umbral $n^*$ en un factor de $14^{1/3} \approx 2.4\times$.

<!--en:dbb1d5dd-->
::: {.slide title="Diagnóstico y soluciones para los tres regímenes de rendimiento"}

<!--en:3b07d39f-->
[Diagnóstico y soluciones]{.kicker}

<!--en:2e67c36c-->
| Régimen | Indicios en el perfil y en los tiempos medidos | Soluciones habituales en el sistema |

<!--en:5620b02e-->
| **Limitado por cómputo** | GPU ocupada ($\approx 100\%$ del tiempo), $I > I^*$, tiempo $\propto \textrm{FLOPs}$ | Formatos de menor precisión (`bf16`/`fp8`), menos operaciones de punto flotante, más GPU |

<!--en:c7a9d01d-->
| **Limitado por el ancho de banda** | GPU ocupada ($\approx 100\%$ del tiempo), $I < I^*$, tiempo $\propto \textrm{bytes}$ | Fusión de operaciones, aumento del tamaño del lote $B$, tipos de datos de menos bits, procesamiento por bloques en el chip |

<!--en:da23afbf-->
| **Limitado por el costo adicional de envío** | GPU inactiva entre kernels, tiempo por llamada $\approx h$ independiente del tamaño | Compilación del paso completo, reejecución de grafos CUDA, lotes más grandes |

<!--en:62f83cfc-->
::: {.slide title="Predicción y análisis del tiempo de un paso completo de entrenamiento de un MLP"}

<!--en:3f240642-->
[Desglose del tiempo por paso]{.kicker}

<!--en:44f325a6-->
Se analiza un paso de SGD de un MLP de 3 capas ($4096 \to 4096 \to 4096 \to 10$) con un lote de tamaño $B = 1024$ en `float32`. Los productos de matrices se calculan en `tf32` con los Tensor Core ($P = 82.6\text{ TFLOP/s}$, $I^* = 82\text{ FLOP/byte}$):

<!--en:5730e2a8-->
- **Predicción teórica ($2.5\text{ ms}$):** Los cinco productos de matrices grandes, de dimensiones $1024 \times 4096 \times 4096$ (2 en la pasada hacia adelante, 2 para los gradientes respecto a los pesos y 1 para el gradiente respecto a la entrada), tienen una intensidad $I \approx 340 > 82$ y tardan en total $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$. Se suman $0.40\text{ ms}$ para transferir $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ en la actualización de SGD.

<!--en:967ba346-->
El tiempo medido difiere de la predicción teórica de $2.5\text{ ms}$ en un $10\%$ como máximo. La GPU está ocupada durante casi el $100\%$ del paso y los kernels `gemm` consumen $> 75\%$ del tiempo de actividad del dispositivo.

<!--en:d40a784f-->
::: {.slide title="Repaso de conceptos: cotas del modelo roofline y umbrales entre envío y cómputo"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:ec5c0e37-->
En una RTX 4090 (capacidad de cálculo en `bfloat16` de $P = 165\text{ TFLOP/s}$, ancho de banda $\beta = 1.0\text{ TB/s}$, punto de transición $I^* = 164\text{ FLOP/byte}$ y tiempo de envío desde el anfitrión $h = 10\,\mu\text{s}$), ¿qué cota inferior domina y cuánto tarda como mínimo cada operación en `bfloat16`?

<!--en:3e3c3a62-->
1. Suma elemento a elemento `x + 1` sobre $10^8$ números ($200\text{ MB}$ de lectura + $200\text{ MB}$ de escritura).

<!--en:2d1090e2-->
2. Aplicación de una capa lineal de $2048 \times 2048$ ($8.4\text{ MB}$ de pesos) a un solo token ($B = 1$).

<!--en:4d5bd2c6-->
3. Multiplicación de dos matrices de $4096 \times 4096$ ($1.37 \times 10^{11}\text{ FLOPs}$, tráfico total de $100\text{ MB}$).

<!--en:557b98b6-->
**Respuestas:**

<!--en:53873e0a-->
1. **Limitada por el ancho de banda ($I = 0.25 < 164$):** Se transfieren $4 \times 10^8\text{ B}$ a $1.0\text{ TB/s}$ $\to$ **$t \ge 0.40\text{ ms}$** ($\gg h = 10\,\mu\text{s}$).

<!--en:b731650f-->
2. **Limitada por el costo adicional de envío ($h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$):** Transferir $8.4\text{ MB}$ lleva $8.4\,\mu\text{s}$ y el cómputo tarda $0.05\,\mu\text{s}$. Por tanto, el tiempo de envío desde el anfitrión $h$ impone la cota inferior $\to$ **$t \ge 10\,\mu\text{s}$**.

<!--en:fa2e8759-->
3. **Limitada por cómputo ($I = 1365 > 164$):** Ejecutar $1.37 \times 10^{11}\text{ FLOPs}$ a $165\text{ TFLOP/s}$ $\to$ **$t \ge 0.83\text{ ms}$** (frente a la cota inferior de $0.10\text{ ms}$ que impone el ancho de banda de memoria).

<!--en:06869d16-->
::: {.slide title="Resumen: el modelo roofline y los tres regímenes de rendimiento"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:1c7d1f3f-->
| Concepto o magnitud | Fórmula o definición | Valor en la RTX 4090 | Función en los sistemas de aprendizaje profundo |

<!--en:54e5c391-->
| **Intensidad aritmética ($I$)** | $\textrm{FLOPs} / \textrm{bytes moved}$ | De $0.25$ (suma) a $> 10^3$ (GEMM) | Distingue las operaciones limitadas por el ancho de banda de las que saturan las unidades aritméticas |

<!--en:68af5e41-->
| **Intensidad del producto de matrices ($\mathbf{X}\mathbf{W}$)** | $\approx 2B/b$ cuando $B \ll D, F$ | De $\sim 1$ ($B=1$) a $910$ ($B=8192$) | Explica por qué el procesamiento por lotes acelera las capas lineales |

<!--en:32ee85ff-->
| **Cota del modelo roofline** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$, $\beta = 1\text{ TB/s}$ | Cota superior de los FLOP/s que se pueden alcanzar con una intensidad $I$ |

<!--en:ba811457-->
| **Punto de transición ($I^*$)** | $P / \beta$ | $164\text{ FLOP/B}$ (`bf16`), $82$ (`tf32`) | Intensidad mínima necesaria para saturar los Tensor Core |

<!--en:75edda06-->
| **Cota inferior del tiempo de ejecución por paso** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | Identifica si cada operación está limitada por el costo adicional de envío, por cómputo o por el ancho de banda |

<!--en:3c627904-->
| **Regla de sincronización** | Calentamiento y barrera fuera del bucle | `d2l.Benchmark`, `kernel_times` | Evita que el anfitrión y el dispositivo trabajen en serie y que se mida solo el tiempo de poner las operaciones en cola |
