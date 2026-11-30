<!--en:a74121a0-->
# GPU, dispositivos y memoria

<!--en:916eade1-->
Desde la :numref:`sec_oo-design`, `Trainer` acepta el argumento `num_gpus` y lo ignora discretamente. Con los modelos diminutos de los capítulos anteriores, eso apenas importaba porque el entrenamiento en la CPU terminaba en segundos. Sin embargo, al aumentar el tamaño de los modelos, la asignación de dispositivos marca la diferencia entre segundos y horas. Una GPU moderna de escritorio multiplica dos matrices de $4096 \times 4096$ en menos de 2 milisegundos, mientras que una CPU necesita una décima de segundo o más (como medimos en la :numref:`subsec_async_dispatch`). El hardware impone una restricción estricta. La GPU tiene memoria dedicada (por ejemplo, 24 GB en una tarjeta de escritorio) y todos los tensores con los que opera deben estar en esa memoria.

<!--en:50553a47-->
¿Cabrá siquiera en memoria el modelo que queremos usar? El modelo de 8000 millones de parámetros que usamos como ejemplo necesita 16 GB para los pesos en bf16, por lo que cabe con holgura durante la inferencia. Sin embargo, entrenarlo con Adam en fp32 requiere 128 GB solo para el estado estático (:numref:`sec_parameters`), incluso antes de almacenar una sola activación. Esa cifra supera con creces la capacidad de una sola tarjeta de 24 GB o de 80 GB. Tanto la posibilidad de alojar el modelo en un dispositivo como la de mantener la GPU ocupada con los cálculos sin que tenga que esperar datos dependen de dónde se encuentre cada tensor y de cuántos bytes ocupe.

<!--en:c5e4f454-->
En esta sección respondemos a tres preguntas. ¿Cómo colocamos tensores y modelos en una CPU o en una GPU y cómo los copiamos de un dispositivo a otro? ¿Cómo funciona la ejecución asíncrona en la GPU y cómo medimos con exactitud el tiempo de ejecución de sus kernels? ¿Qué ocupa la memoria de la GPU durante el entrenamiento y cómo reduce el *guardado selectivo de activaciones* (en inglés, activation checkpointing) ese consumo a cambio de cálculos adicionales? Después incorporamos estas técnicas a `Trainer`, el entrenador con asignación automática de dispositivos que usaremos en el resto del libro. En la :numref:`sec_parameters` y la :numref:`sec_numerics` contamos los bytes por parámetro y por número. Aquí veremos dónde se almacenan esos bytes en el hardware real (dejamos el entrenamiento con varias GPU para el :numref:`chap_performance`). Si no hay ninguna GPU disponible, cada celda de código se ejecuta en la CPU. Así podemos comprobar que el código funciona correctamente. Para medir su rendimiento en la GPU, sí necesitamos una.

<!--en:55d9abc9-->
## Dispositivos y asignación

<!--en:d81f641b-->
### Objetos de dispositivo

<!--en:b6c53d98-->
Cada tensor reside en un *dispositivo* concreto (en inglés, device), ya sea la CPU con la RAM del sistema o una GPU con su propia memoria. Al ejecutar `nvidia-smi` en una terminal, se obtiene una lista de todas las GPU NVIDIA de la computadora, con la memoria total y ocupada de cada una y sus procesos activos. Aunque los nombres de los dispositivos varían ligeramente de un framework a otro, los cuatro siguen el mismo principio. Cada operación se ejecuta en un solo dispositivo, por lo que todos sus operandos deben residir en él.

<!--en:fd176641-->
`npx.cpu()` y `npx.gpu(i)` representan la CPU y la GPU $i$, respectivamente (el contexto del dispositivo se llamaba `ctx` antes de MXNet 2.0).

<!--en:50ad4bdc-->
`torch.device('cpu')` y `torch.device(f'cuda:{i}')` representan la CPU y la GPU $i$, respectivamente.

<!--en:7dd4df34-->
`tf.device('/CPU:0')` y `tf.device(f'/GPU:{i}')` crean ámbitos de asignación de dispositivos.

<!--en:3b6b0920-->
`jax.devices('cpu')[0]` y `jax.devices('gpu')[i]` devuelven referencias a los dispositivos físicos.

<!--en:908bf274-->
Para consultar los dispositivos, definimos tres funciones auxiliares que importamos en el resto del libro. La primera permite seleccionar la CPU, la segunda permite seleccionar la GPU $i$ y la tercera cuenta las GPU disponibles.

<!--en:9e7663db-->
El objeto de dispositivo siempre se puede crear. Solo al colocar un tensor en ese dispositivo se comprueba si existe el hardware correspondiente.

<!--en:ff4f3abe-->
Por defecto, TensorFlow usa la *asignación flexible de dispositivos* (en inglés, soft placement). Si la GPU solicitada en un ámbito no existe, TensorFlow usa la CPU sin avisar.

<!--en:88afa312-->
`jax.devices('gpu')` consulta de inmediato el hardware disponible y genera un error si no hay ninguna GPU.

<!--en:359a59a9-->
A partir de `num_gpus`, definimos dos funciones auxiliares que seleccionan una GPU si está disponible y recurren a la CPU en caso contrario. Así, el mismo código del cuaderno de Jupyter se ejecuta sin cambios tanto en computadoras portátiles como en servidores con GPU.

<!--en:a3d4d8c0-->
Otros aceleradores, como las GPU de los chips Apple silicon (`mps`) y las TPU de Google, usan sus propios identificadores de dispositivo. Los principios de asignación de dispositivos que veremos a continuación también se aplican a estos aceleradores. En este libro nos centramos en las CPU y las GPU con CUDA.

<!--en:0502bb7b-->
### Arrays en los dispositivos

<!--en:7783326f-->
El atributo `device` de cada tensor indica en qué dispositivo se encuentra:

<!--en:c5512ceb-->
Los tensores de MXNet se crean en la CPU de forma predeterminada, salvo que se especifique `device=`.

<!--en:011cba51-->
Los tensores de PyTorch se crean en la CPU de forma predeterminada, salvo que se especifique `device=`.

<!--en:0197a876-->
Si hay alguna GPU disponible, los tensores de TensorFlow se crean de forma predeterminada en la primera GPU. También se puede elegir el dispositivo de forma explícita con `with tf.device(...):`.

<!--en:cfd40027-->
Si hay alguna GPU disponible, los arrays de JAX se crean de forma predeterminada en la primera GPU. También se puede elegir el dispositivo de forma explícita con `jax.device_put`.

<!--en:2b5ccf37-->
Reservar memoria directamente en el dispositivo de destino evita una copia adicional de la CPU a la GPU. A continuación, colocamos `X` en la primera GPU e `Y` en la segunda (usamos la CPU en lugar de cada GPU que falte) e intentamos sumarlos:

<!--en:d9fba4f3-->
Si se intenta sumar tensores que están en dispositivos distintos, se produce un error de inmediato. Así se evitan las transferencias accidentales entre dispositivos.

<!--en:fb299e23-->
Fuera de un ámbito de dispositivo explícito, si los operandos están en dispositivos distintos, TensorFlow los copia sin avisar al dispositivo predeterminado, salvo que se active `tf.config.experimental.set_device_policy('explicit')`.

<!--en:64b4456c-->
### Copia entre dispositivos

<!--en:0e64e58e-->
Transferir tensores entre dispositivos lleva mucho más tiempo que operar con ellos (en la :numref:`subsec_async_dispatch` medimos la diferencia). Por eso, copiar sin avisar los operandos que están en dispositivos distintos ocultaría errores graves de rendimiento. Antes de sumarlos, copiamos `X` de forma explícita al dispositivo de `Y` (:numref:`fig_copyto`).

<!--en:10c2249b-->
![X está en la GPU 0 e Y en la GPU 1. Z es una copia de X en la GPU 1 (línea discontinua) que permite calcular Y + Z por completo en la GPU 1.](../img/bg-copyto.svg)

<!--en:0d398bd5-->
Ahora la suma se ejecuta en la segunda GPU y el resultado queda allí, junto con los dos operandos. Como regla práctica, transfiera los datos una sola vez al inicio del cálculo y ejecute todas las operaciones del bucle interno en ese mismo dispositivo. Mover un tensor al dispositivo en el que ya se encuentra prácticamente no requiere trabajo.

<!--en:4481e7eb-->
Para trasladar el array se usa el método `to_device`, que devuelve el propio array si ya está en el dispositivo de destino. El método `copyto` siempre crea una copia.

<!--en:ceaed4ec-->
### Modelos en un dispositivo

<!--en:e9a6ff47-->
Como la pasada hacia adelante (en inglés, forward pass) combina las entradas con los parámetros del modelo, todo el modelo debe estar en el mismo dispositivo que los minilotes (en inglés, minibatches). Gracias al árbol de módulos de la :numref:`sec_model_construction`, cada framework puede trasladar o inicializar todos los parámetros con una sola llamada.

<!--en:caa51f7c-->
Cuando las entradas y los parámetros están en el mismo dispositivo, la pasada hacia adelante se ejecuta allí y la salida también queda en ese dispositivo.

<!--en:2d2aba5b-->
Tenga presentes dos reglas sobre la ubicación de los tensores. Primero, traslade el modelo al dispositivo de destino o inicialícelo allí *antes* de crear el optimizador. Así se reserva memoria para los momentos del optimizador en ese mismo dispositivo. Segundo, si crea tensores dentro de `forward`, reserve memoria para ellos en `X.device` en lugar de usar la CPU por defecto.

<!--en:e4d81c1f-->
## Ejecución asíncrona

<!--en:30ce4cc6-->
### La cola de ejecución

<!--en:222b5f47-->
Cuando Python invoca una operación en la GPU, la ejecución es asíncrona. Python pone cada lanzamiento de kernel en la cola de comandos del dispositivo y devuelve el control de inmediato. Así, la CPU puede preparar el trabajo siguiente mientras la GPU procesa la cola en orden. Este solapamiento oculta el costo adicional de Python, pero tiene una consecuencia importante al medir los tiempos. Si cronometramos un bucle de Python, medimos cuánto tarda en *poner las operaciones en la cola*. La *ejecución* puede continuar después de que termine el bucle. A continuación ponemos en la cola 32 productos de matrices de $4096 \times 4096$ y medimos el tiempo transcurrido en dos momentos. La primera medición se hace justo cuando Python termina de poner los productos en la cola y la segunda cuando el dispositivo termina de calcularlos.

<!--en:01664299-->
MXNet envía las operaciones de forma asíncrona tanto en la CPU como en la GPU. La llamada a `npx.waitall()` bloquea la ejecución de Python hasta que termina el cálculo.

<!--en:91d24936-->
JAX envía las operaciones de forma asíncrona tanto en la CPU como en la GPU. La llamada a `B.block_until_ready()` bloquea la ejecución de Python hasta que termina el cálculo de ese array.

<!--en:16430a33-->
Los kernels de la GPU se ejecutan de forma asíncrona, mientras que las operaciones de la CPU se ejecutan de forma síncrona. La llamada a `torch.cuda.synchronize()` espera hasta que la GPU termina todo el trabajo en cola.

<!--en:cf43f427-->
Los kernels de la GPU se ejecutan de forma asíncrona, mientras que las operaciones de la CPU se ejecutan de forma síncrona. La llamada a `tf.test.experimental.sync_devices()` espera hasta que la GPU termina todo el trabajo en cola.

<!--en:2525d7ad-->
Python pone las 32 multiplicaciones de matrices en la cola en una pequeña fracción del tiempo que lleva calcularlas. ¿Cuándo se bloquea la CPU a la espera de la GPU? Solo cuando Python necesita recuperar un valor concreto en el sistema anfitrión, por ejemplo, para imprimir un tensor, convertir un escalar en un número de punto flotante de Python, convertir un tensor en un array de NumPy o evaluar una condición sobre un tensor en una sentencia `if`. En cada *punto de sincronización*, Python espera a que la GPU procese las operaciones en cola hasta la que produce ese valor. Después, la GPU queda inactiva mientras Python se pone al día (:numref:`fig_bg_async_queue`). Registrar la pérdida (en inglés, loss) como un número de Python después de cada minilote introduce una pausa de sincronización en cada paso. Por eso, `Trainer` conserva las pérdidas en el dispositivo dentro de un `d2l.Averager` y solo las convierte en números de punto flotante de Python una vez por época (:numref:`sec_oo-design`).

<!--en:87df6748-->
![Python pone en la cola las operaciones de op1 a op4 y continúa mientras la GPU las ejecuta en orden. Leer la pérdida como un número de Python es un punto de sincronización. La CPU se bloquea hasta que la GPU vacía la cola. Entonces Python reanuda la ejecución y la GPU queda inactiva hasta que recibe más trabajo.](../img/bg-async-queue.svg)

<!--en:2dbb6705-->
El envío asíncrono de operaciones también impone cuatro reglas para obtener benchmarks fiables de la GPU. (1) Haga primero llamadas de calentamiento para excluir del tiempo medido la reserva inicial de memoria, la preparación de la biblioteca y la compilación JIT. (2) Sincronice el dispositivo justo *antes* de iniciar el cronómetro y justo *antes* de detenerlo. (3) Calcule la media de los tiempos de varias repeticiones. (4) Use `time.perf_counter` para obtener una resolución inferior a un milisegundo. En la celda de demostración anterior hicimos el calentamiento y la sincronización, pero mostramos el tiempo total de los 32 productos. La clase auxiliar `Benchmark` que definimos a continuación automatiza las cuatro reglas para este capítulo y los siguientes.

<!--en:cd2324f3-->
JAX espera a que estén listos determinados arrays sin tener que esperar a que termine todo el trabajo del dispositivo. Por eso, la función que cronometramos debe devolver lo que calcula, y `Benchmark` espera a que esté listo el valor que devuelve la última llamada.

<!--en:0d29e549-->
Con `Benchmark` cuantificamos dos afirmaciones anteriores. ¿Cuánto más rápida es una GPU que una CPU al multiplicar matrices grandes? ¿Cuánto tardan las transferencias del sistema anfitrión al dispositivo en comparación con el cálculo? A continuación cronometramos un producto de matrices de $4096 \times 4096$ en la CPU con fp32 y en la GPU tanto con tf32 (:numref:`sec_numerics`) como con precisión de 16 bits. También cronometramos la copia de una sola matriz de $4096 \times 4096$ desde la RAM de la CPU a la GPU.

<!--en:193954e5-->
Por defecto, MXNet usa tf32 para los productos de matrices en fp32. Como la operación de multiplicación de matrices de MXNet no admite bf16, aquí calculamos el producto de 16 bits en fp16. El cálculo en fp16 usa los mismos Tensor Core y se ejecuta a la misma velocidad que en bf16.

<!--en:c1a51f33-->
Por defecto, TensorFlow usa tf32 para los productos de matrices en fp32.

<!--en:3e6cfe6c-->
En esta GPU, JAX usa tf32 para los productos de matrices con la configuración de precisión predeterminada.

<!--en:ef8714f0-->
En una GPU moderna, el producto de matrices de $4096 \times 4096$ tarda menos de 2 ms. En la CPU tarda entre unos 100 ms y 2 s, lo que supone una aceleración aproximada de $100\times$ a $1000\times$ según el número de núcleos de la CPU. Al reducir la precisión a 16 bits, el tiempo en la GPU vuelve a reducirse aproximadamente a la mitad. Así se obtiene la aceleración que anticipamos en la :numref:`sec_numerics` gracias a los Tensor Core.

<!--en:0155e3f0-->
Fíjese en la última línea. Solo *copiar* la matriz de la memoria de la CPU a la GPU lleva de tres a seis veces *más tiempo* que multiplicarla una vez allí, aunque la multiplicación requiere 4096 operaciones de multiplicación y suma por cada elemento copiado. En una copia convencional desde la memoria del sistema, los datos pasan primero por una zona de memoria *fijada* (en inglés, pinned memory), cuyas páginas están bloqueadas. Así, el motor DMA de la GPU puede leerlos directamente. Fijar de antemano las páginas de memoria de los lotes (en inglés, batches) elimina esa copia adicional y permite solapar las transferencias con el cálculo (:numref:`sec_hardware`).

<!--en:4a829697-->
## Memoria de la GPU

<!--en:d885ec77-->
### Tres vistas de la memoria

<!--en:dcae694e-->
¿Cuánta memoria de la GPU usa un script de entrenamiento? Podemos obtener tres cifras distintas según la capa de software que consultemos. Como pedir memoria directamente al controlador de CUDA es lento, los frameworks usan un *asignador de memoria con caché* (en inglés, caching allocator). Este solicita bloques grandes al controlador, asigna porciones de esos bloques a los tensores y conserva los bloques liberados para reutilizarlos sin devolverlos de inmediato. Así se obtienen tres vistas de la memoria, cada una contenida en la siguiente (:numref:`fig_bg_allocator`). La primera cuenta los bytes que ocupan los tensores en uso. La segunda mide la reserva de memoria del asignador del framework, que es mayor. La tercera indica la memoria total que el controlador de CUDA ha asignado al proceso, la cifra que muestra `nvidia-smi`.

<!--en:4a027632-->
![Las tres vistas de la memoria están anidadas. La cifra que muestra nvidia-smi corresponde a toda la memoria que el controlador asigna al proceso. Esa memoria incluye los bloques que reserva el asignador, y dentro de esos bloques se encuentran los arrays en uso.](../img/bg-allocator.svg)

<!--en:440bcbe9-->
`npx.gpu_memory_info(0)` consulta al controlador de CUDA cuántos bytes tiene el dispositivo en total y cuántos quedan libres tras la llamada a `gpu().empty_cache()`.

<!--en:bf510a4a-->
`torch.cuda.memory_allocated()` indica cuántos bytes ocupan los tensores en uso, y `torch.cuda.memory_reserved()` indica cuántos bytes mantiene en reserva el asignador de memoria con caché.

<!--en:57f94f2d-->
`tf.config.experimental.get_memory_info('GPU:0')` devuelve en `'current'` y `'peak'`, respectivamente, el número actual y el número máximo de bytes en uso que registra el asignador de memoria de la GPU de TensorFlow.

<!--en:ae4b5222-->
`gpu().memory_stats()` indica en `'bytes_in_use'` y `'peak_bytes_in_use'`, respectivamente, el número actual y el número máximo de bytes en uso dentro de la memoria de la GPU que JAX reserva de antemano.

<!--en:4f2a0a91-->
Reservamos memoria para un tensor de 1 GiB de tipo float32 y lo eliminamos de inmediato para observar cómo cambian estos contadores:

<!--en:27321a35-->
MXNet solo indica el uso de memoria que registra el controlador. Ese valor disminuye cuando `empty_cache()` devuelve el bloque.

<!--en:de4e0091-->
Al eliminar `big`, se libera 1 GiB que ocupaban los tensores. Sin embargo, el asignador de memoria con caché del framework mantiene el bloque liberado de 1 GiB en su reserva, por lo que la cifra de `nvidia-smi` sigue igual. (Nunca fuerce la devolución de bloques al controlador de CUDA dentro de un bucle de entrenamiento, porque el controlador tendrá que atender solicitudes de memoria lentas en cada paso.) La vista más amplia, la del controlador, marca el límite absoluto de memoria disponible, pues el controlador solo puede asignar la RAM física de la tarjeta. Para averiguar *dónde* se consume memoria en el código, consultamos los contadores de bytes en uso. Nos interesa en especial el *pico* de memoria durante una llamada, porque determina si el paso se completa o falla por falta de memoria (en inglés, out of memory, OOM).

<!--en:08924997-->
Con `torch.cuda.reset_peak_memory_stats()` y `torch.cuda.max_memory_allocated()` medimos con exactitud cuánto aumenta la memoria en uso desde el inicio de cualquier llamada hasta su pico:

<!--en:a0ad8633-->
Como XLA planifica de forma estática el uso de memoria de las funciones compiladas, `compiled.memory_analysis().temp_size_in_bytes` indica cuántos bytes de memoria temporal se necesitan, incluidas las activaciones, además de los que ocupan las entradas y las salidas:

<!--en:d52c9932-->
El asignador de memoria con caché de MXNet, escrito en C++, no ofrece en Python contadores de los bytes que ocupan los tensores ni del pico de memoria en uso. Para examinar la memoria del dispositivo, use `nvidia-smi` o las herramientas de análisis de rendimiento del framework.

<!--en:beaeb034-->
### Memoria durante el entrenamiento

<!--en:a31fdc85-->
En la :numref:`sec_parameters` calculamos la memoria estática mínima para entrenar con Adam en fp32. Se necesitan $16N$ bytes para $N$ parámetros ($4N$ para los pesos, $4N$ para los gradientes y $8N$ para los momentos de Adam). Durante un paso de entrenamiento se añade un cuarto término, el de las *activaciones*. La retropropagación (en inglés, backpropagation) requiere conservar las salidas intermedias de la pasada hacia adelante hasta que las use la pasada hacia atrás (en inglés, backward pass). A diferencia de los $16N$ bytes estáticos, la memoria de activaciones crece linealmente con el tamaño del minilote y con la anchura de las capas. Podemos calcularla antes de medirla. Consideremos un perceptrón multicapa (en inglés, multilayer perceptron, MLP) con tres capas ocultas de anchura 4096 y entradas de dimensión 1024 ($N \approx 3.8 \times 10^7$ parámetros, por lo que los pesos ocupan $4N \approx 144$ MiB). Con un minilote de 4096 ejemplos, la salida de cada capa oculta es un tensor de $4096 \times 4096$ en fp32 que ocupa 64 MiB. Las tres salidas suman 192 MiB, un tercio más de lo que ocupan los propios pesos.

<!--en:95436ba6-->
MXNet no ofrece en Python un contador que indique, en cada paso, cuántos bytes ocupan los tensores en uso. Por eso, esta subsección no incluye código de MXNet. El presupuesto de memoria que calculamos a continuación también se aplica a MXNet sin cambios: $16N$ bytes más la memoria de activaciones.

<!--en:6a1af672-->
Las mediciones muestran exactamente cómo cambia el uso de memoria a lo largo de un paso de entrenamiento. Al principio, la memoria contiene los pesos ($4N$ bytes) y las entradas. La pasada hacia adelante almacena además las activaciones, que ocupan unos 192 MiB, más que los pesos. La pasada hacia atrás usa y libera esas activaciones a medida que calcula los gradientes ($4N$). En su primer paso, el optimizador reserva memoria para los dos momentos de Adam ($8N$). La :numref:`fig_bg_step-memory` muestra las cuatro etapas sin contar los 16 MiB del lote de entrada. A partir del segundo paso, el uso de memoria sube y baja dentro de cada paso. La pasada hacia adelante almacena las activaciones junto con los pesos y los momentos de Adam. En la pasada hacia atrás, los gradientes ocupan el lugar de las activaciones. El máximo es, a lo sumo, la suma de los $16N$ bytes estáticos y la memoria de activaciones. Si el bucle libera los gradientes anteriores antes de la siguiente pasada hacia adelante, ese máximo se reduce hasta en $4N$ bytes.
Cuando las activaciones hacen que se supere la memoria disponible, la medida más rápida es reducir el tamaño del minilote. Así, las activaciones ocupan menos memoria sin necesidad de cambiar la arquitectura. En cambio, si el uso de memoria aumenta de forma sostenida *de un paso al siguiente*, busque una fuga que mantenga en memoria los grafos de cálculo de pasos anteriores. Una causa habitual es añadir los tensores de pérdida a una lista de Python sin desvincularlos antes del grafo.

<!--en:0e0babbf-->
`optimizer.zero_grad()` libera los gradientes por defecto (`set_to_none=True`). Si el bucle llama a este método antes de la pasada hacia adelante, el estado estático ocupa $12N$ bytes en lugar de $16N$ mientras las activaciones permanecen en memoria.

<!--en:f6f79d8d-->
![Memoria en uso después de cada etapa del primer paso de entrenamiento de un MLP de anchura 4096 con minilotes de tamaño 4096. No se cuenta el lote de entrada. La pasada hacia adelante almacena las tres activaciones junto con los pesos ($4N$). La pasada hacia atrás libera las activaciones y deja en memoria los gradientes ($4N$). El paso del optimizador añade los dos momentos de Adam ($8N$).](../img/bg-step-memory.svg)

<!--en:d3e5e3e9-->
### Guardado selectivo de activaciones

<!--en:7e8d23b1-->
Una segunda forma de reducir la memoria de activaciones consiste en aprovechar la arquitectura del modelo. La retropropagación estándar almacena la salida intermedia de cada capa para leerla una sola vez en el barrido hacia atrás. El *guardado selectivo de activaciones* (en inglés, activation checkpointing) también se conoce como *gradient checkpointing* o *rematerialización* :cite:`Chen.Xu.Zhang.ea.2016`. Durante la pasada hacia adelante, esta técnica descarta la mayoría de las activaciones intermedias y conserva solo las entradas de los segmentos elegidos. Durante la pasada hacia atrás, vuelve a calcular las activaciones internas de cada segmento cuando las necesita. (Aunque comparten el término inglés checkpoint, esta técnica opera en memoria y no guarda relación con los checkpoints en disco de la :numref:`sec_read_write`.)

<!--en:2a9e7017-->
Si dividimos $K$ capas uniformes en segmentos de $s$ capas, solo conservamos las entradas de los $K/s$ segmentos y las $s$ activaciones en uso dentro del segmento activo (unos $K/s + s$ tensores en lugar de $K$). Con $s = \sqrt{K}$, el máximo de memoria de activaciones baja de $O(K)$ a $O(\sqrt{K})$. A cambio, la retropropagación requiere una pasada hacia adelante adicional por segmento (:numref:`fig_bg_activation_checkpoint`). En una capa lineal, la pasada hacia atrás calcula dos productos de matrices, uno para el gradiente respecto a la entrada y otro para el gradiente respecto a los pesos. La pasada hacia adelante calcula un solo producto. Al añadir una pasada hacia adelante, el cálculo total por paso pasa del equivalente de unas 3 pasadas hacia adelante a 4. Esto da un límite superior aproximado del 33 % de cálculo adicional, según el hardware y la combinación de capas.

<!--en:d5da1496-->
![(a) La retropropagación estándar almacena las activaciones de todas las capas. (b) El guardado selectivo de activaciones conserva solo las entradas de los segmentos (símbolos rellenos) y vuelve a calcular las activaciones internas de cada segmento (símbolos sin relleno) durante la pasada hacia atrás. Con $K$ capas agrupadas en segmentos de $\sqrt{K}$ capas, el número de activaciones almacenadas baja de $O(K)$ a $O(\sqrt{K})$ a cambio de una pasada hacia adelante adicional.](../img/bg-activation-checkpoint.svg)

<!--en:019550d8-->
El guardado selectivo de activaciones resulta especialmente útil en arquitecturas que apilan muchos bloques idénticos, como el MLP residual de la :numref:`sec_model_construction` y los Transformers modernos. A continuación definimos `ResidualBlock` con pesos que se extraen de $\mathcal{N}(0, 0.01^2)$ y sesgos iguales a cero. También definimos la función auxiliar `run_stack`, que agrupa los bloques en segmentos y permite activar el guardado selectivo de activaciones.

<!--en:b1c9c0f5-->
MXNet no ofrece en Python una API para el guardado selectivo de activaciones por segmento. Para los grafos hibridados solo ofrece la opción `MXNET_BACKWARD_DO_MIRROR=1`, que se aplica a todo el proceso. Por eso, esta subsección no incluye código de MXNet.

<!--en:b4655b18-->
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` descarta las activaciones intermedias de `segment`, guarda y restaura el estado del generador de números aleatorios (para que el dropout use la misma máscara) y vuelve a ejecutar `segment` durante `backward()`.

<!--en:6fe66306-->
`tf.recompute_grad(segment)` envuelve la función `segment` para que `GradientTape` conserve solo la entrada del segmento y vuelva a calcular las activaciones internas en el barrido hacia atrás.

<!--en:5130abfd-->
`jax.checkpoint` (o `jax.remat`) transforma una función pura obtenida con `nnx.split` para que `jax.grad` guarde solo las entradas de los segmentos y rematerialice las activaciones internas durante la retropropagación.

<!--en:461e5fa6-->
Empecemos con una comprobación básica. Volver a calcular las activaciones nunca debe alterar el resultado matemático. Dividimos una pila de ocho bloques en dos segmentos con guardado selectivo de activaciones y comprobamos que todos los gradientes coinciden con los de la retropropagación estándar.

<!--en:665d079e-->
Podemos ejecutar esa comprobación en cualquier dispositivo. Para medir el ahorro de memoria y el aumento del tiempo por paso, pasamos a una GPU y usamos una pila más profunda de 16 bloques de anchura 1024. El tamaño del lote es de 8192 ejemplos. Agrupamos los bloques en segmentos de cuatro. Medimos la *memoria del paso* (el pico de memoria adicional a la que ocupan los parámetros y las entradas) y usamos `Benchmark` para medir el tiempo transcurrido.

<!--en:646ba6e9-->
Compilamos el paso con `tf.function`, como hacemos con todo el código de TensorFlow que cronometramos.

<!--en:71f477ab-->
La memoria del paso es la que el paso compilado prevé usar además de la que ocupan las entradas. Incluye los arrays temporales, en su mayoría activaciones, y la salida del paso, que son los gradientes. El contador `peak_bytes_in_use` no sirve para esta medición porque JAX no permite reiniciarlo y las celdas anteriores ya elevaron su valor.

<!--en:4c312377-->
Sin guardado selectivo, la pasada hacia atrás conserva a la vez las activaciones de los 16 bloques. Al agrupar los bloques en segmentos de cuatro, solo se conservan las entradas de los cuatro segmentos y las activaciones internas del segmento activo. La memoria del paso, que sin guardado selectivo ronda los 1.1 GiB, baja a un valor entre 0.4 y 0.5 GiB. El tiempo de cálculo aumenta aproximadamente una cuarta parte, dentro del límite del 33 % que estimamos. Este ahorro de memoria a cambio de más tiempo de cálculo hace que el guardado selectivo de activaciones sea habitual al entrenar Transformers grandes y modelos profundos de visión.

<!--en:235e276d-->
## Entrenador con asignación automática de dispositivos

<!--en:491c6993-->
Ya podemos incorporar `num_gpus` a `d2l.Trainer`. Para aplicar las reglas que vimos, bastan dos pasos. Primero colocamos los parámetros del modelo en el dispositivo de destino antes de iniciar el entrenamiento. Después, al comienzo de cada paso de entrenamiento, transferimos el minilote a ese dispositivo.

<!--en:dd8b2c31-->
Con `min(num_gpus, d2l.num_gpus())`, `num_gpus` indica el número máximo de GPU que se usarán. En una máquina que solo dispone de CPU, la lista `self.gpus` queda vacía y el entrenamiento se ejecuta en la CPU. Este mecanismo permite que todas las llamadas a `Trainer(num_gpus=1)` del resto del libro funcionen también en máquinas sin GPU.

<!--en:d2aef107-->
¿Cuánto se acelera en la práctica el entrenamiento de un modelo pequeño al usar una GPU? En el producto de matrices de $4096 \times 4096$ obtuvimos una aceleración de aproximadamente $100\times$ o más. Sin embargo, el bucle de entrenamiento completo también incluye la carga de datos, el despacho de operaciones desde Python y el cálculo en capas más pequeñas. A continuación medimos el tiempo de entrenamiento de un clasificador de Fashion-MNIST con dos bloques residuales de anchura 256 (:numref:`subsec_activation_checkpointing`). Inicializamos los pesos con valores extraídos de $\mathcal{N}(0, 0.01^2)$ y los sesgos con ceros.

<!--en:e49206c6-->
Como el ejemplo anterior de guardado selectivo de activaciones no incluye código de MXNet, esta celda define en Gluon el bloque residual de la :numref:`sec_model_construction`. El método `initialize` del modelo extrae todos los pesos de $\mathcal{N}(0, 0.01^2)$.

<!--en:f2de6b31-->
Tras el calentamiento, comparamos cuánto dura una época de entrenamiento en Fashion-MNIST con `num_gpus=0` y con `num_gpus=1`:

<!--en:f6b3a4c8-->
La aceleración medida pone en perspectiva el resultado anterior. En esta pequeña red para Fashion-MNIST, el entrenamiento por época es, a lo sumo, unas pocas veces más rápido en la GPU que en la CPU. La mejora queda lejos del factor de $100\times$ que observamos en los productos de matrices de $4096 \times 4096$. Aquí, la mayor matriz de pesos es de solo $784 \times 256$. Se aprovecha muy poco la GPU y la mayor parte del tiempo se consume en cargar los datos y lanzar los kernels. Las GPU resultan ventajosas cuando la mayor parte del trabajo corresponde a convoluciones grandes, cabezas de atención y capas lineales anchas, como veremos a partir del próximo capítulo.

<!--en:8d88d85b-->
Este pequeño modelo entrenado con SGD cabe holgadamente en la memoria de la GPU y aún quedan gigabytes libres. Volvamos, sin embargo, al modelo de 8000 millones de parámetros. Si reducimos el tamaño del lote y activamos el guardado selectivo de activaciones, las activaciones ocupan menos memoria. Aun así, los pesos, los gradientes y los momentos de Adam en fp32 siguen requiriendo un mínimo fijo de 128 GB. Recordemos que `Trainer` no puede avisarnos antes de que se produzca un error por falta de memoria (OOM). Por eso sigue siendo esencial estimar, aunque sea de forma aproximada, cuánta memoria necesitaremos. Cuando la memoria de un solo dispositivo ya no basta, entra en juego el paralelismo con varias GPU, que estudiaremos en el :numref:`chap_performance`.

<!--en:30ac03ff-->
## Resumen

<!--en:f3e5932f-->
Cada tensor y cada parámetro del modelo reside en un dispositivo concreto. Cada operación requiere que todos sus operandos estén en el mismo dispositivo. Las transferencias entre el sistema anfitrión y el dispositivo son mucho más lentas que el cálculo en la GPU. Por eso conviene colocar el modelo en la GPU una sola vez antes de entrenar, transferir cada lote al comienzo del paso y ejecutar los bucles internos en la GPU. Las GPU ejecutan de forma asíncrona las operaciones de una cola de comandos. Python solo tiene que esperar en los puntos de sincronización, por ejemplo, al convertir un escalar de la GPU en un número de punto flotante de Python o un tensor de la GPU en un array de NumPy. Para obtener mediciones de tiempo fiables, se necesitan iteraciones de calentamiento, sincronización explícita y varias repeticiones. Durante el entrenamiento, el estado del modelo y del optimizador ocupa una cantidad fija de memoria. A ella se suma la memoria de las activaciones, que depende del tamaño del lote. El guardado selectivo de activaciones reduce la memoria de activaciones de $O(K)$ a $O(\sqrt{K})$ a cambio de aproximadamente una pasada hacia adelante adicional. Por último, `Trainer` coloca automáticamente el modelo y los minilotes en una sola GPU y usa la CPU cuando no hay ninguna GPU disponible.

<!--en:2294243a-->
## Ejercicios

<!--en:848dadc6-->
1. [code] **Pico de memoria.** Considere un MLP de cuatro capas entrenado con Adam, como el de la :numref:`subsec_memory_during_training`. La entrada tiene dimensión 1024, las tres capas ocultas tienen 4096 unidades cada una y la última capa tiene 10 salidas. Con el método de cálculo de esa subsección, prediga el pico de memoria de un paso de entrenamiento para tamaños de lote de 64, 256 y 1024. Cuente los pesos, los gradientes, el estado del optimizador y las activaciones que se conservan para la pasada hacia atrás. Después mida el pico en una GPU. ¿En qué casos falla la predicción? ¿Qué dejó fuera del cálculo?

<!--en:517b9ee4-->
2. **Cálculos del guardado selectivo de activaciones.** Desarrolle en papel el esquema de la :numref:`fig_bg_activation_checkpoint` para una pila de dieciséis bloques `ResidualBlock` de anchura 1024 con un tamaño del lote de 8192.
    1. Identifique los arrays internos de un bloque que deben conservarse para la pasada hacia atrás y cuente sus elementos.
    1. Calcule el pico de memoria de activaciones durante la pasada hacia atrás sin guardado selectivo y con segmentos de uno, dos, cuatro y ocho bloques. Indique cuánto cálculo de la pasada hacia adelante se repite en cada caso.
    1. ¿Qué tamaño de segmento elegiría en este caso? ¿Qué relación tiene su elección con la regla de usar segmentos de unas $\sqrt{K}$ capas que vimos en la :numref:`subsec_activation_checkpointing`?

<!--en:8157a5e5-->
3. [code] **Envío asíncrono de operaciones.** ● Aplique en ambas partes las reglas de la :numref:`subsec_async_dispatch` para medir los tiempos.
    1. Para valores de $n$ de 256 a 8192, mida cuánto tarda en transferirse una matriz de $n \times n$ de la CPU a la GPU y de vuelta a la CPU. Mida también cuánto tarda un producto de matrices de $n \times n$ en la GPU. Encuentre el valor de $n$ para el que ambos tiempos son iguales. Si las curvas no se cruzan en ese intervalo, extrapole a partir de cómo crece cada tiempo con $n$. Prediga el punto de cruce a partir de las especificaciones publicadas para su GPU. Use el ancho de banda de transferencia del sistema anfitrión al dispositivo y el throughput del producto de matrices. Explique cualquier diferencia entre la predicción y la medición.
    1. Si dispone de dos GPU, mida cuánto tarda una sola GPU en calcular 1000 productos de dos matrices de $4096 \times 4096$. Después mida cuánto se tarda en calcular 500 productos en cada una de las dos GPU al enviar las operaciones desde el mismo bucle. Cuantifique la aceleración al pasar de una GPU a dos. Explique cómo el envío asíncrono permite a Python enviar trabajo a ambos dispositivos e identifique las causas de cualquier desviación respecto de una aceleración lineal. Use la condición `num_gpus() >= 2` para ejecutar el experimento solo si hay suficientes GPU.

<!--en:1fe84b97-->
4. [code] **Puntos de sincronización.** ● Considere la ejecución de entrenamiento de `ResMLPClassifier` en una GPU descrita en la :numref:`subsec_device_aware_trainer`.
    1. Enumere todos los puntos de sincronización de un paso de entrenamiento. Para ello, examine `Trainer.fit_epoch`, `Trainer.prepare_batch` y `Averager`, además del código del modelo. Indique en cada caso si la sincronización es imprescindible para que el bucle funcione correctamente o si se debe a la instrumentación y puede evitarse. Justifique cada clasificación.
    1. Suponga que, después de cada paso, el bucle lee la pérdida y la convierte en un número de punto flotante de Python. A partir de su lista, prediga cuánto ralentiza esta lectura el entrenamiento de `ResMLPClassifier` con la configuración predeterminada y el de `ResMLPClassifier(num_hiddens=2048, num_blocks=8)`. Después mida cuánto dura una época de cada modelo con y sin la lectura. Explique los cuatro tiempos obtenidos.

    *Adaptado de la documentación de PyTorch [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).*

<!--en:aa598418-->
[Discusiones](https://d2l.discourse.group/t/36758)

<!--en:6941aca3-->
GPU, dispositivos y presupuestos de memoria<br>**asignación de dispositivos · cuellos de botella en las copias por PCIe · colas de comandos asíncronas · 3 vistas de la memoria · guardado selectivo de activaciones con memoria $O(\sqrt{K})$**

<!--en:10b40618-->
::: {.slide title="Por qué la asignación de dispositivos y el presupuesto de memoria limitan el tamaño del modelo"}

<!--en:c98a85b9-->
[Throughput del hardware frente a capacidad de la HBM]{.kicker}

<!--en:b739f97d-->
- **Memoria dedicada de la GPU (HBM):** Un modelo de 8000 millones de parámetros cabe en una GPU de `24 GB` para inferencia en `bf16` (los pesos ocupan `16 GB`). Sin embargo, entrenarlo con Adam en `fp32` requiere `128 GB` de estado estático antes de almacenar una sola activación.

<!--en:599a3e5f-->
- **Operandos en un mismo dispositivo:** Las transferencias por PCIe entre dispositivos tardan $3\text{--}6\times$ más que la multiplicación de matrices. Todas las entradas, los pesos y los búferes deben estar en el mismo dispositivo.

<!--en:3251a36f-->
- **Colas de comandos asíncronas:** Python pone los kernels de la GPU en la cola y devuelve el control de inmediato. Leer en el sistema anfitrión un escalar de la GPU en cada paso detiene el pipeline.

<!--en:dc7f138f-->
::: {.slide title="Consulta de dispositivos y selección automática de la CPU si falta la GPU"}

<!--en:6c00c008-->
[Abstracción de dispositivo]{.kicker}

<!--en:f836778e-->
Cada tensor reside en un dispositivo concreto (`cpu()`, `gpu(i)`). La función auxiliar `try_gpu(i)` selecciona la GPU `i` si está disponible y usa la CPU en caso contrario. Así, los cuadernos de Jupyter se ejecutan sin cambios en cualquier equipo:

<!--en:5e5af379-->
::: {.slide title="Rechazo de operandos situados en distintos dispositivos" except="tensorflow"}

<!--en:7586b4ac-->
[Sin copias silenciosas entre dispositivos]{.kicker}

<!--en:88f388f3-->
- Si `X` está en la GPU 0 e `Y` en la GPU 1 (o en la CPU), al evaluar `X + Y` se produce de inmediato un error de ejecución. Así se evita que las copias implícitas por PCIe detengan los bucles de entrenamiento:

<!--en:6a1d23ef-->
::: {.slide title="Ámbitos de dispositivo y copias implícitas en TensorFlow" only="tensorflow"}

<!--en:b596db73-->
[Política de asignación de dispositivos en TensorFlow]{.kicker}

<!--en:de09343c-->
- Al activar `set_device_policy('explicit')`, TensorFlow rechaza los operandos que están en dispositivos distintos. Así, las transferencias implícitas por PCIe nunca ralentizan los bucles internos:

<!--en:f58d36fd-->
::: {.slide title="Transferencias explícitas entre dispositivos con una sola copia al entrar en el bucle"}

<!--en:5083407f-->
[Transferencia de tensores entre dispositivos]{.kicker}

<!--en:0744ea13-->
Para combinar tensores de distintos dispositivos, copiar `X` explícitamente al dispositivo de `Y`:

<!--en:9e91418b-->
- **Regla de transferencia:** Transferir los datos una sola vez al entrar en el bucle y ejecutar todas las operaciones del bucle interno en un mismo dispositivo.

<!--en:c54e3b79-->
::: {.slide title="Ubicación de todo el árbol del modelo en el dispositivo de destino"}

<!--en:7c3225c8-->
[Parámetros y entradas en el mismo dispositivo]{.kicker}

<!--en:5e36afea-->
- Trasladar el modelo a la GPU de destino o inicializarlo allí **antes** de crear el optimizador (para que se reserve memoria en la GPU para los momentos de Adam). Dentro de `forward`, reservar memoria para los nuevos tensores en `X.device`:

<!--en:91e04f59-->
::: {.slide title="La cola de comandos en la ejecución asíncrona de la GPU"}

<!--en:56be30d2-->
[Cómo controla Python una GPU]{.kicker}

<!--en:3d59c9af-->
Al evaluar `B = A @ A`, Python añade un lanzamiento de kernel a la **cola de ejecución** de la GPU y continúa sin esperar el resultado:

<!--en:8a89ed54-->
- **Tiempo de envío a la cola frente a tiempo de cálculo:** La CPU tarda unos pocos milisegundos en añadir a la cola 32 productos de matrices de $4096 \times 4096$. La GPU tarda decenas de milisegundos en procesar toda la cola.

<!--en:9e3dcbdd-->
::: {.slide title="Interrupción del pipeline entre la CPU y la GPU en los puntos de sincronización"}

<!--en:1a664a18-->
[Cómo evitar interrupciones en el pipeline]{.kicker}

<!--en:adce65fb-->
- **Cuándo bloquea la sincronización a la CPU:** Llamar a `loss.item()`, `float(loss)`, `print(tensor)` o `.numpy()`, o evaluar una condición que depende del valor de un tensor (`if loss < best:`), obliga a la CPU a esperar hasta que la GPU termine todo el trabajo en cola. Después, la GPU queda inactiva mientras Python se pone al día.

<!--en:460adef1-->
- **Buena práctica de programación de sistemas:** Acumular las pérdidas de cada paso en un tensor del dispositivo y convertir el valor acumulado en un número de punto flotante de Python solo al final de la época.

<!--en:e577977b-->
::: {.slide title="Cuatro reglas para medir con exactitud el rendimiento de la GPU"}

<!--en:7ad4674a-->
[Medición del tiempo de ejecución de kernels asíncronos]{.kicker}

<!--en:0036085e-->
- **Calentamiento y doble sincronización:** Ejecutar iteraciones de calentamiento, sincronizar el dispositivo antes de iniciar la medición con `perf_counter()` y volver a sincronizarlo antes de detener el cronómetro.

<!--en:25b23459-->
::: {.slide title="Una clase auxiliar que aplica las reglas de medición"}

<!--en:7ad4674a-2-->
[Medición del tiempo de ejecución de kernels asíncronos]{.kicker}

<!--en:6d757652-->
::: {.slide title="Multiplicación de matrices de 4096×4096 frente a copia de la RAM del sistema a la GPU por PCIe"}

<!--en:5dd66761-->
[Throughput de cálculo frente a ancho de banda de memoria]{.kicker}

<!--en:e99b77dd-->
Al medir cuánto tarda una multiplicación de matrices de $4096 \times 4096$ en la CPU (`fp32`) y en la GPU (`tf32` y precisión de 16 bits), y cuánto tarda una copia de la CPU a la GPU, se aprecia el principal cuello de botella del hardware en el aprendizaje profundo:

<!--en:c2094a41-->
- **El cálculo es $100\text{--}1000\times$ más rápido en la GPU:** Los Tensor Core completan $4096^3 \approx 6.9 \times 10^{10}$ operaciones de multiplicación y suma en menos de `2 ms` (con precisión de 16 bits, ese tiempo se reduce a la mitad).

<!--en:ae723c7d-->
- **Una copia por PCIe tarda $3\text{--}6\times$ más que una multiplicación de matrices:** Copiar $4096^2 \times 4\text{ B} = 64\text{ MiB}$ por PCIe lleva más tiempo que ejecutar $4096$ operaciones de multiplicación y suma por elemento una vez que los datos están en la GPU.

<!--en:d676be16-->
::: {.slide title="Tres vistas anidadas de la memoria de la GPU"}

<!--en:f9eac136-->
[Tensores en uso, asignador de memoria con caché y controlador de CUDA]{.kicker}

<!--en:617eb86b-->
Al medir cuánta memoria de la GPU usa un proceso, se obtienen tres cifras distintas según el nivel de la jerarquía de memoria que se consulte:

<!--en:a1f202d1-->
- **Por qué `del big` no cambia la cifra de `nvidia-smi`:** Los frameworks usan un **asignador de memoria con caché** que mantiene en reserva los bloques de memoria liberados de la GPU. Así puede reutilizarlos de inmediato sin llamadas lentas al controlador de CUDA.

<!--en:8c4647a2-->
::: {.slide title="Uso de memoria a lo largo de un paso de entrenamiento" except="mxnet"}

<!--en:5dd358e4-->
[Pesos + activaciones + gradientes + momentos del optimizador]{.kicker}

<!--en:91d9bccb-->
El seguimiento de la memoria en uso en la GPU durante un paso de entrenamiento de un MLP con 3 capas ocultas ($1024 \to 4096 \to 4096 \to 4096 \to 10$, pesos de $4N \approx 144\text{ MiB}$, tamaño del lote $B = 4096$) muestra cuándo empieza a ocupar memoria cada uno de los cuatro componentes:

<!--en:0c208b2e-->
- **Las activaciones ocupan más memoria que los pesos ($+192\text{ MiB}$):** Las tres salidas de las capas ocultas, de $4096 \times 4096$ cada una ($3 \times 64\text{ MiB} = 192\text{ MiB}$), se almacenan durante `forward` y se liberan durante `backward` a medida que se calculan los gradientes ($+144\text{ MiB}$). En el primer paso del optimizador se añade la memoria de los momentos de Adam ($+288\text{ MiB}$).

<!--en:d4c2a4bf-->
::: {.slide title="Uso de memoria a lo largo de un paso de entrenamiento" only="mxnet"}

<!--en:5dd358e4-2-->
[Pesos + activaciones + gradientes + momentos del optimizador]{.kicker}

<!--en:993006ea-->
- **Estado estático de los parámetros ($16N \approx 576\text{ MiB}$):** Pesos ($4N = 144\text{ MiB}$), gradientes ($4N = 144\text{ MiB}$) y momentos de Adam ($8N = 288\text{ MiB}$).

<!--en:da7fdbe1-->
- **Memoria dinámica de las activaciones en la pasada hacia adelante ($\approx 192\text{ MiB}$):** Las tres salidas de las capas ocultas son tensores de $4096 \times 4096$ en `fp32` ($3 \times 64\text{ MiB}$). La memoria de activaciones alcanza su máximo entre la pasada hacia adelante y la pasada hacia atrás.

<!--en:e0e66f5a-->
::: {.slide title="¿Cabe el modelo de 8000 millones de parámetros en una GPU de 24 GB o de 80 GB?"}

<!--en:9a205237-->
[Presupuestos de memoria estática y dinámica]{.kicker}

<!--en:ac96ef2b-->
- **Inferencia (`16 GB` en `bf16` frente a `32 GB` en `fp32`):** En `bf16`, el modelo cabe en una sola GPU de `24 GB` y quedan `8 GB` para la caché KV y las activaciones.

<!--en:12aa9087-->
- **Entrenamiento (`38.3 GB` si solo se ajusta el cabezal frente a `128 GB` si se entrena todo el modelo con Adam en `fp32`):** Para el ajuste fino del cabezal basta una GPU de `80 GB`. Entrenar todo el modelo con Adam en `fp32` requiere $\ge 2$ GPU.

<!--en:26cf7121-->
- **Fallos por falta de memoria (OOM) debidos a las activaciones ($O(K \cdot B \cdot T \cdot d)$):** Reducir primero a la mitad el tamaño del microlote $B$ y activar después el **guardado selectivo de activaciones**.

<!--en:fa5d83dc-->
::: {.slide title="Guardado selectivo de activaciones: O(√K) de memoria de activaciones a cambio de 1 pasada adicional"}

<!--en:21644f0c-->
[Más cálculo para reducir la memoria de activaciones]{.kicker}

<!--en:4416c3b2-->
El **guardado selectivo de activaciones** (Chen et al., 2016) conserva solo las entradas de los segmentos y recalcula las demás activaciones durante `backward`:

<!--en:d3aecc7b-->
- **$O(K) \to O(\sqrt{K})$ en el número máximo de activaciones en memoria:** Al dividir $K$ capas en segmentos de tamaño $s$, se conservan $K/s$ tensores en los límites de los segmentos y $s$ tensores en el interior del segmento activo. El total, $K/s + s$, alcanza su mínimo cuando $s = \sqrt{K}$, con $2\sqrt{K}$ tensores.

<!--en:4d911c2f-->
- **Costo adicional de cálculo acotado:** Recalcular cada segmento añade una pasada hacia adelante (aproximadamente un $20\text{--}30\%$ más de tiempo por paso).

<!--en:c0bc9a8d-->
::: {.slide title="Implementación del guardado selectivo de activaciones por segmentos" except="mxnet"}

<!--en:3577dafb-->
[Guardado selectivo de activaciones en una pila de bloques residuales]{.kicker}

<!--en:21797b75-->
- Se agrupan los módulos `ResidualBlock` en segmentos de `segment_size = 4` bloques y se aplica a cada segmento la función de guardado selectivo del framework. Así se obtienen gradientes exactos. Si el tamaño de los segmentos se elige como la raíz cuadrada del número de bloques, la memoria de activaciones es de orden $O(\sqrt{K})$.

<!--en:ecff7885-->
::: {.slide title="El guardado selectivo da los mismos gradientes que la retropropagación estándar" except="mxnet"}

<!--en:3577dafb-2-->
[Guardado selectivo de activaciones en una pila de bloques residuales]{.kicker}

<!--en:7b1a1e83-->
- Recalcular las activaciones nunca debe alterar el resultado matemático. En una pila de ocho bloques dividida en dos segmentos, cada gradiente coincide con el que se obtiene con la retropropagación estándar:

<!--en:04292743-->
::: {.slide title="Ahorro de memoria por paso superior al 50 % a cambio de un 25 % más de tiempo aproximadamente" except="mxnet"}

<!--en:f5963e5e-->
[16 bloques residuales en una GPU]{.kicker}

<!--en:1b677c70-->
En una pila de 16 bloques residuales ($d = 1024$, tamaño del lote $B = 8192$, segmentos de cuatro bloques), la memoria del paso es el pico de memoria adicional a la que ocupan los parámetros y las entradas. Con el guardado selectivo de activaciones, baja de $\sim 1.1\text{ GiB}$ a $\sim 0.45\text{--}0.5\text{ GiB}$:

<!--en:deaf5da7-->
::: {.slide title="Control de la memoria de activaciones sin una API de guardado por segmento" only="mxnet"}

<!--en:d9b13bc2-->
[Control de la memoria que ocupan las activaciones]{.kicker}

<!--en:74dac4f5-->
- **Memoria proporcional al tamaño del lote (acumulación de gradientes):** Reducir a la mitad el tamaño físico del minilote $B$ reduce a la mitad la memoria de activaciones. Acumular los gradientes de 2 minilotes de ese tamaño conserva la actualización efectiva.

<!--en:65be1c3b-->
- **Regla analítica de $\sqrt{K}$ para el guardado selectivo de activaciones:** Al dividir $K = 16$ bloques en segmentos de $s = \sqrt{16} = 4$ bloques, el número de tensores de activación almacenados se reduce de $16$ a $16/4 + 4 = 8$.

<!--en:3638837e-->
::: {.slide title="Asignación automática de dispositivos en d2l.Trainer"}

<!--en:935f0267-->
[El entrenador con asignación automática de dispositivos]{.kicker}

<!--en:f90988b2-->
- `d2l.Trainer` traslada el modelo a `self.gpus[0]` en `prepare_model` y cada minilote al mismo dispositivo en `prepare_batch`. Si no hay GPU, usa la CPU.

<!--en:ba315cbc-->
::: {.slide title="Tiempos del entrenador con asignación automática de dispositivos en CPU y GPU"}

<!--en:935f0267-2-->
[El entrenador con asignación automática de dispositivos]{.kicker}

<!--en:6f6eea49-->
- **Por qué la GPU acelera poco los modelos pequeños:** En un MLP de anchura 256 para Fashion-MNIST, la mayor matriz de pesos es de $784 \times 256$. Por eso, la carga de datos y la latencia del lanzamiento de kernels desde Python dominan el tiempo de ejecución. Las GPU alcanzan una aceleración de $100\times$ cuando las capas anchas, las convoluciones y la atención concentran la mayor parte del cálculo.

<!--en:9e5865e3-->
::: {.slide title="Repaso de conceptos: colas asíncronas y memoria de activaciones"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:7185e946-->
¿Qué comportamiento cabe esperar del sistema en cada uno de estos tres casos?

<!--en:4e5555d5-->
1. Al procesar cada minilote en la GPU, un bucle de entrenamiento ejecuta `if loss < best_loss: best_loss = loss`. ¿Por qué esta sola instrucción `if` reduce la utilización de la GPU? ¿Cómo conviene reescribirla?

<!--en:2588e01e-->
2. Un Transformer profundo apila $K = 36$ bloques idénticos. ¿Cuál es el número máximo de tensores de activación de entrada a los bloques que se conservan durante la pasada hacia atrás sin guardado selectivo ($s = 36$), con guardado selectivo en cada bloque ($s = 1$) y con el tamaño de segmento óptimo $s = \sqrt{36} = 6$?

<!--en:4a47e46c-->
3. Al eliminar un tensor de `2 GiB` de la GPU, el contador del framework que mide la memoria de los tensores en uso disminuye en `2 GiB`. Sin embargo, la cifra que muestra `nvidia-smi` sigue igual. ¿Por qué?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b707bb8d-->
1. **Obtener un `bool` de Python a partir de la comparación `loss < best_loss` obliga a sincronizar la CPU y la GPU en cada paso**, por lo que se vacía la cola de comandos. Para evitarlo, ejecutar `best_loss = minimum(best_loss, loss)` en la GPU y leer el resultado desde la CPU una sola vez por época.

<!--en:98883d91-->
2. **Número máximo de tensores de activación en las entradas de los bloques ($K/s + s$ con guardado selectivo):** Sin guardado selectivo se conservan $36$ tensores. Con $s = 1$ se conservan $36/1 + 1 = 37$. Con el tamaño óptimo $s = 6$ solo se conservan $36/6 + 6 = 12$, una reducción de $3\times$ respecto al caso sin guardado selectivo.

<!--en:cb00f757-->
3. **El asignador de memoria con caché mantiene en reserva los bloques de memoria liberados** para reutilizarlos en otros tensores. Mientras el asignador conserve esos bloques, el controlador de CUDA seguirá contándolos como memoria del proceso en la cifra que muestra `nvidia-smi`.

<!--en:1cd6e238-->
::: {.slide title="Resumen: GPU, dispositivos y presupuestos de memoria"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:67063ea2-->
- **Datos y modelo en el mismo dispositivo y colas asíncronas:** Mover el modelo a la GPU antes de crear el optimizador, transferir cada lote una sola vez al inicio del paso y evitar que el sistema anfitrión se bloquee en cada paso por una sincronización.

<!--en:2f51346d-->
- **Medición de tiempos y vistas de la memoria:** Hacer siempre un calentamiento y sincronizar la GPU antes de iniciar el cronómetro y antes de detenerlo. Distinguir los bytes que ocupan los tensores en uso, la memoria total reservada por el asignador de memoria con caché y la memoria que el controlador atribuye al proceso según `nvidia-smi`.

<!--en:99902994-->
- **Guardado selectivo de activaciones:** Dividir $K$ capas en segmentos de $s = \sqrt{K}$ capas reduce la memoria de activaciones de $O(K)$ a $O(\sqrt{K})$ a cambio de un $\sim 25\text{--}33\%$ de cálculo adicional.
