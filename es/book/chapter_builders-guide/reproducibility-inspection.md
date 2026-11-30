<!--en:780fdc3f-->
# Reproducibilidad e inspección

<!--en:8d1c4c05-->
Suponga que modifica una sola línea de un script de entrenamiento y que la exactitud de validación en Fashion-MNIST aumenta 0.3 puntos porcentuales. Antes de celebrar la mejora, conviene saber cuánto varían los resultados entre dos ejecuciones del script *sin cambios*. En la :numref:`subsec_seed_spread` entrenamos un modelo de regresión softmax cinco veces y solo cambiamos la semilla aleatoria (en inglés, random seed). Las diferencias en los pesos iniciales y en el barajado de los datos para formar los lotes (en inglés, batch) bastan para producir una dispersión de uno a cuatro puntos porcentuales en la exactitud final. Una mejora de 0.3 puntos puede pasar inadvertida con esa dispersión.

<!--en:413b2575-->
Al depurar una ejecución de entrenamiento que falla, nos encontramos con el problema inverso. Si la pérdida se dispara y llega a NaN tras horas de entrenamiento, queremos reproducir la secuencia exacta de pasos que llevaron al fallo. Después queremos inspeccionar la red en ejecución para identificar qué capa produjo el primer valor no finito.

<!--en:79b67299-->
En esta sección abordamos ambos problemas. Primero, veremos cómo controlar los generadores de números seudoaleatorios para que las ejecuciones se puedan repetir. Examinaremos las semillas globales, los objetos generadores privados y el uso de varios procesos de carga en un cargador de datos. Después estudiaremos una dificultad adicional de la GPU. En las reducciones atómicas paralelas, el orden de las sumas puede cambiar el resultado porque la suma en punto flotante no es asociativa. En la segunda parte, inspeccionaremos los modelos en ejecución sin modificar su código. Usaremos *puntos de extensión* (en inglés, hooks) y sus equivalentes en cada framework para registrar la escala de las activaciones, identificar la primera capa que produce un NaN y seguir las normas de los gradientes. Ambos enfoques se complementan. Solo podemos comparar los diagnósticos internos de dos versiones del código si las demás condiciones se mantienen entre ejecuciones. En una primera lectura, puede pasar rápidamente por las subsecciones sobre objetos generadores y procesos de carga de datos. Puede volver a ellas cuando sus pipelines apliquen transformaciones aleatorias para el aumento de datos.

<!--en:b067c583-->
## Semillas y generadores de números aleatorios

<!--en:0127875f-->
El azar interviene en muchos más puntos del pipeline de entrenamiento de lo que suele pensar quien entrena modelos. Interviene en la inicialización de pesos (:numref:`sec_init_param`), en las máscaras de dropout de cada paso, en el barajado de los minilotes en cada época, en el aumento aleatorio de datos (recortes, volteos y variación aleatoria de color) y en los procesos de carga de datos que trabajan en paralelo. Cada número aleatorio procede de un *generador de números seudoaleatorios* (en inglés, pseudorandom number generator, PRNG). Se trata de un algoritmo determinista cuya *semilla* inicial determina toda la secuencia. Por tanto, al fijar la semilla de cada generador que utiliza el pipeline, fijamos el resultado de cada extracción aleatoria.

<!--en:2ba98bfe-->
### Semillas globales

<!--en:9d73e200-->
Los frameworks de aprendizaje profundo extraen números aleatorios de un generador global compartido o exigen que se pase explícitamente el estado del generador como argumento. Veamos qué ocurre al fijar la semilla en un pequeño bucle de entrenamiento de cinco pasos. Tanto los pesos como las entradas sintéticas proceden de un único generador con esa semilla.

<!--en:cf3ba6fc-->
`mnp.random.seed(k)` fija la semilla de los generadores globales del framework para CPU y GPU. Si se usan `random` de Python y `np.random` de NumPy, hay que fijar sus semillas por separado.

<!--en:53506c71-->
`torch.manual_seed(k)` fija la semilla de los generadores globales del framework para CPU y GPU. Si se usan `random` de Python y `np.random` de NumPy, hay que fijar sus semillas por separado.

<!--en:68f19a14-->
`tf.keras.utils.set_random_seed(k)` fija en una sola llamada las semillas de `random` de Python y de los generadores de números aleatorios globales de NumPy y TensorFlow.

<!--en:7fd5ff02-->
JAX carece de un generador de números aleatorios global. Cada función aleatoria recibe una *clave* explícita (`jax.random.key(seed)`). Con `jax.random.split` se divide la clave para obtener secuencias aleatorias independientes.

<!--en:057b4195-->
Las dos ejecuciones con `seed=0` coinciden *bit a bit* tanto en cada peso como en la pérdida final. Esto ocurre porque, con los mismos pesos iniciales y los mismos datos, la aritmética determinista produce los mismos gradientes (estudiaremos el orden de las operaciones en la :numref:`subsec_deterministic_arithmetic`). Al cambiar la semilla a `1`, obtenemos otra trayectoria y otra pérdida.

<!--en:9c977d4e-->
En este ejemplo ejecutamos TensorFlow en la CPU. En una GPU, el mismo código con la misma semilla produce pérdidas iguales, aunque en algunas ejecuciones los pesos difieren en los bits menos significativos.

<!--en:6090b59f-->
### Objetos generadores

<!--en:793e7e1e-->
Cuando distintas partes del código extraen números de un único PRNG global, las extracciones de unas afectan a las demás. Basta con añadir una capa o generar un valor aleatorio adicional para imprimirlo durante la depuración. A partir de ese punto se desplaza la secuencia aleatoria y cambian a la vez, sin aviso, las particiones de entrenamiento y validación, los pesos iniciales y las máscaras de dropout. Un *objeto generador* privado mantiene una secuencia aleatoria con su propia semilla. Las extracciones de otros generadores no alteran esa secuencia.

<!--en:e1f6826f-->
Como MXNet carece de objetos generadores privados, volvemos a fijar la semilla justo antes de extraer los valores que deben repetirse en cada ejecución:

<!--en:d9fa398e-->
`torch.Generator().manual_seed(42)` crea un PRNG con su propia secuencia aleatoria. Las extracciones del generador global no la alteran:

<!--en:30e176b6-->
`tf.random.Generator.from_seed(42)` crea un PRNG con su propia secuencia aleatoria. Las extracciones del generador global no la alteran:

<!--en:1987db8e-->
En JAX, cada clave ya es un valor aislado y sin estado. Las extracciones con `key_other` nunca afectan a `key_split`:

<!--en:819be5c3-->
### Procesos de carga de datos

<!--en:d0fdb1b0-->
Cuando los cargadores de datos preparan minilotes en *procesos de carga* paralelos, el aumento aleatorio de datos puede dar lugar a dos fallos que pasan inadvertidos. Si el sistema operativo clona el proceso principal mediante `fork` y no se vuelven a fijar las semillas, todos los procesos de carga heredan exactamente el mismo estado del generador y aplican transformaciones «aleatorias» idénticas. En cambio, si cada proceso inicializa su generador a partir de la entropía del sistema operativo, nunca coincidirán dos ejecuciones.

<!--en:4c5a77d1-->
El `DataLoader` de Gluon crea cada proceso de carga como una copia del proceso principal. Todos heredan una copia idéntica del estado del generador global de NumPy, y el cargador no admite `worker_init_fn`. Para que los procesos obtengan valores distintos, inicializamos un generador para cada ejemplo con `np.random.default_rng([seed, i])` dentro de `__getitem__` (y fijamos la semilla con `np.random.seed` para controlar el orden de barajado del cargador):

<!--en:40c42393-->
`DataLoader` inicializa los generadores de PyTorch y `random` y el generador global de NumPy de cada proceso de carga a partir de `base_seed + worker_id`. Sin embargo, si el generador creado con `np.random.default_rng()` es un atributo privado del `Dataset`, cada proceso clonado hereda una copia idéntica, salvo que `worker_init_fn` lo reinicialice con `torch.utils.data.get_worker_info().seed`:

<!--en:ced52432-->
`tf.data` ejecuta hilos en paralelo dentro de un mismo proceso y admite semillas explícitas (`Dataset.shuffle(buffer_size, seed=0)`). Al usar hilos, evita el problema de duplicar el generador de números aleatorios por clonación de procesos:

<!--en:366eae85-->
En JAX, los procesos de carga reciben claves explícitas que se derivan mediante `jax.random.split(key, num_workers)` y `jax.random.fold_in(key, epoch)`. Dos procesos solo pueden compartir el estado por accidente si reciben la misma clave.

<!--en:47ae25b0-->
Si no se vuelve a fijar la semilla para cada proceso de carga o para cada ejemplo, ambos procesos producen números «aleatorios» idénticos en la primera línea. En la segunda línea, al fijar las semillas adecuadas, los dos procesos producen valores distintos y reproducibles.

<!--en:433648de-->
### La aleatoriedad como valor

<!--en:abb71f5b-->
Todos los fallos anteriores en los procesos de carga surgen porque el estado mutable del generador permanece oculto y se copia o se comparte de forma implícita. Las API funcionales de generación de números aleatorios eliminan ese estado oculto al tratar la aleatoriedad como un valor explícito. Cada función aleatoria recibe una clave. Si llamamos dos veces a la misma función con la misma clave, obtenemos los mismos números. Para obtener secuencias aleatorias independientes, dividimos las claves de forma explícita. Todavía es posible reutilizar una clave por accidente, pero esa reutilización queda a la vista en el código. A cambio, hay que pasar las claves a cada función estocástica. Una semilla global expresa ese mismo contrato de forma implícita, y los objetos generadores privados permiten aislar las secuencias de forma explícita donde haga falta.

<!--en:79286e64-->
Así funciona `jax.random` en JAX.

<!--en:5bfdcc53-->
### Dispersión entre semillas

<!--en:b09ee08c-->
Midamos ahora la dispersión entre semillas que mencionamos al principio de la sección. Entrenamos un modelo de regresión softmax (:numref:`sec_softmax_concise`) con Fashion-MNIST en una GPU durante tres épocas con cada una de las cinco semillas (de 0 a 4). En cada ejecución fijamos la semilla de todos los generadores que intervienen y devolvemos la exactitud final de validación y los pesos finales.

<!--en:0eba80b7-->
Aunque las cinco ejecuciones usan el mismo código y los mismos hiperparámetros, las exactitudes finales rondan el 81 % y la diferencia entre la mayor y la menor es de uno a cuatro puntos porcentuales. Con esa dispersión, un aumento de 0.3 puntos en una sola ejecución puede deberse por completo al azar. Las comparaciones empíricas rigurosas siempre indican la media y la dispersión de los resultados obtenidos con varias semillas.

<!--en:dfccefef-->
Para comprobar que esas diferencias se deben solo a la elección de la semilla, repetimos el entrenamiento con `seed=0` y comparamos tanto la exactitud como cada uno de los pesos con los valores de la primera ejecución:

<!--en:22f03a31-->
Al repetir el entrenamiento, obtenemos exactamente la misma exactitud de validación que en la primera ejecución. Que todos los pesos coincidan hasta el último bit depende de si la GPU suma los números de punto flotante en un orden fijo. Las semillas por sí solas no controlan ese orden (:numref:`subsec_deterministic_arithmetic`).

<!--en:a3b12252-->
En la GPU, TensorFlow calcula el gradiente del sesgo mediante una reducción en la que el orden de las sumas depende del orden de ejecución de los hilos. Como ese orden puede variar, los pesos de dos ejecuciones en GPU con la misma semilla pueden diferir en $\sim 10^{-6}$ en los bits menos significativos.

<!--en:b5c89c5b-->
## Aritmética determinista

<!--en:d65803ff-->
Fijar la semilla determina *qué* números aleatorios se obtienen en una ejecución, pero no *cómo* los combina la aritmética de punto flotante. El resultado de cada suma se redondea al valor representable más cercano. Por eso, la suma en punto flotante *no* es asociativa. Incluso si los sumandos aparecen en el mismo orden, cambiar su agrupación puede cambiar el resultado.

<!--en:8521042d-->
Bastan tres números float32 para ver el efecto con claridad. Cerca de $10^8$, la distancia entre dos números float32 consecutivos es de 8 (:numref:`sec_numerics`). Por eso, al redondear $-10^8 + 1$ volvemos a obtener $-10^8$:

<!--en:4b435b31-->
Basta con cambiar los paréntesis de lugar para que el resultado pase de `1.0` a `0.0`. En reducciones largas, la discrepancia es más sutil, pero frecuente. Al sumar un millón de números de punto flotante en orden directo y luego en orden inverso, los resultados suelen diferir en los bits menos significativos.

<!--en:53fd63a2-->
En una CPU con un número fijo de hilos, el orden de reducción suele mantenerse constante, de modo que las ejecuciones con la misma semilla dan los mismos resultados. En una GPU, miles de hilos se ejecutan en paralelo. Varios kernels rápidos acumulan resultados parciales mediante *sumas atómicas* que se efectúan en el orden en que terminan los hilos. Entre ellos están los que calculan los gradientes de los embeddings, las sumas indexadas (en inglés, scatter-add), ciertas pasadas hacia atrás de convoluciones y las reducciones. Por eso, dos ejecuciones con la misma semilla en la misma GPU pueden diferir en los bits menos significativos. La dinámica caótica de los pasos de gradiente acaba por amplificar esas diferencias hasta producir curvas de pérdida visiblemente distintas. Cada framework ofrece un modo determinista (o un kernel alternativo) que impone un orden de suma fijo, por lo general a costa de cierta velocidad. Para observar el efecto directamente en una GPU, ejecutamos dos veces seguidas una *suma indexada* que acumula un millón de números aleatorios en diez grupos.

<!--en:b25f296d-->
`MXNET_ENFORCE_DETERMINISM=1` restringe la elección de algoritmos de convolución de cuDNN, pero `npx.index_add` sigue sin ser determinista en la GPU. Si expresamos la suma indexada como una multiplicación de matrices en la que uno de los factores tiene codificación one-hot, cuBLAS efectúa la reducción en un orden fijo:

<!--en:2fa8700c-->
`torch.use_deterministic_algorithms(True)` hace que operaciones como `index_add_` usen kernels deterministas (o lanza una excepción `RuntimeError` si no existe ninguno):

<!--en:382a8f91-->
`tf.config.experimental.enable_op_determinism()` impone el uso de kernels deterministas en la GPU (por ejemplo, para `tf.math.unsorted_segment_sum`) durante el resto del proceso:

<!--en:3ca14d76-->
Al pasar `compiler_options={'xla_gpu_deterministic_ops': True}` a `jax.jit` (o al configurar `XLA_FLAGS=--xla_gpu_deterministic_ops=true`), obligamos a XLA a efectuar las reducciones de forma determinista en la GPU:

<!--en:bd0d194f-->
Con el modo determinista desactivado, ejecutamos dos veces seguidas la suma indexada en la GPU con los mismos datos. Cuando la suma de un grupo es del orden de unos cientos, los dos resultados pueden diferir en unas milésimas. Con un kernel determinista, los resultados de ambas llamadas coinciden bit a bit.

<!--en:eb43d523-->
Con esta opción activada, las operaciones aleatorias deben tener una semilla, ya que una operación que obtiene su propia semilla del sistema operativo tampoco es determinista. Podemos comprobar esta regla si eliminamos la semilla global:

<!--en:b227241b-->
La reproducibilidad bit a bit requiere mantener la misma máquina, el mismo conjunto de componentes de software y la misma configuración de hardware. Ningún framework garantiza resultados idénticos bit a bit al actualizar las bibliotecas, cambiar de arquitectura de GPU o pasar de CPU a GPU. El determinismo bit a bit es una herramienta de *depuración* que permite localizar por bisección el paso exacto en el que divergen dos ejecuciones. La reproducibilidad científica es más flexible en cuanto a los bits y más exigente en cuanto a los resultados. Una mejora real (por ejemplo, «este cambio de arquitectura mejora la exactitud») debe mantenerse al probar varias semillas. Como en la :numref:`subsec_seed_spread`, presentamos la media y la dispersión (una exactitud media de alrededor del 81 % y una diferencia de 1 a 4 puntos porcentuales entre el máximo y el mínimo). Como vimos con los formatos de 16 bits (:numref:`sec_numerics`), cualquier conclusión que se invierta al cambiar de semilla o por un redondeo en el último bit necesita pruebas más sólidas.

<!--en:7a4c3dc7-->
## Inspección de modelos con puntos de extensión

<!--en:1dab14a0-->
Poder reproducir un fallo de forma fiable confirma que existe. Queda por averiguar *dónde* se origina dentro de la red. Insertar instrucciones de impresión en el método `forward` de cada capa es engorroso. Además, resulta poco práctico con modelos de bibliotecas de terceros si queremos evitar mantener una copia modificada del código fuente. Un *punto de extensión* (en inglés, hook) es una función de devolución de llamada que registramos desde fuera del modelo. El framework la invoca automáticamente antes o después de que se ejecute una capa.

<!--en:94e3a019-->
`block.register_forward_hook(f)` hace que `f(block, inputs, output)` se ejecute dentro de `__call__` después de `forward` (con `register_forward_pre_hook`, la función se ejecuta antes).

<!--en:85a52851-->
`module.register_forward_hook(f)` hace que `f(module, inputs, output)` se ejecute dentro de `__call__` después de `forward` (si la función devuelve un tensor nuevo, este sustituye a la salida).

<!--en:0059043d-->
Keras carece de una API para registrar puntos de extensión desde fuera del modelo. Podemos construir un `tf.keras.Model` secundario que dé acceso a los tensores simbólicos intermedios de un grafo funcional o registrar los tensores dentro de un método `call` personalizado.

<!--en:93fd9ace-->
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` captura el valor que devuelve cada submódulo en una sola llamada funcional, sin modificar el código del modelo.

<!--en:110a38bd-->
![El método envolvente `__call__` funciona como un pipeline. Desde la entrada hasta la salida se ejecutan, en orden, los puntos de extensión previos, el método forward y los puntos de extensión posteriores. Las dos etapas de los puntos de extensión aparecen en naranja con trazo discontinuo y la etapa de cálculo hacia adelante, en azul con trazo continuo. Una flecha lateral conecta la etapa de los puntos de extensión posteriores con un observador que puede capturar, comprobar o modificar la salida.](../img/bg-hooks.svg)

<!--en:eadf3c9b-->
Para los ejemplos de inspección, apilamos ocho bloques residuales de anchura 64 entre una capa de 20 entradas y un cabezal de 10 salidas (:numref:`sec_model_construction`). Cada bloque calcula $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$. Usamos la inicialización de Xavier para los pesos (:numref:`subsec_xavier`) y fijamos los sesgos en cero. Dejamos la semilla sin fijar a propósito para que cada ejecución genere nuevos pesos aleatorios. Por eso, al presentar las mediciones de diagnóstico, indicamos los intervalos en los que suelen caer.

<!--en:6c29c95f-->
Las ejecuciones anteriores con semilla fija dejaron el generador global de MXNet en un estado fijo, lo que también fijaría los pesos de este modelo. Por eso, lo primero que hace la celda es reinicializar el generador con una semilla obtenida de la entropía del sistema operativo.

<!--en:9337b795-->
Las ejecuciones anteriores con semilla fija dejaron el generador global de PyTorch en un estado fijo, lo que también fijaría los pesos de este modelo. Por eso, lo primero que hace la celda es llamar a `torch.seed()` para reinicializar el generador con una semilla obtenida de la entropía del sistema operativo.

<!--en:ea90c59f-->
### Estadísticas de las activaciones

<!--en:17ec0ccf-->
En la :numref:`sec_init_param` escribimos un bucle para recorrer los bloques y medir cómo variaba con la profundidad la desviación estándar de las activaciones. Con los puntos de extensión podemos obtener exactamente el mismo perfil sin modificar el modelo. Bastan unas líneas de código y un minilote de 256 entradas extraídas de la distribución normal estándar:

<!--en:1972d24e-->
La desviación estándar de las activaciones aumenta de forma sostenida con la profundidad, tal como predice la teoría. Pasa de unos 0.7 justo después de la capa de entrada a valores que suelen estar entre 3 y 4.5 después del octavo bloque. Con la inicialización de Xavier, los pesos de la capa de entrada $20 \to 64$ tienen varianza $2/84$, de modo que la varianza de la salida es $20 \cdot 2/84 \approx 0.48$ (desviación estándar de 0.69). A continuación, cada bloque residual suma a la entrada la salida de su rama residual. La correlación entre ambas es aproximadamente nula y la varianza de la salida de la rama es la mitad de la varianza de entrada. La primera capa lineal conserva la varianza, ReLU reduce a la mitad la media de los cuadrados y la segunda capa lineal conserva esa media. Así, en cada bloque la varianza total se multiplica por $1.5$ y la desviación estándar por $\sqrt{1.5} \approx 1.22$. Tras ocho bloques obtenemos $0.69 \times 1.5^4 \approx 3.5$, un valor que cae justo en el centro de nuestras mediciones. Es el mismo análisis del crecimiento de la varianza que vimos en la :numref:`sec_init_param`, con un factor de $1.5$ en este caso en lugar del factor de $2$ de la inicialización de He. Esto explica por qué conviene reducir la escala de las proyecciones de salida en las ramas residuales profundas.

<!--en:bed2233b-->
Seguimos dos reglas para evitar fugas de memoria al usar puntos de extensión. Primero, aplicamos siempre `.detach()` a cualquier tensor que guardemos dentro de un punto de extensión. De lo contrario, todo el grafo de diferenciación automática permanece en memoria de un paso al siguiente. Segundo, al terminar la inspección, siempre desactivamos el punto de extensión mediante su identificador (`h.detach()`).

<!--en:9f53bf92-->
Seguimos dos reglas para evitar fugas de memoria al usar puntos de extensión. Primero, aplicamos siempre `.detach()` a cualquier tensor que guardemos dentro de un punto de extensión. De lo contrario, todo el grafo de diferenciación automática permanece en memoria de un paso al siguiente. Segundo, al terminar la inspección, siempre desactivamos el punto de extensión mediante su identificador (`h.remove()`).

<!--en:839d6c17-->
`probe(X)` no añade estado persistente al modelo, por lo que después no hace falta desvincular ni eliminar nada.

<!--en:d7b15839-->
`nnx.capture` no añade estado persistente al modelo, por lo que después no hace falta desvincular ni eliminar nada.

<!--en:9070aa22-->
### Detector de valores NaN

<!--en:2686433e-->
Si la pérdida de entrenamiento pasa de repente a valer NaN en el paso 40 000, la primera pregunta para diagnosticar el fallo es *¿qué capa produjo el primer valor no finito?* En cada capa hoja registramos un punto de extensión que comprueba si todos los valores de salida son finitos. Así identificamos la capa en una sola pasada hacia adelante, porque los puntos de extensión se ejecutan en el mismo orden que las capas. Para probar el detector, introducimos a propósito un NaN en uno de los pesos del tercer bloque residual (índice 3):

<!--en:bfe1cfc8-->
El punto de extensión identifica de inmediato la capa dañada del bloque 3 sin que tengamos que añadir una sola instrucción de impresión a las clases de las capas. Detectar un NaN introducido a propósito es un caso sencillo para la demostración. Ante un fallo real de entrenamiento, el detector señala el primer *síntoma*. La causa puede remontarse a varias capas antes, como ocurre cuando las activaciones crecen sin control hasta provocar un desbordamiento.

<!--en:d4ae7e59-->
### Inspección de los gradientes

<!--en:7ae18d83-->
Podemos observar la pasada hacia atrás con la misma precisión. En la pasada hacia adelante, las activaciones crecieron a lo largo de los ocho bloques residuales. ¿Crecen también los gradientes al recorrer los bloques en sentido inverso? Tomamos como pérdida la media de los cuadrados de las salidas para 256 entradas de una distribución normal estándar. Registramos la norma del gradiente respecto a la salida de cada bloque residual y las normas de los gradientes respecto a los pesos y a los sesgos de la primera capa lineal del bloque 3.

<!--en:e54545bf-->
Para inspeccionar los gradientes respecto a las salidas intermedias sin usar puntos de extensión en la pasada hacia atrás, sumamos un tensor de ceros `Z` a la salida de cada bloque y derivamos la pérdida respecto a `Z`:

<!--en:d9dc6213-->
`module.register_full_backward_hook(f)` invoca `f(module, grad_input, grad_output)` durante `backward()`. Los puntos de extensión se ejecutan en orden topológico inverso, del último bloque al primero:

<!--en:762f5296-->
`tape.gradient(loss, [acts[1:], net.trainable_variables])` calcula en una sola llamada los gradientes tanto respecto a las salidas intermedias del modelo funcional como respecto a las variables entrenables:

<!--en:32df3dcf-->
Al recorrer los bloques del octavo al primero, vemos que la norma del gradiente respecto a la salida aumenta por un factor de aproximadamente $1.2\times$ a $1.4\times$ por bloque (entre cinco y seis veces en toda la pila). Este crecimiento refleja el factor de $1.22\times$ de la pasada hacia adelante y tiene el mismo origen. En la pasada hacia atrás, cada bloque residual suma el gradiente de la rama residual al de la conexión de salto (en inglés, skip connection). Por sí sola, la norma del gradiente respecto a un parámetro aporta poca información. Al comparar estas normas a distintas profundidades o seguir su evolución de un paso de entrenamiento al siguiente, vemos de inmediato si los gradientes se desvanecen o explotan (véanse los ejercicios).

<!--en:3580cd70-->
Estas herramientas de depuración no pueden garantizar que dos máquinas distintas produzcan resultados idénticos bit a bit. Tampoco basta una sola ejecución para determinar si una mejora experimental es real. Para ello, hay que comparar las distribuciones de resultados obtenidas con varias semillas. Sin embargo, al combinar estas herramientas con checkpoints que permiten reanudar el entrenamiento (:numref:`sec_read_write`), ya podemos reproducir una ejecución hasta el momento del fallo y registrar un punto de extensión de diagnóstico para identificar la capa exacta en la que se produce.

<!--en:f37062da-->
El modelo de lenguaje de 8000 millones de parámetros con el que abrimos el capítulo sigue ocupando 32 GB en fp32. Ahora sabemos cómo lo manejan los frameworks en cada etapa. Sobre el mismo árbol de módulos construimos arquitecturas a partir de configuraciones, auditamos parámetros y búferes, inicializamos pilas profundas de capas y definimos capas y gradientes personalizados. También sobre ese árbol entrenamos con precisión mixta, guardamos checkpoints resistentes a fallos, gestionamos la memoria de la GPU e inspeccionamos el modelo en plena ejecución. Con estas herramientas ya podemos pasar a las arquitecturas que aprovechan la estructura de los datos del mundo real. Empezaremos por las redes neuronales convolucionales en el :numref:`chap_cnn`.

<!--en:30ac03ff-->
## Resumen

<!--en:36926a5c-->
Todas las decisiones aleatorias del entrenamiento (inicialización, barajado, dropout y aumento de datos) dependen de generadores de números seudoaleatorios controlados por semillas. Los objetos generadores privados o las claves explícitas impiden que otras partes del código alteren una secuencia aleatoria. La suma en punto flotante no es asociativa y, en una GPU, el orden en que los hilos ejecutan las sumas atómicas en paralelo es arbitrario. Por eso, la repetibilidad bit a bit también requiere kernels deterministas y solo se garantiza en una misma máquina con el mismo conjunto de componentes de software. El determinismo bit a bit sirve para depurar el código, mientras que las conclusiones científicas deben sostenerse con distintas semillas. Por último, los puntos de extensión de las pasadas hacia adelante y hacia atrás (o sus equivalentes en cada framework) permiten inspeccionar las escalas de las activaciones y las normas de los gradientes, así como localizar la primera aparición de un NaN, sin modificar el modelo.

<!--en:2294243a-->
## Ejercicios

<!--en:3d307450-->
1. [code] **Descomposición de la varianza en un bloque residual.** Sean $\mathbf{x}_k$, $\mathbf{b}_k$ y $\mathbf{h}_k$, respectivamente, la entrada, la salida del cuerpo y la salida del bloque $k$ de `net`. Calcule cada varianza sobre todos los elementos del tensor correspondiente. Para un solo lote, registre en cada `ResidualBlock` la varianza de $\mathbf{x}_k$ con `register_forward_pre_hook` (el punto de extensión previo recibe una tupla de argumentos, así que desempaquétela). Registre también la varianza de $\mathbf{h}_k$ con `register_forward_hook` y la de $\mathbf{b}_k$ con un punto de extensión de la pasada hacia adelante en `body`. Las desviaciones estándar de la tabla de la :numref:`subsec_activation_stats` aumentan porque cada bloque suma la salida de su cuerpo a la entrada del bloque. Mida en cada bloque hasta qué punto se cumple la igualdad

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   e indique qué término omite la ecuación.

<!--en:25edcc03-->
2. [code] **Semillas y carga de datos.** ● Amplíe `train_once` para que cargue los datos mediante el `DataLoader` de Gluon con `shuffle=True` y `num_workers=4`. Mantenga la única llamada a `mnp.random.seed(seed)` al inicio de la función. Como MXNet carece de objetos generadores, el conjunto de datos usa NumPy. Dentro de `__getitem__`, se añade a cada ejemplo ruido que se extrae de un objeto `np.random.default_rng()` creado en el constructor del conjunto de datos.
    1. Prediga si dos ejecuciones con la misma semilla coincidirán en el orden de barajado y en el ruido. Prediga también si los cuatro procesos de carga generarán el mismo ruido. Justifique cada predicción según el origen de los valores aleatorios y compruebe las tres.
    1. Fije la semilla del ruido a partir del índice del ejemplo, como en esta sección. Fije el orden de barajado y compruebe que ahora dos ejecuciones coinciden. Así, cada ejemplo recibe el mismo ruido en todas las épocas, lo que anula el propósito del aumento de datos. Cambie la forma de fijar la semilla para que el ruido varíe de una época a otra y siga siendo reproducible de una ejecución a otra.

<!--en:e3708223-->
3. [code] **Monitor de divergencia.** ● Adapte la comprobación de valores finitos de la :numref:`subsec_nan_finder` para que se ejecute en cada paso del entrenamiento. Vuelva a construir `net` y entrénela con SGD y una tasa de aprendizaje de 1. Use como pérdida el error cuadrático medio entre la salida y los valores objetivo extraídos de la distribución normal estándar. Use un único lote fijo de 256 entradas extraídas de la distribución normal estándar. Indique en qué paso aparece por primera vez un valor no finito en la salida de alguna capa y cuál es la primera capa, en orden de profundidad, que lo produce en ese paso. Compruebe también la pérdida en cada paso e indique si deja de ser finita antes de que aparezca un valor no finito en la salida de alguna capa.

<!--en:c6c3cc80-->
4. [code] **Normas de los gradientes.** ● Vuelva a construir `net` y multiplique por 3 la matriz de pesos de cada capa `Dense` de los bloques residuales. Para un lote fijo, use como pérdida la media de los cuadrados de los elementos de la salida.
    1. Calcule la norma del gradiente respecto a la salida de cada bloque como en esta sección. A partir de `net.collect_params()`, calcule también la norma del gradiente respecto al conjunto de parámetros de cada bloque. Represente ambas familias de normas en función de la profundidad.
    1. Exprese el gradiente respecto a la matriz de pesos de una capa lineal en función de la entrada de la capa y del gradiente respecto a su salida. Use esta expresión para explicar por qué las dos familias de normas varían de manera distinta con la profundidad. Indique cuál conviene vigilar para detectar un crecimiento explosivo de la señal en la pasada hacia atrás.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:495717cf-->
1. [code] **Descomposición de la varianza en un bloque residual.** Sean $\mathbf{x}_k$, $\mathbf{b}_k$ y $\mathbf{h}_k$, respectivamente, la entrada, la salida del cuerpo y la salida del bloque $k$. Calcule cada varianza sobre todos los elementos del tensor correspondiente. Para un solo lote, registre en cada `ResidualBlock` la varianza de $\mathbf{x}_k$ con `register_forward_pre_hook` (el punto de extensión previo recibe una tupla de argumentos, así que desempaquétela). Registre también la varianza de $\mathbf{h}_k$ con un punto de extensión de la pasada hacia adelante en el bloque y la de $\mathbf{b}_k$ con otro en `body`. Las desviaciones estándar de la tabla de la :numref:`subsec_activation_stats` aumentan porque cada bloque suma la salida de su cuerpo a la entrada del bloque. Mida en cada bloque hasta qué punto se cumple la igualdad

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   e indique qué término omite la ecuación.

<!--en:3bf3b774-->
2. [code] **Semillas y carga de datos.** ● Amplíe `train_once` para que cargue los datos mediante un `DataLoader` con `shuffle=True` y `num_workers=4`. Mantenga la única llamada a `torch.manual_seed(seed)` al inicio de la función. Dentro de `__getitem__`, se añade a cada ejemplo ruido que se extrae de un objeto `np.random.default_rng()` creado en el constructor del conjunto de datos. Ejecute el código como un script independiente. Los procesos de carga que se inician con `spawn`, el método predeterminado en macOS y Windows, no pueden importar una clase de conjunto de datos definida en un cuaderno de Jupyter.
    1. Prediga si dos ejecuciones con la misma semilla coincidirán en el orden de barajado y en el ruido. Prediga también si los cuatro procesos de carga generarán el mismo ruido. Justifique cada predicción según el origen de los valores aleatorios y compruebe las tres.
    1. Añada al cargador la función `seed_worker` de esta sección y un `generator` con una semilla fija. Compruebe que ahora dos ejecuciones coinciden y que los procesos de carga generan ruidos distintos. ¿Recibe un ejemplo el mismo ruido en la segunda época que en la primera? Explique la respuesta según el momento en que el cargador extrae la semilla base y llama al inicializador.

    *Adaptado de la documentación de PyTorch, [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading).*

<!--en:e3708223-2-->
3. [code] **Monitor de divergencia.** ● Adapte la comprobación de valores finitos de la :numref:`subsec_nan_finder` para que se ejecute en cada paso del entrenamiento. Vuelva a construir `net` y entrénela con SGD y una tasa de aprendizaje de 1. Use como pérdida el error cuadrático medio entre la salida y los valores objetivo extraídos de la distribución normal estándar. Use un único lote fijo de 256 entradas extraídas de la distribución normal estándar. Indique en qué paso aparece por primera vez un valor no finito en la salida de alguna capa y cuál es la primera capa, en orden de profundidad, que lo produce en ese paso. Compruebe también la pérdida en cada paso e indique si deja de ser finita antes de que aparezca un valor no finito en la salida de alguna capa.

<!--en:3edb5371-->
4. [code] **Normas de los gradientes.** ● Vuelva a construir `net` y multiplique por 3 la matriz de pesos de cada capa lineal de los bloques residuales. Para un lote fijo, use como pérdida la media de los cuadrados de los elementos de la salida.
    1. Registre la norma del gradiente respecto a la salida de cada bloque como en esta sección. Tras la pasada hacia atrás, calcule la norma del gradiente respecto al conjunto de parámetros de cada bloque. Represente ambas familias de normas en función de la profundidad.
    1. Exprese el gradiente respecto a la matriz de pesos de una capa lineal en función de la entrada de la capa y del gradiente respecto a su salida. Use esta expresión para explicar por qué las dos familias de normas varían de manera distinta con la profundidad. Indique cuál conviene vigilar para detectar un crecimiento explosivo de la señal en la pasada hacia atrás.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:1ef20436-->
1. [code] **Descomposición de la varianza en un bloque residual.** Redefina `call` en `ResidualBlock` para que guarde la varianza de la entrada del bloque, la de la salida de su cuerpo y la de la salida del bloque. Construya un nuevo modelo `Checked` y ejecútelo con un solo lote. Sean $\mathbf{x}_k$, $\mathbf{b}_k$ y $\mathbf{h}_k$, respectivamente, esos tres tensores en el bloque $k$. Calcule cada varianza sobre todos los elementos del tensor correspondiente. Las desviaciones estándar de la tabla de la :numref:`subsec_activation_stats` aumentan porque cada bloque suma la salida de su cuerpo a la entrada del bloque. Mida en cada bloque hasta qué punto se cumple la igualdad

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   e indique qué término omite la ecuación.

<!--en:46d521a5-->
2. [code] **Semillas y carga de datos.** ● Trabaje en un proceso nuevo, porque en esta sección ya se llamó a `enable_op_determinism` y su efecto no se puede revertir. Construya un pipeline de `tf.data` a partir de `Dataset.range(64)`. Use `shuffle(64, seed=0)` para barajar los elementos y añada ruido a cada uno en un `map` con `num_parallel_calls=4`. Inicie cada ejecución con `tf.keras.utils.set_random_seed(0)`.
    1. Genere el ruido con el generador global de NumPy mediante `tf.numpy_function`. Prediga si dos ejecuciones asignarán el mismo ruido al mismo elemento con la configuración predeterminada `deterministic=True`. Justifique la predicción según el origen de la aleatoriedad y compruébela en cinco ejecuciones.
    1. Repita la serie de cinco ejecuciones dos veces más. En la primera serie, llame a `tf.config.experimental.enable_op_determinism()` al inicio del programa. En la segunda, omita esa llamada y genere el ruido con `tf.random.stateless_normal` a partir de una semilla derivada del valor del elemento. Explique el resultado de cada serie.

<!--en:8f0cfda3-->
3. [code] **Monitor de divergencia.** ● Adapte la comprobación de valores finitos de la :numref:`subsec_nan_finder` para que se ejecute en cada paso del entrenamiento. Vuelva a construir el modelo `Checked` y entrénelo con SGD y una tasa de aprendizaje de 1. Use como pérdida el error cuadrático medio entre la salida y los valores objetivo extraídos de la distribución normal estándar. Use un único lote fijo de 256 entradas extraídas de la distribución normal estándar. Indique en qué paso aparece por primera vez un valor no finito en la salida de alguna capa y cuál es la primera capa, en orden de profundidad, que lo produce en ese paso. Compruebe también la pérdida en cada paso e indique si deja de ser finita antes de que aparezca un valor no finito en la salida de alguna capa.

<!--en:8dcf6dd6-->
4. [code] **Normas de los gradientes.** ● Vuelva a construir `net` y multiplique por 3 la matriz de pesos de cada capa `Dense` de los bloques residuales. Para un lote fijo, use como pérdida la media de los cuadrados de los elementos de la salida.
    1. Calcule la norma del gradiente respecto a la salida de cada bloque como en esta sección. A partir de los gradientes de las variables entrenables, calcule también la norma del gradiente respecto al conjunto de parámetros de cada bloque. Represente ambas familias de normas en función de la profundidad.
    1. Exprese el gradiente respecto a la matriz de pesos de una capa lineal en función de la entrada de la capa y del gradiente respecto a su salida. Use esta expresión para explicar por qué las dos familias de normas varían de manera distinta con la profundidad. Indique cuál conviene vigilar para detectar un crecimiento explosivo de la señal en la pasada hacia atrás.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:5da3ef2e-->
1. [code] **Descomposición de la varianza en un bloque residual.** Sean $\mathbf{x}_k$, $\mathbf{b}_k$ y $\mathbf{h}_k$, respectivamente, la entrada, la salida del cuerpo y la salida del bloque $k$. Calcule cada varianza sobre todos los elementos del tensor correspondiente. Registre la salida de cada capa y la del cuerpo de cada bloque mediante una sola llamada a `nnx.capture` con `method_outputs=nnx.Intermediate`. La entrada del bloque $k$ es la salida de la capa anterior. Las desviaciones estándar de la tabla de la :numref:`subsec_activation_stats` aumentan porque cada bloque suma la salida de su cuerpo a la entrada del bloque. Mida en cada bloque hasta qué punto se cumple la igualdad

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   e indique qué término omite la ecuación.

<!--en:58d803dc-->
2. [code] **Semillas y carga de datos.** ● Simule en Python puro una canalización de entrada con cuatro procesos de carga. Divida un conjunto de datos de 64 ejemplos con 20 características cada uno en cuatro fragmentos, uno por proceso. Haga que cada proceso añada ruido gaussiano a sus ejemplos con `jax.random.normal`.
    1. Para obtener las claves del ruido, divida una clave base con `jax.random.split(key, 4)` de modo que cada proceso reciba su propia clave. Incorpore a cada clave el número de época con `jax.random.fold_in`. Compruebe que dos ejecuciones con la misma clave base producen el mismo ruido. Reduzca después a dos el número de procesos y compruebe si cada ejemplo sigue recibiendo el mismo ruido.
    1. Obtenga ahora la clave de cada ejemplo de otra forma. Incorpore a la clave base el número de época y, a la clave resultante, el índice del ejemplo. Repita ambas comprobaciones y explique con cuál de los dos métodos el ruido de cada ejemplo es independiente de cómo se repartan los ejemplos entre los procesos de carga.

<!--en:e3708223-3-->
3. [code] **Monitor de divergencia.** ● Adapte la comprobación de valores finitos de la :numref:`subsec_nan_finder` para que se ejecute en cada paso del entrenamiento. Vuelva a construir `net` y entrénela con SGD y una tasa de aprendizaje de 1. Use como pérdida el error cuadrático medio entre la salida y los valores objetivo extraídos de la distribución normal estándar. Use un único lote fijo de 256 entradas extraídas de la distribución normal estándar. Indique en qué paso aparece por primera vez un valor no finito en la salida de alguna capa y cuál es la primera capa, en orden de profundidad, que lo produce en ese paso. Compruebe también la pérdida en cada paso e indique si deja de ser finita antes de que aparezca un valor no finito en la salida de alguna capa.

<!--en:3864c825-->
4. [code] **Normas de los gradientes.** ● Vuelva a construir `net` y multiplique por 3 la matriz de pesos de cada capa lineal de los bloques residuales. Para un lote fijo, use como pérdida la media de los cuadrados de los elementos de la salida.
    1. Calcule la norma del gradiente respecto a la salida de cada bloque como en esta sección. A partir del árbol que devuelve `nnx.grad`, calcule también la norma del gradiente respecto al conjunto de parámetros de cada bloque. Represente ambas familias de normas en función de la profundidad.
    1. Exprese el gradiente respecto a la matriz de pesos de una capa lineal en función de la entrada de la capa y del gradiente respecto a su salida. Use esta expresión para explicar por qué las dos familias de normas varían de manera distinta con la profundidad. Indique cuál conviene vigilar para detectar un crecimiento explosivo de la señal en la pasada hacia atrás.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:62210101-->
[Discusiones](https://d2l.discourse.group/t/36759)

<!--en:85e9f461-->
Reproducibilidad, depuración e inspección de modelos<br>**Semillas y claves de PRNG · procesos de carga de datos · sumas atómicas no asociativas en GPU · puntos de extensión en las pasadas hacia adelante y hacia atrás**

<!--en:8be70322-->
::: {.slide title="Por qué la reproducibilidad y la inspección de modelos van de la mano"}

<!--en:bd549f17-->
[Validez científica frente a búsqueda de fallos]{.kicker}

<!--en:4f5024a3-->
- **¿Es real una mejora de 0.3 puntos en la exactitud o es ruido aleatorio?** En cinco ejecuciones de *exactamente el mismo* script de entrenamiento con Fashion-MNIST, solo cambia la semilla aleatoria y la diferencia entre la exactitud máxima y la mínima es de $1\text{--}4$ puntos porcentuales.

<!--en:fdc66a5a-->
- **¿Por qué la pérdida pasó a valer `NaN` en el paso 40 000?** Para depurar un fallo que ocurre tan avanzado el entrenamiento, hay que reproducir la trayectoria exacta e inspeccionar las activaciones y los gradientes de las capas con puntos de extensión que no requieren modificar el modelo.

<!--en:004f2dfe-->
::: {.slide title="Fuentes de aleatoriedad en un pipeline de aprendizaje profundo"}

<!--en:26be0852-->
[Cinco fuentes de aleatoriedad]{.kicker}

<!--en:0f1d1f3b-->
- **Aleatoriedad del modelo y de las capas:** Inicialización de pesos ($\mathbf{W}_0$) y máscaras estocásticas en la pasada hacia adelante (dropout $\boldsymbol{\xi}_j$)

<!--en:cd7f5dd4-->
- **Aleatoriedad de los datos y de los procesos de carga:** Barajado de minilotes en cada época, transformaciones aleatorias de aumento de datos y procesos de carga creados por bifurcación (todos heredan el mismo estado del generador de números aleatorios de NumPy salvo que se fije una nueva semilla para cada proceso)

<!--en:84402ff4-->
::: {.slide title="Reproducción bit a bit de una trayectoria de entrenamiento con semillas fijas" except="tensorflow"}

<!--en:82b483f9-->
[Semillas globales frente a claves explícitas]{.kicker}

<!--en:3fce1fb4-->
En este ejemplo, al fijar la semilla de cada PRNG que usa el bucle, dos ejecuciones con `seed=0` producen pérdidas y pesos idénticos hasta el último bit:

<!--en:466a80ed-->
- **Alcance de la semilla:** Fijar la semilla del framework **no** fija la de `random` de Python ni la de `np.random` de NumPy. Si el conjunto de datos usa NumPy, fijar también su semilla de forma explícita.

<!--en:18e48e18-->
::: {.slide title="Reproducción bit a bit de una trayectoria de entrenamiento con semillas fijas" only="tensorflow"}

<!--en:82b483f9-2-->
[Semillas globales frente a claves explícitas]{.kicker}

<!--en:3fce1fb4-2-->
En este ejemplo en la CPU, al fijar la semilla de cada PRNG que usa el bucle, dos ejecuciones con `seed=0` producen pérdidas y pesos idénticos hasta el último bit:

<!--en:e7c619d6-->
- **Alcance de la semilla:** `tf.keras.utils.set_random_seed` fija a la vez las semillas de `random` de Python, de `np.random` de NumPy y de TensorFlow. Por sí sola, la llamada a `tf.random.set_seed` solo fija la de TensorFlow.

<!--en:b5aa835d-->
::: {.slide title="Objetos generadores privados para evitar el acoplamiento entre secuencias aleatorias"}

<!--en:f364e56d-->
[Aislamiento de secuencias aleatorias]{.kicker}

<!--en:6f3d7085-->
- Un **objeto generador** privado (o una clave obtenida por división) aísla una secuencia aleatoria. Así, una llamada de depuración que extraiga valores de otra secuencia no altera los pesos ni los lotes posteriores:

<!--en:58685406-->
::: {.slide title="Duplicación del estado del generador al crear procesos de carga con fork en DataLoader" only="pytorch,mxnet"}

<!--en:b4aa8ff4-->
[Por qué los procesos de carga creados con fork generan los mismos números aleatorios]{.kicker}

<!--en:7301e811-->
Cuando un `DataLoader` crea `num_workers=2` procesos mediante `fork` del sistema operativo, cada proceso de carga hereda una copia idéntica de cualquier atributo del conjunto de datos creado con `np.random.default_rng()`:

<!--en:afbee469-->
- **Lotes idénticos en ambos procesos de carga (fila 1):** Si no se vuelve a fijar la semilla en cada proceso, los procesos 0 y 1 generan exactamente los mismos números «aleatorios». Por eso los dos lotes de la primera línea son idénticos.

<!--en:6c6a6905-->
- **Solución (fila 2):** En PyTorch, volver a fijar la semilla del generador de cada proceso de carga dentro de `worker_init_fn` con `get_worker_info().seed`. Otra opción, aplicable también en Gluon, es fijar la semilla de cada ejemplo a partir de su índice con `[base_seed, i]`.

<!--en:28be3484-->
::: {.slide title="Barajado determinista en pipelines de datos con varios hilos" only="tensorflow"}

<!--en:09dc5457-->
[Semillas en pipelines de tf.data]{.kicker}

<!--en:a3ebe9f9-->
- En TensorFlow, `tf.data` ejecuta hilos de carga en paralelo dentro de un mismo proceso y acepta una semilla explícita con `seed=` en `.shuffle(buffer_size, seed=0)`:

<!--en:d5aafd68-->
::: {.slide title="Las claves explícitas del PRNG eliminan el estado oculto de los procesos de carga" only="jax"}

<!--en:a41ade9b-->
[La aleatoriedad como valor puro]{.kicker}

<!--en:16ad29af-->
- **Claves funcionales sin estado:** En JAX, `jax.random.normal(key, shape)` es una función pura. Para una forma dada, `key` determina el resultado.

<!--en:e9d84f5c-->
- **Secuencias aleatorias independientes para cada proceso de carga:** Se asigna a cada proceso una clave distinta. Para ello, se divide la clave base con `jax.random.split(base_key, num_workers)` o se incorpora el índice de cada proceso a la clave con `jax.random.fold_in(base_key, idx)`. Así se evita duplicar una secuencia por accidente.

<!--en:a26ddd2f-->
::: {.slide title="Medición de la dispersión entre semillas en cinco ejecuciones"}

<!--en:866c5107-->
[Reproducibilidad estadística]{.kicker}

<!--en:fa09763d-->
Al entrenar un modelo de regresión softmax con Fashion-MNIST durante 3 épocas con cada una de las cinco semillas (`0..4`), sin variar el código ni los hiperparámetros, se observa cuánto varían los resultados de la optimización estocástica:

<!--en:ace2554f-->
- **Nunca confiar en una diferencia observada con una sola semilla:** La diferencia entre la mayor y la menor exactitud final de validación es de $1\text{--}4$ puntos porcentuales. Presentar siempre la **media $\pm$ desviación estándar** de los resultados con varias semillas.

<!--en:f97b51cf-->
::: {.slide title="Por qué la suma en punto flotante no es asociativa"}

<!--en:227aefdc-->
[El efecto del redondeo]{.kicker}

<!--en:41b09298-->
- Como cada suma en punto flotante redondea el resultado al valor representable más cercano, puede ocurrir que $(a + b) + c \neq a + (b + c)$:

<!--en:195b0ccd-->
- **Absorción en $10^8$:** Cerca de $10^8$, la distancia entre dos números `float32` consecutivos es $8.0$. Por eso $10^8 + (-10^8 + 1.0) = 0.0$, mientras que $(10^8 - 10^8) + 1.0 = 1.0$.

<!--en:e40de096-->
::: {.slide title="Reducciones atómicas en GPU y activación de kernels deterministas"}

<!--en:7bf655ce-->
[Por qué divergen las ejecuciones en GPU con la misma semilla]{.kicker}

<!--en:81fab9ba-->
En una GPU, miles de hilos acumulan sumas parciales por grupos mediante **sumas atómicas**. En `scatter_add`, en `index_add_`, en las pasadas hacia atrás de las capas de embedding y en las convoluciones, los hilos que contribuyen a un mismo grupo actualizan su acumulador en el orden en que terminan:

<!--en:e52aa650-->
- **Activación del determinismo bit a bit en GPU:** Al activar los kernels deterministas se impone un árbol de reducción fijo. Así, dos ejecuciones consecutivas en la GPU coinciden bit a bit.

<!--en:8664cc57-->
::: {.slide title="Determinismo bit a bit frente a reproducibilidad científica"}

<!--en:ce624784-->
[Alcance de la repetibilidad bit a bit]{.kicker}

<!--en:51ff27ba-->
- **El determinismo bit a bit permite depurar fallos localmente:** Garantiza resultados idénticos bit a bit en **una misma máquina, con la misma arquitectura de GPU y la misma versión de la biblioteca**. Así se puede localizar por bisección el paso exacto en que aparece un fallo o un `NaN`.

<!--en:9e71e198-->
- **La reproducibilidad científica es estadística:** Las mejoras reales de un modelo deben mantenerse con distintas semillas aleatorias ($N \ge 5$) y ante pequeños cambios en la agrupación de las operaciones de punto flotante al cambiar de hardware.

<!--en:c48b7b58-->
::: {.slide title="Inspección de modelos sin modificarlos mediante puntos de extensión"}

<!--en:e00a8fa3-->
[Observación de las capas desde fuera]{.kicker}

<!--en:45516778-->
Al depurar una red profunda, resulta engorroso editar el método `forward` de cada capa para añadir instrucciones `print`. En un modelo de una biblioteca de terceros cuyo código no se puede modificar, ni siquiera es posible. Los **puntos de extensión** se registran desde fuera y `__call__` los invoca antes o después de ejecutar cada submódulo:

<!--en:471c5590-->
- **Pipeline en torno a `forward`:** Al llamar a `net(X)`, se invocan los puntos de extensión previos registrados, se ejecuta `forward(X)` y se pasa `(module, inputs, output)` a los puntos de extensión registrados para después de la pasada hacia adelante.

<!--en:a372e4ec-->
::: {.slide title="Construcción de una pila de 8 bloques residuales para su inspección"}

<!--en:e829c7c5-->
[Pila residual con inicialización de Xavier sin reescalar]{.kicker}

<!--en:eb11f34b-->
- Se construye un MLP de 8 bloques residuales ($20 \to 64 \to 8\text{ blocks of width } 64 \to 10$). Los pesos se inicializan con la distribución uniforme de Xavier y los sesgos se fijan en cero.

<!--en:5fa35b14-->
::: {.slide title="La pila de 8 bloques residuales en código"}

<!--en:e829c7c5-2-->
[Pila residual con inicialización de Xavier sin reescalar]{.kicker}

<!--en:3a3c44c9-->
::: {.slide title="Perfil de la desviación estándar de las activaciones por capa"}

<!--en:c53f9012-->
[Diagnóstico con puntos de extensión en la pasada hacia adelante]{.kicker}

<!--en:2bbaf4b9-->
Con un punto de extensión de la pasada hacia adelante en cada módulo de primer nivel, basta una sola pasada con 256 entradas de la distribución normal estándar para medir cómo crece la desviación estándar de las activaciones a lo largo de las 10 capas:

<!--en:db1b7ed0-->
- **Crecimiento sostenido de un bloque al siguiente:** La desviación estándar de la salida parte de $\approx 0.7$ tras la capa de entrada de $20 \to 64$ y aumenta de forma sostenida hasta $\approx 3.2\text{--}4.5$ tras el octavo bloque residual.

<!--en:02967725-->
- **Sin cambios en el modelo:** Al capturar las salidas intermedias desde fuera del modelo, se registra la escala de salida de cada bloque sin modificar las definiciones de las capas.

<!--en:6f6cf73d-->
::: {.slide title="Por qué la desviación estándar se multiplica por √1.5 ≈ 1.22 en cada bloque residual con inicialización de Xavier"}

<!--en:3d6d2933-->
[Verificación analítica de las mediciones obtenidas con puntos de extensión]{.kicker}

<!--en:cdfc798c-->
- **Por qué el cuerpo del bloque aporta $\frac{1}{2}\text{Var}[\mathbf{x}_k]$:** La primera capa de $64 \to 64$ con inicialización de Xavier conserva la varianza ($1\times$), ReLU reduce a la mitad la media de los cuadrados ($\frac{1}{2}\times$) y la segunda capa con inicialización de Xavier conserva esa mitad ($\frac{1}{2}\times$).

<!--en:8f638193-->
- **Concordancia con las mediciones de los puntos de extensión:** Si la desviación estándar inicial es $\approx 0.69$ y se multiplica por $\sqrt{1.5} \approx 1.225$ en cada uno de los 8 bloques, se predice un valor final de $0.69 \times 1.5^4 \approx 3.5$.

<!--en:37f9a4f5-->
::: {.slide title="Dos reglas de oro para evitar fugas de memoria al usar puntos de extensión" only="pytorch,mxnet"}

<!--en:895e3c36-->
[Prevención de fugas de memoria en la diferenciación automática]{.kicker}

<!--en:7b218dd3-->
1. **Aplicar siempre `.detach()` a los tensores antes de guardarlos (o extraer los escalares con `.item()`):** Si se añade el tensor de activación `output` directamente a una lista de Python mientras sigue vinculado al grafo, todo el grafo de cálculo de la pasada hacia atrás permanece en la memoria de la GPU de un paso al siguiente.

<!--en:1bc33552-->
2. **Retirar siempre los puntos de extensión al terminar mediante sus identificadores (`h.remove()` / `h.detach()`):** Anular el registro de las funciones de devolución de llamada dentro de un bloque `finally` para que dejen de ejecutarse en las siguientes pasadas hacia adelante.

<!--en:050aae61-->
::: {.slide title="Identificación de la primera capa que produce un NaN en una sola pasada hacia adelante"}

<!--en:fc2b1478-->
[Detección automática de NaN]{.kicker}

<!--en:79a88a35-->
En la pasada hacia adelante, los puntos de extensión se activan en el orden exacto en que se ejecutan las capas. Si se comprueba en cada capa hoja que todos los valores de salida sean finitos (`isfinite(output).all()`), la ejecución se detiene en cuanto falla la comprobación y se indica la primera capa que produce `inf` o `NaN`:

<!--en:b284d278-->
::: {.slide title="Normas de los gradientes por bloque en la pasada hacia atrás"}

<!--en:a287f550-->
[Puntos de extensión de la pasada hacia atrás y flujo del gradiente]{.kicker}

<!--en:1cf206ab-->
Al inspeccionar la norma del gradiente en la salida de cada bloque residual durante la retropropagación, se observa el mismo patrón de crecimiento que en las activaciones de la pasada hacia adelante, pero en sentido inverso:

<!--en:5e0d0375-->
- **Amplificación en la pasada hacia atrás ($\times 1.2\text{--}1.4$ por bloque):** En cada bloque residual, la matriz jacobiana de la rama se suma a la de la conexión de salto. Por eso, la norma del gradiente respecto a la salida aumenta por un factor de $5\text{--}6\times$ al recorrer los bloques del 8 al 1.

<!--en:0ee8c46f-->
::: {.slide title="Repaso de conceptos: determinismo, crecimiento de la varianza y puntos de extensión"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:50a73e0a-->
Tres preguntas para poner a prueba la capacidad de diagnóstico:

<!--en:1daec1f8-->
1. Un script de entrenamiento fija en `0` la semilla del PRNG del framework al inicio. En el método `__getitem__` del conjunto de datos se añade ruido gaussiano con el generador que se crea mediante `self.rng = np.random.default_rng()` en `__init__`. ¿Coincidirán dos ejecuciones de un solo proceso? ¿Qué ocurre con 4 procesos de carga de datos creados mediante `fork`?

<!--en:bcceb214-->
2. En la pila de bloques residuales con inicialización de Xavier, la desviación estándar de las activaciones aumenta por un factor de $\sqrt{1.5} \approx 1.225$ en cada bloque. ¿Cuántos bloques $k$ hacen falta para que la desviación estándar supere $100\times$ el valor que tenía a la salida de la capa de entrada?

<!--en:86d9f588-->
3. ¿Qué ocurre con la memoria de la GPU durante el entrenamiento si un punto de extensión de la pasada hacia adelante ejecuta `history.append(output)` en cada paso sin llamar a `.detach()`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:9de27530-->
1. **Las ejecuciones de un solo proceso difieren** porque `np.random.default_rng()` obtiene entropía nueva del sistema operativo sin usar la semilla del framework. **Si se crean 4 procesos de carga por bifurcación, los 4 heredan copias idénticas** de `self.rng` y aplican el mismo ruido.

<!--en:b49f938b-->
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$ (23 bloques).**

<!--en:ac6ecb24-->
3. **Fallo por falta de memoria (OOM):** Mientras `output` siga en `history`, permanecen en memoria ese tensor de activación y los nodos del grafo de diferenciación automática a los que sigue vinculado.

<!--en:777330a2-->
::: {.slide title="Resumen: reproducibilidad, depuración e inspección"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:27af68a7-->
- **Semillas de los PRNG y estadísticas:** Fijar las semillas del framework, de NumPy, de `random` de Python y de los procesos de carga de datos. Presentar la media $\pm$ desviación estándar de los resultados con $N \ge 5$ semillas.

<!--en:84835d37-->
- **Determinismo bit a bit:** Activar los kernels deterministas de la GPU para sustituir las sumas atómicas paralelas no asociativas por reducciones en un orden fijo al localizar un fallo por bisección.

<!--en:3ea0da55-->
- **Puntos de extensión durante la ejecución:** Capturar desde fuera del modelo las activaciones de la pasada hacia adelante y los gradientes de la pasada hacia atrás para medir sus escalas por capa y detectar la primera capa que produce `NaN`. Desvincular del grafo los tensores que se guardan y retirar los puntos de extensión mediante sus identificadores al terminar.
