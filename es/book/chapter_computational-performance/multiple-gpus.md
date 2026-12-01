<!--en:59c23e2b-->
# Fundamentos del entrenamiento con varias GPU

<!--en:05736597-->
Hasta ahora, cada ejecución de entrenamiento ha usado una sola GPU, aunque la estación de trabajo donde compilamos el libro tiene cuatro. La forma más sencilla de usar las $k$ GPU es el *paralelismo de datos*. Cada GPU recibe una réplica completa del modelo y una fracción $1/k$ de cada minilote (en inglés, minibatch). Sumamos los gradientes de todas las GPU mediante una operación *allreduce* y aplicamos la misma actualización de parámetros en cada tarjeta.

<!--en:a71dde4f-->
En nuestra estación de trabajo, las GPU se comunican por PCIe 4.0 a través de la DRAM del sistema anfitrión (véase la :numref:`subsec_hw-interconnects`). Esto limita cada enlace a un ancho de banda nominal de 32 GB/s. La memoria de la propia tarjeta ofrece cerca de $30\times$ ese ancho de banda, con 1 TB/s. Una segunda GPU puede acortar un paso solo si el tiempo de cálculo que ahorra supera el tiempo adicional que requieren el intercambio de gradientes y el envío de operaciones desde el anfitrión. En esta sección implementamos a mano el paralelismo de datos y deducimos el algoritmo de *allreduce en anillo* que usan las bibliotecas de comunicación colectiva. También construimos un modelo de costo que predice la duración de un paso con varias GPU a partir de constantes que medimos por separado. Ponemos a prueba el modelo al entrenar LeNet en Fashion-MNIST. Los pasos son tan breves que dejan ver con claridad los costos fijos de envío desde el anfitrión y de comunicación.

<!--en:6f57d25f-->
En PyTorch también activamos la multiplicación de matrices en tf32 y la selección automática del algoritmo de convolución en cuDNN para que los kernels que operan con formas fijas alcancen su velocidad en régimen estacionario:

<!--en:6bd38a5b-->
## Tres formas de repartir el trabajo

<!--en:abd15161-->
Hay tres formas básicas de distribuir un modelo y su minilote entre varios dispositivos (véase la :numref:`fig_splitting`):

<!--en:80373bdc-->
* El **paralelismo de datos** replica el modelo en cada dispositivo, reparte el minilote entre los dispositivos y suma los gradientes una vez por paso. Sirve para cualquier modelo que quepa en una sola GPU, aunque cada dispositivo sigue almacenando los $16N$ bytes del estado de entrenamiento de Adam en fp32 (véase la :numref:`sec_memory_precision`).

<!--en:b0c529d2-->
* El **paralelismo de pipeline** reparte las capas en etapas asignadas a distintos dispositivos. En los límites entre etapas, las activaciones pasan hacia adelante y los gradientes hacia atrás (ejercicio :exref:`ex_mg-pipeline`).

<!--en:81c691df-->
* El **paralelismo de tensores** reparte cada matriz de pesos entre los dispositivos, como se hizo con AlexNet en dos GPU de 3 GB en 2012 :cite:`Krizhevsky.Sutskever.Hinton.2012`. Los dispositivos se comunican varias veces por capa (ejercicio :exref:`ex_mgp-tensor` de la :numref:`sec_sharding`).

<!--en:10cc3507-->
![Tres formas de distribuir un modelo entre dos dispositivos. Las celdas de cada dispositivo tienen un color propio. En el paralelismo de datos se replica el modelo y se divide el lote. En el paralelismo de pipeline se reparten las capas por etapas. En el paralelismo de tensores se divide la anchura de cada capa.](../img/mdl-perf-splitting.svg)

<!--en:5b69a774-->
## Implementación a mano del paralelismo de datos

<!--en:3dd20e5e-->
Un paso con paralelismo de datos en $k$ dispositivos consta de cuatro etapas (véase la :numref:`fig_data_parallel`). Primero dividimos el minilote en $k$ fragmentos iguales. Luego calculamos el gradiente de cada fragmento en su dispositivo. A continuación, sumamos los $k$ gradientes mediante una operación allreduce para que cada dispositivo tenga la suma. Por último, aplicamos la misma actualización de parámetros en todos los dispositivos. Como todas las réplicas parten de parámetros idénticos y aplican actualizaciones idénticas, se mantienen sincronizadas sin necesidad de volver a copiar los pesos.

<!--en:e294a3f3-->
![Un paso con paralelismo de datos en dos GPU. Se divide el minilote y se ejecutan las mismas pasadas hacia adelante y hacia atrás en cada réplica. Luego se suman los gradientes mediante una operación allreduce y se aplica la misma actualización en ambas GPU.](../img/mdl-perf-data-parallel.svg)

<!--en:be48cf4e-->
### El modelo y los datos

<!--en:4cdae828-->
Implementamos LeNet (véase la :numref:`sec_lenet`) con activaciones ReLU e inicialización de He. La función recibe una lista explícita de tensores de parámetros para que se vea cada copia entre dispositivos. Los 61 706 parámetros en fp32 ocupan 247 KB y las 60 000 imágenes de entrenamiento de Fashion-MNIST ocupan 188 MB. Como el conjunto de datos es pequeño, podemos guardar una copia en cada GPU. Así, la carga de datos desde el anfitrión queda fuera de todas las mediciones de tiempo.

<!--en:707c5cc7-->
Comprobamos que hay al menos dos GPU disponibles y copiamos la partición de entrenamiento de Fashion-MNIST en ambos dispositivos (`train_data`). Generamos una sola inicialización aleatoria de los parámetros, `base`, que usaremos en todos los experimentos que siguen:

<!--en:284f4fee-->
En JAX, distribuimos los arrays que abarcan varios dispositivos sobre una *malla* (en inglés, mesh) de dispositivos con ejes identificados por nombre. Para ello usamos `NamedSharding` y `PartitionSpec`. Con `P('data')` se reparte el array por su primer eje entre los dispositivos del eje `'data'` de la malla. Con `P()` se replica el array completo en cada dispositivo.

<!--en:24c16821-->
### Difusión y allreduce

<!--en:56eaa878-->
La *difusión* (en inglés, broadcast) copia los parámetros iniciales en todos los dispositivos una sola vez. La operación *allreduce* suma los tensores, uno por dispositivo, y deja el total en cada dispositivo.

<!--en:e8dd4a50-->
Implementamos una operación allreduce sencilla en *estrella*. El dispositivo 0 reúne todos los tensores, los suma y envía una copia de la suma a cada uno de los demás dispositivos.

<!--en:ed1ea4a6-->
Usamos `jax.shard_map` con `jax.lax.psum`, que delega la operación en NCCL.

<!--en:7b090196-->
Para probar `allreduce`, podemos colocar `[1.0, 1.0]` en el dispositivo 0 y `[2.0, 2.0]` en el dispositivo 1 y comprobar que ambos reciben la suma elemento a elemento `[3.0, 3.0]`:

<!--en:e6ff71be-->
### El paso de entrenamiento con paralelismo de datos

<!--en:b61d3f92-->
Con $k$ fragmentos de igual tamaño, cada fragmento aporta un gradiente de la pérdida media. La media de esos $k$ gradientes coincide con el gradiente del minilote completo (ejercicio :exref:`ex_mg-normalization`). Cada llamada a allreduce tiene una latencia fija, sea cual sea el tamaño del mensaje. Por eso concatenamos los 10 tensores de gradientes de LeNet en un solo vector plano y hacemos una única llamada a allreduce por paso. Si pasamos `communicate=False`, se omite la operación allreduce y podemos medir solo el tiempo de cálculo en los dispositivos.

<!--en:6b9ff784-->
### Comprobación con un solo paso

<!--en:9bca71b5-->
Antes de medir los tiempos, comprobamos que un paso con paralelismo de datos en dos GPU produce la misma actualización de parámetros que un paso en una sola GPU con los mismos 256 ejemplos. Usamos aritmética fp32 estricta para evitar que las diferencias entre algoritmos de convolución en tf32 oculten errores como olvidar la división por $k$.

<!--en:429026e7-->
Las actualizaciones con una y con dos GPU coinciden salvo por el error de redondeo en fp32, del orden de $10^{-7}$.

<!--en:d5c96c4c-->
## Allreduce en anillo

<!--en:af82eaaf-->
En una operación allreduce en estrella, todo el tráfico pasa por el dispositivo 0. Para un gradiente de tamaño $S$, este nodo central transfiere $(k-1)S$ bytes en cada sentido. Su carga aumenta con cada dispositivo que añadimos, mientras que cada uno de los demás solo transfiere $S$ bytes en cada sentido (véase la :numref:`fig_star_vs_ring`, a la izquierda).

<!--en:46a1ceb4-->
![Tráfico de las operaciones allreduce en estrella y en anillo para $k = 4$. En la estrella, el nodo central transfiere $(k-1)S$ bytes en cada sentido. En el anillo, cada dispositivo transfiere $2(k-1)S/k$ bytes en cada sentido, menos de $2S$ para cualquier valor de $k$.](../img/mdl-perf-star-vs-ring.svg)

<!--en:8fc151ff-->
La operación *allreduce en anillo* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` elimina el nodo central. Organiza los $k$ dispositivos en un anillo lógico y reparte el tráfico por igual entre ellos. Para ello, divide el gradiente de $S$ bytes de cada dispositivo en $k$ bloques de $S/k$ bytes y ejecuta dos fases de $k - 1$ pasos cada una (véase la :numref:`fig_ring_allreduce`):

<!--en:319ceb4a-->
1. **Reduce-scatter:** En cada uno de los $k - 1$ pasos, cada dispositivo envía un bloque a su sucesor y suma a su copia local el bloque que recibe de su predecesor. Tras $k - 1$ pasos, cada dispositivo contiene la suma completa correspondiente a un bloque distinto.

<!--en:2c314b1d-->
2. **All-gather:** Durante otros $k - 1$ pasos, los bloques cuya suma ya está completa circulan por el anillo hasta que cada dispositivo reúne los $k$ bloques resultantes.

<!--en:58410af4-->
Cada dispositivo envía $(k-1)S/k$ bytes por fase, lo que da un total de

<!--en:8d2c9861-->
Cada dispositivo envía $S$ bytes cuando $k = 2$. El volumen enviado por dispositivo siempre es menor que $2S$ bytes, por muchos dispositivos que se añadan al anillo. Además, las dos fases son útiles por separado. En la partición del estado de entrenamiento (véase la :numref:`sec_sharding`), se usa reduce-scatter para repartir los gradientes ya sumados y all-gather para reunir los fragmentos de los pesos.

<!--en:9c031675-->
![Allreduce en anillo con cuatro GPU, paso a paso. En la fase reduce-scatter, los bloques circulan por el anillo y cada dispositivo termina con la suma de un bloque. A continuación, la fase all-gather distribuye los bloques completos. Cada celda indica cuántas de las cuatro contribuciones contiene el bloque. El valor 4 indica que el bloque está completo. El contorno de una celda señala el bloque que recibió la GPU en ese paso. El anillo del último panel indica a qué GPU envía cada una su bloque.](../img/mdl-perf-ring-allreduce.svg)

<!--en:ddb14c22-->
Implementamos el algoritmo en anillo de dos fases en NumPy. Registramos tanto las sumas acumuladas por bloque en cada dispositivo como el total de bytes enviados por dispositivo (`sent`):

<!--en:77aaad12-->
Probamos `ring_allreduce` con vectores de 1024 números aleatorios de punto flotante en $k \in \{2, 4, 8, 16\}$ dispositivos. Comprobamos que cada dispositivo recibe la suma dentro de la tolerancia numérica y envía $2(k-1)S/k$ bytes:

<!--en:4d58eb34-->
Aunque el número de bytes enviados por dispositivo está acotado por $2S$, el anillo requiere $2(k-1)$ saltos secuenciales, cada uno con su propia latencia de inicio. Para mensajes pequeños en muchas GPU, las bibliotecas de comunicación colectiva pasan a usar algoritmos en árbol de profundidad $\log_2 k$ (ejercicio :exref:`ex_mg-latency`).

<!--en:a0b49ef3-->
## Costo de comunicación y escalado

<!--en:c1c8b928-->
### Modelo de costo por paso

<!--en:6778fe69-->
Según el modelo de latencia y ancho de banda :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`, cada llamada a allreduce tiene una latencia fija de inicio $\alpha$ y un tiempo de transferencia $\beta_{\textrm{link}}$ por byte enviado por cada dispositivo. Este tiempo por byte es el inverso del *ancho de banda del bus* del allreduce. Si el cálculo y la comunicación no se solapan, un paso en $k$ dispositivos con un lote global de tamaño $B$ y $c$ llamadas a allreduce tarda

<!--en:373725b9-->
donde $c = 0$ cuando $k = 1$. Un segundo dispositivo acorta el paso solo si $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$.

<!--en:57c2f1e9-->
### Latencia y ancho de banda del allreduce

<!--en:4955fec1-->
Medimos $\alpha$ con un allreduce de un solo número de punto flotante y $\beta_{\textrm{link}}$ con un allreduce de $2^{26}$ números de punto flotante (268 MB). En ambos casos usamos dos GPU:

<!--en:c49eb477-->
Para comprobar si la :eqref:`eq_dp_cost` predice el ahorro de tiempo que aporta la fusión de gradientes (en inglés, gradient fusion), aplicamos allreduce a los 10 tensores de gradientes de LeNet ($S = 247$ KB en total) de dos formas. Primero aplicamos un allreduce a cada tensor por separado ($c = 10$). Luego concatenamos los tensores en un único vector plano y aplicamos un solo allreduce ($c = 1$). La diferencia de tiempo debería ser de $9\alpha$:

<!--en:5ebeb0fe-->
Para un gradiente de 247 KB, iniciar nueve mensajes adicionales ($9\alpha$) lleva más tiempo que transferir todos los bytes del gradiente. Por eso las bibliotecas de paralelismo de datos que se usan en producción reúnen los gradientes pequeños en grupos grandes antes de comunicarlos (véase la :numref:`sec_multi_gpu_concise`).

<!--en:7de54855-->
### LeNet con una y dos GPU

<!--en:1e23d648-->
Antes de ejecutar LeNet en dos GPU, obtengamos el perfil de rendimiento del cálculo local en una sola GPU con un minilote de 256 ejemplos:

<!--en:e997b6f6-->
La GPU permanece inactiva durante la mayor parte del paso. Con lotes de 256 ejemplos, el costo adicional de envío limita el rendimiento de LeNet. El tiempo por paso viene dado por el tiempo de envío desde el anfitrión, $h_{\textrm{step}}$. Por eso, reducir el lote a la mitad, de 256 a 128 ejemplos, apenas cambia el tiempo por paso en una GPU. Enviar trabajo a dos GPU desde un solo hilo del anfitrión lleva aproximadamente $2 h_{\textrm{step}}$ (:numref:`fig_one_launcher`):

<!--en:c32b8cd2-->
El envío desde un solo hilo del anfitrión impone una cota inferior de $k\,h_{\textrm{step}}$ al tiempo de ejecución del paso. Al incorporar esta cota junto con el tiempo de cálculo del dispositivo $t_{\textrm{dev}}(B/k)$, obtenemos una versión más precisa de la :eqref:`eq_dp_cost`:

<!--en:3d2e3ee2-->
![Paso en dos GPU limitado por el tiempo de envío desde el anfitrión. El anfitrión envía trabajo primero a la GPU 0 y después a la GPU 1. Cada GPU permanece inactiva mientras el anfitrión atiende a la otra. Si los kernels son breves, el tiempo por paso es de aproximadamente $2h_{\textrm{step}}$ en el anfitrión más el tiempo de intercambio.](../img/mdl-perf-one-launcher.svg)

<!--en:52a3b2b4-->
Para comprobar ambas predicciones de extremo a extremo, escribimos un bucle de entrenamiento `train` que ejecuta una época por cada permutación de los ejemplos generada de antemano y guardada en `orders`. El bucle devuelve el tiempo medio por paso (sin contar la primera época) y la exactitud de validación:

<!--en:baaf108c-->
Ejecutamos ahora `train` durante cinco épocas en $k \in \{1, 2\}$ GPU. El tamaño del lote global es de 256 ejemplos. Comparamos el tiempo por paso medido con dos GPU, `t_step[2]`, con la predicción del modelo básico de la :eqref:`eq_dp_cost` y con la del modelo de envío desde un solo hilo del anfitrión de la :eqref:`eq_dp_one-launcher`:

<!--en:81bfecd0-->
Ambas ejecuciones alcanzan la misma exactitud de prueba. La :eqref:`eq_dp_one-launcher` predice con precisión cuánto se alarga el paso con dos GPU. Con un lote de 256 ejemplos, LeNet tarda muy poco en intercambiar los gradientes (unos 0.1 ms). El cuello de botella está en enviar trabajo a las dos GPU desde un solo hilo del anfitrión.

<!--en:a925d5e9-->
### Escalado fuerte y débil y uso de minilotes más grandes

<!--en:3271f9db-->
Los benchmarks con varias GPU siguen una de dos convenciones. En el *escalado fuerte* (en inglés, strong scaling), el tamaño del lote global $B$ se mantiene fijo al aumentar $k$ para completar el mismo paso en menos tiempo. En el *escalado débil* (en inglés, weak scaling), se mantiene fijo el tamaño del lote por GPU $b$, de modo que el tamaño del lote global crece como $kb$. Se busca alcanzar $k\times$ el throughput de referencia, medido en ejemplos/s, aunque los lotes globales más grandes alteran la dinámica de optimización (véase la :numref:`sec_batch_size`). El escalado fuerte corresponde al régimen de la *ley de Amdahl* :cite:`Amdahl.1967`. La parte del paso que no se puede paralelizar (aquí, el envío desde el anfitrión y el intercambio de gradientes) limita la aceleración por muchas GPU que añadamos. El escalado débil corresponde al régimen de la *ley de Gustafson* :cite:`Gustafson.1988`. Cuando el trabajo crece con el número de procesadores, la parte secuencial representa una fracción cada vez menor del total y el throughput puede seguir creciendo.

<!--en:d63a11c9-->
Según la :eqref:`eq_dp_one-launcher`, una segunda GPU aumenta el throughput en el escalado débil ($2\,t(1)/t(2) > 1$) cuando

<!--en:8b28db30-->
Una segunda GPU nunca mejora el throughput cuando $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$. Cuando $t_{\textrm{dev}}(b)$ supera tanto $2h_{\textrm{step}}$ como el tiempo de intercambio, la aceleración se aproxima a 2. Lo comprobamos con $b \in \{256, 4096, 32768\}$ ejemplos por GPU:

<!--en:2a68a27e-->
Con $b = 256$, la segunda GPU no aporta ninguna aceleración. Con $b = 32{,}768$, el tiempo de cálculo en cada dispositivo supera con creces tanto $2h_{\textrm{step}}$ como el tiempo que lleva intercambiar el gradiente de 247 KB. Así, el throughput casi se duplica, como predice el modelo.

<!--en:30ac03ff-->
## Resumen

<!--en:2259d3b8-->
En el paralelismo de datos, se replica el modelo en $k$ dispositivos. Cada dispositivo calcula los gradientes con $1/k$ del minilote. Antes de actualizar los parámetros, se suman los gradientes mediante un allreduce. El allreduce en anillo descompone la suma en una fase reduce-scatter seguida de una fase all-gather. Cada dispositivo envía $2(k-1)S/k < 2S$ bytes en $2(k-1)$ saltos. El modelo de costo por paso de la :eqref:`eq_dp_one-launcher` combina el tiempo de cálculo en el dispositivo, el costo adicional $k\,h_{\textrm{step}}$ del envío desde un solo hilo del anfitrión, la latencia de inicio acumulada $c\alpha$ y el costo de transferencia asociado al ancho de banda, $2(k-1)S\beta_{\textrm{link}}/k$. El modelo explica por qué concatenar los tensores de gradientes pequeños ahorra $9\alpha$ y por qué una segunda GPU solo acelera el entrenamiento cuando el cálculo por GPU tarda más que el envío desde el anfitrión y que la comunicación.

<!--en:2294243a-->
## Ejercicios

<!--en:3664279c-->
1. **Paralelismo de datos frente a paralelismo de pipeline.** Considere una red que apila $L$ capas lineales sin sesgo, de anchura $d$. La red se entrena en fp32 con dos GPU y lotes de tamaño $B$. El paralelismo de datos suma todos los gradientes de los pesos mediante allreduce. El pipeline de dos etapas (véase la :numref:`fig_splitting`) coloca $L/2$ capas en cada GPU. Entre las dos etapas se envían $B \times d$ activaciones hacia adelante y sus gradientes hacia atrás.
    1. Cuente los bytes que se transfieren por paso en cada esquema, evalúe ambos recuentos para $L = 32, d = 4096, B = 256$ y determine qué condición debe cumplir $(B, L, d)$ para que el paralelismo de datos transfiera menos bytes.
    1. Si el lote se divide en $m$ microlotes para el pipeline :cite:`Huang.Cheng.Bapna.ea.2019`, deduzca la fracción de burbuja de cada GPU en un pipeline de dos etapas, es decir, la fracción del tiempo que cada GPU permanece inactiva. Evalúe esa fracción para $m = 1$ y $m = 8$.
   :exlabel:`ex_mg-pipeline`

<!--en:7d330d70-->
2. **Normalización del gradiente.** Compare dos métodos para calcular el gradiente con paralelismo de datos sobre $k$ fragmentos de un lote de $B$ ejemplos. El método A suma las pérdidas de los ejemplos en cada dispositivo, suma los gradientes de todos los dispositivos y divide el resultado por $B$. El método B promedia las pérdidas de los ejemplos en cada dispositivo y luego promedia los $k$ gradientes resultantes.
    1. Demuestre que ambos métodos dan el gradiente medio exacto del lote completo cuando cada fragmento contiene $B/k$ ejemplos.
    1. Considere un modelo de lenguaje que calcula la pérdida media sobre todos los tokens. Suponga que un fragmento contiene 3000 tokens y otro contiene 1000. Determine el peso relativo que el método B asigna a un token de cada fragmento y modifique el método para que dé el gradiente exacto cuando los recuentos de tokens sean distintos.
   :exlabel:`ex_mg-normalization`

<!--en:4a712844-->
3. **Aceleración en el escalado fuerte.** Modele el tiempo de cálculo por fragmento como $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ y desprecie $\alpha$. Según la :eqref:`eq_dp_cost`, para un lote global de tamaño fijo $B$ se obtiene
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. Demuestre que, en el escalado fuerte, se cumple $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ para algún $k > 1$ si y solo si se cumple para todo $k > 1$. Calcule $\lim_{k \to \infty} R(k)$.
    1. Con $N = 11.2$ millones de parámetros en fp32, $t_0 = 2$ ms, $t_1 = 0.2$ ms por ejemplo y $B = 256$, evalúe $R(2)$, $R(4)$ y $\lim_{k \to \infty} R(k)$ para anchos de banda del bus de 20 GB/s y 5 GB/s. Determine el umbral de ancho de banda del bus que debe superarse para lograr alguna aceleración.
    1. Vuelva a calcular $R(4)$ y $\lim_{k \to \infty} R(k)$ a 5 GB/s si los gradientes se transmiten en bf16 ($S$ se reduce a la mitad).

<!--en:af35d421-->
4. [code] **Allreduce en anillo a mano.** ●
    1. Para $k$ dispositivos con $S$ bytes cada uno, compare el allreduce en estrella y el allreduce en anillo. Considere tanto el total de bytes transferidos como los bytes que envía y recibe el dispositivo con mayor tráfico. Prediga el cociente entre los tiempos de ambos algoritmos en dos casos: cuando los $k$ enlaces bidireccionales funcionan simultáneamente y cuando todas las transferencias se realizan en secuencia por un único bus.
    1. Implemente `ring_allreduce(data)` en PyTorch con `chunk` y copias explícitas mediante `.to()`. Compruebe que los resultados coinciden con los de `allreduce` para $k \in \{2, 3, 4\}$ y mida el tiempo de ambas implementaciones con 64 millones de números de punto flotante por dispositivo para $k = 2$ y $k = 4$.

<!--en:62688d4b-->
4. [code] **Allreduce en anillo a mano.** ●
    1. Para $k$ dispositivos con $S$ bytes cada uno, compare el allreduce en estrella y el allreduce en anillo. Considere tanto el total de bytes transferidos como los bytes que envía y recibe el dispositivo con mayor tráfico. Prediga el cociente entre los tiempos de ambos algoritmos en dos casos: cuando los $k$ enlaces bidireccionales funcionan simultáneamente y cuando todas las transferencias se realizan en secuencia por un único bus.
    1. Implemente `ring_allreduce` dentro de `jax.shard_map` con `jax.lax.ppermute` y `jax.lax.axis_index`. Compruebe que los resultados coinciden con los de `jax.lax.psum` para $k \in \{2, 4\}$ y mida el tiempo de la implementación con 64 millones de números de punto flotante por dispositivo.

<!--en:635629a4-->
5. **Latencia del allreduce.** ● Si un salto de $n$ bytes tarda $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$, un allreduce en anillo de $2(k-1)$ pasos tarda
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   mientras que un allreduce en árbol binario (suma hacia la raíz y difusión hacia las hojas, en un total de $2\log_2 k$ pasos de $S$ bytes cada uno) tarda
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. Compare cómo varían con $k$ los términos de latencia y de ancho de banda de cada algoritmo. Para $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs y un ancho de banda del bus de 20 GB/s, calcule el tamaño de mensaje $S$ por debajo del cual el árbol es más rápido.
    1. Para $k = 2$, exprese el tamaño de mensaje $S_{1/2}$ que corresponde a la mitad del throughput máximo (cuando la latencia fija es igual al tiempo de transferencia) en función de $\alpha$ y $\beta_{\textrm{link}}$. Calcule ese tamaño a partir de sus mediciones en la :numref:`subsec_mg-accounting` y compárelo con los tamaños de los grupos de gradientes de la :numref:`sec_multi_gpu_concise`.
   :exlabel:`ex_mg-latency`

<!--en:50e76aef-->
[Discusiones](https://d2l.discourse.group/t/36791)

<!--en:8fa21526-->
Operaciones colectivas distribuidas y paralelismo de datos desde cero<br>**tipos de paralelismo · difusión y allreduce · allreduce en anillo · modelo de costo por paso · escalado fuerte y débil**

<!--en:6036df64-->
::: {.slide title="¿Cuándo se acorta el paso al añadir una segunda GPU?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:0130dcac-->
- **Ahorro de cálculo:** Si se reparte un minilote de $B$ ejemplos entre $k$ GPU, cada GPU solo procesa $B/k$ ejemplos en las pasadas hacia adelante y hacia atrás.

<!--en:a88ab654-->
- **Costo de comunicación y lanzamiento:** Las $k$ GPU deben sumar sus gradientes de $S$ bytes a través de PCIe ($\le 32\text{ GB/s}$ frente a $1\text{ TB/s}$ en la DRAM de la tarjeta). El bucle del anfitrión lanza los kernels desde un solo hilo y tarda $k \cdot h_{\textrm{step}}$.

<!--en:6b7ec50b-->
- **Umbral de aceleración:** Una segunda GPU acorta el paso **si y solo si** el tiempo de cálculo ahorrado supera la suma del tiempo de transferencia entre GPU y el tiempo adicional de envío desde el anfitrión.

<!--en:f97bd025-->
::: {.slide title="Tres formas de distribuir el entrenamiento entre dispositivos"}

<!--en:35e676d9-->
[Tipos de paralelismo]{.kicker}

<!--en:0c46952d-->
- **Paralelismo de datos (DP):** Se replica el modelo completo en cada GPU ($16N$ bytes de estado de entrenamiento con Adam en `fp32`), se divide el minilote a lo largo del eje de lote y se intercambian los gradientes una vez por paso mediante un **allreduce**.

<!--en:1733e9c3-->
- **Paralelismo de pipeline y de tensores (PP / TP):** Cuando el modelo no cabe en una sola GPU, se reparte por profundidad (capas agrupadas en etapas) o por anchura (se divide cada matriz de pesos). Las activaciones se comunican en los límites entre capas.

<!--en:b2f1f30a-->
::: {.slide title="Anatomía de un paso de entrenamiento con paralelismo de datos"}

<!--en:58145270-->
[Paralelismo de datos]{.kicker}

<!--en:a3376b57-->
- **Cuatro etapas por paso:** (1) Dividir el minilote de $B$ ejemplos en $k$ fragmentos disjuntos de $B/k$ ejemplos cada uno. (2) Ejecutar las pasadas hacia adelante y hacia atrás de forma independiente en cada GPU. (3) Sumar los $k$ gradientes locales mediante una operación **allreduce**. (4) Aplicar el mismo paso del optimizador en todas las GPU.

<!--en:e0992976-->
- **Igualdad de los pesos en cada paso:** Todas las réplicas reciben los mismos parámetros iniciales por difusión y aplican actualizaciones idénticas a partir de los gradientes. Por eso sus pesos se mantienen idénticos sin necesidad de volver a difundirlos.

<!--en:5c85d900-->
::: {.slide title="Primitivas de difusión y allreduce"}

<!--en:c1bde34a-->
[Primitivas colectivas]{.kicker}

<!--en:e8e87cfb-->
El paralelismo de datos utiliza dos operaciones de comunicación colectiva entre $k$ dispositivos:

<!--en:a48921b1-->
- **`broadcast(params, devices)`:** Copia los parámetros iniciales del modelo desde el dispositivo $0$ a los $k$ dispositivos una sola vez, al inicio del entrenamiento.

<!--en:7fd2e9d9-->
- **`allreduce(grads)`:** Suma un tensor $x_j$ de cada dispositivo $j \in \{0, \ldots, k-1\}$ y deja la suma total $\sum_{j=0}^{k-1} x_j$ en **cada** dispositivo.

<!--en:c7b24d55-->
::: {.slide title="Promedio exacto de los gradientes de k fragmentos de igual tamaño"}

<!--en:8a5e0542-->
[Invariante matemático]{.kicker}

<!--en:250ec16c-->
- **Es necesario dividir por $k$:** Cada dispositivo calcula el gradiente local $\mathbf{g}_j$ de la pérdida media sobre $B/k$ ejemplos. Como `allreduce` calcula la **suma** de esos gradientes, al dividirla por $k$ se obtiene el gradiente global exacto.

<!--en:fcab0862-->
- **Error silencioso al omitir la división:** Si se omite el factor $1/k$, la tasa de aprendizaje se multiplica por $k$ ($k\eta$). La convergencia empeora sin que se interrumpa la ejecución.

<!--en:0f836653-->
::: {.slide title="Comprobación del gradiente en un paso con 1 GPU frente a 2 GPU"}

<!--en:2796e9c9-->
[Práctica de verificación]{.kicker}

<!--en:44de2b4d-->
Antes de cronometrar un bucle con varias GPU, se ejecuta un paso de SGD con $B = 256$ imágenes de Fashion-MNIST en $1$ GPU y en $2$ GPU. En ambos casos se usa aritmética `float32` estricta, sin redondeo a `tf32`, y se parte de los mismos pesos iniciales:

<!--en:449a1999-->
Las actualizaciones de parámetros con una y con dos GPU coinciden salvo por el error de redondeo de la aritmética de punto flotante `float32` ($\sim 10^{-7}$ frente a una actualización de magnitud $\sim 10^{-2}$). En este paso, la división del minilote en fragmentos, el cambio de escala de la pérdida, el allreduce y la aplicación del factor $1/k$ reproducen la actualización de referencia dentro de ese margen.

<!--en:4265deab-->
::: {.slide title="Por qué el nodo central limita el rendimiento del allreduce en estrella"}

<!--en:03d92745-->
[Topología en estrella frente a topología en anillo]{.kicker}

<!--en:26ed6763-->
- **Allreduce en estrella ($O(kS)$ en el nodo central):** El dispositivo $0$ reúne $(k-1)$ tensores de gradientes de tamaño $S$, los suma y envía $(k-1)$ copias de la suma a los demás dispositivos ($12\text{ GB}$ en cada sentido con $k=4$ y $S=4\text{ GB}$).

<!--en:c1434770-->
- **Allreduce en anillo ($< 2S$ por GPU):** Las $k$ GPU hacen circular bloques de tamaño $S/k$ por un anillo lógico en $2(k-1)$ pasos. Cada GPU envía $\frac{2(k-1)}{k}S$ bytes ($6\text{ GB}$ con $k=4$).

<!--en:c48463af-->
- **Uso óptimo del ancho de banda:** Cada GPU envía menos de $2S$ bytes para cualquier número finito de GPU. El envío por GPU se acerca a ese límite cuando $k \to \infty$.

<!--en:c07dd61c-->
::: {.slide title="Allreduce en anillo: reduce-scatter seguido de all-gather"}

<!--en:fd58ed5e-->
[Allreduce en anillo]{.kicker}

<!--en:f45c6ee7-->
- **Dos fases de $k - 1$ pasos cada una con bloques de tamaño $S/k$:**
  1. **Reduce-scatter ($k-1$ saltos):** Cada GPU envía un bloque de tamaño $S/k$ a la siguiente GPU del anillo y suma el bloque recibido a la copia correspondiente en su búfer local. Tras $k-1$ saltos, cada GPU contiene la **suma completa de un bloque distinto que representa $1/k$ del gradiente**.
  2. **All-gather ($k-1$ saltos):** Los bloques ya sumados, de tamaño $S/k$, circulan por el anillo sin más sumas hasta que cada GPU contiene los $k$ bloques.

<!--en:4b347960-->
::: {.slide title="Comprobación del tráfico por GPU (< 2S) y del número de saltos secuenciales del anillo"}

<!--en:e400b837-->
[Simulación del anillo]{.kicker}

<!--en:c44b87b5-->
En cada uno de los $2(k-1)$ pasos del anillo, cada GPU envía un bloque de $S/k$ bytes. Por tanto, el total de bytes enviados por GPU es $\frac{2(k-1)}{k} S < 2S$:

<!--en:25a8f556-->
- **Compromiso entre ancho de banda y latencia:** El allreduce en anillo aprovecha de forma óptima el ancho de banda para tensores grandes ($S$ es independiente de $k$ a medida que $k$ crece), pero requiere $2(k-1)$ saltos secuenciales, cada uno con una latencia de inicio $\alpha_{\textrm{hop}}$. Para mensajes pequeños en muchas GPU, NCCL pasa a usar árboles de $2\log_2 k$ saltos.

<!--en:327b9a1f-->
::: {.slide title="Modelo de costo de un paso paralelo según la latencia y el ancho de banda"}

<!--en:d5c9f8ce-->
[Modelo de costo por paso]{.kicker}

<!--en:0399a6cd-->
En el modelo de latencia y ancho de banda de Hockney, cada llamada a allreduce tiene una latencia fija de inicio $\alpha$. A ella se suma un tiempo de transferencia $\beta_{\textrm{link}}$ por byte enviado por cada dispositivo. Ese tiempo por byte es el inverso del *ancho de banda del bus* del allreduce:

<!--en:d6c28674-->
- **$t_{\textrm{compute}}(B/k)$:** Tiempo local de las pasadas hacia adelante y hacia atrás y del paso del optimizador para un fragmento de $B/k$ ejemplos.

<!--en:76af33da-->
- **$c\,\alpha$:** Costo adicional de la latencia fija de inicio de $c$ llamadas independientes a allreduce por paso ($c = 0$ cuando $k = 1$).

<!--en:50128092-->
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$:** Tiempo de transferencia cuando los gradientes ocupan un total de $S$ bytes por GPU.

<!--en:0cca0108-->
- **Cuándo $k = 2$ supera a $k = 1$:** Una segunda GPU acorta el paso solo si $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$.

<!--en:e786ebde-->
::: {.slide title="Medición de la latencia α y del tiempo de transferencia por byte β_link en allreduce"}

<!--en:37794ebb-->
[Calibración del enlace]{.kicker}

<!--en:e844cf9e-->
Entre dos RTX 4090, se calibra $\alpha$ con un allreduce de un único valor de punto flotante ($4\text{ B}$) y $\beta_{\textrm{link}}$ con otro de $2^{26}$ valores de punto flotante ($268\text{ MB}$):

<!--en:df4de7d7-->
- **Por qué el ancho de banda del bus queda muy por debajo de $32\text{ GB/s}$:** Las RTX 4090 de consumo carecen de NVLink y de acceso directo entre GPU por PCIe. Por eso, cada byte que se transfiere entre GPU pasa por PCIe hasta la DRAM del anfitrión y vuelve a pasar por PCIe hasta la GPU de destino.

<!--en:52d411b4-->
::: {.slide title="Por qué hay que concatenar los tensores de gradientes pequeños"}

<!--en:c132dbe1-->
[Número de mensajes frente a volumen de datos]{.kicker}

<!--en:b7f6d050-->
LeNet tiene $10$ tensores de parámetros (5 de pesos y 5 de sesgos) que suman $61{,}706$ parámetros `float32` ($S = 247\text{ KB}$). Si se aplica un allreduce a cada tensor de gradientes por separado ($c = 10$) o si se concatenan los gradientes en un único vector plano para aplicar un solo allreduce ($c = 1$), se transfieren exactamente los mismos $247\text{ KB}$ por GPU:

<!--en:541113b8-->
**Costo de iniciar los mensajes adicionales ($9\alpha$):** Para un gradiente de $247\text{ KB}$, el tiempo de transferencia es $S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$. La latencia acumulada de las $9$ llamadas adicionales a allreduce supera el tiempo que lleva transferir todos los bytes del gradiente. Fusionar o agrupar siempre los gradientes pequeños antes de comunicarlos.

<!--en:17ac7de7-->
::: {.slide title="Perfil de LeNet en una GPU: un paso limitado por el costo adicional de envío"}

<!--en:fa4587d3-->
[Perfil del paso local]{.kicker}

<!--en:f803ccc6-->
Antes de medir el tiempo de ejecución de LeNet en dos GPU con el tamaño del lote global fijado en $B = 256$, se obtiene el perfil del cálculo local (`communicate=False`) en una sola GPU:

<!--en:b8ff765a-->
- **Predomina el envío desde el anfitrión:** La GPU solo trabaja durante una pequeña fracción del paso. Con $B = 256$, LeNet está **limitada por el costo adicional de envío**. En una GPU, el tiempo por paso viene dado por el tiempo de envío desde el anfitrión ($h_{\textrm{step}}$).

<!--en:803b901b-->
::: {.slide title="Cuello de botella con un solo hilo de envío: se duplica el trabajo del anfitrión"}

<!--en:b30a8bf2-->
[Límite del rendimiento por el tiempo de envío desde el anfitrión]{.kicker}

<!--en:c3e0796f-->
- **Reducir el lote a la mitad apenas ahorra tiempo cuando domina el costo de envío:** En $1$ GPU, con $b = 128$ el paso tarda prácticamente lo mismo ($h_{\textrm{step}}$) que con $b = 256$.

<!--en:1405e196-->
- **Un solo hilo del anfitrión para $k$ GPU:** Si un único bucle de Python envía los kernels primero a la GPU 0 y después a la GPU 1, el tiempo de envío desde el anfitrión crece como $k \cdot h_{\textrm{step}}$.

<!--en:c67dc654-->
::: {.slide title="Predicción y medición de cuánto se alarga el paso de LeNet al pasar de una a dos GPU"}

<!--en:a1c34195-->
[Modelo de la ralentización]{.kicker}

<!--en:f281d737-->
Al sustituir $t_{\textrm{compute}}(B/k)$ por $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$, se tienen en cuenta tanto el tiempo de envío desde un solo hilo del anfitrión como el tiempo de ejecución en el dispositivo:

<!--en:0fbb5176-->
Con $B = 256$ ejemplos en el lote global, un paso con dos GPU tarda **casi $2\times$ lo que tarda con una**. El intercambio de gradientes de $247\text{ KB}$ apenas tarda $\sim 0.1\text{ ms}$. La ralentización se debe a que un solo hilo del anfitrión tarda $2h_{\textrm{step}}$ en enviar trabajo a las dos tarjetas.

<!--en:35e03507-->
::: {.slide title="Convenciones de escalado fuerte y débil"}

<!--en:c8157c1f-->
[Leyes de escalado]{.kicker}

<!--en:941bd99a-->
- **Escalado fuerte (lote global $B$ fijo, $b = B/k$):** Conserva exactamente las estadísticas del gradiente y busca reducir el tiempo transcurrido por paso en un factor de $k\times$. Sin embargo, al aumentar $k$, disminuye el trabajo de cálculo por GPU en relación con la comunicación.

<!--en:4b5af0f2-->
- **Escalado débil (lote $b$ fijo por GPU, $B = kb$):** Mantiene constante el trabajo de cálculo por GPU para alcanzar $k\times$ el throughput de referencia ($\text{examples/s}$), con la limitación que impone el tamaño crítico del lote $b_{\textrm{noise}}$.

<!--en:4d0e9f05-->
::: {.slide title="Minilotes más grandes para superar el umbral de aceleración"}

<!--en:215ac1d4-->
[Amortización de los costos adicionales]{.kicker}

<!--en:389de016-->
Al aumentar el tamaño del lote por GPU $b$ según la secuencia $256 \to 4{,}096 \to 32{,}768$, el tiempo de ejecución del dispositivo $t_{\textrm{dev}}(b)$ llega a superar tanto $2h_{\textrm{step}}$ como el tiempo de intercambio de gradientes $\alpha + S\beta_{\textrm{link}}$:

<!--en:7d12281b-->
- **Tres regímenes:** Con $b = 256$, se cumple $t_{\textrm{dev}} \ll h_{\textrm{step}}$ y no se gana velocidad. Con $b = 4{,}096$, $t_{\textrm{dev}}$ empieza a superar $h_{\textrm{step}}$. Con $b = 32{,}768$, el tiempo de cálculo en la GPU supera tanto el tiempo de envío desde el anfitrión como el del allreduce de $247\text{ KB}$. Con dos GPU se alcanza una **aceleración en escalado débil de $\sim 2\times$ ($1.97\text{--}1.98\times$)**.

<!--en:692ecd07-->
::: {.slide title="Repaso de conceptos: tráfico del allreduce y aceleración con varias GPU"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e8e390cf-->
Usar el modelo de costo para varias GPU para responder dos preguntas concretas sobre el escalado:

<!--en:694faba1-->
1. Se entrena un GPT de mil millones de parámetros ($N = 10^9$, gradientes en `float32` de tamaño total $S = 4\text{ GB}$) en $k = 8$ GPU. ¿Cuántos bytes por paso envía la GPU con más tráfico en un **allreduce en estrella** y cuántos en un **allreduce en anillo**?

<!--en:3dda73ed-->
2. Si en un paso del GPT de mil millones de parámetros se procesan $32{,}768$ tokens en total ($6N\text{ FLOPs/token}$) y se alcanzan $35\text{ TFLOP/s}$ por GPU en `bfloat16`, ¿qué aceleración se obtiene en escalado fuerte con $k = 2$ GPU respecto a $1$ GPU si la comunicación y el cálculo no se solapan y el ancho de banda del bus entre GPU es de (a) $10\text{ GB/s}$ o (b) $2.5\text{ GB/s}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:d54608a4-->
1. **En la estrella, el nodo central envía $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$** (y recibe $28\text{ GB}$). **En el anillo, cada GPU envía $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$** (el volumen máximo enviado por dispositivo se reduce en un factor de $4\times$ y queda por debajo del límite $< 2S = 8\text{ GB}$).

<!--en:c882b4d1-->
2. **Tiempo de cálculo con 1 GPU:** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$. **Tiempo de cálculo con 2 GPU:** $2.8\text{ s}$, a lo que se suma el tiempo de comunicación $S\beta_{\textrm{link}}$ (con $k=2$, cada GPU envía $\frac{2(1)}{2}S = 4\text{ GB}$):
   - **(a) Con $10\text{ GB/s}$:** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$.
   - **(b) Con $2.5\text{ GB/s}$:** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$.

<!--en:4e361800-->
::: {.slide title="Resumen: operaciones colectivas, allreduce en anillo y modelos de costo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:81b0acd6-->
| Concepto o mecanismo | Expresión matemática o regla | Valor o comportamiento | Función en el entrenamiento con varias GPU |

<!--en:64aa1861-->
| **Paralelismo de datos** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | Replica el estado de $16N$ bytes en las $k$ GPU | Divide el lote de tamaño $B$ en $k$ fragmentos de $B/k$ ejemplos y suma los gradientes una vez por paso |

<!--en:ecbfabea-->
| **Comprobación con un solo paso** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | $\le 10^{-7}$ con aritmética `fp32` estricta | Detecta la omisión del factor $1/k$ o errores al dividir el lote en fragmentos |

<!--en:7db98ac0-->
| **Allreduce en anillo** | Reduce-scatter + all-gather | $\frac{2(k-1)}{k}S < 2S$ bytes/GPU | Reparte el tráfico por igual entre las $k$ GPU en $2(k-1)$ saltos |

<!--en:8814ff88-->
| **Modelo de costo por paso** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | Predice cuándo se acorta o se alarga el paso al añadir GPU |

<!--en:c4cdbb08-->
| **Fusión de gradientes** | Concatenación de $c$ tensores $\to 1$ búfer | Ahorra $(c - 1)\alpha$ de latencia | Elimina el costo adicional de inicio por tensor cuando los gradientes son pequeños |

<!--en:934a4b19-->
| **Escalado fuerte frente a escalado débil** | $B$ fijo frente a $b = B/k$ fijo | Aceleración de $t(1)/t(k)$ frente a $k t(1)/t(k)$ | Distingue entre reducir el tiempo por paso y aumentar el throughput total |
