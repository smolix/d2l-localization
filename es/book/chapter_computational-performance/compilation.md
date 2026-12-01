<!--en:95e8cfb0-->
# Grafos de cálculo y compilación

<!--en:44e0f922-->
En la :numref:`sec_perf_model`, la cadena de ocho operaciones de la activación `gelu_ish` tardó entre ocho y nueve veces lo que tardó una sola suma sobre el mismo tensor. Cada operación se ejecutó en un kernel de GPU independiente. El kernel leyó sus entradas de la DRAM y escribió allí su salida (18 transferencias de arrays en lugar de 2). Con un tensor pequeño, la misma cadena es lenta por otra razón. Cada operación se envía desde Python y el sistema anfitrión tarda más en lanzar cada kernel que la GPU en ejecutarlo.

<!--en:b6b2f57c-->
Ambos costos se deben a la *ejecución inmediata* (en inglés, eager execution). Las operaciones se ejecutan una a una conforme Python las encuentra. Si entregamos el programa completo al compilador antes de ejecutarlo, podemos reducir ambos costos. La *fusión de operaciones* combina una cadena de operaciones elemento a elemento en un solo kernel que lee la entrada y escribe la salida una sola vez en cada caso. Así se eliminan las transferencias intermedias que encarecen el cálculo cuando el ancho de banda limita el rendimiento. Con la *reejecución de kernels* (en inglés, kernel replay), se registra una secuencia de lanzamientos de kernels y se vuelve a ejecutar con una sola llamada desde el anfitrión. Así se reduce el costo adicional de los lanzamientos individuales. Ninguna de las dos técnicas acelera por sí sola un producto matricial de gran tamaño limitado por cómputo. Aun así, conviene compilar las operaciones elemento a elemento que lo preceden y lo siguen.

<!--en:5a3b2d23-->
## Captura de grafos

<!--en:22dadb52-->
### Grafos de cálculo

<!--en:55d99e6e-->
Las operaciones de una red neuronal forman un *grafo de cálculo* dirigido. Los nodos representan operaciones primitivas y las aristas transportan tensores (véase la :numref:`fig_compute_graph`). En la diferenciación automática con ejecución inmediata (véase la :numref:`sec_autograd`), el registro de operaciones para la pasada hacia atrás se construye durante la pasada hacia adelante. Ese registro llega demasiado tarde para optimizar la propia pasada hacia adelante. Cuando está disponible, ya se ha empleado el tiempo de envío $h$ desde el anfitrión para cada operación. Además, cada operación ya ha leído sus entradas de la memoria de la GPU y ha escrito allí sus salidas. Para optimizar el programa se necesita la *captura de grafos*, que consiste en obtener el grafo de cálculo antes de que se ejecuten las operaciones.

<!--en:27d8c413-->
![Grafo de cálculo de una red de dos capas con el cálculo de la pérdida. La diferenciación automática recorre el grafo hacia atrás. Un compilador que dispone del grafo completo antes de la pasada hacia adelante puede reescribirlo.](../img/mdl-perf-compute-graph.svg)

<!--en:aa47bc8e-->
### Registro de operaciones

<!--en:7cb3ecc9-->
Los frameworks actuales capturan grafos mediante el *registro de operaciones* (en inglés, tracing). Para ello ejecutan la función de Python una vez con *marcadores de posición* simbólicos (en inglés, placeholders) que tienen forma y tipo de datos, pero carecen de valores numéricos concretos (véase la :numref:`fig_compile_pipelines`). Cada operación tensorial sobre un marcador de posición se registra como un nodo del grafo. Si el flujo de control de Python depende solo de formas estáticas o de los límites de los bucles, las bifurcaciones se resuelven y los bucles se desenrollan durante el registro. A continuación, un compilador traduce el grafo capturado a kernels fusionados de GPU y los almacena en caché para reutilizarlos en llamadas con las mismas formas y tipos de datos de entrada.

<!--en:1c591a15-->
![Captura de grafos. En la primera llamada se registran las operaciones de la función con marcadores de posición. Un compilador convierte el grafo registrado en kernels que se reutilizan en llamadas posteriores con las mismas formas y tipos de datos. No se puede registrar una bifurcación que dependa del valor de un tensor. Una forma o un tipo de datos nuevos pueden dar lugar a otra captura.](../img/mdl-perf-compile-pipelines.svg)

<!--en:8db0d260-->
En PyTorch, `torch.compile` intercepta el código de bytes de Python mediante TorchDynamo :cite:`Ansel.Yang.He.ea.2024` y registra las operaciones tensoriales en un grafo. Con AOTAutograd captura de antemano el grafo de la pasada hacia atrás y con Inductor compila ambos grafos en kernels fusionados de Triton y C++. Dynamo añade *condiciones de validez* (en inglés, guards) sobre las formas y los tipos de datos de entrada. Si se cumplen, las llamadas posteriores pasan directamente a los kernels compilados.

<!--en:5d9858b6-->
En JAX, `jax.jit` usa trazadores abstractos (en inglés, tracers) para registrar las operaciones de la función en una representación intermedia tipada (*jaxpr*, que se puede examinar con `jax.make_jaxpr`) :cite:`Frostig.Johnson.Leary.2018`. El compilador XLA traduce esa representación a kernels fusionados de GPU que se almacenan en caché según la forma y el tipo de datos de las entradas.

<!--en:cca46009-->
### Bifurcaciones que dependen de los valores

<!--en:5be46261-->
Como los marcadores de posición carecen de valores numéricos, el trazador no puede evaluar una bifurcación de Python que dependa de los datos, como `if x.sum() > 0:`. El sistema de captura tiene tres opciones:

<!--en:ac20f079-->
1. **Fijar** la rama que se toma con una entrada de ejemplo concreta. Es rápido, pero produce resultados incorrectos sin avisar cuando una entrada posterior debería seguir la otra rama.

<!--en:dacbdbae-->
2. **Rechazar** la bifurcación y señalar un error. En ese caso, quien programa debe expresar la bifurcación mediante una primitiva del grafo, ya sea una *selección* (que evalúa ambas ramas y elige uno de los resultados) o una *operación condicional*.

<!--en:d69e06ac-->
3. **Volver** a Python mediante un *corte en el grafo* (en inglés, graph break). El sistema da por terminado el primer grafo al llegar a la condición. Deja que Python evalúe la bifurcación con el valor materializado y reanuda la ejecución en un segundo grafo compilado.

<!--en:a7fa1d29-->
Cuando la condición depende de la forma estática de un tensor (`if x.shape[0] > 4:`), ya se sabe qué rama seguir durante el registro de las operaciones. Estas bifurcaciones no requieren ningún tratamiento especial. Veamos cómo maneja el framework una bifurcación que depende de los datos.

<!--en:a7adc669-->
De forma predeterminada, `torch.compile` introduce un corte en el grafo. El grafo 1 calcula `x * 2` y `x.sum() > 0`. Luego se devuelve el control a Python para que evalúe el `if` y envíe a la GPU el trabajo del grafo 2 correspondiente a la rama elegida. Si pasamos `fullgraph=True` (o usamos `torch.export`), se rechazan los cortes en el grafo. Si reescribimos la bifurcación con `torch.where(x.sum() > 0, x + 1, x - 1)`, se captura un solo grafo. La función `torch.jit.trace`, más antigua, fija la rama que se toma con la entrada de ejemplo.

<!--en:d59ca368-->
`jax.jit` rechaza la bifurcación y lanza la excepción `TracerBoolConversionError`. Si sustituimos el `if` de Python por `jax.lax.select` (o por `jax.lax.cond` cuando solo deba evaluarse una rama), obtenemos un único jaxpr.

<!--en:91208d38-->
### Formas y recompilación

<!--en:c72c3a61-->
Los compiladores especializan los kernels según la forma de los tensores. Para ello adaptan el tamaño de los bloques, los límites de los bucles y la disposición en memoria. Por eso, un cambio de forma en las entradas obliga a recompilar, salvo que el compilador generalice a dimensiones simbólicas. La forma cambia, por ejemplo, si el último minilote de una época contiene menos ejemplos o si las secuencias tienen longitudes distintas. En la práctica, o bien rellenamos las entradas hasta ajustarlas a un conjunto reducido de formas, una por grupo, o bien marcamos como dinámicos los ejes que varían.

<!--en:f606d72a-->
Dynamo compila en la primera llamada ($n = 8$) y reutiliza ese grafo en la segunda ($n = 8$). Cuando recibe una entrada con $n = 16$, recompila con una dimensión simbólica (`SymInt` `s77`). El nuevo grafo admite $n = 32$ sin necesidad de volver a compilar.

<!--en:913152c4-->
`jax.jit` se especializa exclusivamente en formas estáticas. El `print` de Python se ejecuta durante el registro de operaciones para las longitudes 8, 16 y 32 (tres registros en cuatro llamadas). La segunda llamada con longitud 8 reutiliza la versión compilada que ya está en la caché.

<!--en:7fbec394-->
## Fusión de operaciones

<!--en:287b41dd-->
### Cálculo del tráfico de memoria

<!--en:83aba589-->
En ejecución inmediata, `gelu_ish(x)` ejecuta ocho kernels que operan elemento a elemento. Cada operación unaria lee un array y escribe otro. Cada operación binaria lee dos arrays y escribe uno. Las seis operaciones unarias y las dos binarias transfieren en total $10 + 8 = 18$ arrays de $nb$ bytes cada uno. Un kernel fusionado lee `x` una sola vez, conserva los siete valores intermedios en registros y escribe la salida una sola vez (véase la :numref:`fig_fusion`). Así, el tráfico de memoria disminuye en un factor de

<!--en:fffde429-->
Incluso el kernel fusionado solo realiza unas 12 operaciones de punto flotante por cada 8 bytes en fp32 ($I \approx 1.5 \ll 82$ FLOP/byte). Por tanto, el ancho de banda limita ambas versiones y la fusión debería acelerar `gelu_ish` en un factor de aproximadamente $9\times$.

<!--en:86dc3a23-->
![Tráfico de memoria de `gelu_ish`. En ejecución inmediata se ejecutan ocho kernels que, en conjunto, leen diez arrays y escriben ocho. El kernel fusionado lee la entrada una sola vez, conserva los siete resultados intermedios en registros y escribe el resultado una sola vez.](../img/mdl-perf-fusion.svg)

<!--en:d7d6149b-->
Ambas versiones transfieren datos de memoria a una velocidad de entre 0.6 y 0.9 TB/s. Al eliminar 16 de las 18 transferencias de DRAM, la versión compilada consigue una aceleración de entre $8\times$ y $11\times$, cercana al factor de $9\times$ que predice el recuento de bytes.

<!--en:f853597c-->
¿Cuánto influye la fusión de la activación dentro de un bloque Transformer? Consideremos un GPT de 1000 millones de parámetros en bf16, con una anchura de $d = 2048$ y una FFN cuya capa oculta tiene una anchura de $4d = 8192$. Al procesar $M$ tokens, una activación de 8 operaciones sin fusionar transfiere $18 \cdot 4dM \cdot 2 = 144\,dM$ bytes. Los dos productos de matrices de la FFN, uno antes y otro después de la activación, realizan $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ operaciones de punto flotante. El cociente entre el tiempo de la activación y el de los dos productos es independiente del número de tokens $M$:

<!--en:5e925a0c-->
para $I^* = 164$ FLOP/byte y $d = 2048$. Sin fusión, la activación tarda casi tres cuartas partes de lo que tardan los dos productos de matrices. Con fusión, tarda menos de la décima parte de ese tiempo.

<!--en:85242db0-->
### Patrones de fusión

<!--en:e4d3ed11-->
Los compiladores suelen fusionar operaciones que siguen dos patrones:

<!--en:df4e3d0d-->
* **Cadenas de operaciones elemento a elemento** (activaciones, sumas residuales, máscaras de dropout y actualizaciones del optimizador), en las que cada hilo calcula en registros el elemento $i$ de la salida.

<!--en:32cbb421-->
* **Reducciones por filas** (función softmax, LayerNorm y RMSNorm), en las que cada fila cabe en la SRAM del chip. Así, el kernel lee la fila una sola vez, calcula la reducción y la normalización en el chip y escribe la salida una sola vez.

<!--en:30a0468f-->
Los compiladores no inventan algoritmos nuevos. No pueden acelerar un producto de matrices limitado por cómputo ni descubrir algoritmos por bloques como FlashAttention (véase la :numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`). FlashAttention evita materializar la matriz de atención de $T \times T$ mediante un cambio de escala en línea de la función softmax. El algoritmo se implementa a mano en CUDA o Triton :cite:`Tillet.Kung.Cox.2019`.

<!--en:e0e5282d-->
## Compilación de un paso de entrenamiento

<!--en:cdb85962-->
Compilemos ahora un paso completo de entrenamiento (pasada hacia adelante, pérdida cuadrática, pasada hacia atrás y actualización con SGD) para un MLP de 4 capas de anchura 1024 con activaciones `gelu_ish`. Usaremos un lote (en inglés, batch) de 512 ejemplos.

<!--en:108b545e-->
Estimemos cuánto tarda el paso. Los cuatro productos matriciales de la pasada hacia adelante y los siete de la pasada hacia atrás (la primera capa no necesita el gradiente respecto a la entrada) requieren unas $11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ operaciones de punto flotante (0.14 ms a 82.6 TFLOP/s en tf32). Al leer y actualizar los 16 MiB de parámetros, se transfieren unos 96 MiB (0.10 ms a 1 TB/s). En total, el dispositivo trabaja durante **unos 0.25 ms**. En ejecución inmediata, sin embargo, el anfitrión envía más de 100 operaciones por separado y tarda $h \ge 10$ µs en cada envío. El costo adicional de lanzamiento desde el anfitrión (> 1 ms) domina el tiempo del paso.

<!--en:6c0e6c27-->
Como la compilación tarda $t_\textrm{compile}$ en la primera llamada y ahorra $t_\textrm{eager} - t_\textrm{compiled}$ por paso, ese tiempo se amortiza al cabo de

<!--en:39d3d2ee-->
pasos.

<!--en:1ae65b56-->
Con la configuración predeterminada de `torch.compile`, el factor de aceleración del paso es inferior a $2\times$. El paso aún tarda entre 5 y 10 veces lo que dura el trabajo en el dispositivo (0.25 ms). La llamada a `torch.autograd.grad` provoca un corte en el grafo que separa las pasadas hacia adelante y hacia atrás de la actualización de parámetros. Además, la función envolvente que genera Inductor sigue lanzando cada kernel por separado desde Python.

<!--en:c9f8115f-->
`jax.jit` compila la pasada hacia adelante, la pasada hacia atrás y la actualización en un único programa XLA que se lanza con una sola llamada. El paso tarda unos 0.25 ms, tal como estimamos, y se ejecuta aproximadamente $100\times$ más rápido que en JAX sin compilación JIT.

<!--en:f58957fb-->
## Reejecución de kernels

<!--en:769fb216-->
La fusión no puede combinar multiplicaciones de matrices. Cuando los kernels restantes son breves, los lanzamientos individuales desde el anfitrión dominan el tiempo del paso. Consideremos una pila de 60 capas lineales sin sesgo, de anchura 256 y con activaciones $\tanh$, que procesa un lote de 64 ejemplos (120 operaciones por llamada). Cada capa requiere solo $8.4 \times 10^6$ operaciones de punto flotante y transfiere 384 KiB. Según el modelo roofline, la cota inferior del tiempo por capa es de menos de 0.5 µs. En el dispositivo, cada capa tarda unos 4 a 5 µs y cada kernel supera en aproximadamente 1 a 3 µs el tiempo mínimo de arranque que impone el hardware. En ejecución inmediata se añade un tiempo de $h$ por operación ($120\,h$ en total).

<!--en:a6caae63-->
Para evitar el envío por separado de cada kernel desde el anfitrión, las GPU de NVIDIA admiten *grafos CUDA*. El sistema de ejecución registra una sola vez la secuencia de lanzamientos de kernels y las direcciones fijas de sus búferes. Después vuelve a ejecutar toda la secuencia con un solo lanzamiento desde el anfitrión. Como las direcciones y las formas de los búferes quedan fijadas en el registro, las entradas se copian en esos mismos búferes antes de cada reejecución. Las salidas se sobrescriben en la reejecución siguiente.

<!--en:4e6fc1af-->
![Cronogramas del anfitrión y del dispositivo para una secuencia de kernels de corta duración. Con un lanzamiento por kernel, la GPU espera al anfitrión antes de ejecutar cada kernel y permanece inactiva entre uno y otro. Un grafo CUDA vuelve a ejecutar toda la secuencia con un solo lanzamiento, por lo que los kernels se ejecutan uno tras otro sin pausas.](../img/mdl-perf-kernel-replay.svg)

<!--en:80357d2a-->
La :numref:`fig_kernel_replay` compara los dos cronogramas. En ambos, los kernels tardan lo mismo en ejecutarse. La reejecución elimina el tiempo de inactividad entre ellos.

<!--en:9111087b-->
Con la configuración predeterminada, `torch.compile` (`fused`) apenas supera en velocidad a la ejecución inmediata. Como Inductor delega los productos matriciales en cuBLAS, no puede fusionar la activación $\tanh$ con esos productos. Además, sigue lanzando todos los kernels uno a uno desde Python y la GPU solo está ocupada durante aproximadamente el 15 % del tiempo de la llamada. Al activar los grafos CUDA con `mode='reduce-overhead'`, toda la secuencia vuelve a ejecutarse con un único lanzamiento. La llamada se acelera en un factor de aproximadamente $7\times$ y queda en unos 0.3 ms, el tiempo de ejecución efectivo en la GPU.

<!--en:b71a7efd-->
Al aplicar `mode='reduce-overhead'` al paso de entrenamiento del MLP de la :numref:`subsec_comp-wholestep`, el tiempo del paso también se reduce a menos de un milisegundo. La GPU trabaja durante los 0.25 ms previstos. El resto del tiempo transcurre en Python, en el corte en el grafo que provoca `autograd.grad`.

<!--en:460b5f69-->
`jax.jit` fusiona cada activación $\tanh$ directamente con el producto matricial que le sigue y vuelve a ejecutar la secuencia compilada mediante un búfer de comandos de XLA (grafo CUDA). La ejecución es aproximadamente $30\times$ más rápida que con el envío de operaciones en modo de ejecución inmediata. La GPU permanece ocupada durante casi toda la llamada, que dura unos 0.25 ms.

<!--en:70f26cee-->
## Límites de la compilación

<!--en:b55fbcfa-->
La compilación solo compensa si el programa ejecuta más de $n^*$ pasos y dedica un tiempo considerable a las cadenas de operaciones limitadas por el ancho de banda o al costo adicional de lanzamiento desde el anfitrión. Tenga en cuenta tres consideraciones prácticas:

<!--en:37625f26-->
* **Bifurcaciones que dependen de los valores de los tensores:** Registrar una pérdida escalar, evaluar `if loss < 0.1:` o usar índices que dependen de los datos (`x[x > 0]`) provoca cortes en el grafo o errores. Mantenga las lecturas desde el anfitrión fuera de las funciones compiladas y exprese las bifurcaciones dentro del grafo con `where`, `select` o `cond`.

<!--en:d85daa43-->
* **Cambios de forma:** Las secuencias de longitud variable o un minilote más pequeño al final de una época pueden provocar recompilaciones repetidas. Descarte o rellene el último minilote y agrupe las secuencias por longitud.

<!--en:797b1e6a-->
* **Depuración:** Los kernels compilados no se ejecutan línea por línea en Python. Primero compruebe y depure el código en modo de ejecución inmediata. Después, compílelo.

<!--en:30ac03ff-->
## Resumen

<!--en:df5d929c-->
En modo de ejecución inmediata, se ejecuta una operación a la vez. Cada kernel añade una latencia de envío $h$ desde el anfitrión y cada operación elemento a elemento requiere una transferencia de ida y vuelta a la DRAM. Antes de la ejecución, el registro de operaciones captura un grafo de cálculo mediante marcadores de posición simbólicos. Las bifurcaciones que dependen de los datos deben reescribirse con primitivas de selección u operaciones condicionales para evitar cortes en el grafo. Los cambios de forma provocan una recompilación, salvo que las dimensiones sean simbólicas. La fusión de operaciones reúne cadenas de operaciones elemento a elemento y reducciones por filas dentro del chip en kernels individuales. Así, tanto el tráfico de memoria como el tiempo de ejecución de `gelu_ish` se reducen a la novena parte. Para modelos y lotes pequeños, la reejecución de grafos CUDA elimina el costo adicional de lanzar cada kernel por separado desde el anfitrión.

<!--en:2294243a-->
## Ejercicios

<!--en:762f77d9-->
1. [code] **Bifurcaciones que dependen de los valores.** En la función `f` de la :numref:`subsec_comp-capture`, el grafo se corta en el `if`.
    1. Compile `f` con `fullgraph=True` y lea el mensaje de error. Reescriba la bifurcación con `torch.cond`, compruebe con `torch._dynamo.explain` que se captura un solo grafo y compare `torch.cond` con `torch.where`.
    1. Mida los tiempos de la versión original compilada y de la versión compilada con `torch.where`. Use `d2l.Benchmark` con una entrada de 8 elementos y con otra de $4000 \times 4000$. Explique la diferencia para cada tamaño.
    1. Describa un par de ramas para las que `torch.where`, que evalúa ambas, tenga un costo mayor que un corte en el grafo.

<!--en:0a7fd4f0-->
2. [code] **Cambios de forma.** `torch.compile` comprueba las formas de las entradas y vuelve a compilar si falla una comprobación (:numref:`subsec_comp-capture`).
    1. Compile `torch.tanh(x) * 2 + 1` con `recording_backend` y llame a la función con vectores de longitudes $8, 16, 32, \ldots, 8192$. Cuente las compilaciones y examine sus causas con `torch._logging.set_logs(recompiles=True)`.
    1. Repita el experimento en dos condiciones: primero con `dynamic=False` y luego con `torch._dynamo.mark_dynamic(x, 0)` antes de la primera llamada. ¿Cuántas compilaciones se producen en cada caso? ¿Cuándo es preferible usar `mark_dynamic`?

<!--en:a478c077-->
1. [code] **Bifurcaciones que dependen de los valores.** Durante el registro de operaciones, los marcadores de posición simbólicos sustituyen a los valores de los argumentos (:numref:`subsec_comp-capture`).
    1. Reescriba la bifurcación de `f` en dos versiones, una con `jnp.where` y otra con `jax.lax.cond`. Examine ambos jaxprs con `jax.make_jaxpr`. ¿Qué operaciones ejecuta cada uno en tiempo de ejecución?
    1. Aplique `jax.vmap` a la versión con `jax.lax.cond` sobre un lote de vectores y examine su jaxpr. ¿Qué ocurre con la operación condicional y por qué?
    1. Compile con JIT una función que elija la rama según `x.shape[0] > 4` y llámela con vectores de longitudes 3, 5 y 6. ¿Por qué funciona? ¿Cuántas veces se registran sus operaciones?

<!--en:7fb6b456-->
2. [code] **Cambios de forma.** Una función compilada con JIT se especializa para las formas de sus argumentos (:numref:`subsec_comp-capture`).
    1. Compile con JIT una función que devuelva `jnp.tanh(x).mean()` e incremente un contador de Python durante el registro de operaciones. Llámela con vectores de longitudes 100, 200 y 300, tres veces por longitud. Compare el tiempo de la primera llamada para cada longitud con el de las llamadas que usan la caché.
    1. Rellene cada entrada hasta la longitud 512 y pase una máscara o la longitud original para que un único registro de operaciones permita calcular la media exacta sin contar el relleno en los tres casos.
    1. Compare dos opciones: pasar la longitud como un array cuyo valor se representa simbólicamente durante el registro de operaciones o marcarla como argumento estático con `static_argnums`.

<!--en:e7515bd3-->
3. [code] **Fusión después de un producto matricial.** ● La compilación deja intacto un producto matricial grande, pero fusiona la cadena de operaciones elemento a elemento que le sigue. Considere `gelu_ish(a @ a)` para una matriz `a` de $n \times n$ en bf16, en una GPU con capacidad de cálculo máxima $P$, ancho de banda $\beta$ y punto de transición $I^* = P/\beta$. Modele el producto como limitado por cómputo ($2n^3/P$ segundos) y la cadena como limitada por el ancho de banda (en ejecución inmediata se transfieren $m = 18$ arrays de $n^2$ elementos de $b = 2$ bytes cada uno, frente a 2 arrays tras la fusión).
    1. Deduzca la cota $S(n)$ de la aceleración de la ejecución compilada respecto a la inmediata en función de $n, m, b, I^*$. Evalúela en la RTX 4090 ($I^* \approx 164$) para $n = 1024, 4096, 16384$ y halle el valor de $n$ para el que $S(n) = 1.1$.
    1. Mida los tiempos de ejecución inmediata y compilada de `gelu_ish(a @ a)` para $n = 256, 512, \ldots, 8192$. Represente en un mismo gráfico la aceleración medida y $S(n)$, y explique en qué casos difieren.

<!--en:54b376df-->
4. **Fusión de una reducción.** ● La función softmax por filas para una matriz de $R \times d$ en fp32 admite una implementación numéricamente estable con cinco operaciones en modo de ejecución inmediata: máximo por fila, resta, exponencial, suma por fila y división.
    1. Cuente las lecturas y escrituras en DRAM, conservando los términos proporcionales a $Rd$, tanto para los cinco kernels en ejecución inmediata como para un único kernel fusionado que mantiene cada fila en SRAM. Indique el factor de aceleración cuando el ancho de banda limita la ejecución.
    1. Si una fila supera la capacidad de la SRAM, determine el número mínimo de pasadas para dos métodos. El primero usa un kernel fusionado que calcula el máximo y la suma en pasadas distintas. El segundo usa una reducción en línea de una sola pasada que mantiene $m_j = \max(m_{j-1}, x_j)$ y $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$. Compruebe que $s_d = \sum_{j=1}^d e^{x_j - m_d}$.

<!--en:1472d075-->
5. [code] **Compilación del optimizador.** ● Reescriba el paso de la :numref:`subsec_comp-wholestep` con `torch.optim.Adam` (`zero_grad`, `backward`, `step`).
    1. Examine el paso con `torch._dynamo.explain`. ¿Cuántos grafos se capturan? ¿Dónde se producen los cortes?
    1. Cuente por separado el número mínimo de arrays del tamaño del conjunto de parámetros que se leen y se escriben en una actualización con SGD y en una con Adam (:numref:`sec_adam`). Mida el tiempo por paso en ejecución inmediata y compilada para ambos optimizadores. Explique por qué compilar la actualización aporta una mejora mayor con uno de los optimizadores.

<!--en:8e057904-->
5. [code] **Constantes fijadas durante el registro de operaciones.** El cuerpo en Python de una función compilada con JIT solo se ejecuta durante el registro de operaciones (:numref:`subsec_comp-capture`).
    1. Compile con JIT una función que devuelva `x + np.random.randn()`. Llámela dos veces, examine su jaxpr y explique las dos salidas.
    1. Suponga que una función de dropout compilada con JIT lee de una variable global de Python la clave de un generador de números pseudoaleatorios (PRNG). Explique qué ocurre en los pasos sucesivos cuando se reasigna la variable global y reescriba la función para que cada llamada genere una nueva máscara.

<!--en:56479ab6-->
6. [code] **Anchura a la que se igualan los tiempos de lanzamiento y cómputo.** ● Use la pila de 60 capas de la :numref:`subsec_comp-overhead` para investigar cuándo deja de ser importante la reejecución de kernels.
    1. Mida los tiempos de ejecución inmediata y de reejecución para profundidades $L \in [10, 200]$ con una anchura de 256. Ajuste $t(L) = c + sL$ a los tiempos de cada modalidad y compare las pendientes.
    1. Prediga a partir de $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ la anchura para la que el producto matricial de una capa tarda tanto en ejecutarse como en lanzarse. Mida después los tiempos de ejecución inmediata y de reejecución con una profundidad de 60 y anchuras de 64 a 4096. Compare la anchura a la que se igualan los tiempos de ejecución y de lanzamiento con su predicción.
    1. Obtenga el perfil de la pila en ejecución inmediata con `d2l.kernel_times` y `d2l.show_profile`. Compare la fracción del tiempo transcurrido durante la que el dispositivo está ocupado y el tiempo transcurrido por lanzamiento con los valores del perfil de la versión compilada.

<!--en:6c738e4b-->
[Discusiones](https://d2l.discourse.group/t/36789)

<!--en:291b8372-->
Compiladores, fusión de operaciones y captura de grafos<br>**captura de grafos y registro de operaciones · bifurcaciones que dependen de los valores y formas dinámicas · fusión de operaciones · compilación del paso completo · grafos CUDA**

<!--en:95a244b6-->
::: {.slide title="Por qué una activación de ocho operaciones transfiere 9× la cantidad mínima de bytes"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:51b17eea-->
- **Transferencias redundantes de ida y vuelta a la DRAM:** En ejecución inmediata, la cadena de 8 operaciones `gelu_ish(x)` lanza 8 kernels separados que en total leen 10 arrays y escriben 8 ($18 \times 61\text{ MiB} = 1.07\text{ GiB}$ frente a un mínimo de $122\text{ MiB}$).

<!--en:325b12e9-->
- **Envío de operaciones desde el anfitrión:** Con tensores pequeños, Python incurre en una latencia de lanzamiento $h$ ($10\text{--}100\,\mu\text{s}$) por cada uno de los 8 kernels.

<!--en:978513f3-->
- **Optimización con el compilador:** La fusión de operaciones conserva los resultados intermedios en registros y reduce el tráfico de DRAM en un factor de $9\times$. La reejecución de grafos CUDA requiere 1 sola llamada desde el anfitrión.

<!--en:e4292703-->
::: {.slide title="Diferenciación automática en ejecución inmediata frente a captura anticipada de grafos"}

<!--en:efcc5bd7-->
[Grafos de cálculo]{.kicker}

<!--en:759545f6-->
- **Por qué la diferenciación automática en ejecución inmediata llega demasiado tarde:** El registro de operaciones para la pasada hacia atrás se construye dinámicamente *durante* la pasada hacia adelante. Cuando el registro está listo, cada operación de la pasada hacia adelante ya ha incurrido en la latencia de lanzamiento $h$ del anfitrión y ha escrito su salida en la DRAM de la GPU.

<!--en:7cf22f1d-->
- **Captura anticipada de grafos:** Para integrar `add` en `relu` mediante fusión o planificar la reutilización de memoria, el compilador debe capturar los grafos de cálculo de las pasadas hacia adelante y hacia atrás *antes* de ejecutar los kernels.

<!--en:f7a1941e-->
::: {.slide title="Registro simbólico de operaciones y pipelines de compilación" only="pytorch"}

<!--en:97d34cad-->
[Registro con marcadores de posición]{.kicker}

<!--en:edbaa7ac-->
- **Cómo se registran las operaciones:** En la primera llamada, el framework ejecuta la función de Python con **marcadores de posición** simbólicos (trazadores) que tienen `shape` y `dtype`, pero carecen de valores numéricos. Registra cada operación tensorial primitiva en un grafo mientras desenrolla los bucles estáticos de Python.

<!--en:06427ed4-->
- **Traducción a bajo nivel y almacenamiento en caché (`torch.compile`):** TorchDynamo intercepta el código de bytes, AOTAutograd registra la pasada hacia atrás e Inductor genera kernels fusionados de Triton y C++ que se reutilizan si coinciden las formas y los tipos de datos.

<!--en:1629898a-->
::: {.slide title="Registro simbólico de operaciones y pipelines de compilación" only="jax"}

<!--en:97d34cad-2-->
[Registro con marcadores de posición]{.kicker}

<!--en:edbaa7ac-2-->
- **Cómo se registran las operaciones:** En la primera llamada, el framework ejecuta la función de Python con **marcadores de posición** simbólicos (trazadores) que tienen `shape` y `dtype`, pero carecen de valores numéricos. Registra cada operación tensorial primitiva en un grafo mientras desenrolla los bucles estáticos de Python.

<!--en:813d698d-->
- **Traducción a bajo nivel y almacenamiento en caché (`jax.jit`):** `jax.jit` registra las operaciones en un `jaxpr` tipado. XLA lo traduce a kernels fusionados de GPU y los almacena en caché según la forma y el tipo de datos de las entradas.

<!--en:2aaed29f-->
::: {.slide title="Tres estrategias del trazador ante bifurcaciones que dependen de los datos" only="pytorch"}

<!--en:e9cfaa0d-->
[Flujo de control]{.kicker}

<!--en:e2c608a3-->
- **1. Fijar la rama (`torch.jit.trace`):** Registra solo la rama que se ejecuta con una entrada de ejemplo. Es rápido, pero **da resultados incorrectos sin avisar** cuando las nuevas entradas requieren la otra rama.

<!--en:099f78fb-->
- **2. Rechazar la bifurcación (`fullgraph=True`):** Genera un error durante el registro y exige expresar la bifurcación con primitivas del grafo (`torch.where` o `torch.cond`) en un único programa fusionado.

<!--en:3e503c19-->
- **3. Volver a Python (opción predeterminada de `torch.compile`):** Introduce un **corte en el grafo** y sincroniza la GPU con Python para evaluar `if` antes de lanzar el grafo 2.

<!--en:95539374-->
::: {.slide title="Tres estrategias del trazador ante bifurcaciones que dependen de los datos" only="jax"}

<!--en:e9cfaa0d-2-->
[Flujo de control]{.kicker}

<!--en:f0340d49-->
- **1. Fijar la rama:** Registra solo la rama que se ejecuta con una entrada de ejemplo. Es rápido, pero **da resultados incorrectos sin avisar** cuando las nuevas entradas requieren la otra rama.

<!--en:aa74b647-->
- **2. Rechazar la bifurcación (`jax.jit`):** Genera un error durante el registro y exige expresar la bifurcación con primitivas del grafo (`jnp.where`/`lax.select` o `lax.cond`) en un único programa fusionado.

<!--en:b94bcc63-->
- **3. Volver a Python:** Se inserta un **corte en el grafo** y se sincroniza la GPU con Python para evaluar `if` antes de lanzar el grafo 2.

<!--en:45eb0d3f-->
::: {.slide title="Cortes en el grafo frente a torch.where en torch.compile" only="pytorch" layout="tall-output"}

<!--en:30d41c86-->
[Bifurcaciones que dependen de los valores en PyTorch]{.kicker}

<!--en:43f98baa-->
La función contiene la bifurcación `if x.sum() > 0:`, que depende de los datos. Al examinarla con `torch._dynamo.explain`, se observa cómo TorchDynamo divide el programa en ese punto:

<!--en:341b715a-->
- **Dos grafos, un corte:** El grafo 1 calcula `x * 2` y el escalar booleano `x.sum() > 0`. Python espera a que el dispositivo produzca ese valor y lo lee. Después envía a la GPU el trabajo del grafo 2 (`x + 1` o `x - 1`).

<!--en:893703c4-->
- **Reescritura con un solo grafo:** Al sustituir `if` por `torch.where(x.sum() > 0, x + 1, x - 1)` (o por `torch.cond`), se elimina la barrera de sincronización con el anfitrión y se captura un solo grafo (`fullgraph=True`).

<!--en:1bd2b4f7-->
::: {.slide title="TracerBoolConversionError frente a lax.select en jax.jit" only="jax"}

<!--en:98a6e086-->
[Bifurcaciones que dependen de los valores en JAX]{.kicker}

<!--en:9d846b3c-->
En JAX, si se intenta convertir el array booleano simbólico `x.sum() > 0` en un `bool` de Python dentro de `jax.jit`, se lanza de inmediato la excepción `TracerBoolConversionError`:

<!--en:e91d572f-->
- **`jax.lax.select` (o `jnp.where`):** Evalúa en un solo `jaxpr` ambas ramas, que realizan operaciones elemento a elemento de bajo costo. Selecciona la salida en el dispositivo sin sincronizarse con el anfitrión.

<!--en:75921dac-->
- **`jax.lax.cond`:** Compila una primitiva condicional que ejecuta solo la rama elegida cuando así se requiere (p. ej., para omitir un cálculo costoso).

<!--en:bf151a78-->
::: {.slide title="Comprobaciones de forma y dimensiones simbólicas en Dynamo" only="pytorch"}

<!--en:38a5ae77-->
[Formas dinámicas]{.kicker}

<!--en:e01a3cba-->
Los tamaños de los bloques y los límites de los bucles de cada kernel compilado se ajustan a las formas de los tensores. Por eso, al cambiar las longitudes de entrada, fallan las comprobaciones de forma y se vuelve a compilar:

<!--en:1d1ebe6a-->
- **Generalización simbólica automática:** Dynamo compila una vez para $n = 8$ y reutiliza el kernel de la caché en la segunda llamada con $n = 8$. Al encontrar $n = 16$, recompila con una dimensión entera simbólica (`SymInt` `s77`) que admite $n = 32$ sin otra compilación.

<!--en:c7d6ada6-->
::: {.slide title="Especialización para formas estáticas y almacenamiento en caché en jax.jit" only="jax"}

<!--en:8b31df1d-->
[Formas estáticas]{.kicker}

<!--en:5cbdc3cf-->
`jax.jit` almacena en caché los ejecutables compilados por XLA. La clave de caché se determina por los valores estáticos exactos de `shape` y `dtype` de cada argumento:

<!--en:e59c6465-->
- **Los efectos secundarios solo se producen durante el registro de operaciones:** El `print` de Python se ejecuta en la primera llamada para cada longitud distinta ($8, 16, 32$). La segunda llamada con longitud $8$ usa directamente el ejecutable en caché sin volver a ejecutar Python.

<!--en:122ef6af-->
::: {.slide title="Procesamiento de secuencias de longitud variable sin recompilación"}

<!--en:a8f5cb57-->
[Agrupación por longitud y relleno]{.kicker}

<!--en:2ca990ea-->
- **Longitudes variables sin relleno ($100, 128, 75$):** Cada nueva longitud de secuencia interrumpe el bucle de entrenamiento durante varios segundos mientras se recompila el programa.

<!--en:c941a3ce-->
- **Agrupación por longitudes que sean potencias de dos o múltiplos de 64:** Al rellenar las secuencias de longitudes $100$ y $75$ con tokens enmascarados hasta la longitud común de $128$, se compila y se almacena en caché **solo 1 kernel**.

<!--en:17435d92-->
- **Último lote de cada época:** Pasar siempre `drop_last=True` (o rellenar el último lote) al compilar para formas estáticas o al volver a ejecutar grafos CUDA.

<!--en:8e7c1fad-->
::: {.slide title="Fusión de operaciones sin transferencias intermedias de ida y vuelta a la DRAM externa al chip"}

<!--en:abb92aa8-->
[Fusión de operaciones]{.kicker}

<!--en:df199337-->
- **Resultados intermedios en registros:** Un kernel fusionado lee de la DRAM una sola vez cada elemento $x_i$, evalúa las $8$ operaciones de `gelu_ish` en los registros del chip y escribe el resultado final en la DRAM una sola vez:
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$

<!--en:ecfacf5c-->
::: {.slide title="Aceleración de 9× con gelu_ish fusionada, tal como predice el recuento de bytes"}

<!--en:6b0b22da-->
[Medición del efecto de la fusión]{.kicker}

<!--en:7ec80de5-->
Incluso después de la fusión, `gelu_ish` efectúa solo $\sim 12\text{ FLOPs}$ por cada $8\text{ B}$ en `float32` ($I \approx 1.5 \ll 82\text{ FLOP/byte}$). Por tanto, el ancho de banda sigue limitando tanto la ejecución inmediata como la compilada:

<!--en:9a5eef42-->
Comprobar siempre primero el resultado con `allclose`, porque la fusión puede cambiar el orden de las sumas de punto flotante. Ambas versiones transfieren datos a $0.6\text{--}0.9\text{ TB/s}$. El kernel compilado es **$8\text{--}11\times$ más rápido**, en consonancia con el factor de $9\times$ previsto a partir del recuento de bytes.

<!--en:f020f291-->
::: {.slide title="Efecto de fusionar la activación en un bloque de un GPT de mil millones de parámetros"}

<!--en:0f41375a-->
[Fusión en la FFN del Transformer]{.kicker}

<!--en:fb020f12-->
- **Cociente de tiempos independiente del recuento de tokens $M$:** Con $M = 8{,}192$ tokens ($d = 2048$, anchura de la capa oculta $4d = 8192$), las dos operaciones GEMM de la FFN en `bf16` tardan $\sim 3.3\text{ ms}$ a $165\text{ TFLOP/s}$.

<!--en:fbf2ba05-->
- **Activación en ejecución inmediata frente a activación fusionada:** Sin fusión, las 8 operaciones de `gelu_ish` transfieren $2.25\text{ GiB}$ ($\sim 2.4\text{ ms}$, el **$72\%$ del tiempo de las operaciones GEMM**). La fusión reduce el tráfico en un factor de $9\times$, hasta $256\text{ MiB}$ ($\sim 0.27\text{ ms}$, $< 8\%$ del tiempo de las operaciones GEMM).

<!--en:b0aecc63-->
::: {.slide title="Fusión automática frente a algoritmos por bloques diseñados a mano"}

<!--en:6f0bb91f-->
[Alcance de la fusión]{.kicker}

<!--en:8fcb6ff5-->
- **Fusión automática:** Cada cadena de operaciones elemento a elemento (activaciones, sumas residuales, AdamW) requiere 1 lectura y 1 escritura. Lo mismo ocurre en las reducciones por filas (RMSNorm, función softmax por filas) si cada fila cabe en la SRAM.

<!--en:74389371-->
- **Productos delegados a operaciones GEMM de biblioteca:** Los productos de matrices densas ($\mathbf{X}\mathbf{W}$) ya alcanzan un rendimiento cercano a $P$ con el cálculo por bloques de cuBLAS/CUTLASS. Se pueden fusionar en el epílogo la suma del sesgo y la activación.

<!--en:54566e14-->
- **Algoritmos específicos por bloques:** Evitar que se materialice en DRAM la matriz de atención de $T \times T$ requiere el cambio de escala en línea de la función softmax que aplica FlashAttention al procesar los bloques de claves y valores.

<!--en:9b7a3c79-->
::: {.slide title="Desglose del tiempo de un paso completo de entrenamiento de un MLP de 4 capas"}

<!--en:50434989-->
[Predicción del tiempo del paso completo]{.kicker}

<!--en:f84656f2-->
Considerar un paso completo de entrenamiento (pasada hacia adelante, pérdida por error cuadrático medio, pasada hacia atrás y actualización con SGD) de un MLP de 4 capas de anchura $1024$ con activaciones `gelu_ish`, para un lote de tamaño $B = 512$ en `float32` (modo `tf32` de los Tensor Core, $P = 82.6\text{ TFLOP/s}$):

<!--en:2211e57e-->
- **Cota inferior del tiempo de cómputo ($0.14\text{ ms}$):** Los cuatro productos matriciales de la pasada hacia adelante y los siete de la pasada hacia atrás requieren $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$. La primera capa no necesita el gradiente respecto a la entrada. En total, estos productos tardan $0.14\text{ ms}$ a $82.6\text{ TFLOP/s}$.

<!--en:7c74e082-->
- **Cota inferior del tiempo por ancho de banda ($0.10\text{ ms}$):** Al recorrer los $16\text{ MiB}$ de parámetros y los $2\text{ MiB}$ de activaciones en $\sim 6$ pasadas, se transfieren $\sim 96\text{ MiB}$. La transferencia tarda $0.10\text{ ms}$ a $1\text{ TB/s}$ ($\sim \mathbf{0.25\text{ ms}}$ de trabajo total en el dispositivo).

<!--en:0aeeeb76-->
- **Cota inferior del tiempo de lanzamiento en ejecución inmediata ($> 1.0\text{ ms}$):** Se envían $> 100$ operaciones pequeñas desde el anfitrión, cada una con una latencia de lanzamiento de $h \ge 10\,\mu\text{s}$. El paso queda **limitado por el costo adicional de lanzamiento** y tarda $5\text{--}10\times$ lo que requiere el trabajo en el dispositivo.

<!--en:330c08a8-->
::: {.slide title="Compilación del paso de entrenamiento: cortes en el grafo y lanzamientos de kernels" only="pytorch"}

<!--en:8600c8d3-->
[Compilación del paso completo]{.kicker}

<!--en:0741e018-->
Con la configuración predeterminada, `torch.compile(train_step)` acelera el paso de entrenamiento del MLP de 4 capas en un factor inferior a $2\times$ respecto a la ejecución inmediata. El tiempo por paso aún supera en un factor de $5\text{--}10\times$ la cota inferior del tiempo de ejecución en el dispositivo ($0.25\text{ ms}$):

<!--en:df1727e7-->
- **Por qué el costo adicional de lanzamiento sigue limitando el paso con `torch.compile` en su configuración predeterminada:** La llamada a `torch.autograd.grad` dentro de `train_step` provoca un corte en el grafo (`graphs: 2`). Además, la función envolvente de Python que genera Inductor sigue lanzando cada kernel compilado por separado desde la CPU.

<!--en:9d21f68c-->
::: {.slide title="Compilación del paso de entrenamiento en un único programa XLA" only="jax"}

<!--en:8600c8d3-2-->
[Compilación del paso completo]{.kicker}

<!--en:9533b79f-->
Con `jax.jit(train_step)` se capturan la pasada hacia adelante, el cálculo del valor y los gradientes con `jax.value_and_grad` y la actualización con SGD mediante `jax.tree.map`. Todo queda en un único ejecutable XLA que se envía a ejecución con una sola llamada:

<!--en:d0322705-->
- **Coincidencia con la estimación teórica de $0.25\text{ ms}$:** El paso compilado tarda $\sim 0.25\text{ ms}$ y se ejecuta aproximadamente **$100\times$ más rápido** que cuando JAX envía las operaciones en modo de ejecución inmediata, sin compilación JIT. El tiempo de compilación se amortiza en apenas unos cientos de pasos.

<!--en:7a6b5f11-->
::: {.slide title="Número de pasos n* para amortizar la compilación"}

<!--en:1daffbcc-->
[Amortización del tiempo de compilación]{.kicker}

<!--en:1e58277c-->
En el primer paso, el tiempo transcurrido en la captura del grafo, la optimización y la generación de código para los kernels es $t_{\textrm{compile}}$. Por eso, la compilación solo supone un ahorro de tiempo después de $n^*$ pasos:

<!--en:38972ab9-->
- **Ejemplo resuelto:** Si compilar tarda $t_{\textrm{compile}} = 30\text{ s}$ y el ahorro por paso es $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$, el tiempo de compilación se amortiza al cabo de $n^* = 3{,}000\text{ steps}$. Son pocos pasos para una ejecución de entrenamiento de $100{,}000$ pasos, pero en una evaluación rápida de $200$ pasos se pierde tiempo en total.

<!--en:8f28f083-->
- **Cachés de compilación persistentes:** Los compiladores pueden almacenar en una caché de disco los binarios compilados. En las siguientes ejecuciones del proceso, $t_{\textrm{compile}}$ pasa de decenas de segundos a una fracción de segundo.

<!--en:38d8e85d-->
::: {.slide title="Cuando la fusión no basta: costo adicional de lanzamiento en capas estrechas"}

<!--en:f9da750b-->
[Régimen limitado por el costo adicional de lanzamiento]{.kicker}

<!--en:1bd5f11e-->
La fusión de operaciones no puede combinar multiplicaciones de matrices consecutivas. Considerar una red de 60 capas lineales de $256 \times 256$ con activaciones $\tanh$ y un lote de tamaño $B = 64$ ($120$ operaciones por llamada a la pasada hacia adelante):

<!--en:2a0089e8-->
- **Trabajo del dispositivo por capa ($\sim 4\text{--}5\,\mu\text{s}$):** Cada capa requiere $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ y transfiere $384\text{ KiB}$. Según el modelo roofline, la cota inferior del tiempo por capa es de $< 0.5\,\mu\text{s}$. En la práctica, cada kernel tarda $\sim 1\text{--}3\,\mu\text{s}$ más que el tiempo mínimo de arranque que impone el hardware. Se ejecutan $2\text{--}3$ kernels por capa.

<!--en:2482d0b0-->
- **Costo de lanzamiento desde el anfitrión ($120\,h$):** Lanzar los $120\text{--}180$ kernels uno a uno desde Python ocupa al anfitrión durante $\gtrsim 2\text{ ms}$, frente a $\sim 0.3\text{ ms}$ de trabajo en la GPU. La GPU permanece inactiva el $\sim 85\%$ del tiempo.

<!--en:3a052097-->
::: {.slide title="Grafos CUDA: un solo registro y un lanzamiento desde el anfitrión por reejecución"}

<!--en:5f680546-->
[Reejecución de kernels]{.kicker}

<!--en:e0b06ad8-->
- **Fase de captura:** Durante una ejecución de calentamiento en un flujo dedicado, se registran en un grafo estático el descriptor de cada kernel, la forma de su cuadrícula y los punteros exactos a la memoria de la GPU.

<!--en:857648b6-->
- **Fase de reejecución (`cudaGraphLaunch`):** Con una sola llamada desde la CPU, el planificador de hardware de la GPU recibe el grafo completo de 60 o más kernels. Así se elimina el costo adicional $h$ de Python y del controlador por cada kernel.

<!--en:fc774bb0-->
- **Requisitos estáticos:** Las formas y las direcciones de los búferes quedan fijas. Dentro del grafo no se admiten formas dinámicas ni barreras de sincronización con el anfitrión (`item()`, `print`).

<!--en:c400a1d0-->
::: {.slide title="Aceleración de 7× en la red de 60 capas con la reejecución de grafos CUDA" only="pytorch"}

<!--en:cdf86c15-->
[Medición del efecto de la reejecución]{.kicker}

<!--en:5ddde116-->
Al comparar `eager`, `torch.compile` con la configuración predeterminada (`fused`) y `torch.compile(..., mode='reduce-overhead')` (`replayed`) en la red de 60 capas, se distingue el efecto de la fusión del de volver a ejecutar la secuencia de lanzamientos:

<!--en:432b7d5a-->
Con la configuración predeterminada de `torch.compile`, la GPU está ocupada solo durante el $\sim 15\%$ de la llamada porque Python sigue lanzando uno a uno los kernels de cuBLAS y Triton de cada capa. Con `mode='reduce-overhead'` se vuelven a ejecutar todos los kernels con un solo lanzamiento. La llamada se acelera en un factor de **$7\times$** y queda en los $\sim 0.3\text{ ms}$ durante los que la GPU está ocupada.

<!--en:770dd06d-->
::: {.slide title="Aceleración de 30× en la red de 60 capas con los búferes de comandos de XLA" only="jax"}

<!--en:cdf86c15-2-->
[Medición del efecto de la reejecución]{.kicker}

<!--en:df320349-->
En JAX, `jax.jit` fusiona cada activación $\tanh$ directamente con el kernel del producto matricial siguiente y vuelve a ejecutar la secuencia compilada mediante un búfer de comandos de XLA (grafo CUDA):

<!--en:48aed660-->
Una sola llamada desde Python envía a la GPU las operaciones de las 60 capas. La llamada dura $0.25\text{ ms}$ ($\sim 2\,\mu\text{s}$ por operación, con la GPU ocupada durante el $95\%$ de la llamada). La ejecución es aproximadamente **$30\times$ más rápida** que con el envío capa por capa en modo de ejecución inmediata.

<!--en:ab0b7e60-->
::: {.slide title="Reejecución del paso de entrenamiento del MLP en menos de 1 milisegundo" only="pytorch"}

<!--en:8d056c00-->
[Reejecución del paso]{.kicker}

<!--en:a4acdd5a-->
Al aplicar `mode='reduce-overhead'` al paso de entrenamiento del MLP de 4 capas, se registran dos grafos CUDA: uno para las pasadas hacia adelante y hacia atrás y otro para la actualización de parámetros. Así, el paso tarda menos de un milisegundo:

<!--en:3bf48f5a-->
- **Tiempo restante:** La GPU trabaja durante los $0.25\text{ ms}$ previstos. Los $\sim 0.5\text{ ms}$ restantes transcurren en Python, en el corte en el grafo que provoca `autograd.grad` entre las reejecuciones de los dos grafos.

<!--en:467c6b09-->
::: {.slide title="Cuándo conviene evitar la compilación: problemas prácticos"}

<!--en:aa8e1c30-->
[Dificultades prácticas]{.kicker}

<!--en:b933f104-->
Antes de compilar un modelo o un paso de entrenamiento, comprobar si se presenta alguno de estos cuatro problemas:

<!--en:572685f2-->
- **Ejecuciones cortas ($N_{\textrm{steps}} < n^*$):** Si un script solo procesa unas pocas decenas de lotes de evaluación, el tiempo de compilación $t_{\textrm{compile}}$ superará el ahorro total de tiempo de ejecución.

<!--en:d63c5674-->
- **Formas que cambian de un paso al siguiente:** Si se llama a una función compilada con una secuencia que crece en $1$ token en cada paso, se producen recompilaciones continuas. Para evitarlas, se agrupan las secuencias por longitud y se rellenan hasta la longitud fija de su grupo.

<!--en:f94069f3-->
- **Lecturas desde el anfitrión y registro de valores dentro del grafo:** Ejecutar `print(loss)` o evaluar `if loss.item() < 0.1:` dentro del paso compilado provoca cortes en el grafo o errores durante el registro de operaciones. Registrar los valores fuera de la función que ejecuta el paso compilado.

<!--en:1f035f14-->
- **Depuración línea por línea:** Las trazas de la pila de llamadas y los puntos de interrupción dentro de los kernels fusionados no se corresponden línea por línea con el código Python. Depurar siempre primero en modo de ejecución inmediata para comprobar los resultados numéricos.

<!--en:3add741d-->
::: {.slide title="Repaso de conceptos: aceleración por fusión, reejecución y relleno"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:39d9d799-->
Comprobar lo aprendido con tres casos de diseño de compiladores:

<!--en:f0114d27-->
1. Al aplicar la función softmax por filas a una matriz de $R \times d$ de tipo `float32`, se ejecutan $5$ kernels en modo de ejecución inmediata: `m = max(x)` (1 lectura), `y = x - m` (1 lectura, 1 escritura), `e = exp(y)` (1 lectura, 1 escritura), `s = sum(e)` (1 lectura), `p = e / s` (1 lectura, 1 escritura). Si cada fila cabe en la SRAM del chip, ¿qué factor de aceleración se deduce del recuento de transferencias al fusionar las operaciones de la función softmax en 1 kernel?

<!--en:75bb7db9-->
2. En un paso se lanzan $400$ kernels pequeños. El anfitrión tarda $h = 8\,\mu\text{s}$ en enviar cada uno a la GPU y esta tarda $1.5\text{ ms}$ en ejecutarlos todos. ¿Qué limita el tiempo del paso? ¿Qué factor máximo de aceleración se puede obtener con la reejecución de un grafo CUDA?

<!--en:975ef343-->
3. Un paso consiste en un solo producto de matrices de $8192 \times 8192$ en `bfloat16`. ¿Qué aceleración se obtiene al compilarlo?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e0349d1b-->
1. **Aceleración de $\mathbf{4\times}$:** Los 5 kernels de la ejecución inmediata requieren $5\text{ reads} + 3\text{ writes} = 8 Rd$ transferencias (sin contar los $O(R)$ escalares correspondientes a las filas). Una sola reducción fusionada en SRAM requiere $1\text{ read} + 1\text{ write} = 2 Rd$ transferencias ($8/2 = 4\times$).

<!--en:51d80e70-->
2. **Limitado por el costo adicional de envío:** El envío desde el anfitrión tarda $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$. La reejecución del grafo CUDA requiere un solo lanzamiento desde el anfitrión y reduce el tiempo por paso ($3.2\text{ ms} \to 1.5\text{ ms}$), con una **aceleración de $\approx 2.1\times$**.

<!--en:659f4fa9-->
3. **$1.0\times$ (sin aceleración):** La operación GEMM de $8192^2$ ya está limitada por cómputo y alcanza cerca de $165\text{ TFLOP/s}$ en un solo kernel de cuBLAS. No hay transferencias de operaciones elemento a elemento que se puedan fusionar ni esperas entre lanzamientos que se puedan ocultar.

<!--en:f4457fb8-->
::: {.slide title="Resumen: captura de grafos, fusión de operaciones y reejecución" only="pytorch"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:563b900a-->
| Mecanismo del compilador | Régimen al que se aplica | Cómo funciona | Ejemplo del capítulo |

<!--en:8263733d-->
| **Registro simbólico de operaciones** | Requisito previo | Ejecuta Python una vez con marcadores de posición que indican la forma y el tipo de datos (`TorchDynamo`) | Captura los bucles estáticos. Las bifurcaciones que dependen de los valores requieren `torch.where` o `torch.cond` |

<!--en:59a0788b-->
| **Especialización por forma** | Requisito previo | Ajusta el tamaño de los bloques de datos a las formas de entrada (condiciones de validez de `SymInt`) | Para evitar la recompilación, las secuencias de longitud variable requieren relleno o agrupación por longitud |

<!--en:7daea1cf-->
| **Fusión de operaciones** | **Limitado por el ancho de banda** | Fusiona cadenas de operaciones elemento a elemento y reducciones por filas en SRAM, con solo 1 lectura y 1 escritura en DRAM | Tráfico de las 8 operaciones de `gelu_ish`: $18 \to 2$ arrays (**aceleración de $9\times$**) |

<!--en:dc4b89d7-->
| **Reejecución de grafos CUDA** | **Limitado por el costo adicional de lanzamiento** | Registra los descriptores de lanzamiento de los kernels y sus punteros. Vuelve a ejecutar toda la secuencia con 1 llamada desde el anfitrión | Aceleración de **$7\times$** en la pila de 60 capas de anchura 256 |

<!--en:b65fbe32-->
| **Paso de amortización $n^*$** | Evaluación del costo | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | El costo de varios segundos de compilación se amortiza en $> 10^3$ pasos de entrenamiento |

<!--en:6cd48167-->
::: {.slide title="Resumen: captura de grafos, fusión de operaciones y reejecución" only="jax"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:563b900a-2-->
| Mecanismo del compilador | Régimen al que se aplica | Cómo funciona | Ejemplo del capítulo |

<!--en:b929d424-->
| **Registro simbólico de operaciones** | Requisito previo | Ejecuta Python una vez con marcadores de posición que indican la forma y el tipo de datos (`jaxpr`) | Captura los bucles estáticos. Las bifurcaciones que dependen de los valores requieren `lax.select` o `lax.cond` |

<!--en:1d31f496-->
| **Especialización por forma** | Requisito previo | Ajusta el tamaño de los bloques de datos a las formas de entrada (caché por forma estática) | Para evitar la recompilación, las secuencias de longitud variable requieren relleno o agrupación por longitud |

<!--en:7daea1cf-2-->
| **Fusión de operaciones** | **Limitado por el ancho de banda** | Fusiona cadenas de operaciones elemento a elemento y reducciones por filas en SRAM, con solo 1 lectura y 1 escritura en DRAM | Tráfico de las 8 operaciones de `gelu_ish`: $18 \to 2$ arrays (**aceleración de $9\times$**) |

<!--en:d373e0ed-->
| **Reejecución de grafos CUDA** | **Limitado por el costo adicional de lanzamiento** | Registra los descriptores de lanzamiento de los kernels y sus punteros. Vuelve a ejecutar toda la secuencia con 1 llamada desde el anfitrión | Aceleración de **$30\times$** en la pila de 60 capas de anchura 256 |

<!--en:b65fbe32-2-->
| **Paso de amortización $n^*$** | Evaluación del costo | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | El costo de varios segundos de compilación se amortiza en $> 10^3$ pasos de entrenamiento |
