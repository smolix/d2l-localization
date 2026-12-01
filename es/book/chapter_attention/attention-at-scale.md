<!--en:21ed8922-->
# El costo de la atención

<!--en:16f930dc-->
Los modelos de lenguaje de contexto largo procesan decenas o cientos de miles de tokens en una sola pasada. Como la autoatención densa calcula una puntuación para cada par de posiciones, tanto el número de operaciones aritméticas como la huella de memoria de una implementación directa crecen de forma cuadrática con la longitud de la secuencia $n$. Con $n = 8{,}192$, una sola cabeza de atención evalúa $6.7 \times 10^7$ pares de consulta y clave (256 MiB en float32 para las puntuaciones).

<!--en:c0082157-->
Durante varios años se dio por sentado que la atención exacta requería memoria $O(n^2)$. Después, :citet:`Rabe.Staats.2021` se basaron en el algoritmo de la *función softmax en línea* (en inglés, online softmax) de :citet:`Milakov.Gimelshein.2018` y demostraron que la atención exacta nunca requiere materializar la matriz de puntuaciones de $n \times n$. *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` llevó este cálculo por bloques a un kernel de GPU diseñado para reducir las transferencias de datos. El kernel calcula la atención más rápido que la implementación directa y su consumo de memoria crece de forma lineal con la longitud de la secuencia.

<!--en:48391ea4-->
En esta sección contamos las operaciones de punto flotante (en inglés, floating-point operations, FLOP) de la atención densa, calculamos cuánta memoria requiere y medimos el tiempo de ejecución y el consumo de memoria en una GPU. A continuación deducimos la regla para calcular la función softmax en línea por bloques. Comparamos una implementación por bloques y los kernels fusionados de FlashAttention con la implementación directa que materializa la matriz completa.

<!--en:7029e66f-->
## Crecimiento cuadrático del tiempo y la memoria

<!--en:6450278a-->
### Recuento de operaciones de punto flotante

<!--en:dfc24cb3-->
Consideremos una capa de autoatención multicabeza de anchura $d$ que tiene $H$ cabezas de anchura $d_h = d/H$ y procesa $n$ tokens. Si al recuento de operaciones de la atención multicabeza (véase la :numref:`sec_multihead-attention`) le sumamos el costo de aplicar la función softmax a cada fila, obtenemos

<!--en:9cb0e42f-->
El término cuadrático $4n^2 d$ incluye $2n^2 d_h$ operaciones para $\mathbf{Q}\mathbf{K}^\top$ y $2n^2 d_h$ para $\mathbf{A}\mathbf{V}$ en cada una de las $H$ cabezas. Este término supera al término lineal de las proyecciones, $8nd^2$, cuando $n > 2d$. En GPT-2 small ($d = 768$, $n =
1{,}024$), las proyecciones aún predominan. Para un modelo con $d = 4{,}096$ y $n = 131{,}072$, el cociente es $n / (2d) = 16$. Por tanto, calcular las puntuaciones y combinar los valores requiere $16\times$ el número de operaciones de punto flotante de las proyecciones de atención. Al incluir la red prealimentada (en inglés, feed-forward network) del :numref:`chap_transformers`, ese costo equivale aproximadamente a $5\times$ el costo de los términos lineales del bloque Transformer. El punto en que se igualan los costos cuadrático y lineal del bloque pasa a $n \approx 6d$.

<!--en:48a706c9-->
### Cálculo del consumo de memoria

<!--en:edae7f4e-->
Con contextos largos, la memoria suele convertirse en un cuello de botella antes que el cálculo aritmético. Una implementación directa materializa tanto la matriz de puntuaciones de $n \times n$ como la matriz de pesos de $n \times n$ que produce la función softmax. En float32, ambas matrices ocupan en total $8n^2$ bytes por cabeza y por secuencia, frente a $O(nd)$ de memoria para las proyecciones. Para una cabeza de anchura $d_h = 64$ con $n = 8{,}192$, los tensores $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ocupan apenas 6 MiB en conjunto, mientras que los dos búferes de $n \times n$ ocupan 512 MiB. Con $n =
131{,}072$, una sola matriz de atención en float32 requeriría 64 GiB. Durante el entrenamiento, guardar los pesos de atención de las 12 cabezas de cada una de las 12 capas de GPT-2 small con $n = 8{,}192$ requeriría $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ por secuencia.

<!--en:d44239df-->
Comprobamos la predicción de $8n^2$ bytes de memoria temporal para una sola cabeza en float32 ($d_h = 64$) con `d2l.peak_memory` (véase la :numref:`sec_use_gpu`):

<!--en:2eb22e82-->
Evaluamos `d2l.peak_memory(attention, Q, Q, Q)` para longitudes de secuencia $n \in \{2048, 4096, 8192, 16384\}$. Confirmamos que, cada vez que se duplica $n$, se cuadruplica la cantidad de memoria temporal que se reserva, tal como predice la expresión $8n^2$ bytes:

<!--en:5a6686fd-->
### Medición del tiempo de ejecución

<!--en:ade9406e-->
Medimos el tiempo de la misma pasada hacia adelante (en inglés, forward pass) con `d2l.Benchmark` (véase la :numref:`sec_use_gpu`). Confirmamos que el tiempo de ejecución crece de forma cuadrática cuando $n$ es lo bastante grande para amortizar la latencia de lanzamiento de los kernels ($n \ge 8{,}192$):

<!--en:046ed865-->
## Atención exacta sin la matriz de puntuaciones

<!--en:58795325-->
### Función softmax en línea por bloques

<!--en:9e4ecd91-->
Consideremos el denominador de la función softmax $\sum_{j'} \exp(a_{j'})$ y el máximo de la fila $\max_{j'} a_{j'}$, que garantiza la estabilidad numérica (véase la :numref:`subsec_softmax-implementation-revisited`). A primera vista, parece que hacen falta las $n$ puntuaciones para calcular ambas cantidades antes de ponderar cualquier valor. La *función softmax en línea* :cite:`Milakov.Gimelshein.2018` evita las dos pasadas. Procesa las claves en bloques de tamaño $c$ y actualiza tres cantidades por consulta. Son el máximo acumulado $m$, el factor de normalización $s =
\sum_j e^{a_j - m}$ y el acumulador de valores $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

<!--en:020f3bc1-->
Cuando llega un nuevo bloque con puntuaciones $\{a_j\}$ y valores $\{\mathbf{v}_j\}$, el máximo acumulado pasa a $m' = \max(m, \max_j a_j)$. Para actualizarlo, cambiamos la escala del factor de normalización $s$ y del acumulador de valores $\mathbf{o}$ que traemos del bloque anterior. Multiplicamos ambos por $e^{m - m'}$:

<!--en:fad3f39b-->
Por ejemplo, si las puntuaciones del bloque 1 son $(1, 3)$, entonces $m = 3$ y $s = e^{-2} +
e^0 \approx 1.135$. Si las puntuaciones del bloque 2 son $(5, 2)$, el nuevo máximo es $m' =
5$. Por tanto, multiplicamos la suma del bloque 1 por $e^{3 - 5} = e^{-2}$ y le añadimos $e^{5 - 5} + e^{2 - 5}$. Así obtenemos $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$, el mismo denominador que obtendríamos con la función softmax estándar si conociéramos de antemano el máximo global $5$. Tras el último bloque, $\mathbf{o} / s$ coincide con $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ salvo por el redondeo de punto flotante. En cada momento solo necesitamos mantener en memoria una franja de puntuaciones de $n \times c$ (:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`).

<!--en:0bf51322-->
![La función softmax en línea recorre la matriz de puntuaciones por bloques de claves. En memoria solo se conserva la franja actual de puntuaciones de $n \times c$, junto con los máximos acumulados, los factores de normalización y los acumuladores de valores de todas las consultas ($\mathbf{m}, \mathbf{s}, \mathbf{O}$). Nunca se almacena la matriz completa de $n \times n$.](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### Implementación por bloques

<!--en:9d2dadf5-->
Comparamos `causal_attention`, que usa la matriz completa, con `chunked_attention`, que recorre los bloques de claves y valores de anchura `chunk_size=512` según la :eqref:`eq_online-softmax`. Para inicializar $m$ y enmascarar las posiciones futuras usamos `finfo(dtype).min`. Así evitamos $-\infty - (-\infty) = \mathrm{NaN}$ cuando la máscara causal cubre un bloque entero (véase el ejercicio :exref:`ex_attention-at-scale-running-maximum`d).

<!--en:06220664-->
`chunked_attention` reproduce el resultado de `causal_attention` con la precisión de float32 ($\sim
10^{-6}$) y reduce el consumo máximo de memoria de $O(n^2)$ a $O(nc)$:

<!--en:2275195b-->
Al comparar las mediciones de `d2l.peak_memory` para $n \in \{2048, 4096, 8192, 16384\}$, comprobamos que con `chunked_attention` el consumo de memoria pasa del crecimiento cuadrático $O(n^2)$ de `causal_attention` a un crecimiento lineal $O(nc)$:

<!--en:764ff8bd-->
### Tráfico de memoria y kernels fusionados

<!--en:d72194f6-->
Las unidades de cálculo de una GPU ejecutan operaciones matriciales a una velocidad varios órdenes de magnitud mayor que la de transferencia de datos de la memoria externa al chip. Por ejemplo, una RTX 4090 alcanza $\sim 165$ TFLOP/s en float16, frente a un ancho de banda de memoria de $\sim 1$ TB/s (véase el :numref:`chap_performance`). Las tarjetas para centros de datos usan memoria de alto ancho de banda (en inglés, high-bandwidth memory, HBM) y la RTX 4090 usa GDDR6X. Al igual que en el artículo sobre FlashAttention, usamos HBM para referirnos a la memoria del dispositivo en ambos casos. La atención directa está *limitada por el ancho de banda de memoria*. Escribe en la HBM la matriz de puntuaciones de $n \times n$ y la vuelve a leer para aplicar la función softmax. Luego escribe en la HBM los $n \times n$ pesos y los vuelve a leer para multiplicarlos por $\mathbf{V}$. Así transfiere $4n^2$ números de punto flotante entre el chip y la memoria del dispositivo, con baja intensidad aritmética (ejercicios :exref:`ex_attention-at-scale-arithmetic-intensity` y :exref:`ex_attention-at-scale-tiled-traffic`). Un bucle de Python como el de `chunked_attention` sigue lanzando kernels de GPU separados que leen cada franja de $n \times c$ de la HBM y la vuelven a escribir allí. Por eso reduce la cantidad máxima de memoria reservada sin reducir el tráfico total de datos en HBM.

<!--en:ed6b492c-->
*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` divide en bloques tanto las consultas como las claves. Así, cada bloque de puntuaciones y las cantidades acumuladas $(m, s, \mathbf{o})$ permanecen íntegramente en la SRAM rápida del chip durante todo el bucle, sin pasar por la HBM. Para la pasada hacia atrás (en inglés, backward pass), la pasada hacia adelante solo guarda un escalar por consulta en lugar de los $n \times n$ pesos de atención. Ese escalar es el logaritmo del factor de normalización $\ell = m + \log s$ (memoria $O(n)$). Durante la retropropagación se vuelven a calcular en el chip los bloques de puntuaciones.

<!--en:2713da21-->
Comparamos el rendimiento del kernel fusionado de FlashAttention que ofrece el framework con el de `causal_attention`. Usamos $B = 2$ secuencias, $H = 8$ cabezas, $d_h = 64$ y $n = 8{,}192$ en float16. Al ejecutar también el kernel fusionado sin máscara, distinguimos la aceleración que se obtiene al eliminar el tráfico de puntuaciones y pesos de orden $O(n^2)$ en la HBM de la aceleración de $\sim 1.5\times$ que se obtiene al omitir los bloques que la máscara causal cubre en el triángulo superior:

<!--en:65dda751-->
El kernel fusionado es `F.scaled_dot_product_attention`.

<!--en:2eb60036-->
El kernel fusionado es `jax.nn.dot_product_attention` con `implementation='cudnn'`.

<!--en:68692f2e-->
El kernel fusionado reduce el consumo de memoria temporal de $\sim 4$ GiB ($16 \cdot 4n^2$ bytes) a unas pocas veces los 16 MiB que ocupa la salida. Se ejecuta varias veces más rápido que la atención directa y se acerca al throughput máximo de la GPU en operaciones matriciales. Sin embargo, incluso con kernels fusionados, la atención exacta sigue necesitando $\Theta(n^2 d)$ operaciones aritméticas. Para lograr un tiempo de ejecución lineal con la longitud de la secuencia, hay que cambiar el propio mecanismo de atención, como veremos en la :numref:`sec_windowed-linear-attention`.

<!--en:30ac03ff-->
## Resumen

<!--en:4277568f-->
Los términos principales del recuento de operaciones de punto flotante de la autoatención densa suman $8nd^2 + 4n^2d$ por capa. Por tanto, el costo cuadrático de calcular las puntuaciones y combinar los valores supera el costo lineal de las proyecciones cuando $n > 2d$. Materializar dos matrices de $n \times n$, una de puntuaciones y otra de pesos, exige reservar $8n^2$ bytes por cabeza en float32. En las GPU modernas, el tráfico de estas matrices hace que el ancho de banda de memoria limite el rendimiento de la atención directa. La función softmax en línea elimina ambos búferes de $n \times n$ y conserva el resultado exacto. Para ello, procesa las claves por bloques y mantiene un máximo acumulado $m$, un factor de normalización $s$ y un acumulador de valores $\mathbf{o}$. Cada vez que aumenta $m$, las sumas parciales se multiplican por $e^{m - m'}$. FlashAttention fusiona las operaciones de esta recurrencia por bloques y mantiene los resultados intermedios en la SRAM rápida del chip. Así reduce a $O(n)$ el consumo de memoria fuera del chip y acelera varias veces la ejecución de la atención exacta, con el mismo recuento de $\Theta(n^2 d)$ operaciones aritméticas.

<!--en:2294243a-->
## Ejercicios

<!--en:bb716442-->
1. **Cálculo a mano de la función softmax en línea.** Una consulta se compara con cuatro claves repartidas en dos bloques de dos. Las puntuaciones son $(0, 2)$ en el primer bloque y $(1, 3)$ en el segundo. Los valores son $1, 2$ en el primer bloque y $3, 4$ en el segundo.
    1. Aplique la :eqref:`eq_online-softmax` bloque por bloque a partir de $m = -\infty$, $s = 0$ y $o = 0$. Anote $m$, $s$ y $o$ después de cada bloque. Obtenga la salida al dividir el acumulador de valores por el factor de normalización.
    1. Calcule directamente los cuatro pesos de la función softmax y compruebe que dan la misma salida.
    1. Después del último bloque, calcule $\ell = m + \log s$ y vuelva a calcular cada uno de los cuatro pesos como $e^{a_j - \ell}$ a partir de su propia puntuación. Compruebe que coinciden con los pesos del apartado anterior y que suman uno. Explique por qué basta con conservar $\ell$ en lugar de $m$ y $s$ para la pasada hacia atrás de un kernel fusionado.

<!--en:c6f562c4-->
1. [code] **El máximo acumulado.** Elimine el máximo acumulado de `chunked_attention` para que el estado sume directamente los términos $e^{a_j}$. Ejecute la función con $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ y las variables de estado $s$, $\mathbf{O}$ en float16. Multiplique las consultas por un factor de $10$ antes de la ejecución.
    1. Antes de ejecutar la función, calcule el mayor exponente $x$ para el que $e^x$ es finito en float16. Estime qué fracción de las puntuaciones escaladas supera ese exponente si las consultas y las claves tienen anchura $64$ y sus elementos son independientes y siguen una distribución normal estándar.
    1. Ejecute la función modificada e indique en qué operación aparece el primer valor infinito o indefinido.
    1. Explique por qué mantener $m$ garantiza que ningún exponente supere cero. Con el redondeo al más cercano y desempate al par, un término $e^{a_j - m'}$ se redondea a cero si es menor o igual que la mitad del menor número positivo representable en float16. Para una fila de $n$ claves, acote la contribución total de esos términos a $s$ en relación con la del término de mayor puntuación.
    1. `chunked_attention` inicializa $m$ con el valor finito más negativo del tipo de datos y usa ese mismo valor para enmascarar las puntuaciones. Tome $n = 2c$ para bloques de $c$ claves y haga que el bucle recorra los dos bloques de claves en orden inverso. Así, para una consulta del primer bloque de la secuencia, todas las puntuaciones del primer bloque que se visita quedan enmascaradas. Siga la evolución de $m$, $s$ y $\mathbf{O}$ para esa consulta a lo largo de las dos iteraciones y demuestre que la salida final sigue siendo exacta.
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **Combinación de estados parciales.** Fije una consulta con puntuaciones $a_j$ y valores $\mathbf{v}_j$. Para un conjunto $B$ de claves, considere la terna $(m_B, s_B,
   \mathbf{o}_B)$ que se obtiene al aplicar la :eqref:`eq_online-softmax` solo a las claves de $B$. Llame a esta terna estado parcial de $B$. Así, $\mathbf{o}_B / s_B$ es la salida de la atención restringida a $B$.
    1. Deduzca el estado parcial de $B \cup B'$ a partir de los estados parciales de los conjuntos disjuntos $B$ y $B'$. Demuestre que la :eqref:`eq_online-softmax` es el caso particular en el que $B'$ consta de un solo bloque.
    1. Demuestre que esta operación es asociativa y conmutativa. Deduzca que los bloques de claves se pueden procesar en cualquier orden o en paralelo. En el segundo caso, los estados parciales se pueden combinar en un árbol de profundidad $\lceil \log_2 (n/c) \rceil$ para bloques de $c$ claves. Explique por qué esto importa cuando, durante la generación, una sola consulta atiende a una caché de claves y valores que abarca una secuencia larga.
    1. Sustituya el par $(m_B, s_B)$ por un solo número $\ell_B = m_B +
       \log s_B$ y la terna por $(\ell_B, \bar{\mathbf{o}}_B)$, con $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$. Exprese los valores $\ell$ y $\bar{\mathbf{o}}$ del estado combinado en función de estas cantidades. Demuestre que $\bar{\mathbf{o}}$ es una combinación convexa de $\bar{\mathbf{o}}_B$ y $\bar{\mathbf{o}}_{B'}$ y que los pesos de esa combinación dependen solo de $\ell_B$ y $\ell_{B'}$.

<!--en:98279925-->
1. **Intensidad aritmética de la atención.** Considere una cabeza con $n$ consultas y otras tantas claves, todas de anchura $d_h$, y valores de anchura $d_v$. Los dos productos matriciales, $\mathbf{Q}\mathbf{K}^\top$ y el producto de los pesos por $\mathbf{V}$, requieren $2n^2 d_h$ y $2n^2 d_v$ operaciones de punto flotante, respectivamente. La función softmax requiere unas pocas operaciones por puntuación.
    1. Suponga que la matriz de puntuaciones se escribe en memoria una vez y que la función softmax la lee una vez. La salida de la función también se escribe una vez y se lee una vez para multiplicarla por la matriz de valores. Todos los datos están en precisión simple. Cuente los bytes transferidos en esas cuatro pasadas, al leer $\mathbf{Q}$, $\mathbf{K}$ y $\mathbf{V}$ y al escribir la salida.
    1. Calcule el cociente entre el número de operaciones aritméticas, sin incluir las de la función softmax, y el número de bytes transferidos. Tome el límite cuando $n \to \infty$, con $d_h$ y $d_v$ fijos. Demuestre que el límite es $(d_h + d_v)/8$ e indique cómo cambia al incluir las operaciones de la función softmax.
    1. Vuelva a calcular el límite para entradas y puntuaciones en un formato de 16 bits. Consulte en la :numref:`tab_gpu_specs` el throughput para operaciones de 16 bits y el ancho de banda de memoria de una H100 o una B200. Divida el throughput por el ancho de banda para obtener el cociente en operaciones por byte. Determine si el rendimiento de la atención con $d_h = d_v = 64$ en esa GPU está limitado por el cálculo o por el tráfico de memoria.
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **Tráfico de memoria en el cálculo por bloques.** ● Según el ejercicio :exref:`ex_attention-at-scale-arithmetic-intensity`a, la atención directa transfiere $4n^2$ números de punto flotante entre la GPU y la memoria principal, además de los términos lineales en $n$. La matriz de puntuaciones y la matriz de pesos se escriben y se leen una vez cada una. Omita todo el tráfico lineal en $n$.
    1. Suponga que `chunked_attention` ejecuta una operación a la vez y que cada operación lee sus entradas de la memoria principal y escribe allí su salida. Calcule, en función de $n$, $c$ y $d_h$, cuántos números de punto flotante se transfieren para las franjas de puntuaciones y cuántos para $\mathbf{Q}$ y el acumulador $\mathbf{O}$. Calcule también cuántas operaciones se lanzan. ¿Cuáles de estas cantidades disminuyen con el cálculo por bloques respecto a la atención directa?
    1. Un kernel fusionado mantiene un bloque de $b$ consultas, su acumulador de salida, un bloque de $b$ claves y otro de $b$ valores en una memoria rápida con capacidad para $M$ números de punto flotante, de modo que $4bd_h \leq M$. Las puntuaciones de un bloque y los valores acumulados de $m$ y $s$ también permanecen en la memoria rápida. El kernel carga cada bloque de consultas una sola vez y lo combina sucesivamente con todos los bloques de claves y valores a medida que los lee. Luego escribe cada bloque de salida una sola vez. Demuestre que, si se omiten los términos lineales, el kernel transfiere $2n^2 d_h / b$ números de punto flotante. Demuestre que con el mayor bloque admisible se obtiene $\Theta(n^2 d_h^2 / M)$, la cota que :citet:`Dao.Fu.Ermon.ea.2022` demuestran para FlashAttention.
    1. Calcule el cociente entre el tráfico del kernel fusionado y el de la atención directa para $d_h \in \{64, 128, 256\}$ con $M = 2^{16}$. Indique cómo limita la anchura de la cabeza la ventaja del cálculo por bloques.
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[Discusiones](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
Atención a gran escala: ancho de banda de memoria, función softmax en línea y FlashAttention<br>**crecimiento cuadrático de las operaciones de punto flotante y la memoria · intensidad aritmética · función softmax en línea por bloques · cálculo por bloques en SRAM · FlashAttention**

<!--en:c754923b-->
::: {.slide title="Por qué la memoria limita la atención en contextos largos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:bcbffd69-->
- **Crecimiento cuadrático de la memoria temporal ($8n^2$ bytes por cabeza en FP32):** Al materializar las dos matrices de $n \times n$, la de puntuaciones y la de pesos de la función softmax, se consumen $8\text{ MiB}$ con $n = 1{,}024$, $512\text{ MiB}$ con $n = 8{,}192$ y **$128\text{ GiB}$ por cabeza** con $n = 131{,}072$.

<!--en:c300a3a8-->
- **Efecto multiplicador en el entrenamiento:** Guardar los pesos de las $144$ cabezas de GPT-2 small con $n = 8{,}192$ requiere $36\text{ GiB}$ por secuencia.

<!--en:f28faad3-->
- **El avance:** La función softmax en línea (Milakov y Gimelshein en 2018 y Rabe y Staats en 2021) y **FlashAttention** (Dao et al., 2022) calculan la atención *exacta* con **memoria $O(n)$**.

<!--en:b965d9fe-->
::: {.slide title="Recuento de operaciones de punto flotante: cuándo el cálculo de puntuaciones y la combinación de valores superan a las proyecciones"}

<!--en:a6091560-->
[Crecimiento del costo aritmético]{.kicker}

<!--en:2c16ea03-->
- **Desglose de las operaciones de punto flotante por capa:**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **Cociente que determina el punto de cruce:** Al dividir el costo cuadrático de calcular las puntuaciones y combinar los valores ($4n^2d$) entre el costo lineal de las proyecciones ($8nd^2$), se obtiene $n / (2d)$.

<!--en:d13ad3d5-->
- **Contextos cortos y largos:** Con $d = 768, n = 1{,}024$, predominan las proyecciones ($n/2d = 0.67$). Con $d = 4{,}096, n = 131{,}072$, calcular las puntuaciones de atención y combinar los valores requiere **$16\times$** el número de operaciones de punto flotante de todas las proyecciones juntas.

<!--en:09b52f6b-->
::: {.slide title="Consumo de memoria temporal: 8n² bytes"}

<!--en:4c20aac5-->
[Reserva de memoria]{.kicker}

<!--en:743f1884-->
¿Por qué la implementación directa de la atención reserva $8n^2$ bytes de memoria temporal por cabeza en `float32`?

<!--en:ae373635-->
- **Dos matrices de $n \times n$ en memoria:** `scores = Q @ K.T / sqrt(d_h)` reserva $4n^2$ bytes y `softmax(scores)` reserva un segundo búfer de $4n^2$ bytes para los pesos antes de multiplicarlos por `V`.

<!--en:14e5ccac-->
- **Las entradas ocupan muy poca memoria en comparación:** Con $n = 8{,}192, d_h = 64$, los tensores de entrada $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ocupan solo $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$ en total. Los dos búferes de $n \times n$ consumen **$512\text{ MiB}$** ($85\times$ la memoria de las entradas).

<!--en:fc378388-->
::: {.slide title="Medición en GPU del crecimiento cuadrático del tiempo y la memoria"}

<!--en:05c5a477-->
[Pruebas de rendimiento]{.kicker}

<!--en:25e85e8e-->
Al medir el consumo máximo de memoria temporal (`d2l.peak_memory`) y el tiempo real de ejecución (`d2l.Benchmark`) para una sola cabeza en `float32` ($d_h = 64$), se confirma un consumo de exactamente $8n^2$ bytes. El tiempo de ejecución pasa a ser $4\times$ el anterior cada vez que se duplica $n$, siempre que $n \ge 8{,}192$:

<!--en:8f6533fb-->
::: {.slide title="Por qué la implementación directa de la función softmax parece requerir dos pasadas"}

<!--en:04fd6f49-->
[El cuello de botella de las dos pasadas]{.kicker}

<!--en:28225dbf-->
- **Dos cantidades necesarias por fila:** La versión numéricamente estable de la función softmax requiere el máximo de toda la fila $m = \max_j a_j$ y el denominador $s = \sum_j \exp(a_j - m)$ antes de ponderar cualquier valor $\mathbf{v}_j$.

<!--en:6042461a-->
- **¿Por qué hay que conservar $m$?** Si no se resta $m$, $\exp(a_j)$ se desborda en `float16` por encima de $a_j \approx 11.09$ y en `float32` por encima de $a_j \approx 88.7$.

<!--en:51bfce1e-->
- **Idea del cálculo en línea:** Procesar las claves por bloques y *cambiar la escala* de las sumas acumuladas cada vez que un nuevo bloque contenga un máximo mayor $m' > m$.

<!--en:61aea113-->
::: {.slide title="Deducción de la función softmax en línea por bloques"}

<!--en:3fefa837-->
[Recurrencia de la función softmax en línea]{.kicker}

<!--en:1080ebdb-->
- **Tres cantidades acumuladas por consulta:** Máximo acumulado $m$, factor de normalización $s = \sum_j e^{a_j - m}$ y acumulador de valores $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$.

<!--en:fd64fed4-->
- **Regla de actualización por bloque:**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **Salida exacta:** Tras procesar todos los bloques, $\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$.

<!--en:93cef56d-->
::: {.slide title="Ejemplo resuelto de la función softmax en línea con dos bloques"}

<!--en:2d3436d4-->
[Cálculo numérico paso a paso]{.kicker}

<!--en:01f5d34b-->
- **Bloque 1 (puntuaciones $1, 3$):** Se obtienen $m_1 = 3$ y $s_1 = e^{-2} + e^0 \approx 1.1353$.

<!--en:e9ce6919-->
- **Bloque 2 (puntuaciones $5, 2$):** El máximo pasa a $m_2 = \max(3, 5) = 5$. Se multiplica $s_1$ por $e^{3-5} = e^{-2}$ y se añade $e^0 + e^{-3}$ para obtener $s_2 \approx 1.2034$.

<!--en:cc2c9131-->
- **Combinación asociativa y conmutativa:** Si se procesa el bloque 2 antes que el bloque 1, el máximo se mantiene en $m = 5$ ($e^{m-m'} = 1$) y se obtiene exactamente la misma suma, $1.2034$.

<!--en:2e6d6ac2-->
::: {.slide title="Uso de memoria de la función softmax en línea por franjas"}

<!--en:3e8c1625-->
[Crecimiento lineal de la memoria de trabajo]{.kicker}

<!--en:484eb9dd-->
- **Una franja a la vez:** Se evita materializar la matriz de puntuaciones de $n \times n$. Solo se guarda una franja de puntuaciones de $n \times c$ correspondiente al bloque actual de $c$ claves.

<!--en:928ee460-->
- **Estado acumulado por consulta:** Junto a la franja se guardan $\mathbf{m} \in \mathbb{R}^{n \times 1}$, $\mathbf{s} \in \mathbb{R}^{n \times 1}$ y $\mathbf{O} \in \mathbb{R}^{n \times d_v}$ ($O(n d_v)$ valores de punto flotante en total).

<!--en:3b03e140-->
- **Reducción de memoria:** El consumo máximo de memoria para las puntuaciones pasa de $O(n^2)$ a $O(nc)$. El crecimiento es **lineal en $n$** para un tamaño de bloque $c$ fijo.

<!--en:aa244c06-->
![La función softmax en línea recorre los bloques de claves con una franja de n × c y actualiza m, s y O en cada bloque.](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="Implementación de la atención causal por bloques"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:4a8689ba-->
La función de referencia `causal_attention` materializa la matriz completa de puntuaciones de $n \times n$. Todo kernel más rápido debe reproducir sus resultados:

<!--en:0fd25624-->
::: {.slide title="Implementación de la atención causal por bloques (cont.)"}

<!--en:a4fbb6b9-2-->
[Implementación en código]{.kicker}

<!--en:f976b9ab-->
Al enmascarar con `finfo(dtype).min` en lugar de $-\infty$, se evita la operación $-\infty - (-\infty) = \mathrm{NaN}$ en los bloques completamente enmascarados:

<!--en:aead7d3a-->
::: {.slide title="Comprobación de la concordancia numérica y del crecimiento lineal de la memoria"}

<!--en:478ce0c3-->
[Prueba de rendimiento: por bloques frente a matriz completa]{.kicker}

<!--en:261bbdbb-->
- **Concordancia hasta la precisión de máquina:** Con $n = 2{,}048, d_h = 64$, `chunked_attention` reproduce el resultado de `causal_attention` con una diferencia del orden de $\sim 10^{-7}$ debida al redondeo en `float32`:

<!--en:78fb2402-->
- **Consumo de memoria cuadrático $\to$ lineal:** Con $n = 16{,}384$, la atención con la matriz completa consume $2{,}048\text{--}2{,}308\text{ MiB}$ ($>2\text{ GiB}$), mientras que `chunked_attention` ($c = 512$) usa $\approx 36\text{--}132\text{ MiB}$ (reducción por un factor $>17\times$).

<!--en:dd7ffd54-->
::: {.slide title="El cuello de botella del hardware: HBM de la GPU frente a SRAM en el chip"}

<!--en:8b98d8a8-->
[Jerarquía de memoria de la GPU]{.kicker}

<!--en:f8d7fed5-->
- **Tensor Core frente a HBM:** Las GPU alcanzan entre $\sim 165$ y $1{,}000\text{ TFLOP/s}$ en operaciones matriciales de 16 bits. El ancho de banda de la memoria fuera del chip va de $\sim 1.0\text{ TB/s}$ (GDDR6X, RTX 4090) a $3.35\text{ TB/s}$ (HBM, H100). En la RTX 4090, la relación entre ambas tasas es de $\sim 164$ operaciones de punto flotante por byte transferido. Aquí se usa HBM para ambos tipos de memoria.

<!--en:c858d87b-->
- **SRAM en el chip (decenas de $\text{TB/s}$):** Los registros y la memoria L1/compartida son un orden de magnitud más rápidos que la memoria del dispositivo, pero su capacidad total es de solo $\sim 0.1\text{ GB}$.

<!--en:f69776af-->
- **Por qué el cálculo por bloques en Python sigue siendo lento:** Al lanzar kernels por separado, cada franja de $n \times c$ se lee de la HBM y se vuelve a escribir en esa memoria lenta.

<!--en:2cffb5e2-->
::: {.slide title="Intensidad aritmética de la implementación directa de la atención"}

<!--en:7a3f7d8a-->
[Análisis con el modelo roofline]{.kicker}

<!--en:2ed823a4-->
- **Cuatro transferencias de $n^2$ números de punto flotante por HBM:** La atención directa escribe la matriz $\mathbf{S}$ en HBM y la lee de nuevo ($\mathbf{S}$) para aplicar la función softmax. Después escribe la matriz $\mathbf{A}$ en HBM y vuelve a leerla ($\mathbf{A}$) para multiplicarla por $\mathbf{V}$.

<!--en:4b5e2b29-->
- **Baja intensidad aritmética:**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **Régimen limitado por memoria:** Con $d_h = d_v = 64$ en FP16, la intensidad aritmética es de solo $32\text{ FLOPs/byte}$, muy por debajo de los $\sim 164\text{ FLOPs/byte}$ que marcan el punto de transición de la RTX 4090.

<!--en:35fa42c4-->
::: {.slide title="FlashAttention: procesamiento de consultas y claves por bloques en SRAM"}

<!--en:fbf0f657-->
[Fusión de kernels optimizada para la entrada y salida de datos]{.kicker}

<!--en:fb37b88c-->
- **Sin tráfico de puntuaciones en HBM:** FlashAttention carga un bloque de consultas $\mathbf{Q}_i$ y $(m_i, s_i, \mathbf{O}_i)$ en la SRAM del chip, lee uno a uno los bloques $(\mathbf{K}_j, \mathbf{V}_j)$ desde la HBM y escribe $\mathbf{O}_i / s_i$ en HBM una sola vez.

<!--en:60b5f14f-->
- **Cota del tráfico de datos en HBM:** Al elegir el mayor tamaño de bloque posible, $b \propto M / d_h$, el tráfico cuadrático de datos en HBM se reduce de $4n^2$ a $\Theta(n^2 d_h^2 / M)$ números de punto flotante.

<!--en:38412659-->
- **Recálculo con memoria $O(n)$ en la pasada hacia atrás:** Solo se guarda $\ell_i = m_i + \log s_i$ ($1$ número de punto flotante por consulta) y se vuelve a calcular $\alpha_{ij} = \exp(a_{ij} - \ell_i)$ en el chip durante la retropropagación.

<!--en:e59d5454-->
::: {.slide title="Rendimiento del kernel fusionado de FlashAttention frente a la atención directa" except="jax"}

<!--en:9e2a9d20-->
[Código y reducción del tiempo de ejecución]{.kicker}

<!--en:4bd9411a-->
Se compara el rendimiento de `causal_attention` con el del kernel fusionado de FlashAttention que ofrece el framework, con $B = 2$ secuencias, $H = 8$ cabezas, $d_h = 64$ y $n = 8{,}192$ en `float16`:

<!--en:28347c77-->
::: {.slide title="Rendimiento del kernel fusionado de FlashAttention frente a la atención directa" only="jax"}

<!--en:9e2a9d20-2-->
[Código y reducción del tiempo de ejecución]{.kicker}

<!--en:5d907989-->
Se compara el rendimiento de `causal_attention` con el del kernel fusionado de FlashAttention que ofrece el framework. El kernel fusionado de cuDNN espera los ejes en el orden (lote, longitud, cabezas, anchura), por lo que la función envolvente intercambia los ejes tanto a la entrada como a la salida:

<!--en:d293a506-->
::: {.slide title="Rendimiento del kernel fusionado de FlashAttention frente a la atención directa (cont.)" only="jax"}

<!--en:9e2a9d20-3-->
[Código y reducción del tiempo de ejecución]{.kicker}

<!--en:3bba3560-->
Se mide el tiempo de ejecución de las tres variantes con $B = 2$ secuencias, $H = 8$ cabezas, $d_h = 64$ y $n = 8{,}192$ en `float16`:

<!--en:e2db3b81-->
::: {.slide title="Aceleración del kernel fusionado y omisión de bloques enmascarados por causalidad"}

<!--en:68dd96c9-->
[Análisis del benchmark]{.kicker}

<!--en:19d334b2-->
Al comparar `naive`, `fused` (causal) y `fused, no mask`, se distinguen dos causas de la aceleración:

<!--en:6d83682e-->
- **1. Eliminación del tráfico de puntuaciones en HBM (`naive` $\to$ `fused, no mask`):** El consumo máximo de memoria temporal pasa de $\sim 4{,}096\text{ MiB}$ ($16 \times 4n^2$ bytes) a unas pocas veces el tamaño del tensor de salida de $16\text{ MiB}$ (reducción por un factor $> 80\times$). La ejecución es varias veces más rápida porque los Tensor Core operan cerca de su throughput máximo al efectuar $2.7 \times 10^{11}\text{ FLOPs}$.

<!--en:b50ce8b4-->
- **2. Omisión de bloques enmascarados por causalidad (`fused, no mask` $\to$ `fused`):** La máscara causal hace que los pesos de atención por encima de la diagonal ($j > i$) sean cero. Por eso, el kernel omite el cálculo de todos los bloques del triángulo superior que quedan completamente enmascarados.

<!--en:7a45ae72-->
- **Por qué omitir bloques con la máscara causal acelera el cálculo $\sim 1.5\times$ en vez de $2\times$:** Los bloques diagonales abarcan ambos lados de $j = i$ y requieren enmascaramiento elemento a elemento. Distribuir los bloques de hilos entre filas con distinto número de posiciones válidas supone un pequeño costo adicional de equilibrio de carga.

<!--en:25efbe7f-->
::: {.slide title="Ahorro de memoria y costo aritmético O(n²) con kernels fusionados"}

<!--en:ad5ae2a9-->
[Perspectiva arquitectónica]{.kicker}

<!--en:a3855349-->
- **Qué resuelve FlashAttention:** Elimina de la HBM las matrices de puntuaciones y pesos de tamaño $\Theta(n^2)$. Así reduce el uso máximo de memoria temporal a $\Theta(n d_h)$ y el tráfico de datos en HBM a $\Theta(n^2 d_h^2 / M)$.

<!--en:7eb39658-->
- **Costo aritmético $\Theta(n^2)$ respecto a la longitud:** El número total de operaciones de punto flotante sigue creciendo como $\Theta(n^2 d)$. Además, la caché KV autorregresiva sigue creciendo como $O(n d)$. Estas limitaciones motivan el uso de **ventanas deslizantes** y **atención lineal** (§{sec_windowed-linear-attention}).

<!--en:142a7c07-->
::: {.slide title="Repaso de conceptos: función softmax en línea y tráfico de memoria"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e0943ca8-->
Resolver estas tres preguntas sobre sistemas y algoritmos:

<!--en:b7e59a4f-->
1. **Reconstrucción con log-sum-exp en la pasada hacia atrás:** Una vez que el último bloque de la función softmax en línea produce $(m, s, \mathbf{o})$, ¿cómo se recupera en la pasada hacia atrás el peso exacto de la función softmax $\alpha_j$ para la clave $j$ a partir de su puntuación $a_j$ y del único escalar almacenado $\ell = m + \log s$?

<!--en:a32b4380-->
2. **Desbordamiento en float16 sin el máximo acumulado:** En `float16` (valor finito máximo $65{,}504 \approx e^{11.09}$), ¿qué ocurre si se acumula directamente $\sum_j e^{a_j}$ sin restar el máximo acumulado $m$ cuando una puntuación escalada alcanza $a_j = 12$?

<!--en:c41e15d9-->
3. **Tamaño del bloque frente a anchura de la cabeza:** La cota de tráfico de datos en HBM de FlashAttention es $\Theta(n^2 d_h^2 / M)$ para una SRAM de tamaño $M$ en el chip. Si se duplica la anchura de cada cabeza de $d_h = 64$ a $d_h = 128$ y se mantiene fija la anchura total $d$, ¿cómo cambian el tamaño máximo del bloque $b$ y el tráfico de datos en HBM?

<!--en:7d30ecd2-->
::: {.slide title="Repaso de conceptos: función softmax en línea y tráfico de memoria (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$**, porque $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$. Así basta con guardar $1$ número de punto flotante por consulta en lugar del par $(m, s)$ o de los $n$ pesos.

<!--en:ac9cb8c1-->
2. **El desbordamiento produce `inf` de inmediato**. Después se obtiene `inf / inf = NaN` al normalizar la salida. Mantener el máximo acumulado $m$ garantiza que $a_j - m' \le 0$, por lo que, antes del redondeo, cada exponencial pertenece al intervalo $(0, 1]$.

<!--en:d023f6f7-->
3. **El tamaño máximo del bloque, sujeto a $b \le M / (4d_h)$, se reduce a la mitad**. Por tanto, se necesita el doble de pasadas por $\mathbf{K}, \mathbf{V}$ y el tráfico cuadrático de datos en HBM por cabeza pasa a ser $4\times$ el anterior. Como la anchura total $d$ es fija, el número de cabezas se reduce a la mitad y el tráfico total se duplica.

<!--en:9ef04be0-->
::: {.slide title="Resumen: el costo computacional de la atención"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4f2a98da-->
- **Cuello de botella en la HBM con memoria $O(n^2)$:** La implementación directa de la atención reserva $8n^2$ bytes por cabeza ($128\text{ GiB}$ para $n = 128\text{K}$). El ancho de banda de la HBM limita mucho su rendimiento.

<!--en:2d71fd16-->
- **Recurrencia de la función softmax en línea:** El estado acumulado $(m, s, \mathbf{o})$ se actualiza en una sola pasada por los bloques con un cambio de escala de factor $e^{m - m'}$.

<!--en:c71d304e-->
- **Cálculo por bloques en FlashAttention:** FlashAttention fusiona $\mathbf{Q}\mathbf{K}^\top$, la función softmax y $\mathbf{P}\mathbf{V}$ en la SRAM del chip. Utiliza $\Theta(n)$ de memoria HBM y omite los bloques del triángulo superior que la máscara causal deja vacíos.
