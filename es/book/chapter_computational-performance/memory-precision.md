<!--en:9804346c-->
# Memoria y precisión

<!--en:1b1b676a-->
En las secciones anteriores estudiamos cuánto tarda un paso de entrenamiento. Para ejecutarlo, hace falta que quepa en la memoria de la GPU. Al entrenar el GPT de 1000 millones de parámetros con Adam en fp32, se almacenan cuatro valores en fp32 por parámetro: el peso, su gradiente y las dos estimaciones de momentos de Adam. Ese estado ocupa $16N \approx 15.1$ GiB de los 24 GiB de una RTX 4090 antes de leer un solo token. En los aproximadamente 9 GiB restantes deben caber las *activaciones* que se guardan durante la pasada hacia adelante para la retropropagación. Estas ocupan varios megabytes por token. Por eso, en la tarjeta solo caben dos o tres secuencias de 1024 tokens. Los modelos de lenguaje de gran tamaño se entrenan con lotes globales (en inglés, global batches) de entre medio millón y varios millones de tokens :cite:`brown2020language`.

<!--en:08d5b1b3-->
La memoria que ocupa un paso de entrenamiento consta de un término fijo, proporcional al número de parámetros $N$, y de un término para las activaciones, proporcional al número de tokens $n$. Calculamos ambos términos para el GPT y contrastamos el recuento con el pico de memoria medido. Estudiamos tres técnicas que reducen la memoria que ocupan las activaciones o el número de tokens por microlote. Con la *precisión mixta* se hacen cálculos en 16 bits. Con el *guardado selectivo de activaciones* (en inglés, activation checkpointing) se guardan algunas activaciones y se recalculan las demás durante la pasada hacia atrás. Con la *acumulación de gradientes* se divide un lote global grande en microlotes que se procesan uno tras otro. Ninguna de las tres técnicas reduce los $16N$ bytes que ocupa el estado de entrenamiento. Estudiaremos cómo repartir ese estado entre varias GPU en la :numref:`sec_sharding`.

<!--en:4706dd73-->
## Memoria de un paso de entrenamiento

<!--en:85e21b5b-->
### Memoria por parámetro

<!--en:0858951e-->
La memoria por parámetro depende del optimizador. El SGD básico en fp32 guarda el peso y su gradiente (8 bytes por parámetro). El SGD con momentum añade una velocidad (12 bytes en total). Adam guarda el peso, el gradiente y dos estimaciones de momentos (**16 bytes por parámetro**, véase la :numref:`subsec_memory_during_training`). El entrenamiento con precisión mixta conserva los cuatro valores en fp32 y mantiene una copia del peso en 16 bits durante el paso (**18 bytes por parámetro**).

<!--en:b0871f33-->
El modelo de referencia es `d2l.GPT` (:numref:`sec_gpt`). Tiene anchura $d = 2048$, 16 cabezas de atención, $L = 18$ bloques SwiGLU con normalización previa, un vocabulario de tamaño $V = 50{,}257$ y embeddings posicionales aprendidos. Cada bloque tiene $12d^2 \approx 50$ millones de parámetros. Los 18 bloques suman unos 900 millones de parámetros. A ellos se añaden unos 100 millones del embedding de tokens que comparte pesos con la proyección de salida. Para confirmar $N$ sin reservar 4 GB de memoria para los pesos, examinamos el modelo en un dispositivo meta. Este dispositivo representa las formas de los tensores sin almacenar sus datos (:numref:`subsec_count_without_alloc`):

<!--en:f27a828b-->
### Memoria por token

<!--en:aa99f4a4-->
Durante la pasada hacia adelante, las capas guardan las activaciones intermedias necesarias para la pasada hacia atrás. Durante la pasada hacia atrás, estas activaciones se liberan capa por capa a medida que se calculan los gradientes de los parámetros (:numref:`fig_memory_anatomy`). Por tanto, el consumo de memoria alcanza su máximo al inicio de la pasada hacia atrás.

<!--en:eb40a02d-->
![Memoria de un paso de entrenamiento con Adam, en unidades de $4N$ bytes. Los pesos ($4N$) y las estimaciones de momentos de Adam ($8N$) permanecen en memoria durante todo el paso. Las activaciones se acumulan durante la pasada hacia adelante y se liberan durante la pasada hacia atrás, a medida que aparecen los gradientes ($4N$). El consumo de memoria alcanza su máximo al inicio de la pasada hacia atrás.](../img/mdl-perf-memory-anatomy.svg)

<!--en:88d1591a-->
Tres reglas determinan qué guarda un bloque Transformer para la retropropagación:

<!--en:106d41ae-->
1. Una capa lineal $\mathbf{y} = \mathbf{W}\mathbf{x}$ guarda su entrada $\mathbf{x}$, ya que $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$.

<!--en:ef0dbfb3-->
2. Una no linealidad $f$ que se aplica elemento a elemento guarda su entrada o su salida.

<!--en:fd2cd25b-->
3. Un producto elemento a elemento $\mathbf{p} \odot \mathbf{q}$ guarda ambos factores.

<!--en:1a34f87a-->
Contemos los valores que se guardan por token tomando como unidad la anchura $d = 2048$:

<!--en:6a22f190-->
* **Subcapa de atención:** La RMSNorm previa a la atención guarda su entrada ($d$) y la proyección QKV guarda la salida normalizada ($d$). La atención causal fusionada guarda $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ($3d$) y su salida ($d$). En lugar de la matriz de puntuaciones de $T \times T$, solo guarda un escalar adicional por cabeza y por token, el logaritmo del factor de normalización. La proyección de salida guarda la salida de la atención ($0$ valores adicionales si reutiliza el mismo búfer, o $d$ si se copia la salida al combinar las cabezas). En total se guardan $6d\text{--}7d$ valores.

<!--en:618cc827-->
* **Subcapa FFN con SwiGLU:** La RMSNorm previa a la FFN guarda su entrada ($d$). La proyección de la puerta y la proyección de expansión comparten la salida normalizada ($d$). La operación $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ y la proyección de reducción guardan la puerta $\mathbf{g}$, la puerta activada $\textrm{SiLU}(\mathbf{g})$, la salida de la proyección de expansión $\mathbf{u}$ y el producto de estas dos últimas. Son cuatro vectores de igual anchura, con un total de $\tfrac{8}{3}d \approx 10.7d$ valores. En total, la subcapa guarda unos $12.7d$ valores.

<!--en:0a944e88-->
En total, un bloque fusionado guarda $18.7d\text{--}19.7d \approx \mathbf{20d}$ valores por token (**160 KiB** en fp32 para $d = 2048$). Compárese con el recuento de $16d$ valores para los bloques de GPT-3 sin puerta en :citet:`Korthikanti.Casper.Lym.ea.2022`. Como la atención fusionada vuelve a calcular sus $T \times T$ pesos en el propio chip durante la pasada hacia atrás, ningún término del recuento crece con la longitud de secuencia $T$. Por último, la pérdida de entropía cruzada guarda $V = 50{,}257$ logaritmos de probabilidades en fp32 por token (**196 KiB**), más de lo que guarda un bloque Transformer entero.

<!--en:8e38d508-->
Para comprobar este recuento de forma empírica, primero definimos `saved_bytes`, que suma los bytes de los tensores que se conservan para la pasada hacia atrás de `gpt_loss`:

<!--en:af24509a-->
Al evaluar `saved_bytes` en modelos GPT de 1 y 2 bloques para dos valores del tamaño del lote ($b \in \{1, 2\}$), `bytes_per_token` aísla la memoria de activaciones por token que añade un solo bloque Transformer (`block`) de la que corresponde a los embeddings, el cabezal de salida y la pérdida (`head`):

<!--en:411b2c65-->
PyTorch ejecuta `scaled_dot_product_attention`, RMSNorm y SiLU en un kernel fusionado por operación. Así almacena exactamente el mínimo teórico de $18.7d$ valores (149 KiB) por token y por bloque. Para el embedding, la proyección de salida y la pérdida, almacena 212 KiB por token.

<!--en:be07bff6-->
Antes de la compilación con XLA, `jax.vjp` registra $29.0d$ valores (232 KiB) por bloque. Esto se debe a que `nnx.RMSNorm` y `jax.nn.silu` se definen mediante expresiones compuestas que operan elemento a elemento. Sus arrays intermedios quedan entre los valores residuales del producto vector-jacobiana (en inglés, vector-Jacobian product, VJP) antes de la compilación. Más adelante examinaremos el plan de memoria de XLA para ver si el programa compilado los conserva todos.

<!--en:0b255017-->
### Presupuesto de memoria

<!--en:7a2b720e-->
A la memoria que ocupa el estado de entrenamiento ($16N$ bytes cuando los gradientes se conservan entre microlotes) le sumamos $a$ bytes por token y por bloque, más $a_\textrm{out}$ bytes por token para el embedding, el cabezal de salida y la pérdida. Así obtenemos el presupuesto de memoria de un paso con $n$ tokens:

<!--en:a6e49bce-->
En una tarjeta de 24 GiB, el estado de entrenamiento del GPT de 18 bloques ocupa $16N = 15.1$ GiB. Quedan 8.9 GiB para las activaciones. El recuento directo da la siguiente estimación:

<!--en:da210c66-->
$La + a_\textrm{out} \approx 2.8$ MiB/token (caben unos 3200 tokens, o 3 secuencias de 1024).

<!--en:0ce8986b-->
$La + a_\textrm{out} \approx 4.3$ MiB/token (caben unos 2100 tokens, o 2 secuencias de 1024).

<!--en:61553658-->
### Pico de memoria medido

<!--en:fe8cd518-->
Para averiguar cuánta memoria adicional a las activaciones guardadas necesita temporalmente la pasada hacia atrás, usamos una versión del GPT con 2 bloques. Medimos el pico de memoria por encima de la que ocupan los pesos con cantidades de 1024 a 8192 tokens.

<!--en:bc769094-->
Con pocos tokens aún se aprecia el consumo fijo adicional de memoria. Cuando este se vuelve despreciable, el pico de memoria crece en proporción al número de tokens. Comparamos el incremento por token con el recuento.

<!--en:ba423f7c-->
El pico medido aumenta unos 905 KiB por token, 393 KiB más que los 511 KiB del recuento. Ese exceso aparece al inicio de la pasada hacia atrás, cuando todavía se conservan todas las activaciones de la pasada hacia adelante. En ese momento, la pasada hacia atrás de la entropía cruzada materializa el gradiente respecto a los logaritmos de las probabilidades y el gradiente respecto a los logits. Son dos tensores temporales, cada uno con $V = 50{,}257$ valores en fp32 por token ($8V \approx 393$ KiB/token por encima del recuento de tensores guardados).

<!--en:6bbad403-->
Al pasar de 4096 a 8192 tokens, el pico previsto por XLA aumenta unos 690 KiB por token, prácticamente lo mismo que los 692 KiB del recuento del VJP antes de la compilación. Por tanto, el programa compilado necesita tanta memoria por token como registró `jax.vjp`. El cálculo de la pérdida no añade un exceso medible, de modo que podemos usar el recuento como presupuesto de memoria.

<!--en:aa013246-->
Con la API de PyTorch que registra el historial del asignador de memoria, podemos visualizar todas las reservas y liberaciones de memoria a lo largo de un paso de Adam con 4096 tokens:

<!--en:c11a5f45-->
Sumamos los cambios de memoria en bytes con su signo (`alloc` menos `free_completed`) a lo largo de `trace`. Usamos `forward_end` y `backward_end` como puntos de corte para representar cómo varía la memoria en uso durante las tres fases del paso:

<!--en:9e9f3465-->
La traza de memoria parte de una ocupación de $12N$ (los pesos y los dos momentos de Adam). Durante la pasada hacia adelante, la memoria en uso aumenta linealmente a lo largo de los bloques. Se observan picos al calcular los logits y al comenzar la pasada hacia atrás. Después, la memoria en uso desciende por escalones a medida que se liberan las activaciones y se reserva memoria para los gradientes.

<!--en:79bbe576-->
## Precisión mixta

<!--en:cd8e49be-->
El entrenamiento con precisión mixta (véase la :numref:`sec_numerics`) mantiene en fp32 los pesos principales, los gradientes, los momentos del optimizador, las normalizaciones, el flujo residual y la pérdida. Las multiplicaciones de matrices y las activaciones intermedias se calculan en punto flotante de 16 bits. Se puede usar bf16, cuyo exponente de 8 bits abarca el mismo intervalo que el de fp32 y que no requiere escalado de la pérdida, o fp16 con escalado de la pérdida (véase la :numref:`subsec_loss_scaling`).

<!--en:a4c55054-->
Las dos entradas del flujo residual que se usan en las normalizaciones de cada bloque se mantienen en fp32 (4 bytes por valor). De los aproximadamente $20d$ valores guardados por bloque y por token, solo pasan a bf16 (2 bytes por valor) los que corresponden a los otros 18 vectores. Así, la memoria que ocupan las activaciones guardadas de cada bloque se reduce a aproximadamente $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ de la que ocupaban en fp32:

<!--en:1b9e8559-->
Las activaciones de un bloque pasan a ocupar entre $0.58\text{--}0.60$ de la memoria que ocupaban en fp32. Conservar copias de los pesos en bf16 durante el paso aumenta la memoria fija de los parámetros de $16N = 15.1$ GiB a $18N = 17.0$ GiB. Solo quedan 7.0 GiB para las activaciones. Las copias adicionales de los pesos consumen gran parte de la memoria que se ahorra en activaciones. Por eso, el número máximo de tokens que caben en una tarjeta de 24 GiB solo aumenta entre el 15 % y el 27 %.

<!--en:e4019812-->
La principal ventaja de la precisión mixta con bf16 es el aumento de la velocidad, con una mejora menor en capacidad. En la RTX 4090, los Tensor Core alcanzan 165 TFLOP/s con bf16, el doble de los 82.6 TFLOP/s de tf32 y fp32. Para distinguir el efecto de los Tensor Core (tf32 frente a fp32 escalar) del efecto de los operandos de 16 bits (bf16 frente a tf32), medimos un paso de SGD con un lote de 2048 ejemplos en un MLP de tres capas y anchura 8192 limitado por cómputo. El cálculo requiere $1.1 \times 10^{12}$ operaciones de punto flotante por paso. El modelo roofline da un tiempo mínimo de cálculo de 13.3 ms a 82.6 TFLOP/s y de 6.7 ms a 165 TFLOP/s. A estos tiempos se suman unos 1.3 ms para la actualización de SGD, limitada por el ancho de banda.

<!--en:e44d74d0-->
A continuación, calculamos el número exacto de operaciones de multiplicación y acumulación (`macs`) y el total de operaciones de punto flotante (`flops`) de los productos matriciales del MLP en las pasadas hacia adelante y hacia atrás. Definimos `report` para medir el tiempo en milisegundos y el rendimiento en TFLOP/s con cada formato de precisión:

<!--en:c8b05511-->
Ejecutamos `report` con `'fp32'` estricto en unidades escalares, `'tf32'` en los Tensor Core y `'bf16'` con precisión mixta:

<!--en:6f1afe07-->
El cálculo en fp32 estricto en unidades escalares alcanza cerca del 60 % de su máximo de 82.6 TFLOP/s porque las operaciones de multiplicación y suma y los cálculos de direcciones compiten por los mismos recursos de emisión de instrucciones. Con tf32, los Tensor Core alcanzan cerca del 90 % del mismo máximo. Así, el tiempo por paso se reduce en un tercio sin cambiar los tipos de datos almacenados. Pasar de tf32 a bf16 acelera el paso en un factor adicional de $1.5\text{--}1.75\times$. El tiempo se acerca a los $6.7 + 1.3 = 8.0$ ms que suman el mínimo de cálculo y la actualización, ya que la actualización de SGD en fp32 y las conversiones de los pesos siguen tardando lo mismo.

<!--en:bbf3745d-->
## Guardado selectivo de activaciones

<!--en:ad36e6e4-->
Para multiplicar el número de tokens que caben en una tarjeta, hay que guardar menos activaciones por paso. Durante la pasada hacia adelante, el *guardado selectivo de activaciones* (en inglés, activation checkpointing) conserva solo la entrada de cada bloque Transformer ($d$ valores en fp32, es decir, $4d$ bytes por token). Durante la pasada hacia atrás se vuelven a calcular las activaciones internas, bloque por bloque (véase la :numref:`subsec_activation_checkpointing` y :cite:`Chen.Xu.Zhang.ea.2016`). Esto cuesta una pasada adicional hacia adelante (aproximadamente un 33 % más de cálculo, es decir, $8N$ operaciones de punto flotante por token en lugar de $6N$). A cambio, el pico de memoria por token para los $L$ bloques se reduce de $L a + a_\textrm{out} + \Delta$ a un máximo de

<!--en:7bc14ba6-->
donde $a$ es la memoria de activaciones por token del único bloque que se vuelve a calcular en ese momento y $\Delta$ es la diferencia entre el pico medido y el recuento (véase la :numref:`subsec_mp-measuring`).

<!--en:02e06fd9-->
Con el guardado selectivo de activaciones por bloque, los 18 bloques juntos solo almacenan $18 \times 8 = 144$ KiB/token, menos de lo que ocupan por sí solas la capa de salida y la pérdida. Así, el número de tokens que caben en memoria se multiplica por más de tres, hasta situarse entre 10 000 y 15 000. Con esta técnica caben *menos* tokens en bf16 que en fp32. Los $2N$ bytes adicionales de las copias de los pesos en bf16, junto con la mayor memoria que ocupan en PyTorch la capa de salida y la pérdida en bf16, superan el ahorro en activaciones del único bloque que se vuelve a calcular. En ese punto, los logits de salida y la pérdida de entropía cruzada ocupan la mayor parte de la memoria por token. Calcular la proyección de salida y la pérdida por grupos de tokens, con un punto de control propio para cada grupo, elimina ese cuello de botella con solo un $2dV / (6N) \approx 3\%$ más de operaciones de punto flotante (ejercicio :exref:`ex_mp-chunked-loss`).

<!--en:3c1a4739-->
Midamos el efecto del guardado selectivo de activaciones por bloque en una pila de 4 bloques con dos secuencias de 1024 tokens. Entre las entradas de los cuatro bloques y la salida final deberían almacenarse $5 \times 4d = 40$ KiB/token:

<!--en:05212c61-->
Con el guardado selectivo de activaciones, los tensores guardados ocupan exactamente los 40 KiB/token previstos. El pico de memoria de activaciones disminuye considerablemente y el tiempo por paso aumenta alrededor de un 25 %, dentro del límite del 33 % que supone una pasada adicional hacia adelante. Para evitar volver a calcular un bloque entero, el *recálculo selectivo* :cite:`Korthikanti.Casper.Lym.ea.2022` guarda las salidas de las multiplicaciones de matrices, cuyo cálculo es costoso. Solo vuelve a calcular activaciones de bajo costo que se obtienen elemento a elemento, como el producto de la puerta de SwiGLU (ejercicio :exref:`ex_mp-selective`).

<!--en:5e8834c9-->
## Acumulación de gradientes

<!--en:1f014ea7-->
Para alcanzar un lote global de tamaño $B_\textrm{global} = m \, B_\textrm{micro}$ con cientos de miles de tokens sin guardar más activaciones, la *acumulación de gradientes* divide el lote global en $m$ microlotes que se procesan en secuencia. En cada microlote se divide la pérdida media por $m$ y se acumula el gradiente resultante. El optimizador se ejecuta una sola vez al final.

<!--en:4cb30a07-->
La acumulación de gradientes requiere los mismos cálculos que un único lote grande. Sin embargo, a partir del segundo microlote se lee el gradiente acumulado y el gradiente nuevo y se escribe su suma ($12N$ bytes de tráfico de memoria). En el propio microlote se ejecutan $6Nn$ operaciones de punto flotante para procesar $n$ tokens. Si tomamos como referencia el tiempo de cálculo al rendimiento máximo, el costo relativo del tráfico del acumulador es

<!--en:45e40acb-->
donde $I^* = P/\beta$ es el punto de transición (véase la :numref:`sec_perf_model`). Con tf32 ($I^* = 82$) y microlotes de $n = 1{,}024$ tokens, el costo adicional es de aproximadamente el 16 % para cada uno de los $m - 1$ microlotes posteriores al primero. Con $n = 4{,}096$ tokens, baja al 4 %.

<!--en:bf3c5453-->
Comprobamos la equivalencia numérica y medimos el costo adicional en memoria y tiempo con el GPT de 2 bloques. Comparamos el procesamiento de 4096 tokens en un solo lote y en $m = 4$ microlotes de 1024 tokens:

<!--en:31bd2f6f-->
El pico de memoria, excluida la que ocupan los pesos, se reduce aproximadamente a la mitad. Los gradientes persistentes siguen ocupando $4N = 0.77$ GiB entre microlotes, mientras que la memoria de activaciones se reduce a la cuarta parte. El tiempo por paso aumenta entre el 10 % y el 20 % debido a las sumas en el acumulador y a la menor eficiencia de los Tensor Core con microlotes más pequeños. Por tanto, el microlote óptimo es siempre el mayor que cabe en memoria.

<!--en:e9e15d84-->
## Elección de una técnica de gestión de memoria

<!--en:f6230ec4-->
La :numref:`tab_mp-techniques` resume qué técnica de gestión de memoria conviene aplicar según el síntoma que se observe.

<!--en:f18fdde4-->
:Técnicas de gestión de memoria según el síntoma, con su efecto en la :eqref:`eq_mp-budget` y su costo.

<!--en:1f1ef127-->
| síntoma | técnica | efecto en la memoria | costo |

<!--en:7dea8a7f-->
| los productos matriciales consumen la mayor parte del tiempo por paso | precisión mixta con bf16 | memoria de activaciones $\times 0.6$, estado fijo $+2N$ por las copias de los pesos | redondeo a un significando de 8 bits (fp16 también requiere escalado de la pérdida) |

<!--en:e53d652a-->
| no cabe un microlote de tamaño útil | guardado selectivo de activaciones | las activaciones guardadas por bloque pasan de $a$ a $4d$ bytes/token | una pasada adicional hacia adelante (aprox. un 25-33 % más de tiempo) |

<!--en:bb4dd239-->
| la capa de salida y la pérdida consumen la mayor parte de la memoria | pérdida de entropía cruzada por grupos de tokens | $a_\textrm{out}$ y $\Delta$ para un solo grupo de tokens a la vez | una pasada adicional por la proyección de salida (aprox. un 3 % más de operaciones de punto flotante) |

<!--en:a1b222f3-->
| el lote global supera la capacidad de un microlote | acumulación de gradientes | mismo consumo de memoria, lote global $m$ veces mayor | costo relativo de $2I^*/n$ por el tráfico del acumulador y nueva lectura de los pesos en cada microlote |

<!--en:c352707d-->
| los $16N$ bytes del estado de entrenamiento ya ocupan toda la memoria de la tarjeta | partición del estado de entrenamiento (pesos, gradientes y estado del optimizador, véase la :numref:`sec_sharding`) | $16N/k$ en cada una de las $k$ GPU | comunicación colectiva entre las GPU |

<!--en:f5931152-->
Con el GPT de mil millones de parámetros en una sola RTX 4090, la precisión mixta con bf16 permite procesar dos o tres secuencias de 1024 tokens sin guardado selectivo de activaciones. Al acumular los gradientes de 256 microlotes se alcanza un lote global de 524 288 tokens. A razón de $6N$ operaciones de punto flotante por token, un paso global requiere $3.2 \times 10^{15}$ operaciones de punto flotante. En una sola tarjeta se necesitan al menos 19 s por paso, lo que supone más de tres semanas para completar 100 000 pasos (52 000 millones de tokens). Un paso del GPT cabe en una sola GPU. Para terminar el entrenamiento se necesitan varias GPU (véase la :numref:`sec_multi_gpu`).

<!--en:30ac03ff-->
## Resumen

<!--en:6d3927bb-->
La memoria de un paso de entrenamiento tiene un componente fijo asociado a los parámetros ($16N$ bytes con Adam en fp32, $18N$ con copias de los pesos en bf16) y un componente de activaciones por token. Tres reglas de diferenciación determinan qué se guarda. Las capas lineales conservan las entradas, las funciones elemento a elemento conservan las entradas o las salidas y los productos conservan ambos factores. Con estas reglas, un bloque Transformer con SwiGLU y operaciones fusionadas guarda unos $20d$ valores por token. La pérdida de entropía cruzada guarda $V$ logaritmos de probabilidades por token. Los tensores temporales del cálculo de la pérdida en la pasada hacia atrás pueden elevar el pico de memoria por encima de esta estimación. Por eso medimos el pico. La precisión mixta acelera los productos de matrices en los Tensor Core y apenas cambia el número máximo de tokens que caben en memoria. El guardado selectivo de activaciones conserva solo las entradas de los bloques ($4d$ bytes por token y bloque) y aumenta el tiempo por paso en torno a un 25 %. La acumulación de gradientes forma lotes globales grandes a partir de microlotes que caben en memoria. El tráfico de memoria del acumulador añade una fracción $2I^*/n$ al tiempo de cálculo de un microlote al rendimiento máximo.

<!--en:2294243a-->
## Ejercicios

<!--en:6a9ac8d8-->
1. **Cuándo se alcanza el pico de memoria.** La :numref:`fig_memory_anatomy` sitúa el pico de memoria de un paso de entrenamiento al inicio de la pasada hacia atrás. Considere una pila de $n$ capas idénticas. En cada capa, los parámetros ocupan $w$ bytes y la pasada hacia adelante guarda $a$ bytes de activaciones. Suponga que aún no hay gradientes al inicio de la pasada hacia atrás. Suponga también que, en esa pasada, cada capa libera sus $a$ bytes de activaciones y reserva $w$ bytes para los gradientes de los parámetros.
    1. Exprese cuántos bytes ocupan las activaciones y los gradientes una vez que la pasada hacia atrás ha procesado $j$ de las $n$ capas. Demuestre que el pico se alcanza al inicio de la pasada hacia atrás cuando $a > w$ y al final cuando $a < w$.
    1. Un bloque del GPT tiene unos $12d^2$ parámetros y guarda unos $20d$ valores en fp32 por token. ¿Qué número de tokens por paso hay que superar para que el pico se alcance al inicio de la pasada hacia atrás?
    1. Cuando se acumulan los gradientes de $m$ microlotes, la memoria de los gradientes del primer microlote sigue reservada mientras se procesan los siguientes. Determine el pico con acumulación y los valores de $m$ para los que ese pico es menor que el de un solo paso con el lote completo.
   :exlabel:`ex_mp-peak`

<!--en:39dc01fc-->
2. [code] **Memoria del paso del optimizador.** Construya el GPT de dos bloques de la :numref:`subsec_mp-measuring` con tres configuraciones de `torch.optim.Adam` (`foreach=False`, la configuración predeterminada y `fused=True`).
    1. Ejecute dos pasos con cada optimizador. En el segundo paso, mida el pico de memoria adicional ocupada durante `opt.step()` y expréselo en unidades del tamaño del gradiente, $4N$.
    1. Explique cómo las tres mediciones se relacionan con la forma en que cada implementación actualiza los tensores de parámetros (un tensor a la vez, operaciones elemento a elemento agrupadas sobre varios tensores o un único kernel fusionado). ¿Cuándo puede el paso del optimizador determinar el pico de memoria de todo el paso de entrenamiento?

<!--en:7183ce76-->
2. [code] **Memoria del paso del optimizador.** Amplíe el cálculo compilado del gradiente de la :numref:`subsec_mp-measuring` para que efectúe una actualización completa de Adam con `optax.adam`.
    1. Compile el paso para 512 tokens e indique los valores de `argument_size_in_bytes`, `output_size_in_bytes` y `temp_size_in_bytes` que devuelve `memory_analysis()`, en unidades de $4N$.
    1. Vuelva a compilar con `donate_argnums` de modo que incluya los parámetros y el estado del optimizador. Indique el valor de `alias_size_in_bytes` y explique cómo cambia el pico de memoria con la donación de búferes.

<!--en:c12d2ed9-->
3. **Recorte de gradientes durante la acumulación.** El recorte de gradientes con norma máxima $\tau$ sustituye $\mathbf{g}$ por $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$. Sean $\mathbf{g}_1, \ldots, \mathbf{g}_m$ los gradientes de los microlotes multiplicados por $1/m$, de modo que su suma $\mathbf{g}$ sea el gradiente del lote global.
    1. Si un bucle recorta cada $\mathbf{g}_i$ antes de sumarlo al acumulador, ¿cuál es la norma máxima que puede alcanzar el gradiente acumulado? ¿Cuándo da el recorte por microlote el mismo resultado que recortar el gradiente del lote global?
    1. Con el escalado de la pérdida en fp16 por un factor $S$, el acumulador contiene $S \mathbf{g}$ después del último microlote. ¿En qué orden debe el bucle dividir el gradiente por $S$, recortarlo y ejecutar el paso del optimizador? ¿Qué problema surge si $S$ cambia entre microlotes?

<!--en:f0c6f35e-->
4. [code] **Intervalo de escalado de los gradientes en fp16.** ● En fp16, el campo de exponente tiene 5 bits. Los números normales positivos van de $2^{-14}$ a 65 504 y el menor subnormal positivo es $2^{-24}$. Con el escalado de la pérdida :cite:`Micikevicius.Narang.Alben.ea.2018`, se multiplica la pérdida por $S$ antes de llamar a `backward()` y después se dividen los gradientes por $S$. Use `mlp`, `X_mlp` e `y_mlp` de la :numref:`subsec_mp-mixed` y tome como referencia los gradientes calculados en fp32 estricto.
    1. Trace un histograma de $\log_2 |g|$ para todos los elementos no nulos del gradiente de referencia. Determine los factores de escala $S$ para los que el 99.9 % de los elementos escalados $Sg$ tienen una magnitud dentro del intervalo normal de fp16.
    1. Para $S = 2^0, 2^2, \ldots, 2^{24}$, calcule los gradientes con `torch.autocast('cuda', dtype=torch.float16)`, divídalos por $S$ y represente el error relativo $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Repita el procedimiento con `torch.bfloat16`. ¿En qué intervalo de $S$ da fp16 un error menor que bf16? ¿Por qué?
    1. ¿Cómo se desplaza el intervalo válido de $S$ si el tamaño del lote aumenta de 2048 a 32 768?

<!--en:3a0107f7-->
4. [code] **Intervalo de escalado de los gradientes en fp16.** ● En fp16, el campo de exponente tiene 5 bits. Los números normales positivos van de $2^{-14}$ a 65 504 y el menor subnormal positivo es $2^{-24}$. Con el escalado de la pérdida :cite:`Micikevicius.Narang.Alben.ea.2018`, se multiplica la pérdida por $S$ antes de la diferenciación y después se dividen los gradientes por $S$. Use `mlp_params`, `X_mlp`, `y_mlp` y `loss_fn` de la :numref:`subsec_mp-mixed` y tome como referencia los gradientes calculados en fp32 estricto.
    1. Trace un histograma de $\log_2 |g|$ para todos los elementos no nulos del gradiente de referencia. Determine los factores de escala $S$ para los que el 99.9 % de los elementos escalados $Sg$ tienen una magnitud dentro del intervalo normal de fp16.
    1. Para $S = 2^0, 2^2, \ldots, 2^{24}$, calcule los gradientes con `jnp.float16`, divídalos por $S$ y represente el error relativo $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Repita el procedimiento con `jnp.bfloat16`. ¿En qué intervalo de $S$ da fp16 un error menor que bf16? ¿Por qué?
    1. ¿Cómo se desplaza el intervalo válido de $S$ si el tamaño del lote aumenta de 2048 a 32 768?

<!--en:32a07fbf-->
5. [code] **Recálculo selectivo.** ● El guardado selectivo de activaciones por bloque conserva solo la entrada de cada bloque. Si se pasa `torch.utils.checkpoint.create_selective_checkpoint_contexts` mediante el argumento `context_fn` de `checkpoint`, se guardan en caché las salidas de las operaciones elegidas (como `torch.ops.aten.mm.default`). Las salidas restantes se vuelven a calcular cuando hacen falta.
    1. Para un bloque del GPT, enumere los tensores que se guardan y los productos de matrices que se vuelven a calcular con cada una de estas tres políticas. La primera guarda solo la entrada del bloque. La segunda guarda en caché todas las salidas de `mm`. La tercera guarda en caché todas las salidas de `mm` salvo las de la puerta y la proyección de expansión de la FFN.
    1. Implemente las dos últimas políticas en la pila de 4 bloques de la :numref:`subsec_mp-checkpointing` y compare los bytes guardados por token, el pico de memoria y el tiempo por paso.
   :exlabel:`ex_mp-selective`

<!--en:44364a75-->
5. [code] **Recálculo selectivo.** ● `jax.checkpoint` admite un argumento `policy`. Una de las políticas disponibles, `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`, guarda las salidas de las multiplicaciones de matrices en las que intervienen los pesos y vuelve a calcular las operaciones elemento a elemento.
    1. Para un bloque del GPT, enumere los valores residuales que se guardan y los productos de matrices que se vuelven a calcular en tres casos (sin guardado selectivo de activaciones, con la configuración predeterminada de `jax.checkpoint` y con `dots_with_no_batch_dims_saveable`). Compruebe los resultados con `jax.ad_checkpoint.print_saved_residuals`.
    1. Añada esta política al benchmark de 4 bloques de la :numref:`subsec_mp-checkpointing` y compare los bytes guardados por token, el pico de memoria previsto y el tiempo por paso.
   :exlabel:`ex_mp-selective`

<!--en:46a8d21a-->
6. [extended] **Cálculo de la pérdida por grupos de tokens.** ●● Con el guardado selectivo de activaciones por bloque, la capa de salida y la pérdida de entropía cruzada del GPT ocupan más memoria por token que los 18 bloques juntos. Esto se debe a que, para cada token, el cálculo de la pérdida materializa $V = 50{,}257$ logaritmos de probabilidades y sus gradientes.
    1. Implemente la proyección de salida y la pérdida de entropía cruzada para procesar los tokens en grupos de tamaño $n_c = 1024$. Aplique un punto de control al cálculo de cada grupo para que los logits y los logaritmos de probabilidades solo existan para un grupo a la vez. Compruebe que la pérdida y los gradientes coinciden con los de la versión que procesa todos los tokens a la vez.
    1. Prediga el tamaño máximo del microlote para el GPT de 18 bloques en una tarjeta de 24 GiB con guardado selectivo de activaciones por bloque y cálculo de la pérdida por grupos de tokens. En el GPT de 2 bloques, mida cuánto aumenta el pico de memoria por cada token adicional y cuánto dura cada paso.
   :exlabel:`ex_mp-chunked-loss`

<!--en:3ec681b7-->
[Discusiones](https://d2l.discourse.group/t/36790)

<!--en:8963bac5-->
Jerarquía de memoria, precisión y guardado selectivo de activaciones<br>**presupuestos de memoria para parámetros y activaciones · precisión mixta (`bf16`/`tf32`) · guardado selectivo de activaciones · acumulación de gradientes**

<!--en:5ada6313-->
::: {.slide title="Un GPT de mil millones de parámetros ocupa 15 de los 24 GiB antes de leer datos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b2e03f3d-->
- **Memoria fija del estado de entrenamiento ($16N = 15.1\text{ GiB}$):** En un GPT de 18 bloques y mil millones de parámetros, los pesos en `fp32` ($4N$), los gradientes ($4N$) y los momentos de Adam ($8N$) solo dejan libres $8.9\text{ GiB}$ en una RTX 4090 de $24\text{ GiB}$.

<!--en:f2c10b3e-->
- **Activaciones por token ($\sim 3\text{--}4\text{ MiB/tok}$):** Si se guardan las activaciones que producen los 18 bloques en la pasada hacia adelante, solo caben **2-3 secuencias** de $1{,}024$ tokens por microlote.

<!--en:e1cca555-->
- **Del microlote al lote global:** Para alcanzar lotes globales de $0.5\text{M+}$ tokens se necesitan precisión mixta, guardado selectivo de activaciones y acumulación de gradientes.

<!--en:b4948744-->
::: {.slide title="Memoria fija del estado de entrenamiento: 16 bytes por parámetro con Adam"}

<!--en:689800b4-->
[Memoria de los parámetros]{.kicker}

<!--en:296a64c2-->
La memoria que ocupan los parámetros del modelo, los gradientes y el estado del optimizador es independiente del tamaño del lote. Solo depende del número de parámetros $N$, del optimizador elegido y de la precisión:

<!--en:35341447-->
| Optimizador y precisión | Arrays guardados por parámetro | Bytes por parámetro | Estado de un GPT de 1010 millones de parámetros |

<!--en:d1c7b31e-->
| **SGD básico (`float32`)** | Peso ($4\text{ B}$) + gradiente ($4\text{ B}$) | $8\text{ B}$ | $7.5\text{ GiB}$ |

<!--en:6effbed1-->
| **SGD con momentum (`float32`)** | Peso + gradiente + velocidad ($4\text{ B}$) | $12\text{ B}$ | $11.3\text{ GiB}$ |

<!--en:2329f2cf-->
| **Adam / AdamW (`float32`)** | Peso + gradiente + primer y segundo momentos ($8\text{ B}$) | **$16\text{ B}$** | **$15.1\text{ GiB}$** |

<!--en:fa514dd9-->
| **Adam con precisión mixta (`bf16`)** | Los cuatro valores en `fp32` ($16\text{ B}$) + una copia del peso en `bf16` ($2\text{ B}$) | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

<!--en:d32982ca-->
::: {.slide title="Ciclo de vida de las activaciones: pico de memoria al inicio de la pasada hacia atrás"}

<!--en:e4fb8700-->
[Memoria de activaciones]{.kicker}

<!--en:ebadfbc5-->
- **Acumulación en la pasada hacia adelante y liberación en la pasada hacia atrás:** Cada capa guarda en la pasada hacia adelante las activaciones que necesita para su producto vector-jacobiana (VJP) en la pasada hacia atrás. Durante la retropropagación, la capa usa y libera esas activaciones a medida que materializa los gradientes de sus parámetros.

<!--en:4310cb60-->
- **Pico de memoria:** La memoria total en uso alcanza su máximo justo en la **transición del cálculo de la pérdida en la pasada hacia adelante al inicio de la pasada hacia atrás**.

<!--en:6e9ca554-->
::: {.slide title="Tres reglas de diferenciación que determinan qué activaciones se guardan"}

<!--en:1bce2285-->
[Almacenamiento para la retropropagación]{.kicker}

<!--en:dfccf841-->
- **Capa lineal ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** Debe guardar la entrada $\mathbf{X}$ porque el cálculo del gradiente de los pesos $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ requiere la traspuesta de $\mathbf{X}$.

<!--en:104f3254-->
- **No linealidad elemento a elemento ($\mathbf{y} = f(\mathbf{x})$):** Guarda $\mathbf{x}$ (o $\mathbf{y}$) para evaluar la derivada $f'(\mathbf{x})$.

<!--en:30c8a8bb-->
- **Producto de Hadamard ($\mathbf{z} = \mathbf{p} \odot \mathbf{q}$):** Guarda **ambos** factores, $\mathbf{p}$ y $\mathbf{q}$. Por eso, solo SwiGLU ya almacena cuatro vectores ocultos ($\approx 10.7d$ valores por token).

<!--en:114f4d96-->
::: {.slide title="Recuento de un bloque Transformer: unos 20d valores por token"}

<!--en:87933759-->
[Recuento por token]{.kicker}

<!--en:e4ccda04-->
- **Normalizaciones y atención ($8d\text{--}9d$):** Las entradas residuales y las salidas de las dos normalizaciones RMSNorm suman $4d$ valores guardados. La atención fusionada con FlashAttention guarda $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ ($4d\text{--}5d$ valores) y evita almacenar la matriz de $T \times T$.

<!--en:48502b17-->
- **FFN con SwiGLU ($\approx 10.7d$):** Guarda la puerta $\mathbf{g}$, la puerta activada $\textrm{SiLU}(\mathbf{g})$, la salida de la proyección de expansión $\mathbf{u}$ y el producto de estas dos últimas. Los cuatro vectores tienen anchura $\frac{8}{3}d$. El total por bloque alcanza **$a \approx 18.7d\text{--}20d$** ($149\text{--}160\text{ KiB/tok}$ en `fp32`).

<!--en:637359c8-->
- **Cabezal de salida ($a_{\textrm{out}} + \Delta$):** La normalización final y los $V$ logaritmos de probabilidades en `fp32` suman $212\text{ KiB/tok}$. Se añade el exceso $\Delta$ del pico medido sobre ese recuento.

<!--en:a3355120-->
::: {.slide title="Memoria de las activaciones guardadas: 18.7d valores por token y por bloque fusionado" only="pytorch"}

<!--en:d876201b-->
[Punto de extensión de diferenciación automática para guardar tensores]{.kicker}

<!--en:13b32ee9-->
Se instala el punto de extensión con `torch.autograd.graph.saved_tensors_hooks` y se calculan las diferencias entre 1 y 2 secuencias y entre 1 y 2 bloques. Así se obtiene por separado el número exacto de bytes que guardan por token un bloque ($a$) y el cabezal de salida ($a_{\textrm{out}}$):

<!--en:7d0ef0b7-->
- **Coincidencia exacta con la teoría:** PyTorch ejecuta cada una de las operaciones `scaled_dot_product_attention`, `RMSNorm` y `F.silu` en un solo kernel fusionado. Por eso cada bloque guarda el mínimo teórico de **$18.7d = 149\text{ KiB/token}$**.

<!--en:637865ed-->
::: {.slide title="Memoria de las activaciones guardadas: valores residuales antes de la fusión frente al plan de XLA" only="jax"}

<!--en:89a2d393-->
[Recuento de valores residuales del VJP]{.kicker}

<!--en:517e7e7f-->
Para medir la memoria que ocupan los valores residuales del VJP antes de compilar, se examinan los que devuelve `jax.vjp` antes de la compilación con XLA. Se calculan las diferencias entre 1 y 2 secuencias y entre 1 y 2 bloques:

<!--en:65ebe162-->
- **Por qué `jax.vjp` registra $29.0d$ valores ($232\text{ KiB/token}$) antes de compilar:** En Python, `nnx.RMSNorm` y `jax.nn.silu` se definen mediante expresiones compuestas que operan elemento a elemento. Por eso sus valores intermedios aparecen en el árbol del VJP sin compilar. Durante `jax.jit`, XLA fusiona operaciones y vuelve a calcular muchos de esos valores.

<!--en:33097bb3-->
::: {.slide title="Presupuesto de memoria de un paso en una GPU de 24 GiB"}

<!--en:0531592f-->
[Presupuesto de memoria]{.kicker}

<!--en:fab1402d-->
A la memoria fija del estado de entrenamiento ($16N$ bytes si los gradientes se conservan entre microlotes) se añade la de los $L$ bloques, con $a$ bytes por token y por bloque, y la del cabezal de salida, con $a_{\textrm{out}}$ bytes por token. Así se obtiene el presupuesto total de memoria para $n$ tokens:

<!--en:082055f1-->
- **Memoria fija del estado de entrenamiento ($N = 1.01 \times 10^9$):** El estado ocupa $16N = 15.1\text{ GiB}$. Solo quedan $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$ para las activaciones y los tensores temporales de la pasada hacia atrás en una RTX 4090 de $24\text{ GiB}$.

<!--en:2f073487-->
- **Número máximo de tokens por microlote ($L = 18$ bloques):** Con $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$, en un microlote caben como máximo **$2{,}000\text{--}3{,}200$ tokens** (2 o 3 secuencias de longitud $1{,}024$).

<!--en:2a7f20b3-->
- **Profundidad duplicada a 36 bloques ($N = 1.92\text{B}$):** El estado de entrenamiento ocupa $16N = 28.6\text{ GiB} > 24\text{ GiB}$. Para que quepa siquiera un token, hay que repartir los $16N$ bytes de ese estado entre varias GPU (§{sec_sharding}).

<!--en:6b60deb1-->
::: {.slide title="Pico de memoria medido: 8V bytes adicionales por token en la entropía cruzada" only="pytorch"}

<!--en:b0470c61-->
[Pico de memoria frente al recuento]{.kicker}

<!--en:45ae52a1-->
En un GPT de 2 bloques, se mide el pico real de memoria con `torch.cuda.max_memory_allocated` para cantidades de $1{,}024$ a $8{,}192$ tokens. El incremento por token del pico medido supera el recuento de activaciones guardadas en $\Delta \approx 393\text{ KiB/token}$:

<!--en:71f36b1e-->
- **Origen de los $393\text{ KiB/token}$ adicionales:** Al inicio de `backward()` aún se conservan todas las activaciones de la pasada hacia adelante y los $V$ logaritmos de probabilidades guardados. En ese momento, la pasada hacia atrás de la entropía cruzada materializa dos tensores de gradientes en `float32` de anchura $V = 50{,}257$, uno para los logaritmos de probabilidades y otro para los logits ($2 \times 4V = 8V \approx 393\text{ KiB/token}$).

<!--en:7de684d1-->
::: {.slide title="Pico de memoria previsto con memory_analysis() de XLA" only="jax"}

<!--en:b0470c61-2-->
[Pico de memoria frente al recuento]{.kicker}

<!--en:733cae82-->
En JAX, XLA planifica la asignación estática de búferes antes de la ejecución. Para predecir el pico de memoria, se consulta `compile().memory_analysis()` con entradas representadas mediante marcadores de posición `ShapeDtypeStruct`. Así se evita reservar memoria para tensores en la GPU:

<!--en:2d7f2cfb-->
- **El plan coincide con el recuento:** Al pasar de $4{,}096$ a $8{,}192$ tokens, el pico previsto aumenta unos $690\text{ KiB/token}$. Este aumento concuerda con los $692\text{ KiB}$ por token del recuento del VJP sin compilar ($2 \times 29d$ más el cabezal de salida). Por tanto, $\Delta \approx 0$ y el recuento puede servir como presupuesto de memoria.

<!--en:113f4caf-->
::: {.slide title="Cronología de las reservas y liberaciones de memoria en las pasadas hacia adelante y hacia atrás y en el paso del optimizador" only="pytorch"}

<!--en:53e9a906-->
[Traza del asignador de memoria]{.kicker}

<!--en:2a61ecbb-->
Al registrar cada evento del asignador de memoria con caché de CUDA durante un paso de Adam con $4{,}096$ tokens, se observa el patrón en dientes de sierra de la memoria que ocupan las activaciones y los gradientes:

<!--en:b969d80e-->
- **Tres fases:** El consumo de memoria parte de $12N$ (pesos y dos momentos de Adam) y sube por escalones de un bloque al siguiente durante la **pasada hacia adelante**. Se observan picos al calcular los logits y los primeros gradientes de la pérdida en la **pasada hacia atrás**. El consumo baja por escalones a medida que se liberan las activaciones. Durante el **paso del optimizador** se reserva brevemente memoria para tensores temporales.

<!--en:ea73696e-->
::: {.slide title="Precisión mixta: estado principal en fp32 y cálculo en bf16"}

<!--en:ecb40386-->
[Precisión mixta]{.kicker}

<!--en:51338541-->
- **Productos matriciales de las capas lineales y de la atención en `bfloat16` ($2\text{ B}$):** El throughput de los Tensor Core se duplica hasta alcanzar $165\text{ TFLOP/s}$ y la memoria de activaciones por bloque se reduce un $\sim 40\%$.

<!--en:abc82dc4-->
- **Estado principal y reducciones en `float32` ($4\text{ B}$):** Esta precisión evita que las actualizaciones pequeñas ($\eta g \sim 10^{-5}w$) se redondeen a cero y conserva la exactitud numérica de RMSNorm, de las sumas residuales y de la entropía cruzada.

<!--en:cbb7eb5b-->
- **Sin necesidad de escalado de la pérdida:** `bfloat16` y `float32` tienen un exponente de 8 bits y, por tanto, un rango dinámico similar ($\sim 10^{\pm 38}$).

<!--en:701a8a6a-->
::: {.slide title="Memoria con bf16: un 40 % menos por bloque en activaciones y 2N bytes más de estado fijo"}

<!--en:77e24226-->
[Precisión y capacidad]{.kicker}

<!--en:d75918ce-->
En precisión mixta con `bfloat16`, las dos entradas del flujo residual de cada bloque se conservan en `float32` ($4\text{ B}$ por valor). Los otros $18$ vectores, de un total aproximado de $\sim 20d$ valores guardados por bloque y por token, pasan a `bfloat16` ($2\text{ B}$ por valor). Se estima así que las activaciones del bloque ocupan $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ de la memoria que ocupaban en `float32`:

<!--en:3bad8630-->
- **Por qué apenas aumenta el número máximo de tokens ($\sim 15\text{--}27\%$):** Al almacenar en caché copias de los pesos en `bfloat16` durante el paso, la memoria fija de los parámetros pasa de $16N = 15.1\text{ GiB}$ a $18N = 17.0\text{ GiB}$. Queda menos espacio para las activaciones ($8.9 \to 7.0\text{ GiB}$). Los logaritmos de las probabilidades que usa la pérdida en `float32` siguen ocupando la misma cantidad de memoria ($a_{\textrm{out}}$).

<!--en:58b27eb4-->
::: {.slide title="Aceleración con Tensor Core: fp32 escalar, tf32 y bf16"}

<!--en:3f095723-->
[Precisión y throughput]{.kicker}

<!--en:c78cfbc1-->
La precisión mixta mejora sobre todo la **velocidad**. Para distinguir el efecto de usar los Tensor Core del de usar operandos de 16 bits, se mide un paso de SGD en un MLP de 3 capas y anchura 8192 limitado por cómputo. El paso requiere $1.1 \times 10^{12}\text{ FLOPs/step}$. El tiempo mínimo de cálculo es de $13.3\text{ ms}$ a $82.6\text{ TFLOP/s}$ y de $6.7\text{ ms}$ a $165.2\text{ TFLOP/s}$. A estos tiempos se suman $1.3\text{ ms}$ para la actualización de SGD en `fp32`:

<!--en:46c13e10-->
- **`fp32` escalar $\to$ `tf32` en los Tensor Core ($\sim 1.5\times$):** El límite teórico de $82.6\text{ TFLOP/s}$ y el almacenamiento de 32 bits son iguales en ambos casos. Con las instrucciones de los Tensor Core que operan sobre bloques de matrices se alcanza una utilización del $\sim 90\%$, frente al $\sim 60\%$ de las unidades aritmético-lógicas escalares.

<!--en:7b5ae469-->
- **`tf32` $\to$ `bf16` en los Tensor Core ($1.5\text{--}1.75\times$):** El tiempo de multiplicación de matrices se reduce a la mitad, hasta $\sim 6.7\text{ ms}$. La actualización de SGD en `fp32`, limitada por el ancho de banda, sigue tardando $1.3\text{ ms}$. El tiempo de conversión de los pesos también se mantiene.

<!--en:8a4c6133-->
::: {.slide title="Guardado selectivo de activaciones: O(L) entradas y un solo bloque con activaciones internas en memoria"}

<!--en:777658c7-->
[Guardado selectivo de activaciones]{.kicker}

<!--en:4bb996ef-->
- **Pasada hacia adelante:** Solo se guarda la entrada en `fp32` de cada uno de los $L = 18$ bloques. En total se guardan $18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$, frente a los $2.7\text{ MiB/tok}$ iniciales.

<!--en:014cd40b-->
- **Pasada hacia atrás:** Se repite la pasada hacia adelante del bloque $\ell$ justo antes de retropropagar el gradiente por el bloque $\ell$. Así, solo se conservan las activaciones internas de **1 bloque** ($a$) a la vez. El aumento del número de operaciones de punto flotante es $\le 33\%$.

<!--en:2fbd2f14-->
::: {.slide title="Número máximo de tokens según la precisión y el guardado selectivo de activaciones"}

<!--en:c78a0932-->
[Comparación de capacidad]{.kicker}

<!--en:d94f017b-->
Al evaluar $M(n) \le 24\text{ GiB}$ para el GPT de 18 bloques y mil millones de parámetros, se observa cómo cambia el número de tokens cuyas activaciones caben en memoria con el guardado selectivo:

<!--en:fc2624b9-->
- **Microlotes de tamaño superior a $3\times$ el inicial:** Con el guardado selectivo de activaciones por bloque, el número máximo de tokens pasa de $\sim 2{,}800$ a **$\sim 10{,}000\text{--}15{,}000$ tokens**.

<!--en:77c1f35c-->
- **Un resultado inesperado:** Con el guardado selectivo por bloque y el recálculo de cada bloque completo, en `bf16` caben *menos* tokens que en `fp32`. Los $2N = 1.9\text{ GiB}$ adicionales para las copias de los pesos en `bf16` y, en PyTorch, la mayor memoria que ocupan la capa de salida y la pérdida superan el ahorro en el único bloque que se vuelve a calcular a la vez.

<!--en:74dda592-->
::: {.slide title="Medición del guardado selectivo de activaciones: 40 KiB/token y un 25 % más de tiempo por paso"}

<!--en:38d4e3d0-->
[Medición del guardado selectivo de activaciones]{.kicker}

<!--en:da563da9-->
En una pila de 4 bloques ($d = 2048$ en `float32`), el guardado selectivo de activaciones conserva solo las $4$ entradas de los bloques y la salida final ($5 \times 4d = 40\text{ KiB/token}$):

<!--en:d9957b97-->
- **Memoria según lo previsto y costo adicional moderado:** Los tensores guardados ocupan exactamente los $40\text{ KiB/token}$ previstos. El pico de memoria disminuye considerablemente y el tiempo por paso aumenta solo un **$\sim 25\%$**. El aumento queda por debajo del $33\%$ previsto por el recuento de operaciones porque los kernels fusionados de la pasada hacia atrás incorporan el recálculo elemento a elemento.

<!--en:c9c4191c-->
::: {.slide title="Recálculo selectivo y pérdida de entropía cruzada por grupos de tokens"}

<!--en:7c61c4c7-->
[Recálculo de operaciones específicas]{.kicker}

<!--en:1d050890-->
Una vez que el guardado selectivo por bloque reduce a $144\text{ KiB/token}$ la memoria de activaciones de los 18 bloques en conjunto, quedan dos mejoras para los cuellos de botella restantes:

<!--en:ab201ab3-->
- **Recálculo selectivo (Korthikanti et al., 2022):** Las multiplicaciones de matrices concentran la mayoría de las operaciones de punto flotante del bloque. Las operaciones elemento a elemento ocupan la mayor parte de la memoria de activaciones ($\sim 5d$ valores entre la puerta activada de SwiGLU y su producto, o las puntuaciones de atención de $T \times T$ sin fusión). Guardar en caché las salidas de `mm` y recalcular solo las operaciones elemento a elemento de bajo costo ahorra una cantidad considerable de memoria sin añadir apenas operaciones de punto flotante.

<!--en:5e1bf855-->
- **Proyección de salida y pérdida de entropía cruzada por grupos de tokens:** Los logits de salida y la pérdida ($a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$) ocupan **$4\times$ la memoria por token de los 18 bloques juntos con guardado selectivo**. Por eso se evalúan la proyección de salida y la entropía cruzada por grupos de $1{,}024$ tokens, con un punto de control por grupo. Así se evita el pico de memoria de los tensores de anchura $V$ para todo el microlote con solo un $2dV / (6N) \approx 3\%$ más de operaciones de punto flotante.

<!--en:8a2795f9-->
::: {.slide title="Acumulación de gradientes y costo adicional de 2I*/n por tráfico de memoria"}

<!--en:21a8cff2-->
[Acumulación de gradientes]{.kicker}

<!--en:81c1314d-->
- **Lotes globales grandes ($B_{\textrm{global}} = m\,B_{\textrm{micro}}$):** Se suman las contribuciones $\frac{1}{m}\nabla\mathcal{L}_i$ de $m$ microlotes de $n$ tokens procesados en secuencia. Al final se ejecuta un solo paso de Adam.

<!--en:22c48356-->
- **Costo adicional de $2I^*/n$ por tráfico de memoria:** A partir del segundo microlote, se leen los gradientes acumulados ($4N$) y los nuevos ($4N$) y se escribe su suma ($4N$). Elegir siempre el mayor tamaño de microlote $n$ que quepa en memoria sin guardado selectivo adicional.

<!--en:daa4fdef-->
::: {.slide title="Medición de la acumulación de gradientes: mitad del pico de memoria por encima de los pesos y equivalencia numérica"}

<!--en:0f3f0df9-->
[Medición de la acumulación de gradientes]{.kicker}

<!--en:e15ef5d1-->
En el GPT de 2 bloques, dividir el lote de $4{,}096$ tokens en $m = 4$ microlotes de $1{,}024$ tokens produce un gradiente numéricamente equivalente al del lote completo y reduce a la cuarta parte la memoria de activaciones:

<!--en:b4997332-->
- **Pico de memoria y tiempo por paso:** El pico de memoria, excluida la que ocupan los pesos, se reduce aproximadamente a la mitad. Quedan el búfer de gradiente persistente de $4N = 0.77\text{ GiB}$ y las activaciones de $1{,}024$ tokens. El tiempo por paso aumenta un $\sim 10\text{--}18\%$, como predice $2I^*/n$.

<!--en:e7c89f71-->
::: {.slide title="Repaso de conceptos: presupuestos de memoria, recálculo de activaciones y acumulación de gradientes"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8ad5e826-->
Aplicar las fórmulas de memoria y tiempo de esta sección a dos cuestiones de diseño para el GPT de 18 bloques y mil millones de parámetros ($d = 2048$, punto de transición en `bf16` de $I^* = 164\text{ FLOP/byte}$):

<!--en:65729c2b-->
1. Se busca procesar un lote global de $524{,}288$ tokens en una sola RTX 4090 de $24\text{ GiB}$ con `bfloat16`. Los microlotes de **2 secuencias** ($n = 2{,}048$ tokens, $m = 256$) caben *sin* guardado selectivo de activaciones. Los de **4 secuencias** ($n = 4{,}096$ tokens, $m = 128$) requieren guardado selectivo por bloque (un $\sim 25\%$ de costo adicional por el recálculo). ¿Con qué configuración se completa antes el paso global?

<!--en:d974a683-->
2. Con $6N\text{ FLOPs/token}$ y un rendimiento máximo de $165\text{ TFLOP/s}$, ¿cuál es el tiempo mínimo de cómputo para un paso global de $524{,}288$ tokens en una sola RTX 4090?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e453d95f-->
1. **El paso es más rápido con 2 secuencias sin guardado selectivo ($m = 256$):** El costo adicional de acumular los gradientes es del $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$. Con 4 secuencias y guardado selectivo, al $8\%$ de la acumulación se suma un $\sim 25\%$ por el recálculo ($\approx \mathbf{33\%}$ de costo adicional en total). Si ya cabe un microlote suficientemente grande, prescindir siempre del guardado selectivo.

<!--en:7b26f5c7-->
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**, lo que supone **$\ge 19.2\text{ s/step}$** al $100\%$ del rendimiento máximo ($\sim 22\text{ s}$ con acumulación), o más de 25 días para $100{,}000$ pasos con acumulación. Un paso cabe en una sola GPU. Completar el entrenamiento requiere varias GPU.

<!--en:1dfabcaf-->
::: {.slide title="Resumen: desglose del consumo de memoria y técnicas de optimización"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:72bbff5b-->
| Técnica o componente | Efecto sobre la memoria por paso $M(n)$ | Costo en tiempo o cómputo | Cuándo se usa |

<!--en:902599cc-->
| **Estado fijo con Adam** | $16N\text{ B}$ (`fp32`), $18N\text{ B}$ (`bf16`) | Fijo por paso | Memoria de referencia por parámetro para el peso, el gradiente y 2 búferes de momentos |

<!--en:588f79c8-->
| **Activaciones por bloque ($a$)** | $\approx 20d$ valores por token ($160\text{ KiB}$ en `fp32`) | Pasadas hacia adelante y hacia atrás de referencia | Entradas de las capas lineales ($4d$) + atención ($4d$) + SwiGLU ($11d$) |

<!--en:2615a70a-->
| **Precisión mixta con `bf16`** | Memoria de activaciones por bloque $\times 0.6$, estado fijo $+2N$ | **$1.5\text{--}1.75\times$ más rápido** | Siempre en GPU con Tensor Core (sin necesidad de escalado de la pérdida) |

<!--en:d473abf8-->
| **Guardado selectivo de activaciones por bloque** | Memoria para los bloques: $La \to L \cdot 4d + a$ | $+25\text{--}33\%$ de tiempo por paso | Cuando un microlote de tamaño útil $n$ no cabe en $M_{\textrm{GPU}}$ |

<!--en:a178e4a6-->
| **Entropía cruzada por grupos de tokens** | Elimina el pico de los tensores de anchura $V$ ($a_{\textrm{out}} + 8V$) | $+3\%$ de operaciones de punto flotante ($2dV$) | Cuando el tamaño del vocabulario $V$ domina el consumo de memoria con guardado selectivo de activaciones |

<!--en:a3500e18-->
| **Acumulación de gradientes** | Procesa un lote global de tamaño $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ con la memoria de un microlote, $M(B_{\textrm{micro}})$ | $+\frac{2I^*}{n}$ por el tráfico de memoria del acumulador | Para alcanzar lotes globales grandes en GPU con memoria limitada |
