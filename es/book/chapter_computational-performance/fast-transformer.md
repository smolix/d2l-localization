<!--en:919572c4-->
# Estudio de caso: optimización de un Transformer

<!--en:10bac504-->
En las secciones anteriores aislamos distintas causas que ralentizan un paso de entrenamiento y estudiamos cómo eliminar cada una. Vimos el costo adicional del envío de operaciones desde el sistema anfitrión, el tráfico de memoria de los kernels pequeños, los formatos numéricos de muchos bits y las limitaciones de una sola GPU. En la práctica, varias de estas causas coinciden en un mismo paso. Al eliminar una, otra pasa a ser el cuello de botella. Aquí nos centramos en un solo modelo, como haría quien lo entrena. ¿Cuánto podemos acelerar el paso de entrenamiento? ¿En qué orden conviene aplicar los cambios?

<!--en:5f655c8f-->
Usamos el GPT de la :numref:`sec_gpt` y duplicamos su anchura hasta 512, con lo que alcanza los 19 millones de parámetros. Un paso de entrenamiento con 64 ventanas de 128 bytes ($8{,}192$ tokens) requiere unas $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ operaciones de punto flotante. Por cada parámetro y token se hacen dos operaciones en la pasada hacia adelante y cuatro en la pasada hacia atrás. En una RTX 4090 ($165\text{ TFLOP/s}$ en bf16), el cálculo requiere menos de $6\text{ ms}$. Un paso convencional en fp32 con AdamW tarda unos $25\text{ ms}$. El formato numérico por sí solo explica unos $6\text{ ms}$ de esa diferencia de $19\text{ ms}$, ya que en tf32 los Tensor Core operan a la mitad de la velocidad que en bf16 y necesitan $11\text{ ms}$. Durante los aproximadamente $13\text{ ms}$ restantes, los Tensor Core trabajan por debajo de su rendimiento máximo o están inactivos.

<!--en:372e98c0-->
Seguimos el método de la :numref:`sec_perf_model`. Contamos las operaciones, predecimos el tiempo, lo medimos y explicamos la diferencia. Antes de cada cambio, el perfil de la configuración anterior permite acotar la mejora posible. Después comparamos la mejora medida con esa cota. Medimos cada cambio sobre la configuración que incorpora los anteriores. Al final de la sección comprobamos que el paso más rápido sigue entrenando el modelo y desglosamos el tiempo que requiere.

<!--en:b189bb62-->
## Configuración experimental

<!--en:e48e6dae-->
Evaluamos todos los cambios de esta sección con la misma medición. Por eso mantenemos fijos el modelo, los datos y el benchmark de throughput durante todo el experimento.

<!--en:7cd743b6-->
### Modelo y datos

<!--en:22c84e42-->
Entrenamos `d2l.GPT` (:numref:`sec_gpt`). Tiene seis bloques con normalización previa y ocho cabezas de atención en cada uno. Usa embeddings posicionales rotatorios, RMSNorm, SwiGLU y un embedding de entrada que comparte sus pesos con la capa de salida. Los datos son ventanas de 128 bytes de WikiText-103 que extraemos desde posiciones iniciales aleatorias. El vocabulario consta de los 256 valores posibles de un byte (`d2l.WikiText103`, :numref:`sec_test_models`).

<!--en:b619a793-->
Duplicamos la anchura de 256 a 512 para situar los productos matriciales claramente en el régimen limitado por cómputo (en inglés, compute-bound) (:numref:`sec_perf_model`). Multiplicar una matriz de activaciones de $n \times d$ por una matriz de pesos de $d \times d'$ requiere $2ndd'$ operaciones de punto flotante y mueve $b(nd + dd' + nd')$ bytes ($b$ bytes por elemento). Con $n = 8{,}192$ tokens y una anchura $d = 512$, las proyecciones de los bloques alcanzan $125\text{--}185\text{ FLOP/byte}$ en tf32 ($b = 4$) y $250\text{--}370\text{ FLOP/byte}$ en bf16 ($b = 2$). Ambos intervalos quedan muy por encima de los respectivos puntos de transición (en inglés, ridge points) de la RTX 4090 ($82\text{ FLOP/byte}$ en tf32 y $164\text{ FLOP/byte}$ en bf16). Por tanto, un formato numérico más rápido reduce directamente el tiempo de estos productos. Con una anchura de 256, los productos quedan a ambos lados del punto de transición (ejercicio :exref:`ex_ft-width`).

<!--en:88dd9141-->
El corpus de entrenamiento de 270 MB cabe en la memoria de la GPU como un array unidimensional de bytes. En la siguiente celda lo colocamos en la GPU, definimos `windows` para muestrear minilotes (en inglés, minibatches) directamente en el dispositivo sin transferencias desde el anfitrión y construimos el modelo.

<!--en:d3da2a04-->
Con 16 bytes por parámetro (el peso, el gradiente y dos momentos de Adam), el estado de entrenamiento del modelo de 19 millones de parámetros ocupa solo $0.3\text{ GiB}$. Por tanto, podemos prescindir de la acumulación de gradientes y de la partición del estado de entrenamiento (en inglés, sharding) (:numref:`sec_memory_precision`, :numref:`sec_sharding`). Mantener el corpus en la GPU también aísla el paso de entrenamiento de la canalización de entrada (:numref:`sec_hardware`).

<!--en:48bb432b-->
### Medición del throughput

<!--en:f2f7d6b5-->
Medimos el throughput de entrenamiento de extremo a extremo en tokens por segundo. La medición incluye el muestreo de minilotes, las pasadas hacia adelante y hacia atrás y la actualización de parámetros por el optimizador:

<!--en:dc883e31-->
| configuración | valor |

<!--en:8ce23b56-->
| hardware | 1 de las 4 GPU RTX 4090 (2 y 4 para el paralelismo de datos) |

<!--en:23c950f8-->
| modelo | `d2l.GPT`: 6 bloques, anchura de 512, 8 cabezas de atención, vocabulario de bytes, contexto de 128 tokens |

<!--en:286470b8-->
| datos | ventanas de 128 bytes de WikiText-103 que se extraen al azar en la GPU en cada paso |

<!--en:cb5dd6bc-->
| optimizador | AdamW ($\text{lr} = 10^{-3}$, decaimiento de pesos de $0.01$) |

<!--en:c1181ceb-->
| precisión | fp32 con productos matriciales en tf32 hasta que se introduce bf16 |

<!--en:db43d119-->
| medición del tiempo | `d2l.Benchmark`: 20 pasos de calentamiento y luego 3 ventanas de 50 pasos cada una, con una sincronización del dispositivo en cada límite de ventana |

<!--en:563919d3-->
| resultado | mediana de los tokens/s de las 3 ventanas, factor de aceleración respecto a la última configuración conservada y dispersión relativa entre ventanas |

<!--en:ba0fd0f2-->
`tokens_per_second` aplica estas reglas con `d2l.Benchmark` (:numref:`sec_perf_model`). `record` guarda cada resultado y muestra el factor de aceleración respecto a la última configuración conservada, junto con la dispersión relativa entre las tres ventanas de medición ($\text{range} / \text{median}$). Las configuraciones que se pasan con `kept=False` se guardan como variantes independientes. Las configuraciones posteriores parten de la última configuración conservada.

<!--en:0edb1c45-->
Cuando un paso requiere mucho trabajo en el anfitrión, la actividad en segundo plano afecta a su duración. Por eso, la dispersión entre ventanas es mayor que en los pasos compilados o capturados en un grafo. La carga del anfitrión varía más de un día a otro que entre ventanas consecutivas de una misma ejecución. Por ello, interpretamos los factores de aceleración con un solo decimal y solo damos por válidas las mejoras porcentuales pequeñas cuando el perfil las predice.

<!--en:64e136d2-->
## Una sola GPU

<!--en:ac4893f1-->
Primero optimizamos el paso de entrenamiento en una sola GPU. Partimos de la implementación de referencia de la :numref:`sec_gpt` y aplicamos un cambio a la vez.

<!--en:004cc0c6-->
### Configuración de referencia

<!--en:e2521df9-->
Como configuración de referencia usamos el paso de entrenamiento estándar de la :numref:`sec_gpt` con AdamW. Este paso comprende la pasada hacia adelante, el cálculo de la pérdida de entropía cruzada, la pasada hacia atrás y la actualización de parámetros.

<!--en:0cb5b086-->
El paso usa la ejecución inmediata (en inglés, eager execution). Python y el sistema de diferenciación automática envían por separado cada operación de las pasadas hacia adelante y hacia atrás. Cada envío da lugar al lanzamiento de un kernel. Por su parte, AdamW (`fused=True`) actualiza todos los parámetros y momentos con unos pocos kernels fusionados. `make_step` encapsula el paso de entrenamiento. Sus argumentos `forward` y `bf16` permiten introducir las modificaciones de las subsecciones siguientes.

<!--en:ca239df1-->
`train_step` se compila con `nnx.jit`, como en `d2l.train_steps` (:numref:`sec_test_models`). Recibe el modelo y el optimizador como argumentos y calcula la pérdida de entropía cruzada a partir de los logits en fp32.

<!--en:add6011f-->
Como esperábamos, el trabajo del anfitrión en cada paso hace que la dispersión entre ventanas sea unas diez veces mayor en la configuración de referencia que en las posteriores. Para ver cómo se distribuye el tiempo de un paso, `profile` registra cinco pasos con `d2l.kernel_times` y muestra el desglose con `d2l.show_profile` (:numref:`subsec_perf-profiler`). El desglose compara el tiempo total de ejecución de los kernels en el dispositivo con el tiempo transcurrido por paso. También indica qué fracción del tiempo de actividad del dispositivo ocupan los productos matriciales, incluidos los kernels de atención fusionados. Identifica los kernels que consumen más tiempo y guarda el perfil para el desglose final.

<!--en:e7b580e3-->
El dispositivo ejecuta kernels durante casi todo el paso. Los productos matriciales ocupan alrededor de dos tercios del tiempo de actividad del dispositivo. Como el anfitrión suele seguirle el ritmo, el trabajo del dispositivo limita el rendimiento del paso.

<!--en:4ee7e692-->
El tercio de tiempo que queda fuera de los productos matriciales se reparte entre muchos kernels de corta duración (SwiGLU, embeddings posicionales rotatorios, sumas residuales y RMSNorm). Cada kernel lee y escribe datos en la memoria del dispositivo, por lo que el ancho de banda de memoria limita su rendimiento (:numref:`subsec_comp-fusion`).

<!--en:4ffed5a8-->
Como `nnx.jit` compila el paso completo, XLA ya ha fusionado las operaciones elemento a elemento con los kernels adyacentes. Estos kernels fusionados consumen el tercio del tiempo del dispositivo que no se dedica a productos matriciales. Su rendimiento sigue limitado por la cantidad de bytes que transfieren.

<!--en:6e21ac95-->
### Costo adicional de envío desde el anfitrión y kernels pequeños

<!--en:64ec4c6f-->
Hay dos formas de reducir el tiempo del paso que queda fuera de los productos matriciales. El perfil permite acotar la mejora que puede aportar cada una. La cota se obtiene de la *ley de Amdahl* :cite:`Amdahl.1967`. Si un cambio acelera una fracción $f$ del paso por un factor $s$, el factor de aceleración del paso completo es $1/(1 - f + f/s)$. Este factor se mantiene por debajo de $1/(1 - f)$ por grande que sea $s$. Veamos cómo se aplica la ley a cada caso:

<!--en:e9d55357-->
1. *Reducir el costo adicional de envío desde el anfitrión* acorta los intervalos en que el dispositivo permanece inactivo a la espera del anfitrión (:numref:`sec_perf_model`). La fracción del paso que el dispositivo pasa inactivo determina la aceleración máxima.

<!--en:b48edb4d-->
2. La *fusión de kernels* combina cadenas de kernels elemento a elemento limitados por el ancho de banda para que los arrays intermedios permanezcan en el chip. El tiempo que el dispositivo dedica a operaciones distintas de los productos matriciales determina la aceleración máxima.

<!--en:50679eec-->
La configuración de referencia corresponde al segundo caso. La GPU solo permanece inactiva un pequeño porcentaje del paso, mientras que los kernels que no calculan productos matriciales consumen $8.8\text{ ms}$ de los $24.5\text{ ms}$ de tiempo del dispositivo. Aunque la compilación eliminara todos esos kernels y todos los intervalos de inactividad, el paso aún duraría los $15.6\text{ ms}$ que requieren los productos matriciales. La aceleración sería, como máximo, de $1.6\times$. `torch.compile` (:numref:`sec_compilation`) fusiona operaciones elemento a elemento tanto en la pasada hacia adelante como en la pasada hacia atrás y conserva los productos matriciales y la actualización fusionada del optimizador. Si pasamos `mode='reduce-overhead'` y `dynamic=False`, también se capturan grafos CUDA con formas estáticas (:numref:`subsec_comp-overhead`). Así eliminamos el pequeño porcentaje del paso que la GPU pasa a la espera del anfitrión. Además, evitamos que el envío de operaciones desde el anfitrión se convierta en un cuello de botella cuando más adelante se acorte la ejecución en el dispositivo. Primero comprobamos que los logits del modelo compilado coincidan con los de la ejecución inmediata.

<!--en:95653a90-->
XLA ya ha fusionado las operaciones del paso y la GPU solo espera durante el 2 % de su duración. Por tanto, reducir el trabajo del anfitrión puede aportar, por ahora, una mejora de como máximo el 2 %. Lo eliminamos de todos modos porque supone un costo fijo por paso que se haría visible cuando las optimizaciones posteriores acortaran la ejecución en el dispositivo. En cada llamada, `nnx.jit` recorre los objetos de Python que representan el modelo y el optimizador para extraer y actualizar sus arrays. A continuación medimos el costo adicional de este recorrido con una función que no hace nada. Probamos `nnx.jit` en su forma habitual, `nnx.jit(..., graph=False)` (modo de árbol) y `nnx.jit_partial(..., graph=False)`. Esta última variante vincula una sola vez el estado del modelo y el del optimizador, de modo que en cada paso solo se pasa el minilote.

<!--en:efbe0e70-->
Los logits del modelo compilado coinciden con los de la ejecución inmediata hasta la cuarta cifra significativa. Las pequeñas diferencias se deben al cambio de orden de los redondeos en fp32 dentro de los kernels fusionados, y los productos matriciales en tf32 las amplifican. El throughput aumenta más de un 10 %, una mejora muy por debajo de la cota superior de $1.6\times$.

<!--en:ef5be11b-->
Una llamada a una función que no hace nada mediante `nnx.jit` consume casi $9\text{ ms}$ en el anfitrión, más de un tercio del tiempo que dura el paso en el dispositivo. Ese costo solo queda oculto mientras el anfitrión se mantenga por delante del dispositivo. Pasar al recorrido en modo de árbol elimina la mayor parte del costo y vincular el estado con `nnx.jit_partial` elimina casi todo el resto. A continuación comprobamos que `nnx.jit_partial` produzca la misma pérdida y las mismas actualizaciones de pesos que `nnx.jit`.

<!--en:806378e2-->
Los pesos actualizados coinciden exactamente y el throughput aumenta alrededor de un 1 %. La mejora está dentro de la cota del 2 % y del margen de variación por ruido de la configuración de referencia.

<!--en:31c0eecb-->
Un segundo perfil muestra cómo cambió el paso:

<!--en:a3c71f7b-->
El dispositivo sigue ocupado durante casi todo el paso y los productos matriciales consumen ahora unos dos tercios o más del tiempo del dispositivo.

<!--en:9b24db13-->
El tiempo del dispositivo por paso bajó de $24.5\text{ ms}$ a $22.3\text{ ms}$ y desaparecieron las pausas entre kernels. La fusión de Inductor ahorró $2.2\text{ ms}$ (una cuarta parte del tiempo dedicado a operaciones distintas de los productos matriciales). La reejecución de los grafos CUDA eliminó unos $1\text{ ms}$ de espera entre lanzamientos desde el anfitrión.

<!--en:87e85438-->
Los tiempos de ejecución de los kernels en el dispositivo se mantienen porque `nnx.jit_partial` solo redujo el costo adicional de envío desde el anfitrión.

<!--en:71b3041c-->
### Precisión reducida

<!--en:7b0effe6-->
Como la GPU se mantiene ocupada y dedica la mayor parte del tiempo a los productos matriciales, el siguiente paso es acelerarlos. Al pasar de tf32 a bf16, el throughput máximo de los Tensor Core de la RTX 4090 se duplica hasta alcanzar $165\text{ TFLOP/s}$ y la huella de memoria de las activaciones se reduce a la mitad al representarlas en bf16 (:numref:`sec_memory_precision`). Si los productos matriciales consumen una fracción $f \in [2/3, 0.7]$ del paso y solo ellos duplican su velocidad, el paso tarda una fracción $1 - f/2$ de su duración original. Esto supone una aceleración de aproximadamente $1.5\times$, que se acerca a $2\times$ si los demás kernels también transfieren la mitad de bytes.

<!--en:42c8a73f-->
Aplicamos el método de precisión mixta de la :numref:`subsec_mp-mixed`. Los productos matriciales (incluidos los de la atención) y las operaciones intermedias elemento a elemento se ejecutan en bf16. Los pesos principales (en inglés, master weights), los gradientes, los momentos de Adam, las normalizaciones, la pérdida y el flujo residual (en inglés, residual stream) se mantienen en fp32. Al mantener el flujo residual en fp32, evitamos que las pequeñas actualizaciones de los bloques se pierdan por redondeo con el significando de 8 bits de bf16. Como bf16 tiene el mismo intervalo de exponentes que fp32, no hace falta aplicar el escalado de la pérdida (en inglés, loss scaling). Antes de medir el tiempo, comprobamos que los logits de la pasada hacia adelante en bf16 coincidan con los de fp32 dentro del margen de precisión de bf16 (aproximadamente un 1 %).

<!--en:257a48f7-->
`torch.autocast` aplica la precisión mixta a cada operación (:numref:`sec_numerics`). Convierte a bf16 las entradas de los productos matriciales y de la atención. Mantiene en fp32 los embeddings, las normalizaciones, el flujo residual y la función softmax que se usa para calcular la pérdida.

<!--en:15fe7903-->
`d2l.to_bf16` (:numref:`subsec_mp-mixed`) establece `dtype=jnp.bfloat16` en las capas lineales y mantiene en fp32 tanto `param_dtype` como las demás capas (los embeddings, las normalizaciones y la proyección de salida que comparte los pesos con el embedding de entrada).

<!--en:b3a4b55f-->
La diferencia relativa entre los logits en bf16 y en fp32 no supera el 1 %.

<!--en:30c686b4-->
El throughput aumenta por un factor de aproximadamente $1.75\times$. Si solo se redujera a la mitad el tiempo de los productos matriciales, que ocupaban el 71 % del tiempo de actividad del dispositivo, el factor previsto sería de $1.55\times$. La mejora supera esa predicción por dos motivos. Las operaciones GEMM en bf16 aprovechan mejor los Tensor Core que en tf32. Además, los kernels fusionados intermedios transfieren activaciones bf16 de 2 bytes en lugar de valores de punto flotante de 4 bytes. `F.scaled_dot_product_attention` ya usaba un kernel fusionado de FlashAttention en la configuración de referencia.

<!--en:1e5b2b97-->
El throughput del paso completo aumenta por un factor de $1.45\times$. El factor de $1.48\times$ se había previsto al reducir a la mitad solo el tiempo de los productos matriciales, que ocupaban el 65 % del tiempo de actividad del dispositivo. El resultado queda algo por debajo de esa previsión e indica que los demás kernels no se aceleraron. Una de las causas es la atención. Por defecto, `jax.nn.dot_product_attention` usa la implementación de XLA. Esta implementación materializa la matriz de atención completa en la memoria del dispositivo (:numref:`sec_attention-at-scale`). Ahora que las activaciones usan una precisión de 16 bits, podemos pasar al kernel fusionado de FlashAttention de cuDNN (`implementation='cudnn'`). Este kernel mantiene las puntuaciones de atención en el chip.

<!--en:999eb9ad-->
Creamos `model16` como instancia de `FusedGPT` con los mismos parámetros convertidos a bf16. Comprobamos que sus logits sigan coincidiendo con la referencia en fp32 `high` con un margen del 1 %. Luego medimos el throughput del paso de entrenamiento:

<!--en:a19098d0-->
Al pasar a la atención fusionada de cuDNN, el throughput aumenta otro tercio y la diferencia relativa entre los logits sigue sin superar el 1 %. Con bf16 y la atención fusionada, el factor de aceleración conjunto se acerca a $2\times$.

<!--en:6b78e7c5-->
### Minilotes más grandes

<!--en:ec0b5f63-->
Al aumentar el tamaño del minilote, repartimos los costos fijos de cada paso entre más tokens. Como el dispositivo ya está ocupado durante todo el paso, solo podemos amortizar el trabajo del dispositivo que depende del número de parámetros y es independiente del número de tokens:

<!--en:a2b4f68a-->
- AdamW lee los pesos, los gradientes y dos momentos. Escribe los pesos y los dos momentos ($28\text{ bytes/param}$ en fp32).

<!--en:811c3291-->
- Con precisión mixta, se convierten los pesos principales de fp32 a bf16 en la pasada hacia adelante. En la pasada hacia atrás, se convierten los gradientes de los pesos de bf16 a fp32 ($12\text{ bytes/param}$).

<!--en:0daa2ff8-->
En conjunto, estas operaciones transfieren $40\text{ bytes/param}$, es decir, $0.76\text{ GB/step}$. Con un ancho de banda de memoria de $1.0\text{ TB/s}$, este trabajo fijo tarda unos $0.75\text{ ms}$, aproximadamente $1/16$ de los $12\text{--}13\text{ ms}$ que dura un paso en bf16 con un lote de 64 ventanas. Si aumentamos el tamaño del minilote de 64 a 512 ventanas ($65{,}536$ tokens), el factor de aumento es de $8\times$ y se amortizan $7/8$ de este costo fijo. Por tanto, esperamos que el throughput aumente alrededor de un 5 %.

<!--en:e03485ba-->
Incluso una mejora modesta con una sola GPU vale la pena porque el paralelismo de datos escala bien solo cuando el paso en cada GPU dura mucho más que la operación allreduce de los gradientes (:numref:`subsec_ft-dp`). Sin embargo, una vez superado el tamaño crítico del lote, aumentar el tamaño del lote reduce la eficiencia muestral (:numref:`sec_batch_size`, ejercicio :exref:`ex_ft-target`). Como la memoria de activaciones crece linealmente con el tamaño del lote, también registramos el pico de uso de memoria, excluida la que ocupan los pesos y el estado del optimizador (:numref:`subsec_mp-measuring`).

<!--en:a236c7f5-->
Con lotes de 512 ventanas, la memoria de activaciones ocupa aproximadamente un tercio de los $24\text{ GiB}$ de la GPU y el throughput registra una pequeña mejora porcentual. En el ejercicio :exref:`ex_ft-fixed` se separa el costo fijo por paso del costo por token para distintos tamaños del lote. Un tercer perfil muestra cómo se reparte el tiempo con lotes de 512 ventanas:

<!--en:08549914-->
El dispositivo está ocupado durante todo el paso. Los productos matriciales (incluida la atención fusionada) consumen algo menos del 60 % del tiempo. El resto corresponde a los kernels fusionados que ejecutan RMSNorm, SwiGLU, los embeddings posicionales rotatorios y las conversiones entre fp32 y bf16. El ancho de banda de memoria limita estos kernels.

<!--en:d3e5e3e9-->
### Guardado selectivo de activaciones

<!--en:388405c0-->
El guardado selectivo de activaciones (en inglés, activation checkpointing) ahorra memoria (:numref:`subsec_mp-checkpointing`). Durante la pasada hacia adelante, guardamos solo la entrada de cada bloque. Durante la pasada hacia atrás, volvemos a calcular sus activaciones internas. Como un lote de tamaño 512 solo ocupa un tercio de la memoria de la GPU, aquí el guardado selectivo es innecesario y solo puede alargar el paso. Podemos predecir cuánto se ralentiza de dos maneras:

<!--en:3a5cc03e-->
1. *Mediante el recuento de operaciones de punto flotante*: repetir la pasada hacia adelante eleva de $6$ a $8\text{ FLOPs/param}$ el trabajo aritmético de los bloques por token. Por tanto, se prevé conservar una fracción de $6/8 = 0.75$ del throughput que se obtiene sin guardado selectivo.

<!--en:aafccd39-->
2. *Mediante la medición del tiempo de la pasada hacia adelante*: a continuación medimos el tiempo $t_{\text{fwd}}$ de una pasada hacia adelante aislada con un lote de tamaño 512 y calculamos $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$.

<!--en:37418439-->
Para un lote de tamaño 512, comparamos `t_forward` con la duración del paso completo `t_step`. Si se repite la pasada hacia adelante de cada bloque, la fracción prevista del throughput que se conserva es `1 / (1 + t_forward / t_step)`:

<!--en:280ca79a-->
Ambas estimaciones concuerdan. La pasada hacia adelante ocupa alrededor de un tercio del paso, por lo que repetirla debería conservar al menos tres cuartas partes del throughput. Debería conservarse un poco más porque el guardado selectivo no se aplica a los embeddings ni a la proyección de salida. Ahora envolvemos cada bloque en `Checkpointed`, comprobamos que los logits son iguales y medimos tanto el throughput (`kept=False`) como la memoria de activaciones.

<!--en:218b5197-->
`Checkpointed` llama a `torch.utils.checkpoint.checkpoint`.

<!--en:62cdf357-->
`Checkpointed` llama a `nnx.remat`.

<!--en:de8f8c35-->
El guardado selectivo reduce la memoria de activaciones en unos dos tercios y conserva una fracción del throughput mayor de lo que predecía el tiempo de la pasada hacia adelante aislada.

<!--en:e5cedc44-->
El throughput cae a $0.85\times$ su valor anterior, por encima de la cota de $0.77\times$. El desglose por tipo de kernel muestra que repetir los productos matriciales de los bloques añade $14\text{ ms}$, cerca de los $17\text{ ms}$ que requieren todos los productos de la pasada hacia adelante, incluida la proyección de salida. En cambio, volver a ejecutar los demás kernels añade solo $3\text{ ms}$ en lugar de $13\text{ ms}$. Inductor integra directamente las operaciones elemento a elemento que se recalculan en los kernels de la pasada hacia atrás que usan sus resultados. Así, repetirlas apenas genera tráfico de memoria adicional.

<!--en:89a12121-->
El throughput cae a $0.79\times$ su valor anterior, por encima de la cota de $0.76\times$, porque XLA también fusiona las operaciones elemento a elemento que se repiten con las de la pasada hacia atrás (ejercicio :exref:`ex_ft-remat`).

<!--en:42d40006-->
El guardado selectivo es esencial si el modelo o el tamaño del lote harían que el entrenamiento superara la memoria del dispositivo. Aquí disponemos de memoria de sobra, por lo que prescindimos de esta técnica en las configuraciones siguientes.

<!--en:51b150e0-->
## Paralelismo de datos

<!--en:2a9c3ff4-->
El paso más rápido con una sola GPU deja inactivas tres de las cuatro RTX 4090 del equipo. Antes de ejecutar el paso en varias GPU, estimamos el factor de aceleración con paralelismo de datos mediante el modelo de costo de la :numref:`subsec_mg-accounting`.

<!--en:88d16aaa-->
### Factor de aceleración previsto

<!--en:bde51d0f-->
En el paralelismo de datos (véase la :numref:`sec_multi_gpu`), cada una de las $k$ GPU mantiene una réplica del modelo y calcula los gradientes de su propio minilote. Las GPU suman los gradientes mediante operaciones allreduce sobre $S$ bytes repartidos en $c$ grupos de gradientes. Así se obtiene el tiempo por paso:

<!--en:aed69938-->
En nuestro equipo con PCIe, las GPU carecen de acceso directo entre pares. Las transferencias pasan por la memoria del anfitrión y el ancho de banda del bus es de unos $2.4\text{ GB/s}$ (véase la :numref:`sec_multi_gpu_concise`). Esto corresponde a $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$. Con escalado débil (tamaño del lote fijo por GPU), la latencia acumulada de los grupos, $c\,\alpha$, es inferior a un milisegundo. Frente a las decenas de milisegundos que dura el paso, esa latencia se puede despreciar. Así obtenemos una aproximación del tiempo por paso sin solapamiento:

<!--en:55ffa62c-->
lo que multiplica el throughput por $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$. Añadir una segunda GPU aumenta el throughput solo si $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$.

<!--en:1ec601a0-->
En nuestro GPT de 19 millones de parámetros, los gradientes en fp32 ocupan $S = 76\text{ MB}$. Los tiempos estimados de la operación allreduce son $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ con dos GPU y $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ con cuatro:

<!--en:213a189d-->
- *Paso compilado en fp32 con un lote de 64 ventanas por GPU* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$): la operación allreduce tarda más que el paso en una sola GPU. La :eqref:`eq_ft-dp` predice una *ralentización* con 2 GPU ($\sim 0.85\times$) y un factor de aceleración de solo $\sim 1.3\times$ con 4 GPU.

<!--en:6a721c0d-->
- *Paso compilado en bf16 con un lote de 512 ventanas por GPU* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$): el paso tarda mucho más que la operación allreduce. El factor de aceleración previsto es de $\sim 1.5\times$ con 2 GPU y de $2.6\text{--}2.7\times$ con 4 GPU.

<!--en:fce541e2-->
Los frameworks solapan la operación allreduce de cada grupo de gradientes con la pasada hacia atrás (véase la :numref:`fig_ddp_overlap`). Por eso, la :eqref:`eq_ft-dp` suele dar una cota inferior del factor de aceleración. La diferencia entre el factor medido y esa cota refleja el beneficio de ocultar parte de la comunicación durante la pasada hacia atrás. Sin embargo, la cota es orientativa. Los kernels de copia de NCCL y la pasada hacia atrás compiten por los recursos de la misma GPU (véase la :numref:`subsec_mgp-scaling`). Esa competencia puede reducir el beneficio del solapamiento.

<!--en:6d8d56d0-->
### Factor de aceleración medido

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)` mide el throughput de entrenamiento con $k$ GPU y, por separado, el tiempo que tarda una operación allreduce sobre un búfer de gradiente de $76\text{ MB}$ en esas mismas GPU.

<!--en:602ec740-->
`DistributedDataParallel` ejecuta un proceso por GPU mediante `d2l.torchrun` (véase la :numref:`sec_multi_gpu_concise`) y solapa las operaciones allreduce de los grupos de gradientes con la pasada hacia atrás. Se compila el paso de entrenamiento sin grafos CUDA porque la ejecución en el dispositivo dura lo suficiente para ocultar el tiempo de envío desde el anfitrión. También se mide el throughput con $k = 1$ en idénticas condiciones.

<!--en:e596b4bf-->
JAX controla las $k$ GPU desde un solo proceso (véase la :numref:`sec_multi_gpu_concise`). Replica el modelo, el optimizador y el corpus en toda la malla `Auto` y reparte cada minilote de $k \times \text{batch\_size}$ ventanas a lo largo del eje `'data'`. XLA inserta automáticamente la operación allreduce de los gradientes y la solapa con la pasada hacia atrás mediante el planificador que activamos en la primera celda para ocultar la latencia.

<!--en:be9d7406-->
Ejecutamos ahora `data_parallel` tanto para el paso corto en fp32 (`batch_size=64`) como para el paso largo en bf16 (`batch_size=512`) con $k \in \{1, 2, 4\}$ GPU. Comparamos la predicción sin solapamiento de la :eqref:`eq_ft-dp` con el factor de aceleración medido:

<!--en:63110679-->
La operación allreduce medida por separado tarda $31\text{ ms}$ con 2 GPU y $48\text{ ms}$ con 4 GPU. Ambos tiempos difieren en un milisegundo como máximo de la estimación a partir del ancho de banda del enlace. Se cumplen las dos predicciones de signo opuesto. Con lotes de 64 ventanas por GPU, el entrenamiento es más lento con 2 GPU que con 1 GPU, y con 4 GPU el factor de aceleración es inferior a $1.5\times$. Con lotes de 512 ventanas por GPU en bf16, las 4 GPU alcanzan aproximadamente $3\times$ el throughput de una sola GPU. Es la mayor aceleración obtenida con un solo cambio en esta sección. El solapamiento de la comunicación eleva el factor de aceleración medido por encima de la cota inferior sin solapamiento de la :eqref:`eq_ft-dp`. (En un equipo con NVLink y $900\text{ GB/s}$ por sentido, una operación allreduce de $76\text{ MB}$ tarda una fracción de milisegundo y el throughput crece de forma casi lineal con el número de GPU incluso con lotes de 64 ventanas por GPU).

<!--en:003645d0-->
## Resultados

<!--en:252c39a3-->
Comparamos ahora todas las optimizaciones en una sola GPU, comprobamos que el paso final sigue entrenando correctamente el modelo y desglosamos el tiempo que consume ese paso.

<!--en:2027c912-->
### Comparación de las optimizaciones acumuladas

<!--en:3e1a2793-->
La tabla siguiente presenta las configuraciones con una sola GPU en el orden en que se probaron. La columna `step` da el factor de aceleración respecto a la fila anterior y `total` da el factor acumulado respecto a la configuración de referencia. El guardado selectivo de activaciones aparece debajo de la línea como una variante que se probó y se descartó. La columna `TFLOP/s` convierte el throughput en una tasa de cálculo a razón de $6\text{ FLOPs}$ por parámetro y token. La columna `MFU` divide esa tasa por el máximo teórico de la RTX 4090 en bf16, de $165.2\text{ TFLOP/s}$. Este cociente expresa la *utilización del hardware según las operaciones de punto flotante del modelo* (en inglés, model FLOPs utilization, véase :citet:`chowdhery2022palm`). El ejercicio :exref:`ex_ft-mfu` incluye también las operaciones de punto flotante necesarias para calcular las puntuaciones de atención.

<!--en:45c016b6-->
En conjunto, las optimizaciones en una sola GPU duplican el throughput de entrenamiento. La tasa de cálculo alcanza aproximadamente el 50 % del máximo teórico de la RTX 4090 en bf16. Casi toda la mejora proviene de acelerar los productos matriciales con bf16 y de reducir el tráfico de memoria en torno a ellos mediante la fusión de kernels. Tal como predecían los perfiles, eliminar el costo adicional del envío desde el anfitrión y aumentar el tamaño del minilote mejoran el throughput unos pocos puntos porcentuales cada uno.

<!--en:2913e8a1-->
El factor de aceleración de cada optimización depende de su posición en la secuencia (ejercicio :exref:`ex_ft-order`) y del equilibrio entre los componentes del hardware. Con una GPU más rápida o un modelo más pequeño, la ejecución en el dispositivo dura menos y el ahorro al eliminar el tiempo de envío desde el anfitrión cobra mucho más peso.

<!--en:e4b7c04f-->
### Comprobación del entrenamiento

<!--en:9b5dbffe-->
Aumentar el throughput no sirve de nada si una optimización introduce un fallo en el entrenamiento que pasa inadvertido. Para comprobar que el entrenamiento sigue funcionando, inicializamos dos modelos de forma idéntica y los entrenamos con los mismos 200 minilotes de 512 ventanas ($\sim 13\text{M}$ tokens). En uno usamos el paso de referencia y en el otro, el paso final compilado en bf16. Aumentamos linealmente la tasa de aprendizaje durante los primeros 50 pasos (en inglés, learning-rate warm-up) para evitar picos de pérdida en etapas posteriores del entrenamiento con AdamW (véase la :numref:`sec_gpt`). Comprobamos que la diferencia entre los dos modelos no supera los $0.15\text{ nats/byte}$ ni en la pérdida media de los últimos 20 pasos ni en la pérdida de validación (`d2l.lm_perplexity`, véase la :numref:`sec_test_models`). También verificamos que ambos logran una pérdida de validación inferior a los $2.45\text{ nats/byte}$ del modelo de referencia de bigramas de la :numref:`sec_gpt`.

<!--en:f5256a3c-->
Comparamos la evolución de la pérdida de entrenamiento en los pasos 1, 50, 100 y 200, la pérdida media de los últimos 20 pasos (`late`) y el logaritmo de la perplejidad en validación (`validation`). Comprobamos que en ambas ejecuciones la pérdida de validación queda por debajo del umbral de $2.45\text{ nats/byte}$ del modelo de bigramas. También comprobamos que la diferencia entre ambas ejecuciones es de como máximo $0.15\text{ nats/byte}$ tanto en la media final como en validación:

<!--en:93c33b05-->
Las dos curvas parten de $\log 256 \approx 5.55$ y se mantienen muy próximas durante los 200 pasos. Las pérdidas de validación son casi idénticas y quedan muy por debajo del umbral del modelo de bigramas. Sin embargo, tras 200 pasos con lotes de 512 ($13\text{M}$ tokens), la pérdida es mayor que tras los 1000 pasos con decaimiento cosenoidal de la tasa de aprendizaje y lotes de 64 ($8\text{M}$ tokens) de la :numref:`sec_gpt`. El throughput de tokens por sí solo no determina cuánto se tarda en alcanzar una pérdida objetivo (ejercicio :exref:`ex_ft-target`).

<!--en:cc8329d4-->
### Desglose del tiempo del paso final

<!--en:0ea6bf23-->
Por último, `account` expresa los tiempos de los perfiles de referencia y final en milisegundos por cada $8{,}192$ tokens. Así comparamos el tiempo total transcurrido con el tiempo de cálculo ideal al rendimiento máximo, el tiempo real de los kernels de productos matriciales y el tiempo de los demás kernels.

<!--en:4eba1428-->
Por cada $8{,}192$ tokens, el paso final dedica unos $7\text{ ms}$ a los productos matriciales. Estos superan el 80 % de la tasa de cálculo máxima en bf16, que corresponde a un tiempo ideal de $5.7\text{ ms}$. Otros $5\text{ ms}$ corresponden a los kernels limitados por el ancho de banda que se ejecutan entre los productos. Este reparto es típico del modelo roofline. Las contracciones matriciales concentran más del 99 % de las operaciones de punto flotante y consumen alrededor del 60 % del tiempo :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`. Con un reparto de $7\text{ ms}$ y $5\text{ ms}$, ni acelerar solo la aritmética (por ejemplo, con fp8) ni eliminar solo el tráfico de memoria ajeno a los productos matriciales basta para reducir a la mitad el tiempo del paso. Lograr otra aceleración de $2\times$ requeriría ambas mejoras.

<!--en:30ac03ff-->
## Resumen

<!--en:95040ba4-->
El perfil de los kernels identifica el cuello de botella de un paso de entrenamiento y permite acotar la mejora de cada optimización antes de aplicarla. Reducir el tiempo de envío desde el anfitrión ahorra, como máximo, el tiempo de inactividad del dispositivo. La fusión de kernels ahorra, a lo sumo, el tiempo que el dispositivo dedica a operaciones distintas de los productos matriciales. Si un cambio de precisión duplica el throughput de los Tensor Core, el factor de aceleración está entre $1/(1 - f/2)$ y $2$ cuando los productos matriciales ocupan una fracción $f$ del tiempo del paso. Al eliminar un cuello de botella, cambia la proporción del tiempo que ocupan las operaciones restantes. Por eso comprobamos la equivalencia numérica tras cada optimización y medimos el efecto acumulado de los cambios. En una sola RTX 4090, el paso de entrenamiento del GPT de 19 millones de parámetros se ejecutó el doble de rápido y alcanzó una MFU de entre el 45 % y el 50 %. Casi toda la mejora se debió a los productos matriciales en bf16 y a la fusión de kernels. En el paso final, las contracciones matriciales se ejecutaron cerca del rendimiento máximo y ocuparon alrededor del 60 % del tiempo. Los kernels limitados por el ancho de banda ocuparon el 40 % restante. Por último, el modelo de costo del paralelismo de datos $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ predijo la ralentización con dos GPU para el paso corto en fp32 ($22\text{ ms}$ por paso frente a $31\text{ ms}$ para la operación allreduce por PCIe). También predijo un factor de aceleración de aproximadamente $3\times$ con cuatro GPU para el paso en bf16 con un tamaño del lote de 512 ($90\text{--}100\text{ ms}$ por paso frente a $48\text{ ms}$ para la operación allreduce).

<!--en:2294243a-->
## Ejercicios

<!--en:94c0ab12-->
1. [code] **Utilización del hardware según las operaciones de punto flotante del modelo.** El GPT de la :numref:`subsec_ft-subject` tiene $L = 6$ bloques de anchura $d = 512$ y una longitud del contexto de $T = 128$. Salvo por el redondeo de SwiGLU, los productos matriciales de cada bloque emplean $12d^2$ pesos. El entrenamiento requiere unas $6\text{ FLOPs}$ por peso y por token.
    1. Tanto el producto $\mathbf{Q}\mathbf{K}^\top$ que calcula las puntuaciones de atención como la agregación de valores son productos matriciales sin pesos. Cuente cuántas operaciones de punto flotante requieren ambos productos durante el entrenamiento por token y por bloque. Suponga que la pasada hacia atrás requiere el doble de operaciones que la pasada hacia adelante e incluya los elementos enmascarados. Demuestre que el cociente entre ese recuento y el de las operaciones que emplean pesos es $T/(6d)$. Evalúe el cociente para $T = 128$ y $T = 1{,}024$.
    1. Vuelva a calcular las columnas `TFLOP/s` y `MFU` de la tabla de optimizaciones acumuladas e incluya las operaciones de punto flotante de la atención. Calcule también qué fracción del rendimiento máximo de su formato nativo alcanza cada configuración ($165\text{ TFLOP/s}$ en bf16 y $83\text{ TFLOP/s}$ en tf32).
    1. Nombre dos configuraciones o kernels de la :numref:`subsec_ft-rungs` en los que el número teórico de operaciones de punto flotante del modelo difiera del número de operaciones que ejecuta el hardware. Indique qué número es mayor en cada caso.
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **Costo fijo de un paso.** Para un tamaño del lote de $B$ ventanas, modele el tiempo de un paso en bf16 mediante $t(B) = a + bB$, con un costo fijo $a$ por paso y un costo $b$ por ventana.
    1. Mida el tiempo por paso para $B = 32, 64, 128, 256, 512$, ajuste $a$ y $b$ por mínimos cuadrados e indique qué fracción del tiempo del paso con $B = 64$ corresponde a $a$.
    1. En el texto estimamos que las actualizaciones de AdamW y las conversiones de los pesos entre fp32 y bf16 requieren $\sim 0.75\text{ ms/step}$. ¿Qué fracción de $a$ explica ese tiempo? Identifique otras operaciones cuyo costo sea independiente de $B$ y compruebe su costo con un perfil para $B = 32$.
    1. Use el ajuste lineal para predecir el throughput con $B = 1{,}024$ y $B = 2{,}048$. Compruebe cuáles de esas configuraciones caben en los $24\text{ GiB}$ de memoria de la GPU y mida el throughput de las que quepan.
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **Costo del recálculo.** En la :numref:`subsec_ft-rungs`, el throughput con guardado selectivo de activaciones superó las dos estimaciones. Una se basaba en el recuento de operaciones de punto flotante y la otra, en el tiempo de la pasada hacia adelante medida por separado.
    1. Use `d2l.kernel_times` para obtener el perfil de la pasada hacia adelante por separado y el del paso con guardado selectivo de activaciones. Compare los kernels que añade el guardado selectivo con los de la pasada hacia adelante. ¿Cuáles reaparecen sin cambios y cuáles se integran en kernels de la pasada hacia atrás?
    1. Mida el tiempo de la pasada hacia adelante solo para los seis bloques (excluya los embeddings y la capa de salida) y vuelva a calcular la cota inferior del throughput.
    1. Aplique el guardado selectivo de activaciones solo en bloques alternos. Antes de ejecutar esta variante, prediga el throughput y el consumo de memoria a partir de las mediciones anteriores. Luego mida ambas magnitudes y compárelas con sus predicciones.
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **Comprobación de la causalidad.** Suponga que un kernel de atención defectuoso ignora la máscara causal sin emitir ningún aviso.
    1. Explique por qué ni la pérdida de entrenamiento ni la pérdida en las ventanas de validación ni el umbral de $2.45\text{ nats/byte}$ del modelo de bigramas de la :numref:`subsec_ft-waterfall` revelarían el defecto si tanto el modelo de referencia como el modelo que se entrena usaran el kernel defectuoso.
    1. Escriba una prueba que modifique el último token de entrada de cada secuencia de un minilote y compruebe que los logits de todas las posiciones anteriores se mantienen iguales dentro de la tolerancia numérica. Ejecute la prueba con `learner` y con una copia cuyo mecanismo de atención omita la máscara causal.

<!--en:e4357aea-->
1. **Throughput frente al tiempo para alcanzar una pérdida objetivo.** El modelo de la :numref:`sec_batch_size` estima que, con un tamaño del lote de $b$, hacen falta $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ ejemplos de entrenamiento para alcanzar una pérdida objetivo. Aquí, $b_{\textrm{noise}}$ es la escala del ruido del gradiente.
    1. Sea $\rho > 1$ el cociente entre el throughput con lotes de 512 y el throughput con lotes de 64. Demuestre que el tiempo transcurrido hasta alcanzar la pérdida objetivo es menor con lotes de 512 si y solo si
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       y evalúe este umbral para $\rho = 1.2$, $\rho = 1.7$ y el valor de $\rho$ medido en la :numref:`subsec_ft-waterfall`.
    1. Clasifique cada cambio de la :numref:`subsec_ft-rungs`, el paralelismo de datos con escalado débil y el cambio a Muon (:numref:`sec_muon`) según modifiquen $E(b)$, el throughput de tokens o ambas magnitudes.
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **Anchura de 256.** Con `num_hiddens=256`, `d2l.GPT` tiene la misma arquitectura que el modelo que entrenamos en la :numref:`sec_gpt`.
    1. La proyección de salida multiplica una matriz de $8{,}192 \times 256$ por la matriz de pesos $\mathbf{W}_o$ de $256 \times 256$. Calcule la intensidad aritmética del producto con operandos de 4 bytes en tf32 y de 2 bytes en bf16. Sitúe ambos casos en el modelo roofline de la RTX 4090 (:numref:`fig_roofline`) y prediga el factor de aceleración del producto al usar bf16.
    1. Ejecute la configuración de referencia y las dos primeras optimizaciones de la :numref:`subsec_ft-rungs` con `num_hiddens=256`. Obtenga sus perfiles con `profile` y desglóselos con `account`. Compare el factor de aceleración medido para los productos matriciales con su predicción a partir del modelo roofline.
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **Orden de los cambios.** Cada factor de aceleración de la tabla de optimizaciones acumuladas depende de las optimizaciones aplicadas en las etapas anteriores.
    1. A partir del perfil de referencia y de la cota de la :numref:`subsec_ft-precision`, prediga el factor de aceleración que se obtendría al aplicar bf16 directamente a la configuración de referencia sin compilar.
    1. Mida ese factor de aceleración y compárelo con su predicción y con el de la fila `+ bf16` de la tabla de optimizaciones acumuladas. A continuación, aplique la compilación (segunda fila de la tabla) a la configuración que ya usa bf16. Explique con los perfiles de los kernels cómo cambiaron ambos factores de aceleración.
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[Discusiones](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
Estudio de caso: optimización paso a paso de un Transformer<br>**cotas de Amdahl a partir de perfiles · fusión y grafos CUDA · bf16 y FlashAttention · elección del tamaño del lote · escalado con varias GPU · MFU**

<!--en:4942df79-->
::: {.slide title="Un paso de GPT: 6 ms de cálculo y 25 ms de tiempo transcurrido"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:d8e61ac9-->
- **Tiempo mínimo que permite el hardware ($5.7\text{ ms}$):** Un paso del GPT de 6 bloques y anchura 512 ($N = 19\text{M}$, $n = 8{,}192$ tokens) requiere $6Nn \approx 0.93\text{ TFLOP}$. A esa cantidad de operaciones le corresponden solo $5.7\text{ ms}$ a $165.2\text{ TFLOP/s}$ (`bf16`).

<!--en:5f6a1f28-->
- **Tiempo de referencia medido en `fp32` ($\sim 25\text{ ms}$):** El paso tarda $> 4\times$ el tiempo mínimo de cómputo en `bf16` (MFU del $\sim 23\%$).

<!--en:f5812e3c-->
- **Desglose de la diferencia de $19\text{ ms}$:** Unos $6\text{ ms}$ se deben a la diferencia de velocidad de los Tensor Core entre `tf32` y `bf16`. Los $\sim 13\text{ ms}$ restantes corresponden a kernels sin fusionar limitados por el ancho de banda y a esperas en el envío de operaciones desde el anfitrión.

<!--en:83e754d7-->
::: {.slide title="Anchura 512: intensidad de los productos matriciales por encima del punto de transición I*"}

<!--en:b5d4a230-->
[Posición en el modelo roofline]{.kicker}

<!--en:dc7dce8d-->
- **Por encima del punto de transición:** Con $d = 512$ y $n = 8{,}192$ tokens, las proyecciones de los bloques alcanzan $I = 125\text{--}185\text{ FLOP/B}$ en `tf32` ($> I^* = 82$) y $250\text{--}370\text{ FLOP/B}$ en `bf16` ($> I^* = 164$).

<!--en:9f2dd1c3-->
- **Por qué importa la anchura 512:** Todas las operaciones GEMM están en el techo de cómputo. Duplicar la capacidad de cálculo $P$ de los Tensor Core al pasar de `tf32` a `bf16` reduce a la mitad el tiempo de las GEMM.

<!--en:7326e33b-->
::: {.slide title="Configuración experimental y protocolo de medición de extremo a extremo"}

<!--en:8bf89114-->
[Criterios del benchmark]{.kicker}

<!--en:f8177a47-->
Para evaluar cada optimización en las mismas condiciones, el benchmark mantiene fijos el modelo, la canalización de datos y el protocolo de medición del tiempo en todas las etapas:

<!--en:9e4b131a-->
- **Sin ruido por transferencias desde el anfitrión:** El corpus completo de WikiText-103 ($270\text{ MB}$) se guarda como bytes en la DRAM de la GPU. En cada paso se extraen al azar ventanas de $128$ bytes directamente en el dispositivo.

<!--en:8680a8c1-->
- **Estado de entrenamiento compacto:** A $16\text{ B/param}$, el estado de entrenamiento con AdamW para los $19\text{M}$ parámetros ocupa solo $0.3\text{ GiB}$. Se puede prescindir de la acumulación de gradientes y de la partición del estado de entrenamiento con FSDP.

<!--en:d5793cd5-->
- **Medición sincronizada en varias ventanas (`tokens_per_second`):** Tras $20$ pasos de calentamiento, se cronometran $3$ ventanas de $50$ pasos cada una entre barreras de sincronización del dispositivo. Se indica la mediana de $\text{tokens/s}$, la aceleración respecto a la etapa anterior y la dispersión relativa entre ventanas ($\textrm{range}/\textrm{median}$).

<!--en:685a067c-->
- **Comprobación antes de medir los tiempos:** En cada etapa se verifica la concordancia numérica de los logits o de las actualizaciones de los pesos con `allclose` antes de ejecutar el benchmark.

<!--en:146c8788-->
::: {.slide title="Cota de la siguiente aceleración a partir del perfil anterior"}

<!--en:82dd7802-->
[Método de predicción]{.kicker}

<!--en:bbba3651-->
- **Cotas para el envío de operaciones desde el anfitrión y para la fusión:** Eliminar las esperas entre lanzamientos da una aceleración máxima de $t_{\textrm{step}}/t_{\textrm{busy}}$. Para la fusión de kernels ajenos a los productos matriciales ($t_{\textrm{other}}$), la aceleración máxima es $t_{\textrm{step}}/t_{\textrm{products}}$.

<!--en:81b2f320-->
- **Precisión (`tf32` $\to$ `bf16`):** Si los productos matriciales GEMM ocupan una fracción $f$ del tiempo del paso, duplicar su velocidad da una aceleración $\ge \frac{1}{1 - f/2}$ (hasta $2.0\times$ si el tráfico de activaciones también se reduce a la mitad).

<!--en:28ab3e72-->
- **Tamaño del lote y recálculo:** Al aumentar el tamaño del lote ($B \to 8B$), solo se amortiza el tráfico fijo de $40\text{ B/param}$ (aceleración $\le 1.05\times$). El recálculo cuesta $+2N\text{ FLOPs/tok}$ (throughput relativo $\ge 0.75\times$).

<!--en:fc6fa6e9-->
::: {.slide title="Etapa 0 (referencia): perfil del paso en fp32 con ejecución inmediata" only="pytorch"}

<!--en:0605a104-->
[Perfil de referencia]{.kicker}

<!--en:dda1a5a5-->
El perfil del paso de referencia con ejecución inmediata en `float32` (productos matriciales en `tf32` y AdamW fusionado), con un tamaño del lote de $64$ ($8{,}192$ tokens por paso), muestra cómo se distribuyen los $\sim 25\text{ ms}$:

<!--en:7fb32258-->
- **Diagnóstico:** La GPU trabaja durante casi el $100\%$ del paso de $25\text{ ms}$. El trabajo del dispositivo limita el rendimiento. Los productos matriciales ocupan el $\sim 64\%$ ($15.6\text{ ms}$) del tiempo de actividad del dispositivo. Los kernels breves de operaciones elemento a elemento y de normalización, limitados por el ancho de banda, ocupan el $\sim 36\%$ restante ($8.8\text{ ms}$).

<!--en:a4a97a53-->
- **Cota de Amdahl para la compilación:** Aunque la fusión y los grafos CUDA eliminaran *por completo* los kernels ajenos a los productos matriciales y las esperas entre lanzamientos, el paso solo podría acortarse de $25\text{ ms} \to 15.6\text{ ms}$ (**aceleración $\le 1.6\times$**).

<!--en:a3489b5a-->
::: {.slide title="Etapa 0 (referencia): perfil del paso en fp32 con compilación JIT" only="jax"}

<!--en:0605a104-2-->
[Perfil de referencia]{.kicker}

<!--en:91fc2468-->
En JAX, el paso de referencia `train_step` ya se compila con `nnx.jit`, por lo que XLA ya ha fusionado las cadenas de operaciones elemento a elemento:

<!--en:7e984dcb-->
- **Diagnóstico:** La GPU trabaja durante el $98\%$ del paso de $\sim 24\text{ ms}$. Los productos matriciales ocupan el $\sim 65\%$ del tiempo de actividad del dispositivo. Los kernels fusionados de XLA, junto con la atención sin fusionar de XLA, ocupan el $\sim 35\%$ restante.

<!--en:53786ec2-->
- **Cota de Amdahl al eliminar el costo adicional de envío desde el anfitrión:** El dispositivo solo espera al anfitrión durante el $2\%$ del paso. Reducir el trabajo que Python dedica al envío de operaciones aporta **como máximo un $2\%$** de mejora en esta etapa. Eliminar ese costo evita un cuello de botella en etapas posteriores, cuando se acorta la ejecución en el dispositivo.

<!--en:bab59cb4-->
::: {.slide title="Etapa 1: fusión con Inductor y reejecución de grafos CUDA" only="pytorch"}

<!--en:30e3014a-->
[Compilador y reejecución]{.kicker}

<!--en:c5f8198c-->
El modelo se compila con `torch.compile(model, dynamic=False, mode='reduce-overhead')` para combinar la fusión de operaciones de Inductor con la reejecución de grafos CUDA con formas estáticas:

<!--en:b54fa128-->
- **Resultado (aceleración de $1.16\times$):** La diferencia relativa entre los logits es de $1.5 \times 10^{-5}$. La fusión ahorra $2.2\text{ ms}$ en los kernels ajenos a los productos matriciales (tiempo total en el dispositivo: $24.5 \to 22.3\text{ ms}$). Los grafos CUDA eliminan $\sim 1\text{ ms}$ de espera entre lanzamientos de kernels.

<!--en:10160fb3-->
::: {.slide title="Etapa 1: eliminación del recorrido de PyTree con jit_partial" only="jax"}

<!--en:3110f490-->
[Reducción del costo de envío desde el anfitrión]{.kicker}

<!--en:6cffac25-->
Al cronometrar una llamada que no hace nada con `nnx.jit`, se observa que recorrer el grafo de referencias entre los objetos de Python `nnx.Module` y `nnx.Optimizer` consume casi **$9\text{ ms}$ de CPU por paso**. Este costo queda oculto solo porque el paso en la GPU tarda $24\text{ ms}$:

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)`:** Vincula una sola vez el estado del modelo y del optimizador en modo de árbol. En cada paso solo se pasa el minilote `(X, Y)` y el tiempo de envío desde el anfitrión baja de $\sim 9\text{ ms}$ a $0.23\text{ ms}$. El throughput aumenta un $\sim 1\%$ en esta etapa y se elimina para las etapas posteriores el mínimo de $9\text{ ms}$ por paso que imponía el anfitrión.

<!--en:356278b0-->
::: {.slide title="Perfil tras la etapa 1: dos tercios del tiempo en productos matriciales"}

<!--en:9dbfbf5d-->
[Segundo perfil]{.kicker}

<!--en:9360717d-->
El perfil tras la etapa 1 muestra que la GPU está ocupada durante el $99\text{--}100\%$ del paso y que los productos matriciales consumen una fracción $f \approx 65\text{--}71\%$ del tiempo del dispositivo:

<!--en:cc2e20e9-->
- **Predicción para la etapa 2 (precisión mixta con `bfloat16`):** Al pasar de `tf32` ($82.6\text{ TFLOP/s}$) a `bfloat16` ($165.2\text{ TFLOP/s}$) en las operaciones GEMM de los Tensor Core, el tiempo de los productos matriciales se reduce a la mitad.

<!--en:6ef42472-->
- **Cotas teóricas:** Si *solo* los productos matriciales ($f \approx 0.68$) duplican su velocidad, el factor de aceleración es $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$. Si los demás kernels también reducen a la mitad su tráfico de memoria al transferir activaciones de 2 bytes, la aceleración se acerca a **$2.0\times$**.

<!--en:150996e3-->
::: {.slide title="Etapa 2: paso 1.75× más rápido con precisión mixta en bf16" only="pytorch"}

<!--en:cdef7d8b-->
[Precisión reducida]{.kicker}

<!--en:33aebc4e-->
Al activar `torch.autocast('cuda', torch.bfloat16)`, las capas lineales y el kernel fusionado de FlashAttention (`F.scaled_dot_product_attention`) se ejecutan en `bfloat16`. Los pesos principales, las normalizaciones, el flujo residual y la pérdida se mantienen en `float32`:

<!--en:191eb09d-->
- **Por qué la aceleración de $1.74\times$ queda holgadamente dentro de $[1.55\times, 2.0\times]$:** La diferencia entre los logits no supera el $0.2\%$ y cumple el criterio de $< 1\%$. La aceleración supera la cota de $1.55\times$ prevista al acelerar solo los productos matriciales. Las operaciones GEMM en `bfloat16` aprovechan mejor los Tensor Core que en `tf32` y los kernels intermedios fusionados transfieren tensores `bfloat16` de 2 bytes por elemento en lugar de tensores `float32` de 4 bytes por elemento.

<!--en:ef455a2d-->
::: {.slide title="Por qué bf16 superó la cota de Amdahl prevista al acelerar solo los productos matriciales" only="pytorch"}

<!--en:1b42d278-->
[Precisión y ancho de banda]{.kicker}

<!--en:b257f906-->
El desglose de la aceleración de $1.75\times$ obtenida con `torch.autocast('cuda', torch.bfloat16)` muestra cómo la precisión reducida acelera a la vez las operaciones de ambos regímenes del modelo roofline:

<!--en:f8ce5e5f-->
- **Kernels limitados por cómputo (GEMM y FlashAttention):** El throughput máximo de los Tensor Core se duplica ($82.6 \to 165.2\text{ TFLOP/s}$). Los operandos de 16 bits ocupan menos espacio y reducen tanto la presión sobre el banco de registros como los conflictos entre accesos a un mismo banco de memoria compartida.

<!--en:98cdb17f-->
- **Kernels limitados por el ancho de banda (SwiGLU, embeddings posicionales rotatorios y vistas):** Al reducir a la mitad el tamaño de cada elemento de las activaciones ($4\text{ B} \to 2\text{ B}$), también se reduce a la mitad el tráfico de lectura y escritura en DRAM de cada tensor intermedio entre proyecciones lineales.

<!--en:31c9f879-->
- **Qué se mantiene en `float32` (y por qué la aceleración no llega a $2.0\times$):** Para preservar la estabilidad numérica, se mantienen en 32 bits los pesos principales, los gradientes, los momentos de AdamW ($28\text{ B/param}$), las reducciones de RMSNorm, las sumas del flujo residual y los logaritmos de las probabilidades que intervienen en la entropía cruzada.

<!--en:b5d11595-->
::: {.slide title="Etapa 2a: paso 1.45× más rápido con productos matriciales en bf16 y precisión mixta" only="jax"}

<!--en:cdef7d8b-2-->
[Precisión reducida]{.kicker}

<!--en:d3d90e17-->
Al aplicar `d2l.to_bf16`, se establece `dtype=jnp.bfloat16` en todas las proyecciones lineales. Los parámetros principales, las normalizaciones, los embeddings y el flujo residual se mantienen en `float32`:

<!--en:cac5dbca-->
- **Por qué `bf16` por sí solo aceleró el paso completo $1.45\times$ (cerca del factor de $1.48\times$ previsto al acelerar solo los productos matriciales):** Por defecto, `jax.nn.dot_product_attention` usa una implementación de XLA que materializa en DRAM la matriz de atención completa de $T \times T$.

<!--en:0815153d-->
::: {.slide title="Etapa 2b: aceleración adicional de 1.35× con FlashAttention fusionado de cuDNN" only="jax"}

<!--en:a672c839-->
[Atención en el chip]{.kicker}

<!--en:6cf45914-->
Ahora que Q, K y V están en `bfloat16` de 16 bits, se puede configurar `jax.nn.dot_product_attention` para usar el kernel fusionado de FlashAttention de cuDNN (`implementation='cudnn'`). El kernel calcula la atención por bloques en la SRAM del chip sin escribir en DRAM la matriz de puntuaciones de $T \times T$:

<!--en:d7abde49-->
- **Mejora conjunta con `bf16` y FlashAttention ($\approx 1.96\times$):** Eliminar las transferencias de la matriz de atención fuera del chip acelera el paso por un factor adicional de **$1.35\times$**. La aceleración acumulada con la precisión reducida y la atención fusionada alcanza así casi $2\times$.

<!--en:25a9ab6c-->
::: {.slide title="Etapa 3: aumento del minilote a 512 ventanas"}

<!--en:05d74ae3-->
[Amortización del trabajo fijo]{.kicker}

<!--en:baa2b45f-->
La GPU ya está ocupada el $100\%$ del tiempo. Al aumentar el tamaño del lote por un factor de $8\times$ ($64 \to 512$ ventanas, $65{,}536$ tokens por paso), solo se amortiza el trabajo del dispositivo que depende del número de parámetros $N = 19\text{M}$ y es independiente del número de tokens $n$:

<!--en:b31a5396-->
- **Tráfico de memoria fijo por paso ($40\text{ B/param} = 0.76\text{ GB}$):** Las lecturas y escrituras de AdamW fusionado suman $28\text{ B/param}$ (peso, gradiente y dos momentos en `fp32`). En precisión mixta, convertir los pesos y los gradientes entre `fp32` y `bf16` añade $12\text{ B/param}$. En total, este tráfico requiere $\sim 0.75\text{ ms}$ a $1\text{ TB/s}$ ($\sim 6\%$ de los $12.5\text{ ms}$ que dura un paso con un lote de 64 ventanas).

<!--en:9f9bf690-->
- **Predicción (mejora de $\le 5\%$):** Amortizar $7/8$ de los $0.75\text{ ms}$ supone una pequeña mejora porcentual del throughput. El paso se alarga hasta $\sim 95\text{ ms}$, lo que permite escalar a varias GPU con la operación allreduce.

<!--en:9c4a6f4d-->
::: {.slide title="Perfil con lotes de 512: 60% del tiempo del paso en productos matriciales y 40% en tráfico de memoria"}

<!--en:8f9e500b-->
[Tercer perfil]{.kicker}

<!--en:d35547f2-->
Con un tamaño del lote de $512$, la memoria de activaciones ocupa $\sim 8\text{ GiB}$ y quedan libres dos tercios de los $24\text{ GiB}$ de la GPU. El perfil muestra cómo se reparte el tiempo del paso en la configuración final con una sola GPU:

<!--en:13bde0bc-->
- **Distribución del tiempo:** La GPU está ocupada el $100\%$ de los $\sim 91\text{--}100\text{ ms}$ que dura el paso. Los productos matriciales y la atención fusionada consumen el **$\sim 57\text{--}60\%$** del tiempo. Los kernels fusionados limitados por el ancho de banda de memoria (RMSNorm, SwiGLU, RoPE y conversiones entre `fp32` y `bf16`) consumen el **$\sim 40\%$** restante.

<!--en:eb46cc5a-->
::: {.slide title="Prueba de una variante: predicción del costo del guardado selectivo de activaciones"}

<!--en:af7c9de0-->
[Predicción con guardado selectivo de activaciones]{.kicker}

<!--en:747a1da8-->
Aunque un lote de $512$ cabe de sobra en $24\text{ GiB}$, ¿qué ocurre si se activa el guardado selectivo de activaciones por bloque (variante `kept=False`)? Hay dos formas de acotar la fracción del throughput que se conserva:

<!--en:bb2f7699-->
1. **Por el recuento de operaciones de punto flotante:** Repetir la pasada hacia adelante de cada bloque durante la retropropagación aumenta el trabajo aritmético de los bloques ($6N \to 8N\text{ FLOPs/token}$). El throughput previsto es $6/8 = \mathbf{0.75\times}$ el original.

<!--en:1ec3079a-->
2. **Por la duración de la pasada hacia adelante por separado ($t_{\textrm{fwd}}$):** Al medir esa pasada de forma aislada, se predice un throughput de $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ el original.

<!--en:5ddd43a2-->
::: {.slide title="Medición del guardado selectivo de activaciones: el recálculo fusionado supera la cota inferior de throughput"}

<!--en:4e066523-->
[Medición con guardado selectivo de activaciones]{.kicker}

<!--en:a8256335-->
Al envolver los 6 bloques Transformer en `Checkpointed`, la memoria de activaciones se reduce en dos tercios ($7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$). El throughput queda en **$0.79\text{--}0.85\times$** su valor original y supera ambas cotas inferiores, la de $0.75\times$ según el recuento de operaciones y la de $0.77\times$ según la duración de la pasada hacia adelante:

<!--en:8560b614-->
- **Por qué el recálculo cuesta menos que una pasada hacia adelante por separado:** Los productos matriciales de los bloques deben repetirse por completo ($+14\text{ ms}$). El compilador fusiona los kernels de las operaciones elemento a elemento que se recalculan (SwiGLU, RoPE y normalizaciones) directamente con los kernels de la pasada hacia atrás que usan sus resultados. Así se ahorra la mayor parte de los $13\text{ ms}$ que el tráfico de datos con la DRAM requiere al ejecutar esas operaciones por separado.

<!--en:9f9d86d2-->
::: {.slide title="Mejora acumulada por etapas en una GPU: aceleración de ~2× y MFU del 45-50 %"}

<!--en:432b13ec-->
[Resultados con una sola GPU]{.kicker}

<!--en:9b18928c-->
Para comparar todas las etapas en una sola GPU, el throughput de tokens se expresa en `TFLOP/s` a razón de $6N\text{ FLOPs/token}$. A partir de esa tasa se calcula la **utilización del hardware según las operaciones de punto flotante del modelo** ($\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$):

<!--en:3188afaf-->
- **Conclusión:** En conjunto, las optimizaciones en una sola GPU **duplican el throughput ($\sim 2.0\text{--}2.1\times$)** y alcanzan una **MFU del $\sim 45\text{--}50\%$** en la RTX 4090. Casi toda la mejora se debe al cálculo en `bfloat16` con Tensor Core, a la fusión de operaciones y a la atención fusionada.

<!--en:cc46e389-->
::: {.slide title="Predicción del escalado a varias GPU con los tiempos del paso y del enlace"}

<!--en:d023c261-->
[Modelo de costo del paralelismo de datos]{.kicker}

<!--en:fd3e0741-->
- **Costo fijo de la operación allreduce de $76\text{ MB}$:** Con transferencias PCIe a través de la memoria del anfitrión ($\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$), sincronizar $19\text{M}$ gradientes en `fp32` tarda $31\text{ ms}$ ($k=2$) y $47\text{ ms}$ ($k=4$).

<!--en:06b282ed-->
- **Dos predicciones opuestas:** Con lotes de $64$ por GPU ($t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$), el entrenamiento con $k=2$ **se ralentiza** ($\sim 0.85\times$). Con lotes de $512$ por GPU ($t_{\textrm{step}}(1) \approx 95\text{ ms}$) y $k=4$, se alcanza una aceleración de **$\approx 2.6\text{--}2.7\times$**.

<!--en:13e31eb0-->
::: {.slide title="Escalado medido: menor throughput con 2 GPU y lotes de 64, 3× con 4 GPU y lotes de 512"}

<!--en:f5d70ecf-->
[Mediciones con varias GPU]{.kicker}

<!--en:de0b14f3-->
Se prueban ambas predicciones con paralelismo de datos en producción y $k = 1, 2, 4$ GPU:

<!--en:c787a631-->
**Se cumplen ambas predicciones:** La operación allreduce de $76\text{ MB}$ tarda por sí sola $31\text{ ms}$ ($k=2$) y $48\text{ ms}$ ($k=4$). Con lotes de $64$ por GPU, añadir una segunda GPU ralentiza el entrenamiento ($\sim 0.85\text{--}0.95\times$). Con lotes de $512$ por GPU en `bfloat16`, las $4$ GPU alcanzan **$\sim 2.9\text{--}3.2\times$ el throughput de una sola GPU** ($\sim 1.9\text{--}2.3\text{M tokens/s}$, es decir, **$6\text{--}7\times$ el throughput de la configuración de referencia con una GPU**). La aceleración supera la cota inferior prevista sin solapamiento porque la comunicación de los grupos de gradientes se solapa con la pasada hacia atrás.

<!--en:31f4b0f0-->
::: {.slide title="Comprobación del entrenamiento de extremo a extremo: convergencia comparable a la de referencia"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:b3724792-->
El paso acelerado $2\times$ en una sola GPU debe preservar la convergencia que se obtiene con la configuración de referencia en `float32`. Se entrenan dos modelos con la misma inicialización, uno con `baseline` y otro con `final` (`+ batch 512` en `bf16`). Ambos usan exactamente los mismos $200$ minilotes de $512$ ventanas ($\sim 13\text{M}$ tokens) y la tasa de aprendizaje aumenta linealmente durante los primeros 50 pasos:

<!--en:cc303f68-->
- **Comprobación superada:** Ambas curvas parten de $\ln 256 \approx 5.55$ y la diferencia entre ellas no supera $0.05\text{ nats/byte}$ en ninguno de los $200$ pasos. Las pérdidas de validación son muy parecidas ($1.5\text{--}1.6$, muy por debajo del umbral de $2.45$ del modelo de bigramas).

<!--en:f8e15f48-->
::: {.slide title="Throughput frente al tiempo para alcanzar una pérdida objetivo"}

<!--en:0724e344-->
[Límites de la optimización]{.kicker}

<!--en:1b2049e1-->
- **Tamaño crítico del lote ($b_{\textrm{noise}}$):** Con un tamaño del lote de $b$, se necesita un total de $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ tokens de entrenamiento para alcanzar una pérdida de validación objetivo.

<!--en:5c9e839a-->
- **Beneficios decrecientes al superar $b_{\textrm{noise}}$:** Cuando $b \gg b_{\textrm{noise}}$, las estimaciones del gradiente tienen menos ruido, pero el ajuste de los parámetros progresa casi lo mismo por paso que con lotes más pequeños. Por eso se necesitan más tokens en total.

<!--en:439dbb09-->
- **Regla para optimizar el sistema:** Las aceleraciones que conservan el tamaño del lote (`compile`, `bf16`, FlashAttention y paralelismo de datos con escalado fuerte) siempre reducen el tiempo necesario para alcanzar la pérdida objetivo. Los cambios que aumentan el tamaño del lote solo ayudan mientras $b \lesssim b_{\textrm{noise}}$.

<!--en:996ef7e6-->
::: {.slide title="Desglose del tiempo del paso final en milisegundos"}

<!--en:3f4b8d66-->
[Desglose final]{.kicker}

<!--en:3d782c87-->
Los perfiles de los kernels se expresan en milisegundos por cada $8{,}192$ tokens. Así se desglosan los tiempos del paso de referencia y del paso final y se comparan con los tiempos ideales al rendimiento máximo de los Tensor Core ($5.7\text{ ms}$ en `bf16`, $11.3\text{ ms}$ en `tf32`):

<!--en:b86ac196-->
- **Por qué el paso final alcanza una MFU del $\sim 45\text{--}50\%$ ($11.4\text{--}12.5\text{ ms}$ frente al tiempo ideal de $5.7\text{ ms}$):**
  - **Productos matriciales ($\sim 7\text{ ms}$):** Alcanzan **$> 80\%$ del rendimiento máximo del hardware (tiempo ideal de $5.7\text{ ms}$)** y realizan $> 99\%$ de las operaciones aritméticas.
  - **Kernels limitados por el ancho de banda ($\sim 5\text{ ms}$):** Las normalizaciones, SwiGLU, RoPE, las conversiones de tipo y AdamW realizan $< 1\%$ de las operaciones de punto flotante, pero dedican **$\sim 40\%$ del tiempo del paso** a transferir datos hacia y desde la DRAM.

<!--en:a2c01b60-->
::: {.slide title="Repaso de conceptos: cotas de Amdahl, escalado y próximos pasos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:fca6ba74-->
Usar el desglose del paso final ($7\text{ ms}$ en productos matriciales cerca del rendimiento máximo en `bf16` + $5\text{ ms}$ en los demás kernels, limitados por el ancho de banda, $= 12\text{ ms}$ por cada $8{,}192$ tokens) para responder tres preguntas:

<!--en:79c0bc38-->
1. Supóngase que los productos matriciales pasan de `bfloat16` ($165\text{ TFLOP/s}$) a `fp8` ($330\text{ TFLOP/s}$). Su tiempo se reduce a la mitad ($7\text{ ms} \to 3.5\text{ ms}$) y los demás kernels siguen tardando $5\text{ ms}$. ¿Cuál es el factor de aceleración del paso?

<!--en:1e38a92b-->
2. Supóngase ahora que unos kernels grandes escritos a mano fusionan las operaciones y eliminan *por completo* los $5\text{ ms}$ que consume el tráfico de memoria ajeno a los productos matriciales. Los productos matriciales en `bfloat16` siguen tardando $7\text{ ms}$. ¿Cuál es el factor de aceleración del paso?

<!--en:3beb5653-->
3. ¿Qué haría falta para lograr una **aceleración adicional de $2\times$ con una sola GPU** ($12\text{ ms} \to 6\text{ ms}$)?

<!--en:557b98b6-->
**Respuestas:**

<!--en:8315a2cc-->
1. **Solo productos matriciales en `fp8`:** El tiempo del paso disminuye ($12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$). El factor de aceleración es **$12 / 8.5 \approx 1.41\times$**, muy inferior a $2\times$.

<!--en:2c0988c6-->
2. **Solo se eliminan todos los kernels ajenos a los productos matriciales:** El tiempo del paso disminuye ($12\text{ ms} \to 7.0\text{ ms}$). El factor de aceleración es **$12 / 7.0 \approx 1.71\times$**, también inferior a $2\times$.

<!--en:ef94fe5f-->
3. **Se necesitan ambas mejoras a la vez:** Del tiempo total del paso, $12\text{ ms}$, el $58\%$ corresponde a operaciones limitadas por cómputo ($7\text{ ms}$) y el $42\%$, a operaciones limitadas por el ancho de banda ($5\text{ ms}$). Para reducir el tiempo a la mitad, hasta $6\text{ ms}$, hace falta **tanto** acelerar los productos matriciales con `fp8` ($7 \to 3.5\text{ ms}$) **como** reducir el tráfico de memoria de las activaciones con formatos de menos bits o con la fusión de kernels ($5 \to 2.5\text{ ms}$).

<!--en:b533abd1-->
::: {.slide title="Resumen: optimización paso a paso de un Transformer" only="pytorch"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4490ca8b-->
| Etapa de optimización | Cuello de botella que se aborda | Predicción de Amdahl | Mejora medida | Aceleración acumulada / MFU |

<!--en:ae2491a1-->
| **0. Configuración de referencia (`fp32`/`tf32`)** | Referencia ($26\text{ ms}$ por $8192$ tokens) | — | $1.00\times$ | $1.00\times$ ($\sim 22\%$ de MFU) |

<!--en:cc89345a-->
| **1. `torch.compile`** | Tráfico de memoria ajeno a los productos matriciales y envío de operaciones desde el anfitrión | $\le 1.6\times$ | $1.16\times$ | $1.16\times$ ($\sim 25\%$ de MFU) |

<!--en:b0f8332c-->
| **2. `bf16` (con FlashAttention ya activado)** | Operaciones GEMM de los Tensor Core | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$ ($\sim 44\%$ de MFU) |

<!--en:e2f24d11-->
| **3. Tamaño del lote $64 \to 512$** | Tráfico fijo por paso de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$ ($\sim 45\%$ de MFU)** |

<!--en:79ab3dbb-->
| **Variante: guardado selectivo de activaciones** | Memoria de activaciones ($8.6 \to 3.2\text{ GiB}$) | $\ge 0.77\times$ | $0.85\times$ | Ahorro de memoria (variante descartada) |

<!--en:d097122b-->
| **4. Paralelismo de datos con 4 GPU** | Límite de throughput de una sola GPU (operación allreduce de $48\text{ ms}$) | $\approx 2.7\times$ (lote de 512 por GPU) | **$\approx 2.9\times$** respecto a 1 GPU | **$\approx 6\times$ respecto a la configuración de referencia con 1 GPU** |

<!--en:d26f54f7-->
::: {.slide title="Resumen: optimización paso a paso de un Transformer" only="jax"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:4490ca8b-2-->
| Etapa de optimización | Cuello de botella que se aborda | Predicción de Amdahl | Mejora medida | Aceleración acumulada / MFU |

<!--en:6ff94da4-->
| **0. Configuración de referencia (`fp32`/`tf32`)** | Referencia ($24\text{ ms}$ por $8192$ tokens) | — | $1.00\times$ | $1.00\times$ ($\sim 23\%$ de MFU) |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | Envío de operaciones desde el anfitrión | $1.02\times$ | $1.01\times$ | $1.01\times$ ($\sim 24\%$ de MFU) |

<!--en:df8dda23-->
| **2. `bf16` + atención fusionada** | Operaciones GEMM de los Tensor Core y matriz de atención de $T \times T$ | $1.5\text{--}2.0\times$ | $1.45\times$ y luego $1.35\times$ | $\approx 2.0\times$ ($\sim 47\%$ de MFU) |

<!--en:6c871822-->
| **3. Tamaño del lote $64 \to 512$** | Tráfico fijo por paso de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$ ($\sim 50\%$ de MFU)** |

<!--en:634cb76f-->
| **Variante: guardado selectivo de activaciones** | Memoria de activaciones ($7.4 \to 2.6\text{ GiB}$) | $\ge 0.76\times$ | $0.79\times$ | Ahorro de memoria (variante descartada) |

<!--en:37d80bd8-->
| **4. Paralelismo de datos con 4 GPU** | Límite de throughput de una sola GPU (operación allreduce de $48\text{ ms}$) | $\approx 2.6\times$ (lote de 512 por GPU) | **$\approx 3.2\times$** respecto a 1 GPU | **$\approx 7\times$ respecto a la configuración de referencia con 1 GPU** |
