<!--en:1581b396-->
# Arquitecturas híbridas

<!--en:533910c4-->
Los modelos que hemos visto en este capítulo han mejorado *cómo* se actualiza un estado de tamaño fijo, desde las puertas hasta las reglas delta que corrigen errores, pasando por la dinámica selectiva. Aun así, ninguno puede almacenar más información de la que permite el tamaño del estado. Cuando alguien pega en un prompt una tabla con 64 códigos de producto y sus precios y pide los datos de 20 de esos productos, un Transformer consulta toda su caché KV y recupera los tokens exactos. En cambio, un modelo puramente recurrente solo dispone de la información que comprimió en su estado de tamaño fijo antes de saber qué productos se consultarían. Los modelos de secuencias con estado de tamaño fijo alcanzan un límite infranqueable en la recuperación en contexto (en inglés, in-context retrieval), como ocurre con los prompts con pocos ejemplos, la generación aumentada por recuperación y la edición de código.

<!--en:0346fd25-->
Los modelos de lenguaje recurrentes en producción adoptan una solución práctica e intercalan una pequeña proporción de capas de atención completa entre los bloques recurrentes. Primero establecemos dos límites fundamentales para la recuperación con un estado de tamaño fijo. El primero es una cota por recuento de bits que se deduce de la teoría de la información. El segundo es la cota inferior geométrica de Welch para el solapamiento entre claves. Después comparamos un modelo `GatedDeltaNet` puro, uno de atención pura y un híbrido `GA` en dos tareas: la recuperación asociativa con múltiples consultas (en inglés, multi-query associative recall) y el modelado del lenguaje byte a byte en WikiText-103. Para medir el efecto de la convolución por canal de ventana corta que empareja los tokens adyacentes de clave y valor, la retiramos del modelo. Por último, cuantificamos el ahorro de memoria de la caché KV durante la inferencia con una longitud del contexto de 256K tokens y resumimos las memorias para secuencias que hemos estudiado en el capítulo.

<!--en:ddc7e40e-->
## Límites de un estado de tamaño fijo

<!--en:91d6275e-->
### Recuento de bits

<!--en:d2b37c26-->
Por el principio del palomar, un estado que almacena $M$ números con $b$ bits cada uno tiene como máximo $2^{Mb}$ configuraciones distintas. Para distinguir y reproducir las $V^k$ secuencias posibles de $k$ tokens de un vocabulario de tamaño $V$, el estado debe satisfacer la siguiente desigualdad :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`:

<!--en:b2c5104b-->
Por tanto, el número máximo de tokens que se pueden recuperar de un estado de tamaño fijo crece linealmente con el tamaño $M$ del estado y es independiente de la longitud del contexto $T$. En cambio, la caché KV de un Transformer crece linealmente con $T$ y nunca se satura.

<!--en:515f812f-->
En la práctica, las memorias matriciales lineales alcanzan un límite geométrico mucho antes de agotar los bits disponibles. En el benchmark de recuperación asociativa que veremos más adelante, una secuencia almacena hasta 64 pares. Las claves se eligen entre 128 símbolos y los valores, entre 4. Una tabla completa de valores requiere como máximo $128 \times 2 = 256$ bits, y los 64 valores por sí solos requieren $64 \times 2 = 128$ bits. En cambio, dos capas `GatedDeltaNet`, cada una con 8 cabezas cuyo estado consta de $4 \times 4$ números de punto flotante de 32 bits, disponen de $256 \times 32 = 8{,}192$ bits, más de $30\times$ la cantidad necesaria. ¿Por qué pierde pares una memoria matricial mucho antes de agotar los bits disponibles?

<!--en:30455f5b-->
### Solapamiento entre claves

<!--en:f3d79c22-->
El estado matricial $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ de una cabeza se puede actualizar de forma aditiva (véase la :numref:`sec_matrix-state`) o mediante la regla delta para aproximarse al ajuste por mínimos cuadrados (véase la :numref:`sec_deltanet`). En ambos casos, la lectura lineal exacta $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$ para valores arbitrarios exige que las claves almacenadas sean linealmente independientes. En $\mathbb{R}^{d_k}$ hay como máximo $d_k$ vectores linealmente independientes. Cuando el número de claves almacenadas $m$ supera la dimensión de la cabeza $d_k$, las claves se solapan *necesariamente*, sea cual sea la elección de claves durante el entrenamiento.

<!--en:7ccf6cc0-->
**Proposición (cota de Welch).** Sean $\mathbf{k}_1, \ldots, \mathbf{k}_m$ vectores unitarios en $\mathbb{R}^{d_k}$ con $m > d_k$. Entonces, al considerar todos los pares con índices distintos $i \neq j$, la media de los cuadrados de sus productos internos tiene la siguiente cota inferior :cite:`Welch.1974`:

<!--en:3abeca33-->
**Demostración.** Sea $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$. Su traza es $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$, por lo que sus $d_k$ valores propios suman $m$. La suma de los cuadrados de sus valores propios coincide con $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$ y, por la desigualdad de Cauchy-Schwarz, vale al menos $m^2 / d_k$. Si restamos los $m$ términos diagonales $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$, queda una suma de al menos $m^2 / d_k - m = m(m - d_k)/d_k$ para los $m(m - 1)$ pares fuera de la diagonal. $\blacksquare$

<!--en:832c8baa-->
En una cabeza de dimensión $d_k = 4$, la media de los cuadrados de los productos internos entre $m = 64$ claves unitarias es de al menos $60 / (4 \times 63) \approx 0.24$. Esta cota apenas se distingue de la media para vectores unitarios aleatorios ($1/d_k = 0.25$). Al ampliar la dimensión de la cabeza a $d_k = 16$, la cota inferior de Welch baja a $48 / (16 \times 63) \approx 0.05$.

<!--en:77e4b707-->
De aquí se desprenden dos predicciones que podemos comprobar con claridad en los experimentos de recuperación asociativa con múltiples consultas:

<!--en:26dc9108-->
1. En una pila compuesta solo por capas `GatedDeltaNet`, la exactitud de recuperación disminuirá a medida que el número de pares almacenados $n$ supere la capacidad del estado. Si cuadruplicamos el número de elementos del estado por capa (de $8 \times 4^2 = 128$ a $2 \times 16^2 = 512$, con el ancho del modelo fijo en $d = 32$), la caída se desplazará hasta un número de pares aproximadamente $4\times$ mayor.

<!--en:58a79148-->
2. Bastará con sustituir uno de los dos bloques recurrentes por una capa de atención causal completa (`GA`) para eliminar la caída de la exactitud de recuperación debida al límite de capacidad, porque la capa de atención conserva todos los tokens en su caché.

<!--en:cd1044c9-->
## Recuperación con una sola capa de atención

<!--en:df9a25d5-->
### Cuatro modelos

<!--en:4d445b3a-->
Evaluamos cuatro modelos `d2l.SeqLM` de dos bloques ($d = 32$) en una tarea de recuperación asociativa con múltiples consultas (`num_keys=128`, `num_values=4`, con $n \in \{4, 8, 16, 32, 64\}$ pares por secuencia):

<!--en:f339b3bb-->
- **`Gated DeltaNet` (`GG`):** 8 cabezas de dimensión 4 ($128$ elementos del estado por capa).

<!--en:16ef808a-->
- **`Gated DeltaNet, 4x state` (`GG, num_heads=2`):** 2 cabezas de dimensión 16 ($512$ elementos del estado por capa y el mismo número de parámetros que el modelo anterior).

<!--en:febf868e-->
- **`attention` (`AA`):** Atención causal con 2 cabezas (`d2l.AttentionMixer`), con la misma convolución causal por canal de anchura 4 sobre $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ y sin codificación posicional (`rope=False`).

<!--en:5c822ac4-->
- **`hybrid` (`GA`):** `GatedDeltaNet` en el bloque 1 y, a continuación, `AttentionMixer` en el bloque 2.

<!--en:214b301b-->
### Recuperación según el número de pares

<!--en:dfe57736-->
Entrenamos cada arquitectura con dos semillas distintas y hacemos 2000 actualizaciones por semilla con `d2l.train_recall`. Evaluamos la exactitud de recuperación para cada número de pares.

<!--en:04afeb82-->
Para cada variante, promediamos los resultados de las dos ejecuciones y representamos la exactitud de recuperación en función del número de pares almacenados $n \in \{4, 8, 16, 32, 64\}$:

<!--en:a5d956ab-->
Se cumplen ambas predicciones:

<!--en:aa25a4c0-->
1. **Capacidad de `GatedDeltaNet` al aumentar el tamaño del estado:** Con 128 elementos del estado por capa (`GG`), la exactitud de recuperación baja de aproximadamente $1.00$ con 4 pares a entre $0.6$ y $0.7$ con 32 pares y a cerca de $0.5$ con 64 pares. Al cuadruplicar el estado hasta 512 elementos por capa (`Gated DeltaNet, 4x state`), la exactitud se mantiene cerca de $1.00$ hasta los 32 pares. Con 64 pares, el modelo recupera la mayoría. La exactitud oscila aproximadamente entre $0.8$ y $1.0$ según la ejecución.

<!--en:30b597ae-->
2. **Una sola capa de atención restablece la recuperación exacta:** Tanto `attention` (`AA`) como `hybrid` (`GA`) alcanzan una exactitud de recuperación de $1.00$ en todas las ejecuciones y para cada número de pares evaluado, hasta 64. Esto coincide con los resultados a gran escala de :citet:`Waleffe.Byeon.Riach.ea.2024`.

<!--en:564d270c-->
### La convolución corta

<!--en:b22823a2-->
¿Por qué incluimos una convolución causal por canal de anchura 4 antes de los mezcladores recurrentes y de atención? En la recuperación asociativa, cada valor llega en el token $t$, justo *después* de su clave, que llega en el token $t - 1$. Sin mezcla local de tokens (`conv_width=1`), en el paso $t$ una sola capa con estado matricial solo recibe el token del valor y no puede asociarlo con el token de la clave que lo precede. Para evaluar el efecto de la convolución, la eliminamos al fijar `conv_width=1` en `GG`:

<!--en:667dd67d-->
Al eliminar la convolución causal de anchura 4, la exactitud de recuperación disminuye entre $10$ y $35$ puntos porcentuales, aproximadamente, para cada número de pares evaluado. Incluso con solo 4 pares, la exactitud cae a un valor entre $0.8$ y $0.9$.

<!--en:a2021b28-->
## Modelado del lenguaje con modelos de igual anchura y profundidad

<!--en:13387905-->
¿Qué resultados obtienen `GatedDeltaNet` puro (`GGGG`), un híbrido 3:1 (`GGGA`) y `attention` con atención causal pura (`AAAA`) en el benchmark de modelado del lenguaje byte a byte con WikiText-103 (`d2l.SeqLM`, 4 bloques de anchura $d = 256$)? Primero los comparamos en las ventanas de 128 bytes que usamos a lo largo del capítulo y después en ventanas de 1024 bytes. Así comprobamos si un contexto más largo revela diferencias entre un estado de tamaño fijo y una caché que crece con el contexto. En ambos casos entrenamos durante 8000 pasos, frente a los 1000 de las secciones anteriores, porque los modelos aprenden a aprovechar el contexto lejano en una fase tardía del entrenamiento. Por eso, las pérdidas que presentamos a continuación son menores que las de las tablas anteriores de modelado del lenguaje y no se pueden comparar con ellas.

<!--en:ce088511-->
### Ventanas cortas

<!--en:48587b4d-->
Primero cargamos el conjunto de datos `WikiText103` con ventanas de 128 bytes:

<!--en:e4be558e-->
Para que la comparación sea justa, necesitamos una variante más. Mamba, la atención lineal con compuertas y Gated DeltaNet mezclan los tokens vecinos mediante una convolución causal de anchura 4 antes de la recurrencia. Hasta ahora, el mezclador de atención de los benchmarks de texto no usaba ninguna convolución. Por tanto, una ventaja de `GatedDeltaNet` sobre `attention` podría deberse a la convolución en vez de a la memoria. En la cuarta variante añadimos a la atención esa misma convolución, como hicimos en el experimento de recuperación asociativa.

<!--en:52d2eb8f-->
Para ello, `text_model(layout, d)` construye un modelo `d2l.SeqLM` de 4 bloques. Cada una de las cuatro letras de la cadena `layout` identifica el mezclador de un bloque. Las opciones son `'G'` (`GatedDeltaNet` con 4 cabezas), `'A'` (`AttentionMixer` con 8 cabezas), `'C'` (la misma atención precedida de una convolución causal de anchura 4) o `'R'` (una `GRU` para las ventanas más largas que veremos a continuación):

<!--en:d3490b2b-->
Entrenamos dos veces cada variante (`'GGGG'`, `'GGGA'`, `'AAAA'` y `'CCCC'`) con anchura $d = 256$ durante 8000 pasos por ejecución mediante `d2l.text_table`:

<!--en:83039a31-->
Con ventanas de 128 bytes, tres de las cuatro variantes terminan con pérdidas muy parecidas. `Gated DeltaNet` alcanza unos $1.16$ nats por byte. Tanto el híbrido `GGGA` como la atención con convolución rondan los $1.15$. Solo `attention` sin convolución queda por detrás, a unos $0.03$ nats por byte de las mejores variantes, con una pérdida de $1.18$. Con esta longitud, la pérdida depende sobre todo de la sintaxis local y apenas cambia después de los primeros 16 bytes de la ventana (véase la :numref:`subsec_deep-rnn`). Por eso, la tabla mide principalmente la capacidad de cada mezclador para combinar bytes vecinos.

<!--en:43b6a5d3-->
La falta de convolución explica, por tanto, toda la desventaja de la atención sola. Con la convolución, la atención queda a la par del híbrido. Ambos aventajan a `Gated DeltaNet` en $0.01$ nats por byte como máximo. La diferencia es similar a la que hay entre dos ejecuciones de una misma variante, por lo que no permite establecer un orden entre los modelos. En ventanas cortas, ni la memoria matricial ni la caché ofrecen una ventaja que no se explique por la mezcla local, y la única capa de atención del híbrido no aporta ninguna mejora medible. Esa capa sí importa cuando hace falta recuperar con exactitud información lejana (ejercicio :exref:`ex_hybrids-recall-in-text`). ¿Importa también en textos reales cuando las ventanas son lo bastante largas?

<!--en:d343be28-->
### Ventanas largas

<!--en:ebd23841-->
Las ventanas de 128 bytes no revelan qué pierde un estado de tamaño fijo frente a una caché que crece ni qué pierde un estado vectorial frente a una memoria matricial. Por eso entrenamos cuatro mezcladores con ventanas de 1024 bytes: un modelo con capas `GRU` apiladas (`'RRRR'`), `Gated DeltaNet`, el híbrido `GGGA` y la atención con convolución. Reducimos el tamaño del lote (en inglés, batch size) de 64 a 8. Así procesamos el mismo número de bytes en cada paso y la misma cantidad de texto a lo largo de los 8000 pasos.

<!--en:70047655-->
La media de toda la ventana oculta en qué posiciones mejora cada modelo. Un modelo que aprovecha todo el contexto sigue mejorando a medida que avanza por la ventana. En cambio, uno que solo resume los bytes recientes deja de mejorar pronto. Para distinguir ambos comportamientos, promediamos la pérdida de validación de las dos ejecuciones por intervalos de posiciones $[a, 2a)$. Cada intervalo tiene el doble de longitud que el anterior. El primero abarca los bytes del 16 al 31 y el último, del 512 al 1023:

<!--en:1ca8c683-->
Las ventanas más largas mejoran los resultados de todos los modelos que entrenamos con ambas longitudes. La pérdida final de `Gated DeltaNet` queda entre $1.11$ y $1.12$ y la del híbrido, entre $1.07$ y $1.08$, frente a $1.16$ y $1.15$, respectivamente, con ventanas de 128 bytes. La atención con convolución termina con una pérdida cercana a $1.07$ en la mayoría de las ejecuciones. En aproximadamente una de cada cinco, la pérdida final ronda los $1.12$ por una razón que veremos más adelante. La `GRU` alcanza una pérdida de $1.09$. Es, con diferencia, la variante más lenta, porque es la única que procesa la ventana paso a paso. Cada paso de entrenamiento le lleva aproximadamente el doble de tiempo que a la segunda variante más lenta, o incluso más.

<!--en:481c9327-->
Las tres variantes que estaban a la par con ventanas cortas ya no obtienen los mismos resultados. Las columnas de la tabla muestran en qué posiciones empiezan a diferir. Entre los primeros 128 bytes de la ventana y los últimos 512, la pérdida de la `GRU` baja unos $0.07$ nats por byte y la de `Gated DeltaNet`, unos $0.08$. En el híbrido la reducción ronda los $0.13$ y, en la mayoría de las ejecuciones con atención, los $0.16$. La gráfica permite localizar esas mejoras. Hasta el byte 127, los modelos con estado de tamaño fijo se mantienen a la altura de los demás. La `GRU` registra la menor pérdida en todos esos intervalos. La atención registra la mayor en los primeros y el híbrido obtiene resultados indistinguibles de los de `Gated DeltaNet` puro. Más allá del byte 128, la pérdida de la `GRU` y la de `Gated DeltaNet` apenas bajan otros $0.03$ hasta el último intervalo. La pérdida del híbrido sigue bajando. En el byte 128 ya es menor que la de `Gated DeltaNet` y, a partir del byte 256, también es menor que la de la `GRU`. Entre los bytes 512 y 1023, el híbrido aventaja a `Gated DeltaNet` en unos $0.05$ nats por byte y a la `GRU` en unos $0.02$. Toda esa ventaja se debe a su única capa de atención, situada en el cuarto bloque.

<!--en:7de36247-->
La mayor reducción de la pérdida se observa con la atención, aunque no en todas las ejecuciones. En la mayoría, la pérdida final para los bytes del 512 al 1023 queda entre $1.03$ y $1.04$, unos $0.02$ nats por byte por debajo de la del híbrido. Es el mejor resultado de los cuatro modelos. Aproximadamente una de cada cinco ejecuciones se queda atrás. Su pérdida final ronda los $1.12$ en el conjunto de la ventana y los $1.10$ en el último intervalo, sin mejorar el resultado de `Gated DeltaNet`. La gráfica muestra la media de las dos ejecuciones de la tabla. Si una de ellas se queda atrás, la curva de atención termina por encima de la del híbrido en vez de por debajo.

<!--en:4d86a6c5-->
Un solo suceso distingue los dos tipos de ejecución. Durante los primeros mil pasos, aproximadamente, la pérdida de entrenamiento sigue la misma trayectoria en todas las ejecuciones. En la mayoría, la pérdida baja de golpe unos $0.05$ nats por byte en algún paso entre el 1000 y el 5000. En las ejecuciones que se quedan atrás, la pérdida disminuye de forma gradual y nunca muestra esa caída. La caída marca el momento en que la atención aprende a copiar. En un mismo kilobyte de texto es frecuente que se repita un nombre, una fecha o una frase. Si el modelo encuentra una aparición anterior de los bytes que acaba de leer y predice el byte que venía justo después, mejora la predicción en cada repetición. :citet:`Olsson.Elhage.Nanda.ea.2022` llaman a este circuito *cabeza de inducción* (en inglés, induction head). Lo vimos en la :numref:`sec_what-attention-computes`. Podemos comprobar directamente si se ha formado. Para ello usamos ventanas que contienen dos veces el mismo pasaje de 512 bytes. Tras la caída, la pérdida al predecir la segunda copia es entre $0.6$ y $0.8$ veces la de la primera. En una ejecución que se queda atrás, las pérdidas al predecir las dos copias son casi iguales durante los 8000 pasos. En los primeros 128 bytes de una ventana hay poco texto previo del que copiar y los dos tipos de ejecución resultan indistinguibles.

<!--en:4ae70aed-->
Las ejecuciones que se quedan atrás son estables: la pérdida no diverge y los gradientes tienen la misma magnitud que en las demás. El paso en que se forma el circuito depende de la semilla. Con el programa cosenoidal, la tasa de aprendizaje (en inglés, learning rate) queda muy baja a partir de aproximadamente el paso 6000. Si para entonces el circuito aún no se ha formado, ya no llega a formarse. La convolución corta ayuda aquí como en la tarea de recuperación asociativa. Sin ella, en la mayoría de las ejecuciones la pérdida aún no ha caído de golpe al llegar al paso 5000. También probamos otras tasas de aprendizaje, el entrenamiento sin decaimiento de pesos (en inglés, weight decay) y otro número de cabezas de atención. Solo en un caso disminuyó la frecuencia de las ejecuciones sin esa caída. En todos siguió habiendo ejecuciones de ese tipo. Estas caídas bruscas son habituales cuando una red debe formar un circuito a partir de componentes que por separado sirven de poco. Por eso conviene entrenar con más de una semilla antes de decidir cuál de dos arquitecturas rinde mejor.

<!--en:eafdd120-->
Con un contexto largo y suficiente entrenamiento, en el texto se observa el mismo efecto que en la tarea de recuperación asociativa, aunque menos marcado. El modelo con una caché que crece es el que más aprovecha los bytes lejanos. Una sola capa de atención entre tres capas recurrentes recupera buena parte de esa mejora. El modelo que solo dispone de un estado de tamaño fijo es el que menos mejora. En las ventanas de 128 bytes no hay bytes lejanos que aprovechar. Por eso la tabla de ventanas cortas no muestra este efecto.

<!--en:2f913eb3-->
## Memoria de inferencia

<!--en:e1f1db72-->
Durante la generación autorregresiva, la memoria por secuencia determina el tamaño máximo del lote para la atención de solicitudes de inferencia. También determina la velocidad de decodificación cuando el ancho de banda de memoria es el factor limitante:

<!--en:15134214-->
- La **capa de atención de consultas agrupadas** (en inglés, grouped-query attention, GQA) tiene $n_\textrm{kv} = 8$ cabezas de claves y valores de dimensión $d_\textrm{head} = 128$ y usa números de punto flotante de 16 bits. Almacena $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$ *por token*. La caché alcanza $512\textrm{ MB}$ por capa con $T = 128\textrm{K}$ tokens.

<!--en:430070c6-->
- **Capa recurrente o con estado matricial** (p. ej., Mamba-2 de anchura $4{,}096$, con $8{,}192$ canales y un estado de dimensión $128$ por canal, en números de punto flotante de 16 bits): ocupa $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$ de memoria *sea cual sea la longitud del contexto*. La caché KV de la capa de atención supera ese tamaño a partir de los $512$ tokens, una vez rebasado ese umbral.

<!--en:b79cac3d-->
En una arquitectura híbrida, solo las capas de atención acumulan una caché KV que crece con la longitud del contexto (véase la :numref:`fig_hy-cache`). Un modelo de 32 capas con 4 capas de atención (1 de cada 8, como en Jamba :cite:`Lieber.Lenz.Bata.ea.2024`) reduce de $32\textrm{ GB}$ a $4\textrm{ GB}$ la caché para 256K tokens. Los híbridos con una proporción de 3:1 entre capas de Gated DeltaNet y capas de atención, como Qwen3-Next :cite:`Qwen.Team.2025` y Kimi Linear :cite:`Kimi.Team.2025b`, reducen el tamaño de la caché KV en un factor de $4\times$.

<!--en:13c29e5e-->
![Memoria por secuencia durante la generación en función de la longitud del contexto para un modelo de 32 capas con atención de consultas agrupadas (8 cabezas de claves y valores de dimensión 128) y estados recurrentes del tamaño de los de Mamba-2, con números de 16 bits. La caché del Transformer alcanza 32 GB con 256K tokens. El modelo puramente recurrente usa 64 MB de memoria por secuencia para cualquier longitud del contexto. En el híbrido con 4 capas de atención, la caché ocupa la octava parte de la del Transformer.](../img/mdl-modernrnn-hybrid-cache.svg)

<!--en:a459749c-->
## Comparación de las memorias del capítulo

<!--en:26f760e5-->
La :numref:`tab_hy-memories` compara todos los mezcladores de secuencias que construimos en este capítulo junto con la atención causal y el modelo híbrido. El símbolo $d$ representa la anchura del modelo, $N$ la dimensión del estado, $H = 2d$ el número de canales tras la expansión en Mamba, $h$ el número de cabezas y $T$ la longitud de secuencia.

<!--en:2a9162ec-->
:Las memorias de este capítulo. La columna «Texto» muestra la pérdida de validación en nats por byte en WikiText-103, con modelado byte a byte, ventanas de 128 bytes y dos ejecuciones por modelo. Entre paréntesis figura el número de parámetros. En la comparación de modelos de igual anchura y profundidad, el entrenamiento duró 8000 pasos. En los experimentos anteriores duró 1000 pasos. Por tanto, solo se pueden comparar las pérdidas obtenidas con el mismo número de pasos. Con ventanas de 1024 bytes, tras 8000 pasos, la atención con convolución obtiene la menor pérdida en la mayoría de las ejecuciones, por delante del híbrido, la GRU y Gated DeltaNet.

<!--en:a5ea812f-->
| Memoria | Estado por capa durante la generación | Entrenamiento | Tarea sintética | Texto |

<!--en:88b2912a-->
| LSTM, GRU | $2d$, $d$ | un paso tras otro | las puertas con un valor inicial cercano a uno conservan un símbolo durante 200 pasos. Si su valor inicial es de un medio, al cabo de 50 pasos ya lo han perdido | 1.29-1.30 (4.3 M, 3.8 M) |

<!--en:0ae789be-->
| minGRU | $d$ | barrido | tras 100 pasos, la tasa de aciertos es la que se obtendría al azar. Con las escalas temporales de S4D, recupera el símbolo tras 1000 pasos | 1.34-1.35 (2.8 M) |

<!--en:25e70d9e-->
| S4D | $dN$ | convolución o barrido | recupera el símbolo tras 1000 pasos. En copia selectiva, acierta como máximo una de cada cinco veces | sin entrenamiento en texto |

<!--en:9a79917b-->
| Mamba | $HN$ | barrido | exactitud de 0.98 o más en copia selectiva | 1.30 (4.0 M) |

<!--en:c50f8233-->
| atención lineal con compuertas | $d^2/h$ | por segmentos | recupera aproximadamente la mitad de los 64 pares con 128 elementos del estado y más pares con 512 elementos | sin entrenamiento en texto |

<!--en:b595eddd-->
| Gated DeltaNet | $d^2/h$ | por segmentos con resolución de un sistema triangular | exactitud de recuperación de 0.95 o más para las claves reasignadas, frente a aproximadamente 0.9 con atención lineal con compuertas | 1.16 tras 8000 pasos (3.6 M) |

<!--en:d7787a68-->
| atención | $2dT$ | atención fusionada sobre todas las posiciones | recupera todos los pares para cada número de pares evaluado | 1.38-1.39. Tras 8000 pasos, 1.18 sin convolución y 1.15 con la convolución de anchura 4 (3.3 M) |

<!--en:932de43b-->
| híbrido | estados recurrentes más $2dT$ por capa de atención | ambos métodos | recupera todos los pares con atención en uno de los dos bloques | 1.15 tras 8000 pasos (3.5 M) |

<!--en:4dd42c83-->
Al comparar las columnas, vemos qué compromisos implica cada diseño.

<!--en:bf16ff18-->
- En el **procesamiento de flujos con bajo consumo energético o el procesamiento continuo de datos de sensores o de audio**, las recurrencias clásicas con compuertas o los modelos selectivos de espacio de estados (SSM) permiten usar un estado compacto de tamaño $O(1)$ si la tarea no exige recuperar con exactitud cualquier token anterior.

<!--en:b787eadd-->
- En los **modelos fundacionales de contexto largo**, se pueden intercalar capas de atención completa entre capas de recurrencia con estado matricial, regla delta y cálculo paralelo por segmentos (`GatedDeltaNet`) o entre capas de SSM selectivos (`Mamba-2`). Con una proporción de capas de atención respecto a las recurrentes de $1{:}3$ a $1{:}7$, el modelo se entrena en paralelo en tiempo lineal, reduce el tamaño de la caché KV de inferencia en un factor de $4\times$ a $8\times$ y permite la recuperación exacta por contenido.

<!--en:30ac03ff-->
## Resumen

<!--en:ca8a0f99-->
Un estado de tamaño fijo que contiene $M$ números de $b$ bits cada uno puede distinguir a lo sumo $2^{Mb}$ historiales (se requiere $Mb \ge k \log_2 V$ para recuperar $k$ tokens de un vocabulario de tamaño $V$). En las capas con estado matricial, la geometría limita la capacidad incluso antes de que se alcance esa cota. Según la cota de Welch, si hay $m > d_k$ claves unitarias en $\mathbb{R}^{d_k}$, la media de los cuadrados de los productos internos entre claves distintas es al menos $(m - d_k)/(d_k(m - 1))$. Este solapamiento causa interferencia entre claves tanto con las actualizaciones aditivas como con las de la regla delta. En la recuperación asociativa con múltiples consultas, la exactitud de recuperación de un modelo `GatedDeltaNet` puro disminuye cuando el número de pares supera la capacidad de almacenamiento del estado. Cuadruplicar el número de elementos del estado aumenta la capacidad en la misma proporción. Sustituir un solo bloque recurrente por uno de atención completa (`GA`) restablece una exactitud de recuperación del $100\%$ para cada número de pares evaluado. Una convolución causal de anchura 4 antes del mezclador es esencial para asociar en una sola capa los tokens adyacentes de una clave y su valor. En el modelado de texto byte a byte, las diferencias son menores y dependen de la longitud de la ventana. Con ventanas de 128 bytes, las pérdidas de `Gated DeltaNet`, el híbrido y la atención con convolución difieren entre sí en apenas unos $0.01$ nats por byte tras 8000 pasos. La desventaja de la atención sin convolución, de unos $0.03$ nats por byte, desaparece al añadirle la misma convolución. Con ventanas de 1024 bytes, las diferencias entre los modelos aparecen después del byte 128. En la mayoría de las ejecuciones, la atención es la que más reduce la pérdida gracias al contexto lejano, seguida del híbrido. El modelo `Gated DeltaNet` puro es el que menos mejora. Durante la generación, solo las capas de atención del híbrido necesitan una caché KV que crezca con el contexto. Por tanto, la memoria de la caché de inferencia se reduce a la fracción que representan las capas de atención respecto del total de capas.

<!--en:2294243a-->
## Ejercicios

<!--en:4cd5dd58-->
1. **La cota por recuento de bits.** Un modelo lee una cadena de $k$ tokens de un vocabulario de tamaño $V$ y después debe reproducirla.
    1. Demuestre la :eqref:`eq_hy-counting` para un modelo cuyo estado entre la lectura y la escritura contiene $M$ números de $b$ bits y cuya salida es una función determinista de ese estado.
    1. Suponga ahora que la cadena se elige con probabilidad uniforme y que el modelo puede generar una cadena incorrecta con probabilidad a lo sumo $\epsilon$. Demuestre que $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$. (Como pista, cuente las cadenas que se pueden decodificar correctamente a partir de cada estado.)
    1. ¿Cuántos tokens de un vocabulario de 50 000 puede copiar como máximo un modelo con 48 capas de Mamba-2 si el estado de cada capa ocupa 2 MB con números de 16 bits? ¿Por qué ningún modelo de este tamaño se acerca a esa cota en la práctica?

<!--en:5b29ceba-->
1. **Memoria para atender a muchos usuarios.** Una GPU de 80 GB atiende solicitudes de inferencia con un modelo de 32 capas y los tamaños de caché de la :numref:`fig_hy-cache`. Los pesos ocupan 16 GB de la memoria de la GPU.
    1. ¿Cuántas secuencias de 128K tokens puede atender la GPU a la vez con cada modelo: el Transformer, el híbrido con 4 capas de atención y el modelo recurrente?
    1. Usar atención de consultas agrupadas con menos cabezas de claves y valores reduce la caché a la mitad. Usar números de 8 bits para la caché también la reduce a la mitad. Aplique ambos cambios al Transformer y al híbrido y repita el recuento. ¿Cuál de los dos cambios podría reducir también la memoria que ocupan los estados recurrentes del híbrido? Tras ambos cambios, ¿qué proporción de la memoria del híbrido ocupan esos estados?

<!--en:f1e0b0a0-->
1. **Solapamiento y entrenamiento.**
    1. ¿Cuánto puede reducir el entrenamiento el solapamiento entre las claves de una cabeza respecto al de las claves aleatorias? Divida la cota de la :eqref:`eq_hy-welch` por $1/d_k$, la media de los cuadrados de los productos internos entre claves unitarias aleatorias. Evalúe el cociente para 64 claves en dimensiones 4, 8, 16 y 32. ¿En cuáles de estas cabezas pueden las claves entrenadas solaparse claramente menos que las aleatorias?
    1. [code] Entrene el modelo pequeño de Gated DeltaNet del experimento de recuperación según el número de pares con 4000 y con 8000 actualizaciones (`num_updates` de `d2l.train_recall`). Con 32 y con 64 pares, ¿se acerca la exactitud de recuperación a la del híbrido? ¿Qué indica el resultado sobre si al modelo pequeño le falta entrenamiento o capacidad?
    1. [code] Extraiga las claves al azar, primero de un conjunto de 64 claves posibles y luego de uno de 512 (ajuste `num_keys` y adapte el vocabulario de `recall_model` a cada caso). Cada secuencia sigue almacenando a lo sumo 64 pares. ¿Por qué puede influir el número de claves posibles en la exactitud de recuperación?

<!--en:98942848-->
1. [code] **¿Dónde conviene usar atención y en cuántas capas?**
    1. Entrene el híbrido `AG`, con atención en el primer bloque, y compare su exactitud de recuperación con la de `GA`. ¿Importa la posición de la capa de atención? Considere qué capa puede asociar cada clave con el valor que le sigue.
    1. Entrene los modelos de cuatro bloques `GGGG`, `GGGA` y `GAGA` con la misma anchura. ¿Añadir dos capas recurrentes desplaza la curva de exactitud de recuperación tanto como cuadruplicar el tamaño del estado por capa? ¿Se siguen recuperando todos los pares con una sola capa de atención entre los cuatro bloques?

<!--en:4eaa1cad-->
1. [code] **Recuperación en texto.** En las ventanas de validación de WikiText-103 byte a byte, marque las posiciones cuyo byte completa una cadena de al menos ocho bytes que ya apareció antes en la misma ventana.
   :exlabel:`ex_hybrids-recall-in-text`
    1. Compare las pérdidas del modelo Gated DeltaNet, del híbrido y del modelo de atención ya entrenados (`trained`), tanto en las posiciones marcadas como en las demás. ¿Se observa la ventaja de la atención en la recuperación allí donde se repite el texto?
    1. Repita la comparación con ventanas de 512 bytes (`num_steps=512`, con menos ventanas por paso). ¿Cómo cambia la proporción de posiciones marcadas y, con ella, la diferencia entre los modelos?

<!--en:4e181a9c-->
1. [code] **Observación de la formación del circuito de copia.** Construya ventanas de validación de 1024 bytes cuya segunda mitad repita la primera. Entrene el modelo de atención con convolución (`'CCCC'`) con ventanas ordinarias de 1024 bytes. Cada 250 pasos, registre la pérdida de entrenamiento y, para las ventanas con repetición, el cociente entre la pérdida en la segunda mitad y la pérdida en la primera.
    1. ¿En qué paso cae el cociente por debajo de 1? ¿Cae la pérdida de entrenamiento en ese mismo paso?
    1. Repita el experimento con varias semillas. ¿Cuánto varía el paso en el que se produce la caída? ¿Cómo evolucionan las mediciones en una ejecución en la que no se produce la caída durante los 8000 pasos?

<!--en:8eef31cf-->
[Discusiones](https://d2l.discourse.group/t/36785)

<!--en:f2eef1a1-->
Arquitecturas híbridas: combinación de recurrencia y atención global<br>**cotas de capacidad de la teoría de la información y de Welch · híbridos de Gated DeltaNet y atención · asociación de claves y valores mediante convolución local · crecimiento de la caché KV**

<!--en:2ecef890-->
::: {.slide title="Por qué todo estado de tamaño fijo limita la recuperación en contexto"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:72330d61-->
- **Límite de la compresión previa a la consulta:** El estado recurrente de tamaño fijo $\mathbf{S}_t$ debe comprimir los $64$ pares del prompt *antes* de saber qué $20$ claves se consultarán.

<!--en:f385eadb-->
- **Búsqueda mediante atención tras la consulta:** La atención completa conserva la tabla original de claves y valores y permite acceder directamente a cualquier par con exactitud, con un costo de memoria de $O(T)$.

<!--en:64d6b809-->
- **Principio de las arquitecturas híbridas:** Intercalar 1 capa de atención completa por cada 3-7 capas recurrentes.

<!--en:477dfd88-->
::: {.slide title="Límite 1: cota de la teoría de la información por recuento de bits"}

<!--en:9225a70c-->
[Límite de capacidad según el principio del palomar]{.kicker}

<!--en:84e1b112-->
- **Bits de sobra:** El modelo `GG` de 2 capas ($8$ cabezas de $4 \times 4$ por capa) dispone de **$8{,}192$ bits en formato `float32`**. Las $64$ respuestas, cada una con cuatro valores posibles, contienen solo **$128$ bits** ($>30\times$ menos).

<!--en:81f3e58b-->
- **Cuello de botella del álgebra lineal:** Las memorias matriciales alcanzan el rango máximo $d_k$ mucho antes de agotar los bits disponibles en punto flotante.

<!--en:af9ab242-->
::: {.slide title="Límite 2: independencia lineal y cota de Welch para el solapamiento de claves"}

<!--en:67ff6741-->
[Límite geométrico de capacidad]{.kicker}

<!--en:43fc1db2-->
- **Límite de rango $d_k$ de la matriz de Gram:** La matriz $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ tiene traza $m$ y rango $\le d_k$. Por la desigualdad de Cauchy-Schwarz, $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$.

<!--en:ed7abb7a-->
- **Cota inferior universal para la lectura lineal:** Se aplica a *toda* lectura lineal de una memoria matricial $\mathbf{y} = \mathbf{S}\mathbf{q}$ (`GLA`, `DeltaNet`, `Longhorn`).

<!--en:50d16e95-->
::: {.slide title="Qué predice la cota de Welch para los embeddings de claves tras el entrenamiento"}

<!--en:76f3550d-->
[De la teoría al experimento]{.kicker}

<!--en:4e528ce1-->
- **Con $d_k = 4, m = 64$:** La cota inferior de Welch ($0.2381$) equivale al **$95.2\%$** de la media de los cuadrados de los productos internos entre claves unitarias aleatorias ($1/4 = 0.2500$). El descenso de gradiente apenas tiene margen para reducir la interferencia entre pares.

<!--en:9f7dd6d6-->
- **Con $d_k = 16, m = 64$:** La cota de Welch baja $5\times$, hasta **$0.0476$**. Esto predice que la capacidad aumenta $4\times$ al cuadruplicar la dimensión de la cabeza con el ancho del modelo fijo en $d = 32$.

<!--en:f2fe10a9-->
::: {.slide title="Cuatro arquitecturas de 2 bloques para la recuperación asociativa"}

<!--en:9e700cb8-->
[Diseño experimental controlado]{.kicker}

<!--en:e9d725ef-->
- **Cuatro arquitecturas de 2 bloques con el mismo ancho ($d = 32$):**
  1. `GG` ($8$ cabezas de $4 \times 4 = 128$ valores de punto flotante en total por capa).
  2. `GG, 4x state` ($2$ cabezas de $16 \times 16 = 512$ valores de punto flotante en total por capa, con el mismo número de parámetros que la primera arquitectura).
  3. `AA` ($2$ capas de atención causal completa).
  4. Modelo híbrido `GA` (`GatedDeltaNet` $\to$ `Attention`, $50\%$ de la caché KV de la arquitectura de atención pura).

<!--en:de42743a-->
::: {.slide title="Recuperación asociativa con múltiples consultas: de 4 a 64 pares clave-valor"}

<!--en:64d6cfe8-->
[Resultados de recuperación según el número de pares]{.kicker}

<!--en:a2c88975-->
Exactitud de recuperación media en dos ejecuciones de entrenamiento ($2{,}000$ actualizaciones con AdamW, con alternancia cíclica entre los números de pares $n \in \{4, 8, 16, 32, 64\}$, y exactitud al azar $= 0.25$):

<!--en:6b690235-->
::: {.slide title="1 capa de atención supera el límite de recuperación y un estado 4× mayor lo desplaza"}

<!--en:c77cc3d1-->
[Interpretación de la recuperación según el número de pares]{.kicker}

<!--en:82085b9d-->
- **Estado 4× mayor (`GG` frente a `GG, 4x state`):** Con el mismo número de parámetros, aumentar de $128$ a $512$ el número de elementos de punto flotante por capa eleva la exactitud de recuperación con 64 pares de **$\approx 0.5$ a un valor entre $0.8$ y $1.0$**.

<!--en:402264f7-->
- **Función de la convolución corta:** La convolución causal de anchura 4 combina la información de los tokens adyacentes $(k_i, v_i)$ para que, en el paso $t$, el producto exterior $\mathbf{v}_t \mathbf{k}_t^\top$ pueda asociarlos.

<!--en:7a04e18f-->
::: {.slide title="Por qué importa la convolución causal de anchura 4"}

<!--en:6a14c4c2-->
[Ablación de la convolución que permite la asociación local de tokens]{.kicker}

<!--en:72ec7701-->
¿Qué ocurre si se elimina la convolución causal por canal de anchura $4$ que precede a `GatedDeltaNet` al fijar `conv_width=1`?

<!--en:f7fcc268-->
- **Por qué falla `conv_width=1` incluso con $4$ pares:** En este formato de secuencia, el token de la clave $k_i$ llega en el paso $t - 1$ y el token de su valor $v_i$ llega en el paso $t$. Sin mezcla de tokens en el campo receptivo local (`conv_width=1`), en el paso $t$ las proyecciones lineales $(\mathbf{k}_t, \mathbf{v}_t)$ solo reciben el token del valor $v_i$ y no pueden asociarlo con el token de la clave anterior $k_i$ en una sola capa.

<!--en:fd076d67-->
- **La convolución causal de anchura 4 vincula tokens adyacentes:** Al combinar $4$ pasos consecutivos para formar $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$, en el paso $t$ se extraen la clave $\mathbf{k}_t$ de la posición $t-1$ y el valor $\mathbf{v}_t$ de la posición $t$ y se escriben juntos mediante un único producto exterior.

<!--en:cf8d94f5-->
::: {.slide title="WikiText-103 byte a byte: GGGG, el híbrido GGGA y la atención"}

<!--en:a94e4287-->
[Benchmark de modelado del lenguaje]{.kicker}

<!--en:29631af3-->
Se comparan `Gated DeltaNet` (`GGGG`), el modelo `hybrid` 3:1 (`GGGA`, con atención en el bloque 4), la atención causal pura `attention` (`AAAA`) y la atención precedida de la misma convolución causal de anchura 4 (`CCCC`). Los cuatro modelos tienen 4 bloques de anchura 256 y se entrenan durante $8{,}000$ pasos con ventanas de 128 bytes de WikiText-103:

<!--en:9802655d-->
::: {.slide title="Pérdida por posición en ventanas de 1024 bytes"}

<!--en:57295c4b-->
[Con un contexto más largo se distinguen las memorias]{.kicker}

<!--en:d236f68a-->
- **Configuración:** Lotes de ventanas de 1024 bytes ($8 \times 1{,}024$ bytes por lote) durante $8{,}000$ pasos, con el mismo número de bytes por paso que con ventanas cortas. Media de la pérdida de dos ejecuciones por intervalo de posiciones $[a, 2a)$.

<!--en:5929cb61-->
- **La pérdida apenas baja con estados de tamaño fijo:** `GRU` tiene la menor pérdida hasta el byte $127$. Tanto `GRU` como `GGGG` reducen la pérdida en solo $\approx 0.03$ después del byte $128$.

<!--en:c923c49f-->
- **La pérdida del híbrido sigue bajando:** Al principio coincide con la de `GGGG`. En el último intervalo es menor que la de ese modelo en $\approx 0.05$ y que la de `GRU` en $\approx 0.02$ (bytes $512$-$1{,}023$).

<!--en:ad38d092-->
- **Atención:** Cuando se forma una cabeza de inducción, la pérdida en el último intervalo baja a $1.03$-$1.04$. En aproximadamente 1 de cada 5 ejecuciones se estanca cerca de $1.10$, lo que eleva la media.

<!--en:f1f12e79-->
::: {.slide title="La pérdida en ventanas cortas oculta deficiencias de recuperación"}

<!--en:18254037-->
[Interpretación del benchmark]{.kicker}

<!--en:7f1ade24-->
- **Pérdida en ventanas cortas (`T = 128`, $8{,}000$ pasos):** `GGGG` ($\approx 1.16$ nats por byte), `GGGA` y la atención con convolución (ambos con $\approx 1.15$) terminan con pérdidas similares. `AAAA` sin convolución queda por detrás, con $1.18$, solo por la falta de mezcla local. La pérdida apenas cambia después del byte 16 y no aporta información sobre la recuperación.

<!--en:f8393b56-->
- **Recuperación asociativa a larga distancia (`m = 64` pares, 2 bloques):** Con `GG` ($d_k = 4$), la exactitud de recuperación se estanca en $\approx 50\%$. El híbrido `GA` alcanza una **exactitud de recuperación del $100\%$**. En ventanas de $1{,}024$ bytes, el híbrido 3:1 `GGGA` (**$1.07$-$1.08$ nats por byte**) obtiene una pérdida menor que `GGGG` ($1.11$-$1.12$) con el $25\%$ de la memoria de la caché KV de un modelo de atención pura.

<!--en:0b21d20b-->
::: {.slide title="Memoria de inferencia según la longitud del contexto: caché de GQA frente a estado de tamaño fijo"}

<!--en:b3ae404e-->
[Memoria para la atención de solicitudes de inferencia y la generación]{.kicker}

<!--en:a571b209-->
En la decodificación autorregresiva a gran escala (formatos de $16$ bits `float16` / `bfloat16`), la memoria por secuencia determina el tamaño máximo del lote y, cuando el ancho de banda de memoria limita la velocidad, la latencia de decodificación:

<!--en:7970f877-->
| Tipo de capa (anchura $d = 4{,}096$, números de punto flotante de $16$ bits) | Fórmula de memoria por capa | Con $T = 512$ | Con $T = 128\text{K}$ | Con $T = 256\text{K}$ |

<!--en:325f8875-->
| **Atención de consultas agrupadas ($8$ cabezas de claves y valores $\times 128$ componentes por cabeza)** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |

<!--en:8a85ab9d-->
| **Mamba-2 / Gated DeltaNet (estado de $8{,}192 \times 128$)** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

<!--en:3011f202-->
- **Igual consumo de memoria con 512 tokens:** Con $T = 128\text{K}$ tokens, la caché KV de una sola capa GQA ocupa **$256\times$ la memoria** de un estado matricial recurrente ($512\text{ MB}$ frente a $2\text{ MB}$).

<!--en:78405c97-->
::: {.slide title="Ahorro de memoria de la caché KV en arquitecturas híbridas de vanguardia frente al Transformer"}

<!--en:63291912-->
[Memoria según la longitud del contexto en modelos de 32 capas]{.kicker}

<!--en:98786d71-->
- **Transformer de 32 capas con $256\text{K}$ tokens:** $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ de caché KV *por secuencia*.

<!--en:ef94f472-->
- **Híbrido con atención en 1 de cada 8 capas (Jamba, $4$ capas de atención y $28$ de Mamba):** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$ (**reducción de $8\times$**).

<!--en:66a9717b-->
- **Híbrido con atención en 1 de cada 4 capas (Qwen3-Next y Kimi Linear, proporción 3:1 entre Gated DeltaNet y atención):** Reduce la memoria de la caché KV **$4\times$** y conserva la recuperación en contexto a cualquier distancia.

<!--en:2f3fd5d4-->
::: {.slide title="Comparación general de los mezcladores de secuencias del capítulo §{num:chap_modern_rnn} (1/2)"}

<!--en:9f67ec88-->
[Síntesis de las arquitecturas]{.kicker}

<!--en:3a4b938d-->
| Mezclador de secuencias | Estado por capa durante la generación | Método de entrenamiento paralelo | Resultado principal del benchmark sintético | WikiText-103 ($d=256$) |

<!--en:9e15ea00-->
| **LSTM / GRU (§{sec_lstm})** | $2d$ / $d$ | Secuencial ($T$ pasos) | Exactitud de $1.00$ en recuerdo diferido con $T=200$ y un sesgo de $+5$ en la puerta de retención | **$1.29$-$1.30$** ($4.3\text{M}$ / $3.8\text{M}$) |

<!--en:234f6699-->
| **minGRU (§{sec_linear-recurrence})** | $d$ | Barrido asociativo | Exactitud de $1.00$ en recuerdo diferido con $T=1000$ y las escalas temporales de S4D | $1.34$-$1.35$ ($2.8\text{M}$) |

<!--en:8d6f322e-->
| **S4D (§{sec_ssm})** | $dN$ | Convolución mediante FFT o barrido | $1.00$ en recuerdo diferido con retardo fijo de $T=1000$ pasos y $\le 0.20$ en copia selectiva | — |

<!--en:b8959ea8-->
| **Mamba (§{sec_mamba})** | $HN$ ($H=2d$) | Barrido y barrido adjunto | **$0.98+$** en copia selectiva de $1{,}024$ pasos | **$1.30$** ($4.0\text{M}$) |

<!--en:7b2a412f-->
::: {.slide title="Comparación general de los mezcladores de secuencias del capítulo §{num:chap_modern_rnn} (2/2)"}

<!--en:9f67ec88-2-->
[Síntesis de las arquitecturas]{.kicker}

<!--en:3a4b938d-2-->
| Mezclador de secuencias | Estado por capa durante la generación | Método de entrenamiento paralelo | Resultado principal del benchmark sintético | WikiText-103 ($d=256$) |

<!--en:70bdef49-->
| **Atención lineal con compuertas (§{sec_matrix-state})** | $d^2 / h$ | Operaciones GEMM por segmentos y barrido | Capacidad de recuperación $\propto d^2/h$. Superpone los valores asociados sucesivamente a una misma clave | — |

<!--en:c68b89c5-->
| **Gated DeltaNet (§{sec_deltanet})** | $d^2 / h$ | Cálculo por segmentos con resolución de sistemas triangulares y barrido | Exactitud de recuperación de **$0.96+$** al consultar claves reasignadas con pocos pasos entre escrituras. La exactitud se satura cuando $n \gg d_k$ | $1.16$ tras $8{,}000$ pasos ($3.6\text{M}$) |

<!--en:b23b6c83-->
| **Atención causal** | $2dT$ | FlashAttention / operaciones GEMM fusionadas | **$1.00$** con cualquier número de pares evaluado. Costo de cálculo $O(T^2)$ y caché $O(T)$ | $1.38$-$1.39$. Tras $8{,}000$ pasos, $1.18$ sin convolución y $1.15$ con convolución ($3.3\text{M}$) |

<!--en:bb3f09ac-->
| **Híbrido (`GA` / `GGGA`, §{sec_hybrids})** | Estados de tamaño fijo más $2dT$ por cada capa de atención intercalada | Cálculo por segmentos y atención | Exactitud de recuperación de **$1.00$** con cualquier número de pares evaluado. Según la configuración, reducción de la memoria de la caché de $4\times$-$8\times$ | $1.15$ tras $8{,}000$ pasos ($3.5\text{M}$) |

<!--en:3d44b09b-->
::: {.slide title="Cuándo elegir cada arquitectura de secuencias"}

<!--en:da2e254b-->
[Criterios de diseño]{.kicker}

<!--en:91c3daab-->
- **Flujos de duración ilimitada y procesamiento en dispositivos locales (`Mamba` / `S4D` / `GRU`):** Son las arquitecturas más adecuadas para flujos de audio, robótica y sensores que requieren memoria y latencia por paso estrictamente constantes, de orden $O(1)$.

<!--en:827315dd-->
- **Modelos fundacionales de contexto largo (híbrido 3:1 o 7:1):** Intercalar unas pocas capas GQA entre capas `GatedDeltaNet` / `Mamba-2` con cálculo por segmentos permite un prefill rápido, reduce la memoria de la caché KV de $4\times$ a $8\times$ y alcanza una exactitud de recuperación del $100\%$.

<!--en:448e0ba9-->
::: {.slide title="Repaso de conceptos: cota de Welch y memoria de los modelos híbridos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8bf0cb0e-->
Resolver estos tres ejercicios finales:

<!--en:57e6de21-->
1. Según la cota de Welch, ¿qué límite inferior tiene la media de los cuadrados de los productos internos entre pares de claves distintas si hay $m = 33$ claves unitarias en una cabeza de dimensión $d_k = 8$? ¿Cómo se compara con el valor esperado para claves unitarias aleatorias?

<!--en:b94f69bc-->
2. En una GPU de $80\text{ GB}$, los pesos del modelo ocupan $16\text{ GB}$ y quedan $64\text{ GB}$ para las cachés de inferencia. Con $T = 128\text{K}$ tokens ($512\text{ MB}$ por capa de GQA y $2\text{ MB}$ por capa recurrente), ¿cuántas secuencias de $128\text{K}$ tokens puede atender a la vez un Transformer de 32 capas? ¿Y un modelo híbrido de 32 capas con $4$ capas de atención?

<!--en:001c263c-->
3. ¿Por qué falla una memoria matricial de 1 capa con `conv_width=1` cuando la clave y su valor llegan en tokens consecutivos $(t-1, t)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:02cabb8f-->
1. La cota inferior de Welch es $\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$ (frente al valor esperado de $1/8 = \mathbf{0.1250}$ para claves unitarias aleatorias).

<!--en:28816659-->
2. **Transformer de 32 capas:** $32 \times 0.5\text{ GB} = 16\text{ GB/seq} \implies 64 / 16 = \mathbf{4\text{ sequences}}$. **Modelo híbrido de 32 capas ($4$ de atención + $28$ recurrentes):** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/seq} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ sequences}}$ ($7.5\times$ más secuencias atendidas a la vez).

<!--en:519d77a9-->
3. Con `conv_width=1`, las proyecciones $\mathbf{k}_t$ y $\mathbf{v}_t$ del paso $t$ dependen solo de $x_t$ (el token del valor). Por eso el producto exterior $\mathbf{v}_t \mathbf{k}_t^\top$ no recibe información del token de la clave $x_{t-1}$. Una convolución causal de anchura 4 combina $(x_{t-1}, x_t)$ en el mismo paso.

<!--en:dee6e157-->
::: {.slide title="Resumen: arquitecturas híbridas y límites de un estado de tamaño fijo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4b65ddb8-->
| Principio o componente | Resultado matemático o arquitectónico | Consecuencia práctica |

<!--en:dd6ef74c-->
| **Cota por recuento de bits** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | La capacidad de recuperación de un estado de tamaño fijo es independiente de la longitud del contexto $T$ |

<!--en:02bb44ae-->
| **Cota de Welch para el solapamiento de claves** | $\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ para $m > d_k$ | La lectura lineal de la memoria matricial pierde exactitud cuando el número de claves almacenadas supera la dimensión de la cabeza $d_k$ |

<!--en:dbca6bfa-->
| **Aumento de la anchura del estado** | Las $h$ cabezas de $d_h \times d_h$ almacenan en total $d \cdot d_h$ elementos | Al cuadruplicar la dimensión de cada cabeza $d_h$ con una anchura del modelo $d$ fija, se cuadruplica la capacidad de recuperación de pares |

<!--en:1f9b5645-->
| **Convolución causal corta** | Convolución causal por canal de anchura 4 (`Conv1d`) antes de QKV | Esencial para asociar los tokens adyacentes de la clave y de su valor en una sola escritura en la matriz |

<!--en:ec37e5bd-->
| **Modelo híbrido de recurrencia y atención** | Proporción 3:1 o 7:1 de capas `GatedDeltaNet` o `Mamba-2` respecto a las de GQA | Restablece una exactitud de recuperación del $100\%$ en la tarea de recuperación asociativa y, en contextos de $128\text{K}$-$256\text{K}$ tokens, reduce la memoria de la caché KV de $4\times$ a $8\times$ |
