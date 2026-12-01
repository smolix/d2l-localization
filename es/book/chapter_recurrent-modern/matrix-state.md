<!--en:17f19eff-->
# Recurrencias con estado matricial

<!--en:1408ca56-->
Los modelos selectivos de espacio de estados de la :numref:`sec_mamba` deciden, token por token, qué conservar y durante cuánto tiempo. Sin embargo, aún no nos hemos preguntado cuántas asociaciones distintas puede almacenar y recuperar un estado de tamaño fijo. Gran parte del modelado del lenguaje requiere *recuperación asociativa* (en inglés, associative recall). Consiste en asociar una clave a un valor (`rate = 0.05` o *«Mira es la ingeniera de la nave»*) y recuperar ese valor cientos de tokens después, cuando reaparece la clave. Los Transformers resuelven esta tarea al guardar todas las claves anteriores y sus valores en una caché KV que crece con la secuencia y comparar la consulta con cada clave. ¿Puede un estado recurrente de tamaño fijo almacenar y recuperar también pares clave-valor? ¿Cómo varía su capacidad con el tamaño del estado?

<!--en:7f17cf58-->
Sí, si el estado es una *matriz* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ que actualizamos al sumar productos exteriores $\mathbf{v}_t \mathbf{k}_t^\top$ y consultamos mediante el producto matriz-vector $\mathbf{S}_t \mathbf{q}_t$. Ya vimos dos ejemplos de esta estructura. En la :numref:`sec_windowed-linear-attention` vimos la atención lineal sin normalizar. En la :numref:`sec_mamba` vimos que Mamba usa una matriz de $H \times N$ con una fila por canal y una columna por componente del estado. A continuación deducimos la ley exacta de escalado del error de recuperación y de la capacidad de las memorias matriciales que suman productos exteriores. Añadimos un factor de decaimiento escalar dependiente de la entrada para olvidar pares antiguos. Establecemos la *dualidad del espacio de estados* (en inglés, state space duality) entre las recurrencias con estado matricial y decaimiento y la atención lineal con máscara causal. Implementamos el algoritmo de entrenamiento por segmentos (`chunked_linear_attention`), que aprovecha el hardware de forma eficiente. Por último, comprobamos si las capas `GatedLinearAttention` entrenadas cumplen la ley teórica de capacidad en la tarea de recuperación asociativa con múltiples consultas.

<!--en:0c392e24-->
## Una memoria asociativa

<!--en:73238bd4-->
### Escritura y lectura de pares

<!--en:54eae992-->
La memoria asociativa más sencilla almacena pares mediante la suma de productos exteriores. Veamos un ejemplo en $\mathbb{R}^2$. Asociemos las claves unitarias ortogonales $\mathbf{k}_1 = (1, 0)^\top$ y $\mathbf{k}_2 = (0, 1)^\top$ a los valores escalares $v_1 = 3$ y $v_2 = 5$, respectivamente. Almacenamos los pares en el vector fila $\mathbf{S} = v_1 \mathbf{k}_1^\top + v_2 \mathbf{k}_2^\top = (3, 5)$. Al multiplicar el vector fila por cualquiera de las dos claves, recuperamos su valor sin error ($\mathbf{S}\mathbf{k}_1 = 3$ y $\mathbf{S}\mathbf{k}_2 = 5$). Si añadimos un tercer par con clave $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ y valor $v_3 = 7$, hay solapamiento entre $\mathbf{k}_3$ y cada una de las otras claves, $\mathbf{k}_1$ y $\mathbf{k}_2$. Así, $\mathbf{S}$ pasa a ser $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$ y la consulta con $\mathbf{k}_1$ devuelve $7.95$ en lugar de $3$. Si el espacio de claves tiene dos dimensiones, se pueden almacenar como máximo dos claves ortogonales sin interferencia entre pares.

<!--en:d9f524c8-->
En general, con vectores de clave $\mathbf{k}_t \in \mathbb{R}^{d_k}$, vectores de valor $\mathbf{v}_t \in \mathbb{R}^{d_v}$ y vectores de consulta $\mathbf{q}_t \in \mathbb{R}^{d_k}$, el estado es una matriz $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$. En cada paso la actualizamos y la leemos mediante las siguientes operaciones:

<!--en:47fc06ed-->
Cada escritura suma una matriz de rango uno $\mathbf{v}_t \mathbf{k}_t^\top$ que lleva la dirección de $\mathbf{k}_t$ a la de $\mathbf{v}_t$. Los vectores $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$ son proyecciones lineales aprendidas de la representación del token.

<!--en:c9c1690f-->
### Atención lineal

<!--en:22ff05d5-->
Al desenrollar la :eqref:`eq_ms-recurrence` a partir de $\mathbf{S}_0 = \mathbf{0}$, vemos que una recurrencia aditiva con estado matricial calcula la atención lineal causal sin normalizar (véase la :numref:`sec_windowed-linear-attention` y el trabajo de :citet:`Katharopoulos.Vyas.Pappas.ea.2020`):

<!--en:6090a26e-->
Si agrupamos los factores por la derecha, obtenemos cada salida $\mathbf{y}_t$ al ponderar cada valor anterior $\mathbf{v}_s$ por la similitud que mide el producto escalar $\mathbf{k}_s^\top \mathbf{q}_t$. Si los agrupamos por la izquierda, la suma de productos exteriores pasa de un paso al siguiente en el estado recurrente de tamaño fijo $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$.

<!--en:08d441d6-->
### Interferencia

<!--en:bec15793-->
¿Cuántos pares puede almacenar $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$ antes de que la interferencia entre pares supere a la señal? Al consultar la memoria con una clave unitaria almacenada $\mathbf{k}_j$ ($\|\mathbf{k}_j\| = 1$), podemos separar el valor que buscamos de la interferencia de los otros $n - 1$ pares:

<!--en:59a81a77-->
Para garantizar una lectura sin error con valores arbitrarios, las claves deben ser mutuamente ortogonales, y en $\mathbb{R}^{d_k}$ caben a lo sumo $d_k$ claves de ese tipo. Para claves unitarias aleatorias, podemos calcular con exactitud la esperanza del cuadrado de la norma de la interferencia.

<!--en:85b1d5a3-->
**Proposición.** Sean $\mathbf{k}_1, \ldots, \mathbf{k}_n$ claves independientes con distribución uniforme sobre la esfera unitaria de $\mathbb{R}^{d_k}$. Sean $\mathbf{v}_1, \ldots, \mathbf{v}_n \in \mathbb{R}^{d_v}$ vectores unitarios elegidos independientemente de las claves. Entonces, para cada clave almacenada, el error cuadrático esperado de recuperación es

<!--en:e5f1234f-->
**Demostración.** Al desarrollar el cuadrado de la norma de $\sum_{i \neq j} (\mathbf{k}_i^\top \mathbf{k}_j)\mathbf{v}_i$, los términos cruzados con $i \neq l$ se anulan en esperanza. En efecto, dada $\mathbf{k}_j$, los productos escalares $\mathbf{k}_i^\top \mathbf{k}_j$ y $\mathbf{k}_l^\top \mathbf{k}_j$ son independientes y tienen media cero. Como $\|\mathbf{v}_i\|^2 = 1$, quedan $n - 1$ términos diagonales de la forma $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2]$. Por la simetría de rotación de la esfera unitaria en $\mathbb{R}^{d_k}$, el cuadrado de cada coordenada de $\mathbf{k}_i$ tiene esperanza $1/d_k$. Por tanto, $\mathbb{E}[(\mathbf{k}_i^\top \mathbf{k}_j)^2] = 1/d_k$. Al sumar las contribuciones de los $n - 1$ pares que interfieren, obtenemos $(n - 1)/d_k$. $\blacksquare$

<!--en:fde9db7b-->
El error de recuperación depende de la razón de carga $(n - 1)/d_k$ y es independiente de *cuándo* se escribió cada par. Una memoria aditiva pierde pares por la acumulación de otros pares, no por el paso del tiempo.

<!--en:696b0e5a-->
Para comprobar empíricamente la :eqref:`eq_ms-capacity-law` en NumPy, `matrix_memory` escribe $n$ pares de claves unitarias y valores de un diccionario de códigos (en inglés, codebook) en $\mathbf{S} = \sum_{i=1}^n \mathbf{v}_i \mathbf{k}_i^\top$. Opcionalmente, las claves pueden compartir una dirección para introducir una correlación $\rho$. La función devuelve el error cuadrático medio de recuperación y la exactitud de recuperación por vecino más cercano entre los 256 vectores unitarios del diccionario:

<!--en:65fd7061-->
Evaluamos `matrix_memory` con distintos números de pares $n \in \{8, 16, \ldots, 512\}$, tanto para claves aleatorias independientes ($d_k \in \{32, 64, 128\}, \rho = 0$) como para claves correlacionadas ($d_k = 64, \rho = 0.5$). Representamos los errores cuadráticos de lectura junto con la recta teórica $(n - 1)/d_k$:

<!--en:c49f4300-->
En la gráfica y la tabla destacan dos propiedades:

<!--en:21174fba-->
1. **La capacidad de recuperación crece con el número total de elementos del estado $d_k d_v$:** Las curvas de error cuadrático coinciden con la recta $(n - 1)/d_k$. Con $n = d_k = d_v = 64$, el error cuadrático total es $\approx 1$ (tan grande como la señal unitaria $\|\mathbf{v}_j\|^2 = 1$) y la exactitud de recuperación por vecino más cercano sigue siendo $1.00$ (el $96\%$ con $n = 128$). ¿Por qué? Porque el vector de interferencia se distribuye de forma isótropa entre las $d_v$ dimensiones de los valores. Por tanto, su proyección sobre cualquier vector candidato del diccionario de códigos tiene varianza $\approx n / (d_k d_v)$. Con $d_v = d_k$, duplicar $d_k$ cuadruplica el número de elementos del estado $d_k d_v$ y el número de pares que se recuperan con una exactitud dada. Se alcanza el $96\%$ con $n = 32$ para $d_k = 32$ y con $n = 128$ para $d_k = 64$. Se alcanza el $94\%$ con $n = 512$ para $d_k = 128$. En el ejercicio :exref:`ex_ms-value-width` se varían $d_k$ y $d_v$ de forma independiente.

<!--en:af16c627-->
2. **La correlación entre claves impone un límite inferior irreducible al error:** Cuando las claves comparten una dirección con peso $\rho$, el solapamiento entre dos claves distintas es, en promedio, $\approx \rho^2$. Para valores de media cero, se obtiene el siguiente error cuadrático esperado:

   $$
   \mathbb{E}\,\big\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\big\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d_k}\Big)
   $$

   Si la media muestral del diccionario de códigos finito no es cero, se añade un término cuadrático en $n$ (véase el ejercicio :exref:`ex_ms-correlated-keys`). Como $\rho^4$ no disminuye al aumentar $d_k$, las claves correlacionadas ($\rho = 0.5$) reducen la exactitud de recuperación con $n = d_k = 64$ de $1.00$ a $0.49$.

<!--en:f74a1750-->
## Decaimiento

<!--en:707cfc85-->
### Olvido de pares antiguos

<!--en:fa3dd979-->
Sin decaimiento, todos los pares escritos permanecen en $\mathbf{S}_t$ con su peso íntegro, por lo que la interferencia crece sin límite con la longitud de la secuencia. Al multiplicar el estado por un factor de decaimiento escalar $a_t \in (0, 1)$ antes de cada escritura, reducimos el peso de los pares más antiguos:

<!--en:8c2f15ff-->
Con un factor de decaimiento constante $a$, un par escrito hace $\ell$ pasos tiene peso $a^\ell$. Los pesos suman $1/(1 - a)$, lo que da una ventana efectiva de $1/(1 - a)$ pares. Los cuadrados de los pesos, que intervienen en la varianza de la interferencia, suman $1/(1 - a^2)$. Por tanto, en régimen estacionario, la esperanza del cuadrado de la interferencia no supera $1 / ((1 - a^2) d_k)$, cualquiera que sea la longitud total de la secuencia (ejercicio :exref:`ex_ms-sliding-window`). Calcular $a_t$ a partir del token de entrada permite que cada cabeza conserve su estado durante un tramo de la secuencia y lo borre en los límites entre temas o entre cláusulas. (RetNet usa un factor de decaimiento fijo por cabeza :cite:`Sun.Dong.Huang.ea.2023`. Mamba-2 usa un factor de decaimiento escalar por cabeza que depende de la entrada :cite:`Dao.Gu.2024`. En la atención lineal con compuertas (en inglés, gated linear attention), el decaimiento es vectorial, con un factor por coordenada de la clave, $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ :cite:`Yang.Wang.Shen.ea.2024`. Aquí usamos un solo factor de decaimiento escalar por cabeza que depende de la entrada.)

<!--en:f49f0942-->
### Los modelos selectivos de espacio de estados como memorias matriciales

<!--en:524ea3a2-->
Tomemos los estados de los $H$ canales, $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$, del modelo selectivo de espacio de estados de Mamba (véase la :numref:`sec_mamba`). Omitimos la conexión de salto (en inglés, skip connection) $D_c x_{t,c}$. Al apilar esos estados como filas de una matriz $\mathbf{S}_t \in \mathbb{R}^{H \times N}$, vemos que Mamba ya tiene la forma de una recurrencia con estado matricial y decaimiento:

<!--en:1f0370bd-->
Al comparar los términos con los de la :eqref:`eq_ms-decay`, identificamos el vector de valor $\mathbf{v}_t = \boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$, el vector de clave $\mathbf{k}_t = \mathbf{B}_t \in \mathbb{R}^N$ y el vector de consulta $\mathbf{q}_t = \mathbf{C}_t \in \mathbb{R}^N$. La única diferencia es que la matriz de decaimiento de Mamba, $\mathbf{E}_t \in \mathbb{R}^{H \times N}$, varía tanto entre canales como entre componentes del estado. Si restringimos $\mathbf{E}_t$ a un único escalar $a_t$ por cabeza, obtenemos Mamba-2 :cite:`Dao.Gu.2024` (ejercicio :exref:`ex_ms-mamba`). Esta restricción permite usar la forma dual mediante multiplicación de matrices que veremos a continuación.

<!--en:1d563f52-->
## La forma dual

<!--en:7bab332e-->
### Desenrollado de la recurrencia con decaimiento

<!--en:e662ade6-->
Al desenrollar la recurrencia de la :eqref:`eq_ms-decay` a partir de $\mathbf{S}_0 = \mathbf{0}$, vemos que un par escrito en el paso $s$ llega al paso $t \ge s$ atenuado por el producto acumulado de los factores de decaimiento $L_{ts} = a_{s+1} a_{s+2} \cdots a_t$:

<!--en:aebf667d-->
Si apilamos los vectores $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{y}_t$ como filas de las matrices $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$, respectivamente, y fijamos $L_{ts} = 0$ para $s > t$, obtenemos la *forma dual*:

<!--en:5922a188-->
La :eqref:`eq_ms-semiseparable` expresa la atención lineal causal con una *máscara de decaimiento aprendida y dependiente de la entrada* $\mathbf{L}$. :citet:`Dao.Gu.2024` llaman a esta correspondencia *dualidad del espacio de estados* (SSD). Evaluar la :eqref:`eq_ms-semiseparable` mediante una recurrencia paso a paso requiere $O(T d_v d_k)$ operaciones y $O(d_v d_k)$ de memoria. Con la matriz completa $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ de $T \times T$, el cálculo se efectúa mediante multiplicaciones de matrices en paralelo y requiere $O(T^2(d_k + d_v))$ operaciones y $O(T^2)$ de memoria. Implementemos ambas formas. Empecemos por la recurrencia secuencial paso a paso, `linear_attention_recurrent`:

<!--en:be53f146-->
A continuación, `decay_mask(log_a)` construye la matriz triangular inferior de decaimiento $L_{ts} = \exp(\sum_{r=s+1}^t \log a_r)$ mediante sumas acumuladas. Así, `linear_attention_dual` puede calcular $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ en todas las posiciones a la vez:

<!--en:5dbd7fcc-->
### Cálculo por segmentos

<!--en:d5b3a7c5-->
Ninguna de las dos formas por sí sola es ideal para entrenar en GPU. La recurrencia por token ejecuta $T$ pasos secuenciales con muy poco trabajo en cada uno, mientras que la forma dual completa construye en memoria una matriz de $T \times T$ por cabeza. La *segmentación* (en inglés, chunking) combina las ventajas de ambas formas al dividir la secuencia en $T / m$ segmentos de longitud $m$ (véase la :numref:`fig_ms-semiseparable`). Cualquier factor de decaimiento entre segmentos $L_{ts}$ se expresa como (decaimiento desde la clave hasta el final de su segmento) $\times$ (producto de los factores de decaimiento de los segmentos intermedios) $\times$ (decaimiento desde el inicio del segmento de la consulta hasta la consulta). Por tanto, cada bloque de $\mathbf{L}$ situado bajo la diagonal tiene rango $1$, y el bloque correspondiente de $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ tiene rango a lo sumo $d_k$. La matriz de estado de $d_v \times d_k$ que pasa de un segmento al siguiente resume por completo la contribución de esos bloques (ejercicio :exref:`ex_ms-rank-one`).

<!--en:3d0629df-->
![Máscara $\mathbf{L}$ de la :eqref:`eq_ms-semiseparable` para factores de decaimiento aleatorios, dividida en bloques según los segmentos de la secuencia. Los bloques de la diagonal (con contorno azul) son pequeños productos de atención enmascarada que se calculan en paralelo. Cada bloque bajo la diagonal (con contorno naranja) tiene rango uno en $\mathbf{L}$ y rango a lo sumo $d_k$ en $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$. El estado que pasa de un segmento al siguiente (flechas) recoge la contribución de esos bloques. El sombreado se aclara a medida que se acumula el decaimiento.](../img/mdl-modernrnn-semiseparable.svg)

<!--en:676da4f0-->
Numeramos las posiciones de cada segmento de $1$ a $m$. El algoritmo `chunked_linear_attention` consta de tres pasos que se ejecutan por lotes:

<!--en:3047b8ac-->
1. **Dentro de cada segmento (bloques diagonales):** Evaluamos la forma dual de la :eqref:`eq_ms-semiseparable` en paralelo en todos los segmentos de longitud $m$, cada uno con su máscara de decaimiento de $m \times m$.

<!--en:924f9621-->
2. **Entre segmentos (estados al final de cada segmento):** Sea $\gamma^{(c)} = a_1 \cdots a_m$ el factor de decaimiento total del segmento $c$. El estado al final del segmento $c$ satisface la recurrencia lineal entre segmentos

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\, \mathbf{S}^{(c-1)} + \sum_{t=1}^{m}
   L_{mt}\, \mathbf{v}_t \mathbf{k}_t^\top,$$

   que `d2l.linear_scan` evalúa para los $T / m$ segmentos en $\lceil \log_2(T/m) \rceil$ rondas.

<!--en:1260dfe1-->
3. **Lectura del estado anterior (bloques bajo la diagonal):** Sumamos $(a_1 \cdots a_t)\,\mathbf{S}^{(c-1)}\mathbf{q}_t$ a la salida de cada posición $t$ del segmento $c$.

<!--en:f7c00f01-->
Ahora casi todas las operaciones de punto flotante corresponden a multiplicaciones de matrices densas y el consumo máximo de memoria de trabajo baja de $O(T^2)$ a $O(Tm + (T/m) d_v d_k)$.

<!--en:be75fd21-->
Comprobemos que, para una secuencia de longitud $T = 512$, la recurrencia secuencial, la forma dual completa y el algoritmo por segmentos con tamaños $m \in \{16, 64, 256\}$ coinciden con la precisión de float32.

<!--en:969fb426-->
Los resultados de todas las formas coinciden con un error relativo de $\sim 10^{-6}$ (en el ejercicio :exref:`ex_ms-operations` se analiza el tamaño óptimo del segmento $m$).

<!--en:03ba5c53-->
## Una capa de atención lineal con compuertas

<!--en:2cdc020d-->
### La capa

<!--en:43fb5364-->
`GatedLinearAttention` implementa un mezclador de secuencias mediante atención lineal por segmentos con múltiples cabezas. Para cada cabeza $h$, calcula un factor de decaimiento escalar dependiente de la entrada $a_{t,h} = \sigma(\mathbf{w}_h^\top \mathbf{x}_t + b_h)$. Inicializamos los sesgos con `init_decays` para que las escalas temporales iniciales $\tau_h$ ($a_{t,h} \approx e^{-1/\tau_h}$) abarquen el intervalo de $[4, 256]$ pasos y se distribuyan uniformemente en escala logarítmica entre las cabezas.

<!--en:500c3b18-->
Aislamos la actualización de la memoria en el método `memory`. Así, en la :numref:`sec_deltanet` podremos crear una subclase de `GatedLinearAttention` que use la regla delta para actualizar la memoria sin duplicar el resto del bloque. Las funciones `heads_to_batch` y `batch_to_heads` combinan el eje de cabezas con el eje de lote y vuelven a separarlos, respectivamente.

<!--en:1743c351-->
En la pasada hacia adelante (véase la :numref:`fig_ms-gla-layer`):

<!--en:6024ab52-->
1. Una convolución causal por canal con un núcleo de anchura 4 y la activación SiLU mezclan tokens adyacentes para obtener $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$. Así, en una sola capa, el token de valor en la posición $t$ puede asociarse directamente al token de clave en la posición $t - 1$ (en la :numref:`sec_hybrids` se evalúa el efecto de eliminar esta convolución).

<!--en:906fcbd5-->
2. Normalizamos las consultas y las claves para que su norma $\ell_2$ sea uno, como en la :eqref:`eq_ms-capacity-law`.

<!--en:69cd6401-->
3. Normalizamos la lectura de cada cabeza por su media cuadrática, la multiplicamos por la compuerta $\textrm{SiLU}(\mathbf{W}_g \mathbf{x}_t)$ y proyectamos el resultado de nuevo a la anchura $d$ :cite:`Yang.Wang.Shen.ea.2024`.

<!--en:a2fecba2-->
![Capa de atención lineal con compuertas. Una proyección y una convolución causal corta producen las consultas, las claves y los valores de cada cabeza. Una segunda proyección determina el factor de decaimiento $a_t$ de cada cabeza. La memoria matricial se calcula por segmentos. En cada cabeza, la lectura se normaliza por su media cuadrática. El resultado se multiplica por una compuerta calculada a partir de la entrada y se proyecta de nuevo a la anchura $d$.](../img/mdl-modernrnn-gla-layer.svg)

<!--en:a9dfdd80-->
### Recuperación asociativa

<!--en:3520e417-->
¿Almacena una red neuronal entrenada los pares en su estado matricial según la ley de capacidad $O(d_k d_v)$ que dedujimos para claves aleatorias? Lo comprobamos con el benchmark sintético de *recuperación asociativa con múltiples consultas* (en inglés, multi-query associative recall) :cite:`Arora.Eyuboglu.Timalsina.ea.2024`. Cada secuencia presenta $n$ pares clave-valor. Cada par consta de un token de clave distinto seguido de un token de valor elegido al azar entre 4 clases. A continuación puede haber tokens de relleno y, al final, las $n$ claves reaparecen en orden aleatorio como consultas. (Las opciones `num_rebound` y `gap` permiten asignar un nuevo valor a algunas de las claves para reemplazar el anterior. Las usaremos en la :numref:`sec_deltanet`.)

<!--en:2313cf0b-->
Examinemos una secuencia corta con 4 pares y 1 clave a la que se asigna un nuevo valor (los tokens `0..3` representan valores, los tokens `4..515` representan claves y `516` es el token de relleno):

<!--en:1110dfe7-->
Guardamos el sistema de entrenamiento `train_recall`, que entrena un modelo durante 2000 pasos con AdamW (tasa de aprendizaje máxima de $0.01$ con calentamiento cosenoidal). El número de pares varía cíclicamente entre los valores $n \in \{4, 8, 16, 32, 64\}$. Para cada número de pares, el sistema mide la exactitud de recuperación en 1024 secuencias nuevas.

<!--en:d6b11775-->
Variamos la capacidad del estado matricial *sin* cambiar el ancho del modelo y con un número de parámetros casi idéntico entre configuraciones. En `memory_model(num_heads)`, fijamos en $d = 32$ el ancho de un `SeqLM` de dos bloques y lo repartimos entre $h \in \{8, 4, 2\}$ cabezas de dimensión $e = d / h \in \{4, 8, 16\}$:

<!--en:385f4e66-->
Como cada cabeza mantiene una matriz de estado de $e \times e$, el número total de elementos del estado por capa es $h \cdot e^2 = d \cdot e \in \{128, 256, 512\}$. El número total de parámetros es casi idéntico en las tres configuraciones (unos $37{,}000$). Entrenamos dos veces cada configuración de cabezas con `train_recall`:

<!--en:83e54df0-->
Presentamos en una gráfica y una tabla la exactitud media de recuperación en función del número de pares $n \in \{4, 8, 16, 32, 64\}$. Así se ve cómo crece la capacidad de recuperación con el número total de elementos del estado.

<!--en:18be78bc-->
Con 4 pares, las tres configuraciones alcanzan una exactitud de $\ge 98\%$. A medida que aumenta el número de pares, la capacidad de recuperación crece en proporción al número de elementos del estado. Al duplicar la capacidad del estado de 128 elementos ($8 \times 4^2$) a 256 elementos ($4 \times 8^2$), se duplica aproximadamente el número de pares que se recuperan con una exactitud dada. Con 64 pares, la exactitud de recuperación pasa de $\sim 0.50$ a $\sim 0.75$. La configuración de 512 elementos ($2 \times 16^2$) supera a la de 128 elementos siempre que el número de pares es $\ge 16$.

<!--en:25d350da-->
Toda memoria matricial aditiva tiene una limitación estructural. Al escribir $\mathbf{v}_t \mathbf{k}_t^\top$, la nueva contribución *se suma* al valor ya asociado a la clave $\mathbf{k}_t$. Si asignamos un nuevo valor a esa clave, al consultarla obtenemos una superposición del valor anterior y el nuevo. En la :numref:`sec_deltanet` veremos cómo enseñar a la memoria a *sobrescribir* el valor asociado a una clave.

<!--en:30ac03ff-->
## Resumen

<!--en:a435fbad-->
Un estado matricial $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ almacena pares clave-valor mediante la escritura de productos exteriores $\mathbf{v}_t \mathbf{k}_t^\top$ y recupera los valores mediante consultas lineales $\mathbf{S}_t \mathbf{q}_t$. Al desenrollar esta recurrencia, obtenemos la atención lineal causal. El modelo selectivo de espacio de estados de Mamba es un caso particular con clave $\mathbf{B}_t$ y consulta $\mathbf{C}_t$. Con claves unitarias aleatorias, la interferencia entre pares hace que el valor esperado del error cuadrático de recuperación sea $(n - 1)/d_k$ tras $n$ escrituras. La capacidad de recuperación por vecino más cercano crece con el número total de elementos del estado $d_k d_v$. Si añadimos a cada cabeza un factor de decaimiento escalar $a_t \in (0, 1)$ dependiente de la entrada, se atenúa la contribución de los pares antiguos. Así obtenemos la *dualidad del espacio de estados* entre la recurrencia y la atención lineal con máscara causal $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$. El cálculo de esta forma dual por segmentos combina la multiplicación de matrices en paralelo dentro de cada segmento con un barrido entre segmentos y requiere $O(T)$ de memoria. En la tarea de recuperación asociativa con múltiples consultas, comparamos configuraciones con un número similar de parámetros. Al duplicar el número de elementos del estado de una capa `GatedLinearAttention`, se duplica aproximadamente el número de pares que puede recuperar. Sin embargo, las escrituras puramente aditivas siguen sin poder sobrescribir el valor ya asociado a una clave.

<!--en:2294243a-->
## Ejercicios

<!--en:17cf6afe-->
1. **Mamba como memoria matricial.** En la expresión
   $\mathbf{S}_t = \mathbf{E}_t \odot \mathbf{S}_{t-1} +
   (\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\, \mathbf{B}_t^\top$, con
   $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\,
   \boldsymbol{\Lambda})$, obtenemos los logaritmos de los factores de decaimiento al multiplicar cada fila $c$ de la matriz de tasas por el tamaño de paso correspondiente $\Delta_{t,c}$.
    1. ¿Qué condiciones deben cumplir $\boldsymbol{\Delta}_t$ y las tasas $\boldsymbol{\Lambda}$ para que $\mathbf{E}_t$ sea un múltiplo escalar de la matriz de unos y la actualización tenga la forma de la :eqref:`eq_ms-decay`? ¿Cuáles de estas condiciones impone Mamba-2 y qué magnitudes siguen dependiendo de la entrada?
    1. Para cada forma de decaimiento de esta sección (RetNet, Mamba-2, atención lineal con compuertas y Mamba), cuente cuántos valores dependientes de la entrada determinan, por token, el decaimiento del estado de una cabeza con $d_v \times d_k$ elementos.
   :exlabel:`ex_ms-mamba`

<!--en:00d905e4-->
1. **Bloques de rango uno.** Sean $p_t = a_1 a_2 \cdots a_t$ los productos acumulados de los factores de decaimiento de la :eqref:`eq_ms-semiseparable`.
    1. Exprese $L_{ts}$ en función de los productos $p_t$. Demuestre que toda submatriz de $\mathbf{L}$ tiene rango uno si su menor índice de fila es mayor o igual que su mayor índice de columna.
    1. Deduzca que todo bloque de $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ que relaciona un segmento con otro anterior tiene rango a lo sumo $d_k$. Identifique dónde aplica `chunked_linear_attention` los factores de decaimiento correspondientes a las consultas y a las claves de ese bloque.
    1. Con un factor de decaimiento por coordenada de la clave, la actualización es $\mathbf{S}_t = \mathbf{S}_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t
       \mathbf{k}_t^\top$ y el decaimiento ya no se expresa mediante una única máscara $\mathbf{L}$ que multiplique a $\mathbf{Q}\mathbf{K}^\top$. Escriba la puntuación entre la consulta $t$ y la clave $s$ tras aplicar el decaimiento. Demuestre que un bloque que relaciona dos segmentos sigue teniendo rango a lo sumo $d_k$.
   :exlabel:`ex_ms-rank-one`

<!--en:1b22bd61-->
1. **Recuento de operaciones.** Cuente cada operación de multiplicación y suma como dos operaciones de punto flotante, fije $d_k = d_v = d$ y conserve los términos dominantes.
    1. Cuente las operaciones de la recurrencia, de la forma dual y de la forma por segmentos para una secuencia de longitud $T$ y segmentos de tamaño $m$. Desglose el recuento de la forma por segmentos según las tres partes del algoritmo.
    1. Demuestre que, si $m \le d$, el costo de la forma por segmentos es a lo sumo el de la recurrencia multiplicado por una constante pequeña. Calcule el cociente entre el número de operaciones de la forma por segmentos y el de la forma dual para $T = 4096$, $d = 64$ y $m = 256$.
    1. Modele el tiempo de cada esquema de ejecución como el cociente entre el número de operaciones y el throughput $P$, más un tiempo fijo $\tau$ por paso secuencial. La recurrencia requiere $T$ pasos y la forma por segmentos, $T/m$. Determine el tamaño de segmento que minimiza el tiempo de la forma por segmentos y calcule ese tamaño para $T = 4096$, $d = 64$, $P = 10^{13}$ operaciones por segundo y $\tau = 5\,\mu\textrm{s}$. Según el modelo, ¿cuántas veces más rápida es la forma por segmentos que la recurrencia?
   :exlabel:`ex_ms-operations`

<!--en:5f715f8d-->
1. **Claves correlacionadas.** ● Las claves con $\rho > 0$ de `matrix_memory` se obtienen al normalizar $\sqrt{1-\rho^2}\, \mathbf{g}_i + \rho\,
   \mathbf{c}$. Los vectores unitarios aleatorios $\mathbf{g}_i$ son independientes y el vector unitario $\mathbf{c}$ es común a todas las claves. La fórmula del texto modela el solapamiento entre dos claves distintas como $\rho^2 + \epsilon_{ij}$, con términos $\epsilon_{ij}$ independientes, de media cero y varianza $(1-\rho^2)^2/d_k$. El modelo también supone que los valores tienen media cero.
    1. Los valores de `matrix_memory` proceden de un diccionario de códigos de 256 vectores aleatorios cuya media $\bar{\mathbf{v}}$ no es exactamente cero. Demuestre que esto añade al error cuadrático esperado un término proporcional a $(n-1)(n-2)\,
       \|\bar{\mathbf{v}}\|^2$ y compare su predicción completa con los errores medidos.
    1. Centre el diccionario de códigos (reste la media a cada vector y vuelva a normalizar cada uno). Compruebe que la curva deja de curvarse hacia arriba.
    1. Mida el error y la exactitud de recuperación para $\rho \in \{0, 0.25, 0.5,
       0.75\}$ con $d_k = 64$ y con $d_k = 256$. ¿Para qué valores de $\rho$ sigue siendo ventajoso aumentar la anchura de la clave? ¿En qué casos se aproxima el error a $(n-1)
       \rho^4$?
   :exlabel:`ex_ms-correlated-keys`

<!--en:711ec0c7-->
1. [code] **Claves y valores de distinta anchura.** ● Modifique `matrix_memory` para que los valores tengan su propia anchura `d_v` y el diccionario de códigos contenga 256 vectores unitarios aleatorios en $\mathbb{R}^{d_v}$.
    1. Mantenga $n/(d_k d_v) = 1/32$ y mida la exactitud de recuperación para $(d_k, d_v) = (64,
       64)$, $(256, 16)$ y $(16, 256)$. ¿Depende esa exactitud solo del producto $d_k d_v$?
    1. Demuestre que el valor esperado del error cuadrático de lectura no depende de $d_v$. Por tanto, esa magnitud no explica los resultados que obtuvo.
    1. Cada vector del diccionario de códigos se asocia a unas $n/256$ claves. Demuestre que el solapamiento de esas claves con la clave consultada añade una componente en la dirección de ese vector, con una varianza de aproximadamente $n/(256\, d_k)$. Use este resultado para explicar con qué formas de la matriz de estado deja de cumplirse la ley del producto.
   :exlabel:`ex_ms-value-width`

<!--en:2c2e8660-->
1. [code] **El decaimiento como ventana deslizante.** ● Añada un factor de decaimiento constante $a$ a `matrix_memory` para que el par escrito $\ell$ pasos antes del final contribuya a la memoria final con peso $a^\ell$.
    1. Con $d_k = 64$ y $n = 256$, mida por separado la exactitud de recuperación de la cuarta parte más antigua de los pares y de la cuarta parte más reciente, para $a \in \{1, 0.99,
       0.95, 0.9\}$. ¿Qué ganan los pares más recientes con el decaimiento y qué pierden los más antiguos?
    1. A partir de la demostración de la proposición, deduzca que, para cualquier clave, la esperanza del cuadrado de la interferencia es a lo sumo $1 / ((1-a^2)\, d_k)$. Demuestre que, para cualquier $a < 1$, como máximo unos $d_k / e$ pares tienen una señal al cuadrado $a^{2\ell}$ que supera esa cota.
   :exlabel:`ex_ms-sliding-window`

<!--en:8afd5e9c-->
[Discusiones](https://d2l.discourse.group/t/36783)

<!--en:4bc4427d-->
Recurrencias con estado matricial y atención lineal con compuertas<br>**memoria de pares clave-valor mediante productos exteriores · leyes de capacidad e interferencia · dualidad del espacio de estados · entrenamiento por segmentos**

<!--en:6488f651-->
::: {.slide title="De los estados vectoriales a las matrices asociativas de pares clave-valor"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:02923d0a-->
- **Recuperación asociativa:** Tanto en el lenguaje como en el código, se asocian continuamente claves a valores (`rate = 0.05`) y se recuperan esos valores cientos de tokens después.

<!--en:bc56dae6-->
- **Estado matricial mediante productos exteriores:** Al pasar de $\mathbf{h}_t \in \mathbb{R}^d$ a $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$, se escribe cada par como un producto exterior de rango 1 orientado por la clave. La lectura se obtiene mediante $\mathbf{S}_t \mathbf{q}_t$.

<!--en:11907a2c-->
::: {.slide title="Escrituras por productos exteriores e interferencia entre pares en dimensión 2"}

<!--en:9914b045-->
[Intuición geométrica]{.kicker}

<!--en:fd786e2a-->
- **Lectura exacta con hasta $d_k$ claves ortogonales:** En $\mathbb{R}^2$, las claves ortogonales $\mathbf{k}_1 = (1, 0)^\top, \mathbf{k}_2 = (0, 1)^\top$ no interfieren entre sí ($\mathbf{k}_1^\top \mathbf{k}_2 = 0$).

<!--en:2808fd64-->
- **Interferencia entre pares cuando $n > d_k$:** Añadir una tercera clave $\mathbf{k}_3 = (1, 1)^\top / \sqrt{2}$ con valor $v_3 = 7$ introduce una interferencia de $7/\sqrt{2}$ en la lectura $\mathbf{S}\mathbf{k}_1 \approx 7.95$.

<!--en:388564bc-->
::: {.slide title="La recurrencia matricial equivale a la atención lineal sin normalizar"}

<!--en:6c58586f-->
[Agrupación por la izquierda o por la derecha]{.kicker}

<!--en:351162c9-->
- **Agrupación por la izquierda (recurrencia):** Se acumula la suma en $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$. El tamaño del estado es $O(d_v d_k)$ y cada token decodificado requiere $O(d_v d_k)$ operaciones.

<!--en:208b5b2c-->
- **Agrupación por la derecha (atención):** Los productos escalares $\mathbf{k}_s^\top \mathbf{q}_t$ se calculan en los distintos segmentos mediante operaciones GEMM en paralelo en los Tensor Core.

<!--en:8eec64e8-->
::: {.slide title="Ley exacta del error de recuperación para claves unitarias aleatorias"}

<!--en:58524fa2-->
[Señal frente a interferencia]{.kicker}

<!--en:10085186-->
- **Error por acumulación de pares:** Con claves unitarias aleatorias sobre la esfera unitaria de $\mathbb{R}^{d_k}$, cada par tiene un error cuadrático esperado de $(n - 1)/d_k$, con independencia de su antigüedad.

<!--en:e0bc942f-->
- **Proyección 1D sobre un vector del diccionario de códigos:** En la dirección de cualquier vector candidato $\mathbf{c} \in \mathbb{R}^{d_v}$ distinto del valor correcto, la varianza se reduce a $(n - 1)/(d_k d_v)$.

<!--en:41026ef0-->
::: {.slide title="Error empírico y exactitud de recuperación con el diccionario de códigos según el número de pares n"}

<!--en:fe59451a-->
[Capacidad teórica frente a capacidad medida]{.kicker}

<!--en:da1bc446-->
Error cuadrático medido y exactitud de recuperación por vecino más cercano (diccionario de códigos de 256 vectores), con la recta $(n - 1)/d_k$ como referencia para el error:

<!--en:65db5244-->
::: {.slide title="Por qué la capacidad de recuperación por vecino más cercano crece con el número de elementos del estado dk dv"}

<!--en:7d5a514d-->
[Proyección del error isotrópico]{.kicker}

<!--en:fd43d6bc-->
Examinar la fila de la tabla con $d_k = d_v = 64$. Para $n = 64$ pares, el error cuadrático es $(64-1)/64 \approx 1.0$, tan grande como la señal unitaria $\|\mathbf{v}_j\|^2 = 1$. Sin embargo, la exactitud de recuperación por vecino más cercano es **$1.00$** ($0.96$ para $n = 128$). ¿Por qué?

<!--en:1684dd86-->
- **Distribución isotrópica en las $d_v$ dimensiones de los valores:** La norma al cuadrado del vector de interferencia total es $\approx n / d_k$, pero el vector apunta en una dirección aleatoria en $\mathbb{R}^{d_v}$.

<!--en:78032b1c-->
- **Proyección 1D sobre un vector del diccionario de códigos $\mathbf{c} \in \mathbb{R}^{d_v}$ distinto del valor correcto:** Solo la componente en la dirección de $\mathbf{c}$ compite con el valor correcto $\mathbf{v}_j$. La varianza de esa proyección 1D es
  $$\textrm{Var}\big(\mathbf{c}^\top (\mathbf{S}\mathbf{k}_j - \mathbf{v}_j)\big) = \frac{n - 1}{d_k\, d_v}$$

<!--en:9fdd3f65-->
- **Ley de capacidad $O(d_k d_v)$:** Con $d_v = d_k$, duplicar $d_k$ **cuadruplica** el número de elementos del estado, $d_k^2$, y **cuadruplica** el número de pares que se recuperan con una exactitud de $\sim 95\%$ ($32 \to 128 \to 512$ pares).

<!--en:c451bfd7-->
::: {.slide title="Límite inferior irreducible del error por correlación entre claves"}

<!--en:5ea86018-->
[Interferencia anisótropa]{.kicker}

<!--en:514aa53b-->
- **Límite inferior del error por solapamiento:** Cuando las claves comparten una dirección $\mathbf{c}$ con peso $\rho > 0$, el límite inferior $(n - 1)\rho^4$ se mantiene incluso cuando $d_k \to \infty$.

<!--en:6b04a845-->
- **Caída observada:** Con $d_k = 64, \rho = 0.5$ y 64 pares, la exactitud de recuperación cae de $1.00$ a $0.49$.

<!--en:1bf73291-->
::: {.slide title="Memoria con interferencia acotada mediante decaimiento dependiente de la entrada"}

<!--en:3fc613cb-->
[Olvido de pares antiguos]{.kicker}

<!--en:aa7c9867-->
- **Ventana deslizante efectiva:** Con un factor de decaimiento constante $a$, un par escrito hace $\ell$ pasos tiene peso $a^\ell$. La suma de los pesos tiende a $\frac{1}{1 - a}$ ($10$ pares de peso unitario si $a = 0.9$ y $100$ si $a = 0.99$).

<!--en:88fafa97-->
- **Interferencia acotada en régimen estacionario:** La suma de los cuadrados de los pesos tiende a $\frac{1}{1 - a^2}$. Para cualquier longitud $T$, la esperanza del cuadrado de la norma del vector de interferencia no supera $\frac{1}{(1 - a^2)d_k}$.

<!--en:2259d6f9-->
::: {.slide title="Mamba y Mamba-2 como recurrencias con estado matricial y decaimiento"}

<!--en:aed72d15-->
[Unificación de los SSM y la atención lineal]{.kicker}

<!--en:b2b5f05e-->
Al apilar los $H$ estados de los canales $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$ del modelo selectivo de espacio de estados de Mamba (§{sec_mamba}) como filas de una matriz $\mathbf{S}_t \in \mathbb{R}^{H \times N}$, se obtiene exactamente la misma estructura de memoria basada en productos exteriores:

<!--en:aa44cf48-->
| Arquitectura | Valor $\mathbf{v}_t$ | Clave $\mathbf{k}_t$ y consulta $\mathbf{q}_t$ | Estructura del decaimiento aplicado a $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ |

<!--en:f15cde86-->
| **Atención lineal** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Sin decaimiento ($a_t = 1$) |

<!--en:01458323-->
| **RetNet** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Un escalar fijo $a \in (0, 1)$ por cabeza |

<!--en:086dc0b2-->
| **Mamba-2 / GLA con decaimiento escalar** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Un escalar $a_t \in (0, 1)$ por cabeza, dependiente de la entrada |

<!--en:9588f14f-->
| **GLA con decaimiento vectorial** | $\mathbf{v}_t \in \mathbb{R}^{d_v}$ | $\mathbf{k}_t, \mathbf{q}_t \in \mathbb{R}^{d_k}$ | Un factor por coordenada de la clave: $\mathbf{S}_{t-1}\textrm{diag}(\boldsymbol{\alpha}_t)$ ($\boldsymbol{\alpha}_t \in (0, 1)^{d_k}$) |

<!--en:2e9a9697-->
| **Mamba-1 (§{sec_mamba})** | $\boldsymbol{\Delta}_t \odot \mathbf{x}_t \in \mathbb{R}^H$ | $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$ | Matriz completa de factores de decaimiento, uno por elemento: $\mathbf{E}_t = \exp(\textrm{diag}(\boldsymbol{\Delta}_t)\boldsymbol{\Lambda})$ |

<!--en:4ebdb208-->
::: {.slide title="Dualidad del espacio de estados (SSD): recurrencia frente a forma dual con máscara"}

<!--en:37aa3886-->
[Formas primal y dual]{.kicker}

<!--en:7a0e571c-->
- **Dualidad del espacio de estados (Dao y Gu, 2024):** La recurrencia primal cuesta $O(T d_v d_k)$ y se escribe $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$. Su forma dual cuesta $O(T^2 d)$ y se calcula mediante atención lineal con máscara causal. Ambas producen exactamente la misma salida $\mathbf{Y}$ con $L_{ts} = \prod_{r=s+1}^t a_r$.

<!--en:5d9bdb44-->
::: {.slide title="Estructura semiseparable por bloques y entrenamiento por segmentos"}

<!--en:a1391d3c-->
[Uso eficiente del hardware mediante segmentación]{.kicker}

<!--en:3e604d70-->
Dividir $T$ tokens en $T/m$ segmentos de longitud $m$ permite usar operaciones GEMM en los Tensor Core con un costo que crece linealmente con la longitud de la secuencia:

<!--en:13cebff9-->
1. **Dentro de cada segmento (bloques azules de $m \times m$ en la diagonal):** Evaluar $(\mathbf{L}_{\text{diag}} \odot \mathbf{Q}_c \mathbf{K}_c^\top)\mathbf{V}_c$ en paralelo en todos los segmentos mediante multiplicación de matrices por lotes.

<!--en:ca65f455-->
2. **Barrido entre segmentos (bloques naranjas bajo la diagonal):** Como $L_{ts}$ se factoriza en los límites entre segmentos, cada bloque de $\mathbf{L}$ bajo la diagonal tiene **rango $1$** (y el bloque correspondiente tiene rango $\le d_k$ en $\mathbf{L}\odot\mathbf{Q}\mathbf{K}^\top$). El barrido de los estados de $d_v \times d_k$ al final de cada segmento, $\mathbf{S}^{(c)} = \gamma^{(c)}\mathbf{S}^{(c-1)} + \text{writes}^{(c)}$, abarca $T/m$ segmentos y requiere $\lceil\log_2(T/m)\rceil$ rondas.

<!--en:5e3e535d-->
3. **Lectura del estado anterior:** Sumar $(a_1\cdots a_t)\mathbf{S}^{(c-1)}\mathbf{q}_t$ a la salida de cada posición del segmento.

<!--en:cc29b9e4-->
::: {.slide title="Equivalencia numérica entre la recurrencia, la forma dual y el cálculo por segmentos"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:6b4b4ab2-->
Se comparan la recurrencia secuencial `linear_attention_recurrent`, la forma dual con una matriz completa de $T \times T$ (`linear_attention_dual`) y el algoritmo por segmentos `chunked_linear_attention` ($m \in \{16, 64, 256\}$) para $T = 512, d_k = d_v = 64$.

<!--en:0af3e80b-->
Los tres algoritmos coinciden con un error relativo de $\sim 10^{-6}$. El cálculo por segmentos reduce el consumo máximo de memoria de trabajo de $O(T^2)$ a $O(Tm + (T/m)d_v d_k)$.

<!--en:3f70b439-->
::: {.slide title="Mezclador de secuencias mediante atención lineal con compuertas (GLA)"}

<!--en:dc7d6db5-->
[Arquitectura de la capa]{.kicker}

<!--en:5ea195b5-->
- **Convolución causal con núcleo de anchura 4 y SiLU:** Se asocian los tokens adyacentes de clave y valor en las posiciones $(t-1, t)$ antes de escribir el par mediante un producto exterior.

<!--en:956f11f4-->
- **Normalización $\ell_2$ de $\mathbf{Q}, \mathbf{K}$ e inicialización del decaimiento:** Las claves tienen norma unitaria. Las escalas temporales iniciales se distribuyen uniformemente en escala logarítmica entre las cabezas, con $\tau_h \in [4, 256]$.

<!--en:354fabcf-->
- **RMSNorm por cabeza y compuerta SiLU:** Se estabiliza la escala de la lectura antes de la proyección de salida $\mathbf{W}_o$.

<!--en:8532f0d7-->
::: {.slide title="Diseño del benchmark de recuperación asociativa con múltiples consultas"}

<!--en:00ffc4b0-->
[Prueba de estrés sintética]{.kicker}

<!--en:806ac4e2-->
¿Cumple una red neuronal entrenada la ley de capacidad $O(d_k d_v)$ deducida para claves unitarias aleatorias? Para comprobarlo, se evalúa la **recuperación asociativa con múltiples consultas** (Arora et al., 2024):

<!--en:a4f0b65c-->
- **Formato de la secuencia:** Presentar $n$ pares clave-valor con tokens de clave distintos, elegidos entre $128$ claves posibles. A cada clave le sigue un token de valor de una de $4$ clases. Añadir después tokens de relleno y, al final, repetir las $n$ claves en orden aleatorio como consultas.

<!--en:a66ce3e5-->
::: {.slide title="Variación del número de elementos del estado con un número similar de parámetros"}

<!--en:a69fdbcb-->
[Diseño experimental y resultados]{.kicker}

<!--en:7809603f-->
Se fija el ancho de un `SeqLM` de 2 bloques en $d = 32$ (unos $37{,}000$ parámetros) y se reparte entre $h \in \{8, 4, 2\}$ cabezas de dimensión $d_h = 32/h \in \{4, 8, 16\}$. Cada cabeza almacena una matriz de $d_h \times d_h$, de modo que el número total de elementos del estado por capa es $h \cdot d_h^2 \in \{128, 256, 512\}$ con un **número de parámetros casi idéntico**:

<!--en:da2dcc75-->
::: {.slide title="La GLA entrenada cumple la ley de capacidad del estado matricial hasta la reasignación de claves"}

<!--en:691c7277-->
[Interpretación de la exactitud de recuperación y siguiente paso]{.kicker}

<!--en:5645bf42-->
Las curvas de exactitud de recuperación con múltiples consultas confirman la ley de escalado teórica y revelan una limitación.

<!--en:9f5fb2eb-->
- **La capacidad crece con el número de elementos del estado $h \cdot d_h^2$:** Con $4$ pares, las tres configuraciones de cabezas alcanzan una exactitud $\ge 98\%$. Con $64$ pares, duplicar el número de elementos del estado de $128$ ($8 \times 4^2$) a $256$ ($4 \times 8^2$) eleva la exactitud de recuperación de $\sim 0.50$ a $\sim 0.75$. A una exactitud fija, se recupera aproximadamente el doble de pares sin añadir parámetros entrenables.

<!--en:1102ea04-->
- **La escritura aditiva impide sobrescribir:** La actualización $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ solo *suma* productos exteriores. Si se asigna a una clave existente $\mathbf{k}$ un nuevo valor $\mathbf{v}^{\text{new}}$, al consultarla se obtiene una superposición del valor anterior y el nuevo. El objetivo de §{sec_deltanet} es enseñar al estado matricial a **leer antes de escribir**.

<!--en:3245cd82-->
::: {.slide title="Repaso de conceptos: capacidad, memoria del cálculo por segmentos y dualidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:aa6b5a39-->
Responder a las tres preguntas siguientes:

<!--en:5916cec1-->
1. Con una anchura de $d = 256$, comparar el número de elementos del estado de una capa `GatedLinearAttention` de 8 cabezas ($d_h = 32$) con el de una capa de 4 cabezas ($d_h = 64$). ¿Cuál almacena más pares clave-valor y por qué factor se multiplica su capacidad respecto a la otra?

<!--en:793b0633-->
2. Para una cabeza con $T = 4{,}096$ y $d_k = d_v = 64$ en `float32` ($4$ bytes por elemento), ¿cuánta memoria ocupa la matriz dual completa $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ de $T \times T$? ¿Cuánta requiere la evaluación por segmentos de longitud $m = 64$?

<!--en:6a3e45e9-->
3. Con un factor de decaimiento constante $a = 0.95$, ¿cuál es el número efectivo de pares anteriores que se conservan, $1/(1 - a)$? ¿Cuánto vale la cota superior de la esperanza del cuadrado de la interferencia, $1/((1 - a^2)d_k)$, para $d_k = 64$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:803a563c-->
1. Con $8$ cabezas y una matriz de estado de $32 \times 32$ por cabeza, la capa tiene $8 \times 1{,}024 = \mathbf{8{,}192\text{ entries}}$. Con $4$ cabezas y una matriz de estado de $64 \times 64$ por cabeza, tiene $4 \times 4{,}096 = \mathbf{16{,}384\text{ entries}}$. La segunda capa tiene **el doble de elementos en el estado y $\sim 2\times$ la capacidad de almacenamiento de pares**, con exactamente el mismo número de parámetros en $W_{qkv}$.

<!--en:3b09942a-->
2. La matriz dual completa ocupa $4{,}096^2 \times 4\text{ B} = \mathbf{64\text{ MB}}$. Con $64$ segmentos, cada uno con una máscara de $64 \times 64$, y $64$ estados de segmento de $64 \times 64$, se requieren $2 \times 64 \times 64^2 \times 4\text{ B} = \mathbf{2\text{ MB}}$. La matriz dual completa requiere $32\times$ la memoria del cálculo por segmentos. En el cálculo por segmentos, el consumo crece linealmente con $T$.

<!--en:056b13fc-->
3. La ventana efectiva abarca $1/(1 - 0.95) = \mathbf{20\text{ pairs}}$. En régimen estacionario, la cota superior de la esperanza del cuadrado de la interferencia es $1 / ((1 - 0.95^2) \times 64) \approx 1 / (0.0975 \times 64) \approx \mathbf{0.16}$.

<!--en:633073dc-->
::: {.slide title="Resumen: recurrencias con estado matricial y atención lineal"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:155c8c60-->
| Propiedad o mecanismo | Forma matemática | Escalado y función en el modelo |

<!--en:64c7f360-->
| **Memoria mediante productos exteriores** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}$, $\mathbf{y}_t = \mathbf{S}_t \mathbf{q}_t$ | Equivale a la atención lineal causal $\sum_{s \le t} (\mathbf{k}_s^\top \mathbf{q}_t)\mathbf{v}_s$ |

<!--en:cd63b668-->
| **Interferencia entre claves aleatorias** | $\mathbb{E}\|\mathbf{S}\mathbf{k}_j - \mathbf{v}_j\|^2 = (n - 1)/d_k$ | El error isotrópico se proyecta sobre un vector del diccionario de códigos con varianza $(n-1)/(d_k d_v)$ |

<!--en:583391e8-->
| **Escalado de la capacidad de recuperación** | $n_{\max} \propto d_k d_v$ por cabeza ($d^2 / h$ por capa) | Con igual número de parámetros, menos cabezas de mayor anchura almacenan proporcionalmente más pares |

<!--en:e7a535fd-->
| **Dualidad del espacio de estados (SSD)** | $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$, $L_{ts} = \prod_{r=s+1}^t a_r$ | Unifica la recurrencia matricial con decaimiento y la atención lineal enmascarada |

<!--en:de2f4c6a-->
| **Entrenamiento por segmentos** | Operaciones GEMM en los bloques diagonales de $m$ por lado y un barrido de $(T/m)$ pasos | Aprovecha el rango 1 de los bloques de decaimiento bajo la diagonal para usar $O(T)$ de memoria y acelerar el cálculo con los Tensor Core |
