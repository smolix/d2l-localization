<!--en:f389f79e-->
# El bloque Transformer

<!--en:243267c5-->
La autoatención (véase el :numref:`chap_attention`) mezcla información de distintas posiciones de la secuencia. La salida de cada token es una media ponderada de los vectores de valor de las posiciones a las que presta atención. Por sí sola, una capa de atención solo aplica proyecciones lineales ($W_Q, W_K, W_V, W_O$) antes y después de la suma ponderada. Sin una no linealidad por posición, conexiones residuales y normalización, apilar capas de atención no permite construir características jerárquicas para cada token ni propagar la señal de forma fiable a través de decenas de capas.

<!--en:dd0fd990-->
El **bloque Transformer** :cite:`Vaswani.Shazeer.Parmar.ea.2017` combina la atención multicabeza con una **red prealimentada** (en inglés, feed-forward network, FFN) por posición. Cada subcapa suma su salida a la entrada mediante una **conexión residual** aditiva :cite:`He.Zhang.Ren.ea.2016`. La **normalización por capas** estabiliza las activaciones (véase la :numref:`fig_transformer-block`). Tres mejoras de diseño distinguen los bloques modernos del Transformer original de 2017:

<!--en:b735c7dc-->
1. **Ubicación de la normalización:** Al trasladar la normalización del propio flujo residual (**normalización posterior**, en inglés, post-norm) a la entrada de cada subcapa (**normalización previa**, en inglés, pre-norm), se conserva un camino de identidad que atraviesa todas las capas sin atenuación.

<!--en:e85f95c2-->
2. **Forma de normalización:** Se sustituye `LayerNorm`, que resta la media, por la normalización mediante la media cuadrática (**`RMSNorm`**). Junto con la **normalización de consultas y claves (`QK-Norm`)**, que se puede aplicar por cabeza, este cambio acota las activaciones y los logits de atención y reduce el costo adicional en ancho de banda de memoria.

<!--en:9135e9ae-->
3. **Redes prealimentadas con compuerta:** Sustituir el MLP de dos matrices con ReLU o GELU ($d_{\textrm{ff}} = 4d$) por una red **`SwiGLU`** con compuerta ($d_{\textrm{ff}} \approx \frac{8}{3}d$) mejora la calidad de las representaciones. Con las anchuras teóricas, ambas variantes tienen $8d^2$ parámetros y requieren el mismo número de operaciones de punto flotante en las multiplicaciones matriciales.

<!--en:36d515b2-->
## Componentes de un bloque Transformer

<!--en:4f960f94-->
Un bloque Transformer opera sobre un **flujo residual** compartido $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ (véase la :numref:`sec_what-attention-computes`). Dos subcapas consecutivas leen $\mathbf{X}$ del flujo en el estado que les llega. Cada una calcula una actualización y la suma al flujo:

<!--en:dcd98a4b-->
- La **atención multicabeza (mezcla de tokens)** es la única operación en la que interactúan las posiciones de la secuencia. Cada token consulta la secuencia (véase la :numref:`sec_multihead-attention`) y suma el vector de contexto recuperado a la representación de su posición en el flujo residual.

<!--en:76a8fffb-->
- La **red prealimentada por posición (mezcla de canales)** aplica el mismo MLP por separado al vector de cada token $\mathbf{x}_i \in \mathbb{R}^d$. Así transforma las características que acumula la atención. La FFN contiene aproximadamente dos tercios de los parámetros de un bloque denso.

<!--en:dcf28fc1-->
Los Transformers modernos usan **normalización previa** (véase la :numref:`fig_transformer-block`). Cada subcapa normaliza su entrada antes de calcular la actualización:

<!--en:dc8e315a-->
![En el bloque Transformer, la atención y una FFN por posición leen del flujo residual y le suman sus resultados. A la izquierda, en el diseño de 2017, la normalización se aplica al propio flujo después de cada suma. A la derecha, en el diseño moderno, la normalización se traslada a cada rama y el flujo pasa sin interrupciones de la entrada a la salida.](../img/mdl-transformers-block-anatomy.svg)

<!--en:3e8d0762-->
## Normalización

<!--en:b8348ffb-->
### Normalización previa frente a normalización posterior

<!--en:4e2ee620-->
El Transformer original de 2017 :cite:`Vaswani.Shazeer.Parmar.ea.2017` y BERT :cite:`Devlin.Chang.Lee.ea.2018` usaban **normalización posterior**, que se aplica *al propio flujo residual* después de cada suma:

<!--en:a76eb4ef-->
¿Por qué las arquitecturas modernas pasaron de la :eqref:`eq_postln-block` a la :eqref:`eq_preln-block`? Podemos observar la diferencia ya en la inicialización, sin dar un solo paso de entrenamiento. Para ello usamos un bloque mínimo, `MiniBlock`, cuyo parámetro `pre_norm` permite alternar entre las dos configuraciones:

<!--en:bc2135a5-->
### Propagación de la señal y colapso de los tokens en la inicialización

<!--en:11e790d5-->
Hagamos pasar un lote (en inglés, batch) de vectores aleatorios de tokens con varianza unitaria $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ por $L = 32$ bloques recién inicializados. La función `signal_stats` que aparece a continuación genera de nuevo cada matriz de pesos de la pila. Usa la inicialización de Xavier, como en el Transformer de 2017, o extrae los elementos de $\mathcal{N}(0, \textrm{std}^2)$ si se especifica `std`. En cada bloque $\ell \in \{1, \dots, L\}$, medimos tres magnitudes:

<!--en:bdc8c7f7-->
1. La **media cuadrática del flujo**, calculada sobre todos los elementos de $\mathbf{X}^{(\ell)}$.

<!--en:57f46e3e-->
2. La **dispersión de los tokens** (en inglés, token spread), medida como el cociente entre la norma de las desviaciones respecto a la media de las $n$ posiciones de la secuencia y la norma del flujo. Se anula si los $n$ tokens convergen a un mismo vector.

<!--en:50534d1d-->
3. La **norma del gradiente de la pérdida respecto a los pesos de la proyección de consultas** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$. El gradiente se retropropaga desde una pérdida escalar calculada a la salida de la pila:

<!--en:c29f371c-->
¿Por qué la normalización posterior favorece el colapso de los tokens? A medida que aumenta la profundidad, las representaciones de posiciones distintas se vuelven casi indistinguibles. Descompongamos cada vector de token en una parte común y una desviación propia, $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$, donde $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ es la media de las $n$ posiciones (véase la :numref:`fig_mdl-transformers-token-collapse`). En la inicialización, los pesos de atención son casi uniformes, por lo que todos los tokens reciben casi la misma actualización $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$. Al promediar, las desviaciones se compensan y solo se transmite la media. Cada una de las dos proyecciones multiplica el cuadrado de la norma de su entrada por $g^2 = d\sigma^2$, donde $\sigma^2$ es la varianza de un elemento de la matriz de pesos. El vector aleatorio $\mathbf{u}$ es casi ortogonal a $\boldsymbol{\mu}$. Por tanto, la energía de la parte común se multiplica por $1 + g^4$, mientras que las desviaciones se mantienen. La normalización posterior aplica el mismo factor a todos los tokens. Así recupera la norma del flujo y conserva la proporción entre la media y las desviaciones que dejó la actualización.

<!--en:9a6bb650-->
![Colapso de los tokens en un bloque con normalización posterior. Cada vector de token se descompone en la media común $\boldsymbol{\mu}$ y su propia desviación $\boldsymbol{\delta}_i$. La atención casi uniforme suma la misma actualización $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ a cada token, por lo que solo crece la media. La normalización posterior multiplica todos los tokens por un mismo factor y reduce así las desviaciones. La figura corresponde a la inicialización de Xavier ($g = 1$), en la que $\mathbf{u}$ tiene la misma longitud que $\boldsymbol{\mu}$ y el factor es $1/\sqrt{2}$.](../img/mdl-transformers-token-collapse.svg)

<!--en:1e4e7366-->
Sea $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ el cociente entre la energía común y la energía de las desviaciones propias de los tokens. Cada bloque multiplica $\rho$ por $1 + g^4$. La dispersión de los tokens, es decir, la fracción de la norma del flujo que corresponde a las desviaciones, es $s = (1 + \rho)^{-1/2}$. Para $n$ tokens aleatorios independientes, el cociente inicial es $\rho_0 = 1/(n-1)$. Por tanto, tras $k$ bloques esperamos que

<!--en:f7e9a4c4-->
Una vez que predomina la media, la dispersión disminuye en cada bloque por un factor de $1/\sqrt{1 + g^4}$. Con la inicialización de Xavier, este factor es $1/\sqrt{2}$ ($g = 1$). La FFN no aparece en la :eqref:`eq_collapse-rate`. Actúa sobre cada token por separado y no distingue la media de las desviaciones, por lo que apenas modifica la relación entre ambas (ejercicio :exref:`ex_transformer-block-ffn-width-rounding`).

<!--en:6e39a545-->
Con la normalización previa (véase la :eqref:`eq_preln-block`), el flujo residual nunca se divide por un factor de normalización. Al desarrollar la expresión para $L$ bloques, obtenemos directamente la suma $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$. Como las salidas independientes de las $2L$ subcapas añaden varianza al flujo, su media cuadrática crece con la profundidad como $\sqrt{1 + 2\ell\sigma^2}$ si no se ajusta la escala. Para que la varianza total que aportan las $2L$ subcapas sea $O(1)$ a cualquier profundidad $L$, GPT-2 :cite:`Radford.Wu.Child.ea.2019` ajusta la desviación estándar de la inicialización de las proyecciones de salida residuales `W_o` y `W_2` de cada bloque. El factor de escala es $1/\sqrt{2L}$. Implementamos este ajuste en la :numref:`sec_gpt` y lo ponemos a prueba en el ejercicio :exref:`ex_transformer-block-stream-variance`. BERT :cite:`Devlin.Chang.Lee.ea.2018` usa normalización posterior y retrasa el colapso descrito por la :eqref:`eq_collapse-rate` al inicializar todos los pesos de las proyecciones lineales con una desviación estándar menor, $\sigma = 0.02$. Así, $g^2 \approx 0.10$ y $g^4 \approx 0.01$ para $d = 256$. Comparemos estas tres configuraciones (`post-norm`, `pre-norm` y `post-norm, std 0.02`) a lo largo de 32 bloques:

<!--en:66cc7b98-->
Representamos la dispersión de los tokens medida en los bloques $k = 1, \ldots, 32$ junto con la predicción de la :eqref:`eq_collapse-rate` para las dos configuraciones con normalización posterior (líneas de puntos, con $n = 64$):

<!--en:93166c88-->
Con la normalización posterior y la inicialización estándar de Xavier (`post-norm`), la dispersión de los tokens cae casi a cero ($\sim 10^{-4}$) al llegar al bloque 32, en estrecha concordancia con la predicción de la :eqref:`eq_collapse-rate`. Los vectores de todos los tokens de la secuencia son ya casi idénticos. La curva medida queda ligeramente por debajo de la línea de puntos debido a la pequeña contribución de la FFN. Reducir la escala de inicialización con normalización posterior (`post-norm, std 0.02`) frena la contracción por bloque lo suficiente para conservar la dispersión de los tokens a lo largo de los 32 bloques. Con la normalización previa (`pre-norm`) también se pierde diversidad, ya que las subcapas de atención también contribuyen a la media común. Sin embargo, el flujo crece con la profundidad, de modo que cada actualización pesa menos que la anterior y la dispersión disminuye despacio. Tras 32 bloques queda más de un tercio de la dispersión inicial, incluso con la escala de Xavier. A su vez, la media cuadrática del flujo crece como $\sqrt{L}$ a menos que se aplique el factor $1/\sqrt{2L}$ a las proyecciones de salida (ejercicio :exref:`ex_transformer-block-stream-variance`).

<!--en:f45fd701-->
### Gradientes en la inicialización

<!--en:f7555db1-->
El colapso de los tokens se produce en la pasada hacia adelante, pero también determina qué pesos pueden ajustarse durante el entrenamiento. Representamos la norma del gradiente $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ respecto a la proyección de consultas en función del índice de bloque $\ell \in \{1, \dots, 32\}$:

<!--en:32430eb0-->
En `post-norm`, la norma del gradiente respecto a la proyección de consultas alcanza su máximo en el bloque 1, con un valor cercano a $10^{-2}$, y cae a unos $10^{-9}$ en el bloque 32. Con el desvanecimiento del gradiente en un MLP profundo ocurre lo contrario, pues las capas más alejadas de la pérdida reciben los gradientes más pequeños. Aquí la causa está en la pasada hacia adelante. Cuando los tokens que entran en un bloque casi coinciden, todas las claves reciben prácticamente la misma puntuación y todos los valores son prácticamente iguales. Por eso, modificar una consulta apenas altera la salida. El gradiente respecto a la proyección de consultas disminuye en proporción al cuadrado de la dispersión de los tokens. Un factor de dispersión aparece porque las puntuaciones solo difieren debido a las desviaciones $\boldsymbol{\delta}_i$. El segundo aparece porque lo mismo ocurre con los valores. El gradiente respecto a la proyección de claves también disminuye. En el bloque 32, los gradientes de `W_v` y `W_o` tienen el mismo orden de magnitud en `post-norm` y `pre-norm`, como muestra la última línea de resultados de cada configuración.

<!--en:8351bfcd-->
En `pre-norm`, el término identidad $I$ de $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ transmite el gradiente desde la pérdida hasta cada bloque. El gradiente respecto a la proyección de consultas tampoco es uniforme. A medida que la dispersión de los tokens disminuye lentamente, la norma de este gradiente se reduce en un factor de aproximadamente 30 a lo largo de la pila. Aun así, se mantiene por encima de $10^{-3}$, mientras que con normalización posterior cae más de seis órdenes de magnitud. :citet:`xiong2020layer` analizan otro desequilibrio que aparece en la inicialización de los Transformers con normalización posterior. Los gradientes de los parámetros cercanos a la salida son grandes. Los autores muestran que por eso el entrenamiento con normalización posterior depende de una fase de calentamiento de la tasa de aprendizaje, mientras que con normalización previa se puede entrenar sin ella.

<!--en:bb93ce31-->
### RMSNorm

<!--en:032a9029-->
La normalización por capas estándar, LayerNorm (véase la :numref:`sec_batch_norm`), centra cada vector de token $\mathbf{x} \in \mathbb{R}^d$ al restarle su media $\mu = \frac{1}{d}\sum_j x_j$. Luego divide el resultado por la desviación estándar del vector y aplica la ganancia $\boldsymbol{\gamma}$ y el sesgo $\boldsymbol{\beta}$, ambos aprendidos. :citet:`Zhang.Sennrich.2019` mostraron que el centrado y el sesgo aditivo contribuyen poco a la estabilidad del entrenamiento. Lo importante es normalizar el vector por su media cuadrática. Si omitimos $\mu$ y $\boldsymbol{\beta}$, obtenemos **RMSNorm**:

<!--en:d9879676-->
donde todos los elementos de $\boldsymbol{\gamma} \in \mathbb{R}^d$ se inicializan con el valor uno y $\epsilon = 10^{-5}$. RMSNorm solo necesita una reducción por token para calcular la media de los cuadrados $\frac{1}{d}\sum_j x_j^2$. Al prescindir del cálculo por separado de la media y la varianza, requiere menos reducciones y alcanza la misma exactitud que LayerNorm:

<!--en:cbbe1c47-->
### Normalización de consultas y claves (QK-Norm)

<!--en:beb09a8e-->
Con la normalización previa, se normaliza la entrada $\mathbf{X}$ de la subcapa de atención. Sin embargo, dentro de la subcapa, las consultas $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ y las claves $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ se obtienen al multiplicar esa entrada normalizada por las matrices de proyección aprendidas $\mathbf{W}_q, \mathbf{W}_k$, respectivamente. Si los valores singulares de $\mathbf{W}_q$ y $\mathbf{W}_k$ crecen durante el entrenamiento, los logits del producto escalar escalado $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ crecen con el cuadrado de la escala de los pesos. La función softmax se satura entonces en una distribución prácticamente one-hot y sus gradientes se desvanecen :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`.

<!--en:37339a69-->
**QK-Norm** aplica en cada cabeza una `RMSNorm` de anchura $d_h$ a $\mathbf{Q}$ y $\mathbf{K}$ justo antes de calcular las puntuaciones de atención. Por la desigualdad de Cauchy-Schwarz, el valor absoluto del producto escalar de dos vectores con media cuadrática unitaria es como máximo $d_h$. Por tanto, el valor absoluto del logit escalado $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ es como máximo $\sqrt{d_h}$ (y el logit tiene varianza unitaria si las direcciones se eligen de forma uniforme e independiente), por mucho que crezcan $\|\mathbf{W}_q\|$ y $\|\mathbf{W}_k\|$:

<!--en:3cc4f5fd-->
Si se cambia la escala de $Q$ y $K$ con $\lambda = 4\times$ y $\lambda = 16\times$ sin QK-Norm, la desviación estándar de los logits se multiplica por el cuadrado del factor ($\approx 16$ y $\approx 256$, respectivamente). La entropía de la distribución de atención cae casi a cero. Al aplicar `rms_norm` a $Q$ y $K$, la dispersión de los logits y la entropía de la atención se mantienen constantes a la precisión que muestran los resultados.

<!--en:ca6d3eb0-->
## La red prealimentada: de GELU a SwiGLU

<!--en:d639a04d-->
La red prealimentada del Transformer original es un MLP de dos capas. La primera aumenta el número de canales de $d$ a $d_{\textrm{ff}} = 4d$. A continuación se aplica una activación elemento a elemento ($\textrm{ReLU}$ en el modelo de :citet:`Vaswani.Shazeer.Parmar.ea.2017`, $\textrm{GELU}$ en GPT-2 y BERT). La segunda capa proyecta el resultado de nuevo a $d$ dimensiones:

<!--en:b0fa6e7c-->
En total, las matrices de pesos contienen $2 \cdot d \cdot 4d = 8d^2$ parámetros.

<!--en:f916b73a-->
A partir de los trabajos de :citet:`Dauphin.Fan.Auli.ea.2017` y :citet:`Shazeer.2020`, los Transformers modernos sustituyen la red de la :eqref:`eq_ffn` por una unidad lineal con compuerta **SwiGLU** sin sesgo. La unidad aplica la activación $\textrm{SiLU}$ a la proyección de la compuerta $\mathbf{x}\mathbf{W}_g$ ($\textrm{SiLU}(z) = z \sigma(z)$). Multiplica el resultado elemento a elemento por la proyección lineal de expansión $\mathbf{x}\mathbf{W}_1$ y proyecta el producto de nuevo a $\mathbb{R}^d$ con $\mathbf{W}_2$:

<!--en:618dc43c-->
`SwiGLU` utiliza *tres* matrices. Dos tienen forma $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) y la tercera tiene forma $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$). Al fijar $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, obtenemos $3 d d_{\textrm{ff}} \approx 8d^2$ parámetros. Así se igualan aproximadamente tanto el número de parámetros como el número de operaciones de punto flotante de las multiplicaciones matriciales del MLP de anchura $4d$ con GELU:

<!--en:68a0e4ca-->
## Un `TransformerBlock` configurable

<!--en:8df01549-->
Construimos ahora `TransformerBlock` con opciones para elegir entre normalización previa y posterior (`pre_norm`), entre `RMSNorm` y `LayerNorm` (`norm`) y entre una FFN con `SwiGLU` y una con `GELU` (`act`). También podemos activar o desactivar el sesgo (`bias`). Los puntos de extensión `attn_factory` y `ffn_factory` permiten sustituir los módulos predeterminados. Los usaremos para incorporar la atención causal con RoPE en la :numref:`sec_gpt` o capas de mezcla de expertos en la :numref:`sec_moe` sin reescribir el bloque:

<!--en:bb6567af-->
### Número de parámetros

<!--en:e774321e-->
Comparamos el bloque moderno en su configuración predeterminada (`RMSNorm`, `SwiGLU`, `bias=False`) con las variantes del Transformer de 2017 y de GPT-2 (`GELU`, `LayerNorm`, `bias=True`). Con $d = 256, H = 8$, confirmamos que cada configuración tiene $\approx 12 d^2 = 786{,}432$ parámetros ($4d^2$ en la atención y $8d^2$ en la FFN):

<!--en:30ac03ff-->
## Resumen

<!--en:d646c5ec-->
Un **bloque Transformer** separa la **mezcla de tokens** (atención multicabeza entre las posiciones de la secuencia) de la **mezcla de canales** (una red prealimentada por posición que combina las $d$ características de cada token). Ambas actualizaciones se suman a un flujo residual compartido. La **normalización previa** (:eqref:`eq_preln-block`) normaliza solo la entrada de cada subcapa y deja un camino de identidad ininterrumpido en el flujo residual. La **normalización posterior** (:eqref:`eq_postln-block`) normaliza el propio flujo. Con la escala de inicialización de Xavier, las diferencias entre tokens disminuyen exponencialmente en una pila profunda con normalización posterior (:eqref:`eq_collapse-rate`), por lo que los gradientes de las proyecciones de consultas y claves casi desaparecen en los últimos bloques. Con normalización previa, si multiplicamos la desviación estándar inicial de los pesos de las proyecciones de salida residuales (`W_o` y `W_2`) de cada bloque por $1/\sqrt{2L}$, la varianza del flujo se mantiene en $O(1)$ a cualquier profundidad $L$. Los bloques modernos combinan **RMSNorm** (:eqref:`eq_rmsnorm`), que prescinde de la resta de la media y del sesgo aditivo de LayerNorm, con **QK-Norm** por cabeza. Así, la desigualdad de Cauchy-Schwarz acota los logits de atención por mucho que crezcan los pesos de las proyecciones. Por último, **SwiGLU** (:eqref:`eq_swiglu`) sustituye la red prealimentada de dos matrices y anchura $4d$ por una red de tres matrices con un producto regulado por una compuerta. Con una anchura de $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, se mantiene, salvo por el redondeo, el presupuesto de $8d^2$ parámetros de una FFN estándar y el mismo número de operaciones de punto flotante en las multiplicaciones matriciales.

<!--en:2294243a-->
## Ejercicios

<!--en:ede77121-->
1. **Invariancia de RMSNorm ante cambios de escala y su matriz jacobiana.** Considere $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ tal como se define en la :eqref:`eq_rmsnorm`, con $\epsilon = 0$ y $\boldsymbol{\gamma} = \mathbf{1}$.
   1. Demuestre que $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ para todo escalar $c > 0$.
   2. Calcule la derivada de $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ para demostrar que la matriz jacobiana es $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$ y compruebe que $J(\mathbf{x})\mathbf{x} = \mathbf{0}$. ¿Por qué toda perturbación radial paralela a $\mathbf{x}$ debe pertenecer al espacio nulo de $J(\mathbf{x})$?

<!--en:c581ee64-->
2. **Desarrollo del flujo residual y camino de identidad para el gradiente.** Numere las $2L$ subcapas de una pila de $L$ bloques con normalización previa como $f_1, f_2, \dots, f_{2L}$. Los índices impares corresponden a las subcapas de atención y los pares a las subcapas de FFN.
   1. Desenrolle la :eqref:`eq_preln-block` para expresar $\mathbf{X}^{(L)}$ de forma explícita como $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$.
   2. Aplique la regla de la cadena para escribir $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ como producto de $2L$ matrices jacobianas. Desarrolle los primeros términos y compare el término de identidad $\mathbf{I}$ que se obtiene con el producto que resulta de la normalización posterior, en el que cada factor se multiplica por la izquierda por $J_{\textrm{Norm}}$.

<!--en:a9c38797-->
3. **QK-Norm dentro de `TransformerBlock`.** Escriba una función `attn_factory` que encapsule `d2l.MultiHeadAttention` y aplique una RMSNorm de anchura `d // h` a las consultas y claves de cada cabeza antes de calcular las puntuaciones de atención. Compruebe en una pila de 16 bloques con los pesos de las proyecciones multiplicados por $4\times$ (o por $16\times$) que la entropía de atención se mantiene por encima de una cota inferior positiva.

<!--en:9cad4238-->
4. **Presupuesto de varianza del flujo en función de la profundidad.** Con normalización previa, cada subcapa suma una actualización al flujo residual. Modifique `signal_stats` para que muestree los pesos de `W_o` y `W_2` de una distribución con desviación estándar $0.02/\sqrt{2L}$ y los de las demás matrices de una distribución con desviación estándar $0.02$. Compare los resultados con los que se obtienen al usar una desviación estándar de $0.02$ en todas las matrices para $L \in \{8, 16, 32, 64\}$. Compruebe que la media cuadrática del flujo al final de la pila crece con $L$ sin el cambio de escala y se mantiene aproximadamente constante con la regla de $1/\sqrt{2L}$.
   :exlabel:`ex_transformer-block-stream-variance`

<!--en:b6f90639-->
5. **Tasa de colapso de los tokens.** La predicción de la :eqref:`eq_collapse-rate` no incluye ningún factor para la FFN porque solo la subcapa de atención mezcla información entre tokens. La FFN actúa por posición.
   1. Modifique `MiniBlock` para que se omita la subcapa de atención ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) y solo se ejecute la FFN con normalización posterior. Vuelva a ejecutar `signal_stats(pre_norm=False)`. Elimine las líneas que calculan los gradientes, pues ya no se usan los pesos de las proyecciones de atención. ¿Cuánta dispersión queda entre los tokens después de 32 bloques?
   2. Omita ahora la FFN y conserve la subcapa de atención. ¿Cuánto se aproxima la dispersión medida a la que predice la :eqref:`eq_collapse-rate` para $k = 8, 16, 32$?
   3. En la pila que solo contiene subcapas de FFN, la dispersión disminuye un poco. ¿Qué propiedad de GELU permite que una red prealimentada por posición sume un pequeño vector común a todos los tokens?
   :exlabel:`ex_transformer-block-ffn-width-rounding`

<!--en:3cce5cba-->
[Discusiones](https://d2l.discourse.group/t/36774)

<!--en:26de144d-->
El bloque Transformer: normalización previa, SwiGLU y propagación de la señal<br>**flujo residual · normalización previa frente a posterior · colapso de los tokens · RMSNorm y QK-Norm · SwiGLU · recuento de parámetros: 12d²**

<!--en:ddf34141-->
::: {.slide title="Por qué falla una red profunda con solo capas de atención"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:3bca3ab5-->
- **Ausencia de no linealidad por token:** Sin una FFN por posición entre las capas de atención, las proyecciones lineales se reducen a una sola aplicación de rango bajo sobre los canales de cada token.

<!--en:e7849f3e-->
- **Colapso de los tokens y gradientes casi nulos:** Al apilar $L = 32$ bloques con normalización posterior e inicialización de Xavier, la dispersión de los tokens cae a $\sim 10^{-4}$ y la norma del gradiente de la proyección de consultas del bloque 32, $\|\partial \mathcal{L} / \partial \mathbf{W}_q^{(32)}\|_F$, cae a $\sim 10^{-9}$.

<!--en:fd196e07-->
::: {.slide title="Mezcla de tokens frente a mezcla de canales en el flujo residual"}

<!--en:37774c41-->
[Anatomía del bloque]{.kicker}

<!--en:a9005933-->
- **Flujo residual compartido $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$:** Cada subcapa lee las representaciones del flujo, calcula una actualización en $\mathbb{R}^{B \times n \times d}$ y la suma al flujo sin sobrescribir las representaciones.

<!--en:b15b71b1-->
- **Atención multicabeza (mezcla de tokens):** El *único* operador en el que las posiciones $1, \dots, n$ de la secuencia intercambian información ($4d^2$ parámetros).

<!--en:87e27c8f-->
- **FFN por posición (mezcla de canales):** Aplica el mismo MLP por separado a cada vector de token $\mathbf{x}_i \in \mathbb{R}^d$ y transforma así el contexto que reúne la atención ($8d^2$ parámetros, dos tercios de los parámetros del bloque).

<!--en:03cf153e-->
::: {.slide title="Ubicación de la normalización: posterior frente a previa"}

<!--en:c0dae5ea-->
[Ubicación de la normalización]{.kicker}

<!--en:ba828e07-->
- **Normalización posterior (2017 / BERT):** Se normaliza el propio flujo residual principal después de cada suma:
  $$\mathbf{H} = \mathrm{Norm}_1(\mathbf{X} + \mathrm{Attn}(\mathbf{X})), \quad \mathbf{Y} = \mathrm{Norm}_2(\mathbf{H} + \mathrm{FFN}(\mathbf{H}))$$

<!--en:62335f5d-->
- **Normalización previa (GPT-2 / Llama / Qwen):** Se normaliza la entrada en la rama de cada subcapa, de modo que el flujo principal continúa sin interrupciones:
  $$\mathbf{H} = \mathbf{X} + \mathrm{Attn}(\mathrm{Norm}_1(\mathbf{X})), \quad \mathbf{Y} = \mathbf{H} + \mathrm{FFN}(\mathrm{Norm}_2(\mathbf{H}))$$

<!--en:755cfb88-->
::: {.slide title="Dos líneas de código distinguen la normalización posterior de la previa"}

<!--en:ce0f4436-->
[Implementación]{.kicker}

<!--en:5d873470-->
El bloque de diagnóstico `MiniBlock` usa la misma parametrización en ambas configuraciones. Solo cambia dónde se aplican `norm1` y `norm2`, a las sumas residuales o a las entradas de las ramas:

<!--en:45f2a54f-->
Una pila de $L$ bloques sin entrenar define una función aleatoria que, una vez fijados los pesos, es determinista. Por eso se puede medir cómo se propagan la varianza de la señal, la diversidad entre tokens y los gradientes en ambas configuraciones en el momento de la inicialización ($t = 0$).

<!--en:8041dbf5-->
::: {.slide title="Por qué la normalización posterior hace que los tokens se parezcan cada vez más"}

<!--en:7b76940e-->
[Mecanismo del colapso de los tokens]{.kicker}

<!--en:6d16f412-->
- Descomponer cada vector de token $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$ en la media de la secuencia $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ y la desviación propia de ese token $\boldsymbol{\delta}_i$.

<!--en:b1fd1ba4-->
- **La atención aleatoria refuerza $\boldsymbol{\mu}$:** Con pesos iniciales uniformes, a cada token se le suma $\mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ porque las desviaciones $\boldsymbol{\delta}_i$ se cancelan al promediarlas.

<!--en:517d8b6d-->
- **La normalización posterior reduce la escala:** Dividir todos los tokens por el mismo factor restablece la norma del flujo y reduce la magnitud de $\boldsymbol{\delta}_i$. La actualización común de cada capa ya ha aumentado $\boldsymbol{\mu}$ respecto a las desviaciones (`LayerNorm` centra los *canales* de cada token).

<!--en:c5b14f15-->
::: {.slide title="Predicción de la tasa de colapso exponencial de los tokens"}

<!--en:de057a66-->
[Deducción matemática]{.kicker}

<!--en:ee777553-->
- Sea $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_{i=1}^n \|\boldsymbol{\delta}_i\|^2$ el cociente entre la energía que comparten los tokens y la energía de sus desviaciones individuales. Entonces la dispersión relativa de los tokens es $s = (1 + \rho)^{-1/2}$.

<!--en:8ba6b756-->
- Con una ganancia de varianza por proyección de $g^2 = d\sigma^2$, el aumento del cociente en cada bloque con normalización posterior sigue la regla $\rho \mapsto (1 + g^4)\rho$. Tras varios bloques, la dispersión es
  $$s_k \approx \left(1 + \frac{(1 + g^4)^k}{63}\right)^{-1/2}$$

<!--en:f722f38b-->
::: {.slide title="La dispersión medida de los tokens concuerda con la ley analítica"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:0a5054d9-->
- **Normalización posterior + Xavier (`C0`):** La dispersión de los tokens disminuye exponencialmente con la profundidad y llega a $\sim 10^{-4}$ en el bloque 32. Queda ligeramente por debajo de la curva de puntos, que solo considera la atención, porque la media positiva de `GELU` hace que la FFN también sume un pequeño vector común.

<!--en:c1be2f73-->
- **Normalización posterior + $\mathcal{N}(0, 0.02^2)$ (`C2`):** Con pesos pequeños se mantiene $g^4 \approx 0.01$, de modo que la dispersión de los tokens se mantiene en $0.97$ a lo largo de 32 capas de anchura $d = 256$.

<!--en:f14628e7-->
- **Normalización previa + Xavier (`C1`):** Incluso con pesos grandes en la inicialización de Xavier ($g = 1$), la normalización previa conserva una diversidad considerable entre los tokens ($s_{32} \approx 0.37$), sin colapso exponencial.

<!--en:0c156638-->
::: {.slide title="Con una escala fija de 0.02, la ganancia de varianza crece con la anchura del modelo"}

<!--en:af5b852a-->
[Riesgo al aumentar la anchura]{.kicker}

<!--en:131ee3a1-->
- Para una matriz $\mathbf{W} \in \mathbb{R}^{d \times d}$ cuyos elementos tienen varianza fija $\sigma^2 = 0.02^2$, la ganancia de varianza por proyección crece linealmente con la anchura $d$:
  $$g^2 = d \sigma^2 = 0.0004\,d$$

<!--en:42e34be6-->
- Una desviación estándar fija de $\sigma = 0.02$ solo da una ganancia de varianza pequeña si $d \ll 2{,}500$. Con la anchura de un modelo de vanguardia ($d = 4{,}096$), la ganancia $g^2 = 1.64 > 1$ acelera el colapso de los tokens en una pila con normalización posterior respecto a la inicialización de Xavier.

<!--en:ab1747ed-->
::: {.slide title="El colapso de los tokens debilita los gradientes de las proyecciones de consultas y claves"}

<!--en:f410a91e-->
[Propagación de la señal hacia atrás]{.kicker}

<!--en:a02928ae-->
- **Desvanecimiento de los gradientes de $\mathbf{W}_q, \mathbf{W}_k$ en los últimos bloques:** Cuando los tokens $\mathbf{x}_1, \dots, \mathbf{x}_n$ que entran en el bloque 32 son casi idénticos, una perturbación de $\mathbf{W}_q$ o $\mathbf{W}_k$ desplaza casi por igual todas las puntuaciones de atención. La media ponderada con los pesos de la función softmax apenas cambia ($\|\nabla_{\mathbf{W}_q^{(32)}} \mathcal{L}\|_F \sim 10^{-9}$).

<!--en:96c2d2a6-->
- **La atenuación no ocurre en la pasada hacia atrás:** Con normalización posterior, el gradiente de $\mathbf{W}_q$ alcanza su máximo en el bloque 1 ($\sim 10^{-2}$) y disminuye en proporción al cuadrado de la dispersión de los tokens. En el bloque 32, los gradientes de $\mathbf{W}_v$ y $\mathbf{W}_o$ tienen el mismo orden de magnitud que con normalización previa. Con **normalización previa** (`C1`), el gradiente de la proyección de consultas disminuye por un factor de unos 30 en 32 bloques. Con normalización posterior disminuye más de seis órdenes de magnitud.

<!--en:887544c3-->
::: {.slide title="Desarrollo del flujo con normalización previa y escala residual 1/√(2L)"}

<!--en:ee2de8be-->
[Control de la varianza con normalización previa]{.kicker}

<!--en:88fa45c7-->
- Al desarrollar la expresión del flujo para $L$ bloques con normalización previa, se observa un camino de identidad ininterrumpido:
  $$\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{L} \bigl(\mathrm{Attn}_\ell(\mathrm{Norm}(\mathbf{X}^{(\ell-1)})) + \mathrm{FFN}_\ell(\mathrm{Norm}(\mathbf{H}^{(\ell)}))\bigr)$$

<!--en:d265f579-->
- **Regla de GPT-2 con factor $1/\sqrt{2L}$:** En cada bloque, la desviación estándar inicial de las dos matrices de proyección de salida al flujo residual (`W_o` y `W_2`) se multiplica por $1/\sqrt{2L}$. Así, la varianza acumulada en el flujo se mantiene en $\sum_{m=1}^{2L} \frac{\sigma^2}{2L} = \sigma^2 = O(1)$ a cualquier profundidad $L$.

<!--en:6bdb215e-->
::: {.slide title="RMSNorm sin centrado para acelerar el cálculo"}

<!--en:d25cce71-->
[Forma de normalización]{.kicker}

<!--en:2925b450-->
Zhang y Sennrich (2019) mostraron que `LayerNorm` debe su estabilidad a que acota la media cuadrática de las activaciones. Restar la media de los canales $\mu = \frac{1}{d}\sum_j x_j$ apenas contribuye a esa estabilidad:

<!--en:10844088-->
**Invariancia ante cambios de escala y desplazamientos:** Ambas normalizaciones son invariantes ante un cambio de escala positivo ($\mathbf{x} \mapsto 3\mathbf{x}$) si se desprecia el término de estabilización. Un desplazamiento constante ($\mathbf{x} \mapsto \mathbf{x} + 10$) altera la salida de `RMSNorm`, pero conserva la de `LayerNorm`. Omitir $\mu$ y $\boldsymbol{\beta}$ ahorra una pasada de reducción por token en la memoria HBM.

<!--en:36fa3566-->
::: {.slide title="La normalización de consultas y claves (QK-Norm) acota los logits"}

<!--en:0821ecab-->
[Estabilidad de la atención]{.kicker}

<!--en:f7c75717-->
- **Crecimiento cuadrático de los logits:** Si las normas espectrales de $\mathbf{W}_q$ y $\mathbf{W}_k$ aumentan por un factor $\lambda$ durante el entrenamiento, la cota para la magnitud de los logits de atención $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ aumenta por un factor **$\lambda^2$**. El aumento de los logits puede saturar la función softmax.

<!--en:0d385a2e-->
- **`QK-Norm` por cabeza:** Para una cabeza de anchura $d_h$, aplicar `RMSNorm` a las consultas y las claves con ganancia unitaria y sin el término de estabilización da $\|\hat{\mathbf{q}}_i\|_2 = \|\hat{\mathbf{k}}_j\|_2 = \sqrt{d_h}$. Por la desigualdad de Cauchy-Schwarz se obtiene la cota:
  $$\frac{|\hat{\mathbf{q}}_i^\top \hat{\mathbf{k}}_j|}{\sqrt{d_h}} \le \sqrt{d_h}$$

<!--en:71030f11-->
::: {.slide title="Invariancia de logits y entropía con QK-Norm: verificación empírica"}

<!--en:7a0e5db5-->
[Verificación de QK-Norm]{.kicker}

<!--en:18b06421-->
Al multiplicar $\mathbf{W}_q$ y $\mathbf{W}_k$ por $\lambda \in \{1, 4, 16\}$ con $n = 64$ tokens aleatorios ($d_h = 64$, entropía de la distribución uniforme de $\ln 64 \approx 4.16$ nats), se observa cómo se satura la función softmax y cómo `QK-Norm` recupera la entropía de atención:

<!--en:1175030b-->
::: {.slide title="QK-Norm mantiene constantes la dispersión de los logits y la entropía"}

<!--en:7a0e5db5-2-->
[Verificación de QK-Norm]{.kicker}

<!--en:df5cff3c-->
Sin `QK-Norm`, un aumento de $16\times$ en la escala de los pesos multiplica la desviación estándar de los logits por $16^2 = 256\times$ y reduce la entropía de la atención a $\approx 0.01\text{--}0.03$ nats (distribución casi one-hot). Con `QK-Norm`, la dispersión de los logits ($\approx 1.0$) y la entropía ($\approx 3.7$) se mantienen constantes a la precisión que muestran los resultados.

<!--en:ef75e1ef-->
::: {.slide title="La red prealimentada como memoria de claves y valores"}

<!--en:d1fa7d93-->
[Mezcla de canales]{.kicker}

<!--en:30ec0071-->
- Al expresar la FFN de dos capas en función de las columnas $\mathbf{w}_{1,j} \in \mathbb{R}^d$ de $\mathbf{W}_1$ y las filas $\mathbf{w}_{2,j} \in \mathbb{R}^d$ de $\mathbf{W}_2$, se ve que la red funciona como un banco de memoria direccionable por contenido (Geva et al., 2021):
  $$\mathrm{FFN}_{\mathrm{GELU}}(\mathbf{x}) = \sum_{j=1}^{4d} \mathrm{GELU}(\mathbf{x}^\top \mathbf{w}_{1,j})\, \mathbf{w}_{2,j}$$

<!--en:62aa7037-->
- **La mayoría de los parámetros del bloque:** Una matriz de $d \times 4d$ y otra de dimensiones transpuestas reúnen $8d^2$ parámetros ($3{,}072$ posiciones de memoria por bloque en GPT-2 Small, una por detector).

<!--en:c3d7788e-->
::: {.slide title="De los MLP con GELU a las redes SwiGLU con compuerta"}

<!--en:05e292cd-->
[Redes prealimentadas con compuerta]{.kicker}

<!--en:0e6886c9-->
- Los Transformers modernos sustituyen el MLP de dos matrices con activación `GELU` por una red **`SwiGLU`** con compuerta y sin sesgo (Shazeer, 2020):
  $$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \bigl(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2$$

<!--en:091bf24c-->
- **Ajuste al presupuesto de $8d^2$ parámetros:** Al reducir la anchura de la capa oculta de $4d$ a $d_{\text{ff}} = \operatorname{round}(\frac{8}{3}d)$, el número de parámetros de las 3 matrices coincide, salvo por el redondeo, con el presupuesto de $3 \times d \times \frac{8}{3}d = 8d^2$.

<!--en:37fb06bc-->
::: {.slide title="Una clase para dos variantes de la FFN con un número similar de parámetros"}

<!--en:12e5b97f-->
[Implementación de FeedForward]{.kicker}

<!--en:aea5dd9f-->
El módulo `FeedForward` permite elegir entre un MLP de anchura $4d$ con activación `GELU` y una red `SwiGLU` de anchura teórica $\frac{8}{3}d$. Con las anchuras teóricas, ambas variantes tienen $8d^2$ parámetros y requieren el mismo número de operaciones de punto flotante en las multiplicaciones matriciales:

<!--en:9ff50588-->
Con $d = 256$, `act='gelu'` usa $2 \times 256 \times 1024 = 524{,}288$ parámetros y `act='swiglu'` usa $3 \times 256 \times 683 = 524{,}544$ parámetros ($8.004\,d^2$ debido al redondeo $\frac{8}{3}\cdot 256 = 682.67 \to 683$).

<!--en:61b15b2f-->
::: {.slide title="Un TransformerBlock configurable y el recuento de sus parámetros"}

<!--en:3deca60b-->
[Bloque unificado y recuento de parámetros]{.kicker}

<!--en:a4a7966c-->
`TransformerBlock` reúne las opciones `norm` (`'rms'` o `'layer'`), `act` (`'swiglu'` o `'gelu'`), `pre_norm` y `bias`, junto con los puntos de extensión `attn_factory` y `ffn_factory` para sustituir los módulos predeterminados. Las configuraciones comparadas tienen $\approx 12d^2$ parámetros:

<!--en:c0bba112-->
**Regla práctica de los $12d^2$ parámetros:** En cada bloque denso con $H_{\text{kv}} = H$, la atención multicabeza tiene **$4d^2$** parámetros ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$) y la FFN tiene **$8d^2$** parámetros. En total son **$12d^2$** por capa ($7.08\text{M}$ por bloque con la anchura de GPT-2, $d = 768$).

<!--en:f4f3c16f-->
::: {.slide title="Repaso de conceptos: diseño de un bloque Transformer"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:38a668a3-->
Responder a las tres preguntas de diseño siguientes:

<!--en:361209a4-->
1. **Comparación desigual en un estudio de ablación:** En un modelo con una FFN de anchura $4d$ y activación `GELU`, con $d = 768$, se sustituye esa red por una FFN con `SwiGLU`. Por descuido, se mantiene la anchura de la capa oculta en $4d = 3{,}072$ en vez de reducirla a $\frac{8}{3}d = 2{,}048$. ¿Cuántos parámetros adicionales se introducen por bloque?

<!--en:7a60198c-->
2. **Factor de escala con y sin `QK-Norm`:** Sin `QK-Norm`, si se multiplican $\mathbf{W}_q$ y $\mathbf{W}_k$ por $\lambda = 8$, ¿qué factor multiplica la desviación estándar de los logits de atención? ¿Cuál es el factor con `QK-Norm`?

<!--en:77c416a9-->
3. **Factor de escala según la profundidad:** En un modelo de 32 bloques con normalización previa, ¿qué factor usa GPT-2 para escalar la desviación estándar inicial de $\mathbf{W}_o$ y $\mathbf{W}_2$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:ca381658-->
1. **$+4d^2 \approx 2.36\text{M}$ parámetros adicionales por bloque** ($12d^2 = 7.08\text{M}$ frente a $8d^2 = 4.72\text{M}$, un aumento del $50\%$ en el número de parámetros de la FFN). Así se confunde el efecto de la calidad de la arquitectura con el de la capacidad del modelo.

<!--en:fb855a40-->
2. **$\lambda^2 = 64\times$** sin `QK-Norm` (la salida de la función softmax se aproxima a un vector one-hot). **$1\times$ (invariante)** con `QK-Norm`.

<!--en:8bcfa971-->
3. **$1 / \sqrt{2L} = 1 / \sqrt{64} = 1/8 = 0.125$**. Con este factor, la suma de las varianzas de las $2L = 64$ ramas residuales se mantiene en $O(1)$.

<!--en:94e38d41-->
::: {.slide title="Resumen: anatomía y estabilidad del bloque Transformer"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:315df129-->
- **Mezcla de tokens ($4d^2$) + mezcla de canales ($8d^2$):** La atención multicabeza y la FFN con `SwiGLU` ($d_{\text{ff}} = \frac{8}{3}d$) suman $12d^2$ parámetros por bloque.

<!--en:ad760aa0-->
- **Normalización previa + factor $1/\sqrt{2L}$ en la inicialización de las proyecciones de salida:** Se conserva el camino de identidad para el gradiente y la varianza acumulada del flujo residual se mantiene en $O(1)$ a cualquier profundidad $L$.

<!--en:19742837-->
- **`RMSNorm` y `QK-Norm`:** La primera normaliza la escala con rapidez. Con la segunda, la desigualdad de Cauchy-Schwarz acota la magnitud de los logits ($\le \sqrt{d_h}$).
