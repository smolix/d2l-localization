<!--en:eff35701-->
# Cálculo de puntuaciones y enmascaramiento en la atención

<!--en:79bcc1ee-->
En la :numref:`sec_attention-pooling`, un núcleo gaussiano fijo (en inglés, gaussian kernel) determinaba los pesos de atención a partir de la distancia euclidiana en el espacio de entrada. En un modelo de secuencias, en cambio, la similitud debe aprenderse. Para identificar el sujeto de un verbo, el modelo debe encontrar la palabra que cumple esa función sintáctica, aunque otra tenga el embedding original más cercano. Al convertir la búsqueda suave (en inglés, soft lookup) en una capa entrenable de la red, surgen dos preguntas. ¿Qué función de puntuación $a(\mathbf{q}, \mathbf{k})$ debe calcular la capa? ¿Qué pares consulta-clave (en inglés, query–key pairs) deben excluirse de la búsqueda?

<!--en:765f696d-->
Una cabeza de atención que lee $n = 1{,}024$ tokens evalúa $n^2 = 1{,}048{,}576$ pares consulta-clave por secuencia. Por eso, el cálculo de las puntuaciones debe ser poco costoso y aprovechar directamente el hardware de multiplicación de matrices. Además, enmascaramos los pares no válidos antes de la normalización para que reciban peso cero. Es el caso de los pares que incluyen tokens de relleno (en inglés, padding) en un minilote (en inglés, minibatch) de secuencias de distinta longitud o tokens futuros en un modelo de lenguaje autorregresivo.

<!--en:360b0c97-->
En esta sección deducimos la fórmula de la *atención de producto escalar escalado* (en inglés, scaled dot-product attention), cuya puntuación es $\mathbf{q}^\top\mathbf{k}/\sqrt{d}$. Explicamos cómo el factor $1/\sqrt{d}$ evita la saturación de la función softmax en la inicialización. Implementamos el enmascaramiento booleano y la composición de máscaras. Por último, mostramos cómo la atención recupera alineaciones entre secuencias a partir de la supervisión en la salida como única señal de entrenamiento.

<!--en:cc1a6ca7-->
## Atención por producto escalar

<!--en:e084fc70-->
Consideremos el núcleo gaussiano de ancho de banda unitario de la :numref:`sec_attention-pooling`. Al desarrollar el término negativo proporcional al cuadrado de la distancia, obtenemos un producto interno y dos términos con normas al cuadrado:

<!--en:2d46eee9-->
Como $-\tfrac{1}{2}\|\mathbf{q}\|^2$ es constante para todas las claves $i$, este término se cancela en la normalización softmax. Si todas las claves tienen la misma norma, también se cancela $-\tfrac{1}{2}\|\mathbf{k}_i\|^2$. Si omitimos ambos términos incluso cuando las normas de las claves difieren, obtenemos la *puntuación por producto escalar* $\mathbf{q}^\top
\mathbf{k}_i$. El núcleo gaussiano penaliza los valores grandes de $\|\mathbf{k}_i\|$. Con el producto escalar, en cambio, la norma de la clave actúa como un factor multiplicativo a priori. Si aumentamos la norma de una clave y mantenemos su dirección y las demás claves fijas, aumenta el peso que le asigna cada consulta que tiene un producto escalar positivo con ella (ejercicio :exref:`ex_queries-keys-values-average-two-values`c).

<!--en:eedb06e3-->
En cambio, los primeros modelos de traducción automática neuronal usaban un MLP de una sola capa oculta, conocido como *atención aditiva* :cite:`Bahdanau.Cho.Bengio.2014`:

<!--en:8f9827da-->
donde se aprenden las matrices $\mathbf{W}_q \in \mathbb{R}^{r \times d_q}$ y $\mathbf{W}_k \in \mathbb{R}^{r \times d_k}$ y el vector de pesos $\mathbf{w}_v \in \mathbb{R}^{r}$. Los recuentos asintóticos de operaciones son similares ($O(nmr)$ frente a $O(nmd)$ para $n$ consultas y $m$ claves). Sin embargo, la atención aditiva debe materializar un tensor de activaciones ocultas de forma $n \times m
\times r$ y aplicar $\tanh$ elemento a elemento. La atención por producto escalar calcula las $n \times m$ puntuaciones con una sola multiplicación de matrices, $\mathbf{Q}\mathbf{K}^\top$. Una función de puntuación bilineal es menos general que un MLP. Esa diferencia carece de consecuencias prácticas cuando se usan proyecciones aprendidas para obtener las consultas y las claves. En ese caso, la puntuación es $(\mathbf{W}_q \mathbf{q})^\top (\mathbf{W}_k \mathbf{k})$ (véase también el ejercicio :exref:`ex_attention-scoring-additive-near-zero`).

<!--en:71931340-->
Queda por determinar un factor de escala crucial. Supongamos que las coordenadas de $\mathbf{q},
\mathbf{k} \in \mathbb{R}^d$ son variables aleatorias independientes con media $0$ y varianza $1$. Entonces, cada término $q_j k_j$ tiene media $0$ y varianza $1$, por lo que la suma $\mathbf{q}^\top \mathbf{k}$ tiene media $0$ y varianza $d$ (desviación estándar $8$ para $d = 64$). Cuando $d$ es grande, los productos escalares grandes pueden llevar la función softmax a regiones donde se produce el desvanecimiento del gradiente. Para evitarlo, :citet:`Vaswani.Shazeer.Parmar.ea.2017` dividen el producto escalar por $\sqrt{d}$ y así restablecen la varianza unitaria. Se obtiene la puntuación por *producto escalar escalado*:

<!--en:f42d7a71-->
Aquí, $1/\sqrt{d}$ desempeña el papel de la temperatura inversa $1/\sigma^2$ de la :numref:`sec_attention-pooling` y se ajusta automáticamente a la dimensión $d$ de los vectores. Con la normalización softmax obtenemos los pesos de atención

<!--en:1adb1c4c-->
y la salida $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\, \mathbf{v}_i$.

<!--en:7bf4dd3f-->
### Ejemplo resuelto

<!--en:5b1b13f5-->
Tomemos $d = 4$ (por lo que $1/\sqrt{d} = 1/2$) y consideremos dos consultas y tres pares clave-valor:

<!--en:f0c0bafc-->
1. *Puntuaciones:* Los productos escalares sin escalar de $\mathbf{q}_1$ con las tres claves son $(4, 0, 0)$. Los de $\mathbf{q}_2$ son $(0, 2, 2)$.

<!--en:505fc8f6-->
2. *Cambio de escala:* Al dividir por $\sqrt{4} = 2$, obtenemos $(2, 0, 0)$ y $(0, 1, 1)$.

<!--en:fdae2e2b-->
3. *Función softmax:* La consulta $\mathbf{q}_1$ asigna los pesos
   $\big(e^2/(e^2 + 2),\, 1/(e^2 + 2),\, 1/(e^2 + 2)\big) \approx
   (0.787, 0.107, 0.107)$ y la consulta $\mathbf{q}_2$ asigna los pesos
   $\big(1/(1 + 2e),\, e/(1 + 2e),\, e/(1 + 2e)\big) \approx
   (0.155, 0.422, 0.422)$.

<!--en:3b6ef542-->
4. *Suma ponderada:* $\mathbf{o}_1 = 0.787\,\mathbf{v}_1 + 0.107\,\mathbf{v}_2
   + 0.107\,\mathbf{v}_3 \approx (0.893, 0.213)$ y $\mathbf{o}_2 \approx
   (0.578, 0.845)$.

<!--en:916f53f1-->
Incluso una clave ortogonal a la consulta recibe un peso distinto de cero ($0.107$) con la función softmax. Las claves con el mismo producto escalar en las coordenadas activas de una consulta ($\mathbf{k}_2$ y $\mathbf{k}_3$ para $\mathbf{q}_2$) se reparten el peso restante por igual. Si omitiéramos el factor de escala $1/2$, el peso que la consulta $\mathbf{q}_1$ asigna a la clave $\mathbf{k}_1$ aumentaría de $0.787$ a $e^4/(e^4 + 2) \approx 0.96$.

<!--en:7502f5a3-->
### La varianza de las puntuaciones y el factor $1/\sqrt{d}$

<!--en:31410242-->
Cuando una puntuación supera a todas las demás por un amplio margen, el vector de pesos $\boldsymbol{\alpha}$ se aproxima a un vector one-hot y la función softmax *se satura*. La matriz jacobiana de $\boldsymbol{\alpha} = \mathrm{softmax}(\mathbf{a})$,

<!--en:0e391e57-->
converge a la matriz nula a medida que $\boldsymbol{\alpha}$ se aproxima a un vector one-hot (ejercicio :exref:`ex_attention-scoring-softmax-jacobian`). En una fila saturada, los gradientes respecto a las puntuaciones se desvanecen durante la retropropagación. Esto dificulta que las claves no seleccionadas ganen peso durante el entrenamiento.

<!--en:347a7a9e-->
Medimos este efecto con consultas cuyas coordenadas siguen una distribución normal estándar ($2{,}048$ consultas, cada una de las cuales atiende a $64$ claves aleatorias). Para cada dimensión $d \in
\{4, \ldots, 512\}$, comparamos las puntuaciones sin escalar con las que se multiplican por $1/\sqrt{d}$. Si el peso se reparte por igual entre $64$ claves, la entropía es de $\log 64 \approx
4.16$ nats. Una distribución one-hot tiene entropía $0$.

<!--en:8c243bad-->
El gráfico muestra el efecto de variar la anchura $d$ de la cabeza de atención de $4$ a $512$ en un eje logarítmico. En la atención por producto escalar, la entropía cae rápidamente al aumentar $d$ si las puntuaciones se dejan sin escalar. Al multiplicarlas por $1/\sqrt{d}$, la entropía de la atención se mantiene prácticamente constante en todas las anchuras.

<!--en:3ca69b1c-->
La tabla siguiente muestra, para cinco anchuras, la entropía, la media del peso máximo y la media de la norma de Frobenius de la matriz jacobiana de la función softmax.

<!--en:72db801b-->
Con el factor de escala $1/\sqrt{d}$, la entropía se mantiene cerca de $\log 64 - \tfrac{1}{2}
\approx 3.66$ nats en todas las anchuras (ejercicio :exref:`ex_attention-scoring-entropy-of-random-scores`). La media del peso máximo es $\approx 0.11$ y la media de la norma de la matriz jacobiana es $\approx 0.18$. Sin ese factor, la desviación estándar de las puntuaciones crece como $\sqrt{d}$. Para $d = 512$, la entropía cae a $\approx 0.2$ nats. Ya en la inicialización aleatoria, la clave con mayor puntuación recibe en promedio más del $90\%$ del peso y la norma media de la matriz jacobiana se reduce a la mitad. Con el factor $1/\sqrt{d}$, la concentración inicial de los pesos de la función softmax es independiente de la anchura de la cabeza, aunque las proyecciones aprendidas pueden concentrar más el peso durante el entrenamiento. Una vez que las consultas y las claves se alinean, los productos escalares crecen como $O(d)$. Esto motiva el uso del factor de escala $1/d$ en la parametrización de actualización máxima (en inglés, maximal update parametrization) de la :numref:`sec_scaling`. En muchos modelos recientes, la temperatura es independiente de las proyecciones. Estos modelos normalizan las consultas y las claves para que tengan norma unitaria y aprenden la escala de las puntuaciones como un parámetro aparte. Veremos este diseño, llamado *QK-norm*, en la :numref:`sec_transformer-block`.

<!--en:a2344bb8-->
Con este factor de escala, la concentración de los pesos es independiente de la anchura $d$, pero sigue dependiendo del número de claves $m$. Si las puntuaciones tienen varianza unitaria, la entropía es de unos $\log m -
\tfrac{1}{2}$ nats. Esa es la entropía de un reparto uniforme entre unas $0.6\,m$ claves, una fracción fija del contexto. El peso de la clave buscada se diluye del mismo modo. Si su puntuación supera a la de cada una de las otras $m - 1$ claves por un margen $g$, recibe un peso de $1/(1 + (m-1)e^{-g})$. Con un margen de $g = 9$, su peso es de aproximadamente $0.9$ entre $1{,}000$ claves y de menos de $0.1$ entre $100{,}000$. Para que el peso siga concentrado en esa clave, el margen debe crecer como $\log m$. Al evaluar un modelo con un contexto más largo que el de entrenamiento, la atención se dispersa si el margen entre puntuaciones se mantiene. Por eso algunos modelos aumentan la escala de las puntuaciones con la longitud del contexto (véase la :numref:`sec_attention-further-reading`).

<!--en:c4d98b0a-->
## Enmascaramiento

<!--en:919f31c0-->
Dos condiciones habituales excluyen determinados pares de consulta y clave del cálculo de la atención:

<!--en:41702b19-->
1. **Relleno:** Cuando rellenamos secuencias de distinta longitud con tokens `<blank>` para formar un minilote, ninguna consulta debe atender a las posiciones de relleno (en inglés, padding).

<!--en:1ba4e8fa-->
2. **Causalidad:** En el modelado autorregresivo del lenguaje, la consulta en la posición $t$ solo puede atender a las claves en posiciones $j \le t$.

<!--en:9e038af0-->
Representamos ambas restricciones mediante una *máscara* booleana. Este tensor toma el valor `True` en las posiciones donde la consulta $i$ puede atender a la clave $j$.

<!--en:f30dd2a1-->
### La función softmax enmascarada

<!--en:f87fde03-->
Para conservar la forma de los tensores densos, la *función softmax enmascarada* (en inglés, masked softmax) sustituye las puntuaciones excluidas (`~mask`) por un número negativo de gran magnitud antes de llamar a `softmax`. Al elegir el valor de relleno, debemos tener en cuenta las diferencias entre los formatos de punto flotante:

<!--en:441091d6-->
* Una constante fijada en el código, como $-10^6$, provoca un desbordamiento en float16, cuya magnitud finita máxima es $65{,}504$.

<!--en:dad43285-->
* El literal $-\infty$ produce `NaN` siempre que se enmascara toda la fila de una consulta. Esto ocurre porque la versión numéricamente estable de la función softmax resta el máximo de la fila, $-\infty$, y obtiene $-\infty - (-\infty) = \mathrm{NaN}$.

<!--en:d0d9c4e6-->
* Usamos como relleno el valor *finito* más negativo que admite el tipo de datos del tensor (`finfo(dtype).min`). Si el máximo de la fila supera suficientemente ese valor, las exponenciales de las puntuaciones excluidas se reducen por subdesbordamiento a cero exacto en float16, bfloat16 y float32 sin producir `NaN`. En cualquier fila de consulta en la que se excluyan todas las claves (`~mask.any(-1)`), `masked_softmax` pone explícitamente a cero los pesos resultantes.

<!--en:4991cabf-->
Como basta con que `mask` sea compatible con `X` mediante broadcasting, podemos almacenar la máscara de relleno que comparten todas las consultas de una secuencia con la forma `(batch, 1, keys)`.

<!--en:774c6325-->
Consideremos un lote (en inglés, batch) de dos secuencias de longitud $4$, con longitudes válidas de $2$ y $3$, respectivamente. Si todas las puntuaciones son cero, `masked_softmax` reparte el peso de manera uniforme entre las claves del prefijo válido de cada fila:

<!--en:7e834401-->
### Enmascaramiento causal

<!--en:a39c5cd9-->
Si hay tantas consultas como claves, la máscara causal permite que la consulta $i$ atienda a la clave $j$ solo si $j \le i$. Así se obtiene una matriz triangular inferior que excluye $n(n-1)/2$ de los $n^2$ pares ($523{,}776$ pares para $n = 1{,}024$). Cuando `num_queries < num_keys`, como ocurre al generar tokens con una caché, `causal_mask` alinea las consultas con las últimas posiciones de la secuencia.

<!--en:d6d880d9-->
### Composición de máscaras

<!--en:bec7b2ad-->
Cuando se aplican varias restricciones a la vez, un par es válido solo si todas lo permiten. Por tanto, combinamos las máscaras booleanas mediante un Y lógico (`&`) con broadcasting (véase la :numref:`fig_mask-algebra`).

<!--en:cc20a6ce-->
![Las máscaras se combinan mediante un Y lógico. Para una secuencia de longitud 6 con longitud válida 3, la máscara de relleno almacena una sola fila de claves. El broadcasting repite esa fila para cada consulta (las repeticiones se muestran en un tono más claro). La máscara causal forma un triángulo inferior. El Y lógico permite un par solo si ambas máscaras lo permiten. Las filas representan las consultas, las columnas representan las claves y las celdas coloreadas indican los pares permitidos.](../img/mdl-attention-mask-algebra.svg)

<!--en:2eb80812-->
Si todas las puntuaciones son iguales, al combinar una máscara de relleno (con longitudes válidas $6$ y $3$) con una máscara causal obtenemos un triángulo causal completo para la primera secuencia. En la segunda, todas las filas quedan truncadas en la clave $3$:

<!--en:ae1132a4-->
En la secuencia más corta, las consultas de $4$ a $6$ también ocupan posiciones de relleno. Aun así, cada una conserva claves válidas porque cada fila del triángulo causal abarca desde la clave $1$. Esta propiedad depende de la forma de la máscara causal. Supongamos que combinamos la máscara de relleno con una *ventana deslizante* (en inglés, sliding window). Cada consulta solo puede acceder a las pocas claves más recientes. Si la ventana queda por completo dentro del relleno, la consulta se queda sin claves válidas. Dos máscaras que por separado dejan claves válidas en cada fila pueden dejar una fila vacía al combinarse. En ese caso, `masked_softmax` pone a cero los pesos de esa fila.

<!--en:8ad5fdf3-->
La misma álgebra booleana sirve para las *secuencias empaquetadas* (en inglés, packed sequences). En ellas se concatenan varios documentos cortos en una sola fila para evitar el costo adicional del relleno. El indicador `doc[:, None] == doc[None, :]` comprueba si dos posiciones pertenecen al mismo documento. Al combinarlo con `causal_mask` mediante un Y lógico, obtenemos una máscara causal diagonal por bloques:

<!--en:03ac08ca-->
## Atención para un minilote

<!--en:041d0186-->
Apilamos las $n$ consultas en $\mathbf{Q} \in \mathbb{R}^{n \times d}$, las $m$ claves en $\mathbf{K} \in \mathbb{R}^{m \times d}$ y los $m$ valores en $\mathbf{V} \in \mathbb{R}^{m \times d_v}$. Así expresamos la atención de producto escalar escalado mediante dos multiplicaciones de matrices y una aplicación de la función softmax por filas (véase la :numref:`fig_attention-shapes`):

<!--en:6e5479e4-->
![Formas de los tensores en la atención de producto escalar escalado. La matriz $\mathbf{Q}\mathbf{K}^\top/\sqrt{d}$ contiene las puntuaciones de los $n \times m$ pares de consulta y clave. El enmascaramiento y la función softmax aplicada a cada fila convierten las puntuaciones en los pesos de la matriz $\mathbf{A}$. Aquí se usa una máscara causal que deja vacía la zona por encima de la diagonal. Al multiplicar la matriz de pesos por $\mathbf{V}$, se obtiene una suma ponderada de valores por consulta.](../img/mdl-attention-shapes.svg)

<!--en:c9b7dd2c-->
En las entradas por lotes, el eje de lote ocupa la primera posición, seguido del eje de cabezas de atención si está presente. El producto de matrices por lotes `@` opera sobre los dos últimos ejes y aplica broadcasting automáticamente a los ejes iniciales. Para una cabeza de GPT-2 small ($n = m = 1{,}024$, $d = d_v =
64$), la matriz de puntuaciones contiene $1{,}048{,}576$ números de punto flotante (4 MiB en fp32). Los dos productos requieren $4n^2 d \approx 0.27$ GFLOPs. Tanto la memoria para las puntuaciones como el número de operaciones crecen de forma cuadrática con $n$.

<!--en:e41b5f81-->
### La clase DotProductAttention

<!--en:639f1439-->
`DotProductAttention` implementa la :eqref:`eq_softmax_QK_V` con enmascaramiento opcional y dropout en los pesos de atención (con una tasa predeterminada de $0.0$). Guarda los pesos de atención más recientes en `attention_weights` para que podamos examinarlos.

<!--en:e3a903ad-->
Al evaluar `DotProductAttention` con los vectores de la :numref:`subsec_attention-worked-example`, obtenemos los mismos resultados que en el cálculo a mano:

<!--en:375cc14a-->
### Correspondencias entre las letras de dos palabras

<!--en:2cc0b42d-->
Veamos qué puede distinguir una comparación basada solo en el contenido y sin proyecciones. A cada letra distinta que aparece en `"attention"` o en `"translation"` le asignamos un embedding aleatorio $\mathbf{e} \in \mathbb{R}^{32}$ con coordenadas de distribución normal estándar. Usamos las letras de `"attention"` como consultas y las de `"translation"` como claves. Para dos letras iguales, la puntuación escalada tiene un valor esperado de $\mathbb{E}[\|\mathbf{e}\|^2]/\sqrt{32} = \sqrt{32}
\approx 5.7$. Para dos letras distintas, el valor esperado es $0$ y la varianza es unitaria.

<!--en:a795a189-->
Se distinguen tres comportamientos:

<!--en:01396aaa-->
1. Cuando solo hay una coincidencia (`i`, `o`), la consulta concentra casi todo el peso en la letra correspondiente.

<!--en:0eab7449-->
2. Cuando hay varias coincidencias (`a`, `t`, `n`), la consulta reparte el peso por igual entre todas las apariciones de la letra en `"translation"`, porque las claves que solo representan el contenido no distinguen las posiciones.

<!--en:4c759120-->
3. Las consultas sin coincidencia (`e`) reparten su masa de probabilidad entre claves con puntuaciones aleatorias. Los pesos de la función softmax deben sumar uno incluso cuando ninguna clave es pertinente. En los modelos de lenguaje entrenados, el token inicial suele absorber esa masa sobrante y actúa como *sumidero de atención* (en inglés, attention sink) :cite:`Xiao.Tian.Chen.ea.2024`.

<!--en:63642c6b-->
## La atención como alineación aprendida

<!--en:c9e9ee37-->
La atención aprendida surgió en la traducción automática neuronal :cite:`Bahdanau.Cho.Bengio.2014`. Se introdujo para aliviar el cuello de botella que suponía representar toda la secuencia con un vector de tamaño fijo en las RNN de secuencia a secuencia (véase la :numref:`sec_seq2seq`). En cada paso de decodificación, el decodificador consultaba todos los estados del codificador. Los pesos de atención aprendidos revelaban espontáneamente las alineaciones entre palabras de la lengua de origen y la de destino. Estas seguían una diagonal monótona, con cruces fuera de la diagonal allí donde cambiaba el orden de las palabras (por ejemplo, *«black cat»* en inglés frente a *«chat noir»* en francés).

<!--en:3c0d6ec8-->
Podemos observar cómo surge la alineación en un modelo mínimo llamado `ToyAligner`. Cada secuencia de origen consta de $8$ tokens extraídos de un vocabulario de tamaño $16$. Para obtener la secuencia de destino, aplicamos una permutación fija $\pi$ que intercambia las posiciones $3$ y $4$. Cada posición de salida $j$ tiene un vector de consulta aprendido. Para obtener cada clave de origen, concatenamos los vectores one-hot del token y de su posición y aplicamos una proyección lineal. Los valores son los vectores one-hot de los tokens de origen.

<!--en:6c8b229e-->
Entrenamos `ToyAligner` con Adam durante 100 pasos para minimizar la log-verosimilitud negativa (en inglés, negative log-likelihood) de los tokens de destino en el orden permutado.

<!--en:16659da1-->
Comparamos un modelo sin entrenar con los modelos de tres ejecuciones de entrenamiento independientes. Los evaluamos en $1{,}000$ secuencias de prueba. En las tres ejecuciones, el descenso de gradiente converge a una exactitud del $100\%$. Cada modelo entrenado asigna más del $99\%$ del peso a la posición $\pi(j)$, en promedio sobre las posiciones de salida:

<!--en:866a051d-->
Representamos la matriz de pesos de atención de la primera secuencia de prueba antes y después del entrenamiento. En `ToyAligner`, la distribución inicial carece de estructura. Tras el entrenamiento, la posición del peso máximo de cada fila coincide con la que indica la matriz de permutación de $\pi$ (con el intercambio fuera de la diagonal en las posiciones $3$ y $4$):

<!--en:4372bdd8-->
Tras el entrenamiento, la posición del peso máximo de cada fila del mapa de calor de los pesos de atención reproduce el patrón de la matriz de permutación de $\pi$. Esto ocurre incluso si se repiten tokens en la secuencia de origen, porque las claves codifican tanto la posición como la identidad del token. En el modelado de secuencias en general, las consultas deben derivarse de la propia secuencia. Una sola posición puede necesitar recuperar varios valores distintos a la vez (véase la :numref:`sec_multihead-attention`). Las codificaciones posicionales también deben generalizar a secuencias de distintas longitudes (véase la :numref:`sec_positional-information`).

<!--en:30ac03ff-->
## Resumen

<!--en:a38a4d0f-->
La puntuación por producto escalar escalado $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k} / \sqrt{d}$ omite las penalizaciones por el cuadrado de las normas que aparecen en el núcleo gaussiano. Con una sola multiplicación de matrices $\mathbf{Q}\mathbf{K}^\top$ se calculan las puntuaciones de todos los pares de consulta y clave. Para las entradas de varianza unitaria del análisis anterior, dividir por $\sqrt{d}$ conserva la varianza unitaria de las puntuaciones. Así se evita la saturación de la función softmax y el desvanecimiento de los gradientes respecto a las puntuaciones al aumentar la anchura $d$ de la cabeza. Las máscaras booleanas imponen restricciones estructurales como las del relleno de secuencias y la decodificación causal, y se combinan mediante un Y lógico. Para evitar el desbordamiento en `float16` y la propagación de `NaN`, se usa `finfo(dtype).min` como valor de relleno y se ponen explícitamente a cero los pesos de las filas sin claves válidas. Por último, con claves que solo codifican el contenido, la atención se reparte por igual entre las apariciones de un mismo token. Con claves que también codifican la posición, se pueden aprender alineaciones entre secuencias de extremo a extremo.

<!--en:2294243a-->
## Ejercicios

<!--en:e148c7aa-->
1. **Invariancias de la puntuación.** Tanto la puntuación gaussiana de la :eqref:`eq_gaussian-expansion` como el producto escalar escalado de la :eqref:`eq_dot_product_attention` definen los pesos de atención mediante la función softmax de la :eqref:`eq_attn-scoring-alpha`.
    1. Considere tres transformaciones. La primera suma un mismo vector $\mathbf{c}$ a todas las claves. La segunda suma $\mathbf{c}$ a la consulta y a todas las claves. La tercera multiplica la consulta y todas las claves por una misma matriz ortogonal. Para cada una de las dos puntuaciones, determine cuáles de estas transformaciones dejan los pesos sin cambios.
    1. Por lo general, las consultas y las claves se calculan a partir de las entradas mediante las aplicaciones afines $\mathbf{q} = \mathbf{W}_q \mathbf{x} + \mathbf{b}_q$ y $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. Desarrolle $\mathbf{q}^\top \mathbf{k}_i$ como suma de cuatro términos y demuestre que los pesos no dependen de $\mathbf{b}_k$. ¿Cuál es el gradiente de la pérdida respecto a $\mathbf{b}_k$?
    1. ¿A través de cuál de los cuatro términos influye $\mathbf{b}_q$ en los pesos? ¿Qué preferencia por unas claves frente a otras puede expresar ese sesgo que la puntuación sin sesgo no puede expresar?

<!--en:32df9b25-->
1. [code] **La matriz jacobiana de la función softmax.** `jacobian_norm` mide la norma de Frobenius de la matriz jacobiana que se calcula en la :eqref:`eq_softmax-jacobian`.
    1. Deduzca la :eqref:`eq_softmax-jacobian` a partir de la :eqref:`eq_attn-scoring-alpha`. Demuestre que, para puntuaciones finitas, el vector cuyas componentes son todas iguales a uno genera el espacio nulo de la matriz jacobiana. Compruebe la fórmula mediante diferenciación automática con un vector aleatorio de puntuaciones.
    1. Calcule la norma cuando el peso se reparte uniformemente entre $k$ de las $m$ claves y encuentre el valor de $k$ que la maximiza. Muestree vectores de pesos aleatorios y compruebe que ninguno da una norma superior a ese máximo. Use el resultado para explicar por qué, en la tabla, la norma correspondiente a las puntuaciones sin escalar aumenta al pasar de $d = 4$ a $d = 16$ y luego disminuye.
   :exlabel:`ex_attention-scoring-softmax-jacobian`

<!--en:d9a976bb-->
1. **Filas completamente enmascaradas.** `masked_softmax` sustituye las puntuaciones excluidas por el valor finito más negativo del tipo de datos y luego pone a cero los pesos de las filas que corresponden a consultas sin claves válidas.
    1. Construya una fila de cuatro puntuaciones en la que se excluyan todas las claves. Rellénela en tres pruebas distintas con $-10^6$ en float16, con $-\infty$ en float32 y con `finfo(dtype).min` en float32. Aplique en cada caso la función softmax del framework sin el paso final de `masked_softmax` que pone los pesos a cero. Indique qué obtiene en cada prueba y explique cómo la resta del máximo de la fila da lugar a cada resultado.
    1. En una capa de autoatención, las consultas, las claves y los valores proceden de la misma secuencia. Suponga que una consulta en una posición de relleno carece de claves válidas, como puede ocurrir con las máscaras compuestas de la :numref:`subsec_composing-masks`. Suponga también que las puntuaciones excluidas se sustituyen por $-\infty$, de modo que la salida en esa posición es NaN. Esa salida se descarta y, en la siguiente capa de atención, todas las consultas válidas excluyen la posición de relleno como clave. Explique por qué, aun así, el NaN corrompe las salidas de todas las posiciones válidas de esa secuencia en la siguiente capa.

<!--en:f8004b14-->
1. **Máscaras compuestas.** En la :numref:`subsec_composing-masks` vimos cómo combinar máscaras mediante un Y lógico. Dos máscaras que por separado dejan al menos una clave válida para cada consulta pueden dejar alguna consulta sin claves válidas al combinarse. Una ventana deslizante causal de anchura $w$ permite que la consulta en la posición $t$ atienda a las claves en las posiciones $t - w + 1, \ldots,
   t$.
    1. Para una secuencia de longitud $6$ con longitud válida $3$, escriba la máscara de relleno y la máscara de ventana deslizante causal de anchura $2$ como matrices booleanas de $6 \times 6$. Compruebe que cada una deja al menos una clave para cada consulta e identifique las consultas cuya fila queda vacía al aplicar el Y lógico.
    1. Demuestre que la conjunción de varias máscaras no tiene filas vacías si cada máscara permite que cada consulta atienda a su propia posición. De las cuatro máscaras (de relleno, causal, de ventana deslizante y de secuencias empaquetadas), ¿cuáles cumplen esta condición? ¿Qué indica la respuesta sobre las filas vacías que encontró?
    1. Algunas implementaciones añaden una matriz de sesgo cuyos elementos valen $0$ para los pares permitidos y $c < 0$ para los excluidos. Para combinar las máscaras, suman sus sesgos. Tome como $c$ el valor finito más negativo que se puede representar en precisión simple, aproximadamente $-3.4 \times 10^{38}$. Calcule en precisión simple la suma de dos sesgos de ese valor. Determine qué devuelve la función softmax para una fila en la que ambas máscaras excluyen todas las claves y para otra en la que se excluyen todas las claves, aunque algunas quedan excluidas por una sola máscara.
   :exlabel:`ex_attention-scoring-composite-masks`

<!--en:ef81a0c6-->
1. **Entropía de las puntuaciones aleatorias.** ● En la gráfica anterior, la curva de entropía para las puntuaciones escaladas se mantiene cerca de $3.7$ nats, por debajo del valor de la distribución uniforme, $\log 64 \approx 4.16$. Fije una consulta $\mathbf{q} \in \mathbb{R}^d$ y genere $m$ claves con coordenadas independientes de distribución normal estándar, como hace `softmax_weights`.
    1. Demuestre que las puntuaciones escaladas $a_i = \mathbf{q}^\top \mathbf{k}_i /
       \sqrt{d}$ son variables normales independientes con media $0$ y varianza $s^2 = \|\mathbf{q}\|^2 / d$. Calcule el valor esperado de $s^2$ cuando la consulta $\mathbf{q}$ se genera como en `softmax_weights`.
    1. La entropía de los pesos es $H = \log Z - \sum_i \alpha_i a_i$, donde $Z = \sum_j \exp(a_j)$. Para $m$ grande, sustituya $Z/m$ y $\sum_i \exp(a_i)\, a_i / m$ por sus valores esperados y deduzca la aproximación
       $$H \approx \log m - \frac{s^2}{2}.$$
       Evalúela para $m = 64$ y $s = 1$.
    1. La aproximación requiere que $Z$ se concentre en torno a su media. Calcule la desviación estándar relativa de $Z$ en función de $s$ y $m$. A partir de ella, deduzca una condición sobre $s^2$ bajo la cual sea válida la aproximación. Para las puntuaciones sin escalar, la varianza es $s^2 = \|\mathbf{q}\|^2$ y su valor esperado es $d$. Evalúe la desviación estándar relativa para $m = 64$ en los casos $s^2 = 4$ y $s^2 = 8$. Compare la aproximación con las entropías que muestra la gráfica anterior para las puntuaciones sin escalar con $d = 4$ y $d = 8$.
   :exlabel:`ex_attention-scoring-entropy-of-random-scores`

<!--en:3b849c69-->
1. [code] **Puntuaciones aditivas cerca de cero.** ● La puntuación aditiva de la :eqref:`eq_additive-attn` suma la consulta proyectada y la clave proyectada antes de aplicar $\tanh$.
    1. Sustituya $\tanh$ por la función identidad y demuestre que, en ese caso, los pesos de atención no dependen de la consulta.
    1. Desarrolle $\tanh$ hasta el tercer orden alrededor de cero e identifique los términos de menor orden que hacen que los pesos dependan de la consulta. Indique cómo varía la magnitud de esa dependencia al multiplicar tanto $\mathbf{W}_q$ como $\mathbf{W}_k$ por un factor pequeño $\epsilon$.
    1. Implemente la puntuación aditiva para $3$ consultas y $6$ claves en $\mathbb{R}^8$ cuyas coordenadas se extraigan de una distribución normal estándar. Fije la anchura de la capa oculta en $r = 16$. Genere los elementos de $\mathbf{W}_q$, $\mathbf{W}_k$ y $\mathbf{w}_v$ a partir de la distribución normal estándar y divídalos por la raíz cuadrada de la anchura de entrada correspondiente. Multiplique $\mathbf{W}_q$ y $\mathbf{W}_k$ por $\epsilon \in \{1, 0.3, 0.1, 0.03\}$. Para cada factor, mida la mayor diferencia entre las filas de pesos de las tres consultas y promedie esa diferencia sobre muchas realizaciones aleatorias. Compruebe si la diferencia media varía con el factor según la dependencia que dedujo. ¿Para cuáles de estos factores dependen los pesos de manera apreciable de la consulta?
   :exlabel:`ex_attention-scoring-additive-near-zero`

<!--en:c83eee72-->
1. [code] **Variantes de la alineación.** ● El modelo `ToyAligner` de la :numref:`subsec_learned-alignment` aprende la permutación $\pi$ con una consulta aprendida por posición de salida y con claves que codifican tanto el token como su posición.
    1. Elimine de las claves el vector one-hot de la posición para que dependan solo del token. Antes del entrenamiento, prediga si la posición de salida $j$ aún puede concentrar su peso en $\pi(j)$ y qué exactitud aproximada puede alcanzar el modelo. Luego entrénelo y compare los resultados con sus predicciones. Relacione lo que observe con el ejemplo de las letras de la :numref:`subsec_cross-attention-alignment`.
    1. Sustituya la puntuación por la regla aditiva de la :eqref:`eq_additive-attn` y compare cuántos pasos necesita cada modelo para alcanzar una exactitud del $99\%$. Antes de entrenar, use el ejercicio :exref:`ex_attention-scoring-additive-near-zero` para predecir cómo se comportará al principio el modelo aditivo si los pesos de las proyecciones se inicializan con valores pequeños. Compruebe la predicción.
    1. Use consultas y claves de anchura $d \in \{16, 256, 1024\}$ con inicialización normal estándar. Entrene el modelo con y sin el factor $1/\sqrt{d}$. Relacione las curvas de entrenamiento con la entropía de los pesos en el momento de la inicialización.
    1. Demuestre que `ToyAligner` no puede aprender una reordenación que dependa de los tokens, como intercambiar dos tokens adyacentes solo cuando el primero pertenece a un subconjunto determinado del vocabulario. (Pista: la puntuación suma un término que aplica la misma función al token en todas las posiciones y un término que depende de la posición. Compare las puntuaciones de los dos tokens adyacentes). Indique de qué tendría que depender la consulta o de qué tendrían que depender las claves.

<!--en:647c3ed8-->
[Discusiones](https://d2l.discourse.group/t/36769)

<!--en:6eabebea-->
Funciones de puntuación de la atención, producto escalar escalado y enmascaramiento<br>**puntuación por producto escalar frente a puntuación aditiva · control de la varianza con 1/√d · matriz jacobiana de la función softmax · álgebra de máscaras booleanas · alineación aprendida**

<!--en:12f3d0f5-->
::: {.slide title="Dos requisitos de una capa de atención entrenable"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:823659a1-->
- **1. Función de puntuación rápida y entrenable ($n^2$ pares):** Una sola cabeza de atención que lee $n = 1{,}024$ tokens evalúa $1{,}024^2 = 1{,}048{,}576$ pares consulta-clave por capa. La función de puntuación $a(\mathbf{q}, \mathbf{k})$ debe aprovechar directamente el hardware de la GPU para la multiplicación de matrices densas.

<!--en:466d31de-->
- **2. Exclusión de pares no válidos (enmascaramiento):** Los minilotes con relleno contienen tokens `<blank>`. Los modelos de lenguaje causales deben bloquear los $n(n-1)/2 = 523{,}776$ pares con claves en posiciones futuras para impedir que la posición $t$ acceda a los tokens en posiciones $> t$.

<!--en:3bb14460-->
::: {.slide title="De la distancia del núcleo gaussiano a la puntuación por producto escalar"}

<!--en:74227c94-->
[Deducción de la puntuación]{.kicker}

<!--en:a63b8a29-->
- **Desarrollo de la distancia al cuadrado en el núcleo gaussiano:**
  $$-\frac{1}{2}\|\mathbf{q} - \mathbf{k}_i\|^2 = \mathbf{q}^\top \mathbf{k}_i - \frac{1}{2}\|\mathbf{k}_i\|^2 - \frac{1}{2}\|\mathbf{q}\|^2$$

<!--en:19f1b5e3-->
- **Cancelación del término de la norma de la consulta:** Como $-\frac{1}{2}\|\mathbf{q}\|^2$ es constante para todas las claves $i$, se cancela por la invariancia ante desplazamientos de la función softmax.

<!--en:6c88bd63-->
- **La norma de la clave como factor a priori:** Al omitir $-\frac{1}{2}\|\mathbf{k}_i\|^2$, se obtiene $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$. Así, $\|\mathbf{k}_i\|$ actúa como factor multiplicativo a priori de la relevancia de la clave.

<!--en:920268df-->
::: {.slide title="Puntuación aditiva (MLP) frente a puntuación por producto escalar"}

<!--en:5c3066c9-->
[Eficiencia del hardware]{.kicker}

<!--en:aed405b2-->
- **Atención aditiva (Bahdanau et al., 2014):** Para calcular $a_{\textrm{add}}(\mathbf{q}, \mathbf{k}) = \mathbf{w}_v^\top \tanh(\mathbf{W}_q \mathbf{q} + \mathbf{W}_k \mathbf{k})$, se materializa un tensor 3D de activaciones intermedias de forma $(n, m, r)$.

<!--en:21b28dfd-->
- **Riesgo de los pesos pequeños:** Cerca de $0$, se puede usar la aproximación lineal $\tanh(u) \approx u$. Con esta aproximación, el término de la consulta $\mathbf{W}_q\mathbf{q}$ es el mismo para todas las claves y se cancela en la función softmax.

<!--en:1284c47d-->
- **Producto escalar escalado ($\mathbf{Q}\mathbf{K}^\top / \sqrt{d}$):** Calcula las $n \times m$ puntuaciones con una sola operación GEMM en los Tensor Core y combina $\mathbf{q}$ y $\mathbf{k}$ de forma bilineal a cualquier escala.

<!--en:be5ae169-->
::: {.slide title="Por qué la desviación estándar de los productos escalares sin escalar crece como √d"}

<!--en:5b01b6a8-->
[Calibración de la varianza]{.kicker}

<!--en:8cae2414-->
- **Crecimiento lineal de la varianza:** Para coordenadas $q_j, k_j$ independientes, de media cero y varianza unitaria,
  $$\mathbb{E}[\mathbf{q}^\top \mathbf{k}] = 0, \qquad \textrm{Var}(\mathbf{q}^\top \mathbf{k}) = d$$

<!--en:744c09b4-->
- **Aumento de la dispersión:** Los productos escalares sin escalar tienen una desviación estándar de $\sqrt{d}$ ($8$ para $d = 64$ y $22.6$ para $d = 512$), lo que lleva a la saturación de la función softmax.

<!--en:665ea0f3-->
- **Temperatura inversa automática ($1/\sqrt{d}$):** Al dividir por $\sqrt{d}$, se recupera la varianza unitaria de las puntuaciones para cualquier anchura $d$ de la cabeza.

<!--en:a8c64602-->
::: {.slide title="Ejemplo resuelto: cálculo a mano del producto escalar escalado"}

<!--en:525a8730-->
[Cálculo paso a paso]{.kicker}

<!--en:219d3499-->
- **Planteamiento ($d = 4$, factor de escala $1/\sqrt{4} = 1/2$):** Las consultas $\mathbf{q}_1 = (2,2,0,0)$ y $\mathbf{q}_2 = (0,0,2,0)$ atienden a las claves $\mathbf{k}_1 = (1,1,0,0)$, $\mathbf{k}_2 = (0,0,1,1)$ y $\mathbf{k}_3 = (0,0,1,-1)$.

<!--en:085448f3-->
- **Incluso las claves ortogonales reciben peso:** Las claves $\mathbf{k}_2, \mathbf{k}_3$ tienen producto escalar $0$ con $\mathbf{q}_1$. Aun así, como $e^0 = 1$, cada una recibe el $10.7\%$ del peso.

<!--en:d7a137ef-->
- **Efecto del factor de escala:** Si se omite el factor $1/2$, el peso que $\mathbf{q}_1$ asigna a $\mathbf{k}_1$ aumenta de $0.787$ a $0.965$.

<!--en:20344e8d-->
::: {.slide title="Saturación y matriz jacobiana de la función softmax"}

<!--en:1edfba85-->
[Dinámica del gradiente]{.kicker}

<!--en:8dd8a272-->
- **Matriz jacobiana simétrica de la función softmax:**
  $$\frac{\partial \boldsymbol{\alpha}}{\partial \mathbf{a}} = \mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$$

<!--en:2ec8c15e-->
- **Matriz jacobiana nula en los vértices one-hot:** Cuando $\boldsymbol{\alpha} \to \mathbf{e}_{i^*}$, todos los elementos tienden a cero, tanto en la diagonal ($\alpha_i(1 - \alpha_i) \to 0$) como fuera de ella ($-\alpha_i \alpha_j \to 0$).

<!--en:bd314f0b-->
- **Consecuencia para el entrenamiento:** En una fila saturada, los gradientes $\partial \mathcal{L} / \partial \mathbf{a}$ respecto a las puntuaciones se desvanecen durante la retropropagación. Las claves no seleccionadas dejan de recibir actualizaciones a través de esa fila.

<!--en:06d3586d-->
::: {.slide title="Medición de la caída de la entropía según la anchura de la cabeza de atención"}

<!--en:63718f6d-->
[Comprobación empírica]{.kicker}

<!--en:06c69923-->
- **Diseño del experimento:** Se generan $2{,}048$ consultas, cada una de las cuales atiende a $m = 64$ claves, para cada anchura $d \in \{4, \ldots, 512\}$. Las coordenadas de las consultas y las claves siguen una distribución normal estándar.

<!--en:0fcbacf4-->
- **Invariancia con el factor de escala:** Con el factor $1/\sqrt{d}$, la entropía de los pesos se mantiene cerca de $\log 64 - \frac{1}{2} \approx 3.66$ nats para todas las anchuras. Es la entropía de un reparto uniforme entre $\approx 39$ claves.

<!--en:fd6ad26a-->
- **Caída de la entropía sin el factor de escala:** Sin el factor $1/\sqrt{d}$, la entropía cae a $\approx 0.2$ nats al llegar a $d = 512$. El vector de pesos ya es casi one-hot antes de la primera actualización por gradiente.

<!--en:5f2ccfe6-->
::: {.slide title="Peso máximo y norma de la matriz jacobiana en función de la dimensión d"}

<!--en:2a7ab2ed-->
[Diagnóstico cuantitativo]{.kicker}

<!--en:7e57ca84-->
Al comparar la media del peso máximo $\max_i \alpha_i$ y la media de la norma de Frobenius $\|\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top\|_F$, se observa cómo el factor $1/\sqrt{d}$ estabiliza los gradientes.

<!--en:1a0f193b-->
Sin el factor de escala, ¿por qué aumenta la norma de la matriz jacobiana al pasar de $d = 4$ ($\approx 0.26$) a $d = 16$ ($\approx 0.29$) antes de disminuir? La norma $\|\mathbf{J}\|_F$ alcanza su máximo cuando el peso se reparte por igual entre $k = 2$ claves ($\|\mathbf{J}\|_F = 1/2$). Ese reparto puede darse durante la transición de los pesos uniformes ($m = 64$) a los pesos casi one-hot ($k = 1$).

<!--en:393e1afa-->
::: {.slide title="Por qué los modelos de secuencias necesitan máscaras de atención booleanas"}

<!--en:f9fefd89-->
[Enmascaramiento de atención]{.kicker}

<!--en:1c74b1e4-->
La multiplicación de matrices densas en la GPU evalúa a la vez los $n \times m$ pares consulta-clave. Para imponer las restricciones estructurales, se enmascaran los pares prohibidos antes de la normalización softmax.

<!--en:fd603f17-->
- **1. Máscaras de relleno (lotes de secuencias de distinta longitud):** Cuando se rellenan secuencias de longitudes $2, 3, 4$ con tokens `<blank>` para reunirlas en un tensor de forma `(batch, 4)`, ninguna consulta debe leer una clave `<blank>`.

<!--en:cd085010-->
- Con una máscara de forma `(batch, 1, keys)`, el broadcasting aplica el mismo prefijo de claves válidas a todas las consultas de una secuencia.

<!--en:f26f02fa-->
- **2. Máscaras causales (decodificación autorregresiva):** Al predecir el token en la posición $t + 1$ a partir de las posiciones $\le t$, la consulta $i$ puede atender a la clave $j$ solo si $j \le i$.

<!--en:1386f54c-->
- Una matriz booleana triangular inferior de forma `(queries, keys)` excluye los $n(n-1)/2$ pares situados por encima de la diagonal, cuyas claves ocupan posiciones futuras.

<!--en:9d84bd89-->
::: {.slide title="Riesgos al elegir el valor de relleno para la función softmax enmascarada"}

<!--en:15f6abbb-->
[Riesgos del cálculo en punto flotante]{.kicker}

<!--en:8aa8c519-->
- **Constante `-1e6` fijada en el código:** Provoca un desbordamiento en `float16`, cuya magnitud finita máxima es $65{,}504$.

<!--en:c273622f-->
- **Literal `-inf`:** En cualquier fila totalmente enmascarada (`all False`), el máximo es $-\infty$. Al restarlo, se obtiene $-\infty - (-\infty) = \mathrm{NaN}$. En la operación GEMM de la capa siguiente, el resultado puede propagarse a otros tokens si se combinan posiciones.

<!--en:8cc88e4e-->
- **`finfo(dtype).min` y puesta a cero:** Si la diferencia respecto al máximo de la fila es suficiente, las exponenciales de las puntuaciones excluidas sufren subdesbordamiento y se redondean a `0.0` en `float16`, `bfloat16` y `float32`. La operación `where(mask.any(-1))` pone a cero las filas sin claves válidas.

<!--en:62edf891-->
::: {.slide title="Implementación segura de la función softmax enmascarada y de las máscaras de relleno"}

<!--en:ce0f4436-->
[Implementación]{.kicker}

<!--en:adab0fa1-->
`masked_softmax` asigna `finfo(X.dtype).min` a los elementos excluidos y pone explícitamente a cero toda la fila de pesos de cualquier consulta sin claves válidas:

<!--en:cb017247-->
::: {.slide title="Composición de máscaras mediante álgebra booleana (Y lógico)"}

<!--en:89b6052d-->
[Composición de máscaras]{.kicker}

<!--en:650106e1-->
- **Regla de conjunción:** Cuando se aplican varias restricciones a la vez, la consulta $i$ puede atender a la clave $j$ si y solo si *todas* las restricciones permiten el par $(i, j)$:
  $$\texttt{mask} = \texttt{padding\_mask} \;\mathbin{\&}\; \texttt{causal\_mask}$$

<!--en:d060c208-->
- **Intersección con broadcasting:** Al combinar una máscara de relleno de forma `(batch, 1, n)` y una máscara causal de forma `(n, n)` mediante `&`, se obtiene por broadcasting una máscara de forma `(batch, n, n)`.

<!--en:aebfc18b-->
![Las máscaras de relleno y las máscaras causales se combinan mediante un Y lógico con broadcasting.](../img/mdl-attention-mask-algebra.svg){.nostretch width=100%}

<!--en:029f94bf-->
::: {.slide title="Visualización de una máscara que combina relleno y causalidad"}

<!--en:3450d0fe-->
[Mapas de calor de las máscaras]{.kicker}

<!--en:c9078cc3-->
- **Máscara de relleno `&` máscara causal:** Si todas las puntuaciones son cero, la salida de la fila $i$ es la media de los valores de $\min(i+1, \ell_{\textrm{valid}})$ claves. En la segunda secuencia, ninguna fila abarca más allá de las primeras $3$ claves.

<!--en:b8c656b8-->
::: {.slide title="Visualización de una máscara para documentos empaquetados"}

<!--en:3450d0fe-2-->
[Mapas de calor de las máscaras]{.kicker}

<!--en:6c7e3f1b-->
- **Empaquetamiento de documentos:** Al concatenar documentos cortos en una sola fila (`doc = [0,0,0, 1,1, 2]`) y calcular `(doc[:, None] == doc[None, :]) & causal_mask(6)`, se obtiene una máscara causal diagonal por bloques que impide toda fuga de información entre documentos.

<!--en:a2a0418b-->
::: {.slide title="Atención por lotes con dos multiplicaciones de matrices"}

<!--en:a276c29b-->
[Formulación matricial]{.kicker}

<!--en:497641d8-->
- Al apilar $n$ consultas en $\mathbf{Q} \in \mathbb{R}^{n \times d}$, $m$ claves en $\mathbf{K} \in \mathbb{R}^{m \times d}$ y $m$ valores en $\mathbf{V} \in \mathbb{R}^{m \times d_v}$, se resuelven las $n$ búsquedas con dos operaciones GEMM:
  $$\textrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{n \times d_v}$$

<!--en:7cbf99a2-->
- **Una cabeza de GPT-2 Small ($n=m=1{,}024, d=d_v=64$):** La matriz de puntuaciones contiene $1{,}024^2 = 1{,}048{,}576$ números de punto flotante ($4\text{ MiB}$ en `float32`). Los dos productos requieren $4n^2 d \approx 0.27\text{ GFLOPs}$.

<!--en:045d84f0-->
![Formas de los tensores en la atención de producto escalar escalado por lotes.](../img/mdl-attention-shapes.svg){.nostretch width=100%}

<!--en:1b29bfcf-->
::: {.slide title="El módulo DotProductAttention"}

<!--en:f18ec381-->
[Implementación del módulo]{.kicker}

<!--en:b6700a0e-->
`DotProductAttention` opera sobre los dos últimos ejes y conserva los ejes de lote y de cabezas que los precedan:

<!--en:724d1b22-->
::: {.slide title="Verificación en código del cálculo a mano"}

<!--en:a7f9a231-->
[Comprobación básica]{.kicker}

<!--en:9f5cbd64-->
Al pasar las dos consultas de $4\text{D}$ y las tres claves de $4\text{D}$ del ejemplo resuelto a `DotProductAttention`, se obtienen exactamente los pesos y las salidas del cálculo a mano:

<!--en:0713de01-->
Antes del entrenamiento a gran escala, comprobar siempre los módulos propios de atención y enmascaramiento con entradas pequeñas cuyas salidas de la función softmax se conozcan mediante una expresión en forma cerrada.

<!--en:f38af194-->
::: {.slide title="Alcance y límites de la comparación basada solo en el contenido"}

<!--en:3e2f79c9-->
[Búsqueda basada solo en el contenido]{.kicker}

<!--en:4ddfd593-->
- Asignar a cada letra distinta de `"attention"` y `"translation"` un embedding aleatorio $\mathbf{e} \in \mathbb{R}^{32}$ (puntuación entre letras iguales: $\approx \sqrt{32} \approx 5.7$. Entre letras distintas: $\approx 0 \pm 1$):

<!--en:edecf18a-->
- **Coincidencias únicas (`i`, `o`):** Cada consulta concentra casi el $100\%$ de su peso en la única clave que coincide con ella.

<!--en:6ca907e1-->
- **Coincidencias repetidas (`a`, `t`, `n`):** El peso se reparte *por igual* entre todas las apariciones de la letra, ya que el contenido por sí solo no distingue las posiciones.

<!--en:21bc5566-->
- **Consulta sin coincidencia (`e`):** Los pesos deben sumar $1$, por lo que la masa de probabilidad se reparte entre claves con puntuaciones aleatorias. Esto ayuda a explicar los **sumideros de atención** en los LLM.

<!--en:0c81e89e-->
::: {.slide title="Aprendizaje de alineaciones entre secuencias mediante entrenamiento de extremo a extremo"}

<!--en:70791179-->
[Alineación aprendida]{.kicker}

<!--en:830e82e7-->
¿Puede el descenso de gradiente aprender a reordenar palabras con supervisión solo en la salida? En `ToyAligner`, la posición de salida $j$ debe copiar el token de la posición de origen $\pi(j)$. La permutación $\pi = (0, 1, 2, 4, 3, 5, 6, 7)$ intercambia las posiciones $3$ y $4$:

<!--en:309f8fff-->
- **Arquitectura del modelo:** Cada posición de salida $j$ tiene una consulta entrenable $\mathbf{q}_j \in \mathbb{R}^{16}$.

<!--en:4e94faa9-->
- **Claves que codifican la posición:** En cada posición de origen $i$ se concatenan el vector one-hot del token ($16\text{D}$) y el de la posición ($8\text{D}$). Luego se multiplica el vector resultante por $\mathbf{W}_k \in \mathbb{R}^{24 \times 16}$.

<!--en:8d3af678-->
- **Valores:** Son los vectores one-hot de los tokens de origen, por lo que la salida de la atención da directamente la distribución predicha sobre los tokens.

<!--en:4dc63da9-->
::: {.slide title="Aprendizaje de alineaciones entre secuencias mediante entrenamiento de extremo a extremo (cont.)"}

<!--en:70791179-2-->
[Alineación aprendida]{.kicker}

<!--en:19c8173f-->
`ToyAligner` construye las claves que codifican la posición y usa `DotProductAttention` para recuperar los valores one-hot:

<!--en:4c9df242-->
::: {.slide title="Aparición de la matriz de permutación en ToyAligner"}

<!--en:cba18bb6-->
[Resultados del entrenamiento]{.kicker}

<!--en:4317ee1a-->
- Tras $100$ pasos de Adam para minimizar la log-verosimilitud negativa en secuencias aleatorias, las tres ejecuciones de entrenamiento alcanzan una exactitud del $100\%$ en el conjunto de prueba y asignan, en promedio, más del $99\%$ del peso a $\pi(j)$:

<!--en:7ed93b49-->
- Incluso cuando se repiten los tokens de origen, la proyección aprendida de las claves concentra el peso de cada consulta en $\pi(j)$. El intercambio de las posiciones $3$ y $4$ (contadas desde $0$) se aprecia fuera de la diagonal.

<!--en:ee26445c-->
::: {.slide title="Repaso de conceptos: cambio de escala, enmascaramiento e invariancias"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:5cdb4b26-->
Comprobar lo aprendido sobre la puntuación por producto escalar escalado y el enmascaramiento booleano:

<!--en:8d24e785-->
1. **Razón entre pesos con y sin factor de escala:** En una cabeza de anchura $d = 64$, los productos escalares de dos claves con la misma consulta difieren en una desviación estándar ($\Delta = \sqrt{64} = 8$). ¿Cuál es la razón entre sus pesos de atención sin el factor $1/\sqrt{d}$? ¿Y al aplicar $1/\sqrt{d}$ antes de la función softmax?

<!--en:fa4d3979-->
2. **Invariancia respecto al sesgo de las claves:** Una capa afín genera las claves según $\mathbf{k}_i = \mathbf{W}_k \mathbf{y}_i + \mathbf{b}_k$. ¿Por qué es nulo el gradiente de la pérdida respecto al vector de sesgo $\mathbf{b}_k$ ($\nabla_{\mathbf{b}_k} \mathcal{L} = \mathbf{0}$) en la atención por producto escalar?

<!--en:d823655e-->
3. **Riesgo al combinar ventana y relleno:** La secuencia 2 tiene longitud válida $3$ en un tensor de longitud $6$ con relleno. Se aplica `padding_mask & sliding_window(w=2)`. ¿Qué ocurre con la fila de la máscara que corresponde a la consulta en la posición $i = 5$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:d8029ce2-->
1. **Sin factor de escala:** $e^8 \approx 2{,}981 : 1$. **Con el factor $1/\sqrt{64} = 1/8$:** La diferencia es $\Delta' = 1$, por lo que la razón es $e^1 \approx 2.72 : 1$.

<!--en:74402cec-->
2. En el desarrollo $\mathbf{q}^\top(\mathbf{W}_k\mathbf{y}_i + \mathbf{b}_k) = \mathbf{q}^\top\mathbf{W}_k\mathbf{y}_i + \mathbf{q}^\top\mathbf{b}_k$, el término $\mathbf{q}^\top\mathbf{b}_k$ es independiente del índice $i$ de la clave. Por la invariancia ante desplazamientos de la función softmax, ese término se cancela para todas las claves.

<!--en:2aa6f810-->
3. **La fila $i = 5$ queda completamente vacía (`all False`).** La ventana permite las claves $\{4, 5\}$ y la máscara de relleno permite las claves $\{0, 1, 2\}$. La intersección es $\emptyset$. Por eso `masked_softmax` debe poner a cero los pesos de las filas vacías.

<!--en:deddbddb-->
::: {.slide title="Resumen: cálculo de puntuaciones y enmascaramiento en la atención"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0f5d90b3-->
- **Producto escalar escalado ($\mathbf{q}^\top\mathbf{k} / \sqrt{d}$):** Evalúa los $n \times m$ pares con una sola operación GEMM ($2nmd$ operaciones de punto flotante). En las condiciones de inicialización descritas, mantiene $\textrm{Var}(a) = 1$ y evita que la matriz jacobiana de la función softmax $\mathrm{diag}(\boldsymbol{\alpha}) - \boldsymbol{\alpha}\boldsymbol{\alpha}^\top$ tienda a cero por el mero aumento de la anchura.

<!--en:a9850760-->
- **Puntuación aditiva:** Admite $d_q \neq d_k$ mediante $\mathbf{w}_v^\top \tanh(\mathbf{W}_q\mathbf{q} + \mathbf{W}_k\mathbf{k})$ y requiere $O(nmr)$ de memoria.

<!--en:e82be382-->
- **Composición segura de máscaras:** Combinar la máscara de relleno y la máscara causal con el operador booleano `&` y sustituir las puntuaciones de los pares excluidos por el valor de relleno antes de aplicar la función softmax.
