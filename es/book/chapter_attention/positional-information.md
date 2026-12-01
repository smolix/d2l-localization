<!--en:eaf2b34b-->
# Información posicional

<!--en:81c8f7a4-->
Las oraciones *«perro muerde hombre»* y *«hombre muerde perro»* contienen las mismas tres palabras. Si las pasamos por la capa de autoatención sin máscara de la :numref:`sec_multihead-attention`, obtenemos exactamente los mismos vectores de salida en el orden que resulta de permutar las palabras. Esto ocurre porque los pesos de atención dependen solo del contenido de los tokens. Para distinguir el orden de las palabras, debemos incorporar información posicional a la representación o a la regla de puntuación.

<!--en:9437f17f-->
Los esquemas posicionales se agrupan en tres familias principales. La primera suma un vector de posición $\mathbf{p}_i$ al embedding de cada token. La segunda rota las consultas y las claves según ángulos que dependen de la posición (*embeddings posicionales rotatorios*, RoPE). La tercera resta una penalización por distancia a las puntuaciones de atención (*ALiBi*). Las tres distinguen posiciones dentro de la longitud del contexto de entrenamiento. Al extrapolar a secuencias más largas, se comportan de maneras muy distintas. Primero formalizamos la equivarianza a permutaciones de la autoatención. Luego construimos cinco esquemas posicionales y los comparamos en un modelo de lenguaje por bytes con dos capas que solo usan atención (`TinyCharLM`). Lo entrenamos con secuencias de $128$ bytes y lo evaluamos con secuencias de hasta $512$ bytes.

<!--en:d55116c7-->
## Equivarianza a permutaciones

<!--en:bbac62b1-->
Sea $\mathbf{X} \in \mathbb{R}^{n \times d}$ una matriz que contiene $n$ vectores de tokens. Sea $f(\mathbf{X}) = \mathrm{softmax}(\mathbf{S})\,\mathbf{X}\mathbf{W}_v$, con $\mathbf{S} = \mathbf{X}\mathbf{W}_q(\mathbf{X}\mathbf{W}_k)^\top/\sqrt{d_h}$, la función de autoatención sin máscara (véase la :numref:`sec_multihead-attention`) con el dropout desactivado. Reordenar los $n$ tokens equivale a multiplicar $\mathbf{X}$ por la izquierda por una matriz de permutación de $n \times n$ que denotamos por $\boldsymbol{\Pi}$.

<!--en:588907e2-->
**Proposición (equivarianza a permutaciones).** Para toda matriz de permutación $\boldsymbol{\Pi}$, se cumple $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi}
f(\mathbf{X})$.

<!--en:1e186a78-->
**Demostración.** Como las proyecciones lineales actúan por filas, se cumple $(\boldsymbol{\Pi}\mathbf{X})\mathbf{W} = \boldsymbol{\Pi}(\mathbf{X}\mathbf{W})$ para las matrices $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$. La matriz de puntuaciones pasa a ser $\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top$. La función softmax aplicada por filas conmuta con las permutaciones de filas y columnas, por lo que $\mathrm{softmax}(\boldsymbol{\Pi} \mathbf{S} \boldsymbol{\Pi}^\top) =
\boldsymbol{\Pi}\, \mathrm{softmax}(\mathbf{S})\, \boldsymbol{\Pi}^\top$. Al multiplicar por los valores permutados $\boldsymbol{\Pi}\mathbf{X}\mathbf{W}_v$ y usar la identidad $\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$, obtenemos $\boldsymbol{\Pi} f(\mathbf{X})$. La equivarianza se conserva al concatenar las salidas de las cabezas de atención y aplicar $\mathbf{W}_o$ por filas. $\blacksquare$

<!--en:a448c398-->
Comprobamos numéricamente la equivarianza a permutaciones en una capa `MultiHeadAttention` de cuatro cabezas:

<!--en:7794bbee-->
Al apilar capas equivariantes o MLP que se aplican a cada token por separado, se conserva la equivarianza. Sin embargo, una *máscara causal* rompe la simetría de permutación porque desde la posición $i$ se atiende a $i+1$ posiciones, incluida la actual. Más adelante veremos cómo *NoPE* aprovecha esta asimetría.

<!--en:8ed36138-->
## Embeddings de posición absoluta

<!--en:8953f510-->
El Transformer original :cite:`Vaswani.Shazeer.Parmar.ea.2017` rompe la simetría de permutación en la entrada al sumar un vector de posición $\mathbf{p}_i
\in \mathbb{R}^d$ (la fila $i$ de $\mathbf{P}$) a cada embedding de token $\mathbf{x}_i$. Así, al barajar los tokens, $\mathbf{X} + \mathbf{P}$ se transforma en $\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq
\boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$.

<!--en:f0d50527-->
### Posiciones aprendidas

<!--en:7382974a-->
Modelos como BERT :cite:`Devlin.Chang.Lee.ea.2018` y GPT-2 :cite:`Radford.Wu.Child.ea.2019` usan $\mathbf{P} \in \mathbb{R}^{L_{\max}
\times d}$ como tabla de embeddings entrenable, con una fila de parámetros por posición hasta una longitud máxima fija $L_{\max}$. Las filas que quedan fuera de la longitud del contexto de entrenamiento nunca reciben gradientes. Por eso, una tabla aprendida no puede extrapolar a posiciones que no aparecieron en el entrenamiento.

<!--en:b383b8bf-->
### Codificaciones sinusoidales

<!--en:66cb9e89-->
Para definir vectores de posición para secuencias de cualquier longitud sin parámetros aprendidos, :citet:`Vaswani.Shazeer.Parmar.ea.2017` llenan la fila $i$ de $\mathbf{P}$ con senos y cosenos de $d/2$ frecuencias en progresión geométrica $\omega_m =
10000^{-2m/d}$:

<!--en:aa50e297-->
A medida que $\omega_m$ disminuye desde $1$ radián por token ($m = 0$) y se aproxima a $10^{-4}$ ($m = d/2 - 1$), los pares de columnas funcionan como un análogo continuo de un contador binario. Las columnas de índice bajo oscilan rápidamente y distinguen posiciones vecinas, mientras que las de índice alto varían lentamente a lo largo de regiones amplias.

<!--en:bcda5c59-->
Al representar la matriz de codificación completa de $60 \times 32$ (`P`) como un mapa de calor (en inglés, heatmap), vemos que los pares de alta frecuencia oscilan rápidamente a la izquierda y los de baja frecuencia varían lentamente a la derecha. El ritmo cambia como en los dígitos de un contador binario:

<!--en:69b3a8eb-->
### Codificaciones sinusoidales como rotaciones

<!--en:d9fb6f03-->
Por las identidades trigonométricas de la suma de ángulos, desplazar la posición $i$ en $\delta$ equivale a aplicar una rotación de $2 \times 2$ a cada par de coordenadas de una misma frecuencia. La rotación solo depende de $\delta$ y se aplica a cada par $(2m, 2m+1)$:

<!--en:ff9ec4d9-->
Sin embargo, como $\mathbf{p}_i$ se *suma* a $\mathbf{x}_i$, la puntuación de atención bilineal con $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top /
\sqrt{d_h}$ se desarrolla en cuatro términos:

<!--en:cff8dc2e-->
Los dos términos cruzados vinculan el contenido con la posición *absoluta* y varían cuando $i$ y $j$ se desplazan por igual. Incluso para que el término $\mathbf{p}_i^\top \mathbf{A}\,
\mathbf{p}_j$ dependa solo de $j - i$, es necesario que $\mathbf{A}$ sea diagonal por bloques y que cada bloque de $2 \times 2$ represente una rotación multiplicada por un escalar (ejercicio :exref:`ex_positional-information-additive-codes`).

<!--en:31aead68-->
## Embeddings posicionales rotatorios

<!--en:c5810dcc-->
Los *embeddings posicionales rotatorios* (RoPE) :cite:`Su.Lu.Pan.ea.2021` aplican las transformaciones posicionales a las consultas y las claves *mediante multiplicación*. Así, cada puntuación depende de las posiciones solo a través del desplazamiento relativo $j - i$:

<!--en:5fdb4a90-->
Exigir que $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ con $\mathbf{R}_0$ de rango completo tiene tres consecuencias. (1) Se cumple $\mathbf{R}_0 = \mathbf{I}$, pues $\mathbf{R}_0^\top
\mathbf{R}_0 = \mathbf{R}_0$. (2) Se cumple $\mathbf{R}_i^\top \mathbf{R}_i =
\mathbf{I}$, por lo que cada matriz $\mathbf{R}_i$ es ortogonal y conserva la norma. (3) Se cumple $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, de donde se deduce que $\mathbf{R}_i =
\mathbf{R}_1^i$. Podemos incorporar un cambio a una base ortonormal adecuada a las proyecciones $\mathbf{W}_q, \mathbf{W}_k$. En esa base, una matriz ortogonal $\mathbf{R}_1$ se descompone en bloques unidimensionales de signo y rotaciones planas de $2 \times 2$. RoPE utiliza solo rotaciones planas. Agrupa las $d_h$ coordenadas de cada consulta y de cada clave en $d_h/2$ pares. El par $m$ en la posición $i$ gira un ángulo de $i\omega_m$, con $\omega_m = 10000^{-2m/d_h}$ (véase la :numref:`fig_rope-rotation`):

<!--en:5c2cf492-->
Los valores se conservan sin rotar, de modo que la salida de la capa es invariante ante un desplazamiento de todas las posiciones por igual. RoPE es la codificación posicional estándar en los modelos de lenguaje modernos de pesos abiertos.

<!--en:71e13ed8-->
![Los embeddings posicionales rotatorios giran cada par de coordenadas de la consulta y de la clave un ángulo proporcional a la posición. Al desplazar ambas posiciones por igual (aquí, 3 posiciones), los dos vectores giran el mismo ángulo. Así se conservan el ángulo entre ellos ($2\theta + \varphi$ en ambos paneles) y la puntuación de atención. Aquí $\theta = \omega_m$ es el ángulo de giro del par $m$ por cada posición que se avanza y $\varphi$ es el ángulo entre la consulta y la clave antes de la rotación.](../img/mdl-attention-rope-rotation.svg)

<!--en:ebe96f42-->
Si desplazamos todas las posiciones en una misma cantidad arbitraria, las puntuaciones de RoPE se mantienen idénticas salvo por el redondeo en float32. Con la codificación sinusoidal aditiva, las puntuaciones cambian en $O(1)$ por los términos cruzados entre contenido y posición de la :eqref:`eq_pos-four-terms`:

<!--en:8af2b07b-->
## Penalizaciones por distancia y ausencia de codificación

<!--en:34a5e94e-->
Otros dos esquemas conservan intactos los vectores de los tokens, de las consultas y de las claves:

<!--en:20be502d-->
* **ALiBi** (*Attention with Linear Biases*, :cite:`Press.Smith.Lewis.2022`) resta una penalización lineal por distancia directamente a las puntuaciones de atención causal de la cabeza $h \in \{1, \ldots, H\}$:

  $$
  \mathrm{score}_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}.
  $$
  :eqlabel:`eq_alibi-def`

  Las pendientes $m_h$ siguen una progresión geométrica (p. ej., $1/4, 1/16, 1/64, 1/256$ para $H = 4$). Así, cada cabeza favorece las claves recientes con un alcance distinto, sin necesidad de fijar el tamaño de una tabla.

<!--en:e425cbf7-->
* **NoPE** (*No Positional Encoding*, :cite:`Kazemnejad.Padhi.Ramamurthy.ea.2023`) no añade ninguna señal posicional. La simetría de permutación se rompe únicamente por la máscara causal, que deja visibles $i + 1$ claves en la posición $i$.

<!--en:9d2f8ab2-->
## Extrapolación más allá de la longitud de entrenamiento

<!--en:8fa07ec4-->
Para comparar el rendimiento de estos cinco esquemas dentro de la distribución y al extrapolar a contextos más largos, entrenamos los modelos con secuencias de longitud $L = 128$ bytes y evaluamos la perplejidad con longitudes de $128$, $256$ y $512$ bytes.

<!--en:10838bd3-->
### El modelo de lenguaje TinyCharLM

<!--en:a32739ea-->
`TinyCharLM` representa los 256 valores posibles de un byte mediante embeddings de dimensión $d = 128$. A continuación, aplica dos bloques de autoatención causal, cada uno con $H = 4$ cabezas de anchura $d_h = 32$. Los bloques carecen de MLP y de capas de normalización, de modo que la información posicional se incorpora exclusivamente a través de `pos`. Por último, el modelo reutiliza los pesos de los embeddings en la proyección de salida para obtener un logit por cada valor de byte :cite:`Press.Wolf.2017`.

<!--en:bc8f79b0-->
En `embed`, multiplicamos la tabla sinusoidal por $1/\sqrt{d}$ para que sus elementos tengan una escala comparable a la de los embeddings de los tokens, inicializados según $\mathcal{N}(0, 0.02^2)$. Este cambio de escala deja intactos los pesos compartidos con los que se calculan los logits de salida:

<!--en:ad338f01-->
En `attend`, RoPE rota las consultas y las claves, mientras que ALiBi suma el sesgo por distancia $-m_h(i - j)$ a las puntuaciones antes de aplicar la función softmax:

<!--en:060eb7bf-->
### El experimento

<!--en:336100b8-->
Entrenamos cada esquema con tres semillas distintas. En cada ejecución damos $3{,}000$ pasos con AdamW y usamos ventanas de 128 bytes de `d2l.WikiText103` (véase la :numref:`subsec_tinylm`).

<!--en:9d0ab10b-->
Evaluamos la perplejidad en los mismos bytes de validación, que reagrupamos en ventanas de longitud $n \in \{128, 256, 512\}$. Como referencia usamos un modelo de bigramas de bytes que se obtiene en forma cerrada.

<!--en:f4880414-->
Para interpretar estas cifras, calculamos la perplejidad exacta del modelo de bigramas de bytes en las mismas ventanas de validación. Para ello, contamos las transiciones entre bytes en el corpus de entrenamiento y aplicamos el suavizado de Laplace a los recuentos:

<!--en:cd2e6a1f-->
Con la longitud de entrenamiento ($n = 128$), RoPE alcanza la perplejidad más baja ($7.3$). Le siguen los embeddings posicionales aprendidos ($9.6$), la codificación sinusoidal (de $9.7$ a $9.8$) y ALiBi (de $9.9$ a $10.0$). Los cuatro esquemas obtienen una perplejidad menor que la del modelo de referencia de bigramas de bytes ($11.6$). En este pequeño modelo de dos bloques, NoPE se mantiene al nivel de los bigramas.

<!--en:4bcb9820-->
Con $n = 512$, la perplejidad aumenta mucho en los tres esquemas cuyas representaciones toman valores fuera del intervalo de entrenamiento. Los embeddings posicionales aprendidos recurren a filas que no se entrenaron (de la $128$ a la $511$), las columnas de variación lenta de la codificación sinusoidal toman valores nuevos y los pares de baja frecuencia de RoPE giran hasta ángulos que no aparecieron durante el entrenamiento. La perplejidad de ALiBi se mantiene en $9.9$. Para entender por qué, medimos la fracción del peso de atención que cada una de las cuatro cabezas de ALiBi asigna a las claves a distancia $\ge 128$. Después comparamos la perplejidad con la que se obtiene al enmascarar todas las claves a distancia $\ge 128$:

<!--en:9876812d-->
Lo comprobamos directamente con `WindowedALiBi`, que copia los pesos entrenados de ALiBi y excluye mediante una máscara todas las claves a distancia $\ge 128$ (`window=train_len`) al evaluar secuencias de longitud $T = 512$:

<!--en:7a33f43c-->
Al excluir todas las claves a distancia $\ge 128$, la perplejidad de ALiBi se mantiene. Las cabezas con mayor pendiente ya ignoran las claves lejanas. Las de menor pendiente calculan una media sobre un intervalo amplio que da más peso a los bytes recientes. Incluir los bytes situados a 128 posiciones de distancia o más no reduce la perplejidad. Una curva de extrapolación plana indica que el esquema sigue funcionando en presencia de claves lejanas. Para determinar si el modelo aprovecha esa información, hay que medir el efecto de excluirla.

<!--en:a0e5a8a0-->
### Ampliación del contexto de un modelo entrenado

<!--en:3430fec0-->
¿Por qué falla RoPE más allá de la longitud de entrenamiento $L = 128$ y cómo podemos corregirlo? Para una cabeza de anchura $d_h = 32$, los $16$ pares de coordenadas tienen períodos $2\pi / \omega_m = 2\pi \cdot 10000^{m/16}$. Los primeros $6$ pares, los *rápidos*, tienen períodos $\le 112 < 128$ y ya completan vueltas enteras dentro de la ventana de entrenamiento. Los $10$ pares restantes, los *lentos*, tienen períodos de $199$ a $35{,}000$ y, con $n = 512$, giran hasta regiones angulares que no recorrieron durante el entrenamiento.

<!--en:16186e4c-->
La *interpolación posicional* :cite:`Chen.Wong.Chen.ea.2023` multiplica todos los ángulos por $128 / 512 = 1/4$ para llevar las posiciones del nuevo contexto al intervalo de entrenamiento $[0, 128)$. Sin embargo, cambiar la escala de los pares rápidos sin un ajuste fino (en inglés, fine-tuning) destruye las diferencias de fase locales que permiten distinguir bytes vecinos. Si dejamos intactos los pares rápidos y cambiamos la escala *solo* de los lentos, eliminamos la mayor parte del aumento de perplejidad al extrapolar, sin costo de entrenamiento. Esta idea de conservar la resolución local y reducir el giro de los pares lentos también guía *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` y el *cambio de escala basado en el NTK* (que aumenta la base según $b \mapsto b\, s^{d_h/(d_h - 2)}$):

<!--en:ec44e8a7-->
Al cambiar la escala solo de los pares lentos, la perplejidad para secuencias de longitud 512 baja de unos $27$ a unos $9$ sin actualizar un solo peso. Un breve ajuste fino con la longitud objetivo elimina la diferencia restante (ejercicio :exref:`ex_positional-information-position-interpolation`).

<!--en:30ac03ff-->
## Resumen

<!--en:767d02ff-->
La autoatención sin máscara es equivariante a permutaciones. Para toda permutación de tokens se cumple $f(\boldsymbol{\Pi} \mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$, donde $\boldsymbol{\Pi}$ representa la permutación. Los embeddings posicionales aditivos (aprendidos o sinusoidales) rompen esta simetría en la entrada, pero introducen términos cruzados entre contenido y posición que dependen de los índices absolutos. Su rendimiento empeora al superar la longitud de entrenamiento. Exigir que las puntuaciones de atención dependan solo del desplazamiento relativo $j - i$ obliga a aplicar rotaciones planas ortogonales a las consultas y las claves (*RoPE*). Por su parte, *ALiBi* suma el término $-m_h(i - j)$ a las puntuaciones de cada cabeza para aplicar una penalización lineal por distancia. En secuencias más largas que las de entrenamiento, el deterioro de RoPE se debe específicamente a los pares de coordenadas de baja frecuencia cuyas longitudes de onda superan la longitud de entrenamiento. Al interpolar solo esos pares lentos y dejar intactos los de alta frecuencia, se recupera el rendimiento en contextos largos.

<!--en:2294243a-->
## Ejercicios

<!--en:f3b22fbe-->
1. **Posiciones distintas, códigos distintos.** Sea $\mathbf{p}_i$ la fila $i$ de la tabla sinusoidal definida en la :eqref:`eq_sinusoidal-def`, de anchura $d$ y frecuencias $\omega_m = 1/10000^{2m/d}$.
    1. Demuestre que
       $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m),$$
       deduzca de esta igualdad una expresión para $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|^2$ y concluya que ambas cantidades dependen solo del desplazamiento $\delta$.
    1. Concluya que $\mathbf{p}_i = \mathbf{p}_{i'}$ solo si $(i - i')\,\omega_m$ es múltiplo de $2\pi$ para todo $m$. Deduzca que dos posiciones enteras distintas nunca tienen filas idénticas, cualquiera que sea el valor de `max_len`.
    1. El par más rápido tiene período $2\pi$, por lo que casi se repite en los desplazamientos enteros cercanos a múltiplos de $2\pi$. Halle el desplazamiento entero positivo $\delta < 512$ para el que su ángulo más se acerca a un múltiplo de $2\pi$ e indique el ángulo residual. Para $d = 32$, compare $\|\mathbf{p}_i - \mathbf{p}_{i+\delta}\|$ en ese desplazamiento con su valor en $\delta = 1$. Indique qué pares permiten distinguir las dos posiciones en las que el par más rápido casi se repite y relacione la respuesta con la analogía del contador binario de la :numref:`subsec_pos-sinusoidal`.
   :exlabel:`ex_positional-information-distinct-positions-distinct-codes`

<!--en:0de0f84e-->
1. **Códigos aditivos en la puntuación.** Con la codificación aditiva de la :numref:`subsec_pos-sinusoidal`, una cabeza de la primera capa calcula la puntuación de las entradas en las posiciones $i$ y $j$ mediante los cuatro términos de la :eqref:`eq_pos-four-terms`, con $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$.
    1. Sea $\mathbf{J}$ la rotación del plano de ángulo $\pi/2$. Use la :eqref:`eq_sinusoidal-rotation` para demostrar que el término posición-posición $\mathbf{p}_i^\top \mathbf{A}\, \mathbf{p}_j$ depende solo de $j - i$ cuando $\mathbf{A}$ es diagonal por bloques de $2 \times 2$ de la forma $a_m \mathbf{I} + b_m \mathbf{J}$, uno por cada par de coordenadas de una misma frecuencia. El ejercicio :exref:`ex_positional-information-distinct-positions-distinct-codes` trata el caso $\mathbf{A} = \mathbf{I}$. Demuestre luego que un solo elemento no nulo de $\mathbf{A}$ basta para destruir esta propiedad si acopla dos pares de coordenadas con frecuencias distintas.
    1. Determine en qué condiciones el término cruzado entre contenido y posición $\mathbf{x}_i^\top \mathbf{A}\, \mathbf{p}_j$ permanece constante ante cualquier desplazamiento de $j$. Use la respuesta para explicar el cambio de puntuación de la codificación aditiva en la prueba de desplazamiento de la :numref:`subsec_pos-rope`. Explique también por qué en RoPE no aparece ningún término cruzado entre contenido y posición.
   :exlabel:`ex_positional-information-additive-codes`

<!--en:b50c4679-->
1. [code] **Dónde falla la extrapolación.** Para calcular las perplejidades de la :numref:`subsec_pos-experiment` con un contexto de longitud 512, se promedia la pérdida sobre todas las posiciones de cada secuencia.
    1. Compruebe numéricamente que, en cada uno de los cinco modelos, los logits de las posiciones de 0 a 127 de una secuencia de longitud 512 coinciden, salvo por los errores de redondeo de la aritmética de punto flotante, con los que se calculan solo a partir de los primeros 128 tokens de la secuencia. ¿Qué dos propiedades de `TinyCharLM` garantizan esta coincidencia en todos los esquemas?
    1. Calcule la pérdida de validación en cada posición de las secuencias de longitud 512 para los cinco modelos. Promédiela en ventanas de 16 posiciones y represente la media en función de la posición. Para cada esquema, ¿en qué posición se aparta la curva del nivel que mantiene antes de la posición 128? ¿La pérdida aumenta de golpe en la posición 128 o crece gradualmente?
    1. Restrinja cada consulta de `models['rope']` a las 128 claves más recientes, incluida la de la propia posición. Para ello, añada una restricción de banda a la máscara causal en una subclase que redefina `attend`. Copie los pesos entrenados en una instancia de la subclase y repita la medición. Compare la curva con ventana después de la posición 128 con la curva sin ventana antes de esa posición. ¿Explican los desplazamientos mayores que 127 el deterioro de RoPE con un contexto de longitud 512?
   :exlabel:`ex_positional-information-where-extrapolation-fails`

<!--en:dcdade14-->
1. **Sesgos que conservan la simetría.** ● Suponga que se suma una matriz fija $\mathbf{B} \in \mathbb{R}^{n \times n}$ a la matriz de puntuaciones $\mathbf{S}$ de la demostración antes de aplicar la función softmax. La capa de autoatención (:numref:`sec_multihead-attention`) calcula entonces $\mathrm{softmax}(\mathbf{S} + \mathbf{B})\, \mathbf{X}\mathbf{W}_v$.
    1. Demuestre que la proposición sigue siendo válida para toda matriz de permutación $\boldsymbol{\Pi}$ que satisfaga $\boldsymbol{\Pi}^\top \mathbf{B}
       \boldsymbol{\Pi} = \mathbf{B}$.
    1. Halle todas las matrices $\mathbf{B}$ que satisfacen esta condición para toda permutación y describa cómo modifica cada una los pesos de atención.
    1. Sin la máscara causal, el sesgo de ALiBi de la :eqref:`eq_alibi-def` se extiende de forma simétrica a $B_{ij} = -m_h\,|i - j|$. Determine las permutaciones que conservan esta matriz e indique qué implica el resultado para una capa sin máscara que recibe este sesgo como única señal posicional. Explique por qué la versión causal de ALiBi de la :eqref:`eq_alibi-def` carece de esta simetría.

<!--en:2d2411b9-->
1. **Preferencia por un desplazamiento en RoPE.** ● Divida una consulta $\mathbf{q}$ y una clave $\mathbf{k}$ en los $d_h/2$ pares de coordenadas que forman los vectores bidimensionales $\mathbf{q}^{(m)},
   \mathbf{k}^{(m)} \in \mathbb{R}^2$ sobre los que actúa la :eqref:`eq_rope-def`. Sea $\delta = j - i$ el desplazamiento de la posición $j$ de la clave respecto a la posición $i$ de la consulta.
    1. Demuestre que la puntuación de RoPE de la :eqref:`eq_rope-goal` es igual a
       $$\sum_{m=0}^{d_h/2-1} \|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\| \cos(\delta\,\omega_m - \psi_m),$$
       donde $\psi_m$ es el ángulo orientado de $\mathbf{k}^{(m)}$ a $\mathbf{q}^{(m)}$ (el ángulo $\varphi$ de la :numref:`fig_rope-rotation` con el signo opuesto).
    1. Elija los ángulos $\psi_m$ de modo que la contribución de cada par sea máxima en el desplazamiento $\delta = -1$, que corresponde al token anterior. Suponga que todos los productos $\|\mathbf{q}^{(m)}\|\, \|\mathbf{k}^{(m)}\|$ valen $c$. Demuestre que la puntuación como función de $\delta$ se obtiene al multiplicar por $c$ una copia desplazada de la función dada por el producto escalar $\mathbf{p}_i^\top
       \mathbf{p}_{i+\delta}$ del ejercicio :exref:`ex_positional-information-distinct-positions-distinct-codes` para una tabla sinusoidal de anchura $d_h$.
    1. Tome $d_h = 32$ y considere la consulta de la posición 127, que atiende a los desplazamientos $\delta = -127, \ldots, 0$. Use estas puntuaciones como logits de atención e incorpore el factor $1/\sqrt{d_h}$ en $c$. Halle el valor de $c$ para el cual la función softmax asigna la mitad del peso al desplazamiento $-1$ e identifique los desplazamientos que más compiten con él. ¿Qué pares determinan la diferencia entre la puntuación en $-1$ y las puntuaciones en los desplazamientos vecinos?
   :exlabel:`ex_positional-information-offset-preference-rope`

<!--en:317a171f-->
1. [extended] **Interpolación posicional.** ● La última celda de la :numref:`subsec_pos-context-extension` cambia la escala de los ángulos de los modelos RoPE ya entrenados sin entrenamiento adicional. El ejercicio explica ese resultado. También incorpora el cambio de base propio del cambio de escala basado en el NTK y completa el procedimiento con un ajuste fino.
    1. Demuestre que, si un par completa una vuelta con los desplazamientos de entrenamiento de 0 a 127, todo ángulo producido por un desplazamiento mayor dista como máximo $\omega_m/2$, módulo $2\pi$, de alguno de los ángulos observados durante el entrenamiento. Calcule la diferencia del ejercicio :exref:`ex_positional-information-offset-preference-rope` entre la puntuación en el desplazamiento $-1$ y las puntuaciones en los desplazamientos vecinos para $d_h = 32$. Calcúlela antes del cambio de escala, después de aplicar el factor $128/512$ a todos los pares y después de aplicarlo solo a los pares cuyo período supera las 128 posiciones. Relacione el resultado con las perplejidades que muestra la celda para una longitud de contexto de 128.
    1. Demuestre que la base $b' = b\, s^{d_h/(d_h-2)}$ mantiene intacta $\omega_0$ y divide $\omega_{d_h/2-1}$ por $s$. Asigne a `rope_base` de `models['rope']` el valor de esta base para $s = 4$. Evalúe el modelo sin entrenamiento adicional con longitudes de contexto de 128, 256 y 512. Compare los resultados con los que se obtienen con los dos cambios de escala de la celda.
    1. Aplique un ajuste fino durante unos cientos de pasos con una longitud de contexto de 512 y con los datos de `d2l.WikiText103(batch_size=16, num_steps=512)`. Pruebe cada uno de los dos cambios de escala de la celda y parta en cada caso de una copia del modelo `models['rope']` ya entrenado. Vuelva a evaluar los modelos con longitudes de contexto de 128, 256 y 512. Compare los resultados con los del modelo sin cambio de escala y los del modelo ALiBi del experimento de la :numref:`subsec_pos-experiment` para esas mismas longitudes.
   :exlabel:`ex_positional-information-position-interpolation`

<!--en:b1c6e1ed-->
[Discusiones](https://d2l.discourse.group/t/36771)

<!--en:5b235496-->
Información posicional: codificaciones sinusoidales, embeddings aprendidos, RoPE y ALiBi<br>**equivarianza a permutaciones · embeddings de posición absoluta · embeddings posicionales rotatorios (RoPE) · ALiBi y NoPE · extrapolación a secuencias más largas**

<!--en:7169724b-->
::: {.slide title="Por qué la autoatención por sí sola no distingue el orden de las palabras"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:04bc160b-->
- **Insensibilidad al orden:** Las oraciones *«perro muerde hombre»* y *«hombre muerde perro»* contienen las mismas tres palabras. Al aplicarles autoatención sin máscara, se obtienen exactamente los mismos vectores de salida en posiciones permutadas.

<!--en:7ffa190c-->
- **El reto de extrapolar a secuencias más largas:** Modelos como GPT-2 small aprenden una tabla de consulta de tamaño fijo con $1{,}024$ vectores de posición. El token que ocupa la posición $1{,}025$ carece de representación posicional aprendida.

<!--en:75d51c34-->
- **Objetivo:** Incorporar información posicional que conserve la distancia relativa y permita generalizar más allá de la longitud del contexto de entrenamiento.

<!--en:5339050d-->
::: {.slide title="Teorema: equivarianza a permutaciones de la autoatención sin máscara"}

<!--en:2eb43f08-->
[Simetría de permutación]{.kicker}

<!--en:8d858e88-->
- **Equivarianza a permutaciones:** Para cualquier matriz de permutación de $n \times n$ denotada por $\boldsymbol{\Pi}$ ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}$), se cumple
  $$f(\boldsymbol{\Pi}\mathbf{X}) = \boldsymbol{\Pi} f(\mathbf{X})$$

<!--en:4d6468e6-->
- **Mecanismo en cuatro pasos:** Las proyecciones por filas conmutan con $\boldsymbol{\Pi}$. Las puntuaciones se transforman en $\boldsymbol{\Pi}\mathbf{S}\boldsymbol{\Pi}^\top$. Al aplicar la función softmax por filas, los pesos siguen la misma permutación y se obtiene $\boldsymbol{\Pi}\mathbf{A}\boldsymbol{\Pi}^\top$. Al multiplicar por $\boldsymbol{\Pi}\mathbf{V}$, los factores centrales se cancelan porque $\boldsymbol{\Pi}^\top\boldsymbol{\Pi} = \mathbf{I}$.

<!--en:06011a8a-->
- **Equivarianza a cualquier profundidad:** Apilar cualquier número de capas de atención sin máscara y de capas MLP conserva la equivarianza a permutaciones.

<!--en:916900c4-->
::: {.slide title="Comprobación de la equivarianza a permutaciones con código"}

<!--en:7484a6ca-->
[Comprobación empírica]{.kicker}

<!--en:5b455e43-->
Se procesan $8$ vectores aleatorios de tokens con una capa de $4$ cabezas (`MultiHeadAttention`) antes y después de una permutación aleatoria. Al comparar las salidas en el mismo orden, coinciden salvo por el redondeo en `float32`:

<!--en:0a33d6a6-->
Una **máscara causal** rompe la simetría de permutación incluso sin vectores de posición (**NoPE**), porque la consulta en la posición $i$ calcula una media ponderada de los valores de $i + 1$ posiciones, incluida la propia.

<!--en:be01a357-->
::: {.slide title="Embeddings de posición absoluta: tablas aprendidas"}

<!--en:542058a6-->
[Codificaciones absolutas]{.kicker}

<!--en:5b60b768-->
- **Ruptura de la simetría en la entrada:** Sumar un vector de posición $\mathbf{p}_i \in \mathbb{R}^d$ (la fila $i$ de $\mathbf{P}$) a cada vector de token $\mathbf{x}_i$ rompe la equivarianza:
  $$\boldsymbol{\Pi}\mathbf{X} + \mathbf{P} \neq \boldsymbol{\Pi}(\mathbf{X} + \mathbf{P})$$

<!--en:832853f3-->
- **Tablas de posiciones aprendidas (BERT, GPT-2):** Estos modelos tratan $\mathbf{P} \in \mathbb{R}^{L_{\max} \times d}$ como una matriz de parámetros libres.

<!--en:d32a8900-->
- **Fallo de extrapolación por gradiente nulo:** Si el modelo se entrena con secuencias de longitud $L = 128$, las filas $128, \ldots, L_{\max}-1$ reciben un gradiente nulo y siguen siendo ruido aleatorio.

<!--en:7107bb2b-->
::: {.slide title="Codificaciones posicionales sinusoidales a distintas frecuencias"}

<!--en:385c3c56-->
[Códigos absolutos deterministas]{.kicker}

<!--en:07d2de36-->
- Vaswani et al. (2017) construyen la fila $i$ de $\mathbf{P} \in \mathbb{R}^{n \times d}$ con senos y cosenos de $d/2$ frecuencias en progresión geométrica $\omega_m = 10000^{-2m/d}$:
  $$p_{i, 2m} = \sin(i\,\omega_m)$$
  $$p_{i, 2m+1} = \cos(i\,\omega_m)$$

<!--en:a76addc7-->
- **Longitudes de onda en progresión geométrica:** Los períodos $2\pi / \omega_m$ crecen desde $2\pi \approx 6.28$ tokens ($m = 0$) y se acercan a $2\pi \times 10^4$ tokens (unos $35{,}000$ tokens en $m = d/2 - 1$ para $d = 32$).

<!--en:a9bd3a1d-->
::: {.slide title="Las sinusoides como contador binario continuo"}

<!--en:50843f62-->
[Geometría multiescala]{.kicker}

<!--en:5d4fefb7-->
- **Contador binario continuo:** En un contador binario, el bit menos significativo cambia en cada paso, el siguiente cada $2$ pasos y el siguiente cada $4$. Los pares de columnas sinusoidales siguen un patrón análogo, pero varían de forma continua sobre la circunferencia unitaria.

<!--en:ca38b7ce-->
- **Producto interno que solo depende del desplazamiento:** El producto escalar de dos filas de la tabla sinusoidal depende solo de su desplazamiento relativo $\delta$:
  $$\mathbf{p}_i^\top \mathbf{p}_{i+\delta} = \sum_{m=0}^{d/2-1} \cos(\delta\,\omega_m)$$

<!--en:5769ecc9-->
::: {.slide title="Desplazamientos de posición como rotaciones planas de 2×2"}

<!--en:1c761583-->
[Identidad trigonométrica del desplazamiento]{.kicker}

<!--en:0920a24c-->
- **Operador lineal de desplazamiento:** Por las identidades trigonométricas de suma de ángulos, el desplazamiento $i \mapsto i + \delta$ equivale a aplicar una matriz de rotación de $2 \times 2$ que depende *solo* de $\delta$:
  $$\begin{bmatrix} \cos(\delta \omega_m) & \sin(\delta \omega_m) \\ -\sin(\delta \omega_m) & \cos(\delta \omega_m) \end{bmatrix} \begin{bmatrix} \sin(i \omega_m) \\ \cos(i \omega_m) \end{bmatrix} = \begin{bmatrix} p_{i+\delta, 2m} \\ p_{i+\delta, 2m+1} \end{bmatrix}$$

<!--en:0a82d622-->
- **Desplazamientos relativos en $\mathbf{P}$:** Para cada par $m$ de coordenadas de una misma frecuencia, el código en $i + \delta$ se obtiene al aplicar una rotación fija al código en $i$.

<!--en:b6e30302-->
::: {.slide title="Cómo la suma de vectores de posición altera la puntuación"}

<!--en:80cb6803-->
[Desarrollo en cuatro términos]{.kicker}

<!--en:e5f0f791-->
- **Al desarrollar $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$** con $\mathbf{A} = \mathbf{W}_q \mathbf{W}_k^\top / \sqrt{d_h}$ se obtienen cuatro términos bilineales.

<!--en:4883efba-->
- **Acoplamiento con la posición absoluta:** Los términos cruzados $\mathbf{x}_i^\top \mathbf{A}\,\mathbf{p}_j$ y $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{x}_j$ vinculan directamente el contenido de los tokens con los vectores de posición *absoluta*. Estos términos varían al desplazar $i$ y $j$ en la misma medida.

<!--en:5edffb21-->
- **Mezcla de frecuencias:** Incluso $\mathbf{p}_i^\top \mathbf{A}\,\mathbf{p}_j$ pierde la invariancia ante desplazamientos cuando $\mathbf{A}$ mezcla pares de distintas frecuencias.

<!--en:3d021a65-->
::: {.slide title="Deducción de RoPE a partir de la invariancia ante desplazamientos"}

<!--en:973e861d-->
[Embeddings posicionales rotatorios (RoPE)]{.kicker}

<!--en:07b02b83-->
En vez de sumar $\mathbf{p}_i$ a $\mathbf{x}_i$, los **embeddings posicionales rotatorios** (Su et al., 2021) transforman las consultas y las claves *por multiplicación* con las matrices $\mathbf{R}_i$. Así, cada producto interno depende de las posiciones solo a través de $j - i$:

<!--en:766f7427-->
- **1. Identidad en el origen ($i = j = 0$):** Se cumple $\mathbf{R}_0^\top \mathbf{R}_0 = \mathbf{R}_0$. La condición de rango completo implica $\mathbf{R}_0 = \mathbf{I}$.

<!--en:73702c1b-->
- **2. Ortogonalidad ($i = j$):** Se cumple $\mathbf{R}_i^\top \mathbf{R}_i = \mathbf{R}_0 = \mathbf{I}$. Por tanto, cada matriz $\mathbf{R}_i$ es ortogonal y conserva las normas de las consultas y las claves.

<!--en:220abbf2-->
- **3. Homomorfismo de grupos:** Se cumplen $\mathbf{R}_{-i} = \mathbf{R}_i^\top$ y $\mathbf{R}_{i+j} = \mathbf{R}_i \mathbf{R}_j$, de donde se deduce $\mathbf{R}_i = \mathbf{R}_1^i$. Todas las matrices son potencias de un mismo generador ortogonal $\mathbf{R}_1$, que en RoPE se descompone en rotaciones planas de $2 \times 2$.

<!--en:adbef69c-->
::: {.slide title="RoPE: matriz diagonal por bloques de rotaciones planas de 2×2"}

<!--en:1f4fdb09-->
[Geometría de RoPE]{.kicker}

<!--en:03977158-->
- Dividir cada uno de los vectores $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_h}$ en $d_h/2$ pares de coordenadas $(2m, 2m+1)$ y girar el par $m$ en la posición $i$ un ángulo de $i\,\omega_m$, con $\omega_m = 10000^{-2m/d_h}$:
  $$R(i\omega_m) = \begin{bmatrix} \cos(i\omega_m) & -\sin(i\omega_m) \\ \sin(i\omega_m) & \cos(i\omega_m) \end{bmatrix}$$

<!--en:cdc192dd-->
- **Invariancia ante desplazamientos:** Al desplazar ambas posiciones en $+3$, los vectores $\mathbf{q}$ y $\mathbf{k}$ giran exactamente el mismo ángulo $3\omega_m$. Se conservan el ángulo entre ellos y su producto escalar.

<!--en:efdf3e51-->
- **Valores sin rotación:** Solo se rotan las consultas y las claves, por lo que los vectores de valor son invariantes ante desplazamientos.

<!--en:7456c787-->
![RoPE gira cada par de coordenadas en 2D un ángulo proporcional a la posición y conserva los ángulos relativos al desplazar ambas posiciones por igual.](../img/mdl-attention-rope-rotation.svg){.nostretch width=100%}

<!--en:fce52cc3-->
::: {.slide title="Implementación de RoPE y comprobación de la invariancia ante desplazamientos"}

<!--en:8e3495db-->
[Código y comprobación]{.kicker}

<!--en:a2f437e0-->
- `rope` separa las coordenadas de índice par (`0::2`) de las de índice impar (`1::2`), aplica la rotación de $2 \times 2$ con senos y cosenos calculados en `float32` y convertidos a `x.dtype`, y vuelve a intercalar las coordenadas de cada par.

<!--en:60825335-->
- Al desplazar las $32$ posiciones en $1$, $17$ o $480$ unidades, las puntuaciones de RoPE solo varían por el redondeo en `float32` (de $\sim 10^{-6}$ a $10^{-5}$). En la prueba con codificación sinusoidal aditiva, el cambio máximo es de $2.7$.

<!--en:12c12710-->
::: {.slide title="Penalizaciones por distancia (ALiBi) y uso exclusivo de la máscara (NoPE)"}

<!--en:a58c6a2f-->
[Esquemas alternativos]{.kicker}

<!--en:97ca71f3-->
- **ALiBi (Press et al., 2022):** Resta a las puntuaciones de atención causal de la cabeza $h$ una penalización lineal por distancia antes de aplicar la función softmax:
  $$\mathrm{score}_{ij}^{(h)} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_h}} - m_h\,(i - j), \quad m_h = 2^{-8h/H}$$

<!--en:f7b00ff2-->
- **Pendientes de distinto alcance:** Las cabezas con pendiente pronunciada ($m_1 = 1/4$) se centran en las claves cercanas, mientras que las de pendiente suave ($m_4 = 1/256$) combinan información de un intervalo más amplio.

<!--en:6642e74d-->
- **NoPE (Kazemnejad et al., 2023):** Rompe la simetría solo con la máscara causal, que deja visibles $i + 1$ claves en la posición $i$.

<!--en:d2cd6ea1-->
::: {.slide title="Cinco esquemas posicionales en TinyCharLM"}

<!--en:d1dbc8f7-->
[Arquitectura experimental]{.kicker}

<!--en:02e9aeb1-->
- **Modelo de evaluación (`TinyCharLM`):** Modelo de lenguaje por bytes con dos bloques que solo usan atención ($d = 128, H = 4, d_h = 32$, cabezal de salida con pesos compartidos con los embeddings). Se entrena en WikiText-103 con una longitud de contexto de $n = 128$.

<!--en:206e2518-->
- **Esquemas de entrada (`learned`, `sinusoidal`):** Suman los vectores de posición una sola vez en `embed(X)`.

<!--en:4bb9935a-->
- **Esquemas de la capa de atención (`rope`, `alibi`, `none`):** Dejan intactos los embeddings. El tratamiento posicional se decide en `attend` en cada bloque.

<!--en:f19504de-->
::: {.slide title="Implementación de embed, alibi y attend"}

<!--en:0b473ed6-->
[Implementación de TinyCharLM]{.kicker}

<!--en:285cd9c6-->
RoPE rota `q` y `k` en cada bloque. ALiBi suma el sesgo `-m_h * (i - j)` a las puntuaciones:

<!--en:aebe575f-->
::: {.slide title="Entrenamiento a longitud 128 y evaluación a 128, 256 y 512"}

<!--en:4934aaaa-->
[Benchmark de extrapolación]{.kicker}

<!--en:4e1116ab-->
Con cada una de las $3$ semillas, se entrena cada esquema durante $3{,}000$ pasos de AdamW con una longitud de contexto de $n = 128$. Después se mide la perplejidad por byte sobre los mismos bytes de validación de WikiText-103, reagrupados en ventanas de longitud $n \in \{128, 256, 512\}$:

<!--en:d504b150-->
::: {.slide title="Perplejidad a la longitud de entrenamiento y a longitudes mayores"}

<!--en:de1bc839-->
[Por qué falla la extrapolación]{.kicker}

<!--en:f8f859e3-->
En los esquemas evaluados, el enmascaramiento causal y el cálculo de la señal posicional hacen que los logits en las posiciones $0 \ldots 127$ sean idénticos con independencia de la longitud total de la ventana. Por tanto, todo aumento de la perplejidad con $n \in \{256, 512\}$ se debe a las posiciones $\ge 128$:

<!--en:0f2a51f8-->
- **RoPE logra la menor perplejidad a la longitud de entrenamiento ($7.3$ con $n = 128$) y empeora al extrapolar a $512$ ($\approx 27$):** Las rotaciones que dependen solo del desplazamiento relativo aportan el sesgo inductivo más fuerte dentro de la ventana de entrenamiento. Con desplazamientos $> 127$, los pares de baja frecuencia giran hasta sectores angulares que no se observaron durante el entrenamiento.

<!--en:041727e7-->
- **Embeddings aprendidos ($9.6 \to 20$-$25$) y codificación sinusoidal ($\approx 9.7 \to \approx 15.5$):** En la tabla de embeddings aprendidos se consultan las filas $128 \ldots 511$, que conservan sus valores aleatorios iniciales. Las columnas sinusoidales de baja frecuencia toman combinaciones de valores nuevas que entran en conflicto con los términos cruzados entre contenido y posición.

<!--en:b7f585cf-->
- **NoPE se queda en la perplejidad del modelo de referencia de bigramas de bytes ($11.6$):** Sin un código posicional explícito, un modelo de dos bloques que solo usa atención basa sus predicciones casi por completo en el byte actual del flujo residual.

<!--en:7b6c3b50-->
::: {.slide title="Error de interpretación: ¿una perplejidad constante indica que se aprovecha el contexto lejano?"}

<!--en:866a7db4-->
[Evaluación de ALiBi más allá de la ventana de entrenamiento]{.kicker}

<!--en:6ba9a296-->
La perplejidad de ALiBi se mantiene constante en $\approx 9.9$ desde $n = 128$ hasta $n = 512$. ¿Extrae ALiBi información útil de los bytes situados $\ge 128$ posiciones atrás o los ignora?

<!--en:2fe4c0bc-->
**Nota de diagnóstico:** Al excluir con una máscara todas las claves a distancia $\ge 128$ (`WindowedALiBi`), la perplejidad de ALiBi con longitud de contexto $512$ se mantiene en $9.9$. Las cabezas de mayor pendiente ($1, 2$) asignan un peso de $0.000$ a las claves situadas a $128$ posiciones o más. Las de menor pendiente ($3, 4$) promedian sobre un intervalo amplio y dan más peso a las posiciones recientes. Una curva de extrapolación plana indica que el esquema *sigue funcionando* en presencia de claves lejanas. Por sí sola, no demuestra que *recupere información* de ellas.

<!--en:b42514ca-->
::: {.slide title="Por qué falla RoPE: pares rápidos y lentos"}

<!--en:ef8b95ed-->
[Descomposición en frecuencias]{.kicker}

<!--en:92dc3930-->
- **6 pares rápidos ($m = 0 \ldots 5$, períodos $\le 112 < 128$):** Completan vueltas de $2\pi$ radianes en la ventana de entrenamiento de $128$ bytes. Para cada par, el ángulo correspondiente al desplazamiento $400$ ya se había alcanzado aproximadamente, módulo $2\pi$.

<!--en:e41f760c-->
- **10 pares lentos ($m = 6 \ldots 15$, períodos de $199$ a $35{,}000 > 128$):** Con $n = 512$, giran hasta regiones angulares que no se observaron durante el entrenamiento. Esto distorsiona los productos escalares entre consultas y claves (QK).

<!--en:cdda6d8a-->
- **Cambio de escala selectivo de los pares lentos:** Mantener los pares rápidos a escala $1.0$ para conservar las fases locales de los bytes y aplicar el factor $128/512 = 0.25$ solo a los pares lentos.

<!--en:821a05f7-->
::: {.slide title="Ampliación del contexto sin reentrenar: cambio de escala de los pares lentos"}

<!--en:880d147a-->
[Interpolación selectiva]{.kicker}

<!--en:4e52af0e-->
Si se conservan los $6$ pares rápidos (`scale = 1.0`) y se multiplican *solo* los ángulos de los $10$ pares lentos por $128/512 = 0.25$, la perplejidad con un contexto de longitud $512$ baja de $\approx 27$ a $\approx 9$ **sin actualizar un solo peso del modelo**:

<!--en:d280c1fc-->
Aplicar el mismo factor a todos los pares (`all pairs`) sin ajuste fino impide distinguir bien los bytes vecinos en todas las longitudes del contexto (perplejidad de $\sim 40\text{--}41$, peor que la de un modelo de bigramas). Si se cambia la escala solo de los pares lentos, se comprimen sus ángulos, incluidos los que quedan fuera de distribución, y se conservan las fases locales.

<!--en:62ac33bb-->
::: {.slide title="Métodos en producción: YaRN y cambio de escala basado en el NTK"}

<!--en:5ab26556-->
[Ingeniería de LLM de contexto largo]{.kicker}

<!--en:6fc3f2cc-->
Los modelos de lenguaje modernos de pesos abiertos amplían el contexto de RoPE de $4\text{K}$ u $8\text{K}$ a $128\text{K}+$ mediante dos técnicas estrechamente relacionadas de cambio de escala de las frecuencias:

<!--en:5704506c-->
- **Cambio de escala de la base basado en el NTK:** Sustituye la base de RoPE $b = 10000$ por $b' = b \cdot s^{d_h / (d_h - 2)}$ para un factor de ampliación del contexto $s = L_{\textrm{new}} / L_{\textrm{train}}$.
  - El par $m = 0$ mantiene la frecuencia $\omega_0 = (b')^0 = 1$ radián por token y conserva así la resolución local.
  - La frecuencia del par más lento, $m = (d_h - 2)/2$, se divide por $(b'/b)^{(d_h-2)/d_h} = s$. Así, un contexto $s$ veces más largo cabe en el arco angular recorrido durante el entrenamiento.

<!--en:6d49bda8-->
- **YaRN (Yet another RoPE extensioN, Peng et al., 2024):** Conserva las frecuencias altas ($\text{scale} = 1$), interpola linealmente las bajas ($\text{scale} = 1/s$) y combina ambos tratamientos en las frecuencias intermedias mediante una rampa suave. También aplica un factor de escala a la temperatura de softmax. Por último, se aplica un breve ajuste fino.

<!--en:2c379d9a-->
::: {.slide title="Repaso de conceptos: simetría, RoPE y extrapolación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:fbc3c5d2-->
Comprobar lo aprendido sobre las codificaciones posicionales y la ampliación del contexto:

<!--en:b47fd322-->
1. **Ángulo relativo en RoPE:** El par $m = 0$ gira a razón de $\omega_0 = 1\text{ rad/token}$. Si los vectores del par $0$ de una consulta y una clave son idénticos antes de la rotación, ¿qué ángulo separa los vectores del par $0$ después de la rotación cuando la consulta está en $i = 3$ y la clave en $j = 5$? ¿Y si $i = 1{,}003$ y $j = 1{,}005$?

<!--en:0dc7c8f7-->
2. **Términos cruzados de la codificación aditiva:** En $(\mathbf{x}_i + \mathbf{p}_i)^\top \mathbf{A}\,(\mathbf{x}_j + \mathbf{p}_j)$, ¿qué términos cambian al desplazar ambos tokens $+17$ posiciones ($i \mapsto i+17$, $j \mapsto j+17$)?

<!--en:463de279-->
3. **Cálculo de la base con el NTK:** Para una cabeza de anchura $d_h = 64$, se amplía el contexto de $4\text{K}$ a $16\text{K}$ tokens ($s = 4$). Si se aplica el cambio de escala basado en el NTK a partir de la base $b = 10{,}000$, ¿cuál es la nueva base $b'$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:2f75b359-->
1. **$2\text{ radians}$ en ambos casos** ($(5 - 3)\omega_0 = (1005 - 1003)\omega_0 = 2$). Solo el desplazamiento relativo $j - i$ afecta al ángulo y al producto escalar.

<!--en:464c366f-->
2. **Los términos cruzados entre contenido y posición** $\mathbf{x}_i^\top\mathbf{A}\mathbf{p}_j$ y $\mathbf{p}_i^\top\mathbf{A}\mathbf{x}_j$ (y también $\mathbf{p}_i^\top\mathbf{A}\mathbf{p}_j$, salvo que $\mathbf{A}$ sea diagonal por bloques y cada bloque sea una rotación de $2 \times 2$ multiplicada por un escalar).

<!--en:88789151-->
3. **$b' = 10{,}000 \times 4^{64/62} \approx 41{,}826$**. Con esta base se conserva $\omega_0 = 1$ y se divide la frecuencia más baja $\omega_{31}$ por $4$.

<!--en:963d3627-->
::: {.slide title="Resumen: información posicional en la atención"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:037bce8a-->
| Esquema | Incorporación de la posición | ¿Invariante ante desplazamientos? | Perplejidad a la longitud de entrenamiento ($128$) | Perplejidad al extrapolar ($512$) | Principal ventaja y limitación |

<!--en:771888a7-->
| **NoPE** | Solo la máscara causal $j \le i$ | No corresponde | $\approx 11.7$ | $\approx 11.8$ | Sin costo adicional, pero con poca capacidad para distinguir posiciones en modelos de pocas capas |

<!--en:037bbfdf-->
| **Aprendido** | $\mathbf{x}_i + \mathbf{p}_i$ (tabla entrenable) | No | $9.6$ | $20$-$25$ | Sencillo y flexible dentro del intervalo de entrenamiento. Las filas con índice $\ge L_{\textrm{train}}$ reciben un gradiente nulo |

<!--en:aa6ceb2c-->
| **Sinusoidal** | $\mathbf{x}_i + \mathbf{p}_i/\sqrt{d}$ (senos fijos) | No (términos cruzados) | $\approx 9.7$ | $\approx 15.5$ | Contador sin parámetros. Los términos cruzados de la codificación aditiva varían con los desplazamientos |

<!--en:c5d3ea58-->
| **ALiBi** | $s_{ij} - m_h(i - j)$ | Sí | $\approx 10$ | **$9.9$** | Perplejidad estable al extrapolar gracias al sesgo a favor de las claves recientes. Menor peso para las claves distantes |

<!--en:e797bed4-->
| **RoPE** | $(\mathbf{R}_i\mathbf{q}_i)^\top(\mathbf{R}_j\mathbf{k}_j) = \mathbf{q}_i^\top\mathbf{R}_{j-i}\mathbf{k}_j$ | **Sí (exacta)** | **$7.3$** | $\approx 27 \to \mathbf{\approx 9}^*$ | Menor perplejidad a la longitud de entrenamiento. $*$El cambio de escala de los pares lentos reduce la perplejidad al extrapolar. YaRN también ajusta las frecuencias para ampliar el contexto |
