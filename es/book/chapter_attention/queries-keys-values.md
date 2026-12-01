<!--en:af0fe3df-->
# Consultas, claves y valores

<!--en:c52a8f04-->
Una red neuronal recurrente (véase la :numref:`sec_rnn`) comprime todo lo que ha leído en un vector de estado de tamaño fijo antes de saber qué detalles necesitará para una predicción posterior. Por ejemplo, si el estado oculto tiene dimensión 768 y el modelo lee 1024 tokens, debe resumir las 1024 posiciones en 768 números.

<!--en:c1071ac6-->
Una base de datos evita esta compresión prematura porque conserva los registros íntegros y decide qué recuperar solo cuando llega una consulta (en inglés, query). Sin embargo, la búsqueda exacta en una base de datos es discontinua. Dados los pares clave-valor (en inglés, key–value pairs) $\mathcal{D}=\{(2,10),(5,20)\}$, la consulta exacta $q=5$ devuelve $20$, mientras que $q=4$ no coincide con ninguna clave. Para entrenar con descenso de gradiente, sustituimos la búsqueda discreta por una búsqueda *suave* (en inglés, soft lookup). Esta asigna una puntuación a cada clave. Podemos usar, por ejemplo, el negativo del cuadrado de la distancia $a(q,k)=-(q-k)^2$. Con la función softmax convertimos las puntuaciones en pesos de una combinación convexa. Para $q=4$, las claves $2$ y $5$ reciben las puntuaciones $-4$ y $-1$, respectivamente. Así obtenemos los pesos $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ y $0.95$ y la suma ponderada $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$. La salida varía suavemente con la consulta. La búsqueda admite cualquier número de registros almacenados y evita el cuello de botella que supondría comprimirlos a un tamaño fijo antes de recibir la consulta.

<!--en:00de58de-->
Esta búsqueda diferenciable por pares clave-valor es el *mecanismo de atención* :cite:`Bahdanau.Cho.Bengio.2014`. Primero formulamos el pooling por atención para consultas, claves y valores vectoriales. Luego examinamos su antecedente clásico no paramétrico, la regresión por núcleos de Nadaraya-Watson (en inglés, Nadaraya–Watson kernel regression). En este método, un solo parámetro, el ancho de banda (en inglés, bandwidth), controla la concentración de los pesos en las claves más cercanas.

<!--en:347f47f9-->
## La atención como búsqueda diferenciable

<!--en:1a70b45a-->
Sea $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1),
\ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ una base de datos de $m$ pares clave-valor con claves $\mathbf{k}_i \in \mathbb{R}^{d}$ y valores $\mathbf{v}_i \in
\mathbb{R}^{d_v}$. Dada una consulta $\mathbf{q} \in \mathbb{R}^{d}$, el *pooling por atención* devuelve una suma ponderada de los valores:

<!--en:7cf1aaaf-->
donde $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$ y $\sum_{i=1}^m
\alpha(\mathbf{q},\mathbf{k}_i) = 1$. Por tanto, la salida es una combinación convexa de los valores. Según los pesos, el pooling por atención interpola entre la búsqueda exacta (un vector de pesos one-hot) y el average pooling (pesos uniformes $1/m$).

<!--en:85f808ce-->
Para convertir puntuaciones de compatibilidad reales arbitrarias $a(\mathbf{q},
\mathbf{k}_i)$ en pesos de una combinación convexa, aplicamos la función softmax (véase la :numref:`sec_softmax`):

<!--en:28d893ff-->
Como $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$, los pesos solo dependen de las diferencias entre puntuaciones $a_j - a_i$ y permanecen invariantes al sumar la misma constante a las puntuaciones de todas las claves. Tanto la función softmax como la combinación lineal son diferenciables respecto a $\mathbf{q}$, $\mathbf{k}_i$ y $\mathbf{v}_i$.

<!--en:4ba4e9fd-->
Como ejemplo concreto con vectores, tomemos $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q}

<!--en:884264f4-->
- \mathbf{k}\|^2$ con la consulta $\mathbf{q} = (1, 1)$, las claves $\mathbf{k}_1 = (1,
1)$, $\mathbf{k}_2 = (2, 1)$ y $\mathbf{k}_3 = (0, 0)$ y los valores $\mathbf{v}_1 = (1, 3)$, $\mathbf{v}_2 = (0, 0)$ y $\mathbf{v}_3 = (4, 1)$. Las puntuaciones son $0$, $-1$ y $-2$. Con la función softmax obtenemos los pesos $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$ y la salida

<!--en:b5e43445-->
La :numref:`fig_qkv` ilustra dos propiedades. En primer lugar, aunque $\mathbf{k}_1$ coincide exactamente con $\mathbf{q}$, solo recibe dos tercios del peso. Si multiplicamos las puntuaciones por un factor de $10$ (lo que da $0, -10, -20$), el $99.995\%$ del peso se concentra en $\mathbf{k}_1$. Al ampliar las diferencias entre puntuaciones, la función softmax concentra más peso en la clave con mayor puntuación. En segundo lugar, aunque $\mathbf{v}_2 = (0, 0)$ aporta cero a la suma, su peso de $0.24$ acerca la salida al origen porque reduce la contribución de los demás valores.

<!--en:94d3274c-->
![Búsqueda suave para la consulta $\mathbf{q} = (1, 1)$ en tres pares clave-valor, con claves $(1, 1)$, $(2, 1)$ y $(0, 0)$ y valores $(1, 3)$, $(0, 0)$ y $(4, 1)$. La función softmax convierte las puntuaciones $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ en pesos $\alpha_i$ que suman uno (izquierda). La salida $\mathbf{o} \approx (1.0, 2.1)$ es la suma ponderada de los valores y se sitúa dentro del triángulo cuyos vértices son esos valores (derecha).](../img/mdl-attention-soft-lookup.svg)

<!--en:34483fb8-->
La regla de atención de la :eqref:`eq_attention_pooling` se aplica sin cambios a cualquier número de registros $m$. Así, una sola capa puede procesar secuencias de longitud arbitraria sin comprimirlas en un estado de tamaño fijo. El costo se traslada al uso de memoria. Una capa recurrente de anchura 768 conserva 768 números. En cambio, al procesar 1024 tokens, una capa de GPT-2 small con 12 cabezas de atención ($d = 64$ por cabeza) almacena $2 \times 1{,}024 \times 64 = 131{,}072$ elementos de los vectores de clave y de valor por cabeza, unos $1.6 \times 10^6$ números entre las 12 cabezas.

<!--en:f957e553-->
## Pooling por atención con núcleos fijos

<!--en:265b8c11-->
Mucho antes del aprendizaje profundo, la *regresión por núcleos de Nadaraya-Watson* :cite:`Nadaraya.1964,Watson.1964` ya empleaba la :eqref:`eq_attention_pooling` para la regresión no paramétrica. Este método usa las entradas de entrenamiento como claves, las etiquetas de entrenamiento como valores y un núcleo de similitud fijo para asignar las puntuaciones.

<!--en:d880db0d-->
### Núcleos y estimador de Nadaraya-Watson

<!--en:bf1acd80-->
Dado un núcleo de similitud no negativo $K(\mathbf{q}, \mathbf{k})$, como el núcleo gaussiano con *ancho de banda* $\sigma > 0$,

<!--en:1797c97f-->
al normalizar los valores del núcleo sobre el conjunto de claves, obtenemos el *estimador de Nadaraya-Watson*:

<!--en:515d2a21-->
Para cualquier núcleo estrictamente positivo, la :eqref:`eq_nadaraya-watson` equivale a la atención softmax de la :eqref:`eq_softmax_attention` con puntuación $a(\mathbf{q}, \mathbf{k})
= \log K(\mathbf{q}, \mathbf{k})$. Para el núcleo gaussiano, $a(\mathbf{q},
\mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$. Cuando $2\sigma^2 = 1$, recuperamos el ejemplo inicial. Bajo condiciones de regularidad sobre la densidad y la función que se quiere estimar, si $m \to \infty$ y $\sigma \to 0$ a un ritmo adecuado, $f(\mathbf{q})$ converge a la esperanza condicional $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`.

<!--en:85398a97-->
### El ancho de banda

<!--en:db1f1f8b-->
Para ver cómo influye el ancho de banda $\sigma$ en el estimador, generamos $n = 40$ observaciones de entrenamiento con ruido a partir de $y = 2\sin(x) + x + \epsilon$, con $\epsilon
\sim \mathcal{N}(0, 1)$ y entradas en el intervalo $[0, 5)$. Evaluamos las predicciones en una cuadrícula densa.

<!--en:e296f2df-->
La implementación calcula la distancia entre cada consulta y cada clave, evalúa el núcleo gaussiano, normaliza la fila de cada consulta y multiplica la matriz resultante por `y_train`.

<!--en:a5e6c63a-->
Cuando $\sigma \to 0$, si hay un único punto de entrenamiento más cercano, todo el peso se concentra en él (interpolación por el vecino más cercano). Cuando $\sigma \to \infty$, todos los pesos tienden a $1/n$ y la predicción tiende a la media muestral global. A continuación representamos las predicciones para $\sigma \in \{0.1, 0.5,
2.0\}$.

<!--en:7b82baf1-->
Con un ancho de banda pequeño ($\sigma = 0.1$), el estimador se sobreajusta a las etiquetas individuales con ruido. Con un ancho de banda grande ($\sigma = 2.0$), el suavizado es excesivo y la curva se aproxima a una recta horizontal. Con el valor intermedio $\sigma = 0.5$, la estimación sigue de cerca la curva verdadera, salvo cerca de los extremos, donde todos los vecinos quedan del mismo lado. En la práctica, podemos elegir $\sigma$ mediante validación cruzada dejando uno fuera. Basta con poner a cero la diagonal de la matriz de pesos y volver a normalizar sus filas (ejercicio :exref:`ex_queries-keys-values-learned-metric`).

<!--en:14809aef-->
En general, $1/\sigma^2$ actúa como una temperatura inversa que multiplica las puntuaciones originales $-\tfrac{1}{2}(q - k)^2$ antes de aplicar la función softmax. Al aumentar la escala de las puntuaciones, se amplían las diferencias entre ellas y los pesos se aproximan a los de una búsqueda one-hot si hay un máximo único. Al reducir la escala, las diferencias disminuyen y los pesos tienden a ser uniformes. Retomaremos este escalado por temperatura al estudiar la atención por producto escalar en la :numref:`sec_attention-scoring-functions`.

<!--en:45db0849-->
## Los pesos de atención como herramienta de diagnóstico

<!--en:3e3b98d5-->
Cada fila de la matriz de atención $\mathbf{A}$ es una distribución de probabilidad sobre las claves. Por eso, al representar $\mathbf{A}$ en un mapa de calor (en inglés, heatmap) de los pesos de atención, vemos a qué claves atiende cada consulta.

<!--en:d3a79b80-->
Con $\sigma = 0.1$, el peso se concentra en una banda diagonal estrecha alrededor de las entradas de entrenamiento más cercanas a cada consulta. Con $\sigma = 2.0$, el peso se reparte por gran parte del conjunto de datos. Ningún peso supera aproximadamente el doble del valor uniforme $1/40 = 0.025$. Los pesos más altos, de unos $0.05$, corresponden a las consultas cercanas a los extremos del intervalo. Para esas consultas, las claves lejanas apenas reciben un peso de unos $0.002$.

<!--en:48cfc3c4-->
Al interpretar los mapas de calor de los pesos de atención en redes profundas, conviene tener presentes dos salvedades:

<!--en:12500eef-->
1. **Los pesos indican a qué presta atención una capa, pero no qué transmite:** Una clave puede recibir un peso de atención alto incluso si su vector de valor es nulo (como ocurre con $\mathbf{v}_2 = (0, 0)$ en el ejemplo con vectores) o pertenece al espacio nulo de las proyecciones posteriores. Para comprobar el papel causal de una cabeza se necesitan experimentos de intervención (:numref:`sec_what-attention-computes`).

<!--en:b73e3f57-->
2. **Los núcleos fijos imponen una métrica de similitud estática:** En la :eqref:`eq_nadaraya-watson`, todas las consultas usan la misma distancia euclidiana en el espacio de entrada. Sin embargo, en el modelado de secuencias la relevancia depende del contexto y de la tarea. Por ejemplo, para interpretar un verbo puede hacer falta identificar su sujeto sintáctico a varios tokens de distancia. Por eso, antes de calcular las puntuaciones, las capas de atención aplican proyecciones entrenables a las entradas para obtener las consultas, las claves y los valores.

<!--en:30ac03ff-->
## Resumen

<!--en:940d33e8-->
El pooling por atención calcula una combinación convexa de los vectores de valor, $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$. Los pesos que produce la función softmax, $\alpha(\mathbf{q}, \mathbf{k}_i)$, interpolan suavemente entre la búsqueda exacta en un diccionario y el average pooling con pesos uniformes. La atención accede directamente a todos los pares clave-valor almacenados. Con un estado recurrente de tamaño fijo, el acceso pasa por el estado. La regla de acceso de la atención es independiente del número de pares $m$. La memoria de trabajo crece linealmente con $m$. La regresión por núcleos de Nadaraya-Watson equivale al pooling por atención con un núcleo fijo de similitud euclidiana. El ancho de banda $\sigma$ determina la temperatura de softmax que regula el compromiso entre sesgo y varianza. Los mapas de calor de los pesos de atención muestran las alineaciones entre consultas y claves. Para aprender una medida de relevancia que dependa del contexto y de la tarea se necesitan proyecciones entrenables y funciones de puntuación aprendidas.

<!--en:2294243a-->
## Ejercicios

<!--en:269b9cdf-->
1. **Media de dos valores.** Suponga que las claves $\mathbf{k}_1, \ldots,
   \mathbf{k}_m$ son ortonormales y que la puntuación es $a(\mathbf{q},
   \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$, con los pesos de la :eqref:`eq_softmax_attention`.
    1. Para la consulta $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ con $c > 0$, calcule los $m$ pesos y demuestre que la salida tiende a $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$ cuando $c \to \infty$.
    1. ¿Qué valor mínimo debe tomar $c$ para que las dos claves seleccionadas reciban juntas al menos el 99 % del peso total cuando $m = 10$?
    1. Suponga ahora que las claves son ortogonales y que $\|\mathbf{k}_b\| =
       2\,\|\mathbf{k}_a\|$. Encuentre una consulta que vuelva a dar la media de $\mathbf{v}_a$ y $\mathbf{v}_b$. Indique qué devuelve en cambio la consulta $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ cuando $c \to \infty$.

    *Adaptado de Stanford CS224N, [Assignment 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf), problemas 1(b) y 1(c).*
   :exlabel:`ex_queries-keys-values-average-two-values`

<!--en:60f4a429-->
1. [code] **Número efectivo de claves.** A partir de los pesos $\alpha_i(q)$ de una consulta, defina el número efectivo de claves como $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$.
    1. Considere valores $y_i = g(x_i) + \epsilon_i$ con ruido independiente de varianza $s^2$ y mantenga fijas las claves. Demuestre que la varianza de la estimación de la :eqref:`eq_nadaraya-watson` en $q$ es $s^2 / n_{\textrm{eff}}(q)$.
    1. Calcule $n_{\textrm{eff}}$ en cada consulta de `x_val` a partir de los pesos que devuelve `nadaraya_watson`. Repita el cálculo para cada ancho de banda de `sigmas` y trace las tres curvas. A continuación, genere 200 nuevas realizaciones del ruido en `y_train`, con `x_train` fijo. Compare la desviación estándar de la estimación en cada consulta con $1 / \sqrt{n_{\textrm{eff}}(q)}$.

<!--en:1878df0a-->
1. [code] **El gradiente de la atención.** ● Suponga que $a(\mathbf{q},
   \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$ y que $\mathbf{k}_i =
   \mathbf{v}_i$ para $i = 1, \ldots, m$. Denote por $p(\mathbf{k}_i;
   \mathbf{q})$ la distribución sobre las claves que define la normalización softmax de la :eqref:`eq_softmax_attention`.
    1. Demuestre que
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. Deduzca que esta matriz jacobiana es semidefinida positiva y determine para qué bases de datos es la matriz nula.
    1. Sea $\mathbf{q} = c\,\mathbf{u}$ para una dirección fija $\mathbf{u}$ en la que una única clave alcanza la puntuación máxima $\mathbf{u}^\top \mathbf{k}_i$. Halle el límite de la matriz jacobiana cuando $c \to \infty$ e indique qué implica para el entrenamiento de la consulta mediante descenso de gradiente.
    1. Compruebe la identidad y el límite mediante diferenciación automática con una base de datos aleatoria de $m = 8$ pares clave-valor, con vectores de dimensión $d = 4$.

<!--en:c06772d1-->
1. [code] **La búsqueda suave como método de recuperación.** ● Construya una base de datos de $m$ claves extraídas de la distribución uniforme sobre la esfera unitaria de $\mathbb{R}^{16}$. Use como valor $\mathbf{v}_i$ el vector one-hot que indica el índice $i$. Pondere los valores con el núcleo gaussiano de ancho de banda $\sigma$ y normalice como en la :eqref:`eq_nadaraya-watson`, de modo que la salida sea el vector de pesos. Use como consulta una copia con ruido $\mathbf{q} = \mathbf{k}_i +
   \boldsymbol{\epsilon}$ de una clave almacenada, con $\boldsymbol{\epsilon} \sim
   \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$.
    1. Demuestre que la clave más cercana a la consulta recibe el mayor peso para todo $\sigma > 0$. Por tanto, el ancho de banda no afecta a qué índice gana, pero sí a la proporción del peso que recibe el ganador.
    1. Sin ruido, el peso de la clave correcta es
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       Use la aproximación $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$ para vectores unitarios aleatorios, de modo que $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$. Deduzca para qué ancho de banda $\alpha_i$ disminuye hasta $0.9$ cuando $m = 20$ y cuando $m = 200$. ¿Cómo debe disminuir $\sigma$ a medida que crece $m$?
    1. Para que la capa siguiente pueda usar la salida de la búsqueda, una sola clave debe concentrar la mayor parte del peso. No basta con que reciba más peso que cada una de las demás. Considere que la recuperación tiene éxito cuando $\alpha_i \geq 0.5$. Haga un barrido de valores de $\tau$ desde $0$ hasta $1$ para $m = 20$ y $m = 200$, con el ancho de banda del apartado (b) para cada $m$. Represente la exactitud de la recuperación en función de $\tau$. Calcule los pesos con la función softmax de la :eqref:`eq_softmax_attention` aplicada a las puntuaciones $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$. Explique por qué un mayor número de claves $m$ reduce la exactitud para un valor fijo de $\tau$ aunque la distancia de la consulta a la clave correcta siga siendo la misma.

<!--en:c68ac9ce-->
1. [extended] **Una métrica aprendida.** ● La regresión por núcleos con una distancia aprendida :cite:`Weinberger.Tesauro.2007` sustituye la función de similitud fija de la :eqref:`eq_nadaraya-watson` por una aprendida. Extraiga $n = 200$ entradas $\mathbf{x}_i$ de la distribución uniforme en $[0, 5]^5$ y genere las etiquetas $y_i =
   2\sin(x_{i1}) + x_{i1} + \epsilon_i$ con ruido gaussiano estándar, de modo que solo importe la primera coordenada. Calcule la puntuación de una consulta respecto a una clave mediante
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   normalice las puntuaciones como en la :eqref:`eq_softmax_attention` y ajuste $\mathbf{W}$ para minimizar el error de validación cruzada dejando uno fuera. Para estimar el valor en $\mathbf{x}_i$, excluya el par $(\mathbf{x}_i, y_i)$. Mida el error de prueba en $1000$ entradas nuevas con la función sin ruido como referencia.
    1. Ajuste el núcleo isotrópico $w_1 = \cdots = w_5 = 1/\sigma$ mediante una búsqueda en cuadrícula sobre los valores de $\sigma$.
    1. A partir de la solución isotrópica, ajuste las cinco escalas mediante descenso de gradiente. Compare la escala aprendida para cada coordenada con la relevancia de esa coordenada. Compare el error de prueba con el del núcleo isotrópico y con el de un oráculo que usa solo la primera coordenada con su ancho de banda óptimo.
    1. Compare los errores de validación cruzada dejando uno fuera de la métrica aprendida y de la métrica del oráculo con sus respectivos errores de prueba. Repita la comparación con $n = 1000$. ¿Qué indica el resultado sobre el aprendizaje de una función de similitud a partir de una muestra finita?
    1. Una matriz completa $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ aplica la misma transformación lineal a las consultas y a las claves, mientras que la atención aprendida las transforma con matrices distintas, $\mathbf{W}_q$ y $\mathbf{W}_k$. Indique dos propiedades de la puntuación $a$ que la transformación compartida garantiza y que se pierden al usar transformaciones distintas.
   :exlabel:`ex_queries-keys-values-learned-metric`

<!--en:afed111e-->
[Discusiones](https://d2l.discourse.group/t/36768)

<!--en:8f9a1575-->
Consultas, claves y valores: del suavizado no paramétrico a la atención<br>**búsqueda diferenciable · combinaciones convexas · regresión por núcleos de Nadaraya-Watson · ancho de banda como temperatura**

<!--en:19722da5-->
::: {.slide title="Por qué los estados recurrentes de tamaño fijo pierden el contexto inicial"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ba2c0c99-->
- **Diferencia de capacidad en cifras:** Para un modelo del tamaño de GPT-2 small ($d = 768$) que lee $n = 1{,}024$ tokens, las representaciones de los tokens contienen $1{,}024 \times 768 = 786{,}432$ números, mientras que un estado recurrente conserva solo $768$.

<!--en:e16a9f13-->
- **Resumen prematuro:** Una RNN guarda $\mathbf{h}_t$ en el paso $t$ sin saber si se necesitará el token $t$ $900$ pasos después.

<!--en:0c1cf627-->
- **La base de datos como alternativa:** Guardar íntegros los $m$ registros con un consumo de memoria de $O(md)$ y recuperar los valores pertinentes solo cuando llegue una **consulta**.

<!--en:3cf4ad1d-->
::: {.slide title="Por qué no se puede entrenar una búsqueda exacta en una base de datos"}

<!--en:aaa3d47e-->
[De la búsqueda discreta a la búsqueda suave]{.kicker}

<!--en:71d62326-->
- **Discontinuidad de la búsqueda discreta:** En $\mathcal{D} = \{(2, 10), (5, 20)\}$, la consulta exacta $q = 5$ devuelve $20$, mientras que $q = 4$ no coincide con ninguna clave. Si se elige la clave más cercana, el resultado cambia bruscamente en el punto medio $q = 3.5$.

<!--en:f70c40a8-->
- **Gradiente nulo casi en todas partes:** Una función escalonada es constante entre saltos. Por eso, su derivada respecto a las consultas y las claves es cero casi en todas partes.

<!--en:6e412a61-->
- **Relajación diferenciable:** Puntuar *cada* clave según la consulta y devolver una media ponderada de todos los valores almacenados. Los pesos se calculan con la función softmax y la media varía suavemente con la consulta.

<!--en:2632b703-->
::: {.slide title="Ejemplo resuelto: búsqueda suave en dos registros escalares"}

<!--en:a94b2d66-->
[Búsqueda suave con escalares]{.kicker}

<!--en:d404a4e6-->
- **Puntuación según el negativo del cuadrado de la distancia:** Para la consulta $q = 4$, las claves $k_1 = 2$ y $k_2 = 5$ reciben las puntuaciones $a_1 = -(4-2)^2 = -4$ y $a_2 = -(4-5)^2 = -1$, respectivamente.

<!--en:18b31f9b-->
- **Normalización softmax:** Al tomar la exponencial de cada puntuación y dividirla por $e^{-4} + e^{-1}$, se obtienen los pesos $\alpha_1 \approx 0.047$ y $\alpha_2 \approx 0.953$.

<!--en:bb71774c-->
- **Combinación convexa de los valores:**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$

<!--en:76aca579-->
::: {.slide title="Formulación del pooling por atención para registros vectoriales"}

<!--en:6f14e397-->
[Formulación matemática]{.kicker}

<!--en:b478bf3a-->
- **Pooling por atención:** Para $m$ registros $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$, con $\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$ y $\mathbf{v}_i \in \mathbb{R}^{d_v}$:
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$

<!--en:662164db-->
- **Restricción del símplex:** Como $\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ y $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$, la salida pertenece a la envolvente convexa de $\{\mathbf{v}_i\}$.

<!--en:cc17b57a-->
- **Extremos de la interpolación:** Con los pesos one-hot $\mathbf{e}_{i^*}$ se recupera la búsqueda exacta. Con pesos uniformes $1/m$ se recupera el average pooling.

<!--en:5f49820d-->
::: {.slide title="De las puntuaciones de compatibilidad a los pesos softmax"}

<!--en:50e125bc-->
[Normalización softmax]{.kicker}

<!--en:e5d08fee-->
- **Función softmax:** A partir de puntuaciones de compatibilidad arbitrarias $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$, se obtiene un vector de pesos en el símplex:
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$

<!--en:075e24ce-->
- **Invariancia ante desplazamientos:** Si se suma a todas las puntuaciones una constante $c(\mathbf{q})$ independiente de la clave, esta se cancela. Por eso los pesos solo dependen de las diferencias $a_j - a_i$.

<!--en:1e29dadc-->
- **Estabilidad numérica:** Al restar $M = \max_j a_j$, todos los exponentes quedan acotados por arriba por $0$. Así se evitan tanto el desbordamiento como el cociente $0/0$ por subdesbordamiento.

<!--en:4c94dd5e-->
::: {.slide title="Ejemplo resuelto de búsqueda suave con vectores en el plano"}

<!--en:3a19eee9-->
[Búsqueda con vectores 2D]{.kicker}

<!--en:f017ce4e-->
- **Consulta $\mathbf{q} = (1, 1)$ sobre 3 registros:** Con $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$, las claves $(1,1)$, $(2,1)$ y $(0,0)$ obtienen las puntuaciones $0, -1, -2$ y reciben los pesos $(0.67, 0.24, 0.09)$.

<!--en:69cf01b8-->
- **Peso compartido:** Incluso la coincidencia exacta $\mathbf{k}_1 = \mathbf{q}$ recibe solo el $67\%$ del peso, a menos que se aumente la escala de las puntuaciones.

<!--en:7133a94c-->
- **Dilución por un valor nulo:** El registro 2 tiene valor $\mathbf{v}_2 = (0, 0)$. Aunque aporta cero a la suma, recibe el $24\%$ del peso y acerca la salida $\mathbf{o} \approx (1.03, 2.09)$ al origen.

<!--en:f8207474-->
::: {.slide title="Interpretación geométrica: envolvente convexa de los valores almacenados"}

<!--en:5931bd17-->
[Geometría de la atención]{.kicker}

<!--en:df99adcc-->
- **Invariante de la envolvente convexa:** Como $\alpha_i \ge 0$ y $\sum_{i=1}^m \alpha_i = 1$, la salida $\mathbf{o}$ siempre pertenece a la envolvente convexa de $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ (el triángulo de vértices $(1,3)$, $(0,0)$ y $(4,1)$).

<!--en:796dea6f-->
- **El aumento de escala concentra el peso:** Al multiplicar todas las puntuaciones por $10$, se obtienen $0, -10, -20$. Así se concentra el $99.995\%$ del peso en $\mathbf{k}_1$ y la salida $\mathbf{o}$ queda muy cerca del vértice $\mathbf{v}_1 = (1, 3)$.

<!--en:c6e49d00-->
- **Sin extrapolación:** La atención softmax interpola entre los valores almacenados. Nunca puede producir un punto fuera de su envolvente convexa.

<!--en:17b93f41-->
![La búsqueda suave transforma las puntuaciones en un vector de pesos que pertenece al símplex y produce un punto dentro del triángulo que forman los valores.](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}

<!--en:06a0b949-->
::: {.slide title="Regla independiente de la longitud y memoria proporcional a ella"}

<!--en:d94bd695-->
[Escalabilidad de los sistemas]{.kicker}

<!--en:7bb3bd85-->
- **Regla independiente de la longitud:** Ningún parámetro del operador de pooling por atención $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ depende de la longitud del contexto $m$.

<!--en:eab48098-->
- **Crecimiento lineal de la memoria para claves y valores:** Con $m = 1{,}024$ en GPT-2 small ($d = 768, H = 12, d_h = 64$), cada cabeza almacena $2 \times 1{,}024 \times 64 = 131{,}072$ números de punto flotante ($1.57\text{M}$ en total entre las $12$ cabezas, frente a $768$ en una RNN).

<!--en:37b42a74-->
- **Acceso directo en un solo salto:** El token $m$ asigna directamente al token $1$ el peso $\alpha(\mathbf{q}_m, \mathbf{k}_1)$, sin compresión recurrente.

<!--en:c1dcc233-->
::: {.slide title="Un antecedente clásico: la regresión por núcleos de Nadaraya-Watson"}

<!--en:1e32c07a-->
[Estadística no paramétrica (1964)]{.kicker}

<!--en:11a552e8-->
Mucho antes del aprendizaje profundo, Nadaraya (1964) y Watson (1964) formularon un método de regresión no paramétrica. El método se puede expresar como pooling por atención sobre un conjunto de datos de entrenamiento $\{(x_i, y_i)\}_{i=1}^n$:

<!--en:9bcfebbb-->
- **Elementos de la base de datos:** Las entradas de entrenamiento $x_i$ son las **claves**, las etiquetas de entrenamiento $y_i$ son los **valores** y el punto de prueba $q$ es la **consulta**.

<!--en:6654a09a-->
- **Equivalencia con la atención softmax:** Para cualquier núcleo estrictamente positivo $K(q, k) > 0$, normalizar $K(q, x_i)$ sobre todas las claves equivale a aplicar atención softmax con el logaritmo del núcleo como puntuación. Para el núcleo gaussiano, $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$.

<!--en:74878e44-->
- **Consistencia estadística:** Bajo condiciones de regularidad, cuando $n \to \infty$ y el ancho de banda $\sigma \to 0$ a un ritmo adecuado, $f(q)$ converge a la verdadera esperanza condicional $\mathbb{E}[y \mid x = q]$.

<!--en:ea41f332-->
::: {.slide title="Benchmark con datos sintéticos e implementación vectorizada"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:4a322a49-->
Se generan $n = 40$ observaciones con ruido a partir de $y = 2\sin(x) + x + \epsilon$, con $\epsilon \sim \mathcal{N}(0, 1)$ en el intervalo $[0, 5)$ para la entrada. Mediante broadcasting se calculan las distancias entre cada consulta y cada clave:

<!--en:5bdf5176-->
- **Matriz de diferencias mediante broadcasting:** `x_val[:, None] - x_train[None, :]` aplica broadcasting a los arrays de formas `(50, 1)` y `(1, 40)` y produce una matriz de forma `(50, 40)` con las diferencias $q - k_i$ entre cada consulta y cada clave.

<!--en:5af0a447-->
- **Normalización por filas:** `k / k.sum(1, keepdims=True)` normaliza la fila de cada consulta sobre las $40$ claves. Con `attention_w @ y_train` se calculan las $50$ predicciones en un solo producto de matriz por vector.

<!--en:eff5268f-->
::: {.slide title="Cómo regula el ancho de banda el compromiso entre sesgo y varianza"}

<!--en:76c7c8c5-->
[Visualización del estimador]{.kicker}

<!--en:9a99010a-->
- **Ancho de banda pequeño ($\sigma = 0.1$):** El sesgo es bajo y la varianza es alta. El peso se concentra en el punto de entrenamiento más cercano y la estimación sigue los picos del ruido ($\to$ interpolación por el vecino más cercano, o 1-NN, cuando $\sigma \to 0$).

<!--en:b23941eb-->
- **Ancho de banda intermedio ($\sigma = 0.5$):** La estimación sigue de cerca la curva real $2\sin(x) + x$ en el interior del intervalo. Solo se aparta de ella cerca de los extremos, donde todos los vecinos quedan del mismo lado.

<!--en:95e1c9f2-->
- **Ancho de banda grande ($\sigma = 2.0$):** El sesgo es alto y la varianza es baja. Los pesos tienden al valor uniforme $1/n$ y el suavizado excesivo aproxima la estimación a la media muestral global $\bar{y}$.

<!--en:be3c1440-->
::: {.slide title="Temperatura inversa de softmax en función del ancho de banda"}

<!--en:7b16e109-->
[Control de la concentración de los pesos]{.kicker}

<!--en:0de8192f-->
- **Inverso del cuadrado del ancho de banda como temperatura inversa ($\beta = 1/\sigma^2$):**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$

<!--en:b5341294-->
- **Temperatura baja ($\sigma \to 0$, $1/\sigma^2$ grande):** Las diferencias positivas entre puntuaciones crecen ($\Delta a / \sigma^2 \to \infty$). Si el máximo es único, los pesos de la función softmax se aproximan a un **vector one-hot que selecciona la clave de mayor puntuación**.

<!--en:7f9e7b88-->
- **Temperatura alta ($\sigma \to \infty$, $1/\sigma^2$ pequeño):** Las diferencias entre puntuaciones tienden a cero y se obtiene en el límite una media con **pesos uniformes $1/n$**. En el sentido contrario, el cambio $\sigma: 2.0 \to 0.1$ multiplica las diferencias por $400\times$.

<!--en:69afbca0-->
::: {.slide title="Número efectivo de claves y varianza del estimador"}

<!--en:94526b3d-->
[Diagnóstico estadístico]{.kicker}

<!--en:e66a440c-->
¿Cuántas claves contribuyen de manera efectiva a la predicción para una consulta? Supongamos que $y_i = g(x_i) + \epsilon_i$ y que el ruido de observación es independiente entre observaciones, con varianza $\textrm{Var}(\epsilon_i) = s^2$. La varianza condicional de la estimación por atención viene dada por

<!--en:2bcca72a-->
- **Tamaño efectivo de la muestra $n_{\textrm{eff}}(q) \in [1, n]$:** Indica a cuántos valores de entrenamiento con igual peso equivale el promedio para la consulta $q$.

<!--en:cb736376-->
- **Límite one-hot ($\sigma \to 0$):** Si hay una única clave más cercana, $\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$. Se conserva toda la varianza del ruido de una sola observación, $s^2$.

<!--en:bc572e8a-->
- **Límite uniforme ($\sigma \to \infty$):** $\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$. La varianza del ruido se reduce a $s^2/n$.

<!--en:fec6abe7-->
::: {.slide title="Interpretación de los mapas de calor de los pesos de atención"}

<!--en:9b77dc58-->
[Diagnóstico visual]{.kicker}

<!--en:7eb06795-->
- **Matriz estocástica por filas:** Cada fila de $\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ representa la distribución de probabilidad sobre las claves para una consulta.

<!--en:f2c95b23-->
- **Banda diagonal con $\sigma = 0.1$:** Al ordenar las consultas y las claves, aparece una banda diagonal estrecha. Cada consulta concentra su atención en solo $2$-$3$ claves cercanas.

<!--en:97515ffb-->
- **Reparto amplio de los pesos con $\sigma = 2.0$:** La masa de probabilidad se reparte entre casi todas las $40$ claves. El peso máximo es aproximadamente el doble del nivel de referencia uniforme $1/40 = 0.025$ y se observa en las consultas de los extremos ($\approx 0.05$).

<!--en:7316f363-->
::: {.slide title="Problema 1: consultas fuera del intervalo y subdesbordamiento"}

<!--en:48ee3cb6-->
[Problemas numéricos y estadísticos]{.kicker}

<!--en:67310bb4-->
- **Restricción a la envolvente convexa:** Cuando $q \to \infty$ más allá del intervalo $[0, 5)$, la clave más cercana, $x_{\max}$, está en el extremo y domina a todas las demás. Por tanto, $f(q) \to y_{\max}$ (una asíntota horizontal que impide seguir una tendencia lineal).

<!--en:703af4ae-->
- **Subdesbordamiento en Float32 con resultado `NaN`:** Para $q = 15, \sigma = 0.5$, el exponente cumple $-(q - x_i)^2/(2\sigma^2) < -200$. Al calcular la exponencial en `float32`, el resultado se redondea a cero por subdesbordamiento ($\exp(-200) \to 0.0$). Por tanto, `k / k.sum()` da `0.0 / 0.0 = NaN`.

<!--en:dc5c02ee-->
- **Solución:** Pasar las puntuaciones logarítmicas $-(q - k_i)^2/(2\sigma^2)$ directamente a una implementación de `softmax` que reste el máximo antes de calcular las exponenciales.

<!--en:04547451-->
::: {.slide title="Problema 2: por qué los núcleos fijos y los mapas de calor de los pesos de atención pueden inducir a error"}

<!--en:b088e25c-->
[Límites de la interpretación y del modelado]{.kicker}

<!--en:061bb831-->
Antes de diseñar capas de atención para redes profundas, tener en cuenta dos limitaciones fundamentales del pooling por atención con núcleos fijos:

<!--en:79b7426d-->
- **1. Los pesos de atención indican *dónde* se fija una capa sin indicar *qué* transmite:** En el ejemplo con vectores 2D, la clave $\mathbf{k}_2 = (2, 1)$ recibió el $24\%$ del peso de atención, aunque su valor $\mathbf{v}_2 = (0, 0)$ aportó cero a la suma. En una red profunda, si el valor de un token está en el espacio nulo de las proyecciones posteriores, su contribución directa a través del valor es nula aunque el token reciba mucha atención.

<!--en:55652c32-->
- **2. Las métricas fijas en el espacio de entrada no captan la relevancia sintáctica ni la relevancia para la tarea:** El estimador de Nadaraya-Watson utiliza el cuadrado de la distancia euclidiana $\|q - k\|^2$ en las coordenadas originales de entrada, con un único ancho de banda isotrópico $\sigma$.

<!--en:5734ac5e-->
- **Por qué las redes profundas aprenden proyecciones:** En lenguaje o visión se necesitan **proyecciones aprendidas de consultas, claves y valores** ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$) para que la tarea defina la similitud. En lenguaje, por ejemplo, esas proyecciones permiten relacionar un verbo con su sujeto o un pronombre con su antecedente.

<!--en:254c6e82-->
::: {.slide title="Repaso de conceptos: búsqueda suave, ancho de banda y cambio de escala"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:793a3cfa-->
Responder a estas tres preguntas a partir de las ecuaciones de la atención softmax:

<!--en:6c0b2326-->
1. **Reducción del ancho de banda a la mitad:** Con un ancho de banda $\sigma$, dos claves reciben pesos de atención en la proporción $\alpha_1 / \alpha_2 = 2 : 1$. Si se reduce el ancho de banda a $\sigma / 2$, ¿cuál es la nueva proporción $\alpha_1' / \alpha_2'$?

<!--en:1047c934-->
2. **Media de valores con claves ortonormales:** Sean $\mathbf{k}_1, \ldots, \mathbf{k}_m$ claves ortonormales. La puntuación se calcula mediante el producto escalar $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$. ¿Qué ocurre con la salida de la atención para la consulta $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$ cuando $c \to \infty$?

<!--en:9657b2e1-->
3. **Desvanecimiento del gradiente respecto a la consulta:** Cuando $c \to \infty$ y $\boldsymbol{\alpha}$ converge a un vector one-hot que concentra todo el peso en una sola clave, ¿qué ocurre con el gradiente $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:70cf0cc0-->
1. **$16 : 1$.** Al reducir $\sigma$ a la mitad, $1/\sigma^2$ se multiplica por $4$. Así, la diferencia de puntuaciones $\Delta$ pasa a ser $4\Delta$ y $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$.

<!--en:81265ac4-->
2. **Converge a $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$.** Las claves $1$ y $2$ obtienen la misma puntuación, $c$. Todas las demás obtienen una puntuación de $0$. Para el peso de cada una de las dos primeras claves se obtiene $e^c / (2e^c + m - 2) \to 1/2$.

<!--en:6324fae3-->
3. **Se desvanece ($\to \mathbf{0}$).** Cuando una sola clave concentra un peso de $1$, la función softmax se satura. Las pequeñas perturbaciones de $\mathbf{q}$ apenas alteran los pesos y la matriz jacobiana de la función softmax tiende a cero.

<!--en:7e5ca085-->
::: {.slide title="Resumen: búsqueda diferenciable por pares clave-valor"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:33942d70-->
- **Pooling suave mediante una combinación convexa:** $\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$, donde $\boldsymbol{\alpha} \in \Delta^{m-1}$.

<!--en:3ab4e260-->
- **Temperatura y número efectivo de claves:** Al aumentar el ancho de banda $\sigma$, se pasa del valor del vecino más cercano ($\sigma \to 0, n_{\textrm{eff}} \to 1$) a la media con pesos uniformes ($\sigma \to \infty, n_{\textrm{eff}} \to m$).

<!--en:646fd4d6-->
- **Estabilidad al restar el máximo:** Restar $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$ evita que el subdesbordamiento produzca `0/0 = NaN`.
