<!--en:135a254d-->
# Regresión softmax

<!--en:b3568888-->
Recurrimos a la regresión para responder preguntas como *¿cuánto?* o *¿cuántos?* En muchos problemas de aprendizaje supervisado (en inglés, supervised learning), sin embargo, la pregunta es *¿a qué categoría pertenece?* Un filtro de correo no deseado separa los mensajes en dos clases, una herramienta clínica elige entre varios diagnósticos posibles y un modelo de lenguaje predice el siguiente token a partir de un vocabulario de decenas de miles de palabras.

<!--en:d5763599-->
Supongamos que una tienda en línea quiere clasificar las fotos de sus productos en diez categorías de ropa y accesorios: camiseta, pantalón, suéter, vestido, abrigo, sandalia, camisa, zapatilla deportiva, bolso y botín. ¿Por qué no numerar esas categorías del $1$ al $10$ y aplicar directamente la regresión lineal? Porque los enteros que usamos como códigos para categorías sin orden son nombres arbitrarios y carecen de significado cuantitativo. Una predicción de $5.5$ situaría una foto a medio camino entre un abrigo y una sandalia. El error cuadrático penalizaría la confusión de una camiseta ($1$) con un botín ($10$) $81$ veces más que la confusión con un pantalón ($2$). Además, incluso cuando al final necesitamos una *asignación dura* (en inglés, hard assignment), es decir, elegir una sola categoría, casi siempre queremos que el modelo produzca *asignaciones blandas* (en inglés, soft assignments). Así disponemos de una probabilidad calibrada para cada clase candidata y, al tomar decisiones posteriores, podemos sopesar la confianza frente al costo de un error.

<!--en:398e0bfc-->
La *regresión softmax* (también llamada *regresión logística multinomial*) resuelve ambos problemas de forma directa. Calcula una puntuación afín por clase y, mediante el operador softmax, transforma esas puntuaciones en una distribución de probabilidad válida. Según el principio de máxima verosimilitud (en inglés, maximum likelihood) de la :numref:`sec_linear_regression`, minimizamos la log-verosimilitud negativa de las categorías observadas. En este modelo, esa función es la *pérdida de entropía cruzada* (en inglés, cross-entropy loss).

<!--en:91e0cf09-->
## El modelo

<!--en:6a6c23aa-->
### Etiquetas de clase

<!--en:cd94455b-->
Empecemos con un problema de clasificación de imágenes de $2 \times 2$ en escala de grises. Los valores de los píxeles son las cuatro características escalares $x_1, x_2, x_3, x_4$. Hay tres categorías: gato ($1$), gallina ($2$) y perro ($3$). En general, cuando hay $q$ clases, la etiqueta de cada ejemplo es un entero $y \in \{1, \ldots, q\}$.

<!--en:5d33f1c5-->
Para representar categorías sin imponerles un orden numérico artificial, en estadística se usa la *codificación one-hot*. Consiste en un vector $\mathbf{y} \in \{0, 1\}^q$ con un $1$ en la coordenada de la clase verdadera ($y_y = 1$) y un $0$ en todas las demás. En el ejemplo de tres clases, el gato se representa con $(1, 0, 0)$, la gallina con $(0, 1, 0)$ y el perro con $(0, 0, 1)$. La distancia euclidiana entre los vectores de dos clases distintas es siempre $\sqrt{2}$. El propio vector $\mathbf{y}$ es una distribución de probabilidad válida que concentra toda su masa en la clase verdadera. Podemos comparar esta distribución degenerada directamente con la distribución que predice el modelo, $\hat{\mathbf{y}}$. (En las ecuaciones numeramos las clases a partir de $1$ y usamos el índice de clase $y$ y el vector one-hot $\mathbf{y}$. En el código de Python numeramos las clases a partir de $0$ y almacenamos directamente el índice entero).

<!--en:b17f8902-->
### Puntuaciones lineales

<!--en:9ef9269c-->
Para puntuar las $q$ clases a la vez, la regresión softmax asigna a cada clase $j \in \{1, \ldots, q\}$ su propia función afín de las características de entrada. Denotamos por $w_{kj}$ el peso que conecta la característica $k$ con la clase $j$, y por $b_j$ el sesgo de la clase $j$. Con esta notación, el clasificador de imágenes de $2 \times 2$ calcula tres puntuaciones sin normalizar (*logits*):

<!--en:4f63acd4-->
Si representamos la regresión softmax como una red neuronal (:numref:`fig_softmaxreg`), obtenemos una red totalmente conectada de una sola capa con $d$ entradas y $q$ unidades de salida ($d \cdot q$ pesos y $q$ sesgos).

<!--en:027d9525-->
![Regresión softmax como red neuronal totalmente conectada de una sola capa. Cada entrada $x_k$ se conecta con cada logit de salida $o_j$ mediante el peso $w_{kj}$.](../img/softmaxreg.svg)

<!--en:c266ab95-->
Agrupamos los pesos en una matriz $\mathbf{W} \in \mathbb{R}^{d \times q}$ (una fila por característica y una columna $\mathbf{w}_j \in \mathbb{R}^d$ por clase) y los sesgos en un vector $\mathbf{b} \in \mathbb{R}^q$. Así, para una entrada $\mathbf{x} \in \mathbb{R}^d$, podemos escribir el vector de logits de forma compacta como

<!--en:15a1670a-->
donde $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$. Para las imágenes de ropa de $28 \times 28$ de Fashion-MNIST que clasificamos en la :numref:`sec_fashion_mnist`, tenemos $d = 784$ y $q = 10$, lo que da un total de $7{,}840$ pesos y $10$ sesgos.

<!--en:d9d9a684-->
### La función softmax

<!--en:ea21d0bc-->
Supongamos que la capa lineal produce los logits $\mathbf{o} = (1.0, 2.2, 0.3)$ para las clases gato, gallina y perro. La clase «gallina» obtiene la puntuación más alta, pero los logits sin normalizar no son probabilidades. Suman $3.5$ en vez de $1$, y una puntuación afín puede ser negativa o superar $1$. Para convertir cualquier vector real $\mathbf{o} \in \mathbb{R}^q$ en una distribución de probabilidad válida $\hat{\mathbf{y}}$ ($q$ números positivos que suman $1$) sin alterar el orden de las puntuaciones, la función *softmax* calcula la exponencial de cada logit y divide cada resultado por la suma de todas las exponenciales:

<!--en:7b347046-->
Para $\mathbf{o} = (1.0, 2.2, 0.3)$, las exponenciales redondeadas son $(2.72, 9.03, 1.35)$. Si sumamos antes de redondear, obtenemos aproximadamente $13.09$. Al normalizar las exponenciales obtenemos $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$, con una probabilidad predicha del $69\%$ para la clase «gallina». Como $\exp$ es estrictamente creciente, la función softmax conserva el orden de los logits. Por tanto, la clase más probable es siempre la que tiene el mayor logit:

<!--en:80340f80-->
Durante la inferencia, si solo necesitamos la categoría con mayor probabilidad predicha, podemos omitir el cálculo de las exponenciales y tomar directamente $\operatorname{argmax}_j o_j$.

<!--en:f3bed626-->
¿Por qué usar la exponencial en lugar de otra función positiva y creciente? Porque la exponencial transforma las sumas en productos. De ahí se derivan tres propiedades fundamentales de la función softmax:

<!--en:b6f95ccb-->
1. **Invariancia ante desplazamientos (solo importan las diferencias entre logits):** Al sumar una constante escalar cualquiera $c$ a cada elemento de $\mathbf{o}$, tanto el numerador como el denominador de la :eqref:`eq_softmax_y_and_o` se multiplican por $\exp(c)$. Por tanto, las probabilidades se mantienen: $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. De forma equivalente, la diferencia entre dos logits cualesquiera es el logaritmo del cociente de las probabilidades predichas para sus respectivas clases:
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   En el ejemplo, $o_2 - o_1 = 1.2$, por lo que la probabilidad de la clase «gallina» es $e^{1.2} \approx 3.3$ veces la de la clase «gato» ($0.69 / 0.21$). En la :numref:`sec_softmax_scratch` aprovecharemos esta invariancia para evitar el desbordamiento (en inglés, overflow) en punto flotante. Basta con restar $o_{\max} = \max_k o_k$ a cada logit antes de calcular las exponenciales. El resultado de la función softmax se conserva.

<!--en:929d9656-->
2. **Reducción a la regresión logística para $q = 2$:** Con dos clases, las probabilidades dependen únicamente de la diferencia $o = o_1 - o_2$:
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   donde $\sigma(o)$ es la *sigmoide logística*. Por tanto, la regresión softmax con dos clases es idéntica a la *regresión logística* clásica. La cantidad $o = \log(\hat{y}_1 / \hat{y}_2)$ es el logaritmo de las posibilidades (log-odds), origen del término *logit*.

<!--en:6a5d56b2-->
3. **Gradientes sencillos con el método de máxima verosimilitud:** Como veremos más adelante, la exponencial de la función softmax se combina con el logaritmo de la verosimilitud, de modo que el gradiente de la pérdida se reduce al residuo $\hat{\mathbf{y}} - \mathbf{y}$.

<!--en:5573628b-->
### Minilotes

<!--en:1b95bf4d-->
Para vectorizar el cálculo en un minilote (en inglés, minibatch) de $n$ ejemplos con $d$ características, apilamos las entradas en la matriz $\mathbf{X} \in \mathbb{R}^{n \times d}$, reunimos los pesos en la matriz $\mathbf{W} \in \mathbb{R}^{d \times q}$ y disponemos los sesgos en el vector fila $\mathbf{b} \in \mathbb{R}^{1 \times q}$:

<!--en:ddba6205-->
donde $\mathbf{b}$ se suma mediante broadcasting a las $n$ filas de $\mathbf{O} \in \mathbb{R}^{n \times q}$ y $\mathrm{softmax}$ se aplica *por filas* (calculamos la exponencial de cada elemento de $\mathbf{O}$ y dividimos los valores resultantes de cada fila por su suma).

<!--en:0b8f65ec-->
### Regiones de decisión

<!--en:a53de328-->
Como la función softmax conserva el orden de los logits afines $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, la regresión softmax divide el espacio de entrada $\mathbb{R}^d$ en poliedros convexos de caras planas (:numref:`fig_mdl-clf-decision-regions`). La clase $j$ alcanza la puntuación máxima en los puntos donde $o_j \geq o_k$ para todo $k \neq j$. Estos puntos forman la intersección de los $q - 1$ semiespacios definidos por $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$. Las regiones de dos clases vecinas se encuentran en el hiperplano donde sus logits coinciden. Al igual que en la regresión lineal, la geometría es *plana*: cada frontera entre dos clases está contenida en un hiperplano. Para delimitar regiones de decisión curvas o no convexas se necesitan capas ocultas (:numref:`chap_perceptrons`).

<!--en:c4d2f670-->
![Regiones de decisión de la regresión softmax en $\mathbb{R}^2$. A la izquierda, con tres clases, el plano se divide en tres regiones convexas que se encuentran a lo largo de las rectas donde coinciden dos logits. A la derecha, con dos clases, las curvas de nivel de la probabilidad $\hat{y}_1 = \sigma(o)$ son rectas paralelas entre sí y perpendiculares a $\mathbf{w}_1 - \mathbf{w}_2$. La frontera de decisión corresponde a $\hat{y}_1 = 1/2$.](../img/mdl-clf-decision-regions.svg)

<!--en:35de5731-->
Recordemos el supuesto fundamental del modelo. Cada ejemplo pertenece a *una y solo una* clase de un conjunto *sin orden*. Cuando una misma entrada puede tener varias etiquetas a la vez (*clasificación multietiqueta*, en inglés, multi-label classification), se usa una sigmoide binaria independiente por etiqueta en lugar de una función softmax en la que compiten las clases :cite:`Tsoumakas.Katakis.2007`. Cuando las clases siguen un orden natural (*regresión ordinal*), los modelos de umbrales especializados aprovechan ese orden :cite:`Moon.Smola.Chang.ea.2010`.

<!--en:f85d63ca-->
## La pérdida de entropía cruzada

<!--en:73a5f16e-->
### Máxima verosimilitud

<!--en:bec5e510-->
¿Cómo medimos la discrepancia entre la distribución de probabilidad predicha $\hat{\mathbf{y}}$ y la etiqueta observada $y$? Según el principio de máxima verosimilitud de la :numref:`sec_linear_regression`, interpretamos $\hat{y}_j = P(y = j \mid \mathbf{x})$ como la probabilidad condicional de la clase $j$. Con el vector one-hot $\mathbf{y} \in \{0, 1\}^q$, podemos expresar la probabilidad asignada a la clase observada $y$ como

<!--en:b1575305-->
Para $n$ ejemplos de entrenamiento independientes, la log-verosimilitud negativa (en inglés, negative log-likelihood, NLL) es la suma de las pérdidas individuales:

<!--en:dc041fe5-->
Esta función objetivo es la *pérdida de entropía cruzada*. Veamos cómo se comporta:

<!--en:c4f1123c-->
- Como $\hat{y}_y \in (0, 1)$, siempre se cumple que $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$. La pérdida tiende a $0$ cuando $\hat{y}_y \to 1$ y a $+\infty$ cuando $\hat{y}_y \to 0$. Así se penalizan con dureza las predicciones erróneas que el modelo hace con gran confianza.

<!--en:57d1ba10-->
- En la imagen del ejemplo, los logits son $(1.0, 2.2, 0.3)$ y las probabilidades son $(0.21, 0.69, 0.10)$. Si la etiqueta verdadera es «gallina» ($y = 2$), la pérdida es de $-\log 0.69 \approx 0.37$ nats. Si la imagen muestra en realidad un perro ($y = 3$), la pérdida se multiplica por seis y alcanza los $-\log 0.10 \approx 2.30$ nats.

<!--en:699278a4-->
### El gradiente

<!--en:1502b2dc-->
Derivemos la pérdida de entropía cruzada respecto a los logits $\mathbf{o}$. Al sustituir la expresión de la :eqref:`eq_softmax_y_and_o` en la :eqref:`eq_l_cross_entropy` y usar que $\sum_{j=1}^q y_j = 1$, expresamos la pérdida directamente en función de $\mathbf{o}$:

<!--en:7e4d9d6c-->
El primer término, $\log \sum_{k=1}^q \exp(o_k)$, es la función *log-sum-exp*. Es una cota superior suave y convexa de $\max_k o_k$ que supera a $\max_k o_k$ a lo sumo en $\log q$ (ejercicio :exref:`ex_softmax-regression-realsoftmax`). Al derivar respecto a $o_j$, obtenemos

<!--en:416e2b45-->
Al igual que en la regresión lineal con pérdida cuadrática, **el gradiente respecto a los parámetros naturales $\mathbf{o}$ es la predicción menos la observación, $\hat{\mathbf{y}} - \mathbf{y}$**. Esta propiedad se cumple en todos los modelos lineales generalizados de la familia exponencial (véase la :numref:`subsec_mdl-glm`). Para la imagen de la gallina ($\mathbf{y} = (0, 1, 0)$), el gradiente es $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$. Un paso de descenso de gradiente aumenta el logit de «gallina» y reduce los de «gato» y «perro» en proporción exacta a la masa de probabilidad asignada por error a cada clase rival. Al aplicar la regla de la cadena a $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, obtenemos el gradiente de minilote respecto a $\mathbf{W}$, que es $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$. La pérdida es globalmente *convexa* en $(\mathbf{W}, \mathbf{b})$. Su hessiana respecto a $\mathbf{o}$ es la matriz de covarianza del vector one-hot de una clase extraída de $\hat{\mathbf{y}}$ (véase el ejercicio :exref:`ex_softmax-regression-hessian`).

<!--en:b7ba2bb7-->
| | Regresión lineal | Regresión softmax |

<!--en:cff595fd-->
| **Valor objetivo** | valor continuo $y \in \mathbb{R}$ | clase $y \in \{1, \ldots, q\}$, vector one-hot $\mathbf{y}$ |

<!--en:7393411a-->
| **Predicción** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |

<!--en:43f0cefc-->
| **Modelo probabilístico** | distribución gaussiana $\mathcal{N}(\hat{y}, \sigma^2)$ | distribución categórica $\mathrm{Cat}(\hat{\mathbf{y}})$ |

<!--en:8b4b51c2-->
| **Pérdida (NLL)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |

<!--en:18bf6173-->
| **Gradiente** | $\hat{y} - y$ (respecto a $\hat{y}$) | $\hat{\mathbf{y}} - \mathbf{y}$ (respecto a $\mathbf{o}$) |

<!--en:f00586c1-->
### Entropía y entropía cruzada

<!--en:d6790b02-->
El nombre *entropía cruzada* proviene de la teoría de la información de Claude Shannon (:numref:`sec_mdl-information_theory`). Cuando ocurre un resultado de probabilidad $p$, su *sorpresa* (en inglés, surprisal), o contenido de información, vale $-\log p$ según la definición de Shannon. Se mide en *nats* si usamos logaritmos naturales y en *bits* si usamos $\log_2$, con la equivalencia $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$. Para una distribución verdadera $\mathbf{p} = (p_1, \ldots, p_q)$ sobre $q$ clases, la sorpresa esperada es su *entropía*:

<!--en:a40ac07f-->
que varía entre $0$ (cuando un resultado es seguro) y $\log q$ (cuando los $q$ resultados son equiprobables). Si, en cambio, un observador codifica los resultados extraídos de $\mathbf{p}$ con un código optimizado para la distribución del modelo $\hat{\mathbf{p}}$, la longitud media del código (la sorpresa esperada) es la *entropía cruzada*:

<!--en:b3653eaa-->
Por la *desigualdad de Gibbs*, $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$, con igualdad si y solo si $\hat{\mathbf{p}} = \mathbf{p}$. La diferencia entre ambas entropías es la divergencia de Kullback-Leibler $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$. Al comparar $H(\mathbf{p}, \hat{\mathbf{p}})$ con la :eqref:`eq_l_cross_entropy`, vemos que la pérdida por ejemplo $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ es exactamente la entropía cruzada entre la distribución empírica de la etiqueta $\mathbf{y}$ y la distribución predicha $\hat{\mathbf{y}}$. Hay otra ventaja cuando la entrada es ambigua por naturaleza. Pensemos en una foto borrosa en la que la probabilidad de que la prenda sea una camisa es del $60\%$ y la de que sea una camiseta es del $40\%$. La desigualdad de Gibbs garantiza que la pérdida de entropía cruzada esperada alcanza su mínimo únicamente cuando el modelo predice las probabilidades verdaderas y calibradas $(0.6, 0.4)$. Una predicción con exceso de confianza aumenta esa pérdida.

<!--en:59a25acf-->
## Exactitud y confianza

<!--en:0fc2b5f0-->
### La tasa de error

<!--en:a41b981a-->
Evaluamos los clasificadores por su *exactitud* (en inglés, accuracy) o por su *tasa de error* ($= 1 - \textrm{accuracy}$). Sin embargo, no podemos entrenarlos derivando directamente el error cero-uno. Definimos el *margen* de un ejemplo como la diferencia entre el logit de la clase verdadera y el mayor de los logits de las demás clases:

<!--en:4897186e-->
El clasificador se equivoca si $m < 0$ y acierta si $m > 0$. El error es, por tanto, una función escalón discontinua de $m$ (:numref:`fig_mdl-clf-margin-losses`). Su derivada es cero en todos los puntos donde existe, por lo que el descenso de gradiente carece de señal de aprendizaje. La entropía cruzada sustituye ese escalón por una función suave, estrictamente decreciente y convexa ($\log(1 + e^{-m})$ para $q = 2$). Si la expresamos en bits al dividir por $\log 2$, obtenemos una cota superior del error cero-uno. Además, la entropía cruzada proporciona un gradiente distinto de cero para cada ejemplo.

<!--en:80eca7e9-->
![Error cero-uno de clasificación y pérdida de entropía cruzada para dos clases (en bits, $\log_2(1 + e^{-m})$) en función del margen $m = o_y - \max_{j \neq y} o_j$.](../img/mdl-clf-margin-losses.svg)

<!--en:0ae5391e-->
### Calibración y temperatura

<!--en:10acf908-->
La curva suave de la :numref:`fig_mdl-clf-margin-losses` muestra que la entropía cruzada sigue disminuyendo incluso cuando $m > 0$ y el clasificador ya acierta. Un conjunto de datos de entrenamiento es *linealmente separable* si existen parámetros $(\mathbf{W}, \mathbf{b})$ que clasifican correctamente todos los ejemplos de entrenamiento ($m^{(i)} > 0$ para todo $i$). En ese caso, al multiplicar $(\mathbf{W}, \mathbf{b})$ por cualquier factor de escala $c > 1$, cada margen se multiplica por $c$. Al aumentar el factor, podemos acercar la pérdida de entrenamiento a cero tanto como queramos (ejercicio :exref:`ex_softmax-regression-separable`). Las probabilidades predichas tienden a $0$ para las clases incorrectas y a $1$ para la clase verdadera, sin que se desplace la frontera de decisión.

<!--en:6c19b57a-->
En general, si dividimos todos los logits por una *temperatura* positiva $T > 0$ antes de aplicar la función softmax,

<!--en:26c6de6a-->
la distribución se concentra en la clase con mayor logit cuando $T \to 0$ y tiende a su vector one-hot si el máximo es único. En el otro extremo, se aproxima a la distribución uniforme $(1/q, \ldots, 1/q)$ cuando $T \to \infty$ (:numref:`fig_mdl-clf-temperature`). Para cualquier temperatura positiva se conserva la ordenación de los logits y, por tanto, la exactitud del clasificador. La *calibración* indica hasta qué punto la confianza del modelo en la clase predicha concuerda con la proporción de aciertos observada para ese nivel de confianza. En la :numref:`sec_classification` evaluaremos la calibración de un modelo entrenado con datos reservados (en inglés, held-out data).

<!--en:fca0e31e-->
![Probabilidades de las clases para los logits $\mathbf{o} = (1.0, 2.2, 0.3)$ al aplicar la función softmax a tres temperaturas: $T = 0.25$ (distribución concentrada), $T = 1$ (función softmax estándar) y $T = 4$ (distribución casi uniforme).](../img/mdl-clf-temperature.svg)

<!--en:30ac03ff-->
## Resumen

<!--en:3462b89d-->
La regresión softmax predice categorías discretas sin orden. Para ello, calcula un logit afín por clase, $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, y normaliza los logits para obtener las probabilidades $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$. Así divide el espacio de entrada en regiones de decisión que son poliedros convexos delimitados por hiperplanos. Como la función softmax solo depende de las diferencias entre pares de logits, $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$, es invariante ante desplazamientos uniformes de $\mathbf{o}$. Por la misma razón, cuando $q = 2$, el modelo se reduce a la regresión logística binaria. Maximizar la verosimilitud categórica de los valores objetivo one-hot $\mathbf{y}$ equivale a minimizar la pérdida de entropía cruzada $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$. Esta pérdida es convexa y, expresada en bits, proporciona una cota superior suave del error de clasificación cero-uno. Su gradiente respecto a los logits se reduce al residuo $\hat{\mathbf{y}} - \mathbf{y}$. Al dividir los logits por una temperatura $T > 0$, ajustamos la confianza de la predicción sin alterar la ordenación de las clases ni la exactitud. A temperaturas muy bajas, la probabilidad se concentra en las clases con logit máximo y, si solo hay una, la elección se vuelve determinista en el límite. A temperaturas muy altas, la distribución se aproxima a la uniforme.

<!--en:2294243a-->
## Ejercicios

<!--en:82caaca3-->
1. **Función softmax y sigmoide.** Según la :eqref:`eq_softmax_to_sigmoid`, la regresión logística equivale a la regresión softmax con dos clases una vez que se elimina un logit redundante. Un colega le entrega un modelo logístico ajustado, $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$, con $\hat\beta_0 = 2$ y $\hat\beta_1 = -1$.
    1. Caracterice todas las combinaciones de coeficientes $(w_1, b_1)$ y $(w_2, b_2)$ del modelo softmax de dos clases que producen las mismas predicciones que el modelo logístico para todo $x$. Identifique la combinación que satisface $o_2 \equiv 0$.
    1. Demuestre que, al aplicar el descenso de gradiente a la pérdida de entropía cruzada del modelo softmax de dos clases, las sumas $w_1 + w_2$ y $b_1 + b_2$ permanecen constantes. Suponga que el descenso de gradiente parte de $w_1 = w_2 = b_1 = b_2 = 0$ y que, con los datos de entrenamiento de su colega, converge a unos coeficientes que reproducen el modelo logístico. Determine a qué combinación de coeficientes converge.

    *Adaptado de James, Witten, Hastie y Tibshirani, [An Introduction to Statistical Learning](https://www.statlearning.com/), ejercicio 4.12.*

<!--en:727f8afa-->
1. **Hessiana de la pérdida en la regresión softmax.** Como en la :numref:`subsec_softmax_and_derivatives`, escriba la pérdida de entropía cruzada en función de los logits como $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$, con $g(\mathbf{o}) = \log \sum_k \exp(o_k)$.
    1. Calcule la hessiana $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$ y demuestre que no depende de $\mathbf{y}$.
    1. Sea $\mathbf{e}_Y$ el vector one-hot de una clase $Y$ extraída de la distribución $\mathrm{softmax}(\mathbf{o})$. Calcule la matriz de covarianza de $\mathbf{e}_Y$ y demuestre que coincide con la hessiana del paso anterior.
    1. Deduzca que $g$ es convexa y que la pérdida de entropía cruzada es convexa respecto a los logits.
   :exlabel:`ex_softmax-regression-hessian`

<!--en:9bc244ce-->
1. **Modelo de Bradley-Terry.** El [modelo de Bradley-Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) utiliza un modelo logístico para representar preferencias :cite:`Bradley.Terry.1952`. Suponga que una persona elige entre una manzana y una naranja. La función softmax aplicada a las puntuaciones $o_{\textrm{apple}}$ y $o_{\textrm{orange}}$ da las probabilidades de que elija una u otra fruta. Añada ahora la opción predeterminada de no elegir ninguna de las dos, con una puntuación fija $o_{\textrm{none}} = 0$.
    1. Determine si sumar la misma constante a $o_{\textrm{apple}}$ y a $o_{\textrm{orange}}$ cambia las probabilidades de elección. Considere primero el caso sin la opción predeterminada y luego el caso que la incluye. Deduzca qué puntuaciones se pueden determinar en cada modelo a partir de las elecciones observadas.
    1. Compare el cociente $P(\textrm{apple}) / P(\textrm{orange})$ con y sin la opción predeterminada. Describa una situación real en la que añadir esa opción cambiaría el cociente.

<!--en:7e67f4b0-->
1. **Log-sum-exp.** La función $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ corresponde a la forma log-sum-exp de la :numref:`subsec_softmax_and_derivatives` con dos argumentos. Su gradiente se obtiene al aplicar la función softmax a $(a, b)$.
    1. Demuestre que
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       con igualdad a la derecha si y solo si $a = b$. Demuestre también que la diferencia respecto a $\max(a, b)$ puede hacerse arbitrariamente pequeña. Como pista, tome $b = 0$ y $a \geq 0$ sin pérdida de generalidad.
    1. Demuestre que para todo $\lambda > 0$ se cumple
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       y deduzca que $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$ cuando $\lambda \to \infty$.
    1. Construya un mínimo suave análogo.
    1. Extienda la definición y ambas cotas a $q$ números. Demuestre que la diferencia respecto a $\max_i a_i$ es a lo sumo $\log q$.
   :exlabel:`ex_softmax-regression-realsoftmax`

<!--en:d05ef142-->
1. **Temperatura.** Sea $P = \mathrm{softmax}(\mathbf{o})$ y sea la distribución a temperatura $T$ igual a $\mathrm{softmax}(\mathbf{o}/T)$. Suponga que elige otra distribución $Q$ que satisface $Q(i) \propto P(i)^\alpha$ para $\alpha > 0$.
    1. ¿Qué valor de $\alpha$ corresponde a duplicar la temperatura? ¿Qué valor corresponde a reducirla a la mitad?
    1. Suponga que exactamente $s$ de los $q$ logits alcanzan el valor máximo. Halle el límite de $\mathrm{softmax}(\mathbf{o}/T)$ cuando $T \to 0$.
    1. Sea $\bar{o} = \frac{1}{q}\sum_j o_j$ la media de los logits. Demuestre que, para valores grandes de $T$, se cumple
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. El escalado por temperatura ajusta un único valor de $T$ al minimizar la entropía cruzada en un conjunto de datos reservados, con los logits del clasificador fijos. Demuestre que esta entropía cruzada es una función convexa de $\beta = 1/T$ y que, por tanto, el ajuste es un problema convexo de una sola variable. Como pista, use la convexidad de $g$ del ejercicio :exref:`ex_softmax-regression-hessian`.
   :exlabel:`ex_softmax-regression-temperature`

<!--en:16f1b8ea-->
1. **Datos separables.** ● Suponga que existen parámetros $(\mathbf{W}, \mathbf{b})$ con los que se clasifican correctamente y sin empates todos los ejemplos de entrenamiento. En cada ejemplo, el logit de la clase verdadera es estrictamente mayor que cada uno de los demás logits. Considere los parámetros reescalados $(c\mathbf{W}, c\mathbf{b})$ para $c > 0$.
    1. Demuestre que la pérdida de entropía cruzada de cada ejemplo de entrenamiento disminuye de forma estricta al aumentar $c$ y tiende a $0$ cuando $c \to \infty$.
    1. Deduzca que la pérdida de entrenamiento carece de minimizador y que, para toda sucesión de parámetros cuya pérdida de entrenamiento tiende a $0$, la sucesión de sus normas no está acotada.
    1. Añada a la pérdida de entrenamiento la penalización por decaimiento de pesos de la :numref:`sec_weight_decay`. Aplíquela tanto a los pesos como a los sesgos mediante el término $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ con $\lambda > 0$. Demuestre que la pérdida penalizada tiene un minimizador.
   :exlabel:`ex_softmax-regression-separable`

<!--en:8b1b1974-->
1. **Error cuadrático de las probabilidades.** Para ajustar las probabilidades predichas a la etiqueta one-hot, podríamos usar la pérdida cuadrática $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ en lugar de la entropía cruzada.
    1. Demuestre que las derivadas de la función softmax satisfacen $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$ y úselas para calcular el gradiente de la pérdida cuadrática respecto a los logits.
    1. Para dos clases, exprese ambas pérdidas en función del margen $m$ y calcule sus derivadas respecto a $m$. Demuestre que cuando $m \to -\infty$, es decir, cuando el modelo se equivoca con mucha confianza, la derivada de la pérdida cuadrática tiende a 0 y la de la entropía cruzada tiende a $-1$.
    1. Explique qué implica esta diferencia para un modelo que al inicio del entrenamiento hace predicciones erróneas con mucha confianza.

<!--en:737c4e99-->
1. [code] **Truco Gumbel-max.** ● Suponga que, para generar una etiqueta, se añade ruido independiente a cada logit y se elige la clase con la mayor puntuación tras la perturbación, $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$. El ruido gaussiano da lugar al modelo probit, cuyas probabilidades de clase, en general, carecen de forma cerrada. Otra distribución del ruido reproduce exactamente las probabilidades de la función softmax. Sean $\gamma_1, \ldots, \gamma_q$ muestras independientes e idénticamente distribuidas de la [distribución de Gumbel](https://en.wikipedia.org/wiki/Gumbel_distribution) estándar, cuya función de distribución acumulada es $P(\gamma \leq z) = \exp(-\exp(-z))$.
    1. Demuestre que $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$.
    1. Demuestre que $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$. Como pista, condicione la probabilidad al valor de $o_k + \gamma_k$ y use el cambio de variable $u = \exp(-z)$.
    1. Deduzca que, al cambiar la escala del ruido, $\gamma_i \mapsto T\gamma_i$, se obtienen muestras de $\mathrm{softmax}(\mathbf{o}/T)$.
    1. Verifique el resultado numéricamente. Para $\mathbf{o} = (1.0, 2.2, 0.3)$ y cada $T \in \{0.25, 1, 4\}$, extraiga $10^5$ muestras de $\operatorname{argmax}_i (o_i + T\gamma_i)$ y compruebe que las frecuencias de las etiquetas coinciden con $\mathrm{softmax}(\mathbf{o}/T)$ salvo por el error de Monte Carlo.
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

<!--en:50084103-->
[Discusiones](https://d2l.discourse.group/t/46)

<!--en:36f0b13e-->
Regresión softmax: modelos lineales para las probabilidades de las categorías<br>**codificación one-hot · logits afines · softmax · invariancia ante desplazamientos · entropía cruzada · gradiente $\hat{\mathbf{y}} - \mathbf{y}$ · temperatura**

<!--en:51e06648-->
::: {.slide title="Por qué falla la regresión escalar con categorías sin orden"}

<!--en:d152545d-->
[Motivación y limitaciones de la regresión escalar]{.kicker}

<!--en:030ddbb0-->
La regresión escalar continua falla de inmediato al clasificar fotos de ropa en $q = 10$ categorías sin orden:

<!--en:1e6a103a-->
- **Orden métrico arbitrario:** Una predicción de $\hat{y} = 5.5$ sitúa una foto a medio camino entre un abrigo ($5$) y una sandalia ($6$) e impone un orden numérico ficticio.

<!--en:1f91e0b4-->
- **Penalizaciones desproporcionadas del error cuadrático:** Con $\frac{1}{2}(\hat{y} - y)^2$, confundir una camiseta ($1$) con un botín ($10$) cuesta $(10 - 1)^2 = 81\times$ lo que cuesta confundirla con un pantalón ($2$).

<!--en:f8880c0c-->
- **Necesidad de distribuciones calibradas:** Las decisiones posteriores requieren un vector completo de probabilidades $\hat{\mathbf{y}} \in \Delta^q$ para las $q$ clases candidatas.

<!--en:cf1d8eda-->
::: {.slide title="Representación de categorías como distribuciones mediante codificación one-hot"}

<!--en:6aeaf080-->
[Representación del valor objetivo]{.kicker}

<!--en:7633bef6-->
Considerar una imagen de $2 \times 2$ en escala de grises. Sus cuatro características son los valores de los píxeles $(x_1, x_2, x_3, x_4)$ y hay $q = 3$ clases posibles: gato ($1$), gallina ($2$) y perro ($3$).

<!--en:8ff99205-->
- **Vector one-hot de la etiqueta:** Codificar la clase $y \in \{1, \ldots, q\}$ como un vector $\mathbf{y} \in \{0, 1\}^q$ con $y_y = 1$ y $0$ en las demás coordenadas: gato $(1, 0, 0)$, gallina $(0, 1, 0)$ y perro $(0, 0, 1)$.

<!--en:4014c6b7-->
- **Vértices simétricos del símplex:** La distancia euclidiana entre dos categorías distintas es siempre exactamente $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$. Así se elimina todo orden artificial.

<!--en:4dc9e57d-->
- **Convención de almacenamiento:** En las ecuaciones se usa el vector one-hot $\mathbf{y} \in \{0, 1\}^q$. En el código se guarda el índice entero $y \in \{0, \ldots, q-1\}$ en un espacio de $O(1)$.

<!--en:28932788-->
::: {.slide title="Una puntuación afín (logit) por clase candidata"}

<!--en:21279914-->
[La capa lineal]{.kicker}

<!--en:d750184d-->
En la regresión softmax, cada clase $j \in \{1, \ldots, q\}$ tiene su propio vector de pesos $\mathbf{w}_j \in \mathbb{R}^d$ y su propio sesgo $b_j \in \mathbb{R}$:

<!--en:a0a2f725-->
- **Puntuaciones de clase sin normalizar (logits):** Para la entrada $\mathbf{x} \in \mathbb{R}^d$, la clase $j$ recibe la puntuación afín $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$.

<!--en:db0b14f8-->
- **Forma matricial:** Al apilar las columnas $\mathbf{w}_j$ en la matriz $\mathbf{W} \in \mathbb{R}^{d \times q}$ y los sesgos en el vector $\mathbf{b} \in \mathbb{R}^q$, se obtiene
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$

<!--en:45cff44f-->
- **Número de parámetros:** Para una imagen de $2\times 2$ ($d=4, q=3$), el modelo usa $4\times 3 + 3 = 15$ parámetros. Para una imagen de Fashion-MNIST de $28\times 28$ ($d=784, q=10$), usa $7{,}840 + 10 = 7{,}850$ parámetros.

<!--en:051da6b3-->
::: {.slide title="Conversión de logits en probabilidades con el operador softmax"}

<!--en:2c199c46-->
[Normalización para obtener probabilidades]{.kicker}

<!--en:3cedb8df-->
El operador **softmax** calcula la exponencial de cada logit y divide cada resultado por la suma de todas las exponenciales:

<!--en:0b0aa5ec-->
- **Cálculo paso a paso:** Para los logits $\mathbf{o} = (1.0, 2.2, 0.3)$, las exponenciales redondeadas son $(2.72, 9.03, 1.35)$. Su suma, calculada antes del redondeo, es aproximadamente $13.09$. Al normalizarlas se obtiene $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$.

<!--en:16ee7dbc-->
- **Pertenencia al símplex y conservación del orden:** Para cada clase se cumple $\hat{y}_j \in (0, 1)$. Además, $\sum_j \hat{y}_j = 1$ y $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$.

<!--en:e1392bd8-->
::: {.slide title="Invariancia ante desplazamientos y logaritmo del cociente de probabilidades"}

<!--en:c0b4c506-->
[Propiedades estructurales de la función softmax]{.kicker}

<!--en:172408ed-->
Al sumar la misma constante a todos los logits, sus exponenciales adquieren un factor común que se cancela:

<!--en:0af42c52-->
- **La diferencia entre logits es el logaritmo del cociente de probabilidades:** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$. Con los logits de las clases «gallina» ($2.2$) y «gato» ($1.0$), la probabilidad de la primera es $e^{1.2} \approx 3.3\times$ la de la segunda.

<!--en:830d2ff2-->
- **Prevención del desbordamiento:** Al restar $c = \max_k o_k$, cada exponente queda $\le 0$. Así se evita el desbordamiento de la exponencial en `float32` ($o > 88.7$).

<!--en:fc9c5e25-->
::: {.slide title="Equivalencia entre la regresión softmax de dos clases y la regresión logística"}

<!--en:59cb1be9-->
[Relación con la clasificación binaria]{.kicker}

<!--en:295d155f-->
Cuando $q = 2$, por la invariancia ante desplazamientos, las dos probabilidades dependen solo de la diferencia escalar $o = o_1 - o_2$:

<!--en:4cd53c4e-->
- **Equivalencia con la sigmoide logística:** Aquí $\sigma(o) = (1 + e^{-o})^{-1}$ y $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$.

<!--en:5e011d26-->
- **Parametrización redundante:** Los parámetros $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ se reducen a un único vector de diferencias $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$. El logaritmo de las posibilidades (log-odds) es $o = \log(\hat{y}_1 / \hat{y}_2)$.

<!--en:b9f2713f-->
::: {.slide title="Vectorización de la función softmax para un minilote"}

<!--en:aea699a2-->
[Formulación matricial por lotes]{.kicker}

<!--en:05d61d2a-->
En el código se procesa un minilote de $n$ ejemplos con $d$ características mediante una sola operación GEMM y después se aplica la función softmax por filas:

<!--en:3db3eec2-->
- **Formas de los tensores:** Al multiplicar $\mathbf{X} \in \mathbb{R}^{n \times d}$ por $\mathbf{W} \in \mathbb{R}^{d \times q}$ y sumar $\mathbf{b} \in \mathbb{R}^{1 \times q}$ mediante broadcasting, se obtiene $\mathbf{O} \in \mathbb{R}^{n \times q}$.

<!--en:40a5e5f4-->
- **Normalización por filas:** Dividir las exponenciales de cada fila $i$ por su suma $\sum_{k=1}^q \exp(O_{ik})$ (`axis=1, keepdims=True`).

<!--en:eca08435-->
::: {.slide title="Geometría de las regiones de decisión de la regresión softmax"}

<!--en:a376ac07-->
[Fronteras de decisión lineales]{.kicker}

<!--en:2387ae60-->
Como la función softmax conserva el orden de los logits, la clase $j$ alcanza la puntuación máxima en los puntos donde $o_j \ge o_k$ para todo $k \neq j$:

<!--en:9a9bdfdf-->
- **Intersección de semiespacios:** Al sustituir los logits en la condición $o_j \ge o_k$, se obtiene $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$. Por tanto, cada región de decisión es un **poliedro convexo** de caras planas que resulta de la intersección de $q - 1$ semiespacios.

<!--en:fec20a2a-->
- **Frontera entre dos clases:** Las regiones de dos clases vecinas $j$ y $k$ se encuentran en el hiperplano donde sus logits coinciden ($o_j = o_k$).

<!--en:cf1fd0c7-->
- **Supuesto del modelo:** La competencia entre las salidas de la función softmax presupone clases *mutuamente excluyentes y sin orden* (en las tareas multietiqueta se usa una sigmoide binaria independiente por etiqueta).

<!--en:215f86e4-->
::: {.slide title="Pérdida de entropía cruzada a partir del principio de máxima verosimilitud"}

<!--en:8661b186-->
[Deducción probabilística de la pérdida]{.kicker}

<!--en:979f3d60-->
La log-verosimilitud negativa de observar la clase verdadera $y$ (vector one-hot $\mathbf{y} \in \{0, 1\}^q$) bajo el modelo $\hat{y}_j = P(y = j \mid \mathbf{x})$ es la **pérdida de entropía cruzada**:

<!--en:f5b7b7f0-->
- **Comportamiento en los extremos:** La pérdida cumple $l \to 0$ cuando $\hat{y}_y \to 1$ y tiende a $+\infty$ cuando $\hat{y}_y \to 0$. Así se penalizan con especial severidad las predicciones erróneas de alta confianza.

<!--en:e0363296-->
- **Cálculo paso a paso para $(0.21, 0.69, 0.10)$:** Si la clase verdadera es «gallina» ($y = 2$), la pérdida es $-\log 0.69 \approx 0.37\text{ nats}$. Si es «perro» ($y = 3$), la pérdida se multiplica por seis y alcanza $-\log 0.10 \approx 2.30\text{ nats}$.

<!--en:53e48b49-->
::: {.slide title="Por qué falla el error cuadrático con las probabilidades de la función softmax"}

<!--en:cf6aff1d-->
[Dificultad de optimización: desvanecimiento del gradiente ante errores graves]{.kicker}

<!--en:c06df28a-->
Al minimizar el error cuadrático $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ en las salidas de la función softmax, el aprendizaje se estanca cuando el modelo se equivoca con mucha confianza:

<!--en:430d20bf-->
- **Saturación de la matriz jacobiana de la función softmax:** La derivada $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ contiene el factor $\hat{y}_k$. Por tanto, cuando $\hat{y}_y \to 0$, las derivadas de la probabilidad de la clase verdadera respecto a los logits tienden a cero.

<!--en:0fe7cb75-->
- **El logaritmo cancela la exponencial en la entropía cruzada:** Con dos clases y margen $m = o_y - o_{\text{other}} \ll 0$, el gradiente de la pérdida cuadrática cumple $-2\sigma(m)(1-\sigma(m))^2 \to 0$. En cambio, el gradiente de la entropía cruzada cumple $-(1-\sigma(m)) \to -1$ y proporciona una señal correctora cuya magnitud tiende a uno.

<!--en:80ede376-->
::: {.slide title="Forma log-sum-exp y gradiente igual al residuo"}

<!--en:b583b4e5-->
[Deducción exacta del gradiente]{.kicker}

<!--en:e005eb53-->
La función **log-sum-exp** permite expresar la entropía cruzada directamente en función de los logits $\mathbf{o}$:

<!--en:7c84373d-->
Al derivar respecto a cada logit $o_j$, se obtiene el vector exacto de residuos, componente a componente:

<!--en:9da05788-->
- **Predicción menos observación:** Para la predicción $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ y la clase verdadera «gallina», con $\mathbf{y} = (0, 1, 0)$, el gradiente es $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$. Un paso de descenso de gradiente aumenta el logit de «gallina» y reduce el de cada clase rival en proporción a su probabilidad predicha.

<!--en:6e109b2e-->
::: {.slide title="Gradientes respecto a los pesos y convexidad global"}

<!--en:65b1925a-->
[Regla de la cadena para derivar respecto a los parámetros]{.kicker}

<!--en:d907fa48-->
Al retropropagar el gradiente a través de $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, se obtienen los gradientes de la pérdida del minilote respecto a los parámetros:

<!--en:690f32bf-->
- **Ajuste de las plantillas:** Para un solo ejemplo $\mathbf{x}$, la dirección de actualización $-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ desplaza la plantilla de la clase verdadera $\mathbf{w}_y$ en la dirección de $\mathbf{x}$ y las plantillas rivales $\mathbf{w}_{j \neq y}$ en la dirección opuesta.

<!--en:6533be40-->
- **Convexidad global:** La hessiana respecto a los logits, $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$, es la matriz de covarianza del vector one-hot de una clase extraída de una distribución categórica. Por tanto, $L(\mathbf{W}, \mathbf{b})$ es globalmente convexa.

<!--en:07b3daa1-->
::: {.slide title="Teoría de la información: sorpresa, entropía y divergencia KL"}

<!--en:aada7e2a-->
[Origen del nombre «entropía cruzada»]{.kicker}

<!--en:88616b71-->
En la teoría de la información de Shannon, la **sorpresa** de un suceso de probabilidad $p$ vale $-\log p$:

<!--en:fa1a23c8-->
- **Descomposición en la suma de entropía y divergencia KL:**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$

<!--en:6f00544a-->
- **Desigualdad de Gibbs ($D_{\mathrm{KL}} \ge 0$):** Como $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$, la entropía cruzada esperada alcanza su mínimo únicamente cuando las probabilidades predichas coinciden con la distribución condicional verdadera, $\hat{\mathbf{p}} = \mathbf{p}$ (regla de puntuación propia).

<!--en:6dd172eb-->
::: {.slide title="Entropía cruzada como sustituto suave del error cero-uno"}

<!--en:4912f6ba-->
[Exactitud frente a entrenamiento con una pérdida diferenciable]{.kicker}

<!--en:72cb2216-->
El **margen** de clasificación de un ejemplo se define como la diferencia entre el logit de la clase verdadera y el mayor de los logits de las demás clases, $m = o_y - \max_{j \neq y} o_j$:

<!--en:31c11dd5-->
- **El error cero-uno no es diferenciable:** El clasificador se equivoca si $m < 0$ y acierta si $m > 0$. La derivada de esta función escalón vale $0$ en todos los puntos donde existe, por lo que el gradiente no aporta ninguna señal de aprendizaje.

<!--en:011d2bcb-->
- **Cota superior convexa:** La entropía cruzada para dos clases, expresada en bits, $\log_2(1 + e^{-m})$, es una cota superior suave, estrictamente decreciente y convexa del error $0\text{--}1$.

<!--en:950c63bb-->
- **Pérdida mínima por error:** Cada ejemplo mal clasificado ($m \le 0$) aporta al menos $\log 2 \approx 0.693\text{ nats}$ ($1\text{ bit}$) a la pérdida de entropía cruzada.

<!--en:e9b79c77-->
::: {.slide title="Datos separables, pesos no acotados y temperatura"}

<!--en:e803cd61-->
[Confianza frente a fronteras de decisión]{.kicker}

<!--en:00b8df06-->
Como la entropía cruzada sigue disminuyendo para $m > 0$, al minimizarla se acercan las probabilidades predichas a $0$ o a $1$ incluso cuando el clasificador ya acierta en todos los ejemplos:

<!--en:48caf8af-->
- **Pesos que crecen sin límite con datos linealmente separables:** Supóngase que $(\mathbf{W}, \mathbf{b})$ clasifica correctamente todos los ejemplos de entrenamiento ($m^{(i)} > 0$). Con los parámetros $(c\mathbf{W}, c\mathbf{b})$, cuando $c \to \infty$ la pérdida tiende a $0$ sin que se desplace la frontera de decisión. Si todas las clases aparecen en los datos, el decaimiento de pesos ($\frac{\lambda}{2}\|\mathbf{W}\|_F^2$) garantiza que exista un minimizador finito.

<!--en:2ab1d826-->
- **Escalado por temperatura:** Al dividir los logits por $T > 0$ antes de aplicar la función softmax, se obtiene la distribución
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  que se concentra en las clases de logit máximo cuando $T \to 0$ y se aproxima a la distribución uniforme $(1/q, \ldots, 1/q)$ cuando $T \to \infty$. Se conservan tanto $\operatorname{argmax}_j o_j$ como la exactitud.

<!--en:a7ef2c68-->
::: {.slide title="Repaso de conceptos: invariancia de la función softmax y entropía cruzada"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:289f582b-->
Responder las tres preguntas a partir de las propiedades de la función softmax y de la entropía cruzada:

<!--en:f8c9cf28-->
1. **Invariancia ante desplazamientos:** Se tiene $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$ porque $e^2 \approx 7.39$. ¿Cuánto vale $\mathrm{softmax}(102, 100, 100)$? ¿Cuántas veces más probable es la clase $1$ que la clase $2$?

<!--en:99d4cc00-->
2. **Calibración fiel a las frecuencias observadas (desigualdad de Gibbs):** En un conjunto de imágenes ambiguas, la prenda es una camisa en el $60\%$ de los casos y una camiseta en el $40\%$. ¿Cuál de las dos predicciones constantes da una entropía cruzada esperada menor, $(0.6, 0.4)$ o $(0.9, 0.1)$?

<!--en:bd9181db-->
3. **Cota del error a partir de la pérdida:** Si un clasificador alcanza una pérdida media de entropía cruzada de $0.10\text{ nats}$ en $60{,}000$ imágenes de entrenamiento, ¿cuántas de esas imágenes puede clasificar mal como máximo?

<!--en:19bc6c25-->
**Respuestas:** **(1)** Al restar $100$ a cada logit, se obtiene $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$. El cociente entre las probabilidades de la primera clase y la segunda es $e^{102-100} = e^2 \approx 7.39$. **(2)** La predicción $(0.6, 0.4)$ da la entropía cruzada esperada mínima, $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$. Con $(0.9, 0.1)$, la entropía cruzada esperada sube a $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$. **(3)** La pérdida total es de $60{,}000 \times 0.10 = 6{,}000\text{ nats}$ y cada error ($m \le 0$) aporta al menos $\log 2 \approx 0.693\text{ nats}$. Al dividir la pérdida total por el logaritmo natural de dos y tomar la parte entera, se obtiene un máximo de 8656 errores. En la expresión $6{,}000 / 0.693 \approx 8{,}656$, el denominador se muestra redondeado. La cota equivale aproximadamente al $14.4\%$ de las imágenes.

<!--en:a25aa511-->
::: {.slide title="Resumen: conceptos clave de la regresión softmax"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:4a627f54-->
| Concepto | Forma matemática | Propiedad clave o función práctica |

<!--en:3096746b-->
| **Valor objetivo one-hot** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | La distancia entre dos clases distintas siempre es $\sqrt{2}$. Cada vector representa una distribución categórica válida |

<!--en:e01156b6-->
| **Logits afines por lotes** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ parámetros ($7{,}850$ en Fashion-MNIST). Cada frontera de decisión entre dos clases está contenida en un hiperplano |

<!--en:d4656ee0-->
| **Operador softmax** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | Conserva el orden ($\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$) y es invariante ante desplazamientos ($\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$) |

<!--en:7550af2d-->
| **Logaritmo del cociente de probabilidades y caso $q=2$** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | La diferencia entre dos logits es el logaritmo del cociente de sus probabilidades. Con 2 clases, la regresión softmax equivale a la regresión logística binaria |

<!--en:65d6bb54-->
| **Pérdida de entropía cruzada** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | Log-verosimilitud negativa, convexa en $(\mathbf{W}, \mathbf{b})$. En bits, es una cota superior del error $0\text{--}1$ (en nats, la pérdida es $\ge \log 2$ en cada error) |

<!--en:299a326f-->
| **Gradientes respecto a los logits y a los pesos** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | El gradiente respecto a los logits es la predicción menos el valor objetivo. Cuando el modelo se equivoca con mucha confianza, este gradiente no se desvanece, mientras que el del error cuadrático tiende a cero |

<!--en:76b48bf1-->
| **Escalado por temperatura** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | Ajusta la confianza sin cambiar la clase predicha. Cuando $T \to 0$, la probabilidad se concentra en las clases con logit máximo. Cuando $T \to \infty$, la distribución tiende a la uniforme |
