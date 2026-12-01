<!--en:daab1405-->
# Perceptrones multicapa

<!--en:b74a442d-->
En el :numref:`chap_classification`, la regresión softmax asignó una puntuación a cada categoría de prendas mediante una suma ponderada de los píxeles de entrada más un término de sesgo, $o_j = \sum_{i=1}^d x_i w_{ij} + b_j$. Esta forma lineal impone dos restricciones importantes:

<!--en:f0655a23-->
1. **Monotonía:** Al aumentar la característica $x_i$, el valor de $o_j$ aumenta si $w_{ij} > 0$ y disminuye si $w_{ij} < 0$. El sentido del cambio es siempre el mismo para un peso dado. Sin embargo, muchas relaciones reales no son monótonas. El riesgo para la salud aumenta cuando la temperatura corporal se aleja de $37^\circ\textrm{C}$ en *cualquiera de los dos sentidos*.

<!--en:e544564f-->
2. **Ausencia de interacciones entre características:** Si $x_i$ aumenta en una unidad, el cambio en $o_j$ es $w_{ij}$, sea cual sea el valor de las demás coordenadas. En una imagen, en cambio, el significado de un píxel brillante en $(13, 17)$ depende de si los píxeles vecinos forman el cuello de una prenda, una manga o la correa de un bolso.

<!--en:165d6340-->
La :numref:`fig_mdl-mlp-temperature-risk` ilustra el ejemplo de la temperatura corporal. La puntuación lineal que mejor se ajusta a los datos aumenta con la temperatura en todo el intervalo, por lo que asigna el menor riesgo de todos a un paciente con hipotermia.

<!--en:8b60c68f-->
![Riesgo para la salud en función de la temperatura corporal. El riesgo alcanza su mínimo cerca de $37^\circ\textrm{C}$ y aumenta a ambos lados, mientras que una puntuación lineal solo puede aumentar o disminuir. La línea discontinua representa el ajuste lineal por mínimos cuadrados en el intervalo mostrado.](../img/mdl-mlp-temperature-risk.svg)

<!--en:15108105-->
Un *perceptrón multicapa* (en inglés, multilayer perceptron, MLP) supera ambas limitaciones al incorporar una o más *capas ocultas* (en inglés, hidden layers). Estas capas transforman las entradas sin procesar en representaciones intermedias aprendidas. Cada capa oculta aplica primero una aplicación afín y después una *función de activación* no lineal. La capa de salida lineal produce la predicción final. En esta sección demostramos que ningún modelo lineal puede resolver el problema XOR de cuatro puntos. A continuación lo resolvemos explícitamente con dos unidades ocultas ReLU. También examinamos qué funciones pueden representar las redes poco profundas y las profundas, y comparamos las funciones de activación que se usan hoy en el aprendizaje profundo.

<!--en:4ea3043f-->
## Límites de los modelos lineales: el problema XOR

<!--en:bc5dfcbc-->
Para ver la interacción entre características bastan los cuatro vértices del cuadrado unitario. Sus pares de coordenadas forman el conjunto $\{0, 1\}^2$. La etiqueta de cada vértice se obtiene mediante la *disyunción exclusiva* (en inglés, exclusive-OR, XOR) de sus coordenadas. Así, $y = 1$ si y solo si *exactamente una* de las coordenadas vale $1$:

<!--en:72e5ed0e-->
Observemos cómo interactúan las coordenadas. Al cambiar $x_1$ de $0$ a $1$, aumenta $y$ cuando $x_2 = 0$, pero disminuye $y$ cuando $x_2 = 1$.

<!--en:d2974410-->
**Proposición.** Para cualesquiera $w_1, w_2, b \in \mathbb{R}$, la regla de decisión lineal «predecir la clase 1 si $w_1 x_1 + w_2 x_2 + b > 0$» clasifica incorrectamente al menos uno de los cuatro puntos de XOR.

<!--en:da2de205-->
**Demostración.** Por reducción al absurdo, supongamos que existen valores de $w_1, w_2, b$ para los que la regla clasifica correctamente los cuatro vértices. Los dos puntos de la clase 1, $(0, 1)$ y $(1, 0)$, exigen que se cumplan $w_2 + b > 0$ y $w_1 + b > 0$. Al sumar ambas desigualdades, obtenemos $w_1 + w_2 + 2b > 0$. Por su parte, los dos puntos de la clase 0, $(0, 0)$ y $(1, 1)$, exigen que se cumplan $b \leq 0$ y $w_1 + w_2 + b \leq 0$. Al sumarlas, obtenemos $w_1 + w_2 + 2b \leq 0$, una contradicción inmediata. $\blacksquare$

<!--en:a68fed3e-->
En términos geométricos, las dos diagonales del cuadrado unitario tienen el mismo punto medio, $(1/2, 1/2)$ (:numref:`fig_mdl-mlp-xor-diagonals`). En ese punto, el valor de cualquier función afín es igual a la media de sus valores en los extremos de cualquiera de las dos diagonales. Por tanto, ninguna recta puede separar las dos diagonales.

<!--en:615b49f2-->
![Los cuatro puntos de XOR con sus etiquetas de clase. Cada diagonal une los dos puntos de una clase y las dos diagonales se cruzan en $(1/2, 1/2)$, por lo que ninguna recta separa las clases.](../img/mdl-mlp-xor-diagonals.svg)

<!--en:042165d3-->
## Capas ocultas

<!--en:61903b5f-->
### El modelo

<!--en:11de8134-->
Para superar la linealidad, un MLP intercala una o más *capas ocultas* entre las características de entrada y la capa de salida (:numref:`fig_mlp`). Consideremos un minilote (en inglés, minibatch) con matriz de diseño $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n$ ejemplos, $d$ características de entrada). Si hay una sola capa oculta de anchura $h$, sus pesos son $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ y sus sesgos son $\mathbf{b}^{(1)} \in \mathbb{R}^h$. La capa de salida tiene pesos $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ y sesgos $\mathbf{b}^{(2)} \in \mathbb{R}^q$. El MLP de dos capas (una de ellas oculta) calcula

<!--en:10a4ad8a-->
donde los sesgos se suman a cada fila mediante broadcasting. La *función de activación* no lineal $\phi$ actúa elemento a elemento sobre las *preactivaciones* $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ para producir las *activaciones* ocultas $\mathbf{H} \in \mathbb{R}^{n \times h}$. El número de parámetros es $(d + 1)h + (h + 1)q$. En Fashion-MNIST ($d = 784, q = 10$), el MLP con una capa oculta de $h = 256$ unidades tiene $785 \times 256 + 257 \times 10 = 203{,}530$ parámetros, unas 26 veces los $7{,}850$ de la regresión softmax.

<!--en:016af59b-->
![Un MLP con 4 entradas, 1 capa oculta de 5 unidades ocultas y 3 salidas. Las dos capas con parámetros están totalmente conectadas.](../img/mlp.svg)

<!--en:b9cb8e41-->
### El papel de la no linealidad

<!--en:92f084c4-->
¿Por qué es esencial la activación no lineal $\phi$? Supongamos que omitimos $\phi$ (es decir, tomamos $\phi(z) = z$). Entonces $\mathbf{H} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$. Al sustituir $\mathbf{H}$ por esta expresión en la ecuación de salida, las dos capas se reducen de nuevo a una sola transformación afín:

<!--en:3dba74a7-->
Sin una no linealidad, por muchas capas totalmente conectadas que apilemos, la familia de funciones que podemos representar nunca supera la de una sola capa lineal. De hecho, si la anchura de alguna capa oculta es menor que $\min(d, q)$, la matriz $\mathbf{W}$ queda restringida a un rango bajo (véase el ejercicio :exref:`ex_mlp-linear-networks`). Si introducimos una no linealidad que actúe elemento a elemento, como la *unidad lineal rectificada* (en inglés, rectified linear unit, ReLU),

<!--en:627baa15-->
evitamos que las dos capas se reduzcan a una sola transformación afín.

<!--en:a8ea99a7-->
### Solución de XOR con dos unidades ReLU

<!--en:4329186c-->
Con activaciones ReLU, una capa oculta de solo $h = 2$ unidades basta para resolver XOR :cite:`Goodfellow.Bengio.Courville.2016`. Tomemos

<!--en:4ed0c703-->
Las dos unidades ocultas dependen de la suma de las coordenadas $s = x_1 + x_2$. La unidad 1 calcula $h_1 = \mathrm{ReLU}(s) = s$ y la unidad 2 calcula $h_2 = \mathrm{ReLU}(s - 1)$. Esta última se activa *solo* cuando $s = 2$ (en el punto $(1, 1)$). En ese punto, la expresión $o = h_1 - 2h_2$ resta $2$ y la salida vuelve a bajar a $0$:

<!--en:89b7f5f3-->
Veamos la geometría en la :numref:`fig_mdl-mlp-xor`. La capa oculta lleva *ambos* vértices de la clase 1, $(0, 1)$ y $(1, 0)$, al mismo punto del espacio oculto, $(1, 0)$. Así, la recta $h_1 - 2h_2 = 1/2$ del espacio oculto (derecha) delimita en el espacio de entrada (izquierda) la franja diagonal $1/2 < x_1 + x_2 < 3/2$, que no es un semiespacio.

<!--en:6615ddbc-->
![Solución de XOR con dos unidades ocultas ReLU. A la izquierda, en el espacio de entrada $(x_1, x_2)$, la red predice la clase 1 dentro de la franja diagonal $1/2 < x_1 + x_2 < 3/2$. A la derecha, en el espacio oculto $(h_1, h_2)$, los dos puntos de la clase 1 coinciden en $(1, 0)$ y una sola recta, $h_1 - 2h_2 = 1/2$, separa las clases.](../img/mdl-mlp-xor.svg)

<!--en:1495041a-->
### Redes más profundas

<!--en:f87c329f-->
En general, un MLP de $K$ capas apila $K - 1$ capas ocultas a partir de la entrada $\mathbf{H}^{(0)} = \mathbf{X}$,

<!--en:940dfe47-->
y construye así, por composición, una jerarquía de representaciones que va desde las entradas sin procesar hasta los logits de las clases.

<!--en:44232d7e-->
## Capacidad expresiva

<!--en:11613b98-->
### Aproximación universal

<!--en:5bdd0f99-->
¿Qué funciones puede representar una sola capa oculta ($K = 2$)? En la recta real ($d = 1$), cada unidad oculta ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ aporta una *función bisagra* (en inglés, hinge). A la izquierda de su nudo $t_j$, la función es constante. Al pasar a la derecha, su pendiente cambia en $a_j$ (:numref:`fig_mdl-mlp-uat-hinges`). La suma de $h$ bisagras y un término afín permite representar cualquier línea poligonal continua con $h$ nudos interiores. En un intervalo cerrado y acotado $[a, b]$, una línea poligonal con tramos suficientemente finos puede aproximar cualquier función continua con un error uniforme inferior a cualquier tolerancia $\epsilon > 0$ que fijemos. Por tanto, una sola capa oculta ReLU de anchura suficiente puede aproximar cualquier función continua de una variable en ese intervalo con la precisión que se desee.

<!--en:ec348c07-->
![Aproximación de una curva suave en un intervalo mediante una suma de funciones bisagra ReLU $a_j\,\mathrm{ReLU}(x - t_j)$, con una unidad oculta por cada cambio de pendiente.](../img/mdl-mlp-uat-hinges.svg)

<!--en:95678bcc-->
El *teorema de aproximación universal* generaliza este resultado a cualquier dimensión de entrada $d$. Un MLP con una sola capa oculta de anchura suficiente puede aproximar *cualquier* función continua en cualquier subconjunto compacto de $\mathbb{R}^d$ con un error uniforme tan pequeño como se desee. Basta usar *cualquier* función de activación $\phi$ continua y no polinómica :cite:`Cybenko.1989,Leshno.Lin.Pinkus.ea.1993`. En el ejercicio :exref:`ex_mlp-one-hidden-layer` se demuestra el resultado en dos dimensiones mediante funciones de cresta (en inglés, ridge functions) y el teorema de Stone-Weierstrass.

<!--en:ea3212a1-->
### Profundidad y plegado del espacio

<!--en:85c8124e-->
Si una sola capa oculta ya puede aproximar cualquier función continua, ¿por qué construir redes *profundas*? Porque la aproximación universal no indica *cuántas unidades* necesita una sola capa, y ese número puede crecer exponencialmente con $d$. Tampoco garantiza que el descenso de gradiente permita aprender o generalizar a partir de un conjunto finito de datos.

<!--en:8e740a37-->
Al *componer* aplicaciones que pliegan el espacio, una red profunda puede reducir exponencialmente el número de parámetros necesarios :cite:`Telgarsky.2016`. Consideremos la función tienda (en inglés, tent function) en el intervalo $[0, 1]$. Dos unidades ReLU calculan la función

<!--en:851128a6-->
que sube de $0$ a $1$ en $[0, 1/2]$ y vuelve a bajar a $0$ en $[1/2, 1]$ (:numref:`fig_mdl-mlp-depth-folding`). Al componer $g$ consigo misma, el intervalo $[0, 1]$ se pliega por la mitad en cada capa. Así, $g \circ g$ tiene $4$ tramos lineales y $g \circ g \circ g$ tiene $8$. La composición de $m$ copias de la función, $g^{\circ m}$, se calcula con $m$ capas ocultas de $2$ unidades ReLU cada una ($2m$ unidades en total) y produce una onda de diente de sierra con $2^m$ tramos lineales. Para representar esa misma onda de $2^m$ tramos con una *sola* capa oculta se necesitan al menos $2^m - 1$ unidades ocultas ($1{,}023$ unidades en una capa frente a $20$ repartidas en $10$ capas cuando $m = 10$).

<!--en:76aa9b96-->
![La composición de $m$ copias de la función tienda $g$ de dos unidades ReLU duplica el número de tramos lineales en cada capa. Así se obtienen $2^m$ tramos con solo $2m$ unidades ocultas.](../img/mdl-mlp-depth-folding.svg)

<!--en:675c3560-->
## Funciones de activación

<!--en:9cf309ab-->
Aunque casi cualquier función $\phi$ no polinómica basta para la aproximación universal, la optimización por descenso de gradiente depende en gran medida de la derivada $\phi'(z)$. Consideremos la unidad oculta $j$, con preactivación $z_j = \sum_i x_i w^{(1)}_{ij} + b^{(1)}_j$ y activación $h_j = \phi(z_j)$. Por la regla de la cadena, el gradiente de cada peso de entrada contiene como factor la pendiente local $\phi'(z_j)$:

<!--en:c0464431-->
Allí donde $\phi'(z_j) \approx 0$, el flujo del gradiente prácticamente se detiene. La :numref:`fig_mdl-mlp-activations` compara las cuatro funciones de activación principales y sus derivadas.

<!--en:9eff52d6-->
![Cuatro funciones de activación $\phi(z)$ (izquierda) y sus derivadas $\phi'(z)$ (derecha). Arriba aparecen ReLU y GELU. Abajo, la sigmoide y $\tanh$.](../img/mdl-mlp-activations.svg)

<!--en:9ac318dd-->
- **ReLU y ReLU con fuga:** La derivada de $\mathrm{ReLU}(z) = \max(z, 0)$ vale $1$ para $z > 0$ y $0$ para $z < 0$ (por convención, se toma $0$ en $z = 0$). Como la pendiente vale $1$ en todo el semieje positivo, las unidades ReLU activas nunca atenúan los gradientes a medida que crece $z$ :cite:`Nair.Hinton.2010,Glorot.Bordes.Bengio.2011`. Sin embargo, si los pesos cambian de modo que $z < 0$ para todas las entradas de entrenamiento, el gradiente de la unidad se anula de forma permanente. Esta unidad se denomina *ReLU muerta* (en inglés, dead ReLU). La *ReLU con fuga* (en inglés, leaky ReLU), $\max(z, \alpha z)$ con $\alpha \approx 0.01$, conserva una pequeña pendiente positiva para $z < 0$, de modo que las unidades inactivas pueden recuperarse.

<!--en:1a5fba5c-->
- **GELU y SiLU (Swish):** La *unidad lineal de error gaussiano* (en inglés, Gaussian error linear unit, GELU) se define como $\mathrm{GELU}(z) = z\,\Phi(z)$, donde $\Phi$ es la función de distribución de la normal estándar. Tanto GELU como $\mathrm{SiLU}(z) = z\,\sigma(z)$ suavizan el cambio brusco de pendiente de ReLU en el origen. Ambas pasan por $z = 0$ con pendiente $1/2$ y presentan un mínimo ligeramente negativo, que en el caso de GELU se sitúa cerca de $z \approx -0.75$. Ambas se usan como activaciones predeterminadas en los Transformers modernos :cite:`Hendrycks.Gimpel.2016`.

<!--en:841d5af1-->
- **Sigmoide y tangente hiperbólica:** La sigmoide logística $\sigma(z) = 1/(1 + e^{-z}) \in (0, 1)$ tiene derivada $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \leq 1/4$. La tangente hiperbólica $\tanh(z) = (1 - e^{-2z})/(1 + e^{-2z}) = 2\sigma(2z) - 1 \in (-1, 1)$ (ejercicio :exref:`ex_mlp-sigmoid-tanh`) está centrada en cero y tiene derivada $1 - \tanh^2(z) \leq 1$. Ambas funciones se saturan al acercarse a sus asíntotas horizontales ($\phi'(z) \to 0$) cuando $|z|$ supera el umbral de $\sim 3$. Al multiplicar las derivadas $\sigma'(z) \leq 1/4$ a lo largo de $K$ capas, se conserva como máximo una fracción $4^{-K}$ del gradiente por efecto de las activaciones. Analizaremos este *desvanecimiento del gradiente* (en inglés, vanishing gradients) en la :numref:`sec_numerical_stability`. En las arquitecturas recurrentes actuales, la sigmoide se usa principalmente en las *puertas* (en inglés, gates) para regular el paso de información, y $\tanh$ se usa para comprimir los valores del estado a un intervalo acotado (:numref:`chap_modern_rnn`).

<!--en:30ac03ff-->
## Resumen

<!--en:901c964b-->
Los modelos lineales son monótonos en cada coordenada y no pueden representar interacciones entre características como XOR. Los perceptrones multicapa superan ambas limitaciones al insertar capas ocultas $\mathbf{H}^{(k)} = \phi(\mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)})$ antes de la capa de salida lineal. Sin una activación no lineal $\phi$, las transformaciones afines apiladas se reducen a una sola aplicación afín. Una sola capa oculta de anchura suficiente, con cualquier función de activación continua no polinómica, puede aproximar cualquier función continua en un conjunto compacto. Por su parte, la composición de $m$ capas ocultas pliega el espacio repetidas veces y puede crear $2^m$ regiones lineales con $O(m)$ unidades. Para entradas positivas, la pendiente de las activaciones rectificadoras es unitaria en el caso de ReLU ($\max(z, 0)$) y se aproxima a la unidad en la cola positiva en el caso de GELU ($z\Phi(z)$). Así evitan en esa cola la saturación que atenúa los gradientes cuando atraviesan muchas capas de unidades sigmoides o de $\tanh$.

<!--en:2294243a-->
## Ejercicios

<!--en:6d21cc54-->
1. **Redes lineales.** Al apilar capas sin funciones de activación, se componen aplicaciones afines y se obtiene otra aplicación afín. Considere una red de este tipo con dimensión de entrada $d$, dimensión de salida $q$ y capas ocultas de anchuras $h_1, \ldots, h_{K-1}$. Demuestre que la red representa exactamente las aplicaciones afines $\mathbf{X}\mathbf{W} + \mathbf{b}$ cuya matriz de pesos $\mathbf{W}$ tiene rango a lo sumo $\min(h_1, \ldots, h_{K-1})$. Use este resultado para dar un ejemplo en el que añadir una capa oculta a un modelo lineal reduzca estrictamente la clase de funciones que puede representar.
   :exlabel:`ex_mlp-linear-networks`

<!--en:4e88943e-->
1. **XOR a mano.** La :numref:`fig_mdl-mlp-xor` muestra una red de dos unidades ReLU que calcula XOR al llevar las dos entradas de la clase 1 al mismo punto del espacio oculto.
    1. Encuentre pesos para una red de dos unidades ReLU que también calcule XOR, pero que lleve las dos entradas de la clase 1 a puntos *distintos* del espacio oculto. Compruebe el resultado con las cuatro entradas.
    1. Demuestre que ninguna red con una sola unidad oculta ReLU y una salida lineal clasifica correctamente los cuatro puntos de XOR, sea cual sea el umbral que se aplique a la salida.

<!--en:593b0620-->
1. **Sigmoide y tangente hiperbólica.** Estas dos funciones de compresión están estrechamente relacionadas.
    1. Demuestre que $\tanh(z) = 2\sigma(2z) - 1$.
    1. Demuestre que para cada MLP que usa la tangente hiperbólica en las capas ocultas existe un MLP de la misma arquitectura que usa la sigmoide en esas capas y calcula la misma función, y viceversa. Indique cómo cambian los pesos y los sesgos.
   :exlabel:`ex_mlp-sigmoid-tanh`

<!--en:14d854db-->
1. **Profundidad y tramos lineales.** ● En la recta real, una red con una sola capa oculta de $h$ unidades ReLU tiene a lo sumo $h + 1$ tramos lineales. En cambio, cada composición con la función tienda de dos unidades de la :numref:`fig_mdl-mlp-depth-folding` duplica el número de tramos. En este ejercicio, determine exactamente qué se gana con la profundidad en una red de tres unidades por capa.
    1. Considere tres unidades ocultas $\mathrm{ReLU}(w_j x + b_j)$ con pesos de entrada $w_1 = w_2 = 1$ y $w_3 = -1$ y con nudos $-b_j/w_j$ en $1/6$, $2/6$ y $4/6$. Elija los pesos y el sesgo de la capa de salida de modo que la salida $f$ de la red tome los valores $0, 1, 0, 1, 0$ en $x = 0, 1/6, 2/6, 4/6, 1$.
    1. Cuente los tramos lineales de $f \circ f$ en $[0, 1]$ y los de la composición de $m$ copias de la función, $f \circ \cdots \circ f$. A partir de cómo se pliega la gráfica al componer con $f$, explique por qué el número de tramos crece de forma multiplicativa en vez de aditiva con cada composición.
    1. Una red con $m$ capas ocultas de tres unidades cada una calcula la composición de $m$ copias de la función. ¿Cuántas unidades ocultas necesitaría una red con una sola capa oculta para representar la misma función? Compare el número de parámetros de ambas redes.

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    problema 4.8.*

<!--en:796303ed-->
1. **Basta una capa oculta.** ● En la recta real, una sola capa oculta aproxima una función continua mediante una línea poligonal con una función bisagra por nudo. En el plano no hay nudos que colocar y la demostración requiere otra idea. Se usan funciones que solo varían en una dirección.
    1. Sea $\psi$ una función continua en $\mathbb{R}$ y sea $\mathbf{w} \in \mathbb{R}^2$. Demuestre que una sola capa oculta aproxima la *función de cresta* $\psi(\mathbf{w}^\top \mathbf{x})$ de manera uniforme en cualquier subconjunto compacto del plano. Esta función es constante en cada recta ortogonal a $\mathbf{w}$.
    1. El teorema de Stone-Weierstrass afirma lo siguiente. Sea una familia de funciones continuas definidas en un conjunto compacto, cerrada bajo sumas, productos y multiplicación por escalares. Suponga que la familia contiene las funciones constantes y que, para cada par de puntos distintos, contiene una función que toma valores distintos en esos puntos. Entonces toda función continua en el compacto es el límite uniforme de una sucesión de funciones de la familia. Demuestre que las combinaciones lineales finitas de $\cos(\boldsymbol{\omega}^\top \mathbf{x})$ y $\sin(\boldsymbol{\omega}^\top \mathbf{x})$, con $\boldsymbol{\omega} \in \mathbb{R}^2$, forman una familia de este tipo.
    1. Concluya que una sola capa oculta aproxima cualquier función continua en un subconjunto compacto del plano.
   :exlabel:`ex_mlp-one-hidden-layer`

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap4.html),
    capítulo 4.*

<!--en:5eb13fea-->
[Discusiones](https://d2l.discourse.group/t/90)

<!--en:28d2bc2f-->
[Discusiones](https://d2l.discourse.group/t/91)

<!--en:efa9eb92-->
[Discusiones](https://d2l.discourse.group/t/226)

<!--en:69a8331d-->
[Discusiones](https://d2l.discourse.group/t/17984)

<!--en:f744bb21-->
Perceptrones multicapa: capas ocultas y no linealidad<br>**XOR e interacciones entre características · representaciones ocultas · aproximación universal · plegado del espacio con la profundidad · derivadas de las funciones de activación**

<!--en:a72d7daf-->
::: {.slide title="Dos limitaciones estructurales de los modelos lineales"}

<!--en:777ade46-->
[Por qué falla la linealidad]{.kicker}

<!--en:5cf723dc-->
- **Monotonía en cada coordenada:** Al aumentar la característica $x_i$, la puntuación $o_j = \sum_i x_i w_{ij} + b_j$ nunca invierte su sentido de variación. En cambio, el riesgo para la salud aumenta cuando la temperatura corporal se aleja de $37^\circ\textrm{C}$ en *cualquiera de los dos sentidos*.

<!--en:1530da0d-->
- **Ausencia de interacciones entre características:** Si $x_i$ aumenta en $1$, el cambio en $o_j$ es $w_{ij}$, independientemente del valor de las demás características. En cambio, el significado de un píxel brillante depende de si los píxeles vecinos forman el cuello de una prenda o una manga.

<!--en:40147df7-->
- **Características intermedias aprendidas:** Con $d = 784$ píxeles, es inviable enumerar a mano las interacciones entre varios píxeles. Las capas ocultas las aprenden directamente de los datos.

<!--en:6df5945f-->
::: {.slide title="El problema XOR: cuatro puntos que ninguna recta puede separar por clases"}

<!--en:76b62535-->
[Interacciones entre características]{.kicker}

<!--en:1a53cc02-->
- **Cambio de sentido en $\{0, 1\}^2$:** Al pasar $x_1$ de $0$ a $1$, *aumenta* el valor de $y = x_1 \oplus x_2$ si $x_2 = 0$, pero *disminuye* el valor de $y$ si $x_2 = 1$.

<!--en:55d8e2ec-->
- **Demostración algebraica de la imposibilidad:** Asignar la clase $1$ a $(0, 1), (1, 0)$ exige que $w_1 + w_2 + 2b > 0$. Asignar la clase $0$ a $(0, 0), (1, 1)$ exige que $w_1 + w_2 + 2b \le 0$, lo que da una contradicción. $\blacksquare$

<!--en:17e81d52-->
- **Punto medio común de las diagonales:** Las dos diagonales se cruzan en $(1/2, 1/2)$, por lo que todo clasificador lineal clasifica mal al menos un vértice.

<!--en:45b028ee-->
::: {.slide title="Capas ocultas: aplicaciones afines seguidas de una no linealidad"}

<!--en:ee7c2c3b-->
[Arquitectura del MLP]{.kicker}

<!--en:b55afcd2-->
Un MLP supera las limitaciones de la linealidad al insertar una o más *capas ocultas* antes de la capa de salida. Estas capas transforman un minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$ en representaciones aprendidas $\mathbf{H} \in \mathbb{R}^{n \times h}$:

<!--en:f3394ccd-->
- **Parámetros de la primera capa:** Con la matriz de pesos $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$ y el vector de sesgos $\mathbf{b}^{(1)} \in \mathbb{R}^h$, que se suma a cada fila, se calculan las preactivaciones $\mathbf{Z} \in \mathbb{R}^{n \times h}$.

<!--en:2975f9f5-->
- **Activación elemento a elemento $\phi$:** Aplica a cada elemento una no linealidad escalar, como $\mathrm{ReLU}(z) = \max(z, 0)$.

<!--en:892ac331-->
- **Capa de salida:** Con la matriz de pesos $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ y el vector de sesgos $\mathbf{b}^{(2)} \in \mathbb{R}^q$, la capa transforma las características ocultas $\mathbf{H}$ en la matriz de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$, con una columna por clase.

<!--en:d4744a44-->
::: {.slide title="Por qué las capas lineales apiladas sin φ se reducen a una sola"}

<!--en:592b0463-->
[El papel de la no linealidad]{.kicker}

<!--en:519ca1dc-->
- **Sin aumento de la capacidad expresiva:** Sin $\phi$, apilar cualquier número de capas lineales equivale a una sola aplicación afín con una matriz de pesos de $d \times q$. Esta aplicación tampoco puede resolver XOR.

<!--en:0c358352-->
- **Cuello de botella de rango bajo:** Si $h_k < \min(d, q)$, entonces $\mathrm{rank}(\mathbf{W}) \le h_k$. Esta cota *reduce* la clase de modelos lineales a un subconjunto propio.

<!--en:2c1b984d-->
- **La no linealidad impide reagrupar los productos:** Aplicar $\mathrm{ReLU}(z) = \max(z, 0)$ elemento a elemento impide reescribir $\mathrm{ReLU}(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}$ como $\mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)})$.

<!--en:37bf730c-->
::: {.slide title="Solución explícita de XOR con dos unidades ocultas ReLU"}

<!--en:d9f29e36-->
[Ejemplo constructivo]{.kicker}

<!--en:3ca8bbe7-->
Con $h = 2$ unidades ocultas ReLU se puede resolver XOR en forma cerrada. Ambas unidades reciben la suma de las coordenadas $s = x_1 + x_2$, con umbrales en $0$ y $1$, respectivamente:

<!--en:00930b57-->
- **Unidad 1 ($h_1 = \mathrm{ReLU}(x_1 + x_2)$):** Devuelve la suma $s \in \{0, 1, 2\}$ en cada uno de los cuatro vértices.

<!--en:0c635cba-->
- **Unidad 2 ($h_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$):** Vale $0$ en $(0, 0), (0, 1), (1, 0)$ y se activa ($h_2 = 1$) *solo* en $(1, 1)$. Por eso, la salida $o = h_1 - 2h_2$ resta $2$ en $(1, 1)$ y vuelve a $0$.

<!--en:bb3c51a6-->
::: {.slide title="Pesos alternativos para XOR y límites de una sola unidad"}

<!--en:eab2b661-->
[Ejemplo constructivo · Unicidad]{.kicker}

<!--en:32fd6f9a-->
- **Puntos distintos en el espacio oculto:** Con $h_1 = \mathrm{ReLU}(x_1 - x_2)$ y $h_2 = \mathrm{ReLU}(x_2 - x_1)$, los vértices de la clase 1 conservan sus coordenadas según $(1, 0) \mapsto (1, 0)$ y $(0, 1) \mapsto (0, 1)$. Los dos vértices de la clase 0, $(0, 0)$ y $(1, 1)$, pasan al mismo punto $(0, 0)$. Así, $o = h_1 + h_2$ resuelve XOR.

<!--en:a0d650b2-->
- **Por qué una sola unidad oculta ReLU no puede resolver XOR:** Una unidad $h_1 = \mathrm{ReLU}(w_1 x_1 + w_2 x_2 + b)$ es monótona en la dirección $(w_1, w_2)$ y solo puede delimitar un semiespacio. Por tanto, la condición mínima es $h \ge 2$.

<!--en:c1a071b6-->
::: {.slide title="Geometría de XOR: plegado del espacio para separar las clases con una recta"}

<!--en:5630e7d3-->
[Aprendizaje de representaciones]{.kicker}

<!--en:3caa76ff-->
La comparación entre el espacio de entrada $(x_1, x_2)$ y el espacio oculto $(h_1, h_2)$ muestra cómo la capa oculta transforma los puntos de XOR para que una recta pueda separar las clases:

<!--en:7691ec0c-->
- **Espacio de entrada (izquierda):** La red delimita la franja diagonal $1/2 < x_1 + x_2 < 3/2$ mediante la intersección de dos semiespacios.

<!--en:b5591653-->
- **Espacio oculto (derecha):** La aplicación $(x_1, x_2) \mapsto (h_1, h_2)$ pliega el cuadrado unitario a lo largo de la recta $x_1 + x_2 = 1$ y lleva *ambos* vértices de la clase 1, $(0, 1)$ y $(1, 0)$, al mismo punto del espacio oculto, $(1, 0)$.

<!--en:3ece3ca8-->
- **Lectura lineal:** En el espacio oculto, basta una recta, $h_1 - 2h_2 = 1/2$, para separar la clase $1$ de la clase $0$.

<!--en:5838a916-->
::: {.slide title="Crecimiento del número de parámetros y jerarquías de composición en redes profundas"}

<!--en:fafe39f2-->
[De 2 capas a K capas]{.kicker}

<!--en:1558fef5-->
- **Número de parámetros con 1 capa oculta:** En general, el modelo tiene $(d + 1)h + (h + 1)q = dh + h + hq + q$ parámetros y requiere $dh + hq$ operaciones de multiplicación y suma por ejemplo.

<!--en:c306c86e-->
- **Predominio de la primera capa en Fashion-MNIST ($d = 784, h = 256, q = 10$):** Los pesos y sesgos $\mathbf{W}^{(1)}, \mathbf{b}^{(1)}$ reúnen $785 \times 256 = 200{,}960$ de los $203{,}530$ parámetros, casi el $99\%$ del total.

<!--en:bfd7bde0-->
- **Segunda capa oculta ($256 \to 256$):** Añade $257 \times 256 = 65{,}792$ parámetros ($269{,}322$ en total).

<!--en:75d00da2-->
::: {.slide title="Aproximación universal en 1D mediante una suma de funciones bisagra ReLU"}

<!--en:6f77220b-->
[Capacidad expresiva · Anchura]{.kicker}

<!--en:6ba146f7-->
¿Qué funciones puede representar una sola capa oculta ($K = 2$)? En la recta real ($d = 1$), cada unidad ReLU $a_j\,\mathrm{ReLU}(x - t_j)$ actúa como una *función bisagra* con nudo en $t_j$:

<!--en:7a38b314-->
- **Líneas poligonales:** La unidad $j$ vale $0$ para $x \le t_j$ y modifica la pendiente total en $a_j$ para $x > t_j$. Con la suma de $h$ funciones bisagra, un sesgo de salida y un término lineal para la pendiente inicial, se obtiene *cualquier* línea poligonal continua con $h$ nudos interiores ($h + 1$ segmentos rectos).

<!--en:a63f14d0-->
- **Aproximación uniforme en $[a, b]$:** Con una línea poligonal de tramos suficientemente cortos se puede aproximar cualquier función continua en un intervalo cerrado y acotado con un error inferior a cualquier $\epsilon > 0$ dado. Por tanto, en ese intervalo basta una sola capa ReLU de anchura suficiente para aproximar cualquier función continua de una variable.

<!--en:1d80d496-->
::: {.slide title="El teorema de aproximación universal y sus límites"}

<!--en:f067cafb-->
[Capacidad expresiva · Garantías frente a la realidad]{.kicker}

<!--en:5d6319af-->
- **Aproximación universal (Cybenko, 1989 y Leshno et al., 1993):** Dadas una activación $\phi$ continua no polinómica y una función $f$ continua en un conjunto compacto $K \subset \mathbb{R}^d$, se puede fijar cualquier tolerancia positiva. Para esa tolerancia existe un MLP de una sola capa oculta cuya salida $g(\mathbf{x}) = \sum_{j=1}^h v_j\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ satisface $\sup_{\mathbf{x} \in K}|f(\mathbf{x}) - g(\mathbf{x})| < \epsilon$.

<!--en:14428f82-->
- **Crecimiento exponencial de la anchura:** Aproximar funciones oscilantes en $\mathbb{R}^d$ con una sola capa oculta puede requerir $h = \Omega(\epsilon^{-d})$ unidades.

<!--en:ef37f232-->
- **Sin garantía de aprendizaje:** El teorema demuestra que *existen* pesos adecuados. No garantiza que el SGD los encuentre ni que el modelo generalice a partir de una muestra finita.

<!--en:99e8375d-->
::: {.slide title="Por qué importa la profundidad: la composición de pliegues multiplica los tramos"}

<!--en:4cf6aebb-->
[Capacidad expresiva · Eficiencia de las redes profundas]{.kicker}

<!--en:4dbd856f-->
Al añadir unidades a una *sola* capa oculta, las bisagras se incorporan de una en una ($h + 1$ tramos lineales). Al apilar capas, se *componen* aplicaciones que pliegan el espacio y se **multiplica** el número de tramos lineales (Telgarsky, 2016):

<!--en:9e3085d6-->
- **Función tienda con 2 unidades ReLU:** En $[0, 1]$, dos unidades ReLU calculan la función tienda simétrica
  $$g(z) = 2\,\mathrm{ReLU}(z) - 4\,\mathrm{ReLU}(z - 1/2)$$

<!--en:34bd0548-->
- **Crecimiento exponencial con la profundidad:** Cada composición con $g$ pliega $[0, 1]$ por la mitad y duplica el número de tramos lineales. Así, $g^{\circ m}$ tiene $2^m$ tramos lineales con solo $m$ capas ocultas de $2$ unidades cada una ($2m$ unidades en total).

<!--en:811c3435-->
- **10 capas frente a 1 capa:** Para $m = 10$, una red profunda de $20$ unidades ReLU produce $2^{10} = 1{,}024$ tramos. Representar la misma función con una sola capa oculta requiere al menos $2^{10} - 1 = 1{,}023$ unidades.

<!--en:46b23265-->
::: {.slide title="Funciones de activación y flujo del gradiente"}

<!--en:59a66cec-->
[Funciones de activación · Panorama general]{.kicker}

<!--en:8c5f46ca-->
Aunque cualquier activación $\phi$ continua no polinómica basta para la aproximación universal, el entrenamiento por descenso de gradiente depende de la derivada $\phi'(z)$. Por la regla de la cadena, esta derivada aparece como factor en el gradiente de cada peso de entrada:

<!--en:83ad9e2c-->
- **Activaciones rectificadoras (arriba):** ReLU mantiene una pendiente de $1$ para preactivaciones positivas y GELU mantiene una pendiente cercana a $1$ cuando $z \gtrsim 1$. Así, los gradientes pueden atravesar muchas capas sin atenuarse.

<!--en:0eb4ee53-->
- **Activaciones de compresión (abajo):** La sigmoide y $\tanh$ comprimen $\mathbb{R}$ en intervalos acotados. En ambas colas, las activaciones se saturan y sus derivadas tienden a cero, $\phi'(z) \to 0$ ($|z| \gtrsim 3$).

<!--en:c948752f-->
::: {.slide title="Activaciones rectificadoras: ReLU, ReLU con fuga y GELU"}

<!--en:51bfab6e-->
[Funciones de activación · Sin saturación]{.kicker}

<!--en:0eb29c6f-->
Las redes profundas modernas suelen usar no linealidades rectificadoras en las capas ocultas porque estas funciones nunca se saturan con entradas positivas.

<!--en:4c46b30a-->
- **ReLU ($\mathrm{ReLU}(z) = \max(z, 0)$):** Su derivada vale $1$ para $z > 0$ y $0$ para $z < 0$ (por convención, $0$ en $z = 0$). Basta una comparación para evaluar la función. Las unidades activas transmiten los gradientes sin atenuarlos.

<!--en:a3affb0c-->
- **Unidades ReLU muertas y ReLU con fuga:** Un paso de gradiente grande puede cambiar los pesos de una unidad de modo que $z_j < 0$ en *todos* los ejemplos de entrenamiento. Mientras se mantenga esa condición, la derivada $\phi'(z_j) = 0$ anula los gradientes de sus pesos y la unidad puede quedar inactiva de forma permanente. La *ReLU con fuga*, $\max(z, \alpha z)$ con $\alpha \approx 0.01$, conserva una pequeña pendiente positiva en el semieje negativo. Así, la unidad puede volver a activarse.

<!--en:f2e3aa81-->
- **GELU ($z\,\Phi(z)$) y SiLU ($z\,\sigma(z)$):** Multiplican $z$ por la función de distribución de la normal estándar $\Phi(z)$ o por la sigmoide logística $\sigma(z)$, respectivamente. Ambas suavizan el cambio brusco de pendiente de ReLU en $z = 0$ (donde $\mathrm{GELU}'(0) = 1/2$). GELU presenta un mínimo ligeramente negativo cerca de $z \approx -0.75$. Ambas son habituales en los Transformers modernos.

<!--en:78491279-->
::: {.slide title="Activaciones de compresión: sigmoide, tangente hiperbólica y saturación"}

<!--en:2555b79b-->
[Funciones de activación · Puertas acotadas]{.kicker}

<!--en:00deba3d-->
Las redes neuronales clásicas usaban curvas suaves en forma de S que comprimen $\mathbb{R}$ en $(0, 1)$ o en $(-1, 1)$. Con estas activaciones, los gradientes se atenúan mucho al atravesar numerosas capas.

<!--en:b3822f9b-->
- **Sigmoide logística:** La función $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ tiene derivada $\sigma'(z) = \sigma(z)(1 - \sigma(z)) \le 1/4$, que alcanza su máximo en $z = 0$. Incluso cerca de $z = 0$, al apilar $K = 10$ capas sigmoides se conserva como máximo una fracción $4^{-10} \approx 10^{-6}$ del gradiente por efecto de las activaciones.

<!--en:88fc9e3c-->
- **Tangente hiperbólica:** La función $\tanh(z) = \frac{1 - e^{-2z}}{1 + e^{-2z}} = 2\sigma(2z) - 1 \in (-1, 1)$ está centrada en cero. Su derivada es $1 - \tanh^2(z) \le 1$ y alcanza la unidad en $z = 0$. Así se evita el factor de atenuación de $1/4$ cerca del origen.

<!--en:c1458931-->
- **Saturación en las colas para $|z| = 4$:** En $z = \pm 4$, las derivadas valen $\sigma'(\pm 4) \approx 0.018$ y $\tanh'(\pm 4) \approx 0.0013$. En ambos casos, la reducción porcentual del gradiente es $>98\%$. Hoy, $\sigma$ se usa para producir probabilidades y controlar *puertas* multiplicativas en las LSTM y las GRU. En estas redes, $\tanh$ acota los valores candidatos del estado recurrente. Ambas funciones son menos habituales como activaciones de las capas ocultas profundas.

<!--en:5f9e5edd-->
::: {.slide title="Comparación cuantitativa de las derivadas de las funciones de activación"}

<!--en:3962e33b-->
[Funciones de activación · Comparación directa]{.kicker}

<!--en:c1c560ad-->
- **Cola positiva ($z = +4$):** ReLU y ReLU con fuga tienen pendiente unitaria ($\phi'(+4) = 1.000$). La pendiente de GELU es casi unitaria. Con las pendientes de la sigmoide ($0.018$) y de $\tanh$ ($0.0013$), la reducción porcentual del gradiente es $>98\%$.

<!--en:0a999595-->
- **Origen ($z = 0$):** El valor máximo de la derivada de la sigmoide es $\sigma'(0) = 0.25$ (contracción del gradiente por un factor de $4\times$ en cada capa, incluso sin saturación). En las otras dos funciones, $\tanh'(0) = 1.00$ y $\mathrm{GELU}'(0) = 0.50$.

<!--en:675eeaad-->
- **Cola negativa ($z = -4$):** La derivada de ReLU vale $0$ (la unidad está muerta si $z < 0$ para todas las entradas). La ReLU con fuga conserva una pendiente de $0.01$, que permite que la unidad se recupere.

<!--en:a448b9bb-->
::: {.slide title="Repaso de conceptos: parámetros, tramos lineales y fracción del gradiente que se conserva"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:cb0b984a-->
Tres cálculos breves para comprobar cuánto se sabe sobre el funcionamiento de los MLP:

<!--en:e9dbe500-->
1. **Número de parámetros con dos capas ocultas:** En Fashion-MNIST ($d = 784, q = 10$), ¿cuántos parámetros tiene en total un MLP con dos capas ocultas de anchura $256$ ($784 \to 256 \to 256 \to 10$, con sesgos)? ¿Qué ocurre si se eliminan todas las funciones de activación $\phi$?

<!--en:ea5b00c8-->
2. **Tramos lineales según la profundidad y la anchura:** Si la entrada y la salida son unidimensionales, ¿cuántos tramos lineales pueden generar $12$ unidades ReLU en $1$ capa oculta de $12$ unidades? ¿Y en $6$ capas ocultas de $2$ unidades cada una?

<!--en:1a9521bd-->
3. **Producto de las pendientes de 5 capas:** En una cadena de $5$ unidades ocultas con pesos unitarios ($w = 1$), ¿qué fracción del gradiente entrante se conserva si todas las unidades usan la sigmoide con $z = 0$? ¿Y si todas usan ReLU con $z = 4$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a352614e-->
1. **Parámetros:** $785 \times 256 + 257 \times 256 + 257 \times 10 = 200{,}960 + 65{,}792 + 2{,}570 = 269{,}322$. Sin $\phi$, toda la red se reduce a una sola aplicación afín con una matriz de pesos de $784 \times 10$ ($7{,}850$ parámetros efectivos).

<!--en:b14b19c9-->
2. **Tramos:** Una capa de $12$ unidades produce como máximo $12 + 1 = 13$ tramos. Con $6$ capas de $2$ unidades, la composición $g^{\circ 6}$ produce $2^6 = 64$ tramos.

<!--en:3625fc60-->
3. **Fracción del gradiente que se conserva:** Con la sigmoide en $z = 0$ se conserva $(1/4)^5 = 1/1024 \approx 0.1\%$ del gradiente. Con ReLU en $z = 4$ se conserva $1^5 = 100\%$.

<!--en:c8be603c-->
::: {.slide title="Resumen de los perceptrones multicapa y las funciones de activación"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:e933cf29-->
| Concepto u operación | Forma matemática | Propiedad clave o complejidad | Papel en el aprendizaje profundo |

<!--en:04c2e87e-->
| **MLP con 1 capa oculta** | $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$ | $(d + 1)h + (h + 1)q$ parámetros | Aprende interacciones no lineales entre características (p. ej., en XOR o en partes de una imagen) |

<!--en:34ab9199-->
| **Reducción a una sola capa lineal ($\phi = \mathrm{id}$)** | $\mathbf{O} = \mathbf{X}(\mathbf{W}^{(1)}\mathbf{W}^{(2)}) + \mathbf{b}$ | Rango $\le \min(d, h, q)$ | Una capa oculta necesita una no linealidad $\phi$ para ampliar la clase de funciones que puede representar la red |

<!--en:a6318691-->
| **Aproximación universal** | $\sum_{j=1}^h v_j\,\phi(\mathbf{w}_j^\top\mathbf{x} + b_j) + b^{(2)}$ | Aproxima cualquier función $f$ continua en un conjunto compacto $K \subset \mathbb{R}^d$ | Garantiza que existe una aproximación con $K = 2$ capas, aunque la anchura $h$ puede crecer como $\Omega(\epsilon^{-d})$ |

<!--en:bc7e9144-->
| **Plegado del espacio con la profundidad** | $g^{\circ m}(z)$ con la función tienda $g$ de 2 unidades ReLU | $2^m$ tramos con $2m$ unidades ($O(m)$ frente a $O(2^m)$) | Explica por qué las composiciones profundas pueden reducir exponencialmente el número de parámetros necesarios |

<!--en:6e74a524-->
| **ReLU / GELU** | $\max(z, 0)$ / $z\,\Phi(z)$ | $\phi'(z) = 1$ para $z \gg 0$ y $\phi'(z) = 0$ para $z \ll 0$ (valores exactos para ReLU y asintóticos para GELU) | Activaciones predeterminadas de las capas ocultas. Evitan la saturación en la cola positiva |

<!--en:45b6af7f-->
| **Sigmoide / tangente hiperbólica** | $\frac{1}{1+e^{-z}}$ / $2\sigma(2z) - 1$ | $\sigma'(0) = 1/4$, $\tanh'(0) = 1$ y $\phi'(\pm 4) < 0.02$ | Puertas acotadas, probabilidades binarias y compresión del estado recurrente a un intervalo acotado |
