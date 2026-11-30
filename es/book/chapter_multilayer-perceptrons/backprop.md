<!--en:dfe88535-->
# Retropropagación

<!--en:93f840b7-->
En la :numref:`sec_mlp-implementation` entrenamos los $203{,}530$ parámetros del perceptrón multicapa (en inglés, multilayer perceptron, MLP) para Fashion-MNIST sin escribir a mano una sola derivada. La diferenciación automática calculó todos los gradientes. En la :numref:`sec_autograd` vimos el principio general. La diferenciación automática en modo inverso registra la pasada hacia adelante (en inglés, forward pass) como un grafo computacional y, a partir de la pérdida escalar, aplica la regla de la cadena en sentido inverso.

<!--en:3c8bfbcf-->
En esta sección veremos cómo funciona ese cálculo en los perceptrones multicapa. Para un MLP completo bastan **tres reglas locales de cálculo matricial**, una para la multiplicación de matrices, otra para la suma de sesgo con broadcasting y otra para la activación elemento a elemento. Al examinarlas podremos responder tres preguntas fundamentales de ingeniería:

<!--en:6130e6f7-->
1. ¿Cómo puede una sola pasada hacia atrás (en inglés, backward pass) calcular cientos de miles de derivadas parciales con un costo aritmético de, a lo sumo, unas $2\times$ el de una pasada hacia adelante?

<!--en:68bc102c-->
2. ¿Por qué el entrenamiento consume mucha más memoria de la GPU que la inferencia? ¿Por qué ese consumo crece linealmente con el tamaño del minilote (en inglés, minibatch) $n$ y con la profundidad $K$?

<!--en:6ee47c78-->
3. ¿Cómo explica la recurrencia hacia atrás que haya unidades ReLU muertas y que se produzca el desvanecimiento o la explosión del gradiente?

<!--en:7c4f2d09-->
## Grafos computacionales

<!--en:f5edf441-->
### Un grafo pequeño

<!--en:113b7acd-->
Para repasar la diferenciación en modo inverso en su forma más sencilla, consideremos la expresión de tres escalares $e = (a + b)\,c$ para $a = 2, b = 1, c = -3$ (véase la :numref:`fig_mdl-mlp-backprop-small`). La *pasada hacia adelante* (de izquierda a derecha) calcula $u = a + b = 3$ y $e = u\,c = -9$. La *pasada hacia atrás* (de derecha a izquierda) parte de $\partial e / \partial e = 1$ y aplica una derivada local por nodo:

<!--en:02aae982-->
- En el nodo de multiplicación $e = u\,c$ obtenemos $\partial e / \partial u = c = -3$ y $\partial e / \partial c = u = 3$.

<!--en:34bcecc4-->
- En el nodo de suma $u = a + b$ se cumple $\partial u / \partial a = \partial u / \partial b = 1$, por lo que $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:d9319349-->
![Grafo computacional de $e = (a + b)\,c$ para $a = 2, b = 1, c = -3$. En negro aparecen los valores de la pasada hacia adelante y en rojo las derivadas $\partial e / \partial (\cdot)$ calculadas en modo inverso.](../img/mdl-mlp-backprop-small.svg)

<!--en:dc037565-->
En este ejemplo ya se aprecian dos reglas generales. (i) Un nodo de suma transmite el gradiente entrante a cada sumando sin modificarlo. Un nodo de multiplicación, en cambio, multiplica ese gradiente por el *otro* factor (por eso la pasada hacia adelante debe almacenar $u$ y $c$ en caché). (ii) La pasada hacia atrás recorre el grafo en *orden topológico inverso*.

<!--en:2abc79ed-->
### El grafo de un MLP

<!--en:f1ab404a-->
Consideremos ahora el MLP con una sola capa oculta (véase la :numref:`fig_forward`) para un minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$. Sus parámetros son $\mathbf{W}^{(1)} \in \mathbb{R}^{d \times h}$, $\mathbf{b}^{(1)} \in \mathbb{R}^h$, $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ y $\mathbf{b}^{(2)} \in \mathbb{R}^q$. Con la penalización $\ell_2$ por decaimiento de pesos (en inglés, weight decay) $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$, la pasada hacia adelante se expresa así:

<!--en:0d0c3a5d-->
donde $L$ es la media de la pérdida de entropía cruzada en el minilote y $\|\mathbf{W}\|_{\textrm{F}}^2 = \sum_{r,j} w_{rj}^2$ es el cuadrado de la norma de Frobenius.

<!--en:d0836c3f-->
![Grafo computacional de la pasada hacia adelante de un MLP con una capa oculta y decaimiento de pesos ($d = 784, h = 256, q = 10$). El sombreado identifica los nodos que representan parámetros. Cada matriz de pesos interviene tanto en su capa afín como en la penalización por regularización $s$.](../img/mdl-mlp-forward-graph.svg)

<!--en:17b008a9-->
## Retropropagación en un MLP

<!--en:798c3056-->
### Reglas locales para matrices

<!--en:0f7bdb09-->
Para cualquier matriz $\mathbf{A}$, denotamos por $\partial J / \partial \mathbf{A}$ la matriz de derivadas parciales $(\partial J / \partial a_{ij})$, que tiene *exactamente la misma forma* que $\mathbf{A}$. Tres reglas locales para el producto vector-jacobiana (:numref:`subsec_mdl-layer-vjp`) bastan para calcular los gradientes en todas las capas de un MLP:

<!--en:7fd937bb-->
1. **Multiplicación de matrices ($\mathbf{A} = \mathbf{X}\mathbf{W}$ con $\mathbf{X} \in \mathbb{R}^{n \times d}, \mathbf{W} \in \mathbb{R}^{d \times h}$):** Partimos del gradiente entrante (en inglés, upstream gradient) $\mathbf{G} = \partial J / \partial \mathbf{A} \in \mathbb{R}^{n \times h}$. Como $a_{ij} = \sum_r x_{ir} w_{rj}$, la regla de la cadena da $\partial J / \partial w_{rj} = \sum_i x_{ir} g_{ij}$ y $\partial J / \partial x_{ir} = \sum_j g_{ij} w_{rj}$. En forma matricial,
   $$
   \frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top \mathbf{G}, \qquad
   \frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\,\mathbf{W}^\top.
   $$
   :eqlabel:`eq_backprop-matmul`
   Veamos cómo encajan las formas. El producto $\mathbf{X}^\top\mathbf{G}$ tiene forma $(d \times n)(n \times h) = d \times h$, la misma que $\mathbf{W}$. El producto $\mathbf{G}\mathbf{W}^\top$ tiene forma $(n \times h)(h \times d) = n \times d$, la misma que $\mathbf{X}$. Como en la multiplicación de escalares, para calcular $\partial J / \partial \mathbf{W}$ necesitamos la entrada $\mathbf{X}$ almacenada en caché. Al calcular $\partial J / \partial \mathbf{X}$, propagamos la señal de error hacia atrás a través de $\mathbf{W}^\top$.

<!--en:786b77d2-->
2. **Suma de sesgo con broadcasting ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$ con $\mathbf{b} \in \mathbb{R}^h$):** Sumamos $b_j$ al elemento de cada fila $i$ en la columna $j$. Así, el gradiente $\partial J / \partial \mathbf{A} = \mathbf{G}$ se propaga sin cambios. En cambio, para obtener $\partial J / \partial \mathbf{b} = \mathbf{G}^\top\mathbf{1}_n$, sumamos las filas de $\mathbf{G}$ correspondientes a los $n$ ejemplos.

<!--en:32d98056-->
3. **Activación elemento a elemento ($\mathbf{H} = \phi(\mathbf{Z})$):** Como $h_{ij} = \phi(z_{ij})$ depende solo del elemento $(i, j)$, multiplicamos cada elemento del gradiente entrante por la pendiente local de la función de activación (producto de Hadamard $\odot$):
   $$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z}).$$

<!--en:e2e02f72-->
### La pasada hacia atrás

<!--en:a55b8c8b-->
Partimos de $\partial J / \partial \mathbf{O} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ (véase la :numref:`subsec_softmax_and_derivatives`), donde $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$ y $\mathbf{Y} \in \{0, 1\}^{n \times q}$ es la matriz de etiquetas con codificación one-hot. La penalización aporta $\partial s / \partial \mathbf{W}^{(k)} = \lambda \mathbf{W}^{(k)}$. Al aplicar las tres reglas en orden topológico inverso, desde la salida hasta la entrada, obtenemos la pasada hacia atrás completa del MLP:

<!--en:aa31ea54-->
En general, en un MLP de $K$ capas ($\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}, \mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$), cada capa oculta $k = K-1, \ldots, 1$ ejecuta exactamente los mismos dos pasos:

<!--en:7bf4dd3f-->
### Un ejemplo resuelto

<!--en:b248a355-->
Sigamos a mano los cálculos de la :eqref:`eq_backprop-mlp` en una red pequeña ($n = 1, d = h = 2, q = 1$, activación ReLU, sesgos nulos, $\lambda = 0$ y pérdida cuadrática $L = \frac{1}{2}(o - y)^2$):

<!--en:46a61340-->
En la pasada hacia adelante (:numref:`fig_mdl-mlp-backprop-graph`), obtenemos $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} = \begin{bmatrix} -1 & 2 \end{bmatrix}$ y $\mathbf{H} = \mathrm{ReLU}(\mathbf{Z}) = \begin{bmatrix} 0 & 2 \end{bmatrix}$ (la unidad 1 está inactiva). La salida es $o = \mathbf{H}\mathbf{W}^{(2)} = -2$ y la pérdida es $L = \frac{1}{2}(-2)^2 = 2$. En la pasada hacia atrás, $\partial L / \partial o = o - y = -2$ y

<!--en:e83fafed-->
Todos los elementos de la primera columna de $\partial L / \partial \mathbf{W}^{(1)}$ son cero. Como $z_1 = -1 < 0$, la pendiente $\phi'(z_1) = 0$ bloquea el gradiente entrante $\partial L / \partial h_1 = -4$ antes de que llegue a los pesos de entrada de la unidad 1.

<!--en:2fd42c2f-->
![Valores de la pasada hacia adelante (en negro) y gradientes de la pasada hacia atrás (en rojo) en el ejemplo resuelto de la :eqref:`eq_backprop-example`. Como $z_1 = -1 < 0$, la ReLU anula $\partial L / \partial z_1$ y toda la primera columna de $\partial L / \partial \mathbf{W}^{(1)}$.](../img/mdl-mlp-backprop-graph.svg)

<!--en:4f5d3d74-->
### Comprobación de la pasada hacia atrás con un minilote

<!--en:70adbda6-->
Implementemos la :eqref:`eq_backprop-mlp` en `mlp_backward`. Para verificar la implementación, comparemos sus gradientes con los que calcula cada framework mediante diferenciación automática. Usemos punto flotante de 64 bits y un minilote aleatorio de $256 \times 784$ ($h = 256, q = 10, \lambda = 10^{-3}$):

<!--en:118d7b60-->
Generemos un minilote aleatorio de 256 ejemplos con las mismas dimensiones y la misma inicialización que en la :numref:`sec_mlp-implementation` y fijemos $\lambda = 10^{-3}$. Comparemos los gradientes de `mlp_backward` con los que calcula la diferenciación automática integrada en cada framework. Como se recomienda al comprobar gradientes, usamos punto flotante de 64 bits. El límite de precisión que impone el redondeo es del orden de $10^{-16}$, lo que permite detectar incluso errores algebraicos muy pequeños. Para cada tensor de parámetros, indicamos la discrepancia relativa máxima.

<!--en:b1140cd7-->
Cada gradiente de los parámetros coincide con el que se obtiene por diferenciación automática, con un error relativo de como máximo $10^{-15}$. Ese límite equivale a unas pocas veces el épsilon de máquina en precisión doble, $2.2 \times 10^{-16}$.

<!--en:08580c55-->
## Memoria y cálculo

<!--en:7fa4ab64-->
### Memoria de las activaciones almacenadas frente a la de los parámetros

<!--en:9269bfbf-->
Como muestra la :eqref:`eq_backprop-mlp`, para calcular $\partial J / \partial \mathbf{W}^{(2)}$ y $\partial J / \partial \mathbf{W}^{(1)}$ en la pasada hacia atrás, necesitamos conservar tres tensores de la pasada hacia adelante: $\mathbf{X}$, $\mathbf{H}$ (que en el caso de ReLU también codifica la máscara $\mathbf{Z} > 0$) y $\hat{\mathbf{Y}}$. En el MLP de Fashion-MNIST ($d = 784, h = 256, q = 10$), con un tamaño de minilote de $n = 256$, estos tensores almacenados en caché contienen en total

<!--en:266b7ecd-->
lo que ya supera la memoria que ocupan los $203{,}530$ parámetros ($\approx 0.8\textrm{ MB}$). En una red de $K$ capas, la memoria de activaciones crece linealmente *tanto* con el tamaño del lote $n$ como con la profundidad $K$. En cambio, durante la inferencia se pueden descartar las activaciones de cada capa en cuanto se calculan las de la siguiente.

<!--en:bb419b69-->
### Costo aritmético

<!--en:45c6d9f1-->
La pasada hacia adelante requiere $d h + h q = 784 \times 256 + 256 \times 10 = 203{,}264$ operaciones de multiplicación y suma por ejemplo. Cada producto matricial $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ de una capa interior da lugar, en la pasada hacia atrás, a *dos* productos matriciales del mismo tamaño ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ para los pesos y $\mathbf{G}\mathbf{W}^{(k)\top}$ para las activaciones de la capa anterior). En la primera capa basta con calcular $\mathbf{X}^\top\mathbf{G}_Z$, ya que no necesitamos $\partial J / \partial \mathbf{X}$. Por tanto, en el MLP de dos capas, la pasada hacia atrás requiere $d h + 2 h q = 205{,}824$ operaciones de multiplicación y suma, aproximadamente las mismas que la pasada hacia adelante. La primera capa concentra casi todo el trabajo y solo necesita un producto en la pasada hacia atrás. En una red profunda, casi todas las capas son interiores. Por eso, el costo de la pasada hacia atrás es $\sim 2\times$ el de la pasada hacia adelante, y el de un paso completo de entrenamiento es aproximadamente $3\times$ el de la inferencia. En ambos casos, calcular las $203{,}530$ derivadas cuesta el equivalente a una o dos pasadas adicionales hacia adelante. En cambio, una diferencia finita unilateral requiere una pasada adicional hacia adelante para un *solo* parámetro escalar.

<!--en:30ac03ff-->
## Resumen

<!--en:c3f7335d-->
La retropropagación en un perceptrón multicapa se reduce a aplicar tres reglas matriciales locales en orden topológico inverso. Usamos $\partial J / \partial \mathbf{W} = \mathbf{X}^\top\mathbf{G}$ y $\partial J / \partial \mathbf{X} = \mathbf{G}\mathbf{W}^\top$ para los productos matriciales $\mathbf{A} = \mathbf{X}\mathbf{W}$. Para la suma de sesgo con broadcasting, sumamos los elementos de cada columna del gradiente mediante $\mathbf{G}^\top\mathbf{1}$. Para las activaciones, multiplicamos el gradiente por la derivada de la función de activación elemento a elemento, como indica $\mathbf{G} \odot \phi'(\mathbf{Z})$. Cuando un parámetro interviene tanto en la pérdida de los datos como en el decaimiento de pesos, sumamos los gradientes entrantes. Como $\mathbf{X}^\top\mathbf{G}$ depende de la entrada de cada capa, durante el entrenamiento almacenamos en caché las activaciones intermedias conforme avanza el barrido hacia adelante. La memoria de activaciones es de orden $O(nKh)$ y crece linealmente tanto con el tamaño del lote como con la profundidad. A cambio, un solo barrido hacia atrás calcula los gradientes de todos los parámetros. Como máximo, requiere aproximadamente el doble de operaciones de punto flotante que una pasada hacia adelante.

<!--en:2294243a-->
## Ejercicios

<!--en:449eeca1-->
1. **Matriz jacobiana de una capa.** El gradiente del escalar $J$ respecto a $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times q}$ tiene la misma forma que $\mathbf{W}^{(2)}$. La derivada de la matriz $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} \in \mathbb{R}^{n \times q}$ respecto a $\mathbf{W}^{(2)}$ tiene más elementos. Contiene un elemento $\partial o_{ij} / \partial w_{rt}$ por cada combinación de los cuatro índices.
    1. ¿Cuántos elementos tiene $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ y cuántos de ellos pueden ser distintos de cero?
    1. Evalúe la suma de la regla de la cadena $\partial J / \partial w_{rt} = \sum_{i, j} (\partial J / \partial o_{ij})(\partial o_{ij} / \partial w_{rt})$ para recuperar $\mathbf{H}^\top \partial J / \partial \mathbf{O}$.
    1. ¿Cuánta memoria ocuparía $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ en punto flotante de 32 bits para el MLP de la :numref:`sec_mlp-implementation` con $n = 256$? Explique por qué la retropropagación nunca construye la matriz jacobiana completa.

<!--en:808a22a0-->
1. **Memoria de una red más profunda.** Considere un MLP con $d$ entradas, $q$ salidas y $K$ capas. Las $K - 1$ capas ocultas son capas ReLU de anchura $h$. El MLP se entrena con minilotes de $n$ ejemplos.
    1. A partir del paso de la recurrencia para $K$ capas que se describe en el texto, enumere los valores que lee la pasada hacia atrás y cuéntelos. Cuente también los parámetros.
    1. Durante la predicción se puede descartar cada valor en cuanto lo haya usado la capa siguiente. Determine cuántos valores se conservan simultáneamente como máximo durante la predicción.
    1. Para $d = 784$, $h = 256$ y $q = 10$, encuentre el menor tamaño de minilote para el que el número de valores almacenados supera el de parámetros. Haga el cálculo para $K = 2$ y para $K = 11$.

<!--en:1db58f6f-->
1. [code] **Comprobación del gradiente.** Antes de la diferenciación automática, se comprobaba una pasada hacia atrás escrita a mano mediante diferencias finitas.
    1. Elija un elemento $w$ de $\mathbf{W}^{(1)}$ y compare el gradiente que calcula `mlp_backward` para ese elemento con la diferencia central $\bigl(J(w + \epsilon) - J(w - \epsilon)\bigr) / (2\epsilon)$ para $\epsilon = 10^{-1}, 10^{-2}, \ldots, 10^{-7}$. Haga la comparación primero en punto flotante de 32 bits y luego en punto flotante de 64 bits. Represente el error relativo en función de $\epsilon$ con ambos ejes en escala logarítmica.
    1. Explique la forma de las curvas. Al reducir $\epsilon$, ¿qué error disminuye y cuál aumenta? ¿En qué punto se equilibran los dos errores en cada precisión?
    1. La comprobación puede fallar incluso si el gradiente es correcto cuando una preactivación está a una distancia de cero menor o igual que $\epsilon$. Explique por qué ocurre y cómo evitarlo.

<!--en:5fc8b664-->
1. **Modo directo.** La retropropagación parte de $\partial J / \partial J = 1$ en la salida y recorre el grafo hacia atrás. En cambio, la diferenciación en modo directo parte de $\partial w / \partial w = 1$ en un parámetro escalar elegido, $w$, y recorre el grafo hacia adelante. Cada nodo calcula la derivada de su valor respecto a $w$ a partir de las derivadas de sus entradas.
    1. Use el modo directo para volver a calcular $\partial L / \partial \mathbf{W}^{(1)}$ en la red de la :eqref:`eq_backprop-example`. Haga un barrido por cada elemento de $\mathbf{W}^{(1)}$.
    1. ¿Cuántos barridos necesita cada modo para obtener los gradientes de los seis pesos de esta red? De los productos que el modo inverso calcula una sola vez, ¿cuáles se vuelven a calcular en cada barrido del modo directo?

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    problemas 7.12 y 7.13.*

<!--en:346234ed-->
1. [extended] **Motor de diferenciación automática.** ● Construya un motor de diferenciación automática en miniatura y úselo para volver a calcular los gradientes de la red de la :eqref:`eq_backprop-example`.
    1. Escriba una clase `Value` para escalares que registre, para cada resultado, sus entradas y la operación que lo produjo. Así se construye el grafo computacional. La clase debe admitir `+`, `*` y `relu`. (*Pista:* implemente `__add__` y `__mul__` de modo que cada método devuelva un nuevo objeto `Value` con referencias a sus nodos padres y una pequeña función que propague el gradiente un paso hacia atrás.)
    1. Implemente `backward()`. Ordene los nodos del grafo topológicamente, inicialice el gradiente de la salida con $1$ y recorra los nodos en orden inverso. En cada nodo, propague su gradiente a los nodos padres. Asegúrese de que los gradientes *se acumulen* (con `+=` en lugar de `=`) cuando un valor se use más de una vez.
    1. Vuelva a evaluar con el motor el grafo de la :numref:`fig_mdl-mlp-backprop-small` y el ejemplo resuelto de la :eqref:`eq_backprop-example` (exprese los productos matriciales como operaciones con escalares). Compare los gradientes con los que se dedujeron en esta sección.
    1. Considere la cadena en la que, a partir de una entrada escalar $x$, se calculan los valores $v_i = f_i(x)$ para $i = 1, 2, 3$, el valor intermedio $m = v_1 + v_2 + v_3$, los valores $p_j = g_j(m)$ para $j = 1, 2, 3$ y la pérdida $L = p_1 + p_2 + p_3$. Escriba $\alpha_i = f_i'(x)$ y $\beta_j = g_j'(m)$. La regla de la cadena, expresada como suma sobre los caminos, enumera $3 \times 3 = 9$ caminos de $x$ a $L$. Cada uno aporta el producto $\alpha_i \beta_j$. Demuestre que el motor calcula, en cambio, $(\alpha_1 + \alpha_2 + \alpha_3)(\beta_1 + \beta_2 + \beta_3)$ al acumular el gradiente en $m$ una sola vez. Explique por qué reutilizar ese cálculo mantiene bajo el costo de la retropropagación en redes profundas.

    *Adaptado de Andrej Karpathy,
    [micrograd](https://github.com/karpathy/micrograd),
    `micrograd/engine.py`.*
   :exlabel:`ex_backprop-autograd-engine`

<!--en:d24f2249-->
[Discusiones](https://d2l.discourse.group/t/102)

<!--en:cefa09b6-->
Retropropagación y grafos computacionales en los MLP<br>**DAG en modo inverso · reglas matriciales locales · pasada hacia atrás de un MLP en 5 líneas · memoria de activaciones y costo en operaciones de punto flotante**

<!--en:ffe91e05-->
::: {.slide title="Por qué una sola pasada hacia atrás calcula los 203 530 gradientes"}

<!--en:00b9344a-->
[Dentro de la caja negra]{.kicker}

<!--en:150ba285-->
- **Diferencias finitas frente al modo inverso:** Para perturbar por separado cada peso escalar ($w \pm \epsilon$), una diferencia unilateral requeriría $203{,}530$ pasadas hacia adelante adicionales por paso. La diferenciación en modo inverso calcula *todos* los gradientes de los parámetros con **a lo sumo $\sim 2\times$ el número de operaciones de punto flotante de una pasada hacia adelante**.

<!--en:7dad2e69-->
- **Reutilización de los errores de las capas intermedias:** La retropropagación recorre las capas desde la salida hacia la entrada. En cada capa calcula *una sola vez* la sensibilidad entrante $\partial J / \partial \mathbf{Z}^{(k)}$. Un solo producto matricial da la contribución de la pérdida a $\partial J / \partial \mathbf{W}^{(k)}$.

<!--en:dae56e1b-->
- **Costo del entrenamiento en memoria:** Para calcular $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$ hay que conservar la activación de cada capa oculta desde la pasada hacia adelante. Esto ocupa $O(nKh)$ de RAM de la GPU.

<!--en:80281870-->
::: {.slide title="Grafo computacional de tres nodos: pasadas hacia adelante y hacia atrás"}

<!--en:c166b87e-->
[Grafos computacionales · Operaciones con escalares]{.kicker}

<!--en:f8e88bd0-->
Para ver la diferenciación en modo inverso en su forma más sencilla, seguir paso a paso el cálculo de $e = (a + b)\,c$ para $a = 2, b = 1, c = -3$:

<!--en:1c1dfb36-->
- **Pasada hacia adelante (de izquierda a derecha):** Se calculan y se almacenan en caché los valores intermedios, primero $u = a + b = 3$ y luego $e = u\,c = -9$.

<!--en:7d09f9a6-->
- **Pasada hacia atrás (de derecha a izquierda):** Se parte de $\partial e / \partial e = 1$ y se aplica una derivada local por nodo en orden topológico inverso:
  - **Nodo de multiplicación ($e = u\,c$):** Para cada entrada, se multiplica el gradiente entrante por el valor almacenado de la *otra* entrada. Así, $\partial e / \partial u = c = -3$ y $\partial e / \partial c = u = 3$.
  - **Nodo de suma ($u = a + b$):** El gradiente entrante se copia sin cambios a ambas ramas, de modo que $\partial e / \partial a = \partial e / \partial b = -3$.

<!--en:31d7c373-->
::: {.slide title="Grafo computacional de un MLP regularizado"}

<!--en:c632b454-->
[Grafos computacionales · DAG de operaciones matriciales]{.kicker}

<!--en:eadc9beb-->
Para un minilote $\mathbf{X} \in \mathbb{R}^{n \times d}$, el cálculo de un MLP con una capa oculta y una penalización por decaimiento de pesos $\ell_2$ dada por $s = \frac{\lambda}{2}(\|\mathbf{W}^{(1)}\|_{\textrm{F}}^2 + \|\mathbf{W}^{(2)}\|_{\textrm{F}}^2)$ forma un grafo dirigido acíclico:

<!--en:5a589966-->
- **Cadena de la pasada hacia adelante:** $\mathbf{Z} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}$ $\to$ $\mathbf{H} = \phi(\mathbf{Z})$ $\to$ $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$:
  $$J = L(\mathbf{O}, \mathbf{Y}) + s$$

<!--en:885d08d9-->
- **Ramificación en los nodos de parámetros (sombreados):** Cada matriz de pesos $\mathbf{W}^{(k)}$ sirve de entrada a *dos* nodos hijos, la capa afín correspondiente y la penalización de Frobenius $s$.

<!--en:a7ab9a20-->
- **Regla de la cadena multivariable en las ramificaciones:** Cuando de un nodo parten varios caminos, su gradiente en la pasada hacia atrás es la **suma** (`+=`) de los gradientes que regresan por todas sus aristas salientes.

<!--en:fb6750af-->
::: {.slide title="Regla local 1: multiplicación de matrices A = XW"}

<!--en:304ee12b-->
[Reglas locales de cálculo matricial]{.kicker}

<!--en:0c4a8f41-->
- **Desarrollo por coordenadas:** El elemento $w_{rj}$ influye en la salida de cada ejemplo $i$ en la columna $j$ ($\sum_i x_{ir} g_{ij}$), mientras que el elemento $x_{ir}$ influye en cada unidad de salida $j$ de la fila $i$ ($\sum_j g_{ij} w_{rj}$).

<!--en:8f36b97e-->
- **Comprobación de las formas:** $\mathbf{X}^\top\mathbf{G}$ es la *única* forma de multiplicar matrices de formas $(n \times d)$ y $(n \times h)$ para obtener una de forma $(d \times h)$. El producto requiere la entrada $\mathbf{X}$ almacenada en caché durante la pasada hacia adelante.

<!--en:00b8514b-->
::: {.slide title="Reglas locales 2 y 3: suma de sesgo con broadcasting y activaciones"}

<!--en:304ee12b-2-->
[Reglas locales de cálculo matricial]{.kicker}

<!--en:e634be2f-->
- **Suma de sesgo con broadcasting ($\mathbf{Z} = \mathbf{A} + \mathbf{b}$):** El gradiente $\mathbf{G}$ se propaga sin cambios a $\mathbf{A}$. Para obtener el gradiente del sesgo, se suma a lo largo del eje de lote (`G.sum(axis=0)`).

<!--en:93d29a19-->
- **Activación elemento a elemento ($\mathbf{H} = \phi(\mathbf{Z})$):** Cada elemento del gradiente entrante se multiplica (producto de Hadamard $\odot$) por la pendiente local $\phi'(z_{ij})$.

<!--en:b68ad3e4-->
::: {.slide title="Pasada hacia atrás completa de un MLP en cinco líneas"}

<!--en:f7d3012f-->
[Construcción del barrido hacia atrás]{.kicker}

<!--en:f545a8c8-->
- **Asignación de crédito de la salida hacia la entrada:** Se parte del gradiente $\mathbf{G}_{\mathbf{O}} = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})$ respecto a los logits de la función softmax y se obtiene $\nabla\mathbf{W}^{(2)} = \mathbf{H}^\top\mathbf{G}_{\mathbf{O}} + \lambda\mathbf{W}^{(2)}$.

<!--en:08e384b5-->
- **Propagación del error en la capa oculta:** Con el producto $\mathbf{G}_{\mathbf{O}}\mathbf{W}^{(2)\top}$ se propaga el error hacia las unidades ocultas. Se aplica $\odot\,\phi'(\mathbf{Z})$ y se obtiene $\nabla\mathbf{W}^{(1)} = \mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} + \lambda\mathbf{W}^{(1)}$.

<!--en:21e3f219-->
::: {.slide title="Generalización a K capas: la recurrencia hacia atrás"}

<!--en:66910ece-->
[Recurrencia en un MLP profundo]{.kicker}

<!--en:ae9382f3-->
- **Dos pasos por capa:** Cada capa oculta $k = K - 1, \ldots, 1$ proyecta los errores que recibe mediante $\mathbf{W}^{(k+1)\top}$ y aplica la derivada local elemento a elemento con $\odot\,\phi'(\mathbf{Z}^{(k)})$. Con el resultado se calcula $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:2140e1df-->
- **Cadena de productos entre capas:** La multiplicación repetida por $\mathbf{W}^{(k)\top}$ y por $\phi'(\mathbf{Z}^{(k)})$ explica el desvanecimiento o la explosión del gradiente en las redes profundas.

<!--en:0fe6ad9f-->
::: {.slide title="Ejemplo numérico resuelto: pasadas hacia adelante y hacia atrás a mano"}

<!--en:0a27393b-->
[Ejemplo resuelto · Cálculo numérico]{.kicker}

<!--en:f5c368f1-->
- **Datos del ejemplo (red $2 \to 2 \to 1$ con ReLU):** $\mathbf{X} = [1, 2]$, $\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 0 \\ -1 & 1 \end{bmatrix}$, $\mathbf{W}^{(2)} = [2, -1]^\top$, $y = 0$, $L = \frac{1}{2}(o - y)^2$

<!--en:de1aec6c-->
- **Pasada hacia adelante:** $\mathbf{Z} = [-1, 2] \to \mathbf{H} = [0, 2] \to o = -2 \to L = 2$

<!--en:ad645a55-->
- **Pasada hacia atrás:** $\partial L/\partial o = -2 \implies \nabla\mathbf{H} = [-4, 2] \implies \nabla\mathbf{Z} = [-4, 2] \odot [0, 1] = [0, 2]$, por lo que se anula la columna 1 de $\nabla\mathbf{W}^{(1)}$.

<!--en:a3be2b57-->
::: {.slide title="Bloqueo del gradiente por una ReLU inactiva en el grafo de la pasada hacia atrás"}

<!--en:b9fee103-->
[Ejemplo resuelto · Grafo]{.kicker}

<!--en:d8c8e724-->
Los valores de la pasada hacia adelante (en negro) y las derivadas del modo inverso (en rojo) muestran cómo se bloquea el gradiente para este ejemplo. Si esto ocurre con todos los ejemplos de entrenamiento, la **unidad ReLU muerta** deja de aprender sus pesos de entrada:

<!--en:b0688692-->
- **Columna nula en el gradiente de los pesos de entrada:** La sensibilidad entrante $\partial L / \partial h_1 = -4$ de la unidad 1 es grande en valor absoluto. Sin embargo, como su preactivación $z_1 = -1 < 0$ es negativa, la pendiente de ReLU es $\phi'(z_1) = 0$.

<!--en:63815ea4-->
- **Bloqueo permanente si la unidad está inactiva en todo el conjunto de datos:** Como la ReLU bloquea el gradiente, $\partial L / \partial z_1 = 0$ y toda la primera columna de $\partial L / \partial \mathbf{W}^{(1)}$ es nula ($\begin{bmatrix} 0 & 0 \end{bmatrix}^\top$). Por tanto, la columna 1 de $\mathbf{W}^{(1)}$ nunca se actualiza.

<!--en:550d1a10-->
::: {.slide title="Implementación de la pasada hacia atrás en cinco líneas de código"}

<!--en:871c4e3e-->
[Comprobación de la retropropagación mediante diferenciación automática]{.kicker}

<!--en:7cd802aa-->
Las cinco ecuaciones matriciales se implementan directamente en `mlp_backward(X, Y, W1, b1, W2, b2, lambd)`:

<!--en:ade79fab-->
Para ReLU, basta con guardar $\mathbf{H}$ (o $\mathbf{Z}$) para evaluar la máscara binaria `(Z > 0)` en la línea `G_Z = (G_O @ W2.T) * (Z > 0)`.

<!--en:5d96c8cb-->
::: {.slide title="Comprobación del gradiente en float64 con diferenciación automática (error relativo ≤ 10⁻¹⁵)"}

<!--en:871c4e3e-2-->
[Comprobación de la retropropagación mediante diferenciación automática]{.kicker}

<!--en:25b33e0d-->
Se ejecutan `mlp_backward` y `autograd` del framework en punto flotante de 64 bits (`float64`, épsilon de máquina $\approx 2.2 \times 10^{-16}$) sobre un minilote aleatorio de $256 \times 784$. Los resultados confirman la derivación con un error relativo de como máximo $10^{-15}$:

<!--en:14347382-->
::: {.slide title="Por qué el entrenamiento usa más memoria que la inferencia"}

<!--en:24f0683f-->
[Costo computacional · Memoria de activaciones]{.kicker}

<!--en:cb40bdc7-->
- **Inferencia ($O(nh)$ de RAM):** El búfer de activaciones de cada capa se sobrescribe en cuanto termina el cálculo de la capa siguiente.

<!--en:b197aa82-->
- **Entrenamiento ($O(nKh)$ de RAM):** Deben conservarse en caché $\mathbf{X}$ ($0.80\textrm{ MB}$), $\mathbf{H}$ ($0.26\textrm{ MB}$) y $\hat{\mathbf{Y}}$ ($0.01\textrm{ MB}$) hasta que la pasada hacia atrás calcule $\mathbf{H}^{(k-1)\top}\mathbf{G}_{\mathbf{Z}^{(k)}}$.

<!--en:27d97f97-->
- **Efecto del tamaño del lote:** Incluso en un MLP con 1 capa oculta y $n = 256$, las activaciones almacenadas en caché ($1.08\textrm{ MB}$) ocupan más memoria que los parámetros del modelo ($0.81\textrm{ MB}$).

<!--en:c5d73f20-->
::: {.slide title="Costo aritmético en redes profundas: por qué la pasada hacia atrás cuesta ~2× lo que cuesta la pasada hacia adelante"}

<!--en:1848d3ca-->
[Costo computacional · Operaciones de punto flotante]{.kicker}

<!--en:58a4b519-->
- **Pasada hacia adelante ($203{,}264$ operaciones de multiplicación y suma por imagen):** Se calcula un producto matricial por capa ($\mathbf{X}\mathbf{W}^{(1)}$ y $\mathbf{H}\mathbf{W}^{(2)}$).

<!--en:92762c7a-->
- **Pasada hacia atrás ($205{,}824$ operaciones de multiplicación y suma por imagen):** Cada producto matricial $\mathbf{H}^{(k-1)}\mathbf{W}^{(k)}$ de una capa interior en la pasada hacia adelante requiere **dos** productos en la pasada hacia atrás, cada uno con el mismo número de operaciones de punto flotante que el original ($\mathbf{H}^{(k-1)\top}\mathbf{G}$ y $\mathbf{G}\mathbf{W}^{(k)\top}$).

<!--en:799c3afa-->
- **Regla práctica del 3×:** En el MLP de 2 capas, las dos pasadas cuestan aproximadamente lo mismo porque en la primera capa se omite $\partial J/\partial \mathbf{X}$. En redes profundas, casi todas las capas son interiores. Por eso, la pasada hacia atrás requiere $\approx 2\times$ el número de operaciones de punto flotante de la pasada hacia adelante y un paso completo de entrenamiento requiere $\approx 3\times$ el de la inferencia.

<!--en:043907fd-->
::: {.slide title="Modo inverso frente al modo directo y a las diferencias finitas"}

<!--en:9420b48e-->
[Costo computacional · Comparación de algoritmos]{.kicker}

<!--en:54396114-->
¿Por qué en aprendizaje profundo se elige la retropropagación en modo inverso frente a la diferenciación en modo directo o al cálculo numérico por diferencias finitas cuando la pérdida es escalar, $J: \mathbb{R}^P \to \mathbb{R}$ ($P = 203{,}530$)?

<!--en:01373feb-->
| Método de diferenciación | Qué se calcula en un barrido | Barridos necesarios para obtener $\nabla J \in \mathbb{R}^P$ | Memoria de activaciones | Total de operaciones de punto flotante por paso ($P = 203{,}530$) |

<!--en:e3dcea2a-->
| **Diferencias finitas** (fórmula central: $\frac{J(w+\epsilon)-J(w-\epsilon)}{2\epsilon}$) | Aproximación de $1$ derivada direccional escalar | $P$ pasadas adicionales con diferencias unilaterales (o $2P$ con diferencias centrales) | $O(nh)$ (sin caché) | Con diferencias unilaterales, $\sim 203{,}530 \times$ el costo de una pasada hacia adelante ($\sim 4 \times 10^{10}$) |

<!--en:c19f1d9c-->
| **Modo directo** (valor inicial $\dot{w}_i = 1$) | Tangentes $\partial (\cdot) / \partial w_i$ respecto a 1 peso | $P$ barridos hacia adelante | $O(nh)$ (sin caché) | $\sim 203{,}530 \times$ el costo de una pasada hacia adelante |

<!--en:ef868ba6-->
| **Modo inverso (retropropagación)** (valor inicial $\bar{J} = 1$) | Adjuntos $\partial J / \partial (\cdot)$ para **todos** los pesos | **$1$ barrido hacia atrás** | **$O(nKh)$ en caché** | **$\sim 3 \times$ el costo de una pasada hacia adelante ($\sim 6 \times 10^5$)** |

<!--en:f75f89af-->
El modo inverso necesita $O(1)$ barridos para una salida escalar con muchas entradas ($P \gg 1$). El modo directo solo es preferible cuando hay muchas más salidas que entradas ($q \gg P$).

<!--en:b73cda75-->
::: {.slide title="Repaso de conceptos: formas, crecimiento del uso de memoria y matrices jacobianas"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:4281f3c3-->
Comprobar cómo funciona la retropropagación y cómo crecen los recursos que requiere:

<!--en:3b454001-->
1. **Suma de productos exteriores:** En el MLP de Fashion-MNIST, con un tamaño del lote de $n = 256$, el producto $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}}$ tiene forma $(784, 256) \times (256, 256) = (784, 256)$. Si se expresa como una suma sobre los ejemplos $i = 1, \ldots, 256$, ¿qué matriz de rango 1 aporta cada ejemplo?

<!--en:16d46932-->
2. **Memoria de activaciones con 10 capas ocultas:** Si se amplía el MLP a $10$ capas ocultas de anchura $256$ ($n = 256$), ¿cuántos megabytes ocupan las activaciones en `float32` que se deben guardar en caché por minilote durante el entrenamiento? ¿Cuántos ocupan los parámetros?

<!--en:e6a84cac-->
3. **¿Por qué no construir la matriz jacobiana completa?** ¿Cuánta memoria en `float32` ocuparía el tensor 4D completo $\partial \mathbf{O} / \partial \mathbf{W}^{(2)}$ de forma $(n, q, h, q) = (256, 10, 256, 10)$ si se almacenara explícitamente?

<!--en:557b98b6-->
**Respuestas:**

<!--en:53e1aa1d-->
1. **Suma de productos exteriores:** $\mathbf{X}^\top\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{256} \mathbf{x}_i \mathbf{g}_{\mathbf{z}, i}^\top$, donde $\mathbf{x}_i \in \mathbb{R}^{784}$ es la entrada del ejemplo $i$ y $\mathbf{g}_{\mathbf{z}, i} \in \mathbb{R}^{256}$ es el gradiente respecto a su preactivación.

<!--en:f3de1c92-->
2. **Memoria con 10 capas ocultas:** $\mathbf{X}$ ($200{,}704$) + $10 \times \mathbf{H}^{(k)}$ ($10 \times 65{,}536$) + $\hat{\mathbf{Y}}$ ($2{,}560$) $= 858{,}624$ valores de punto flotante ($\approx 3.43\textrm{ MB}$), que ocupan más memoria que los $795{,}658$ parámetros ($\approx 3.18\textrm{ MB}$).

<!--en:d32644ad-->
3. **Memoria que ocupa la matriz jacobiana completa:** $256 \times 10 \times 256 \times 10 \times 4\textrm{ B} \approx 26.2\textrm{ MB}$ solo para la pequeña capa de salida. Con el producto vector-jacobiana se calcula $\mathbf{H}^\top\mathbf{G}_{\mathbf{O}}$ directamente y se obtiene una matriz de $256 \times 10$ ($10\textrm{ KB}$).

<!--en:d95790c1-->
::: {.slide title="Resumen de la retropropagación en perceptrones multicapa"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:5df37c66-->
| Operación en la pasada hacia adelante | Tensores almacenados en caché | Gradiente respecto a los parámetros en la pasada hacia atrás | Gradiente respecto a la entrada en la pasada hacia atrás | Crecimiento del número de operaciones de punto flotante y del uso de memoria |

<!--en:80ccfd86-->
| **Transformación lineal $\mathbf{A} = \mathbf{X}\mathbf{W}$** | $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W} \in \mathbb{R}^{d \times h}$ | $\frac{\partial J}{\partial \mathbf{W}} = \mathbf{X}^\top\mathbf{G}$ | $\frac{\partial J}{\partial \mathbf{X}} = \mathbf{G}\mathbf{W}^\top$ | $2 \times n d h$ operaciones de multiplicación y suma en la pasada hacia atrás |

<!--en:04c254f1-->
| **Suma de sesgo con broadcasting $\mathbf{Z} = \mathbf{A} + \mathbf{b}$** | Ninguno | $\frac{\partial J}{\partial \mathbf{b}} = \mathbf{G}^\top\mathbf{1}_n$ (suma de las filas) | $\frac{\partial J}{\partial \mathbf{A}} = \mathbf{G}$ | Suma de costo $O(nh)$, sin almacenamiento adicional en caché |

<!--en:6abceaea-->
| **Activación $\mathbf{H} = \phi(\mathbf{Z})$** | $\mathbf{Z}$ (o $\mathbf{H}$ para ReLU) | Ninguno | $\frac{\partial J}{\partial \mathbf{Z}} = \mathbf{G} \odot \phi'(\mathbf{Z})$ | Producto elemento a elemento de costo $O(nh)$. El gradiente se anula si $\phi' = 0$ |

<!--en:05c831e6-->
| **Decaimiento de pesos $s = \frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$** | $\mathbf{W}$ | Suma $+\lambda\mathbf{W}$ a $\frac{\partial J}{\partial \mathbf{W}}$ | — | En la bifurcación del DAG se suman los gradientes entrantes |

<!--en:382af61b-->
| **Barrido completo de un MLP de $K$ capas** | $\mathbf{X}, \mathbf{H}^{(1 \dots K-1)}, \hat{\mathbf{Y}}$ | Gradientes de todos los parámetros $\mathbf{W}^{(k)}, \mathbf{b}^{(k)}$ en 1 pasada hacia atrás | Propaga $\mathbf{G}\mathbf{W}^{(k)\top} \odot \phi'$ | $\sim 2\times$ el número de operaciones de punto flotante de la pasada hacia adelante y $O(nKh)$ de RAM |
