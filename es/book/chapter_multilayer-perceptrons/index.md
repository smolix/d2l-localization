<!--en:daab1405-->
# Perceptrones multicapa

<!--en:e2e253a5-->
En este capítulo estudiaremos por primera vez las redes neuronales *profundas*. En el :numref:`chap_classification`, la regresión softmax asignaba un peso fijo a cada uno de los 784 píxeles de la imagen de una prenda de Fashion-MNIST y sumaba sus aportaciones. Así, cada píxel emitía el mismo voto a favor de una clase independientemente de lo que hubiera a su alrededor. Sin embargo, un píxel brillante podría formar parte de una manga, del asa de un bolso o de un cuello. Solo los píxeles vecinos permiten distinguir los tres casos. Incluso con solo cuatro combinaciones de entrada, una sola capa lineal no puede calcular la disyunción exclusiva (en inglés, exclusive-OR, XOR) de dos bits. Esta es la limitación que Marvin Minsky y Seymour Papert señalaron en 1969 para el *perceptrón* de una sola capa de Frank Rosenblatt.

<!--en:92bec8c6-->
Los *perceptrones multicapa* (en inglés, multilayer perceptrons, MLP) superan esta limitación al apilar una o más *capas ocultas* (en inglés, hidden layers) totalmente conectadas antes de la capa de salida. Cada capa oculta combina una transformación afín con una función de activación no lineal. Todas las capas se entrenan en conjunto mediante *retropropagación* (en inglés, backpropagation) :cite:`Rumelhart.Hinton.Williams.ea.1988`. En la :numref:`sec_mlp` veremos primero por qué los modelos lineales no pueden representar interacciones entre características como la disyunción exclusiva (XOR). Estudiaremos cómo las capas ocultas pliegan el espacio de entrada en regiones lineales cuyo número crece exponencialmente con la profundidad. También examinaremos las derivadas de algunas funciones de activación habituales (ReLU, GELU, sigmoide y $\tanh$). Para Fashion-MNIST implementaremos un MLP con 256 unidades ReLU, primero desde cero y luego de forma concisa (:numref:`sec_mlp-implementation`). El MLP comete cerca de una quinta parte menos de errores de clasificación que la regresión softmax ($\sim 87\%$ de exactitud frente al $\sim 84\%$) con casi el mismo tiempo por época en la GPU. En lugar de plantillas borrosas de prendas enteras, aprende detectores locales de contraste.

<!--en:774825a8-->
Al añadir capas ocultas surgen también tres cuestiones fundamentales del aprendizaje profundo que estudiaremos en el resto del capítulo. En primer lugar, en la :numref:`sec_backprop` deduciremos las tres reglas de cálculo matricial para la diferenciación en modo inverso a través de un MLP. Comprobaremos que sus resultados coinciden con los de la diferenciación automática hasta la precisión de máquina. Calcularemos también cuánta memoria de activaciones y cuántas operaciones de punto flotante requiere el entrenamiento. En segundo lugar, en la :numref:`sec_numerical_stability` seguiremos la evolución de la varianza de las señales y de los gradientes a lo largo de $K$ capas. Deduciremos las inicializaciones de *Xavier* y de *He* para evitar el desvanecimiento y la explosión del gradiente en un MLP de 10 capas. Veremos por qué se necesitan pesos aleatorios para romper la simetría entre las unidades ocultas. En tercer lugar, en la :numref:`sec_generalization_deep` y la :numref:`sec_dropout` examinaremos por qué generalizan las redes muy sobreparametrizadas. Estudiaremos la memorización de etiquetas aleatorias, el doble descenso, el sesgo implícito del descenso de gradiente, la parada temprana (en inglés, early stopping) y la regularización con ruido multiplicativo mediante *dropout*. Por último, en la :numref:`sec_kaggle_house` aplicaremos todas estas herramientas al benchmark de regresión Ames Housing de Kaggle.

<!--en:c34a1e9b-->
Perceptrones multicapa: cómo superar los límites de los modelos lineales<br>
**capas ocultas · retropropagación · inicialización que preserva la varianza · generalización · dropout · Kaggle**

<!--en:74015760-->
::: {.slide title="Por qué los clasificadores lineales alcanzan un límite en tareas reales"}

<!--en:acc8203e-->
[El problema central]{.kicker}

<!--en:ef9c3705-->
- **Sin interacciones entre características (XOR):** En la disyunción exclusiva, si el bit de entrada $x_1$ pasa de cero a uno, la salida aumenta o disminuye según el valor de $x_2$. Ningún hiperplano separa por clases los cuatro vértices de $\{0, 1\}^2$.

<!--en:32fb9b82-->
- **Pesos de los píxeles independientes del contexto:** En Fashion-MNIST, un píxel brillante emite exactamente el mismo voto a favor de una clase tanto si sus vecinos forman un cuello como si forman una manga o el asa de un bolso. Esto limita la exactitud del clasificador lineal al $\sim 84\%$.

<!--en:ef3358bf-->
- **Solución del aprendizaje profundo:** Insertar capas ocultas $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$ que aprendan combinaciones no lineales de características al entrenarse junto con el clasificador de salida ($\sim 87\%$ de exactitud).

<!--en:c494cd83-->
::: {.slide title="Tres retos fundamentales de las redes profundas"}

<!--en:d70cdc74-->
[Qué cambia con la profundidad]{.kicker}

<!--en:7a9116a5-->
1. **Cálculo eficiente de los gradientes:** Las diferencias finitas requerirían $203{,}530$ pasadas hacia adelante por paso. La *retropropagación* usa las activaciones que se guardan en la RAM de la GPU durante la pasada hacia adelante y calcula todos los gradientes en un solo barrido hacia atrás.

<!--en:12095650-->
2. **Estabilidad numérica a lo largo de las capas:** Al atravesar $K$ capas, las señales y los gradientes se propagan mediante un producto de $K$ matrices de pesos y de pendientes. Para preservar la varianza se necesitan inicializaciones como las de *Xavier* y de *He*.

<!--en:e95fbf07-->
3. **Generalización más allá de la interpolación:** Los MLP sobreparametrizados pueden memorizar ruido aleatorio y aun así generalizar con datos reales gracias al sesgo implícito del SGD, la parada temprana y el *dropout*.

<!--en:4b951351-->
::: {.slide title="Fashion-MNIST como benchmark a lo largo del capítulo"}

<!--en:1e178678-->
[Ejemplo a lo largo del capítulo]{.kicker}

<!--en:22a276e5-->
- **Modelo de referencia de regresión softmax ($784 \to 10$):** Con $7{,}850$ parámetros y $0.8\textrm{ MB}$ de activaciones para $n = 256$, la exactitud en validación se estanca en $\sim 84\%$.

<!--en:2167195f-->
- **MLP con ReLU y 1 o 2 capas ocultas:** Estos modelos tienen entre $203{,}530$ y $269{,}322$ parámetros y alcanzan una exactitud de $\sim 87\%$. El tiempo transcurrido por época en la GPU es casi el mismo que con el modelo de referencia.

<!--en:9c6db4fd-->
- **Prueba de profundidad con 10 capas ($795{,}658$ parámetros):** La exactitud se estanca en el $10\%$, el nivel del azar, con la inicialización $\mathcal{N}(0, 0.01^2)$. El modelo se entrena sin dificultad y alcanza una exactitud del $85\text{--}87\%$ con la inicialización de He ($\tau = \sqrt{2/n_{\textrm{in}}}$).

<!--en:4c503820-->
::: {.slide title="Recorrido del capítulo por la arquitectura y las matemáticas de los MLP"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:390bf35c-->
- **Representación y características:** Las activaciones no lineales evitan que las capas se reduzcan a una sola transformación lineal. Con ellas, al aumentar la profundidad, la red pliega el espacio en $2^m$ regiones y aprende patrones de contraste en lugar de plantillas de prendas completas.

<!--en:f5cb7a9d-->
- **Optimización y estabilidad:** Las tres reglas locales del producto vector-jacobiana (VJP) ($\mathbf{X}^\top\mathbf{G}$, $\mathbf{G}\mathbf{W}^\top$, $\odot\,\phi'$) requieren $\sim 2\times$ el número de operaciones de punto flotante de la pasada hacia adelante. La condición $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ evita que los productos tiendan a cero o crezcan sin control.

<!--en:f146a231-->
- **Generalización y aprendizaje automático con datos tabulares:** Doble descenso, sesgo implícito hacia soluciones de norma mínima, dropout invertido $h' = \xi h / (1 - p)$ y validación cruzada de 5 pliegues sin fuga de datos en Kaggle

<!--en:380a87fc-->
::: {.slide title="Repaso de conceptos y guía de estudio del capítulo"}

<!--en:6a3f295c-->
[Repaso y síntesis]{.kicker}

<!--en:c04d3292-->
Antes de comenzar la primera sección, poner a prueba la intuición con dos preguntas fundamentales que conectan las secciones siguientes:

<!--en:0d9160f3-->
1. **Reducción a una sola capa lineal:** Si se apilan 10 capas totalmente conectadas de anchura $256$ sin funciones de activación ($\phi(z) = z$), ¿tiene la red mayor capacidad expresiva que una sola capa lineal de $784 \times 10$?

<!--en:c3236889-->
2. **Memoria de activaciones y de parámetros:** Al entrenar una red profunda con minilotes de tamaño $n = 256$, ¿por qué pueden las activaciones ocupar fácilmente más memoria que los parámetros incluso si cada capa oculta es más estrecha que la entrada?

<!--en:557b98b6-->
**Respuestas:**

<!--en:c9289f5b-->
1. **No:** El producto $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ equivale a aplicar una sola transformación lineal y da como resultado la matriz $\mathbf{X}\mathbf{W}$. La anchura de las capas ocultas limita el rango a un máximo de $256$. En la salida, el rango es a lo sumo $10$. Las activaciones no lineales son esenciales para evitar esta reducción.

<!--en:58804622-->
2. **Efecto del tamaño del lote:** Una matriz de pesos $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ almacena $h^2$ números de punto flotante, sea cual sea el tamaño del lote. En cambio, guardar en caché la activación de la pasada hacia adelante $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ requiere $nh$ números de punto flotante por capa. La memoria total de activaciones crece linealmente tanto con el tamaño del lote $n$ como con la profundidad $K$.
