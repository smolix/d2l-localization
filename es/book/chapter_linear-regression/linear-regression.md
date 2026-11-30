<!--en:a44c40a3-->
# Regresión lineal

<!--en:1fb08372-->
Suponga que quiere estimar el precio de venta de una casa a partir de su superficie y antigüedad. A diferencia de la clasificación, que asigna cada entrada a una categoría discreta, la *regresión* predice una cantidad numérica continua. La búsqueda de reglas que relacionen entradas cuantitativas con una salida numérica tiene una ilustre historia de dos siglos. En 1805, Adrien-Marie Legendre publicó el *método de mínimos cuadrados* (en inglés, least squares) para determinar las órbitas de los cometas a partir de observaciones astronómicas con ruido :cite:`Legendre.1805`. Cuatro años después, Carl Friedrich Gauss dio al método un fundamento en la teoría de la probabilidad. Se preguntó qué distribución de los errores de medición haría que el ajuste por mínimos cuadrados fuera el más probable, y así llegó a la distribución gaussiana :cite:`Gauss.1809`. Ya en 1801 había usado el método para volver a localizar el planeta enano Ceres, recién descubierto, después de que el resplandor del Sol impidiera verlo.

<!--en:efe96852-->
Hoy la regresión se usa tanto para calcular puntuaciones de riesgo clínico y pronosticar la demanda como para predecir cuadros delimitadores (en inglés, bounding boxes) en los cabezales de los detectores de objetos. En la *regresión lineal*, la predicción es una función afín de las entradas. Este modelo presenta casi todos los conceptos fundamentales del aprendizaje profundo en un caso que podemos analizar por completo a mano. En el grafo computacional de la regresión lineal hay una sola neurona artificial, que constituye una *capa totalmente conectada* (en inglés, fully connected layer) con una sola unidad de salida. En esta sección formulamos el modelo y la pérdida cuadrática (en inglés, squared loss). Resolvemos el problema analíticamente mediante las ecuaciones normales y de forma iterativa mediante el *descenso de gradiente estocástico con minilotes* (en inglés, minibatch stochastic gradient descent, SGD), uno de los optimizadores más utilizados en aprendizaje profundo. Comparamos la velocidad de las operaciones vectorizadas sobre arrays con la de los bucles de Python y relacionamos la función de pérdida (en inglés, loss function) con la estimación por máxima verosimilitud para distintas distribuciones del ruido.

<!--en:12b218dc-->
## El modelo y la pérdida

<!--en:2d4aff8a-->
### Características y etiquetas

<!--en:aa614115-->
Para estimar el precio de venta de una casa a partir de su superficie (en metros cuadrados) y su antigüedad (en años), reunimos un *conjunto de datos de entrenamiento* (en inglés, training dataset) con registros de ventas anteriores. Cada casa del registro es un *ejemplo* (también llamado *punto de datos*, *muestra* o *instancia*). La cantidad que queremos predecir, en este caso el precio, es la *etiqueta* (en inglés, label) o *valor objetivo* (en inglés, target). Los atributos medibles en los que basamos la predicción, la superficie y la antigüedad, son las *características* (en inglés, features) o *covariables*.

<!--en:09a4dd4d-->
Supongamos que el conjunto de datos contiene $n$ ejemplos. Los numeramos con el índice $i \in \{1, \ldots, n\}$. El vector $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ contiene las características de la casa $i^{\textrm{th}}$. Su precio de venta observado se denota por $y^{(i)} \in \mathbb{R}$. En general, si describimos cada ejemplo mediante $d$ características, entonces $\mathbf{x}^{(i)} \in \mathbb{R}^d$ y el conjunto de datos completo es la colección de pares $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$.

<!--en:80932ea8-->
### El modelo lineal

<!--en:c7eea090-->
Todo método de aprendizaje supervisado parte de una *clase de modelos*, es decir, una familia parametrizada de funciones que transforman las características en predicciones. El supuesto de linealidad establece que podemos aproximar el valor objetivo mediante una suma ponderada de las características más un término constante:

<!--en:868111f1-->
Aquí, $w_{\textrm{area}}$ y $w_{\textrm{age}}$ son los *pesos* (en inglés, weights), y $b$ es el *sesgo* (en inglés, bias), también llamado *término constante* o *intercepto*. Cada peso determina la influencia marginal de la característica correspondiente. Por ejemplo, el peso de la superficie indica cuánto cambia el precio previsto por cada metro cuadrado adicional si la antigüedad se mantiene fija. Por su parte, el sesgo $b$ fija el valor de la predicción cuando todas las características valen cero. Aunque ninguna casa real tenga superficie cero, es esencial conservar $b$. Sin este término, el plano ajustado debe pasar por el origen, lo que restringe mucho las funciones que el modelo puede representar. En sentido estricto, la :eqref:`eq_price-area` describe una función *afín* de las características (una transformación lineal seguida de una traslación constante), aunque en aprendizaje automático siempre se la denomina modelo lineal.

<!--en:a2a0b3c9-->
Con $d$ características, denotamos la predicción del modelo por $\hat{y}$ (el acento circunflejo distingue la estimación de la etiqueta observada $y$). La predicción toma la forma

<!--en:0c9479d2-->
donde $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ reúne los pesos en un solo vector columna. Para evaluar el modelo en los $n$ ejemplos a la vez, apilamos los vectores de características $\mathbf{x}^{(i)}$ de modo que formen las filas de la *matriz de diseño* $\mathbf{X} \in \mathbb{R}^{n \times d}$ y reunimos las predicciones $\hat{y}^{(i)}$ en el vector columna $\hat{\mathbf{y}} \in \mathbb{R}^n$:

<!--en:4a372166-->
donde el sesgo escalar $b$ se suma a cada componente de $\mathbf{X}\mathbf{w}$ mediante broadcasting (:numref:`subsec_broadcasting`). La :numref:`fig_linreg_design_matrix` muestra la forma de cada término. Para encontrar el mejor predictor lineal, buscamos ahora los parámetros $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ que acerquen lo más posible las predicciones $\hat{\mathbf{y}}$ a las etiquetas observadas $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$. Incluso cuando la relación real entre las características y las etiquetas solo es aproximadamente lineal y en las observaciones influyen factores no medidos y ruido de medición, el modelo lineal suele servir de modelo de referencia rápido, interpretable y sorprendentemente competitivo.

<!--en:e6dfb56a-->
![Formas de los términos de $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ para $n = 6$ ejemplos y $d = 3$ características. Cada fila de $\mathbf{X}$ corresponde a un ejemplo y produce un elemento de $\hat{\mathbf{y}}$ (sombreado). El vector $\mathbf{w}$ contiene un peso por columna y el escalar $b$ se suma por broadcasting a los $n$ elementos.](../img/mdl-linreg-design-matrix.svg)

<!--en:99405d98-->
### La pérdida cuadrática

<!--en:6bbf30e3-->
Antes de buscar los mejores parámetros, necesitamos medir cuánto se apartan de las etiquetas observadas las predicciones de cada par candidato $(\mathbf{w}, b)$. Una *función de pérdida* asigna una penalización no negativa a la diferencia entre la predicción $\hat{y}$ y el valor real $y$. La penalización vale cero cuando ambos coinciden. En regresión, la elección habitual es el *error cuadrático*:

<!--en:84734df4-->
El factor $\frac{1}{2}$ solo simplifica el cálculo. Al derivar el cuadrado, se cancela con el factor $2$ sin cambiar la ubicación del mínimo. Como elevamos al cuadrado la diferencia $\hat{y}^{(i)} - y^{(i)}$, los errores por exceso y por defecto se penalizan por igual si tienen la misma magnitud. Los errores grandes, en cambio, se penalizan mucho más que los pequeños. Una predicción que se desvía en $3$ genera nueve veces la pérdida de una que se desvía en $1$. Desde el punto de vista geométrico (:numref:`fig_fit_linreg`), cada residuo $\hat{y}^{(i)} - y^{(i)}$ es la distancia vertical con signo entre el punto observado y la recta de regresión, y $2\,l^{(i)}$ es el área del cuadrado que tiene ese segmento vertical como lado.

<!--en:be0f99a5-->
![Ajuste de una recta a los datos al minimizar la suma de los cuadrados de los residuos verticales.](../img/fit-linreg.svg)

<!--en:1f3914e9-->
Para evaluar $(\mathbf{w}, b)$ en todo el conjunto de entrenamiento, que contiene $n$ ejemplos, promediamos las pérdidas de los ejemplos y obtenemos la *pérdida* empírica (también llamada *costo* o *función objetivo*):

<!--en:972a26e2-->
Al dividir por $n$, expresamos la función objetivo como una pérdida media por ejemplo. Así, duplicar el tamaño del conjunto de datos no duplica por sí solo la magnitud numérica de la pérdida ni la de sus gradientes. Entrenar el modelo consiste en resolver el problema de optimización

<!--en:08c6aeae-->
Como elevamos los errores al cuadrado, una predicción que se desvía en $10$ recibe cien veces la penalización de una que se desvía en $1$. Por eso, una sola etiqueta errónea puede dominar el ajuste. Para ver hasta qué punto, situemos veinte puntos sobre la recta $y = 2x$ y cambiemos una sola etiqueta por $y^{(6)} = 10{,}000$, como podría ocurrir por un error al introducir los datos. Ajustemos la recta $\hat{y} = wx$, que pasa por el origen, de dos maneras. Primero usamos la expresión en forma cerrada del minimizador de la pérdida cuadrática, $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$. Después buscamos, entre pendientes candidatas espaciadas a intervalos pequeños, la que minimiza el *error absoluto medio* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$:

<!--en:5520ff09-->
Con un solo punto erróneo entre veinte, la pendiente ajustada con la pérdida cuadrática pasa de $2.00$ a $22.88$, mientras que la ajustada con el error absoluto se mantiene en $2.00$. Con la pérdida cuadrática, un error de casi $10{,}000$ influye más en el ajuste que los diecinueve puntos correctos juntos. Con el error absoluto, la penalización solo crece linealmente, por lo que esos diecinueve puntos siguen determinando la pendiente. El comportamiento deseable depende del tipo de ruido que esperemos en las etiquetas. En la :numref:`subsec_normal_distribution_and_squared_loss` deduciremos qué pérdida conviene usar a partir de la distribución del ruido.

<!--en:c632279b-->
## Minimización de la pérdida

<!--en:d165ae79-->
¿Cómo encontramos $(\mathbf{w}^*, b^*)$ cuando hay $d$ características y $n$ ejemplos? La regresión lineal es uno de los pocos modelos de aprendizaje automático que admiten tanto una fórmula exacta en forma cerrada como un optimizador iterativo que funciona a gran escala. Al comparar ambos métodos, veremos por qué en el aprendizaje profundo predominan los métodos iterativos de gradiente.

<!--en:e0f552db-->
### Las ecuaciones normales

<!--en:336a4300-->
Primero podemos incorporar el sesgo escalar $b$ al vector de pesos si añadimos a la matriz de diseño una columna en la que cada elemento vale $1$. Así, cada entrada pasa a ser $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ y el vector de parámetros pasa a ser $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$. Otra opción equivalente es centrar $\mathbf{X}$ e $\mathbf{y}$ restando sus respectivas medias muestrales (véase el ejercicio :exref:`ex_linear-regression-centering`). Si escribimos $\mathbf{X}$ y $\mathbf{w}$ con esta notación aumentada, la pérdida se expresa como

<!--en:767b83e5-->
Podemos hallar el mínimo global por medios puramente algebraicos, sin calcular derivadas. Basta con completar el cuadrado, siempre que $\mathbf{X}^\top\mathbf{X}$ sea invertible. Esto ocurre si y solo si las columnas de $\mathbf{X}$ son linealmente independientes. Para ello se requiere $n \geq d$, donde el número de columnas incluye la columna del sesgo. Definamos $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, de modo que $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Al sumar y restar $\mathbf{X}\hat{\mathbf{w}}$ dentro de la norma y desarrollar el cuadrado, obtenemos

<!--en:3ea1556e-->
Examinemos el término cruzado al final de la expresión:

<!--en:9d1e0b82-->
Este término se anula para *todo* $\mathbf{w}$. Queda la suma de dos normas al cuadrado, ambas no negativas. El primer término, $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$, no depende de $\mathbf{w}$. El segundo, $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$, vale cero si y solo si $\mathbf{w} = \hat{\mathbf{w}}$, ya que $\mathbf{X}$ tiene rango columna completo. Por tanto, $\hat{\mathbf{w}}$ es el único minimizador global. También podríamos llegar a la misma ecuación mediante el cálculo diferencial. Al igualar a cero el gradiente $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$, obtenemos las clásicas *ecuaciones normales*:

<!--en:c69aa201-->
Cuando las columnas de $\mathbf{X}$ son linealmente dependientes (por ejemplo, si dos características son redundantes o si $d > n$), la matriz $\mathbf{X}^\top\mathbf{X}$ es singular. Sigue existiendo un minimizador de mínimos cuadrados, pero hay infinitos vectores de pesos que alcanzan la misma pérdida mínima (ejercicio :exref:`ex_linear-regression-singular-design-matrix`).

<!--en:9b7f0e80-->
En el código, casi nunca conviene calcular $(\mathbf{X}^\top\mathbf{X})^{-1}$ de forma explícita. Las rutinas especializadas en mínimos cuadrados (`lstsq`) usan la factorización QR o la descomposición en valores singulares (SVD), que ofrecen mucha más estabilidad numérica con un costo similar. Comprobemos las ecuaciones normales con la recta que ajustamos a tres puntos en la :numref:`sec_calculus`. Las entradas son $0, 1, 2$, las etiquetas son $1, 1, 0$ y las filas aumentadas tienen la forma $(1, \textrm{input})$. Así, el vector $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ contiene primero el intercepto y luego la pendiente. Comprobamos también que el vector de residuos $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ satisface $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ dentro de la precisión de `float32`:

<!--en:0e7c244a-->
### Los mínimos cuadrados como proyección

<!--en:73ad7360-->
¿Por qué se llaman ecuaciones *normales*? Al anularse el término cruzado, la identidad que expresa la :eqref:`eq_linreg-pythagoras` es precisamente el teorema de Pitágoras en $\mathbb{R}^n$ (:numref:`fig_linreg_projection`). Cuando $\mathbf{w}$ recorre $\mathbb{R}^d$, los posibles vectores de predicción $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ forman un subespacio de dimensión $d$ de $\mathbb{R}^n$, siempre que las columnas sean linealmente independientes. Es el espacio columna de $\mathbf{X}$, es decir, el espacio generado por sus columnas. Por lo general, el vector de etiquetas observadas $\mathbf{y} \in \mathbb{R}^n$ no pertenece a ese subespacio, porque ninguna combinación lineal de las $d$ columnas de la matriz de diseño reproduce las $n$ observaciones con ruido.

<!--en:86d49cf6-->
![Los mínimos cuadrados como proyección ortogonal en $\mathbb{R}^n$. El espacio columna de $\mathbf{X}$ contiene todos los vectores de predicción $\mathbf{X}\mathbf{w}$. El punto de ese espacio más cercano a $\mathbf{y}$ es la proyección ortogonal $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$. El residuo $\mathbf{y} - \hat{\mathbf{y}}$ es perpendicular (normal) a cada columna de $\mathbf{X}$.](../img/mdl-linreg-projection.svg)

<!--en:d6457e04-->
Minimizar $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ equivale a encontrar el punto $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ del espacio columna de $\mathbf{X}$ que esté a menor distancia euclidiana de $\mathbf{y}$. Por geometría elemental, el punto más cercano en un subespacio plano es la *proyección ortogonal* de $\mathbf{y}$ sobre ese subespacio. Es el único punto para el que el vector diferencia $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ es perpendicular (*normal*) a cada columna de $\mathbf{X}$. La condición de que $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ sea ortogonal a todas las columnas de $\mathbf{X}$ se expresa como $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$. Estas son precisamente las ecuaciones normales.

<!--en:f52725f6-->
### Descenso de gradiente estocástico con minilotes

<!--en:0732eeac-->
Si la regresión lineal tiene una solución analítica que cabe en una línea, ¿por qué no detenernos aquí? Dos obstáculos impiden usar soluciones en forma cerrada de manera general en el aprendizaje profundo actual:

<!--en:dc824a33-->
1. **Crecimiento del costo computacional:** Calcular $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ requiere $O(nd^2)$ operaciones y resolver el sistema de $d \times d$ requiere $O(d^3)$. Cuando el conjunto de datos contiene millones de ejemplos y el modelo tiene millones o incluso miles de millones de parámetros, resulta inviable almacenar o invertir una matriz de $d \times d$.

<!--en:8908cc97-->
2. **No linealidad:** En cuanto sustituimos la pérdida cuadrática por otra función objetivo (como la entropía cruzada del :numref:`chap_classification`) o apilamos capas ocultas no lineales (:numref:`chap_perceptrons`), en general ya no existe una solución en forma cerrada.

<!--en:e7daf21a-->
Por eso entrenamos casi todos los modelos de aprendizaje profundo de forma iterativa con el *descenso de gradiente* y sus variantes estocásticas. Como vimos en la :numref:`sec_calculus`, el gradiente $\nabla L(\mathbf{w}, b)$ apunta en la dirección de máximo aumento de la pérdida. Un paso suficientemente pequeño en la dirección *opuesta* reduce la pérdida. Sin embargo, para evaluar el gradiente completo $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$, hay que recorrer los $n$ ejemplos de entrenamiento para actualizar los parámetros una sola vez. Cuando $n = 10^7$, el descenso de gradiente con lote completo es sumamente lento y poco eficiente desde el punto de vista estadístico. El gradiente medio de 100 ejemplos elegidos al azar ya ofrece una estimación útil del gradiente medio de los 10 millones de ejemplos. Cuando la muestra es pequeña en relación con el conjunto de datos, la precisión de la estimación depende principalmente del tamaño de la muestra.

<!--en:78262fff-->
El *descenso de gradiente estocástico con minilotes* (en inglés, minibatch stochastic gradient descent), abreviado como SGD con minilotes, aprovecha esta redundancia estadística. En cada paso $t$, elegimos al azar un *minilote* (en inglés, minibatch) $\mathcal{B}_t \subset \{1, \ldots, n\}$ de $|\mathcal{B}|$ ejemplos. Promediamos los gradientes de la pérdida solo sobre $\mathcal{B}_t$ y actualizamos los parámetros con una *tasa de aprendizaje* (en inglés, learning rate), es decir, un tamaño de paso positivo $\eta > 0$:

<!--en:b6a9571e-->
Como elegimos $\mathcal{B}_t$ mediante muestreo uniforme del conjunto de entrenamiento, el gradiente de minilote es un *estimador insesgado* (en inglés, unbiased estimator) del verdadero gradiente del lote completo. Su error estándar decrece como $1/\sqrt{|\mathcal{B}|}$. En la regresión lineal con la pérdida cuadrática de la :eqref:`eq_mse`, al derivar explícitamente $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ obtenemos la regla de actualización

<!--en:c4521f1e-->
Veamos qué aporta cada término. El escalar $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ es el error de predicción con signo del ejemplo $i$. Si el modelo sobreestima el valor objetivo ($\hat{y}^{(i)} > y^{(i)}$), la contribución de ese ejemplo a la actualización resta un múltiplo de $\mathbf{x}^{(i)}$ al vector $\mathbf{w}$ y reduce ligeramente $b$. Así tiende a acercar la siguiente predicción para ese ejemplo a $y^{(i)}$. Conviene distinguir dos conceptos. Tanto $\mathbf{w}$ como $b$ son *parámetros del modelo* que aprendemos mediante la optimización. En cambio, el tamaño del minilote $|\mathcal{B}|$ y la tasa de aprendizaje $\eta$ son *hiperparámetros* que elegimos antes de iniciar el entrenamiento. Para ajustarlos usamos datos reservados para la validación, como veremos en la :numref:`sec_generalization_basics`.

<!--en:8d67b747-->
### El ruido del gradiente y la tasa de aprendizaje

<!--en:949f19e0-->
¿En qué se diferencia la trayectoria del SGD con minilotes de la del descenso de gradiente con lote completo? Consideremos las curvas de nivel de la pérdida empírica $L(\mathbf{w})$ alrededor de la solución de mínimos cuadrados $\hat{\mathbf{w}}$ (:numref:`fig_linreg_gd_sgd`). En cada paso, el descenso de gradiente con lote completo calcula el gradiente de $L$ sobre los $n$ ejemplos. Así, la trayectoria cruza suavemente las curvas de nivel elípticas hasta llegar al mínimo $\hat{\mathbf{w}}$, siempre que $\eta$ no sea tan grande que el método sobrepase el mínimo y diverja.

<!--en:3dcf5ae0-->
El SGD con minilotes sigue otra trayectoria. Incluso en el mínimo global $\hat{\mathbf{w}}$, donde el gradiente medio de los $n$ ejemplos es cero, los ejemplos con ruido siguen teniendo residuos distintos de cero, $\hat{y}^{(i)} - y^{(i)} \neq 0$. En un minilote aleatorio $\mathcal{B}_t$, los gradientes de los ejemplos casi nunca se anulan entre sí. Por eso, con una tasa de aprendizaje constante $\eta$, el SGD con minilotes desciende con rapidez hasta un pequeño entorno de $\hat{\mathbf{w}}$. A partir de ahí fluctúa indefinidamente dentro de una *bola de ruido* (en inglés, noise ball) alrededor de $\hat{\mathbf{w}}$, cuyo radio al cuadrado es proporcional a $\eta / |\mathcal{B}|$.

<!--en:2656cc7a-->
![El descenso de gradiente con lote completo (en negro) avanza suavemente en sentido opuesto al gradiente de $L$ hasta el mínimo $\hat{\mathbf{w}}$ y recorre los $n$ ejemplos en cada paso. El SGD con minilotes (en color) da $n/|\mathcal{B}|$ pasos de bajo costo por pasada con estimaciones ruidosas del gradiente y desciende con rapidez hasta una pequeña bola de ruido alrededor de $\hat{\mathbf{w}}$. Al reducir la tasa de aprendizaje a la cuarta parte (derecha), la bola se hace más pequeña.](../img/mdl-linreg-gd-sgd.svg)

<!--en:d36fbf7d-->
Al reducir $\eta$ a la mitad o duplicar $|\mathcal{B}|$, disminuye el tamaño final de la bola de ruido. Si durante el entrenamiento reducimos la tasa de aprendizaje a un ritmo adecuado, de modo que $\eta \to 0$, los parámetros pueden converger a $\hat{\mathbf{w}}$ (véase el :numref:`chap_optimization`). En la práctica, rara vez conviene alcanzar el mínimo de la pérdida de entrenamiento con diez decimales de precisión. Buscamos un error bajo en datos *nunca vistos*. La propia solución $\hat{\mathbf{w}}$ se aparta de los parámetros verdaderos de la población por un error estadístico de estimación del orden de $1/\sqrt{n}$. Las pequeñas fluctuaciones de la optimización dentro de ese margen de incertidumbre no perjudican la generalización.

<!--en:8723eb32-->
### Vectorización para acelerar los cálculos

<!--en:98621d3d-->
Al implementar las actualizaciones por minilotes de la :eqref:`eq_linreg_batch_update`, nunca recorra los ejemplos $i \in \mathcal{B}_t$ uno por uno con un bucle en Python. En su lugar, *vectorizamos* el cálculo. Expresamos la pasada hacia adelante (en inglés, forward pass) y el paso de gradiente de todo el minilote como operaciones sobre arrays y matrices. Las bibliotecas de C++/CUDA reciben estas operaciones y las ejecutan en paralelo en unidades vectoriales SIMD o en núcleos de GPU.

<!--en:f02b9c5e-->
Para comprobar la diferencia, midamos cuánto tardamos en predecir las etiquetas de $n = 1{,}000$ ejemplos con los pesos $\mathbf{w} = (2, -3.4)^\top$ y el sesgo $b = 4.2$. Primero calculamos una predicción por ejemplo con un bucle `for` en Python y luego calculamos las de los $1{,}000$ ejemplos a la vez con un único producto matricial en la expresión `X @ w + b`:

<!--en:8ba88358-->
La función auxiliar `seconds` hace primero una llamada de calentamiento para que el tiempo medido excluya los costos iniciales de preparación y compilación JIT. Antes de detener el cronómetro, llama a `wait` porque los frameworks para GPU y otros aceleradores envían las operaciones de forma asíncrona y pueden devolver el control a Python mientras el hardware sigue calculando.

<!--en:30075075-->
Aunque ambos métodos efectúan las mismas operaciones aritméticas, calcular las $1{,}000$ predicciones en una sola llamada vectorizada es cientos de veces más rápido. En cada ejemplo, el bucle incurre en el costo adicional del intérprete de Python y en la latencia de lanzamiento de kernel. La multiplicación de matrices incurre en ese costo adicional una sola vez y entrega todo el lote a una única rutina compilada de álgebra lineal. A lo largo del libro, el hábito más importante para escribir código rápido de aprendizaje profundo es vectorizar los cálculos de cada minilote. Así sustituimos $n$ productos internos $\mathbf{w}^\top\mathbf{x}^{(i)}$ por un solo producto matriz-vector $\mathbf{X}\mathbf{w}$.

<!--en:928a6b07-->
## Pérdida cuadrática y ruido gaussiano

<!--en:5060e633-->
Hasta ahora justificamos la pérdida cuadrática $\frac{1}{2}(\hat{y} - y)^2$ por su interpretación geométrica y por la sencillez de sus derivadas. Planteémonos ahora la pregunta más profunda que se hizo Gauss. *¿Bajo qué supuesto probabilístico sobre los datos resulta estadísticamente óptimo minimizar el error cuadrático?*

<!--en:72bae4b6-->
### La distribución normal

<!--en:e56cf8da-->
Recordemos la distribución normal (o gaussiana) de media $\mu$ y varianza $\sigma^2$ (desviación estándar $\sigma$). Su densidad de probabilidad es

<!--en:2630cf8a-->
La curva de esta densidad tiene forma de campana simétrica centrada en $\mu$. La desviación estándar $\sigma$ determina su anchura. Aproximadamente el 68 % de la probabilidad se concentra a una distancia de la media menor o igual que $\sigma$, y cerca del 95 %, a una distancia menor o igual que $2\sigma$. Las desviaciones extremas son muy improbables porque la desviación *al cuadrado* $(x - \mu)^2$ aparece con signo negativo en el exponente. A una distancia de $5\sigma$ de la media, la densidad vale $e^{-12.5} \approx 4 \times 10^{-6}$ veces la densidad máxima. Escribimos $\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ para denotar una variable aleatoria con distribución normal. La suma de muchas perturbaciones pequeñas e independientes tiende a seguir una distribución normal (:numref:`subsec_mdl-gaussian-clt`). Por eso, la distribución gaussiana es un modelo de partida natural para el ruido de medición de comportamiento regular.

<!--en:0bcbd8c4-->
En términos formales, en la regresión lineal con ruido gaussiano aditivo suponemos que cada etiqueta observada es la suma de la señal lineal y un término de ruido normal independiente:

<!--en:2fefe4bb-->
Con este modelo, la media condicional $\mathbb{E}[y \mid \mathbf{x}]$ es, en efecto, $\mathbf{w}^\top \mathbf{x} + b$, como vimos en la :numref:`subsec_linear_model`. Las etiquetas se dispersan simétricamente a ambos lados de la recta, y la escala del ruido $\sigma$ es la misma para cada entrada $\mathbf{x}$ (:numref:`fig_linreg_gaussian_noise`).

<!--en:2201da38-->
![Modelo de ruido gaussiano. Para cada entrada $x$, la etiqueta $y$ se extrae de una distribución normal cuya densidad $p(y \mid x)$ está centrada en la recta $wx + b$ y tiene la misma anchura en todos los puntos.](../img/mdl-linreg-gaussian-noise.svg)

<!--en:73a5f16e-->
### Máxima verosimilitud

<!--en:bde000ad-->
En este modelo de ruido gaussiano aditivo, dadas las características $\mathbf{x}$, la distribución condicional de la etiqueta observada $y$ es normal con media $\mathbf{w}^\top\mathbf{x} + b$ y varianza $\sigma^2$:

<!--en:9e960224-->
Según el principio de *máxima verosimilitud* (en inglés, maximum likelihood), elegimos $(\mathbf{w}, b)$ para maximizar la densidad de probabilidad conjunta de las etiquetas observadas $\{y^{(1)}, \ldots, y^{(n)}\}$ dadas las entradas $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$. Si los ejemplos se extraen de forma independiente, la verosimilitud del conjunto de datos se factoriza como el producto $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Maximizar este producto positivo equivale a minimizar el opuesto de su logaritmo, la *log-verosimilitud negativa* (en inglés, negative log-likelihood):

<!--en:075e341c-->
Examinemos los dos términos del lado derecho. El primero, $\frac{n}{2}\log(2\pi\sigma^2)$, no depende de $\mathbf{w}$ ni de $b$. El segundo es $\frac{n}{\sigma^2} L(\mathbf{w}, b)$. Se obtiene al multiplicar la pérdida cuadrática media (la mitad del error cuadrático medio) por la constante positiva $n/\sigma^2$. Por tanto, con ruido gaussiano independiente y homocedástico, al minimizar la pérdida cuadrática obtenemos el *estimador de máxima verosimilitud* de $(\mathbf{w}, b)$, sea cual sea el valor de $\sigma^2$.

<!--en:994708f3-->
### Elección de la pérdida a partir de un modelo de ruido

<!--en:d0a5fce2-->
¿Qué ocurre con la pérdida cuadrática cuando el ruido *no* es gaussiano? Para responder no hace falta recurrir a la verosimilitud. Fijemos una entrada $\mathbf{x}$ y preguntémonos qué número $c$ minimiza el error cuadrático esperado $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$. Al igualar a cero la derivada $2(c - \mathbb{E}[y \mid \mathbf{x}])$, obtenemos la media condicional $c = \mathbb{E}[y \mid \mathbf{x}]$ para cualquier distribución del ruido de varianza finita. En cambio, el error absoluto esperado $\mathbb{E}[|y - c| \mid \mathbf{x}]$ alcanza su mínimo en la *mediana* condicional. Si asignamos un costo de $q$ a cada unidad de subestimación y de $1 - q$ a cada unidad de sobreestimación, el minimizador pasa a ser el cuantil de orden $q$. Para pronosticar la demanda, a menudo interesa más conocer el nivel que esta no supera en el 90 % de los casos que conocer su media. Quienes elaboran estos pronósticos llaman a esta pérdida *pérdida cuantílica* (en inglés, pinball loss). La etiqueta alterada de la :numref:`subsec_linear-regression-loss-function` ilustró esta diferencia. Un solo valor extremo desplazó la media hacia él, mientras que la mediana se mantuvo igual. Por tanto, al elegir la pérdida elegimos qué estadístico de $y$ predice el modelo, sea cual sea la distribución del ruido.

<!--en:5c0b6ed5-->
La relación con la máxima verosimilitud nos da un criterio para diseñar funciones de pérdida cuando el ruido gaussiano *no* describe bien la realidad (:numref:`fig_linreg-loss-menu`):

<!--en:0f1fd16e-->
| Tipo de salida | Modelo de ruido | Pérdida (log-verosimilitud negativa) | Estadístico que se predice |

<!--en:63c4f684-->
| valores reales con ruido de comportamiento regular | gaussiano | error cuadrático (esta sección) | media de $y$ |

<!--en:bb73e177-->
| valores reales con valores atípicos o distribuciones de colas pesadas | de Laplace | error absoluto (ejercicio :exref:`ex_linear-regression-laplace-noise`) | mediana de $y$ |

<!--en:58dcb058-->
| valores positivos con fluctuaciones multiplicativas (precios) | gaussiano en $\log y$ | error cuadrático en $\log y$ (ejercicio :exref:`ex_linear-regression-beyond-gaussian-noise`) | media de $\log y$ |

<!--en:8dde0231-->
| recuentos (ventas, llegadas) | de Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (ejercicio :exref:`ex_linear-regression-counting-apples`) | media de $y$ |

<!--en:0c768553-->
- **Valores atípicos en distribuciones de colas pesadas (ruido de Laplace $\rightarrow$ pérdida $\ell_1$):** A veces, una medición errónea produce un valor atípico extremo. Como $(\hat{y} - y)^2$ crece de forma cuadrática, basta ese punto para desviar la recta ajustada hacia él. Si modelamos el ruido con la distribución de Laplace $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$, cuyas colas exponenciales son más pesadas que las gaussianas, la log-verosimilitud negativa equivale, salvo constantes de escala y aditivas, a la pérdida por *error absoluto* ($\ell_1$), $|\hat{y} - y|$ (ejercicio :exref:`ex_linear-regression-laplace-noise`). Por muy alejado que esté el valor atípico, el gradiente de esta pérdida respecto a la predicción vale $\pm 1$.

<!--en:e2e5578b-->
- **Suavidad en el óptimo y robustez ante valores atípicos (pérdida de Huber):** La función $|\hat{y} - y|$ tiene un vértice en cero, donde su derivada salta de $-1$ a $+1$. Por eso, en la práctica se suele usar la *pérdida de Huber*, que une un tramo cuadrático para residuos pequeños ($|\hat{y} - y| \leq \delta$) con tramos lineales para residuos grandes ($|\hat{y} - y| > \delta$).

<!--en:dc8379fd-->
- **Datos de recuento (ruido de Poisson):** Cuando el valor objetivo $y \in \{0, 1, 2, \ldots\}$ es un recuento discreto (como el número de clientes que llegan cada día), la verosimilitud de Poisson da lugar a una log-verosimilitud negativa convexa (ejercicio :exref:`ex_linear-regression-counting-apples`).

<!--en:76fe0f6d-->
![A la derecha se muestran tres funciones de pérdida para regresión y a la izquierda, las densidades de ruido $p(\epsilon) \propto \exp(-l(\epsilon))$ que corresponden a las dos primeras según el principio de máxima verosimilitud. El error cuadrático corresponde a la distribución gaussiana y el error absoluto a la de Laplace. La pérdida de Huber combina rasgos de ambas pérdidas. El recuadro en escala logarítmica muestra que las colas de la distribución de Laplace son más pesadas.](../img/mdl-linreg-loss-menu.svg)

<!--en:f32be0ae-->
## La regresión lineal como red neuronal

<!--en:795cd6b5-->
Para relacionar la regresión lineal con las arquitecturas profundas de capítulos posteriores, podemos representarla como una red neuronal de una sola capa (:numref:`fig_single_neuron`). En el diagrama, las características $x_1, \ldots, x_d$ corresponden a los nodos de la *capa de entrada* (en inglés, input layer). Los pesos sinápticos $w_1, \ldots, w_d$ ponderan las conexiones de esos nodos con una única unidad de cálculo $o_1$ en la *capa de salida* (en inglés, output layer). Esta unidad suma las entradas ponderadas, añade el sesgo $b$ y produce la predicción $\hat{y} = o_1$.

<!--en:886e9ec2-->
![La regresión lineal es una red neuronal de una sola capa (una sola neurona artificial).](../img/singleneuron.svg)

<!--en:a61d2166-->
Por convención, solo contamos las capas que contienen parámetros ajustables. Por eso, la regresión lineal es una red de *una sola capa*. Como todas las características de entrada se conectan al nodo de salida, esta capa recibe el nombre de *capa totalmente conectada* (en inglés, fully connected layer) o *capa densa*. De forma análoga, cada neurona de la corteza cerebral integra señales ponderadas de miles de sinapsis en sus dendritas. Esta analogía inspiró a pioneros como McCulloch y Pitts :cite:`McCulloch.Pitts.1943`, aunque en este libro nos centramos en las matemáticas y la ingeniería que permiten combinar estas capas para formar redes profundas.

<!--en:30ac03ff-->
## Resumen

<!--en:e0306239-->
La regresión lineal predice un valor objetivo continuo mediante una combinación afín de las características, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$. La pérdida $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ mide el desajuste entre las predicciones y los valores observados y equivale a la mitad del error cuadrático medio. La solución en forma cerrada de las ecuaciones normales $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ tiene una interpretación geométrica. El vector de predicciones es la proyección ortogonal de $\mathbf{y}$ sobre el espacio columna de $\mathbf{X}$. Sin embargo, formar y resolver ese sistema de $d \times d$ requiere $O(nd^2 + d^3)$ operaciones, y el método no se generaliza a las redes no lineales. El descenso de gradiente estocástico con minilotes actualiza los parámetros mediante operaciones matriciales vectorizadas sobre minilotes aleatorios $\mathcal{B}_t$. Con $O(|\mathcal{B}|d)$ operaciones por paso, los parámetros llegan rápidamente a una pequeña bola de ruido alrededor del óptimo. Desde el punto de vista estadístico, minimizar el error cuadrático equivale a estimar los parámetros por máxima verosimilitud cuando el ruido es gaussiano y aditivo. Al sustituir el modelo gaussiano por distribuciones de colas más pesadas o por distribuciones discretas, se obtienen otras pérdidas, como el error absoluto y la log-verosimilitud negativa de Poisson.

<!--en:2294243a-->
## Ejercicios

<!--en:f495c64b-->
1. **Intercepto y centrado.** Añadir a cada entrada una característica constante de valor $1$ convierte el modelo afín $\mathbf{w}^\top \mathbf{x} + b$ en un modelo lineal en $(\mathbf{x}, 1)$. Centrar los datos es otra forma de eliminar el término de sesgo. Sean $\bar{\mathbf{x}}$ y $\bar{y}$ las medias de las características y de las etiquetas, respectivamente, en el conjunto de entrenamiento.
    1. Demuestre que todo minimizador $(\hat{\mathbf{w}}, \hat{b})$ de la pérdida cuadrática satisface $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$. Deduzca que los errores $\hat{y}^{(i)} - y^{(i)}$ de un ajuste por mínimos cuadrados con término de sesgo suman cero.
    1. Demuestre que $\hat{\mathbf{w}}$ resuelve el problema de mínimos cuadrados al ajustar un modelo sin término de sesgo a los datos centrados $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$.
   :exlabel:`ex_linear-regression-centering`

<!--en:9959b933-->
1. **Ruido de Laplace.** Suponga que el ruido aditivo $\epsilon$ sigue la distribución de Laplace con escala $1$ (véase la :numref:`sec_mdl-distributions`), es decir, que su densidad es $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Escriba la expresión explícita de la log-verosimilitud negativa de los datos según el modelo, $-\log p(\mathbf y \mid \mathbf X)$.
    1. Determine si existe una solución en forma cerrada.
    1. Escriba la regla de actualización del descenso de gradiente estocástico con minilotes para $(\mathbf{w}, b)$ con esta pérdida, en la forma de la :eqref:`eq_linreg_batch_update`. Use $0$ en el origen, donde $|\cdot|$ no tiene derivada, y en los demás puntos use su pendiente $\operatorname{sign}(\cdot) = \pm 1$. Un valor que sustituye así a la derivada se llama *subgradiente*. Compare cómo depende del error de cada ejemplo la magnitud de su contribución a la actualización con esta pérdida y con la pérdida cuadrática.
    1. [code] Aplique esta actualización a los datos con la etiqueta alterada de la :numref:`subsec_linear-regression-loss-function` para ajustar una recta que pase por el origen. Use todo el conjunto de datos en cada paso y una tasa de aprendizaje de 0.002 durante 2000 pasos a partir de $w = 0$. El minimizador del error absoluto es exactamente $w = 2$. ¿Qué valor se obtiene al final de las iteraciones? Explique por qué los valores sucesivos no se estabilizan en el minimizador y proponga una solución.
   :exlabel:`ex_linear-regression-laplace-noise`

<!--en:d43e1c94-->
1. **Más allá del ruido gaussiano.** Suponga que usa la regresión para estimar el precio de viviendas o de acciones.
    1. Modele el precio directamente como $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$, con $\epsilon \sim \mathcal{N}(0, \sigma^2)$, y tome $\sigma = 100{,}000$ dólares. Para una vivienda cuyo precio predicho es de $50{,}000$ dólares, calcule la probabilidad de que el precio sea negativo según el modelo. Explique por qué un único valor de $\sigma$ no sirve a la vez para esta vivienda y para otra cuyo precio predicho es de $5{,}000{,}000$ dólares.
    1. Use ahora el logaritmo del precio como valor objetivo de la regresión, $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$, donde el ruido $\epsilon \sim \mathcal{N}(0, \sigma^2)$ actúa en la escala logarítmica. Calcule la media y la desviación estándar condicionales del precio y demuestre que su cociente no depende de $\mathbf{x}$. Determine si $\exp(\mathbf{w}^\top \mathbf{x} + b)$ es una predicción insesgada del precio. El modelo de Black-Scholes para la valoración de opciones también supone ruido gaussiano en la escala logarítmica :cite:`Black.Scholes.1973`.
   :exlabel:`ex_linear-regression-beyond-gaussian-noise`

<!--en:dcaedd89-->
1. **Recuento de manzanas.** Suponga que quiere usar la regresión para estimar el *número* de manzanas que se venden en una tienda de alimentos.
    1. Identifique los problemas que plantea un modelo de ruido gaussiano aditivo para este tipo de valor objetivo.
    1. La [distribución de Poisson](https://en.wikipedia.org/wiki/Poisson_distribution) modela recuentos. Su función de probabilidad es $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, donde $\nu > 0$ es la tasa y $k \in \{0, 1, 2, \ldots\}$ es el recuento observado. Demuestre que $\mathbb{E}[k] = \nu$.
    1. Deduzca la log-verosimilitud negativa de un recuento $k$ con una tasa $\nu(\mathbf{x})$ que depende de las características. Omita los términos que no dependen de los parámetros y compruebe que el resultado coincide con la expresión de la tabla de la :numref:`subsec_linreg-loss-menu`.
    1. Compare las parametrizaciones $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ y $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$. Determine en cada caso si se cumple $\nu(\mathbf{x}) > 0$ para todos los valores de las entradas y los parámetros. Indique qué consecuencia tiene esto para la pérdida del apartado (c). Para la segunda parametrización, escriba esa pérdida en función de $(\mathbf{w}, b)$.
   :exlabel:`ex_linear-regression-counting-apples`

<!--en:6eb7459c-->
1. [code] **Tamaño de la bola de ruido.** Genere $n = 1{,}000$ ejemplos con dos características extraídas de $\mathcal{N}(0, 1)$ y etiquetas $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$, donde $\mathbf{w}^* = (2, -3.4)$ y $\epsilon \sim \mathcal{N}(0, 1)$. Calcule la solución de mínimos cuadrados $\hat{\mathbf{w}}$ con `lstsq`.
    1. Ajuste un modelo sin término de sesgo mediante SGD con minilotes. Parta de $\hat{\mathbf{w}}$ y use minilotes de 10 ejemplos y una tasa de aprendizaje $\eta = 0.1$ durante 20 000 pasos. Estime la distancia cuadrática media $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ entre los valores sucesivos de los pesos y $\hat{\mathbf{w}}$.
    1. Repita el experimento para $\eta \in \{0.05, 0.025\}$ y para tamaños de minilote de 20 y 40. Compruebe que la distancia cuadrática media es aproximadamente proporcional a $\eta / |\mathcal{B}|$.
    1. ¿Por qué la distancia cuadrática media no depende de la distancia entre $\hat{\mathbf{w}}$ y $\mathbf{w}^*$? ¿Qué cambiaría si las etiquetas no tuvieran ruido alguno?

<!--en:fbf14b38-->
1. **Matriz de diseño singular.** ● Si la matriz de diseño tiene rango columna completo, el minimizador de mínimos cuadrados es único. Suponga ahora que $\mathbf{X}^\top \mathbf{X}$ es singular.
    1. Demuestre que aun así existe un minimizador de $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$ y caracterice el conjunto de todos los minimizadores.
    1. Escriba la descomposición en valores singulares como $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, donde $\mathbf{U}$ y $\mathbf{V}$ son matrices ortogonales y $\boldsymbol{\Sigma}$ es una matriz diagonal rectangular que contiene en su diagonal los valores singulares no negativos de la matriz de diseño. La pseudoinversa de Moore-Penrose es

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       donde $\boldsymbol{\Sigma}^{\dagger}$ se obtiene al tomar la transpuesta de $\boldsymbol{\Sigma}$ y sustituir cada elemento distinto de cero por su recíproco. Demuestre que $\mathbf{X}^{\dagger}\mathbf{y}$ es el minimizador de norma mínima del conjunto del apartado (a).
    1. Si se parte de $\mathbf{w} = \mathbf{0}$, ¿a qué minimizador converge el descenso de gradiente? Indique si la respuesta cambia al usar el descenso de gradiente estocástico con minilotes.
   :exlabel:`ex_linear-regression-singular-design-matrix`

<!--en:d3b799d2-->
[Discusiones](https://d2l.discourse.group/t/40)

<!--en:d23194e9-->
[Discusiones](https://d2l.discourse.group/t/258)

<!--en:6b5d1ed8-->
[Discusiones](https://d2l.discourse.group/t/259)

<!--en:6a82bf78-->
[Discusiones](https://d2l.discourse.group/t/17973)

<!--en:c362f1f2-->
Regresión lineal: teoría, geometría y optimización estocástica<br>
**modelo afín · pérdida cuadrática · ecuaciones normales · proyección ortogonal · SGD con minilotes · estimación por máxima verosimilitud con ruido gaussiano**

<!--en:a4930c50-->
::: {.slide title="Predicción de cantidades continuas a partir de características"}

<!--en:c6ba802c-->
[Motivación y formulación del problema]{.kicker}

<!--en:6a260407-->
La regresión predice un valor objetivo numérico continuo a partir de covariables observadas:

<!--en:9c582b5e-->
- **Tarea concreta:** Estimar el precio de venta $y \in \mathbb{R}$ de una casa (de $150\text{ m}^2$, construida hace $20\text{ years}$) a partir de un conjunto de entrenamiento con $n$ ventas anteriores $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$.

<!--en:1c298496-->
- **Características y etiquetas:** Cada ejemplo $i$ se describe mediante un vector de características $\mathbf{x}^{(i)} = (x_1^{(i)}, \ldots, x_d^{(i)})^\top \in \mathbb{R}^d$ y un valor objetivo escalar observado $y^{(i)} \in \mathbb{R}$.

<!--en:74986b90-->
- **Supuesto central:** En promedio, el valor objetivo es una función afín de las características. Al valor observado contribuye además un ruido de medición que no se modela.

<!--en:b375a749-->
Al ajustar un plano a las ventas anteriores, se obtiene una regla en forma cerrada que se aplica directamente para estimar el precio de cualquier casa $\mathbf{x}$ que no figure en el conjunto de entrenamiento.

<!--en:1eb82e9e-->
::: {.slide title="El modelo afín: pesos y sesgo"}

<!--en:9a30ca2b-->
[La clase de modelos]{.kicker}

<!--en:20d43693-->
- **Pendientes marginales ($\mathbf{w} \in \mathbb{R}^d$):** Con $w_{\textrm{area}} = 3{,}000\text{ \$/m}^2$ y $w_{\textrm{age}} = -1{,}000\text{ \$/yr}$, cada metro cuadrado adicional suma $\$3{,}000$ al precio y cada año de antigüedad resta $\$1{,}000$.

<!--en:b367a0e9-->
- **Intercepto o sesgo ($b \in \mathbb{R}$):** Con $b = \$50{,}000$, el precio estimado de la casa de $150\text{ m}^2$ y $20$ años de antigüedad es de $\$480{,}000$. Al conservar $b$, el hiperplano ajustado ya no tiene que pasar por el origen $\mathbf{x} = \mathbf{0}$.

<!--en:3ad7d4ac-->
::: {.slide title="Vectorización con la matriz de diseño para todo el conjunto de datos"}

<!--en:a276c29b-->
[Formulación matricial]{.kicker}

<!--en:f6d5945c-->
- **Compatibilidad de las formas:** Al multiplicar la matriz de diseño $\mathbf{X} \in \mathbb{R}^{n \times d}$ por el vector columna $\mathbf{w} \in \mathbb{R}^{d \times 1}$, se obtiene $\mathbf{X}\mathbf{w}$ de forma $(n, 1)$. Mediante broadcasting se suma $b$ a cada una de las $n$ filas.

<!--en:835ae5b7-->
- **Incorporación del sesgo:** Al añadir una columna de unos para formar $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$, la aplicación afín se reduce a un solo producto matricial $\tilde{\mathbf{X}}\tilde{\mathbf{w}}$.

<!--en:1f79084f-->
::: {.slide title="La función de pérdida cuadrática"}

<!--en:39883335-->
[Medida del error de ajuste]{.kicker}

<!--en:6fec90e6-->
Para medir cuánto se aproximan las predicciones $\hat{y}^{(i)}$ a los valores objetivo observados $y^{(i)}$, se elevan al cuadrado los residuos verticales del conjunto de entrenamiento y se toma la mitad de su media:

<!--en:9373ca6a-->
- **Residuo ($r^{(i)} = \hat{y}^{(i)} - y^{(i)}$):** Diferencia vertical con signo entre el punto que predice la recta y el punto observado.

<!--en:33aba9b8-->
- **Razón del factor $1/2$:** Solo simplifica el álgebra porque cancela el factor $2$ que aparece al derivar, sin alterar $\operatorname{argmin}_{\mathbf{w}, b} L(\mathbf{w}, b)$.

<!--en:9c1433cd-->
- **Razón para dividir por $n$:** Al normalizar por el tamaño de la muestra, la pérdida y sus gradientes conservan su escala numérica cuando cambia el tamaño del conjunto de datos.

<!--en:07265484-->
::: {.slide title="Sensibilidad de la pérdida cuadrática a los valores atípicos"}

<!--en:d1e48a27-->
[Limitación estadística]{.kicker}

<!--en:5d02493e-->
- **Penalización cuadrática frente a influencia limitada:** Al cambiar una sola etiqueta a $10{,}000$, la pendiente de mínimos cuadrados pasa de $2.00$ a $22.88$. Con el error absoluto medio ($\frac{1}{n}\sum_i |\hat{y}^{(i)} - y^{(i)}|$), el subgradiente del error absoluto de cada ejemplo respecto a la predicción vale $\pm 1$ antes de promediar si el residuo es distinto de cero. La pendiente se mantiene en $w = 2.00$.

<!--en:426b58f6-->
::: {.slide title="Solución en forma cerrada mediante las ecuaciones normales"}

<!--en:22c3b826-->
[Optimización analítica]{.kicker}

<!--en:dd62b50a-->
Con la notación aumentada $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}] \in \mathbb{R}^{n \times (d+1)}$, la gráfica de la pérdida empírica tiene forma de cuenco y corresponde a la función cuadrática convexa $L(\tilde{\mathbf{w}}) = \frac{1}{2n}\|\tilde{\mathbf{X}}\tilde{\mathbf{w}} - \mathbf{y}\|_2^2$:

<!--en:73692f61-->
- **Descomposición pitagórica:** Para cualquier vector candidato $\tilde{\mathbf{w}}$, al desarrollar $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$ en torno a una solución $\hat{\tilde{\mathbf{w}}}$ se obtiene $\|\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}\|_2^2 + \|\tilde{\mathbf{X}}(\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}})\|_2^2$, porque el término cruzado se anula al ser $(\mathbf{y} - \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}})^\top\tilde{\mathbf{X}}$ idénticamente cero.

<!--en:97280049-->
- **Condición de unicidad:** Si las $d + 1$ columnas de $\tilde{\mathbf{X}}$ son linealmente independientes (lo que exige $n \geq d + 1$), la matriz de Gram $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ es estrictamente definida positiva y la solución $\hat{\tilde{\mathbf{w}}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ es única.

<!--en:e1970266-->
- **Colinealidad ($d > n$ o características duplicadas):** Si $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ es singular, infinitos vectores de pesos alcanzan la misma pérdida mínima. La función `lstsq` devuelve la solución de norma mínima $\tilde{\mathbf{X}}^\dagger \mathbf{y}$ si emplea un método QR o SVD adecuado para matrices de rango deficiente.

<!--en:dd979125-->
::: {.slide title="Ejemplo resuelto y riesgo numérico de la inversión de matrices"}

<!--en:caa0b322-->
[Las ecuaciones normales en código]{.kicker}

<!--en:1e14db6d-->
- **Por qué evitar `inv(X.T @ X)`:** Al formar el producto $\mathbf{X}^\top\mathbf{X}$, el número de condición se eleva al cuadrado ($\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$). Las rutinas especializadas (`lstsq`) factorizan $\mathbf{X}$ directamente mediante QR o SVD con $O(nd^2)$ operaciones de punto flotante.

<!--en:b703ae1b-->
::: {.slide title="Interpretación geométrica de los mínimos cuadrados como proyección ortogonal"}

<!--en:8117e0d0-->
[Por qué se llaman ecuaciones «normales»]{.kicker}

<!--en:edbc804a-->
En el espacio de observaciones $\mathbb{R}^n$, al variar $\tilde{\mathbf{w}} \in \mathbb{R}^{d+1}$, los vectores de predicción recorren un subespacio de dimensión $(d+1)$ si las columnas son linealmente independientes. Ese subespacio es el espacio columna $\operatorname{col}(\tilde{\mathbf{X}})$:

<!--en:2e76abe9-->
- **Punto más cercano en un subespacio:** El vector de observaciones con ruido $\mathbf{y} \in \mathbb{R}^n$ casi nunca pertenece a $\operatorname{col}(\tilde{\mathbf{X}})$. Al minimizar $\|\mathbf{y} - \tilde{\mathbf{X}}\tilde{\mathbf{w}}\|_2^2$, se obtiene el punto más cercano, $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}}$.

<!--en:29dceb9a-->
- **Ortogonalidad del residuo:** El segmento más corto entre $\mathbf{y}$ y el subespacio es perpendicular (*normal*) al subespacio. Por tanto, el residuo $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$ cumple la igualdad
  $$\tilde{\mathbf{X}}^\top \mathbf{r} = \mathbf{0}$$

<!--en:fa193c3d-->
- **Los residuos suman cero:** Como la columna del sesgo $\mathbf{1}$ pertenece a $\operatorname{col}(\tilde{\mathbf{X}})$, se cumple $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$ en todo ajuste por mínimos cuadrados con intercepto.

<!--en:1037f102-->
::: {.slide title="Por qué el aprendizaje profundo recurre al SGD con minilotes"}

<!--en:433872aa-->
[De la solución en forma cerrada a la optimización iterativa]{.kicker}

<!--en:92d06aa5-->
- **Costo cúbico en el número de parámetros ($O(nd^2 + d^3)$):** Con $d = 10^8$ parámetros, almacenar una matriz de Gram de $d \times d$ requeriría $40\text{ petabytes}$ de RAM.

<!--en:74092151-->
- **Redundancia del conjunto de datos ($n \gg |\mathcal{B}|$):** El descenso de gradiente con lote completo recorre los $n = 10^7$ ejemplos antes de dar un solo paso, aunque $|\mathcal{B}| = 64$ ejemplos elegidos al azar ya indican casi la misma dirección de descenso.

<!--en:75bff399-->
- **Modelos profundos sin solución analítica:** Con entropía cruzada o capas ocultas no lineales, las ecuaciones normales no proporcionan una solución en forma cerrada.

<!--en:ec5f0e38-->
::: {.slide title="Funcionamiento del descenso de gradiente estocástico con minilotes"}

<!--en:f067ead7-->
[La regla de actualización más utilizada]{.kicker}

<!--en:e9cb879b-->
- **Corrección según el error:** Cada ejemplo $i \in \mathcal{B}_t$ modifica $\mathbf{w}$ al sumarle un múltiplo de $-\mathbf{x}^{(i)}$ cuyo coeficiente es proporcional al residuo $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$.

<!--en:92995534-->
- **Estimador insesgado:** Con el muestreo uniforme se obtiene $\mathbb{E}[\nabla L_{\mathcal{B}_t}] = \nabla L$, con error estándar $\propto 1/\sqrt{|\mathcal{B}|}$. Durante el entrenamiento se aprenden los *parámetros* $(\mathbf{w}, b)$, mientras que $(\eta, |\mathcal{B}|)$ son *hiperparámetros*.

<!--en:aca87dd4-->
::: {.slide title="Bola de ruido del gradiente y efecto de la tasa de aprendizaje en su radio"}

<!--en:ae9d4454-->
[Dinámica estocástica]{.kicker}

<!--en:a0b4445f-->
Incluso en el minimizador exacto de la pérdida empírica $\hat{\mathbf{w}}$, donde el gradiente completo satisface $\nabla L(\hat{\mathbf{w}}) = \mathbf{0}$, los ejemplos individuales con ruido tienen residuos distintos de cero, $r^{(i)} \neq 0$:

<!--en:36fdc64a-->
- **Descenso de gradiente con lote completo (en negro):** En cada paso se calcula el gradiente exacto sobre los $n$ ejemplos y se avanza suavemente a través de las curvas de nivel elípticas hasta $\hat{\mathbf{w}}$.

<!--en:bb83bc42-->
- **SGD con minilotes (color):** En cada época se dan $n / |\mathcal{B}|$ pasos de bajo costo. Tras un descenso rápido, las fluctuaciones persisten dentro de una **bola de ruido** alrededor de $\hat{\mathbf{w}}$:
  $$\mathbb{E}\bigl[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2\bigr] \propto \frac{\eta\,\sigma^2}{|\mathcal{B}|}$$

<!--en:2f1571a1-->
- **Control del radio:** Reducir $\eta$ a la cuarta parte (panel derecho) o cuadruplicar $|\mathcal{B}|$ reduce a la mitad el radio de la bola de ruido. Con una tasa de aprendizaje que decrece a un ritmo adecuado, $\eta_t \to 0$, las iteraciones convergen a $\hat{\mathbf{w}}$.

<!--en:93fa4585-->
::: {.slide title="Vectorización: bucles de Python frente a kernels matriciales"}

<!--en:4a0103de-->
[Rendimiento de los sistemas]{.kicker}

<!--en:8e9180bf-->
- **Reducción del costo de enviar operaciones:** El bucle de Python incurre 1000 veces en el costo del intérprete y en la latencia de lanzamiento de kernel. La expresión `X @ w + b` procesa todo el lote de una vez con rutinas compiladas de BLAS o de la GPU. Al medir el tiempo, sincronizar los flujos asíncronos de la GPU.

<!--en:66f50582-->
::: {.slide title="Fundamento probabilístico: el modelo de ruido gaussiano"}

<!--en:e113601a-->
[¿Por qué usar el error cuadrático?]{.kicker}

<!--en:51d21ae0-->
En 1809, Gauss se preguntó con qué distribución de probabilidad de los errores de medición $\epsilon$ el ajuste por mínimos cuadrados maximizaría la verosimilitud de los datos observados:

<!--en:4d9e2c78-->
- **Ruido gaussiano aditivo ($y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ con $\epsilon \sim \mathcal{N}(0, \sigma^2)$):**
  $$p(y \mid \mathbf{x}; \mathbf{w}, b) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Bigl(-\frac{(y - \mathbf{w}^\top \mathbf{x} - b)^2}{2\sigma^2}\Bigr)$$

<!--en:4425bea4-->
- **Dispersión normal homocedástica:** Cada densidad condicional $p(y \mid \mathbf{x})$ tiene forma de campana gaussiana centrada en la recta de regresión $\mathbf{w}^\top\mathbf{x} + b$, con desviación estándar constante $\sigma$.

<!--en:4f363537-->
- **Colas ligeras por el exponente cuadrático:** Como $(y - \hat{y})^2$ aparece en $\exp(-\cdot / 2\sigma^2)$, la densidad para un residuo de $5\sigma$ vale $e^{-12.5} \approx 4 \times 10^{-6}$ veces la densidad máxima.

<!--en:0c9d61a6-->
::: {.slide title="Mínimos cuadrados por máxima verosimilitud con ruido gaussiano"}

<!--en:7467c2a2-->
[Deducción estadística]{.kicker}

<!--en:73e52668-->
Para $n$ observaciones independientes $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$, la verosimilitud condicional del conjunto de datos se expresa como el producto $\prod_{i=1}^n p(y^{(i)} \mid \mathbf{x}^{(i)}; \mathbf{w}, b)$. Maximizar la verosimilitud equivale a minimizar la log-verosimilitud negativa (NLL):

<!--en:707bbd16-->
- **Invariancia del minimizador respecto a $\sigma^2$:** El primer término $\frac{n}{2}\log(2\pi\sigma^2)$ es una constante independiente de $(\mathbf{w}, b)$.

<!--en:7b598a7e-->
- **Equivalencia exacta:** El segundo término es $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, la pérdida empírica por error cuadrático multiplicada por la constante positiva $n / \sigma^2$.

<!--en:6c234556-->
**Elección de la pérdida por máxima verosimilitud:** Con ruido gaussiano aditivo y homocedástico, minimizar la pérdida por error cuadrático da el estimador exacto de máxima verosimilitud $(\hat{\mathbf{w}}_{\textrm{MLE}}, \hat{b}_{\textrm{MLE}})$, sea cual sea la varianza del ruido $\sigma^2$.

<!--en:c5f5b271-->
::: {.slide title="Diseño de funciones de pérdida a partir de otras distribuciones del ruido"}

<!--en:dc6329d9-->
[Más allá del ruido gaussiano]{.kicker}

<!--en:efe7a1c2-->
Al sustituir la densidad gaussiana del ruido por otra densidad $p(\epsilon) \propto \exp(-l(\epsilon))$, se obtienen de forma sistemática funciones de pérdida de regresión robustas y específicas de cada aplicación a partir de $-\log p(y \mid \mathbf{x})$:

<!--en:c7196f25-->
- **Ruido de Laplace $\to$ error absoluto $\ell_1$:** Las colas exponenciales de $p(\epsilon) = \frac{1}{2\tau}e^{-|\epsilon|/\tau}$ son más pesadas que las gaussianas. La pérdida resultante es $l(\hat{y}, y) = |\hat{y} - y|$. Para residuos distintos de cero, su subgradiente respecto a la predicción es $\operatorname{sign}(\hat{y} - y) \in \{\pm 1\}$, de modo que su magnitud no aumenta por grande que sea el valor atípico.

<!--en:33325d51-->
- **Pérdida de Huber (suave y robusta):** Une un tramo cuadrático $\frac{1}{2}r^2$ para residuos pequeños ($|r| \leq \delta$) con tramos lineales $\delta(|r| - \delta/2)$ para residuos grandes ($|r| > \delta$).

<!--en:094347f1-->
- **Recuentos de Poisson ($y \in \{0, 1, \ldots\}$):** Al modelar el logaritmo de la tasa como $\log \nu(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + b$, se obtiene la NLL convexa $l = \nu(\mathbf{x}) - y\log\nu(\mathbf{x})$.

<!--en:b0e2814e-->
::: {.slide title="La regresión lineal como red neuronal de una sola capa"}

<!--en:5491dcb0-->
[Conexión con el aprendizaje profundo]{.kicker}

<!--en:993159c2-->
En el lenguaje de las redes neuronales, la regresión lineal es una sola neurona artificial. Equivale a una **capa totalmente conectada (densa)** con $d$ entradas y $1$ unidad de salida lineal:

<!--en:503cf8b6-->
- **Capa de entrada ($x_1, \ldots, x_d$):** Contiene las $d$ coordenadas originales del vector de características. Se excluye del cálculo de la profundidad porque carece de parámetros ajustables.

<!--en:4931dcb8-->
- **Pesos sinápticos y salida ($o_1$):** Cada nodo de entrada $x_j$ se conecta al nodo de salida $o_1$ con un peso $w_j$. El nodo de salida calcula $o_1 = \sum_{j=1}^d w_j x_j + b$.

<!--en:b263a641-->
- **Por qué apilar capas más adelante:** La composición de varias capas afines se reduce a una sola aplicación afín. En el capítulo sobre los MLP, intercalar activaciones no lineales que se aplican elemento a elemento hace posible la aproximación universal.

<!--en:bae3fa0a-->
::: {.slide title="Repaso de conceptos: ortogonalidad, bolas de ruido y verosimilitud"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:bc0b0d8f-->
Responder a estas tres preguntas a partir de principios básicos antes de mostrar las soluciones:

<!--en:28805c1b-->
1. **Los residuos suman cero:** ¿Por qué los residuos $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$ de *todo* ajuste por mínimos cuadrados con sesgo $b$ satisfacen $\sum_{i=1}^n r^{(i)} = 0$?

<!--en:bc66f459-->
2. **Tamaño del lote y bola de ruido:** Si se aumenta el tamaño del minilote de $|\mathcal{B}| = 32$ a $|\mathcal{B}| = 128$ con una tasa de aprendizaje fija $\eta$, ¿cómo cambia la distancia cuadrática media en régimen estacionario $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2]$? ¿Qué tasa de aprendizaje restablece el tamaño original de la bola de ruido?

<!--en:179659b0-->
3. **Razón de verosimilitudes de un valor atípico:** Con ruido de escala unitaria, ¿cuál es el cociente entre la densidad en $\epsilon = 10$ y la densidad en $\epsilon = 1$ para la distribución $\mathcal{N}(0, 1)$? ¿Y para la distribución de Laplace $p(\epsilon) = \frac{1}{2}e^{-|\epsilon|}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e4ed34ca-->
1. La matriz de diseño aumentada $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$ contiene la columna de unos $\mathbf{1}$, por lo que las ecuaciones normales $\tilde{\mathbf{X}}^\top\mathbf{r} = \mathbf{0}$ exigen que $\mathbf{1}^\top\mathbf{r} = \sum_{i=1}^n r^{(i)} = 0$.

<!--en:dbbab666-->
2. Como $\mathbb{E}[\|\mathbf{w}_t - \hat{\mathbf{w}}\|_2^2] \propto \eta / |\mathcal{B}|$, al cuadruplicar $|\mathcal{B}|$ se reduce la distancia cuadrática media en un factor de $4\times$ y el radio de la bola se reduce a la mitad. Al aumentar la tasa de aprendizaje en la misma proporción hasta $4\eta$, se recupera el cociente original $\eta / |\mathcal{B}|$.

<!--en:a007591a-->
3. Con ruido gaussiano, la razón es $e^{-(10^2 - 1^2)/2} = e^{-49.5} \approx 3 \times 10^{-22}$. Un residuo tan grande es prácticamente imposible bajo este modelo, por lo que el ajuste favorece un cambio de pendiente. Con ruido de Laplace, la razón es $e^{-(10 - 1)} = e^{-9} \approx 1.2 \times 10^{-4}$. El residuo es raro pero plausible, y en el ejemplo la pendiente se mantiene pese al valor atípico.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:d8eae15c-->
| Concepto | Expresión matemática | Costo computacional y cómo crece | Función y conclusión práctica |

<!--en:be3ea6ce-->
| **Modelo afín** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b = \tilde{\mathbf{X}}\tilde{\mathbf{w}}$ | $O(nd)$ operaciones de punto flotante por recorrido completo del conjunto de datos | Una sola capa totalmente conectada. Gracias al sesgo $b$, el hiperplano no tiene que pasar por el origen |

<!--en:efb15270-->
| **Pérdida por error cuadrático** | $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ | Reducción de costo $O(n)$ sobre los residuos | Con ruido $\mathcal{N}(0, \sigma^2)$, minimizar la pérdida da el estimador exacto de máxima verosimilitud. El ajuste es sensible a los valores atípicos de distribuciones de colas pesadas |

<!--en:1d045464-->
| **Ecuaciones normales** | $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\hat{\tilde{\mathbf{w}}} = \tilde{\mathbf{X}}^\top\mathbf{y}$ | $O(nd^2 + d^3)$ mediante QR o SVD (`lstsq`) | Proyección ortogonal de $\mathbf{y}$ sobre $\operatorname{col}(\tilde{\mathbf{X}})$, inviable para valores grandes de $d$ |

<!--en:f3d0a309-->
| **SGD con minilotes** | $\tilde{\mathbf{w}} \leftarrow \tilde{\mathbf{w}} - \frac{\eta}{|\mathcal{B}|}\tilde{\mathbf{X}}_{\mathcal{B}}^\top(\tilde{\mathbf{X}}_{\mathcal{B}}\tilde{\mathbf{w}} - \mathbf{y}_{\mathcal{B}})$ | $O(|\mathcal{B}|d)$ operaciones de punto flotante por paso, con costo independiente de $n$ | Estimador insesgado del gradiente con varianza $\propto 1/|\mathcal{B}|$. Los parámetros acaban fluctuando en una bola de ruido cuyo radio al cuadrado es $\propto \eta/|\mathcal{B}|$ |

<!--en:8d329c26-->
| **Alternativas robustas** | $\ell_1$ ($\|\hat{\mathbf{y}} - \mathbf{y}\|_1 / n$) y pérdida de Huber $l_\delta$ | $O(|\mathcal{B}|d)$ por paso de subgradiente | El error absoluto se deduce por máxima verosimilitud con ruido de Laplace y limita a $\pm 1$ la contribución de cada valor atípico al gradiente respecto a su predicción |
