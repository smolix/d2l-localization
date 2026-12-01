<!--en:38c9d41c-->
# Implementación de la regresión softmax

<!--en:263d3f8d-->
En el :numref:`chap_regression` implementamos la regresión lineal de dos maneras, primero desde cero y luego de forma concisa. Ahora hacemos lo mismo con la regresión softmax en Fashion-MNIST. A partir de tensores implementamos la función softmax por filas y la pérdida de entropía cruzada vectorizada. También definimos los parámetros de `SoftmaxRegressionScratch` ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) y la clase base reutilizable `Classifier(d2l.Module)`. Entrenamos el modelo hasta alcanzar una exactitud (en inglés, accuracy) de aproximadamente el $83\%$ en validación. Para ver qué aprendió el modelo lineal, examinamos su matriz de confusión de $10 \times 10$ y sus plantillas de pesos (en inglés, weight templates) de $28 \times 28$. En la :numref:`sec_softmax_concise`, sustituimos los tensores definidos a mano por una capa lineal integrada. Calculamos la pérdida de entropía cruzada directamente a partir de los logits sin normalizar mediante la forma *log-sum-exp* con desplazamiento. Así evitamos tanto el recorte de las probabilidades como los problemas de desbordamiento (en inglés, overflow) y subdesbordamiento (en inglés, underflow) al calcular la pérdida en punto flotante.

<!--en:bbc94b68-->
## La función softmax

<!--en:a55f96a7-->
### Normalización de cada fila

<!--en:22fbe1e5-->
Para un minilote (en inglés, minibatch) de $n$ ejemplos, los logits forman la matriz $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ de $n \times q$ (:numref:`subsec_softmax_vectorization`). La función softmax normaliza cada fila por separado:

<!--en:02183d31-->
En el código, calculamos la exponencial de cada elemento de `O` y sumamos los resultados a lo largo del eje de las columnas (`axis=1`). Usamos `keepdims=True` para que las sumas por fila conserven la forma `(n, 1)` y dividimos mediante broadcasting:

<!--en:5578b840-->
Hagamos una comprobación básica de `softmax` con dos filas. La primera contiene los logits $(1.0, 2.2, 0.3)$ de la :numref:`sec_softmax`, correspondientes a las clases gato, gallina y perro. La segunda contiene tres ceros.

<!--en:2156f2af-->
### Desbordamiento

<!--en:eefbb4e0-->
¿Por qué nunca debe usar en producción esta implementación de `softmax` de tres líneas? Porque el mayor número finito representable en punto flotante de 32 bits (`float32`) está cerca de $3.4 \times 10^{38}$. Por eso, la condición aproximada para que $\exp(o)$ se desborde y dé `inf` es $o > 88.7$. Si pasamos a `softmax` los logits $(1000, 0, 0)$, el cociente $\infty / \infty$ da `NaN`, aunque la distribución de probabilidad correcta, con precisión de máquina, es $(1, 0, 0)$.

<!--en:ce8434c9-->
Como demostramos en la :numref:`sec_softmax`, el resultado de la función softmax no cambia si sumamos la misma constante a todos los logits de una fila. Si restamos el máximo de la fila $o_{\max} = \max_k o_k$ antes de calcular la exponencial, cada exponente $o_j - o_{\max}$ es $\leq 0$ y el mayor es $0$. Así, el desbordamiento es imposible. La función softmax integrada en cada framework aplica este desplazamiento internamente:

<!--en:6114b4ad-->
Cuando entrenemos en Fashion-MNIST el modelo implementado desde cero, los valores de los píxeles estarán en $[0, 1]$ y los pesos se mantendrán pequeños. Por eso, `softmax` no se desbordará durante el entrenamiento. Sin embargo, incluso después del desplazamiento, la exponencial de un logit muy negativo puede sufrir *subdesbordamiento* ($\exp(-200) = 0.0$ en float32, por lo que $\log 0$ da $-\infty$). En la :numref:`sec_softmax_concise` eliminaremos ambos riesgos para la pérdida al combinar la función softmax y el logaritmo en el dominio logarítmico.

<!--en:0860e30f-->
## Pérdida y exactitud

<!--en:1fa8011d-->
### Dos usos de los logits

<!--en:72aa17fc-->
El descenso de gradiente optimiza la pérdida de entropía cruzada, que es una función suave. Al evaluar un clasificador, en cambio, nos fijamos en su *exactitud*, la fracción de ejemplos en los que la clase con mayor puntuación coincide con la etiqueta verdadera $y^{(i)}$:

<!--en:c09debcf-->
Las dos métricas se calculan a partir del mismo vector de logits (:numref:`fig_mdl-clf-loss-accuracy`). Es esencial seguir ambas durante la validación. Si el modelo asigna una confianza excesiva a unas pocas predicciones erróneas, la pérdida de entropía cruzada de validación puede aumentar incluso cuando la exactitud de validación sigue mejorando.

<!--en:0a1e3bf9-->
![Durante el entrenamiento (arriba), se aplica la función softmax a los logits para calcular la pérdida de entropía cruzada, que es una función suave. Durante la evaluación (abajo), se compara $\operatorname{argmax}_j o_j$ con la etiqueta $y$ para calcular la exactitud, una métrica discreta.](../img/mdl-clf-loss-accuracy.svg)

<!--en:396262d2-->
### La clase `Classifier`

<!--en:be52e686-->
Incorporamos la validación con ambas métricas a `Classifier(d2l.Module)`, la clase base de todos los modelos de clasificación del libro. Empezamos por definir `validation_step`, que devuelve tanto `'loss'` como `'acc'` para cada minilote de validación:

<!--en:43e91e35-->
A continuación, añadimos el método `accuracy(self, Y_hat, Y, averaged=True)` a `Classifier`. El método aplana `Y_hat` para que cada ejemplo ocupe una fila con las puntuaciones de todas las clases. Obtiene el índice de la clase predicha mediante `argmax` a lo largo del eje `axis=1` y lo convierte al tipo `Y.dtype`. La comparación `preds == Y` produce un indicador de acierto por ejemplo. El método devuelve la media de esos indicadores o la máscara completa en float32:

<!--en:a6334316-->
Por último, usamos SGD con minilotes en su forma básica, con la tasa de aprendizaje `self.lr`, como optimizador predeterminado en el método `configure_optimizers` de `d2l.Module`. Así, cada clasificador hereda un optimizador que funciona sin configuración adicional:

<!--en:12b218dc-->
## El modelo y la pérdida

<!--en:c720f4d1-->
### Los parámetros y la pasada hacia adelante

<!--en:d97dc202-->
Al aplanar cada imagen de Fashion-MNIST de $28 \times 28$, obtenemos $d = 784$ características de entrada para distinguir $q = 10$ clases. Por tanto, `SoftmaxRegressionScratch` reserva espacio para la matriz de pesos $\mathbf{W} \in \mathbb{R}^{784 \times 10}$, que inicializamos con valores de $\mathcal{N}(0, 0.01^2)$, y para el vector de sesgos $\mathbf{b} \in \mathbb{R}^{10}$, que inicializamos a $0$. En total hay $7{,}850$ parámetros. Podemos hacer una comprobación rápida. Los pesos iniciales cercanos a cero producen logits cercanos a cero. Por eso, antes del entrenamiento, el modelo predice una distribución casi uniforme ($\hat{y}_j \approx 0.1$) y la pérdida de entropía cruzada inicial se aproxima a $-\log(0.1) = \log 10 \approx 2.30$:

<!--en:b15da458-->
En `forward(self, X)`, aplanamos cada imagen del minilote para obtener un vector fila de longitud `self.num_inputs` ($784$) mediante `d2l.reshape(X, (-1, self.num_inputs))`. Luego calculamos los logits con la transformación afín $\mathbf{X}\mathbf{W} + \mathbf{b}$ y les aplicamos `softmax`:

<!--en:1b7fdcec-->
### La pérdida de entropía cruzada

<!--en:85097c8c-->
Como vimos en la :numref:`subsec_softmax-regression-loss-func`, $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$. En lugar de construir matrices con codificación one-hot y calcular productos internos, extraemos la probabilidad de la clase verdadera $\hat{y}^{(i)}_{y^{(i)}}$ de cada fila $i$ con una sola operación de indexación vectorizada:

<!--en:a7aa456e-->
TensorFlow extrae esas probabilidades con `tf.gather(y_hat, y, batch_dims=1)`.

<!--en:04c0a6ba-->
Así obtenemos 0.1 para el primer ejemplo y 0.5 para el segundo. En `cross_entropy`, usamos esta operación para calcular el negativo del logaritmo de cada probabilidad seleccionada y promediamos los resultados en el minilote. Antes de tomar el logaritmo, fijamos un límite inferior de $10^{-12}$ para la probabilidad. Así evitamos que el logaritmo de una probabilidad reducida a cero por subdesbordamiento dé $-\infty$ y limitamos la pérdida por ejemplo a $27.6$. Sin embargo, cada vez que el recorte eleva una probabilidad, el gradiente de la pérdida de ese ejemplo se anula. Más adelante en esta sección (:numref:`sec_softmax_concise`), sustituiremos esta solución provisional por una pérdida fusionada que calculamos directamente a partir de los logits.

<!--en:7f00ae20-->
El resultado es la media de $-\log 0.1 \approx 2.30$ y $-\log 0.5 \approx 0.69$, es decir, aproximadamente 1.50. Incorporemos este cálculo al modelo como método `loss`:

<!--en:e1f67b84-->
## Entrenamiento y evaluación

<!--en:cd477beb-->
### La ejecución de entrenamiento

<!--en:d339a89c-->
Entrenemos `SoftmaxRegressionScratch` con Fashion-MNIST durante $10$ épocas, con minilotes de tamaño $256$ y una tasa de aprendizaje $\eta = 0.1$:

<!--en:a99437e8-->
Para evaluar un modelo ya entrenado en toda una partición del conjunto de datos cuando queramos, añadimos el método auxiliar `evaluate(self, model, data, train=False)` a `d2l.Trainer`. El método asigna a `self.val_dataloader` el cargador de datos de validación o el de entrenamiento y ejecuta `self.validate()`:

<!--en:aa8e4c77-->
Al promediar estas métricas sobre las 10 000 imágenes de validación, obtenemos los mismos valores finales que se registraron en `trainer.history['val_loss'][-1]` y `trainer.history['val_acc'][-1]`.

<!--en:8220a90c-->
El clasificador acierta en aproximadamente el $83\%$ de las imágenes de validación. Si pasamos `train=True`, evaluamos esos mismos pesos en las $60{,}000$ imágenes de entrenamiento:

<!--en:4e93e02e-->
Al cabo de 10 épocas, la exactitud de validación se estabiliza cerca del $83\%$ (con una variación de $\pm 1\%$ según la semilla aleatoria) y la exactitud de entrenamiento ronda el $84\%$. Esta pequeña brecha de generalización (en inglés, generalization gap) del $1\%$ refleja la capacidad limitada del clasificador lineal. Con sus $7{,}850$ parámetros, el modelo no llega a memorizar las $60{,}000$ imágenes de entrenamiento (:numref:`chap_classification_generalization`).

<!--en:0aa5c03e-->
### Imágenes mal clasificadas

<!--en:214bf662-->
Para ver *cómo* se equivoca el modelo, tomemos el primer minilote de validación de $256$ imágenes y contemos los errores:

<!--en:9a1203fc-->
Mostremos las primeras ocho imágenes mal clasificadas con la etiqueta real encima de la predicción del modelo (`true → pred`):

<!--en:5d960914-->
### La matriz de confusión

<!--en:1db75c21-->
Para resumir el patrón de errores en las $10{,}000$ imágenes de validación, contamos los casos en cada elemento de la *matriz de confusión* $\mathbf{N} \in \mathbb{R}^{q \times q}$ de $10 \times 10$. Las filas corresponden a la clase predicha $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ y las columnas a la clase real $y^{(m)}$:

<!--en:509f2b17-->
Al colocar las clases reales en las columnas y las predichas en las filas, obtenemos por normalización de las columnas una matriz de probabilidades condicionales. Usaremos esta matriz en el producto $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ cuando estudiemos el cambio de etiquetas (en inglés, label shift) en la :numref:`sec_environment-and-distribution-shift`. Representamos las clases predichas y las reales de un minilote mediante las matrices con codificación one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$, respectivamente. El producto $\mathbf{P}^\top\mathbf{Y}$ acumula los $100$ recuentos con una sola multiplicación de matrices por minilote:

<!--en:5771443b-->
El recuento incluye las 10 000 imágenes de validación. Como los recuentos dependen de la frecuencia de cada clase, dividimos cada elemento de $\mathbf{N}$ por la suma de su columna, es decir, por el número de ejemplos de esa clase real. Así obtenemos $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$, una estimación empírica de la probabilidad condicional $P(\hat{c} = i \mid y = j)$. Cada columna muestra a qué clases asigna el modelo los ejemplos de la clase real $j$. Cada elemento de la diagonal indica la exhaustividad de la clase correspondiente, es decir, la fracción de sus ejemplos que el modelo reconoce. Representemos $\mathbf{C}$ como un mapa de calor con `d2l.show_heatmaps`.

<!--en:21aabb93-->
Imprimamos también los cinco elementos de mayor valor fuera de la diagonal para identificar las confusiones más frecuentes:

<!--en:c5b79671-->
La matriz de confusión confirma lo que anticipamos al observar las imágenes en la :numref:`sec_fashion_mnist`. El modelo reconoce los pantalones, los bolsos y el calzado en un $\sim 90\%$ de los casos o más. En cambio, las cinco confusiones más frecuentes fuera de la diagonal se dan entre cuatro prendas de la parte superior del cuerpo que se parecen entre sí (camiseta, suéter, abrigo y camisa). El modelo reconoce las camisas solo en alrededor de la mitad de los casos o menos, porque su silueta es intermedia entre las de las otras tres prendas.

<!--en:69a4e73d-->
### Las plantillas aprendidas

<!--en:8aad19ed-->
Para calcular cada logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, sumamos un sesgo al producto interno de la imagen aplanada $\mathbf{x}$ y la columna $j$ de $\mathbf{W}$. Si devolvemos a cada columna $\mathbf{w}_j$ de 784 elementos la forma original de $28 \times 28$, podemos ver el clasificador entero como un conjunto de diez *plantillas* visuales, con los pesos positivos en rojo y los negativos en azul:

<!--en:dc7bfec3-->
En cada plantilla se distingue la silueta tenue de la prenda correspondiente. Observemos la franja azul de pesos negativos entre las piernas del pantalón, que penaliza los vestidos. Las cuatro prendas de la parte superior del cuerpo tienen formas parecidas en el torso y se diferencian sobre todo en el cuello y las mangas. Como una capa lineal solo calcula un producto escalar global con pesos fijos por clase, los detalles locales sutiles, como el cuello o los botones, no bastan para distinguir prendas cuyas siluetas se superponen. Para superar el $\sim 83\%$ de exactitud se necesitan capas ocultas no lineales (:numref:`chap_perceptrons`) y convoluciones espaciales (:numref:`chap_cnn`).

<!--en:d52bb9d8-->
## Implementación concisa

<!--en:7116af25-->
Veamos cómo los frameworks de aprendizaje profundo simplifican la regresión softmax y evitan los problemas numéricos que encontramos al calcular por separado `softmax` y `cross_entropy` con recorte.

<!--en:bd68577a-->
### Definición del modelo

<!--en:4f999f64-->
En `SoftmaxRegression(d2l.Classifier)`, aplanamos la entrada y usamos una sola capa totalmente conectada integrada en el framework, con $10$ salidas, para calcular los logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. Como en el modelo de referencia que implementamos desde cero, inicializamos los pesos a partir de $\mathcal{N}(0, 0.01^2)$ y los sesgos en cero. Lo esencial es que **`forward` devuelve directamente los logits sin normalizar $\mathbf{O}$, sin aplicar la función softmax**:

<!--en:6e3ed5e8-->
### Una pérdida de entropía cruzada numéricamente estable

<!--en:cf70f535-->
¿Por qué `SoftmaxRegression.forward` se detiene en los logits en vez de devolver probabilidades? Recordemos los dos riesgos de la aritmética de punto flotante al calcular primero $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ y después $-\log \hat{y}_y$ en `float32`:

<!--en:3063a6b6-->
1. **Desbordamiento:** La exponencial $\exp(o)$ se desborda a `inf` cuando $o > 88.7$. Restar $o_{\max} = \max_k o_k$ a cada logit evita el desbordamiento porque cada exponente desplazado $o_k - o_{\max}$ es $\leq 0$.

<!--en:313d4476-->
2. **Subdesbordamiento:** Incluso después de restar $o_{\max}$, se produce subdesbordamiento si el logit de una clase está más de $104$ unidades por debajo de $o_{\max}$. Así ocurre con la segunda clase (etiqueta 1 en el código) en $\mathbf{o} = (0, -200, 0)$. En esos casos, $\exp(o_y - o_{\max})$ se redondea exactamente a `0.0` en float32. Calcular $\log(0.0)$ da entonces `-inf`. En la implementación desde cero, el recorte a `1e-12` limita la pérdida a $27.6$ y **anula el gradiente**, por lo que el modelo no puede aprender de un error cometido con gran confianza.

<!--en:1dbe5d34-->
Evitamos el desbordamiento de las exponenciales y el logaritmo de cero al *no calcular las probabilidades intermedias de forma explícita*. Con el *truco de LogSumExp*, combinamos el logaritmo y la función softmax aplicada a los logits desplazados. Así, la división se convierte en una resta:

<!--en:01c1bb48-->
Como cada exponente desplazado $o_k - o_{\max}$ es $\leq 0$ y al menos uno vale $0$, la suma dentro del logaritmo está en $[1, q]$ y su logaritmo en $[0, \log q]$. Así evitamos tanto el desbordamiento como el cálculo de $\log 0$, y la diferenciación automática da el gradiente finito $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:30b339cb-->
Todos los frameworks ofrecen una pérdida de entropía cruzada fusionada que usa la forma log-sum-exp. La definimos una vez en `d2l.Classifier.loss` para que todos los clasificadores del resto del libro la hereden:

<!--en:bb9ae1d6-->
Probamos `SoftmaxRegression.loss` con los logits extremos `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` y las etiquetas reales `y = [0, 1]`. Así confirmamos que la implementación fusionada con LogSumExp devuelve las pérdidas `[0., 1000.]`, exactas para cada ejemplo en la precisión utilizada, sin desbordamiento ni subdesbordamiento en el resultado:

<!--en:10ed2efe-->
(Tenga presente un error frecuente. El método `Classifier.loss` espera logits sin normalizar y aplica log-softmax internamente. Si se añade por error la función softmax al final de `forward`, se aplica softmax *dos veces* y la pérdida de entrenamiento no puede bajar de un mínimo positivo. Véase el ejercicio :exref:`ex_softmax-double-softmax` más adelante).

<!--en:70d292d9-->
### Entrenamiento

<!--en:bb20c1d8-->
Con cuatro líneas de código entrenamos `SoftmaxRegression` con `d2l.Trainer` y reproducimos la exactitud de validación del $\sim 83\%$ con plena estabilidad numérica:

<!--en:30ac03ff-->
## Resumen

<!--en:76b3a150-->
Al implementar la regresión softmax desde cero, introdujimos la clase base reutilizable `Classifier`. Durante el entrenamiento minimizamos la entropía cruzada, una función suave. Durante la validación calculamos la exactitud a partir de las clases que elige $\operatorname{argmax}$. En diez épocas alcanzamos una exactitud de validación de aproximadamente el $83\%$ en Fashion-MNIST. Al sumar los productos de matrices con codificación one-hot $\mathbf{P}^\top\mathbf{Y}$ de los distintos minilotes, obtenemos la matriz de confusión de $10 \times 10$. Los errores del clasificador lineal se concentran en cuatro clases de prendas para la parte superior del cuerpo. Sus plantillas de pesos de $28 \times 28$ se superponen en gran medida. Si calculamos `softmax` y `log` por separado, las exponenciales de logits positivos grandes pueden desbordarse. Las probabilidades muy pequeñas pueden redondearse a cero y dar lugar a $\log 0$. Por eso, en la implementación concisa, `forward` devuelve los logits sin normalizar y calculamos la pérdida de entropía cruzada con la forma log-sum-exp desplazada $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$. Así podemos obtener una pérdida finita y conservar el gradiente incluso cuando la probabilidad de la clase correcta se redondearía a cero.

<!--en:2294243a-->
## Ejercicios

<!--en:324d790f-->
1. [code] **Entropía cruzada a partir de etiquetas con codificación one-hot.** La función `cross_entropy` de esta sección selecciona mediante indexación la probabilidad de la clase correcta. Implemente una alternativa que siga al pie de la letra la definición $-\sum_j y_j \log \hat{y}_j$. Para ello, convierta `y` en una matriz con codificación one-hot y calcule un producto interno por fila.
    1. Use esta alternativa como método `loss` de `SoftmaxRegressionScratch` y compruebe que el entrenamiento da los mismos resultados.
    1. Mida el tiempo de ejecución de ambas versiones con matrices de probabilidades aleatorias de $256$ filas y $q \in \{10, 10^3, 10^5\}$ columnas. Indique cómo crece la memoria que reserva cada versión al aumentar $q$.
    1. Describa un caso en el que se pueda usar la versión con productos internos pero no la versión con indexación.

<!--en:ea83e057-->
1. **Vocabularios grandes.** Suponga que la regresión softmax predice la siguiente palabra a partir de un vector de características de dimensión $d = 1024$. El vocabulario tiene $V = 10^6$ palabras y cada minilote contiene $n = 256$ ejemplos. Enumere las operaciones de `forward` y `cross_entropy` cuyo costo aumenta con $V$. Calcule cuántas operaciones de multiplicación y suma requiere el producto matricial, cuánta memoria ocupa `W` en float32 y cuánta ocupa la matriz de probabilidades de $n \times V$ en float32. Compare cada cifra con la correspondiente al modelo de Fashion-MNIST de esta sección.

<!--en:58054d8a-->
1. [code] **Plantillas y medias por clase.** Las plantillas reflejan lo que aprendió el SGD con minilotes a partir de los píxeles de entrenamiento.
    1. Vuelva a entrenar `SoftmaxRegressionScratch` con `std=0`, de modo que cada peso comience en 0 y todas las clases tengan el mismo logit inicial. Explique por qué el entrenamiento funciona de todos modos y compare la exactitud y las plantillas con las de esta sección.
    1. Demuestre que, tras un paso de SGD a partir de pesos nulos, la columna $j$ de $\mathbf{W}$ es proporcional a $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$, donde la suma abarca el primer minilote. Esta expresión equivale a la suma de las imágenes de la clase $j$ menos la décima parte de la suma de todas las imágenes del minilote.
    1. Calcule la imagen media de cada clase en el conjunto de entrenamiento y compárela con la plantilla aprendida para esa clase, tanto a simple vista como mediante la correlación entre los valores de los píxeles correspondientes. ¿En qué zonas coinciden y en cuáles difiere la plantilla de la media? Explique por qué, si cada plantilla se limitara a copiar la media de su clase, el modelo confundiría aún más las prendas de la parte superior del cuerpo.

<!--en:ab0c8640-->
1. [code] **Doble aplicación de softmax.** El método `loss` de esta sección espera logits. Suponga que, por error, el método `forward` de un modelo termina con la función softmax. La pérdida recibe entonces un vector de probabilidades $\mathbf{p}$ en lugar de los logits y evalúa $-\log \mathrm{softmax}(\mathbf{p})_y$.
    1. Halle el valor mínimo que puede tomar esta pérdida entre todos los vectores de probabilidades $\mathbf{p}$ y todas las etiquetas $y$. Expréselo en función del número de clases $q$ y evalúelo para $q = 10$.
    1. Use la función `softmax` que definimos desde cero en esta sección y que no forma parte del paquete `d2l`. Cree una subclase de `SoftmaxRegression` cuyo método `forward` aplique esta función `softmax` a los logits. Entrene el modelo con `lr=0.1`, `d2l.FashionMNIST(batch_size=256)` y `d2l.Trainer(max_epochs=10)`. Compare la pérdida de entrenamiento y la exactitud de validación con las de `SoftmaxRegression` y relacione la pérdida de entrenamiento final con el valor del paso anterior.
   :exlabel:`ex_softmax-double-softmax`

<!--en:13ec7d45-->
1. [code] **Función softplus estable.** Para dos clases con logits $(x, 0)$, el primer término de la pérdida es $\log(1 + e^x)$, la función *softplus* de $x$.
    1. Represente $\log(1 + e^x)$ y $\max(x, 0)$ en $[-5, 5]$. Demuestre que la primera función supera a la segunda a lo sumo en $\log 2$ y que la diferencia máxima se alcanza en $x = 0$. Explique en una frase por qué log-sum-exp recibe el nombre de máximo suave.
    1. Demuestre que $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$.
    1. Evalúe en precisión simple la expresión directa `log(1 + exp(x))`, la expresión reescrita y una variante de esta última con `log1p` en lugar de `log(1 + ...)`, para $x \in \{-100, -20, -5, 0, 5, 20, 100\}$. Compare cada resultado con un valor de referencia en precisión doble e indique para qué valores se desborda cada versión y para cuáles pierde toda exactitud relativa.
    1. Calcule la derivada de la expresión directa en $x = -20$ mediante diferenciación automática. Explique por qué la derivada calculada es una buena aproximación aunque el valor calculado de la expresión no lo sea. ¿Qué implica esto para el entrenamiento y para la pérdida que se registra en los ejemplos que el modelo clasifica con gran confianza?

<!--en:8da8096a-->
1. [code] **El gradiente se conserva.** Para los logits $(0, -200, 0)$ con etiqueta real 1, la probabilidad de la clase 1 que calcula la función softmax desplazada se redondea a $0$ por subdesbordamiento en float32. Por eso, al calcular la pérdida desde cero con `cross_entropy(softmax(O - O_max), y)`, el recorte eleva esa probabilidad al mínimo de `1e-12` y el gradiente de la pérdida respecto a los logits es cero. Pase los mismos logits y la misma etiqueta al método de pérdida fusionada `loss` de `SoftmaxRegression` y calcule el gradiente respecto a los logits mediante diferenciación automática. Compárelo con $\hat{\mathbf{y}} - \mathbf{y}$ de la :numref:`sec_softmax` y explique por qué la pérdida fusionada hace que cambie el logit de la clase 1 mientras que la pérdida con recorte implementada desde cero lo deja intacto.

<!--en:9877c042-->
1. **Formatos numéricos.** Los formatos de media precisión almacenan cada número en 16 bits. FP16 dedica 5 bits al exponente y 10 a la mantisa, y BFLOAT16 dedica 8 y 7, respectivamente. En FP32 son 8 y 23. Determine, para cada formato, el mayor logit $o$ para el que $\exp(o)$ no se desborda. Considere una red cuyos logits alcanzan 20 y cuya función softmax se calcula sin restar el máximo. Explique por qué se puede entrenar en BFLOAT16 y por qué, al entrenarla en FP16, hace falta calcular la función softmax en FP32 para evitar el desbordamiento. Por último, considere la suma de exponenciales desplazadas de la :eqref:`eq_softmax-concise-lse-loss` para $q = 10^5$ clases. Cada término vale como máximo 1 y la suma se acumula en FP16. ¿Qué problema surge al intentar aumentar la suma parcial por encima de 2048 y qué relación tiene con los 10 bits de la mantisa?

<!--en:ab8a3a37-->
[Discusiones](https://d2l.discourse.group/t/52)

<!--en:f5f4e50e-->
[Discusiones](https://d2l.discourse.group/t/53)

<!--en:98b2688b-->
[Discusiones](https://d2l.discourse.group/t/260)

<!--en:c431dd80-->
[Discusiones](https://d2l.discourse.group/t/17983)

<!--en:cc4cdb12-->
Implementación de la regresión softmax desde cero hasta LogSumExp<br>**función softmax por filas · desbordamiento y subdesbordamiento en float32 · clase base `Classifier` · matriz de confusión · plantillas · pérdida fusionada con LogSumExp**

<!--en:9dcd72b1-->
::: {.slide title="Por qué fallan las implementaciones directas de la función softmax y de la entropía cruzada en float32"}

<!--en:b1a22a93-->
[Motivación numérica y de diseño de sistemas]{.kicker}

<!--en:39b1f531-->
Implementar la regresión softmax en Fashion-MNIST ($d = 784$, $q = 10$, $7{,}850$ parámetros) exige resolver dos problemas de inmediato:

<!--en:70c80e09-->
- **Desbordamiento y subdesbordamiento en float32:** En `float32`, el resultado se desborda a `inf` por encima de $\exp(88.7) \approx 3.4 \times 10^{38}$ ($\infty / \infty = \texttt{NaN}$) y se redondea a $0.0$ por subdesbordamiento por debajo de $\exp(-104)$ ($-\log 0 = +\infty$).

<!--en:359bbba0-->
- **Abstracción del modelo con dos métricas:** Cada clasificador optimiza la entropía cruzada, una función suave, durante la retropropagación. En la validación, registra la exactitud discreta que se calcula con $\operatorname{argmax}$ en minilotes de tamaño variable.

<!--en:3233af30-->
::: {.slide title="Función softmax por filas mediante broadcasting"}

<!--en:c4146cde-->
[Función softmax desde cero]{.kicker}

<!--en:482d3673-->
Dado un minilote de logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$, la función softmax normaliza cada fila por separado:

<!--en:84cf35a8-->
- **Conservación del eje reducido (`keepdims=True`):** Las sumas por fila conservan la forma `(n, 1)`. Mediante broadcasting, cada suma sirve de divisor en las $q$ columnas de su fila.

<!--en:74590981-->
::: {.slide title="Verificación de la función softmax por filas con logits de prueba"}

<!--en:a7f9a231-->
[Comprobación básica]{.kicker}

<!--en:6b6684c4-->
Se prueba `softmax` con dos filas. La primera contiene los logits $(1.0, 2.2, 0.3)$ de las clases gato, gallina y perro (§{sec_softmax}). La segunda contiene tres ceros. Así se comprueba la normalización por filas:

<!--en:d5a1f466-->
- **Salidas esperadas:** La primera fila reproduce $(0.21, 0.69, 0.10)$ y la segunda da la distribución uniforme $(1/3, 1/3, 1/3)$. Cada fila suma $1.0$.

<!--en:a3293581-->
::: {.slide title="La resta del máximo de cada fila evita el desbordamiento"}

<!--en:eda64bb1-->
[Protección contra el desbordamiento]{.kicker}

<!--en:7429e605-->
Al restar el máximo de la fila $o_{\max} = \max_k o_k$, cada logit desplazado cumple $o_j - o_{\max} \le 0$ y el mayor vale $0$:

<!--en:f013f89e-->
- **Por qué el desplazamiento no basta para calcular la pérdida:** Restar $o_{\max}$ evita el desbordamiento de `exp`, pero si $o_y - o_{\max} < -104$, el subdesbordamiento de $\exp(o_y - o_{\max})$ sigue dando $0.0$, por lo que $-\log \hat{y}_y = +\infty$.

<!--en:dbc6b1c7-->
::: {.slide title="Dos ramas a partir de un vector de logits: pérdida y exactitud"}

<!--en:23393bdc-->
[Métricas de entrenamiento y de evaluación]{.kicker}

<!--en:5e2cafd2-->
El entrenamiento y la evaluación parten de la misma matriz de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$, pero siguen ramas distintas:

<!--en:5aec2d08-->
- **Rama de entrenamiento (arriba):** Se aplica la función softmax a los logits para calcular la pérdida de entropía cruzada $l(\mathbf{y}, \hat{\mathbf{y}})$, que es suave y diferenciable.

<!--en:28dc4eb9-->
- **Rama de evaluación (abajo):** Se usa directamente $\operatorname{argmax}_j o_j$ para calcular la **exactitud** discreta:
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$

<!--en:e04b0cb6-->
- **¿Por qué seguir ambas métricas?** Si el modelo gana demasiada confianza en sus predicciones para unos pocos ejemplos difíciles de validación, la pérdida de validación puede aumentar aunque la exactitud de validación siga mejorando.

<!--en:7787bcde-->
::: {.slide title="La clase base Classifier y el cálculo vectorizado de la exactitud"}

<!--en:87f9e309-->
[Abstracción reutilizable orientada a objetos]{.kicker}

<!--en:90d6a99f-->
La validación con ambas métricas se implementa en `Classifier(d2l.Module)`, la clase base de todas las redes de clasificación del libro:

<!--en:e291e856-->
- **Comparación con tipos compatibles:** `accuracy` aplana los ejes del lote para obtener la forma `(-1, q)`, convierte el resultado de `argmax(axis=1)` al tipo `Y.dtype` y calcula la media de los elementos del tensor indicador.

<!--en:04438baf-->
::: {.slide title="SGD con minilotes como optimizador predeterminado de Module"}

<!--en:455c6b5d-->
[Configuración del optimizador]{.kicker}

<!--en:f0d3ca40-->
Casi todos los modelos de referencia se entrenan mediante descenso de gradiente estocástico con minilotes y con la tasa de aprendizaje `self.lr`. Por eso se añade el método predeterminado `configure_optimizers` directamente a `d2l.Module`:

<!--en:ac38f672-->
- **Detección automática de parámetros:** El optimizador del framework reúne automáticamente todos los parámetros entrenables registrados en el modelo.

<!--en:45abb3b5-->
::: {.slide title="Registro de parámetros y pasada hacia adelante en la implementación desde cero"}

<!--en:03e89cbc-->
[7850 parámetros entrenables]{.kicker}

<!--en:a4372d3e-->
Al aplanar una imagen de Fashion-MNIST de $28 \times 28$, se obtienen $d = 784$ características para $q = 10$ clases de prendas (los pesos $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ se inicializan a partir de $\mathcal{N}(0, 0.01^2)$ y los sesgos son $\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$):

<!--en:e7d3b354-->
::: {.slide title="Formas de los parámetros y comprobación de la pérdida inicial"}

<!--en:03e89cbc-2-->
[7850 parámetros entrenables]{.kicker}

<!--en:a31b3273-->
- **Número de parámetros:** Los $784 \times 10$ pesos y los $10$ sesgos suman $7{,}850$ parámetros entrenables.

<!--en:e7d97693-->
- **Comprobación de la pérdida inicial:** Si $\mathbf{W} \approx \mathbf{0}$, entonces $\hat{y}_j \approx 0.1$ y la entropía cruzada inicial se aproxima a $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$.

<!--en:76e49703-->
::: {.slide title="Entropía cruzada vectorizada mediante índices enteros"}

<!--en:2d6dbcc5-->
[Indexación O(n) frente a productos con codificación one-hot O(nq)]{.kicker}

<!--en:83076378-->
Se evita construir una matriz con codificación one-hot de $n \times q$. Una sola extracción mediante índices enteros, de costo $O(n)$, selecciona el elemento $\hat{Y}_{i, y_i}$ de cada fila:

<!--en:e79e8936-->
::: {.slide title="Extracción mediante índices frente a productos con codificación one-hot y limitación del recorte"}

<!--en:2d6dbcc5-2-->
[Indexación O(n) frente a productos con codificación one-hot O(nq)]{.kicker}

<!--en:6b840ec3-->
- **Costo lineal:** La extracción mediante índices accede a $n$ elementos. El producto con codificación one-hot exige multiplicaciones en las $nq$ posiciones, aunque casi todos los elementos de la matriz con esa codificación son cero.

<!--en:bc400a05-->
- **Por qué el recorte a `1e-12` es solo una solución provisional:** Cuando $\max(\hat{y}_y, 10^{-12})$ eleva la probabilidad hasta el mínimo, la derivada es **cero** y el gradiente se anula en los errores más graves.

<!--en:9a1a67b2-->
::: {.slide title="Entrenamiento de la regresión softmax desde cero"}

<!--en:f3f57318-->
[10 épocas de SGD con minilotes]{.kicker}

<!--en:6f53a8f1-->
Se entrena `SoftmaxRegressionScratch` durante $10$ épocas con Fashion-MNIST, un tamaño de minilote $n = 256$ y una tasa de aprendizaje $\eta = 0.1$:

<!--en:c3d95f43-->
- **Convergencia rápida:** La exactitud de validación supera el $75\%$ en la primera época y se estabiliza cerca del $83\%$ al llegar a la época $10$. La pérdida de entropía cruzada de validación baja de $\approx 2.30$ a $\approx 0.50$ y la pérdida de entrenamiento baja a $\approx 0.46$.

<!--en:199f3c27-->
- **Evaluación en las particiones completas:** Al evaluar las $10{,}000$ imágenes de validación y las $60{,}000$ imágenes de entrenamiento, se observa una brecha de generalización de apenas el $\sim 1\%$:

<!--en:d04d36ab-->
::: {.slide title="Inspección individual de las prendas mal clasificadas"}

<!--en:637372a8-->
[Análisis cualitativo de los errores]{.kicker}

<!--en:76a05556-->
En el primer minilote de validación, de $256$ imágenes, se clasifican mal entre $35$ y $40$ prendas aproximadamente. Al mostrar los primeros ocho errores (`true → predicted`), se aprecia un patrón visual claro:

<!--en:10c68a4f-->
- **Confusión entre siluetas:** En casi todos los errores se confunden dos prendas de la parte superior del cuerpo (camisa, suéter, abrigo, camiseta) o dos tipos de calzado con un contorno de píxeles similar en su conjunto.

<!--en:060a03f8-->
::: {.slide title="Acumulación de recuentos en la matriz de confusión de 10 × 10"}

<!--en:01e1b510-->
[Desglose cuantitativo de los errores]{.kicker}

<!--en:856e7760-->
Con las matrices con codificación one-hot $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ se contabilizan todas las predicciones mediante $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$:

<!--en:97ef660b-->
- **Columnas = clase real:** Cada recuento se divide por el número de ejemplos de la clase real de su columna. Así se estima la probabilidad condicional de la predicción dada la clase real, $C_{ij} = P(\hat{c} = i \mid y = j)$.

<!--en:8aaea7bf-->
::: {.slide title="Visualización de la matriz de confusión normalizada por columnas"}

<!--en:f2094fcd-->
[Clases que le cuesta distinguir al modelo lineal]{.kicker}

<!--en:d93253ab-->
Al representar $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ en un mapa de calor de $10 \times 10$, se ve exactamente cómo se distribuyen las predicciones para cada clase real de prenda:

<!--en:6136ada9-->
- **Clases con alta exhaustividad ($\ge 90\%$):** Los pantalones (`1`), los bolsos (`8`), las sandalias (`5`), las zapatillas deportivas (`7`) y los botines (`9`) tienen siluetas distintivas. En cada una de estas clases, el modelo reconoce una proporción alta de los ejemplos reales, por lo que la celda correspondiente destaca en la diagonal.

<!--en:23041e01-->
- **Prendas que más cuesta distinguir:** Las cinco confusiones más frecuentes fuera de la diagonal se dan entre cuatro prendas de la parte superior del cuerpo: **camisetas (`0`), suéteres (`2`), abrigos (`4`) y camisas (`6`)**.

<!--en:49eb8999-->
- **Las camisas se reconocen solo en cerca de la mitad de los casos o menos:** La forma rectangular del torso se superpone con la de las otras tres prendas.

<!--en:a60ea772-->
::: {.slide title="Visualización de las columnas aprendidas de W como plantillas"}

<!--en:221e8fef-->
[Lo que aprende un clasificador lineal]{.kicker}

<!--en:4595b023-->
Cada logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ se obtiene al sumar un sesgo al producto interno entre la imagen $\mathbf{x}$ y la columna $j$ de $\mathbf{W}$. Al dar a cada columna $\mathbf{w}_j$ de 784 elementos la forma de una imagen de $28 \times 28$, se distinguen diez **plantillas** espaciales (rojo $> 0$, azul $< 0$):

<!--en:57df574b-->
**Comparación global con plantillas:** La franja azul de pesos negativos entre las perneras del pantalón penaliza los vestidos. En las cuatro prendas de la parte superior del cuerpo, las zonas rojas del torso son casi idénticas. Como la capa lineal solo calcula *un producto escalar global* por clase, los detalles locales del cuello o de los botones no bastan para distinguir prendas cuyas siluetas se superponen.

<!--en:d92976b8-->
::: {.slide title="Logits sin normalizar como salida del modelo conciso"}

<!--en:3dfbbc6e-->
[Implementación concisa con el framework]{.kicker}

<!--en:853462e7-->
En `SoftmaxRegression(d2l.Classifier)`, una capa de aplanamiento y una única capa lineal integrada sustituyen la gestión manual de los parámetros:

<!--en:0e575c7a-->
::: {.slide title="Por qué forward devuelve solo los logits"}

<!--en:3dfbbc6e-2-->
[Implementación concisa con el framework]{.kicker}

<!--en:0d245fc2-->
- **Condición esencial: `forward` devuelve los logits sin normalizar $\mathbf{O}$:** Tanto `Classifier.accuracy` ($\operatorname{argmax}_j O_{ij}$) como la entropía cruzada fusionada usan directamente los logits sin normalizar. Si se incluyera la función softmax en `forward`, se aplicaría **dos veces**.

<!--en:6991c6d2-->
::: {.slide title="El truco de LogSumExp para fusionar la función softmax y el logaritmo"}

<!--en:5060ac47-->
[Eliminación del desbordamiento y del subdesbordamiento]{.kicker}

<!--en:f90b62be-->
Se combinan algebraicamente $\mathrm{softmax}(\mathbf{o})_y$ y $-\log(\cdot)$ en el dominio logarítmico y se resta $o_{\max} = \max_k o_k$ a cada logit:

<!--en:d622d255-->
- **Sin desbordamiento:** Para cada exponente se cumple $o_k - o_{\max} \le 0$, por lo que $\exp(o_k - o_{\max}) \in (0, 1]$.

<!--en:88730011-->
- **El subdesbordamiento no da lugar a $\log(0)$:** Para $k = \operatorname{argmax} o_k$, se cumple $\exp(0) = 1$. Por tanto, la suma está en $[1, q]$ y su logaritmo en $[0, \log q]$. El gradiente exacto es $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

<!--en:5df1dacc-->
::: {.slide title="Incorporación de la entropía cruzada fusionada a Classifier"}

<!--en:ea226035-->
[Funciones de pérdida del framework que operan sobre logits]{.kicker}

<!--en:720ee151-->
En `d2l.Classifier.loss` se define la pérdida de entropía cruzada fusionada que ofrece el framework. Esta pérdida usa la forma log-sum-exp y se prueba con los logits extremos $(1000, 0, 0)$:

<!--en:d08f62de-->
::: {.slide title="Entrenamiento de la implementación concisa con Fashion-MNIST"}

<!--en:fa641af1-->
[Verificación de extremo a extremo]{.kicker}

<!--en:6e151cf8-->
Bastan cuatro líneas de código para entrenar `SoftmaxRegression` con `d2l.Trainer`. Con la pérdida numéricamente estable se obtiene de nuevo una exactitud de validación del $\sim 83\%$:

<!--en:dd51eff9-->
- **Cuándo coincide la trayectoria de optimización:** Los pesos se inicializan a partir de $\mathcal{N}(0, 0.01^2)$ y los sesgos en $0$, como en `SoftmaxRegressionScratch`. Con los mismos pesos iniciales y los mismos minilotes en el mismo orden, ambos modelos siguen la misma trayectoria en aritmética exacta mientras no se active el recorte.

<!--en:86e02b8b-->
- **Base para los capítulos del §{num:chap_perceptrons} al §{num:chap_rnn}:** La única capa lineal de `self.net` se puede sustituir por perceptrones multicapa o redes convolucionales sin modificar `Classifier`, `loss` ni `Trainer`.

<!--en:736e8bb6-->
::: {.slide title="Repaso de conceptos: subdesbordamiento, doble aplicación de softmax y crecimiento del vocabulario"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:b57533e0-->
Comprobar la comprensión de la estabilidad numérica y de los errores habituales de implementación:

<!--en:6c7c51ec-->
1. **Logits negativos extremos:** ¿Qué devuelve la función `softmax` implementada desde cero y sin desplazamiento para $\mathbf{o} = (-1000, -1000, -1000)$ en `float32`? ¿Qué devuelve la fórmula con desplazamiento?

<!--en:fd9b1fd9-->
2. **Error por aplicar softmax dos veces:** Por error, se añade `softmax` al final de `forward` antes de pasar la salida a la función de pérdida de entropía cruzada del framework. Para $q = 10$ clases, ¿cuál es la pérdida mínima que puede alcanzar el modelo, incluso cuando predice el vector determinista con codificación one-hot $\mathbf{p} = (1, 0, \ldots, 0)$?

<!--en:bb7ab0bf-->
3. **Crecimiento del vocabulario:** En un modelo de lenguaje con dimensión oculta $d = 1024$, tamaño del lote $n = 256$ y un vocabulario de $q = 10^6$ tokens, ¿cuánta memoria ocupan en `float32` la matriz de pesos de salida $\mathbf{W} \in \mathbb{R}^{d \times q}$ y la matriz de logits $\mathbf{O} \in \mathbb{R}^{n \times q}$?

<!--en:4520b9d0-->
**Respuestas:** **(1)** Sin desplazamiento, $\exp(-1000) = 0.0$ en las tres posiciones, por lo que la división da $0.0 / 0.0 = \texttt{NaN}$. Al restar $o_{\max} = -1000$, se obtiene $\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$. **(2)** Al sustituir $\mathbf{p} = (1, 0, \ldots, 0)$ en $-\log\mathrm{softmax}(\mathbf{p})_1$, se obtiene $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$. Por tanto, la pérdida de entrenamiento queda por encima de $1.46$. **(3)** La matriz $\mathbf{W}$ ocupa $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$ y un solo lote de logits $\mathbf{O}$ ocupa $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$.

<!--en:22841c4a-->
::: {.slide title="Resumen de la regresión softmax: implementación desde cero frente a implementación concisa"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:2b5426fe-->
| Componente | Implementación desde cero | Implementación concisa con el framework |

<!--en:9a3d2473-->
| **Parámetros** | Definición manual de $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ parámetros) | Capa lineal integrada con $10$ salidas |

<!--en:1539197a-->
| **Salida de la pasada hacia adelante** | Matriz de probabilidades $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | Matriz de logits sin normalizar $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$ (sin aplicar softmax) |

<!--en:bcf416da-->
| **Pérdida de entropía cruzada** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$ (indexación seguida de recorte) | Pérdida fusionada en forma log-sum-exp: $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |

<!--en:6ab12091-->
| **Estabilidad numérica** | Desbordamiento para $o > 88.7$. El recorte anula el gradiente si hay subdesbordamiento | El desplazamiento evita el desbordamiento de las exponenciales y el logaritmo de cero. El gradiente es $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |

<!--en:ad434712-->
| **Clase base `Classifier`** | Registra `'loss'` y `'acc'` durante la validación y usa SGD como optimizador predeterminado | Todos los clasificadores del libro heredan la clase base sin cambios |

<!--en:cfa7ed9a-->
| **Diagnóstico ($83\%$ de exactitud de validación)** | Matriz de confusión de $10\times 10$ dada por $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ y plantillas de $28\times 28$ | Los errores se concentran entre las $4$ clases de prendas para la parte superior del cuerpo cuyas plantillas se superponen |
