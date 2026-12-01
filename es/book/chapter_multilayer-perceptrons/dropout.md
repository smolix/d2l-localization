<!--en:61d6eacc-->
# Dropout

<!--en:a0b2a3fa-->
Cuando una red sobreparametrizada se entrena durante muchas épocas con datos escasos o ruidosos, acaba por memorizar las peculiaridades de los datos de entrenamiento y las etiquetas alteradas (:numref:`sec_generalization_deep`). El decaimiento de pesos (en inglés, weight decay) penaliza los pesos grandes (:numref:`sec_weight_decay`) y la parada temprana (en inglés, early stopping) detiene el entrenamiento antes de que la red llegue a memorizar los datos en las últimas etapas (:numref:`subsec_early_stopping`). Por su parte, el *dropout* regulariza la red al introducir ruido multiplicativo directamente en las capas ocultas durante el entrenamiento :cite:`Hinton.Srivastava.Krizhevsky.ea.2012,Srivastava.Hinton.Krizhevsky.ea.2014`. En cada pasada hacia adelante (en inglés, forward pass), la activación de cada unidad oculta se pone a cero con probabilidad $p$, de forma independiente de las demás. Así, cada unidad debe aprender características que funcionen de forma fiable sin depender de otras unidades concretas. Esa dependencia se denomina *coadaptación*. Durante la prueba se desactiva el dropout y se ejecuta la red completa de forma determinista.

<!--en:5efc8186-->
En esta sección formulamos el enmascaramiento y el cambio de escala del dropout invertido. Lo implementamos de dos maneras, desde cero y en una versión concisa, en un perceptrón multicapa (en inglés, multilayer perceptron, MLP) con dos capas ocultas para Fashion-MNIST. En un experimento con mucho ruido en las etiquetas, observamos cómo el dropout retrasa la memorización y medimos cuánto mejora la exactitud de validación respecto al modelo sin dropout.

<!--en:4d7e7e87-->
## Ruido en las capas ocultas

<!--en:0f0f89be-->
### Enmascaramiento y cambio de escala (dropout invertido)

<!--en:45a6bf3d-->
Introducir ruido aleatorio en las entradas durante el entrenamiento favorece el aprendizaje de funciones suaves y resistentes a las perturbaciones :cite:`Bishop.1995`. Consideremos un modelo lineal $\mathbf{w}^\top\mathbf{x} + b$ con error cuadrático. Si añadimos a cada entrada ruido de media cero y varianza $s^2$, de forma independiente para cada componente, la pérdida esperada aumenta en $s^2\|\mathbf{w}\|_2^2$. Este término equivale al decaimiento de pesos $\ell_2$. El dropout introduce ruido también en las capas ocultas mediante máscaras binarias aleatorias.

<!--en:975cc0ee-->
Consideremos una activación oculta $h_j$ y una *probabilidad de dropout* $p \in [0, 1)$. En cada paso de entrenamiento, generamos de forma independiente una máscara de Bernoulli $\xi_j \in \{0, 1\}$ con $P(\xi_j = 0) = p$ y $P(\xi_j = 1) = 1 - p$. Sustituimos $h_j$ por

<!--en:c01ee068-->
Durante el entrenamiento, dividimos por $1 - p$ las activaciones que se conservan (*dropout invertido*). Así, la esperanza de cada activación coincide con su valor original:

<!--en:0d43bfcb-->
Como durante el entrenamiento se mantiene la igualdad $\mathbb{E}[h_j'] = h_j$, **durante la inferencia basta con desactivar el dropout ($h_j' = h_j$), sin cambiar la escala de los pesos**. (En un modelo de regresión lineal con dropout en las entradas, de la fórmula de la varianza $\mathrm{Var}[x_j'] = \frac{p}{1-p}x_j^2$ se deduce que a la pérdida cuadrática se le suma una penalización ridge adaptativa. La pérdida esperada es $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum_j x_j^2 w_j^2$. En una red profunda no lineal, dado que $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$, la red determinista que se usa durante la prueba aproxima las predicciones del ensamble de $2^h$ subredes que se obtienen al aplicar las máscaras. Véanse los ejercicios :exref:`ex_dropout-monte-carlo-dropout` y :exref:`ex_dropout-geometric-mean`).

<!--en:50c31334-->
## Implementación

<!--en:3a469f20-->
### La capa de dropout

<!--en:86fe8cc3-->
La función `dropout_layer(X, dropout)`, que implementamos desde cero, genera un tensor de números aleatorios con distribución uniforme en $[0, 1)$. Donde el número generado es $\geq$ `dropout`, conserva el elemento de entrada correspondiente y lo divide por `1.0 - dropout`. Si `dropout == 1`, devuelve un tensor de ceros:

<!--en:fef4737c-->
Probemos `dropout_layer` en un tensor de $2 \times 8$ con probabilidades de dropout de $0$, $0.5$ y $1$. Apliquemos también dropout con $p = 0.2$ a un vector de un millón de unos y comprobemos que la media y la varianza empíricas concuerdan con sus valores teóricos, $1$ y $p/(1 - p) = 0.25$, respectivamente.

<!--en:d4963cb5-->
### Definición y entrenamiento del modelo desde cero

<!--en:2d29f689-->
Aplicamos dropout a las salidas de cada capa oculta justo después de la activación ReLU (:numref:`fig_dropout2`) y *solo* durante el entrenamiento. A continuación definimos el clasificador `DropoutMLPScratch` con dos capas ocultas ($784 \to 256 \to 256 \to 10$), inicialización de He y una probabilidad de dropout para cada capa oculta (`dropout_1` y `dropout_2`):

<!--en:b5317627-->
![En cada paso de entrenamiento, el dropout desactiva un subconjunto aleatorio de unidades ocultas (en la figura, $h_2$ y $h_5$) y todas las conexiones que entran o salen de esas unidades.](../img/dropout2.svg)

<!--en:0cb00fbd-->
Las capas comprueban `autograd.is_training()`, que solo devuelve un valor verdadero dentro de `autograd.record()`.

<!--en:ae0b4b2d-->
Las capas comprueban `self.training`. Cuando el entrenador llama a `model.eval()`, este atributo toma el valor `False`.

<!--en:04c950dd-->
Las capas comprueban `self.training`. El método `Module.call` establece su valor a partir del argumento `training` que pasa Keras.

<!--en:ff8410a7-->
Las capas comprueban `self.deterministic`. La vista de evaluación del entrenador establece su valor en `True`.

<!--en:a63aea76-->
Creamos una instancia de `DropoutMLPScratch` con `dropout_1 = 0.2` después de la primera capa oculta, `dropout_2 = 0.5` después de la segunda y una tasa de aprendizaje (en inglés, learning rate) de `lr = 0.1`. Agrupamos los hiperparámetros en `hparams` para reutilizarlos más adelante y entrenamos el modelo durante $20$ épocas con Fashion-MNIST:

<!--en:c0d81a71-->
Durante las primeras épocas, la pérdida de entrenamiento está *por encima* de la pérdida de validación. Esto se debe a que calculamos la primera con las máscaras aleatorias de dropout activas y la segunda con la red completa, que funciona de manera determinista.

<!--en:41f09a2d-->
### Implementación concisa

<!--en:8ff0824f-->
Con las capas `Dropout` del framework dentro de `Sequential`, podemos expresar exactamente la misma arquitectura de dos capas ocultas en unas pocas líneas:

<!--en:47353cd0-->
## Efectos del dropout cuando hay ruido en las etiquetas

<!--en:f05f1e41-->
Con las $60{,}000$ imágenes del conjunto de entrenamiento de Fashion-MNIST, un MLP sin regularización apenas se sobreajusta en 20 épocas. Por tanto, el dropout tiene poco margen para mejorar el resultado. Para observar su efecto cuando la red tiende a memorizar etiquetas incorrectas, retomamos el benchmark de $1{,}000$ imágenes con ruido en las etiquetas que usamos en la :numref:`subsec_early_stopping`. Con `d2l.corrupt` reasignamos al azar el $40\%$ de las etiquetas de entrenamiento. Tras la reasignación, el $\sim 36\%$ de los ejemplos tiene una etiqueta incorrecta. La siguiente máscara booleana identifica esos ejemplos: `wrong = labels != y`.

<!--en:f0109cff-->
Entrenamos `DropoutMLP` durante $200$ épocas con `(X, labels)` y comparamos dos probabilidades de dropout en ambas capas ocultas: `p = 0` (sin dropout) y `p = 0.5`. Con `d2l.Tracker` registramos tanto la exactitud en el subconjunto de entrenamiento con etiquetas incorrectas `X[wrong]` como la exactitud en los datos reservados para validación `X_val`:

<!--en:ede111f2-->
Veamos qué ocurre en cada uno de los dos casos:

<!--en:97b673e3-->
- **Sin dropout ($p = 0$):** Al llegar a la época 100, el MLP ya ha memorizado el $100\%$ de las etiquetas de entrenamiento incorrectas y la exactitud de validación ha caído $\sim 10$ puntos porcentuales respecto de su máximo inicial.

<!--en:47caeb0e-->
- **Con dropout ($p = 0.5$):** El MLP tarda más en memorizar las etiquetas incorrectas. En la época 200 reproduce solo entre el $70$ y el $85\%$ de ellas, aproximadamente. En las últimas 10 épocas, la exactitud media de validación es **de 3 a 6 puntos porcentuales mayor** que la de la red sin regularización. Sin embargo, la curva de etiquetas incorrectas sigue subiendo. El dropout retrasa el deterioro sin llegar a evitarlo, por lo que se combina con la parada temprana.

<!--en:51962aae-->
En la práctica, el dropout resulta más útil cuando el número de parámetros supera con creces el tamaño del conjunto de datos y el entrenamiento dura muchas épocas. Así ocurría con los clasificadores de imágenes de principios de la década de 2010, como AlexNet (véase la :numref:`sec_alexnet`). En el preentrenamiento de modelos fundacionales con una sola pasada por los datos, por lo general se reduce la probabilidad de dropout o se prescinde de él. Lo mismo ocurre justo antes de una capa de normalización por lotes (en inglés, batch normalization), como las que se describen en la :numref:`sec_batch_norm`. En ese punto, el dropout multiplica el segundo momento por $1/(1-p)$ durante el entrenamiento. Por eso, la varianza que estima la capa durante el entrenamiento difiere de la varianza de sus entradas durante la prueba :cite:`Li.Chen.Hu.ea.2019`.

<!--en:30ac03ff-->
## Resumen

<!--en:a75b41b0-->
Durante el entrenamiento, el dropout invertido pone a cero cada activación oculta de forma independiente con probabilidad $p$ y multiplica las activaciones que se conservan por $1/(1 - p)$. Este cambio de escala mantiene $\mathbb{E}[h_j'] = h_j$ a la vez que introduce una varianza de $\frac{p}{1 - p}h_j^2$. Por eso, durante la prueba, la red completa se ejecuta de forma determinista, sin máscaras ni cambios de escala en los pesos. En conjuntos de datos pequeños o ruidosos, cuando el número de parámetros supera con creces el tamaño de la muestra, el dropout dificulta la coadaptación frágil entre unidades ocultas, retrasa la memorización de etiquetas alteradas y mejora en varios puntos porcentuales la exactitud en los datos reservados para validación. Como el dropout retrasa la memorización sin llegar a impedirla, funciona mejor en combinación con la parada temprana y el decaimiento de pesos.

<!--en:2294243a-->
## Ejercicios

<!--en:75cbaf74-->
1. [code] **Probabilidades de dropout.** El modelo de esta sección desactiva unidades con probabilidad 0.2 después de la primera capa oculta y con probabilidad 0.5 después de la segunda.
    1. Entrene el modelo con las dos probabilidades intercambiadas, luego con ambas en 0.5 y por último con ambas en 0.8. Indique la mejor exactitud de validación de cada ejecución. ¿Qué capa tolera la probabilidad más alta?
    1. El entrenador `Trainer` calcula la pérdida de entrenamiento con las máscaras activadas y representa ese valor en la gráfica. Tras el entrenamiento, evalúe la pérdida en las imágenes de entrenamiento con las máscaras desactivadas. Para cada red, calcule la diferencia entre la pérdida de entrenamiento y la de validación. Compare esa diferencia entre la red entrenada con dropout y la entrenada sin él.

<!--en:d9ad732f-->
1. **Dropout e inicialización de He.** En la inicialización de He (véase la :numref:`subsec_he_init`), se elige la varianza de los pesos para mantener constante la media de los cuadrados de las preactivaciones de una capa a la siguiente.
    1. Durante el entrenamiento se aplica dropout con probabilidad $p$. ¿Por qué factor se multiplica la media de los cuadrados de las preactivaciones en la capa siguiente? Indique el factor para cada una de las dos capas de dropout del modelo de esta sección.
    1. En una red con $K - 1$ capas ocultas, cada una seguida de dropout con probabilidad $p$, ¿cómo crece el factor acumulado al aumentar $K$? Dado que la red funciona sin dropout durante la prueba, ¿debería la inicialización compensar ese factor? Relacione su respuesta con el desajuste entre entrenamiento y prueba que se produce al aplicar dropout antes de una capa de normalización por lotes.

<!--en:6f5aa4d6-->
1. [code] **Dropout de Monte Carlo.** Durante la prueba, mantenga activo el dropout en el modelo `DropoutMLPScratch` ya entrenado. Ejecute $T = 20$ pasadas hacia adelante por cada imagen de validación y promedie las salidas de la función softmax :cite:`Gal.Ghahramani.2016`. Compare la exactitud y la calibración de estas predicciones con las que se obtienen en una sola pasada por imagen con el dropout desactivado. Para evaluar la calibración en cada caso, tome la probabilidad más alta de la predicción final de cada imagen y compare la media de esas probabilidades con la exactitud. ¿Cómo cambia la exactitud al aumentar $T$ de 1 a 20?
   :exlabel:`ex_dropout-monte-carlo-dropout`

<!--en:db8d98d7-->
1. [code] **Dropout y decaimiento de pesos.** El decaimiento de pesos y el dropout regularizan el modelo de esta sección mediante mecanismos distintos. Evalúe cada ejecución según su mejor exactitud de validación y la diferencia entre la pérdida de entrenamiento y la de validación. Calcule ambas pérdidas con las máscaras desactivadas.
    1. Fije en cero ambas probabilidades de dropout y añada decaimiento de pesos como en la :numref:`sec_weight_decay`, con los valores $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}\}$. Compare estas ejecuciones con las de esta sección con dropout y sin él.
    1. Mantenga las probabilidades de dropout en 0.2 y 0.5 y añada decaimiento de pesos con los mismos valores. ¿Se suman los efectos de los dos regularizadores, es menor la mejora adicional al combinarlos o se anulan entre sí?

<!--en:3505f5e8-->
1. **Dropout durante la prueba.** ● Fije `dropout_1` en cero para que solo se enmascare la segunda capa oculta. Sea $\boldsymbol{\xi}$ una variable que recorre todas las máscaras de esa capa. Sean $\mathbf{o}(\boldsymbol{\xi})$ y $\hat{\mathbf{y}}(\boldsymbol{\xi})$ los logits y la salida de la función softmax, respectivamente, cuando se aplica la máscara $\boldsymbol{\xi}$, cuya probabilidad es $P(\boldsymbol{\xi})$. Demuestre que los logits de la red completa son iguales a $\sum_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\, \mathbf{o}(\boldsymbol{\xi})$. Demuestre además que la salida de la función softmax de la red completa es igual a la media geométrica ponderada normalizada

    $$\tilde{y}_j = \frac{\prod_{\boldsymbol{\xi}} \hat{y}_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum_k \prod_{\boldsymbol{\xi}} \hat{y}_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$$

    Explique por qué, en general, no se cumple ninguna de las dos igualdades cuando `dropout_1` es distinto de cero.
   :exlabel:`ex_dropout-geometric-mean`

<!--en:f1aa5423-->
[Discusiones](https://d2l.discourse.group/t/100)

<!--en:0f39d062-->
[Discusiones](https://d2l.discourse.group/t/101)

<!--en:02567678-->
[Discusiones](https://d2l.discourse.group/t/261)

<!--en:a723aec0-->
[Discusiones](https://d2l.discourse.group/t/17987)

<!--en:abfa3783-->
Regularización con dropout mediante ruido multiplicativo en las capas ocultas<br>**coadaptación · dropout invertido $1/(1-p)$ · funcionamiento en entrenamiento y en prueba · memorización más lenta de etiquetas ruidosas**

<!--en:c85aadba-->
::: {.slide title="¿Por qué introducir ruido aleatorio en las unidades ocultas?"}

<!--en:fe8bdd90-->
[Motivación y coadaptación]{.kicker}

<!--en:17115cf4-->
- **Tres regularizadores complementarios:** El decaimiento de pesos penaliza los valores altos de la norma al cuadrado de los pesos, $\|\mathbf{W}\|_{\textrm{F}}^2$. La parada temprana detiene el entrenamiento antes de que la red memorice el ruido en las últimas etapas. En cada paso de entrenamiento, el **dropout** (Srivastava et al., 2014) pone a cero cada unidad oculta con probabilidad $p$.

<!--en:d367b0d1-->
- **Prevención de la coadaptación entre unidades ocultas:** Cuando las unidades siempre están presentes juntas, un grupo de neuronas puede especializarse en corregir errores aislados de entrenamiento. El enmascaramiento aleatorio obliga a cada unidad a extraer características que resulten útiles junto con subconjuntos aleatorios de otras unidades.

<!--en:a48c14f4-->
::: {.slide title="Ejemplo inicial: equivalencia entre el ruido en las entradas y el decaimiento de pesos L2"}

<!--en:677b1197-->
[El ruido como regularización]{.kicker}

<!--en:a4dc89de-->
- **Equivalencia de Bishop (1995):** Si se perturban las entradas con ruido independiente $\boldsymbol{\epsilon}$ de media cero y varianza $s^2$, el término cruzado se anula en esperanza ($\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$). La pérdida esperada aumenta exactamente en la penalización ridge $\ell_2$ de valor $s^2\|\mathbf{w}\|_2^2$.

<!--en:9b65913a-->
- **Del ruido aditivo al multiplicativo:** El dropout introduce ruido en todas las capas ocultas al multiplicar sus activaciones por máscaras binarias aleatorias.

<!--en:1d5a6fda-->
::: {.slide title="Enmascaramiento y cambio de escala por un factor de 1/(1 − p) en el dropout invertido"}

<!--en:6f14e397-->
[Formulación matemática]{.kicker}

<!--en:feb83ec5-->
- **La esperanza se conserva durante el entrenamiento ($\mathbb{E}[h_j'] = h_j$):** Dividir las activaciones que se conservan por $1 - p$ durante el entrenamiento garantiza que $\mathbb{E}[h_j'] = p \cdot 0 + (1 - p)\frac{h_j}{1 - p} = h_j$.

<!--en:c8f9ea6a-->
- **Sin costo adicional durante la prueba:** En la inferencia basta con desactivar el dropout ($h_j' = h_j$), sin cambiar la escala de los pesos.

<!--en:d6d78254-->
::: {.slide title="Aumento de la varianza con el dropout invertido"}

<!--en:e608a2ca-->
[Cambio de escala del segundo momento]{.kicker}

<!--en:79b09a6e-->
- **Escala del ruido multiplicativo:** Con $p = 0.5$, las activaciones que se conservan se duplican ($2\times$) y la desviación estándar del ruido equivale al $100\%$ de $|h_j|$. Con $p = 0.8$, el factor de escala es $5\times$ ($\textrm{std} = 2|h_j|$).

<!--en:3a4d2ed7-->
- **Cambio en el segundo momento:** Durante el entrenamiento, el segundo momento $\mathbb{E}[(h_j')^2]$ es el de la activación original multiplicado por $\frac{1}{1-p}$. Si se aplica dropout justo antes de BatchNorm, la varianza que estima esa capa durante el entrenamiento difiere de la varianza de sus entradas durante la inferencia.

<!--en:2ab8cadc-->
::: {.slide title="Penalización ridge adaptativa frente al desajuste en redes no lineales durante la prueba"}

<!--en:9e4ccb43-->
[Resultado exacto en el caso lineal frente a aproximación con ReLU]{.kicker}

<!--en:ec10d4d7-->
¿Qué relación hay entre la red determinista que se usa en la prueba ($h_j' = h_j$) y las $2^h$ subredes posibles de las que se extraen muestras aleatorias durante el entrenamiento?

<!--en:2c5c5429-->
**1. Penalización ridge adaptativa exacta en una capa lineal:**

<!--en:e6075348-->
- El cuadrado de cada peso, $w_j^2$, se penaliza en proporción a la energía $x_j^2$ de la característica correspondiente (la regularización es más intensa para las características frecuentes)

<!--en:e19a6e3b-->
**2. Desajuste al tomar la esperanza antes o después de una función no lineal ($\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$):**

<!--en:487e66ce-->
| $(h_1', h_2')$ con $p = 0.5$ | $(0, 0)$ | $(2, 0)$ | $(0, 2)$ | $(2, 2)$ |

<!--en:f2de7e52-->
| Preactivación $z = h_1' - h_2'$ | $0$ | $+2$ | $-2$ | $0$ |

<!--en:75365b9c-->
- La media de las salidas de ReLU en las subredes es $\mathbb{E}[\mathrm{ReLU}(z)] = 0.5$, mientras que la red determinista da $\mathrm{ReLU}(\mathbb{E}[z]) = \mathrm{ReLU}(0) = 0$ durante la prueba.

<!--en:552dc9c0-->
::: {.slide title="Implementación del dropout invertido en tres líneas de código"}

<!--en:e0151bb4-->
[Capa implementada desde cero]{.kicker}

<!--en:9cfc761a-->
La función `dropout_layer(X, dropout)` genera números aleatorios uniformes en $[0, 1)$, conserva los elementos de la entrada cuyos números aleatorios son $\ge p$ y multiplica esos elementos por $1 / (1 - p)$:

<!--en:fedcb087-->
::: {.slide title="Ubicación del dropout en un MLP con varias capas"}

<!--en:beee0837-->
[Arquitectura y cambio de modo]{.kicker}

<!--en:75453b18-->
Se aplica dropout justo después de la activación ReLU de cada capa oculta. Está activo **solo durante el entrenamiento** y se omite durante la validación y la inferencia:

<!--en:f920b335-->
- **MLP de dos capas ocultas para Fashion-MNIST:** $784 \to 256 \to 256 \to 10$ ($269{,}322$ parámetros, inicialización de He).

<!--en:4ee54bf3-->
- **Probabilidad de dropout por capa:** Cerca de la entrada se usa una probabilidad menor (`dropout_1 = 0.2`) para conservar la señal de las características originales. En las capas más profundas, donde el riesgo de coadaptación es máximo, se usa una probabilidad mayor (`dropout_2 = 0.5`).

<!--en:3d66c908-->
- **Enmascaramiento automático en la pasada hacia atrás:** Como $h_j' = \frac{\xi_j}{1 - p}h_j$, la diferenciación automática multiplica por $0$ los gradientes que pasan por las unidades desactivadas y por $\frac{1}{1 - p}$ los que pasan por las demás.

<!--en:dc3fb122-->
::: {.slide title="Definición y entrenamiento de DropoutMLPScratch"}

<!--en:f6f46dbb-->
[Modelo desde cero]{.kicker}

<!--en:9676c0e6-->
En `DropoutMLPScratch`, cada llamada a `dropout_layer` se ejecuta solo si el indicador del framework señala que el modelo está en modo de entrenamiento:

<!--en:b32bb124-->
::: {.slide title="Curva de entrenamiento de 20 épocas con Fashion-MNIST completo"}

<!--en:0b6411a5-->
[Benchmark con el conjunto de datos completo]{.kicker}

<!--en:af67f020-->
Al entrenar `DropoutMLPScratch` durante $20$ épocas con las $60{,}000$ imágenes, se alcanza una exactitud de validación del $\sim 87\%$:

<!--en:0523388a-->
- **Por qué la pérdida de entrenamiento está *por encima* de la pérdida de validación al principio:** `train_loss` se calcula con subredes sujetas al ruido de las máscaras ($p_1 = 0.2, p_2 = 0.5$). Para `val_loss` se usa la red completa sin máscaras, que aproxima las predicciones del ensamble sin introducir ruido.

<!--en:a6022661-->
- **Poco sobreajuste con $60{,}000$ imágenes sin ruido:** En $20$ épocas, incluso un MLP sin regularización apenas se sobreajusta al conjunto de datos completo. El siguiente experimento muestra el efecto del dropout cuando hay ruido en las etiquetas.

<!--en:5262f50c-->
::: {.slide title="Implementación concisa con las capas de dropout del framework"}

<!--en:05952cca-->
[API de alto nivel]{.kicker}

<!--en:2d4e70db-->
En los contenedores `Sequential` del framework se coloca un módulo `Dropout(p)` después de cada `ReLU`. Las máscaras se activan en modo `train` y se desactivan en modo `eval` de forma automática dentro de `Trainer`:

<!--en:0933aeea-->
::: {.slide title="Control de la memorización al reasignar al azar el 40 % de las etiquetas"}

<!--en:9c425cb9-->
[Prueba de estrés con ruido en las etiquetas]{.kicker}

<!--en:b5b23e5d-->
En el benchmark de $1{,}000$ imágenes se reasigna al azar el $40\%$ de las etiquetas. Tras la reasignación, el $\sim 36\%$ de los ejemplos tiene una etiqueta incorrecta. Se entrena `DropoutMLP` durante $200$ épocas con cada una de las dos probabilidades de dropout, $p = 0$ y $p = 0.5$:

<!--en:ec5ac706-->
- **Sin dropout ($p = 0$, azul):** El modelo ya ha memorizado el $100\%$ de las etiquetas incorrectas en la época 100 (`C0--`). Como consecuencia, la exactitud de validación (`C0-`) cae $\sim 10$ puntos respecto a su máximo inicial.

<!--en:fdefe227-->
- **Con dropout ($p = 0.5$, naranja):** El modelo memoriza más despacio las etiquetas incorrectas (`C1--`): en la época 200 reproduce el $70$-$85\%$ y la curva sigue subiendo. La exactitud de validación final es **de 3 a 6 puntos porcentuales mayor** que sin dropout (`C1-`).

<!--en:0821d58e-->
::: {.slide title="Tres interpretaciones complementarias del dropout"}

<!--en:2d703e6e-->
[Perspectivas teóricas]{.kicker}

<!--en:1ef0f1c3-->
- **Regularización adaptativa mediante ruido:** El dropout introduce ruido multiplicativo de varianza $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$. Los pesos de las características de mayor energía reciben una penalización mayor ($\propto \frac{p}{1-p}x_j^2 w_j^2$).

<!--en:6901205e-->
- **Prevención de la coadaptación (Hinton et al.):** Las dos unidades de cualquier par se conservan juntas con probabilidad $(1 - p)^2$ (el $25\%$ con $p = 0.5$). Así se rompen las dependencias frágiles entre unidades que se ajustan juntas a etiquetas ruidosas.

<!--en:0bb787ad-->
- **Ensamble implícito de subredes:** Las $2^h$ subredes que se obtienen con las máscaras comparten los pesos ($2^{512} \approx 10^{154}$ máscaras en el MLP de 2 capas ocultas).

<!--en:1ed0b0a3-->
::: {.slide title="Cuándo usar dropout y cuándo evitarlo"}

<!--en:57bd6a5d-->
[Pautas actuales de ingeniería]{.kicker}

<!--en:69ef322e-->
- **Capas densas con pocos datos o datos ruidosos ($p \in [0.2, 0.5]$):** Si el cociente $p/n$ entre el número de parámetros y el de ejemplos es alto y el entrenamiento dura muchas épocas, el riesgo de coadaptación es elevado.

<!--en:e85e86fe-->
- **Transformers de varias épocas ($p \approx 0.1$) frente a LLM de una sola época ($p = 0.0$):** En el preentrenamiento de una sola pasada por billones de tokens, cada paso usa datos nuevos. Así, la memorización no se acumula de una época a otra.

<!--en:f5039e95-->
- **Evitar el dropout justo antes de BatchNorm ($p = 0.0$):** Si se aplica dropout durante el entrenamiento, el segundo momento se multiplica por $\frac{1}{1-p}$. Por eso, la varianza que estima BatchNorm durante el entrenamiento difiere de la varianza de sus entradas durante la prueba (Li et al., 2019).

<!--en:b7ce1573-->
::: {.slide title="Repaso de conceptos: dropout invertido, conservación conjunta de unidades y varianza"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:79ad73f0-->
Poner a prueba los conocimientos sobre las matemáticas del dropout y su comportamiento en la práctica:

<!--en:847acf37-->
1. **Dropout extremo ($p = 0.8$):** Si una unidad oculta tiene una activación $h_j = 1.0$ y se aplica dropout invertido con $p = 0.8$, ¿qué valor toma la activación si la unidad se conserva? ¿Cuánto valen $\mathbb{E}[h_j']$ y $\mathrm{Var}[h_j']$?

<!--en:31170022-->
2. **Probabilidad de conservar varias unidades a la vez:** En una capa oculta de 256 unidades con $p = 0.5$, ¿cuántas unidades se conservan en promedio por ejemplo? Para tres unidades concretas $(j_1, j_2, j_3)$, ¿en qué fracción de los pasos de entrenamiento se conservan *las tres* a la vez?

<!--en:f60f0533-->
3. **Dropout activo por error durante la prueba:** ¿Qué síntomas aparecen si se deja el modelo por error en modo de entrenamiento durante la validación?

<!--en:557b98b6-->
**Respuestas:**

<!--en:fac36778-->
1. **Con $p = 0.8$:** La activación toma el valor $1 / (1 - 0.8) = 5.0$ cuando la unidad se conserva, lo que ocurre el $20\%$ de las veces. La media es $\mathbb{E}[h_j'] = 0.2 \times 5.0 = 1.0$ y la varianza es $\mathrm{Var}[h_j'] = \frac{0.8}{0.2}(1.0)^2 = 4.0$ (desviación estándar de $2.0 = 2|h_j|$).

<!--en:a2538629-->
2. **Unidades que se conservan juntas:** En promedio se conservan $256 \times 0.5 = 128$ unidades. Para cualquier terna $(j_1, j_2, j_3)$, las tres unidades se conservan juntas en solo el $(1 - 0.5)^3 = 1/8 = 12.5\%$ de los pasos.

<!--en:de046b62-->
3. **Error durante la prueba:** Las predicciones de validación pueden variar de una llamada a otra y la exactitud de una sola pasada suele ser menor. En el ejercicio se promedian las predicciones de $T \ge 20$ pasadas de Monte Carlo para reducir la variabilidad.

<!--en:fdbcfd4c-->
::: {.slide title="Resumen de la regularización con dropout"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f2929934-->
- **Máscara invertida sin sesgo:** La fórmula $h_j' = \frac{\xi_j h_j}{1 - p}$ conserva la igualdad $\mathbb{E}[h_j'] = h_j$ durante el entrenamiento. Por tanto, en la prueba se usa la red sin ningún cambio de escala ($h_j' = h_j$).

<!--en:dcaa35e8-->
- **Regularización adaptativa:** El dropout introduce ruido multiplicativo con varianza $\mathrm{Var}[h_j'] = \frac{p}{1-p}h_j^2$. En las capas lineales, esto equivale a una penalización $\ell_2$ ponderada por la energía de cada característica.

<!--en:13511773-->
- **Resultado experimental:** En Fashion-MNIST con un $40\%$ de etiquetas reasignadas al azar ($n = 1{,}000$), el dropout con $p = 0.5$ retrasa la memorización de etiquetas incorrectas y mejora la exactitud de validación entre $3$ y $6$ puntos porcentuales.
