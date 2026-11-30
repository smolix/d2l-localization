<!--en:afc72d25-->
# Implementación

<!--en:ac1d7b3f-->
En la :numref:`sec_mlp` diseñamos a mano los pesos de una red de dos unidades ReLU para resolver XOR. Usemos ahora SGD con minilotes (en inglés, minibatch SGD) para que la red aprenda características ocultas directamente de las imágenes de Fashion-MNIST. Al insertar una sola capa oculta de $h = 256$ unidades ReLU entre los $d = 784$ píxeles de entrada y los $q = 10$ logits de clase, multiplicamos por 26 tanto el número de parámetros como el de operaciones de punto flotante por imagen ($203{,}530$ parámetros frente a $7{,}850$ en la regresión softmax).

<!--en:880fe95e-->
En esta sección implementamos el MLP de dos capas de dos maneras: desde cero (`MLPScratch`) y de forma concisa (`MLP`) con los contenedores `Sequential` de los frameworks. Antes de entrenar la red, hacemos tres comprobaciones básicas rápidas. Después comparamos su curva de aprendizaje y su tiempo por época en la GPU con los de la regresión softmax. Por último, examinamos los patrones de pesos que las unidades ocultas aprenden en $\mathbf{W}^{(1)}$.

<!--en:6275dcac-->
## Implementación desde cero

<!--en:c720f4d1-->
### Los parámetros y la pasada hacia adelante

<!--en:71f690af-->
Aplanamos cada imagen de $28 \times 28$ para obtener $d = 784$ características. Para un MLP con una sola capa oculta de $h = 256$ unidades y $q = 10$ salidas (:numref:`fig_mdl-mlp-arch`), reservamos memoria para cuatro tensores de parámetros:

<!--en:316e64bc-->
![Arquitectura del MLP para Fashion-MNIST. Al aplanar cada imagen de un minilote de $n$ imágenes, se obtiene una matriz de $n \times 784$. Una capa afín seguida de ReLU produce la representación oculta $\mathbf{H}$ de $n \times 256$. La capa de salida la proyecta en la matriz $\mathbf{O}$ de $n \times 10$ logits de clase.](../img/mdl-mlp-arch.svg)

<!--en:6ddb187d-->
Para comparar el MLP con la regresión softmax en condiciones controladas, inicializamos ambas matrices de pesos con valores extraídos de $\mathcal{N}(0, 0.01^2)$ y fijamos ambos vectores de sesgo en $0$ (en la :numref:`sec_numerical_stability` veremos por qué hace falta una inicialización aleatoria para romper la simetría entre las unidades ocultas y qué mejora aporta la inicialización de He frente a `std=0.01`):

<!--en:bb2849d0-->
A continuación, implementamos desde cero la activación `relu(X)`, que actúa elemento a elemento. Multiplicamos `X` por la máscara booleana `X > 0`. Así, los elementos positivos conservan su valor y los negativos pasan a valer cero:

<!--en:4514ddef-->
TensorFlow no multiplica un tensor de punto flotante por uno booleano, por lo que primero convertimos la máscara al tipo `X.dtype`.

<!--en:bf8bd2d7-->
Reunimos los cálculos de la capa oculta en `hidden(self, X)`. Este método aplana cada imagen para que el minilote tenga la forma `(-1, self.num_inputs)` y calcula $\mathbf{H} = \mathrm{relu}(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$. Así, `forward(self, X)` solo devuelve los logits de clase sin normalizar, $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$, que `Classifier.loss` utiliza directamente:

<!--en:c74c4a87-->
### Comprobaciones antes del entrenamiento

<!--en:46264d0b-->
Antes de iniciar una ejecución de entrenamiento larga, pasamos una rebanada de solo 8 imágenes por la red *sin entrenar*. Así comprobamos tres invariantes en milisegundos:

<!--en:2bb1d429-->
1. **Formas:** El tensor `H` tiene forma `(8, 256)` y el tensor `O` tiene forma `(8, 10)`.

<!--en:f11edd71-->
2. **Pérdida inicial:** Con pesos cercanos a cero, los logits también quedan cerca de cero y las probabilidades de clase son casi uniformes ($\hat{y}_j \approx 1/10$). Por tanto, la pérdida de entropía cruzada inicial se aproxima a $\log 10 \approx 2.303$.

<!--en:90efbaf9-->
3. **Fracción de unidades ReLU activas:** Con sesgos nulos y pesos de distribución simétrica, aproximadamente el $50\%$ de las preactivaciones de la capa oculta son positivas.

<!--en:70d292d9-->
### Entrenamiento

<!--en:b7ccf386-->
Ahora entrenamos `MLPScratch` durante $30$ épocas con Fashion-MNIST. Usamos un tamaño de minilote de $256$ y una tasa de aprendizaje (en inglés, learning rate) de $\eta = 0.1$. Pasamos `num_gpus=1` para que `Trainer` use una GPU si hay alguna disponible:

<!--en:d52bb9d8-->
## Implementación concisa

<!--en:d76a6124-->
Con el contenedor `Sequential` de cada framework y sus capas lineales y ReLU integradas, podemos expresar exactamente la misma arquitectura en unas pocas líneas sin crear a mano los arrays de parámetros. Inicializamos los pesos con valores de $\mathcal{N}(0, 0.01^2)$ y los sesgos en $0$, como en `MLPScratch`:

<!--en:ee350d94-->
## Comparación con la regresión softmax

<!--en:04762695-->
### Exactitud

<!--en:607f56cb-->
Entrenemos la implementación concisa `MLP` y `d2l.SoftmaxRegression` durante $30$ épocas con la misma configuración. Para cada modelo, guardamos el tiempo medio transcurrido por época en `seconds` y la evolución de la exactitud de validación (en inglés, validation accuracy) en `curves`:

<!--en:b53d9f1c-->
Trazamos las tres curvas de exactitud de validación que guardamos en `curves`, desde la época 1 hasta la 30. Así comparamos directamente las dos implementaciones del MLP (desde cero y concisa) con el modelo lineal de referencia, la regresión softmax:

<!--en:1fe7fd7f-->
Para atenuar las fluctuaciones de una época a otra, mostramos la exactitud media de validación de cada modelo en las últimas cinco épocas (`acc[-5:]`), junto con la exactitud de `MLPScratch` en el conjunto de entrenamiento:

<!--en:60933eae-->
En las curvas de aprendizaje se distinguen dos patrones:

<!--en:396b95c1-->
1. **Arranque lento con `std=0.01`:** En la época 1, ambos MLP alcanzan una exactitud menor que la regresión softmax. Los elementos de $\mathbf{W}^{(1)}$ y $\mathbf{W}^{(2)}$ tienen una escala inicial del orden de $0.01$. Los pesos pequeños de la primera capa producen activaciones ocultas $\mathbf{H}$ de poca magnitud. A su vez, los gradientes que llegan a $\mathbf{W}^{(1)}$ se multiplican por pesos de salida del orden de $0.01$ hasta que crecen los pesos de $\mathbf{W}^{(2)}$. En la :numref:`sec_numerical_stability` eliminaremos este cuello de botella con la inicialización de He.

<!--en:7f86d6f6-->
2. **Reducción de una quinta parte de los errores de clasificación:** Entre las épocas 26 y 30, la exactitud de validación de la regresión softmax se estabiliza en torno al $84\%$ (tasa de error del $16\%$). En cambio, ambos MLP alcanzan una exactitud de validación del $\sim 87\%$ (tasa de error del $\sim 13\%$ y exactitud de entrenamiento entre el $87$ y el $90\%$). Así eliminan cerca del $20\%$ de los errores de la regresión softmax.

<!--en:4ba51b55-->
¿Qué errores persisten? En la :numref:`sec_fashion_mnist` vimos que las cuatro prendas que cubren el torso (camiseta, suéter, abrigo y camisa) se parecen entre sí, por lo que cabe esperar confusiones entre ellas. Para cada uno de los dos modelos que acabamos de entrenar, contamos los errores de validación y cuántos de ellos consisten en confundir una de estas prendas con otra:

<!--en:0be159e8-->
En ambos modelos, más de la mitad de los errores consisten en confundir dos prendas que cubren el torso. El MLP comete menos errores de este tipo que la regresión softmax, pero distinguir estas prendas sigue siendo lo más difícil de Fashion-MNIST.

<!--en:3b95e448-->
### Características aprendidas

<!--en:a55c1deb-->
En la :numref:`sec_softmax_scratch`, las 10 columnas de la matriz de pesos $\mathbf{W}$ de la regresión softmax tenían que servir de plantillas de prendas completas. Para ver qué aprendieron, en cambio, las 256 unidades ocultas del MLP, extraemos las matrices de pesos aprendidos $\mathbf{W}^{(1)}$ y $\mathbf{W}^{(2)}$ como arrays de NumPy:

<!--en:8c834513-->
Elegimos las 10 unidades ocultas cuyos vectores de pesos de entrada tienen mayor norma euclidiana y mostramos esos vectores como imágenes de $28 \times 28$. Etiquetamos cada unidad con la clase de prenda a la que asigna su mayor peso de salida positivo:

<!--en:d5a5f120-->
Estas imágenes no parecen plantillas de prendas completas. Cada unidad oculta de norma alta asigna pesos positivos a algunas regiones de la imagen (en rojo) y negativos a regiones vecinas (en azul). Así, la unidad responde a un **contraste** entre los píxeles claros de una región y los oscuros de la región contigua, por ejemplo, a lo largo de los hombros o de los costados del torso. La mayoría de los patrones abarcan buena parte de la prenda, por lo que no conviene interpretarlos como pequeños detectores de bordes. La capa de salida combina $256$ contrastes de este tipo para calcular sus diez puntuaciones.

<!--en:e9f803dc-->
### Parámetros, cálculo y tiempo

<!--en:a6e3d9a8-->
| Modelo | Parámetros | Operaciones de multiplicación y suma por imagen | Exactitud de validación (épocas 26-30) |

<!--en:389a140e-->
| Regresión softmax | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:299ffad7-->
| MLP ($h = 256$ unidades ReLU) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:8ce67db2-->
Aunque el MLP ejecuta 26 veces más operaciones de multiplicación y suma por imagen que la regresión softmax, comparemos cuánto tarda cada modelo en completar una época:

<!--en:143eead1-->
En el hardware moderno, especialmente en una GPU, ambos modelos tardan casi lo mismo en completar una época. Con una anchura de $h = 256$, la carga de datos y el costo adicional de Python o del lanzamiento de kernels dominan el tiempo de ejecución. Por eso, aunque el número de operaciones con matrices densas se multiplica por 26, el tiempo total apenas aumenta. En el ejercicio :exref:`ex_mlp-implementation-width` exploramos a partir de qué anchura las operaciones con matrices consumen más tiempo que la carga de datos.

<!--en:30ac03ff-->
## Resumen

<!--en:29b0ad35-->
Antes de iniciar el entrenamiento, basta con una pasada hacia adelante con un pequeño lote (en inglés, batch) para comprobar las formas de los tensores intermedios y del tensor de salida. En esa misma pasada comprobamos que la pérdida de entropía cruzada inicial está cerca de $\log q \approx 2.30$ y que se activa aproximadamente la mitad de las unidades ReLU de la capa oculta. En Fashion-MNIST, añadir una capa oculta de 256 unidades ReLU eleva la exactitud de validación del $\sim 84\%$ al $\sim 87\%$. Así, la tasa de error disminuye en casi una quinta parte y el tiempo transcurrido por época en la GPU apenas cambia respecto al de la regresión softmax. En lugar de formar plantillas borrosas de prendas completas, las unidades ocultas aprenden patrones de contraste que asignan pesos de signos opuestos a regiones vecinas. La capa de salida combina esos patrones.

<!--en:2294243a-->
## Ejercicios

<!--en:9fee2929-->
1. [code] **Una capa oculta sin activación.** Sustituya `relu` por la función identidad en `MLPScratch` y entrene el modelo resultante como en esta sección.
    1. Compare su exactitud de validación tras 30 épocas con la del MLP y la de la regresión softmax.
    1. Tras el entrenamiento, calcule $\mathbf{W} = \mathbf{W}^{(1)}\mathbf{W}^{(2)}$ y $\mathbf{b} = \mathbf{W}^{(2)\top}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$. Compruebe con un minilote que $\mathbf{X}\mathbf{W} + \mathbf{b}$ reproduce los logits del modelo.
    1. En el ejercicio :exref:`ex_mlp-linear-networks` vimos que una red de este tipo representa exactamente las aplicaciones afines cuya matriz de pesos tiene un rango menor o igual que la anchura de la capa oculta. Explique por qué esta restricción no limita aquí la capacidad expresiva del modelo. Indique por debajo de qué anchura se reduciría esa capacidad en Fashion-MNIST.

<!--en:e720c305-->
1. [code] **Una sola unidad oculta.** Fije `num_hiddens=1` en `MLPScratch` para que la capa oculta tenga una sola unidad ReLU con pesos $\mathbf{w}^{(1)} \in \mathbb{R}^{784 \times 1}$ y sesgo $b^{(1)} \in \mathbb{R}$. Así, cada entrada $\mathbf{x} \in \mathbb{R}^{1 \times 784}$ se reduce al escalar $t = \operatorname{ReLU}(\mathbf{x}\mathbf{w}^{(1)} + b^{(1)}) \geq 0$. Los logits son $\mathbf{o} = t\, \mathbf{w}^{(2)} + \mathbf{b}^{(2)}$, con $\mathbf{w}^{(2)} \in \mathbb{R}^{1 \times 10}$ y $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$.
    1. Demuestre que el modelo predice cada clase a lo sumo en un intervalo de $t$ y que el orden de estos intervalos a lo largo del eje $t$ depende únicamente de los elementos de $\mathbf{w}^{(2)}$. Describa las regiones del espacio de entrada que el modelo asigna a las clases e indique qué implica su forma para la separación de las diez clases de Fashion-MNIST.
    1. Suponga que, tras alguna actualización, se cumple $\mathbf{x}\mathbf{w}^{(1)} + b^{(1)} < 0$ para todos los ejemplos de entrenamiento. ¿Qué parámetros reciben gradientes distintos de cero a partir de ese momento? ¿Qué predice la red? ¿Por qué tiene poco efecto que esto le ocurra a una de las 256 unidades ocultas de esta sección?
    1. Entrene el modelo cinco veces. Para cada ejecución, indique la exactitud de validación y la fracción de ejemplos de validación para los que se cumple $t > 0$. Use `model.hidden` para obtener el valor de la unidad oculta en cada ejemplo. Si en alguna ejecución la fracción es cero, compare el resultado con su respuesta al apartado (b).

<!--en:1d66cb42-->
1. [code] **Anchura.** Entrene `MLP` como en esta sección, durante 30 épocas, con una tasa de aprendizaje de 0.1 y con las siguientes anchuras de la capa oculta: $h \in \{16, 64, 256, 1024, 4096\}$. Registre la exactitud de validación final y el tiempo por época.
    1. Represente ambas magnitudes en función de $h$, con el eje de la anchura en escala logarítmica. ¿A partir de qué anchura es la mejora de la exactitud menor o igual que su variación de una época a otra?
    1. El número de operaciones de multiplicación y suma crece en proporción a $h$. Mida cuánto tarda una pasada por los datos de entrenamiento en la que solo se leen los minilotes, sin usar ningún modelo. Use esa medición para explicar qué parte del tiempo por época no aumenta con $h$. ¿A partir de qué anchura ocupan las operaciones aritméticas la mayor parte del tiempo en su hardware?
    1. Repita el entrenamiento para las anchuras de 64 y 1024 unidades con las tasas de aprendizaje $\{0.03, 0.1, 0.3\}$. ¿Depende de la anchura la mejor tasa de aprendizaje?
   :exlabel:`ex_mlp-implementation-width`

<!--en:0df17ad9-->
[Discusiones](https://d2l.discourse.group/t/92)

<!--en:3f951718-->
[Discusiones](https://d2l.discourse.group/t/93)

<!--en:40276b30-->
[Discusiones](https://d2l.discourse.group/t/227)

<!--en:54f2c178-->
[Discusiones](https://d2l.discourse.group/t/17985)

<!--en:2f0e5344-->
Implementación de perceptrones multicapa en Fashion-MNIST<br>**registro de parámetros · comprobaciones previas al entrenamiento · contenedor Sequential del framework · exactitud y características aprendidas**

<!--en:7a7ea72c-->
::: {.slide title="De la solución de XOR diseñada a mano al aprendizaje de características de las imágenes"}

<!--en:4c8c7a7a-->
[La pregunta empírica]{.kicker}

<!--en:0304f462-->
- **Modelo lineal de referencia:** La regresión softmax usa $784 \times 10 + 10 = 7{,}850$ parámetros. Su exactitud de validación se estanca en torno al $84\%$ y el modelo confunde prendas de silueta similar que cubren la parte superior del cuerpo.

<!--en:1bbec3be-->
- **MLP con 256 unidades ReLU:** Añadir una capa oculta de anchura $h = 256$ aumenta la capacidad del modelo hasta $203{,}530$ parámetros ($26\times$ más) y reduce los errores de clasificación en un $\sim 20\%$ (exactitud del $\sim 87\%$).

<!--en:636ba8cb-->
- **Cuatro objetivos de ingeniería:** Implementar el MLP desde cero y con `Sequential`, comprobar los invariantes antes del entrenamiento, medir la velocidad en la GPU y visualizar los filtros aprendidos en $\mathbf{W}^{(1)}$.

<!--en:f012420d-->
::: {.slide title="Arquitectura y distribución de los parámetros del MLP"}

<!--en:6ff7077b-->
[Arquitectura]{.kicker}

<!--en:9900729a-->
Cada imagen de $28 \times 28$ de un minilote de tamaño $n$ se aplana para formar una fila de $\mathbf{X} \in \mathbb{R}^{n \times 784}$. El MLP de dos capas reserva memoria para cuatro tensores de parámetros:

<!--en:8dc905f6-->
- **Capa oculta ($d = 784 \to h = 256$):** $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ ($200{,}704$ pesos) y $\mathbf{b}^{(1)} \in \mathbb{R}^{256}$ reúnen el $98.7\%$ de todos los parámetros.

<!--en:1f70d77a-->
- **Capa de salida ($h = 256 \to q = 10$):** $\mathbf{W}^{(2)} \in \mathbb{R}^{256 \times 10}$ ($2{,}560$ pesos) y $\mathbf{b}^{(2)} \in \mathbb{R}^{10}$

<!--en:853981db-->
- **Recuento total:** $785 \times 256 + 257 \times 10 = 203{,}530$ parámetros entrenables de punto flotante ($\approx 0.81\textrm{ MB}$ en `float32`)

<!--en:90b8de83-->
::: {.slide title="Por qué los pesos iniciales deben ser pequeños y aleatorios"}

<!--en:0d1326f7-->
[Invariantes de la inicialización]{.kicker}

<!--en:f94f0700-->
- **Romper la simetría requiere aleatoriedad:** Si todas las columnas de $\mathbf{W}^{(1)}$ fueran iguales al inicio y los pesos de salida también fueran iguales para todas las unidades ocultas, estas calcularían siempre la misma activación y recibirían el mismo gradiente. Las $256$ unidades actuarían como $1$ sola.

<!--en:7d7c4c4d-->
- **Escala inicial pequeña ($\sigma = 0.01$):** Los logits iniciales quedan cerca de $0$, por lo que la función softmax asigna probabilidades casi iguales a todas las clases ($\hat{y}_j \approx 1/10$, pérdida $\approx \log 10 \approx 2.303$).

<!--en:48d04bd7-->
- **Muestras aleatorias independientes:** Para inicializar los pesos de cada capa se extrae una muestra nueva. Así se evita reutilizar los mismos valores aleatorios en varias capas.

<!--en:c8136373-->
::: {.slide title="Reserva de memoria y registro de parámetros desde cero"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:161ca92f-->
Cada array se registra al crear con él una instancia de la clase de parámetros del framework. Así, el optimizador SGD de `Trainer` identifica y actualiza automáticamente los cuatro tensores:

<!--en:7ac04429-->
::: {.slide title="ReLU elemento a elemento y pasada hacia adelante en dos líneas"}

<!--en:beb6cc59-->
[Pasada hacia adelante]{.kicker}

<!--en:7deedf5f-->
- La función `relu(X)` se implementa mediante el enmascaramiento booleano `X * (X > 0)`. La pasada hacia adelante devuelve los logits de clase sin normalizar $\mathbf{O} = \mathbf{H}\mathbf{W}^{(2)} + \mathbf{b}^{(2)}$.

<!--en:b8c439bb-->
::: {.slide title="Tres comprobaciones básicas con ocho imágenes antes del entrenamiento"}

<!--en:b4dc3bb5-->
[Comprobaciones antes del entrenamiento]{.kicker}

<!--en:d848e9ca-->
Antes de iniciar un entrenamiento de varios minutos, basta con pasar una rebanada de $8$ imágenes por la red *sin entrenar* para comprobar tres invariantes en milisegundos:

<!--en:94f91575-->
1. **Formas de los tensores:** `H` tiene forma `(8, 256)` y `O` tiene forma `(8, 10)`. Así se detecta de inmediato si alguna matriz de pesos está transpuesta o si falta una llamada a `Flatten`.

<!--en:5b7ca693-->
2. **Pérdida inicial cercana a $\log 10 \approx 2.303$:** Es el valor esperado cuando los logits iniciales están cerca de $0$. Una pérdida similar también puede obtenerse si se pasan por error probabilidades casi uniformes. Por eso se comprueba además que la función de pérdida de entropía cruzada reciba los logits sin normalizar.

<!--en:b680454d-->
3. **Fracción de unidades ReLU activas cercana a $0.50$:** Con sesgos nulos y pesos de distribución gaussiana simétrica, aproximadamente la mitad de las preactivaciones $z_{ij}$ de la capa oculta son positivas en el paso $0$.

<!--en:4112bdfc-->
::: {.slide title="Entrenamiento de MLPScratch durante 30 épocas con Fashion-MNIST"}

<!--en:15f39798-->
[Curva de entrenamiento]{.kicker}

<!--en:f7604670-->
Se entrena `MLPScratch` durante $30$ épocas con minilotes de tamaño $n = 256$ y una tasa de aprendizaje $\eta = 0.1$:

<!--en:a081ee93-->
- **Convergencia gradual:** La pérdida de entrenamiento disminuye de forma sostenida desde $2.30$ hasta quedar por debajo de $0.35$, mientras que la exactitud de entrenamiento sube al $87\text{--}90\%$.

<!--en:8509005b-->
- **Meseta de validación:** La exactitud en el conjunto de validación alcanza el $\sim 87\%$ (frente al $\sim 84\%$ de la regresión softmax), aunque en alguna época puede quedar unos puntos por debajo.

<!--en:dfe96a73-->
::: {.slide title="Implementación concisa con el contenedor Sequential de cada framework"}

<!--en:05952cca-->
[API de alto nivel]{.kicker}

<!--en:a648cfa2-->
Con el contenedor `Sequential` de cada framework y sus capas lineales y ReLU integradas, se puede expresar exactamente la misma arquitectura en pocas líneas sin definir a mano los arrays de parámetros:

<!--en:e880be00-->
::: {.slide title="Sustitución de la inicialización predeterminada de los pesos"}

<!--en:bab693bc-->
[Inicialización predeterminada del framework frente a inicialización explícita]{.kicker}

<!--en:e393d77f-->
- **Valores predeterminados:** La capa densa del framework inicializa los pesos con muestras de una distribución uniforme o normal cuya escala depende del número de entradas por unidad. En este caso, $\sigma \approx 0.02$-$0.04$.

<!--en:753ad2cb-->
- **Comparación controlada:** Al inicializar los pesos con $\mathcal{N}(0, 0.01^2)$ y los sesgos en cero, se pueden comparar las trayectorias de entrenamiento de `MLP` y `MLPScratch` en las mismas condiciones.

<!--en:f23912b5-->
- **Avance sobre estabilidad numérica:** En redes profundas con capas ReLU se sustituirá la escala fija $\sigma = 0.01$ por la inicialización de He, que preserva la varianza ($\sigma = \sqrt{2/n_{\textrm{in}}}$).

<!--en:a446d072-->
::: {.slide title="Comparación de la exactitud del MLP y de la regresión softmax"}

<!--en:343fa0a9-->
[Comparación empírica]{.kicker}

<!--en:d4082825-->
Ambos MLP y el modelo de regresión softmax se entrenan durante $30$ épocas con la misma configuración:

<!--en:1bd743af-->
- **Retraso en la época 1 por usar $\sigma = 0.01$:** En la época 1, ambos MLP tienen mayor pérdida de entrenamiento que la regresión softmax ($\sim 1.04$ frente a $\sim 0.79$). Esto se debe a que los gradientes que se retropropagan hasta $\mathbf{W}^{(1)}$ quedan atenuados por los pesos de salida ($\mathbf{W}^{(2)} \sim 0.01$) hasta que crecen los pesos de $\mathbf{W}^{(2)}$.

<!--en:5898dc8a-->
- **Reducción del $20\%$ de los errores al llegar a la época 30:** Ambos MLP convergen a una exactitud de validación del $\sim 87\%$, frente al $\sim 84\%$ de la regresión softmax. Así se elimina casi una quinta parte de los errores de clasificación.

<!--en:755fdb8f-->
::: {.slide title="Exactitud media de validación en las últimas cinco épocas"}

<!--en:f2cb0bac-->
[Resumen cuantitativo]{.kicker}

<!--en:8609efb3-->
Al promediar la exactitud de validación de las épocas 26 a 30, se atenúan las fluctuaciones del SGD entre épocas y se comprueba que las implementaciones desde cero y concisa alcanzan una exactitud similar:

<!--en:d58a836d-->
La exactitud alcanza el $87\text{--}90\%$ en entrenamiento y el $\sim 87\%$ en validación. Con $60{,}000$ imágenes de entrenamiento, el MLP de $203{,}530$ parámetros presenta una brecha de generalización de solo unos puntos porcentuales tras $30$ épocas.

<!--en:ee96356b-->
::: {.slide title="26× más operaciones de punto flotante sin apenas aumentar el tiempo por época en GPU"}

<!--en:4a0103de-->
[Rendimiento del sistema]{.kicker}

<!--en:d2f9f247-->
La comparación entre el número de parámetros, las operaciones de multiplicación y suma por imagen y el tiempo medido en segundos por época muestra cómo influye el hardware en el rendimiento:

<!--en:243d187d-->
| Modelo | Parámetros | Operaciones de multiplicación y suma por imagen | Exactitud de validación (épocas 26-30) |

<!--en:681f2ffb-->
| Regresión softmax ($784 \to 10$) | $7{,}850$ | $7{,}840$ | $\sim 84\%$ |

<!--en:eabb8e0e-->
| MLP ($784 \to 256 \to 10$) | $203{,}530$ | $203{,}264$ | $\sim 87\%$ |

<!--en:9487d631-->
¿Por qué ejecutar $26\times$ más operaciones matriciales apenas aumenta el tiempo transcurrido en una GPU? Con una anchura de $h = 256$, la carga de los minilotes, la iteración en Python y la latencia de lanzamiento de los kernels de CUDA dominan el tiempo de ejecución. Los Tensor Core de la GPU calculan el producto matricial $(256 \times 784) \times (784 \times 256)$ en microsegundos.

<!--en:34a3772b-->
::: {.slide title="Características aprendidas: patrones de contraste"}

<!--en:58de2e79-->
[Visualización de los pesos de la primera capa]{.kicker}

<!--en:3c680729-->
En la regresión softmax, las $10$ columnas de la matriz de pesos debían servir de plantillas borrosas de prendas completas. Se seleccionan las $10$ columnas de mayor norma de $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 256}$ y se da a cada una la forma de una imagen de $28 \times 28$. Así se aprecia cómo colaboran las unidades ocultas:

<!--en:a12268b7-->
- **Patrones de contraste:** Las regiones rojas (pesos positivos, excitadores) y azules (pesos negativos, inhibidores) son contiguas. Por eso, la unidad responde a una zona clara junto a otra oscura, por ejemplo, a lo largo de los hombros o de los costados del torso.

<!--en:4e16e066-->
- **Combinación en la capa de salida:** Muchas unidades ocultas cuyos pesos tienen una norma alta contribuyen a las puntuaciones de las cuatro prendas de aspecto similar que cubren el torso (camisa, camiseta, suéter y abrigo). La capa de salida combina $256$ contrastes de este tipo para calcular sus diez puntuaciones.

<!--en:6ffe8aba-->
::: {.slide title="Repaso de conceptos: diagnóstico previo al entrenamiento y aumento de la anchura"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:d13d104a-->
Comprobar lo aprendido sobre la implementación y el diagnóstico de un MLP:

<!--en:51a93b64-->
1. **Diagnóstico de una inicialización defectuosa:** Una comprobación con $8$ imágenes antes del entrenamiento da una pérdida de entropía cruzada inicial de $14.8$ en vez de $2.30$ y una fracción de unidades ReLU activas de $0.50$. ¿De qué error conviene sospechar primero?

<!--en:e2b4ac5e-->
2. **Diagnóstico de una capa inactiva:** ¿Qué ocurre si la pérdida inicial es de $2.30$, pero la fracción de unidades ReLU activas es de $0.00$ en todo el lote?

<!--en:551ab74c-->
3. **Aumento de la anchura a $h = 1{,}024$:** Si se amplía la capa oculta de $256$ a $1{,}024$ unidades en Fashion-MNIST, ¿cuántos parámetros tiene el MLP y cuántas operaciones de multiplicación y suma efectúa por imagen?

<!--en:557b98b6-->
**Respuestas:**

<!--en:289757b2-->
1. **La escala inicial $\sigma$ de los pesos es demasiado grande** (o se usaron píxeles de tipo `uint8` en $[0, 255]$ sin cambiar su escala, en vez de valores de punto flotante en $[0, 1]$). Así se obtienen logits iniciales de gran magnitud que asignan a la clase verdadera una probabilidad cercana a cero.

<!--en:643e8e0f-->
2. **Sesgos iniciales negativos** (por ejemplo, si se inicializa $\mathbf{b}^{(1)}$ en $-5$ en vez de $0$). Si todas las preactivaciones del lote cumplen $z_{ij} < 0$, todas las unidades ReLU están inactivas en ese lote en el paso $0$.

<!--en:db4085ec-->
3. **Aumento de la anchura (4×):** $785 \times 1024 + 1025 \times 10 = 814{,}090$ parámetros y $784 \times 1024 + 1024 \times 10 = 813{,}056$ operaciones de multiplicación y suma por imagen ($4\times$ las del MLP de 256 unidades y $\sim 104\times$ las de la regresión softmax).

<!--en:ab75e325-->
::: {.slide title="Resumen de la implementación de perceptrones multicapa"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:e69a50c4-->
- **Implementación desde cero y API concisa:** Los pesos se registran con $\mathbf{W}^{(k)} \sim \mathcal{N}(0, 0.01^2)$ y los sesgos con $\mathbf{b}^{(k)} = \mathbf{0}$. La inicialización aleatoria rompe la simetría entre las unidades ocultas. La arquitectura coincide con `Sequential(Flatten, Linear(256), ReLU, Linear(10))`.

<!--en:dbf6d464-->
- **Verificación antes del entrenamiento:** Se comprueban las formas `(8, 256)` y `(8, 10)`, la pérdida inicial ($\text{loss} \approx \log 10 \approx 2.303$) y la fracción de unidades ReLU activas ($50\%$). Con $8$ imágenes, se detectan errores en $<1\textrm{ ms}$.

<!--en:3d3977d0-->
- **Rendimiento y características:** Con $26\times$ más operaciones de punto flotante, el tiempo por época en la GPU es $\sim 1\times$ el de la regresión softmax. Los patrones de contraste aprendidos en $\mathbf{W}^{(1)}$ elevan la exactitud del $84\%$ al $87\%$.
