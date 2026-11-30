<!--en:8386c2f6-->
# Diseño orientado a objetos para la implementación

<!--en:0b062db3-->
En la :numref:`sec_linear_scratch` implementamos la regresión lineal directamente con tensores y entrenamos el modelo con una función independiente `train` de doce líneas, ligada a un solo modelo y a un solo conjunto de datos. Más adelante estudiaremos los perceptrones multicapa, las redes convolucionales, las redes recurrentes y los Transformers. Si en cada sección reescribiéramos los cargadores de datos (en inglés, data loaders), los bucles que recorren las épocas y el código que promedia las métricas y actualiza los gráficos en tiempo real, tanto código repetido ocultaría las ideas nuevas.

<!--en:5bbb8438-->
Queremos centrarnos en el modelado y, al mismo tiempo, poder entender y modificar cada línea del sistema de entrenamiento. Por eso organizamos la biblioteca `d2l` en torno a tres abstracciones orientadas a objetos con responsabilidades bien definidas (:numref:`fig_oo_design`), inspiradas en frameworks como PyTorch Lightning :cite:`Falcon.ea.2019`:

<!--en:2af4f292-->
1. **`Module` (modelos):** Almacena los parámetros entrenables, define la pasada hacia adelante (`forward`), calcula la pérdida (`loss`), especifica los métodos `training_step` y `validation_step` y devuelve el optimizador mediante `configure_optimizers`.

<!--en:c0ea323f-->
2. **`DataModule` (datos):** Encapsula la descarga, el preprocesamiento y la división del conjunto de datos. Los métodos `train_dataloader()` y `val_dataloader()` dan acceso a los datos mediante objetos iterables.

<!--en:7565dc6c-->
3. **`Trainer` (bucle de entrenamiento):** Conecta cualquier `Module` con cualquier `DataModule`. En cada época ejecuta las pasadas de entrenamiento y validación por minilotes (en inglés, minibatches), promedia las métricas de los lotes (en inglés, batches) y traza las curvas de aprendizaje en tiempo real en un `ProgressBoard`.

<!--en:d9bad7a4-->
![Las tres clases principales del sistema de entrenamiento de `d2l`. `DataModule` proporciona los minilotes de entrenamiento y validación, `Module` define el modelo, la pérdida y el optimizador, y `Trainer` controla los bucles de entrenamiento y validación.](../img/mdl-linreg-oo-classes.svg)

<!--en:e0ac1db6-->
## Utilidades

<!--en:9605999e-->
Antes de implementar las tres clases principales, presentamos dos pequeñas utilidades de Python que nos ayudan a escribir definiciones legibles y autónomas en los cuadernos de Jupyter:

<!--en:1896af79-->
1. **`@add_to_class(Class)`:** Si presentamos una clase de 60 líneas en un solo bloque de código en un libro de texto o en un cuaderno de Jupyter, resulta difícil explicar cada método en el momento en que aparece. Con el decorador `@add_to_class(Class)` podemos definir primero la estructura básica de la clase y añadirle métodos poco a poco en las celdas de código posteriores.

<!--en:96adce25-->
2. **`HyperParameters` (`save_hyperparameters()`):** Las asignaciones como `self.a = a; self.b = b; ...` al principio de cada método `__init__` son código repetitivo. Cuando heredamos de `HyperParameters` y llamamos a `self.save_hyperparameters()`, el método inspecciona el marco de ejecución de la función que lo llamó. Guarda automáticamente cada argumento de `__init__` (salvo los que figuran en `ignore`) como atributo de `self`.

<!--en:e994fee1-->
Probemos el decorador con una clase sencilla `A` y un objeto `a` que ya creamos como instancia de esa clase:

<!--en:edd11414-->
Ahora añadimos un método `do` en otra celda. Como Python busca los métodos en la clase en el momento de la llamada, la instancia `a` que ya creamos tiene acceso inmediato a `do`:

<!--en:54bd4e3f-->
La segunda utilidad elimina el código repetitivo de los constructores, que de otro modo se llenarían de asignaciones como `self.lr = lr` y `self.batch_size = batch_size`. Como en aprendizaje profundo la mayoría de los argumentos de los constructores son hiperparámetros, heredamos de `d2l.HyperParameters` y llamamos a `self.save_hyperparameters()`. Este método guarda automáticamente cada argumento del constructor (salvo los que figuran en `ignore`) como atributo de `self`. Para ello, usa el módulo `inspect` de Python para inspeccionar el marco de ejecución del método que lo llamó. La implementación se encuentra en la :numref:`sec_utils`.

<!--en:a7b9d20c-->
Todas las clases que definamos en el resto de esta sección heredarán de `HyperParameters`.

<!--en:0281e568-->
## Modelos

<!--en:ce374478-->
La clase `Module` es la clase base de todos los modelos que implementamos. Hereda tanto del contenedor de redes neuronales propio del framework como de `d2l.HyperParameters`. Por defecto:

<!--en:7667c9ac-->
- Al llamar a `model(X)`, se invoca `model.forward(X)`.

<!--en:8a22a3a6-->
- `training_step(batch)` pasa las características (en inglés, features) `batch[:-1]` por el modelo, compara las predicciones con las etiquetas (en inglés, labels) `batch[-1]` y devuelve la pérdida media del minilote. Los modelos que veremos más adelante pueden devolver un diccionario de métricas que incluya `'loss'`.

<!--en:e03db1cb-->
- `validation_step(batch)` calcula la misma pérdida en un minilote de datos de validación. En la :numref:`sec_softmax_scratch`, la clase `Classifier` redefinirá `validation_step` para devolver tanto `'loss'` como `'acc'`.

<!--en:29615dca-->
- La función auxiliar `as_metrics` expresa el valor devuelto, ya sea un escalar o un diccionario, como un diccionario de métricas. Así, `Trainer` puede registrar de manera uniforme cualquier magnitud que tenga un nombre.

<!--en:9d0d26c2-->
En MXNet, el contenedor es `nn.Block`.

<!--en:e5df3e7f-->
En PyTorch, el contenedor es `nn.Module`.

<!--en:81762897-->
En TensorFlow, el contenedor es `tf.keras.Model`.

<!--en:1ef8561b-->
En JAX, el contenedor es `nnx.Module` de Flax.

<!--en:1646ff34-->
Por convención, cada minilote es una tupla cuyo último elemento es el tensor de etiquetas. Los elementos anteriores son las entradas del modelo. Tanto `training_step` como `validation_step` desempaquetan las entradas con `*batch[:-1]` en la llamada a `self(...)`, calculan la pérdida respecto a `batch[-1]` y *devuelven* el resultado sin imprimir, trazar ni registrar nada por su cuenta. Por diseño, los modelos son completamente independientes del entrenador. Así, cualquier bucle personalizado puede entrenar o evaluar un `Module` sin efectos secundarios ocultos.

<!--en:1973420a-->
En este capítulo, cada paso devuelve un único escalar que representa la pérdida media del minilote. A partir de la :numref:`sec_softmax_scratch`, los pasos también pueden devolver un diccionario que asocia el nombre de cada métrica con su media en el minilote. Este diccionario siempre incluye `'loss'` y puede incluir otras magnitudes, como `'acc'`. La pequeña función auxiliar `as_metrics` convierte una pérdida escalar en `{'loss': out}` para que el entrenador trate ambos casos del mismo modo.

<!--en:af9c78fb-->
### La regresión lineal como módulo

<!--en:8be254f5-->
Veamos cómo funciona `Module` en la práctica antes de usar las capas integradas del framework. Reunamos los componentes de la regresión lineal que implementamos desde cero (los parámetros $(\mathbf{w}, b)$, la pasada hacia adelante y la pérdida cuadrática) y nuestro optimizador `SGD`, también escrito desde cero, en la clase `LinearRegressionScratch(d2l.Module)`:

<!--en:cda42036-->
A continuación, añadimos los métodos `forward` y `loss`. Son idénticos a `linreg` y `squared_loss` de la :numref:`sec_linear_scratch`, salvo que leen `self.w` y `self.b` directamente de la instancia del modelo.

<!--en:a6686047-->
Ahora encapsulamos la regla de actualización de SGD con minilotes que implementamos desde cero en una clase reutilizable, `SGD(d2l.HyperParameters)`. El método `LinearRegressionScratch.configure_optimizers` devuelve una instancia de esta clase:

<!--en:d89ef5f2-->
Por último, `configure_optimizers` conecta el modelo con nuestro optimizador `SGD`:

<!--en:69e3dc6d-->
Pasamos a `SGD` los arrays subyacentes que devuelve `.data()`. Sus atributos `.grad` reciben los gradientes durante la retropropagación (en inglés, backpropagation).

<!--en:864d49c6-->
## Datos

<!--en:44c6f214-->
La clase base `DataModule` cumple para los conjuntos de datos la misma función que `Module` para los modelos. Cada subclase concreta implementa `train_dataloader()` y `val_dataloader()`. Por lo general, ambos métodos delegan en `get_dataloader(train=True/False)`:

<!--en:618e6ee5-->
Encapsulemos el generador de datos sintéticos de regresión de la :numref:`sec_synthetic-regression-data` en `SyntheticRegressionData(d2l.DataModule)`. Al inicio genera `num_train + num_val` ejemplos (por defecto, 1000 de entrenamiento y 1000 de validación). Así, al final de cada época, `Trainer` puede seguir tanto la pérdida de entrenamiento como la pérdida de validación en los ejemplos reservados para ese fin:

<!--en:0bf27647-->
### Un cargador de datos para cada época

<!--en:1be1b249-->
En `get_dataloader` necesitamos un objeto que se pueda recorrer una vez por época. Al inicio de cada época debe volver a barajar los ejemplos de la partición de entrenamiento. En cambio, debe leer los de la partición de validación en un orden determinista. El método `get_tensorloader` construye este objeto a partir de los tensores de la partición correspondiente.

<!--en:906a7b29-->
Para crear este objeto, escribimos desde cero la clase `ArrayLoader`. En ella reunimos el código de la :numref:`sec_linear_scratch` que permuta los índices y recorre la permutación rebanada por rebanada:

<!--en:3f5404da-->
`TensorDataset` alinea los tensores por su primer eje, que corresponde a los ejemplos. `DataLoader` los divide en minilotes y, si `shuffle=True`, vuelve a barajar los ejemplos automáticamente en cada pasada.

<!--en:f3d180ce-->
`from_tensor_slices` empareja los ejemplos correspondientes de los distintos tensores. `shuffle` extrae ejemplos al azar de un búfer. En el entrenamiento, el búfer tiene el tamaño de toda la partición para que todas las permutaciones sean equiprobables. En la validación, su tamaño es `1` para conservar el orden. Por último, `batch` agrupa los ejemplos en minilotes.

<!--en:8a44c864-->
`get_tensorloader` extrae de cada tensor la rebanada correspondiente a la partición solicitada y encapsula los tensores resultantes en un `ArrayLoader`.

<!--en:0c2236b3-->
`get_tensorloader` extrae de cada tensor la rebanada correspondiente a la partición solicitada y encapsula los tensores resultantes en un `ArrayLoader`. El `DataLoader` de Gluon forma los minilotes muestra a muestra. En cambio, `ArrayLoader` obtiene un lote completo con una sola rebanada vectorizada por tensor.

<!--en:2fb4a44d-->
Ahora bastan dos líneas para implementar `SyntheticRegressionData.get_dataloader`. El método selecciona la rebanada correspondiente a la partición de entrenamiento o a la de validación y delega en `get_tensorloader`:

<!--en:0e6b5e14-->
Creemos una instancia del conjunto de datos sintéticos y repitamos la prueba de dos pasadas. En la prueba anterior, el generador se agotó al terminar la primera pasada:

<!--en:6b833440-->
Esta vez, el cargador de datos proporciona los $32$ minilotes en cada pasada. El último contiene los $8$ ejemplos restantes. Al inicio de cada pasada se vuelven a barajar los ejemplos. Además, podemos consultar `len(loader)` directamente sin recorrer el conjunto de datos:

<!--en:4723154f-->
## Entrenamiento

<!--en:0148ef68-->
### El bucle de entrenamiento y el historial

<!--en:f912df6a-->
Ahora construimos `Trainer`, que conecta un `Module` con un `DataModule`. La llamada a `trainer.fit(model, data)` prepara los cargadores de datos, incorpora el modelo y su optimizador y ejecuta `max_epochs` pasadas. En cada época, `fit_epoch` recorre los minilotes de entrenamiento, actualiza los parámetros y promedia las métricas de entrenamiento. Después, el entrenador llama a `validate` para recorrer los minilotes de validación, guarda las medias de la época en `self.history` y actualiza en tiempo real la gráfica de `ProgressBoard`:

<!--en:7bbf9706-->
Para admitir la programación de la tasa de aprendizaje que veremos en la :numref:`sec_scheduler`, `prepare_optimizer` también desempaqueta la tupla opcional `(optimizer, scheduler)` cuando `configure_optimizers` la devuelve.

<!--en:ff8d32c8-->
`prepare_model` crea dos vistas del modelo que comparten los parámetros, una para el entrenamiento y otra para la evaluación. Así, capas como las de dropout y de normalización por lotes (en inglés, batch normalization) se comportan como corresponde en cada modo. `prepare_optimizer` encapsula la transformación de gradientes de Optax en `nnx.Optimizer` y almacena en caché la estructura de la transformación. Así, al repetir el ajuste se pueden reutilizar los kernels compilados con JIT.

<!--en:14782a83-->
El método `fit(model, data)` implementa el mismo bucle externo que la función `train` de la :numref:`sec_linear_scratch`. Tras ejecutar los tres métodos de preparación, recorre `max_epochs` épocas. En cada época, `fit_epoch()` recorre el cargador de entrenamiento y devuelve la media de cada métrica de entrenamiento. Si hay un cargador de validación, `validate()` evalúa el modelo con sus datos. El método `record()` registra y representa las métricas de ambas particiones.

<!--en:31b6a56c-->
El método `fit` guarda el número de la época actual en `self.epoch` y no devuelve ningún valor directamente. Cada curva queda registrada en `trainer.history`, un diccionario de listas cuyas claves combinan la partición y el nombre de la métrica (`'train_loss'`, `'val_loss'` y, más adelante, `'val_acc'`). Así, `trainer.history['val_loss'][-1]` da acceso inmediato a la pérdida de validación final. Al colocar `'loss'` en primer lugar, el panel de progreso conserva los mismos colores para las curvas correspondientes de distintos modelos.

<!--en:05d75079-->
La :numref:`fig_oo_epoch_timeline` muestra por qué los puntos de las dos curvas ocupan posiciones distintas. La pérdida de entrenamiento de la época $e$ es la media de las pérdidas de todos los pasos por minilotes de esa época. Como en cada paso los parámetros tienen valores distintos, `fit` sitúa la media en el punto medio de la época, en $e + \frac{1}{2}$. La pérdida de validación se calcula una sola vez con los parámetros del final de la época y se representa en $e + 1$.

<!--en:632290d1-->
![Una época en el panel de progreso. Las pérdidas de los minilotes individuales (en gris) disminuyen a medida que mejoran los parámetros. Su media es la pérdida de entrenamiento, que se representa en $e + \frac{1}{2}$. La pérdida de validación se calcula con los parámetros del final de la época y se representa en $e + 1$.](../img/mdl-linreg-epoch-timeline.svg)

<!--en:2c64989a-->
### Medias por época

<!--en:28577fae-->
El último minilote de una época suele tener menos ejemplos de los que indica `batch_size` (por ejemplo, $1{,}000 = 31 \times 32 + 8$). Por eso, una media sin ponderar de las pérdidas medias de los lotes daría a los 8 ejemplos del último lote, en conjunto, el mismo peso que a los 32 de cualquiera de los lotes anteriores. Para cada métrica, la clase auxiliar `Averager` multiplica la media de cada lote por su tamaño `n` y acumula los productos. Así, `avg.mean()` siempre devuelve la media exacta sobre todos los ejemplos de la partición:

<!--en:b55ca022-->
### Pasadas de entrenamiento y validación

<!--en:58703ff3-->
A continuación, `validate` y `fit_epoch` ejecutan los bucles de validación y entrenamiento por lotes en los cuatro frameworks. Con `gradient_clip_val` se puede activar el recorte de gradientes (en inglés, gradient clipping), que usaremos con las redes recurrentes en el :numref:`chap_rnn`:

<!--en:b1645821-->
El código del entrenador es un poco más largo de lo que exige la regresión lineal por sí sola porque usaremos este mismo entrenador con todos los modelos del resto del libro. Sin embargo, el algoritmo sigue el mismo ciclo de cuatro pasos del SGD que muestra la :numref:`fig_linreg_sgd_cycle` (pasada hacia adelante, cálculo de la pérdida, pasada hacia atrás y actualización de parámetros). El entrenador incluye algunos puntos de extensión que usaremos en capítulos posteriores y que aquí permanecen inactivos.

<!--en:d6deb0fb-->
Los dos bloques `if` son puntos de extensión para el recorte de gradientes y los programadores de la tasa de aprendizaje. Al llamar a `.detach()` antes de pasar las métricas a `Averager`, evitamos que la suma acumulada de las pérdidas mantenga en memoria el grafo computacional de cada minilote. Cuando introduzcamos capas como las de dropout y de normalización por lotes, `model.train()` y `model.eval()` las pondrán en modo de entrenamiento y de evaluación, respectivamente.

<!--en:d3592d43-->
En `self.optim.step(1)` pasamos un tamaño del lote de `1` porque la pérdida ya es la media del minilote. Al llamar a `wait_to_read()` sobre la pérdida del lote anterior, Python se adelanta como máximo un minilote a la implementación asíncrona de MXNet. Así se limita el uso de memoria.

<!--en:afdeaf52-->
La ejecución inmediata de las operaciones de TensorFlow, una por una desde Python, tiene un costo elevado. Por eso, esta redefinición de `prepare_model` ejecuta una pasada hacia adelante de inicialización para que Keras cree todas las variables de las capas. Luego decora `train_step` y `val_step` con `tf.function` para compilarlos en grafos fusionados de ejecución rápida.

<!--en:28744b54-->
Al decorar `_trainer_train_step` y `_trainer_validation_step` con `@nnx.jit`, XLA compila las operaciones de cada paso en un único cálculo fusionado. En el paso de entrenamiento, este cálculo abarca la pasada hacia adelante, la pérdida, el gradiente y la actualización del optimizador. Con `has_aux=True`, `nnx.grad` deriva `out['loss']` y devuelve el diccionario completo de métricas junto con los gradientes.

<!--en:7a93eb4e-->
### El panel de progreso

<!--en:66310bc6-->
Por último, `ProgressBoard` actualiza las curvas de aprendizaje en tiempo real, época por época, mientras se ejecuta el cuaderno de Jupyter. Podemos desactivar la visualización con `trainer.board.display = False` cuando ejecutemos barridos de hiperparámetros sin salida gráfica:

<!--en:765b63c7-->
## Nuevo entrenamiento del modelo de regresión lineal

<!--en:cc6c6283-->
Probemos de extremo a extremo las clases `Module`, `DataModule` y `Trainer` que acabamos de combinar. Para ello, entrenemos `LinearRegressionScratch` con los datos de `SyntheticRegressionData` durante 10 épocas y comprobemos los parámetros recuperados:

<!--en:577e31cd-->
La pérdida de validación sigue exactamente la misma trayectoria que en la :numref:`sec_linear_scratch`. En cada época se reduce en un factor de aproximadamente $7\times$ hasta alcanzar la pérdida mínima debida al ruido, cercana a $5 \times 10^{-5}$. La curva de entrenamiento se superpone a la de validación. Con solo $3$ parámetros y $1{,}000$ ejemplos, el modelo apenas memoriza el ruido de las etiquetas. Comprobemos numéricamente la pérdida de validación final y los errores en los parámetros recuperados:

<!--en:592cd636-->
Tanto la pérdida de entrenamiento como la de validación descienden de forma gradual hasta la pérdida mínima debida al ruido, de $0.00005$. Los parámetros recuperados difieren de $(\mathbf{w}^*, b^*)$ en alrededor de una milésima como máximo. Esto confirma que el sistema de entrenamiento orientado a objetos reproduce los resultados del bucle independiente que escribimos desde cero y nos ahorra código repetitivo en los capítulos siguientes. En la :numref:`sec_linear_concise` sustituimos los tensores, la pérdida cuadrática y la clase `SGD` que implementamos a mano por las capas, las funciones de pérdida y los optimizadores integrados de cada framework.

<!--en:30ac03ff-->
## Resumen

<!--en:9fc407f6-->
Para que en los capítulos siguientes podamos centrarnos en el modelado sin repetir el código de entrenamiento, la biblioteca `d2l` separa los modelos (`Module`), los conjuntos de datos (`DataModule`) y los bucles de optimización (`Trainer`). Para ello cuenta con `@add_to_class`, `HyperParameters`, `Averager` y `ProgressBoard`. Los cargadores de datos que devuelve `DataModule` permiten iniciar una nueva pasada en cada época. En cada pasada, el cargador de entrenamiento vuelve a barajar los ejemplos. Al calcular las medias por época, `Averager` pondera cada métrica de un minilote por el número de ejemplos que contiene. Así, un último lote incompleto nunca distorsiona las medias. La interfaz de `Module` especifica qué devuelven `training_step`, `validation_step` y `configure_optimizers`. Tanto los modelos construidos directamente con tensores (como `LinearRegressionScratch`) como los construidos con capas del framework se entrenan y validan con la misma llamada a `trainer.fit(model, data)`.

<!--en:2294243a-->
## Ejercicios

<!--en:6a4b1d05-->
1. **Lectura de las curvas de entrenamiento.** El entrenador representa la pérdida media de entrenamiento de cada época en el punto medio de la época y la pérdida de validación al final.
    1. Al principio del entrenamiento, la curva de entrenamiento suele quedar por encima de la curva de validación, aunque ambos conjuntos de ejemplos proceden de la misma distribución. Explique por qué a partir de la forma en que se calculan las dos medias.
    1. Suponga que `fit` calcula la pérdida de entrenamiento del mismo modo que la de validación, con los parámetros que tiene el modelo al final de cada época. ¿Qué costo tendría este cálculo por época? ¿Qué mediría entonces la diferencia entre las dos curvas?

<!--en:624bce41-->
1. [code] **Parada temprana.** Si se fija de antemano el número de épocas, el entrenamiento puede terminar demasiado pronto o demasiado tarde. Escriba una subclase de `d2l.Trainer` cuyo método `fit` detenga el entrenamiento cuando hayan transcurrido `patience` épocas consecutivas sin que disminuya la pérdida de validación. El método debe tomar esa decisión solo a partir de `self.history`. Explique por qué no hace falta modificar ninguna clase de modelo ni de conjunto de datos. Pruebe el entrenador con los datos sintéticos de regresión y un valor alto de `max_epochs`.

<!--en:2d23c93c-->
1. [code] **Ley de Planck.** ● Las mismas clases `Module` y `Trainer` sirven para ajustar cualquier modelo cuya pérdida sea diferenciable, sea lineal o no el modelo. Use la [ley de Planck](https://en.wikipedia.org/wiki/Planck%27s_law) para determinar la temperatura de un cuerpo negro a partir de mediciones de su radiancia espectral a varias longitudes de onda. La radiancia espectral es

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    donde $\lambda$ es la longitud de onda, $T$ es la temperatura, $c$ es la velocidad de la luz, $h$ es la constante de Planck y $k$ es la constante de Boltzmann. Genere mediciones para un valor conocido de $T$. A continuación, escriba una subclase de `d2l.Module` cuyo método `forward` calcule $B(\lambda, T)$ con $T$ como único parámetro y ajuste el modelo con `d2l.Trainer`. Antes del ajuste, elija unidades en las que $B$ y $T$ sean del orden de la unidad.

<!--en:5d2b6e53-->
1. **Un último minilote incompleto.** Con 1000 ejemplos por partición y `batch_size=32`, cada cargador termina cada pasada con un minilote incompleto de 8 ejemplos. `ArrayLoader` lo descarta si se le pasa `drop_last=True`. El cargador de entrenamiento vuelve a barajar los ejemplos en cada época, mientras que el de validación los lee en un orden fijo. Para cada cargador, indique qué ejemplos quedan fuera a lo largo de muchas épocas al descartar el último minilote incompleto. Decida en cuál de los dos cargadores es aceptable descartarlo.

<!--en:33781f8f-->
1. **Un último minilote incompleto.** Con 1000 ejemplos por partición y `batch_size=32`, cada cargador termina cada pasada con un minilote incompleto de 8 ejemplos. `DataLoader` lo descarta si se le pasa `drop_last=True`. El cargador de entrenamiento vuelve a barajar los ejemplos en cada época, mientras que el de validación los lee en un orden fijo. Para cada cargador, indique qué ejemplos quedan fuera a lo largo de muchas épocas al descartar el último minilote incompleto. Decida en cuál de los dos cargadores es aceptable descartarlo.

<!--en:cce5d52f-->
1. **Un último minilote incompleto.** Con 1000 ejemplos por partición y `batch_size=32`, cada cargador termina cada pasada con un minilote incompleto de 8 ejemplos. `Dataset.batch` lo descarta si se le pasa `drop_remainder=True`. El cargador de entrenamiento vuelve a barajar los ejemplos en cada época, mientras que el de validación los lee en un orden fijo. Para cada cargador, indique qué ejemplos quedan fuera a lo largo de muchas épocas al descartar el último minilote incompleto. Decida en cuál de los dos cargadores es aceptable descartarlo.

<!--en:4b4306cb-->
1. **Un último minilote incompleto.** Con 1000 ejemplos por partición y `batch_size=32`, cada cargador termina cada pasada con un minilote incompleto de 8 ejemplos. `ArrayLoader` lo descarta si se le pasa `drop_last=True`.
    1. El cargador de entrenamiento vuelve a barajar los ejemplos en cada época, mientras que el de validación los lee en un orden fijo. Para cada cargador, indique qué ejemplos quedan fuera a lo largo de muchas épocas al descartar el último minilote incompleto. Decida en cuál de los dos cargadores es aceptable descartarlo.
    1. Cada paso se compila una vez por cada nueva forma de la entrada. Cuente cuántas compilaciones de los pasos de entrenamiento y validación se producen a lo largo de diez épocas al conservar el minilote incompleto. Compare su costo con el de descartar 8 ejemplos en cada época.

<!--en:3a961683-->
1. [code] **Generación sobre la marcha.** Escriba una subclase de `DataModule` que no almacene ni $\mathbf{X}$ ni $\mathbf{y}$. Cada vez que se solicite un minilote, el cargador de entrenamiento debe extraer nuevos ejemplos del proceso generador de datos para formarlo.
    1. Un flujo de minilotes nuevos no tiene un final natural, pero `Trainer` solo da por terminada una época cuando concluye una pasada por el cargador de entrenamiento. Decida cuántos minilotes debe producir cada época. Haga que cada pasada termine al alcanzar ese número y que `len` lo devuelva.
    1. Decida si el cargador de validación también debe extraer ejemplos nuevos en cada pasada e implemente la opción elegida. Justifique su decisión según el uso que se da a la pérdida de validación.

<!--en:5dc98cd0-->
[Discusiones](https://d2l.discourse.group/t/6645)

<!--en:739cd97c-->
[Discusiones](https://d2l.discourse.group/t/6646)

<!--en:44c2b62f-->
[Discusiones](https://d2l.discourse.group/t/6647)

<!--en:08edde1e-->
[Discusiones](https://d2l.discourse.group/t/17974)

<!--en:e5b5c54b-->
Diseño orientado a objetos para el aprendizaje profundo<br>
**Module · DataModule · Trainer · cargadores de datos reutilizables · medias por época ponderadas por el tamaño de cada lote**

<!--en:24b7cb33-->
::: {.slide title="¿Por qué desacoplar los modelos, los conjuntos de datos y los bucles de entrenamiento?"}

<!--en:2159915a-->
[Razones para esta arquitectura de software]{.kicker}

<!--en:d6119c66-->
- **Separación de responsabilidades:** Al distribuir cada experimento entre `DataModule`, `Module` y `Trainer`, se sustituyen $N \times M$ bucles duplicados por un único sistema de entrenamiento reutilizable.

<!--en:95f8802d-->
::: {.slide title="Las tres abstracciones principales del sistema de entrenamiento de d2l"}

<!--en:3031be70-->
[Responsabilidades e interfaces de las clases]{.kicker}

<!--en:0015a5f9-->
- **`DataModule` (datos):** Gestiona los arrays o archivos de datos sin procesar y los índices de cada partición. Ofrece los métodos `train_dataloader()` y `val_dataloader()`.

<!--en:e7624856-->
- **`Module` (modelos):** Contiene los parámetros entrenables y las capas. Define `forward(X)`, `loss(y_hat, y)`, `training_step(batch)` y `configure_optimizers()`.

<!--en:bef8dc3f-->
- **`Trainer` (bucle de entrenamiento):** Conecta cualquier `Module` con cualquier `DataModule` mediante `fit(model, data)`. Ejecuta `fit_epoch()` y `validate()` y actualiza `ProgressBoard`.

<!--en:382a5a0c-->
::: {.slide title="Utilidades para cuadernos de Jupyter: add_to_class y HyperParameters"}

<!--en:bc5c4d5b-->
[Código claro con explicaciones intercaladas]{.kicker}

<!--en:102beca0-->
- **Adición gradual de métodos y asignación automática:** `@add_to_class(Class)` añade a la clase métodos definidos en distintas celdas del cuaderno de Jupyter. La llamada a `self.save_hyperparameters()` guarda automáticamente los argumentos de `__init__` como atributos de `self`.

<!--en:6c275772-->
::: {.slide title="El contrato de la clase base Module"}

<!--en:b212bab0-->
[Abstracción del modelo]{.kicker}

<!--en:d7992e53-->
- **Pasada hacia adelante y pérdida (`forward`, `loss`):** Por defecto, `forward(X)` delega el cálculo en `self.net(X)`. El método `loss(y_hat, y)` calcula el valor escalar de la función objetivo para cada minilote.

<!--en:33b56be3-->
- **Puntos de extensión de cada paso (`training_step`, `validation_step`):** Desempaquetan las entradas con `*batch[:-1]`, toman las etiquetas de `batch[-1]` y devuelven una pérdida escalar o un diccionario de métricas. En ambos casos, `as_metrics` da al resultado un formato común.

<!--en:e5f12b1c-->
- **Sin acoplamiento con el entrenador:** Los modelos nunca imprimen resultados, trazan gráficas ni modifican directamente el estado del entrenador.

<!--en:100fd718-->
::: {.slide title="Encapsulación en un módulo de la regresión lineal implementada desde cero"}

<!--en:7bdb6108-->
[LinearRegressionScratch]{.kicker}

<!--en:24303e99-->
- **Registro de parámetros:** Al registrar los tensores originales como parámetros del módulo, el framework puede identificarlos para calcular sus gradientes y transferirlos entre dispositivos.

<!--en:68c31b57-->
::: {.slide title="Un optimizador que encapsula la actualización de SGD implementada desde cero"}

<!--en:5f6c4845-->
[Interfaz del optimizador]{.kicker}

<!--en:7e42a01e-->
::: {.slide title="DataModule y cargadores de datos reutilizables durante varias épocas"}

<!--en:02d2af58-->
[Abstracción del pipeline de datos]{.kicker}

<!--en:e65b50a9-->
- **Ventajas de un cargador de datos reutilizable frente a un generador simple:** Un generador de Python con `yield` se agota al terminar la época 1. En cada época, el cargador de datos de entrenamiento que devuelve `get_tensorloader` vuelve a barajar los ejemplos y crea un nuevo iterador para recorrerlos. La consulta `len(loader)` tarda $O(1)$.

<!--en:faca8514-->
::: {.slide title="Comprobación con datos sintéticos del barajado en cada época"}

<!--en:d02844cd-->
[Comportamiento del cargador de datos]{.kicker}

<!--en:a3a581aa-->
La llamada a `data.train_dataloader()` devuelve un cargador de datos reutilizable que proporciona $32$ minilotes en cada pasada. El último contiene los $8$ ejemplos restantes. Al inicio de cada época se vuelven a barajar los ejemplos:

<!--en:bcb854fa-->
::: {.slide title="Error al promediar: dar el mismo peso a todos los lotes distorsiona la media de la época"}

<!--en:c009d88e-->
[Medias por época ponderadas por el tamaño de cada lote]{.kicker}

<!--en:fdb261a1-->
- **Ponderación exacta de los ejemplos:** Como $1{,}000 = 31 \times 32 + 8$, en la media sin ponderar cada uno de los últimos 8 ejemplos pesa $4\times$ lo que pesa un ejemplo de un lote completo. `Averager` pondera cada lote por su tamaño $n_b$.

<!--en:edffc034-->
::: {.slide title="El bucle externo de Trainer y el historial por época"}

<!--en:1de2fa9e-->
[Control del ciclo de entrenamiento]{.kicker}

<!--en:b7167d82-->
::: {.slide title="Posición de los puntos de entrenamiento y validación"}

<!--en:1de2fa9e-2-->
[Control del ciclo de entrenamiento]{.kicker}

<!--en:302be3c1-->
- **Coordenadas a mitad y al final de la época:** `fit_epoch()` promedia las pérdidas de entrenamiento de todas las actualizaciones. La media se representa en $x = \text{epoch} + 0.5$. Con `validate()` se evalúa el modelo con los pesos finales de la época y la pérdida se representa en $x = \text{epoch} + 1.0$.

<!--en:2f1fd1ab-->
::: {.slide title="Los cuatro pasos básicos de fit_epoch y validate" only="pytorch"}

<!--en:8a0d2cde-->
[Ejecución por minilote]{.kicker}

<!--en:6af99427-->
- **Desvinculación del grafo:** Con `.detach()` se registran las métricas de cada lote sin conservar referencias a su grafo de diferenciación automática.

<!--en:3d542247-->
::: {.slide title="Los cuatro pasos básicos de fit_epoch y validate" only="tensorflow"}

<!--en:8a0d2cde-2-->
[Ejecución por minilote]{.kicker}

<!--en:cb8e9d7a-->
- **Paso compilado:** `train_step` registra la pasada hacia adelante con `tf.GradientTape`, calcula los gradientes y los aplica. `prepare_model` envuelve el paso con `tf.function` para que se ejecute como un único grafo compilado.

<!--en:631dc0d5-->
- **Bucle externo mínimo:** `fit_epoch` solo pasa los minilotes al paso compilado y añade cada métrica devuelta a `Averager`, que la pondera por el tamaño del minilote.

<!--en:5df5e3b0-->
::: {.slide title="Los cuatro pasos básicos de fit_epoch y validate" only="jax"}

<!--en:8a0d2cde-3-->
[Ejecución por minilote]{.kicker}

<!--en:84f6b25e-->
- **Paso compilado:** `_trainer_train_step` calcula la pérdida y los gradientes con `nnx.grad(..., has_aux=True)` y actualiza el optimizador. Todo forma parte de un único cálculo de XLA compilado con `@nnx.jit`.

<!--en:631dc0d5-2-->
- **Bucle externo mínimo:** `fit_epoch` solo pasa los minilotes al paso compilado y añade cada métrica devuelta a `Averager`, que la pondera por el tamaño del minilote.

<!--en:a9f2a183-->
::: {.slide title="Los cuatro pasos básicos de fit_epoch y validate" only="mxnet"}

<!--en:8a0d2cde-4-->
[Ejecución por minilote]{.kicker}

<!--en:38b18b6b-->
- **Cuatro pasos por minilote:** `fit_epoch` registra la pasada hacia adelante y la pérdida con `autograd.record()`, llama a `backward()` y actualiza los parámetros con `self.optim.step(1)` (la pérdida ya es la media del minilote).

<!--en:af558fee-->
- **Asincronía acotada:** Al esperar a que esté disponible la pérdida del lote anterior (`wait_to_read()`), Python se adelanta como máximo un minilote a la implementación asíncrona de MXNet.

<!--en:fcf6b2de-->
::: {.slide title="Interfaz de ProgressBoard para trazar curvas en tiempo real"}

<!--en:6db02ea3-->
[Visualización del progreso del entrenamiento]{.kicker}

<!--en:32e1a467-->
`ProgressBoard` actualiza en tiempo real las curvas de entrenamiento y validación en la misma gráfica:

<!--en:93e741a1-->
::: {.slide title="ProgressBoard: coordenadas de la gráfica y modo sin interfaz gráfica"}

<!--en:6db02ea3-2-->
[Visualización del progreso del entrenamiento]{.kicker}

<!--en:08aecc6d-->
- **Entrenamiento a mitad de la época y validación al final:** Al trazar `'train_loss'` en $x = \text{epoch} + 0.5$ y `'val_loss'` en $x = \text{epoch} + 1.0$, cada punto de las curvas queda en el instante medio en que se evaluaron los parámetros correspondientes.

<!--en:7ed3a992-->
- **Modo sin interfaz gráfica para barridos de hiperparámetros:** Con `trainer.board.display = False` se desactiva el trazado de figuras y se siguen guardando las métricas en `trainer.history` durante los barridos.

<!--en:fa6aa5b5-->
::: {.slide title="Comprobación de extremo a extremo del entrenamiento de LinearRegressionScratch"}

<!--en:967cbd68-->
[Reproducción del benchmark de la implementación desde cero]{.kicker}

<!--en:d9af4fa1-->
Con `Trainer(max_epochs=10)` y `LinearRegressionScratch(2, lr=0.03)` se reproduce la misma convergencia: la pérdida disminuye por un factor de $7\times$ por época y se recuperan los parámetros con un error de aproximadamente $10^{-3}$ o menos:

<!--en:800146c7-->
- **Curvas de entrenamiento y validación superpuestas:** Con solo $3$ parámetros y $1{,}000$ ejemplos, el modelo no puede memorizar todos los ejemplos. La pérdida de validación sigue a la de entrenamiento hasta $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:02706483-->
- **Todo listo para la implementación concisa:** En la sección siguiente se usan las capas, las funciones de pérdida y los optimizadores integrados del framework sin modificar `SyntheticRegressionData` ni `Trainer`.

<!--en:e68e959b-->
::: {.slide title="Repaso de conceptos: cálculos de Averager, posición de los puntos en el tiempo y diseño"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:3ae10682-->
Tres preguntas para comprobar lo aprendido sobre el sistema de entrenamiento orientado a objetos:

<!--en:9e3959c9-->
1. **Cálculo de `Averager` ponderado por el tamaño de cada lote:** Los $1{,}000$ ejemplos de validación se agrupan en minilotes de $32$ ($31$ lotes de $32$ y $1$ lote de $8$). Supóngase que cada uno de los $31$ lotes completos tiene una pérdida media de $0.010$ y que el último lote, de $8$ ejemplos, tiene una pérdida media de $0.050$. ¿Qué media devuelve `Averager` para la época? ¿Qué valor se obtendría con la media no ponderada de las $32$ medias de los lotes?

<!--en:fba5f9f5-->
2. **Por qué la pérdida de entrenamiento supera al principio a la de validación:** En la época 1, ¿por qué la pérdida de entrenamiento que muestra la gráfica suele ser *mayor* que la de validación, incluso cuando ambas particiones proceden de la misma distribución?

<!--en:47c1a7fb-->
3. **Puntos de extensión:** ¿Qué clase y qué método se modifican en cada caso para (a) devolver la exactitud de clasificación junto con la pérdida, (b) cambiar de SGD a Adam o (c) añadir la parada temprana cuando la pérdida de validación se estanca?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e6257a93-->
1. `Averager` devuelve $(992 \times 0.010 + 8 \times 0.050) / 1000 = 0.01032$. La media sin ponderar de las medias de los lotes da $(31 \times 0.010 + 1 \times 0.050) / 32 = 0.01125$. El resultado es aproximadamente un $9\%$ mayor porque a los $8$ ejemplos ruidosos se les asigna aproximadamente $4\times$ el peso que les corresponde.

<!--en:f59e697a-->
2. `fit_epoch()` promedia la pérdida de entrenamiento a lo largo de la época. En el paso 1, la pérdida inicial es alta. La media se representa en $x = 0.5$. En cambio, `validate()` evalúa el modelo *después* de que los $32$ pasos de gradiente de la época hayan reducido la pérdida. La pérdida de validación se representa en $x = 1.0$.

<!--en:4b7f4aae-->
3. (a) Redefinir `Module.validation_step` para que devuelva `{'loss': ..., 'acc': ...}`. (b) Modificar `Module.configure_optimizers`. (c) Redefinir `Trainer.fit` una sola vez en una subclase del entrenador para consultar `self.history['val_loss']`. No hace falta modificar ninguna clase de modelo ni de conjunto de datos.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:81abff0c-->
| Clase o utilidad | Responsabilidad principal | Problema que evita | Contrato con el resto del libro |

<!--en:40fdfbb0-->
| **`@add_to_class` y `HyperParameters`** | Adición gradual de métodos y asignación automática de argumentos a `self.<arg>` | Evita las celdas monolíticas de 60 líneas y el código repetitivo en los constructores | `Module`, `DataModule` y `Trainer` heredan la gestión de hiperparámetros y admiten la adición de métodos con el decorador |

<!--en:259780c9-->
| **`d2l.Module`** | Reúne los parámetros, `forward`, `loss`, `training_step` y la configuración del optimizador | Los pasos solo devuelven resultados y `as_metrics` les da un formato común, de modo que el modelo es independiente del registro de métricas | Clase base de todas las redes neuronales del libro |

<!--en:6c57f313-->
| **`d2l.DataModule`** | Encapsula las particiones y devuelve cargadores de datos reutilizables durante varias épocas | Evita que se reutilice sin advertirlo un generador agotado tras la época 1 | Clase base para conjuntos de datos sintéticos, tabulares, de visión y de secuencias |

<!--en:1ab03b7c-->
| **`d2l.Averager`** | Acumula en el dispositivo el numerador de la media ponderada $\sum_b n_b \bar{L}_b / \sum_b n_b$ y lleva la cuenta de los ejemplos | Evita que un último minilote incompleto ($n_B < |\mathcal{B}|$) distorsione la media de la época | Se usa en `fit_epoch` y `validate` en todas las tareas |

<!--en:e5735b51-->
| **`d2l.Trainer`** | Ejecuta los bucles de cada época, registra las métricas en `history` y actualiza `ProgressBoard` | Evita que las métricas registradas retengan el grafo de gradientes de cada lote | Ajusta cualquier `Module` a los datos de cualquier `DataModule` mediante `trainer.fit(model, data)` |
