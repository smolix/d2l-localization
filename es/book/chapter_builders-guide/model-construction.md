<!--en:986eb32f-->
# Módulos y construcción de modelos

<!--en:7d9b893f-->
El perceptrón multicapa (en inglés, multilayer perceptron, MLP) de la :numref:`sec_mlp-implementation` tenía solo cuatro arrays de parámetros, tan pocos que podíamos gestionarlos a mano. Las arquitecturas que se usan en la práctica son mucho más complejas. Una red residual moderna para visión artificial apila decenas o cientos de capas. Un modelo de lenguaje como Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` tiene 8000 millones de parámetros repartidos en 32 bloques Transformer idénticos y distribuye sus pesos en 291 arrays distintos. Cada uno de esos arrays debe llegar al optimizador, guardarse en los checkpoints y transferirse a la GPU. Peor aún, si omitimos un array, no se produce ningún error de sintaxis y sus parámetros quedan sin entrenar o sin guardar, sin aviso alguno.

<!--en:bf206375-->
Los frameworks de aprendizaje profundo resuelven este problema de gestión con una sola abstracción recursiva, el *módulo*. Un módulo puede representar una capa, un grupo de capas o un modelo completo. Tiene sus propios parámetros y módulos hijos, y define un cálculo hacia adelante que transforma las entradas en salidas. Como los módulos se anidan unos dentro de otros, toda arquitectura forma un árbol de módulos (:numref:`fig_blocks`). Al recorrer este árbol, cada framework encuentra todos los parámetros, siempre que cada hijo esté correctamente *registrado* en su módulo padre.

<!--en:7d26260e-->
Esta sección es práctica. Si ya ha construido módulos personalizados, puede repasar brevemente los fundamentos. Deténgase, sin embargo, en cómo funciona el registro y qué ocurre si se omite un módulo. Es fácil cometer ese error sin advertirlo. Veremos cómo programar cálculos hacia adelante personalizados, como los de las conexiones residuales, y cómo la inicialización diferida (en inglés, lazy initialization) determina las formas al recibir los datos. También agruparemos los hiperparámetros de la arquitectura en un objeto de configuración compacto. En secciones posteriores usaremos el mismo recorrido del árbol para contar parámetros (:numref:`sec_parameters`), inicializar pesos (:numref:`sec_init_param`), guardar checkpoints (:numref:`sec_read_write`) y colocar modelos en las GPU (:numref:`sec_use_gpu`).

<!--en:3e7fa56c-->
![Árbol de módulos del MLP residual que se construye al final de esta sección. Cada arista lleva el nombre con el que el módulo padre registró al hijo. La ruta desde la raíz hasta un parámetro determina su nombre, en este caso `1.body.0.weight`. Los bloques del 2 al 4 repiten el bloque 1.](../img/bg-module-names.svg)

<!--en:cda27237-->
## El módulo como abstracción

<!--en:672f0b89-->
### Contenedores secuenciales y registro

<!--en:66d0b2e9-->
Todos los modelos que escribimos desde la :numref:`sec_oo-design` son módulos, porque `d2l.Module` hereda de la clase base de módulos de cada framework. La forma más rápida de montar un pipeline de capas es usar un *contenedor secuencial*, que encadena sus módulos hijos. A continuación construimos un MLP con una capa oculta de 256 unidades ReLU y 10 salidas, igual que en la :numref:`sec_mlp-implementation`. Le pasamos un minilote (en inglés, minibatch) de dos ejemplos con 20 características cada uno.

<!--en:47fb3413-->
En Gluon, la clase base es `nn.Block`. El contenedor `nn.Sequential` añade capas mediante `add`, y `initialize()` prepara los parámetros antes de la primera llamada (:numref:`sec_lazy_init`).

<!--en:ebd9ce5d-->
En PyTorch, la clase base es `nn.Module` y el contenedor `nn.Sequential` encadena las capas que recibe como argumentos.

<!--en:9a79a46c-->
En Keras, la clase base es `tf.keras.layers.Layer` (los métodos de entrenamiento se encuentran en `tf.keras.Model`) y el contenedor `tf.keras.Sequential` encadena las capas de una lista.

<!--en:4b13f34e-->
En Flax NNX, la clase base es `nnx.Module` y el contenedor `nnx.Sequential` encadena las capas que recibe como argumentos. Al construirse, las capas reservan memoria para sus parámetros con `rngs`.

<!--en:52e05fa0-->
El contenedor guarda sus módulos hijos en un *registro* ordenado que asocia cada nombre con un módulo hijo. Durante la pasada hacia adelante (en inglés, forward pass), recorre esa tabla en el orden de inserción.

<!--en:a044a938-->
Al imprimir el bloque, aparecen sus módulos hijos con sus índices como claves (`0`, `1`).

<!--en:57c6bea6-->
`named_children` genera pares `(name, module)` con los nombres `'0'`, `'1'` y `'2'`.

<!--en:7b983492-->
Keras guarda los módulos hijos en `net.layers` con nombres que genera automáticamente.

<!--en:9cca1e43-->
`nnx.state(net, nnx.Param)` enumera todos los parámetros e identifica cada uno por su ruta a través de `layers`.

<!--en:f5a977e9-->
Todo recorrido del árbol de módulos del modelo comienza en este registro. Para reunir los parámetros que necesita el optimizador, serializar los pesos en disco o transferir los tensores a una GPU, se recorren recursivamente los módulos hijos registrados hasta llegar a cada parámetro en las hojas del árbol. Para estas operaciones, es como si una capa sin registrar no existiera.

<!--en:ada682c2-->
### Subclases de la clase de módulos

<!--en:89e15731-->
Un contenedor secuencial facilita la construcción de cadenas lineales, pero muchas arquitecturas tienen ramas que se bifurcan o se unen, o reutilizan componentes. Cuando la arquitectura va más allá de una cadena lineal, definimos una subclase de la clase base de módulos del framework. En ella implementamos dos métodos: un constructor que crea los módulos hijos y un método de pasada hacia adelante que especifica cómo fluyen los datos a través de ellos.

<!--en:46046445-->
En Gluon, el método de pasada hacia adelante es `forward`.

<!--en:967a99bc-->
En PyTorch, el método de pasada hacia adelante es `forward`.

<!--en:f2c88f80-->
En Keras, el método de pasada hacia adelante es `call`.

<!--en:6c62ddea-->
En Flax NNX, el método de pasada hacia adelante es `__call__`.

<!--en:0feda807-->
Veamos de nuevo el mismo MLP:

<!--en:1edf8555-->
Creamos una instancia de `MLP` y llamamos a `net(X)`. Así se ejecuta el método de pasada hacia adelante que definimos. El método transforma el lote (en inglés, batch) de entrada `X`, de forma $2 \times 20$, en un tensor de salida de forma `(2, 10)`:

<!--en:c1205484-->
En MXNet, `net.initialize()` crea primero los parámetros.

<!--en:e0cdcdc2-->
En JAX, el constructor recibe explícitamente una instancia de `nnx.Rngs`.

<!--en:ca0193bc-->
Dos mecanismos se encargan de este trabajo. En primer lugar, una asignación como `self.hidden = ...` hace más que guardar un atributo de Python. La clase base de módulos intercepta la asignación mediante `__setattr__`, detecta que el valor es un módulo y lo registra con el nombre del atributo (`hidden` y `out` en este ejemplo). Ese registro automático basta para que los parámetros de ambas capas lleguen al optimizador. En segundo lugar, nunca necesitamos escribir un método de pasada hacia atrás. La diferenciación automática (:numref:`sec_autograd`) calcula los gradientes directamente a partir de las operaciones de la pasada hacia adelante.

<!--en:1f2852f2-->
Llame siempre al módulo con `net(X)`.

<!--en:f865e868-->
Al llamar directamente a `forward`, se omiten los puntos de extensión que ejecuta `__call__` (:numref:`sec_repro`).

<!--en:4e77c132-->
Al llamar directamente a `call`, se omite `__call__`, que crea las variables diferidas en la primera llamada (:numref:`sec_lazy_init`).

<!--en:0f3eecde-->
## Contenedores de módulos

<!--en:4bc16e58-->
### Implementación de un contenedor

<!--en:262ec370-->
Un contenedor secuencial solo tiene dos tareas. Registra cada módulo hijo al añadirlo y hace pasar la entrada por los hijos en orden. Al implementar una versión mínima, vemos exactamente cómo funciona el registro y dónde puede fallar.

<!--en:de02ee59-->
`register_child` añade un bloque al registro. Como el registro almacena referencias débiles, `self._layers` mantiene vivos los bloques.

<!--en:582c835a-->
`add_module` registra cada hijo con su índice expresado como cadena de texto, y `children()` recorre el registro en orden de inserción.

<!--en:e82d118f-->
En Keras, `__setattr__` examina automáticamente el contenido de las listas, tuplas y diccionarios de Python. Así registra cada capa que contiene `self.modules`.

<!--en:f4c97958-->
`nnx.List` envuelve una secuencia de módulos en un contenedor que forma parte del grafo con el nombre `modules`.

<!--en:09aff31d-->
El contenedor `MySequential` que acabamos de implementar se comporta igual que el contenedor integrado:

<!--en:daa9bfc9-->
### Capas en una lista común

<!--en:324701e9-->
¿Qué ocurre si guardamos las capas en una `list` común de Python, como haría de forma natural quien desconozca el registro de módulos? La pasada hacia adelante aún puede recorrer la lista, pero una `list` común no es un módulo. ¿Detecta el framework las capas que contiene?

<!--en:47823bc2-->
El siguiente bloque guarda sus capas en una lista común. Cuando `net.initialize()` recorre el registro, no encuentra esas capas. Por eso tenemos que inicializar cada capa a mano para poder ejecutar la pasada hacia adelante:

<!--en:472bc7a3-->
En Keras, lo habitual es guardar una pila de capas en una lista común porque, al examinar los atributos, Keras también inspecciona el contenido de las listas:

<!--en:6b853614-->
La pasada hacia adelante se completa, pero `collect_params()` devuelve un diccionario vacío. Si el diccionario de parámetros está completamente vacío, `Trainer` falla de inmediato. En este ejemplo, el modelo está *parcialmente* registrado porque las capas externas son atributos y las internas están en una lista común. En ese caso, el fallo pasa inadvertido durante el entrenamiento. Damos un paso de descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) con ese modelo y comprobamos qué pesos cambian:

<!--en:07dcffb0-->
La pasada hacia adelante se completa, pero `net.parameters()` no devuelve ningún parámetro porque `__setattr__` trata una `list` común de Python como un atributo ordinario y no la reconoce como contenedor de módulos. Si el modelo no tiene ningún parámetro registrado, `torch.optim.SGD` lo rechaza. El caso de un modelo *parcialmente* registrado es más problemático. Aquí las capas externas son atributos y las internas están en una lista común. Damos un paso de descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) y comprobamos qué pesos cambian:

<!--en:67d15464-->
Como Keras examina el contenido de las listas de Python que se asignan a atributos, registra automáticamente los 7946 parámetros ($20 \cdot 256 + 256 + 256 \cdot 10 + 10$). El error estructural que Keras sí impide es añadir una capa *después* de construir el modelo:

<!--en:f5bd1f24-->
Si una lista común de Python contiene módulos, NNX lanza de inmediato un `ValueError` durante la construcción e indica que la solución es usar `nnx.List`. Así, nunca se puede construir un modelo parcialmente registrado sin que se detecte el problema:

<!--en:1e4fd6f0-->
Para ver en qué capas cambian los pesos durante el entrenamiento, guardamos una copia de las cuatro matrices de pesos de `PartlyRegisteredMLP` en `before`. Hacemos una sola pasada hacia atrás a partir de `net(X).sum()` y luego damos un paso de SGD. Comparamos los pesos de cada capa con su copia en `before`:

<!--en:73876837-->
Solo se actualizaron los pesos de las capas externas. La retropropagación pasó por `self.blocks` hasta llegar a `self.first`, pero `Trainer` nunca recibió los parámetros de la lista (aunque `collect_params()` sí muestra una advertencia). Para corregir el problema, registramos cada módulo hijo con `register_child`:

<!--en:eda9f2e5-->
Solo se actualizaron los pesos de las capas externas, sin que se produjera ninguna advertencia ni error. La retropropagación pasó por `self.blocks` hasta llegar a `self.first`, pero el optimizador nunca recibió los parámetros de las capas intermedias. Al envolver la lista en `nn.ModuleList` (o un diccionario en `nn.ModuleDict`), se registra correctamente cada módulo hijo:

<!--en:548bb7e4-->
Ahora los 7946 parámetros están registrados. En Gluon, registre los módulos hijos mediante asignaciones a atributos, con `nn.Sequential` o con `register_child`.

<!--en:75ce9400-->
Ahora los 7946 parámetros están registrados. Use `nn.Sequential` para cadenas lineales. Use `nn.ModuleList` o `nn.ModuleDict` siempre que el método `forward` recorra explícitamente los módulos hijos en un bucle o acceda a ellos por índice.

<!--en:39321cce-->
Keras exige que todas las capas se incorporen al modelo en `__init__` o en `build`. Registra automáticamente cualquier capa accesible desde un atributo, incluso si está dentro de una lista o un diccionario.

<!--en:864a3f69-->
Con `nnx.List` (o con `nnx.Dict` para colecciones de pares clave-valor), los 7946 parámetros quedan registrados correctamente.

<!--en:d9a91000-->
## Cálculo hacia adelante

<!--en:5922c9a1-->
Como el método de pasada hacia adelante de un módulo se escribe en Python, puede combinar libremente operaciones con tensores, bucles, condicionales y caminos de salto. Aprovechamos esta flexibilidad para implementar una conexión residual. Después veremos qué restricciones surgen cuando un framework compila el paso de entrenamiento.

<!--en:eac9140e-->
### Conexiones residuales

<!--en:2a0a81d5-->
Entre las arquitecturas de uso común que se apartan de la cadena lineal, la más sencilla es la *conexión residual*, que suma la entrada de un bloque directamente a su salida :cite:`He.Zhang.Ren.ea.2016*1`. Denotemos por $f$ el *cuerpo* del bloque, que aquí consta de dos capas totalmente conectadas con una ReLU entre ellas. El bloque calcula

<!--en:6e87a024-->
Siempre que $f(\mathbf{x}) = \mathbf{0}$, el bloque se reduce a la aplicación identidad. Así, las señales pueden atravesar sin dificultad muchos bloques apilados, y cada bloque solo tiene que aprender un ajuste $f(\mathbf{x})$ a la representación que recibe, sin reconstruirla desde cero. Las arquitecturas ResNet de la :numref:`sec_resnet` se basan en este patrón. Ningún framework necesita una capa integrada especial para las conexiones residuales. En un módulo personalizado basta con una línea, `X + self.body(X)`, como se ve en el código:

<!--en:60de603c-->
![Un bloque residual. La entrada sigue dos caminos. Uno pasa por el cuerpo del bloque (Linear, ReLU, Linear). El camino de identidad lleva la entrada sin cambios hasta la suma, donde se combinan los dos resultados.](../img/bg-residual-block.svg)

<!--en:3c8ec42d-->
La :numref:`fig_bg_residual-block` muestra estas conexiones. Para sumar $\mathbf{x}$ y $f(\mathbf{x})$, sus formas deben coincidir. Por eso basta con especificar una sola anchura, `num_hiddens`, para las capas ocultas del bloque residual.

<!--en:5a3453b6-->
Keras determina automáticamente la anchura de entrada al construir la capa. Quien invoca la capa debe proporcionar una entrada con `num_hiddens` columnas para que la suma pueda efectuarse.

<!--en:b3997517-->
Un método de pasada hacia adelante también puede depender de valores que no son entradas ni parámetros entrenables. Podemos guardar una constante escalar como atributo ordinario de Python. En cambio, un tensor que mantiene estadísticas móviles de las entradas se actualiza a partir de los datos. Hay que guardarlo en los checkpoints y transferirlo junto con el modelo al cambiar de dispositivo. El optimizador no debe actualizarlo. En la :numref:`subsec_params_buffers` veremos cómo registrar estos *búferes* (en inglés, buffers) no entrenables.

<!--en:df0d8080-->
### Ejecución inmediata y compilada

<!--en:f4971e04-->
Hasta ahora, las pasadas hacia adelante se han ejecutado como cualquier otro código de Python, una operación a la vez. Sin embargo, para eliminar el costo adicional de Python y fusionar operaciones, los frameworks pueden registrar un cálculo una sola vez y ejecutar el grafo compilado en las llamadas posteriores. Esta ganancia de velocidad tiene una contrapartida. Durante la pasada hacia adelante, la ejecución compilada restringe el uso de estructuras de flujo de control de Python que dependen de los datos.

<!--en:0f653f04-->
Tanto `Block` de Gluon como `nn.Module` de PyTorch usan por defecto la *ejecución inmediata* (en inglés, eager execution). Las instrucciones de Python se ejecutan una a una, de modo que el flujo de control que depende de los datos funciona igual que en NumPy (veremos la compilación de grafos en el :numref:`chap_performance`).

<!--en:fecd9d53-->
Las llamadas directas usan la ejecución inmediata, pero `d2l.Trainer` compila los pasos de entrenamiento con `tf.function`. Para ello, registra una sola vez las operaciones de `call` con tensores simbólicos sin valores concretos. Como Keras no aplica AutoGraph dentro de `Layer.call`, un bucle `while` de Python cuya condición depende de los valores de los tensores falla al registrar las operaciones:

<!--en:dd8fde7b-->
Las llamadas directas usan la ejecución inmediata, pero `d2l.Trainer` compila los pasos de entrenamiento con `nnx.jit`. Para ello, registra una sola vez las operaciones de `__call__` con *trazadores* abstractos (en inglés, tracers) que representan formas y tipos de datos, pero carecen de valores concretos. Si la condición de un bucle `while` de Python depende de un trazador, se produce un error:

<!--en:0c994920-->
La ejecución inmediata admite el bucle que depende de los datos. En cambio, al registrar las operaciones no se puede convertir un tensor simbólico o un trazador en un `bool` de Python, por lo que se necesita `tf.while_loop` o `jax.lax.while_loop`. Los bucles que recorren la estructura estática del modelo, como el que recorre `self.modules`, se desenrollan sin dificultad durante el registro.

<!--en:83ca1c82-->
## Inicialización diferida

<!--en:e4682de1-->
### Determinación de las formas a partir de los datos

<!--en:042109af-->
En muchas bibliotecas de capas basta con especificar la dimensión de salida al construir una capa. La capa determina la anchura de entrada a partir del primer minilote.

<!--en:67665810-->
Antes de la primera pasada hacia adelante, `nn.Dense(256)` crea marcadores de posición para los parámetros. La dimensión de entrada aún se desconoce y se representa con `-1`:

<!--en:17f1dee5-->
Antes de la primera pasada hacia adelante, `nn.LazyLinear(256)` contiene un `UninitializedParameter` que aún no tiene forma:

<!--en:d7e74594-->
Antes de la primera llamada, `Dense(256)` aún no ha reservado memoria para ninguna variable:

<!--en:0463f247-->
Las capas de NNX requieren anchuras de entrada y salida explícitas y reservan memoria para sus parámetros de inmediato en `__init__`.

<!--en:58162174-->
Al pasar el primer minilote `X` por la red, las formas se propagan de una capa a la siguiente y se crea cada tensor de pesos con su forma definitiva:

<!--en:ca5ee176-->
### Inicialización tras una pasada de prueba

<!--en:c9e15c74-->
Con las capas de inicialización diferida evitamos propagar a mano las dimensiones de entrada de una capa a la siguiente, una tarea en la que es fácil cometer errores en modelos profundos. La contrapartida es que los tensores de parámetros solo adquieren su forma definitiva cuando los datos pasan por la red. Antes de esa primera pasada no podemos consultar el número de parámetros ni aplicar inicializadores que dependan de la forma, como el que se usa en la inicialización de Xavier (:numref:`subsec_xavier`). Por tanto, en un modelo de inicialización diferida debemos registrar el inicializador de antemano o aplicarlo después de una *pasada de prueba* (en inglés, dry run). En esa única pasada hacia adelante usamos un minilote ficticio para determinar todas las formas y descartamos la salida.

<!--en:c69436d6-->
`net.initialize(init.Xavier())` registra el inicializador de antemano y lo aplica automáticamente en la primera pasada hacia adelante.

<!--en:9ed31f31-->
`d2l.Module.apply_init` ejecuta una pasada hacia adelante sin registrar gradientes para crear los tensores cuya forma estaba pendiente. Después, mediante `self.apply`, invoca en cada módulo del árbol la función de devolución de llamada que inicializa los parámetros:

<!--en:bffe870b-->
Las capas de Keras reciben `kernel_initializer` al construirse y lo aplican cuando se ejecuta `build`, ya sea en la primera llamada con datos o mediante `net.build((None, 20))`.

<!--en:76883333-->
`nnx.Linear` recibe `kernel_init` y muestrea los pesos de inmediato en el constructor.

<!--en:6df1d75e-->
`nn.Module.apply(fn)` llama a `fn` en cada módulo del árbol y visita a los hijos antes que a sus padres. Es otra tarea que consiste en recorrer el árbol. Veamos cómo usar `apply_init` con el inicializador uniforme de Xavier:

<!--en:bb4f3193-->
¿Cuándo conviene usar capas de inicialización diferida y cuándo conviene declarar las dimensiones explícitamente? Las capas de inicialización diferida son prácticas para crear prototipos rápidos con conjuntos de datos que aún no conocemos bien. En producción, declarar explícitamente las anchuras de entrada y salida resulta más claro si queremos contar los parámetros, inicializarlos mediante código o crear una instancia del modelo a partir de un archivo de configuración sin usar datos ficticios. Adoptamos esta convención en el resto del capítulo.

<!--en:7c2e446f-->
## Modelos a partir de una configuración

<!--en:0109468f-->
### Configuraciones y funciones de construcción

<!--en:8d31b8df-->
¿Podemos reconstruir un modelo entrenado solo a partir de los tensores de pesos que guardamos? No del todo. Un modelo entrenado consta tanto de los arrays numéricos como del código que los interpreta. En los ejemplos anteriores fijamos cada anchura y cada profundidad directamente en las llamadas a los constructores. Un archivo de pesos solo refleja esas decisiones de forma indirecta. Las formas de los tensores revelan las anchuras de las capas, pero los arrays no indican qué opción se eligió cuando esta no tiene parámetros, como ocurre con ReLU y tanh.

<!--en:7b055e8e-->
Por tanto, conviene reunir los hiperparámetros de la arquitectura que varían entre experimentos en un objeto de *configuración* (en inglés, *config*). Podemos registrar la configuración junto con las métricas y guardarla junto a los checkpoints. El código define la topología, es decir, qué calcula cada bloque y cómo se conectan los bloques entre sí. En el ejemplo siguiente, una clase de datos de Python (`dataclass`) reúne cuatro campos de la arquitectura. La función de construcción `build` crea un árbol de módulos completo a partir de cualquier configuración:

<!--en:e0efcad6-->
Una sola configuración especifica por completo una instancia de la arquitectura con una proyección de entrada que pasa de `num_inputs` a `num_hiddens`, `num_blocks` bloques residuales y un cabezal de salida. Al principio, `blocks` es una lista temporal de Python. Aquí podemos usarla sin riesgo porque, al desempaquetarla en el contenedor secuencial, cada bloque se registra de inmediato. Como cada capa especifica tanto la anchura de entrada como la de salida, podemos inspeccionar y contar los parámetros de inmediato sin hacer una pasada de prueba.

<!--en:53d792fa-->
El modelo resultante recibe un minilote de vectores de dimensión 784 (por ejemplo, imágenes aplanadas de Fashion-MNIST) y produce 10 logits de salida por vector:

<!--en:5efeea02-->
### Recuento de parámetros

<!--en:ed901dd6-->
A partir de la configuración también podemos calcular en papel el número exacto de parámetros del modelo antes de reservar memoria. La proyección de entrada tiene $784 \cdot 256 + 256 = 200{,}960$ parámetros. Cada bloque residual contiene dos capas densas que suman $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ parámetros. La capa de salida añade $256 \cdot 10 + 10 = 2{,}570$, lo que da

<!--en:d6c17477-->
parámetros en total, la mayoría en los bloques residuales. Ahora basta con cambiar dos campos de la configuración para ampliar el modelo sin modificar su código. Para comprobar el cálculo, recorremos el árbol de parámetros:

<!--en:00a3ae7f-->
Al duplicar la anchura de la capa oculta, el número de parámetros de cada bloque casi se cuadruplica. Si además duplicamos el número de bloques, se duplica el total correspondiente a esos bloques. Así, el modelo de mayor tamaño tiene más de seis veces el número de parámetros del original. Los modelos fundacionales que se usan en la práctica siguen exactamente el mismo patrón. Especificamos nuestro modelo de lenguaje de 8000 millones de parámetros mediante una configuración breve (por ejemplo, 32 bloques con una anchura de la capa oculta de 4096) y el código de construcción que crea el árbol de módulos.

<!--en:f818133d-->
La configuración guarda los hiperparámetros. El código de implementación se conserva por separado. Para restaurar un modelo a partir de un checkpoint necesitamos los pesos, la configuración y el código correspondiente, que incluye la función `build` y las definiciones de los bloques. En la :numref:`sec_read_write` guardaremos los pesos junto con la configuración y usaremos el sistema de control de versiones para conservar el código.

<!--en:7bc672a3-->
Hasta aquí solo localizamos y contamos los parámetros, sin examinar su contenido. En la :numref:`sec_parameters` examinaremos los tensores del modelo, calcularemos cuánta memoria consume el entrenamiento y veremos cómo compartir o congelar pesos.

<!--en:30ac03ff-->
## Resumen

<!--en:132156e8-->
La construcción de modelos se basa en tres ideas. En primer lugar, los módulos de una red neuronal se organizan en una jerarquía. Cuando esta forma un árbol, cada parámetro tiene una ruta única desde la raíz. En segundo lugar, los optimizadores, el guardado de checkpoints y las transferencias entre dispositivos recorren los módulos hijos registrados. Si colocamos capas en un contenedor sin registrar, quedan fuera del entrenamiento y del guardado sin aviso. En tercer lugar, si reunimos las dimensiones variables en una configuración sencilla y la combinamos con una función de construcción `build`, resulta fácil registrar, ampliar y reproducir las arquitecturas. Los métodos de pasada hacia adelante personalizados ofrecen toda la flexibilidad de Python, con las restricciones que impone el registro del grafo de cálculo en la ejecución compilada. Las capas de inicialización diferida facilitan los experimentos rápidos, aunque solo determinan las formas pendientes de los parámetros al recibir datos en una pasada de prueba.

<!--en:2294243a-->
## Ejercicios

<!--en:41107b3c-->
1. [code] **Módulos sin registrar.** Las capas de la lista común de `PlainListMLP` quedan fuera de `collect_params()`, `initialize()` y `save_parameters`. El método `collect_params()` emite una advertencia al respecto. Prediga qué efecto tendrán otras dos operaciones sobre el modelo y compruebe sus predicciones.
    1. Pase un lote por una instancia nueva de `PlainListMLP`, llame a `net.cast('float64')`, compruebe el tipo de datos de `net.layers[0].weight.data()` y pase por el modelo un lote de tipo `float64`.
    1. El método `load_parameters` hace la operación inversa de `save_parameters`. Lee un archivo de parámetros guardados y los carga en un modelo. Ejecute una pasada hacia adelante con una instancia de `RegisteredListMLP`, guarde sus parámetros con `save_parameters` y cargue el archivo en una instancia nueva de `PlainListMLP` con `load_parameters`.
    1. ¿Cuáles de estos fallos pasan inadvertidos y cuáles producen un error? Explique cómo la falta de registro de las capas da lugar a ambos fallos.

<!--en:fc6800b8-->
1. [code] **Módulos sin registrar.** Las capas de la lista común de `PlainListMLP` quedan fuera de `net.parameters()`, `net.to(device)` y `net.state_dict()`. Prediga qué efecto tendrán otras tres operaciones sobre el modelo y compruebe sus predicciones.
    1. Llame a `net.apply(init_xavier)` y compruebe si cambia el tensor de pesos de `net.layers[0]`.
    1. Añada `nn.Dropout(0.5)` después de `nn.ReLU()` en la lista, llame a `net.eval()` y pase la misma entrada dos veces por el modelo.
    1. El método `load_state_dict` hace la operación inversa de `state_dict`. Copia los tensores guardados en un diccionario al modelo. Llame a `net.load_state_dict(ModuleListMLP().state_dict())`.
    1. ¿Cuáles de estos fallos pasan inadvertidos y cuáles producen un error? Explique cómo la falta de registro de las capas da lugar a los tres fallos.

<!--en:895beafc-->
1. [code] **Módulos sin registrar.** Keras lleva un registro de las capas que el constructor asigna a un atributo. Una capa `Dense` que se crea *dentro* de `call` queda fuera de ese registro. Un modelo así se ejecuta sin emitir avisos. Escriba uno y compruebe `len(net.trainable_variables)` después de invocar el modelo. Explique qué entrenaría un optimizador y qué ocurre con los pesos de la capa entre dos llamadas.

<!--en:8d744c06-->
1. [code] **Contenedores sin registrar.** NNX rechaza las listas comunes de Python que contienen módulos y propone dos soluciones, `nnx.List` y `nnx.data`.
    1. Escriba dos versiones de `ListMLP`. En la primera, guarde las dos capas en un `nnx.Dict` con las claves `'hidden'` y `'out'`. En la segunda, envuelva la lista común en `nnx.data`. Compruebe que en ambas versiones aparecen los 7946 parámetros en `nnx.state(net, nnx.Param)`.
    1. Compare las rutas de los parámetros de ambas versiones con las de `ListMLP`. Un checkpoint guarda el estado mediante una correspondencia que asocia cada ruta con un array. ¿Con cuál de las dos versiones se podría restaurar un checkpoint guardado a partir de `ListMLP`? ¿Por qué?

<!--en:04a352de-->
2. **Aumento de la anchura de un bloque residual.** `ResidualBlock` requiere que las anchuras de entrada y de salida coincidan. Suponga que un bloque pasa de una anchura $d$ a otra mayor, $d'$. Por tanto, su cuerpo termina en una capa de anchura $d'$ y el camino de salto también debe producir una salida de anchura $d'$. Proponga dos formas de construir ese camino de salto, una con parámetros y otra sin ellos. En cada caso, cuente los parámetros adicionales e indique a qué coordenadas de salida sigue llegando la entrada sin cambios por el camino de identidad.

<!--en:e4d31e2a-->
3. [code] **Un módulo desde cero.** ● Use solo Python y NumPy, sin ninguna clase base de un framework. Escriba una clase `Parameter` que encapsule un array y una clase `Module` mínima cuyo método `__setattr__` registre cada `Parameter` o `Module` que se asigne a un atributo. Añada a `Module` un método `parameters()` que recorra de forma recursiva los módulos hijos registrados. Escriba una subclase `Linear` de `Module` que contenga un array de pesos y otro de sesgos. Construya un MLP de dos capas con dos instancias de esa subclase y compruebe que `parameters()` devuelve los cuatro arrays. A continuación, guarde las dos capas en una lista común y compruebe qué devuelve `parameters()`. Amplíe `Module` para que la versión con la lista también encuentre los cuatro arrays.

    *Adaptado de CMU 10-714,
    [Homework 2](https://github.com/dlsyscourse/hw2), pregunta 2.*

<!--en:e7aab761-->
4. [code] **Determinación diferida de la anchura de entrada.** Construya un `nn.Sequential` que contenga `nn.Dense(256, activation='relu')` y `nn.Dense(10)`. Llame a `initialize()` y pase por el modelo un lote con 20 características por ejemplo y después otro con 30 por ejemplo. Explique el resultado a partir de lo que ocurrió en cada capa durante la primera pasada hacia adelante. A continuación, describa un modelo que acepte ambas anchuras de entrada y comparta todas las capas posteriores a la primera.

<!--en:f6963bdc-->
4. [code] **Determinación diferida de la anchura de entrada.** Construya el modelo con `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))`. Pase por el modelo un lote con 20 características por ejemplo y después otro con 30 por ejemplo. Explique el resultado a partir de lo que ocurrió en cada capa durante la primera pasada hacia adelante. A continuación, describa un modelo que acepte ambas anchuras de entrada y comparta todas las capas posteriores a la primera.

<!--en:e598fbeb-->
4. [code] **Determinación diferida de la anchura de entrada.** Construya un `tf.keras.Sequential` que contenga `tf.keras.layers.Dense(256, activation='relu')` y `tf.keras.layers.Dense(10)`. Pase por el modelo un lote con 20 características por ejemplo y después otro con 30 por ejemplo. Explique el resultado a partir de lo que ocurrió en cada capa durante la primera pasada hacia adelante. A continuación, describa un modelo que acepte ambas anchuras de entrada y comparta todas las capas posteriores a la primera.

<!--en:550b8fd7-->
4. [code] **Módulos hijos compartidos.** Reutilizar un módulo hijo en varias posiciones convierte el árbol de módulos de la :numref:`fig_blocks` en un grafo. Construya una red pequeña que use el mismo hijo en dos posiciones. ¿Aparece una o dos veces el conjunto de parámetros del hijo compartido en `nnx.state(net, nnx.Param)`? Haga una predicción y luego compruébela. La función `nnx.split(net)` separa un módulo en dos partes, la definición estática del grafo y el estado del módulo. La función `nnx.merge` reconstruye un módulo a partir de ambas. Tras separar y reconstruir el módulo, ¿siguen las dos posiciones haciendo referencia al mismo objeto? Compruébelo con `is`.

<!--en:aa93c36f-->
[Discusiones](https://d2l.discourse.group/t/36752)

<!--en:2f7264e4-->
Módulos y construcción de modelos<br>**árboles de módulos · registro de módulos hijos · contenedores · bloques residuales · inferencia diferida de la forma · configuraciones**

<!--en:b7c373ba-->
::: {.slide title="Por qué los modelos necesitan una abstracción recursiva para gestionar sus parámetros"}

<!--en:cd4a7eba-->
[Motivación y escala]{.kicker}

<!--en:e7fff520-->
- **Cientos de tensores de pesos repartidos por el modelo:** Llama 3 8B apila 32 bloques Transformer con 9 arrays de parámetros cada uno. Con los 3 arrays externos, hay $32 \times 9 + 3 = 291$ tensores distintos.

<!--en:71cac550-->
- **Todos los tensores en cada etapa:** El optimizador debe encontrar cada tensor. Cada uno debe serializarse en los checkpoints, inicializarse y transferirse a la memoria de la GPU.

<!--en:62645375-->
- **Riesgo de fallo silencioso:** Si se omite un array de pesos en el registro de módulos, la pasada hacia adelante en la CPU no produce ningún error. Esos pesos conservan sus valores iniciales.

<!--en:4a2b54c0-->
::: {.slide title="Un modelo es un árbol de módulos que se identifican por su ruta"}

<!--en:5cb42080-->
[El árbol de módulos]{.kicker}

<!--en:0471553d-->
- **Módulos en todos los niveles:** Cada capa, cada bloque compuesto y cada red completa es un **módulo** con parámetros propios que registra módulos hijos y define una pasada hacia adelante.

<!--en:d311ca34-->
- **Rutas jerárquicas:** Cada arista lleva el nombre del atributo o el índice con el que el módulo padre registró al hijo. La sucesión de esos nombres desde la raíz hasta cada parámetro en una hoja forma su ruta y lo identifica de manera única (p. ej., bloque 1, capa 0, peso).

<!--en:cf1e22e5-->
::: {.slide title="Encadenamiento de módulos hijos registrados en contenedores secuenciales"}

<!--en:4e6489ec-->
[El módulo como abstracción]{.kicker}

<!--en:1ea22477-->
Cuando las capas forman una cadena lineal, el contenedor secuencial registra cada módulo hijo con un índice entero y pasa las activaciones de uno a otro en el orden de inserción:

<!--en:0778c93d-->
::: {.slide title="Registro de atributos en subclases personalizadas del módulo base"}

<!--en:20141fff-->
[Subclases del módulo base]{.kicker}

<!--en:0a1bc61c-->
- **Registro automático mediante `__setattr__`:** La asignación `self.hidden = ...` añade el hijo al registro de hijos del módulo. Llamar siempre a `net(X)` para ejecutar los puntos de extensión y los métodos de construcción.

<!--en:b4337564-->
::: {.slide title="Recorrido del registro de módulos en cada operación sobre el modelo completo"}

<!--en:3ce9c1fb-->
[Importancia del registro]{.kicker}

<!--en:885a4b19-->
- **Cinco recorridos recursivos del árbol:** Se recorren los módulos hijos registrados al configurar el optimizador, guardar checkpoints, transferir el modelo a otro dispositivo, inicializarlo y cambiar de modo o activar y desactivar puntos de extensión.

<!--en:58cac2e5-->
- **Consecuencias de omitir el registro de una capa:** Sus pesos nunca se actualizan, se omiten de los checkpoints y quedan en el dispositivo original al transferir el modelo a la GPU. Si la capa contiene Dropout o BatchNorm, esos módulos siguen en modo de entrenamiento durante la evaluación.

<!--en:7523c68d-->
::: {.slide title="Registro y bucle dentro de un contenedor secuencial" except="mxnet"}

<!--en:30c46ea7-->
[Construcción de un contenedor]{.kicker}

<!--en:01861dea-->
- Un contenedor secuencial se limita a registrar los módulos hijos en `__init__` y a recorrerlos con un bucle en `forward`:

<!--en:d7538afc-->
::: {.slide title="Registro y bucle dentro de un contenedor secuencial" only="mxnet"}

<!--en:30c46ea7-2-->
[Construcción de un contenedor]{.kicker}

<!--en:e0090283-->
- Un contenedor secuencial se limita a registrar los módulos hijos en `add` y a recorrerlos con un bucle en `forward`

<!--en:4ad2f89a-->
::: {.slide title="Código de un contenedor secuencial" only="mxnet"}

<!--en:30c46ea7-3-->
[Construcción de un contenedor]{.kicker}

<!--en:5c9d74f5-->
::: {.slide title="Error frecuente: las listas comunes de Python ocultan capas a PyTorch" only="pytorch"}

<!--en:2676f33c-->
[La trampa de las listas comunes]{.kicker}

<!--en:737ab418-->
- Si las capas se guardan en una `list` común de Python (`self.layers = [...]`), `forward` se ejecuta, pero `net.parameters()` queda vacío (`0` parámetros en lugar de `7,946`):

<!--en:b4dc338f-->
::: {.slide title="Error frecuente: las listas comunes de Python ocultan capas a Gluon" only="mxnet"}

<!--en:2676f33c-2-->
[La trampa de las listas comunes]{.kicker}

<!--en:2cc63625-->
- Si las capas se guardan en una `list` común de Python, ni `net.initialize()` ni `net.collect_params()` las encuentran (`0` parámetros en lugar de `7,946`):

<!--en:5f768681-->
::: {.slide title="El registro parcial del modelo deja congeladas las capas internas sin avisar" only="pytorch,mxnet"}

<!--en:a403ba1f-->
[Un fallo silencioso durante el entrenamiento]{.kicker}

<!--en:85d9f12b-->
Con las capas externas como atributos y las intermedias en una lista común, el optimizador acepta el modelo sin emitir advertencias.

<!--en:587095de-->
- **Los gradientes se propagan y los pesos internos siguen congelados:** Se actualizan los pesos de `self.first` (`True`), pero el optimizador nunca recibió los de `self.blocks`, por lo que estos nunca cambian (`False, False`).

<!--en:60277e89-->
::: {.slide title="Keras examina las listas de Python asignadas a atributos" only="tensorflow"}

<!--en:b6fc425e-->
[Registro de contenedores en Keras]{.kicker}

<!--en:b38d91c8-->
- El método `__setattr__` de Keras examina automáticamente el contenido de las listas, tuplas y diccionarios de Python asignados a los atributos del modelo. Así registra los $7{,}946$ parámetros:

<!--en:4a6a0e66-->
::: {.slide title="Flax NNX rechaza las listas comunes de módulos al construir el modelo" only="jax"}

<!--en:a68cc404-->
[Registro de contenedores en NNX]{.kicker}

<!--en:c5a46a49-->
- Flax NNX examina los atributos durante `__init__` y lanza de inmediato un `ValueError` si una lista común de Python contiene un `nnx.Module`:

<!--en:7de00c86-->
::: {.slide title="Corrección del registro de módulos en listas mediante contenedores de módulos" only="pytorch"}

<!--en:a299d511-->
[Registro de colecciones de módulos]{.kicker}

<!--en:f4064094-->
- Encapsular las colecciones dinámicas de capas en `nn.ModuleList` (o `nn.ModuleDict`) para que los $7{,}946$ parámetros queden registrados en el árbol de módulos:

<!--en:5c23b3b7-->
::: {.slide title="Corrección del registro de módulos en listas mediante register_child" only="mxnet"}

<!--en:a299d511-2-->
[Registro de colecciones de módulos]{.kicker}

<!--en:93884adb-->
- Registrar cada bloque de una lista de Python mediante `self.register_child(layer)` para que los $7{,}946$ parámetros aparezcan en `net.collect_params()`:

<!--en:8a043e9c-->
::: {.slide title="Keras impide añadir capas después de construir el modelo" only="tensorflow"}

<!--en:daeb14b0-->
[Integridad estructural en Keras]{.kicker}

<!--en:7d1f0e4e-->
- Una vez creadas las variables, Keras bloquea el árbol de módulos. Si se intenta añadir otra capa, Keras lanza de inmediato un `ValueError`:

<!--en:13947ed0-->
::: {.slide title="Corrección del registro de módulos en listas mediante nnx.List" only="jax"}

<!--en:a299d511-3-->
[Registro de colecciones de módulos]{.kicker}

<!--en:7b7d3c1c-->
- Al encapsular la secuencia de capas en `nnx.List` (o un diccionario de capas en `nnx.Dict`), se registra cada módulo hijo y sus parámetros aparecen en `nnx.state(net, nnx.Param)`:

<!--en:248c6e17-->
::: {.slide title="Pasadas hacia adelante personalizadas: la conexión residual"}

<!--en:cebd09f3-->
[Conexiones no secuenciales]{.kicker}

<!--en:3b4028d2-->
El método de pasada hacia adelante de un módulo puede definir cualquier combinación de ramificaciones y caminos de salto. Por ejemplo, un **bloque residual** suma su entrada directamente al resultado de una transformación de dos capas $f(\mathbf{x})$:

<!--en:59ce64d9-->
- **La identidad como nivel de referencia:** Cuando $f(\mathbf{x}) = \mathbf{0}$, el bloque actúa como la aplicación identidad $\mathbf{y} = \mathbf{x}$. Al apilar muchos bloques, cada uno puede aprender un ajuste a la representación que recibe.

<!--en:d90e2711-->
- **Invariante de forma:** La suma elemento a elemento exige que $\mathbf{x}$ y $f(\mathbf{x})$ tengan exactamente el mismo número de características (`num_hiddens`).

<!--en:8fe76e64-->
::: {.slide title="Implementación de un módulo ResidualBlock reutilizable"}

<!--en:a7eba2f1-->
[El cálculo hacia adelante con Python]{.kicker}

<!--en:bdf52681-->
Para implementar una conexión de salto no hace falta ninguna primitiva especial del framework. Basta con que el método de pasada hacia adelante devuelva `X + self.body(X)`:

<!--en:31234696-->
::: {.slide title="Ejecución inmediata frente a ejecución compilada: restricciones al registrar operaciones" only="tensorflow,jax"}

<!--en:fa83dc38-->
[Límites de la compilación de grafos]{.kicker}

<!--en:38f183d1-->
- `d2l.Trainer` compila los pasos de entrenamiento a partir de un único registro de la pasada hacia adelante (`forward`), con tensores simbólicos en TensorFlow y trazadores abstractos en JAX:

<!--en:ee85e00e-->
::: {.slide title="Ejecución inmediata frente al registro del grafo de cálculo" only="pytorch,mxnet"}

<!--en:2c5d34c6-->
[Modos de ejecución de la pasada hacia adelante]{.kicker}

<!--en:dbc205ea-->
- **Ejecución inmediata (predeterminada):** El código se ejecuta línea por línea con valores concretos. Tanto las condiciones `if` como los bucles `while` pueden depender de los datos, y se puede depurar el código con `print`.

<!--en:7a92b5da-->
- **Registro del grafo para su compilación:** Los bucles estáticos que recorren módulos registrados (`for block in self.blocks:`) se desenrollan sin problemas. Las bifurcaciones que dependen de los datos requieren un flujo de control simbólico.

<!--en:bbf5b9e4-->
::: {.slide title="Las capas de inicialización diferida determinan la forma de la entrada a partir del primer lote" except="jax"}

<!--en:b33592e8-->
[Inferencia diferida de la forma]{.kicker}

<!--en:4e787cee-->
- Al construir una capa de inicialización diferida, solo se especifica la anchura de salida. La capa crea su matriz de pesos en la primera pasada hacia adelante:

<!--en:4ef4c689-->
::: {.slide title="Flax NNX reserva memoria para los pesos con formas explícitas al construir cada capa" only="jax"}

<!--en:a85c5454-->
[Reserva inmediata de memoria para los parámetros]{.kicker}

<!--en:5e425922-->
- Las capas de Flax NNX requieren tanto la anchura de entrada como la de salida (`nnx.Linear(20, 256, rngs=rngs)`) y reservan memoria para los pesos de inmediato en `__init__`:

<!--en:31e29cc0-->
::: {.slide title="Modelos con capas de inicialización diferida: inicialización tras una pasada de prueba" except="jax"}

<!--en:ea9b63f7-->
[Determinación de las formas antes del entrenamiento]{.kicker}

<!--en:cf6054be-->
- Como los inicializadores que ajustan la escala de la varianza dependen de $n_{\text{in}}$ y $n_{\text{out}}$, las capas de inicialización diferida necesitan una pasada hacia adelante con datos ficticios (**pasada de prueba**) antes de aplicar la inicialización personalizada:

<!--en:081f8eff-->
::: {.slide title="Separación entre la configuración de la arquitectura y el código de construcción"}

<!--en:ee5e5887-->
[Configuraciones con clases de datos]{.kicker}

<!--en:f23684f3-->
- El código de producción agrupa los hiperparámetros en una clase de datos serializable definida con `@dataclass` y usa una función `build` para construir el modelo

<!--en:fdacb501-->
::: {.slide title="Construcción de un modelo a partir de una configuración"}

<!--en:ee5e5887-2-->
[Configuraciones con clases de datos]{.kicker}

<!--en:6609d151-->
::: {.slide title="Recuento exacto de parámetros a partir de la configuración"}

<!--en:1ae01bc5-->
[Recuento analítico frente a recuento por recorrido del árbol]{.kicker}

<!--en:53383120-->
Con las anchuras explícitas de `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)`, se puede calcular en papel el número exacto de parámetros y comprobarlo al recorrer el árbol de módulos:

<!--en:b34552a3-->
| Componente del módulo | Cálculo a partir de las formas ($W + b$) | Número de parámetros |

<!--en:3bde9471-->
| **Proyección de entrada (`0`)** | $784 \times 256 + 256$ | $200{,}960$ |

<!--en:cf8e2b33-->
| **4 bloques residuales (`1..4`)** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |

<!--en:b25b68da-->
| **Cabezal de salida (`5`)** | $256 \times 10 + 10$ | $2{,}570$ |

<!--en:4353a49c-->
| **Total de la red** | **10 capas lineales (20 tensores de parámetros)** | **$729{,}866$** |

<!--en:04f1ab25-->
::: {.slide title="Repaso de conceptos: árboles de módulos y crecimiento del número de parámetros"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:3fc4d349-->
Responder ambas preguntas a partir de la arquitectura de `MLPConfig` ($d_{\text{in}}=784$, $K$ bloques residuales de anchura $d$, $d_{\text{out}}=10$):

<!--en:117f79b5-->
1. En un framework que no examina el contenido de las listas, se guardan los 4 bloques residuales (`d = 256`) en una `list` común de Python y se asignan las capas de entrada y salida a `self.first` y `self.last`, respectivamente. ¿Cuántos parámetros recibe el optimizador? ¿Qué ocurre al ejecutar el modelo en una GPU?

<!--en:87edfa2f-->
2. Al duplicar tanto `num_hiddens` ($256 \to 512$) como `num_blocks` ($4 \to 8$), ¿por qué el número total de parámetros crece por un factor superior a $6\times$ ($729{,}866 \to 4{,}609{,}546$)?

<!--en:557b98b6-->
**Respuestas:**

<!--en:17c6a71a-->
1. **Solo $200{,}960 + 2{,}570 = 203{,}530$ parámetros** llegan al optimizador. Los $526{,}336$ parámetros de los bloques siguen congelados. La llamada a `.to(gpu)` transfiere solo las capas externas. La primera pasada hacia adelante falla porque intenta operar con tensores en dispositivos distintos (CPU y GPU).

<!--en:c4164c9a-->
2. El número de pesos de cada bloque residual crece **cuadráticamente** con la anchura ($2 d^2$). El número de pesos de todos los bloques juntos crece linealmente con la profundidad ($K$). Al duplicar ambas, el número de pesos de los bloques se multiplica por $2^2 \times 2 = 8\times$. Si se incluyen los sesgos, el aumento es algo menor ($526{,}336 \to 4{,}202{,}496$).

<!--en:dd3ba2d2-->
::: {.slide title="Resumen: módulos y construcción de modelos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d4235c82-->
| Concepto | Mecanismo o regla | Consecuencia práctica para el sistema |

<!--en:218dbe90-->
| **Árbol de módulos** | Jerarquía recursiva de capas y bloques con parámetros en las hojas | Cada parámetro se identifica por su ruta desde la raíz hasta la hoja. Los nombres de la ruta se separan con puntos |

<!--en:d70f46d6-->
| **Registro** | `__setattr__` y contenedores de módulos registrados | El optimizador no encuentra las capas de una lista común sin registrar. Sus parámetros tampoco se guardan en los checkpoints ni se transfieren a la GPU |

<!--en:d32c19e2-->
| **`forward` personalizado** | Cualquier operación con tensores en Python (p. ej., $\mathbf{x} + f(\mathbf{x})$). Se invoca mediante `net(X)` | En un paso compilado, una bifurcación de Python no puede depender del valor de un tensor |

<!--en:f3d500f0-->
| **Capas de inicialización diferida** | Determinación automática de $n_{\text{in}}$ a partir del primer minilote e inicialización tras una pasada de prueba | Útiles para crear prototipos rápidos. En producción se prefieren anchuras explícitas |

<!--en:fa2f20b7-->
| **Configuración y función de construcción** | Hiperparámetros en una clase de datos serializable definida con `@dataclass` y función de construcción `build(cfg)` | Para reconstruir el modelo se necesitan los pesos, la configuración y el código de construcción |
