<!--en:24d92728-->
# Parámetros, estado y memoria

<!--en:7cb5c687-->
En la sección anterior organizamos los modelos en árboles de módulos para que los frameworks puedan encontrar automáticamente cada parámetro. Hasta ahora podíamos dejar que el framework gestionara esos tensores sin preguntarnos qué más contiene un modelo ni cuánta memoria requiere el entrenamiento. A pequeña escala, esos detalles rara vez plantean problemas. A gran escala, condicionan cada decisión de ingeniería. Consideremos un modelo de 8000 millones de parámetros, como Llama 3 en la :numref:`sec_model_construction`. Sus pesos ocupan 32 GB en punto flotante de 32 bits. Para *entrenarlo* se necesita cuatro veces esa cantidad de memoria (128 GB) antes de procesar un solo ejemplo. Por cada tensor de pesos se necesita un tensor de gradientes de la misma forma. El optimizador Adam (:numref:`sec_adam`) mantiene otros dos tensores de esa forma, uno para la media móvil de los gradientes y otro para la media móvil de sus cuadrados. El total ya supera la memoria de una GPU de 80 GB.

<!--en:dbc26eb2-->
Para calcular con exactitud cuánta memoria hace falta, necesitamos saber qué tensores contiene el modelo y qué función cumple cada uno. Las operaciones habituales dependen de ese mismo inventario. Los checkpoints deben guardar todos los tensores persistentes de los que depende la pasada hacia adelante (en inglés, forward pass). Al transferir el modelo a la GPU, hay que moverlos todos juntos. En el ajuste fino (en inglés, fine-tuning), hay que especificar con claridad qué tensores puede actualizar el optimizador.

<!--en:34b9b7d8-->
Los frameworks unifican todas estas operaciones mediante el *registro* (:numref:`sec_model_construction`). Cada capa registra sus tensores en el árbol de módulos con nombres estructurados. Así, los optimizadores, las rutinas que guardan checkpoints y las que transfieren datos entre dispositivos recorren un único árbol. Estudiaremos ese árbol de estado en tres partes. Primero, distinguiremos los *parámetros* entrenables de los *búferes* no entrenables. Después, calcularemos la memoria de entrenamiento en bytes por parámetro y veremos cómo contar los parámetros sin reservar memoria para almacenarlos. Por último, estudiaremos dos técnicas habituales en el modelado del lenguaje y en el aprendizaje por transferencia (en inglés, transfer learning). Son la vinculación de pesos (en inglés, weight tying) y la congelación de parámetros (en inglés, parameter freezing).

<!--en:330a3214-->
## El árbol de estado

<!--en:311b5f0f-->
### Acceso por ruta

<!--en:02979e9b-->
El ejemplo que usaremos a lo largo del capítulo es un perceptrón multicapa (en inglés, multilayer perceptron, MLP) residual compacto. Consta de una capa de entrada que proyecta 20 características en 64 unidades ocultas, dos bloques residuales de anchura 64 y una capa de salida de 10 unidades. Volvemos a definir aquí el bloque `ResidualBlock` de la :numref:`sec_model_construction` para que el cuaderno de Jupyter se pueda usar por sí solo. Cada bloque suma directamente a su entrada la salida de un *cuerpo* de dos capas.

<!--en:3564ac78-->
Los parámetros se encuentran en las hojas del árbol de módulos. La ruta a cada hoja (:numref:`fig_blocks`) consta de componentes separados por puntos y refleja cómo accedemos a ella mediante índices y atributos en Python. Esto facilita la inspección de una capa concreta al depurar el código. Sin embargo, los optimizadores y las rutinas que guardan checkpoints necesitan *todas* las hojas a la vez. Por eso, cada framework ofrece una forma de recorrer el árbol completo y obtener cada parámetro junto con su ruta.

<!--en:bf2c2cc9-->
En Gluon, `collect_params()` devuelve un diccionario cuyas claves son las rutas. Cada valor es un objeto `Parameter` que reúne el array `.data()` y su gradiente `.grad()`. Este último contiene ceros hasta que la retropropagación (en inglés, backpropagation) escribe en él.

<!--en:97108842-->
En PyTorch, el recorrido se hace con `named_parameters()`. Cada parámetro es un `nn.Parameter`, un tensor que se registra como entrenable en el sistema de módulos. Su atributo de gradiente `.grad` conserva el valor `None` hasta que la retropropagación escribe el gradiente en él.

<!--en:e34e1123-->
En Keras, `net.weights` es una lista de variables, cada una con su ruta. Las variables no almacenan sus gradientes. Un objeto `tf.GradientTape` los devuelve en una segunda lista, en el mismo orden que las variables.

<!--en:9bc10387-->
En NNX, `nnx.state(net, nnx.Param)` ofrece una vista plana que proporciona cada array junto con su ruta. Los parámetros no almacenan sus gradientes. La función `nnx.grad` los devuelve en un segundo árbol de estado con las mismas rutas.

<!--en:86982b1a-->
Este MLP residual contiene en total 12 tensores de parámetros. A continuación examinamos el recuento total y los cuatro tensores del primer bloque residual:

<!--en:43c38c68-->
Un nombre como `1.body.0.weight` indica la ruta que parte del módulo hijo `1` de `net` (el primer bloque residual), pasa por `body` y su primera capa `0` y llega a `weight` (`net[1].body[0].weight`). En Gluon, `grad_req == 'write'` identifica los parámetros entrenables de este modelo. En PyTorch, las claves de `state_dict()` coinciden aquí con los nombres que devuelve `named_parameters()` porque el modelo no tiene búferes ni parámetros compartidos:

<!--en:cfd24575-->
Una ruta como `sequential_2/residual_block/sequential/dense_1/kernel` enumera los nombres de las capas hasta llegar a `kernel` (`net.layers[1].body.layers[0].kernel`). Los nombres predeterminados de las capas incluyen un contador de creación. Por eso, si las rutas deben coincidir entre distintos scripts, especifique los nombres con argumentos `name=` explícitos. En este modelo, todas las variables son entrenables, por lo que `net.weights` coincide con `net.trainable_weights`:

<!--en:5b687299-->
Una tupla de ruta como `('layers', 1, 'body', 'layers', 0, 'kernel')` refleja el acceso mediante `net.layers[1].body.layers[0].kernel`. Si solo hay parámetros entrenables, `nnx.state(net)` coincide con `nnx.state(net, nnx.Param)`:

<!--en:1e3501e8-->
Todas las utilidades del framework recorren el mismo árbol de estado siguiendo estas rutas. La igualdad anterior se cumple solo porque, en este MLP residual, todos los tensores son entrenables. No todas las capas tienen esa propiedad.

<!--en:3cef9221-->
### Parámetros y búferes

<!--en:d6a5287e-->
Supongamos que un modelo estandariza sus entradas con la media y la desviación estándar de cada característica, calculadas una sola vez a partir del conjunto de entrenamiento. Debemos guardar estas estadísticas en los checkpoints (sin ellas, las predicciones durante la inferencia serían incorrectas) y transferirlas a la GPU junto con los pesos. Sin embargo, el optimizador no debe actualizarlas *nunca* mediante descenso de gradiente, pues son estadísticas de los datos y no pesos aprendidos. Guardarlas como atributos ordinarios de Python no sirve porque se omiten al recorrer el árbol de módulos (:numref:`sec_model_construction`). La normalización por lotes (en inglés, batch normalization) (:numref:`sec_batch_norm`, :cite:`Ioffe.Szegedy.2015`) utiliza el mismo tipo de estado. Sus medias y varianzas móviles se actualizan en las pasadas hacia adelante durante el entrenamiento y se aplican durante la inferencia.

<!--en:506c29b7-->
Estos tensores persistentes y no entrenables suelen llamarse *búferes*. Todos los frameworks permiten registrarlos para incluirlos en los checkpoints y transferirlos con el modelo al cambiar de dispositivo. Los optimizadores los omiten. Para decidir cómo tratar cada tensor de una capa, distinguimos tres casos. Lo registramos como *parámetro* si el optimizador debe actualizarlo. Lo registramos como *búfer* si debe guardarse en los checkpoints y transferirse con el modelo sin que haga falta calcular su gradiente. Lo mantenemos como variable local ordinaria si solo se necesita durante una pasada hacia adelante y la correspondiente pasada hacia atrás. Un ejemplo son las activaciones intermedias que se almacenan en caché para la retropropagación, como vimos en la :numref:`sec_backprop`. Las constantes de la arquitectura, como las anchuras de las capas, siguen siendo atributos ordinarios de Python. La :numref:`tab_bg_tensor_kinds` reúne estas reglas para consultarlas más adelante.

<!--en:b2e86ac2-->
:Los cuatro tipos de valores de una capa y qué ocurre con cada uno cuando el optimizador actualiza el modelo, se guarda un checkpoint o se cambia de dispositivo.

<!--en:60ea31b7-->
| Tipo | Ejemplo | ¿Lo actualiza el optimizador? | ¿Se guarda en los checkpoints? | ¿Se transfiere con el modelo? |

<!--en:4fbfdd09-->
| parámetro | pesos, sesgos | sí | sí | sí |

<!--en:0459e847-->
| búfer | estadísticas de entrada, medias móviles de BatchNorm | no | sí | sí |

<!--en:47a5e7b8-->
| atributo ordinario | anchuras de las capas | no | no | no |

<!--en:cc581807-->
| variable local | activaciones intermedias | no | no | no |

<!--en:c8a72812-->
Como ejemplo, construimos un módulo `Standardizer` que normaliza sus entradas antes de aplicar una capa lineal. Para ello utiliza la media y la desviación estándar calculadas de antemano para cada característica.

<!--en:406e90ea-->
`gluon.Constant` registra un `Parameter` con `grad_req='null'`.

<!--en:e22e9762-->
`self.register_buffer(name, tensor)` registra un búfer no entrenable.

<!--en:0341451a-->
`self.add_weight(..., trainable=False)` registra una variable no entrenable.

<!--en:e716533b-->
Definir una subclase de `nnx.Variable` (aquí, `class Buffer(nnx.Variable)`) permite distinguir los búferes de los parámetros de tipo `nnx.Param`.

<!--en:a1f62349-->
Al comparar el estado entrenable con el no entrenable, confirmamos que los checkpoints incluyen los cuatro tensores y que el optimizador solo actualiza los pesos y el sesgo de la capa lineal:

<!--en:6a84e3c8-->
Además de regir el guardado de checkpoints y la optimización, el registro determina qué tensores se procesan en las operaciones sobre el modelo completo. Tanto la conversión de tipos de datos (:numref:`sec_numerics`) como las transferencias a la GPU (:numref:`sec_use_gpu`) recorren el mismo árbol de estado. La primera convierte los parámetros y los búferes, y las segundas los trasladan a la GPU. Ambas operaciones omiten los atributos ordinarios sin registrar.

<!--en:bb77a0cb-->
## Memoria de entrenamiento

<!--en:bfae2228-->
### Bytes por parámetro

<!--en:d092542b-->
¿Cuánta memoria necesitamos para entrenar el MLP residual? Si solo consideramos el estado del modelo y del optimizador, por cada parámetro contamos el peso, su gradiente y el estado que el optimizador conserve para ese parámetro. El SGD con minilotes, en su forma básica, no conserva estado entre pasos. En punto flotante de 32 bits (fp32, 4 bytes por número), el peso y su gradiente ocupan juntos 8 bytes por parámetro. Por cada tensor de parámetros, Adam añade dos tensores en fp32 de la misma forma. Uno guarda la media móvil exponencial del gradiente y el otro, la del gradiente al cuadrado. Como casi todas las ejecuciones de entrenamiento a gran escala usan Adam o una variante muy similar, en la práctica la memoria de referencia es de 16 bytes por parámetro:

<!--en:86093fbf-->
| Estado de entrenamiento | Precisión | Bytes por parámetro |

<!--en:39040850-->
| Pesos | fp32 | 4 |

<!--en:70fae526-->
| Gradientes | fp32 | 4 |

<!--en:409651a0-->
| Media móvil de los gradientes en Adam | fp32 | 4 |

<!--en:f1717012-->
| Media móvil de los cuadrados de los gradientes en Adam | fp32 | 4 |

<!--en:21a418b7-->
| Total | | 16 |

<!--en:aaf2653c-->
Estos 16 bytes por parámetro constituyen un límite inferior estricto. Quedan por contar las *activaciones* intermedias que guardamos durante la pasada hacia adelante para la retropropagación. La memoria que ocupan aumenta con el tamaño del lote y la longitud de la secuencia. También quedan fuera del cálculo las áreas de trabajo temporales de los kernels y la memoria que se desaprovecha por la fragmentación de los bloques que reserva el asignador. En la :numref:`sec_use_gpu` medimos estos efectos directamente en una GPU. Para el MLP residual, la memoria de referencia se calcula así:

<!--en:e83de5d8-->
Podemos comprobar el recuento a mano. La capa de entrada aporta $20 \times 64 + 64 = 1344$ parámetros, cada bloque residual aporta $2 \times (64 \times 64 + 64) = 8320$ y la capa de salida añade $64 \times 10 + 10 = 650$. En total son 18 634 parámetros. La cifra de la tabla para el estado del optimizador Adam corresponde a memoria real. Adam la reserva tensor por tensor y ocupa el equivalente a dos copias adicionales del modelo completo:

<!--en:496fc5b7-->
En Gluon, `Trainer` conserva este estado y no ofrece un método público para recorrerlo. Al actualizar cada parámetro por primera vez, la rutina de actualización crea dos arrays de ceros con la misma forma que el peso. Sí ofrece el método `save_states` para serializar ese estado. Aparte de una pequeña sobrecarga del formato, el archivo contiene las dos medias móviles de Adam. Ocupan 8 bytes por parámetro, el equivalente a dos copias adicionales del modelo.

<!--en:e77e1c59-->
`Adam` reserva memoria para los dos momentos de cada parámetro en la primera llamada a `step()` que lo actualiza.

<!--en:94e00082-->
En Keras, `Adam` reserva memoria para los dos momentos de cada peso en la primera llamada a `apply_gradients`.

<!--en:9772a5b2-->
`nnx.Optimizer` reserva memoria para ambos momentos al construirse, antes de la primera actualización.

<!--en:9d83423d-->
Para este pequeño MLP, la memoria de referencia es de apenas 0.28 MiB. Por eso la memoria apenas nos preocupó en los capítulos anteriores. Si aplicamos el mismo cálculo a un modelo de 8000 millones de parámetros, el mínimo llega a 128 GB, sea cual sea el tamaño del lote. Cabría esperar que el entrenamiento con *precisión mixta* de 16 bits (:numref:`sec_numerics`) redujera a la mitad ese mínimo de memoria estática. Sin embargo, el mínimo se mantiene. En precisión mixta se conservan en fp32 tanto las copias maestras de los pesos como los momentos de Adam para que las actualizaciones muy pequeñas no se pierdan por redondeo :cite:`Micikevicius.Narang.Alben.ea.2018`. Para la pasada hacia adelante, los pesos se convierten de fp32 a 16 bits a partir de las copias maestras.

<!--en:fcc3daab-->
### Recuento de parámetros sin reserva de memoria

<!--en:1d1d7bd4-->
En todos los recuentos anteriores examinamos tensores para los que ya se había reservado memoria. Para un modelo de 8000 millones de parámetros, conviene invertir el orden. Comprobar si caben 32 GB de pesos en la RAM no debería exigir que primero reservemos esos 32 GB. Por fortuna, para contar los parámetros basta con conocer sus formas y tipos de datos. Los argumentos del constructor determinan por completo ambos datos. Consideremos la proyección de salida de Llama 3 8B. A partir de un estado oculto de dimensión 4096, produce un logit para cada uno de los 128 256 *tokens* del vocabulario. Su matriz de pesos tiene $4096 \times 128{,}256 = 525{,}336{,}576$ elementos (2.1 GB en fp32). A continuación creamos una instancia de esta capa y contamos sus parámetros sin reservar memoria para ellos.

<!--en:d8fe077c-->
Al construir una capa `Dense` con `in_units`, la capa registra de inmediato las formas de sus parámetros, pero solo reserva memoria cuando se ejecuta `initialize()`:

<!--en:0a21df63-->
Al construir un módulo dentro de `with torch.device('meta'):`, se crean tensores *meta* que conservan las formas y los tipos de datos sin reservar memoria para sus valores:

<!--en:32b688e3-->
Mientras la capa `Dense` siga sin construir, Keras no reserva memoria para sus variables. La forma de la matriz de pesos, `(inputs, units)`, se deduce directamente de la anchura de la entrada y de `head.units`:

<!--en:c7b5488b-->
`nnx.eval_shape` registra las operaciones del constructor de forma abstracta y devuelve un árbol cuyas hojas son objetos `jax.ShapeDtypeStruct` con las formas y los tipos de datos, sin reservar memoria para ningún array:

<!--en:fe93aee7-->
Para materializar un modelo del dispositivo meta sin dedicar tiempo a una inicialización aleatoria antes de cargar un checkpoint, llamamos primero a `to_empty(device=...)` y después a `load_state_dict`:

<!--en:ee1b0f35-->
Con la misma inspección abstracta de todas las capas de un modelo de 8000 millones de parámetros, obtenemos tanto el número exacto de parámetros (8000 millones) como el mínimo de memoria para el entrenamiento (128 GB), sin reservar un solo byte para los tensores.

<!--en:a842436e-->
## Parámetros compartidos y congelados

<!--en:e7b27be3-->
### Parámetros vinculados

<!--en:e080ed5f-->
Un mismo tensor de parámetros puede desempeñar varias funciones en una red. El ejemplo clásico se encuentra en el modelado del lenguaje (:numref:`sec_language-model`), donde un modelo lee tokens de un vocabulario $V$ y predice el siguiente token. El *embedding* de entrada es una tabla de consulta de $|V| \times d$ cuya fila $v^\textrm{th}$ contiene la representación de dimensión $d$ del token $v$. A su vez, el cabezal de salida proyecta un estado oculto de dimensión $d$ para obtener $|V|$ logits, uno por token. Para ello utiliza otra tabla de $|V| \times d$ con la misma geometría y el mismo significado. *Vincular* ambas capas a una sola matriz de pesos compartida elimina $|V| \times d$ parámetros y suele mejorar la generalización :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`. Es natural que los tokens intercambiables en la entrada reciban puntuaciones similares en la salida. La vinculación de pesos impone una misma geometría para representar los tokens en ambos usos. El ahorro de memoria puede ser considerable. En GPT-2 small :cite:`Radford.Wu.Child.ea.2019`, la tabla vinculada de $50257 \times 768$ contiene unos 38.6 millones de los 124 millones de parámetros del modelo, casi un tercio de toda la red.

<!--en:28cd6960-->
![Una misma matriz de pesos W se utiliza en dos puntos de llamada. El embedding selecciona una fila según el identificador del token y el cabezal de salida multiplica el estado oculto por la transpuesta de W para producir los logits. Al vincular los pesos, ambos puntos de llamada hacen referencia al mismo tensor, por lo que los gradientes de ambos usos se acumulan en un solo lugar.](../img/bg-weight-tying.svg)

<!--en:cb8eb939-->
La :numref:`fig_bg_weight-tying` muestra los dos puntos de llamada. Para comprobar cómo funciona la vinculación, usamos un modelo de lenguaje en miniatura, `ToyLM`, con un vocabulario de 100 tokens y una capa oculta de anchura $d = 16$.

<!--en:0e2a3b98-->
Como Gluon almacena los pesos de `Dense` con la forma `(outputs, inputs)`, los pesos de `head` y `emb` tienen exactamente la misma forma $(|V|, d)$. Con `share_parameters`, ambos nombres pasan a designar un único objeto `Parameter`:

<!--en:75eb7faf-->
Con la asignación `self.head.weight = self.emb.weight`, los pesos de ambas capas hacen referencia al mismo tensor `nn.Parameter`:

<!--en:40bf8159-->
Una capa ligera `TiedHead` multiplica los estados ocultos por `tf.transpose(self.emb.embeddings)` sin crear una segunda variable:

<!--en:b702d691-->
`nnx.Embed.attend(h)` proyecta los estados ocultos directamente con la transpuesta de la tabla de embeddings de `self.emb`:

<!--en:52edd459-->
¿Se cuenta la matriz compartida una vez o dos? Comparemos el modelo con pesos vinculados con una versión sin vinculación de pesos.

<!--en:48908716-->
`collect_params()` devuelve los dos nombres que apuntan al mismo objeto `Parameter`. Si eliminamos los duplicados según `id(p)`, como hace `Trainer` internamente, contamos la tabla una sola vez:

<!--en:fdb45b9a-->
El modelo con pesos vinculados tiene $1600 + 272 = 1872$ parámetros entre la tabla de embeddings y la capa del cuerpo del modelo. La versión sin vinculación de pesos añade una segunda tabla de $100 \times 16$ y alcanza un total de 3472 parámetros.

<!--en:e6c3ce55-->
Tanto `collect_params()` como `state_dict()` conservan las dos claves (`emb.weight` y `head.weight`), que apuntan a la misma zona de memoria. En PyTorch, `named_parameters()` incluye el tensor compartido una sola vez, como muestra la salida siguiente:

<!--en:be63bf18-->
¿Qué ocurre durante la retropropagación cuando se usa un tensor dos veces? Por la regla de la cadena para funciones de varias variables, cada punto de llamada aporta un término al gradiente del tensor compartido. El gradiente es la suma de ambos términos. Denotemos por $\mathbf{W}_\textrm{emb}$ y $\mathbf{W}_\textrm{head}$ las dos tablas del modelo sin vinculación de pesos. Si inicializamos ambas con los mismos valores que la matriz vinculada $\mathbf{W}$, los dos modelos calculan exactamente la misma función y se cumple la igualdad

<!--en:e69cbd33-->
Para comprobar numéricamente esta identidad, copiamos los pesos vinculados en el modelo sin vinculación de pesos y comparamos los gradientes que obtenemos con el mismo lote:

<!--en:47020512-->
### Parámetros congelados

<!--en:98d5332c-->
Al aplicar un ajuste fino (en inglés, fine-tuning) a una red preentrenada para una tarea nueva (:numref:`sec_fine_tuning`), una estrategia habitual consiste en mantener fija la red troncal preentrenada (en inglés, backbone) y entrenar solo un cabezal de salida nuevo. Así se reducen considerablemente tanto la cantidad de datos que se necesitan como la memoria que ocupa el optimizador. Impedir que los parámetros se actualicen mediante gradientes se denomina *congelación* (en inglés, freezing). A continuación congelamos todas las capas de un nuevo MLP residual excepto el cabezal de salida. Solo quedan 650 parámetros entrenables de un total de 18 634.

<!--en:e6889522-->
`finetune[:-1].setattr('grad_req', 'null')` desactiva el cálculo de gradientes en todo el subárbol de la red troncal:

<!--en:9c44c289-->
Al establecer `p.requires_grad = False` en los parámetros de la red troncal, los excluimos de la acumulación de gradientes:

<!--en:75c4e510-->
Al establecer `layer.trainable = False`, las variables de la capa pasan de `trainable_weights` a `non_trainable_weights`:

<!--en:6c733ce8-->
En NNX, el filtro `trainable` selecciona el cabezal de salida (`layers[3]`). Pasamos ese filtro tanto a `nnx.grad` como a `nnx.Optimizer(..., wrt=trainable)`:

<!--en:bcc5d4e7-->
Ahora, un paso de Adam debería actualizar solo el cabezal de salida y dejar intactas todas las capas anteriores. Comparamos el valor de cada parámetro antes y después del paso.

<!--en:155034f3-->
Solo cambiaron la matriz de pesos y el sesgo del cabezal de salida. El optimizador solo reservó memoria para los momentos de Adam correspondientes a esos 650 parámetros entrenables. Al congelar parámetros, dos problemas pueden pasar inadvertidos porque ninguno provoca un error. El primero es que congelar un parámetro *no* libera la memoria ya reservada para el estado del optimizador. Si configuramos Adam para todos los parámetros y damos un paso, el optimizador conserva 8 bytes por parámetro para los momentos, incluso en las capas que congelemos después. Este costo es insignificante con 18 634 parámetros, pero resulta considerable con 8000 millones, como veremos en los ejercicios.

<!--en:91a3b37f-->
El segundo detalle es aún más fácil de pasar por alto. La congelación bloquea los gradientes de los parámetros, pero parte del estado de una capa cambia *sin* gradientes. En particular, la normalización por lotes (:numref:`sec_batch_norm`) actualiza la media y la varianza móviles durante la *pasada hacia adelante* siempre que la capa esté en modo de entrenamiento. El optimizador no interviene en esta actualización. Por tanto, depende del framework que las estadísticas móviles de una capa BatchNorm también queden fijas al congelar sus pesos entrenables. A continuación pasamos un lote de valores desplazados por una capa BatchNorm congelada en modo de entrenamiento. Sin dar ningún paso con el optimizador, comprobamos si cambia la media móvil.

<!--en:a5d3cf4b-->
La media móvil cambió. Desactivar el cálculo de gradientes para los parámetros (`grad_req='null'`) y poner la capa en modo de evaluación (`use_global_stats=True`) son dos operaciones independientes. Para mantener fija una capa BatchNorm durante el ajuste fino, se necesitan ambas.

<!--en:3635bd34-->
La media móvil cambió. Desactivar el cálculo de gradientes para los parámetros (`requires_grad=False`) y poner la capa en modo de evaluación (`bn.eval()`) son dos operaciones independientes. Para mantener fija una capa BatchNorm durante el ajuste fino, se necesitan ambas.

<!--en:e9f18f51-->
La media móvil cambió. Excluir los parámetros del cálculo de gradientes mediante un filtro de `nnx.Param` y poner la capa en modo de evaluación (`use_running_average=True`) son dos operaciones independientes. Para mantener fija una capa BatchNorm durante el ajuste fino, se necesitan ambas.

<!--en:b8eb9763-->
Keras trata `BatchNormalization` como un caso especial. Al establecer `bn.trainable = False`, la capa también pasa a usar sus estadísticas móviles en modo de inferencia. En otras capas con estado, como las de dropout, `trainable` y `training=False` se configuran de forma independiente.

<!--en:45cd7ff3-->
El framework proporcionó los valores iniciales de todos los parámetros que examinamos en esta sección, tanto los vinculados como los congelados y los promediados. En la próxima sección veremos cómo se eligen esos valores y cómo controlar la inicialización en todo el árbol de módulos.

<!--en:30ac03ff-->
## Resumen

<!--en:3f7df26c-->
El estado persistente de un modelo forma un árbol de tensores con nombre. El registro determina qué operaciones del framework tienen en cuenta cada tensor. Los optimizadores actualizan los *parámetros*. Los checkpoints y las transferencias entre dispositivos incluyen también los *búferes* (tensores persistentes sin gradientes, como los que almacenan las estadísticas móviles). Los atributos sin registrar se omiten sin aviso. Al entrenar con Adam en fp32, los pesos, los gradientes y los dos momentos de Adam ocupan en conjunto 16 bytes por parámetro. Para un modelo de 8000 millones de parámetros, la memoria de referencia es de 128 GB antes de contar las activaciones. La inspección abstracta de las formas permite calcular la memoria necesaria sin reservarla. Con la vinculación de pesos, un mismo tensor cumple varias funciones. Se cuenta una sola vez y recibe la suma de los gradientes de todos los puntos de llamada. Al congelar parámetros, dejan de actualizarse por gradiente, pero se conserva el estado que el optimizador ya había creado para ellos. Además, BatchNorm puede seguir actualizando sus estadísticas móviles durante la pasada hacia adelante.

<!--en:2294243a-->
## Ejercicios

<!--en:9935faae-->
1. [code] **Estadísticas móviles.** Para este ejercicio basta con conocer la siguiente regla de actualización de la capa de normalización por lotes de la :numref:`sec_batch_norm`. En modo de entrenamiento, la capa normaliza los datos con la media $\hat{\boldsymbol{\mu}}_\mathcal{B}$ y la varianza del minilote. En cada paso de entrenamiento, la media móvil $\bar{\boldsymbol{\mu}}$ se actualiza según la regla

   $$\bar{\boldsymbol{\mu}} \leftarrow \rho\, \bar{\boldsymbol{\mu}} + (1 - \rho)\, \hat{\boldsymbol{\mu}}_\mathcal{B}.$$

    1. Una capa recién creada parte de $\bar{\boldsymbol{\mu}} = \mathbf{0}$. Prediga el valor de $\bar{\boldsymbol{\mu}}$ después de que la capa procese $k$ lotes en modo de entrenamiento. En cada minilote, la media de cada característica es 3. Compruebe la predicción para $k = 1, 5, 20$ con una capa recién creada para 4 características, sin dar ningún paso con el optimizador. Deduzca de los resultados el valor de $\rho$ que usa la capa por defecto.
    1. Suponga que registra $\bar{\boldsymbol{\mu}}$ como parámetro entrenable y elimina la actualización anterior. ¿Qué gradiente recibe $\bar{\boldsymbol{\mu}}$ de la pérdida de entrenamiento? ¿Cómo se comparan entonces la pérdida de entrenamiento y la exactitud en la evaluación con las de un modelo sin modificar?
    1. Encuentre una pérdida cuya única variable sea $\bar{\boldsymbol{\mu}}$ y para la cual un paso de gradiente con tasa de aprendizaje $\eta$ en cada minilote reproduzca la actualización eliminada. Indique qué valor de $\eta$ corresponde a $\rho$.

<!--en:525b1351-->
2. [code] **Huella de memoria.** Escriba una función auxiliar que indique, para cada bloque de primer nivel de `net`, cuántos elementos contienen en total sus tensores de estado y cuántos bytes requiere entrenar todos sus parámetros con Adam en fp32.
    1. ¿Qué bloque ocupa más memoria? ¿Con qué anchura de salida ocuparía la capa de salida más memoria que un bloque residual?
    1. Inserte entre los dos bloques residuales una capa de normalización por lotes que actúe sobre las 64 características ocultas. Amplíe la función auxiliar para que contabilice correctamente la memoria que ocupan las estadísticas móviles de la capa. Indique cuántos bytes por elemento corresponden a cada bloque. ¿Qué bloques representan un porcentaje mayor del total de bytes que del total de elementos? ¿En cuáles ocurre lo contrario? Explique ambos casos.

<!--en:31348f9f-->
3. [code] **Vinculación de pesos y congelación.** Considere el modelo `ToyLM` con pesos vinculados de esta sección.
    1. Establezca `lm.emb.weight.grad_req = 'null'`. ¿Qué ocurrió con el cabezal? ¿Cuántos parámetros entrenables quedan? ¿Qué muestra este resultado sobre la interacción entre la vinculación de pesos y la congelación?
    1. A partir de los valores de `lm`, construya un modelo cuyo embedding se mantenga fijo mientras el cabezal se adapta. Verifique ambas propiedades después de un paso del optimizador. ¿Cuántos parámetros almacena el modelo y cuántos entrena en comparación con un `lm` en el que todos los parámetros son entrenables?

<!--en:17323102-->
3. [code] **Vinculación de pesos y congelación.** Considere el modelo `ToyLM` con pesos vinculados de esta sección.
    1. Congele `lm.emb.weight` sin modificar directamente `lm.head`. ¿Cuántos parámetros entrenables quedan? ¿Qué muestra este resultado sobre la interacción entre la vinculación de pesos y la congelación?
    1. A partir de los valores de `lm`, construya un modelo cuyo embedding se mantenga fijo mientras el cabezal se adapta. Verifique ambas propiedades después de un paso del optimizador. ¿Cuántos parámetros almacena el modelo y cuántos entrena en comparación con un `lm` en el que todos los parámetros son entrenables?

<!--en:8a32b50c-->
3. [code] **Vinculación de pesos y congelación.** Considere el modelo `ToyLM` con pesos vinculados de esta sección.
    1. Establezca `lm.emb.trainable = False` sin modificar directamente `lm.head`. ¿Cuántos parámetros entrenables quedan? ¿Puede seguir adaptándose el cabezal? ¿Qué muestra este resultado sobre la interacción entre la vinculación de pesos y la congelación?
    1. A partir de los valores de `lm`, construya un modelo cuyo embedding se mantenga fijo mientras el cabezal se adapta. Verifique ambas propiedades después de un paso del optimizador. ¿Cuántos parámetros almacena el modelo y cuántos entrena en comparación con un `lm` en el que todos los parámetros son entrenables?

<!--en:e0ec51bf-->
3. [code] **Vinculación de pesos y congelación.** Considere el modelo `ToyLM` con pesos vinculados de esta sección.
    1. Excluya la tabla de embeddings del filtro que selecciona los parámetros entrenables, por ejemplo, con `nnx.All(nnx.Param, nnx.Not(nnx.PathContains('emb')))`. Pase el filtro a `nnx.grad` y a `nnx.Optimizer`. ¿Cuántos parámetros se entrenan? ¿Puede seguir adaptándose el cabezal? ¿Qué muestra este resultado sobre la interacción entre la vinculación de pesos y la congelación?
    1. A partir de los valores de `lm`, construya un modelo cuyo embedding se mantenga fijo mientras el cabezal se adapta. Verifique ambas propiedades después de una actualización. ¿Cuántos parámetros almacena el modelo y cuántos entrena en comparación con un `lm` en el que todos los parámetros son entrenables?

<!--en:10da8964-->
4. **Memoria para el ajuste fino.** Un modelo de lenguaje tiene 8000 millones de parámetros. Su capa de salida es una matriz de $4096 \times 128{,}256$ que no está vinculada al embedding. Todo el estado se almacena en fp32 y el optimizador es Adam.
    1. ¿Cuántos bytes ocupan los pesos, los gradientes y las medias móviles de Adam cuando se entrenan todos los parámetros? ¿A la capacidad de cuántas GPU de 80 GB equivale ese estado por sí solo?
    1. Congele todos los parámetros excepto los de la capa de salida y construya el optimizador solo con los parámetros de esa capa. ¿Cuántos bytes ocupa ahora el estado persistente? ¿Cabe en una sola GPU de 80 GB?
    1. Suponga ahora que construyó el optimizador con todos los parámetros, dio un paso con él antes de la congelación y lo conservó después. ¿Cuántos bytes siguen ocupados por los tensores? ¿Sigue cabiendo ese estado en una sola GPU de 80 GB?

<!--en:933ea121-->
[Discusiones](https://d2l.discourse.group/t/36753)

<!--en:05d8b31f-->
Parámetros, estado y memoria<br>**el árbol de estado · parámetros entrenables frente a búferes · mínimo de 16 B por parámetro con Adam · vinculación de pesos · congelación de parámetros**

<!--en:eed1a964-->
::: {.slide title="Por qué un modelo de 8000 millones de parámetros necesita 128 GB antes de procesar un lote de tamaño 1"}

<!--en:bb0d7688-->
[Presupuesto de memoria del sistema]{.kicker}

<!--en:131071cd-->
- **Memoria equivalente a cuatro copias de los pesos en precisión completa ($16\text{ B/param}$):** Al entrenar con Adam en `fp32`, se almacenan los pesos $\mathbf{w}$ ($4\text{ B}$), los gradientes $\mathbf{g}$ ($4\text{ B}$), el primer momento $\mathbf{m}$ ($4\text{ B}$) y el segundo momento $\mathbf{v}$ ($4\text{ B}$).

<!--en:9050b697-->
- **Memoria estática mínima para 8000 millones de parámetros:** $8 \times 10^9 \times 16\text{ B} = 128\text{ GB}$. Esta cantidad supera la memoria de una GPU de `80 GB` incluso antes de cargar el primer lote de entrada.

<!--en:1412900b-->
- **Por qué importa conocer el árbol de estado:** Para calcular la memoria necesaria, guardar checkpoints y congelar capas, hay que tener en cuenta cada tensor del árbol.

<!--en:878e63b4-->
::: {.slide title="Ejemplo a lo largo del capítulo: un MLP residual de dos bloques"}

<!--en:3332c652-->
[Construcción del árbol de estado]{.kicker}

<!--en:fc97bf03-->
- Se examina cómo se recorre el estado de un MLP residual compacto ($20 \to 64 \to \text{ two } 64\text{-wide residual blocks } \to 10$) con 6 capas lineales y 12 tensores de parámetros:

<!--en:6b8d577e-->
::: {.slide title="Acceso a los parámetros por su ruta en el árbol de estado" except="tensorflow"}

<!--en:6a04f6f8-->
[Recorrido del árbol]{.kicker}

<!--en:a0b8cca7-->
- Un iterador recorre todo el árbol y devuelve cada hoja junto con su ruta:

<!--en:4b5543d5-->
::: {.slide title="Acceso a los parámetros por su ruta en el árbol de estado" only="tensorflow"}

<!--en:6a04f6f8-2-->
[Recorrido del árbol]{.kicker}

<!--en:a0b8cca7-2-->
- Un iterador recorre todo el árbol y devuelve cada hoja junto con su ruta:

<!--en:0fe480ac-->
::: {.slide title="Clasificación de los tensores de una capa en tres categorías"}

<!--en:a7113e9f-->
[Parámetros frente a búferes]{.kicker}

<!--en:5f95cc59-->
- **Parámetros:** El optimizador actualiza los pesos y los sesgos con el gradiente ($\mathbf{W}, \mathbf{b}, \mathbf{g}$, respectivamente). Los parámetros se guardan en los checkpoints y se transfieren a las GPU.

<!--en:352f0bd8-->
- **Búferes registrados:** El optimizador los omite, pero se guardan en los checkpoints y se transfieren o cambian de tipo junto con el modelo ($\boldsymbol{\mu}, \boldsymbol{\sigma}$ por característica, estadísticas móviles de BatchNorm).

<!--en:6fcd6476-->
- **Atributos ordinarios:** Se omiten al guardar checkpoints y al cambiar de dispositivo. Nunca guardar tensores persistentes como atributos ordinarios de Python.

<!--en:58e03158-->
::: {.slide title="Registro de búferes no entrenables en una capa de estandarización"}

<!--en:02fa69c4-->
[Búferes en el código]{.kicker}

<!--en:b898cd1a-->
- Una capa `Standardizer` registra las estadísticas $\boldsymbol{\mu}$ y $\boldsymbol{\sigma}$ del conjunto de entrenamiento como búferes no entrenables.

<!--en:01fa7488-->
::: {.slide title="Capa de estandarización con dos búferes"}

<!--en:02fa69c4-2-->
[Búferes en el código]{.kicker}

<!--en:75c2624b-->
::: {.slide title="Los checkpoints incluyen los búferes y los optimizadores los omiten"}

<!--en:45954bfc-->
[Filtrado del árbol de estado]{.kicker}

<!--en:b6a4ccbc-->
- Al comparar el árbol de estado completo con los parámetros entrenables, se comprueba que `mean` y `std` se guardan en disco y se transfieren a la GPU, mientras que el optimizador solo actualiza `weight` y `bias`:

<!--en:accf2b96-->
::: {.slide title="Recuento de parámetros y bytes en el MLP residual"}

<!--en:692a63b4-->
[Cálculo de la memoria necesaria]{.kicker}

<!--en:ee8c291c-->
El número de parámetros del MLP residual se puede comprobar con las fórmulas de cada capa. Para convertirlo en bytes, se aplica la regla de 16 bytes por parámetro para Adam en `fp32`:

<!--en:07c7fb3a-->
| Grupo de capas | Fórmula del número de parámetros ($W + b$) | Número de parámetros | Estado de entrenamiento con Adam en `fp32` ($16\text{ B/param}$) |

<!--en:50543dff-->
| **Capa de entrada (`0`)** | $20 \times 64 + 64$ | $1{,}344$ | $21{,}504\text{ B}$ |

<!--en:3411905a-->
| **Bloques residuales (`1`, `2`)** | $2 \times [2 \times (64 \times 64 + 64)]$ | $16{,}640$ | $266{,}240\text{ B}$ |

<!--en:efe3eef9-->
| **Cabezal de salida (`3`)** | $64 \times 10 + 10$ | $650$ | $10{,}400\text{ B}$ |

<!--en:b3fdb72e-->
| **Total de la red** | **12 tensores de parámetros** | **$18{,}634$** | **$298{,}144\text{ B}$ ($0.28\text{ MiB}$)** |

<!--en:4415c3c7-->
::: {.slide title="Comprobación de que el estado de Adam ocupa el equivalente a dos copias de los pesos" except="jax"}

<!--en:fb200a8b-->
[Reserva de memoria para el estado del optimizador]{.kicker}

<!--en:b95f62bf-->
- Para cada parámetro, Adam mantiene estimaciones móviles del primer y del segundo momento ($\mathbf{m}$ y $\mathbf{v}$). Esto añade $2 \times 18{,}634 = 37{,}268$ valores de punto flotante ($8\text{ B/param}$):

<!--en:815a4e91-->
::: {.slide title="Comprobación de que el estado de Adam ocupa el equivalente a dos copias de los pesos" only="jax"}

<!--en:fb200a8b-2-->
[Reserva de memoria para el estado del optimizador]{.kicker}

<!--en:b95f62bf-2-->
- Para cada parámetro, Adam mantiene estimaciones móviles del primer y del segundo momento ($\mathbf{m}$ y $\mathbf{v}$). Esto añade $2 \times 18{,}634 = 37{,}268$ valores de punto flotante ($8\text{ B/param}$):

<!--en:72fd9a33-->
::: {.slide title="Recuento abstracto de parámetros sin reserva de RAM"}

<!--en:73057fa5-->
[Dispositivos meta y registro de formas]{.kicker}

<!--en:b2739b17-->
- Los frameworks registran la ejecución abstracta de los constructores a partir de las formas y los tipos de datos. Así se cuentan los $525.3\text{M}$ parámetros del cabezal de salida de Llama 3 8B (`2.1 GB`) con **cero bytes** reservados para sus valores:

<!--en:c08dfb44-->
::: {.slide title="Materialización de un modelo del dispositivo meta en el hardware de destino" only="pytorch"}

<!--en:b570816f-->
[Carga de checkpoints sin inicialización innecesaria]{.kicker}

<!--en:3c50e318-->
- Al construir el modelo en `torch.device('meta')` y llamar a `to_empty(device=...)` antes de `load_state_dict`, se evita la inicialización aleatoria innecesaria en la CPU:

<!--en:d92628dd-->
::: {.slide title="Vinculación de pesos: un tensor de parámetros con varias funciones"}

<!--en:9b492fef-->
[Parámetros compartidos]{.kicker}

<!--en:46d7d2f9-->
Los modelos de lenguaje convierten los identificadores de los tokens de entrada en vectores de dimensión $d$ mediante una tabla de embeddings de $|V| \times d$. Después proyectan los vectores finales de dimensión $d$ sobre $|V|$ logits, uno por token, mediante un cabezal de salida de $|V| \times d$:

<!--en:905abeda-->
- **Geometría semántica compartida:** Vincular ambas capas a **un mismo tensor** de $|V| \times d$ impone una representación común de los tokens y elimina $|V| \times d$ parámetros.

<!--en:aa609e04-->
- **Gran ahorro de memoria:** En GPT-2 small ($|V|=50{,}257, d=768$), la tabla vinculada contiene $38.6\text{M}$ de los $124\text{M}$ parámetros del modelo (el $31\%$ del total de la red).

<!--en:63509aeb-->
::: {.slide title="Implementación de la vinculación de pesos en un modelo de lenguaje en miniatura"}

<!--en:bd586db3-->
[Vinculación de pesos en el código]{.kicker}

<!--en:b4f21f95-->
- En `ToyLM` ($|V| = 100, d = 16$), la proyección de salida usa la misma tabla de embeddings que la entrada, por lo que la tabla se almacena una sola vez:

<!--en:8c5021cd-->
::: {.slide title="Recuento de tensores vinculados sin duplicados"}

<!--en:9616e62c-->
[Eliminación de duplicados en el recuento de parámetros]{.kicker}

<!--en:7645d4f3-->
- Al recorrer el árbol se identifica la memoria compartida, de modo que la tabla de embeddings de $100 \times 16 = 1{,}600$ elementos se cuenta una sola vez ($1{,}872$ parámetros con vinculación de pesos frente a $3{,}472$ sin ella):

<!--en:888bb8e1-->
::: {.slide title="Suma de los gradientes de todos los puntos de llamada en un tensor vinculado"}

<!--en:27498137-->
[Regla de la cadena para funciones de varias variables]{.kicker}

<!--en:0d6bafee-->
::: {.slide title="Congelación de parámetros para el aprendizaje por transferencia"}

<!--en:17c30c21-->
[Optimización selectiva]{.kicker}

<!--en:b0151c57-->
Durante el ajuste fino con un conjunto de datos pequeño, se **congelan** los pesos de la red troncal preentrenada y se entrena solo el cabezal de salida ($650$ de los $18{,}634$ parámetros del MLP residual):

<!--en:7176889a-->
::: {.slide title="Tras la congelación, solo se entrena el cabezal" layout="tall-output"}

<!--en:17c30c21-2-->
[Optimización selectiva]{.kicker}

<!--en:5e42eb37-->
::: {.slide title="Dos problemas que pasan inadvertidos al congelar parámetros"}

<!--en:b6d8e59a-->
[Riesgos de la congelación para el sistema]{.kicker}

<!--en:40c60b82-->
- **Problema 1:** Si Adam ya reservó memoria para los momentos de un parámetro ($8\text{ B/param}$), congelarlo no libera esa memoria. Para evitar ese gasto, se construye el optimizador solo con los parámetros que se entrenan.

<!--en:0f1e1ab1-->
- **Problema 2:** En modo de entrenamiento, las capas BatchNorm pueden seguir actualizando los búferes de la media móvil y la varianza móvil durante la pasada hacia adelante, a menos que se cambien al modo de evaluación.

<!--en:788c7409-->
::: {.slide title="Repaso de conceptos: presupuesto de memoria y parámetros compartidos"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:a10993aa-->
Comprobar lo aprendido con el modelo de lenguaje de 8000 millones de parámetros (`fp32`, Adam, cabezal de salida con $4096 \times 128{,}256 \approx 525\text{M}$ parámetros):

<!--en:b616b0f0-->
1. En el modelo de 8000 millones de parámetros, se congela toda la red troncal y se configura Adam solo para el cabezal de salida, que tiene $525\text{M}$ parámetros. ¿Cuánta memoria ocupa el estado persistente en `fp32`? ¿Cabe ese estado en una sola GPU de `80 GB`?

<!--en:11313ecb-->
2. ¿Qué ocurriría si se configurara Adam para los 8000 millones de parámetros, se diera 1 paso de calentamiento y *después* se congelara la red troncal sin volver a crear el optimizador?

<!--en:60d141fa-->
3. Si dos capas comparten una matriz de pesos $\mathbf{W}$ y se congela $\mathbf{W}$ a través de la capa de embedding, ¿puede `self.head` seguir adaptándose?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a4f3296c-->
1. **$\approx 38.3\text{ GB}$ (cabe en una sola GPU de 80 GB):** Los 8000 millones de pesos ocupan $32\text{ GB}$. Los gradientes y los momentos de Adam para el cabezal de $525\text{M}$ parámetros solo ocupan $12 \times 0.525\text{B} = 6.3\text{ GB}$.

<!--en:3779bc16-->
2. **$\approx 98.1\text{ GB}$ (fallo por falta de memoria, OOM, en una GPU de 80 GB):** Adam conserva los $64\text{ GB}$ que reservó para los momentos en el paso 1 ($32\text{ GB weights} + 64\text{ GB moments} + 2.1\text{ GB head grad}$).

<!--en:51587e2b-->
3. **No:** Tanto `self.emb.weight` como `self.head.weight` apuntan al mismo tensor de parámetros. Al congelarlo, los pesos quedan fijos en ambas capas.

<!--en:d2ab6585-->
::: {.slide title="Resumen: parámetros, estado y memoria"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a9ff9a0d-->
- **Parámetros frente a búferes:** Ambos se guardan en los checkpoints y se transfieren a las GPU. Los optimizadores solo actualizan los parámetros entrenables.

<!--en:3d7d486a-->
- **Memoria estática y recuento con dispositivos meta:** El entrenamiento con Adam en `fp32` requiere $16\text{ B/param}$ (`128 GB` para 8000 millones de parámetros). Con los dispositivos meta se calcula el número exacto de bytes sin reservar memoria física para los tensores.

<!--en:52a1af7b-->
- **Vinculación de pesos y congelación:** Cada tensor compartido se cuenta una sola vez y su gradiente es la suma de los gradientes de todos sus usos. Para congelar por completo las capas, hay que excluir sus parámetros del optimizador y pasar las capas BatchNorm al modo de evaluación.
