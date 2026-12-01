<!--en:f44e2bdc-->
# Guardado, carga y pesos preentrenados

<!--en:825598a2-->
Una red neuronal entrenada es sorprendentemente frágil porque solo existe en la memoria del proceso que la entrenó. El proceso puede terminar porque el script llegó al final, se produjo un error, alguien tropezó con el cable de alimentación del servidor o el proveedor interrumpió la instancia de la nube. En cuanto termina el proceso, se pierden todos los pesos aprendidos que no se hayan guardado en disco. Con los modelos sencillos de capítulos anteriores, recuperar el trabajo perdido cuesta unos minutos. A la escala actual, se pueden perder semanas de cálculo y los fallos de hardware son habituales. Durante 54 días de preentrenamiento de Llama 3 405B con hasta 16 384 GPU, Meta registró 419 interrupciones inesperadas, aproximadamente una cada tres horas :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Para completar una ejecución de esa magnitud, es indispensable poder guardar checkpoints y reanudar el entrenamiento a partir de ellos de forma fiable.

<!--en:f165cb98-->
Guardar los pesos tiene otro uso igual de habitual. Podemos compartir los modelos entrenados para que otras personas los usen para inferencia o les apliquen un ajuste fino (en inglés, fine-tuning) sin entrenarlos desde cero (:numref:`sec_fine_tuning`). En ambos casos surgen las mismas preguntas prácticas. ¿Qué debemos guardar exactamente en disco? ¿Qué formatos de archivo se pueden cargar de forma segura? ¿Cómo comprobamos que los pesos corresponden a la arquitectura del modelo?

<!--en:d3955fb7-->
De la :numref:`sec_parameters` se deduce directamente *qué* debemos guardar. Un modelo consta de código y estado. El código define la arquitectura y la pasada hacia adelante (en inglés, forward pass). El *estado* es el conjunto de tensores con nombre, tanto parámetros como búferes, que se obtiene del entrenamiento. Solo serializamos el estado, que asocia cada nombre con su tensor. Para reconstruir el modelo, creamos en el código una instancia de la arquitectura y volvemos a cargar esos tensores. Para reanudar una ejecución de entrenamiento interrumpida necesitamos más información. Además de los pesos del modelo, debemos guardar el estado del optimizador (como los momentos que Adam actualiza en cada paso), los estados de los generadores de números aleatorios, el contador de pasos y la configuración de la arquitectura. Por eso, un checkpoint de entrenamiento ocupa varias veces el espacio de un archivo de pesos para inferencia.

<!--en:33e33be8-->
En esta sección práctica, primero inspeccionamos y serializamos el estado del modelo. Después comparamos los archivos pickle, cuya carga es insegura, con el formato seguro `safetensors`. Creamos un checkpoint de entrenamiento que se guarda de forma atómica y permite reanudar el entrenamiento con resultados idénticos bit a bit. Por último, cargamos los pesos preentrenados de ResNet-50 en una arquitectura modificada y comprobamos los conjuntos de claves ausentes e inesperadas.

<!--en:032e08b7-->
## Estado del modelo

<!--en:3aff9f9c-->
Como un modelo contiene decenas o cientos de tensores, para guardarlo necesitamos almacenar la correspondencia entre nombres y tensores. Cada framework genera esta correspondencia automáticamente al recorrer el árbol de módulos (:numref:`sec_model_construction`). La ruta desde la raíz hasta cada tensor sirve de clave. A continuación inspeccionamos el estado de un perceptrón multicapa (en inglés, multilayer perceptron, MLP) sencillo con una sola capa oculta de 256 unidades.

<!--en:13379995-->
`collect_params()` y `state_dict()` asocian rutas cuyos componentes se separan con puntos (`hidden.weight`, `output.bias`) con los parámetros y búferes correspondientes:

<!--en:28140a0f-->
`net.weights` enumera las variables. Cada una lleva en `path` su ruta en el árbol de capas (`mlp/hidden/kernel`). Indicamos los nombres de forma explícita con `name=` para que las rutas sean deterministas:

<!--en:7118c8dd-->
`nnx.state` devuelve un árbol de estado anidado cuyas claves son las rutas de los atributos de los módulos (`hidden.kernel`, `output.bias`):

<!--en:ab27789a-->
Este diccionario de estado (en inglés, state dictionary) solo registra nombres, formas y valores numéricos. No contiene información sobre la clase `MLP`, las operaciones de la pasada hacia adelante ni la función de activación. Por tanto, para restaurar el modelo necesitamos código Python que reproduzca exactamente los nombres y las formas. Basta con cambiar el nombre de un atributo de `output` a `head` para romper la correspondencia, aunque el modelo siga calculando la misma función. Más adelante veremos cómo detectar y diagnosticar estas discrepancias.

<!--en:6bd7119d-->
## Pickle y safetensors

<!--en:bc7c95d4-->
Si los archivos de checkpoint nunca salen de nuestro disco, basta con casi cualquier formato de serialización. Sin embargo, en cuanto descargamos pesos preentrenados de un repositorio público o aceptamos un checkpoint de otra persona, surge una cuestión de seguridad. ¿Puede ejecutarse código arbitrario en nuestra computadora al cargar ese archivo? Por desgracia, con el formato de serialización predeterminado de Python, la respuesta es sí.

<!--en:9eba8659-->
### Ejecución de código durante la carga

<!--en:fe99b532-->
Lo que guarda el módulo integrado `pickle` de Python va más allá de los datos pasivos. Guarda un programa en código de bytes (en inglés, bytecode) que reconstruye objetos de Python. Al deserializar los objetos, se *ejecuta* ese programa, que puede llamar a cualquier función que se pueda importar. Cualquier clase puede determinar qué ejecuta pickle mediante el método `__reduce__`, que devuelve un objeto invocable y sus argumentos. En el ejemplo siguiente, `Tripwire` se limita a llamar a `print`. Un checkpoint malicioso podría llamar con la misma facilidad a `os.system`.

<!--en:b290ae44-->
NumPy usa `pickle` siempre que guarda objetos de Python de tipos no primitivos. Si se carga el archivo con `allow_pickle=True`, la carga útil se ejecuta de inmediato:

<!--en:1359154e-->
`torch.save` escribe un archivo en formato pickle. Si se carga con `weights_only=False` (el valor predeterminado antes de PyTorch 2.6), la carga útil se ejecuta de inmediato:

<!--en:4fdaaf4c-->
De forma predeterminada, los cargadores rechazan los objetos arbitrarios de Python:

<!--en:f11bf97f-->
`np.load` rechaza los datos en formato pickle a menos que se indique `allow_pickle=True`.

<!--en:9fa910b8-->
`torch.load` usa `weights_only=True` de forma predeterminada desde PyTorch 2.6.

<!--en:8c57456f-->
Los deserializadores restringidos de pickle solo ofrecen protección si sus listas de elementos permitidos están libres de errores. En el pasado, algunas vulnerabilidades permitieron eludir incluso las protecciones de cargadores restringidos reforzados. Un formato de archivo que *no puede* codificar instrucciones ejecutables elimina por diseño toda esa superficie de ataque.

<!--en:99828c52-->
El modo `weights_only` de PyTorch es un ejemplo de cargador restringido.

<!--en:a73e64ff-->
Los archivos de checkpoint nativos de TensorFlow y los archivos `.weights.h5` de Keras no contienen datos en formato pickle. Un archivo `.keras` que guarda el modelo completo puede contener el código de la función de una capa `Lambda`. Keras se niega a ejecutarlo a menos que indiquemos `safe_mode=False`.

<!--en:c4901f55-->
### El formato safetensors

<!--en:792ab894-->
El formato *safetensors* solo almacena datos de tensores en bruto y metadatos. Nunca almacena código. Su estructura binaria consta de solo tres segmentos contiguos (véase la :numref:`fig_bg_safetensors_layout`). El primero contiene un entero de 8 bytes con el byte menos significativo primero (en inglés, little-endian). Ese entero indica la longitud de la cabecera. El segundo contiene una cabecera JSON en UTF-8 que asocia el nombre de cada tensor con su tipo de datos, su forma y sus desplazamientos en bytes. El tercero contiene los búferes de datos en bruto de los tensores, uno a continuación de otro. Al cargar el archivo no se ejecuta ningún código procedente de él. El lector solo valida la cabecera JSON y comprueba que cada intervalo de bytes quede dentro de los límites del archivo. Además, conocer de antemano los desplazamientos exactos permite proyectar el archivo en memoria (`mmap`) y acceder directamente a cualquier tensor sin leer todo el archivo. Por su rapidez y su independencia del framework, safetensors se ha convertido en el formato estándar para distribuir pesos en Hugging Face Hub.

<!--en:7c502263-->
![El archivo safetensors del MLP del ejemplo siguiente se muestra como una sola secuencia de bytes. Primero aparece la longitud de la cabecera, expresada en 8 bytes. Le sigue la cabecera JSON con el tipo de datos, la forma y el intervalo de bytes de cada tensor. Al final aparecen los bytes en bruto de los cuatro tensores, uno tras otro, en el orden de sus nombres. Los desplazamientos que aparecen debajo de los datos delimitan los intervalos registrados en la cabecera.](../img/bg-safetensors-layout.svg)

<!--en:c4a6ee38-->
Guardamos el estado del MLP en `mlp.safetensors`, lo cargamos en un clon recién creado y comprobamos que ambas instancias producen salidas idénticas.

<!--en:7357e40b-->
Al guardar y volver a cargar el estado, recuperamos cada bit con exactitud. Además, como la cabecera está en texto JSON y comienza en una posición fija, basta con la biblioteca estándar de Python para inspeccionar el contenido del archivo:

<!--en:6414a2a1-->
La longitud de cada intervalo es igual al número de elementos del tensor multiplicado por 4 bytes (`F32` = float32). El vector de sesgo de la capa oculta tiene 256 elementos y ocupa los primeros 1024 bytes. La matriz de pesos de esa capa tiene $256 \times 20 = 5{,}120$ elementos y ocupa los siguientes 20 480 bytes. Cada bloque empieza justo donde termina el anterior. Solo hay datos de tensores, sin código oculto.

<!--en:ab229a0a-->
Para guardar checkpoints temporales de uso privado en su propia computadora, los formatos nativos del framework son perfectamente adecuados. Siempre que los pesos crucen un límite de confianza, como ocurre al publicarlos para que otros los usen o al descargarlos de la web, utilice un formato sin código como safetensors junto con una suma de comprobación criptográfica. Así, quienes reciban los pesos podrán verificar su integridad.

<!--en:60bb8bfd-->
## Checkpoints de entrenamiento

<!--en:0f008482-->
Un archivo que solo contiene los pesos basta para la inferencia, pero *no* para reanudar el entrenamiento. La razón es que la optimización depende del estado que el optimizador conserva de un paso al siguiente. La mayoría de las ejecuciones de entrenamiento de modelos de aprendizaje profundo emplean hoy *Adam* (:numref:`sec_adam`). Para cada parámetro, Adam mantiene dos medias móviles (:numref:`sec_parameters`): $\mathbf{m}$ para el gradiente $\mathbf{g}$ y $\mathbf{v}$ para su cuadrado elemento a elemento $\mathbf{g} \odot \mathbf{g}$. Adam actualiza cada parámetro en sentido opuesto al gradiente suavizado y reduce el tamaño del paso en las componentes donde los gradientes recientes han sido grandes:

<!--en:8efaf481-->
Aquí, $\eta$ es la tasa de aprendizaje y $\epsilon$ es una constante pequeña (por lo general, $10^{-8}$). La división y la raíz cuadrada se aplican elemento a elemento. Los acentos circunflejos indican que se han aplicado los factores de corrección de sesgo que compensan la inicialización en cero (véase su deducción en la :numref:`sec_adam`). Lo esencial es que $\mathbf{m}$ y $\mathbf{v}$ conservan el historial de la optimización. Si los descartamos, Adam se comporta como si acabáramos de empezar el entrenamiento desde cero.

<!--en:aee1de8b-->
Un checkpoint que permite reanudar el entrenamiento reúne cinco componentes (:numref:`fig_bg_checkpoint_contents`): (1) el estado del modelo (parámetros y búferes), (2) el estado del optimizador ($\mathbf{m}$ y $\mathbf{v}$), (3) los estados de los generadores de números aleatorios para que el barajado de los minilotes y el dropout continúen desde donde se interrumpieron, (4) el contador de pasos que rige la corrección de sesgo de Adam y cualquier programación de la tasa de aprendizaje y (5) la configuración del modelo necesaria para reconstruir la arquitectura. Omitimos los gradientes porque volvemos a calcularlos en el paso siguiente. De los 16 bytes de memoria por parámetro que requieren los pesos, los gradientes y el estado de Adam durante el entrenamiento en fp32 (:numref:`sec_parameters`), guardamos 12 en disco. Corresponden al peso y a los dos momentos. Así, para un modelo de 8000 millones de parámetros, el checkpoint ocupa 96 GB en disco, el triple de los 32 GB de los pesos en fp32 y seis veces los 16 GB del archivo de inferencia en bf16 (:numref:`sec_numerics`).

<!--en:616348d0-->
![Los cinco componentes de un archivo de checkpoint. Una flecha une cada componente con lo que restaura al reanudar el entrenamiento: el estado del modelo con los pesos, el estado del optimizador con las dos medias móviles de Adam, el estado del generador de números aleatorios con el orden de los datos y el dropout, el paso con la posición en la programación de la tasa de aprendizaje y la configuración con la arquitectura.](../img/bg-checkpoint-contents.svg)

<!--en:770bd138-->
El guardado de checkpoints también debe ser *resistente a fallos*. Si sobrescribimos directamente el checkpoint existente y el proceso se interrumpe a mitad de la escritura, podemos perder tanto la versión anterior como la nueva. Por eso escribimos en un archivo temporal. Una vez terminada la escritura, cambiamos el nombre del archivo temporal en una operación atómica que reemplaza el archivo de destino. Así, quien lea el checkpoint siempre encontrará una versión completa, ya sea la anterior o la nueva. El cambio de nombre protege frente a un fallo del proceso. Para conservar los datos tras un corte de alimentación, hay que llamar a `os.fsync` tanto para el archivo como para el directorio que lo contiene. En los ejercicios veremos cómo hacerlo.

<!--en:0296bfb1-->
Guardamos `.params` (modelo), `.states` (estado de Trainer en formato pickle, que solo debe cargarse desde un disco de confianza) y `.json` (paso, configuración y estado del generador de números aleatorios de NumPy) en archivos temporales `.tmp`. Después reemplazamos cada archivo de destino de forma atómica con `os.replace`. La sustitución es atómica para cada archivo por separado, pero no para el conjunto de los tres. Un fallo entre dos cambios de nombre puede dejar los parámetros nuevos con el estado anterior del optimizador. En los ejercicios construiremos un manifiesto que resuelve este problema.

<!--en:48aed0b9-->
Reunimos el estado del modelo, el estado del optimizador, el paso, `asdict(cfg)` y los estados de los generadores de números aleatorios de la CPU, de CUDA y de `torch.Generator` en un diccionario que solo contiene tensores y valores de tipos primitivos. Este diccionario es compatible con `weights_only=True`. Lo guardamos mediante un archivo temporal `.tmp` y `os.replace`:

<!--en:bc0d1680-->
Para comprobar que se puede reanudar el entrenamiento desde un checkpoint, entrenamos un pequeño MLP de regresión con 64 unidades ocultas. Usamos Adam ($\eta = 0.05$) y 256 ejemplos de una relación lineal con ruido en 20 dimensiones. Extraemos minilotes de 64 ejemplos con un generador de números aleatorios dedicado, inicializado con la semilla 0. Así, el orden de los minilotes forma parte del estado que guardamos. Como en la :numref:`sec_model_construction`, una clase de datos `Config` reúne todos los hiperparámetros de la arquitectura y del entrenamiento para que queden guardados en el propio checkpoint.

<!--en:e1660af2-->
Entrenamos durante 200 pasos, guardamos un checkpoint y continuamos de inmediato el mismo entrenamiento durante 5 pasos más. Esta ejecución ininterrumpida de 205 pasos nos sirve de referencia. Cada llamada a `train` registra la pérdida del minilote antes de cada actualización.

<!--en:09806220-->
`tf.train.Checkpoint` guarda el modelo, el optimizador, la variable que cuenta los pasos y `tf.random.Generator` en archivos de checkpoint numerados (`run-tf-1`, …), acompañados de un archivo de configuración `.cfg.json`. TensorFlow ejecuta estas operaciones en una GPU cuando detecta una. En la GPU, la suma de los términos del gradiente de un sesgo no sigue un orden fijo. Por eso pueden diferir los últimos bits entre dos ejecuciones y, para evitarlo, ejecutamos `train` en la CPU:

<!--en:6fbdf3c3-->
Reunimos en un solo diccionario el árbol de estado del modelo, el árbol de estado del optimizador, el array que contiene la clave del generador de números seudoaleatorios (PRNG), el paso y el diccionario de configuración. Lo guardamos de forma atómica con Orbax (`ocp.StandardCheckpointer`):

<!--en:669a91fe-->
Simulamos ahora el reinicio en un proceso nuevo. La función `resume` reconstruye el modelo y el optimizador a partir de la configuración guardada. Restaura los pesos y, si así se indica, también los estados del optimizador y del generador de números aleatorios. Después ejecuta los pasos restantes hasta completar `num_steps`. La función `max_diff` compara los pesos de dos modelos elemento a elemento y devuelve la mayor diferencia absoluta:

<!--en:ee5793df-->
El optimizador `Adam` de Keras crea las variables de los momentos solo cuando se ejecuta la primera actualización. Por eso `resume` llama a `opt.build(model.trainable_variables)` antes de restaurar el estado del optimizador.

<!--en:3341a913-->
Comparamos dos formas de reanudar el entrenamiento. En la primera restauramos el checkpoint completo. En la segunda omitimos solo el estado del generador de números aleatorios (`restore_rng=False`), como si el script volviera a inicializarlo con la semilla `0`. En ambos casos medimos la diferencia máxima respecto a los pesos del modelo `net` tras los 205 pasos de entrenamiento ininterrumpido:

<!--en:bcc1b07f-->
Al restaurar el checkpoint completo, reproducimos los pesos del entrenamiento ininterrumpido sin ningún error, bit a bit. Si omitimos el estado del generador de números aleatorios, al reanudar el bucle volvemos a extraer los primeros minilotes en vez de los que habrían correspondido a los pasos siguientes. Esto produce diferencias en los pesos de entre 0.004 y 0.02, aproximadamente. La igualdad bit a bit también presupone operaciones deterministas, que estudiaremos en la :numref:`sec_repro`.

<!--en:94f37c91-->
Descartar el estado del *optimizador* tiene consecuencias mucho más graves. Reanudamos el entrenamiento con los pesos y el estado del generador de números aleatorios tal como se guardaron, pero con un optimizador Adam recién creado. Comparamos las pérdidas de los cinco minilotes posteriores a la reanudación con las de esos mismos minilotes al restaurar también el optimizador:

<!--en:2c8b9088-->
Con el estado guardado del optimizador, el entrenamiento continúa sin sobresaltos y la pérdida se mantiene en torno a 0.01 o por debajo de ese valor. Con un optimizador Adam recién creado, un *solo* paso multiplica la pérdida por un factor de aproximadamente mil. Incluso cuatro pasos después, la pérdida sigue siendo más de cien veces la que se registró antes de esa actualización.

<!--en:33d95eb6-->
¿Por qué basta un paso de un optimizador Adam recién creado para desestabilizar un modelo que casi ha convergido? La :eqref:`eq_saving_adam` explica lo que ocurre. Si partimos de $\mathbf{m} = \mathbf{0}$ y $\mathbf{v} = \mathbf{0}$, en el paso 1 la corrección de sesgo de Adam cancela exactamente el factor de inicialización al dividir por él. Así obtenemos $\hat{\mathbf{m}} = \mathbf{g}$ y $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$. Para cada parámetro con gradiente distinto de cero, la magnitud del paso viene dada por la expresión $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$. La aproximación indica que el paso puede ser prácticamente igual a la tasa de aprendizaje completa incluso si el gradiente es pequeño, siempre que su magnitud sea mucho mayor que épsilon. En cambio, el valor guardado de $\mathbf{v}$ conserva información sobre los cuadrados de los gradientes, que eran mucho mayores en etapas anteriores del entrenamiento. Por eso, $\sqrt{\hat{\mathbf{v}}}$ sigue siendo grande en relación con los pequeños gradientes de la etapa final y las actualizaciones siguen siendo pequeñas. Cuanto más cerca está el modelo de la convergencia, más brusco es el efecto de reiniciar Adam sin restaurar su estado. Los pesos por sí solos nunca bastan para reanudar el entrenamiento.

<!--en:75916e7f-->
## Pesos preentrenados

<!--en:322ecdc8-->
Veamos ahora el segundo gran uso del estado guardado. Podemos inicializar un modelo con pesos que otra persona ya entrenó. Una red troncal (en inglés, backbone) entrenada con ImageNet (1.2 millones de imágenes repartidas en 1000 categorías) aprende representaciones visuales ricas que se transfieren con facilidad a nuevas tareas. Para adaptarla a un problema de 10 clases, basta con cargar todas las capas excepto el *cabezal* de clasificación final (en inglés, head) y poner en su lugar una nueva capa lineal con 10 salidas. Lo haremos con ResNet-50 (unos 25 millones de parámetros, o 23.5 millones si excluimos el cabezal de 1000 clases). Estudiaremos las redes convolucionales en el :numref:`chap_cnn` y el :numref:`chap_modern_cnn`. Para cargar los pesos, basta con ver ResNet-50 como un diccionario de estado con unos cientos de tensores, cada uno con su nombre.

<!--en:531e0ff2-->
Rara vez hay una correspondencia exacta entre un archivo de pesos externo y un modelo diseñado a medida. Pasar por alto las discrepancias sin avisar es una causa frecuente de errores. Para ver cómo se comprueba una transferencia parcial, eliminamos dos grupos de tensores del estado de la ResNet-50 preentrenada. Primero quitamos el cabezal de clasificación, que *queremos* reemplazar. También quitamos toda la etapa final de la red troncal para simular un checkpoint dañado o incompatible. Al cargar los tensores restantes en una nueva ResNet-50 de 10 clases, podemos examinar dos conjuntos de claves. Las claves *ausentes* corresponden a parámetros del modelo que faltan en el archivo y conservan su inicialización aleatoria. Las claves *inesperadas* corresponden a elementos del archivo que el modelo no utiliza.

<!--en:a3eb0abb-->
`load_state_dict(..., strict=False)` carga los tensores cuyas claves coinciden y devuelve directamente `(missing_keys, unexpected_keys)`:

<!--en:7be5dd27-->
Calculamos las claves ausentes y las inesperadas mediante las diferencias entre dos conjuntos, el de las rutas de los parámetros del modelo y el de las claves del checkpoint:

<!--en:2a347227-->
Es normal que falten las claves del peso y del sesgo del nuevo cabezal de 10 clases, ya que este parte de una inicialización aleatoria. En cambio, la ausencia de claves de la etapa final de la red troncal es una señal de alarma. Si hubiéramos cargado solo los tensores con claves coincidentes sin comprobar qué faltaba, gran parte de la ResNet-50 «preentrenada» habría quedado como ruido aleatorio sin que lo advirtiéramos. Aquí el conjunto de claves inesperadas está vacío. Cuando contiene claves, suele indicar que se cambió el nombre de un módulo y nunca se cargaron sus pesos. En código de producción, compruebe siempre de forma explícita que las claves ausentes e inesperadas corresponden *solo* a las capas que quería reemplazar o eliminar. Haga que el código lance una excepción ante cualquier otra discrepancia.

<!--en:49f5938e-->
Una vez comprobadas las claves, el aprendizaje por transferencia (en inglés, transfer learning) suele comenzar por *congelar* la red troncal preentrenada (:numref:`subsec_freezing`). Así, durante las primeras actualizaciones solo se entrena el nuevo cabezal. Después se descongelan algunas de las capas más profundas (:numref:`sec_fine_tuning`).

<!--en:994397f0-->
Hasta aquí, la CPU del sistema anfitrión se encargó de los cálculos y el estado se mantuvo en la memoria de ese sistema. En la :numref:`sec_use_gpu` trasladaremos tanto el estado como los cálculos a las GPU.

<!--en:30ac03ff-->
## Resumen

<!--en:da6ca64c-->
Al guardar un modelo, conservamos su *estado* en un diccionario que asocia las rutas del árbol de módulos con los tensores de parámetros y de búferes. La arquitectura se define en el código. Como `pickle` de Python puede ejecutar código arbitrario al cargar un archivo, los pesos que se comparten a través de un límite de confianza deben guardarse en un formato sin código, como `safetensors` (un prefijo de 8 bytes que indica la longitud de la cabecera, la cabecera JSON y los bytes contiguos de los tensores). Los checkpoints de entrenamiento resistentes a fallos se escriben de forma atómica mediante archivos temporales. Guardan cinco componentes: el estado del modelo, el estado del optimizador, el estado del generador de números aleatorios, el contador de pasos y la configuración. Al restaurar los cinco, el entrenamiento se reanuda y reproduce los resultados bit a bit. Si omitimos el estado del generador, cambia la secuencia de datos. Si descartamos los momentos de Adam, en el primer paso tras la reanudación cada parámetro cuyo gradiente sea mucho mayor en valor absoluto que épsilon cambia en una magnitud cercana a la tasa de aprendizaje completa. En el experimento, la pérdida aumenta varios órdenes de magnitud. Al cargar pesos preentrenados en una arquitectura modificada, compruebe siempre que los conjuntos de claves ausentes e inesperadas coincidan con lo previsto para que ninguna discrepancia pase inadvertida.

<!--en:2294243a-->
## Ejercicios

<!--en:41290a51-->
1. [code] **Cabecera de safetensors.** El entero de 8 bytes situado al principio del archivo safetensors del MLP indica la longitud de la cabecera y se almacena con el byte menos significativo primero (:numref:`fig_bg_safetensors_layout`).
    1. Prediga cómo cambia esa longitud al duplicar la anchura de la capa oculta y cómo cambia al añadir una tercera capa. Después, mida el cambio en cada caso. Explique qué partes de la cabecera dependen del tamaño de los tensores.
    1. Lea del archivo el sesgo de la capa oculta sin usar la biblioteca safetensors. Utilice únicamente la cabecera para situarse en la posición correspondiente del archivo. Decodifique los bytes con el tipo de datos y la forma que indica la cabecera y compruebe que el resultado es igual al tensor que devuelve `load_file`.
    1. Explique por qué un checkpoint en formato pickle no permite leer así un solo tensor sin deserializar todo el grafo de objetos.

<!--en:48b2b6fe-->
2. [code] **Carga parcial.** Defina `MLP2` como una copia de `MLP` con dos cambios. Inserte una segunda capa oculta `hidden2` de anchura 256 antes de la capa de salida y cambie el nombre del atributo `output` a `head`.
    1. Cargue `mlp.safetensors` en `MLP2` con `load_dict(..., allow_missing=True, ignore_extra=True)`. Calcule los conjuntos de claves ausentes e inesperadas y explique por qué aparece cada clave en su conjunto.
    1. Antes de cargar los pesos, cambie los nombres de las claves del archivo por los que usa `MLP2`. Confirme que solo `hidden2` conserva los valores de su inicialización. Haga que la carga lance una excepción si encuentra alguna clave inesperada o si falta alguna clave fuera de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), «Warmstarting Model Using Parameters from a Different Model».*

<!--en:5f64d242-->
2. [code] **Carga parcial.** Defina `MLP2` como una copia de `MLP` con dos cambios. Inserte una segunda capa oculta `hidden2` de anchura 256 antes de la capa de salida y cambie el nombre del atributo `output` a `head`.
    1. Cargue `mlp.safetensors` en `MLP2` con `load_state_dict(..., strict=False)`. Lea el informe que devuelve la función y explique por qué aparece cada clave ausente y cada clave inesperada.
    1. Antes de cargar los pesos, cambie los nombres de las claves del archivo por los que usa `MLP2`. Confirme que solo `hidden2` conserva los valores de su inicialización. Haga que la carga lance una excepción si encuentra alguna clave inesperada o si falta alguna clave fuera de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), «Warmstarting Model Using Parameters from a Different Model».*

<!--en:5512be56-->
2. [code] **Carga parcial.** Defina `MLP2` como una copia de `MLP` con dos cambios. Inserte una segunda capa oculta de nombre `hidden2` y anchura 256 antes de la capa de salida y dé a la capa de salida el nombre `head` en lugar de `output`.
    1. Cargue `mlp.safetensors` en `MLP2`. Para cada variable cuyo `path` aparezca en el archivo, asígnele el valor correspondiente. Enumere las variables que conservan los valores de su inicialización y los elementos del archivo a los que no corresponde ninguna variable. Explique cada caso.
    1. Antes de asignar los valores, cambie los nombres de las claves del archivo por las rutas que usa `MLP2`. Confirme que solo `hidden2` conserva los valores de su inicialización. Haga que la carga lance una excepción si encuentra alguna clave inesperada o si falta alguna ruta fuera de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), «Warmstarting Model Using Parameters from a Different Model».*

<!--en:9e06d3d0-->
2. [code] **Carga parcial.** Defina `MLP2` como una copia de `MLP` con dos cambios. Inserte una segunda capa oculta `hidden2` de anchura 256 antes de la capa de salida y cambie el nombre del atributo `output` a `head`.
    1. Cargue `mlp.safetensors` en `MLP2` combinando los estados según sus conjuntos de claves, como al cargar el estado dañado de ResNet-50. Indique los conjuntos de claves ausentes e inesperadas y explique por qué aparece cada clave en su conjunto.
    1. Antes de combinar los estados, cambie los nombres de las claves del archivo por los que usa `MLP2`. Confirme que solo `hidden2` conserva los valores de su inicialización. Haga que la operación lance una excepción si encuentra alguna clave inesperada o si falta alguna clave fuera de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), «Warmstarting Model Using Parameters from a Different Model».*

<!--en:d67c819b-->
3. [code] **Guardado y carga con cambio de tipo de datos.** ● Un número `float16` almacena 5 bits de exponente y 10 bits de mantisa, frente a 8 y 23, respectivamente, en `float32` (:numref:`sec_numerics`). Convierta los parámetros de un `MLP` a `float16`, guárdelos y vuelva a cargarlos en un modelo de tipo `float32` con la misma arquitectura `MLP`.
    1. A partir del número de bits de la mantisa, prediga el mayor error relativo que puede presentar un parámetro restaurado. Mida la diferencia absoluta máxima entre los valores restaurados y los originales. Para los parámetros cuyo valor original sea distinto de cero, mida también la diferencia relativa máxima. Si algún parámetro presenta un error relativo mayor que el previsto, explique por qué.
    1. Compare las salidas que producen el modelo original y el `MLP` restaurado para la entrada `X`. Decida si el guardado y la carga con este cambio de tipo son aceptables para la inferencia.
    1. Adam mantiene una media móvil de los cuadrados de los gradientes. Calcule qué valor almacena `float16` para el cuadrado de un elemento del gradiente cuyo valor es $10^{-4}$. Explique por qué un checkpoint que permite reanudar el entrenamiento conserva el estado del optimizador en `float32`.

<!--en:3b585cd8-->
4. [extended] **Manifiesto resistente a fallos.** ●
    1. Cree una herramienta que escriba el estado del modelo, el estado del optimizador y los metadatos en tres archivos, el último en formato JSON. Use para los tres nombres un prefijo nuevo que incluya el número de paso. Registre el nombre, el tamaño y la suma de comprobación de cada archivo en un único manifiesto. Después, publique los tres archivos dando al manifiesto su nombre definitivo.
    1. Simule dos fallos. En el primero, el proceso se interrumpe después de escribir los tres archivos y antes de cambiar el nombre del manifiesto. En el segundo, se trunca uno de los archivos de un checkpoint ya publicado. Demuestre que, en el primer caso, la carga permite reanudar el entrenamiento desde el último checkpoint completo y que, en el segundo, se rechaza el checkpoint dañado.
    1. El cambio de nombre es atómico, por lo que quien lea el manifiesto encontrará la versión anterior o la nueva. POSIX no exige que los datos de los archivos renombrados lleguen al disco antes de que se registre allí el cambio de nombre. La función `os.fsync` fuerza la escritura en disco de los datos de un archivo o de las entradas de un directorio que aún estén en el búfer. Indique en qué puntos debe llamar la herramienta a `os.fsync` para que, tras un corte de alimentación, quede intacto el checkpoint anterior o el nuevo. Explique el motivo de cada llamada.

<!--en:d451fd99-->
[Discusiones](https://d2l.discourse.group/t/36757)

<!--en:9571056e-->
Entrada y salida de archivos, checkpoints y serialización<br>**diccionarios de estado · ejecución remota de código con pickle frente a safetensors · checkpoints atómicos de 5 componentes · verificación de claves de pesos preentrenados**

<!--en:2b23de38-->
::: {.slide title="Por qué son esenciales el guardado de checkpoints y los archivos seguros"}

<!--en:64c35049-->
[Tolerancia a fallos y seguridad]{.kicker}

<!--en:ce2766da-->
- **Los fallos de hardware son habituales:** Durante 54 días de preentrenamiento de Llama 3 405B en $16{,}384$ GPU, Meta registró **419 interrupciones inesperadas** (aprox. 1 fallo cada 3 horas).

<!--en:a84f208e-->
- **Reanudar el entrenamiento requiere más que los pesos:** Si se reinicia Adam solo con los pesos guardados, la pérdida se multiplica por un factor de $>100\times$ ya en la primera actualización.

<!--en:4ce0a5b0-->
- **Ejecución de código arbitrario durante la carga:** Si se descarga un checkpoint de terceros en formato `pickle`, pueden ejecutarse órdenes maliciosas en el intérprete de comandos en cuanto se llama a `load`.

<!--en:d469ca67-->
::: {.slide title="Serialización del árbol de estado sin el código de la clase de Python"}

<!--en:0abf09b3-->
[Estado frente a arquitectura]{.kicker}

<!--en:5b00ad35-->
- El diccionario de estado solo guarda `(path, shape, dtype, raw_bytes)`, sin rastro de la clase `MLP`:

<!--en:1c2d1117-->
::: {.slide title="Riesgo de ejecución de código al cargar archivos pickle de Python"}

<!--en:8f5f7a39-->
[Por qué es inseguro compartir archivos pickle]{.kicker}

<!--en:beb60584-->
- El formato `pickle` de Python se interpreta con una máquina virtual de pila que puede ejecutar cualquier objeto invocable que devuelva `__reduce__`:

<!--en:144332c5-->
::: {.slide title="Los cargadores reforzados rechazan los objetos arbitrarios de forma predeterminada"}

<!--en:191f1e70-->
[Deserializadores de pickle con lista de elementos permitidos]{.kicker}

<!--en:c74d4c03-->
- Los cargadores reforzados rechazan los objetos arbitrarios serializados con pickle. El formato `safetensors` elimina por completo la superficie de ataque que presenta el analizador de códigos de operación:

<!--en:b0a0df2f-->
::: {.slide title="Formato safetensors sin código y con mmap sin copia"}

<!--en:0c06a5ad-->
[Intercambio seguro de pesos]{.kicker}

<!--en:6bcf0529-->
Un archivo `safetensors` almacena los metadatos pasivos y los bytes en bruto de los tensores en tres segmentos contiguos:

<!--en:db1d6a0b-->
1. **Entero sin signo de 8 bytes, con el byte menos significativo primero (`<Q`):** Longitud exacta $n$ de la cabecera JSON, en bytes.

<!--en:9bd849ac-->
2. **Cabecera JSON en UTF-8 ($n$ bytes):** Asocia la ruta de cada tensor con su `dtype`, su `shape` y sus desplazamientos `[begin, end]`, medidos en bytes desde el inicio del segmento de datos.

<!--en:9ad7e36f-->
3. **Bytes en bruto de los tensores, empaquetados:** Los búferes de los arrays se almacenan uno tras otro, sin huecos. Esto permite la **proyección en memoria sin copia (`mmap`)** de forma inmediata y el acceso directo a cualquier tensor sin leer todo el archivo.

<!--en:47081d2b-->
::: {.slide title="Guardado y auditoría byte a byte de un archivo safetensors"}

<!--en:71fd7eb3-->
[Guardado y carga con safetensors e inspección de la cabecera]{.kicker}

<!--en:7a24503e-->
- Guardar el estado del MLP en `mlp.safetensors`, comprobar que se restaura bit a bit y analizar la cabecera del archivo con los módulos `struct` y `json` de la biblioteca estándar.

<!--en:87dcc2cb-->
::: {.slide title="Guardado y restauración de un archivo safetensors"}

<!--en:71fd7eb3-2-->
[Guardado y carga con safetensors e inspección de la cabecera]{.kicker}

<!--en:5ac08213-->
::: {.slide title="Análisis manual de la cabecera de safetensors"}

<!--en:71fd7eb3-3-->
[Guardado y carga con safetensors e inspección de la cabecera]{.kicker}

<!--en:317f794e-->
::: {.slide title="Por qué se necesita el estado del optimizador para reanudar el entrenamiento"}

<!--en:12634e4f-->
[Optimización con estado mediante Adam]{.kicker}

<!--en:92397b29-->
- **Por qué se dispara la pérdida al reinicializar Adam:** Si al reanudar el entrenamiento se descartan $\mathbf{m}$ y $\mathbf{v}$ ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$), la corrección de sesgo del paso 1 da necesariamente $\hat{\mathbf{m}}_1 = \mathbf{g}$ y $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$.

<!--en:90cd26db-->
- **Efecto de un paso completo:** Cada parámetro cambia en $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$ y el modelo sale de la cuenca de atracción a la que había convergido.

<!--en:fe9530ee-->
::: {.slide title="Cinco componentes de un checkpoint para reanudar el entrenamiento"}

<!--en:0b1e8e73-->
[Estructura de un checkpoint completo]{.kicker}

<!--en:df68c80d-->
- **Cinco componentes necesarios:** Estado del modelo (parámetros + búferes), estado del optimizador ($\mathbf{m}, \mathbf{v}$), estados de los generadores de números seudoaleatorios (PRNG) de la CPU, la GPU y el cargador de datos, contador de pasos $t$ y configuración de la arquitectura.

<!--en:247646e6-->
- **Escrituras atómicas resistentes a fallos:** Escribir siempre en un archivo temporal (`path + '.tmp'`) y llamar a `os.replace(tmp, path)` para que un fallo durante la escritura nunca dañe el checkpoint anterior.

<!--en:ab17013a-->
::: {.slide title="Tamaño del checkpoint de un modelo de 8000 millones de parámetros: 96 GB en disco"}

<!--en:f68d42c2-->
[Cálculo del espacio que ocupa un checkpoint]{.kicker}

<!--en:9226523a-->
- **Archivo de inferencia (`16 GB` en `bf16`):** A razón de $2\text{ B/param}$, almacena únicamente los pesos $\mathbf{w}$ del modelo.

<!--en:46971594-->
- **Checkpoint para reanudar el entrenamiento (`96 GB` en `fp32`):** Guarda los pesos $\mathbf{w}$ (`32 GB`) $+$ el primer momento de Adam $\mathbf{m}$ (`32 GB`) $+$ el segundo momento de Adam $\mathbf{v}$ (`32 GB`) $= 12\text{ B/param}$. Ocupa $6\times$ el espacio del archivo de inferencia. Los gradientes $\mathbf{g}$ no se guardan en disco.

<!--en:e8b40835-->
::: {.slide title="Implementación de funciones auxiliares de guardado atómico y carga" only="pytorch,mxnet"}

<!--en:b8943190-->
[Código para guardar checkpoints de forma resistente a fallos]{.kicker}

<!--en:007b6414-->
- La función auxiliar `save_checkpoint` guarda los cinco componentes con `os.replace`. En PyTorch, la sustitución es atómica para todo el checkpoint. En MXNet, cada uno de los tres archivos se sustituye por separado en una operación atómica.

<!--en:72fb02b4-->
::: {.slide title="Código de las funciones auxiliares de guardado atómico y carga" only="pytorch,mxnet"}

<!--en:b8943190-2-->
[Código para guardar checkpoints de forma resistente a fallos]{.kicker}

<!--en:8705c017-->
::: {.slide title="Verificación de la reanudación bit a bit tras 200 pasos"}

<!--en:dbb2c465-->
[Verificación experimental]{.kicker}

<!--en:2dec6088-->
- Al restaurar los cinco componentes, se reproducen los pasos 201-205 hasta el último bit (diferencia de `0.0`). Si se omite el estado del generador de números aleatorios, se repiten los primeros minilotes:

<!--en:06532e50-->
::: {.slide title="Desestabilización de modelos próximos a la convergencia al descartar el estado del optimizador"}

<!--en:0e67dda9-->
[Aumento brusco de la pérdida al reinicializar Adam]{.kicker}

<!--en:bf8f9e15-->
- Si se reanuda el entrenamiento desde el paso 200 con los pesos y el estado del generador de números aleatorios guardados, pero con un **optimizador Adam recién inicializado**, la pérdida aumenta unos tres órdenes de magnitud justo después de la primera actualización:

<!--en:8b6a2f39-->
::: {.slide title="Carga de los pesos de la red troncal preentrenada para un nuevo cabezal"}

<!--en:38ef4284-->
[Preparación para el aprendizaje por transferencia]{.kicker}

<!--en:7cd6e837-->
Para adaptar una ResNet-50 preentrenada en ImageNet ($\sim 25\text{M}$ parámetros, $1{,}000$ clases) a un conjunto de datos de 10 clases, se conserva la red troncal preentrenada y se reemplaza el cabezal lineal final (`2048 -> 10`):

<!--en:2f8523ea-->
::: {.slide title="Revisión de claves ausentes e inesperadas en cargas parciales"}

<!--en:ad5beb54-->
[Detección de discrepancias que pasan inadvertidas al cargar un checkpoint]{.kicker}

<!--en:988b4ab8-->
- Al cargar pesos externos en una arquitectura modificada sin exigir una coincidencia exacta, revisar siempre las claves ausentes e inesperadas

<!--en:1b2fa6cd-->
::: {.slide title="Interpretación del informe de claves de una carga parcial"}

<!--en:ad5beb54-2-->
[Detección de discrepancias que pasan inadvertidas al cargar un checkpoint]{.kicker}

<!--en:07c815e9-->
::: {.slide title="Repaso de conceptos: serialización y reanudación desde un checkpoint"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:e8025b20-->
Responder a estas tres preguntas sobre el guardado de checkpoints:

<!--en:72bbc623-->
1. Se guarda un MLP ($20 \to 256 \to 10$, `float32`) en `mlp.safetensors`. La cabecera JSON ocupa $n = 296$ bytes (la longitud exacta depende de los nombres que el framework escribe para los tensores). ¿Cuál es el tamaño total exacto del archivo en bytes?

<!--en:f2885448-->
2. El modelo de regresión $20 \to 64 \to 1$ tiene $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ parámetros. Se reanuda el entrenamiento con $\eta = 0.05$ y un optimizador Adam recién inicializado ($\mathbf{m}=\mathbf{v}=\mathbf{0}$). Si el valor absoluto de cada elemento del gradiente es mucho mayor que épsilon, ¿cuál es el valor aproximado de la norma euclidiana $\|\Delta \mathbf{w}\|_2$ de la primera actualización de parámetros?

<!--en:b7b4e128-->
3. En ResNet-50 se cambia el nombre de `self.fc` a `self.classifier` y se carga el checkpoint preentrenado original con `strict=False`. ¿Qué claves aparecen en `missing_keys` y `unexpected_keys`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:31be5ef7-->
1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ bytes:** Prefijo de longitud de 8 bytes $+$ cabecera JSON de 296 bytes $+$ $31{,}784$ bytes para los $7{,}946$ parámetros de tipo `float32`.

<!--en:4bd3b3b7-->
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$:** Cada coordenada cambia aproximadamente en $\pm \eta = \pm 0.05$, incluso si $\|\mathbf{g}\|_2$ es pequeña, siempre que cada componente del gradiente tenga un valor absoluto mucho mayor que épsilon.

<!--en:977ea09b-->
3. **`missing_keys` contiene `classifier.weight, classifier.bias` (conservan su inicialización aleatoria). `unexpected_keys` contiene `fc.weight, fc.bias` (se omiten al cargar el archivo).**

<!--en:a83bda2d-->
::: {.slide title="Resumen: guardado, carga y pesos preentrenados"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0d7345e7-->
- **Diccionarios de estado y `safetensors`:** Guardar los datos de cada tensor con su ruta en el árbol como clave. Usar `safetensors` (prefijo de longitud de 8 bytes + cabecera JSON + bytes sin procesar) para compartir los pesos sin riesgo de ejecución remota de código y proyectarlos en memoria con `mmap` sin copiarlos.

<!--en:01cde870-->
- **Checkpoints atómicos de 5 componentes:** Guardar el estado del modelo, los momentos $\mathbf{m}, \mathbf{v}$ del optimizador, los estados de los generadores de números seudoaleatorios (PRNG), el paso $t$ y la configuración ($12\text{ B/param} = 96\text{ GB}$ para 8000 millones de parámetros) mediante un archivo temporal `.tmp` y `os.replace`.

<!--en:89ede936-->
- **Verificación de las claves de los pesos preentrenados:** Comprobar mediante una aserción que las claves de `missing_keys` y `unexpected_keys` corresponden *únicamente* a las capas que se sustituyeron de forma intencionada.
