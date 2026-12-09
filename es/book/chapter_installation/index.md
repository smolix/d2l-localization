<!--en:a04bc782-->
# Instalación

<!--en:8f3faf64-->
Para aprovechar al máximo este libro, ejecute el código, modifíquelo y experimente con él por su cuenta. Cada capítulo está disponible como cuaderno de Jupyter ejecutable. Para facilitar la instalación local, distribuimos un paquete de cuadernos independiente para cada framework compatible. Puede descargar el archivo `.zip` correspondiente desde el menú **Cuadernos** de la parte superior de la página. Cada paquete incluye los cuadernos con sus salidas y figuras ya guardadas, de modo que puede consultarlos de inmediato. También contiene el código fuente de la versión correspondiente de la biblioteca `d2l` y los archivos de bloqueo (lock files) de [uv](https://docs.astral.sh/uv/) que fijan las versiones de las dependencias para los entornos de CPU y GPU.

<!--en:2e4f21f8-->
Puede consultar las salidas precalculadas de los cuadernos sin instalar ninguna biblioteca de aprendizaje profundo. Para ejecutar y modificar el código necesita Python, JupyterLab y el framework que haya elegido. Con los archivos de bloqueo de `uv` que incluye el paquete, basta un par de comandos para instalar un entorno completo que ya hemos probado.

<!--en:c640e612-->
## Elección de un framework

<!--en:f8172ba1-->
Si aún no tiene una preferencia clara, recomendamos empezar con **PyTorch**, el único framework que abarca todos los capítulos del libro. Las partes Fundamentos (del :numref:`chap_preliminaries` al :numref:`chap_rnn`), Modelos de imágenes (:numref:`chap_cv`), Matemáticas para el aprendizaje profundo (del :numref:`chap_mdl-linear-algebra` al :numref:`chap_mdl-dynamics`) y Herramientas para el aprendizaje profundo (:numref:`chap_appendix_tools`) cuentan con implementaciones en los cuatro frameworks (PyTorch, JAX, TensorFlow y MXNet). La parte Temas avanzados (del :numref:`chap_optimization` al :numref:`chap_diffusion`) cuenta con implementaciones en PyTorch y JAX.
[Para la parte Modelos de lenguaje (a partir del :numref:`chap_lm_pretrained`) usamos PyTorch.]{.content-visible when-profile="staging"}

<!--en:654dccbc-->
Para empezar no necesita hardware especializado. El código de los primeros capítulos se ejecuta sin dificultad en la CPU de cualquier computadora portátil moderna. Una GPU resulta útil más adelante, cuando entrenamos redes convolucionales, Transformers y modelos generativos de mayor tamaño.

<!--en:1be28c09-->
Los paquetes de cuadernos que puede descargar corresponden a la edición del libro publicada en este sitio web. Si desea explorar las versiones más recientes de los archivos fuente, los scripts de compilación o los entornos de desarrollo, también puede clonar el repositorio directamente desde [GitHub](https://github.com/smolix/d2l-neu):

<!--en:0d8b8cd0-->
Sin embargo, si solo quiere leer y ejecutar los cuadernos, el archivo `.zip` del framework elegido es mucho más pequeño y requiere muchas menos dependencias de compilación.

<!--en:129dda44-->
## Instalación de `uv`

<!--en:15759085-->
Usamos [uv](https://docs.astral.sh/uv/getting-started/installation/) para gestionar tanto el intérprete de Python como las dependencias de paquetes de los cuadernos. Por eso no necesita Conda ni una instalación previa de Python. En macOS o Linux, instale `uv` con su instalador independiente o con el gestor de paquetes del sistema:

<!--en:966ef21a-->
En Windows PowerShell, ejecute el siguiente comando:

<!--en:42b16734-->
Si el instalador actualiza la variable `PATH`, abra una nueva ventana de terminal y compruebe que `uv` esté disponible:

<!--en:37e592a4-->
Los entornos de los cuadernos están preparados para usar Python 3.12. Si su computadora aún no tiene Python 3.12, `uv` descargará y gestionará automáticamente un intérprete aislado.

<!--en:b554221e-->
## Descarga y descompresión de los cuadernos

<!--en:10e19672-->
Descargue desde el menú **Cuadernos** de la parte superior de la página el paquete comprimido correspondiente al framework que haya elegido y descomprímalo. Por ejemplo, para descomprimir el paquete de PyTorch en macOS o Linux, ejecute los siguientes comandos desde el directorio de descargas:

<!--en:94faaf8b-->
En Windows, puede descomprimir el archivo `.zip` con el Explorador de archivos o con PowerShell. Ejecute todos los comandos posteriores desde la carpeta que se creó al descomprimirlo. Allí encontrará `pyproject.toml`, el código fuente del paquete en `d2l/` y los archivos de bloqueo de `uv`.

<!--en:a6ea99ac-->
## Configuración de un entorno de CPU

<!--en:3f68b305-->
Recomendamos empezar con el entorno de CPU para comprobar rápidamente que la instalación funciona. Desde el directorio de los cuadernos que acaba de descomprimir, cree un entorno virtual aislado de Python 3.12 y sincronícelo con el archivo de bloqueo para CPU que fija las versiones de las dependencias:

<!--en:0ebc3709-->
Si usa MXNet en un Mac con Apple Silicon, sincronice el entorno con el archivo de bloqueo específico para macOS en lugar del anterior:

<!--en:ea000e91-->
Para MXNet en Linux, `pylock.cpu.toml` usa el paquete wheel de Linux para `x86-64` que distribuimos con la [versión de MXNet 2.0 que mantenemos](https://github.com/smolix/mxnet/releases/tag/mxnet-2.0.0.zombie.1). Solo hay versiones compiladas de MXNet para Linux (`x86-64`) y macOS (Apple Silicon). En Windows, use PyTorch, JAX o TensorFlow, o ejecute los cuadernos en un entorno alojado en la nube. Para PyTorch, JAX y TensorFlow, `pylock.cpu.toml` selecciona automáticamente los paquetes adecuados para su sistema operativo y su arquitectura.

<!--en:4d95a546-->
Una vez sincronizado el entorno, inicie JupyterLab:

<!--en:28f23ec3-->
Por lo general, JupyterLab abre automáticamente una pestaña en el navegador web predeterminado. Si no se abre, copie la URL local `http://localhost:...` que aparece en la terminal y péguela en el navegador. Con la opción `--no-sync`, `uv` ejecuta JupyterLab directamente en el mismo entorno de CPU o GPU que acaba de sincronizar con `uv pip sync`.

<!--en:0c4d418d-->
Para la parte Modelos de lenguaje (del :numref:`chap_lm_pretrained` en adelante), el paquete de PyTorch (`d2l-pytorch.zip`) incluye también `pylock.lm-cpu.toml` y `pylock.lm-gpu.toml`. Estos archivos añaden a la instalación de PyTorch las bibliotecas `transformers` y `accelerate` de Hugging Face, el cliente de OpenAI y bibliotecas de recuperación de información y curación de datos. Mantenga estas dependencias adicionales en un entorno virtual separado, `.venv-lm`, para que el entorno principal `.venv` siga siendo ligero:

<!--en:ecf475a5-->
## Configuración de un entorno de GPU

<!--en:48c6eb2f-->
Los archivos de bloqueo para GPU incluidos en el paquete reproducen los entornos con aceleración por hardware que usamos para ejecutar el código del libro. Están destinados a computadoras con Linux (`x86-64`) y una GPU de NVIDIA. Antes de instalar el entorno de GPU, compruebe que el controlador de NVIDIA esté activo y que el sistema lo reconozca:

<!--en:8c2464eb-->
Desde el directorio de los cuadernos descomprimidos, cree el entorno virtual (si aún no lo ha hecho) y sincronícelo con el archivo de bloqueo para GPU:

<!--en:a65ba9af-->
Para pasar de CPU a GPU, puede usar el mismo entorno virtual. Al ejecutar `uv pip sync pylock.gpu.toml` en un entorno existente, se sustituyen los paquetes para CPU por sus equivalentes para GPU. De igual modo, `VIRTUAL_ENV=.venv-lm uv pip sync pylock.lm-gpu.toml` actualiza el entorno de Modelos de lenguaje del paquete de PyTorch. Para cada framework, el archivo de bloqueo fija las versiones del conjunto de componentes de software para GPU que se indica a continuación:

<!--en:92d52e20-->
* **PyTorch:** Paquetes wheel para CUDA 12.8.

<!--en:17405190-->
* **JAX:** La distribución de JAX para CUDA 12 que se instala con pip.

<!--en:30a2aa80-->
* **TensorFlow:** La distribución `and-cuda` con las bibliotecas de CUDA que incluye.

<!--en:aab96f43-->
* **MXNet:** La versión compilada para CUDA 13.3 que se mantiene en `smolix/mxnet`.

<!--en:47e45ce5-->
El conjunto de componentes de software para GPU depende del sistema operativo, del controlador del kernel y de la arquitectura de la GPU. Por eso, en ocasiones las versiones que fija el archivo de bloqueo pueden diferir de las que requiere su computadora. Si `pylock.gpu.toml` no es compatible con su hardware o su sistema operativo, consulte la guía oficial de instalación de [PyTorch](https://pytorch.org/get-started/locally/), [JAX](https://docs.jax.dev/en/latest/installation.html) o [TensorFlow](https://www.tensorflow.org/install/pip). Siempre puede usar el archivo de bloqueo para CPU en los primeros capítulos y pasar a un cuaderno alojado en la nube (véase la :numref:`sec_hosted_notebooks`) o a una instancia con GPU en la nube (véase la :numref:`sec_cloud_instances`) cuando llegue a los capítulos que exigen más capacidad de cálculo.

<!--en:707e075f-->
## Verificación de la instalación

<!--en:6f9cdc79-->
Con un comando de una sola línea puede comprobar que el framework se instaló correctamente y averiguar si detecta una GPU como acelerador:

<!--en:a63a46cd-->
En una instalación que solo usa CPU, en la segunda línea de la salida aparece `False`. Si hay una GPU de NVIDIA disponible, aparece `True`.

<!--en:0099091a-->
En una instalación que solo usa CPU, `jax.devices()` devuelve una lista con un único dispositivo de tipo CPU. Si hay una GPU de NVIDIA disponible, la lista contiene los dispositivos de tipo GPU.

<!--en:1bb1e073-->
En una instalación que solo usa CPU, `list_physical_devices('GPU')` devuelve una lista vacía `[]`. Si hay una GPU de NVIDIA disponible, la lista contiene los dispositivos de tipo GPU.

<!--en:f897c06d-->
En una instalación que solo usa CPU, `num_gpus()` muestra `0`. Si hay una GPU de NVIDIA disponible, muestra el número de GPU detectadas.

<!--en:4f53fce8-->
## Importaciones estándar

<!--en:3befd324-->
Cada cuaderno del libro comienza con una celda de importaciones estándar. En ella importamos el módulo integrado `math` de Python para las funciones y constantes escalares, NumPy con su alias habitual `np` para los arrays en CPU y el propio framework de aprendizaje profundo. Por último, importamos la implementación de la biblioteca del libro correspondiente al framework elegido con el alias `d2l`:

<!--en:e45921e3-->
Aquí `torch` es el paquete principal de PyTorch. Su módulo `nn` ofrece capas de redes neuronales y funciones de pérdida como clases con estado. Por su parte, `F` (`torch.nn.functional`) ofrece las operaciones correspondientes como funciones sin estado, entre ellas `F.relu` y `F.cross_entropy`.

<!--en:f0b6ed27-->
Aquí `jax` permite transformar funciones (por ejemplo, con `jax.grad` y `jax.jit`) y gestionar explícitamente las claves del generador de números seudoaleatorios (pseudorandom number generator, PRNG). Por su parte, `jnp` ofrece una interfaz de arrays compatible con NumPy que aprovecha los aceleradores. Construimos las capas y los modelos de redes neuronales con el módulo `nnx` de Flax y los entrenamos con los optimizadores y las funciones de programación de hiperparámetros de `optax`.

<!--en:037884d1-->
Aquí importamos TensorFlow con su alias habitual `tf`. La interfaz de alto nivel de `tf.keras` ofrece las capas de redes neuronales y las abstracciones para definir modelos.

<!--en:2055c50f-->
Como el módulo de arrays de MXNet reproduce la API de NumPy, lo importamos con el alias `mnp` para que `np` se refiera sin ambigüedad a NumPy estándar. El módulo `npx` añade extensiones de aprendizaje profundo y `autograd` registra los grafos computacionales para la diferenciación automática. Los módulos `gluon` y `nn` ofrecen capas de redes neuronales e `init` proporciona inicializadores de parámetros. La llamada a `npx.set_np()` activa en MXNet la semántica de arrays compatible con NumPy.

<!--en:db60fd12-->
La última importación asigna el mismo nombre, `d2l`, a la implementación del paquete del libro que corresponde a cada framework. Cuando en una sección definimos y explicamos una función o clase auxiliar reutilizable marcada con `#@save`, esta se exporta a `d2l`. Así podemos usarla en capítulos posteriores sin repetir su definición.

<!--en:86174fac-->
Para facilitar la lectura del libro, mostramos la celda de importaciones estándar una sola vez, aquí. En los cuadernos de Jupyter descargables y en los alojados en la nube, la celda aparece al principio de cada archivo para que cada cuaderno se pueda ejecutar por separado. En las ediciones web y PDF, cada sección comienza directamente con el código propio del tema. Si un cuaderno requiere una biblioteca adicional (como Gymnasium en los capítulos de aprendizaje por refuerzo) o necesita configurar opciones del compilador antes de inicializar el framework, mostramos explícitamente esa celda de configuración adicional. Para trazar gráficos no hace falta ningún código preparatorio especial. Por defecto, Jupyter muestra las figuras en el propio cuaderno, junto al código que las genera.

<!--en:068ea902-->
## Datos, modelos y espacio en disco

<!--en:0663fe11-->
El archivo `.zip` contiene todos los cuadernos, las salidas precalculadas de las celdas y las figuras. Quedan fuera del archivo los conjuntos de datos de entrenamiento de gran tamaño y los pesos de los modelos preentrenados. Los cuadernos descargan estos recursos automáticamente la primera vez que se usan y los guardan en un directorio local de caché. Por tanto, puede leer los cuadernos y examinar las salidas guardadas sin conexión. Para ejecutar los cuadernos que dependen de datos, necesita una conexión activa a internet y espacio adicional en disco.

<!--en:a9822b41-->
Por último, tenga en cuenta que algunos capítulos avanzados requieren más memoria o capacidad de cálculo de la que suele ofrecer una computadora portátil. Empiece con el entorno de CPU para los capítulos iniciales y pase a una GPU local o a una computadora en la nube cuando la carga de trabajo lo exija. Si está pensando en comprar hardware dedicado al aprendizaje profundo, en la :numref:`sec_hardware_buyers` encontrará consejos prácticos sobre qué características conviene buscar.
