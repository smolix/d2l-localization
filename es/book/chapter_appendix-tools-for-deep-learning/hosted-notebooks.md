<!--en:6e00f32f-->
# Colab y Kaggle

<!--en:eab65bb5-->
En la sección anterior configuramos los cuadernos del libro en una computadora propia. Sin embargo, muchas personas no disponen de una máquina adecuada: una computadora portátil sin GPU, un equipo de un centro educativo que impide instalar programas o una tableta. [Google Colab](https://colab.research.google.com/) y [Kaggle](https://www.kaggle.com/code) resuelven esta necesidad. Ambos abren un cuaderno en el navegador sobre una máquina virtual prestada durante la sesión, con Python y los principales frameworks preinstalados y, dentro de ciertos límites de uso, una GPU gratuita cuando hay disponibilidad.

<!--en:cd3448aa-->
Una máquina prestada plantea una pregunta que no surge en un equipo local: ¿qué seguirá allí mañana? Suponga que instala un paquete, descarga Fashion-MNIST y entrena un clasificador durante una hora. El proveedor creó la máquina al establecer la conexión y la elimina cuando termina la sesión, ya sea tras un periodo de inactividad o al alcanzar un límite de uso. A la mañana siguiente el cuaderno sigue allí, junto con cualquier archivo guardado en almacenamiento persistente. En cambio, el paquete, el conjunto de datos y los checkpoints escritos en el disco local han desaparecido.

<!--en:df108e15-->
La solución consiste en tratar el entorno de ejecución como algo reemplazable. Un cuaderno que registra cómo reconstruir su entorno y guarda lo que necesita conservar funciona por igual en Colab, en Kaggle y en un kernel local, incluso después de que el proveedor actualice su imagen de software. A continuación vemos cómo los botones de lanzamiento del libro conectan con ambos proveedores, en qué se diferencian y cómo escribir celdas de configuración que sobrevivan a una máquina nueva.

<!--en:5f7e7c77-->
![Un entorno de ejecución alojado en la nube es temporal; los cuadernos, los datos y los checkpoints solo perduran cuando se guardan explícitamente.](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
La :numref:`fig_tools_hosted_lifecycle` muestra el ciclo de vida. Un entorno de ejecución puede detenerse tras un periodo de inactividad, alcanzar un límite de sesión o reiniciarse con una imagen de software distinta. Volver a ejecutar una celda de configuración tiene un costo mínimo cuando el cuaderno registra todo lo necesario para reconstruir el entorno de ejecución, y los cuadernos del libro están escritos de esa manera.

<!--en:59e06a93-->
## Lanzamiento de un cuaderno del libro

<!--en:d359e4ab-->
Cada página del libro que contiene código muestra un control **Run notebook** con tres acciones: **Colab**, **Kaggle** y **Download**. El control sigue la pestaña del framework activo y ofrece el cuaderno correspondiente de PyTorch, TensorFlow o JAX. Cuando la pestaña no dispone de un cuaderno alojado en la nube, como ocurre con MXNet, el control indica *Notebook unavailable*. Las páginas cuyo código no utiliza ningún framework ofrecen en su lugar un único cuaderno de NumPy. Los cuadernos residen en rutas estables de una rama pública de GitHub y registran la revisión del código fuente a partir de la cual se generaron. Todo cuaderno que importa `d2l` comienza con una celda de configuración generada automáticamente: conserva los paquetes preinstalados del proveedor cuando son compatibles, instala las versiones con las que se probó el libro cuando no lo son y descarga de GitHub los módulos auxiliares de `d2l` correspondientes a esa revisión.

<!--en:f4d0ecee-->
![La página fuente, la rama de cuadernos generados y el lanzamiento en el proveedor son etapas independientes con una correspondencia estable entre páginas y cuadernos.](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
Las dos acciones de lanzamiento guardan el trabajo en lugares distintos:

<!--en:4dd002f9-->
* **Colab abre un puntero a GitHub.** La URL tiene la forma `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`, y Colab obtiene el cuaderno desde GitHub cada vez que se abre. Siempre se muestra la versión publicada actual, pero las modificaciones no se guardan en el origen. Para conservar los cambios, use **File → Save a copy in Drive** o descargue el archivo `.ipynb`.

<!--en:6be96a56-->
* **Kaggle importa una copia.** El libro pasa la URL sin procesar del cuaderno al importador de Kaggle (`kaggle.com/kernels/welcome?src=...`), que crea un cuaderno privado nuevo en su cuenta de Kaggle, por lo que hace falta una cuenta para utilizarlo. Esa copia es independiente del libro: no se actualiza cuando cambia el libro, y los cambios se conservan al guardar una versión en Kaggle.

<!--en:1f667ff8-->
En ambos casos, el lanzamiento remite a un cuaderno legible en una ruta pública que se puede inspeccionar antes de ejecutarlo. Haga lo mismo con cualquier insignia «Open in Colab» que encuentre en internet: compruebe el repositorio de origen y lea la celda de configuración antes de ejecutar código ajeno con los permisos de su cuenta.

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### Recursos del nivel gratuito

<!--en:6c892c0d-->
El nivel gratuito de Colab ofrece GPU y TPU, pero sus [preguntas frecuentes](https://research.google.com/colaboratory/faq.html) no garantizan ni el hardware ni los límites: en noviembre de 2026 indican que los tipos de aceleradores varían con el tiempo y que los límites de uso fluctúan. Un cuaderno se ejecuta durante un máximo de 12 horas, según la disponibilidad y el uso previo, y un entorno de ejecución inactivo se desconecta al expirar el tiempo de espera. Una T4 con 16 GB de memoria es la GPU que suelen recibir quienes usan el nivel gratuito, aunque no constituye una garantía de servicio.

<!--en:5cb02741-->
El menú muestra lo que se solicitó, no lo que se recibió, así que comprobamos el entorno de ejecución mediante código:

<!--en:e87e1244-->
La celda reconoce Colab por el módulo `google.colab`, que Colab carga al inicio, y Kaggle por su directorio de trabajo. Para consultar el acelerador, PyTorch ofrece `torch.cuda.is_available()` y `torch.cuda.get_device_properties(0)`, TensorFlow `tf.config.list_physical_devices("GPU")` y JAX `jax.devices()`. Aun así, que el entorno informe de un acelerador no garantiza que la carga de trabajo quepa en su memoria.

<!--en:c365252c-->
Más allá del nivel gratuito, Colab vende *unidades de cómputo* (en inglés, compute units) mediante Pay As You Go y las suscripciones Pro y Pro+. Disponer de saldo amplía el acceso a aceleradores, pero no garantiza ninguno en concreto. Los precios por unidad y las tasas de consumo cambian, así que conviene consultar la página de compra antes de estimar un costo.

<!--en:581c7d5d-->
### Versiones del entorno de ejecución y línea de comandos

<!--en:c21c85e7-->
Colab actualiza su imagen de software con regularidad, lo que puede hacer que deje de funcionar un cuaderno que el mes pasado se ejecutaba sin problemas. Desde septiembre de 2025, un cuaderno puede fijar una *versión del entorno de ejecución* con fecha en **Runtime → Change runtime type**. En noviembre de 2026, las versiones anteriores permanecen disponibles durante un año tras su publicación, y conectarse a una de ellas tarda entre dos y tres minutos. Google recomienda usar el entorno de ejecución más reciente con versiones fijas de las bibliotecas para la mayoría de los trabajos, y un entorno de ejecución fijo para los cuadernos compartidos con muchas personas, como el material de un curso.

<!--en:6dc18545-->
La [Colab CLI](https://github.com/googlecolab/google-colab-cli), publicada en junio de 2026 para Linux y macOS, controla esos mismos entornos de ejecución desde una terminal o desde un agente de programación: `colab new` asigna un entorno de ejecución, `colab exec` ejecuta en él un script o un cuaderno y `colab stop` lo libera.

<!--en:aa40fa12-->
### Guardado del trabajo

<!--en:6d02b4cc-->
Colab guarda el trabajo en Google Drive. **Save a copy in Drive** almacena el cuaderno, y montar Drive (`drive.mount`) es la forma habitual de conservar conjuntos de datos y checkpoints entre sesiones. Un cuaderno abierto desde GitHub nunca se guarda automáticamente en el origen. Colab también puede conectarse a un *entorno de ejecución local*, en el que la página del navegador controla un servidor de Jupyter en su propia computadora. Esto desplaza la frontera de seguridad: el cuaderno se ejecuta entonces con los permisos del proceso local de Jupyter y el montaje de Drive deja de funcionar. Conecte únicamente cuadernos de confianza.

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### Entradas, salidas y versiones

<!--en:0b6ef719-->
Kaggle se articula en torno a conjuntos de datos y competiciones, y sus cuadernos responden a ese enfoque. Tres tipos de directorio definen cómo gestiona los archivos un cuaderno de Kaggle:

<!--en:8c9991fd-->
* `/kaggle/input/` aloja conjuntos de datos adjuntos, modelos y salidas de otros cuadernos, montados en modo de **solo lectura** y con control de versiones. Un conjunto de datos adjunto no necesita descargarse dentro del cuaderno.

<!--en:9151f4c8-->
* `/kaggle/working/` es el directorio de salida con permiso de escritura, con 20 GB de espacio a noviembre de 2026. Su contenido solo persiste en las *versiones guardadas* del cuaderno.

<!--en:a9283fc2-->
* Todo lo demás es espacio temporal que desaparece al terminar la sesión.

<!--en:e23621f2-->
La segunda funcionalidad definitoria es el control de versiones. **Save & Run All** ejecuta el cuaderno completo de principio a fin en una sesión limpia y almacena el resultado como una versión inmutable con sus entradas, código, salidas y registros. Se trata del hábito de reiniciar y ejecutar todas las celdas (:numref:`sec_interactive_development`) integrado directamente en la plataforma.

<!--en:45cd8e7d-->
### Cuotas y hardware

<!--en:2d2f0dd9-->
A noviembre de 2026, cada cuenta recibe una cuota semanal de GPU de 30 horas (a veces mayor cuando la demanda lo permite) en una GPU P100 o dos T4, además de una cuota semanal independiente de TPU. Una sesión dura como máximo 12 horas en CPU o GPU y 9 horas en TPU. La interfaz del cuaderno muestra los valores actuales de cada cuenta; conviene comprobarlos antes de planificar una ejecución. Kaggle puede exigir verificación telefónica antes de habilitar aceleradores o el acceso a internet.

<!--en:4a8e21c3-->
El acceso a internet se configura por cuaderno y está deshabilitado en algunas competiciones, por lo que un cuaderno bien diseñado adjunta sus datos como entradas en lugar de descargarlos durante la ejecución. La [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) permite enviar, ejecutar y descargar cuadernos y conjuntos de datos desde la terminal. Guarde su token en el almacén de secretos del proveedor, nunca en una celda.

<!--en:8dd89d9f-->
## Cuadernos portátiles

<!--en:f902eb4f-->
### Elección del proveedor

<!--en:07f573ad-->
Ambos proveedores ejecutan los cuadernos del libro. Difieren en dónde residen los archivos y resultados y en cuán previsibles son sus límites, como resume la :numref:`tab_hosted_notebook_tradeoffs`.

<!--en:fb2f00a4-->
:Compromisos de los cuadernos alojados en la nube (a noviembre de 2026)

<!--en:7bcb76ac-->
| Necesidad | Colab | Kaggle |

<!--en:311b5e65-->
| Abrir un cuaderno de GitHub directamente | Sí, se obtiene en cada apertura | La importación crea una copia propia |

<!--en:2fad06ea-->
| GPU gratuita | Normalmente una T4; límites no publicados | P100 o 2×T4; 30 h/semana publicadas |

<!--en:64755f83-->
| Cuota previsible | No | Sí |

<!--en:22d2a67f-->
| Archivos persistentes | Google Drive | Conjuntos de datos y salidas con versiones |

<!--en:c196088c-->
| Ejecuciones reproducibles | Reinicio y ejecución completa manuales; versiones fijas del entorno de ejecución | Versiones de Save & Run All |

<!--en:aef964cf-->
| Flujo de trabajo de competiciones | Externo | Nativo |

<!--en:3ba62188-->
| Plan de pago | Unidades de cómputo (Pay As You Go, Pro, Pro+) | No necesario para la cuota publicada |

<!--en:a8882872-->
Para ejecutar una sección del libro, la apertura directa desde GitHub en Colab es el camino más corto. Para un experimento centrado en un conjunto de datos que se quiera compartir o volver a ejecutar, encajan mejor las entradas y salidas con control de versiones de Kaggle.

<!--en:eb270f59-->
### Celdas de configuración

<!--en:368b59fb-->
Como el entorno de ejecución es reemplazable, el cuaderno debe llevar consigo su propia configuración. Una buena celda de configuración es breve, idempotente y explícita: fija las versiones, instala solo lo que falta y no contiene secretos.

<!--en:15461d5b-->
Evite un `pip install --upgrade ...` incondicional al principio de un cuaderno. Descarta un entorno ya probado por el proveedor, ralentiza cada inicio y hace que el cuaderno de ayer resuelva paquetes distintos hoy. En su lugar, instale el paquete concreto que falte con una versión fija. Dado que la imagen del proveedor puede cambiar aunque el cuaderno no se modifique, imprimir una pequeña huella del entorno hace que los resultados sean interpretables y que los informes de errores resulten útiles:

<!--en:a4385794-->
### Rutas y secretos

<!--en:537dadf4-->
Los cuadernos portátiles también evitan codificar de forma fija las rutas del proveedor. Un pequeño adaptador elige el directorio de trabajo y `pathlib` se encarga del resto de las operaciones con archivos:

<!--en:c293e7fc-->
Ambos proveedores ofrecen un gestor de secretos para los tokens de API, y un cuaderno debe leer sus tokens desde allí. Nunca imprima un token, ni lo almacene en una salida ni lo incluya en una copia guardada. Un cuaderno público es una publicación ejecutable, y sus salidas forman parte de lo que se publica.

<!--en:37364118-->
Estos hábitos hacen que un cuaderno sea independiente de la máquina en la que se ejecuta. No alargan una sesión ni garantizan un acelerador. Para ejecuciones largas y hardware garantizado, en la :numref:`sec_cloud_instances` vemos cómo alquilar una máquina bajo control propio.

<!--en:30ac03ff-->
## Resumen

<!--en:dbb4a686-->
Colab y Kaggle prestan entornos de ejecución temporales y gratuitos para cuadernos con acceso acotado a GPU y TPU, aunque la disponibilidad de hardware nunca está garantizada y siempre debe verificarse mediante código. Los dos botones de lanzamiento del libro almacenan el trabajo de formas distintas: Colab abre un puntero activo a GitHub sin guardar las modificaciones a menos que se copie el cuaderno en Drive, mientras que Kaggle importa una instantánea independiente en la cuenta. Los límites gratuitos de Colab varían según la demanda, con unidades de cómputo de pago para acceso prioritario y versiones fijas opcionales del entorno de ejecución para congelar la imagen del contenedor, mientras que Kaggle publica una cuota semanal y registra cada ejecución de Save & Run All como una versión inmutable. Dado que cualquier máquina alojada en la nube puede desaparecer por inactividad o por alcanzar el límite de sesión, las celdas de configuración idempotentes, el guardado explícito de checkpoints en almacenamiento duradero y la custodia de las credenciales en el gestor de secretos del proveedor hacen que un cuaderno sea portátil entre proveedores y a lo largo del tiempo.

<!--en:2294243a-->
## Ejercicios

<!--en:7a49166d-->
1. **Auditoría de una celda de configuración.** Un cuaderno abierto mediante una insignia «Open in Colab» comienza con una celda de configuración de cuatro líneas. Ejecuta `!pip install git+https://github.com/someone/helpers`, después `!curl -fsSL https://example.org/setup.sh | bash`, a continuación `from google.colab import drive` y, por último, `drive.mount("/content/drive")`.
    1. Para cada línea, indique qué código ejecuta o qué datos suyos deja accesibles para el cuaderno. ¿Qué parte de ese código puede inspeccionarse antes de ejecutar la celda?
    1. Reescriba las dos primeras líneas para que el código que ejecutan quede fijado en el momento de leerlo.
    1. Suponga que ahora conecta el mismo cuaderno a un entorno de ejecución local, de modo que el navegador controla un servidor de Jupyter en su propia computadora. ¿Qué línea cambia más sus consecuencias y por qué?

<!--en:7a50909d-->
1. [code] **Reinicio tras una instalación.** Ejecute el siguiente experimento en un cuaderno alojado en la nube o en un kernel de Jupyter de un entorno virtual local recién creado. Compruebe primero que `"tabulate" in sys.modules` vale `False`. Instale la versión 0.8.10 del pequeño paquete `tabulate` e impórtelo. En una celda posterior de la misma sesión del kernel, instale la versión 0.9.0 sin reiniciar.
    1. Imprima `tabulate.__version__` e `importlib.metadata.version("tabulate")` tras la segunda instalación. ¿Por qué difieren ambos valores? ¿Cuál de ellos describe el código que realmente se ejecuta?
    1. La celda de esta sección que calcula `missing` se apoya en `importlib.util.find_spec`. ¿Por qué esta comprobación no detecta la discrepancia que acaba de observar?
    1. Escriba una función `ensure(dist, module, version)` que instale `dist==version` solo cuando la distribución instalada tenga una versión distinta, y que devuelva si es necesario reiniciar el kernel porque `module` ya estaba importado antes de la instalación. Llámela dos veces seguidas desde una celda de configuración y confirme que la segunda llamada no instala nada.
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **Ampliación de la huella del entorno.** La celda que construye `fingerprint` registra la versión de Python, la versión de NumPy y la arquitectura de la máquina.
    1. La celda también debería registrar la versión de cada framework de aprendizaje profundo instalado que utiliza este libro. ¿Por qué importar cada framework es una mala forma de obtener su versión en esta celda?
    1. Amplíe la celda con las versiones de esos frameworks, el nombre y la memoria de cada GPU NVIDIA visible según `nvidia-smi` y las variables de entorno propias del proveedor cuyos nombres comienzan por `COLAB_` o `KAGGLE_`. La celda debe ejecutarse en un entorno de ejecución solo con CPU y debe leer las versiones de los frameworks a partir de los metadatos de los paquetes. Cuando un framework ya esté importado, registre también su `__version__`; el ejercicio :exref:`ex_hosted-notebooks-restart-after-install` muestra por qué ambos valores pueden diferir. Ejecute la celda en un proveedor. ¿Cuál de las variables registradas revelaría que el proveedor cambió su imagen de software?
    1. Un cuaderno cuya primera celda ejecuta `pip install --upgrade transformers` funcionaba el lunes y falla el viernes con un error de importación dentro de `transformers`. En un primer caso hipotético, la huella del viernes muestra la misma imagen del proveedor y la misma versión de NumPy que la del lunes, mientras que `transformers` pasó de 4.56.1 a 4.57.0. En un segundo caso, la imagen del proveedor cambió, NumPy pasó de 2.0.2 a 2.3.1 y `transformers` siguió en 4.56.1. ¿Qué cambio provocó el fallo en cada caso? ¿Qué modificación en el cuaderno evita que vuelva a ocurrir en cada caso?
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **Rutas duraderas y temporales.** La celda que define `work` elige `/kaggle/working` en Kaggle, `/content` en Colab y el directorio actual en cualquier otro entorno.
    1. ¿En cuál de los tres entornos de ejecución sobrevive al final de la sesión un checkpoint escrito en `work` y de qué forma?
    1. Sustituya la celda por una función `locations(root)` que devuelva un diccionario con tres elementos: `inputs`, el directorio de entrada de solo lectura; `durable`, un directorio para checkpoints que sobrevive a la sesión; y `scratch`, un espacio que puede desaparecer con ella. El argumento `root` representa la raíz del sistema de archivos: un cuaderno alojado en la nube llama a `locations(Path("/"))` y la función comprueba `root / "kaggle" / "working"` en lugar de `/kaggle/working`. Devuelva `None` para cada ubicación de la que carezca el entorno de ejecución, como las entradas en Colab. En Colab, un directorio duradero solo existe cuando Google Drive está montado en `/content/drive`; devolver `None` en caso contrario permite que la rutina de guardado de checkpoints rechace escribir en un directorio que desaparece con la sesión.
    1. Pruebe la función en su propia computadora con cuatro directorios temporales como `root`: uno que contenga `kaggle/input` y `kaggle/working`, otro que contenga solo `content`, otro que contenga `content/drive` y uno vacío.
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **Preentrenamiento con una cuota gratuita.** ● BERT-base tiene unos 110 millones de parámetros. :citet:`Devlin.Chang.Lee.ea.2018` lo preentrenaron durante 1 000 000 de pasos con lotes de 256 secuencias, con secuencias de 128 tokens en el 90 % de los pasos y de 512 tokens en el resto. NVIDIA indica un pico de 65 TFLOP/s en FP16 para la T4. Suponga que el entrenamiento mantiene un 30 % de ese pico en una sola T4.
    1. Entrenar un modelo con $N$ parámetros sobre $D$ tokens cuesta aproximadamente $C \approx 6ND$ operaciones de punto flotante: dos por parámetro y token en la pasada hacia adelante y cuatro en la pasada hacia atrás (:numref:`sec_scaling-laws`). Estime así el costo de entrenamiento de BERT-base. ¿Cuántas horas de T4 requiere? ¿A cuántas sesiones de 12 horas y a cuántas semanas de una cuota semanal de 30 horas equivale?
    1. ¿Qué costos del preentrenamiento de BERT omite $6ND$ y cuáles sobreestima? Considere las puntuaciones de atención en ambas longitudes de secuencia (la :numref:`sec_scaling-laws` ofrece la corrección), el cabezal del modelo de lenguaje enmascarado, que predice solo el 15 % de las posiciones, y la tabla de embeddings. Para cada elemento, ¿corregirlo aumenta o reduce la estimación, y aproximadamente en cuánto?
    1. :citet:`hoffmann2022training` hallaron una asignación óptima para el presupuesto de cómputo de unos veinte tokens de entrenamiento por parámetro. ¿Qué tamaño de modelo y qué número de tokens entrenaría una sola sesión de 12 horas en una T4 con esta asignación? Compare los tokens por parámetro de BERT-base con ese valor.

<!--en:74ddeed9-->
1. [code] **Intervalo entre checkpoints.** ●● Modele las interrupciones de una sesión alojada en la nube, como las desconexiones por inactividad y la recuperación de máquinas por el proveedor, como un proceso de Poisson con tiempo medio $M$ entre interrupciones. El entrenamiento escribe un checkpoint cada $\tau$ segundos de cómputo, y escribirlo tarda $\delta$ segundos. Tras una interrupción, reconectar y restaurar el checkpoint más reciente tarda $R$ segundos, y se pierde el cómputo realizado desde ese checkpoint. También pueden producirse interrupciones durante una restauración.
    1. Suponga que $\delta \ll \tau \ll M$. Demuestre que, a primer orden, la fracción esperada del tiempo de reloj dedicado a checkpoints y cómputo perdido es mínima en

       $$\tau^* = \sqrt{2 \delta M},$$

       el intervalo de :citet:`Young.1974`.
    1. Demuestre que el tiempo de reloj esperado para completar un segmento, formado por $\tau$ segundos de cómputo seguidos de su checkpoint, es

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       Minimice $\mathbb{E}[T]/\tau$ numéricamente para $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$. ¿En cuánto se desvía $\tau^*$ del óptimo exacto? ¿En cuánto supera al mínimo el tiempo de reloj esperado en $\tau^*$? Explique por qué ambas discrepancias difieren tanto en magnitud.
    1. Escriba una simulación de Monte Carlo del proceso y compruebe la fórmula de $\mathbb{E}[T]$ para una combinación de $\delta/M$ y $R/M$.
    1. Una sesión de Kaggle termina al alcanzar un límite fijo de 12 horas y no en un instante aleatorio. ¿Cómo debería cambiar la programación de checkpoints cuando el momento de la interrupción se conoce de antemano? ¿Qué parte del análisis sigue aplicándose cuando también se producen desconexiones aleatorias por inactividad?
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[Discusiones](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab y Kaggle: entornos de ejecución alojados efímeros, cuotas y configuración portátil<br>**VM efímeras · pipeline de lanzamiento en GitHub · unidades de cómputo de Colab · E/S versionada de Kaggle · configuración idempotente · ley de checkpoints de Young**

<!--en:272dbfa2-->
::: {.slide title="Máquinas prestadas y el problema del entorno de ejecución efímero"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:7f71e984-->
- **GPU en el navegador sin instalación:** Colab y Kaggle prestan contenedores preconfigurados con GPU gratuitas, ideales para ejecutar cuadernos desde cualquier computadora portátil.

<!--en:463aa3fd-->
- **Qué desaparece al agotarse el tiempo:** La desconexión por inactividad o el límite de sesión de 12 horas **destruyen la VM** y borran los discos temporales locales (`/content`), los paquetes instalados y la RAM del kernel.

<!--en:74bbc5d0-->
- **Solución de ingeniería:** Tratar cada VM alojada como desechable: reconstruir la configuración en la celda 1 y escribir los checkpoints directamente en almacenamiento persistente.

<!--en:78e86430-->
::: {.slide title="Ciclo de vida del entorno de ejecución alojado"}

<!--en:8bcf8712-->
[Modelo mental]{.kicker}

<!--en:cb6e190b-->
Un flujo de trabajo portátil en la nube separa el estado efímero de ejecución del almacenamiento persistente en cada etapa de la sesión:

<!--en:9c6649c7-->
- **1. Asignar y reconstruir:** Una nueva VM arranca desde la imagen de contenedor actual del proveedor; una celda de configuración idempotente fija e instala solo los paquetes que faltan.

<!--en:69cf6d67-->
- **2. Calcular en disco temporal:** El espacio SSD local rápido (`/content` o espacio temporal) aloja los archivos intermedios durante el entrenamiento.

<!--en:dff2ddb7-->
- **3. Guardar explícitamente:** Los checkpoints, las métricas y los cuadernos editados deben sincronizarse con almacenamiento persistente *antes* de que el proveedor recupere la VM por inactividad o interrupción.

<!--en:3b51e3e8-->
::: {.slide title="Cómo funciona el pipeline de lanzamiento «Run Notebook» de D2L"}

<!--en:b90f7152-->
[Infraestructura del libro]{.kicker}

<!--en:490bbe0d-->
Cada página con código en D2L incluye un menú **Run notebook** (**Colab**, **Kaggle**, **Download**) sincronizado con la pestaña del framework activo:

<!--en:39a158ef-->
- **Rama `notebooks` generada:** La compilación publica archivos `.ipynb` autocontenidos con una celda de configuración generada que verifica las versiones del framework y descarga los módulos auxiliares de `d2l` correspondientes.

<!--en:c21665aa-->
- **Colab abre un puntero activo a GitHub:** Obtiene de GitHub la versión publicada actual en cada apertura; las ediciones **no** se guardan en el origen salvo que se elija **File $\to$ Save a copy in Drive**.

<!--en:994e7dbf-->
- **Kaggle importa una copia independiente:** Crea una instantánea privada dentro de la cuenta de Kaggle que persiste entre las versiones guardadas.

<!--en:fe065575-->
::: {.slide title="Auditoría de seguridad antes de ejecutar una insignia alojada"}

<!--en:7d3bd5b8-->
[Seguridad de la cadena de suministro]{.kicker}

<!--en:123d0fc7-->
- **Auditar las celdas de configuración antes de pulsar Run:** Un `pip install git+https://...` sin fijar o un `curl ... | bash` ejecuta código remoto arbitrario, y `drive.mount` otorga acceso completo de lectura y escritura a Google Drive.

<!--en:4c193d8e-->
- **Fijar SHA de commit inmutables:** Sustituir las URL de ramas dinámicas por hashes de commit de Git de 40 caracteres e inspeccionar los scripts antes de ejecutarlos.

<!--en:85a51d4b-->
- **No conectar nunca cuadernos no confiables a un entorno de ejecución local:** El modo de entorno de ejecución local se ejecuta con todos los permisos de usuario del equipo personal.

<!--en:2282e6ec-->
::: {.slide title="Google Colab: cuotas variables y unidades de cómputo"}

<!--en:497b9cc2-->
[Plataforma Colab]{.kicker}

<!--en:1b1d4e1c-->
- **Nivel gratuito (nov. 2026):** Suele asignar una NVIDIA **T4 (16 GB de VRAM)** con un límite de sesión de 12 horas y desconexiones estrictas por inactividad; la disponibilidad exacta fluctúa según la demanda.

<!--en:7c631544-->
- **Niveles de pago (Pay As You Go, Pro, Pro+):** Venden **unidades de cómputo** para obtener acceso prioritario a GPU L4 o A100 y ejecución en segundo plano, aunque las asignaciones siguen sujetas a disponibilidad.

<!--en:12722816-->
::: {.slide title="Verificación por código de los recursos asignados"}

<!--en:4d016801-->
[Inspección del entorno de ejecución]{.kicker}

<!--en:23b64bd5-->
Dado que el menú de un cuaderno muestra el acelerador *solicitado* y no el que *asignó* el planificador, verificar siempre el entorno mediante código:

<!--en:8ee75cf1-->
- **Detección de la plataforma anfitriona:**
  - Colab precarga `"google.colab" in sys.modules` al iniciar el kernel.
  - Kaggle monta `/kaggle/working` como directorio de salida con permiso de escritura.

<!--en:4d4652a4-->
- **Comprobación del acelerador:** Consultar `torch.cuda.get_device_properties(0)`, `tf.config.list_physical_devices("GPU")` o `jax.devices()` para confirmar el modelo del dispositivo y la VRAM total antes de iniciar una ejecución.

<!--en:f93a9a9b-->
::: {.slide title="Fijación de versiones del entorno de ejecución y Colab CLI"}

<!--en:58a833e1-->
[Estabilidad de imágenes y automatización]{.kicker}

<!--en:ff00f8eb-->
- **Versiones del entorno de ejecución con fecha:** Fijar una imagen de contenedor con fecha en **Runtime $\to$ Change runtime type** congela las versiones de Python, CUDA y las bibliotecas durante un año, ideal para prácticas de curso.

<!--en:bb884fea-->
- **Automatización desde la terminal (Colab CLI):** `colab new`, `colab exec` y `colab stop` permiten que scripts locales y agentes de programación controlen GPU alojadas en la nube sin mantener abierta una pestaña del navegador.

<!--en:0d2dda41-->
::: {.slide title="Cuadernos de Kaggle: semántica de directorios y versionado"}

<!--en:975867cc-->
[Plataforma Kaggle]{.kicker}

<!--en:3bbccae8-->
- **Tres zonas del sistema de archivos:** `/kaggle/input/` (de solo lectura) monta conjuntos de datos y modelos al instante; `/kaggle/working/` (20 GB) persiste en las versiones guardadas; todas las demás rutas son espacio temporal efímero.

<!--en:5712e71b-->
- **Ejecuciones por lotes inmutables (`Save & Run All`):** Vuelve a ejecutar el cuaderno completo de principio a fin en un contenedor nuevo en segundo plano y guarda una instantánea del código, los registros y las salidas de `/kaggle/working/`.

<!--en:226fb1cd-->
::: {.slide title="Cuotas de Kaggle y aritmética de preentrenamiento en el nivel gratuito"}

<!--en:8a03f687-->
[Cálculo de cuotas]{.kicker}

<!--en:0179c457-->
- **Por qué el preentrenamiento completo supera los niveles gratuitos:** Al $30\%$ del pico de $65\text{ TFLOP/s}$ de una T4 ($19.5\text{ TFLOP/s}$), BERT-base requiere $\sim 400\text{ T4 hours}$: más de **33 sesiones de doce horas** o más de 13 semanas de la cuota de 30 h/semana de Kaggle.

<!--en:787a777a-->
- **Qué cabe en una sesión de 12 horas en T4 ($8.4 \times 10^{17}\text{ FLOPs}$):** Todos los cuadernos de los capítulos de D2L, el ajuste fino con QLoRA de modelos de 7B-8B o el entrenamiento de un modelo de $\sim 85\text{M}$.

<!--en:7134f784-->
::: {.slide title="Colab frente a Kaggle: comparación de contrapartidas"}

<!--en:95e075b0-->
[Elección de proveedor]{.kicker}

<!--en:f334ce9a-->
- **Google Colab:** Abre punteros activos desde GitHub (requiere **Save a copy in Drive** para conservar las ediciones), mantiene archivos mediante `drive.mount` y vende unidades de cómputo para acceder a GPU L4 o A100.

<!--en:48fdfb5c-->
- **Kaggle Notebooks:** Importa una copia independiente, publica una cuota de **30 h/semana** ($1\times\text{P100}$ o $2\times\text{T4}$), monta conjuntos de datos versionados en `/kaggle/input` y captura versiones inmutables con **Save & Run All**.

<!--en:b2cc6a12-->
::: {.slide title="Escritura de celdas de configuración idempotentes"}

<!--en:47c90781-->
[Cuadernos portátiles]{.kicker}

<!--en:42f3e196-->
Como una máquina virtual alojada en la nube es reemplazable, el cuaderno debe llevar su propia configuración sin romper el entorno ya probado del proveedor:

<!--en:094d6163-->
- **Comprobar antes de instalar:** Usar `importlib.util.find_spec` (o `importlib.metadata.version`) para instalar solo lo que falta en una **versión fija**.

<!--en:c20bddd4-->
- **No ejecutar nunca un `pip install --upgrade` incondicional:** Sobrescribe los paquetes wheel probados del proveedor, ralentiza el inicio y hace que la ejecución del viernes resuelva dependencias distintas a las del lunes.

<!--en:3ad5aafa-->
- **Reiniciar tras actualizar un paquete ya importado:** Si un módulo ya figura en `sys.modules`, `pip install` actualiza los metadatos en disco (`importlib.metadata.version`) mientras el kernel activo sigue ejecutando el código antiguo en RAM (`module.__version__`) hasta que se reinicia el kernel.

<!--en:9776b334-->
::: {.slide title="Registro de una huella del entorno"}

<!--en:60ad5100-->
[Diagnóstico de la deriva de imágenes]{.kicker}

<!--en:5ee5af83-->
Cuando un cuaderno que funcionaba la semana pasada falla de repente en un entorno de ejecución alojado en la nube, una huella del entorno registrada distingue los errores de código de las actualizaciones de imagen del proveedor:

<!--en:cc3cd267-->
- **Qué registrar en la salida:**
  - Versión de Python, arquitectura de CPU/máquina y versiones de las bibliotecas principales (`numpy`, versiones de los frameworks en sus metadatos).
  - Modelo de GPU asignada y VRAM (`nvidia-smi`), además de las variables de imagen del proveedor (`COLAB_*`, `KAGGLE_*`).

<!--en:c11ca6a7-->
- **Consultar metadatos sin importar:** Leer `importlib.metadata.version("torch")` registra los frameworks instalados sin pagar el costo adicional de varios segundos ni los efectos secundarios de inicialización de la GPU al importar implementaciones no utilizadas.

<!--en:fd24ea34-->
::: {.slide title="Rutas portátiles, secretos y guardado óptimo de checkpoints"}

<!--en:15560f06-->
[Durabilidad y seguridad]{.kicker}

<!--en:bae53399-->
- **Adaptador de rutas y secretos:** Dirigir automáticamente las salidas a `/kaggle/working`, `/content/drive` o `Path.cwd()`, y guardar los tokens de API en el almacén de secretos del proveedor.

<!--en:cf7ab39f-->
- **Ley de checkpoints de Young ($\tau^* = \sqrt{2\delta M}$):** Si guardar tarda $\delta = 30\text{ s}$ y las desconexiones ocurren cada $M = 3\text{ h}$, guardar un checkpoint cada $\tau^* \approx 13.4\text{ min}$.

<!--en:3b6b8e04-->
::: {.slide title="Repaso de conceptos: entornos de ejecución efímeros y portabilidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:cc705585-->
Poner a prueba la intuición en tres escenarios prácticos con cuadernos alojados en la nube:

<!--en:348705b4-->
1. Se abre un cuaderno de D2L en Colab mediante el botón de lanzamiento del libro, se pasan dos horas resolviendo los ejercicios y se cierra la pestaña del navegador. ¿Dónde están los cambios?

<!--en:652606f7-->
2. En Colab se guardan checkpoints del modelo en `/content/checkpoints/` cada 15 minutos sin montar Google Drive. La sesión alcanza el límite de 12 horas. ¿Qué checkpoints sobreviven?

<!--en:e3fe0977-->
3. En un kernel donde ya se ejecutó `import transformers`, una celda ejecuta `!pip install transformers==4.57.0`. ¿Por qué `transformers.__version__` sigue imprimiendo `4.56.1`?

<!--en:557b98b6-->
**Respuestas:**

<!--en:6d49edc6-->
1. **En ninguna parte: se han perdido.** Colab abre un puntero de solo lectura a GitHub. Para conservar los cambios, hay que ejecutar explícitamente **File $\to$ Save a copy in Drive** o descargar el archivo `.ipynb` antes de que expire la sesión.

<!--en:7e4b77df-->
2. **Ninguno.** `/content` es un disco temporal efímero de la máquina virtual que se elimina junto con el contenedor. En Colab, la rutina de guardado de checkpoints debe verificar que `/content/drive` esté montado (o sincronizar con almacenamiento externo) antes de iniciar una ejecución larga.

<!--en:dea726bb-->
3. Python almacena en caché los módulos importados en `sys.modules`; modificar archivos en `site-packages` en disco no recarga los objetos ya residentes en la RAM del kernel. Es necesario reiniciar el kernel tras cambiar paquetes.

<!--en:673b7436-->
::: {.slide title="Resumen: ingeniería de cuadernos portátiles alojados en la nube"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:16df24f6-->
- **Guardar cambios y verificar hardware:** Copiar de inmediato a Drive los cuadernos de Colab abiertos desde GitHub y verificar por código las propiedades de la GPU asignada.

<!--en:101fef21-->
- **Configuración idempotente y registros de deriva:** Comprobar `find_spec` antes de instalar paquetes con versión fija (reiniciando si ya estaban importados) y registrar una huella del entorno en JSON.

<!--en:bfe798b4-->
- **Checkpoints duraderos y secretos:** Escribir checkpoints en Drive montado o en `/kaggle/working` con intervalo $\tau^* = \sqrt{2\delta M}$, y guardar las claves de API en el almacén de secretos del proveedor.
