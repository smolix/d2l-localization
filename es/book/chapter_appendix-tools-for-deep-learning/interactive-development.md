<!--en:cf0ae197-->
# Cuadernos

<!--en:4b265849-->
Todas las secciones leídas hasta ahora presentan el código junto al texto, con la salida de cada celda de código impresa debajo. Al leerlas, es posible que haya querido modificar alguna de esas celdas: probar una tasa de aprendizaje menor, una capa más ancha o la mitad de los datos de entrenamiento, y ver qué ocurre. El libro está pensado para ello. Cada sección es un cuaderno de Jupyter, un único documento que reúne texto, matemáticas, código y resultados, y que se puede editar y ejecutar celda por celda.

<!--en:222e5070-->
Ejecutar celdas de una en una plantea una pregunta que nunca surge con un script: ¿qué código produjo el resultado que aparece en pantalla? Un cuaderno recuerda todo lo que se ha ejecutado y en el orden en que se ejecutó, y ese orden no tiene por qué coincidir con el de la página. Por consiguiente, un cuaderno puede mostrar un resultado que nadie, ni siquiera su autor, puede reproducir tras un reinicio. La solución consiste en reiniciar el cuaderno y ejecutarlo desde el principio antes de confiar en un resultado o compartirlo.

<!--en:67c5ee3e-->
A continuación explicamos dónde guarda su estado un cuaderno y cómo comprobarlo, cómo configurar los cuadernos del libro en su propia máquina y cómo trabajar con ellos desde un editor y en una GPU remota. Si prefiere no instalar nada, en la :numref:`sec_hosted_notebooks` se ejecutan los mismos cuadernos de forma gratuita en Colab o Kaggle. Si necesita más hardware del que ofrece su computadora portátil, consulte la :numref:`sec_cloud_instances`.

<!--en:223df25a-->
## El modelo de ejecución de los cuadernos

<!--en:ca31af2b-->
Un script de Python convencional se vuelve a ejecutar desde el principio cada vez, de modo que un paso lento, como cargar y preprocesar un conjunto de datos, se repite en cada experimento. Un cuaderno mantiene activo un proceso de Python (el *kernel*) entre ejecuciones: los datos se cargan una sola vez y luego se puede iterar sobre el modelo tantas veces como se desee mientras los datos permanecen en memoria. Los gráficos integrados y las explicaciones intercaladas hacen que este modelo de ejecución resulte útil tanto para la docencia como para la investigación.

<!--en:9b8fb374-->
Esa misma memoria sobrevive además al código que la llenó: una variable conserva su valor incluso después de editar o eliminar la celda que se lo asignó. Por tanto, necesitamos saber dónde reside este *estado* y cuánto dura.

<!--en:753d0092-->
### El documento y el kernel

<!--en:8389c217-->
Un cuaderno consta de dos partes. El *documento* almacena las celdas y las salidas guardadas: es lo que se lee, se comparte y se confirma en el repositorio. El *kernel* mantiene el estado activo: módulos importados, variables, generadores de números aleatorios, archivos abiertos, programas compilados y memoria del acelerador. El documento ordena las celdas de arriba abajo; el kernel solo conoce el orden en que se *ejecutaron*. Confundir ambos órdenes provoca muchos errores en los cuadernos.

<!--en:3fa3a42f-->
![El documento ordena las celdas de arriba abajo; el kernel acumula el estado según el orden de ejecución. Reiniciar y ejecutar todo reproduce el orden del documento (el único que puede reproducir quien lee) y pone de manifiesto la discrepancia.](../img/tools-kernel-state.svg)

<!--en:33eb86c8-->
La :numref:`fig_tools_kernel_state` muestra el fallo clásico. Durante una sesión de edición, se ejecutó primero una celda de carga de datos y luego se escribió *encima* una celda de definición del modelo; todo funcionó porque el kernel ya tenía `data` en memoria. Ahora el documento cuenta una historia que nunca ocurrió. Quien ejecute las celdas en el orden mostrado, o usted mismo mañana tras un reinicio, se encontrará con un `NameError`.

<!--en:2810c168-->
Los contadores de ejecución (`In [3]`, `In [1]`, …) numeran las ejecuciones de celdas desde que arrancó el kernel; son pistas históricas, no un grafo de dependencias. El siguiente par de celdas muestra un estado benigno que respeta el orden del documento: la segunda celda funciona solo porque la primera ya se ejecutó.

<!--en:7e12c6e4-->
Esa dependencia es correcta porque sigue el orden de lectura. En cambio, una celda que depende de una asignación situada *debajo* o de una celda eliminada posteriormente no lo es. Mantenga las celdas pequeñas, separe las definiciones de funciones de los experimentos y pase los datos de forma explícita en lugar de modificar variables globales entre muchas celdas.

<!--en:27209795-->
### Reiniciar y ejecutar todo

<!--en:2959c439-->
**Reiniciar el kernel y ejecutar todas las celdas** descarta el estado acumulado del kernel y vuelve a ejecutar el documento desde cero, en orden de lectura. Así se detectan el estado oculto del kernel y las dependencias de orden antes de compartir un cuaderno. Ejecútelo antes de guardar, compartir o confirmar un cuaderno en Git. La compilación del libro aplica la misma prueba: ejecuta cada cuaderno de arriba abajo en un kernel nuevo, y las salidas del sitio web proceden de esas ejecuciones.

<!--en:7f44237f-->
## Ejecución del libro en local

<!--en:70591487-->
### Configuración inicial

<!--en:73dc16fc-->
Los resultados numéricos e incluso las API cambian entre versiones de paquetes, por lo que el libro fija sus entornos. El archivo comprimido de cuadernos de cada framework (:numref:`chap_installation`) contiene los cuadernos, el paquete `d2l` y los archivos de bloqueo de `uv` para un entorno de CPU y uno de GPU. Desde el directorio extraído, cree el entorno una vez e inicie JupyterLab en él:

<!--en:20a82c89-->
En Linux con una GPU NVIDIA, sincronice `pylock.gpu.toml` en su lugar. La opción `--no-sync` impide que uv altere el entorno fijado por el archivo de bloqueo. Un clon del [repositorio de GitHub](https://github.com/smolix/d2l-neu) construye en cambio sus entornos con `make` (como configuraremos en la :numref:`sec_developers_guide`).

<!--en:6ffb4182-->
El *kernel* seleccionado dentro de un cuaderno debe pertenecer al entorno donde se instalaron los paquetes. Un servidor de Jupyter puede ver muchos kernels; su propio proceso de Python no determina cuál ejecuta el cuaderno.

<!--en:ff792284-->
### Comprobación básica rápida

<!--en:1f8f1679-->
Antes de modificar código, registre una comprobación compacta de identidad:

<!--en:57f1fb0a-->
Con una sola celda se detectan dos errores habituales de configuración: un kernel de un entorno equivocado (`sys.executable` apunta a una ruta inesperada) y un cuaderno abierto desde un directorio donde las rutas relativas a los datos dejan de resolverse. La celda abrevia el directorio personal como `~` e imprime solo el último componente del directorio de trabajo, de modo que su salida guardada no revele ninguna ruta personal.

<!--en:ef26507e-->
## Trabajo desde un editor

<!--en:53f4fc5a-->
### JupyterLab

<!--en:479463d2-->
[JupyterLab](https://jupyterlab.readthedocs.io/) combina un explorador de archivos, un editor de cuadernos, terminales, un editor de texto, depuración integrada y una vista de los kernels en ejecución. Lo esencial se mantiene estable aunque la interfaz evolucione:

<!--en:178326f0-->
* Ejecute una celda con `Shift+Enter`; use una pestaña de terminal para `uv`, Git e inspeccionar archivos.

<!--en:f0cc71a4-->
* Seleccione el kernel por el nombre del entorno y verifique después `sys.executable`.

<!--en:231e866f-->
* Interrumpa un cálculo largo antes de reiniciar. El reinicio libera el estado de Python y, normalmente, la memoria del acelerador asignada a ese proceso.

<!--en:e9399101-->
* Use **Restart Kernel and Run All Cells** antes de guardar un resultado para otras personas.

<!--en:fe509628-->
* Revise el panel **Running** y detenga los kernels que ya no utilice: cerrar una pestaña del navegador no detiene su kernel, y un kernel huérfano puede retener gigabytes de memoria de la GPU.

<!--en:6be69e8a-->
### VS Code

<!--en:b58c4d03-->
[Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) permite editar y ejecutar archivos `.ipynb` con selección de kernel, inspector de variables, depuración por celdas y diferencias adaptadas a cuadernos. Abra el directorio extraído como carpeta, elija el intérprete del entorno creado anteriormente y selecciónelo como kernel del cuaderno.

<!--en:e23b263d-->
Cuando un cuaderno crece hasta convertirse en un proyecto, VS Code permite navegar entre definiciones, ejecutar pruebas, formatear código y revisar diferencias de Git. Mantenga la lógica comprobable en módulos `.py` y reserve el cuaderno para las explicaciones y el registro de experimentos. Este repositorio incluye también una extensión de VS Code para el flujo de edición del libro (cambio de vista entre frameworks, vista previa de diapositivas y sincronización de cambios con la fuente), descrita en la :numref:`sec_developers_guide`.

<!--en:e6bcea0e-->
### Depuración y medición de tiempos

<!--en:1b50ae66-->
Una excepción detiene la celda pero no el kernel, que conserva la traza de ejecución junto con todas las variables. Por eso, ejecutar `%debug` en la celda siguiente abre un depurador en el marco de ejecución donde se lanzó la excepción. Use el depurador del cuaderno cuando el kernel lo admita, o traslade una pequeña llamada que falle a un módulo y depúrela en una terminal. Evite los bloques `try/except` genéricos que solo imprimen «failed»: descartan el tipo de excepción y la ubicación necesarios para el diagnóstico. Para mediciones rápidas, IPython ofrece comandos mágicos integrados:

<!--en:39fd9c98-->
Una advertencia al medir tiempos en aceleradores: las operaciones en GPU son asíncronas, de modo que un temporizador en el sistema anfitrión puede medir solo el envío del trabajo, no su finalización. Sincronice explícitamente (o utilice las utilidades de medición del framework), caliente primero los kernels compilados y registre las formas, la precisión, el dispositivo y las versiones de las bibliotecas junto con la medición.

<!--en:ae85488c-->
## Máquinas remotas

<!--en:6d505928-->
El editor, el servidor de cuadernos, el kernel y el acelerador no tienen por
qué estar en la misma máquina. Una configuración habitual consiste en ejecutar
JupyterLab junto a la GPU mientras se edita desde una computadora portátil.

<!--en:2e3a3795-->
![Un editor local accede a un servidor y a un kernel de Jupyter remotos mediante un túnel SSH; el acelerador permanece conectado al kernel remoto.](../img/tools-remote-layers.svg)

<!--en:1502e546-->
Vincule el servidor remoto a la interfaz de loopback y reenvíelo mediante SSH:

<!--en:522d12fb-->
A continuación, abra localmente la URL con token `http://127.0.0.1:8888/...`.
Nunca vincule un servidor de Jupyter sin autenticación a todas las interfaces
de red: cualquiera que pueda acceder al puerto podrá ejecutar código con sus
permisos. El túnel SSH aporta cifrado y control de acceso; el token de Jupyter
sigue siendo una útil segunda barrera.

<!--en:3b6fb16e-->
Remote SSH de VS Code instala un pequeño componente en el servidor para que la
interfaz del editor se ejecute localmente, mientras que las terminales, las
extensiones, los archivos y los kernels residen en la máquina remota. Confirme
que la barra de estado muestra **SSH** antes de seleccionar el entorno de
Python, ya que un kernel local no puede utilizar la GPU remota. En cualquiera
de las dos configuraciones, considere la máquina remota como desechable:
confirme el código en el repositorio y copie los checkpoints a un
almacenamiento duradero antes de que se reinicie, se interrumpa o se elimine
(:numref:`sec_cloud_instances`).

<!--en:a6cf8eac-->
Antes de compartir un cuaderno o confirmarlo en el repositorio, haga una última
comprobación de reproducibilidad y privacidad: reinicie el kernel y ejecute
todas las celdas; compruebe que la configuración no depende de rutas personales
ni de descargas sin registrar; elimine los secretos y los datos privados de las
salidas; conserve las salidas que enseñan o verifican algo y borre los
registros de progreso ruidosos; y anote el entorno y el hardware necesarios
para interpretar cualquier medición.

<!--en:30ac03ff-->
## Resumen

<!--en:9e9aa887-->
Los cuadernos intercalan texto, código y resultados mientras mantienen en memoria el estado costoso de calcular entre experimentos, por lo que favorecen la edición activa frente a la lectura pasiva. Como el documento guardado y el kernel activo registran el estado en órdenes distintos, reiniciar el kernel y ejecutar todas las celdas desde el principio es la comprobación esencial para asegurarse de que coinciden. Para mantener reproducibles las ejecuciones locales, inicie JupyterLab dentro del entorno sincronizado a partir de los archivos de bloqueo de `uv` del libro y verifique el kernel activo mediante `sys.executable`. JupyterLab reúne los cuadernos, las terminales y la gestión de kernels en un único espacio de trabajo en el navegador, mientras que VS Code añade navegación por módulos, pruebas, comparación de cambios y desarrollo remoto a medida que crece un proyecto. Al trabajar con un acelerador remoto, conéctese mediante un túnel SSH o Remote SSH de VS Code en lugar de exponer a la red un servidor de cuadernos sin autenticación.

<!--en:2294243a-->
## Ejercicios

<!--en:de57ff12-->
1. [code] **Ejecución fuera de orden.** Reproduzca el fallo de la
   :numref:`fig_tools_kernel_state` en un cuaderno nuevo: ejecute una celda que
   defina `data`, inserte encima una celda que use `data` y ejecute la celda
   nueva. Al reiniciar el kernel y ejecutar todas las celdas, la ejecución se
   detiene con un `NameError`.
    1. Construya un par de celdas cuya ejecución fuera de orden cambie un valor
       en lugar de lanzar un error; por ejemplo, una tasa de aprendizaje que una
       celda situada más abajo reasigna antes de volver a ejecutar la
       celda de entrenamiento. ¿Qué indica reiniciar el kernel y ejecutar todas
       las celdas en este cuaderno? ¿Cuál de los dos fallos es más peligroso y
       por qué?
    1. Un cuaderno guardado muestra los contadores de ejecución $1, 2, \ldots, n$
       en sus $n$ celdas de código siguiendo el orden del documento. ¿Qué
       garantiza esto sobre cómo se produjeron sus salidas?
       :citet:`Pimentel.Murta.Braganholo.ea.2019` distinguen tres tipos de
       estado oculto: una celda reejecutada, una celda editada después de
       ejecutarse y una celda eliminada. ¿Cuáles de ellos puede seguir
       conteniendo un cuaderno así? Un reinicio del kernel restablece el
       contador a $1$; tenga en cuenta los reinicios.
    1. Otro cuaderno muestra los contadores $3, 8, 9$ en sus tres celdas de
       código. ¿Qué indican esos saltos sobre las ejecuciones que el documento ya
       no muestra? ¿Demuestran que las salidas dependen de estado oculto?
   :exlabel:`ex_interactive-development-out-of-order`

<!--en:14459144-->
1. **Límites de una ejecución limpia.** Reiniciar el kernel y ejecutar todas
   las celdas vuelve a ejecutar el documento en un kernel nuevo, pero en la
   misma máquina. Considere cinco cuadernos que superan esta prueba en la
   máquina de su autor:
   (i) una celda carga `features.npy` si el archivo existe y, en caso
   contrario, lo calcula; la rama de cálculo contiene un error y `features.npy`
   no está en el repositorio;
   (ii) un paquete se instaló desde una celda que después se eliminó;
   (iii) una celda lee `/home/alice/data/train.csv`;
   (iv) una celda lee una variable de entorno definida en el shell desde el que
   se inició JupyterLab;
   (v) un párrafo cita una exactitud que una celda calcula con un generador
   aleatorio sin semilla.
    1. Para cada cuaderno, describa qué experimenta quien lo descarga.
    1. Suponga que, en cambio, el cuaderno se ejecuta de principio a fin en una
       máquina nueva, dentro de un entorno nuevo creado a partir del archivo de
       bloqueo y desde un clon limpio del repositorio. ¿Cuáles de los cinco
       fallos detecta esta prueba? Para los fallos restantes, indique una
       comprobación que los detecte.

<!--en:c9659f6a-->
1. [code] **Detector de uso antes de definición.** ● Reiniciar el kernel y
   ejecutar todas las celdas solo encuentra una dependencia fuera de orden al
   ejecutar el cuaderno. Una comprobación estática lee el documento sin
   ejecutarlo.
    1. Escriba una función que lea un archivo `.ipynb` e informe de todo nombre
       que una celda de código lea, que no vincule ninguna celda anterior ni
       sea un nombre integrado, pero que sí vincule una celda posterior.
       Convierta comandos mágicos como `%timeit` a Python con
       `IPython.core.inputtransformer2.TransformerManager` antes de analizar
       una celda con `ast`. Pruebe la función en el cuaderno del ejercicio
       :exref:`ex_interactive-development-out-of-order`.
    1. El cuerpo de una función se ejecuta cuando se la llama, no cuando se
       define. Construya un cuaderno en el que el detector lance una falsa
       alarma por este motivo y otro en el que pase por alto un fallo real.
       Corrija la falsa alarma.
    1. Añada dos advertencias: un nombre que una celda vuelve a vincular
       después de que una celda anterior lo haya leído, y una celda que lee y
       vuelve a vincular el mismo nombre (como `pixels = pixels / 255`). ¿A qué
       fallo del ejercicio :exref:`ex_interactive-development-out-of-order`a y
       de la ejecución repetida de una celda en el mismo lugar apunta cada
       advertencia? ¿Puede alguna de las dos advertencias distinguir un caso
       inofensivo de uno perjudicial?
   :exlabel:`ex_interactive-development-use-before-define`

<!--en:ca20f1a9-->
1. [code] **Procesos de trabajo.** ● El módulo `multiprocessing` de Python
   inicia los procesos de trabajo mediante uno de tres métodos: `fork` copia el
   proceso padre, `spawn` inicia cada proceso de trabajo en un intérprete nuevo
   y `forkserver` bifurca cada proceso de trabajo a partir de un proceso
   servidor que a su vez se inició limpio. En todos los métodos, un grupo de
   procesos envía cada tarea, incluida la función que debe ejecutarse, a sus
   procesos de trabajo con `pickle`. Los cargadores de datos con procesos de
   trabajo se basan en el mismo mecanismo.
    1. Defina `square(i)` de modo que devuelva `i * i` en una celda de un
       cuaderno. En otra celda, ejecute `p.map(square, range(4))` dentro de
       `with multiprocessing.get_context(method).Pool(2) as p:` para cada
       método que ofrezca su sistema. Si una celda no termina, interrumpa el
       kernel. ¿Qué ocurre con cada método y dónde aparecen los mensajes de
       error?
    1. Explique este comportamiento a partir de lo que `pickle` almacena para
       una función y del módulo en el que un cuaderno define sus funciones.
    1. Python 3.12, que utilizan los entornos del libro, inicia los procesos de
       trabajo con `fork` en Linux y con `spawn` en macOS y Windows. Python
       3.14 cambió el método predeterminado en Linux a `forkserver`.
       Reestructure el cuaderno para que el grupo de procesos funcione con
       cualquier método de inicio.

<!--en:44bf17bf-->
1. [code] **Medición de tiempo asíncrona en aceleradores.** ● Considere el
   producto de dos matrices de $8192 \times 8192$ en un formato de 16 bits en
   una GPU: bf16 cuando la GPU lo admita, y fp16 en las T4 y P100 de los planes
   gratuitos de Colab y Kaggle (como configuraremos en la
   :numref:`sec_hosted_notebooks`), que no tienen unidades bf16. Use una de
   estas GPU gratuitas si su máquina no dispone de ninguna.
    1. Calcule el tiempo que necesita el producto con el throughput denso que
       indica la ficha técnica de su GPU para este formato o, para una RTX 4090,
       con el dato de su fila en la :numref:`tab_gpu_specs`.
    1. Mida el tiempo de una llamada con `time.perf_counter()`, una vez con
       sincronización del dispositivo antes de detener el temporizador y otra
       sin ella. En ambas mediciones, sincronice antes de iniciar el
       temporizador y excluya la primera llamada. ¿Qué medición es acorde con
       (a)? ¿Qué throughput implicaría la otra?
    1. Mida el tiempo de la primera llamada por separado y explique por qué
       difiere de las llamadas posteriores.
    1. Mida el tiempo del producto sin sincronizar con `%timeit`, que lo
       ejecuta muchas veces seguidas. ¿Dónde se sitúa el resultado respecto a
       las dos mediciones de (b) y por qué?

<!--en:6dcd5249-->
1. **Un servidor de GPU compartido.** ● Varios usuarios de un mismo servidor
   remoto inician JupyterLab cada uno con
   `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` y se
   conectan desde sus computadoras portátiles con
   `ssh -N -L 8888:127.0.0.1:8888 myserver`.
    1. ¿Quién puede conectarse a un servidor que escucha en `127.0.0.1` de esa
       máquina? ¿Qué protege su kernel frente a esos usuarios? Averigüe dónde
       guarda en disco el token su servidor en ejecución y qué usuarios pueden
       leer ese archivo.
    1. Su servidor ocupa el puerto 8888 cuando un segundo usuario ejecuta el
       mismo comando. De forma predeterminada, Jupyter prueba entonces hasta
       otros 50 puertos cercanos. ¿Adónde conduce el túnel del segundo usuario y
       qué ve en el navegador? ¿Cómo averigua en qué puerto escucha su propio
       servidor?
    1. En su computadora portátil, una instancia local de JupyterLab que
       utiliza ya escucha en el puerto 8888 cuando abre el túnel. De forma
       predeterminada, `ssh` solo muestra una advertencia cuando no puede
       vincular el puerto local y sigue ejecutándose. ¿A qué servidor accede el
       navegador en `http://127.0.0.1:8888`? La celda
       `#interactive-development-identity` imprime `~` para el directorio
       personal tanto en la computadora portátil como en el servidor. ¿Qué
       comprobación permite distinguir ambas máquinas?
    1. Redacte un procedimiento de conexión que convierta cada colisión de (b)
       y (c) en un error visible.

<!--en:3fbc7f91-->
[Discusiones](https://d2l.discourse.group/t/36841)

<!--en:d624b916-->
Cuadernos: desarrollo interactivo local, estado del kernel y GPU remotas<br>**documento frente a kernel · estado fuera de orden · reiniciar y ejecutar todo · archivos de bloqueo de uv · depuración y tiempos · túneles SSH**

<!--en:9c6928f9-->
::: {.slide title="Por qué los cuadernos interactivos introducen un nuevo fallo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4793d92f-->
- **Ventaja del estado interactivo:** Mantener un conjunto de datos de varios gigabytes en RAM o VRAM mientras se itera celda a celda sobre las capas del modelo y los gráficos.

<!--en:410a8926-->
- **Riesgo del estado persistente:** Las variables sobreviven a las celdas que las crearon; editar o eliminar una celda no borra sus efectos secundarios de la memoria.

<!--en:87a3e4df-->
- **Disciplina básica:** Explorar interactivamente celda a celda, pero verificar siempre reejecutando el documento completo desde un kernel nuevo en orden de lectura.

<!--en:3382e274-->
::: {.slide title="El documento frente al kernel: dos órdenes distintos"}

<!--en:6c9ecd4b-->
[El modelo de ejecución]{.kicker}

<!--en:8fc8b16e-->
Un cuaderno consta de dos componentes distintos cuyo estado puede divergir durante una sesión de edición:

<!--en:498e7af9-->
- **El documento (`.ipynb` / `.md`):** Almacena texto, celdas de código y salidas guardadas ordenadas **de arriba abajo**; es lo que se lee, se comparte y se confirma en Git.

<!--en:5ad32b09-->
- **El kernel (proceso activo):** Conserva módulos importados, tensores, estados de PRNG, archivos abiertos y asignaciones en GPU ordenados por el **historial de ejecución** (`In [1]`, `In [2]`, $\dots$).

<!--en:0e3a5fcb-->
- **Error clásico fuera de orden:** Ejecutar primero un cargador de datos e insertar después una celda del modelo *encima* funciona en el kernel activo (donde `data` ya existe), pero falla con `NameError` en una ejecución limpia de arriba abajo.

<!--en:acf17bb4-->
::: {.slide title="Estado en orden del documento y contadores de ejecución"}

<!--en:bc9989fc-->
[Dependencias de estado]{.kicker}

<!--en:9cdea087-->
El estado entre celdas es benigno cuando las dependencias fluyen estrictamente hacia abajo en orden de lectura:

<!--en:92442e92-->
- **Flujo de datos descendente:** La primera celda fija la semilla de un generador de NumPy y asigna `samples`; la segunda calcula `float(samples.mean())`.

<!--en:0bf927a5-->
- **Contadores de ejecución (`In [k]`):** Registran el número de secuencia desde el arranque del kernel; son pistas históricas, no un grafo de dependencias.

<!--en:f0d46a29-->
- **Estructura defensiva de celdas:** Mantener las celdas acotadas, separar las definiciones de funciones puras de las llamadas a experimentos con estado y pasar tensores explícitamente en lugar de mutar variables globales entre celdas.

<!--en:b49fb1bb-->
::: {.slide title="Tres categorías de estado oculto del kernel"}

<!--en:290c9dfa-->
[Riesgos para la reproducibilidad]{.kicker}

<!--en:64d4e4e9-->
- **1. Celdas fuera de orden o reejecutadas:** Ejecutar una celda inferior (`lr = 1e-4`) y volver a ejecutar una celda superior de entrenamiento produce una desviación numérica silenciosa en una ejecución limpia de arriba abajo (`lr = 1e-2`).

<!--en:c61bff30-->
- **2. Automodificación sobre la misma variable:** Ejecutar `pixels = pixels / 255` dos veces escala los datos por $1/255^2$ en modo interactivo frente a $1/255$ en una ejecución limpia.

<!--en:935ce5c2-->
- **3. Celdas eliminadas o editadas tras ejecutarse:** Dejan variables obsoletas en RAM (`NameError` al reejecutar) o código visible que ya no coincide con su salida guardada.

<!--en:7845cd24-->
::: {.slide title="La regla de oro: reiniciar el kernel y ejecutar todas las celdas"}

<!--en:7433f6af-->
[Verificación]{.kicker}

<!--en:7283e7dc-->
- **Qué detecta reiniciar y ejecutar todo:** Finaliza el proceso de Python, libera toda la RAM y VRAM y detecta errores `NameError` por uso previo a la definición, mutaciones dobles sobre la misma variable y ediciones sin ejecutar.

<!--en:6abf2858-->
- **Qué escapa aún a una ejecución limpia local:** Archivos locales en caché sin confirmar (`features.npy`), rutas personales fijas (`/home/alice/...`) y generadores aleatorios sin semilla.

<!--en:a73dbafb-->
::: {.slide title="Entornos locales deterministas con archivos de bloqueo de uv"}

<!--en:0ddb7167-->
[Configuración local]{.kicker}

<!--en:49d4388a-->
- **Sincronización exacta (`uv pip sync pylock.*.toml`):** Instala las dependencias fijadas y elimina paquetes sobrantes que podrían ocultar importaciones.

<!--en:7e479eef-->
- **Inicio bloqueado (`uv run --no-sync jupyter lab`):** Inicia JupyterLab sin volver a resolver ni alterar el entorno `.venv` bloqueado.

<!--en:4c286fc6-->
- **Servidor frente a kernel:** Verificar siempre que el kernel seleccionado en el cuaderno apunte realmente a `.venv/bin/python`.

<!--en:03c5bcd3-->
::: {.slide title="Comprobación de identidad del kernel y directorio de trabajo"}

<!--en:90254c1f-->
[Auditoría del entorno]{.kicker}

<!--en:ae298ce4-->
Antes de ejecutar experimentos o depurar errores de importación, ejecutar una comprobación compacta de identidad al principio del cuaderno:

<!--en:f54e5487-->
- **Verificación de `sys.executable`:** Confirma que el kernel activo del cuaderno apunta al intérprete de Python del entorno virtual bloqueado y no a un Python global del sistema.

<!--en:c73ad559-->
- **Verificación de `os.getcwd()`:** Confirma el directorio de trabajo para que las rutas relativas a los conjuntos de datos (`../data`) se resuelvan correctamente.

<!--en:582a306c-->
- **Salida respetuosa con la privacidad:** Reemplazar la ruta personal por `~` e imprimir `os.path.basename` evita filtrar nombres de usuario en las salidas confirmadas del cuaderno.

<!--en:288f3c82-->
::: {.slide title="Trabajo eficaz en JupyterLab"}

<!--en:a11c5c4e-->
[Flujo de trabajo en el editor]{.kicker}

<!--en:33c1521c-->
- **Interrumpir (`I, I`) frente a reiniciar (`0, 0`):** Interrumpir detiene un bucle bloqueado conservando la traza de ejecución para inspeccionarla; reiniciar borra el estado de Python y libera la VRAM de la GPU.

<!--en:2dbe9d9a-->
- **Cuidado con los kernels huérfanos en GPU:** Cerrar una pestaña del navegador **no detiene el proceso del kernel**; una sola pestaña olvidada puede retener 10-20 GB de VRAM indefinidamente.

<!--en:f1559be7-->
- **Revisión del panel Running:** Apagar explícitamente los kernels inactivos en la barra lateral **Running Terminals and Kernels**.

<!--en:004f82f3-->
::: {.slide title="Paso de cuadernos a módulos en VS Code"}

<!--en:4015b11a-->
[Arquitectura del proyecto]{.kicker}

<!--en:9b035928-->
- **Separar la lógica reutilizable de la narrativa:** Trasladar cargadores de datos, clases de modelos y pérdidas probadas a módulos `.py`, y reservar el cuaderno para explicaciones, gráficos y ablaciones.

<!--en:475c1f1e-->
- **Por qué los módulos `.py` resuelven `DataLoader(num_workers > 0)`:** Los procesos de carga con `spawn` (macOS/Windows) y `forkserver` (Linux con Python 3.14+) importan funciones por ruta de módulo y fallan con definiciones en `__main__` del cuaderno.

<!--en:839ec956-->
::: {.slide title="Depuración post mortem con %debug" only="pytorch"}

<!--en:b529ef09-->
[Diagnóstico de fallos]{.kicker}

<!--en:0dac5553-->
- **Inspección post mortem inmediata:** Cuando una celda lanza una excepción, ejecutar `%debug` en la celda siguiente abre `ipdb` directamente en el marco de ejecución fallido con todos los tensores locales aún en memoria.

<!--en:72f920ad-->
- **Puntos de interrupción visuales:** Colocar puntos de interrupción de línea directamente en celdas de JupyterLab o VS Code para inspeccionar paso a paso las formas de los tensores y los valores `NaN`.

<!--en:e839f228-->
- **Evitar bloques `try / except` genéricos:** Capturar la excepción e imprimir `"failed"` destruye el marco de ejecución que necesita `%debug`.

<!--en:78003298-->
::: {.slide title="Depuración post mortem con %debug" only="jax"}

<!--en:b529ef09-2-->
[Diagnóstico de fallos]{.kicker}

<!--en:0dac5553-2-->
- **Inspección post mortem inmediata:** Cuando una celda lanza una excepción, ejecutar `%debug` en la celda siguiente abre `ipdb` directamente en el marco de ejecución fallido con todos los tensores locales aún en memoria.

<!--en:72f920ad-2-->
- **Puntos de interrupción visuales:** Colocar puntos de interrupción de línea directamente en celdas de JupyterLab o VS Code para inspeccionar paso a paso las formas de los tensores y los valores `NaN`.

<!--en:e839f228-2-->
- **Evitar bloques `try / except` genéricos:** Capturar la excepción e imprimir `"failed"` destruye el marco de ejecución que necesita `%debug`.

<!--en:641a220c-->
::: {.slide title="Depuración post mortem con %debug" only="tensorflow"}

<!--en:b529ef09-3-->
[Diagnóstico de fallos]{.kicker}

<!--en:0dac5553-3-->
- **Inspección post mortem inmediata:** Cuando una celda lanza una excepción, ejecutar `%debug` en la celda siguiente abre `ipdb` directamente en el marco de ejecución fallido con todos los tensores locales aún en memoria.

<!--en:72f920ad-3-->
- **Puntos de interrupción visuales:** Colocar puntos de interrupción de línea directamente en celdas de JupyterLab o VS Code para inspeccionar paso a paso las formas de los tensores y los valores `NaN`.

<!--en:e839f228-3-->
- **Evitar bloques `try / except` genéricos:** Capturar la excepción e imprimir `"failed"` destruye el marco de ejecución que necesita `%debug`.

<!--en:e613a654-->
::: {.slide title="Depuración post mortem con %debug" only="mxnet"}

<!--en:b529ef09-4-->
[Diagnóstico de fallos]{.kicker}

<!--en:0dac5553-4-->
- **Inspección post mortem inmediata:** Cuando una celda lanza una excepción, ejecutar `%debug` en la celda siguiente abre `ipdb` directamente en el marco de ejecución fallido con todos los tensores locales aún en memoria.

<!--en:72f920ad-4-->
- **Puntos de interrupción visuales:** Colocar puntos de interrupción de línea directamente en celdas de JupyterLab o VS Code para inspeccionar paso a paso las formas de los tensores y los valores `NaN`.

<!--en:e839f228-4-->
- **Evitar bloques `try / except` genéricos:** Capturar la excepción e imprimir `"failed"` destruye el marco de ejecución que necesita `%debug`.

<!--en:5223c18c-->
::: {.slide title="Medición de tiempos con %timeit y trampas de asincronía en GPU"}

<!--en:dd8ecd62-->
[Medición del rendimiento]{.kicker}

<!--en:c465e032-->
El comando mágico `%timeit` de IPython ejecuta automáticamente calentamientos y varios bucles para medir con fiabilidad operaciones rápidas en el sistema anfitrión:

<!--en:f555b751-->
- **Medición en anfitrión frente a acelerador:** Con arrays en CPU (`values @ values`), `%timeit` mide el tiempo real hasta completar el cálculo.

<!--en:f821971a-->
- **La trampa del envío asíncrono en GPU:** Los lanzamientos de kernels CUDA y XLA devuelven el control a Python *de inmediato* tras encolar el trabajo en el flujo del dispositivo.

<!--en:37669fd2-->
- **Tres reglas para medir tiempos en GPU:**
  1. Calentar primero para excluir la compilación JIT/CUDA.
  2. Sincronizar explícitamente (`torch.cuda.synchronize()` o `.block_until_ready()`) antes de detener el temporizador.
  3. Registrar las formas de los tensores, el tipo de datos, el nombre del dispositivo y las versiones de las bibliotecas en cada benchmark.

<!--en:db61259f-->
::: {.slide title="Desarrollo en GPU remota entre capas de procesos"}

<!--en:5672dacf-->
[Arquitectura remota]{.kicker}

<!--en:083c8937-->
El navegador o la interfaz del editor, el servidor de Jupyter, el kernel de Python y la GPU no tienen por qué residir en la misma máquina física:

<!--en:e57bc481-->
- **Arquitectura desacoplada:** Un portátil ligero ejecuta la interfaz del navegador o el cliente de VS Code mientras el servidor de cuadernos y el kernel se ejecutan directamente en una estación de trabajo remota o una máquina virtual en la nube conectada a la GPU.

<!--en:b2f65c4c-->
- **Dónde se ejecuta realmente el código:** Los tensores y la memoria de la GPU pertenecen al **proceso del kernel remoto**. En VS Code Remote SSH, verificar siempre que la barra de estado muestre **SSH** antes de seleccionar el intérprete de Python: un kernel local del portátil no puede ver la GPU remota.

<!--en:ae36ea61-->
::: {.slide title="Acceso remoto seguro mediante reenvío de puertos SSH"}

<!--en:8effa457-->
[Seguridad de red y multiusuario]{.kicker}

<!--en:c90594e2-->
- **No vincular nunca `--ip 0.0.0.0`:** Cualquiera que acceda a un puerto de Jupyter expuesto puede ejecutar comandos de shell arbitrarios con los permisos del usuario; vincular siempre `--ip 127.0.0.1` y crear un túnel por SSH (`ssh -N -L`).

<!--en:019657af-->
- **Colisiones de puertos remotos y locales:** En servidores compartidos, el puerto `8888` puede pertenecer ya a un compañero (token distinto) o al servidor local del propio portátil; usar un puerto distinto y `-o ExitOnForwardFailure=yes`.

<!--en:4cec6655-->
::: {.slide title="Repaso de conceptos: estado del kernel y tiempos remotos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:21e8ffa4-->
Resolver estas tres preguntas de diagnóstico:

<!--en:93c420ab-->
1. Un cuaderno guardado de 3 celdas muestra los contadores de ejecución `In [3]`, `In [8]`, `In [9]`. ¿Demuestra esto que las salidas no son reproducibles? ¿Garantizarían la reproducibilidad los contadores `In [1]`, `In [2]`, `In [3]`?

<!--en:6b470755-->
2. Se mide el tiempo de una multiplicación de matrices en BF16 de $8192 \times 8192$ en una RTX 4090 con `time.perf_counter()` sin sincronización del dispositivo y se observan $25\,\mu\text{s}$. ¿Por qué es físicamente imposible?

<!--en:16e703aa-->
3. Antes de confirmar un cuaderno terminado en Git, ¿qué cinco comprobaciones deben figurar en la lista previa a compartirlo?

<!--en:557b98b6-->
**Respuestas:**

<!--en:01374477-->
1. Los saltos (`3, 8, 9`) indican que se reejecutaron o eliminaron celdas, lo que *advierte* de un posible estado oculto pero no demuestra que las salidas sean erróneas; a la inversa, `1, 2, 3` **tampoco garantiza la reproducibilidad** si una celda se editó *después* de ejecutarse. Solo **reiniciar y ejecutar todo** desde cero verifica la concordancia.

<!--en:1941631b-->
2. Una multiplicación de matrices de $8192^3$ requiere $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$. Con $25\,\mu\text{s}$, eso implicaría $44{,}000\text{ TFLOP/s}$ ($\sim 270\times$ el pico en bf16 de la 4090, de $165\text{ TFLOP/s}$): se midió el **costo adicional de lanzamiento del kernel CUDA desde el anfitrión**, no la ejecución en la GPU.

<!--en:fffd59b0-->
3. (i) Reiniciar y ejecutar todo; (ii) sin rutas personales ni descargas no registradas; (iii) eliminar secretos y tokens de las salidas; (iv) recortar registros ruidosos de progreso; (v) anotar las especificaciones del entorno y del hardware.

<!--en:da08c547-->
::: {.slide title="Resumen: desarrollo interactivo reproducible"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ef880b34-->
- **Reproducibilidad y entorno:** Ejecutar siempre **Restart Kernel and Run All Cells**, fijar las dependencias con `uv pip sync` y verificar `sys.executable` en la celda 1.

<!--en:62e2bb23-->
- **Disciplina de recursos y tiempos:** Apagar los kernels huérfanos de GPU en el panel **Running** de JupyterLab y sincronizar los flujos de GPU antes de detener los temporizadores de medición.

<!--en:f90b0e06-->
- **Seguridad remota:** Vincular Jupyter a `127.0.0.1` y crear un túnel por SSH con `ExitOnForwardFailure=yes` o mediante VS Code Remote SSH.
