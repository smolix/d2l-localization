<!--en:5079c8f0-->
# Guía para colaboradores

<!--en:0353d411-->
A estas alturas ya ha ejecutado muchos de los cuadernos de este libro y quizá haya encontrado una frase confusa, un subíndice invertido en una ecuación o una celda que falla con una biblioteca más reciente. Una corrección debe reflejarse en todos los lugares donde aparezca ese texto o ese código: en el sitio web, en el PDF, en el cuaderno de cada framework y en la diapositiva que cita la misma celda. ¿Cómo llega una corrección de una sola línea a todos esos lugares y cómo sabemos que no ha roto nada?

<!--en:43ed6569-->
El libro se mantiene del mismo modo que el software de código abierto. Cada página procede de un único archivo Markdown bajo control de versiones, un sistema de compilación deriva todo lo demás a partir de estos archivos y un cambio queda listo para su revisión una vez que se ejecutan los cuadernos afectados y se renderiza el sitio. Describimos a continuación la compilación, el flujo de trabajo con Git para proponer un cambio, el uso opcional de agentes de programación y las comprobaciones que debe superar cada cambio. Las mismas cuestiones surgen en cualquier repositorio de aprendizaje automático cuyos documentos deben ejecutarse.

<!--en:17cc5f72-->
## La compilación

<!--en:cce63472-->
### Una sola fuente, múltiples artefactos

<!--en:10692b44-->
Cada sección se almacena en un único archivo Markdown; esta corresponde a `chapter_appendix-tools-for-deep-learning/developers-guide.md`. La compilación deriva todo lo demás a partir de estas fuentes:

<!--en:0f3d901b-->
Este diseño tiene tres consecuencias prácticas:

<!--en:331e41ed-->
* **Nunca edite archivos generados.** Cualquier modificación en un `.qmd` o `.ipynb` se pierde en la siguiente compilación. Edite el archivo fuente `.md` y vuelva a generarlos.

<!--en:1d67e654-->
* **Las pestañas de frameworks conviven en un mismo archivo.** Un bloque de código etiquetado con `%%tab pytorch` aparece solo en la vista de PyTorch; un bloque de Python sin etiqueta aparece en todos los cuadernos del archivo. El archivo produce un cuaderno por cada framework para el que tenga al menos un bloque etiquetado, y un archivo sin bloques etiquetados produce únicamente un cuaderno de PyTorch. Así, un único archivo fuente genera hasta cuatro cuadernos, y todos deben ejecutarse. Los capítulos de las partes Fundamentos, Modelos de imágenes, Matemáticas para el aprendizaje profundo y Herramientas para el aprendizaje profundo incluyen los cuatro frameworks; los de la parte Temas avanzados incluyen PyTorch y JAX (con el :numref:`chap_reinforcement_learning` en PyTorch), y la parte Modelos de lenguaje incluye PyTorch.

<!--en:acc22337-->
* **La identidad de cada celda es estable.** Cada bloque de Python lleva un identificador permanente (asignado por `tools/add_cell_ids.py`) para que las diapositivas, las salidas ejecutadas y las vistas de cada framework puedan referirse a una celda aunque cambie de nombre o de lugar.

<!--en:623cbf02-->
Las fuentes están en Markdown y no en cuadernos por motivos de control de versiones. Un archivo `.ipynb` es un JSON que mezcla código, salidas, recuentos de ejecución y metadatos del editor, de modo que editar una sola palabra y volver a ejecutar el cuaderno modifica muchas líneas además de esa palabra; un diff en Markdown muestra únicamente el texto y el código modificados. Las salidas ejecutadas se almacenan por separado y solo se vuelven a capturar cuando cambia el código que las produjo, el código de biblioteca que utiliza o la versión del framework.

<!--en:b0b597d1-->
La biblioteca `d2l` que ha importado a lo largo del libro se genera del mismo modo. `make lib` extrae cada bloque marcado con `#@save` en los módulos específicos de cada framework: `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py` y `d2l/mxnet.py`. Cualquier corrección en el lugar donde se enseña una función llega a todos los capítulos posteriores tras una nueva compilación, por lo que esos archivos llevan un encabezado de aviso que indica que no deben editarse directamente. Los cuadernos de Colab y Kaggle de la :numref:`sec_hosted_notebooks` también se generan en una rama independiente, `notebooks`, que se recompila a partir de las fuentes y nunca se edita a mano.

<!--en:0548b902-->
### Estructura del repositorio

<!--en:6e9cc751-->
El nivel superior del repositorio contiene las fuentes, los puntos de entrada de la compilación y la documentación que los explica:

<!--en:a4a45156-->
En un clon nuevo, `./bootstrap.sh` instala Git LFS (que almacena las imágenes de las salidas confirmadas en el repositorio), descarga esas imágenes y crea `.venv-build`, el entorno que contiene Quarto. Después, `make html` renderiza todo el sitio a partir de las salidas confirmadas en una computadora portátil sin GPU; la ejecución de los cuadernos es un paso independiente. El Makefile requiere GNU Make 4.3 o superior, que macOS solo ofrece mediante una instalación adicional (`gmake` desde MacPorts, por ejemplo). `make help` enumera los objetivos disponibles y `docs/build-system.md` los explica.

<!--en:e0cc17a7-->
## Fundamentos de Git

<!--en:b236ea35-->
Cada cambio en el libro viaja como un commit de Git en una rama de su propia copia del repositorio. Si ya usa Git a diario, pase directamente a la siguiente sección. Primero, cree esa copia: haga clic en **Fork** en la [página del repositorio](https://github.com/smolix/d2l-neu), luego clone su bifurcación y cree una rama para su cambio:

<!--en:3ba5a521-->
Edite el archivo fuente `.md` y, a continuación, registre y publique el cambio:

<!--en:85f8e70e-->
GitHub le ofrecerá abrir una *solicitud de incorporación de cambios* (en inglés, pull request): su rama, propuesta para integrarse, con un diff que quienes mantienen el proyecto pueden revisar y comentar (la [herramienta de línea de comandos `gh`](https://cli.github.com/) hace lo mismo con `gh pr create`). Las solicitudes de incorporación de cambios pequeñas y acotadas son más fáciles de revisar que los cambios que abarcan varios capítulos.

<!--en:0c45ff19-->
## Agentes de programación

<!--en:16e4fa6a-->
Un agente de programación es un modelo de lenguaje que lee el repositorio, edita archivos y ejecuta comandos. Ayuda en tareas acotadas: localizar dónde está definida una función, propagar un cambio mecánico entre las variantes de los frameworks o ejecutar las comprobaciones e interpretar los fallos. Su uso es opcional y sus ediciones requieren la misma revisión que las de cualquier otra persona. Tres propiedades de este repositorio hacen práctica esta ayuda:

<!--en:26578e40-->
* **La compilación está documentada.** `CLAUDE.md` y `docs/` indican al agente cómo regenerar, ejecutar y renderizar los artefactos. Las mismas instrucciones sirven para los colaboradores humanos.

<!--en:edfc3c28-->
* **La verificación es ejecutable.** Una edición funciona cuando el cuaderno se ejecuta de principio a fin en todos los frameworks que incluye, la auditoría de las salidas confirmadas se supera sin errores y la página se renderiza. Un agente puede recorrer el ciclo de editar, regenerar, ejecutar e inspeccionar fallos, pero quien colabora revisa tanto el diff final como los resultados de las comprobaciones.

<!--en:e2dcd934-->
* **Las partes tediosas son mecánicas.** Mantener sincronizadas las implementaciones de los distintos frameworks, comprobar que cada `:numref:` se resuelve y regenerar figuras son tareas que afectan a múltiples archivos, de modo que un agente puede ejecutarlas y una persona revisarlas.

<!--en:20b47049-->
Una petición útil indica el cambio y cómo verificarlo; por ejemplo: «el gráfico de contorno de la sección de momentum tiene mal etiquetados los ejes; corrija la fuente y vuelva a ejecutar los cuadernos afectados». Conviene vigilar dos modos de fallo. Un agente puede editar un archivo generado, como ocurre con quienes llegan por primera vez al proyecto, salvo que la documentación lo advierta (la nuestra lo hace). Además, si se pide a un agente que haga pasar una comprobación que falla, puede debilitar la comprobación o el código en lugar de corregir la causa: un cuaderno que vuelve a ejecutarse podría dejar de enseñar lo que debe.

<!--en:c46fde9e-->
## Envío de cambios

<!--en:c529b02d-->
Las contribuciones abarcan desde correcciones de una sola línea hasta código
nuevo, y las comprobaciones aumentan según el alcance del cambio. Una
corrección de una línea ni siquiera requiere una copia local: abra el archivo
fuente en GitHub y pulse el botón de edición (el icono del lápiz). GitHub
ofrecerá bifurcar el repositorio y, tras la edición, guiará el proceso desde
el commit hasta la solicitud de incorporación de cambios, todo en el navegador.

<!--en:9c99139a-->
Para cambios de código y contenido, clone el repositorio, cree una rama y edite
el archivo fuente `.md`. Compruebe el archivo editado con
`tools/lint_source.py`, que detecta marcadores de pestañas y diapositivas
desemparejados, identificadores de celda duplicados y etiquetas de ecuaciones
que no quedarían asociadas; con `--corpus` también verifica que cada referencia
cruzada apunte a una etiqueta existente. A continuación, vuelva a ejecutar
todos los cuadernos afectados por la edición, copie sus salidas en el almacén
bajo control de versiones y renderice el sitio:

<!--en:da142d4a-->
Si edita código marcado con `#@save`, recompile la biblioteca con `make lib`
antes de ejecutar cualquier cuaderno. Los cuadernos de otras secciones que usan el
símbolo editado también quedan desactualizados, y `make audit-outputs` los
enumera. Una computadora portátil sin GPU no puede volver a ejecutar los
cuadernos que requieren GPU; `make html` muestra una advertencia sobre esos
cuadernos en lugar de detenerse, y la solicitud de incorporación de cambios
debe indicar qué cuadernos aún necesitan ejecutarse en GPU. La prosa nueva
sigue `docs/writing-guide.md` y el código nuevo sigue `docs/code-guide.md`.

<!--en:b2c56cd5-->
Si prefiere editar cuadernos en lugar de Markdown sin procesar, la extensión de
VS Code en `.vscode-extension/` (su README explica cómo compilarla e
instalarla) abre el cuaderno generado de la sección actual con el kernel
adecuado preseleccionado, cambia entre sus vistas de framework, muestra una
vista previa en directo de las diapositivas y vuelve a ejecutar y capturar un
cuaderno con un solo comando. Además, vuelca en el archivo fuente Markdown las
ediciones realizadas en el cuaderno, de modo que un archivo generado nunca se
convierte en el archivo editado. El comando `make kernels` registra los kernels
de Jupyter que utiliza.

<!--en:41d3348a-->
Sea cual sea la vía elegida, un cambio está listo cuando se ejecuta sin errores
desde un estado limpio en todos los frameworks a los que afecta, y cuando lo
modificado es el archivo fuente y nunca un archivo generado.

<!--en:30ac03ff-->
## Resumen

<!--en:8828a6c8-->
Un único archivo fuente Markdown por sección genera el sitio web, los PDF, los cuadernos por framework, las diapositivas y el paquete `d2l`, mientras que las salidas ejecutadas se almacenan por separado bajo control de versiones y los archivos generados nunca se editan a mano. Mantener la prosa y el código en Markdown plano produce diffs de Git limpios, línea por línea, de modo que un libro de más de 600 cuadernos sigue siendo fácil de revisar y mantener. Toda contribución sigue el mismo ciclo: bifurcar el repositorio, crear una rama acotada, editar el archivo fuente `.md`, verificar el cambio (comprobación de sintaxis, reejecución de los cuadernos afectados, captura de salidas y renderizado) y abrir una solicitud de incorporación de cambios pequeña. Como las reglas de compilación están documentadas y la verificación es ejecutable, los agentes de programación pueden automatizar gran parte del trabajo mecánico entre frameworks, mientras que los colaboradores humanos revisan los cambios resultantes y asumen su responsabilidad.

<!--en:2294243a-->
## Ejercicios

<!--en:aef59e43-->
1. **Pestañas de frameworks.** Un archivo fuente contiene exactamente cinco
   bloques de código, en este orden: (1) un bloque etiquetado `%%tab pytorch`
   que ejecuta `import torch` y `x = torch.arange(6.0)`; (2) un bloque
   etiquetado `%%tab jax` que ejecuta `import jax.numpy as jnp` y
   `x = jnp.arange(6.0)`; (3) un bloque sin etiqueta `y = x * 2`; (4) un bloque
   etiquetado `%%tab pytorch` que ejecuta `x[0] = 10.0`; (5) un bloque sin
   etiqueta `print(y.sum(), x.sum())`.
    1. ¿Qué cuadernos genera la compilación a partir de este archivo, qué
       bloques contiene cada uno y qué imprime cada uno?
    1. Un colaborador elimina la etiqueta del bloque (4) para que todos los
       frameworks lo ejecuten. ¿Qué cuaderno falla ahora y con qué error?
       Sustituya el bloque (4) por bloques etiquetados para que ambos cuadernos
       impriman los mismos valores.
    1. Suponga que edita el bloque (3) en el cuaderno de PyTorch generado y la
       extensión de VS Code vuelca la edición en el archivo fuente.
       ¿Qué cuadernos modifica esta edición y cuáles debe ejecutar antes de
       enviar el cambio?
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **Salidas desactualizadas.** El almacén bajo control de versiones guarda las
   salidas de un cuaderno en `outputs/<fw>/<chapter>/<stem>.json`, archivadas
   bajo el identificador de la celda que las produjo. Junto a cada salida
   almacena una huella: un hash del código de esa celda y de todas las celdas
   de código anteriores del cuaderno, tras eliminar los espacios finales de
   cada línea. Para todo el cuaderno guarda también la versión instalada del
   framework sin su etiqueta de compilación local (`torch==2.11.0`, no
   `torch==2.11.0+cu128`) y un hash de los bloques de biblioteca de cada
   símbolo `d2l.X` que menciona el código de la sección, junto con los bloques
   que esos símbolos usan a su vez. Una salida está desactualizada cuando
   alguno de estos valores deja de coincidir con el código fuente y el entorno
   actuales. La auditoría `tools/audit_outputs.py`, que `make html` ejecuta
   antes de renderizar el sitio, notifica una imagen desactualizada como
   advertencia y detiene la compilación ante una salida de texto
   desactualizada, salvo que el cuaderno necesite más GPU de las que tiene el
   sistema anfitrión.
    1. Una sección tiene diez celdas de código y todas sus variantes de
       framework llaman a `d2l.Trainer`. ¿Qué salidas, y en qué frameworks,
       quedan desactualizadas tras cada una de las siguientes ediciones?: (i)
       una errata corregida en un párrafo; (ii) una errata corregida en un
       comentario de la tercera celda de código, que no tiene pestaña; (iii)
       los espacios finales eliminados de todas las líneas; (iv) la quinta y la
       sexta celda de código intercambiadas; (v) el docstring de un método de
       `Trainer` modificado en una celda `#@save` sin etiqueta de otra sección;
       (vi) PyTorch actualizado de 2.11.0 a 2.12.0; (vii) PyTorch 2.11.0
       instalado desde la versión compilada de CPU para macOS en lugar de la
       versión compilada de CUDA para Linux.
    1. ¿Cuáles de las marcas de desactualización de (a) señalan salidas que no
       pueden haber cambiado? ¿Qué cambio real en una salida deja pasar (vii)?
       ¿Por qué aceptan las reglas ambos tipos de error?
    1. ¿Por qué la compilación no declara desactualizada una salida cuando una
       ejecución nueva imprime algo distinto de la salida almacenada?
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **Definiciones duplicadas.** `make lib` recopila los bloques `#@save`
   de todas las secciones en el orden del libro. Cuando varios bloques definen
   la misma función o el mismo método, la biblioteca conserva solo uno de
   ellos. El método `Trainer.prepare_batch` se define en la celda sin etiqueta
   `#linear-regression-scratch-training-1` de la :numref:`sec_oo-design`, que
   ejecutan todos los frameworks, y de nuevo, con compatibilidad con
   dispositivos, en las variantes por framework de la celda
   `#gpus-devices-memory-the-trainer-now-with-devices-1` de la
   :numref:`sec_use_gpu`.
    1. Añada una línea de comentario al cuerpo de la definición sin etiqueta y
       al de la variante de PyTorch compatible con dispositivos, ejecute
       `make lib` y busque ambos comentarios en `d2l/torch.py`. ¿Qué comentario
       aparece y qué regla revela esto?
    1. ¿Qué definición contiene `d2l.Trainer.prepare_batch` al iniciarse el
       cuaderno de PyTorch de la :numref:`sec_oo-design` y cuál después de
       ejecutarse su celda `#linear-regression-scratch-training-1`?
    1. ¿Por qué conserva la compilación la última definición en lugar de la
       primera?
    1. Un colaborador modifica el método `prepare_batch` de PyTorch compatible
       con dispositivos para que también convierta cada lote a números de punto
       flotante de 16 bits. ¿En qué secciones pueden imprimir resultados
       distintos los cuadernos de PyTorch: en las anteriores a la
       :numref:`sec_use_gpu` en el orden del libro, en las posteriores o en
       ambas?
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **Desactualización por flujo de datos.** ●● La huella del
   ejercicio :exref:`ex_developers-guide-stale-outputs` marca como
   desactualizada cada celda a partir de la primera celda editada. Una regla de
   flujo de datos marca solo las celdas que leen, directamente o a través de
   otras celdas, un nombre que vincula la celda editada. El detector del
   ejercicio :exref:`ex_interactive-development-use-before-define` de la
   :numref:`sec_interactive_development` ya extrae los nombres que cada celda
   vincula y lee.
    1. Genere los cuadernos de PyTorch con `make notebooks-pytorch` y extraiga,
       para cada celda de código, los nombres que vincula y lee. Para cada
       edición de una sola celda, calcule las celdas que la regla de flujo de
       datos marca como desactualizadas y las que deben ejecutarse para volver
       a calcularlas, que incluyen toda celda anterior de la que dependa una
       celda desactualizada. Informe por capítulo la fracción media de celdas
       marcadas como desactualizadas y la fracción media que debe ejecutarse,
       bajo ambas reglas.
    1. Encuentre celdas del libro mediante las cuales una edición cambie
       salidas posteriores sin vincular ningún nombre que lean esas celdas
       posteriores, por ejemplo a través del estado de un generador de números
       aleatorios. ¿Qué otros canales de este tipo utilizan los cuadernos del
       libro?
    1. :citet:`Macke.Gong.Lee.ea.2021` registran estas dependencias mientras se
       ejecuta el cuaderno en lugar de leerlas del código fuente. ¿Cuáles de
       los canales de (b) puede observar un rastreador en tiempo de ejecución y
       cuáles siguen siendo invisibles para él?
    1. ¿Sustituiría la regla de prefijo de la compilación por su regla? Base la
       respuesta en el ahorro de (a) y los fallos de (b).
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **Bisección ruidosa.** ●● `git bisect` encuentra el commit que
   introdujo un fallo mediante búsqueda binaria: selecciona un commit a mitad de
   camino entre uno bueno y uno malo conocidos, y una prueba de ese commit
   reduce el intervalo a la mitad. Una prueba que entrena un modelo es ruidosa.
   Suponga que la comprobación de un cuaderno «exactitud de validación de al
   menos 0.9» se supera con probabilidad $p = 0.9$ en todo commit anterior al
   primer commit defectuoso $k$ y con probabilidad $q = 0.3$ en $k$ y en todo
   commit posterior, de forma independiente entre ejecuciones. Se sabe que el
   commit 0 es bueno y el commit 64 es malo, y que $k$ es uniforme en
   $\{1, \ldots, 64\}$.
    1. Con una ejecución por prueba, ¿cuál es la probabilidad de que
       `git bisect` identifique $k$?
    1. Repita cada prueba $m$ veces y considere bueno el commit cuando el
       número de aciertos alcance un umbral. Halle el menor $m$, junto con su
       umbral, para el cual la probabilidad de señalar un commit erróneo sea
       como máximo del 5 %. ¿Cuántas ejecuciones requiere la búsqueda?
    1. El algoritmo de bisección probabilística mantiene una distribución a
       posteriori sobre la ubicación del fallo, realiza la prueba en su mediana
       y actualiza la distribución a posteriori con la regla de Bayes tras cada
       ejecución :cite:`Frazier.Henderson.Waeber.2019`. Simúlelo con una
       distribución a posteriori sobre $k$ y las verosimilitudes dadas por $p$
       y $q$, hasta que la distribución a posteriori asigne 0.95 a un único
       commit. ¿Por qué probar en la mediana puede dejar de avanzar sobre un
       conjunto discreto de commits? Modifique la elección del commit de prueba
       para resolverlo y compare el número medio de ejecuciones y la tasa de
       error con (b).
    1. Trate una ejecución como un canal de $\{\text{good}, \text{bad}\}$ a
       $\{\text{pass}, \text{fail}\}$ y calcule su capacidad
       $C = \max_{p(x)} I(X; Y)$, la mayor información mutua entre entrada y
       salida sobre todas las distribuciones de entrada
       (:numref:`sec_mdl-mutual-information`). Cada ejecución revela como
       máximo $C$ bits sobre $k$, incluso cuando las pruebas se eligen de forma
       adaptativa. La desigualdad de Fano establece que una estimación $\hat k$
       calculada a partir de las ejecuciones, con probabilidad de error
       $P_e = P(\hat k \neq k)$, satisface
       $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$, donde $H_b$ es la
       entropía binaria. Úsela para acotar inferiormente el número medio de
       ejecuciones de cualquier estrategia que identifique $k$ con probabilidad
       de al menos 0.95. ¿Cuánto se acerca (c)?
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[Discusiones](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
Guía para colaboradores: compilación desde una sola fuente Markdown, pestañas de frameworks y flujo de trabajo con Git<br>**fuente única en Markdown · pestañas multiframework · generación de biblioteca con #@save · huellas de salida · análisis y auditoría · flujo de trabajo con PR en Git**

<!--en:37930bc9-->
::: {.slide title="Por qué D2L usa Markdown como única fuente de verdad"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b25ba9e7-->
- **Por qué fallan los archivos `.ipynb` sin procesar en Git:** El JSON anidado mezcla texto, código, PNG en base64 y contadores de ejecución; corregir 1 palabra y ejecutar la celda modifica más de 500 líneas y provoca conflictos de fusión constantes.

<!--en:6a5825f5-->
- **Fuente única en Markdown (`chapter_*/*.md`):** El Markdown legible produce diffs de Git de 1 línea, mientras que las salidas ejecutadas de las celdas se guardan por separado en `outputs/<fw>/*.json`.

<!--en:8dac19b8-->
::: {.slide title="Un archivo fuente, cinco artefactos generados"}

<!--en:a0f7545a-->
[El pipeline de compilación]{.kicker}

<!--en:9b35ef98-->
- **Regla de oro:** Editar **solo** `chapter_*/*.md` (nunca `_notebooks/`, `*.qmd`, `_slides/` ni `d2l/*.py`).

<!--en:2619982e-->
- **Derivación determinista:** La compilación inserta `outputs/<fw>/*.json` y genera automáticamente el sitio web HTML, los PDF, los cuadernos `.ipynb` por framework, las presentaciones de Reveal.js y el paquete `d2l`.

<!--en:d760e7a8-->
::: {.slide title="Pestañas multiframework y generación de cuadernos"}

<!--en:90e563c5-->
[Paridad entre frameworks]{.kicker}

<!--en:7de9ba80-->
- **Celdas etiquetadas (`%%tab <fw>`) frente a celdas sin etiqueta:** Las celdas etiquetadas van solo a los frameworks indicados; las celdas de Python **sin etiqueta** son compartidas y se ejecutan en **todos** los cuadernos de frameworks generados a partir de ese archivo.

<!--en:a9c32fdd-->
- **Disciplina con celdas compartidas:** Editar una celda sin etiqueta obliga a volver a ejecutar y capturar las salidas para todos los frameworks presentes en el archivo (`pytorch` y `jax` en los capítulos de Temas avanzados).

<!--en:de0b50db-->
::: {.slide title="Identificadores permanentes de celda y pipeline de biblioteca #@save"}

<!--en:84b00c37-->
[Identidad y reutilización del código]{.kicker}

<!--en:ff9ba578-->
- **Identificadores permanentes de celda (`#sec-slug-k`):** Los asigna `tools/add_cell_ids.py` y vinculan las salidas confirmadas en `outputs/<fw>/` y las referencias en diapositivas (`@cell-id`) aunque se edite el texto.

<!--en:b2c2d310-->
- **Extractor de biblioteca `#@save` (`make lib`):** Recorre los capítulos en el orden del libro para generar `d2l/*.py` bajo la regla de que **prevalece la última definición** (p. ej., el `Trainer` de GPU de §{sec_use_gpu} redefine el `Trainer` de CPU de §{sec_oo-design} en `d2l`, mientras que §{sec_oo-design} ejecuta su propia definición dentro del cuaderno).

<!--en:7dc0a9c6-->
::: {.slide title="Estructura del repositorio e inicialización de un clon nuevo"}

<!--en:ab28e5ea-->
[Configuración de desarrollo]{.kicker}

<!--en:69c6ace7-->
- **Ejecución única de `./bootstrap.sh`:** Descarga los recursos gráficos de Git LFS y crea `.venv-build` con Quarto y las herramientas de compilación de Python.

<!--en:ce36afce-->
- **Compilación HTML local sin GPU (`gmake html`):** Inserta las salidas confirmadas de `outputs/<fw>/*.json` en los archivos `.qmd` y renderiza el sitio web interactivo y las diapositivas en segundos en cualquier computadora portátil (requiere GNU Make $\ge 4.3$).

<!--en:ff5103fb-->
::: {.slide title="Detección de cuadernos desactualizados mediante huellas de salida" only="pytorch"}

<!--en:e609ded9-->
[Auditoría de reproducibilidad]{.kicker}

<!--en:5fccbc95-->
- **Tres hashes por archivo JSON de salida:** (1) **hash del prefijo de código** por celda (celdas $1\dots k$, sin espacios finales), (2) **versión pública del framework** (sin etiqueta de compilación local) y (3) **hash transitivo de los símbolos `d2l.X`**.

<!--en:b82b7da8-->
- **Invalidación selectiva:** Las ediciones de texto producen 0 celdas desactualizadas; editar la celda $k$ marca como desactualizadas las celdas $k\dots n$; editar una función auxiliar `#@save` marca solo los cuadernos posteriores que la llaman.

<!--en:572a0fca-->
::: {.slide title="Detección de cuadernos desactualizados mediante huellas de salida" only="jax"}

<!--en:e609ded9-2-->
[Auditoría de reproducibilidad]{.kicker}

<!--en:5fccbc95-2-->
- **Tres hashes por archivo JSON de salida:** (1) **hash del prefijo de código** por celda (celdas $1\dots k$, sin espacios finales), (2) **versión pública del framework** (sin etiqueta de compilación local) y (3) **hash transitivo de los símbolos `d2l.X`**.

<!--en:b82b7da8-2-->
- **Invalidación selectiva:** Las ediciones de texto producen 0 celdas desactualizadas; editar la celda $k$ marca como desactualizadas las celdas $k\dots n$; editar una función auxiliar `#@save` marca solo los cuadernos posteriores que la llaman.

<!--en:462fdc4a-->
::: {.slide title="Detección de cuadernos desactualizados mediante huellas de salida" only="tensorflow"}

<!--en:e609ded9-3-->
[Auditoría de reproducibilidad]{.kicker}

<!--en:5fccbc95-3-->
- **Tres hashes por archivo JSON de salida:** (1) **hash del prefijo de código** por celda (celdas $1\dots k$, sin espacios finales), (2) **versión pública del framework** (sin etiqueta de compilación local) y (3) **hash transitivo de los símbolos `d2l.X`**.

<!--en:b82b7da8-3-->
- **Invalidación selectiva:** Las ediciones de texto producen 0 celdas desactualizadas; editar la celda $k$ marca como desactualizadas las celdas $k\dots n$; editar una función auxiliar `#@save` marca solo los cuadernos posteriores que la llaman.

<!--en:4e85d6ce-->
::: {.slide title="Detección de cuadernos desactualizados mediante huellas de salida" only="mxnet"}

<!--en:e609ded9-4-->
[Auditoría de reproducibilidad]{.kicker}

<!--en:5fccbc95-4-->
- **Tres hashes por archivo JSON de salida:** (1) **hash del prefijo de código** por celda (celdas $1\dots k$, sin espacios finales), (2) **versión pública del framework** (sin etiqueta de compilación local) y (3) **hash transitivo de los símbolos `d2l.X`**.

<!--en:b82b7da8-4-->
- **Invalidación selectiva:** Las ediciones de texto producen 0 celdas desactualizadas; editar la celda $k$ marca como desactualizadas las celdas $k\dots n$; editar una función auxiliar `#@save` marca solo los cuadernos posteriores que la llaman.

<!--en:afa5544a-->
::: {.slide title="Por qué la desactualización por prefijo supera al análisis estático de flujo de datos"}

<!--en:7fc29b45-->
[Canales ocultos de efectos secundarios]{.kicker}

<!--en:7d60cd89-->
- **Por qué el flujo de datos estático de variables en el AST no es fiable:** Añadir una muestra aleatoria en la celda 3 desplaza el flujo del PRNG para la celda 8 sin compartir ningún nombre de variable, y las modificaciones in situ de pesos o configuración alteran de forma invisible las celdas posteriores.

<!--en:78e3b674-->
- **Regla de prefijo y control de `audit_outputs.py`:** Como un kernel limpio debe volver a ejecutar las celdas $1\dots k-1$ de todos modos, invalidar $k\dots n$ garantiza un 100 % de fiabilidad (error bloqueante en texto desactualizado; advertencia en imágenes desactualizadas).

<!--en:31153204-->
::: {.slide title="Flujo de contribución en Git: bifurcación, rama, edición y PR"}

<!--en:78114f58-->
[Propuesta de cambios]{.kicker}

<!--en:22fc54cd-->
- **Bifurcación y rama dedicada:** Usar el icono del lápiz en GitHub para correcciones de prosa de 1 línea, o clonar la bifurcación y crear una rama por cada cambio lógico (`git switch -c fix-topic`).

<!--en:25f5b2dd-->
- **Verificar el diff y abrir la PR:** Editar `chapter_*/*.md`, comprobar `git diff` para confirmar que no se editó ningún archivo generado a mano, subir los cambios a la bifurcación y ejecutar `gh pr create`.

<!--en:10519f6c-->
::: {.slide title="Verificación, ejecución, captura y renderizado"}

<!--en:09d04c40-->
[Ciclo de verificación]{.kicker}

<!--en:aa3d4c70-->
- **1. Verificación y biblioteca (`< 100 ms`):** Ejecutar `python3 tools/lint_source.py --corpus <file>.md` y `gmake lib` (si cambió algún bloque `#@save`).

<!--en:9c5dc9bd-->
- **2. Ejecución, captura y auditoría:** Ejecutar `gmake -B _notebooks/<fw>/<ch>/<f>.executed` y `gmake capture-outputs FILES=<ch>/<f>.md` para cada pestaña de framework y luego verificar con `gmake audit-outputs && gmake html`.

<!--en:ccaaff58-->
::: {.slide title="Edición interactiva con la extensión D2L de VS Code"}

<!--en:efe553ed-->
[Integración con el editor]{.kicker}

<!--en:4b89f284-->
Para quienes prefieren ejecutar celdas de forma interactiva en lugar de editar bloques Markdown sin procesar, el repositorio incluye una extensión dedicada de VS Code en `.vscode-extension/`:

<!--en:c20e66a4-->
- **Sincronización bidireccional con la fuente:**
  - Abre el cuaderno `.ipynb` generado de la sección `.md` activa con el kernel del framework correspondiente preseleccionado (`make kernels`).
  - Las ediciones de código o prosa realizadas en la vista de cuaderno se **vuelcan directamente en el archivo fuente `chapter_*/*.md`**, de modo que un `.ipynb` generado nunca queda con cambios huérfanos.

<!--en:3f77e5d9-->
- **Flujo integrado de varios frameworks y diapositivas:**
  - Cambiar en directo entre las vistas de pestañas de PyTorch, JAX, TensorFlow y MXNet.
  - Previsualizar en paralelo la presentación de diapositivas Reveal.js de la sección.
  - Lanzar la ejecución completa de arriba abajo del cuaderno y la captura de salidas en `outputs/<fw>/` con un solo comando.

<!--en:f7c0bef5-->
::: {.slide title="Colaboración eficaz con agentes de programación"}

<!--en:7403071f-->
[Ingeniería asistida por IA]{.kicker}

<!--en:4b4529c1-->
Tres propiedades arquitectónicas de `d2l-neu` hacen que los agentes de programación resulten especialmente eficaces en tareas de ingeniería acotadas que abarcan varios archivos:

<!--en:a2dc8e08-->
- **1. Contratos explícitos de compilación y estilo:** `CLAUDE.md`, `docs/build-system.md`, `docs/writing-guide.md`, `docs/code-guide.md` y `docs/slide-guide.md` documentan cada regla en un formato legible por máquinas.

<!--en:19cc07c1-->
- **2. Oráculo de verificación ejecutable:** Un agente puede ejecutar `lint_source.py`, ejecutar cada cuaderno de framework, pasar `audit_outputs.py` e inspeccionar las trazas de error de forma autónoma.

<!--en:1858777e-->
- **3. Propagación mecánica entre frameworks:** Sincronizar un cambio entre las pestañas de PyTorch y JAX o regenerar figuras SVG mediante `tools/gen_*_figures.py` resulta rápido de automatizar y sencillo de revisar en `git diff`.

<!--en:c2827b2c-->
- **Dos modos de fallo de los agentes que todo revisor humano debe vigilar:**
  1. **Editar archivos generados:** Verificar que `git status` muestre cambios en `chapter_*/*.md` (además de las salidas capturadas en `outputs/`), nunca parches improvisados dentro de `_notebooks/` o `d2l/*.py`.
  2. **Explotación de la recompensa o debilitamiento de comprobaciones:** Cuando falla una prueba o un cuaderno, un agente puede relajar un umbral, silenciar una excepción o simplificar el ejemplo didáctico en lugar de corregir la causa raíz; revisar siempre el diff pedagógico.

<!--en:4f61215a-->
::: {.slide title="Depuración de regresiones en ejecuciones de entrenamiento ruidosas"}

<!--en:9b43603d-->
[Bisección basada en teoría de la información]{.kicker}

<!--en:f8ff4a08-->
- **Por qué falla `git bisect` con 1 ejecución:** En $64 = 2^6$ commits, una prueba ruidosa ($p = 0.90$ de éxito en uno bueno, $q = 0.30$ en uno malo) dirige correctamente los 6 pasos binarios solo $\sim 26\%$ de las veces.

<!--en:04d9d062-->
- **Bisección bayesiana y cota de Fano:** Actualizar la distribución a posteriori $P(K = k \mid \text{runs})$ tras cada prueba localiza el commit defectuoso con una confianza $\ge 95\%$ en $\sim 22\text{--}25$ ejecuciones, cerca del límite de capacidad de Shannon $C$.

<!--en:492c98d5-->
::: {.slide title="Repaso de conceptos: pestañas, desactualización y orden de la biblioteca"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d2ba5df3-->
Tres preguntas para comprobar la comprensión del sistema de compilación de D2L:

<!--en:73f55b09-->
1. Un archivo fuente `.md` tiene 5 celdas: (1) `%%tab pytorch` que define `x`, (2) `%%tab jax` que define `x`, (3) una celda sin etiqueta `y = x * 2`, (4) `%%tab pytorch` que modifica `x` y (5) una celda sin etiqueta `print(y.sum())`. Si se edita la celda (3), ¿qué cuadernos cambian y deben volver a ejecutarse?

<!--en:a1b5094f-->
2. Se actualiza el entorno local de PyTorch de `torch==2.11.0+cu124` en Linux a `torch==2.11.0` de CPU en macOS. ¿Marca `tools/audit_outputs.py` como desactualizadas las salidas de PyTorch bajo control de versiones? ¿Y si se actualiza a `torch==2.12.0`?

<!--en:7316657d-->
3. `Trainer.prepare_batch` se define con `#@save` en §{sec_oo-design} (solo CPU) y se redefine con `#@save` en §{sec_use_gpu} (para mover los lotes a la GPU). ¿Qué versión queda en `d2l/torch.py` y qué versión se ejecuta al final del cuaderno de §{sec_oo-design}?

<!--en:20cb6c50-->
::: {.slide title="Repaso de conceptos: pestañas, desactualización y orden de la biblioteca (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:5d0eeb70-->
1. **Tanto el cuaderno de PyTorch como el de JAX.** Como la celda (3) no tiene etiqueta, pertenece a todos los frameworks generados a partir del archivo (`pytorch` y `jax`), y editarla invalida la huella de prefijo de las celdas (3), (4) y (5) en el cuaderno de PyTorch y de las celdas (3) y (5) en el cuaderno de JAX.

<!--en:42bfdb4a-->
2. Pasar de `2.11.0+cu124` $\to$ `2.11.0` de CPU **no marca las salidas como desactualizadas** porque la huella elimina las etiquetas de compilación locales (`+cu124`) para que las computadoras portátiles sin GPU puedan compilar el sitio sin falsas alarmas. Actualizar a **`2.12.0` marca todas las salidas de PyTorch como desactualizadas**.

<!--en:f0e1bd0b-->
3. `d2l/torch.py` contiene la **definición compatible con GPU de §{sec_use_gpu}** (prevalece la última definición en el orden del libro). Al iniciarse §{sec_oo-design}, `d2l.Trainer.prepare_batch` mantiene la versión de §{sec_use_gpu} hasta que se ejecuta la propia celda `@d2l.add_to_class` de §{sec_oo-design} y la sobrescribe en memoria con la versión de CPU para el resto de §{sec_oo-design}.

<!--en:8855a2f2-->
::: {.slide title="Resumen: contribución a Dive into Deep Learning"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4555b508-->
| Mecanismo de compilación | Principio de diseño | Acción del colaborador |

<!--en:2094fec8-->
| **Fuente única (`chapter_*/*.md`)** | Genera `.qmd`, `.ipynb`, `_slides/` y `d2l/*.py` | Editar solo el archivo fuente `.md` (o mediante la extensión de sincronización de VS Code); nunca editar archivos generados a mano |

<!--en:b2f16e50-->
| **Pestañas de varios frameworks** | `%%tab <fw>` limita el alcance del código; las celdas sin etiqueta se ejecutan en todos los frameworks | Al editar una celda compartida, volver a ejecutar y capturar las salidas de *todas* las pestañas de framework de ese archivo |

<!--en:a026d2e7-->
| **Extracción de biblioteca `#@save`** | `make lib` recopila los bloques `#@save` en el orden del libro (prevalece el último) | Ejecutar `make lib` antes de volver a ejecutar los cuadernos siempre que se edite un bloque `#@save` |

<!--en:586d2d43-->
| **Huellas de salida por prefijo** | Calcula el hash del prefijo de celdas, la versión `major.minor.patch` del framework y la clausura de `d2l.X` | Ejecutar `make capture-outputs` y verificar que `make audit-outputs` informe cero celdas de texto desactualizadas |

<!--en:50a4fc51-->
| **Verificador de fuentes (`lint_source.py`)** | Comprobación rápida ($<100\text{ ms}$) del equilibrio de divs y pestañas, ID de celdas y referencias cruzadas | Ejecutar `python3 tools/lint_source.py --corpus <file>.md` antes de cada commit |

<!--en:39699c07-->
| **Revisión de Git y agentes de programación** | Solicitudes de incorporación de cambios pequeñas (una rama por cambio) con verificación ejecutable | Revisar `git diff` para asegurarse de que los agentes editaron las fuentes en lugar de archivos generados y no debilitaron comprobaciones |
