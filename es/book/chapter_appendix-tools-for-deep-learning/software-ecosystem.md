<!--en:8265ce9c-->
# Ecosistema

<!--en:e4002bc3-->
La mayoría de los modelos de este libro se entrenaron desde cero, con Fashion-MNIST o con *The Time Machine*, para que cada paso quedara a la vista. Un proyecto real rara vez empieza así, sino que parte del trabajo de otros: un checkpoint preentrenado, un conjunto de datos público o el código publicado con un artículo. Suponga que quiere un modelo que clasifique los tickets de soporte de una pequeña empresa. Al buscar clasificadores de texto en Hugging Face Hub aparecen más de cien mil candidatos, cada uno con su recuento de descargas y muchos con una ficha de modelo (en inglés, model card) y una puntuación en benchmarks. ¿Cuál debería probar primero? ¿Se mantendrá la puntuación publicada con sus propios tickets? ¿Y el modelo que cargue el año que viene será el mismo que evaluó hoy?

<!--en:8afbf452-->
Estas son preguntas sobre pruebas e identidad, más que sobre entrenamiento. Responderlas implica tratar los artefactos externos igual que un ingeniero de software trata las dependencias: buscarlos donde la comunidad los mantiene, juzgarlos por mediciones en la propia tarea y no solo por las clasificaciones, y registrar qué versión se utilizó y bajo qué licencia. Sin ese registro, un resultado no se puede reproducir. Además, un checkpoint descargado de buena fe puede ejecutar código en la máquina si no se comprueba antes su formato de archivo. Esta sección sigue a las de hardware porque la elección del modelo y la del equipo se condicionan mutuamente. Primero veremos dónde encontrar modelos, conjuntos de datos y artículos; después, cómo interpretar benchmarks y tablas de clasificación; a continuación, algunas fuentes para mantenerse al día; y, por último, cómo fijar versiones, comprobar la seguridad y gestionar las licencias de lo que descargamos.

<!--en:ab206d43-->
## Fuentes de modelos, datos y artículos

<!--en:768d2c33-->
### Modelos

<!--en:fe38dc73-->
En noviembre de 2026, [Hugging Face Hub](https://huggingface.co/models) reunía más de tres millones de modelos públicos. Cada modelo reside en un repositorio Git, acompañado de una ficha de modelo e integraciones con las bibliotecas usadas en este libro. La popularidad no garantiza la idoneidad, por lo que conviene buscar por tarea, comprobar la fecha de actualización y el recuento de descargas, y leer la ficha del modelo. Otras fuentes complementan el Hub:

<!--en:b11284eb-->
* [ModelScope](https://modelscope.cn/), el repositorio de Alibaba, aloja gran parte del ecosistema chino de modelos abiertos, con más de 280 000 modelos en noviembre de 2026.

<!--en:50c40048-->
* [Kaggle Models](https://www.kaggle.com/models) aloja pesos seleccionados e integrados en la infraestructura de competiciones y cuadernos de Kaggle (:numref:`sec_hosted_notebooks`).

<!--en:30e9ead0-->
* La [biblioteca de Ollama](https://ollama.com/library) ofrece una lista breve y seleccionada de modelos empaquetados para su ejecución local (:numref:`sec_model_serving`).

<!--en:d3a7b0b8-->
* [`timm`](https://huggingface.co/timm) ofrece una amplia colección de redes troncales de visión, y [Civitai](https://civitai.com/) aloja checkpoints comunitarios de generación de imágenes y adaptadores LoRA.

<!--en:0194f28a-->
### Conjuntos de datos

<!--en:a63e5321-->
[Hugging Face Datasets](https://huggingface.co/datasets) (más de un millón de conjuntos de datos públicos en noviembre de 2026) y [Kaggle](https://www.kaggle.com/datasets) cubren la mayoría de las necesidades de aprendizaje supervisado. En texto a escala de preentrenamiento, el linaje va desde los archivos sin procesar de [Common Crawl](https://commoncrawl.org/) hasta sus derivados filtrados. [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) contenía 15 billones de tokens en su lanzamiento de 2024 y más de 18.5 billones tras incorporar rastreos más recientes en versiones posteriores; la versión multilingüe FineWeb2 aplica el mismo pipeline a más de 1000 idiomas. Hoy FineWeb sirve como referencia abierta habitual para el preentrenamiento, el papel que desempeñó C4 tras publicarse con T5 en 2019. Para pares imagen-texto, [DataComp](https://www.datacomp.ai/) ofrece una alternativa a LAION centrada en la construcción y evaluación controladas de conjuntos de datos. Algunos corpus antiguos o muy voluminosos solo están disponibles a través de [Academic Torrents](https://academictorrents.com/). Sea cual sea la fuente, los conjuntos de datos tienen versiones, licencias y modos de fallo documentados, igual que los modelos. Conviene leer la documentación de un conjunto de datos antes de adoptarlo.

<!--en:8e2f2fc8-->
### Artículos y código

<!--en:e2a51fef-->
Los trabajos nuevos aparecen primero en [arXiv](https://arxiv.org/list/cs.LG/recent). [Hugging Face Papers](https://huggingface.co/papers) selecciona una portada diaria y enlaza los artículos con su código. Asumió esa función cuando Papers with Code —durante años el índice que conectaba artículos, código y benchmarks— cerró en julio de 2025; su dirección redirige ahora allí, y sus datos históricos se conservan como un [archivo](https://github.com/paperswithcode/paperswithcode-data) congelado. Este episodio muestra por qué conviene no hacer depender un proyecto de un único índice externo. [Semantic Scholar](https://www.semanticscholar.org/) y [alphaXiv](https://www.alphaxiv.org/) facilitan la búsqueda y el debate. El código publicado suele alojarse en GitHub, donde el historial de incidencias, los commits recientes y las reproducciones documentadas aportan pruebas adicionales más allá del propio artículo.

<!--en:6e3024d2-->
## Benchmarks y tablas de clasificación

<!--en:91ca44af-->
Una tabla de clasificación ordena los modelos según una única métrica, mientras que un proyecto necesita un modelo que rinda bien en otra: su propia tarea. Además, un benchmark estático envejece: los modelos lo saturan o sus preguntas se filtran en los datos de entrenamiento. Dos retiradas ilustran ambos fenómenos. El Open LLM Leaderboard, que ejecutaba benchmarks fijos sobre más de diez mil modelos abiertos, sustituyó sus benchmarks en 2024 cuando los modelos los saturaron y se retiró en 2025. En febrero de 2026, OpenAI dejó de publicar resultados en SWE-bench Verified, un conjunto de incidencias reales de GitHub para agentes de programación, alegando contaminación y pruebas que rechazan correcciones válidas, y recomendó en su lugar el más exigente [SWE-bench Pro](https://labs.scale.com/leaderboard/swe_bench_pro). Por tanto, la selección de modelos combina varios tipos de pruebas:

<!--en:d3bacae0-->
* [Arena](https://arena.ai/), antes LMArena y Chatbot Arena, ordena los modelos mediante preferencia humana a ciegas por pares. Mide lo que prefieren en promedio quienes usan el sitio, algo que puede diferir de lo que exige la tarea objetivo.

<!--en:42dca9b9-->
* [LiveBench](https://livebench.ai/) limita la contaminación al publicar preguntas nuevas con regularidad y mantener en reserva las más recientes.

<!--en:d1744061-->
* Los benchmarks de capacidades, como [SWE-bench](https://www.swebench.com/) para agentes de programación, siguen el patrón de un benchmark por capacidad; las matemáticas, el contexto largo y la seguridad cuentan con los suyos.

<!--en:9c20ed5c-->
* [Artificial Analysis](https://artificialanalysis.ai/) mide la calidad, el precio y la latencia en distintos modelos y proveedores.

<!--en:6a48e4e7-->
* Las [clasificaciones de OpenRouter](https://openrouter.ai/rankings) ordenan los modelos según el número de tokens que les envían los clientes, una preferencia revelada que resulta especialmente instructiva cuando discrepa de las tablas de clasificación de calidad.

<!--en:84a5c2af-->
Una vez elaborada una preselección, construya un pequeño conjunto de evaluación a partir de la tarea objetivo y evalúe en él cada candidato. En la tarea objetivo, modelos que aparecen próximos en una tabla de clasificación suelen diferir mucho más de lo que indican sus puntuaciones, y no siempre en el mismo orden. La disciplina de evaluación usada a lo largo de este libro (datos reservados, modelos de referencia significativos y análisis de errores) se aplica tanto a *elegir* modelos como a entrenarlos.

<!--en:461bb693-->
## Fuentes de información

<!--en:6ec61dba-->
Cada día aparecen nuevos modelos, artículos y herramientas, y nadie puede leer todos los anuncios. Un conjunto reducido y bien elegido de fuentes resulta más fácil de valorar que un flujo continuo. Una selección práctica en noviembre de 2026 es la siguiente:

<!--en:c6cd78cc-->
* [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/), una comunidad que informa sobre lanzamientos de pesos abiertos, cuantizaciones, mediciones de hardware e intentos de reproducción.

<!--en:66bd6769-->
* La selección diaria de Hugging Face Papers, en lugar de los cientos de artículos que recibe arXiv cada día.

<!--en:288c3869-->
* Un boletín informativo, como [*The Batch*](https://www.deeplearning.ai/the-batch/) de Andrew Ng, [*Import AI*](https://importai.substack.com/) de Jack Clark o [*Ahead of AI*](https://magazine.sebastianraschka.com/) de Sebastian Raschka.

<!--en:8772f5e3-->
* Las clases y la comunidad de [GPU MODE](https://github.com/gpu-mode/lectures) para sistemas, y la [comunidad de EleutherAI](https://www.eleuther.ai/community) para investigación abierta.

<!--en:2dce62e7-->
Las redes sociales son el lugar donde los laboratorios anuncian sus resultados. Úselas para descubrirlos, pero cite el artículo o la ficha del modelo. La introducción de este capítulo (:numref:`chap_appendix_tools`) enumera referencias más extensas.

<!--en:c3787fe1-->
## Gestión de artefactos externos

<!--en:42c34af9-->
### Revisiones fijadas

<!--en:5dde2c97-->
Un modelo es más que sus pesos. El tokenizador, el preprocesamiento,
la configuración, la licencia y la revisión determinan conjuntamente si un resultado se puede
reproducir (:numref:`fig_tools_model_artifact`).

<!--en:a375b7c0-->
![Un artefacto de modelo reutilizable combina configuración, pesos, preprocesamiento, documentación y una revisión inmutable.](../img/tools-ecosystem-artifact.svg)

<!--en:45b964ab-->
Los repositorios del Hub son repositorios Git, y la rama `main` avanza cuando el
propietario publica un commit. Para cargar los mismos archivos mañana, descargue un commit
específico:

<!--en:8b3d1c8c-->
Un pequeño manifiesto registra explícitamente la identidad del modelo. En producción, añada
los hashes de los archivos, las versiones de las bibliotecas y un registro de evaluación:

<!--en:72f399f3-->
La misma fijación se aplica a los artefactos *derivados*. Un adaptador LoRA sin la
revisión de su modelo base está incompleto, y una conversión cuantizada (GGUF
o AWQ, véase la :numref:`sec_model_serving`) es un nuevo artefacto cuya fidelidad
numérica respecto al original debe comprobarse. El campo `parent`
de `Artifact` registra el artefacto a partir del cual se generó el derivado.

<!--en:3800e5b4-->
### Seguridad y licencias

<!--en:0adddbdb-->
Un modelo descargado es una entrada en su cadena de suministro de software y plantea las mismas
cuestiones de seguridad y licencias que cualquier biblioteca de terceros:

<!--en:cdae7bcc-->
* Prefiera **safetensors**, un contenedor que solo almacena tensores. Los
  checkpoints heredados basados en pickle pueden ejecutar código arbitrario al cargarse. El Hub
  analiza estos archivos en busca de patrones maliciosos conocidos, lo que reduce el riesgo, pero
  no lo elimina.

<!--en:99d287cc-->
* `trust_remote_code=True` ejecuta código Python del repositorio en su máquina.
  Lea y fije ese código, y use esta opción solo cuando la arquitectura
  lo requiera.

<!--en:22d9c135-->
* «Abierto» abarca una amplia gama de licencias: pesos con licencias permisivas Apache o MIT,
  licencias de uso aceptable con umbrales comerciales, publicaciones solo para investigación
  y modelos con acceso restringido cuyas condiciones se aceptan por cuenta. Registre la licencia de
  la revisión fijada, ya que un repositorio puede cambiar de licencia entre
  revisiones.

<!--en:79328723-->
* Los clientes del Hub almacenan en caché todos los archivos que descargan, por lo que es habitual
  acumular decenas o cientos de gigabytes en `~/.cache/huggingface`. El comando `hf cache ls` lista la
  caché, `hf cache rm` borra un repositorio o una revisión, y `hf cache prune`
  elimina las revisiones a las que ya no apunta ninguna rama ni etiqueta, junto con
  las descargas incompletas.

<!--en:cdabafa9-->
Con estos hábitos, un modelo encontrado en un hub se convierte en una dependencia que se puede
justificar, reproducir y auditar. Lo que no resuelven es si el modelo
resulta adecuado para la tarea en cuestión; solo una evaluación sobre los propios datos responde
a esa pregunta, y los ejercicios siguientes muestran qué tamaño debe tener dicha evaluación para
distinguir entre dos modelos.

<!--en:30ac03ff-->
## Resumen

<!--en:74114123-->
Los modelos preentrenados, los conjuntos de datos y los artículos se encuentran principalmente en el Hugging Face
Hub y sus complementos, así como en arXiv. Las ordenaciones por preferencia,
los benchmarks resistentes a la contaminación, los benchmarks de capacidades y
los datos de precio y latencia miden aspectos distintos, y los benchmarks se
retiran a medida que los modelos los saturan o los memorizan, de modo que ninguna tabla de clasificación
por sí sola zanja la decisión. La elección de un
modelo se apoya en una pequeña evaluación construida a partir de la propia tarea, con barras de error.
Cada artefacto externo es una dependencia de la cadena de suministro: fije su revisión,
prefiera safetensors, revise el código remoto y registre su licencia y su artefacto de origen.

<!--en:2294243a-->
## Ejercicios

<!--en:e809b666-->
1. **Diferencias de puntuación en Arena.** Arena (antes LMArena) ajusta el modelo de Bradley-Terry
   de la :numref:`sec_regularized` a votos por pares
   :cite:`Chiang.Zheng.Sheng.ea.2024` y presenta las puntuaciones en la escala
   Elo. Sin contar los empates, el modelo A vence al modelo B con probabilidad
   $$P(A \succ B) = \frac{1}{1 + 10^{-(R_A - R_B)/400}},$$
   donde $R_A$ y $R_B$ son las puntuaciones publicadas.
    1. Calcule esta probabilidad para diferencias de puntuación $R_A - R_B$ de 10, 20, 50
       y 100 puntos.
    1. Linealice $P(A \succ B)$ en torno a $R_A = R_B$ y demuestre que una diferencia
       $R_A - R_B$ estimada a partir de $v$ votos independientes entre dos modelos
       de calidad similar tiene un error estándar de aproximadamente $347/\sqrt{v}$
       puntos. ¿Cuántos votos se necesitan para que una diferencia de 20 puntos quede a dos
       errores estándar de cero?
    1. El modelo A aventaja al modelo B por 20 puntos en el conjunto total de votos. En el 10 % de los
       votos emitidos sobre prompts similares a su tarea, B gana el 60 %. ¿Cuál es
       la tasa de victorias de A en los votos restantes? ¿Qué implica este resultado para
       elegir entre A y B?
   :exlabel:`ex_software-ecosystem-rating-gaps`

<!--en:9ecaecba-->
1. **Qué fija una revisión.** Un repositorio de Hugging Face puede referenciarse
   mediante la rama `main`, una etiqueta como `v1.0`, una referencia de solicitud de incorporación de cambios
   como `refs/pr/3` o un hash de commit de 40 caracteres.
    1. ¿Cuáles de estos identificadores apuntan siempre a los mismos archivos y
       cuáles pueden apuntar a archivos distintos mañana? ¿Quién puede mover cada uno de
       ellos? Los repositorios de conjuntos de datos se referencian del mismo modo, y
       `HuggingFaceFW/fineweb` conserva cada versión anterior en una rama con el nombre de esa
       versión, como `v1.3.0`. ¿Qué identificador de ese conjunto de datos debería registrar un
       manifiesto de entrenamiento?
    1. Un commit fijado de un repositorio contiene un archivo `config.json` cuyo
       campo `auto_map` indica
       `"AutoModelForCausalLM": "other-org/shared-code--modeling.MyModel"`.
       Con `trust_remote_code=True`, `transformers` importa entonces
       `modeling.py` desde el repositorio `other-org/shared-code`. Lea
       `get_class_from_dynamic_module` en
       `transformers/dynamic_module_utils.py`. ¿Qué revisión de
       `modeling.py` se ejecuta cuando solo se pasa `revision` con ese commit
       y qué debe registrar, por tanto, el manifiesto?
    1. Nombre tres entradas externas a todos los repositorios implicados
       que aun así cambian las salidas del modelo cargado cuando cada
       repositorio está fijado a un commit.

<!--en:da79bc8c-->
1. [code] **Código al cargar.** El módulo `pickle` de Python reconstruye un objeto
   llamando al objeto invocable que devuelve su método `__reduce__`,
   junto con los argumentos que este proporciona.
    1. Escriba una clase cuyo método `__reduce__` devuelva
       `(print, ("code ran during load",))`. Guarde una instancia con
       `torch.save` dentro de un diccionario que también contenga un tensor y cargue
       el archivo con `torch.load` dos veces: con los argumentos predeterminados y
       con `weights_only=False`. ¿Qué ocurre en cada caso? ¿Qué archivo del
       repositorio `openai-community/gpt2`, que también contiene
       `model.safetensors`, `tf_model.h5` y `flax_model.msgpack`, se lee
       con el mismo mecanismo de deserialización de pickle?
    1. Con `weights_only=True`, `torch.load` sigue interpretando el flujo de códigos de operación
       de pickle, pero solo admite una lista de permitidos de clases y
       funciones. En PyTorch 2.5.1 y versiones anteriores esta restricción podía
       eludirse, de modo que cargar un archivo manipulado ejecutaba código arbitrario
       (CVE-2025-32434). ¿Por qué un cargador de safetensors no necesita una lista de
       permitidos así? ¿Qué riesgos persisten al cargar un modelo safetensors
       de un repositorio en el que no se confía?

<!--en:9800612e-->
1. [extended] **Selección de modelos específica para una tarea.** ● Elija una tarea que conozca
   bien, como responder preguntas de soporte en su ámbito o extraer
   campos de documentos con los que trabaja.
    1. Preseleccione tres modelos usando Arena o LiveBench, un benchmark
       para la capacidad que requiere su tarea y Artificial Analysis. ¿Dónde
       discrepan las ordenaciones? Explique cada discrepancia según lo que miden las
       tablas de clasificación en desacuerdo.
    1. Construya un conjunto de evaluación a partir de su tarea. Elija su tamaño mediante el
       análisis del error estándar en comparación pareada de la
       :numref:`subsec_mdl-paired-comparisons` para
       la diferencia mínima de exactitud que cambiaría su elección.
       Añada un modelo de referencia aleatorio y un modelo de referencia heurístico sencillo, como la
       respuesta más frecuente o la coincidencia de palabras clave.
    1. Evalúe los modelos preseleccionados y los modelos de referencia sobre el conjunto. Presente cada puntuación
       con su error estándar y cada diferencia entre dos modelos
       con su error estándar pareado. ¿Qué diferencias quedan resueltas?
       ¿Coincide su ordenación con las tablas de clasificación?

    *Adaptado de Chip Huyen,
    [Machine Learning Systems Design](https://huyenchip.com/machine-learning-systems-design/design-a-machine-learning-system.html),
    «Model selection».*
   :exlabel:`ex_software-ecosystem-pick-task-you-care`

<!--en:994bc08b-->
1. [code] **Un contenedor de tensores desde cero.** ● Un archivo safetensors
   consta de un entero $N$ sin signo de 8 bytes en orden little-endian, una cabecera
   JSON en UTF-8 de $N$ bytes y un búfer de bytes. La cabecera asocia el nombre de cada
   tensor con su `dtype` (como `"F32"` o `"I64"`), su `shape` y sus
   `data_offsets`, un par `[begin, end)` de posiciones de bytes relativas al
   inicio del búfer. Una clave opcional `__metadata__` asocia cadenas
   con cadenas. Los tensores se almacenan en orden de bytes little-endian y
   disposición por filas.
    1. Escriba `save_tensors(path, tensors, metadata)` y
       `load_tensors(path)` para diccionarios de arrays de NumPy usando únicamente
       `json`, `struct` y `numpy`. Compruebe que guardar y volver a cargar reproduce
       los arrays. Si el paquete `safetensors` está instalado, compruebe también
       que `safetensors.numpy.load_file` lee sus archivos.
    1. Añada un argumento a `load_tensors` que cargue un único tensor por su nombre
       mediante `np.memmap` sin leer el resto del búfer.
    1. Lea únicamente la cabecera de `model.safetensors` de la revisión
       `607a30d783dfa663caf39e06633721c8d4cfcd7e` de `openai-community/gpt2`
       mediante dos peticiones HTTP Range y cuente los valores almacenados a partir de las
       formas.
       ¿Por qué el recuento supera los 124 millones de parámetros de GPT-2
       small?
    1. Enumere las comprobaciones que debe realizar un cargador antes de confiar en una
       cabecera procedente de una fuente desconocida. Construya un archivo mal formado que
       infrinja cada comprobación y confirme que su cargador los rechaza todos.

<!--en:22e59a86-->
[Discusiones](https://d2l.discourse.group/t/36845)

<!--en:76552394-->
Ecosistema: modelos preentrenados, conjuntos de datos, tablas de clasificación y seguridad de la cadena de suministro<br>**repositorios de modelos · FineWeb y DataComp · contaminación de benchmarks · Elo de Arena · fijación de commits · safetensors frente a pickle · licencias**

<!--en:5722cf67-->
::: {.slide title="Los artefactos externos son dependencias de la cadena de suministro"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:14a8fba9-->
- **1. Descubrimiento y selección por dominio:** Entre más de 3 millones de checkpoints públicos, preseleccionar candidatos y comprobar si las puntuaciones de las tablas de clasificación se mantienen en los datos del dominio.

<!--en:fccf1f95-->
- **2. Identidad bit a bit y reproducibilidad:** Fijar el SHA de commit de Git exacto de 40 caracteres para los pesos, la configuración y el tokenizador, de modo que las ejecuciones sigan siendo idénticas seis meses después.

<!--en:e243832e-->
- **3. Seguridad y cumplimiento legal:** Usar `safetensors` para evitar ataques de ejecución remota de código (RCE) con pickle y verificar los términos de la licencia del commit antes del despliegue.

<!--en:4a283476-->
::: {.slide title="Dónde aloja la comunidad modelos y pesos"}

<!--en:a1e47a6f-->
[Repositorios de modelos]{.kicker}

<!--en:66042de8-->
- **Repositorios globales y de modelos fundacionales:** Hugging Face Hub ($3\text{M+}$ repositorios respaldados por Git con `safetensors` y fichas de modelo) y ModelScope ($280\text{K+}$ modelos).

<!--en:ba0384eb-->
- **Catálogos de inferencia alojada y local:** Kaggle Models se monta directamente en `/kaggle/input` sin descarga, mientras que Ollama empaqueta pesos GGUF cuantizados y plantillas de chat.

<!--en:42d5fa29-->
- **Colecciones especializadas:** `timm` estandariza las redes troncales de visión en PyTorch y Civitai aloja adaptadores de difusión.

<!--en:5011ce52-->
::: {.slide title="Conjuntos de datos abiertos y linaje del preentrenamiento a escala web"}

<!--en:0cfcd846-->
[Repositorios de datos]{.kicker}

<!--en:97d1ae16-->
- **Linaje del preentrenamiento de texto a escala web:** Archivos WARC sin procesar de Common Crawl $\to$ **C4** filtrado (T5, 2019) $\to$ **FineWeb** ($15\text{T}\to 18.5\text{T+}$ tokens deduplicados) y **FineWeb2** ($1{,}000+$ idiomas).

<!--en:325f6874-->
- **Corpus supervisados y multimodales:** HF/Kaggle Datasets ofrecen lectura en flujo con Arrow, **DataComp** selecciona pares imagen-texto auditables y Academic Torrents distribuye archivos de varios TB.

<!--en:a8bd8adf-->
::: {.slide title="Seguimiento de artículos, código y replicaciones"}

<!--en:dc34dc41-->
[Descubrimiento de investigación]{.kicker}

<!--en:f5cd3ea0-->
- **Canales principales de descubrimiento:** **arXiv** (`cs.LG`, `cs.CL`, `cs.CV`), **Hugging Face Papers** (que enlaza prepublicaciones directamente con pesos, conjuntos de datos y código en GitHub) y **Semantic Scholar / alphaXiv**.

<!--en:77cfe49d-->
- **Lección de Papers with Code (cerrado en julio de 2025):** Los índices centrales de benchmarks pueden cerrar; nunca hacer que el pipeline de compilación o evaluación dependa de que un único sitio externo siga en línea.

<!--en:e37abf3d-->
::: {.slide title="Por qué envejecen y se saturan las tablas de clasificación estáticas"}

<!--en:594ccb1e-->
[Degradación de benchmarks]{.kicker}

<!--en:70a153c2-->
- **Tres mecanismos de degradación (ley de Goodhart):** Contaminación del conjunto de prueba en rastreos web, sobreajuste por selección entre miles de fusiones de checkpoints y saturación del techo en pruebas unitarias defectuosas.

<!--en:c6e0f98e-->
- **Retiradas emblemáticas:** El estático **Open LLM Leaderboard** se retiró en 2025 tras la saturación de tareas, y **SWE-bench Verified** fue sustituido por **SWE-bench Pro**, resistente a la contaminación (feb. 2026).

<!--en:25e20a8e-->
::: {.slide title="Cinco tipos complementarios de pruebas sobre modelos"}

<!--en:0db7f655-->
[Evaluación de candidatos]{.kicker}

<!--en:4a924f3b-->
- **Preferencia humana y pruebas dinámicas:** **Arena** (`arena.ai`) mide la preferencia humana a ciegas por pares (Elo), mientras que **LiveBench** rota preguntas objetivas reservadas para evitar la contaminación.

<!--en:1bd88520-->
- **Capacidades, economía y volumen:** Combinar conjuntos de pruebas de capacidades por dominio (SWE-bench Pro), **Artificial Analysis** (calidad frente a tok/s y $\$/\text{M}$ tokens) y el volumen de tokens en producción de **OpenRouter**.

<!--en:7d746d8f-->
::: {.slide title="Resolución estadística de las puntuaciones por pares de Arena"}

<!--en:562533ca-->
[Matemática Elo de Bradley-Terry]{.kicker}

<!--en:4e0e18dd-->
- **Tamaño de muestra necesario:** Una diferencia de $+20$ puntos Elo ($52.9\%$ de victorias) requiere **$v \ge (347/10)^2 \approx 1{,}204$ votos directos** solo para alcanzar $2\,\text{SE}$.

<!--en:0d249d00-->
- **Inversión por mezcla de dominios:** Un modelo con una ventaja global de $+20$ puntos Elo puede aun así perder **$40\%\text{--}60\%$** en el $10\%$ de los prompts que corresponden a la tarea del dominio.

<!--en:5c9dca94-->
::: {.slide title="Disciplina de evaluación específica de la tarea"}

<!--en:0275ea91-->
[Selección para el dominio]{.kicker}

<!--en:142e625a-->
- **1. Preseleccionar 3-4 candidatos:** Filtrar las tablas de clasificación públicas por licencia, número de parámetros y límite de VRAM y latencia.

<!--en:9ec971e6-->
- **2. Dimensionar un conjunto de evaluación pareado del dominio:** Muestrear entradas reales del flujo de trabajo, fijar $n$ con el error estándar pareado $\text{SE} = \sqrt{(p_{10} + p_{01})/n}$ e incluir modelos de referencia triviales y heurísticos rápidos.

<!--en:5e6e3436-->
- **3. Inspeccionar pares discordantes:** Auditar los ejemplos donde Modelo A $\neq$ Modelo B antes de desplegar.

<!--en:68c1aca9-->
::: {.slide title="Anatomía de un artefacto de modelo reproducible"}

<!--en:e92caa5b-->
[Identidad del artefacto]{.kicker}

<!--en:178563f0-->
Un «modelo» nunca es solo un archivo de tensores de pesos: reproducir sus predicciones exige fijar cinco componentes acoplados en una revisión inmutable:

<!--en:490035e7-->
- **1. Configuración (`config.json`, `generation_config.json`):** Hiperparámetros de arquitectura, escalado de RoPE y parámetros predeterminados de muestreo y tokens de parada.

<!--en:33d6d0b8-->
- **2. Pesos (`*.safetensors`):** Parámetros tensoriales en un tipo numérico exacto o formato de cuantización.

<!--en:da602b6f-->
- **3. Preprocesamiento y tokenizador (`tokenizer.json`, plantilla de chat):** Fusiones del vocabulario, identificadores de tokens especiales y formato de roles de sistema y usuario.

<!--en:e544f7a4-->
- **4. Documentación y licencia (`README.md`, `LICENSE`):** Uso previsto, resultados de evaluación y términos legales en esa revisión.

<!--en:ab1c100a-->
- **5. Revisión inmutable (SHA de Git de 40 caracteres):** Fija los cuatro componentes en un único momento.

<!--en:08d7f53a-->
::: {.slide title="Fijación de revisiones inmutables y registro de un manifiesto" layout="tight"}

<!--en:f61edcd4-->
[Bloqueo de dependencias]{.kicker}

<!--en:23dce963-->
Los repositorios del Hub son repositorios Git: el propietario del repositorio puede mover o sobrescribir mañana la rama `main`, una etiqueta de versión (`v1.0`) o una referencia de solicitud de incorporación de cambios (`refs/pr/3`).

<!--en:6f9f2502-->
- **Fijar el SHA de commit de 40 caracteres:**

<!--en:918d9582-->
- **Registrar el linaje con `parent`:** Un adaptador LoRA o una exportación cuantizada GGUF/AWQ quedan incompletos si no se registra el SHA de commit `parent` exacto del modelo base del que proceden.

<!--en:9c7befea-->
::: {.slide title="Fijación de revisiones inmutables y registro de un manifiesto (código)" layout="tight"}

<!--en:f61edcd4-2-->
[Bloqueo de dependencias]{.kicker}

<!--en:f80d8a47-->
::: {.slide title="Seguridad de checkpoints: ataques con pickle frente a safetensors"}

<!--en:ad78bed4-->
[Deserialización segura]{.kicker}

<!--en:10ed3fea-->
- **Por qué son peligrosos los checkpoints heredados de `pickle` (`.bin` / `.pt`):** `pickle` es una máquina virtual de pila cuyo código de operación `__reduce__` invoca funciones cualesquiera de Python durante la carga, por lo que abrir uno (p. ej., `torch.load(..., weights_only=False)`) ejecuta código arbitrario; incluso la lista de permitidos de `weights_only=True` se pudo eludir (**CVE-2025-32434**).

<!--en:46655f28-->
- **Por qué `safetensors` es seguro por diseño:** Almacena un tamaño de cabecera de 8 bytes, una cabecera JSON pura en UTF-8 (`dtype`, `shape`, desplazamientos `[begin, end)`) y bytes planos de tensores: cero códigos de operación ejecutables y `mmap` instantáneo sin copias.

<!--en:d67db5d6-->
::: {.slide title="Auditoría de código remoto, licencias y crecimiento de la caché local"}

<!--en:16511db8-->
[Operaciones de la cadena de suministro]{.kicker}

<!--en:226c3219-->
- **1. `trust_remote_code=True` y `auto_map`:** Ejecuta archivos `.py` del repositorio; si `config.json` referencia un repositorio externo de código, fijar **ambos** SHA de commit.

<!--en:61463762-->
- **2. Licencia en el SHA fijado:** Distinguir Apache-2.0/MIT de licencias con límites de uso aceptable (topes de usuarios activos mensuales) o pesos no comerciales CC-BY-NC.

<!--en:bd5b8c10-->
- **3. Higiene de disco en la caché:** Inspeccionar y depurar archivos obsoletos en `~/.cache/huggingface` con `hf cache ls`, `hf cache rm` y `hf cache prune`.

<!--en:d116609d-->
::: {.slide title="Selección de fuentes de información de alta señal"}

<!--en:36b7e254-->
[Mantenerse al día]{.kicker}

<!--en:17dcb972-->
Con cientos de prepublicaciones y modelos nuevos cada día, sustituir el consumo continuo de redes sociales por un conjunto reducido y verificable de fuentes primarias:

<!--en:8f84d772-->
- **Selección diaria y semanal de investigación:**
  - **Hugging Face Papers:** Prepublicaciones seleccionadas diariamente por la comunidad con enlace directo al código y los pesos.
  - **Un boletín técnico:** P. ej., *Ahead of AI* de Sebastian Raschka, *Import AI* de Jack Clark o *The Batch* de Andrew Ng.

<!--en:6a63e0dc-->
- **Sistemas, kernels y verificación empírica:**
  - **Debates en `r/LocalLLaMA` y `llama.cpp`:** Pruebas reales de cuantización, mediciones de throughput e informes de reproducción.
  - **GPU MODE y EleutherAI:** Clases avanzadas sobre kernels, análisis post mortem de entrenamiento distribuido e investigación abierta sobre preentrenamiento.

<!--en:43c8a806-->
- **Regla de citación:** Usar los anuncios para descubrir novedades, pero verificar y citar siempre el artículo original, la ficha de datos o la ficha del modelo.

<!--en:c041d63c-->
::: {.slide title="Repaso de conceptos: tablas de clasificación, fijación y seguridad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e05a9405-->
Tres preguntas para poner a prueba el criterio sobre evaluación y cadena de suministro:

<!--en:d9f19391-->
1. Dos modelos están separados por $15$ puntos Elo en la tabla de clasificación de Arena tras $v = 400$ votos cara a cara. ¿Es estadísticamente significativa esta diferencia?

<!--en:b7e96963-->
2. Cada repositorio del pipeline está fijado a un SHA de commit de 40 caracteres y carga `model.safetensors`. Indicar tres factores *externos* a los repositorios del Hub que aún pueden cambiar las salidas del modelo entre máquinas.

<!--en:19f62a62-->
3. Se inspecciona la cabecera `safetensors` de `openai-community/gpt2` (GPT-2 small, $124\text{M}$ parámetros) y se suman las formas de los tensores del archivo, con un resultado de $\sim 137\text{M}$ valores. ¿Por qué la suma de la cabecera supera los $124\text{M}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:5f20bca3-->
1. **No.** Con $v = 400$ votos, el error estándar es $\text{SE} \approx 347 / \sqrt{400} = 17.35$ puntos Elo. Una diferencia de $15$ puntos queda a menos de $1\,\text{SE}$ de cero (bien dentro del ruido de muestreo).

<!--en:8e32f93a-->
2. (i) **Versiones del motor de inferencia o de los kernels y asociatividad de punto flotante en hardware** (versión de CUDA/cuBLAS/vLLM, arquitectura de GPU, tamaño del lote que altera el orden de reducción); (ii) **prompt del sistema, plantilla de chat o salidas del reloj y herramientas en tiempo de ejecución**; (iii) **muestreo con PRNG sin semilla o dependiente del hardware** (`temperature > 0`).

<!--en:18602965-->
3. El archivo también almacena búferes que no son parámetros: las máscaras de atención causal `attn.bias` de forma $1 \times 1 \times 1024 \times 1024$ en cada una de las 12 capas ($12 \times 1024^2 \approx 12.6\text{M}$ valores). Al sumarlas a los 124.4 millones de parámetros se obtiene exactamente la suma de la cabecera.

<!--en:72fb60e6-->
::: {.slide title="Resumen: navegación por el ecosistema de código abierto"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:997bdde2-->
| Capa del ecosistema | Modo de fallo habitual | Buena práctica de ingeniería |

<!--en:dacb4f13-->
| **Descubrimiento de modelos y conjuntos de datos** | Elegir según el recuento total de descargas o el revuelo en redes sociales | Filtrar por tarea, licencia, actualidad y adecuación de la arquitectura; leer las fichas del modelo y del conjunto de datos |

<!--en:c705f39c-->
| **Interpretación de tablas de clasificación** | Tratar una única tabla de clasificación estática como verdad de referencia | Triangular Arena, LiveBench, conjuntos de capacidades, Artificial Analysis y el volumen de OpenRouter |

<!--en:3565369e-->
| **Selección de modelos** | Desplegar el ganador de una tabla de clasificación sin pruebas en el dominio | Construir un conjunto de evaluación específico de la tarea dimensionado con errores estándar pareados y comparar frente a modelos de referencia sencillos |

<!--en:185c98b6-->
| **Reproducibilidad de versiones** | Cargar `revision="main"` o etiquetas de versión móviles | Fijar SHA de commit Git inmutables de 40 caracteres y registrar el linaje `parent` en un manifiesto inmutable |

<!--en:b316cb0c-->
| **Seguridad de checkpoints** | Cargar archivos pickle `.bin` / `.pt` no confiables o código remoto sin revisar | Exigir `safetensors`, auditar y fijar todos los módulos con `trust_remote_code=True` en todos los repositorios referenciados |

<!--en:aca7f132-->
| **Licencias e higiene de disco** | Suponer que «pesos abiertos» equivale a Apache-2.0; llenar el disco con archivos en caché | Registrar la licencia del commit fijado exacto y depurar `~/.cache/huggingface` con `hf cache prune` |
