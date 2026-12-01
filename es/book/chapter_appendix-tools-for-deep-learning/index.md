<!--en:8fb4d2dc-->
# Herramientas para el aprendizaje profundo

<!--en:52543bfb-->
La mayoría de quienes leen este libro ejecutan el código por primera vez en una computadora portátil o en una pestaña del navegador: abren un cuaderno, ejecutan las celdas, cambian la tasa de aprendizaje y vuelven a ejecutarlas. Tarde o temprano algo deja de caber. Un modelo necesita más memoria de la que tiene el equipo, un entrenamiento tardaría una semana o un modelo de lenguaje abierto descargado para un proyecto de fin de semana escribe tres palabras por segundo. Cada caso parece una pregunta sobre qué producto elegir. En el fondo, siempre se repiten las mismas preguntas: ¿cabe el trabajo en memoria?, ¿qué limita su velocidad? y ¿cuánto costará obtener un resultado completo?

<!--en:35dc7d83-->
Los productos cambian en cuestión de meses, pero las respuestas se apoyan en unas pocas reglas más duraderas. La memoria determina qué puede ejecutarse, así que comprobamos si un trabajo cabe antes de intentar acelerarlo. Cuando un modelo de lenguaje genera texto, por cada nuevo token lee de la memoria cada peso que utiliza, por lo que el ancho de banda de memoria fija la velocidad de generación. La máquina más barata por hora no produce el experimento más económico si ejecuta el trabajo más despacio o si el trabajo falla a mitad de camino; por ello, comparamos el costo de un resultado completo. Además, un resultado que no puede volver a ejecutarse a partir de lo registrado no se puede verificar ni usar como base, de modo que la reproducibilidad forma parte del flujo de trabajo desde la primera celda. En el :numref:`chap_performance`, un programa quedaba limitado por su aritmética, por su ancho de banda de memoria o por el costo adicional de emitir operaciones. Estas reglas aplican ese mismo modelo a las decisiones sobre qué ejecutar, alquilar, comprar y desplegar.

<!--en:f8af5c3c-->
El capítulo avanza desde un único cuaderno interactivo hasta el entrenamiento en varias máquinas y la atención de solicitudes de inferencia en producción. Empezamos por el entorno donde se ejecuta el código en el día a día: gestionar el estado del kernel de Jupyter y los entornos locales de `uv` para que los resultados no dependan de un historial de ejecución oculto (:numref:`sec_interactive_development`), ejecutar cuadernos sin ninguna configuración local en Colab y Kaggle (:numref:`sec_hosted_notebooks`) y valorar los aceleradores alquilados en la nube según el costo total de un resultado completo (:numref:`sec_cloud_instances`). A continuación, pasamos al hardware y a los artefactos externos: decidir qué comprar a partir de la capacidad de memoria, el ancho de banda y los límites de cómputo (:numref:`sec_hardware_buyers`), así como descubrir, evaluar, fijar versiones y revisar las licencias de modelos preentrenados y conjuntos de datos en repositorios públicos (:numref:`sec_software_ecosystem`). Por último, escalamos entre máquinas y colaboradores: dividimos el entrenamiento entre varios aceleradores (:numref:`sec_training_systems`), atendemos solicitudes de inferencia de usuarios concurrentes bajo objetivos de latencia (:numref:`sec_model_serving`) y vemos cómo se compila y se mantiene este mismo libro a partir de archivos Markdown de fuente única (:numref:`sec_developers_guide`).

<!--en:7da7f1cb-->
Los precios, los nombres de productos, las cuotas y las versiones de las bibliotecas cambian con rapidez. Las secciones que los citan indican la fecha de cada dato; compruébelos antes de usarlos.

<!--en:604fe18a-->
Los documentos generados de utilidades y de la API `d2l` siguen disponibles como páginas HTML de referencia en las que se puede buscar. No forman parte de la secuencia didáctica ni de la edición en PDF.

<!--en:5dd576ec-->
## Recursos y lecturas adicionales {.unnumbered}

<!--en:71077584-->
Los recursos siguientes acompañan las secciones de este capítulo, desde el trabajo en una sola máquina hasta el entrenamiento y la atención de solicitudes de inferencia a gran escala. Todos son de acceso gratuito en línea.

<!--en:1a925603-->
**Sistemas y escalado**

<!--en:3474c6d3-->
- [How to Scale Your Model — Austin et al., Google DeepMind (2025)](https://jax-ml.github.io/scaling-book/): libro en línea sobre cómo predecir el rendimiento antes de medirlo; abarca modelos roofline, anatomía de las TPU y las GPU, paralelismo y aritmética de la inferencia desarrollada con cálculos numéricos para la :numref:`sec_hardware_buyers`, la :numref:`sec_training_systems` y la :numref:`sec_model_serving`.

<!--en:783b25e3-->
- [The Ultra-Scale Playbook — Hugging Face (2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): guía para entrenar en clústeres de GPU basada en más de 4000 ejecuciones medidas en hasta 512 GPU; amplía la :numref:`sec_training_systems` con presupuestos detallados de memoria y compromisos de paralelismo.

<!--en:1cb373fe-->
- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/): clases en YouTube y tareas prácticas en GitHub en las que se construye un modelo de lenguaje de extremo a extremo, desde la tokenización hasta el entrenamiento distribuido y la inferencia; sirve como curso complementario de la :numref:`sec_training_systems` y la :numref:`sec_model_serving`.

<!--en:98115f0f-->
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): videos, diapositivas y cuadernos que van desde los fundamentos de CUDA hasta FlashAttention y la cuantización, dirigidos a quienes quieran escribir los kernels cuyos límites estima la :numref:`sec_hardware_buyers`.

<!--en:38908ea7-->
**Razonamiento sobre el rendimiento**

<!--en:a4fc976e-->
- [Making Deep Learning Go Brrrr From First Principles — Horace He (2022)](https://horace.io/brrr_intro.html): ensayo breve que divide el tiempo de ejecución de un programa en cómputo, ancho de banda de memoria y costo adicional, la misma división en la que se apoya la :numref:`sec_hardware_buyers`.

<!--en:46a39da1-->
- [Transformer Inference Arithmetic — kipply (2022)](https://kipp.ly/p/transformer-inference-arithmetic): tamaños de la caché KV y límite de ancho de banda de la decodificación calculados a mano, las estimaciones en las que se basan la :numref:`sec_hardware_buyers` y la :numref:`sec_model_serving`.

<!--en:c18a5abb-->
- [Accelerating Generative AI with PyTorch II: GPT, Fast — PyTorch team (2023)](https://pytorch.org/blog/accelerating-generative-ai-2/): acompañado del código de [gpt-fast](https://github.com/meta-pytorch/gpt-fast); presenta una aceleración de la inferencia de casi 10 veces, construida paso a paso en menos de 1000 líneas de PyTorch mediante compilación, cuantización, decodificación especulativa y paralelismo de tensores.

<!--en:e6855df9-->
- [Which GPU for Deep Learning? — Tim Dettmers (2023)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/): actualizado por última vez en enero de 2023, por lo que sus ejemplos de hardware han quedado desactualizados, pero su método para elegir una GPU según la carga de trabajo complementa la :numref:`sec_hardware_buyers`.

<!--en:5d8b025f-->
**Artículos de revisión**

<!--en:5f8b0eff-->
- [A Survey on Efficient Inference for Large Language Models — Zhou et al. (2024)](https://arxiv.org/abs/2404.14294): taxonomía de optimizaciones de inferencia en los datos, el modelo y el sistema, con experimentos comparativos sobre métodos representativos; sirve de referencia de contexto para la :numref:`sec_model_serving`.

<!--en:774f6e59-->
- [A Survey on Large Language Model Acceleration Based on KV Cache Management — Li et al. (2024)](https://arxiv.org/abs/2412.19442): métodos para almacenar, comprimir y desalojar la caché KV que introduce la :numref:`sec_model_serving`, junto con una lista seleccionada de artículos.

<!--en:eeeb051a-->
**Cómo mantenerse al día**

<!--en:bd3915f4-->
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) y [llama.cpp discussions](https://github.com/ggml-org/llama.cpp/discussions): informes de lanzamientos, resultados de cuantización, mediciones de hardware e intentos de reproducción; la :numref:`sec_software_ecosystem` explica cómo ponderar este tipo de fuentes.

<!--en:0b9f61a6-->
- [Pro Git — Chacon and Straub](https://git-scm.com/book/en/v2): libro gratuito cuyos capítulos 1 a 3 y 6 cubren el flujo de trabajo con Git y solicitudes de incorporación de cambios que supone la :numref:`sec_developers_guide`.

<!--en:e76fff19-->
Herramientas para el aprendizaje profundo: de cuadernos locales a clústeres distribuidos y atención de solicitudes de inferencia<br>**kernels reproducibles · entornos alojados · economía en la nube · modelos roofline de hardware · artefactos de pesos abiertos · entrenamiento distribuido · motores de inferencia**

<!--en:c169e67c-->
::: {.slide title="Cuatro preguntas de sistemas tras cada elección de herramientas"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:6a02baab-->
- **1. ¿Cabe en memoria?** El entrenamiento mantiene en VRAM parámetros, gradientes, momentos del optimizador ($16N$) y activaciones; un error por falta de memoria (OOM) detiene la ejecución antes de que importen los FLOP/s.

<!--en:d07db932-->
- **2. ¿Qué limita el throughput?** El entrenamiento y el prefill del prompt están limitados por cómputo, mientras que la decodificación autorregresiva con lote de tamaño 1 está limitada por el ancho de banda de memoria.

<!--en:63b97272-->
- **3. Costo y reproducibilidad:** Optimizar el costo total por resultado completo (incluidos la configuración, la salida de datos y la recuperación de instancias spot) y fijar entornos y hashes SHA desde la primera celda.

<!--en:517c847d-->
::: {.slide title="Tres ecuaciones desde primeros principios para dimensionar sistemas"}

<!--en:b2d9898b-->
[Reglas cuantitativas]{.kicker}

<!--en:7fd2b1d8-->
- **Estado de entrenamiento y cómputo (§{sec_hosted_notebooks}, §{sec_hardware_buyers}, §{sec_training_systems}):** Adam en precisión mixta consume $16\text{ B/param}$ y $C \approx 6ND\text{ FLOPs}$ para $N$ parámetros y $D$ tokens.

<!--en:50b9507a-->
- **Decodificación e intervalos de checkpoint (§{sec_hosted_notebooks}-§{num:sec_model_serving}):** La decodificación con lote de tamaño 1 transfiere $B_w + B_{\text{kv}}$ al ancho de banda $\beta$, y la ley de Young fija un checkpoint cada $\tau^* = \sqrt{2\delta M}$.

<!--en:d694597f-->
::: {.slide title="Recorrido del capítulo §{num:chap_appendix_tools}: de la computadora portátil a producción"}

<!--en:00be04d1-->
[Estructura del capítulo]{.kicker}

<!--en:ad3d532b-->
- **§{sec_interactive_development}-§{num:sec_cloud_instances} Cuadernos, máquinas alojadas y nube:** Disciplina del estado del kernel, archivos de bloqueo de `uv`, persistencia en Colab/Kaggle y costo en la nube por resultado completo.

<!--en:46b2f579-->
- **§{sec_hardware_buyers}-§{num:sec_software_ecosystem} Hardware y ecosistema:** Modelos roofline de capacidad frente a ancho de banda, memoria unificada para MoE, resolución del Elo de Arena y fijación con `safetensors`/SHA.

<!--en:931e7f99-->
- **§{sec_training_systems}-§{num:sec_utils} Escalado, inferencia y estructura interna de D2L:** DDP/FSDP2, paralelismo 3D, procesamiento por lotes continuo, PagedAttention y compilación de fuente única de D2L.

<!--en:8142e7ce-->
::: {.slide title="Benchmarks prácticos a lo largo del capítulo"}

<!--en:05adf916-->
[Hilo pedagógico]{.kicker}

<!--en:06cebc8a-->
- **Configuración reproducible y economía (§{sec_interactive_development}-§{num:sec_cloud_instances}):** `uv pip sync`, huellas de entorno y modelos de costo en la nube que incluyen el tiempo de ingeniería en 4090 / A100 / H100.

<!--en:f26e36ed-->
- **Dimensionamiento y verificación (§{sec_hardware_buyers}-§{num:sec_software_ecosystem}):** Estado de entrenamiento de un modelo 7B ($78\text{ GiB}$ completo frente a $\sim 4\text{ GiB}$ con QLoRA), cotas de decodificación, error estándar de Bradley-Terry ($347/\sqrt{v}$) y manifiestos congelados.

<!--en:e6bc6299-->
- **Entrenamiento distribuido, inferencia y compilación (§{sec_training_systems}-§{num:sec_developers_guide}):** FSDP2 en 8 GPU ($22\text{ GiB}$ frente a $95\text{ GiB}$ con DDP), simuladores de procesamiento por lotes continuo y cálculo de hash de prefijos de salida.

<!--en:5ec7fbd8-->
::: {.slide title="Cómo recorrer este capítulo y mantenerse al día"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:33b7fe08-->
- **Configuración inmediata (§{sec_interactive_development}-§{num:sec_hosted_notebooks}):** Empezar aquí para ejecutar los cuadernos del libro de forma local con `uv` o en Colab y Kaggle sin perder trabajo por sesiones efímeras.

<!--en:50ebd20b-->
- **Decisiones de infraestructura (§{sec_cloud_instances}-§{num:sec_software_ecosystem}):** Leer estas secciones antes de alquilar GPU en la nube, ensamblar una estación de trabajo o adoptar un checkpoint de pesos abiertos de Hugging Face.

<!--en:ecb18b1a-->
- **Escalado y contribuciones (§{sec_training_systems}-§{num:sec_utils}):** Estudiar §{sec_training_systems}-§{num:sec_model_serving} junto con el capítulo §{num:chap_performance} (*Rendimiento computacional*) para entrenamiento multi-GPU y atención de solicitudes de inferencia de LLM, §{sec_developers_guide} para contribuir a D2L y §{sec_utils} para las utilidades de `d2l`.

<!--en:c10e68dc-->
- **Referencias complementarias:** Combinar este capítulo con *How to Scale Your Model* de DeepMind, *Ultra-Scale Playbook* de Hugging Face y Stanford CS336.

<!--en:05480b67-->
**A continuación (§{sec_interactive_development} Cuadernos):** Cómo funciona el modelo de ejecución del kernel de Jupyter, por qué el estado oculto rompe la reproducibilidad y cómo configurar entornos locales deterministas con `uv`.
