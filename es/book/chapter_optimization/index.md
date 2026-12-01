<!--en:5ef9f633-->
# Algoritmos de optimización

<!--en:267e3a3d-->
En los capítulos anteriores entrenamos todas las redes profundas con una receta estándar, como el SGD con minilotes (en inglés, minibatch SGD) con momentum de $0.9$ o AdamW con calentamiento lineal (en inglés, linear warmup) y decaimiento cosenoidal (véase la :numref:`sec_training_recipes`). Cuando una ejecución de entrenamiento diverge y da `nan`, reducimos la tasa de aprendizaje (en inglés, learning rate). Cuando el avance se estanca, ajustamos la programación de la tasa de aprendizaje o el tamaño del lote (en inglés, batch size). En este capítulo examinamos cómo funciona el optimizador para responder a tres preguntas prácticas. ¿Qué determina la tasa de aprendizaje máxima que mantiene la estabilidad y la velocidad de convergencia por debajo de ese límite? ¿Cómo modifica cada componente de una receta de entrenamiento moderna el paso de actualización? ¿Cómo deben variar esos hiperparámetros al aumentar el tamaño de los modelos y de los lotes?

<!--en:a1cfb999-->
El descenso de gradiente es anterior a la computación moderna. Augustin-Louis Cauchy lo propuso en 1847 para calcular órbitas planetarias. En 1951, Herbert Robbins y Sutton Monro analizaron la búsqueda de raíces a partir de observaciones ruidosas con tamaños de paso decrecientes. Tanto en los problemas clásicos como en los modernos, dos obstáculos fundamentales limitan a todo optimizador basado en gradientes:

<!--en:20853ff6-->
1. **Mal condicionamiento (curvatura desigual):** La superficie de la función de pérdida tiene mucha curvatura en unas direcciones y poca en otras. La tasa de aprendizaje debe ser lo bastante pequeña para mantener la estabilidad en la dirección de mayor curvatura. Con esa tasa, el avance en las direcciones más planas es muy lento.

<!--en:6d77785d-->
2. **Ruido del gradiente:** Estimamos el gradiente de cada actualización con los ejemplos de un minilote, que solo abarcan parte del conjunto de datos. La varianza debida al muestreo impide que los iterados con un tamaño de paso constante se estabilicen en un mínimo.

<!--en:7f987165-->
![Los dos obstáculos en un valle cuya curvatura transversal es $20$ veces la longitudinal ($\kappa = 20$). A la izquierda, el descenso de gradiente zigzaguea en la dirección de mayor curvatura y avanza muy despacio en la más plana. A la derecha, con gradientes ruidosos y un tamaño de paso constante, los iterados llegan al entorno del mínimo y fluctúan dentro de una bola de ruido (la elipse discontinua indica dos desviaciones estándar).](../img/mdl-opt-two-obstacles.svg)

<!--en:2eb95fef-->
La :numref:`fig_opt_two_obstacles` muestra ambos obstáculos en un mismo valle bidimensional. En un optimizador moderno, cada decisión de diseño aborda uno de estos obstáculos mediante alguno de los tres mecanismos siguientes:

<!--en:02b01f48-->
* **Dirección del paso:** El momentum (véase la :numref:`sec_momentum`), los métodos adaptativos por coordenada como Adam y AdamW (véase la :numref:`sec_adam`) y los métodos que ortogonalizan las actualizaciones matriciales, como Muon (véase la :numref:`sec_muon`), sustituyen el gradiente original por una dirección precondicionada o suavizada. Con esa dirección se avanza más rápido por los valles mal condicionados.

<!--en:26068e71-->
* **Programación del tamaño de paso:** El calentamiento de la tasa de aprendizaje, el decaimiento cosenoidal o lineal y los programas con calentamiento, meseta y decaimiento (en inglés, warmup–stable–decay, WSD) permiten compaginar un avance rápido al principio con poco ruido al final (véase la :numref:`sec_scheduler`).

<!--en:52fc5741-->
* **Tamaño del minilote y aumento de escala:** El tamaño crítico del lote (en inglés, critical batch size) marca el umbral a partir del cual los minilotes más grandes dejan de reducir el número de pasos de optimización (véase la :numref:`sec_batch_size`). La parametrización de actualización máxima (en inglés, maximal update parametrization, $\mu\text{P}$, véase la :numref:`sec_scaling`) permite transferir directamente a redes mucho más anchas las tasas de aprendizaje ajustadas en un modelo sustituto pequeño.

<!--en:30161f0b-->
Para desarrollar cada método, combinamos un modelo analítico (un valle cuadrático bidimensional con número de condición $\kappa = 20$) con mediciones empíricas sistemáticas en dos benchmarks con redes neuronales. En la :numref:`sec_test_models` presentamos los dos modelos, el clasificador convolucional `FashionCNN` y el modelo de lenguaje Transformer `TinyLM`, que opera con bytes. Por último, en la :numref:`sec_practice` combinamos el recorte de gradientes (en inglés, gradient clipping), el promedio de pesos y el escalado de hiperparámetros en un protocolo de extremo a extremo para configurar ejecuciones de entrenamiento a gran escala y diagnosticar problemas.

<!--en:4583ac54-->
En este capítulo damos por conocidos los gradientes, los valores propios de las matrices simétricas y los fundamentos del SGD con minilotes (véase la :numref:`subsec_linear-regression-minibatch-sgd`). Presentamos deducciones breves cuando ayudan directamente a elegir los hiperparámetros y dejamos las demostraciones matemáticas más largas para el :numref:`chap_mdl-optimization`. La :numref:`sec_optimization-further-reading` reúne referencias comentadas a libros de texto, artículos de investigación y guías prácticas.

<!--en:544e580a-->
Algoritmos de optimización: geometría, estocasticidad y aumento de escala<br>**mal condicionamiento · ruido del gradiente · momentum · AdamW y Muon · programación de la tasa de aprendizaje · tamaño crítico del lote · μP**

<!--en:1ff56a59-->
::: {.slide title="Dos obstáculos para todo optimizador de aprendizaje profundo"}

<!--en:acc8203e-->
[El problema central]{.kicker}

<!--en:b9b351be-->
- **Obstáculo 1. Mal condicionamiento ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$):**
  - Para $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ ($\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$), la estabilidad en la dirección $x_2$ exige que $\eta < 2/\lambda_2 = 0.5$. Por tanto, la reducción de la magnitud de $x_1$ es $<10\%$ por paso ($47$ pasos para llegar al $1\%$ de error).

<!--en:550499f4-->
- **Obstáculo 2. Ruido del gradiente de minilote ($\operatorname{tr}(\boldsymbol{\Sigma})/b$):**
  - Al muestrear $b$ ejemplos por paso con una tasa de aprendizaje constante, los iterados fluctúan dentro de una **bola de ruido** estacionaria con varianza $\eta\sigma^2 / (2\lambda b)$.

<!--en:26dd0777-->
- **Tesis del capítulo:** Cada decisión de diseño de un optimizador moderno aborda uno de estos dos cuellos de botella.

<!--en:bdab91cc-->
::: {.slide title="Tres decisiones de diseño de una receta de entrenamiento moderna"}

<!--en:49387932-->
[Esquema de diseño]{.kicker}

<!--en:80315afc-->
- **1. Dirección del paso y precondicionamiento (§§{sec_momentum}–§{num:sec_muon}):**
  - Sustituir $-\nabla f(\mathbf{x})$ por la velocidad del momentum ($\mathbf{v}_t$), una dirección normalizada por coordenada mediante RMS (AdamW) o una dirección obtenida por ortogonalización espectral ($\mathbf{U}\mathbf{V}^\top$, Muon)

<!--en:d4d47dfd-->
- **2. Programación del tamaño de paso $\eta_t$ (§{sec_scheduler}):**
  - Aumentar $\eta_t$ durante el calentamiento para mantener la curvatura por debajo de $2/\eta_0$, mantener alto el presupuesto de recorrido $B_T = \sum_t \eta_t$ y reducir la tasa al final ($\eta_T \to 0$)

<!--en:347a23e7-->
- **3. Tamaño del lote, escalado con la anchura y medidas de protección (§§{sec_batch_size}–§{num:sec_practice}):**
  - Ajustar $b$ a $b_{\text{noise}}$, transferir tasas de aprendizaje entre redes de distinta anchura mediante $\mu\text{P}$ ($\eta/m$) y proteger el entrenamiento con el recorte de gradientes por norma global y la EMA de los pesos

<!--en:af68ee7b-->
::: {.slide title="De los modelos analíticos exactos a los benchmarks con redes neuronales"}

<!--en:b7a658bf-->
[Método de enseñanza]{.kicker}

<!--en:be94bbbe-->
- **Análisis de funciones cuadráticas y datos lineales (§§{sec_gd}–§{num:sec_sgd}):**
  - Calcular los límites exactos de estabilidad, la dependencia del amortiguamiento crítico respecto a $\sqrt{\kappa}$ y el exceso de pérdida $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$ en el valle con $\kappa=20$ y en el conjunto de datos de la NASA sobre perfiles aerodinámicos ($n=1{,}500, d=6$)

<!--en:8cabdac7-->
- **Dos redes neuronales complementarias (§§{sec_test_models}–§{num:sec_practice}):**
  - **`FashionCNN` ($421\text{K}$ parámetros):** Clasificación de imágenes durante varias épocas ($8.5$ épocas en $2{,}000$ pasos con $b = 256$). La exactitud se mide en el conjunto de prueba reservado.
  - **`TinyLM` ($471\text{K}$ / $3.3\text{M}$ parámetros):** Transformer que procesa bytes en una sola pasada por WikiText-103. La razón entre la mayor y la menor magnitud del gradiente por capa es de $40\times$.

<!--en:5ce1636c-->
::: {.slide title="Recorrido del capítulo §{num:chap_optimization}: secciones e invariantes fundamentales"}

<!--en:d1861b99-->
[Mapa del capítulo]{.kicker}

<!--en:6dc634f1-->
- **Fundamentos y benchmarks (§§{sec_gd}–§{num:sec_test_models}):**
  - Condición de estabilidad $\eta < 2/\lambda_{\max}$, borde de estabilidad $\lambda_{\max} \approx 2/\eta$, varianza de la bola de ruido $\frac{\eta\sigma^2}{2\lambda b}$, recuentos de referencia y umbrales de significación de $3\times$ la dispersión entre semillas

<!--en:46a6adb8-->
- **Direcciones precondicionadas (§§{sec_momentum}–§{num:sec_muon}):**
  - Tamaño de paso efectivo con momentum $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ ($O(\sqrt{\kappa})$), escala temporal del decaimiento de pesos con AdamW $\tau = \frac{1}{\eta\lambda}$ y actualización de Muon tras 5 pasos de ortogonalización de Newton–Schulz ($-\eta\mathbf{U}\mathbf{V}^\top$)

<!--en:4f271e46-->
- **Programación de la tasa de aprendizaje, aumento de escala y práctica del entrenamiento (§§{sec_scheduler}–§{num:sec_practice}):**
  - Calentamiento y presupuesto de recorrido $B_T$ con un programa WSD o cosenoidal, tamaño crítico del lote $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$, tasa de aprendizaje de las capas ocultas con $\mu\text{P}$ ($\eta/m$), recorte de gradientes ($\theta=1$) y EMA de los pesos

<!--en:223f6751-->
::: {.slide title="Guía de lectura del capítulo §{num:chap_optimization} y del apéndice matemático"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:70b0b512-->
- **Recorrido esencial para la práctica (§{sec_gd}–§{sec_adam}, §{sec_scheduler}–§{sec_batch_size}, §{sec_practice}):**
  - Dominar los dos cuellos de botella (**§{sec_gd}–§{sec_sgd}**), la comparación experimental de optimizadores (**§{sec_test_models}**), el momentum y AdamW (**§{sec_momentum}–§{sec_adam}**), la programación de la tasa de aprendizaje (**§{sec_scheduler}**), el tamaño crítico del lote (**§{sec_batch_size}**) y el diagnóstico en producción (**§{sec_practice}**).

<!--en:3da22afa-->
- **Aumento de escala avanzado y métodos matriciales (§{sec_muon}, §{sec_scaling}):**
  - Consultar **§{sec_muon} (Muon)** para el máximo descenso según la norma espectral mediante polinomios de Newton–Schulz y **§{sec_scaling} (Aumento de escala)** para la transferencia de la tasa de aprendizaje sin reajuste entre redes de distinta anchura mediante $\mu\text{P}$.

<!--en:5b1bf5f3-->
- **Relación con los capítulos posteriores y las demostraciones:**
  - En los capítulos sobre atención, Transformers, modelos de espacio de estados y rendimiento se retoman `TinyLM`, el cargador de bytes de WikiText-103 y el sistema de entrenamiento con AdamW y programación de la tasa de aprendizaje.
  - El texto presenta deducciones breves cuando orientan directamente la elección de hiperparámetros. Las demostraciones completas de convergencia y el análisis convexo se encuentran en el **capítulo §{num:chap_mdl-optimization} (*Matemáticas para el aprendizaje profundo: optimización*)**.

<!--en:f508964c-->
**A continuación (§{sec_gd} Paisajes de optimización y descenso de gradiente):** Cómo la curvatura en cada dirección y el número de condición $\kappa = \lambda_{\max}/\lambda_{\min}$ determinan el tamaño de paso máximo estable y el borde de estabilidad.
