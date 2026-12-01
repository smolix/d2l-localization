<!--en:5a7d784a-->
# Álgebra lineal

<!--en:0c6eb0f1-->
Todas las redes neuronales de este libro se construyen a partir de productos matriciales: una capa lineal multiplica su entrada por una matriz de pesos, la atención multiplica consultas por claves y una red recurrente multiplica su estado oculto por la misma matriz en cada paso. En la :numref:`sec_linear-algebra` calculamos estos productos sin preguntarnos qué *hace* en realidad una matriz a los vectores sobre los que actúa. Este capítulo opcional aborda esa pregunta geométrica, demostraciones incluidas; nada en el texto principal depende de él, pero ver la geometría que hay detrás de los productos matriciales cambia la forma en que leemos casi todos los modelos del libro.

<!--en:11da4ad8-->
Consideremos una imagen de Fashion-MNIST de 784 píxeles que se transforma en 256 características. ¿Hasta qué punto son similares dos imágenes, cuánta información descarta la capa y qué ocurre si aplicamos la misma transformación lineal cincuenta veces seguidas? Como no podemos dibujar en 784 dimensiones, las respuestas provienen del álgebra que extiende la geometría del plano a cualquier dimensión.

<!--en:cde83739-->
Una matriz complicada se vuelve transparente cuando se observa a lo largo de las direcciones adecuadas. Hacia 1810, Gauss ajustó la órbita del asteroide Palas a más observaciones que incógnitas mediante mínimos cuadrados, un problema que la primera sección resuelve y la última retoma. En ejes ortonormales, las longitudes y los ángulos se reducen a productos escalares; a lo largo de los vectores propios, una matriz cuadrada escala cada dirección por un único escalar; y en un par de bases singulares, *cualquier* matriz se descompone en estiramientos independientes. Estas ideas explican por qué la atención divide las puntuaciones por $\sqrt{d}$ (:numref:`sec_attention-scoring-functions`), cuándo explotan los gradientes recurrentes (:numref:`sec_bptt`) y qué puede representar un adaptador de bajo rango.

<!--en:f7f9125b-->
El capítulo avanza en dos etapas. Primero, aplicamos una matriz una sola vez: la :numref:`sec_mdl-geometry-linear-algebraic-ops` extiende las longitudes, los ángulos y las proyecciones ortogonales (que proporcionan el punto más cercano en un subespacio), mientras que la :numref:`sec_mdl-linear-maps` analiza qué direcciones colapsan a cero y cuándo una aplicación es invertible. Después, elegimos coordenadas adaptadas a la matriz: los vectores propios y el teorema espectral para matrices simétricas (:numref:`sec_mdl-eigendecompositions`), el comportamiento no normal que los valores propios por sí solos no captan (:numref:`sec_mdl-spectra-in-practice`) y los vectores singulares con truncamiento óptimo de bajo rango para cualquier forma (:numref:`sec_mdl-svd-low-rank`). Dos matrices pequeñas ponen a prueba nuestra intuición a lo largo de todo el capítulo: $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, con valores propios complejos, y la cizalladura $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, cuyos vectores propios no generan el plano.

<!--en:3796f690-->
En una primera lectura, puede ojear los determinantes de dimensión $n$ y el análisis de los discos de Gershgorin, PageRank y los pseudoespectros en la :numref:`sec_mdl-spectra-in-practice`. En la :numref:`sec_mdl-linear-algebra-further-reading` se repasan los algoritmos numéricos para calcular valores propios y resolver sistemas lineales.

<!--en:21595c10-->
Álgebra lineal: geometría, espectros y estructura de bajo rango<br>**proyecciones · transformaciones lineales · descomposiciones en valores propios · estabilidad espectral · descomposición en valores singulares**

<!--en:8e674e67-->
::: {.slide title="Por qué el aprendizaje profundo necesita el álgebra lineal geométrica"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:499aa373-->
- **Más allá de la multiplicación mecánica:** Ver $\mathbf{X}\mathbf{W}$ geométricamente revela qué preserva, colapsa o amplifica una capa en $\mathbb{R}^d$.

<!--en:fe24de8c-->
- **Intuición en altas dimensiones:** Los productos escalares llevan las longitudes, los ángulos y las sombras ortogonales a imágenes de 784 píxeles o embeddings de dimensión 4096.

<!--en:b186d65d-->
- **Elección de ejes naturales:** Una matriz se vuelve transparente a lo largo de bases ortonormales de subespacios, vectores propios o vectores singulares.

<!--en:e9eba208-->
::: {.slide title="Hoja de ruta en dos etapas: de una aplicación a ejes naturales"}

<!--en:ddfd1d8f-->
[Estructura del capítulo]{.kicker}

<!--en:a8f4aa03-->
- **Etapa 1: coordenadas estándar (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}):** Medir la similitud, proyectar sobre subespacios ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$) e identificar las dimensiones que sobreviven frente a las que colapsan ($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **Etapa 2: coordenadas adaptadas a la matriz (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}):** Diagonalizar aplicaciones cuadradas repetidas ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), analizar la iteración de la potencia y el crecimiento no normal, y factorizar cualquier matriz de $m \times n$ mediante SVD ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="Tres teoremas fundamentales del capítulo §{num:chap_mdl-linear-algebra}"}

<!--en:2c5478a1-->
[Teoría fundamental]{.kicker}

<!--en:af4f3570-->
- **1. Proyección ortogonal ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$):** El punto más cercano en $S$ deja un residuo $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$, lo que convierte los mínimos cuadrados en un triángulo rectángulo.

<!--en:5fa31978-->
- **2. Teorema espectral ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Toda matriz simétrica real tiene valores propios reales y una base ortonormal de vectores propios.

<!--en:824da38e-->
- **3. Eckart-Young-Mirsky ($\mathbf{A}_k$):** Truncar la SVD en el rango $k$ da la aproximación óptima de rango $k$ en las normas espectral y de Frobenius.

<!--en:f71b0cda-->
::: {.slide title="Matrices de referencia y benchmarks empíricos"}

<!--en:05adf916-->
[Hilo pedagógico]{.kicker}

<!--en:3662cffc-->
- **Matrices de prueba concretas de $2 \times 2$:** Matriz de referencia $\mathbf{A}$ ($\lambda = 2 \pm i$ complejos, $\det = 5$), cizalladura defectuosa $\mathbf{T}$ ($g = 1 < a = 2$, deriva lineal) y matriz singular $\mathbf{B}$ de rango 1.

<!--en:14c9a2bf-->
- **Datos reales de alta dimensión:** Fashion-MNIST en $\mathbb{R}^{784}$ ($92\%$ con el hiperplano de media más cercana; cosenos no isotrópicos) y una foto de un gato de $400 \times 500$ ($9\%$ de almacenamiento con SVD de rango 20 y $8\%$ de error).

<!--en:15d021a2-->
::: {.slide title="Cómo recorrer este capítulo"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:8bad973b-->
- **Lo esencial en una primera lectura:** Centrarse en las proyecciones ortogonales y el escalado de la atención por $1/\sqrt{d}$ (§{sec_mdl-geometry-linear-algebraic-ops}), los espacios columna y nulo y el teorema rango-nulidad (§{sec_mdl-linear-maps}), el teorema espectral y las matrices definidas positivas (§{sec_mdl-eigendecompositions}), la iteración de la potencia y el crecimiento transitorio (§{sec_mdl-spectra-in-practice}), y el flujo completo de SVD, LoRA y condicionamiento (§{sec_mdl-svd-low-rank}).

<!--en:17f74952-->
- **Qué ojear en una primera lectura:** El determinante axiomático por permutaciones de dimensión $n$ (§{sec_mdl-linear-maps}), los discos de Gershgorin, PageRank y los $\varepsilon$-pseudoespectros (§{sec_mdl-spectra-in-practice}) se pueden omitir sin perder el hilo principal.

<!--en:fc711756-->
- **Espacios reales frente a complejos:** Se trabaja en espacios vectoriales reales $\mathbb{R}^d$ en todo el capítulo y se introducen los números complejos $\mathbb{C}$ solo cuando matrices reales como las rotaciones o $\mathbf{A}$ imponen valores propios complejos.

<!--en:67b05a19-->
- **Mentalidad numérica:** Cada sección combina teoremas exactos con las realidades del punto flotante: por qué se recortan los cosenos a $[-1, 1]$, se usa QR o SVD en lugar de las ecuaciones normales, se llama a `solve` en lugar de `inv` y se aplica un umbral a los valores singulares diminutos.

<!--en:43c83f81-->
**A continuación (§{sec_mdl-geometry-linear-algebraic-ops} Vectores, ángulos y proyecciones):** Cómo el producto escalar extiende las longitudes del plano, los ángulos, las sombras ortogonales y los hiperplanos separadores a 784 dimensiones.
