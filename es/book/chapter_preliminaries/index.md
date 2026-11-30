<!--en:99f029dc-->
# Preliminares

<!--en:1c878d5c-->
Para adentrarse en el aprendizaje profundo, necesitará algunas técnicas y conocimientos esenciales. Para preparar los datos, aprenderá a (i) almacenar y manipular datos multidimensionales en memoria (:numref:`sec_ndarray`) y (ii) cargar y limpiar datos tabulares procedentes de archivos sin procesar que contienen valores faltantes y campos de texto categóricos (:numref:`sec_pandas`). Para trabajar con los modelos, necesitará (iii) manejar con soltura las operaciones de álgebra lineal que transforman representaciones de alta dimensión y miden su magnitud (:numref:`sec_linear-algebra`). También necesitará (iv) usar el cálculo diferencial para determinar en qué sentido ajustar cada parámetro para reducir el valor de la función de pérdida (en inglés, loss function) (:numref:`sec_calculus`) y (v) usar la diferenciación automática para que el framework aplique la regla de la cadena a millones de parámetros (:numref:`sec_autograd`). Por último, necesitará (vi) conocimientos prácticos de probabilidad y estadística, el principal lenguaje que usamos para razonar en condiciones de incertidumbre y distinguir la señal real del ruido de muestreo (:numref:`sec_prob`).

<!--en:b260a88f-->
El aprendizaje profundo aporta *escala* al álgebra lineal, al cálculo y a la probabilidad clásicos. Los aplicamos a millones o incluso miles de millones de variables, para las que el cálculo a mano resulta inviable. Para trabajar a esa escala, nos apoyamos en dos pilares de software que todos los capítulos siguientes dan por sentados. Las *bibliotecas de tensores* aplican operaciones compiladas a arrays numéricos completos en paralelo, tanto en CPU como en GPU. La *diferenciación automática* calcula de forma mecánica las derivadas de programas numéricos arbitrarios.

<!--en:f80eaf99-->
Este capítulo ofrece una introducción breve y práctica a estos temas. Si ya domina NumPy, el álgebra lineal y el cálculo de varias variables, puede leer por encima las partes que le resulten familiares. Aun así, recomendamos leer la :numref:`sec_autograd` sobre diferenciación automática y la :numref:`sec_prob` sobre errores estándar y estimación estadística, porque en los capítulos posteriores recurriremos a ambas con frecuencia. Para profundizar en la teoría, el apéndice *Matemáticas para el aprendizaje profundo* desarrolla en detalle el álgebra lineal (:numref:`chap_mdl-linear-algebra`), el cálculo (:numref:`chap_mdl-calculus`) y la probabilidad y la estadística (:numref:`chap_mdl-probability-statistics`), con demostraciones y deducciones completas.

<!--en:f95cd064-->
Fundamentos matemáticos y pilares de software del aprendizaje profundo<br>**tensores · preprocesamiento de datos · álgebra lineal · cálculo · diferenciación automática · probabilidad**

<!--en:6cf1b367-->
::: {.slide title="Por qué el aprendizaje profundo necesita dos nuevos pilares de software"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ae10ee56-->
- **Límites del código escalar a gran escala:** Un solo lote de 256 imágenes de Fashion-MNIST contiene $200{,}704$ píxeles. Los modelos fundacionales actualizan $10^9\text{--}10^{12}$ pesos por paso.

<!--en:a3dfb076-->
- **Pilar 1 (kernels para tensores contiguos):** Almacenar los valores directamente en búferes de RAM o VRAM, sin encapsular cada valor en un objeto, y transformar lotes enteros en los carriles de ejecución SIMD o de la GPU.

<!--en:4f0d8e66-->
- **Pilar 2 (diferenciación automática en modo inverso):** Registrar el grafo dirigido acíclico (DAG) de la ejecución para obtener los gradientes $\nabla_{\mathbf{w}} L$ de todos los parámetros en un solo barrido hacia atrás.

<!--en:b7e16f22-->
- **Fundamento estadístico:** Acotar la incertidumbre del conjunto de prueba ($\sigma/\sqrt{n}$) y actualizar las creencias con la regla de Bayes.

<!--en:0b98ef17-->
::: {.slide title="Anatomía de una iteración completa de aprendizaje automático"}

<!--en:23989a1a-->
[El bucle de aprendizaje]{.kicker}

<!--en:9a266d27-->
- **De los datos a los tensores:** Interpretar las tablas sin procesar, imputar los valores faltantes sin incurrir en una fuga de datos y almacenar los lotes en búferes contiguos de tipo `float32` o `bfloat16`.

<!--en:f26dd743-->
- **Pasada hacia adelante:** Proyectar las entradas para obtener los logits de cada clase mediante productos de matrices por lotes $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$.

<!--en:23471840-->
- **Pérdida y barrido hacia atrás:** Evaluar la pérdida escalar $L$ y propagar los productos vector-jacobiana hacia atrás para calcular $\nabla_{\mathbf{W}} L$.

<!--en:5ce4354d-->
- **Paso y evaluación estadística:** Actualizar los parámetros y cuantificar la magnitud de las barras de error para muestras finitas.

<!--en:1505df49-->
::: {.slide title="Ejemplos concretos que guían cada sección"}

<!--en:05adf916-->
[Hilo conductor]{.kicker}

<!--en:a48d1fdf-->
- **Tensores y álgebra lineal (lote `images`):** Aplanar cada imagen de un minilote de Fashion-MNIST de forma `(256, 1, 28, 28)` para obtener $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ y multiplicar esta matriz por $\mathbf{W} \in \mathbb{R}^{784 \times 10}$.

<!--en:e733e01c-->
- **Preprocesamiento de datos (`house_tiny.csv`):** 10 viviendas con datos faltantes sobre el número de habitaciones, tipos de techo como categorías y escalas que difieren en un factor de $500\times$.

<!--en:ab706a3d-->
- **Cálculo y diferenciación automática (pérdida en el ajuste de una recta y flujo de control):** Minimizar la pérdida $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ al ajustar una recta a 3 puntos y diferenciar cálculos que incluyen bucles de Python.

<!--en:3f8a21a9-->
- **Probabilidad (lanzamientos de monedas y pruebas de detección):** Bandas de confianza de anchura proporcional a $1/\sqrt{n}$ y diagnóstico médico bayesiano en dos etapas.

<!--en:caba10a0-->
::: {.slide title="Orientaciones para estudiar los preliminares y el apéndice de matemáticas"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:9b3735d4-->
- **Enfoque práctico de sistemas:** Cada concepto se ilustra con código ejecutable del framework para trabajar con formas, tipos de datos, referencias a la misma memoria y gradientes.

<!--en:094e4495-->
- **Secciones de lectura imprescindible:** Incluso con conocimientos de NumPy y cálculo, estudiar **la sección sobre diferenciación automática** para entender cómo funciona el grafo dirigido acíclico (DAG), qué efecto tiene `detach` y qué riesgos implica actualizar los valores en la misma zona de memoria. Estudiar **la sección sobre probabilidad** para comprender los errores estándar en muestras finitas.

<!--en:168f56e1-->
- **Demostraciones teóricas en profundidad:** Consultar los **capítulos §{num:chap_mdl-linear-algebra}, §{num:chap_mdl-calculus} y §{num:chap_mdl-probability-statistics} (apéndice de matemáticas)** para estudiar la descomposición en valores singulares (SVD), las identidades del cálculo matricial y las propiedades asintóticas del estimador de máxima verosimilitud (MLE).
