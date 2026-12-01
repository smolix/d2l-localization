<!--en:e436e849-->
# Teoría de la información y divergencias

<!--en:6ef8edf1-->
La mayoría de los modelos de este libro se entrenan minimizando una pérdida de entropía cruzada: esta convierte el objetivo informal de asignar una probabilidad alta a los resultados observados en una función objetivo suave para el descenso de gradiente. Sin embargo, ¿qué mide en realidad ese valor de pérdida? Cuando un modelo de lenguaje obtiene 1.2 nats por carácter, ¿hasta dónde podría bajar? ¿Y qué comparamos cuando sustituimos la entropía cruzada por la penalización KL de un autocodificador variacional o por el crítico de una red generativa antagónica?

<!--en:666cb776-->
Claude Shannon respondió a estas preguntas en 1948 al plantearse con qué eficiencia puede atravesar un mensaje una línea con ruido. Su medida de imprevisibilidad, la *entropía*, fija el límite inferior infranqueable por debajo del cual no puede caer la entropía cruzada de ningún modelo (:numref:`subsec_info_theory_basics`). De ello se derivan tres consecuencias que recorren todo el aprendizaje profundo. En primer lugar, la entropía cruzada supera a la entropía de los datos en la *divergencia KL* de los datos al modelo, la cual solo se anula cuando ambas distribuciones coinciden. En segundo lugar, la pérdida total de un modelo expresada en bits equivale literalmente al tamaño de un archivo comprimido salvo un costo adicional de dos bits, lo que otorga a la perplejidad de los modelos de lenguaje (:numref:`subsec_perplexity`) un significado operativo directo. En tercer lugar, los críticos aprendidos solo proporcionan cotas inferiores de las divergencias y de la información compartida: en el aprendizaje contrastivo, identificar una pareja correcta entre $N$ candidatos certifica como máximo $\log N$ nats, y los críticos antagónicos débiles (:numref:`sec_gan_objectives`) pueden hacer que distribuciones lejanas parezcan cercanas.

<!--en:75196a36-->
El capítulo se divide en tres partes. La primera desarrolla la entropía y la entropía cruzada (:numref:`sec_mdl-information_theory`) y vincula directamente la pérdida logarítmica con la compresión sin pérdida y la perplejidad (:numref:`sec_mdl-coding-compression`). La segunda aborda un fallo fundamental de las divergencias basadas en la razón de densidades (:numref:`sec_mdl-divergences-distances`): cuando las muestras del modelo no se solapan con los datos, la KL diverge y las $f$-divergencias acotadas se saturan con gradiente nulo. Comparar esperanzas de funciones de prueba suaves o costos de transporte óptimo (:numref:`sec_mdl-test-functions-transport`) restablece gradientes informativos, mientras que igualar las pendientes de la log-densidad (:numref:`sec_mdl-scores`) permite comparar modelos no normalizados sin funciones de partición intratables. La tercera parte estudia pares de variables aleatorias mediante la información mutua, el procesamiento de datos, la desigualdad de Fano y el cuello de botella de información (:numref:`sec_mdl-mutual-information`), y culmina con la estimación a partir de muestras e InfoNCE (:numref:`sec_mdl-mi-estimation`); estas dos últimas secciones son autocontenidas después de la :numref:`sec_mdl-information_theory` si desea reservar el transporte y los scores hasta el :numref:`chap_gans` y el :numref:`chap_diffusion`.

<!--en:6168ab04-->
Suponemos familiaridad con la desigualdad de Jensen (:numref:`chap_mdl-optimization`), las distribuciones condicionales y la máxima verosimilitud (:numref:`chap_mdl-probability-statistics`). En la :numref:`sec_mdl-information-theory-further-reading` se presentan brevemente los códigos correctores de errores, la complejidad de Kolmogorov y la geometría de la información.

<!--en:bb63df72-->
Teoría de la información y divergencias<br>**entropía · entropía cruzada · codificación de fuente · f-divergencias · transporte óptimo · scores · información mutua**

<!--en:a1b635eb-->
::: {.slide title="¿Por qué entrenar modelos con entropía cruzada?"}

<!--en:d19f72f6-->
[Preguntas centrales del capítulo §{num:chap_mdl-information-theory}]{.kicker}

<!--en:4220ee9e-->
- **¿Qué mide un valor de pérdida?** Toda pérdida de entropía cruzada se descompone en un mínimo irreducible de los datos más una brecha de divergencia no negativa: $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **¿Por qué la pérdida logarítmica es literalmente un tamaño de archivo?** La codificación aritmética comprime $n$ símbolos bajo $q(x_i \mid x_{<i})$ en $n\,\textrm{CE}_2(P, Q) + 2$ bits.

<!--en:0ba6ec15-->
- **¿Qué hacer cuando la KL se dispara?** El transporte óptimo ($W_1$), la MMD con núcleo y el score matching comparan distribuciones solo a partir de muestras o pendientes.

<!--en:7eb76565-->
::: {.slide title="Tres teoremas fundamentales para la práctica"}

<!--en:787799c2-->
[Pilares matemáticos fundamentales]{.kicker}

<!--en:5e149f89-->
- **Desigualdad de Gibbs (§{sec_mdl-information_theory}):** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$), de modo que ningún clasificador puede bajar de la entropía condicional de las etiquetas $H(Y \mid X)$.

<!--en:5c3a99c4-->
- **Codificación de fuente (§{sec_mdl-coding-compression}):** La desigualdad de Kraft ($\sum_i 2^{-\ell_i} \le 1$) y la codificación aritmética convierten cualquier LLM causal en un compresor sin pérdida.

<!--en:efa94483-->
- **Críticos variacionales (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}):** $f$-GAN e InfoNCE acotan inferiormente las divergencias y la información mutua a partir de muestras; la cota de InfoNCE queda limitada a $\log N$ nats para un tamaño de lote $N$.

<!--en:6045bd7e-->
::: {.slide title="Recorrido del capítulo §{num:chap_mdl-information-theory}: siete secciones conectadas"}

<!--en:00be04d1-->
[Arquitectura del capítulo]{.kicker}

<!--en:466fc526-->
- **Ruta 1: pérdida logarítmica, codificación y perplejidad (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Sorpresa, entropía de Shannon, mínimo de Gibbs, suavizado de etiquetas, destilación, desigualdad de Kraft, codificación aritmética, MDL, AEP y perplejidad.

<!--en:c2ba23fe-->
- **Ruta 2: divergencias, transporte y scores (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** $f$-divergencias, desigualdad de Pinsker, $f$-GAN, IPM, MMD con núcleo, distancia de Wasserstein $W_1$, transporte óptimo de Sinkhorn, identidad de Stein, score matching y KSD.

<!--en:69a456db-->
- **Ruta 3: dependencia y cotas contrastivas (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** Información mutua, DPI, desigualdad de Fano, cuello de botella de información, vecinos KSG, cota de McAllester-Stratos e InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="Elección de la comparación de distribuciones según el acceso"}

<!--en:34675d55-->
[Guía práctica de decisión]{.kicker}

<!--en:03a980b7-->
- **Densidad normalizada $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$:** Minimizar la **KL directa** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ mediante máxima verosimilitud (cobertura de modos).

<!--en:98fc89e4-->
- **Distribución objetivo no normalizada $\tilde{p}(\mathbf{z}, \mathbf{x})$ con $q_{\boldsymbol{\theta}}$ tratable:** Minimizar la **KL inversa** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ mediante inferencia variacional / la ELBO (búsqueda de modos).

<!--en:c8340f17-->
- **Generador implícito de muestras o EBM:** Usar **MMD con núcleo** / **Wasserstein $W_1$** para generadores que solo producen muestras, o **divergencia de Fisher** / **KSD** cuando solo el score $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ es tratable.

<!--en:0abd062d-->
::: {.slide title="Benchmarks recurrentes y rutas de estudio"}

<!--en:2aa2f8db-->
[Cómo recorrer este capítulo]{.kicker}

<!--en:8e50e6b0-->
Cada cota teórica de este capítulo se pone a prueba en benchmarks concretos y reproducibles:

<!--en:7076359f-->
- **Benchmarks discretos:** La fuente diádica $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, el par asimétrico $P = (0.6, 0.3, 0.1)$ frente a $Q = (0.2, 0.5, 0.3)$, el bit invertido ($\delta = 0.1$) y la compresión por caracteres de *The Time Machine*.

<!--en:3fb67706-->
- **Benchmarks continuos:** Gaussianas desplazadas y con varianza escalada $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(d, \sigma^2)$, mezclas gaussianas bimodales (partición $70/30$) y el par gaussiano bivariante correlacionado con $\rho = 0.9$ y $\rho = 0.99$.

<!--en:832e47e3-->
- **Tres rutas modulares:**
  1. **Pérdida logarítmica y modelos de lenguaje (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** Leer de principio a fin para el aprendizaje supervisado y la perplejidad.
  2. **Comparaciones para el modelado generativo (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** Base esencial para las GAN, el flow matching y los modelos de difusión.
  3. **Dependencia y aprendizaje contrastivo (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** Autocontenida tras §{sec_mdl-information_theory}; leer directamente para los VAE, SimCLR y CLIP.
