<!--en:42325983-->
# Probabilidad y aprendizaje estadístico

<!--en:cb182177-->
A lo largo del texto principal entrenamos modelos de regresión con error
cuadrático y clasificadores con entropía cruzada (:numref:`sec_linear_regression`,
:numref:`sec_softmax`), presentamos exactitudes en conjuntos de prueba finitos y
elegimos modelos al comparar puntuaciones de validación
(:numref:`sec_generalization_basics`). Cada uno de esos pasos extrae una
inferencia a partir de una muestra finita. Consideremos una moneda que sale cara
$9$ veces en $13$ lanzamientos: su sesgo empírico es $9/13 \approx 0.69$, pero
una moneda equilibrada produce al menos nueve caras más de una vez de cada ocho.
La exactitud de prueba es esa misma moneda lanzada una vez por cada ejemplo de
prueba, y este capítulo desarrolla las matemáticas que explican cuándo las
muestras finitas respaldan conclusiones fiables y cuándo nos inducen a error.

<!--en:529dfcd4-->
Comprender la incertidumbre muestral se apoya en cuatro ideas distintas: una
*distribución* que describe cómo varían los resultados; un *estimador* que
asigna un número a una muestra, cuya dispersión entre muestras hipotéticas
difiere de una *distribución a posteriori* condicionada a la única muestra que
tenemos delante; y una *cota de generalización* que certifica cuándo un error
bajo en una muestra finita garantiza un error bajo en datos nuevos.

<!--en:1003eeff-->
Abordamos estas cuatro ideas en orden. En primer lugar, establecemos las
densidades continuas (:numref:`sec_mdl-random_variables`), las distribuciones
conjuntas y las transformaciones jacobianas
(:numref:`sec_mdl-joint-distributions`), las distribuciones estándar con nombre
propio (:numref:`sec_mdl-distributions`) y su unificación en la familia
exponencial (:numref:`sec_mdl-exponential-family`). Esta unificación explica por
qué la regresión lineal, la logística y la regresión softmax comparten el
gradiente «predicción menos observación». A continuación, la
:numref:`sec_mdl-statistics` desarrolla las barras de error, las pruebas de
hipótesis, los intervalos de confianza y el bootstrap, mientras que la
:numref:`sec_mdl-maximum_likelihood` deduce las pérdidas de entrenamiento a
partir de la máxima verosimilitud y vincula la varianza de los parámetros con la
curvatura de Fisher. Las variables ocultas motivan la cota inferior de la
evidencia y la esperanza-maximización (:numref:`sec_mdl-latent-em-elbo`),
seguidas de las aproximaciones de Laplace, de Monte Carlo, de Monte Carlo por
cadenas de Markov y variacionales cuando las distribuciones a posteriori carecen
de forma cerrada (:numref:`sec_mdl-bayesian-computation`). Por último, la
:numref:`sec_mdl-concentration-generalization` demuestra cotas de cola para
muestras finitas y la concentración en capas esféricas en alta dimensión, la
:numref:`sec_mdl-generalization-bounds` las extiende a la convergencia uniforme
tras la selección de modelos (:numref:`chap_classification_generalization`) y
la :numref:`sec_mdl-naive_bayes` aplica las distribuciones, el suavizado y la
calibración a la clasificación de imágenes.

<!--en:97b2c763-->
Quienes ya conozcan la :numref:`sec_prob` pueden leer por encima el álgebra
inicial de momentos, y la :numref:`sec_mdl-bayesian-computation` y la
:numref:`sec_mdl-naive_bayes` se pueden omitir en una primera lectura sin romper
dependencias posteriores. La teoría completa de la entropía y las divergencias
continúa en el :numref:`chap_mdl-information-theory`, mientras que la teoría de
la medida, las series temporales y las extensiones no paramétricas se repasan en
la :numref:`sec_mdl-probability-statistics-further-reading`.

<!--en:cc62f985-->
Probabilidad y aprendizaje estadístico: fundamentos de la inferencia bajo incertidumbre<br>**densidades y jacobianos · familias exponenciales · estimación y pruebas · MLE y ELBO · computación bayesiana · concentración y generalización**

<!--en:08c18ba1-->
::: {.slide title="Por qué el aprendizaje profundo necesita fundamentos estadísticos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:8d7c7f89-->
- **La moneda recurrente ($9$ caras en $13$ lanzamientos):** $\hat{\theta} = 9/13 \approx 0.692$, pero una moneda equilibrada ($\theta = 0.5$) produce $\ge 9$ caras el $13.3\%$ de las veces, al igual que la exactitud de prueba en un conjunto reservado finito.

<!--en:94bc2259-->
- **Razonamiento directo frente a inverso:** La *probabilidad* (§{sec_mdl-random_variables}-§{num:sec_mdl-exponential-family}) lleva un modelo conocido a frecuencias de resultados; la *estadística* (§{sec_mdl-statistics}-§{num:sec_mdl-bayesian-computation}) lleva los datos finitos de vuelta a estimaciones, barras de error y distribuciones a posteriori.

<!--en:f4b9d48f-->
- **Garantías tras la selección (§{sec_mdl-concentration-generalization}-§{num:sec_mdl-generalization-bounds}):** Elegir el mejor modelo entre varias ejecuciones de validación equivale a una prueba múltiple encubierta y exige cotas de convergencia uniforme.

<!--en:2246f51c-->
::: {.slide title="Cuatro pilares del aprendizaje probabilístico"}

<!--en:00be04d1-->
[Arquitectura del capítulo]{.kicker}

<!--en:499c9244-->
- **1. Distribuciones y forma unificada (§{sec_mdl-random_variables}-§{num:sec_mdl-exponential-family}):** Densidades, jacobianos, distribuciones con nombre propio y la familia exponencial $h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})}$.

<!--en:ab9f460e-->
- **2. Estimación, pruebas y verosimilitud (§{sec_mdl-statistics}-§{num:sec_mdl-maximum_likelihood}):** Compromiso entre sesgo y varianza, valores $p$, intervalos de confianza, MLE como proyección KL e información de Fisher.

<!--en:f71e27f4-->
- **3. Modelos latentes y distribuciones a posteriori (§{sec_mdl-latent-em-elbo}-§{num:sec_mdl-bayesian-computation}):** Verosimilitud marginal $\log p(\mathbf{x})$, desigualdad de Jensen, ELBO, EM, aproximación de Laplace, VI y MCMC.

<!--en:374da574-->
- **4. Concentración y generalización (§{sec_mdl-concentration-generalization}-§{num:sec_mdl-naive_bayes}):** Cotas de Chernoff y Hoeffding, geometría de capas esféricas en dimensión $d$ alta, complejidad de Rademacher y Bayes ingenuo.

<!--en:4311b0a9-->
::: {.slide title="Hoja de ruta: de las distribuciones a la distribución a posteriori (§{sec_mdl-random_variables}-§{num:sec_mdl-bayesian-computation})"}

<!--en:d623abd2-->
[Guía de secciones (parte I)]{.kicker}

<!--en:e65eaf49-->
- **§{sec_mdl-random_variables}-§{num:sec_mdl-joint-distributions} (Cálculo continuo):** $F'(x) = p(x)$, muestreo por transformada inversa $X = F^{-1}(U)$, ley de Eve y estiramiento de volumen jacobiano $|\det J_g|^{-1}$.

<!--en:3b5ddc86-->
- **§{sec_mdl-distributions}-§{num:sec_mdl-exponential-family} (Catálogo y familia exponencial):** Límites de binomial a Poisson y del CLT, condicionamiento gaussiano de Schur, derivadas de cumulantes $\nabla A = \mathbb{E}[T]$ y actualizaciones conjugadas.

<!--en:baaec0ef-->
- **§{sec_mdl-statistics}-§{num:sec_mdl-bayesian-computation} (Inferencia y variables latentes):** $\mathrm{MSE} = \mathrm{Bias}^2 + \mathrm{Var}$, pruebas pareadas, bootstrap, curvatura de Fisher $nI(\theta)$, EM mediante la ELBO y distribuciones a posteriori con MCMC/VI.

<!--en:a3fcca6b-->
::: {.slide title="Hoja de ruta: garantías y síntesis (§{sec_mdl-concentration-generalization}-§{num:sec_mdl-naive_bayes})"}

<!--en:1bfcc6b1-->
[Guía de secciones (parte II)]{.kicker}

<!--en:f75f0a61-->
- **§{sec_mdl-concentration-generalization} Desigualdades de concentración:** Mejora la cota de Chebyshev $1/(n\varepsilon^2)$ a un decaimiento exponencial $\exp(-2n\varepsilon^2)$ mediante Chernoff/Hoeffding y demuestra por qué las gaussianas en dimensión $d$ alta se concentran en una capa esférica delgada de radio $\sqrt{d}$.

<!--en:0a4c09c1-->
- **§{sec_mdl-generalization-bounds} Cotas de generalización:** Acota el error de generalización en el peor caso $\sup_{h \in \mathcal{H}} |R(h) - \hat{R}_n(h)|$ durante la búsqueda de modelos mediante cotas de la unión, complejidad de Rademacher y sobreajuste benigno.

<!--en:72e02ec4-->
- **§{sec_mdl-naive_bayes} Clasificador Bayes ingenuo:** Combina verosimilitudes categóricas y de Bernoulli con el suavizado de Laplace (sumar uno) en un clasificador de imágenes generativo de extremo a extremo.

<!--en:c8eafc5f-->
::: {.slide title="Cómo recorrer el capítulo §{num:chap_mdl-probability-statistics}"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:988773de-->
- **Eje teórico central:** Leer **§{sec_mdl-random_variables}-§{num:sec_mdl-maximum_likelihood}** en secuencia para ver cómo las densidades continuas y la familia exponencial unifican cada función de pérdida supervisada y cada barra de error estadística del texto principal.

<!--en:6ec8a3b2-->
- **Opción rápida:** Si ya se domina §{sec_prob} (probabilidad discreta preliminar), leer por encima el álgebra básica de momentos en §{sec_mdl-random_variables}-§{num:sec_mdl-joint-distributions} y centrarse en el muestreo por transformada inversa, la ley de Eve, los determinantes jacobianos y el condicionamiento gaussiano.

<!--en:9024af89-->
- **Temas avanzados modulares:** **§{sec_mdl-bayesian-computation} (Computación bayesiana)** y **§{sec_mdl-naive_bayes} (Bayes ingenuo)** son autocontenidos y se pueden omitir en una primera lectura sin romper dependencias posteriores.

<!--en:d64cd66b-->
- **Conexiones con otros capítulos matemáticos:** Los espectros del álgebra lineal y el carácter definido positivo provienen del **capítulo §{num:chap_mdl-linear-algebra}**, los jacobianos multivariables y la convexidad de los **capítulos §{num:chap_mdl-calculus}-§{num:chap_mdl-optimization}**, y la teoría completa de la entropía y la divergencia KL continúa en el **capítulo §{num:chap_mdl-information-theory}**.

<!--en:c9e005f9-->
**A continuación (§{sec_mdl-random_variables} Variables aleatorias):** Por qué los resultados continuos tienen probabilidad puntual nula, cómo se relacionan las densidades y las CDF mediante $F'(x) = p(x)$ y por qué las colas pesadas hacen fallar los promedios muestrales.
