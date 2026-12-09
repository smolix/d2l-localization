<!--en:9cff79a7-->
# Cálculo y diferenciación automática

<!--en:dd6404e4-->
A lo largo de este libro, el entrenamiento de una red neuronal sigue siempre el
mismo ritmo: evaluar una pérdida, pedir al framework su gradiente y desplazar
cada peso un pequeño paso cuesta abajo. Hemos confiado en ese bucle sin
detenernos a plantear dos preguntas naturales sobre cómo funciona. En primer
lugar, supongamos que una ejecución de entrenamiento diverge de repente tras
duplicar la tasa de aprendizaje. El gradiente en sí sigue siendo correcto, pero
el paso nos ha llevado más allá del pequeño entorno donde una pendiente local
predice la pérdida de forma fiable. ¿Hasta dónde se puede confiar en esa
aproximación lineal? En segundo lugar, observemos lo sorprendentemente barato
que resulta el gradiente. Estimar cada pendiente perturbando cien millones de
pesos uno por uno exigiría cien millones de pasadas hacia adelante; sin embargo,
una sola llamada hacia atrás las devuelve todas con un costo aproximado de
unas pocas pasadas hacia adelante. ¿Cómo es posible?

<!--en:5fec5b3b-->
Ambas preguntas pertenecen al cálculo, una disciplina nacida en el siglo XVII
cuando Newton y Leibniz se preguntaron cómo medir el cambio continuo y cómo
sumar infinitas piezas diminutas. Sus dos herramientas, la derivada y la
integral, resultan ser inversas entre sí. En el aprendizaje profundo, la
derivada proporciona el mejor modelo lineal de la superficie de la función de
pérdida cerca de los pesos actuales y, aparte del propio valor de la pérdida, es
la única información que ve un optimizador. La integral entra en escena en
cuanto los datos o los pesos son aleatorios: una probabilidad o una pérdida
esperada es un área bajo una curva, y métodos como los gradientes de política
(:numref:`sec_policygradient`) deben derivar esa integral respecto a la propia
distribución de la que muestrean.

<!--en:5fa04170-->
En una parte anterior del libro enunciamos las reglas básicas de derivación
(:numref:`sec_calculus`) y tratamos la diferenciación automática como una
herramienta lista para usar (:numref:`sec_autograd`). Los capítulos principales
no requieren nada más, por lo que este capítulo del apéndice es una lectura
opcional para quienes deseen comprender por qué funciona esta maquinaria y de
dónde provienen sus garantías. Tres resultados concentran la mayor parte del
trabajo: el lema de descenso, que convierte una cota sobre la curvatura en la
regla de tamaño de paso seguro citada en la :numref:`sec_gd`; la regla de la
cadena escrita como producto de matrices jacobianas, que resulta mucho más
barata cuando se multiplica desde la pérdida hacia atrás para dar lugar a la
retropropagación (:numref:`sec_backprop`); y los dos estimadores complementarios
del gradiente de una esperanza, que intercambian generalidad por varianza.

<!--en:5d924947-->
El capítulo se organiza en tres partes. Primero construimos aproximaciones
lineales y cuadráticas de una función, en una variable
(:numref:`sec_mdl-single_variable_calculus`) y luego en varias
(:numref:`sec_mdl-multivariable_calculus`), para poder acotar los tamaños de
paso seguros y distinguir un mínimo de un punto de silla. A continuación,
seguimos la regla de la cadena desde una suma sobre caminos en un grafo
computacional (:numref:`sec_mdl-chain-rule-graphs`) hasta los productos de las
matrices jacobianas de cada capa (:numref:`sec_mdl-matrix-calculus`) y, por
último, hasta los algoritmos que las multiplican de forma automática
(:numref:`sec_mdl-matrix-calculus-autodiff`). La última parte introduce la
integración (:numref:`sec_mdl-integral_calculus`) y combina el muestreo con la
derivación para estimar gradientes de esperanzas
(:numref:`sec_mdl-expectation-gradients`).

<!--en:7d2d7fbb-->
Si ya domina el cálculo introductorio, puede ojear las páginas de repaso que
abren varias secciones. Omitimos el cálculo vectorial más allá del gradiente
(como la divergencia y el teorema de Stokes), así como la teoría de la medida;
para las ecuaciones diferenciales, véase el :numref:`chap_mdl-dynamics`.

<!--en:fe9487c3-->
Cálculo y diferenciación automática: de los modelos locales a la retropropagación<br>**aproximaciones de Taylor · lema de descenso · gradientes y hessianas · grafos computacionales · cálculo matricial · diferenciación automática · gradientes de esperanzas**

<!--en:e98fefaa-->
::: {.slide title="Dos preguntas clave detrás de cada paso de entrenamiento"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:138c191a-->
- **1. ¿Hasta dónde confiar en una pendiente local?** El gradiente $\nabla\ell(\mathbf{w})$ es un modelo lineal de primer orden; la rapidez con la que la curvatura desvía la pérdida determina qué tasas de aprendizaje $\eta$ son seguras.

<!--en:5a2f8c69-->
- **2. ¿Por qué es tan barato el gradiente de $10^8$ pesos?** Perturbar $10^8$ pesos uno por uno llevaría ~12 días, mientras que una sola pasada hacia atrás devuelve las $10^8$ derivadas parciales exactas en ~30 ms.

<!--en:8b9709e9-->
::: {.slide title="Tres pilares del cálculo para el aprendizaje profundo"}

<!--en:445a79e0-->
[Principios unificadores]{.kicker}

<!--en:0896dab4-->
- **Pilar 1: el lema de descenso (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** El resto de Lagrange de Taylor convierte una cota de curvatura $|f''| \le L$ en tamaños de paso seguros $0 < \eta < 2/L$ ($\eta^\star = 1/L$).

<!--en:809fe1e1-->
- **Pilar 2: productos de matrices jacobianas en modo inverso (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** Asociar $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$ desde la salida hacia atrás calcula todos los gradientes en $O(1)$ barridos.

<!--en:3893726c-->
- **Pilar 3: derivación de esperanzas (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Función score (REINFORCE) frente a reparametrización: compromiso entre generalidad y varianza de Monte Carlo.

<!--en:45784cea-->
::: {.slide title="Recorrido del capítulo §{num:chap_mdl-calculus}: de los cortes 1D al muestreo"}

<!--en:b514d0e1-->
[Evolución de las arquitecturas]{.kicker}

<!--en:e8b513fb-->
- **Parte I: modelos locales (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}):** Polinomios de Taylor, restos de Lagrange, lema de descenso, gradientes $\nabla f \perp$ conjuntos de nivel y hessianas simétricas $\mathbf{H}_f$.

<!--en:acfcff02-->
- **Parte II: regla de la cadena y diferenciación automática (§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}):** Sumas sobre caminos en DAG, método diferencial $df = \langle \nabla f, d\mathbf{X}\rangle$, números duales, cinta de Wengert, guardado selectivo de activaciones en $2\sqrt{T}$, HVP y diferenciación implícita.

<!--en:dafbee57-->
- **Parte III: integrales y esperanzas (§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}):** Sumas de Riemann, teorema fundamental del cálculo, teorema de Fubini, $|\det\mathbf{J}_{\boldsymbol{\phi}}|$ en flujos, regla de Leibniz, REINFORCE y gradientes por reparametrización.

<!--en:742191d0-->
::: {.slide title="Benchmarks de referencia en cada sección"}

<!--en:a077b1cf-->
[Hilo conductor concreto]{.kicker}

<!--en:7f1efce0-->
- **Modelos locales y matriciales (§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}):** Pérdida logística $\ell(w) = \log(1+e^{-w})$ ($L = 1/4$), log-sum-exp en $(0, \log 2)$ ($\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$), DAG entero de 4 entradas ($\bar{w} = 73{,}472$) y MLP ReLU 2-2-1.

<!--en:d70237ab-->
- **Diferenciación automática y cálculo estocástico (§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}):** Motores `Dual`/`Var` desde cero ($802$ frente a $80{,}200$ operaciones), integral gaussiana en polares $\sqrt{2\pi}$ y varianza de $\mathbb{E}[X^2]$ ($\sigma = 2.0$ frente a $7.18$).

<!--en:c74ef8f3-->
::: {.slide title="Cómo recorrer el capítulo §{num:chap_mdl-calculus}"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:8c69f975-->
- **Si ya se domina el cálculo introductorio:** Ojear la tabla de derivadas en §{sec_mdl-single_variable_calculus} y el repaso de sumas de Riemann y primitivas en §{sec_mdl-integral_calculus}, y pasar directamente al **teorema del valor medio, el resto de Lagrange y el lema de descenso** (§{sec_mdl-single_variable_calculus}) y al **cambio de variables en $\mathbb{R}^n$** (§{sec_mdl-integral_calculus}).

<!--en:deb5217b-->
- **Esencial para la teoría y las deducciones del aprendizaje profundo:** Dominar el **método diferencial** $df = \langle \nabla f, d\mathbf{X}\rangle$ y la regla de desplazamiento de la traza en §{sec_mdl-matrix-calculus}: sustituye las tablas de cien derivadas matriciales y evita errores silenciosos con la transpuesta en matrices cuadradas.

<!--en:8f5ffabd-->
- **Esencial para sistemas y aprendizaje automático moderno:** Estudiar **§{sec_mdl-matrix-calculus-autodiff} (Diferenciación automática)** para ver por qué el modo inverso cuesta ~3 pasadas hacia adelante, cómo el guardado selectivo de activaciones reduce la memoria de $O(T)$ a $2\sqrt{T}$ y cómo el modo directo sobre inverso calcula $\mathbf{H}\mathbf{v}$ sin una hessiana de 4 TB, y **§{sec_mdl-expectation-gradients}** para la varianza del gradiente de Monte Carlo.

<!--en:e680ad79-->
**A continuación (§{sec_mdl-single_variable_calculus} Cálculo en una variable):** Cómo las primeras y segundas derivadas construyen modelos locales lineales y cuadráticos, acotan el error de aproximación y garantizan tamaños de paso seguros para el descenso de gradiente.
