<!--en:7902ddfd-->
# Lecturas adicionales

<!--en:02430e52-->
Esta sección va más allá del contenido del capítulo y no todos sus temas son igual de urgentes. Cinco de ellos inciden directamente en el entrenamiento de redes neuronales, por lo que los colocamos primero bajo sus respectivos apartados: el borde de estabilidad, el promediado de iterados, la interpolación, la matriz de Fisher y los métodos de punto de silla. Los demás temas proceden de la optimización clásica y del análisis numérico, seguidos de libros de texto generales, cursos y artículos de revisión; la :numref:`sec_optimization-further-reading` repasa el aspecto práctico del entrenamiento. Ninguna otra parte del libro depende de esta sección, así que puede consultarla de forma selectiva.

<!--en:7edc1d9b-->
## Métodos de gradiente

<!--en:192ccab0-->
### Autoestabilización en el borde de estabilidad

<!--en:15ea91fa-->
Al entrenar una red neuronal con descenso de gradiente con lote completo ocurre algo sorprendente: la agudeza (en inglés, sharpness) de la pérdida, es decir, el mayor valor propio de su hessiana, sube hasta el límite de estabilidad $2/\eta$ y luego se mantiene oscilando justo en torno a él en lugar de divergir :cite:`Cohen.Kaur.Li.ea.2021`. El modelo cuadrático de la :numref:`subsec_mdl-edge-of-stability` explica la primera mitad de este comportamiento y muestra por qué el modo propio principal crece en cuanto la agudeza supera $2/\eta$; sin embargo, un modelo puramente cuadrático predice una divergencia ilimitada y no explica qué hace que la agudeza vuelva a bajar. :citet:`Damian.Nichani.Lee.2023` resuelven el enigma al conservar un solo término más en el desarrollo de Taylor: el término cúbico en la dirección del vector propio principal. Una vez que se acumulan oscilaciones en esa dirección, este acoplamiento cúbico empuja el iterado en sentido contrario al gradiente de la propia agudeza. Esto vuelve a situar la agudeza por debajo de $2/\eta$ y permite que la oscilación se amortigüe hasta que el ciclo se repite. Sin el término cúbico, la oscilación crecería sin control.

<!--en:949ee687-->
### Polinomios óptimos y gradiente conjugado

<!--en:17086891-->
Consideremos la minimización de una función cuadrática $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ cuyos valores propios están en $[\mu, L]$ y cuyo minimizador es $\mathbf{0}$. Todo método de primer orden cuyo $k$-ésimo paso permanezca dentro del espacio generado por los gradientes vistos hasta entonces produce un iterado de la forma $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$, donde $p_k$ es un polinomio de grado a lo sumo $k$ tal que $p_k(0) = 1$. Visto así, diseñar un método de gradiente rápido para funciones cuadráticas equivale a elegir un polinomio lo más pequeño posible en todo el intervalo $[\mu, L]$. El polinomio que alcanza el menor máximo en todo ese intervalo es un polinomio de Chebyshev escalado, cuyo valor máximo es $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$, con exactamente el mismo factor de contracción $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ que apareció para el método de bola pesada (:numref:`subsec_mdl-momentum-acceleration`). Cuando la dimensión $d$ es grande en comparación con $k$, los valores propios pueden distribuirse por todo el intervalo, por lo que ningún método de esta familia puede superar esa tasa en el peor caso. El método de gradiente conjugado logra resultados aún mejores en la práctica: en cada paso encuentra automáticamente el polinomio que minimiza $f$ para la matriz *concreta* $\mathbf{A}$ y el punto inicial $\mathbf{x}_0$, sin necesidad de conocer nunca $\mu$ ni $L$, y en aritmética exacta termina en como máximo $d$ pasos. :citet:`Nocedal.Wright.2006` (cap. 5) deducen tanto el método estándar como su variante precondicionada.

<!--en:35b51398-->
### Tasas certificadas mediante programas semidefinidos

<!--en:085b6ec1-->
Demostrar a mano tasas de convergencia ajustadas resulta notoriamente delicado. La demostración manual de la :numref:`subsec_mdl-convergence-rates` produjo un factor de contracción por paso de $1 - \mu/L$, mientras que en esa sección se citó el factor exacto $(1 - \mu/L)^2$, que reduce a la mitad el número de pasos necesarios. Esa cota más ajustada proviene de una técnica llamada *estimación de rendimiento* (en inglés, performance estimation). En lugar de buscar a mano un truco algebraico ingenioso, :citet:`Drori.Teboulle.2014` formulan el rendimiento en el peor caso de un algoritmo sobre todas las funciones convexas $L$-suaves como un problema de optimización sobre la matriz de Gram (la tabla de todos los productos internos por pares) de sus iterados y gradientes. Acotar ese problema conduce a un pequeño programa semidefinido cuya solución dual produce literalmente una demostración verificable por un ser humano. :citet:`Taylor.Hendrickx.Glineur.2018` obtienen el factor al cuadrado exactamente de esta manera. Desde una perspectiva de teoría de control, :citet:`Lessard.Recht.Packard.2016` consideran el gradiente como una no linealidad desconocida dentro de un sistema dinámico lineal restringido únicamente por $\mu$ y $L$, y certifican tasas de convergencia mediante un programa semidefinido cuyo tamaño permanece fijo con independencia del número de pasos. Resulta notable que esta misma maquinaria también permita descubrir contraejemplos: así fue como encontraron la función en la que el método de bola pesada no converge (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:eaaf3ff2-->
## Métodos estocásticos y adaptativos

<!--en:3b625f59-->
### Promediado con paso constante

<!--en:34a54772-->
Como vimos en la :numref:`subsec_mdl-stochastic-gradients`, el SGD con paso constante se estabiliza en un error mínimo debido al ruido proporcional al tamaño de paso $\eta$. Reducir $\eta$ con el tiempo elimina ese error mínimo, pero también ralentiza el avance en las últimas etapas y hace que la programación del tamaño de paso sea sensible al ajuste. Promediar los iterados ofrece una salida más limpia: los iterados individuales siguen rebotando alrededor del mínimo, mientras que su promedio acumulado cancela el ruido de media cero. :citet:`Polyak.Juditsky.1992` demuestran que promediar los iterados obtenidos con tamaños de paso que decrecen más lentamente que $1/k$ alcanza la covarianza asintóticamente óptima. En mínimos cuadrados, :citet:`Bach.Moulines.2013` van un paso más allá y demuestran que basta con un tamaño de paso *constante*: el iterado promediado alcanza un error de orden $1/n$ tras $n$ ejemplos, incluso sin convexidad fuerte.

<!--en:d7549745-->
### Interpolación

<!--en:1535d3a4-->
La optimización estocástica clásica supone que los distintos ejemplos de entrenamiento tiran de los parámetros en direcciones opuestas en el óptimo, lo que genera un inevitable error mínimo debido al ruido. Las redes neuronales sobreparametrizadas modernas suelen operar en un régimen muy distinto: cuando un modelo ajusta con exactitud todos los ejemplos de entrenamiento, el gradiente de cada ejemplo se anula en el minimizador. Ese error mínimo desaparece entonces y, en una pérdida fuertemente convexa, el SGD con paso constante converge linealmente sin necesidad de reducción de varianza (:numref:`sec_mdl-variance-reduction`). :citet:`Ma.Bassily.Belkin.2018` analizan este régimen de interpolación para mínimos cuadrados e identifican el tamaño crítico del lote a partir del cual los minilotes más grandes dejan de acelerar el entrenamiento; curiosamente, ese umbral viene determinado por la razón entre la curvatura por ejemplo y la curvatura del lote completo, y no por el ruido del gradiente. Bajo una *condición de crecimiento fuerte* (en inglés, strong growth condition) relacionada, en la que la varianza del gradiente disminuye en proporción al cuadrado de la norma del gradiente completo, el SGD puede incluso acelerarse hasta igualar las tasas del momentum :cite:`Vaswani.Bach.Schmidt.2019`.

<!--en:dda69add-->
### La matriz de Fisher y la matriz de Gauss-Newton

<!--en:a1e581a9-->
Las aproximaciones de segundo orden como K-FAC (:numref:`subsec_mdl-preconditioning-ladder`) buscan aproximar la matriz de información de Fisher $\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$, donde la esperanza extrae etiquetas de la propia distribución predictiva del modelo :cite:`Amari.1998,Martens.Grosse.2015`. Para pérdidas estándar como la entropía cruzada con softmax y el error cuadrático, $\mathbf{F}$ coincide con la matriz de Gauss-Newton $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$, donde $\mathbf{H}_{\mathrm{out}}$ es la hessiana de la pérdida respecto a la salida de la red. De forma más general, esta identidad se cumple siempre que la salida de la red parametrice el parámetro natural de una verosimilitud de la familia exponencial (:numref:`sec_mdl-exponential-family`). Un error frecuente en la práctica consiste en sustituirla por la matriz de Fisher *empírica*, que promedia el mismo producto exterior sobre las etiquetas de verdad de referencia del conjunto de datos en lugar de muestrear del modelo. Resulta más barata de calcular y a menudo recibe el nombre de «Fisher» en las bases de código, pero en general no coincide ni con la verdadera matriz de Fisher ni con la matriz de Gauss-Newton :cite:`Martens.2020`.

<!--en:afea960d-->
### Descenso espejo

<!--en:e4c6580f-->
En la visión métrica de AdaGrad (:numref:`subsec_mdl-per-coordinate`), las longitudes de paso se miden con una norma euclidiana cuadrática. Esa geometría encaja bien en espacios sin restricciones como $\mathbb{R}^d$, donde todas las direcciones son equivalentes, pero resulta incómoda en el símplex de probabilidad, donde las coordenadas deben ser no negativas y sumar uno, y las actualizaciones multiplicativas son mucho más naturales. El descenso espejo (en inglés, mirror descent) adapta la geometría del descenso de gradiente al sustituir la distancia al cuadrado $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ en la forma proximal del paso de gradiente por una divergencia de Bregman $D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$ :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`. Al tomar la entropía negativa como $\phi$, la actualización se convierte en la regla del gradiente exponenciado $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$. Cuando los gradientes están acotados coordenada a coordenada, esta elección mejora el arrepentimiento definido en la :numref:`subsec_mdl-per-coordinate` sobre el símplex de dimensión $d$ y reduce el crecimiento desde el factor $\sqrt{d}$ del descenso de gradiente proyectado hasta un factor mucho más suave, $\sqrt{\log d}$.

<!--en:6cf784ca-->
## Restricciones y dualidad

<!--en:ee84a291-->
### Métodos de punto de silla

<!--en:4952e533-->
Los puntos de silla que vimos en la dualidad lagrangiana
(:numref:`subsec_mdl-strong-duality`) también surgen directamente como los
equilibrios de juegos de dos jugadores, incluido el entrenamiento de las GAN
(:numref:`sec_basic_gan`). Por desgracia, la estrategia ingenua de aplicar
descenso de gradiente a un jugador y ascenso de gradiente al otro de forma
simultánea se comporta mal: en el sencillo juego bilineal $xy$, traza una
espiral que se aleja del punto de silla para cualquier tamaño de paso positivo
(ejercicio :exref:`ex_mdl-lagrangian-duality-descent-ascent`). El método de
extragradiente rompe esta espiral al anticiparse: da un paso de prueba, evalúa
el gradiente en ese punto adelantado y lo aplica desde el iterado
original. En problemas convexo-cóncavos con gradientes lipschitzianos, sus
iterados promediados convergen a una tasa de $O(1/k)$ :cite:`Nemirovski.2004`.
Los métodos optimistas logran un efecto estabilizador similar a la mitad del
costo en evaluaciones del gradiente al reutilizar el gradiente del paso
anterior como aproximación barata del gradiente de prueba, una idea que
:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` aplican con éxito para estabilizar
el entrenamiento de las GAN.

<!--en:abb5d03e-->
### Clases de problemas y métodos de punto interior

<!--en:f31a59a4-->
Los problemas duales que resolvimos a mano en la
:numref:`subsec_mdl-worked-duals` son programas cuadráticos, que se sitúan
dentro de una jerarquía anidada estándar de clases de optimización convexa:
programas lineales, programas cuadráticos, programas de cono de segundo orden y
programas semidefinidos. Los métodos modernos de punto interior resuelven todas
estas clases con alta exactitud en tiempo polinomial. En lugar de tratar
directamente las desigualdades $g_i(\mathbf{x}) \le 0$, añaden una barrera
logarítmica suave $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$ a la función objetivo
y siguen los minimizadores sin restricciones a medida que $s$ crece, con lo que
trazan el *camino central* hacia la frontera. En cada punto de este camino, las
cantidades $-1/(s\,g_i(\mathbf{x}))$ forman automáticamente multiplicadores
factibles para el problema dual, lo que certifica una brecha de dualidad de
$m/s$ para $m$ restricciones. Esto ofrece una versión automatizada de los
certificados de optimalidad que construimos a mano en la
:numref:`sec_mdl-lagrangian-duality`
:cite:`Boyd.Vandenberghe.2004,Nesterov.2018`.

<!--en:26a2b22f-->
### División de operadores y ADMM

<!--en:e35817f6-->
Los pasos de gradiente proximal de la :numref:`subsec_mdl-proximal-operators`
tratan una pérdida suave más una única penalización simple no suave. En cambio,
muchos problemas estructurados tienen la forma compuesta
$\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$, donde ambos
términos son convexos y posiblemente no suaves; su dual de Fenchel es
$\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$
:cite:`Rockafellar.1970`. Para desacoplar ambos términos y poder tratarlos por
separado, introducimos una variable auxiliar $\mathbf{z} = \mathbf{A}\mathbf{x}$
y añadimos una penalización cuadrática
$\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$ al lagrangiano.
Minimizar de forma alterna sobre $\mathbf{x}$, luego sobre $\mathbf{z}$ (lo que
se reduce a un paso proximal sobre $h$) y dar finalmente un paso de ascenso dual
sobre $\mathbf{y}$ produce el método de multiplicadores de direcciones alternas
(en inglés, alternating direction method of multipliers, ADMM), que converge
para todo $\tau > 0$. :citet:`Boyd.Parikh.Chu.ea.2011` muestran cómo esta
división distribuye de forma natural grandes problemas de optimización entre
varias máquinas, y :citet:`Parikh.Boyd.2014` ofrecen un catálogo práctico de
operadores proximales en forma cerrada para regularizadores y restricciones
habituales.

<!--en:a5d96aa1-->
### El método de Frank-Wolfe

<!--en:023bffd4-->
El descenso de gradiente proyectado requiere proyectar sobre el conjunto de
restricciones en cada iteración. Esto resulta trivial para una caja o una bola
$\ell_2$, pero en una bola de norma nuclear (matrices cuyos valores singulares
suman a lo sumo una cota dada) una sola proyección cuesta una descomposición en
valores singulares (SVD) completa. El método de Frank-Wolfe
:cite:`Frank.Wolfe.1956` evita por completo la proyección al minimizar en su
lugar una aproximación lineal de la función objetivo sobre el conjunto de
restricciones: calcula
$\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$
y toma una combinación convexa
$\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$
con tamaño de paso $\gamma_k = 2/(k + 2)$. En la bola de norma nuclear, este
subproblema lineal solo necesita el par de vectores singulares principales del
gradiente, y en el símplex de probabilidad se reduce a encontrar la coordenada
más pequeña. El método converge a una tasa de $O(LD^2/k)$ sobre un conjunto de
diámetro $D$, y además la cantidad
$\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ proporciona una cota
superior de $f(\mathbf{x}_k) - f^\star$ en cada paso sin cálculo adicional
:cite:`Jaggi.2013`.

<!--en:a567f2b2-->
## Punto flotante

<!--en:ae19a077-->
### Análisis probabilístico del error de redondeo

<!--en:0c9c491c-->
Las cotas de sumación del peor caso de la
:numref:`subsec_mdl-catastrophic-cancellation` crecen linealmente como $nu$ al
sumar $n$ términos en secuencia, pero en la práctica los errores de redondeo
medidos suelen ser mucho menores. La razón es que el análisis del peor caso
supone que cada error de redondeo empuja en la misma dirección adversaria. En
cambio, :citet:`Higham.Mary.2019` modelan los errores de redondeo individuales
como variables aleatorias independientes de media cero y demuestran cotas de
orden $\sqrt{n}\,u$ que se cumplen con alta probabilidad, lo que coincide con la
cancelación propia de un paseo aleatorio que suele observarse en los
experimentos. Igual de importante es que su análisis aclara cuándo deja de
cumplirse el comportamiento optimista $\sqrt{n}\,u$: siempre que los errores de
redondeo estén fuertemente correlacionados, como en la suma de $10^7$ copias de
$0.1$ de aquella subsección, donde largos tramos de sumas se redondean todos en la
misma dirección.

<!--en:8f03209a-->
### Factores de crecimiento y refinamiento iterativo

<!--en:9bbef36c-->
En la :numref:`subsec_mdl-conditioning-revisited` señalamos que la factorización
LU con pivoteo parcial es estable hacia atrás en la práctica. En sentido
estricto, su error hacia atrás está acotado por un polinomio de bajo grado en
$n$ multiplicado por $\rho_n u$, donde el *factor de crecimiento* $\rho_n$ mide
la razón entre el mayor elemento intermedio creado durante la eliminación y el
mayor elemento de $\mathbf{A}$. En el peor caso, la célebre matriz patológica de
Wilkinson lleva $\rho_n$ hasta $2^{n-1}$. Sin embargo, para casi todas las
matrices que aparecen en cálculos reales, $\rho_n$ sigue siendo modesto; y si se
necesita una garantía sólida, la factorización QR elimina por completo el
crecimiento exponencial por aproximadamente el doble del costo aritmético
:cite:`Higham.2002,Trefethen.Bau.1997`. Para recuperar una alta exactitud sin
pagar el costo de la precisión doble en todo el cálculo, el refinamiento
iterativo en precisión mixta factoriza $\mathbf{A}$ de forma económica en fp32,
evalúa el residuo en fp64 y calcula una corrección con los factores de baja
precisión; el último ejercicio de la
:numref:`sec_mdl-numerical-stability-conditioning` determina cuán mal
condicionada puede estar $\mathbf{A}$ antes de que este bucle básico se
estanque. Emplear en su lugar los factores de baja precisión como
precondicionador dentro de GMRES, un método iterativo para sistemas lineales
generales, extiende el refinamiento en precisión mixta a matrices con un
condicionamiento mucho peor :cite:`Carson.Higham.2018`.

<!--en:06ac78b6-->
## Recursos generales de optimización

<!--en:f3e47eb0-->
**Libros**

<!--en:416818bc-->
- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/): conjuntos convexos y funciones convexas, dualidad y métodos de punto interior, con un [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf) gratuito; referencia de la :numref:`sec_mdl-convexity`, la :numref:`sec_mdl-constrained-optimization-duality` y la :numref:`sec_mdl-lagrangian-duality`.

<!--en:3bf8eea1-->
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5): búsqueda lineal, regiones de confianza, métodos cuasi-Newton y de gradiente conjugado, y optimización con restricciones, con mayor profundidad que en la :numref:`sec_mdl-gradient-based-optimization`, la :numref:`sec_mdl-curvature-methods` y la :numref:`sec_mdl-constrained-optimization-duality`.

<!--en:520d06d2-->
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4): cotas de complejidad y métodos acelerados de primer orden, con las demostraciones generales que se citan en la :numref:`sec_mdl-gradient-based-optimization` y la :numref:`sec_mdl-convexity`.

<!--en:27dd5000-->
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2): métodos de gradiente, acelerados, estocásticos y de coordenadas para el análisis de datos; complemento de la :numref:`sec_mdl-gradient-based-optimization` a la :numref:`sec_mdl-adaptive-stochastic-methods`.

<!--en:59b32a2b-->
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027): análisis del error de redondeo, sumación y condicionamiento de sistemas lineales y de mínimos cuadrados (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:83560036-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): capítulo gratuito y autocontenido sobre descenso de gradiente, optimización con restricciones y convexidad.

<!--en:b3edb95b-->
**Cursos y clases en video**

<!--en:f47090d9-->
- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/): diapositivas, tareas y software para el libro de Boyd y Vandenberghe, con [videos de las clases de 2023](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h) (:numref:`sec_mdl-convexity`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:f78d1b4d-->
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/): diapositivas y apuntes orientados al aprendizaje automático sobre subgradientes, métodos proximales y estocásticos, dualidad y ADMM, con [videos de las clases del otoño de 2016](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC) (:numref:`sec_mdl-stochastic-gradient-methods`, :numref:`sec_mdl-constrained-optimization-duality`, :numref:`sec_mdl-lagrangian-duality`).

<!--en:ec1d8b8a-->
**Tutoriales, apuntes y revisiones**

<!--en:acdfd421-->
- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/): figuras interactivas del momentum en funciones cuadráticas convexas (:numref:`subsec_mdl-momentum-acceleration`).

<!--en:698eab79-->
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838): teoría de los métodos de gradiente estocástico para el aprendizaje a gran escala (:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:444c6f03-->
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/): comparación directa de momentum, aceleración de Nesterov, AdaGrad, RMSProp y Adam (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:8f9c5162-->
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163): formato IEEE, redondeo y cancelación (:numref:`sec_mdl-numerical-stability-conditioning`).

<!--en:1370a5e9-->
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html): exposición concisa de la optimización en el aprendizaje supervisado (:numref:`sec_mdl-gradient-based-optimization`, :numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:cce82a9e-->
[Discusiones](https://d2l.discourse.group/t/36861)
