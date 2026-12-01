<!--en:7902ddfd-->
# Lecturas adicionales

<!--en:45df84d7-->
Esta sección conecta el álgebra lineal desarrollada en este capítulo con el análisis numérico, la teoría de matrices aleatorias y las aplicaciones del aprendizaje profundo, y ofrece a continuación una selección de libros de texto y cursos que cubren el material fundamental del capítulo. Si su interés principal es el aprendizaje profundo, empiece por las proyecciones aleatorias, los métodos iterativos, las matrices aleatorias y la profundidad entrenable, y el sketching; después, pase a los dos últimos apartados sobre atención de bajo rango y optimizadores de norma espectral. Ninguna otra parte del libro depende de esta sección.

<!--en:699aefbb-->
## Geometría y transformaciones lineales

<!--en:73d04265-->
### Otros productos internos: métodos de núcleo

<!--en:82d3bfd8-->
La regla de la media más cercana de la :numref:`subsec_mdl-nearest-mean` clasifica una imagen de prueba al compararla con dos medias de clase mediante un único producto escalar, lo que obliga a que la frontera de decisión sea un hiperplano. Esa simplicidad falla siempre que una clase adopta una forma curva o se divide en varios clústeres, como ocurre al distinguir camisetas de camisas. Los métodos de núcleo conservan exactamente la misma regla geométrica y cambian solo el producto interno: sustituimos $\mathbf{x}\cdot\mathbf{x}_i$ por una función de similitud $k(\mathbf{x},\mathbf{x}_i)$ que corresponde a un verdadero producto interno en otro espacio de características, posiblemente de dimensión infinita. La media de clase pasa a ser una media en ese espacio oculto, cada ejemplo de entrenamiento vota con peso $k(\mathbf{x},\mathbf{x}_i)$ y la frontera resultante puede curvarse libremente en el espacio de entrada original. Preguntarnos qué puntos de entrenamiento necesitan en realidad pesos distintos de cero conduce directamente a la máquina de vectores de soporte. :citet:`Scholkopf.Smola.2002` abren su libro con este mismo clasificador y desarrollan a partir de él toda la teoría de los métodos de núcleo.

<!--en:d94e6320-->
### Proyecciones aleatorias

<!--en:ce2bf907-->
En la :numref:`sec_mdl-geometry-linear-algebraic-ops` vimos que las direcciones aleatorias en un espacio de alta dimensión $\mathbb{R}^d$ son casi ortogonales entre sí. Sorprendentemente, esa peculiaridad geométrica permite reducir la dimensión de un conjunto de datos sin observar los datos en absoluto. El lema de Johnson-Lindenstrauss :cite:`Johnson.Lindenstrauss.1984` garantiza que, para cualquier colección de $n$ puntos, multiplicar por una matriz aleatoria gaussiana adecuadamente escalada para pasar a $k$ dimensiones del orden de $\varepsilon^{-2}\log n$ conserva todas las $\binom{n}{2}$ distancias entre pares dentro de un factor de $1\pm\varepsilon$, con alta probabilidad. A diferencia del análisis de componentes principales (:numref:`subsec_mdl-pca`), una proyección aleatoria es por completo independiente de los datos, y su dimensión objetivo $k$ ni siquiera depende de la dimensión ambiente $d$. Por tanto, esta técnica resulta más provechosa cuando $d$ es mucho mayor que $\varepsilon^{-2}\log n$. :citet:`Dasgupta.Gupta.2003` ofrecen una demostración notablemente breve con constantes explícitas, mientras que :citet:`Vershynin.2018` sitúa el lema dentro de la teoría más amplia de la concentración para vectores aleatorios.

<!--en:ae60100d-->
### Resolución de sistemas lineales a gran escala

<!--en:2b99d2ca-->
En la :numref:`subsec_mdl-numerical-issues` resolvimos sistemas lineales mediante la factorización LU y observamos que la inversa de una matriz dispersa grande es, por lo general, densa. ¿Por qué funciona con tanta fiabilidad la eliminación gaussiana con pivoteo parcial en aritmética de punto flotante, a pesar de que existen matrices patológicas en el peor caso? :citet:`Trefethen.Bau.1997` ofrecen una explicación esclarecedora de esta brecha entre la estabilidad en el peor caso y en la práctica, y :citet:`Higham.2002` proporciona el análisis de referencia sobre el error de redondeo.

<!--en:aaacf8de-->
A gran escala, los métodos para matrices dispersas nunca forman $\mathbf{A}^{-1}$ y a menudo evitan por completo construir factores LU densos. Los métodos directos dispersos reordenan cuidadosamente las incógnitas para que la eliminación introduzca el menor número posible de nuevos elementos distintos de cero. Los métodos iterativos van un paso más allá y acceden a la matriz únicamente mediante productos matriz-vector $\mathbf{A}\mathbf{x}$, de forma muy parecida a la iteración de la potencia (:numref:`subsec_mdl-power-iteration`). Cuando $\mathbf{A}$ es simétrica definida positiva, el método del gradiente conjugado de :citet:`Hestenes.Stiefel.1952` reduce el error tras $k$ pasos al menos en un factor de $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ en la norma inducida por $\mathbf{A}$, donde $\kappa$ es el número de condición de la :numref:`subsec_mdl-condition-number`. :citet:`Golub.Van-Loan.1996` tratan el gradiente conjugado y sus variantes con todo detalle.

<!--en:e7fb8fcf-->
### Orden de contracción y descomposiciones tensoriales

<!--en:f7838f1a-->
La notación `einsum` de la :numref:`subsec_mdl-einsum` especifica el resultado matemático de contraer varios tensores, pero deja abierto el orden en que se calculan las contracciones por pares. Esa elección puede marcar una diferencia enorme: para matrices de $n\times n$, calcular $(\mathbf{A}\mathbf{B})\mathbf{x}$ requiere aproximadamente $n^3$ multiplicaciones, mientras que $\mathbf{A}(\mathbf{B}\mathbf{x})$ solo necesita $2n^2$. Cuando intervienen muchos factores, elegir el orden más económico se convierte en una búsqueda sobre parentizaciones, que `np.einsum(..., optimize=True)` y el paquete `opt_einsum` :cite:`Smith.Gray.2018` automatizan.

<!--en:efaab0e0-->
La idea de la aproximación de bajo rango también se extiende más allá de las matrices a los tensores de orden superior, aunque con una salvedad importante. Un tensor de orden tres puede escribirse como una suma de productos exteriores de rango uno $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ (la descomposición CP), como un pequeño tensor núcleo multiplicado por una matriz de factores a lo largo de cada modo (la descomposición de Tucker) o como una cadena de núcleos de orden tres (el tren tensorial —en inglés, tensor train— de :citet:`Oseledets.2011`). Por desgracia, en general no existe para los tensores nada tan limpio como el teorema de Eckart-Young: determinar el rango CP es un problema NP-difícil y puede que ni siquiera exista una mejor aproximación de un rango CP dado. El artículo de revisión de :citet:`Kolda.Bader.2009` es la guía de referencia sobre las descomposiciones CP y de Tucker y sus algoritmos.

<!--en:058d0ee7-->
## Valores propios y espectros

<!--en:e07275d5-->
### Cálculo de valores propios en la práctica

<!--en:192071c2-->
No existe una fórmula en radicales para las raíces de un polinomio general de grado cinco o superior, de modo que todo método práctico para calcular valores propios debe ser iterativo. Peor aún, ninguna biblioteca de producción forma el polinomio característico de la :numref:`subsec_mdl-finding-eigenvalues`, porque las raíces de un polinomio pueden ser extraordinariamente sensibles a diminutos errores de redondeo en sus coeficientes. En su lugar, `eig` aplica primero transformaciones de semejanza ortogonales para reducir la matriz a forma de Hessenberg (ceros en todas las posiciones por debajo de la primera subdiagonal), lo que requiere $O(n^3)$ operaciones. A continuación, ejecuta el algoritmo QR con desplazamientos: factorizar $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$, formar $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$ y repetir. Cada paso es una transformación de semejanza, por lo que los valores propios nunca cambian, mientras que los elementos subdiagonales tienden a cero y la diagonal revela el espectro (los pares complejos conjugados de una matriz real se agrupan en bloques diagonales de $2\times 2$). En el caso de matrices simétricas, la forma de Hessenberg es tridiagonal y `eigh` aprovecha esa estructura para lograr aceleraciones importantes. :citet:`Trefethen.Bau.1997` deducen con claridad el algoritmo QR a partir de la iteración de la potencia sobre subespacios, y :citet:`Golub.Van-Loan.1996` aportan los detalles de ingeniería para implementaciones de producción.

<!--en:60662639-->
### Pseudoespectros y el teorema matricial de Kreiss

<!--en:4f407776-->
En la :numref:`subsec_mdl-pseudospectra` vimos que, en una matriz no normal, el hecho de que los valores propios estén dentro del disco unidad no impide un gran crecimiento transitorio de $\|\mathbf{A}^k\|_2$. El teorema matricial de Kreiss convierte la intuición visual de los pseudoespectros en una cota cuantitativa. Si definimos la constante de Kreiss como $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$, el teorema acota la norma de las potencias en el peor caso para cualquier matriz de $n\times n$: $K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. La cota inferior se puede demostrar en un ejercicio de la :numref:`sec_mdl-spectra-in-practice`; la cota superior garantiza que una matriz cuyos pseudoespectros se ciñen estrechamente al disco unidad no puede experimentar un crecimiento transitorio no acotado. :citet:`Trefethen.Embree.2005` desarrollan esta teoría en profundidad, incluida su aplicación clásica a flujos de fluidos que pasan a régimen turbulento incluso cuando todos los valores propios linealizados son estrictamente estables.

<!--en:9172f9f3-->
### Tiempos de mezcla y brecha espectral

<!--en:5fbf65b9-->
En la cadena de Markov de dos páginas de la :numref:`sec_mdl-eigendecompositions`, la distancia a la distribución estacionaria se reduce en un factor de 4 en cada clic porque el segundo valor propio es $1/4$. ¿Cuántos pasos necesita una cadena de Markov general para mezclarse? Para una cadena reversible, sea $\lambda_\star$ el mayor módulo entre todos los valores propios distintos de $1$. El número de pasos necesarios para situarse a una distancia de variación total $\varepsilon$ de la distribución estacionaria está acotado superior e inferiormente por múltiplos de $1/(1-\lambda_\star)$, donde las constantes dependen de $\varepsilon$ y de la menor probabilidad estacionaria. En una cadena perezosa (aquella que permanece en su estado actual con probabilidad al menos $1/2$), todos los valores propios son no negativos, por lo que $\lambda_\star$ coincide con el segundo valor propio $\lambda_2$. La desigualdad de Cheeger vincula entonces por ambos lados la brecha espectral $1-\lambda_2$ con la *conductancia* de la cadena, el menor flujo de probabilidad que sale de cualquier subconjunto en relación con su masa estacionaria. En otras palabras, la tasa de convergencia se puede leer directamente en los cuellos de botella del grafo. :citet:`Levin.Peres.2017` presentan esta teoría con gran claridad, junto con los resultados de convergencia que la :numref:`subsec_mdl-pagerank` cita de :citet:`Horn.Johnson.2012`.

<!--en:5b7bc8fd-->
### Matrices aleatorias y profundidad entrenable

<!--en:8132756a-->
En la :numref:`subsec_mdl-jacobian-products` observamos que los radios espectrales de las matrices jacobianas de cada capa no controlan el comportamiento de un producto largo de matrices jacobianas. ¿Qué determina entonces si una red muy profunda puede entrenarse desde la inicialización? :citet:`Saxe.McClelland.Ganguli.2014` resuelven de forma exacta la dinámica de aprendizaje de las redes lineales profundas y demuestran que los pesos iniciales ortogonales mantienen el tiempo de entrenamiento independiente de la profundidad, mientras que los pesos gaussianos escalados ralentizan el aprendizaje a medida que la profundidad aumenta. Al extender el análisis a redes no lineales, :citet:`Pennington.Schoenholz.Ganguli.2017` emplean la probabilidad libre para calcular la distribución completa de los valores singulares de la matriz jacobiana de entrada-salida. Demuestran que la *isometría dinámica*, el régimen en el que todos los valores singulares se concentran muy cerca de $1$, se puede alcanzar con pesos ortogonales y activaciones $\tanh$, pero no con ReLU, y que las redes inicializadas en este régimen se entrenan mucho más rápido a gran profundidad.

<!--en:71964f0e-->
### Espectros de pesos entrenados

<!--en:529080ae-->
La ley de Marchenko-Pastur de la :numref:`subsec_mdl-sample-covariance-mp` describe el espectro de valores singulares de una matriz de ruido independiente puro, que es el aspecto que tienen las matrices de pesos de una red recién inicializada. :citet:`Martin.Mahoney.2021` comparan los espectros de los pesos entrenados de una red neuronal con este nivel de referencia de matrices aleatorias y observan que el entrenamiento produce tanto valores atípicos pronunciados como una cola pesada de ley de potencias. Interpretan el exponente de la cola como un indicio de autorregularización implícita. Aunque esta desviación respecto a Marchenko-Pastur aparece de manera sistemática en muchas arquitecturas, usar el exponente de la cola para ordenar los modelos según su calidad sin evaluarlos con datos de prueba sigue siendo una correlación empírica más que un teorema demostrado.

<!--en:ca1c595c-->
## Bajo rango más allá de la SVD truncada

<!--en:74a64460-->
### Completado de matrices y norma nuclear

<!--en:89c3f7a7-->
En una matriz de valoraciones de películas puede que solo se observe un pequeño
porcentaje de sus elementos, mientras que el teorema de Eckart-Young
(:numref:`subsec_mdl-eckart-young`) exige conocer la matriz completa de
antemano. El completado de matrices salva esta brecha al minimizar la *norma
nuclear* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$, con la restricción de coincidir con
todos los elementos observados. Esta norma sirve de sustituto convexo del rango
de una matriz, del mismo modo que la norma $\ell_1$ sustituye a la dispersidad
de un vector. :citet:`Candes.Recht.2009` demuestran que este problema de
optimización convexa recupera de forma exacta una matriz subyacente de bajo
rango, con alta probabilidad, a partir de muchos menos de $n^2$ elementos
observados al azar, siempre que sus vectores singulares estén repartidos entre
las coordenadas en lugar de concentrarse en unos pocos picos. Soft-Impute
:cite:`Mazumder.Hastie.Tibshirani.2010` resuelve la versión penalizada de este
problema alternando un paso de imputación con la umbralización suave (en inglés,
soft-thresholding) de los valores singulares.

<!--en:b8f801e1-->
### Descomposiciones CUR y sketching

<!--en:a57c7e9f-->
Aunque la SVD truncada es óptima en error de aproximación, sus vectores
singulares mezclan todas las filas y columnas, por lo que resultan difíciles de
interpretar. Además, calcular una SVD completa de una matriz de $m\times n$
cuesta $O(mn\min(m,n))$ operaciones. En cambio, una descomposición CUR
construye una aproximación a partir de columnas reales $\mathbf{C}$ y filas
reales $\mathbf{R}$ de la matriz de datos, enlazadas mediante una pequeña matriz
núcleo $\mathbf{U}$. En la :numref:`subsec_mdl-eckart-young` vimos que la
estrategia ingenua de elegir las columnas con mayor norma queda muy por detrás
de la SVD truncada. :citet:`Mahoney.Drineas.2009` muestran cómo corregir esto:
muestrear columnas y filas según sus *puntuaciones de apalancamiento* (en
inglés, leverage scores), es decir, las longitudes al cuadrado de sus
proyecciones sobre los principales vectores singulares, permite situarse dentro de un
pequeño factor constante del error de Eckart-Young con alta probabilidad.

<!--en:b110febd-->
En un sentido más amplio, el buscador aleatorizado de la imagen de la
:numref:`subsec_mdl-spectrum-control` :cite:`Halko.Martinsson.Tropp.2011` es un
ejemplo de *sketching*: multiplicar una matriz grande por una matriz aleatoria
estrecha y resolver el problema sobre el sketch, mucho más pequeño.
:citet:`Woodruff.2014` repasa cómo esta misma idea acelera los mínimos
cuadrados y la regresión: devuelve una solución dentro de un factor
$1+\varepsilon$ del óptimo a partir de un sketch con muchas menos filas que el
conjunto de datos original.

<!--en:660c6dd9-->
### Variantes de adaptadores

<!--en:7c0a009a-->
LoRA (:numref:`subsec_mdl-low-rank-updates`) inicializa su actualización de bajo
rango $\mathbf{B}\mathbf{A}$ con $\mathbf{B}=\mathbf{0}$ y una matriz
$\mathbf{A}$ aleatoria, por lo que los primeros pasos de gradiente solo ven la
entrada a través de un subespacio aleatorio de dimensión $k$ sin relación con el
peso preentrenado. Distintas variantes modifican esta inicialización o
parametrización de forma sencilla. PiSSA :cite:`Meng.Wang.Zhang.2024` inicializa
$\mathbf{B}\mathbf{A}$ con la SVD truncada de rango $k$ del peso preentrenado y
congela el residuo, de modo que el ajuste fino (en inglés, fine-tuning) adapta
de inmediato las direcciones principales de la matriz original. DoRA
:cite:`Liu.Wang.Yin.ea.2024` descompone cada columna de pesos en una magnitud
escalar y una dirección unitaria, entrena las magnitudes directamente y aplica
la actualización de bajo rango solo a las direcciones.

<!--en:c20051e6-->
### Bajo rango en la atención

<!--en:b677cf9a-->
La autoatención sobre una secuencia de $n$ tokens forma una matriz de
puntuaciones de $n\times n$, y varias arquitecturas eficientes de los capítulos
sobre atención sustituyen esa matriz o su caché de claves y valores por una
factorización de bajo rango. La atención lineal
(:numref:`sec_windowed-linear-attention`) expresa las puntuaciones de atención
como productos escalares de características $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$,
lo que limita el rango de la matriz de puntuaciones a la dimensión de las
características. La atención latente multicabeza
(:numref:`subsec_kv-cache-low-rank`) :cite:`DeepSeek-AI.2024` comprime la caché
al almacenar un único vector latente de baja dimensión por token en lugar de
claves y valores separados para cada cabeza. Linformer
:cite:`Wang.Li.Khabsa.ea.2020` parte de la observación empírica de que las
matrices de atención entrenadas tienen valores singulares que decaen con
rapidez, y proyecta las claves y los valores a lo largo de la dimensión de la
secuencia hasta una longitud fija.

<!--en:89b36b62-->
### Descenso más pronunciado bajo otras normas

<!--en:48a7c0f1-->
En la :numref:`subsec_mdl-orthogonalized-updates` calculamos el factor polar
$\mathbf{U}\mathbf{V}^\top$ de una matriz de gradiente. Geométricamente, esta
matriz es la dirección de descenso más pronunciado cuando los tamaños de paso se
miden con la norma espectral en lugar de la norma euclidiana.
:citet:`Bernstein.Newhouse.2024` convierten esa observación en un marco
unificador para los optimizadores de aprendizaje profundo: sin sus medias
móviles, Adam se reduce al descenso por signo (descenso más pronunciado bajo la
norma $\ell_\infty$), mientras que Shampoo se reduce al descenso más pronunciado
bajo la norma espectral. Desde este punto de vista, elegir la norma adecuada
para cada capa es la decisión de diseño central, y la regla de actualización se
deduce automáticamente. El optimizador de norma espectral basado en esta idea se
desarrolla en la :numref:`sec_muon`.

<!--en:4bf0c8ae-->
## Libros, cursos y apuntes

<!--en:f3e47eb0-->
**Libros**

<!--en:da56012a-->
- [Mathematics for Machine Learning](https://mml-book.github.io/) de Deisenroth, Faisal y Ong: un libro de texto gratuito cuyos capítulos 2 (álgebra lineal), 3 (geometría analítica) y 4 (descomposiciones matriciales) cubren el material de este capítulo desde la perspectiva del aprendizaje automático.

<!--en:b9fd7f74-->
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/) de Boyd y Vandenberghe: un libro gratuito con diapositivas y código organizado en torno a los mínimos cuadrados y los datos, que complementa bien la :numref:`sec_mdl-geometry-linear-algebraic-ops` y la :numref:`sec_mdl-svd-low-rank`.

<!--en:8a9663f0-->
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) y [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) de Gilbert Strang: la introducción clásica articulada en torno a la interpretación por columnas y los cuatro subespacios fundamentales, junto con su complemento centrado en la SVD para el análisis de datos y la optimización.

<!--en:1bdf237e-->
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/) de Sheldon Axler: una exposición gratuita y sin determinantes de los valores propios, los operadores y el teorema espectral (:numref:`sec_mdl-eigendecompositions`).

<!--en:0fc9888a-->
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) de Trefethen y Bau: una exposición accesible sobre condicionamiento, estabilidad, QR y los algoritmos de punto flotante detrás de `solve`, `eig` y `svd`.

<!--en:6eeb657c-->
**Cursos y tutoriales**

<!--en:ab5ecc55-->
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) y [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) de Gilbert Strang: cursos completos con clases, apuntes y colecciones de problemas.

<!--en:72749a6f-->
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) de 3Blue1Brown y [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) de Steve Brunton: clases visuales sobre transformaciones lineales, determinantes, vectores propios y la SVD.

<!--en:f2a84ae3-->
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) de Kolter y Do (Stanford CS229) e [Immersive Linear Algebra](http://immersivemath.com/ila/index.html) de Ström, Åström y Akenine-Möller.

<!--en:161de105-->
[Discusiones](https://d2l.discourse.group/t/36856)
