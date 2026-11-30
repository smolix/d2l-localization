<!--en:168ab129-->
# Notación

<!--en:dbaf2a9a-->
Una notación clara y coherente facilita mucho la tarea de relacionar las ideas matemáticas con el código en un libro que abarca el álgebra lineal, el cálculo, la probabilidad, la optimización y las arquitecturas modernas de redes neuronales. En todo el libro seguimos una misma jerarquía tipográfica. Las minúsculas en cursiva ($x$) denotan escalares, las minúsculas en negrita ($\mathbf{x}$) denotan vectores y las mayúsculas en negrita ($\mathbf{X}$) denotan matrices. Las mayúsculas sin serifa ($\mathsf{X}$) denotan tensores de orden superior, las letras caligráficas ($\mathcal{X}$) denotan conjuntos y las mayúsculas en cursiva ($X$) denotan variables aleatorias.

<!--en:3a7674bd-->
En las listas de consulta que siguen, el artículo indefinido (*«un»* o *«una»*) indica una convención tipográfica general. Por ejemplo, «$x$: un escalar» significa que las minúsculas en cursiva suelen representar escalares. En cambio, el artículo definido (*«el»*, *«la»*, *«los»* o *«las»*) indica que el símbolo tiene un significado fijo y específico, como en «$\mathbb{R}$: el conjunto de los números reales».

<!--en:38fc2576-->
Como el alfabeto es finito, algunas letras de uso habitual tienen significados distintos según el campo. En cada caso, la forma sintáctica del símbolo y el contexto aclaran su significado. Por ejemplo, la función sigmoide $\sigma(\cdot)$ lleva un argumento entre paréntesis, mientras que una desviación estándar $\sigma_X$ lleva una variable aleatoria como subíndice. La notación para un valor singular $\sigma_i(\mathbf{X})$ incluye un índice y se aplica a una matriz. En la programación del ruido (en inglés, noise schedule) de un modelo de difusión, el símbolo $\sigma_t$ lleva como índice el tiempo $t$. A continuación señalamos explícitamente las posibles ambigüedades. Los capítulos que introducen un vocabulario especializado más amplio también comienzan con una tabla de notación propia. Es el caso de los capítulos sobre optimización (:numref:`tab_mdl-opt-notation`), teoría de la información (:numref:`tab_mdl-it-notation`), dinámica (:numref:`tab_mdl-dyn-notation`), aprendizaje por refuerzo (:numref:`tab_rl_notation`), redes generativas antagónicas (:numref:`tab_gan_notation`) y modelos de difusión (:numref:`tab_diffusion-notation`). Las últimas secciones de este capítulo resumen la notación esencial de varios temas avanzados.

<!--en:b543a219-->
## Objetos numéricos

<!--en:1553b069-->
* $x$: un escalar

<!--en:6f7adca9-->
* $\mathbf{x}$: un vector (por defecto, un vector columna)

<!--en:9039f3bc-->
* $(x_1, \ldots, x_n)$: el vector columna con elementos $x_1, \ldots, x_n$, escrito en una sola línea. En el texto también se escribe así una fila de una matriz, como en «las filas $(0, 1, 2)$ y $(3, 4, 5)$»

<!--en:c4155746-->
* $\mathbf{X}$: una matriz

<!--en:5382b6c0-->
* $\mathsf{X}$: un tensor con más de dos ejes

<!--en:a6b889b3-->
* $\mathbf{I}$: la matriz identidad cuya dimensión depende del contexto (una matriz cuadrada con $1$ en la diagonal principal y $0$ en todas las demás posiciones)

<!--en:8a2976ff-->
* $\mathbf{0}$, $\mathbf{1}$: el vector de ceros y el vector de unos, ambos de la dimensión que determina el contexto

<!--en:e6f5ea3a-->
* $x_i$: el elemento $i^\textrm{th}$ del vector $\mathbf{x}$

<!--en:fba12516-->
* $x_{ij}$, $[\mathbf{X}]_{i,j}$: el elemento de la matriz $\mathbf{X}$ que ocupa la fila $i$ y la columna $j$

<!--en:fcd1b3c7-->
## Teoría de conjuntos

<!--en:66d52d87-->
* $\mathcal{X}$: un conjunto

<!--en:53f0b6d2-->
* $\mathbb{R}$: el conjunto de los números reales

<!--en:0bb19b3c-->
* $\mathbb{R}^n$: el conjunto de los vectores reales de dimensión $n$

<!--en:a77cb2f0-->
* $\mathbb{R}^{a\times b}$: el conjunto de las matrices reales con $a$ filas y $b$ columnas

<!--en:2af64644-->
* $|\mathcal{X}|$: la cardinalidad (número de elementos) del conjunto $\mathcal{X}$

<!--en:add2aa69-->
* $\mathcal{A}\cup\mathcal{B}$: la unión de los conjuntos $\mathcal{A}$ y $\mathcal{B}$

<!--en:288bba92-->
* $\mathcal{A}\cap\mathcal{B}$: la intersección de los conjuntos $\mathcal{A}$ y $\mathcal{B}$

<!--en:b3f689c6-->
* $\mathcal{A}\setminus\mathcal{B}$: la diferencia de conjuntos (los elementos de $\mathcal{A}$ que no pertenecen a $\mathcal{B}$)

<!--en:c7827ae0-->
## Funciones y operadores

<!--en:fb5d3c14-->
* $f(\cdot)$: una función

<!--en:e82af5d0-->
* $\log(\cdot)$: el logaritmo natural (base $e$)

<!--en:d1fa7655-->
* $\log_2(\cdot)$: el logaritmo en base $2$

<!--en:102e2f62-->
* $\exp(\cdot)$: la función exponencial

<!--en:75fcc17d-->
* $\sigma(\cdot)$: la función sigmoide logística, $\sigma(x) = 1/(1 + e^{-x})$

<!--en:3108b61c-->
* $\mathrm{softmax}(\mathbf{o})$: el vector de salida de la función softmax, con elementos $\exp(o_i) / \sum_j \exp(o_j)$

<!--en:5be09752-->
* $\mathbf{1}(\cdot)$: la función indicadora, que vale $1$ cuando su argumento booleano es verdadero y $0$ en caso contrario (se distingue del vector de unos $\mathbf{1}$ porque recibe un argumento)

<!--en:734d3617-->
* $\operatorname{argmax}_x f(x)$, $\operatorname{argmin}_x f(x)$: un valor de $x$ que maximiza o minimiza $f(x)$, respectivamente

<!--en:83e60b16-->
* $\sum$: suma de los elementos de una colección

<!--en:06207a7e-->
* $\prod$: producto de los elementos de una colección

<!--en:dcdf5e98-->
* $O(\cdot)$: una cota superior asintótica salvo un factor constante, como en un costo de $O(n^2)$ operaciones

<!--en:6fe9b800-->
* $\propto$: proporcional a (un miembro se obtiene al multiplicar el otro por un factor constante independiente de la variable de interés)

<!--en:1a4dc64e-->
* $\stackrel{\textrm{def}}{=}$: igualdad que define el símbolo del miembro izquierdo

<!--en:24e95e8f-->
## Álgebra lineal

<!--en:2b69e940-->
* $(\cdot)^\top$: la transpuesta de un vector o de una matriz

<!--en:8e257c98-->
* $\mathbf{X}^{-1}$: la inversa de la matriz cuadrada $\mathbf{X}$

<!--en:f758a663-->
* $\mathbf{X}^{+}$: la pseudoinversa de Moore-Penrose de la matriz $\mathbf{X}$

<!--en:8069dc7a-->
* $\langle \mathbf{x}, \mathbf{y} \rangle$: el producto interno (o producto escalar) de los vectores $\mathbf{x}$ y $\mathbf{y}$, que también se escribe $\mathbf{x}^\top \mathbf{y}$

<!--en:cc0f7397-->
* $\odot$: el producto de Hadamard (elemento a elemento)

<!--en:2e0e7e5c-->
* $[\cdot, \cdot]$: concatenación de vectores o matrices

<!--en:f5af0971-->
* $\|\cdot\|_p$: la norma vectorial $\ell_p$

<!--en:b1629f49-->
* $\|\cdot\|$: la norma euclidiana ($\ell_2$)

<!--en:b6102a93-->
* $\|\mathbf{X}\|_2$: la norma espectral (norma de operador) de la matriz $\mathbf{X}$, igual a su mayor valor singular

<!--en:59374292-->
* $\|\mathbf{X}\|_F$: la norma de Frobenius de la matriz $\mathbf{X}$, igual a la norma $\ell_2$ de sus elementos

<!--en:c08cca10-->
* $\|\mathbf{X}\|_*$: la norma nuclear (o norma de traza) de la matriz $\mathbf{X}$, igual a la suma de sus valores singulares

<!--en:83a161a4-->
* $\operatorname{diag}(\mathbf{x})$: la matriz diagonal con los elementos del vector $\mathbf{x}$ en la diagonal principal

<!--en:67f2c341-->
* $\operatorname{rank}\mathbf{X}$, $\operatorname{tr}\mathbf{X}$, $\det\mathbf{X}$: el rango, la traza y el determinante de la matriz $\mathbf{X}$

<!--en:02170e28-->
* $\lambda_i$, $\lambda_{\max}(\mathbf{X})$: un valor propio (en inglés, eigenvalue) de una matriz cuadrada y el mayor valor propio de una matriz simétrica $\mathbf{X}$

<!--en:e198b385-->
* $\sigma_i(\mathbf{X})$: el valor singular que ocupa la posición $i^\textrm{th}$ al ordenar de mayor a menor los valores singulares de la matriz $\mathbf{X}$ (no debe confundirse con la función sigmoide $\sigma(\cdot)$)

<!--en:26003fb6-->
* $\kappa(\mathbf{X})$: el número de condición de la matriz $\mathbf{X}$, igual al cociente entre su mayor valor singular y su menor valor singular distinto de cero

<!--en:6381befc-->
* $\rho(\mathbf{X})$: el radio espectral de una matriz cuadrada $\mathbf{X}$, igual al máximo de los valores absolutos (módulos) de sus valores propios (no debe confundirse con el coeficiente de correlación $\rho(X, Y)$ que aparece más adelante)

<!--en:c322f183-->
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: la matriz simétrica $\mathbf{X}$ es semidefinida positiva ($\mathbf{X}\succeq 0$) o definida positiva ($\mathbf{X}\succ 0$)

<!--en:60cfb36d-->
## Cálculo

<!--en:bdb91049-->
* $\frac{dy}{dx}$, $f'(x)$: la derivada de $y$ respecto a $x$ y la derivada de $f$ evaluada en $x$

<!--en:f952525c-->
* $\frac{\partial y}{\partial x}$: la derivada parcial de $y$ respecto a $x$

<!--en:dcee0dfb-->
* $\nabla_{\mathbf{x}} y$: el gradiente del escalar $y$ respecto al vector $\mathbf{x}$

<!--en:33e03308-->
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: la matriz jacobiana de la función vectorial $\mathbf{f}$ respecto a $\mathbf{x}$

<!--en:fb49d508-->
* $\nabla^2 f$: la matriz hessiana de $f$, que contiene sus derivadas parciales de segundo orden

<!--en:36e0899e-->
* $\nabla \cdot \mathbf{f}$, $\Delta f$: la divergencia del campo vectorial $\mathbf{f}$ y el laplaciano de la función escalar $f$

<!--en:8785498d-->
* $\int_a^b f(x) \,dx$: la integral definida de $f$ desde $a$ hasta $b$ respecto a $x$

<!--en:7704e7ef-->
* $\int f(x) \,dx$: la integral indefinida de $f$ respecto a $x$ (la familia de sus primitivas)

<!--en:41832806-->
## Probabilidad y teoría de la información

<!--en:f4e1706c-->
* $X$: una variable aleatoria

<!--en:ff5c8c1d-->
* $P$: una distribución de probabilidad

<!--en:7c064ec6-->
* $X \sim P$: la variable aleatoria $X$ sigue la distribución $P$

<!--en:23431f0e-->
* $P(X=x)$: la probabilidad del suceso de que la variable aleatoria $X$ tome el valor $x$

<!--en:3e1deb21-->
* $P(X \mid Y)$: la distribución de probabilidad condicional de $X$ dado $Y$

<!--en:e56da4d5-->
* $p(\cdot)$: una función de densidad de probabilidad (en inglés, probability density function, PDF) o una función de masa de probabilidad (en inglés, probability mass function, PMF) asociada a la distribución $P$

<!--en:c24c492c-->
* $\mathbb{E}[X]$: la esperanza de la variable aleatoria $X$

<!--en:ea850fe5-->
* $\mathbb{E}_{x \sim P}[f(x)]$: la esperanza de $f(x)$ cuando se extrae $x$ de la distribución $P$

<!--en:cf0c9ffa-->
* $X \perp Y$: las variables aleatorias $X$ y $Y$ son estadísticamente independientes

<!--en:a55dcb48-->
* $X \perp Y \mid Z$: las variables aleatorias $X$ y $Y$ son condicionalmente independientes dado $Z$

<!--en:3fcde23b-->
* $\sigma$, $\sigma_X$: una desviación estándar en general y la desviación estándar de la variable aleatoria $X$ en particular

<!--en:ffbcd637-->
* $\textrm{Var}(X)$: la varianza de la variable aleatoria $X$, igual a $\sigma^2_X$

<!--en:b0dc3197-->
* $\textrm{Cov}(X, Y)$: la covarianza de las variables aleatorias $X$ y $Y$

<!--en:c0c96095-->
* $\boldsymbol{\Sigma}$: una matriz de covarianza

<!--en:5956b357-->
* $\rho(X, Y)$: el coeficiente de correlación de Pearson entre $X$ y $Y$, igual a $\frac{\textrm{Cov}(X, Y)}{\sigma_X \sigma_Y}$

<!--en:c7936b1c-->
* $\mathcal{N}(\mu, \sigma^2)$: la distribución gaussiana (normal) univariante con media $\mu$ y varianza $\sigma^2$. La notación $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ denota su forma multivariante

<!--en:72798c23-->
* $H(X)$, $h(X)$: la entropía de Shannon de una variable aleatoria discreta $X$ y la entropía diferencial de una variable aleatoria continua $X$

<!--en:b99715fd-->
* $I(X; Y)$: la información mutua entre las variables aleatorias $X$ y $Y$

<!--en:0509fe36-->
* $D_{\textrm{KL}}(P\|Q)$: la divergencia de Kullback-Leibler (KL), también llamada entropía relativa, de la distribución $P$ a la distribución $Q$

<!--en:1927e1b8-->
## Datos, modelos y entrenamiento

<!--en:a07a11bd-->
* $n$: el número de ejemplos de un conjunto de datos (en inglés, dataset)

<!--en:03fa9b0e-->
* $d$: el número de características de entrada (la dimensionalidad de un ejemplo)

<!--en:16ce3abd-->
* $\mathbf{x}^{(i)}$, $y^{(i)}$: el vector de características y la etiqueta objetivo del ejemplo $i^\textrm{th}$

<!--en:0107d01d-->
* $\mathcal{D}$: un conjunto de datos, como $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$

<!--en:75138db0-->
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: una matriz de diseño o una matriz de minilote (en inglés, minibatch matrix), con un ejemplo por fila

<!--en:7a656ac6-->
* $\mathcal{B}$: un minilote de ejemplos de tamaño $|\mathcal{B}|$

<!--en:c096f8d5-->
* $\hat{y}$: la predicción de un modelo para el valor objetivo $y$

<!--en:63bf8d44-->
* $\mathbf{w}$, $b$: el vector de pesos y el sesgo escalar de un modelo lineal

<!--en:288190d2-->
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: la matriz de pesos y el vector de sesgos de la capa $\ell$, como en $\mathbf{W}^{(1)}$

<!--en:18bbe889-->
* $\theta$, $\boldsymbol{\theta}$: los parámetros de un modelo (se usa la notación en negrita $\boldsymbol{\theta}$ cuando se agrupan en un solo vector)

<!--en:e3d2f287-->
* $l$, $\ell$: una función de pérdida (en inglés, loss function) que se evalúa por separado para cada ejemplo

<!--en:c50e10e7-->
* $L$: la pérdida empírica promediada sobre los ejemplos de un conjunto de datos o de un minilote

<!--en:bcd6dd8e-->
* $\eta$: la tasa de aprendizaje (tamaño de paso) de un optimizador basado en el gradiente

<!--en:08a8c7c8-->
* $\lambda$: la intensidad de regularización de una penalización $\ell_2$ por decaimiento de pesos (en inglés, weight decay), dada por $\frac{\lambda}{2}\|\mathbf{w}\|^2$

<!--en:77407414-->
* $t$, $T$: un índice de paso temporal en tiempo discreto o un instante en tiempo continuo ($t$) y la longitud total $T$ de una secuencia

<!--en:6bdec9b0-->
* $\mathbf{x}_t$, $\mathbf{h}_t$: la entrada y el estado oculto en el paso temporal $t$

<!--en:8eac3302-->
## Atención y Transformers

<!--en:f1492a82-->
Estos símbolos se introducen en el :numref:`chap_attention` y se usan a lo largo del :numref:`chap_transformers` y de los capítulos que se basan en él.

<!--en:e1817408-->
* $\mathbf{q}$, $\mathbf{k}_i$, $\mathbf{v}_i$: un vector de consulta y los vectores de clave y de valor del elemento $i$ (:numref:`sec_queries-keys-values`)

<!--en:0dc2f7fe-->
* $a(\mathbf{q}, \mathbf{k})$: una función de puntuación de atención, como $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ en la atención de producto escalar escalado

<!--en:80c27aca-->
* $\alpha(\mathbf{q}, \mathbf{k}_i)$: el peso de atención que se asigna a la clave $i$ al aplicar la función softmax a las puntuaciones de todas las claves

<!--en:53bf7480-->
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: las matrices que se forman al apilar $n$ consultas, $m$ claves y $m$ valores, respectivamente, con un vector por fila. A partir de estas matrices, la atención de producto escalar escalado calcula $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$ (:numref:`sec_attention-scoring-functions`)

<!--en:f54ed6a4-->
* $d$, $d_v$: la dimensión (anchura) de las consultas y las claves ($d$) y la de los valores ($d_v$)

<!--en:3c50e9f1-->
* $H$, $d_h$: el número de cabezas de atención y la dimensión de cada cabeza, $d_h = d/H$ (:numref:`sec_multihead-attention`)

<!--en:c58b3d4a-->
## Modelos de espacio de estados

<!--en:a2a7e4cc-->
Estos símbolos se introducen en el :numref:`chap_modern_rnn`.

<!--en:5c0964d0-->
* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: la matriz de transición de estado, la proyección de entrada, la lectura de salida y el término de transmisión directa (conexión de salto) de un modelo de espacio de estados (:numref:`subsec_state-space`)

<!--en:b0759425-->
* $N$: la dimensión del estado latente por canal

<!--en:403dc13d-->
* $\lambda_n$: el elemento $n^\textrm{th}$ de la diagonal de una matriz de estado diagonal. Su valor es la tasa de decaimiento de la componente correspondiente del estado. En cada paso, esa componente se multiplica por $e^{\Delta \lambda_n}$

<!--en:e3625723-->
* $\Delta$, $\Delta_t$: el tamaño de paso de discretización (:numref:`subsec_zoh`) y su variante dependiente de la entrada (selectiva) en Mamba (:numref:`sec_mamba`)

<!--en:c55e8f68-->
* $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$: un estado recurrente matricial que se actualiza mediante productos exteriores $\mathbf{v}_t \mathbf{k}_t^\top$ y se lee con una consulta $\mathbf{q}_t$ (:numref:`sec_matrix-state`). Aquí se usa $d_k$ para la dimensión de las claves y $d_v$ para la de los valores

<!--en:34b5c20e-->
* $\beta_t$: la intensidad de escritura (tasa de aprendizaje) de la regla de actualización delta (:numref:`sec_deltanet`)

<!--en:cbe6efec-->
## Aprendizaje por refuerzo

<!--en:c96e7fff-->
Usamos estos símbolos a lo largo del :numref:`chap_reinforcement_learning` y del :numref:`chap_deep_rl`. La :numref:`tab_rl_notation` los recoge todos e indica en qué sección se define cada uno.

<!--en:599d1165-->
* $\mathcal{S}$, $\mathcal{A}$: el espacio de estados y el espacio de acciones

<!--en:001349d1-->
* $s_t$, $a_t$, $r_t$: el estado, la acción y la recompensa escalar en el paso temporal $t$

<!--en:44054002-->
* $P(s' \mid s, a)$: el núcleo de transición de Markov que da la probabilidad de llegar al estado $s'$ desde el estado $s$ al tomar la acción $a$

<!--en:06cd841a-->
* $r(s, a)$: la recompensa inmediata esperada al tomar la acción $a$ en el estado $s$

<!--en:279ca80d-->
* $\gamma$: el factor de descuento, $\gamma \in [0, 1)$

<!--en:21544d8c-->
* $\tau$, $R(\tau)$: una trayectoria $(s_0, a_0, r_0, s_1, \ldots)$ y su retorno descontado $R(\tau) = \sum_t \gamma^t r_t$

<!--en:ac408b2c-->
* $\pi(a \mid s)$: una política estocástica (en inglés, stochastic policy) que da la probabilidad de elegir la acción $a$ en el estado $s$. Si la política es determinista, $\pi(s)$ denota la acción elegida

<!--en:5f6b338a-->
* $\pi_\theta$, $J(\theta)$: una política parametrizada por $\theta$ y su retorno descontado esperado

<!--en:2e31653a-->
* $V^\pi(s)$, $Q^\pi(s, a)$: la función de valor de estado y la función de valor de acción bajo la política $\pi$ (la primera da el retorno esperado al partir del estado $s$ y la segunda, el retorno esperado al partir del estado $s$ y tomar la acción $a$)

<!--en:a7e33bab-->
* $V^*$, $Q^*$: la función de valor de estado óptima y la función de valor de acción óptima

<!--en:32e96a75-->
* $A^\pi(s, a)$: la función de ventaja, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$

<!--en:dc80fa03-->
* $\delta_t$: el error de diferencia temporal (en inglés, temporal-difference error) en el paso $t$. La sigla TD abrevia «temporal difference»

<!--en:c3a2bb6c-->
* $\epsilon$: la probabilidad de exploración en la selección de acciones con una política $\epsilon$-voraz

<!--en:f351aaeb-->
## Redes generativas antagónicas

<!--en:f1166b6a-->
Estos símbolos corresponden al :numref:`chap_gans`. La :numref:`tab_gan_notation` recoge todos los símbolos e indica, para cada uno, la sección donde se define y las notaciones alternativas habituales en la literatura.

<!--en:4bbfd87f-->
* $p$, $q$, $m$: la densidad verdadera de los datos, la densidad del modelo del generador y la mezcla de ambas a partes iguales $m = \tfrac12(p + q)$

<!--en:823ac510-->
* $x \sim p$, $x' \sim q$: una muestra real que se extrae de la distribución de datos y una muestra sintética que se obtiene del generador

<!--en:4d71ce16-->
* $y$: la etiqueta binaria de origen de una muestra ($y = 1$ para los datos reales y $y = 0$ para las muestras generadas)

<!--en:e87417c0-->
* $z$, $G$: la variable latente de ruido y la red generadora, que produce $x' = G(z)$

<!--en:36103bee-->
* $D$: el logit de la clase real que asigna el crítico (o discriminador). La expresión $\sigma(D(x))$ representa la probabilidad estimada de que la muestra $x$ sea real

<!--en:08d42f7f-->
* $V$: la función de valor del juego minimax con pérdida logarítmica

<!--en:e8ec8891-->
* $\rho = p/q$, $\lambda = \log \rho$: la razón de verosimilitudes (razón de densidades) y el logaritmo de la razón de densidades

<!--en:20f2df45-->
* $\eta = p/(p + q)$: la probabilidad a posteriori de que una muestra pertenezca a la clase real según el clasificador óptimo de Bayes (en el :numref:`chap_gans`, el tamaño de paso del optimizador se denota con $h$ en lugar de $\eta$)

<!--en:180c1813-->
* $f$, $D_f$: una función de divergencia y su $f$-divergencia

<!--en:2d61659e-->
* $\Phi$, $d_{\mathrm{Rp}}$: la función objetivo de emparejamiento (relativista) y su valor para el crítico óptimo

<!--en:f0ad3ecb-->
* $\gamma$, $R_1$, $R_2$: el peso de la penalización del gradiente y las penalizaciones del gradiente centradas en cero que se evalúan en datos reales ($R_1$) y en muestras generadas ($R_2$)

<!--en:29b79ea9-->
* $c$: una variable de condicionamiento, como una etiqueta de clase o un prompt de texto

<!--en:f23c6307-->
## Modelos de difusión

<!--en:03ec2647-->
Estos símbolos corresponden al :numref:`chap_diffusion` y siguen las convenciones del :numref:`chap_mdl-dynamics` (:numref:`tab_mdl-dyn-notation`). En todo el libro usamos la misma convención para el sentido del tiempo. Los datos sin ruido corresponden a $t = 0$ y el ruido puro a $t = 1$. Los algoritmos de muestreo generativo integran hacia atrás desde $t = 1$ hasta $t = 0$. Algunos trabajos sobre flow matching adoptan la convención inversa (véase la :numref:`sec_diffusion-gaussian-paths`). La :numref:`tab_diffusion-notation` reúne los símbolos del capítulo y las notaciones que se usan para ellos en la literatura.

<!--en:4467f835-->
* $\mathbf{x}_0$, $\boldsymbol{\epsilon}$: un ejemplo sin ruido y un vector de ruido gaussiano estándar independiente del ejemplo, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

<!--en:e2a8f576-->
* $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$: el estado con ruido en el instante $t \in [0, 1]$ a lo largo de una trayectoria gaussiana de distribuciones de probabilidad

<!--en:cafaa6cb-->
* $\alpha_t$, $\sigma_t$: el coeficiente de la programación de la señal y el de la programación del ruido a lo largo de la trayectoria (conviene distinguir ambos coeficientes de una tasa de aprendizaje y de la desviación estándar de los datos)

<!--en:65ffe1b2-->
* $\bar\alpha_t = \alpha_t^2$, $\beta(t)$: el cuadrado del coeficiente de señal de la trayectoria con preservación de varianza y la tasa asociada a ese cuadrado (véase la :numref:`sec_diffusion-gaussian-paths`)

<!--en:fe3627af-->
* $k$, $T$, $\beta_k$: un paso de la cadena de un DDPM, el número de pasos y la varianza que se añade en el paso $k$ (véase la :numref:`sec_diffusion-gaussian-paths`)

<!--en:1806198a-->
* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$: el logaritmo de la relación señal-ruido (log-SNR), que decrece de forma monótona desde $+\infty$ para los datos sin ruido ($t=0$) hasta $-\infty$ para el ruido puro ($t=1$)

<!--en:83b101f7-->
* $p_t$, $\nabla \log p_t$: la densidad marginal de $\mathbf{x}_t$ en el instante $t$ y la función score de esa densidad

<!--en:871a4b2a-->
* $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol{\epsilon}}$: las esperanzas a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ y $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ que predice una red de eliminación de ruido

<!--en:3d2c85b6-->
* $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: el campo de velocidades del flujo de probabilidad que transporta las muestras a lo largo de la trayectoria, una red neuronal con parámetros $\boldsymbol{\theta}$ que se entrena para aproximar ese campo y la velocidad que predice la red

<!--en:1a3753de-->
* $\bar{\mathbf{x}} = \mathbf{x}_t / \alpha_t$, $\bar\sigma = \sigma_t / \alpha_t$: las coordenadas en las que toda trayectoria gaussiana se expresa como $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma \boldsymbol{\epsilon}$ y en las que avanzan los muestreadores en cada paso (véase la :numref:`sec_diffusion-integration`). Aquí la barra indica una división por $\alpha_t$, mientras que en $\bar\alpha_t = \alpha_t^2$ indica que se eleva al cuadrado

<!--en:90803d42-->
* $\mathbf{v} = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$: el vector objetivo en la predicción de $\mathbf{v}$ (véase la :numref:`sec_diffusion-gaussian-paths`)

<!--en:ee4944bd-->
* $\tilde{\mathbf{u}}$: el campo de velocidades con guiado sin clasificador (véase la :numref:`subsec_diffusion-images-guided`)

<!--en:853446e5-->
* $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$, $\mathbf{u}_{\textrm{ref}}$: la velocidad media entre los instantes $t$ y $s$ y la velocidad de referencia (la predicción $\hat{\mathbf{u}}$ de un modelo maestro o la velocidad condicional $\boldsymbol{\epsilon} - \mathbf{x}_0$) que se usa en las funciones de pérdida para la destilación a pocos pasos (véase la :numref:`sec_diffusion-few-step`)

<!--en:0c6982e3-->
* $c$, $\gamma$: una señal de condicionamiento y la escala de guiado (véase la :numref:`subsec_diffusion-images-guided`)

<!--en:75498650-->
[Discusiones](https://d2l.discourse.group/t/25)
